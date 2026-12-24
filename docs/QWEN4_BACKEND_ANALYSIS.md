# Qwen4 后端能力与性能分析（main 分支）

## 结论

main 分支**可以**作为 Qwen4-35B-A3B 一类模型的自定义内核推理后端，并且
已具备达到高性能所需的主要机制，但当前测试套件里的性能内核仍是朴素实现，
距离 Qwen4 分支已调优的内置内核还有明显差距。差距主要来自**内核写法**
（多行共享激活、向量块解码、flash attention / GQA 合并、dp4a 分组 GEMM、
LDS 暂存等），而不是引擎不可用。迁移前先修复了主线在 HIP/CUDA/Vulkan 上
的若干机制缺陷；否则五端自定义内核无法编译或结果不一致。

## 本轮完成的机制修复与增强

| 位置 | 问题 / 增强 |
|------|-------------|
| `src/hip/hip_type_utils.c` | 修复 `k_prefix_scan` 宏字符串截断、`dot4` 前缀被插入错误位置 |
| `src/cuda/cuda_type_utils.c` | 修复 `__dp4a` 重载歧义（两操作数显式 `(int)`） |
| `src/vulkan/vulkan_device.c` | instance API 1.2；启用 `shaderInt8`、`shaderFloat16`、8/16 位存储等设备特性 |
| `src/vulkan/vulkan_type_utils.c` | 多函数源码（helper 翻译、带指针 helper 按调用点特化）；C 整型到 GLSL 类型重写；buffer 元素类型映射（含 `unsigned short`/`short`/`char`）；布尔条件重写；int8/16 扩展；混合精度 `uint16_t`；向量宏 `while(false)`；`k_vdot4_i8` 显式转换；子组归约；设备函数库放在参数宏之前避免命名冲突 |
| `src/cuda/cuda_kernel.c` / `src/cuda/cuda_backend.h` | 动态共享内存 >48KB 时自动 `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)` |
| `src/hip/hip_kernel.c` / `src/hip/hip_runtime_ext.c` / `src/hip/hip_backend.h` | 动态共享内存 >48KB 时自动 `hipFuncSetAttribute` |
| `tests/qwen4_kernels.h` / `tests/test_qwen4_kernels.c` | 修复设备 buffer 未清零假设；新增 Qwen4 调优迁移内核与正确性测试 |

## 已迁移的 Qwen4 调优内核（主线测试用例）

1. `q4_gemv_q8_4rows` / `q4_gemv_q8p_4rows`：Q8_PACKED GEMV，每 block 4 行
   共享激活，每线程处理 8/16 个 K 元素，4 组 `k_reduce_sum` 归约。
2. `q4_gemv_gguf_4rows`：GGUF Q8_0/Q4_0/Q4_K/Q5_K/Q6_K 的**单内核格式分派**，
   每线程 8 元素分块（块内缩放只解码一次）、4 行共享激活、线性解码
   `w = A*q + C`；循环/共享激活/归约/写回只写一份，格式差异放在同一
   `ACE_KERNEL` 多函数源码的 decode helper 中（fmt 0..4 选择）。
3. `q4_attention_flash_split` + `q4_attention_combine`：分块 flash attention
   （GQA + int8 KV + causal/sliding 窗口），tile=128 在线 softmax，split-KV
   部分结果写 scratch 后合并。当前版本 block=512：每个 block 处理同一 head
   的 4 个 query token（M=1 时退化为 1 个），K/V 在每个 tile 共用一个加载。
   Score 阶段 4 线程协作一个 KV token（每线程负责 D/4 列，partial sum 写
   red[4*512]，lane4==0 汇总），按各 query token 的 causal/window 范围掩码；
   softmax 用块级 `k_reduce_max` / `k_reduce_sum` 逐个 query token 更新；
   PV 阶段 4 组线程分别处理 token 模 4 的子集，同一 V 字节复用于 4 个
   query token，acc[4] 常驻寄存器，最后在 shared 合并；K 点积与 PV 的
   4 token 循环按常量展开。HIP 上 prefill 从 9.524 ms 降到 2.277 ms
   （4.2×），decode 从 0.355 ms 降到 0.256 ms（1.4×）。对应 Qwen4 分支
   `attention_flash_device.h` 的分块与 split-KV 思路。尝试过 block=1024
   （8 组）因 occupancy / 归约开销上升变慢，已回退至 512。
4. `q4_attention_flash_tile` + `q4_attention_combine`：可移植 tiled flash
   attention（普通 FP32 原语）。每 block 覆盖 8 个 query token × 最多 4 个
   查询头（32 行），block=512（32 行 × 16 lane），grid=(ceil(M/8),
   Hkv*ceil(gq/4), nsplit)；BK=16，Q/K/V/P 暂存 LDS（约 27KB，适配 Vulkan
   32KB shared 限制），K/V 对 32 行复用；行距 129 避免 bank 冲突；score 循环
   展开 4 列，PV 每线程 8 列寄存器累加、BK=16 按 4 个 token 展开、载入时
   把 D 外列置零以去掉内层分支；无效行跳过 score/PV。M<=4 仍走旧
   `q4_attention_flash_split`（tile 固定 32 行在 decode 浪费大），M>4 走
   tile，主机侧按此选择。HIP prefill 2.277→1.390 ms（1545 GFLOPS，1.6×），
   CUDA 3.752→2.336 ms（1.6×），Vulkan RADV 3.223→2.386 ms。
5. `q4_moe_gate_up_i8`：MoE gate/up 融合 int8 dp4a GEMM + SwiGLU，使用
   `k_vload4u` + `k_vdot4_i8` 处理打包权重与量化激活。
6. `q4_gdn_step`：GDN step，对照 Qwen4 分支的 row-group 合并访存几何：
   block=(32,8)（32 连续列 × 8 个 row-group），grid=(h_v, ceil(S/32), 1)；
   S<=128 时每线程把 S/8 行 state 缓存在局部数组、状态只读写一次，S>128
   走两遍扫描通用路径；shared work[256] 做跨 row-group 归约。pair_mode
   0/1 分别覆盖 `qh=head/(h_v/h_k)` 与 `qh=head%h_k`。归约后读与第二次
   写 work 之间补了 `BARRIER()`，避免 CPU/Vulkan 上跨 row-group 竞争。

以上内核均为普通 `ACE_KERNEL` 自定义内核，只使用公开原语，无内置 DSL。

### 量化多格式内核的去重机制

- GGUF 的 5 种量化格式不再各写一份 GEMV 内核：共用 `q4_gemv_gguf_4rows`
  的块循环与归约骨架，格式解码封装为同一多函数源码里的 helper；
- 设备库 `ACE_DEVICE_LIB` 适合放与 T/缓冲区指针无关的纯标量 helper，
  可在不同内核间复用；本实现中带权重缓冲区指针的解码 helper 放在内核
  多函数源码内（Vulkan 按调用点做指针特化）；
- Q8_PACKED 因使用 `unsigned int*` 打包字与独立 scale 数组，保留独立内核；
- 权衡：单内核运行时 `fmt` 分派会带来少量分支/寄存器占用开销。HIP 实测
  Q4_K/Q5_K/Q6_K 持平或更快，Q8_0 约 -3%，Q4_0（解码最便宜）约 -23%；
  若某格式成为热点，可保留专用内核或进一步按格式拆 helper。

## 验证结果（本轮实测）

- `build-main/bin/test_qwen4_kernels`：**21 passed, 0 failed**（CPU、CUDA、
  HIP、4 个 Vulkan 设备 × FLOAT32/FLOAT16/BFLOAT16；含 6 种量化 GEMV、
  MoE int8 融合、分块 flash attention / split-KV 合并与 GDN step 测试）。
  GDN 用例覆盖 S=64（pair_mode 0/1，寄存器路径）与 S=136（两遍路径），
  同时校验输出与更新后的 state；attention 覆盖 M=2（旧 split 路径）与
  M=5/128（tile 路径），含 M=2,N=140,D=64 多 tile 与 M=5,N=33,winsz=7 场景。
- `build-main` 下 `ctest`：**14/14 passed**（改动前基线）。
- `bench_gemv_quant` HIP (gfx906) FLOAT32 N=K=4096 对照（GB/s）：

| 格式 | 朴素 | 优化（专用内核） | 优化（单内核分派） |
|------|------|-----------------|-------------------|
| Q8_PACKED | 187.4 | 232.8 | 232.6 |
| Q8_0 | 130.0 | 187.4 | 180.8 |
| Q4_0 | 69.0 | 129.1 | 99.3 |
| Q4_K | 39.0 | 72.1 | 75.2 |
| Q5_K | 44.1 | 82.4 | 87.5 |
| Q6_K | 56.8 | 92.5 | 129.3 |

- `bench_gemv_quant` CUDA 优化版（专用内核阶段实测，重构后因本机其他进程
  占满 GPU 未取得可靠重测）：Q8_PACKED 142.0→190.1、Q8_0 98.9→160.0、
  Q4_0 54.4→105.6、Q4_K 31.0→88.8、Q5_K 33.5→88.3、Q6_K 48.2→114.8 GB/s。
- 新增 `bench_attention`（朴素 `q4_attention_gqa_i8` vs flash split-KV +
  combine；decode 做朴素对比校验，prefill 因朴素内核触发 RADV 设备超时只测
  flash），实测（FLOAT32，causal，nsplit=4，D=128，M=128/N=2048 prefill）：
  - 当前（tile prefill + 旧 split decode）：HIP gfx906 prefill 1.390 ms /
    1545 GFLOPS，decode 0.252 ms / 66.7 GFLOPS；CUDA RTX A3000 prefill
    2.336 ms / 920 GFLOPS，decode 0.098 ms / 172 GFLOPS。
  - Vulkan：RADV VEGA20 prefill 2.386 ms / 900 GFLOPS，decode 0.521 ms；
    NVIDIA RTX A3000 prefill 13.13 ms / 164 GFLOPS，decode 0.752 ms；
    Intel ARL prefill 25.83 ms / 83 GFLOPS，decode 1.416 ms；llvmpipe prefill
    65.92 ms / 33 GFLOPS，decode 2.677 ms（Vulkan 多设备连续跑偶有一次
    RADV launch 失败，单独重跑正常，读数有波动）。
  最初 HIP prefill 为 9.524 ms / 225.5 GFLOPS；对照 Qwen4 分支记录（HIP
  0.290 ms / 7167 GFLOPS，CUDA 0.61 ms），当前差约 4.8×（HIP）/ 3.8×
  （CUDA）。早期差距主因是每 block 仅 1 个 `(m,h)` 导致 K/V 被重复读取；
  tile 内核已做到 32 行共享 KV，但相对 Qwen4 仍有差距：Qwen4 达到 128 行
  共享 KV（32 token × 4 head），并使用 half2 打包点积；本实现为 32 行 ×
  普通 FP32 原语，受 Vulkan 32KB shared 与公开原语限制。
- `bench_gemv_quant` 主线朴素内核基线（N=4096, K=4096, FLOAT32）：

| 后端 | 格式 | 有效带宽 | 算力 | 耗时 |
|------|------|---------|------|------|
| HIP (gfx906) | Q8_PACKED | 187.47 GB/s | 332.71 GFLOPS | 0.101 ms |
| HIP (gfx906) | Q4_K | 43.00 GB/s | 152.36 GFLOPS | 0.220 ms |
| HIP (gfx906) | Q5_K | 49.99 GB/s | 145.03 GFLOPS | 0.231 ms |
| HIP (gfx906) | Q6_K | 70.05 GB/s | 170.38 GFLOPS | 0.197 ms |
| CUDA (RTX A3000) | Q8_PACKED | 141.38 GB/s | 250.90 GFLOPS | 0.134 ms |
| CUDA (RTX A3000) | Q4_K | 30.68 GB/s | 108.70 GFLOPS | 0.309 ms |
| CUDA (RTX A3000) | Q5_K | 33.60 GB/s | 97.48 GFLOPS | 0.344 ms |
| CUDA (RTX A3000) | Q6_K | 48.36 GB/s | 117.62 GFLOPS | 0.285 ms |

- `bench_qwen4 CUDA`：correctness OK，478.0 tok/s（2.092 ms/tok，朴素内核）。
- OpenCL 后端未在本机构建，未验证。

Qwen4 分支文档记录（供对照，未在 main 上重测）：gfx906 MoE gate/up prefill
28.62→2.41 ms，afmt=INT8 0.56→5.47 TFLOPS；flash attention 6.22 ms /
334 GFLOPS→0.290 ms / 7167 GFLOPS；RTX A3000 flash attention 5.17→0.61 ms；
GEMV 8 元素块/多行共享约 1.5~1.7×；decode attention GQA 合并 + split-KV
0.123→0.057 ms；GDN step S=128 19.2→8.2 µs。

## 尚存的机制与迁移缺口（按优先级）

1. **Attention 性能细节**：当前 tiled 内核已做到 32 行共享 KV（HIP
   prefill 1.390 ms / 1545 GFLOPS），与 Qwen4 分支（HIP 0.290 ms）仍约
   4.8×。差距来自 32 行 vs 128 行的 KV 复用、FP32 标量原语 vs half2 打包
   点积，以及 Vulkan 32KB shared 预算限制。后续可在不破坏可移植性的前提
   下评估 64 行 tile（需 F16 shared 或更小 BK）、打包点积原语与 decode
   专用几何（当前 decode 仍用旧 split 内核）。
2. **量化 GEMV 进一步优化**：已迁移 8 元素分块与多行共享激活；尚可加入
   非对齐 32 位拼字/64 位加载、F32 路径 LDS 激活暂存与流式加载原语
   （`k_ldcg`），并继续评估单内核分派对低开销格式的影响。
3. **MoE 分组 GEMM**：`tests/bench_gemm.c` 的 `bench_gemm_grouped` 已有按专家
   分组的 int8 tile GEMM（含转置 B 布局与正确性校验）；尚未迁移激活量化融合、
   权重预取/多阶段流水和按专家 tile 调度规划到 Qwen4 测试套件与基准。
4. **GDN 多 token / chunk 路径**：step 已迁移；chunked scan / 预填充路径尚未
   迁移与验证。
5. **原语与机制**：
   - 缺 `k_ldcg`（流式/绕缓存加载）与 half2/bf16x2 打包点积原语；
   - `max_threads` / `max_regs` / `opt_level` 编译配置仍为内部能力，未通过
     `ace.h` 公开（高性能调优需要按内核设置 launch bounds）；
   - 异步流/事件与零拷贝导入外部内存接口未覆盖全部推理路径；
   - Vulkan 部分驱动（Intel ARL）warp 级 shuffle 与 `gl_SubgroupSize`
     行为不完全一致，跨端内核应优先用块级 `k_reduce_sum`（已在测试内核中
     回退）；该路径不适合作为 Vulkan 性能关键内核的唯一归约方式。

## 建议下一步

1. 为 flash attention 与量化 GEMV、GDN step 增加独立性能基准（含 decode
   形状），在负载空闲时重测 CUDA/HIP/Vulkan。
2. 把 MoE 分组 GEMM 的激活量化融合与 tile 调度规划迁入 Qwen4 测试/基准。
3. 视需要公开编译配置与补 `k_ldcg` / half2 dot 原语，并更新 `docs/API.md`。
