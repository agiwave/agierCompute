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

1. `q4_gemv_q8_4rows`：Q8_PACKED GEMV，每 block 4 行共享激活，每线程一次
   处理 16 个 K 元素（4 个 uint 权重向量读 + 16 个激活），4 组 `k_reduce_sum`
   归约。对应 Qwen4 分支“8/16 元素块 + 每 wave 多行共享激活”的 decode 优化。
2. `q4_moe_gate_up_i8`：MoE gate/up 融合 int8 dp4a GEMM + SwiGLU，使用
   `k_vload4u` + `k_vdot4_i8` 处理打包权重与量化激活，对应 Qwen4 分支
   gfx906 上从标量 CUDA-core 路径切换到 int8 dp4a 的 MoE prefill 优化。

以上内核均为普通 `ACE_KERNEL` 自定义内核，只使用公开原语，无内置 DSL。

## 验证结果（本轮实测）

- `build-main/bin/test_qwen4_kernels`：**21 passed, 0 failed**（CPU、CUDA、
  HIP、4 个 Vulkan 设备 × FLOAT32/FLOAT16/BFLOAT16；含新增 4 行 GEMV 与
  MoE int8 融合测试）。
- `build-main` 下 `ctest`：**14/14 passed**。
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

1. **Attention 高性能内核**：主线 `q4_attention_gqa_i8` 仍是逐 token 朴素
   在线 softmax。尚未迁移 flash 分块（score tile + online softmax 分块归约）、
   decode GQA 合并与 split-KV。预计是 Qwen4 端到端最大差距来源。
2. **量化 GEMV 其余格式**：仅 Q8_PACKED 有 4 行共享激活版本；Q4_K/Q5_K/Q6_K/
   Q4_0/Q8_0 仍需按 Qwen4 的块解码（8 元素块、寄存器线性化 `w=A*q+C`、
   非对齐 32 位拼字、LDS 激活暂存）迁移。
3. **MoE 分组 GEMM**：目前迁移的是每 token 每输出融合 dp4a；尚未迁移按专家
   分组 tile GEMM、激活量化融合与预取。
4. **GDN step** 内核尚未迁入主线测试/基准。
5. **原语与机制**：
   - 缺 `k_ldcg`（流式/绕缓存加载）与 half2/bf16x2 打包点积原语；
   - `max_threads` / `max_regs` / `opt_level` 编译配置仍为内部能力，未通过
     `ace.h` 公开（高性能调优需要按内核设置 launch bounds）；
   - 异步流/事件与零拷贝导入外部内存接口未覆盖全部推理路径；
   - Vulkan 部分驱动（Intel ARL）warp 级 shuffle 与 `gl_SubgroupSize`
     行为不完全一致，跨端内核应优先用块级 `k_reduce_sum`（已在测试内核中
     回退）；该路径不适合作为 Vulkan 性能关键内核的唯一归约方式。

## 建议下一步

1. 将 `q4_gemv_q8_4rows` 迁移模式推广到 Q4_K/Q5_K/Q6_K/Q8_0/Q4_0，并在
   `bench_gemv_quant` 中并列测量朴素版与优化版。
2. 在 `tests/qwen4_kernels.h` 增加 flash attention 分块内核与 decode GQA
   合并 + split-KV 内核，作为 correctness + benchmark 用例。
3. 增补覆盖 MoE 分组 GEMM 与 GDN step 的可移植测试内核。
4. 视需要公开编译配置与补 `k_ldcg` / half2 dot 原语，并更新 `docs/API.md`。
