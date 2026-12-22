# 面向 Strata-gfx906 / Qwen4-35B-A3B 的支持差距与改进路线

本文对照 `/home/bing/Strata-gfx906`（Qwen4-35B-A3B、UD-Q4_K_M、KV int8、DFlash2
投机解码、gfx906）的内核与调优结论，列出 AgierCompute 要让这类模型以高性能运行
还需要补齐的能力。数据来自该仓库公开的 `docs/GFX906_BRANCH.md` 与
`docs/KERNEL_TIMING_BREAKDOWN.md`（MI50 32GB 实测），不是 AgierCompute 自身的测量。

## 1. Strata 的热点分布（实测结论）

Prefill：MoE `gemm gate/up` 30.6%（短 prompt 49.3%）、QSA 注意力 18.5%、GDN 类约 27%、
HC 读取约 11%。Decode：verify 验证窗口占 ~85%，其内部由 MoE/GDN/QSA 内核堆叠；
瓶颈全在 GPU 计算，host 调度与 PCIe 等待可忽略。

Strata 的关键手段：量化权重 Q8_0/Q4_K/IQ4_XS/Q6_K/Q3_K、int8 专家 GEMM（按每组
激活专家数自动选 tile）、Q8 packed 专家 GEMV（共享内存复用激活）、QSA 注意力
（query LDS 交错布局 + wave64 shuffle 归约 12 个 KV head）、rocBLAS 实测解表、
高 VGPR 内核（放宽 launch bounds 避免 spill）、`-O3` 构建。

## 2. 能力差距清单

| Strata 热点/需求 | Strata 做法 | AgierCompute 现状 | 差距与优先级 |
|------------------|-------------|-------------------|--------------|
| Decode Q8/Q4 专家 GEMV | Q8_0/Q4_K 权重打包、共享内存复用激活、多行/块 | 已覆盖 Q4_K/Q5_K/Q6_K/Q4_0/Q8_0/Q8_PACKED：同一份 DSL 生成五端内核；8 元素分块、每 wave 4 行共享激活、small-M 每 wave 2 行共享激活；NVIDIA 实测见 §3.2 | **P1**：IQ4_XS/Q3_K/Q2_K；Vulkan GLSL 同步 8 元素分块与子组归约；MoE 分组 GEMM |
| Prefill MoE `gate/up` GEMM | int8 分块点积（tile 自动选择）、按专家分组 | 稠密 `k_gemm_tile`；CUDA sm_61+ INT8 自动走 `__dp4a`（§3.3）；HIP gfx906/908/90a/90c 走 `sdot4`（§3.9，tb=0 +51%）；`k_gemm_grouped` 支持专家偏移/变长 M（§3.4） | **P0**：权重/激活缩放与反量化加载、专家 tile 自动选择、大 K 形状 `sdot4` 寄存器/占用率调优 |
| 注意力 QSA/MLA | 专用 query swizzle、wave64 reduce12、split-K、KV int8 | 已有可移植 attention 家族（§4.3、v1.6）并新增内置内核 `builtin_attention`（§3.9）：GQA + int8 KV + causal/sliding mask + online softmax，CUDA/HIP 静态编译，block=1024 线程 wave 级 KV 并行 | **P1**：decode split-KV（多 block 归约，进一步提升低 head 数场景）、长 prefill 分块/tile、KV fp8、query swizzle |
| GDN / 状态更新 | 高 VGPR 内核、融合 conv/commit、PP/HEAD 调优 | 已提供 GDN 核心算子示例（§3.5）：delta-rule 递推 step、4-tap conv+SiLU、L2 norm，一份源码五端；列并行免 barrier | **P1→P2**：chunked scan（长 prefill）；每内核 `__launch_bounds__`/maxrregcount 控制寄存器溢出；wave32/wave64 自适应；完整 ab gate / out_norm 融合 |
| 混合精度与 epilogue | FP16/BF16 输入、FP32 累加、按需融合 bias/SiLU/量化 | `k_gemm_tile`/`builtin_gemv` 输出类型等于输入 `T`；已有 `k_to_float/k_from_float` 可手写融合 | **P1**：混合输入/输出 dtype；bias/SiLU/RMSNorm/RoPE/dequant 等 epilogue 融合辅助 |
| 大型稠密 GEMM | rocBLAS + 实测 solution 解表；FP16 prompt 路径 | 自研 `k_gemm_tile`（gfx906 3.0~4.3 TFLOPS，CUDA WMMA 4.7~5.6 TFLOPS） | **P1**：外部 BLAS（rocBLAS/hipBLAS/cuBLAS）互操作与传入缓冲区/解表；大 tile/双缓冲继续优化 |
| 异步执行与多卡 | stream、event、DFlash2 投机、split hand-over | 启动同步完成为主；多设备经主机暂存拷贝 | **P1**：per-device stream/event、异步 launch/copy、CUDA/HIP graph、P2P 直拷、多设备张量切分 |
| 运行期与编译器控制 | `-O3`、gfx906 架构检测、环境开关、A/B 基准 | HIP 传 `--offload-arch`；有 `ace_compile_config_t` flags；Vulkan/NVIDIA 路径吞吐异常低 | **P1**：每内核 flags/launch bounds、PTX/ISA 调试输出、Vulkan 性能与子组能力补齐、各后端基准回归 |
| 量化/路由辅助内核 | MoE 路由、expert gather/scatter/combine、激活量化 | 基础 `atomic_*`、归约、前缀扫描 | **P2**：路由 top-k/softmax、gather/scatter/combine 样例；Q8_1 激活量化原语 |

## 3. 本次已落地的改进：`k_gemv_q8`

> 注：§3 ~ §3.2 记录的是 v1.4 阶段以 `k_gemv_*` 语义原语提供的 GEMV；自 v1.8.2 起
> 量化 GEMV 原语族已全部移除并统一为后端内置内核 `builtin_gemv` / `builtin_gemv_batch`，
> 当前用法见 §3.8。

新增跨后端量化 GEMV 语义原语，使用端一份 `ACE_KERNEL` 代码即可在 CPU/CUDA/HIP/
OpenCL/Vulkan 运行：

```cpp
ACE_KERNEL(gemv_q8_test,
    void gemv_q8_test(int N, int K, T* x, unsigned int* wq, float* sc, T* y) {
        ACE_SHARED(float, work, 256);
        k_gemv_q8(x, wq, sc, y, N, K, work);
    }
)
// 启动：ace_launch_config_t cfg = ace_launch_gemv_q8(N);  // grid=(N,1,1), block=(256,1,1)
```

数据布局（语义固定，五端一致）：

- `x[K]`：激活向量，类型 `T`（FLOAT32/FLOAT16/BFLOAT16）；
- `wq[N][ceil(K/4)]`：每行 INT8 权重，每 4 个有符号 8 位整数打包进一个
  `unsigned int`（低字节在前），行步长 `kw=(K+3)/4`；
- `sc[N][ceil(K/32)]`：`float`，每 32 个 K 元素共享一个缩放系数，
  行步长 `scw=(K+31)/32`；
- `y[N]`：输出向量，类型 `T`；
- `work`：至少 256 个 `float` 的块内归约工作区（使用端用
  `ACE_SHARED(float, work, 256)` 声明）。

每个 block 计算一行输出。每线程一次读一个打包字（4 个权重）和 4 个连续 `x`，
减少循环次数并避免 4 个线程重复读同一个字。CUDA/HIP/OpenCL 在 wave/subgroup 大小
不小于 32 时用 shuffle 做块内归约（只需 1 次块屏障），否则回退到 `k_reduce_sum`；
Vulkan 统一使用 `k_reduce_sum`。
Vulkan 翻译器同时改为按参数声明的指针类型生成 buffer 类型（如 `unsigned int*` →
`uint[]`、`float*` → `float[]`），使不同 dtype 的参数可在同一内核中使用。

验证与基准：

- `GEMV_Q8_Test`：24/24 通过（3 种 dtype × 8 设备，含 `K=1/33/70/256` 尾部填充形状）。
- `bench_gemv_q8 HIP`（AMD Radeon Graphics，N=4096/8192，K=4096）：
  FLOAT32 约 218/251 GB/s（386/445 GFLOPS），FLOAT16 约 185/224 GB/s
  （329/397 GFLOPS），BFLOAT16 约 205/223 GB/s（365/397 GFLOPS）。按单次权重+激活
  读取计带宽。相比初版一行一块、逐元素拆包路径（FLOAT32 263/292 GFLOPS）提升约 45%。
- 局限：缩放为 float（需离线从 fp16 转换）；一行一 block 会重复读取激活 `x`；
  尚未覆盖 Q4_K/IQ4_XS/Q6_K；未做多行共享激活优化；Vulkan 路径尚未启用 shuffle 归约。


## 3.1 新增 Q4_K GEMV 与统一量化入口

为覆盖 UD-Q4_K_M 权重，新增 `k_gemv_q4k(x, wq, y, N, K, work)`：`wq` 为 GGUF
Q4_K 原始权重块（每 256 元素 144 字节 = 36 个 unsigned int，小端），行块数
`nb=(K+255)/256`；支持 FLOAT32/FLOAT16/BFLOAT16 激活与输出，`K` 非 256 倍数时末尾
元素忽略。实现按每 16 个元素一组：每线程一次取子块缩放/最小值并处理 4 个连续打包字，
先累加 `sum(x*q)` 与 `sum(x)` 再做块缩放，`bench_gemv_q4k HIP`（N=4096/8192，K=4096）
实测 FLOAT32 339/363 GFLOPS、FLOAT16 约 520/570 GFLOPS、BFLOAT16 约 547/598 GFLOPS。

为避免使用端直接接触具体格式布局，对外统一入口为：

```cpp
// fmt 从模型加载器取得，使用端不需要知道 Q4_K 的块结构
k_gemv_quant(x, wq, fmt, y, N, K, work);
```

量化格式已统一进 `ace_dtype_t`：`ACE_DTYPE_Q4_K`（Q4_K，144 字节 / 256 元素）与
`ACE_DTYPE_Q8_PACKED`（Q8 packed，36 字节 / 32 元素）；`ace_quant_format_t` 已移除。
`k_gemv_quant(x, w, fmt, y, N, K, work)` 的 `fmt` 为 `ace_dtype_t` 值，使用端无需接触具体布局。
`k_gemv_q4k_batch(x, wq, y, N, K, M, work)` 提供 small-M（M=4~8）投机解码路径；
小 M 批处理在 HIP 上已优化至 M=4 约 0.13 ms、M=8 约 0.19 ms（FLOAT16）。
`k_gemv_q8` 与 `k_gemv_q4k` 保留为低级原语；`GEMV_Q4K_Test` 覆盖 3 种 dtype ×
8 设备，包含 `K=256/300/512/768` 与 `M=1/2/4/8`。

CPU 重型原语（`k_gemv_*`、`k_reduce_*`、`k_prefix_scan`、`k_gemm_tile`）已从 `include/ace.h`
迁出，头文件仅保留 `ace_cpu_gemv` / `ace_cpu_gemv_batch` / `ace_cpu_reduce` /
`ace_cpu_prefix_scan` / `ace_cpu_gemm_tile` 转发；CPU 入口支持 `act_dtype` 与 `weight_dtype`
两个 dtype 参数。

打包尺寸查询：`ace_dtype_pack_info(dtype)` 返回 `{bytes, elems}`；`ace_dtype_packed_size` /
`ace_dtype_packed_count` 分别取字节数与元素数；`ace_dtype_size` 兼容旧接口返回字节数。

## 3.2 原生量化家族与 8 元素多行的统一 GEMV（v1.4）

在 `src/ace_gemv_dsl.h` 中补齐 GGUF Q5_K（176 B/256 元素）、Q6_K（210 B/256 元素）、
Q4_0（18 B/32 元素）、Q8_0（34 B/32 元素）原生布局，并统一权重为线性形式
`w = A*q + C`：Q4_K/Q5_K/Q6_K 的 `A=d*sc`、`C=-dmin*mn`（Q6_K 为 `-32*A`），
Q4_0 为 `A=d`、`C=-8*A`，Q8_0 为 `A=d`、`C=0`。使用端通过
`k_gemv_quant(x, w, fmt, y, N, K, work)` / `k_gemv_quant_batch(...)` 按 `ace_dtype_t`
分发，格式细节仍留在 DSL；`_ACEG_H2F` 让 CUDA/HIP 走硬件 fp16→fp32 转换，OpenCL
保留软件回退。

内核几何从「4 元素分块 + 每 wave 一行」升级为：

- 8 元素分块：Q4_K/Q5_K 权重一次 64 位加载，元数据解码开销减半；`x` 用各后端按 dtype
  生成的 `_ACEG_LDX8`（FLOAT32 `float4×2`、FLOAT16 native `__half2×4`/`half4×2`、
  BFLOAT16 `ushort4×2`，未对齐时回退标量）。
- wave≥32 时每个 wave 一次处理 4 行：`x` 块只加载一次进寄存器，被 4 行共享；
  行号钳制到 `N-1`，热循环内无行边界分支，仅写回时判断是否有效；warp shuffle 归约，
  无块屏障。启动网格按保守 wave64 的 16 行/block 计算：`ace_launch_gemv_q4k(N)`。
- 投机验证（`*batch`）每 wave 处理 2 行，两个输出行共享同一份 `x` 块；权重流式加载
  使用 `_ACEG_LDCG`（CUDA/HIP：`__ldcg`，OpenCL：普通加载），避免污染 `x` 的缓存。
- 权重加载/解码/x 加载/归约全部由一份宏 DSL 生成，CUDA(NVRTC)/HIP(hipRTC)/OpenCL/
  Vulkan(SPIR-V)/CPU 使用端代码不变；Vulkan GLSL 目前仍是逐元素 grid-stride 实现，
  未同步 8 元素分块。

**CUDA 12.9 / GTX 1050 Ti（sm_61）实测**，`bench_gemv_q4k CUDA`（稳态预热 ≥300 ms、
测量 ≥200 ms；带宽按权重+激活+输出字节计算）：

| x dtype | M=1, N=4096 | M=1, N=8192 | M=4, N=4096 | M=8, N=4096 |
|---------|------------|------------|------------|------------|
| FLOAT32 | 50.25 GB/s（0.188 ms） | 55.28 GB/s（0.342 ms） | 14.55 GB/s（0.658 ms） | 7.97 GB/s（1.218 ms） |
| FLOAT16 | 42.36 GB/s（0.223 ms） | 48.15 GB/s（0.393 ms） | 11.77 GB/s（0.808 ms） | 7.42 GB/s（1.289 ms） |
| BFLOAT16 | 43.79 GB/s（0.216 ms） | 47.56 GB/s（0.397 ms） | 14.19 GB/s（0.670 ms） | 9.48 GB/s（1.010 ms） |

相对本轮优化前（4 元素分块、每 wave 一行）：M=1 FLOAT32 约 29→50 GB/s、
FLOAT16 约 32→42 GB/s、BFLOAT16 约 31→44 GB/s；M=4 约 7.6→14.6 GB/s、
M=8 约 5.7→8.0 GB/s（FLOAT32）。Q8_PACKED 旧基准约 33 GB/s，Q4_K 路径已超过它。
`bench_gemv_q8 CUDA` FLOAT32 约 33.5/34.2 GB/s（N=4096/8192）。

测试：`test_gemv_q4k/q5k/q6k/q4_0/q8_0/q8` 在 CPU+CUDA 上均 6/6 通过；
`test_dtype` 修复了仿真 dtype 操作函数重复注入（同名操作只注入一次），18/18 通过。

## 3.3 CUDA INT8 GEMM 的 dp4a 专用路径（v1.4）

在 `src/ace_gemm_dsl.h` 新增 `ACE_GEMM_DSL_CUDA_I8`：使用端仍是同一份
`k_gemm_tile(A, B, C, M, N, K, lda, ldb, ldc, tb, 1)`，CUDA 翻译器在 sm_61+ 时
自动选择该路径，其余后端/架构仍走通用路径，**一份源码多后端高速运行**的策略不变。

- A/B 两侧都按 `[行/列][K 组]` 把 4 个连续 int8 打包进一个 32 位字存入共享内存，
  因此 `__dp4a` 两侧的字节顺序天然对齐；`tb=0/1` 两种布局在装载阶段分别处理，
  越界 K 补零，输出 `C` 仍为调用端 dtype（FLOAT32/FLOAT16/BFLOAT16）。
- 内层从「int8→float 后 16 次 FFMA / 16K」降为「4 次 `__dp4a` / 16K」，
  累加器为 int32（K=4096 时最大 |和| 约 6.6e7，远小于 2^31）。
- `total_len` 改为按实际选中的 `gemm_dsl` 变量计算，避免缓冲区长度与生成代码不匹配。
- A/B 开关：设置 `ACE_DISABLE_DP4A=1` 强制回退通用路径，便于基准对比与回归。

**CUDA 12.9 / GTX 1050 Ti（sm_61）实测**（`bench_gemm CUDA`，时间驱动预热 ≥300 ms、
测量 ≥200 ms，输出 FLOAT32）：

| 形状 | 通用路径 | `__dp4a` 路径 | 提升 |
|------|---------|--------------|------|
| 512×2048×1024, tb=0 | 897.64 GFLOPS（2.392 ms） | 976.85 GFLOPS（2.198 ms） | +8.8% |
| 512×4096×4096, tb=1 | 666.94 GFLOPS（25.759 ms） | 941.15 GFLOPS（18.254 ms） | +41.1% |

大 K 形状（更接近 Qwen4 MoE gate/up 投影）收益显著；小形状受装载与占用率限制，收益较小。
`test_gemm_int8` 在 dp4a 与回退路径下均 6/6 通过（FLOAT32/FLOAT16/BFLOAT16 输出 × CPU/CUDA），
`test_gemm`、`test_dtype` 回归无变化。

## 3.4 MoE 分组 GEMM `k_gemm_grouped`（v1.4）

新增可移植语义原语 `k_gemm_grouped`，使用端仍是一份 `ACE_KERNEL` 源码：

```cpp
ACE_KERNEL(gemm_grouped,
    void gemm_grouped(int N, int K, int E, signed char* A, signed char* B, T* C,
                      const int* G, const int* GS,
                      int lda, int ldb, int ldc, int tb) {
        k_gemm_grouped(A, B, C, N, K, E, G, GS, lda, ldb, ldc, tb, 1);
    }
)
```

设计要点：**不新写 GEMM 内核**，复用已验证的 `k_gemm_tile`，因此自动继承各后端优化
（含 CUDA sm_61+ dp4a 与 Vulkan 共享内存分块）。

- 约定 host 侧先按 `ACE_GEMM_TILE_M`(64) 对齐每个专家的 token 范围，
  `ace_group_layout(counts, E, starts, sizes)` 生成 `G`/`GS`；启动用
  `ace_launch_gemm_grouped(M_padded, N)`，使 `BID_Y` 恰为全局 M tile 索引。
- 内核侧只需线性查表得到所属专家 `e`，把 B 基址加 `e*K*N` 元素、把 M 上限设为该专家
  的全局结束行，再调用 `k_gemm_tile`；越界 tile 自然跳过。
- 五端接入：CUDA/HIP/OpenCL 注入 C 宏；OpenCL 用裸展开变体以满足 `__local` 必须声明在
  内核最外层作用域的约束；Vulkan 用 GLSL 版本（`k_gemm_tile_off` 增加 B 偏移参数，
  原 `k_gemm_tile` 接口以转发宏保持不变）。
- 修复 CPU 后端共享内存检测：`cpu_backend.c` 原本只识别源码中的 `k_gemm_tile(`，
  分组内核需同样识别 `k_gemm_grouped(`，否则块级共享内存不分配、`k_gemm_tile` 提前返回。

验证：`test_gemm_grouped` 覆盖 4 专家变长 token、单专家跨 2 tile、单专家退化稠密三种布局
× FLOAT32/FLOAT16/BFLOAT16 输出 × CPU/CUDA，6/6 通过；`test_gemm`/`test_gemm_int8`/
`test_dtype`/`test_kernel`/`test_portability` 回归无变化。Vulkan 侧仅完成代码接入，
本机未构建 Vulkan 后端，尚未实测。

## 3.5 GDN（gated delta net）核心算子（v1.7）

对照 Strata `strata/kernels/gdn.hpp`、`src/prefill/kernels.cu` 的 gdn_step/gdn_rec，在
`test_llm_kernels.c` 新增三份可移植内核（一份 `ACE_KERNEL` 源码五端一致）：

```cpp
// delta-rule 递推，state (S,h_v,S) 布局 (i,h,j)，in-place
ACE_KERNEL(llm_gdn_step,
    void llm_gdn_step(int S, int h_k, int h_v, int pair_mode,
                      T* q, T* k, T* v, float* gate, float* beta,
                      float* state, T* o) { ... }
)
// pair_mode=0: Qwen4 grouped qh=h/(h_v/h_k)（HF repeat_interleave）
// pair_mode=1: GGUF/llama.cpp modulo qh=h%h_k
```

递推（每 value head h、每列 j，逐 token 一次 step）：

```
dec   = exp(gate[h])                       // pre-exp 输入，内核内取 exp
sk[j] = sum_i (state[i][j] * dec) * k[qh][i]
d[j]  = (v[h][j] - sk[j]) * beta[h]
state[i][j] = state[i][j]*dec + k[qh][i] * d[j]   // rank-1 更新，in-place
o[j]  = sum_i state[i][j] * q[qh][i] * rsqrt(S)   // 从更新后的 state 读出
```

- **列并行免 barrier**：每个 (head, 列 j) 相互独立，一个 work-item 用 `float s[128]`
  寄存器数组独占整列、跨 S 行（S=128 为 Qwen4 真实值），热循环无屏障；state 布局
  `(i,h,j)` 让固定 i 的 warp 读连续 j。
- **decay 先于 rank-1 更新**（Strata `ref/gdn.py` PROPERTY 5 明确 pin 的顺序），
  测试同时校验输出 `o` 与 in-place state。
- `llm_gdn_conv`：4-tap 因果 conv + SiLU + conv_state 原地左移（GGML-native 权重布局
  `kW[c*d_conv+i]`）；`llm_gdn_l2_norm`：末轴 L2 归一（`+eps` 作用在平方和上，不除以宽度）。

**验证**：`test_llm_kernels` 新增 gdn_step(两种 pairing)/gdn_conv/gdn_l2_norm，覆盖
FLOAT32/FLOAT16/BFLOAT16。CPU/CUDA 13.1/HIP(gfx906)/OpenCL 全部通过；Vulkan 的 GDN
内核编译通过（该环境 Vulkan 的既有 attention 内核 `acc[128]` 数组与 `int && bool`
在 shaderc 下编译失败，属与本改动无关的既有问题）。

**附带修复**：`src/opencl/opencl_dtype_table.c` 的 `f32_to_f16` 原用无符号
`exp = ((u>>23)&0xFF) - 112u`，对小值（如 GDN readout ~1e-6，FP32 指数 <112）下溢
回绕成巨大值，误判为 `>30` 返回 inf。改为有符号指数并正确处理 subnormal/下溢，
GDN FLOAT16/OpenCL 由 `-inf` 变为正确值；`test_llm_kernels` FLOAT16/OpenCL 从失败转通过。

**剩余差距**：chunked scan（prefill 长序列的 WY/cumsum 分块递推）、ab gate（softplus+sigmoid）
与 out_norm（rmsnorm*gamma*sigmoid/silu(z)）融合、每内核 launch bounds/寄存器上限、
wave32/wave64 自适应。这些是 GDN 性能优化的下一层，当前算子提供正确的五端语义基线。

## 3.6 GDN step 语义原语 `k_gdn_step`（v1.7.1）

> 注（v1.8.1）：`k_gdn_step` 原语已移除，重度路径统一由 §3.7 的
> `builtin_gdn_step` 承担。以下保留为历史设计记录与选型依据。

§3.5 的 `llm_gdn_step` 是自定义内核基线：每 work-item 持有 `float s[128]` 独占一整列。
在 Qwen4 真实 `S=128` 下，CUDA/HIP 每线程 128 个 FP32 state 寄存器容易 spill，
无法达到高速推理目标；而「一份源码五端」的自定义内核又无法为 gfx906 wave64 /
CUDA wave32 / Vulkan subgroup 分别选择最优块几何。按用户授权，这类「自定义内核或
扩展 AgierCompute 始终无法达标」的计算封装为 `k_xxx` 原语。

使用端仍然是后端无关的一行：

```cpp
ACE_KERNEL(llm_gdn_step_prim,
    void llm_gdn_step_prim(int S, int h_k, int h_v, int pair_mode,
                           T* q, T* k, T* v, float* gate, float* beta,
                           float* state, T* o) {
        ACE_SHARED(float, work, 256);
        k_gdn_step(q, k, v, gate, beta, state, o, S, h_k, h_v, pair_mode, work);
    }
)
ace_launch_config_t cfg = ace_launch_gdn_step(h_v, S);   // grid=(h_v,ceil(S/CB)), block=(CB,RG)
```

实现要点：

- **row-group 并行**：对齐 Strata `gdn_rec_cols_kernel`，`CB=32` 列/block、
  `RG=8` 行组/block、`work[256]` 共享内存；每线程仅持 `S/RG ≤ 16` 个 state 寄存器。
- **归约顺序**：各 row-group 写 `sk` 到 `work[rg*32+lx]` → 屏障 → 每 row-group
  各自求和得到同一个 `delta`（去掉原「slot 0 广播 + 第二次屏障」）→ 更新 state 并
  累加 `o` → 写 `work[rg*32+lx]` → 屏障 → rg=0 求和写出 `o * rsqrt(S)`。
- **五端注入**：`src/ace_gdn_dsl.h` 定义 C 宏（CUDA/HIP/OpenCL）与 GLSL 宏（Vulkan），
  由各 `*_type_utils.c` 注入生成代码前部；CPU 参考后端在 `engine_cpu_ops.c` 中改为
  「每列一个 work-item 串行两遍扫描」，无屏障、无 `work[]`，消除 OpenMP 竞态。
- **Vulkan 特化**：GLSL 宏必须用 `while(false)`（C 的 `while(0)` 在 GLSL 中不是 bool 条件）；
  llvmpipe/softpipe/SwiftShader/lavapipe 等软件渲染器的共享内存归约在本机出现错误
  state，自动切换为无屏障串行 DSL；硬件 Vulkan 设备继续使用 row-group 快路径。
  使用端源码不变。

**验证**：`ACE_LLM_GDN_ONLY=1 ./bin/test_llm_kernels` 24/24 通过，覆盖
CPU/CUDA/OpenCL/4×Vulkan/HIP × FLOAT32/FLOAT16/BFLOAT16 × 两种 pairing + conv + l2。
`bench_gdn_step` 在 Qwen4 geometry（`S=128 h_k=16 h_v=32`）下：
HIP(gfx906) FP32 29.75→123.32 GB/s（约 4x）；Vulkan 硬件设备约 1.3~1.5x；
CUDA 本机多次测量波动大（0.05~2 ms），暂不作稳定加速比结论。

**附带修复**：Vulkan `f32_to_f16` 存在与 OpenCL 相同的无符号指数下溢回绕 bug，
且 `f16_to_f32` 将 FP16 subnormal 一律返回 0；两者已修复，GDN FLOAT16/Vulkan
由 `-inf` 转为正确值。

## 3.7 后端内置内核 `builtin_gdn_step` 与静态编译（v1.8.0）

此前 `k_gdn_step` 原语受限于运行时编译（NVRTC/HIPRTC）与可移植 DSL 的表达能力。按用户
授权，进一步引入「后端内置高性能内核」机制：核心只定义内核名与分发，实现完全由各后端
提供，允许后端使用静态编译（nvcc fatbin / hipcc hsaco）做高度优化。

**机制**：

- 核心 `ace_builtin_kernel("builtin_gdn_step")` 返回与普通 `ACE_KERNEL` 等价的句柄；
  `engine_builtin.c` 仅保存名称表，不包含任何计算源码。
- 后端在 `ace_backend_init_extra()` 中调用 `ace_builtin_register(backend, name, fn)` 注册；
  分发按 `(backend_name, kernel_name)` 查找。任一后端缺实现直接报 `ACE_ERROR_BACKEND`，
  不做隐式 JIT 回退，保证「定义了内置内核 => 所有后端都实现」。
- 不提供「查询设备是否支持某内置内核」的公共 API；使用者不需要了解设备内核差异。

**使用端**（一份代码五端通用）：

```cpp
ACE_INVOKE(dev, builtin_gdn_step, dtype, (size_t)h_v * S,
           S, h_k, h_v, pair_mode, q, k, v, gate, beta, state, o);

/* 或 inline 友好封装 */
ace_builtin_gdn_step(dev, dtype, S, h_k, h_v, pair_mode,
                     q, k, v, gate, beta, state, o);
```

**五端实现**：

- CPU：`cpu_builtin_kernels.c` 直接实现等价语义模拟（不再依赖 core 侧函数）。
- CUDA：`cuda_builtin_gdn_step.cu` 构建期由 nvcc `-fatbin` 编译为多架构 fatbin
  （sm_75/80/86/89/90 + compute_86），`cmake/bin2c.cmake` 转为 C 头嵌入 `libace_be_cuda.so`；
  运行时 `cuModuleLoadData` + `cuModuleGetFunction` + `cuLaunchKernel`，不经过 NVRTC。
- HIP：`hip_builtin_gdn_step.cpp` 构建期由 hipcc `--genco` 编译为多架构 hsaco
  （gfx906/908/90a），同样嵌入 `libace_be_hip.so`，运行时 `hipModuleLoadData` +
  `hipModuleLaunchKernel`，不经过 HIPRTC。
- OpenCL / Vulkan：S≤128 使用后端内置的自包含 row-group 源码（不再依赖用户侧
  原语），S>128 使用串行源码；Vulkan 软件渲染器自动走无屏障串行路径。
  两条源码使用不同缓存键避免冲突。

**内核几何**：合并访存 row-group（block=(32,8)=256，
`grid=(h_v, ceil(S/32))`，`work[256]` 共享内存归约），S≤128 每线程 16 个 state
寄存器快速路径；S>128 两遍扫描通用路径，任意 S 都有实现。静态编译让循环展开与
指令调度在构建期完成，这是内置内核相对运行时编译的主要收益。

**验证**：`ACE_LLM_GDN_ONLY=1 ./bin/test_llm_kernels` 24/24 通过（新增 builtin inline
封装 ×2 pairing、`ACE_INVOKE`、S=32/160）。`bench_gdn_step`（Qwen4 geometry）：
CUDA FP32 339 GB/s vs 原语 114 GB/s（约 3x），HIP 152 vs 130 GB/s（约 1.17x），
OpenCL 与原语持平。`ACE_DEBUG_KERNEL=1` 确认 CUDA/HIP builtin 不再触发 NVRTC/HIPRTC 编译。
`ctest` 仍为 15/20，5 项失败与既有基线一致。

**原语移除（v1.8.1）**：既然 builtin 在所有后端都不慢于原语，且静态编译在 CUDA/HIP
显著更快，`k_gdn_step` 原语（含 `ace_gdn_dsl.h`、`ace_launch_gdn_step`、core 侧
`ace_cpu_gdn_step`）已全部删除，重度路径只保留 `builtin_gdn_step`。

## 3.8 后端内置量化 GEMV `builtin_gemv` / `builtin_gemv_batch`（v1.8.2）

与 GDN 相同，量化 GEMV 是 decode 权重带宽热点，重度路径统一为后端内置内核，不再保留
`k_gemv_*` 语义原语：

```cpp
// 通用入口：fmt 为 ace_dtype_t（Q4_K/Q5_K/Q6_K/Q4_0/Q8_0/Q8_PACKED）
ace_builtin_gemv(dev, dtype, ACE_DTYPE_Q4_K, x, w, nullptr, y, N, K);

// small-M 投机解码验证窗口：x (M,K)，y (M,N)
ace_builtin_gemv_batch(dev, dtype, ACE_DTYPE_Q4_K, x, w, y, N, K, M);

// 或宏路径（可选缓冲区可传 nullptr）
ACE_INVOKE(dev, builtin_gemv, dtype, (size_t)N,
           x, w, nullptr, y, N, K, ACE_DTYPE_Q4_K);
```

- **统一入口**：`builtin_gemv(T* x, unsigned int* w, float* sc, T* y, int N, int K, int fmt)`；
  `ACE_DTYPE_Q8_PACKED` 使用 `sc`（每 32 元素 float 缩放），其余 GGUF 原生块格式忽略
  `sc`（传 `nullptr` 即可）。`builtin_gemv_batch` 的 ABI 没有 `sc`，仅支持
  Q4_K/Q5_K/Q6_K/Q4_0/Q8_0；Q8_PACKED 在五端统一返回 `ACE_ERROR_INVALID`。
  不提供 `builtin_gemv_q8` 等按格式拆分的独立内核名。
- **五端实现**：CPU 在 `cpu_builtin_kernels.c` 等价模拟；CUDA/HIP 在构建期静态编译
  6 个入口（f32/f16/bf16 × gemv/batch，`src/gemv_quant_device.h` 共享设备模板），
  nvcc fatbin / hipcc hsaco 嵌入后端库，运行时 `cuModuleLoadData` / `hipModuleLoadData`
  直接加载；OpenCL/Vulkan 后端内置源码复用内部 GEMV DSL。找不到 nvcc/hipcc 时回退
  后端自有 DSL 源码的运行时编译路径。
- **内核几何**：每 wave 处理 4 行输出（batch 为 2 行），lane 负责 K 维 8 元素分块，
  x 的 8 元素块只加载一次被多行共享；wave 内 shuffle 归约、无共享内存与块屏障。
  v1.10.0 的 Q8_PACKED 静态内核每 wavefront 处理 RQ=2/1 行、持久 grid 上限 512、
  `uint4` 权重加载；HIPRTC/NVRTC 回退 DSL 仍是每 block 一行（`grid=N`）。
  权重统一线性化 `w = A*q + C`，K 末尾不足 8 元素由 lane 0 标量解码补齐。
- **原语清理**：删除全部 `k_gemv_*` / `*_batch` 公共宏、`ace_launch_gemv_*` 与
  `ace_cpu_gemv*`；core 不再持有任何内置内核计算源码。`ACE_GEMV_Q8_BLOCK` /
  `ACE_GEMV_Q4K_BLOCK` 等几何常量一并移除，调用方无需自行配置启动网格。
- **健壮性修复**：
  - HIP hipRTC 头文件缺少 `unsigned int*` 的 `__ldcg` 重载，`_ACEG_LDCG` 改为直接
    解引用，`GEMV_Q4K/Q5K/Q6K_Test` 在 HIP 上转通过；
  - Q6_K 块长 210 字节，末尾缩放字节按 32 位字读取会越过缓冲区逻辑长度 2 字节，
    Vulkan robust buffer access 会读成 0（NVIDIA/llvmpipe 失败）；Vulkan/OpenCL
    缓冲区分配改为 16 字节对齐多分配并清零尾部后五端一致通过；
  - OpenCL/Vulkan 参数绑定时，非 Q8_PACKED 的空 `sc` 以权重缓冲区占位。
- **验证**：`test_gemv_q4k/q5k/q6k/q4_0/q8_0/q8` 各 24/24 通过（8 设备 × 3 dtype），
  Q4_K 测试同时覆盖 `ACE_INVOKE` 路径与 `M=1/2/4/8` batch；`ctest` 18/20，仅剩既有
  `LLM_Kernel_Test`、`GEMM_GROUPED_Test` 失败。`ACE_DEBUG_KERNEL=1` 确认 CUDA/HIP
  builtin 不再触发 NVRTC/HIPRTC。`bench_gemv_q4k HIP`（N=4096/8192, K=4096, M=1）
  151~206 GB/s，`bench_gemv_q8 HIP` 86~101 GB/s；本机 CUDA 单次调用同步开销约 2 ms
  （GDN 旧路径同样如此），不代表内核本身吞吐。

## 3.9 内置注意力 `builtin_attention`、HIP INT8 sdot4 与 Vulkan 翻译器修复（v1.8.3）

**内置注意力 `builtin_attention`**（Qwen4 decode/prefill 热点，语义与 §4.3 的
`llm_attention_gqa_i8` 完全一致）：

```cpp
ace_builtin_attention(dev, dtype, M, N, H, Hkv, D, scale, causal, winsz,
                      Q, Kq, Vq, Ksc, Vsc, O);
// 或 ACE_INVOKE(dev, builtin_attention, dtype, (size_t)M * H,
//               M, N, H, Hkv, D, scale, causal, winsz,
//               Q, Kq, Vq, Ksc, Vsc, O);
```

- 参数 ABI：`(int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
  T* Q, signed char* Kq, signed char* Vq, float* Ksc, float* Vsc, T* O)`；`D <= 128`。
- CUDA/HIP 静态编译路径（`src/attention_device.h` + `cuda_builtin_attention.cu` /
  `hip_builtin_attention.cpp`）：一个 block 负责一个 `(m, h)`，block=1024 线程；
  每个 wave 以 stride=nwarps 遍历可见 KV，lane 负责 D 维 `lane + j*ws`（最多 4 个分量），
  score 用 `shfl_xor` 归约、寄存器内 online softmax、循环结束后跨 wave 共享内存合并
  （`sh_acc[4096]`/`sh_mx[32]`/`sh_den[32]`）。nvcc fatbin / hipcc hsaco 嵌入后端库，
  运行时直接加载，不经过 NVRTC/HIPRTC；无 nvcc/hipcc 时回退后端自有源码（一工作项一
  `(m,h)`）。
- CPU：`cpu_builtin_kernels.c` 等价模拟；OpenCL/Vulkan：后端内置自包含源码。
- 基准 `bench_attention`（H=16 Hkv=4 D=128）：

| 设备 / 场景 | legacy | builtin | 加速 |
|-------------|--------|---------|------|
| HIP decode (M=1,N=2048) | 92.3 ms | 0.270 ms | ~342x |
| HIP prefill (M=128,N=2048) | 118.2 ms | 4.50 ms | ~26x |
| HIP window (M=1,N=4096,winsz=512) | 23.1 ms | 0.079 ms | ~292x |
| CUDA decode (M=1,N=2048) | 34.3 ms | ~0.9–1.9 ms* | ~20–35x |
| CUDA prefill (M=128,N=2048) | 43.5 ms | 8.39 ms | ~5.2x |

\* 本机 CUDA 单次调用同步开销约 2 ms 且波动大（见 §3.8 注），不代表内核吞吐。
block 从 256 提升到 1024 后 HIP decode 0.99→0.27 ms（3.7x）；decode 仍受 head 数少
（grid=M*H）限制，下一步可做 split-KV 多 block 归约。

**HIP INT8 GEMM `sdot4`**（`ACE_GEMM_DSL_HIP_I8`，`src/ace_gemm_dsl.h`）：
gfx906/908/90a/90c 用 `__builtin_amdgcn_sdot4(a, b, c, false)`，其余架构标量 4 字节
乘加回退；`ACE_DISABLE_DP4A=1` 强制回退通用路径便于 A/B。`bench_gemm HIP` I8→F32：
512×2048×1024 tb=0 3956→5977.87 GFLOPS（+51%）；512×4096×4096 tb=1
3738→3514.75 GFLOPS（大 K 略低，寄存器/占用率待调）。

**Vulkan 翻译器修复**（`src/vulkan/vulkan_type_utils.c`）：
- `vk_param_extensions()` 按参数 glsl_type 补齐 int8/uint8/int16/uint16/int64/uint64/
  fp16/double 所需 GLSL 扩展，修复 FLOAT32 输出时 `signed char*` 参数编译失败；
- `vk_rewrite_bool_conditions()` 把 `if`/`while`/`&&`/`||`/`!` 中的裸数值标量参数改写为
  `!= 0` / `!= 0.0` 比较，修复 `causal && hi > cur + 1` 的 `int && bool` 编译失败。

**MoE 分组 GEMM 变量遮蔽修复**：`k_gemm_grouped` 的专家索引 `_acege` 与
`k_gemm_tile_off` 装载循环变量 `_acege` 同名，GLSL 宏展开后被遮蔽导致权重偏移错误
（Vulkan got 38 expected 4）；GLSL / C / OpenCL 三处统一改名为 `_acegExp` / `_acegx`。

**验证**：`ctest` 20/20 全部通过（`LLM_Kernel_Test` 24/24、`GEMM_GROUPED_Test` 24/24
由失败转通过）；`LLM_Kernel_Test` 新增 `builtin_attention` 覆盖（decode/prefill/window、
D=16/64/128、inline 封装与 `ACE_INVOKE` × 8 设备 × 3 dtype）；`ACE_DEBUG_KERNEL=1`
确认 CUDA/HIP 走静态内核。

## 4. 建议的下一步顺序

1. **量化家族补齐**：IQ4_XS/Q3_K/Q2_K 的反量化点积；Vulkan GLSL 同步 8 元素分块与
   子组归约（当前量化 GEMV 已统一为 `builtin_gemv`，见 §3.8）；MoE 分组 GEMM。
2. **INT8/MoE 分组 GEMM**：CUDA `dp4a`、HIP `sdot4`（v1.8.3）与 `k_gemm_grouped`
   （专家偏移/变长 M）已完成；v1.8.5 补齐 Q8_PACKED 缩放/反量化 `builtin_gemm_i8` 与
   MoE 辅助链，v1.8.6 新增按 tile 动态调度的 `builtin_moe_gemm_i8`（权重按专家分片）
   与量化激活 `builtin_gemm_i8_a8`（CUDA `dp4a` / HIP `sdot4`）。后续可做：分组 Q8
   激活变体、更大的 tile/共享内存复用、大 K 形状 `sdot4` 调优，并评估 CUDA INT8
   Tensor Core / `mma` 与 W4A16 分组路径。
3. **注意力模板**：✅ 已提供可移植 attention 家族（v1.5/v1.6）与内置内核
   `builtin_attention`（v1.8.3，§3.9，CUDA/HIP 静态编译、block=1024 wave 级 KV 并行）：
   单份 `ACE_KERNEL` 源码：
   - `llm_attention`（v1.5）：基础 decode attention，在线（flash-style）softmax 免存
     逐 token score 数组；一个 work-item 处理一个 (query, head)。
   - `llm_attention_gqa_i8`（v1.6，QSA-like）：**GQA**（H 个 query head 共享 Hkv 个 KV
     head，组映射 `h/(H/Hkv)`）+ **int8 K/V cache**（`signed char` 权重 + per-(token,head)
     float scale，内核内反量化 `k=Kq*Ksc`）+ **causal / sliding-window mask**。
     一个 work-item 流式遍历可见 KV，在线 softmax 数值稳定。覆盖 decode(M=1)、
     prefill(M=N,causal)、sliding-window 三种场景。
   - `llm_rope`（v1.6）：Qwen interleaved（mode=0，相邻维度配对）与 LLaMA half-split
     （mode=1）旋转位置编码，cos/sin 表 host 预算。
   三者均 CPU/CUDA/OpenCL × FLOAT32/FLOAT16/BFLOAT16 全通过。
   待续：decode split-KV 多 block 归约、长 prefill 分块、KV fp8、query swizzle。
4. **运行时**：stream/event 异步 launch、graph、P2P 与外部 BLAS 解表接入。
5. **GDN 性能深化**：✅ 已提供 delta-rule step / conv / L2 norm（§3.5），重度 step 已
   统一为内置内核 `builtin_gdn_step`（§3.7）。继续做 chunked scan（WY 表示 + cumsum
   分块递推，切碎长 prefill 的 token 串行链）、ab gate 与 out_norm 融合、
   launch bounds/寄存器上限与 wave32/64 自适应。
6. **每内核编译控制**：launch bounds/寄存器上限，避免 GDN 类内核 spill。

## 3.10 内置内核异步/流、decode split-KV 与 MoE 路由 `builtin_topk_softmax`（v1.8.4）

**异步执行与 stream**：后端内置启动回调签名扩展为 `(dev, dtype, cfg, args, sizes,
nargs, void* stream)`；`stream == NULL` 为同步语义，非空为后端原生流句柄（CUstream /
hipStream_t / cl_command_queue / Vulkan stream / CPU 忽略）。`ace_kernel_invoke_async`
先尝试 builtin 分发，否则走后端 `kernel_launch_async`；新增 `ACE_INVOKE_ASYNC(dev,
kernel_name, dtype, n, stream, ...)` 与 5 个 `ace_builtin_*_async` inline 封装。
CUDA/HIP 非空 stream 时直接入队不等待（调用方 `ace_stream_sync` 同步），OpenCL 入队到
流队列不 `clFinish`，Vulkan 先等待流内先前工作再同步提交以保持顺序，CPU 同步执行。

**decode split-KV 注意力**：CUDA/HIP 静态路径在 `M*H < 64 && N >= 256` 时启用，
每片 256 token、最多 16 片：`builtin_attention_split_{f32,f16,bf16}` 以 grid
`(M*H, nsplit)` 计算每片可见 KV 的部分 `(max, den, acc[D])` 写入 scratch，
`builtin_attention_combine_{f32,f16,bf16}` 以 grid `M*H` 合并输出；scratch 按设备
按需分配缓存，分配失败自动回退单 pass。`bench_attention HIP` decode FLOAT32
0.270→0.094 ms（约 2.9x），prefill/window 不变；`LLM_Kernel_Test` 新增 N=512/1024
长序列 decode 用例。

**MoE 路由 `builtin_topk_softmax`**：

```cpp
ace_builtin_topk_softmax(dev, T, E, K, normalize, logits, idx, weights);
// 或 ACE_INVOKE(dev, builtin_topk_softmax, ACE_DTYPE_FLOAT32, (size_t)T,
//               T, E, K, normalize, logits, idx, weights);
```

- ABI：`(int T, int E, int K, int normalize, float* logits, int* idx, float* weights)`；
  `logits[T, E]`（float）→ `idx[T, K]`（int）+ `weights[T, K]`（float）。
- 语义：每 token 对 E 个 logits 做数值稳定 softmax；取 top-K（分数降序，同分时较小
  专家下标优先）；`normalize != 0` 时在 top-K 内重新归一化使权重和为 1。
- CUDA/HIP：`src/moe_device.h` 共享设备实现，一 block 一 token、block=128，
  块内 max/sum 归约 + K 轮块内 argmax（排除已选 `(value, index)`）；构建期 nvcc
  fatbin / hipcc hsaco 嵌入后端库，无编译器时回退后端自有源码。
- CPU：`cpu_builtin_kernels.c` 等价模拟；OpenCL/Vulkan：自包含源码（一工作项一
  token，`def.id = -2006 / -3006`）。
- 验证：`MoE_TopK_Test` 覆盖 `(T,E,K)` = (1,8,1)/(4,16,4)/(8,64,8)/(3,256,32)、
  normalize 0/1、tie（含全同分 token）、K==E 与 `ACE_INVOKE` 路径，8 设备共 64/64；
  `Async_Stream_Test` 在 stream 上异步提交 topk/gemv/attention 并校验，8/8。

**Vulkan 流销毁修复**：`vk_stream_destroy` 原先无条件 `vkWaitForFences`，流上从未
提交过工作时 fence 未触发会永久阻塞；改为仅 `in_use` 时等待。

## 3.11 MoE 辅助内核与 INT8 GEMM 内置化（v1.8.5）

为覆盖 MoE 层除 top-k 路由外的设备侧计算链（重排、专家 tile 分配、gather/combine 与
INT8 量化矩阵乘），新增 5 个内置内核，均要求**所有后端实现**（core 仅保存名称表，
缺失实现返回 `ACE_ERROR_BACKEND`，不隐式回退 JIT）。

**MoE 路由重排与 tile 分配**：

```cpp
ace_builtin_moe_route(dev, T, K, E, idx, offsets, slot_map);
ace_builtin_moe_tile_alloc(dev, E, TM, offsets, tile_expert, tile_row0, num_tiles);
```

- `builtin_moe_route` ABI `(int T, int K, int E, int* idx, int* offsets, int* slot_map)`：
  `idx[T*K]` → `offsets[E+1]`（专家分组前缀和，`offsets[0]=0, offsets[E]=T*K`）与
  `slot_map[T*K]`（组内按 (t,k) 扫描顺序确定槽位，跨后端结果一致）。CUDA/HIP 静态
  编译为单 block 实现（E≤1024 用共享内存计数 + 并行写槽位，更大 E 串行回退）。
- `builtin_moe_tile_alloc` ABI `(int E, int TM, int* offsets, int* tile_expert,
  int* tile_row0, int* num_tiles)`：对专家 `e` 的 `n_e = offsets[e+1]-offsets[e]` 个
  槽位分配 `ceil(n_e/TM)` 个 tile，按专家顺序写 `tile_expert`/`tile_row0`，总数写入
  `num_tiles[0]`（输出容量由调用方保证 ≥ `E + T*K/TM`）。

**gather / combine（支持 FLOAT32/FLOAT16/BFLOAT16）**：

```cpp
ace_builtin_moe_gather(dev, dtype, T, K, D, x, slot_map, weights, sorted_x, sorted_weights);
ace_builtin_moe_combine(dev, dtype, T, K, D, sorted_y, slot_map, weights, out);
```

- `gather` ABI `(T, K, D, x, slot_map, weights, sorted_x, sorted_weights)`：
  `slot = slot_map[t*K+k]`，`sorted_x[slot,:] = x[t,:]`，`sorted_weights[slot] =
  weights[t*K+k]`；CUDA/HIP 静态编译 grid=T*K、block=128 按 D 维并行复制。
- `combine` ABI `(T, K, D, sorted_y, slot_map, weights, out)`：
  `out[t,d] = sum_k weights[t*K+k] * sorted_y[slot_map[t*K+k], d]`；CUDA/HIP 静态编译
  grid-stride 每线程一个输出元素。

**INT8 GEMM `builtin_gemm_i8`**（v1.8.7 起统一为通用入口 `builtin_gemm`，见 §3.13）：

```cpp
ace_builtin_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_T,
                 M, N, K, x, nullptr, w, sc, y);
```

- ABI `(int M, int N, int K, T* x, unsigned int* w, float* sc, T* y)`；权重为 Q8_PACKED
  布局（每行 `kw=(K+3)/4` 个 `unsigned int`，每字 4 个 int8，小端；缩放 `sc[N, scw]`，
  `scw=(K+31)/32`，每 32 个 K 元素一个 float 缩放）；`y[M,N] = x * dequant(w)^T`。
- CUDA/HIP 静态编译：BM=4、block=128，每线程负责输出列 `n` 与 4 个 token 行，按 32
  元素缩放块解码权重 `(float)q * s` 后复用于 4 行（decode/small-batch 友好）。
- CPU 等价模拟；OpenCL/Vulkan 自包含源码（一工作项一个输出元素，按 K 循环反量化）。

**缓存键修复**：OpenCL/Vulkan 新增内核最初复用了已有内置内核的 `def.id`，导致缓存键
相同、后续内核命中错误已编译产物（表现为 `tile_alloc` 返回 `ACE_ERROR_LAUNCH` 或
`num_tiles` 未写入）。修复方式：`ace_kernel_cache_key` 将内核名称哈希并入键；
OpenCL/Vulkan 新内核分配唯一 id（-2007..-2011 / -3007..-3011）；Vulkan 缓存上限提升
至 256，GLSL 调试输出改为 `ACE_DEBUG_KERNEL=1` 控制。

**验证**：新增 `MoE_Ops_Test`，覆盖 route+tile_alloc 6 组形状、gather+combine 8 组
（含 FLOAT16/BFLOAT16 与 D=7 非对齐）、gemm_i8 10 组（M=1..8、N=7..129、K=32..96）、
`topk_softmax → route → gather → combine` 端到端（专家恒等时输出等于输入）与异步流
提交，共 208/208；全量 `ctest` 23/23 通过。

## 3.13 通用 GEMM 入口与格式参数化（v1.8.7）

v1.8.6 的 `builtin_gemm_i8` / `builtin_gemm_i8_a8` / `builtin_moe_gemm_i8` 把
数据格式写进了内核名，后续每增加一种权重/激活格式就要再派生一个内核名，
与 `builtin_gemv` 的统一入口原则不一致。v1.8.7 收敛为两个通用入口：

- `builtin_gemm`：权重格式由 `fmt`（`ace_dtype_t`，当前支持
  `ACE_DTYPE_Q8_PACKED`）选择，激活格式由 `afmt`（`ace_act_fmt_t`）选择：
  `ACE_ACT_FMT_T`（类型 T 激活，`xsc` 忽略）或 `ACE_ACT_FMT_INT8`（int8
  量化激活 + 每 32 K 元素 float 缩放 `xsc`）。
- `builtin_moe_gemm`：在分组/变长 tile 调度上同样支持 `fmt` 与
  `afmt`（T 激活或 int8 量化激活），权重按专家分片堆叠 `[E,N,kw]`/`[E,N,scw]`。

```cpp
/* T 激活 × Q8_PACKED 权重 */
ace_builtin_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_T,
                 M, N, K, x, nullptr, w, sc, y);
/* int8 量化激活 × Q8_PACKED 权重 */
ace_builtin_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_INT8,
                 M, N, K, xq, xsc, w, sc, y);
/* MoE 分组变长（T 激活 / int8 量化激活） */
ace_builtin_moe_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_T,
                     E, N, K, TM, cap, tile_expert, tile_row0, offsets,
                     num_tiles, sorted_x, nullptr, w, sc, sorted_y);
ace_builtin_moe_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_INT8,
                     E, N, K, TM, cap, tile_expert, tile_row0, offsets,
                     num_tiles, sorted_xq, sorted_xsc, w, sc, sorted_y);
```

内核 ABI 在标量参数后传入同一激活缓冲的两种视图（`T* x` 与
`signed char* xq`，按 `afmt` 选用其一），因此各后端无需为不同格式维护
独立内核入口；CUDA/HIP 静态内核在 `ace_gemm_body` / `ace_moe_gemm_body`
内部分发，OpenCL/Vulkan/CPU 在自包含源码/模拟实现中按 `fmt`/`afmt` 分支。
Vulkan 翻译器参数解析上限相应从 16 提升到 24。

**验证**：`MoE_Ops_Test` 336/336（新增 `moe_gemm_a8` 5 组形状覆盖 F32/F16/BF16
与非对齐 K/N）、`LLM_Ops_Test` 48/48、全量 `ctest` 24/24 通过。

## 3.14 MoE GEMM afmt=T 路径 dp4a/sdot4 加速与基准测量（v1.8.8）

v1.8.7 的 `builtin_moe_gemm` afmt=T 路径是逐元素浮点乘加（激活反量化为
float 后与解包权重逐元素相乘），而权重本身即 int8 量化。v1.8.8 把该路径
改为与 afmt=INT8 路径相同的整数点积语义：

- **激活量化语义**：T 激活在每个 32 元素缩放块内做对称 int8 量化
  （块内 amax/127 动态缩放，round-to-nearest，饱和 [-127,127]，与
  `ace_llm_quantize_q8` 同语义），量化后与解包权重 int8 用 dp4a/sdot4
  做 int32 点积，块末统一乘 (块缩放 x 权重缩放) 转 float 累加。
  权重不变化，激活量化误差与 MoE int8 推理一致。
- **五端一致**：CUDA/HIP 静态内核（`moe_device.h` 的
  `ace_moe_gemm_i8_body`，BM=4 行复用权重解码 + `__dp4a`/`sdot4`）；
  OpenCL/Vulkan 回退源码与 CPU 模拟实现采用逐位相同的量化语义；
  测试主机参考同步为相同语义（`test_moe_ops.c` 同步/异步用例、
  `test_llm_ops.c` 的 e2e 参考 `host_matvec_q8`）。
- **基准工具** `tests/bench_moe_gemm.c`（`build/bin/bench_moe_gemm
  [设备名]`，手动运行不占 ctest）：MoE grouped GEMM decode 形状
  （E=64, N=768, K=2048, rows=32）与 prefill 形状（E=64, N=2048,
  K=768, rows=2048）各测 afmt=T/I8，另测 `ace_llm_moe_ffn_i8` 全链路
  （Qwen4 类形状 E=64, H=2048, I=768, K_top=4，T=8/512），输出 ms 与
  有效 TFLOPS。
- **实测（RTX A3000 Laptop, CUDA）**：prefill 形状 afmt=I8 约
  10.2~10.5 ms（0.61~0.64 TFLOPS）；afmt=T 路径在本机静态内核上约
  148 ms（0.04 TFLOPS）。gfx906（HIP）afmt=I8 14.6 ms（0.44
  TFLOPS）vs afmt=T 60.7 ms（0.11 TFLOPS）。afmt=T 路径的进一步
  提速（共享内存 staging、更大 BM）列为 v1.8.9 方向；当前 afmt=T
  的正确性语义已与 afmt=INT8 路径收敛，为后续纯性能优化铺平道路。

**验证**：`MoE_Ops_Test` 336/336、`LLM_Ops_Test` 48/48、全量 `ctest`
24/24 通过（五端）。

## 3.15 MoE GEMM afmt=T 共享内存 staging 与 CPU OpenMP 并行（v1.8.9）

v1.8.8 的 afmt=T 路径虽然改用了整数点积，但 CUDA/HIP 静态内核中 128 个
列线程仍各自冗余量化同一批 TM 行（量化开销 O(TM·K)/线程），decode 形状
实测仅 0.04 TFLOPS。v1.8.9 做两项优化：

- **共享内存分块 staging（CUDA/HIP 静态内核，`moe_device.h`）**：
  每个 32 元素缩放块由 block 内前 BM=4 个线程分摊量化——线程 `rr` 负责
  行 `rr` 的 amax/127 对称量化，int8 值与块缩放写入共享内存
  `sx_q[BM*32]` / `sx_s[BM]`；`__syncthreads` 后所有 128 个列线程读取
  共享量化激活与自己列的权重字做 dp4a/sdot4 点积。量化开销降为
  O(TM·K/128)/线程。行组循环 `rb += BM` 支持任意 TM；共享内存大小固定，
  与 TM/scw 无关。启用条件同时覆盖 CUDA（`__CUDA_ARCH__ >= 300`）与 HIP
  （`__HIP_DEVICE_COMPILE__`），HIP gfx906 静态内核实际走 `sdot4` 加速。
  - **尾块协作缺口修复**：N 非 128 倍数时最后一个 block 的有效线程数
    `active = min(128, N - blockIdx.x*128)` 可能小于 BM（极端情况为 1），
    提前 return 的线程不参与 `__syncthreads`，导致协作量化不完整、部分行
    输出为 0。修复：量化单元按 `active` 分摊（`for (rr = tid; rr < BM;
    rr += active)`），确保任意启动几何下结果正确。该 bug 由
    `MoE_Ops_Test` 的 N=129 非对齐用例捕获。
- **CPU 后端内置内核 OpenMP 并行化（`cpu_builtin_kernels.c`）**：
  v1.8.8 及之前 CPU 内置内核全部为纯串行循环，绕过了 `cpu_dispatch.c`
  已有的 OpenMP 路径。为 `builtin_moe_gemm`（tile）、`builtin_gemm`（M）、
  `builtin_topk_softmax`（T）、`builtin_gemv` / `builtin_gemv_batch`（N）、
  `builtin_attention`（M）、`builtin_moe_gather`（pos）、`builtin_moe_combine`
  （T）的外层无竞争循环加 `#pragma omp parallel for schedule(static)`
  （受 `ACE_CPU_USE_OPENMP` 守卫）。
- **实测**（`bin/bench_moe_gemm`）：
  - CUDA decode 形状（K=2048, rows=32）afmt=T：≈148 ms → ≈0.69 ms
    （**≈215×**，0.15 TFLOPS）；prefill 形状（K=768, rows=2048）afmt=T：
    ≈148 ms → ≈9.1 ms（**≈16×**，0.71 TFLOPS，与 afmt=I8 的 0.60 持平略优）。
  - HIP（gfx906）decode 形状（K=2048, rows=32）afmt=T：60.7 ms → ≈3.06 ms
    （**≈20×**，0.03 TFLOPS）；prefill 形状（K=768, rows=2048）afmt=T：
    ≈148 ms → ≈10.35 ms（**≈14×**，0.62 TFLOPS，优于同形状 afmt=I8 的
    0.44 TFLOPS）。
  - CPU prefill afmt=T：≈5942 ms → ≈442 ms（≈13×）；decode afmt=T：
    ≈92 ms → ≈10 ms（≈9×）。
- **Vulkan 翻译器修复**：`rewrite_c_casts` 在类型名与操作数间补空格
  （`(int)expr` → `int (expr)`，避免 `intexpr` 被解析为标识符）；记录
  shaderc/spirv-cross 不支持 main 内 `shared` 声明的工具链限制。

**验证**：`MoE_Ops_Test` 336/336、`LLM_Ops_Test` 48/48、全量 `ctest`
24/24 通过（五端）。

## 3.12 MoE 分组 GEMM、量化激活 GEMM 与可复用 LLM 算子头文件（v1.8.6）

**MoE 分组/变长 INT8 GEMM `builtin_moe_gemm_i8`**（v1.8.7 起统一为
`builtin_moe_gemm`，见 §3.13）：

```cpp
ace_builtin_moe_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_T,
                     E, N, K, TM, cap,
                     tile_expert, tile_row0, offsets, num_tiles,
                     sorted_x, nullptr, w, sc, sorted_y);
```

- ABI：`(int E, int N, int K, int TM, int cap, int* tile_expert, int* tile_row0,
  int* offsets, int* num_tiles, T* sorted_x, unsigned int* w, float* sc,
  T* sorted_y)`；tile 列表由 `builtin_moe_tile_alloc` 生成，`num_tiles[0]` 为有效
  tile 数，`cap` 为启动网格容量（kernel 对 `tile >= num_tiles[0]` 直接返回）。
  tile t 处理专家 `e = tile_expert[t]` 的槽位行 `[row0, min(row0+TM, offsets[e+1]))`。
- 权重按专家分片堆叠：`w` 为 `[E, N, kw]` 打包 int8（`kw=(K+3)/4`），`sc` 为
  `[E, N, scw]`（`scw=(K+31)/32`，每 32 个 K 元素一个 float 缩放）。
- CUDA/HIP 静态编译：block=128，每线程负责输出列 n，tile 内按 BM=4 行一组复用
  权重解码，grid=(ceil(N/128), cap)；OpenCL/Vulkan 自包含源码（一工作项一个
  (tile, n)，循环 tile 内行）；CPU 等价模拟。

**量化激活 INT8 GEMM `builtin_gemm_i8_a8`（dp4a / sdot4）**（v1.8.7 起统一为
`builtin_gemm` 的 `afmt=ACE_ACT_FMT_INT8`，见 §3.13）：

```cpp
ace_builtin_gemm(dev, dtype, ACE_DTYPE_Q8_PACKED, ACE_ACT_FMT_INT8,
                 M, N, K, xq, xsc, w, sc, y);
```

- ABI：`(int M, int N, int K, const signed char* xq, const float* xsc,
  const unsigned int* w, const float* sc, T* y)`；`xq[M,K]` 为 int8 激活，
  `xsc[M, scw]` 为每 32 个 K 元素一个 float 缩放；`w`/`sc` 与 `afmt=T`
  路径布局相同。`y[m,n] = sum_k xq[m,k] * dequant(w[n,k]) * xsc[m,k/32]`。
- 每个 32 元素块内：CUDA sm_61+ 用 `__dp4a`、HIP gfx906/908/90a/90c 用
  `__builtin_amdgcn_sdot4` 一次完成 4 组 int8 点积并累加到 int32，块末统一乘
  `xsc * sc` 转 float；其余架构回退 4 次标量乘加（结果一致）；OpenCL/Vulkan/CPU
  按等价 int32 块累加实现。配合 `ace_llm_quantize_q8` 可完成端到端 Q8 推理路径。

**可复用 LLM 算子头文件 `include/ace_llm.h`**：

- 可移植 DSL 内核（`ACE_KERNEL`，一份源码五端通用）与 host 内联封装：
  - `ace_llm_rmsnorm(dev, dtype, rows, dim, eps, x, weight, out)`
  - `ace_llm_residual_add(dev, dtype, n, a, b, out)`
  - `ace_llm_swiglu(dev, dtype, n, gate, up, out)`
  - `ace_llm_softmax(dev, dtype, rows, dim, x, out)`
  - `ace_llm_rope(dev, dtype, rows, D, mode, x, costab, sintab, y)`
    （mode 0 交错对 / mode 1 半切分，cos/sin 表 `[rows, D/2]`）
  - `ace_llm_embedding(dev, dtype, n_tokens, dim, tokens, table, out)`
  - `ace_llm_quantize_q8(dev, dtype, rows, K, x, xq, xsc)`：每 32 个 K 元素对称
    int8 量化（`scale = amax/127`），输出可直接送入 `builtin_gemm`（afmt=INT8）
  - `ace_llm_kv_quantize(dev, dtype, N, H, D, K, V, Kq, Vq, Ksc, Vsc)`：按
    `(token, head)` 对称 int8 量化 KV cache，输出布局供 `builtin_attention`
- 组合封装 `ace_llm_moe_ffn_i8`：一次调用完成一个 MoE 层专家 FFN 前向：
  `topk_softmax → route → tile_alloc → gather → gate/up 分组 INT8 GEMM →
  SwiGLU → down 分组 INT8 GEMM → combine`，权重布局
  `gate/up: [E,I,kwH] / [E,I,scwH]`，`down: [E,H,kwI] / [E,H,scwI]`；中间工作区
  由函数内部分配并释放（高吞吐场景可复用下层 builtin 自行预分配）。

**Vulkan 翻译器与后端**：`rewrite_c_casts` 新增多词 C 强转识别
`(signed char)` → `int8_t(...)`、`(unsigned char)` → `uint8_t(...)`；Vulkan 内核
缓冲参数上限从 8 提升到 12（分组 GEMM 需 8 个缓冲）。

**验证**：`MoE_Ops_Test` 扩展至 296/296（新增 `moe_gemm_i8` 5 组形状含非对齐
N/K 与 F16/BF16、`gemm_i8_a8` 5 组形状、异步流用例）；新增 `LLM_Ops_Test`
48/48（全部算子 + `ace_llm_moe_ffn_i8` 端到端）；全量 `ctest` 24/24 通过。

## 3.16 2026-12-22 调优：MoE 分组 GEMM 11.9×、注意力块结构差距定位

本轮针对 MoE 分组 GEMM 的访存根因（每 lane 每次只取 32 字节权重、每 4 行重读、
36 KB LDS 限制到 1 block/CU）做了三项改造，并对注意力做了构建修复与 4 路展开。
实测（MI50）：MoE prefill 28.62 ms / 0.30 TFLOPS → **2.41 ms / 3.56 TFLOPS**，
MoE decode 2.01 → **0.40 ms**，afmt=INT8 0.56 → **5.47 TFLOPS**，
MoE ffn 全链路 T=512 FP16 11.03 → **7.27 ms**；注意力 prefill 13.37 → 12.30 ms。
同时修掉 `attention_device.h` 的变量长度数组（CUDA 后端构建失败）与 MoE 通用路径
尾部权重下标 bug（此前两条 CUDA 用例失败的根因）。

逐热点 roofline、与 Strata 的分层对比、以及下一轮 P0（GQA head 合并、decode MoE
单行内核、rocBLAS 互操作）见 [Qwen4 性能差距与 roofline 分析](QWEN4_ROOFLINE_2026-12.md)。

## 3.17 GDN step 内核重写与多 token 扫描 `builtin_gdn_scan`（2026-12-22）

GDN 约占 prefill 27%，每 token 一次状态更新，是本轮第一优先。原来 Qwen4 形状
（S=128，h_k=16，h_v=32）的 `builtin_gdn_step` 在 MI50 上内核本体 19.2 us，只跑到
152 GB/s，而 state 只要读一遍写一遍（4 MB）。

**三个可复现的结论（都在 MI50 gfx906、`bench_gdn_step HIP`、rocprofv3 内核中位数下测）**：

1. **同形状纯拷贝地板**：读 2 MB 写 2 MB 的 grid-stride 拷贝 7.0 us（约 600 GB/s）。
   所以 19.2 us 里的差距不是"没有带宽可用"，而是内核形态问题。
2. **向量化不是关键**：同一几何下 float4 与标量访存几乎同速（582 vs 584 GB/s）。
   先把 state 改成 float4（每线程 8 行 x 4 列）只把 19.2 降到 11.8 us。
3. **块内 barrier 才是**：11.8 us 里有约 5 us 花在两次 `__syncthreads` 上——sk 与 o
   都要沿 i 归约全部 128 行，256 线程的 block 必须停下来等齐。改成**一个 wave 独吞
   整个列条**（16 列 x 128 行）后归约全落在 wave 内，`__shfl_xor(4/8/16/32)` 蝶形一次
   就让所有 lane 拿到总和，无共享内存、无 barrier：**19.2 → 8.5 us（2.26x）**，
   等效带宽 152 → 245 GB/s。

**多 token 扫描**：prefill 每个 token 都要把 4 MB state 读一遍写一遍，这 4 MB 本可以
按 token 摊薄。新增内置内核 `builtin_gdn_scan`（`include/ace.h` 有 inline 封装）：

```cpp
// 语义等于按 token 顺序调用 ace_builtin_gdn_step T 次，state 跨 token 共享
ace_builtin_gdn_scan(dev, dtype, S, h_k, h_v, pair_mode, T,
                     q, k, v, gate, beta, state, o);   // q/k (T,h_k,S), v/o (T,h_v,S)
```

数学顺序不变，收益只来自访存：state 列条常驻寄存器，整段只读一次写一次。因为一个
token 的依赖链（sk 归约 → d → 更新 → o 归约）是纯串行的，对下一个 token 的 k/q/v 做
乒乓双缓冲预取，把访存延迟藏进本 token 的计算。预取缓冲必须**交替写入两组寄存器**：
早期版本用"单缓冲 + 每轮结尾把预取值搬回工作缓冲"，那 12 次寄存器拷贝会打断调度，
同一几何下实测慢 1.8 倍（同一 TU 内两组内核对照）。

五端落地：HIP 在 S==128 且 wave64 时整段一次内核跑完；CPU / CUDA / OpenCL / Vulkan
用逐 token 等价实现（`ACE_BUILTIN_GDN_SCAN_SRC` 一条源码三端共用 + CPU 直接循环），
语义一致，只是没有跨 token 摊薄。

**实测（MI50，Qwen4 形状，`bench_gdn_step HIP`）**：

| 路径 | 每 token | 说明 |
| --- | --- | --- |
| `builtin_gdn_step` 逐 token | 17.3 us | 含每 token 一次调用的同步开销；内核本体 8.5 us |
| `builtin_gdn_scan` T=8 | 4.6 us | |
| `builtin_gdn_scan` T=32 | 2.2 us | |
| `builtin_gdn_scan` T=64 | 1.8 us（118 us/段） | **9.4x** |

128 token 的 prefill 段：1.09 ms（逐 token 内核本体）→ 0.13 ms。

**验证**：`test_llm_kernels` 新增 `run_gdn_scan`（S=128 快路径 + S=32 通用路径，
FLOAT32/FLOAT16/BFLOAT16），以 host 参考逐 token 递推比对 state 与 o；`ctest` 24/24、
`test_llm_kernels` 24/24 全绿。

**1.6 倍的"未解决项"已收口：是原型少写了 state 回写**。独立原型（`/tmp/gdnlab2/cmp9.cpp`）
只把 state 读进寄存器、整段算完不写回，于是那 2 MB 写根本没发生——它的 1.59 us/token
不能和库内带完整语义的 2.53 比。把原型补上 `sp[...] = s[r]` 之后两边立刻一致
（同一 harness：2.52 us/token）。教训写在这里：跨实现比对时先对齐语义再比数字。
此前排除的模板/常量/`__restrict__`/`(size_t)`/缓冲区/多架构 genco 全部是真排除，
差异只有一个来源。（顺带把 scan 拆成独立 TU + 独立 hsaco：结构更干净，
但实测无提速，2.45 vs 2.52 us/token，拆与不拆都在测量噪声内。）

**真正的瓶颈是占用率，不是带宽**。列宽 16（grid 只有 256 个 wave，60 CU 上 4.3 个/CU）
时每 chunk 只搬运 7 MB / 161 us ≈ 43 GB/s，远低于 600 GB/s 地板，说明访存延迟无处
隐藏。把列宽减半到 8 列（grid (h_v,16)，512 个 wave，每线程只持 4 行 state）：
**2.49 → 1.69 us/token（1.47x）**；列宽再减到 4（1024 个 wave）反而回升到 2.25，
因为归约多一级、每 token 的 shuffle 与索引开销占比上升。三种几何输出相对差 1.5e-6
（纯 float 重结合）。库内已改为列宽 8：**2.8 → 1.8 us/token**。

