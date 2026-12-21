# 可移植高性能 GEMM 设计与 Tensor Core / rocWMMA 实施路线

GEMM 是 LLM 推理最核心的算子（QKV 投影、输出投影、FFN gate/up/down、MoE 专家矩阵乘）。
目标：**使用端只写一份内核代码，不区分设备**，后端自动选择该设备最优的 GEMM 实现。

## 1. 使用端接口：语义化块级原语 `k_gemm_tile`

使用端调用 `ACE_KERNEL` 定义内核，内核体内调用 `k_gemm_tile`：

```cpp
ACE_KERNEL(my_gemm,
    void my_gemm(int M, int N, int K, T* A, T* B, T* C,
                 int lda, int ldb, int ldc, int tb) {
        k_gemm_tile(A, B, C, M, N, K, lda, ldb, ldc, tb);
    })
```

宿主机用 `ace_launch_gemm(M, N)` 生成启动配置（与后端无关）：

```c
ace_launch_config_t cfg = ace_launch_gemm(M, N);
ace_kernel_launch(dev, _ace_get_my_gemm(), dtype, &cfg, args, sizes, 10);
```

约定（`include/ace.h` 中 `ACE_GEMM_TILE_M/N/K`）：

| 项 | 值 |
|----|----|
| 输出块 BM×BN | 64×64 |
| K 方向分块 BK | 16 |
| 线程块 | (16,16,1)，BSIZE=256 |
| grid | `x = ceil(N/64)`，`y = ceil(M/64)` |
| 数据布局 | `C[M,N] = A[M,K] * B`；`tb=0` 时 `B[K,N]`，`tb!=0` 时 `B[N,K]^T` |
| 累加 | 内部 FP32 累加，写回时转换为 `T` |
| dtype | 与框架其它内核一致：FLOAT32 / FLOAT16 / BFLOAT16 / 整数 |

与 `k_reduce_sum`、`k_prefix_scan` 相同，`k_gemm_tile` 是**语义化原语**，不是预置内核：
内核的启动、参数、后续 epilogue（bias、激活、量化）都由使用端决定。

## 2. 后端实施策略

各后端在代码生成阶段决定生成哪一份 `k_gemm_tile` 宏体，使用端无感知：

| 后端 | 实现路径 | 说明 |
|------|----------|------|
| HIP | 共享内存分块 + 4×4 寄存器块 | 普通 dtype 用 FP32 累加 |
| HIP (FLOAT16) | 共享内存分块 + `amd_mixed_dot` | 生成 gfx906 `v_dot2_f32_f16` 指令，FP32 累加 |
| HIP (BFLOAT16) | 位搬运转换 | gfx906 无原生 BF16，用移位转换避免软件库转换 |
| CUDA | 共享内存分块 + 4×4 寄存器块 | `_Pragma("unroll 2")` 控制寄存器压力，避免 spill |
| OpenCL | 共享内存分块 + 4×4 寄存器块 | `__local` 在 kernel 最外层声明；`barrier(CLK_LOCAL_MEM_FENCE)` |
| Vulkan (GLSL) | 全局内存直接计算 | 正确性降级路径；GLSL 共享内存与波内原语尚未接入 |
| CPU | 模板成员函数，块级 OpenMP 协同 | 与 GPU 相同的分块语义，仅用于功能验证和小规模使用 |

关键实现细节：

1. **寄存器分块与溢出控制**：每线程 4×4 FP32 累加器（16 个），每 K 分块加载
   A/B 各 4 个元素到共享内存，K 内层循环使用 `_Pragma("unroll 2")`。完全展开
   16 步 K 循环会导致编译器把累加器溢出到 scratch（实测 BF16 下降约 5 倍）。
2. **共享内存 bank 冲突**：A 按 `[64][16]`、B 按 `[16][64]` 存放；B 转置布局
   的全局加载按 K 连续分配合并访问。
3. **gfx906 特化**：gfx906 没有 MFMA（CDNA 才有）也不被 rocWMMA 支持；其矩阵
   加速指令是 `v_dot2_f32_f16`（半精度点积、FP32 累加）和 `v_dot4_i32_i8`。
   FLOAT16 路径已使用 `v_dot2_f32_f16`。

## 3. 实测性能（AMD gfx906 / Radeon Graphics，HIP 后端）

环境：ROCm 9.0，hipRTC 9.0，`-O2`；`bench_gemm HIP`，512×2048×1024（`tb=0`）
与 512×4096×4096（`tb=1`，LLM 权重 `B[N,K]` 布局）：

| dtype | 512×2048×1024 | 512×4096×4096 |
|-------|---------------|----------------|
| FLOAT32 | 2958 GFLOPS | 3901 GFLOPS |
| FLOAT16（dot2） | 3813 GFLOPS | 4321 GFLOPS |
| BFLOAT16 | 3105 GFLOPS | 3732 GFLOPS |

同一台机器上的参考：M=512、N=4096、K=4096、`tb=1` 是典型的 LLM prompt 投影形状，
单块 64×64 的通用实现已达到约 3.7~4.3 TFLOPS。初始实现（无 unroll 控制、
无合并转置加载、BF16 走库转换）约 0.4~2.3 TFLOPS，说明这些优化是有效的。

进一步目标：通过更大线程块（如 8×4 / 8×8 分块配合寄存器预算控制）、双缓冲异步
加载、向量化全局访存把 FP16 推到 6~8 TFLOPS 以上。

## 4. Tensor Core / rocWMMA 如何接入（保持使用端不变）

原则：**指令选择完全在后端**。`k_gemm_tile` 的签名与语义不变，后端按
dtype + 架构能力生成不同实现；使用端不需要 `#ifdef`。

### 4.1 CUDA Tensor Core

- sm_70+：FP16 累加 FP32 使用 `wmma::mma_sync` / PTX `mma.sync`（`m16n8k16`），
  或 `ldmatrix` 从共享内存加载 fragment。
- sm_80+：BF16/TF32 使用 `mma.sync.aligned.m16n8k16`（BF16）与 TF32 路径。
- 接入方式：`cuda_type_utils.c` 在翻译时根据 `d->compute_major/minor` 和 dtype
  选择 GEMM 宏体；宏内部用 `__shared__` 装载 + `wmma` fragment + FP32 累加，
  输出写回 `T`。设备不支持时回退到当前 FMA 分块路径。
- 布局要求：WMMA 要求共享内存 A/B 满足 fragment 对齐（通常 16×16 块、行对齐），
  因此可以在共享内存装载阶段按 fragment 布局重排，使用端无感。

### 4.2 AMD MFMA / rocWMMA（gfx908+）

- gfx908/gfx90a/gfx940+/gfx11/gfx12 支持 MFMA 或 WMMA intrinsics。rocWMMA 是
  header-only 设备库，可在 hipRTC 中通过 `-I/opt/rocm/include` 包含
  `rocwmma/rocwmma.hpp`，在生成的 GEMM 宏里使用 `rocwmma::fragment`、
  `rocwmma::load_matrix_sync`、`rocwmma::mma_sync`。
- 后端探测：HIP 后端已有 `d->gcn_arch`，可判断是否 `gfx908+`；命中时生成
  rocWMMA/FMA 组合路径，否则回退当前 `v_dot2_f32_f16`（gfx906）或 FMA 路径。
- 限制：rocWMMA 不支持 gfx906，因此 gfx906 上不尝试包含 rocWMMA；gfx906 的
  FP16 加速已由 `v_dot2_f32_f16` 承担，INT8 量化可进一步接入 `v_dot4_i32_i8`。

### 4.3 与 `ace_compile_config_t` 的关系

`ace_compile_config_t.flags` 保留给显式覆盖（例如强制关闭 Tensor Core 以做数值
对比）。默认行为由后端自动选择，使用端无需设置。

## 5. 下一步性能与功能计划

1. **混合输出 dtype**：LLM 常用 BF16/FP16 输入 + FP32 输出（或 FP32 累加后写
   BF16 输出）。当前 `k_gemm_tile` 的累加是 FP32，但写回类型等于输入 `T`。
   计划在编译配置或参数中增加输出 dtype 描述，后端生成相应写回路径。
2. **INT8 / INT4 量化 GEMM**：在 HIP 上接入 `v_dot4_i32_i8`，并提供反量化
   加载辅助（`k_dequant_load` 风格的语义原语）。
3. **大 tile 与双缓冲**：使用动态共享内存/双缓冲隐藏全局访存延迟；用寄存器
   预算分析避免 spill（`-mllvm` 参数或编译配置逐步调优并用 benchmark 验证）。
4. **Epilogue 融合**：bias / SiLU / 量化写回通过语义化辅助函数在同一内核完成。
5. **分块原子/Stream-K**：覆盖 decode 阶段 M 很小的矩阵向量形状（GEMV），
   避免 64×64 块在 M=1 时浪费计算。
