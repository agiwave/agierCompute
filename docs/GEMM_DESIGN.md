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
| CUDA | 共享内存分块 + 4×4 寄存器块 | `_Pragma("unroll 2")` 控制寄存器压力，避免 spill；FLOAT32 及旧架构走此路径 |
| CUDA (FLOAT16, sm_70+) | `nvcuda::wmma` 16×16×16 Tensor Core | 内部 128×128 块、8 warp，每 warp 负责 32×64（2×4 fragment），FP32 累加，经 8KB 共享暂存区边界写回 |
| CUDA (BFLOAT16, sm_80+) | `nvcuda::wmma` 16×16×16 Tensor Core | 同上；sm_80 以下回退通用分块路径 |
| OpenCL | 共享内存分块 + 4×4 寄存器块 | `__local` 在 kernel 最外层声明；`barrier(CLK_LOCAL_MEM_FENCE)` |
| Vulkan (GLSL) | 共享内存分块 + 4×4 寄存器块 | 翻译器检测到 `k_gemm_tile(` 时注入 `shared T _acegAs[64*16]` / `_acegBs[16*72]`；`ace_barrier()` 同步 |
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

### 3.1 CUDA 实测性能（RTX A3000 Laptop，sm_86，CUDA 13.1 / NVRTC 13.1）

`bench_gemm CUDA`，相同形状（512×2048×1024 `tb=0` / 512×4096×4096 `tb=1`）：

| dtype | 512×2048×1024 | 512×4096×4096 | 路径 |
|-------|---------------|----------------|------|
| FLOAT32 | 715~914 GFLOPS | 1316~1533 GFLOPS | 通用共享内存分块 |
| FLOAT16 | 974~1415 GFLOPS | 4888~5610 GFLOPS | WMMA Tensor Core（128×128 内部块） |
| BFLOAT16 | 990~1773 GFLOPS | 4684~5612 GFLOPS | WMMA Tensor Core（128×128 内部块） |

注：测量时机器上另有 GPU 进程占用，数值会随 GPU 时钟和竞争波动，以上为多次采集范围。
WMMA 路径在 512×4096×4096 上达到约 4.7~5.6 TFLOPS（此前 64×64 内部块约 1.8~2.2）。
关键修复与优化：

1. 删除后端手动 `-D__CUDA_ARCH__=86`（应为 860，且 NVRTC 会按 `-arch=compute_86`
   自动定义正确值）；错误的宏值让 CUDA 头文件走入 sm_70 之前的模拟分支。
2. B 共享内存按 `stride=136` 填充（64×64 路径为 72），消除 `tb=1` 转置写共享内存时的
   16 路 bank 冲突。
3. 内部块扩大到 128×128：CUDA 后端启动 `k_gemm_tile` 内核时把 `ace_launch_gemm`
   给出的 64×64 网格 X/Y 各减半，使用端代码和启动代码都不变。
4. 每 warp 计算 2×4 个 fragment（8 个 FP32 累加 fragment），计算/访存比提高一倍。

下一步：继续尝试双缓冲异步加载、向量化共享内存装载与 TF32/PTX MMA 路径提升小形状与
Tensor Core 利用率。

### 3.2 Vulkan 实测性能（GLSL 共享内存分块路径）

`bench_gemm VULKAN`（同一台机器；NVIDIA Vulkan 驱动在此环境吞吐异常低，仅列出前两项）：

| 设备 | dtype | 512×2048×1024 tb=0 | 512×4096×4096 tb=1 |
|------|-------|--------------------|--------------------|
| AMD RADV VEGA20 (gfx906) | FLOAT32 | 1783 GFLOPS | 411 GFLOPS |
| AMD RADV VEGA20 (gfx906) | FLOAT16 | 479 GFLOPS | 324 GFLOPS |
| AMD RADV VEGA20 (gfx906) | BFLOAT16 | 474 GFLOPS | 287 GFLOPS |
| Intel ARL | FLOAT32 | 387 GFLOPS | 374 GFLOPS |
| Intel ARL | FLOAT16 | 153 GFLOPS | 155 GFLOPS |
| Intel ARL | BFLOAT16 | 95 GFLOPS | 95 GFLOPS |

## 4. Tensor Core / rocWMMA 如何接入（保持使用端不变）

原则：**指令选择完全在后端**。`k_gemm_tile` 的签名与语义不变，后端按
dtype + 架构能力生成不同实现；使用端不需要 `#ifdef`。

### 4.1 CUDA Tensor Core（已实现基础 WMMA 路径）

- 实现：`src/ace_gemm_dsl.h` 新增 `ACE_GEMM_DSL_CUDA_TC`，`src/cuda/cuda_type_utils.c`
  在翻译时根据后端设备 `dev->compute_major/minor` 与 dtype 自动选择：
  - FLOAT16 且 `compute_major >= 7`（sm_70+）使用 `nvcuda::wmma`（16×16×16）。
  - BFLOAT16 且 `compute_major >= 8`（sm_80+）使用 `nvcuda::wmma`（16×16×16）。
  - 其余情况回退到通用共享内存分块 + 4×4 寄存器块路径。
- 块内结构：内部使用 128×128 输出块、256 线程（8 warp）；A 共享内存按 `[128][16]`、
  B 按 `[16][136]`（行填充避免转置写 bank 冲突）装载，同时支持 `tb=0/1` 与边界补零；
  每 warp 负责 32 行 × 64 列区域（2×4 个 accumulator fragment）；累加器为 FP32，
  结束后逐个 fragment 写入每 warp 私有的 16×16 共享暂存区，做边界检查并转换为 `T` 写回。
  由于 `ace_launch_gemm(M,N)` 仍按 64×64 块给出网格，CUDA 后端在启动 Tensor Core
  内核时自动把网格 X/Y 各减半（`(g+1)/2`），用户无需修改启动代码。
- 布局：共享内存装载阶段按 fragment 布局重排，使用端完全无感；生成代码会
  自动包含 `#include <mma.h>`，NVRTC 已通过 `--include-path` 找到 CUDA 头文件。
- 后续可继续使用 PTX `mma.sync`、`ldmatrix`、更大 tile 与双缓冲优化。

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
3. **Vulkan 进一步优化**：大 tile、共享内存向量化装载与更好的转置布局；当前 64×64 共享内存路径已替换全局内存降级实现。
4. **大 tile 与双缓冲**：使用动态共享内存/双缓冲隐藏全局访存延迟；用寄存器
   预算分析避免 spill（`-mllvm` 参数或编译配置逐步调优并用 benchmark 验证）。
5. **Epilogue 融合**：bias / SiLU / 量化写回通过语义化辅助函数在同一内核完成。
6. **分块原子/Stream-K**：覆盖 decode 阶段 M 很小的矩阵向量形状（GEMV），
   避免 64×64 块在 M=1 时浪费计算。
