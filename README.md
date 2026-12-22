# AgierCompute - 跨平台 GPU 计算框架

一个让用户**轻松编写跨 GPU 内核**的计算框架。

## 核心理念

**不提供预置内核**，只提供让用户方便编写自己内核的工具。

## 快速开始

### 1. 定义内核

```c
#include "ace.h"

ACE_KERNEL(vec_add,
    void vec_add(int n, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);
```

### 2. 选择设备

```c
ace_device_t dev;
ace_device_get(ACE_DEVICE_CUDA, 0, &dev);  // 或 OPENCL/VULKAN
```

### 3. 执行内核

#### 方式一：使用 ACE_INVOKE 宏（推荐）

```c
const int N = 1000;
float a[N], b[N], c[N];

ace_buffer_t ba, bb, bc;
ace_buffer_alloc(dev, N * sizeof(float), &ba);
ace_buffer_alloc(dev, N * sizeof(float), &bb);
ace_buffer_alloc(dev, N * sizeof(float), &bc);

ace_buffer_write(ba, a, N * sizeof(float));
ace_buffer_write(bb, b, N * sizeof(float));

/* 使用 ACE_INVOKE 宏 - 自动处理参数类型 */
int n = N;  /* 注意：标量参数必须是变量，不能是字面量 */
ACE_INVOKE(dev, vec_add, ACE_DTYPE_FLOAT32, N, n, ba, bb, bc);
ace_finish(dev);

ace_buffer_read(bc, c, N * sizeof(float));
ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bc);
ace_device_release(dev);
```

#### 方式二：使用原始 API

```c
int n = N;
void* args[] = {&n, ba, bb, bc};
int sizes[] = {sizeof(int), 0, 0, 0};  /* 0 表示 buffer */

ace_kernel_invoke(dev, _ace_get_vec_add(), ACE_DTYPE_FLOAT32, N, args, sizes, 4);
ace_finish(dev);
```

> **重要提示**：`ACE_INVOKE` 宏的标量参数必须是**左值（变量）**，不能是字面量或表达式。
> - ✅ 正确：`int n = 100; ACE_INVOKE(..., n, ...);`
> - ❌ 错误：`ACE_INVOKE(..., 100, ...);`
> - ❌ 错误：`ACE_INVOKE(..., N + 1, ...);`
> 
> 如需传递字面量或表达式，请先赋值给局部变量。

## 支持的后端

| 后端 | 状态 | 编译方式 | 说明 |
|------|------|----------|------|
| CUDA | ✅ | NVRTC | 表驱动架构 |
| HIP | ✅ | hipRTC | AMD ROCm/HIP，表驱动架构 |
| OpenCL | ✅ | 运行时 | 表驱动架构 |
| Vulkan | ✅ | shaderc | 表驱动架构 |
| CPU | ✅ | 静态模板 + 后端分发 | 同一份内核代码自动生成 CPU 实现；分发/OpenMP 位于 CPU 后端（需按 C++ 编译） |
| Metal | ❌ | - | 未实现 |

> 使用 `ACE_DEVICE_ALL` 可遍历所有可用设备。详见 [API 文档](docs/API.md)

## 构建

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j4
```

### 依赖

- **CUDA**: NVIDIA CUDA Driver + NVRTC/CUDA 开发头文件。推荐安装到标准系统目录，不要使用 `/tmp` 路径。
  - Ubuntu 26.04 可直接安装 CUDA 13.1：`sudo apt-get update && sudo apt-get install -y cuda-toolkit-13-1`
  - 也可以安装发行版提供的 CUDA 12.4：`sudo apt-get install -y nvidia-cuda-toolkit`
  - CMake 会自动搜索 `/usr`、`/usr/local/cuda` 和 `/usr/local/cuda-*`；如安装在其他目录，使用 `-DCUDAToolkit_ROOT=/path/to/cuda` 指定。编译 CUDA 后端不需要 `nvcc`，只需要 `cuda.h`、NVRTC 和驱动库。
- **HIP**: AMD ROCm/HIP（包含 `hip/hip_runtime.h`、`hip/hiprtc.h`、`libamdhip64`、`libhiprtc`），默认搜索 `/opt/rocm`；也可用 `-DHIP_ROOT_DIR=/path/to/rocm` 指定。
- **OpenCL**: OpenCL SDK
- **Vulkan**: Vulkan 开发头文件 + shaderc。Ubuntu/Debian 可安装：`sudo apt-get update && sudo apt-get install -y libvulkan-dev libshaderc-dev`（可选 `vulkan-tools` 用于 `vulkaninfo`）。

## 运行测试

```bash
cd build
ctest --output-on-failure      # 所有测试（24 项）
ctest -L Core                  # 仅核心测试（API/内存/内核/数据类型/LLM/多设备）
ctest -R LLM_Kernel_Test       # 单个测试
./bin/benchmark                # 性能基准测试（手动运行）
```

### 测试体系

测试按职责划分为 8 个核心可执行文件和 4 个示例测试：

| 测试 | 说明 | 设备覆盖 |
|------|------|----------|
| `API_Test` | C API 约定：设备枚举、dtype 辅助函数、错误字符串、内存/内核参数校验 | 全局 |
| `Memory_Test` | 1B~1MB 读写、部分读写、多 buffer 隔离、分配复用、缓冲区拷贝与越界检查 | 每设备 |
| `Kernel_Test` | 二元运算、标量参数、fill/copy、激活/数学函数、边界 guard、自定义 launch、缓存重复调用、2D/3D 索引一致性、共享内存/屏障归约 | 每设备 |
| `Data_Type_Test` | 9 种 dtype × 15 种操作（算术、比较、SCALE 等）矩阵 | 每设备 |
| `LLM_Kernel_Test` | RMSNorm、SwiGLU、softmax、行向量线性层、GDN、GQA-int8 注意力与内置内核 `builtin_attention`（含长序列 split-KV decode）；FLOAT32/FLOAT16/BFLOAT16 | 每设备 |
| `MoE_TopK_Test` | 内置 MoE 路由 `builtin_topk_softmax`：多 (T,E,K) 形状、normalize、同分 tie、`ACE_INVOKE` 路径 | 每设备 |
| `MoE_Ops_Test` | 内置 MoE 辅助内核 `builtin_moe_route` / `tile_alloc` / `gather` / `combine`、通用 GEMM `builtin_gemm` / 分组变长 `builtin_moe_gemm`（Q8_PACKED 权重 × T 激活或 int8 量化激活 + dp4a/sdot4）、端到端与异步流 | 每设备 |
| `LLM_Ops_Test` | 可复用算子头文件 `include/ace_llm.h`：RMSNorm、residual add、SwiGLU、softmax、RoPE、embedding、Q8 量化、KV cache 量化与 `ace_llm_moe_ffn_i8` 端到端 | 每设备 |
| `Async_Stream_Test` | 流上异步执行内置内核：`ace_builtin_*_async` / `ACE_INVOKE_ASYNC`（topk_softmax、gemv、attention）与 `ace_stream_sync` | 每设备 |
| `GEMM_Test` | 可移植 tiled GEMM（`k_gemm_tile`）：边界块、非整除尺寸、`B[K,N]` 与 `B[N,K]^T`；FLOAT32/FLOAT16/BFLOAT16 | 每设备 |
| `GEMV_Q8_Test` | 内置量化 GEMV（`builtin_gemv`，Q8_PACKED）：打包 INT8 权重 + 块缩放，含 K 尾部填充；FLOAT32/FLOAT16/BFLOAT16 | 每设备 |
| `GEMV_Q4K_Test` | 内置 GGUF Q4_K GEMV（`builtin_gemv` / `builtin_gemv_batch`），含 K 尾部与 small-M batch；FLOAT32/FLOAT16/BFLOAT16 | 每设备 |
| `GEMV_Q5K_Test` | 内置 GGUF Q5_K GEMV（`builtin_gemv`）；FLOAT32/FLOAT16/BFLOAT16 | 每设备 |
| `GEMV_Q6K_Test` | 内置 GGUF Q6_K GEMV（`builtin_gemv`）；FLOAT32/FLOAT16/BFLOAT16 | 每设备 |
| `GEMV_Q4_0_Test` | 内置 GGUF Q4_0 GEMV（`builtin_gemv`）；FLOAT32/FLOAT16/BFLOAT16 | 每设备 |
| `GEMV_Q8_0_Test` | 内置 GGUF Q8_0 GEMV（`builtin_gemv`）；FLOAT32/FLOAT16/BFLOAT16 | 每设备 |
| `MultiDevice_Test` | 跨设备缓冲区拷贝、各设备内核执行、设备间数据互操作 | 全局（多设备） |
| `Example_DeviceEnum` | 设备枚举示例 | 全局 |
| `Example_UserKernels` | 用户内核示例 | 每设备 |
| `Demo_CPP` | C++ 示例 | 每设备 |

当前环境（CPU + NVIDIA CUDA + HIP + OpenCL + Vulkan）运行 `ctest` 为 **24/24 通过**：
- `API_Test`：6/6
- `Memory_Test`：40/40
- `Kernel_Test`：80/80
- `Data_Type_Test`：72/72
- `Portability_Test`：120/120
- `GEMM_Test`：24/24（8 设备 × 3 dtype）
- `GEMV_Q8_Test` / `GEMV_Q4K_Test` / `GEMV_Q5K_Test` / `GEMV_Q6K_Test` / `GEMV_Q4_0_Test` / `GEMV_Q8_0_Test`：各 24/24（8 设备 × 3 dtype）
- `MoE_TopK_Test`：64/64（8 用例 × 8 设备）
- `Async_Stream_Test`：8/8（1 用例 × 8 设备）
- `MultiDevice_Test`：1/1

## 示例程序

| 示例 | 说明 |
|------|------|
| `example_device_enum` | 设备遍历示例 |
| `example_user_kernels` | 用户自定义内核示例 |
| `demo` | C++ 示例 |
| `benchmark` | 带宽基准测试 |
| `bench_gemm` | 可移植 tiled GEMM 吞吐基准（按设备类型筛选，如 `./bin/bench_gemm HIP`） |
| `bench_gemv_q8` | 内置量化 Q8 GEMV 带宽基准（如 `./bin/bench_gemv_q8 HIP`） |
| `bench_gemv_q4k` | 内置量化 Q4_K GEMV 带宽基准（如 `./bin/bench_gemv_q4k HIP`） |
| `bench_attention` | GQA-int8 注意力基准：legacy vs `builtin_attention`（如 `./bin/bench_attention HIP`） |

## 内核内建变量

| 变量 | 描述 |
|------|------|
| `GID` | 全局线程 ID |
| `LID` | 局部线程 ID |
| `BSIZE` | 工作组大小 |
| `GID_X / GID_Y / GID_Z` | 3D 全局线程坐标，所有后端一致 |
| `LID_X / LID_Y / LID_Z` | 3D 局部线程坐标 |
| `BID_X / BID_Y / BID_Z` | 3D 工作组坐标 |
| `BSIZE_X / BSIZE_Y / BSIZE_Z` | 工作组各维大小；`BSIZE` 为总线程数 |
| `GRID_X / GRID_Y / GRID_Z` | 网格各维大小；`NBLOCKS` 为总工作组数 |
| `ACE_SHARED(type, name, count)` | 工作组共享内存；CUDA/HIP 为 `__shared__`，OpenCL 为 `__local`，CPU 为块级共享缓冲区（默认 256KB，可用 `cfg.shared_mem` 调整） |
| `BARRIER()` | 工作组内屏障同步；CUDA/HIP 为 `__syncthreads()`，OpenCL 为 `barrier(CLK_LOCAL_MEM_FENCE)`，CPU 使用块级 OpenMP barrier |

### LLM 内核辅助函数

- 可移植 tiled GEMM：`k_gemm_tile(A, B, C, M, N, K, lda, ldb, ldc, trans_b)`，使用端只写一份内核代码，各后端自动选择实现（HIP FLOAT16 在 gfx906 上使用 `v_dot2_f32_f16`）。启动配置用 `ace_launch_gemm(M, N)` 生成。详见 [GEMM 设计](docs/GEMM_DESIGN.md)。
- 量化 GEMV 已统一为后端内置内核：`builtin_gemv(x, w, sc, y, N, K, fmt)` / `builtin_gemv_batch(x, w, y, N, K, M, fmt)`，`fmt` 为 `ace_dtype_t`（`builtin_gemv` 支持 `Q4_K` / `Q5_K` / `Q6_K` / `Q4_0` / `Q8_0` / `Q8_PACKED`，非 `Q8_PACKED` 时 `sc` 传 `nullptr`；`builtin_gemv_batch` ABI 无 `sc` 参数，仅支持 `Q4_K` / `Q5_K` / `Q6_K` / `Q4_0` / `Q8_0`）。使用端用 inline 封装 `ace_builtin_gemv(dev, dtype, fmt, x, w, sc, y, N, K)` / `ace_builtin_gemv_batch(...)`，或 `ACE_INVOKE(dev, builtin_gemv, dtype, N, x, w, nullptr, y, N, K, fmt)`；不再提供 `k_gemv_*` 原语。详见 [Strata/Qwen4 差距分析](docs/STRATA_QWEN4_GAP.md) §3.8。
- GDN（gated delta net）核心算子示例（Qwen4 线性注意力层）：`llm_gdn_step`（delta-rule 状态递推，`pair_mode` 支持 Qwen4 grouped / GGUF modulo 两种 head 配对）、`llm_gdn_conv`（4-tap 因果 conv + SiLU + conv_state 原地左移）、`llm_gdn_l2_norm`（末轴 L2 归一）。均在 `tests/test_llm_kernels.c`，一份 `ACE_KERNEL` 源码五端一致。详见 [Strata/Qwen4 差距分析](docs/STRATA_QWEN4_GAP.md) §3.5。
- 后端内置高性能内核（built-in kernels）：`builtin_gdn_step` 由各后端分别实现，使用端可用 `ACE_INVOKE(dev, builtin_gdn_step, ...)` 或 inline 封装 `ace_builtin_gdn_step(...)`，一份代码五端通用，无需查询设备支持情况。CUDA/HIP 在构建期静态编译为多架构 fatbin/hsaco 嵌入后端库，运行时直接加载、绕开 NVRTC/HIPRTC；CPU 为等价模拟；OpenCL/Vulkan 内置 row-group（S≤128）与串行（S>128）源码。重度 GDN step 不再保留语义原语，统一走 builtin。详见 [Strata/Qwen4 差距分析](docs/STRATA_QWEN4_GAP.md) §3.7。
- 内置注意力 `builtin_attention`：GQA + int8 KV cache + causal/sliding-window mask + online softmax，`ace_builtin_attention(dev, dtype, M, N, H, Hkv, D, scale, causal, winsz, Q, Kq, Vq, Ksc, Vsc, O)` 或 `ACE_INVOKE(dev, builtin_attention, ...)`；CUDA/HIP 静态编译（wave 级 KV 并行、block=1024；长序列 decode 自动 split-KV 多 block 归约），CPU 等价模拟，OpenCL/Vulkan 自包含源码。详见 [Strata/Qwen4 差距分析](docs/STRATA_QWEN4_GAP.md) §3.9、§3.10。
- 内置 MoE 路由 `builtin_topk_softmax`：`ace_builtin_topk_softmax(dev, T, E, K, normalize, logits, idx, weights)` 或 `ACE_INVOKE(dev, builtin_topk_softmax, ...)`；每 token 数值稳定 softmax + top-K（同分小下标优先）+ 可选 top-K 内归一化；CUDA/HIP 静态编译（一 block 一 token、block=128），CPU 等价模拟，OpenCL/Vulkan 自包含源码。详见 [Strata/Qwen4 差距分析](docs/STRATA_QWEN4_GAP.md) §3.10。
- 内置 MoE 计算链与 GEMM：`builtin_moe_route`（专家分组前缀和 + 槽位映射）、`builtin_moe_tile_alloc`（专家 tile 列表）、`builtin_moe_gather` / `builtin_moe_combine`（FLOAT32/FLOAT16/BFLOAT16 重排与加权聚合）、通用 `builtin_gemm`（Q8_PACKED 权重按 32 元素缩放块反量化 GEMM，格式由 `fmt`/`afmt` 选择）；使用端 `ace_builtin_moe_{route,tile_alloc,gather,combine}` / `ace_builtin_gemm` 及 `_async` 版本，五端全部实现。详见 [Strata/Qwen4 差距分析](docs/STRATA_QWEN4_GAP.md) §3.11、§3.13。
- MoE 分组/变长 GEMM 与量化激活 GEMM：`builtin_moe_gemm` 按 `builtin_moe_tile_alloc` 的 tile 列表调度，权重按专家分片堆叠 `[E,N,kw]`/`[E,N,scw]`；`builtin_gemm` / `builtin_moe_gemm` 通过 `afmt=ACE_ACT_FMT_INT8` 支持 int8 激活（每 32 K 元素一个缩放）× Q8_PACKED 权重，CUDA/HIP 用 `__dp4a` / `sdot4` 做 int32 点积；五端全部实现。名称已统一为 `builtin_gemm` / `builtin_moe_gemm`（不再按格式派生内核名）。v1.8.8 起 `afmt=ACE_ACT_FMT_T` 路径同样在块内对 T 激活做对称 int8 量化后走 dp4a/sdot4 整数点积（与 `ace_llm_quantize_q8` 同语义，五端一致）；v1.8.9 起 CUDA/HIP 静态内核改用共享内存分块 staging（block 内协作量化，量化开销降为 1/128），decode 形状 afmt=T 实测提速约 215×（0.04 → 0.15 TFLOPS），prefill 形状约 16×（0.04 → 0.71 TFLOPS）；CPU 后端内置内核同步启用 OpenMP 并行（prefill afmt=T 约 13×）。配套基准工具 `bin/bench_moe_gemm [设备]`（grouped GEMM decode/prefill 形状 + `ace_llm_moe_ffn_i8` 全链路，输出 ms 与有效 TFLOPS）。详见 [Strata/Qwen4 差距分析](docs/STRATA_QWEN4_GAP.md) §3.12、§3.13、§3.14、§3.15。
- 可复用 LLM 算子头文件 `include/ace_llm.h`：`ace_llm_rmsnorm` / `ace_llm_residual_add` / `ace_llm_swiglu` / `ace_llm_softmax` / `ace_llm_rope` / `ace_llm_embedding` / `ace_llm_quantize_q8` / `ace_llm_kv_quantize`（可移植 DSL 内核 + host 内联封装），以及 `ace_llm_moe_ffn_i8`（topk→route→tile_alloc→gather→gate/up 分组 GEMM→SwiGLU→down 分组 GEMM→combine 全链路）。详见 [Strata/Qwen4 差距分析](docs/STRATA_QWEN4_GAP.md) §3.12。
- 异步执行：内置内核支持在 stream 上异步提交，`ace_kernel_invoke_async` / `ACE_INVOKE_ASYNC(dev, kernel, dtype, n, stream, ...)` / `ace_builtin_*_async`（`ace_runtime.h`），CUDA/HIP 真正异步入队，OpenCL 入队流队列，Vulkan/CPU 语义一致。
- 类型转换：`k_to_float(x)`、`k_from_float(x)`，在 FLOAT16/BFLOAT16/整数上统一转为 FP32 累加后再写回 `T`。
- 数学函数：`kexp`、`ksqrt`、`krsqrt`、`ktanh`、`klog`、`kpow`、`kabs`、`kmax`、`kmin`。
- FLOAT32/FLOAT16/BFLOAT16 均可使用同一份 `ACE_KERNEL` 代码，详见 [LLM 内核开发指南](docs/LLM_GUIDE.md)。

## 架构

### 表驱动设计

```
┌─────────────────────────────────────────────────────┐
│                    用户应用层                        │
│              ACE_KERNEL, ace_kernel_invoke          │
└─────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────┐
│                    核心引擎层                        │
│        设备管理、内存管理、内核调度、参数传递        │
└─────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────┐
│                   后端实现层                         │
│  ┌──────────┬──────────┬──────────┬──────────┬────────────┐  │
│  │   CUDA   │    HIP   │  OpenCL  │  Vulkan  │    CPU     │  │
│  │ dtype_   │ dtype_   │ dtype_   │ dtype_   │ templates  │  │
│  │ table    │ table    │ table    │ table    │ + dispatch │  │
│  │ ops_     │ ops_     │ ops_     │ ops_     │  loop      │  │
│  │ table    │ table    │ table    │ table    │            │  │
│  └──────────┴──────────┴──────────┴──────────┴────────────┘  │
└─────────────────────────────────────────────────────┘
```

**架构优势：**
- **高内聚**: 每个操作的完整实现在一个 inject 函数内
- **低耦合**: 类型和操作完全隔离
- **易扩展**: 添加新类型只需在类型表中添加条目
- **易维护**: 所有类型/操作相关逻辑集中在表中

详见 [后端状态](docs/BACKEND_STATUS.md)。

## 数据类型支持

| 数据类型 | 大小 | CUDA | HIP | OpenCL | Vulkan | CPU | 说明 |
|----------|------|------|-----|--------|--------|-----|------|
| **FLOAT32** | 4B | ✅ | ✅ | ✅ | ✅ | ✅ | 单精度浮点 |
| **FLOAT64** | 8B | ✅ | ✅ | ✅ | ✅ | ✅ | 双精度浮点 |
| **INT32** | 4B | ✅ | ✅ | ✅ | ✅ | ✅ | 32 位整数 |
| **INT64** | 8B | ✅ | ✅ | ✅ | ✅ | ✅ | 64 位整数 |
| **FLOAT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | 半精度浮点 (AI) |
| **BFLOAT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | Brain 浮点 (AI) |
| **INT8** | 1B | ✅ | ✅ | ✅ | ✅ | ✅ | 8 位整数 (量化) |
| **UINT8** | 1B | ✅ | ✅ | ✅ | ✅ | ✅ | 8 位无符号整数 |
| **INT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | 16 位整数 |

## 文档

- [API 参考](docs/API.md) - 完整 API 文档
- [LLM 内核开发指南](docs/LLM_GUIDE.md) - LLM 常用内核模式、多设备数据搬运与限制
- [完善路线图](docs/ROADMAP.md) - 面向 LLM 推理和多设备支持的后续计划
- [后端状态](docs/BACKEND_STATUS.md) - 各后端实现状态和测试报告
- [GEMM 设计与 Tensor Core 路线](docs/GEMM_DESIGN.md) - `k_gemm_tile` 接口、各后端实现与性能数据
- [Strata/Qwen4 支持差距与改进路线](docs/STRATA_QWEN4_GAP.md) - 对照 Strata-gfx906 热点的 AgierCompute 能力差距与 `builtin_gemv` 说明
- [Qwen4 性能差距与 roofline 分析](docs/QWEN4_ROOFLINE_2026-12.md) - Mi50 上各热点的实测值、设备上限与 Strata 对比

## 许可证

MIT License
