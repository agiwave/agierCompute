# AgierCompute LLM 内核开发指南

目标：用同一份 `ACE_KERNEL` 代码，在 CPU/CUDA/HIP/OpenCL 上编写和运行 LLM 关键内核，并通过 `ace_buffer_copy` 在多设备间搬运数据。

## 1. 统一的 LLM 数据类型与 FP32 累加

LLM 内核常需要：

- 输入/权重使用 FLOAT16 或 BFLOAT16，输出写回 FP16/BF16；
- 归约、点积、softmax、RMSNorm 内部使用 FP32 累加。

框架提供与后端无关的转换和数学函数：

| 函数 | 作用 |
|------|------|
| `k_to_float(x)` | 将 `T` 类型的元素转换为 `float` |
| `k_from_float(x)` | 将 `float` 转换为 `T` 类型写回 |
| `kexp/klog/kpow/ksqrt/krsqrt/ktanh/kabs/kmax/kmin` | 统一以 FP32 计算的常用数学函数 |

注意：`k_to_float` 用于 `T` 类型的值（如 `x[i]`、`weight[j]`）。整数索引或字面量请直接使用 `(float)dim`，不要传给 `k_to_float`，否则在 FP16/BF16 后端会被当成位模式转换。

## 2. 常用 LLM 内核模板

### RMSNorm（每行一个线程，内部 FP32 累加）

```cpp
ACE_KERNEL(rmsnorm,
    void rmsnorm(int rows, int dim, float eps, T* x, T* weight, T* out) {
        int row = GID;
        if (row < rows) {
            int base = row * dim;
            float sum = 0.0f;
            for (int j = 0; j < dim; j++) {
                float v = k_to_float(x[base + j]);
                sum += v * v;
            }
            float inv = krsqrt(sum / (float)dim + eps);
            for (int j = 0; j < dim; j++) {
                float v = k_to_float(x[base + j]);
                float w = k_to_float(weight[j]);
                out[base + j] = k_from_float(v * inv * w);
            }
        }
    }
)
```

### SwiGLU

```cpp
ACE_KERNEL(swiglu,
    void swiglu(int n, T* gate, T* up, T* out) {
        int i = GID;
        if (i < n) {
            float g = k_to_float(gate[i]);
            float u = k_to_float(up[i]);
            out[i] = k_from_float((g / (1.0f + kexp(-g))) * u);
        }
    }
)
```

### 行 softmax

```cpp
ACE_KERNEL(softmax_rows,
    void softmax_rows(int rows, int dim, T* x, T* out) {
        int row = GID;
        if (row < rows) {
            int base = row * dim;
            float maxv = k_to_float(x[base]);
            for (int j = 1; j < dim; j++)
                maxv = kmax(maxv, k_to_float(x[base + j]));
            float sum = 0.0f;
            for (int j = 0; j < dim; j++)
                sum += kexp(k_to_float(x[base + j]) - maxv);
            float inv = 1.0f / sum;
            for (int j = 0; j < dim; j++)
                out[base + j] = k_from_float(kexp(k_to_float(x[base + j]) - maxv) * inv);
        }
    }
)
```

### 线性层 / GEMV 行点积

```cpp
ACE_KERNEL(matvec_row,
    void matvec_row(int m, int k, T* x, T* w, T* out) {
        int row = GID;
        if (row < m) {
            float sum = 0.0f;
            int wbase = row * k;
            for (int j = 0; j < k; j++)
                sum += k_to_float(x[j]) * k_to_float(w[wbase + j]);
            out[row] = k_from_float(sum);
        }
    }
)
```

以上内核在 `tests/test_llm_kernels.c` 中覆盖 FLOAT32/FLOAT16/BFLOAT16 × CPU/CUDA/OpenCL/HIP。

## 2.5 可移植 tiled GEMM（`k_gemm_tile`）

GEMM 是 LLM 推理的核心算子。使用端只需在 `ACE_KERNEL` 内核中调用语义化原语，
不需要区分 CPU/CUDA/HIP/OpenCL/Vulkan，后端会自动选择实现（HIP FLOAT16 使用
gfx906 的 `v_dot2_f32_f16`）：

```cpp
ACE_KERNEL(gemm_tiled,
    void gemm_tiled(int M, int N, int K, T* A, T* B, T* C,
                    int lda, int ldb, int ldc, int tb) {
        k_gemm_tile(A, B, C, M, N, K, lda, ldb, ldc, tb);
    }
)
```

```c
int aM = M, aN = N, aK = K, lda = K, ldb = tb ? K : N, ldc = N, atb = tb;
void* args[] = {&aM, &aN, &aK, bA, bB, bC, &lda, &ldb, &ldc, &atb};
int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0,
               sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
ace_launch_config_t cfg = ace_launch_gemm(M, N);
ace_kernel_launch(dev, _ace_get_gemm_tiled(), dtype, &cfg, args, sizes, 10);
```

约定：

- 块几何固定为 BM=64、BN=64、BK=16，工作组 (16,16,1)=256 线程；
  使用 `ace_launch_gemm(M, N)` 即可得到正确配置。
- `tb=0` 时 `B[K,N]`；`tb!=0` 时 `B[N,K]^T`（LLM 权重 `W[N,K]` 的常用布局）。
- 内部 FP32 累加，写回时转换为 `T`；支持任意边界（M/N/K 非 64/16 倍数）。
- 每线程 4×4 寄存器块；K 内层使用 `unroll 2` 控制寄存器压力。
- 性能数据与 Tensor Core/rocWMMA 接入方案见 [GEMM 设计](GEMM_DESIGN.md)。

## 3. 1D/2D/3D 索引语义

所有后端现在使用同一套坐标定义：

| 内建变量 | 含义 |
|----------|------|
| `GID` | 线性全局线程 ID：`GID_X + nx * (GID_Y + ny * GID_Z)` |
| `GID_X / GID_Y / GID_Z` | 3D 全局线程坐标 |
| `LID` | 线性局部线程 ID |
| `LID_X / LID_Y / LID_Z` | 3D 局部线程坐标 |
| `BID` | 线性工作组 ID |
| `BID_X / BID_Y / BID_Z` | 3D 工作组坐标 |
| `BSIZE`、`BSIZE_X/Y/Z` | 工作组总线程数及分维大小 |
| `NBLOCKS`、`GRID_X/Y/Z` | 网格总工作组数及分维大小 |

2D/3D 启动示例：

```cpp
ace_launch_config_t cfg = ace_launch_2d(nx, ny, bx, by);
int n = nx * ny;
void* args[] = {&n, buf_out};
int sizes[] = {sizeof(int), 0};
ace_kernel_launch(dev, _ace_get_my_kernel(), ACE_DTYPE_FLOAT32,
                  &cfg, args, sizes, 2);
```

## 4. 多设备数据搬运

```c
int count = 0;
ace_device_count(ACE_DEVICE_ALL, &count);

/* 每个设备拥有独立的 buffer；kernel 使用 buffer 所属设备执行 */
ace_error_t ace_buffer_copy(ace_buffer_t dst, ace_buffer_t src, size_t size);
```

行为：

- 同一设备：如果后端提供 `mem_copy`，直接调用设备内拷贝（CUDA/HIP/OpenCL/CPU）。
- 跨设备：自动通过主机内存暂存，再写入目标设备，适用于 CPU/CUDA/OpenCL/HIP 任意设备组合。
- `size` 不能超过源或目标 buffer 大小；越界返回 `ACE_ERROR_INVALID`。
- 当前所有 kernel 启动是同步的；跨设备拷贝是整段 buffer（0 偏移）拷贝，适合层间激活/张量搬运。

## 5. 当前限制与注意事项

- **共享内存与屏障**：已支持 `ACE_SHARED(type, name, count)` 和 `BARRIER()`，覆盖 CUDA/HIP/OpenCL/CPU。CPU 后端在检测到这两个原语时自动切换为块级调度（每个 block 用 OpenMP 线程组执行，默认共享缓冲区 256KB，可用 `cfg.shared_mem` 调整）；未启用 OpenMP 构建的 CPU 后端会返回错误。OpenCL 动态本地内存和 Vulkan 共享内存仍需后续补齐。
- **warp/子组原语与 Tensor Core**：`k_wave_size/k_shuffle/k_ballot` 等可移植封装与原子操作已提供（见 `test_portability.c`）；GEMM 的 Tensor Core/rocWMMA 路径按“后端自动选择、使用端无感”的原则实现，当前已有 HIP gfx906 的 `v_dot2_f32_f16` 路径，CUDA WMMA 与 AMD MFMA/rocWMMA 见 [GEMM 设计](GEMM_DESIGN.md)。
- **Vulkan**：当前环境已构建并验证（`libvulkan-dev` + `libshaderc-dev`）；`ACE_SHARED`/`BARRIER()` 仍需后续补齐。
- **OpenCL FP16**：设备不支持 `cl_khr_fp16` 时使用 `ushort` 模拟转换，性能和精度不同于原生 FP16。
- **异步/流**：现有多数后端调用后会同步等待；高吞吐流水线需要后续的 stream/event 支持。
- **大 tensor 跨设备拷贝**：当前通过主机一次性暂存，极大张量需要后续分块/peer copy 支持。

## 6. 相关文档

- [API 参考](API.md)
- [完善路线图](ROADMAP.md)
- [后端状态](BACKEND_STATUS.md)
