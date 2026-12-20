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
- **Vulkan**: Vulkan SDK + shaderc

## 运行测试

```bash
cd build
ctest --output-on-failure      # 所有测试（7 项）
ctest -L Core                  # 仅核心测试（API/内存/内核/数据类型）
ctest -R Kernel_Test           # 单个测试
./bin/benchmark                # 性能基准测试（手动运行）
```

### 测试体系

测试按职责划分为 4 个核心可执行文件和 3 个示例测试：

| 测试 | 说明 | 设备覆盖 |
|------|------|----------|
| `API_Test` | C API 约定：设备枚举、dtype 辅助函数、错误字符串、内存/内核参数校验 | 全局 |
| `Memory_Test` | 1B~1MB 读写、部分读写、多 buffer 隔离、分配复用 | 每设备 |
| `Kernel_Test` | 二元运算、标量参数、fill/copy、激活/数学函数、边界 guard、自定义 launch、缓存重复调用 | 每设备 |
| `Data_Type_Test` | 9 种 dtype × 15 种操作（算术、比较、SCALE 等）矩阵 | 每设备 |
| `Example_DeviceEnum` | 设备枚举示例 | 全局 |
| `Example_UserKernels` | 用户内核示例 | 每设备 |
| `Demo_CPP` | C++ 示例 | 每设备 |

当前环境（CPU + NVIDIA CUDA + HIP + OpenCL）已验证 **7/7 通过**：
- `API_Test`：6/6
- `Memory_Test`：16/16（4 用例 × 4 设备）
- `Kernel_Test`：32/32（8 用例 × 4 设备）
- `Data_Type_Test`：36/36（9 dtype × 4 设备，覆盖 540 个 dtype/操作组合）

## 示例程序

| 示例 | 说明 |
|------|------|
| `example_device_enum` | 设备遍历示例 |
| `example_user_kernels` | 用户自定义内核示例 |
| `demo` | C++ 示例 |
| `benchmark` | 性能基准测试 |

## 内核内建变量

| 变量 | 描述 |
|------|------|
| `GID` | 全局线程 ID |
| `LID` | 局部线程 ID |
| `BSIZE` | 工作组大小 |
| `BARRIER()` | 屏障同步 |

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
- [后端状态](docs/BACKEND_STATUS.md) - 各后端实现状态和测试报告

## 许可证

MIT License
