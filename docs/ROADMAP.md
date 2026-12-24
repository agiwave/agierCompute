# AgierCompute 完善路线图

目标：让 LLM 推理项目（例如 Qwen 系列 MoE 模型）能用同一套内核代码在 CPU/AMD/NVIDIA/OpenCL 设备上开发，并支持多设备协同推理。

## 已完成（v1.2.6）

- **全局设备函数库 `ACE_DEVICE_LIB`**：一份纯 C 风格、dtype 无关的设备 helper 源码注册一次，被所有 `ACE_KERNEL` 共享调用（跨内核设备侧公共函数复用）。GPU 后端翻译时注入（CUDA/HIP `__device__ inline`、OpenCL `inline`、Vulkan 普通函数），CPU 后端编译期匿名命名空间展开；设备库版本纳入缓存键
- 新增 `Device_Lib_Test`（3 个内核共享 3 个 helper，FLOAT32/FLOAT16/BFLOAT16 × CPU/OpenCL 通过）

## 已完成（v1.2.5）

- **双类型内核 `ACE_KERNEL_MIXED` + dtype2 缓存键**：一份内核源码可同时使用 `T`（`dtype`）与 `T2`（`ace_launch_config_t.dtype2`，`ACE_DTYPE_AUTO` 表示跟随主 dtype）两种模板类型，配合 `k_to_float/k_from_float` 与 `k_to_float2/k_from_float2` 转换辅助，实现输入/输出不同精度的单内核（如 F16 输入 + F32 累加输出）。普通 `ACE_KERNEL` 保持单类型（`using T2 = T;`）零组合实例化开销，仅 `ACE_KERNEL_MIXED` 承担 `(dtype, dtype2)` 组合成本（编译成本实验：70 内核 × 100 组合约 45s，故采用按需展开）
- 五端后端注入 `T2`、`k_to_float2/k_from_float2` 与仿真类型定义（CUDA/HIP/OpenCL/Vulkan；CPU 侧模板分派）；`ace_kernel_def_t` 与 `ace_kernel_cache_key` 纳入 `dtype2`，不同 `(dtype, dtype2)` 组合互不串缓存
- `tests/test_mixed_dtype.c`（`Mixed_Dtype_Test`）覆盖 5 组 `(T, T2)` × 2 个混合内核，CPU/OpenCL 通过；顺带修正 Vulkan 翻译器 `VK_MIXED_PREFIX` 占位符缺失与参数错位

## 已完成（v1.2.4）

- **128-bit 向量访存与打包点积原语**（Qwen4 decode 带宽瓶颈第一优先级）：新增 `k_vload4f/k_vstore4f/k_vload4u/k_vstore4u`、`k_vdot4_i8`、`k_f16x2_to_f32/k_bf16x2_to_f32`，五端统一（CUDA/HIP `float4/uint4`、OpenCL `vload4/vstore4`、CPU 参考语义 + 未对齐回退）
- **Qwen4 向量内核与微基准**：`tests/qwen4_kernels.h` 新增 `q4_gemv_q8_vec`（helper `q4_unpack_dot4` + 向量加载）、`q4_vec_dot_i8`、`q4_vec_half2_unpack`；`tests/bench_vec_gemv.c` 标量 vs 向量 Q8 GEMV 对比（CPU 约 1.2x、OpenCL 约 1.17x），支持可选 block 参数
- **CPU 块级集合原语 API 化**：`k_reduce_sum/max/min`、`k_prefix_scan` 与 `_ace_shared_alloc` 从 `include/ace.h` 宏实现收敛到 `engine_primitives.c` / `engine_cpu.c`（`ace_cpu_block_reduce/scan`、`ace_cpu_shared_begin/alloc`），头文件仅一行薄转发、元素运算用 `combine` 回调复用 `X` 自带运算符；共享内存 thread_local 状态由「每内核类每 dtype 一份」收敛为「每线程一份」
- **修复 CPU 归约屏障风暴**：CPU 块级归约/扫描由 `log2(BSIZE)+1` 次屏障的树形归约改为固定 2 次屏障的顺序归约/扫描，任意 block size 正确；`bench_vec_gemv CPU 64` 从 996 ms/iter 降至 377 ms/iter
- 修复向量版 `q4_gemv_q8_vec` 归约写回未使用 `work[0]` 的正确性错误

## 已完成（v1.2.3）

- **CPU 复杂原语 API 化**：`k_f16_to_f32/k_f32_to_f16/k_bf16_to_f32/k_f32_to_bf16`、`k_dot4_i8`、`k_fma` 及 13 个 CPU 原子原语（`ace_cpu_atomic_*`）统一由 `src/core/engine_primitives.c` 实现、随 `ace_core` 以 `ACE_API` 导出；`include/ace.h` 仅保留声明 + 一行薄转发，移除 `<intrin.h>` 与 `__atomic`/`Interlocked` 平台分叉
- **新增混合精度与通用原语**：`k_fma`、`k_ldg`、`k_syncwarp`、`k_warp_reduce_sum/max/min`，以及 16 位 half/bf16 位模式转换（可在单内核内混用多种 dtype）
- **多函数源码支持**：CUDA/HIP/OpenCL 翻译器用 `ace_split_functions` 切分 helper + 入口函数，helper 编为 `__device__ inline` / `inline`，入口仍为 kernel（Vulkan 待补）
- **Qwen4-35B-A3B 风格内核套件与端到端推理基准**：`tests/qwen4_kernels.h`（RMSNorm、RoPE、SwiGLU、Q8_PACKED GEMV、GQA+int8 KV 注意力、混合精度转换、warp 归约、int8 量化、残差加、KV 偏移追加），`tests/test_qwen4_kernels.c` 与 `tests/bench_qwen4.c` 覆盖 FLOAT32/FLOAT16/BFLOAT16 × CPU/OpenCL，端到端单解码层与主机参考逐 token 比对
- **CPU 块级调度优化**：持久化 OpenMP team 替代每 block fork/join；基准按后端选择归约块大小，CPU 达千 tok/s 量级

## 已完成（v1.2.2）

- 移除内置 DSL 内核（GEMM/GEMV 系列不再注入编译单元），框架回归“原语 + 用户内核”定位
- 扩展公开原语：块级 `k_reduce_sum/max/min` 与 `k_prefix_scan` 增加 warp shuffle 快速路径；新增 `k_dot4_i8`（CUDA `__dp4a` / HIP `sdot4` / 其余标量）
- 原内置内核逐个移出为性能测试用例：`tests/bench_gemm.c`（tiled GEMM、INT8 GEMM、MoE 分组 GEMM）、`tests/bench_gemv_quant.c`（Q8_PACKED / Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K），全部是普通 `ACE_KERNEL` 源码
- 内部编译配置扩展：`max_threads`（`__launch_bounds__`）、`max_regs`（`--maxrregcount`）、`opt_level`（HIP `-O3`），纳入缓存键；暂不对外暴露
- 修复：BF16 模拟类型注入重复定义（`kmul`/`ksub`）、异步路径 `kernel_def.config` 未初始化、Windows 扫描 `libace_be_*.dll`、OpenCL subgroup 默认回退

## 已完成（v1.2.1）

- `ACE_SHARED(type, name, count)` 与 `BARRIER()`：CUDA/HIP/OpenCL/CPU 块内共享内存和屏障；CPU 自动切换块级 OpenMP 调度
- GPU 后端参数上限提升到 32；OpenCL 设置参数错误检查；内核生成代码调试打印默认关闭（`ACE_DEBUG_KERNEL=1` 开启）

## 已完成（v1.2.0）

- 统一 CPU/CUDA/HIP/OpenCL 的 1D/2D/3D 索引变量：`GID/GID_X/Y/Z`、`LID/LID_X/Y/Z`、`BID/BID_X/Y/Z`、`BSIZE`、`NBLOCKS`、`GRID_X/Y/Z`
- 增加 LLM 友好的类型转换与数学函数：`k_to_float`、`k_from_float`、`kexp`、`klog`、`kpow`、`ksqrt`、`krsqrt`、`ktanh`、`kabs`、`kmax`、`kmin`
- 增加 `ace_buffer_copy`，支持同设备直拷和跨设备主机暂存拷贝
- 修复 CUDA 多设备上下文下内存读写/释放的上下文选择
- 增加代表性 LLM 内核测试：RMSNorm、SwiGLU、softmax、行向量线性层
- 增加多设备互操作测试：CPU/CUDA/OpenCL/HIP 之间缓冲区拷贝与内核执行
- 完善 CPU 分发迁移到 CPU 后端并自动启用 OpenMP（后端自动检测）

## 下一阶段：高级内核能力与性能优化

1. **块内归约与 GEMM 基础**
   - 用 `ACE_SHARED`/`BARRIER()` 增加可复用的块内归约写法，并重写 RMSNorm/softmax 的行并行版本。
   - 在测试中实现 tiled GEMM（FP32/FP16/BF16/INT8 累加），验证多级分块和边界处理。
   - 为 QKV 投影、SwiGLU、MoE expert 矩阵乘提供可复用内核写法。
2. **warp/子组与向量化**
   - 已提供可移植 warp/subgroup shuffle、atomic、块级归约/扫描、`k_dot4_i8` 及 128-bit 向量访存 / half2·bf16x2 解包原语；后续扩展更宽向量（256-bit）与 Tensor Core/rocWMMA / MMA 原语。
   - 每核编译配置（`max_threads` / `max_regs` / `opt_level`）已接入后端与缓存键，待稳定后再对外暴露。
3. **CPU 块级调度性能**
   - 已改为持久化 OpenMP team，避免每个 block 重建线程组；后续可继续优化线程数与 block 大小匹配策略。
   - 已把块级归约/扫描的屏障次数降为固定 2 次，缓解了多 block 场景的 barrier 风暴；CPU 后端每个 block 末尾仍有通用屏障，推荐归约类内核在 CPU 上用 block=1（由 grid 维并行）；后续可引入「grid 维并行 + 每线程独立归约」调度进一步消除 block 间屏障。
   - CPU 向量化与原生 FP16/BF16 计算路径。
4. **内核互调与多函数源码**
   - `ACE_KERNEL_MIXED` + dtype2 缓存键（v1.2.5）与全局设备函数库 `ACE_DEVICE_LIB`（v1.2.6）已完成；后续可引入 `ace_half` / `ace_bf16` 语义类型。
   - 设备侧动态内核启动（device-side kernel launch）跨后端不可移植，暂不纳入；公共 helper 复用以 `ACE_DEVICE_LIB` 覆盖。
   - Vulkan 多函数源码切分支持。
5. **更高性能的内核机制**
   - 动态共享内存、Tensor Core / WMMA 原语。
   - 磁盘/AOT 缓存与 autotune，进一步缩小自定义内核与手工优化库的差距。

## 多设备推理方向

1. **执行异步化**
   - 引入每设备 stream/queue 和 event，允许主机与设备、设备与设备之间的拷贝与计算重叠。
   - `ace_buffer_write/read/copy` 增加异步版本和显式同步。
2. **大块跨设备搬运**
   - 分块主机暂存（限制临时内存占用）。
   - 检测并启用 P2P/peer copy（CUDA/HIP 设备间直拷），失败时回退主机暂存。
3. **多设备调度层**
   - 按设备属性（显存、算力、类型）选择设备。
   - 提供张量切分/多设备并行执行的示例，覆盖 Qwen 类模型的注意力/专家层多卡拆分。
4. **量化与 MoE 常用模式**
   - INT8/INT4 反量化加载与混合精度累加辅助。
   - MoE 路由/专家索引内核的通用写法测试。

## 质量与兼容性

- 每个新内核能力都加入 `tests/test_kernel.c` / `tests/test_llm_kernels.c` / `tests/test_multidevice.c`。
- 保持 `math` 数学函数数值误差在 FLOAT32/FLOAT16/BFLOAT16 容差内。
- Vulkan 后端在具备 SDK 的环境补齐同等 DSL 覆盖。
