# AgierCompute 完善路线图

目标：让 LLM 推理项目（例如 Qwen 系列 MoE 模型）能用同一套内核代码在 CPU/AMD/NVIDIA/OpenCL 设备上开发，并支持多设备协同推理。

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
   - 增加可移植的 warp/subgroup shuffle、atomic、向量访存（float4/half2 等）封装。
   - 增加每核编译选项和特化变体（tile 大小、unroll、fast-math），缓存键包含编译配置。
   - 为 CUDA/HIP Tensor Core/rocWMMA 以及 OpenCL 向量类型预留后端扩展入口。
3. **CPU 块级调度性能**
   - 避免每个 block 重建 OpenMP 线程组；支持持久线程池、线程数与 block 大小匹配策略。
   - CPU 向量化与原生 FP16/BF16 计算路径。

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
