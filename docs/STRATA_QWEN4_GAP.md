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
| Decode Q8/Q4 专家 GEMV | Q8_0/Q4_K 权重打包、共享内存复用激活、多行/块 | 新增 `k_gemv_q8`（packed uint + float 块缩放，一行一 block）；无 Q4_K/Q6_K | **P0**：Q4_K/IQ4_XS/Q6_K/Q3_K 反量化点积；Q8_0 原生 fp16 缩放与 packed 布局；一行多块/多行共享激活；投机验证 M=4~8 的小 M GEMV |
| Prefill MoE `gate/up` GEMM | int8 分块点积（tile 自动选择）、按专家分组 | 只有稠密 `k_gemm_tile`；INT8 可运行但走通用标量路径，无 `v_dot4_i32_i8`/dp4a 使用 | **P0**：INT8 GEMM（HIP `v_dot4_i32_i8`、CUDA `dp4a`/`mma`）、分组/MoE GEMM（专家偏移、变长 M）、权重/激活缩放与反量化加载 |
| 注意力 QSA/MLA | 专用 query swizzle、wave64 reduce12、split-K、KV int8 | 有 `k_reduce_sum/max/min`、warp 原语、`kexp`，无注意力模板/在线 softmax 原语 | **P0**：在线 softmax/行最大值与归一化原语、KV int8/fp8 读取与反量化、causal/sliding-window mask、flash-attention 可移植内核模板 |
| GDN / 状态更新 | 高 VGPR 内核、融合 conv/commit、PP/HEAD 调优 | 通用内核写法；无每内核寄存器/occupancy 控制 | **P1**：每内核编译配置支持 `__launch_bounds__`/maxrregcount；GDN/conv 相关融合原语或示例；wave32/wave64 自适应 |
| 混合精度与 epilogue | FP16/BF16 输入、FP32 累加、按需融合 bias/SiLU/量化 | `k_gemm_tile`/`k_gemv_q8` 输出类型等于输入 `T`；已有 `k_to_float/k_from_float` 可手写融合 | **P1**：混合输入/输出 dtype；bias/SiLU/RMSNorm/RoPE/dequant 等 epilogue 融合辅助 |
| 大型稠密 GEMM | rocBLAS + 实测 solution 解表；FP16 prompt 路径 | 自研 `k_gemm_tile`（gfx906 3.0~4.3 TFLOPS，CUDA WMMA 4.7~5.6 TFLOPS） | **P1**：外部 BLAS（rocBLAS/hipBLAS/cuBLAS）互操作与传入缓冲区/解表；大 tile/双缓冲继续优化 |
| 异步执行与多卡 | stream、event、DFlash2 投机、split hand-over | 启动同步完成为主；多设备经主机暂存拷贝 | **P1**：per-device stream/event、异步 launch/copy、CUDA/HIP graph、P2P 直拷、多设备张量切分 |
| 运行期与编译器控制 | `-O3`、gfx906 架构检测、环境开关、A/B 基准 | HIP 传 `--offload-arch`；有 `ace_compile_config_t` flags；Vulkan/NVIDIA 路径吞吐异常低 | **P1**：每内核 flags/launch bounds、PTX/ISA 调试输出、Vulkan 性能与子组能力补齐、各后端基准回归 |
| 量化/路由辅助内核 | MoE 路由、expert gather/scatter/combine、激活量化 | 基础 `atomic_*`、归约、前缀扫描 | **P2**：路由 top-k/softmax、gather/scatter/combine 样例；Q8_1 激活量化原语 |

## 3. 本次已落地的改进：`k_gemv_q8`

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

## 4. 建议的下一步顺序

1. **量化家族补齐**：Q8_0 原生 fp16 缩放/packed 布局；Q4_K/IQ4_XS/Q6_K/Q3_K 的
   反量化点积原语；`k_gemv_q8` 支持多行共享激活和投机验证的小 M 批。
2. **INT8/MoE 分组 GEMM**：在 `k_gemm_tile` 基础上增加分组偏移与专家调度，HIP 用
   `v_dot4_i32_i8`，CUDA 用 `dp4a`/Tensor Core。
3. **注意力模板**：基于已有归约/指数原语提供可移植 flash-attention / QSA 写法，
   支持 int8 KV 与窗口掩码。
4. **运行时**：stream/event 异步 launch、graph、P2P 与外部 BLAS 解表接入。
5. **每内核编译控制**：launch bounds/寄存器上限，避免 GDN 类内核 spill。
