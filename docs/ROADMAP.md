# AgierCompute 完善路线图

目标：让 LLM 推理项目（例如 Qwen 系列 MoE 模型）能用同一套内核代码在 CPU/AMD/NVIDIA/OpenCL 设备上开发，并支持多设备协同推理。

## 已完成（v1.8.9）

- `builtin_moe_gemm` afmt=T 路径共享内存分块 staging 优化（CUDA/HIP 静态
  内核，`moe_device.h`）：
  - v1.8.8 中 128 个列线程各自冗余量化同一批 TM 行（量化开销 O(TM·K)/线程）。
    v1.8.9 改为 block 内协作 staging：每个 32 元素块由前 BM 个线程分摊量化
    （int8 值 + 块缩放写共享内存），`__syncthreads` 后所有列线程读取共享
    量化激活做 dp4a/sdot4 点积，量化开销降为 O(TM·K/128)/线程。
  - 行组循环（`rb += BM`）支持任意 TM，修复初版 TM>BM 行丢弃；共享内存
    大小固定为 BM×32 int8 + BM float，与 TM/scw 无关。
  - 尾块协作缺口修复：N 非 128 倍数时最后一个 block 有效线程数
    `active = min(128, N - blockIdx.x*128)` 可能小于 BM，量化单元按
    `active` 分摊（`rr += active` 循环），确保任意启动几何下结果正确。
  - 实测（RTX A3000，`bin/bench_moe_gemm CUDA`）：decode 形状（K=2048,
    rows=32）afmt=T 从 v1.8.8 的 ≈148 ms 降至 ≈0.69 ms（**≈215×**）；
    prefill 形状（K=768, rows=2048）afmt=T 从 ≈148 ms 降至 ≈9.1 ms
    （0.71 TFLOPS，**≈16×**，与 afmt=I8 的 0.60 TFLOPS 持平略优）。
- CPU 后端内置内核 OpenMP 并行化（`cpu_builtin_kernels.c`）：
  - v1.8.8 及之前 CPU 内置内核全部为纯串行循环，绕过了 `cpu_dispatch.c`
    中已有的 OpenMP 并行路径（该路径只加速通用 kernel 注册路径）。
  - 为 `builtin_moe_gemm`（tile 循环）、`builtin_gemm`（M 循环）、
    `builtin_topk_softmax`（T 循环）、`builtin_gemv` / `builtin_gemv_batch`
    （N 循环）、`builtin_attention`（M 循环）、`builtin_moe_gather`
    （pos 循环）、`builtin_moe_combine`（T 循环）添加
    `#pragma omp parallel for schedule(static)`（受 `ACE_CPU_USE_OPENMP`
    守卫，无 OpenMP 时退化为普通 for）。所有并行循环的外层迭代间无写竞争。
  - 实测（本机 CPU，`bin/bench_moe_gemm CPU`）：prefill 形状 afmt=T 从
    ≈5942 ms 降至 ≈442 ms（**≈13×**）；decode 形状 afmt=T 从 ≈92 ms 降至
    ≈10 ms（**≈9×**）；afmt=I8 同步提速 ≈3-9×。
- Vulkan 翻译器修复（`vulkan_type_utils.c`）：
  - `rewrite_c_casts` 在类型名与操作数之间补空格：C 转换 `(int)expr` 重写
    为 GLSL 构造器 `int (expr)` 时，若丢空格会输出 `intexpr` 被解析为标识符。
  - 记录工具链限制：本机 shaderc/spirv-cross 不支持 main 内 `shared` 声明
    （"shared not allowed in nested scope"），`ACE_SHARED` 必须 hoist 到
    main 外全局作用域。
- 验证：`MoE_Ops_Test` 336/336、`LLM_Ops_Test` 48/48、全量 `ctest` 24/24。

## 已完成（v1.8.8）

- `builtin_moe_gemm` afmt=T 路径性能深化：T 激活在每个 32 元素缩放块内做
  对称 int8 量化（块内 amax/127 动态缩放，round-to-nearest，饱和
  [-127,127]，与 `ace_llm_quantize_q8` 同语义），与解包权重 int8 用
  dp4a/sdot4 做 int32 点积，块末统一乘 (块缩放 x 权重缩放)。
  - CUDA/HIP 静态内核（`moe_device.h`，BM=4 行复用权重解码）；
    OpenCL/Vulkan 回退源码与 CPU 模拟实现逐位一致；测试主机参考
    （同步/异步用例、LLM e2e 参考）同步为相同语义，五端一致。
  - 新增基准工具 `tests/bench_moe_gemm.c`（`bin/bench_moe_gemm [设备]`）：
    MoE grouped GEMM decode/prefill 形状（afmt=T/I8）+ `ace_llm_moe_ffn_i8`
    全链路（Qwen4 类形状，T=8/512），输出 ms 与有效 TFLOPS。
  - 实测（RTX A3000）：prefill 形状 afmt=I8 ≈10.2 ms（0.63 TFLOPS）；
    afmt=T 静态内核路径 ≈148 ms（0.04 TFLOPS）。afmt=T 进一步提速
    （共享内存 staging、更大 BM）列为 v1.8.9 方向。
- 验证：`MoE_Ops_Test` 336/336、`LLM_Ops_Test` 48/48、全量 `ctest` 24/24。

## 已完成（v1.8.7）

- 内置 GEMM 内核命名统一为通用入口（不再把数据格式写进内核名）：
  - `builtin_gemm_i8` / `builtin_gemm_i8_a8` → `builtin_gemm`；`builtin_moe_gemm_i8`
    → `builtin_moe_gemm`。权重格式由 `fmt`（`ace_dtype_t`，当前
    `ACE_DTYPE_Q8_PACKED`）选择，激活格式由 `afmt`（`ace_act_fmt_t`：
    `ACE_ACT_FMT_T` / `ACE_ACT_FMT_INT8`）选择；后续新增权重或激活格式只需在
    后端内核内扩展分支，不再新增内核名。
  - ABI：`builtin_gemm(int M, int N, int K, int fmt, int afmt, T* x,
    signed char* xq, float* xsc, unsigned int* w, float* sc, T* y)`；
    `builtin_moe_gemm(int E, int N, int K, int TM, int cap, int fmt, int afmt,
    int* tile_expert, int* tile_row0, int* offsets, int* num_tiles,
    T* sorted_x, signed char* sorted_xq, float* sorted_xsc,
    unsigned int* w, float* sc, T* sorted_y)`。
  - 公共 API：`ace_builtin_gemm(dev, dtype, fmt, afmt, M, N, K, x, xsc, w, sc, y)`
    （`xsc` 在 `afmt=T` 时可传 NULL）、`ace_builtin_moe_gemm(dev, dtype, fmt,
    afmt, E, N, K, TM, cap, tile_expert, tile_row0, offsets, num_tiles,
    sorted_x, sorted_xsc, w, sc, sorted_y)` 及 `_async` 版本。
  - `builtin_moe_gemm` 新增 `afmt=ACE_ACT_FMT_INT8` 分组量化激活路径
    （CUDA/HIP 用 dp4a/sdot4，其余后端等价 int32 块累加），五端全部实现。
  - Vulkan 翻译器参数解析上限 16→24（`builtin_moe_gemm` 共 17 个参数）。
- 验证：`MoE_Ops_Test` 336/336（新增 `moe_gemm_a8` 5 组形状）；`LLM_Ops_Test`
  48/48；全量 `ctest` 24/24 通过。

## 已完成（v1.8.6）

- 新增 MoE 分组/变长 INT8 GEMM 内置内核 `builtin_moe_gemm_i8`（五端实现）：
  - ABI `(int E, int N, int K, int TM, int cap, const int* tile_expert,
    const int* tile_row0, const int* offsets, const int* num_tiles,
    const T* sorted_x, const unsigned int* w, const float* sc, T* sorted_y)`；
    按 `builtin_moe_tile_alloc` 的 tile 列表动态调度（`num_tiles[0]` 个有效 tile，
    `cap` 为启动网格容量），权重按专家分片堆叠 `w[E,N,kw]` / `sc[E,N,scw]`。
  - CUDA/HIP 静态编译（每线程一列 n、tile 内 BM=4 行复用权重解码，grid =
    (ceil(N/128), cap)）；OpenCL/Vulkan 自包含源码；CPU 等价模拟。
- 新增量化激活 INT8 GEMM 内置内核 `builtin_gemm_i8_a8`（五端实现）：
  - ABI `(int M, int N, int K, const signed char* xq, const float* xsc,
    const unsigned int* w, const float* sc, T* y)`；xq[M,K] int8 激活 +
    xsc[M,scw] 每 32 个 K 元素一个 float 缩放；每个 32 元素块内 CUDA 用
    `__dp4a`、HIP gfx906+ 用 `sdot4` 做 int32 点积累加，块末统一乘缩放；
    其余架构/OpenCL/Vulkan/CPU 使用等价 int32 标量累加。
- 新增可复用 LLM 算子头文件 `include/ace_llm.h`：
  - 可移植 DSL 内核 + host 内联封装：`ace_llm_rmsnorm`、`ace_llm_residual_add`、
    `ace_llm_swiglu`、`ace_llm_softmax`、`ace_llm_rope`（交错/半切分）、
    `ace_llm_embedding`、`ace_llm_quantize_q8`、`ace_llm_kv_quantize`。
  - 组合封装 `ace_llm_moe_ffn_i8`：一次调用完成 topk→route→tile_alloc→gather→
    gate/up 分组 INT8 GEMM→SwiGLU→down 分组 INT8 GEMM→combine 全链路。
- Vulkan 翻译器增强：`rewrite_c_casts` 支持多词 C 强转 `(signed char)` →
  `int8_t(...)`、`(unsigned char)` → `uint8_t(...)`；Vulkan 内核缓冲参数上限
  8→12（分组 GEMM 需要 8 个缓冲）。
- 验证：`MoE_Ops_Test` 扩展至 296/296（新增 moe_gemm_i8 5 组形状、gemm_i8_a8
  5 组形状与异步流用例）；新增 `LLM_Ops_Test`（48/48，覆盖全部算子与 MoE FFN
  端到端）；全量 `ctest` 24/24 通过。

## 已完成（v1.8.5）

- 新增 5 个内置内核，五端（CPU/CUDA/HIP/OpenCL/Vulkan）全部实现并注册，core 只保留名称表：
  - `builtin_moe_route`：ABI `(int T, int K, int E, int* idx, int* offsets, int* slot_map)`；
    `idx[T*K]` → 专家分组前缀和 `offsets[E+1]` + 槽位映射 `slot_map[T*K]`（组内按 (t,k)
    扫描顺序，跨后端完全确定）。CUDA/HIP 静态编译（单 block，E≤1024 时共享内存计数 +
    并行写槽位），OpenCL/Vulkan 自包含源码，CPU 等价模拟。
  - `builtin_moe_tile_alloc`：ABI `(int E, int TM, int* offsets, int* tile_expert,
    int* tile_row0, int* num_tiles)`；按专家顺序为每个专家分配 `ceil(n_e/TM)` 个 tile，
    输出 `tile_expert` / `tile_row0` 与总数 `num_tiles[0]`。
  - `builtin_moe_gather`：ABI `(int T, int K, int D, T* x, int* slot_map, float* weights,
    T* sorted_x, float* sorted_weights)`；dtype 支持 FLOAT32/FLOAT16/BFLOAT16，
    `sorted_x[slot,:] = x[t,:]`，`sorted_weights[slot] = weights[t*K+k]`。
  - `builtin_moe_combine`：ABI `(int T, int K, int D, T* sorted_y, int* slot_map,
    float* weights, T* out)`；`out[t,d] = sum_k weights[t*K+k] * sorted_y[slot_map[t*K+k], d]`。
  - `builtin_gemm_i8`：ABI `(int M, int N, int K, T* x, unsigned int* w, float* sc, T* y)`；
    Q8_PACKED 权重（每行 `(K+3)/4` 个打包字，每 32 个 K 元素一个 float 缩放），
    `y[M,N] = x * dequant(w)^T`，dtype 支持 FLOAT32/FLOAT16/BFLOAT16；CUDA/HIP 静态
    编译按 32 元素缩放块反量化、BM=4 token 复用权重。
- 公共 API：`ace_builtin_moe_{route,tile_alloc,gather,combine}` / `ace_builtin_gemm_i8`
  inline 封装（`include/ace.h`）与 `_async` 流版本（`include/ace_runtime.h`）。
- 后端内核缓存键修复：`ace_kernel_cache_key` 将内核名称哈希并入键，避免不同内置内核
  误用相同 id 时命中对方已编译产物；OpenCL/Vulkan 新内核 id 分配唯一值
  （OpenCL -2007..-2011，Vulkan -3007..-3011）；Vulkan `MAX_CACHED_KERNELS` 64→256，
  GLSL 调试打印改为仅在 `ACE_DEBUG_KERNEL=1` 时输出。
- 验证：新增 `MoE_Ops_Test`（route+tile_alloc、gather+combine、gemm_i8 多形状与
  FLOAT32/FLOAT16/BFLOAT16、topk→route→gather→combine 端到端、异步流，共 208/208）；
  `ctest` 23/23 通过（串行；并行 `-j4` 时多进程争用同一 GPU 会导致个别用例超时/失败）。

## 已完成（v1.8.4）

- 内置内核异步执行与 stream 支持：
  - 后端内置启动回调签名增加 `void* stream`（`NULL` 为同步语义，非空为后端原生流句柄）；
    `ace_kernel_invoke_async` 支持 builtin 分发；新增 `ACE_INVOKE_ASYNC` 宏与
    `ace_builtin_{gdn_step,gemv,gemv_batch,attention,topk_softmax}_async` inline 封装。
  - CUDA/HIP：非空 stream 直接 `cuLaunchKernel` / `hipModuleLaunchKernel` 入队，不同步
    （真正异步重叠）；OpenCL：`ocl_kernel_launch_stream` 入队到流队列不 `clFinish`；
    Vulkan：先等待流内先前工作再同步提交（顺序一致）；CPU：同步语义。
- decode split-KV 注意力（CUDA/HIP 静态路径）：当 `M*H < 64 && N >= 256` 时按每片
  256 token、最多 16 片拆分 KV，`builtin_attention_split_*` 将部分 `(max, den, acc)`
  写入 scratch，再由 `builtin_attention_combine_*` 合并；设备模板新增
  `ace_attention_split_body` / `ace_attention_combine_body` 与 6 个静态入口。
  `bench_attention HIP` decode FLOAT32 0.270→0.094 ms（约 2.9x）；新增 N=512/1024
  长序列 decode 测试。
- 新增内置内核 `builtin_topk_softmax`（MoE 路由 top-k softmax）：
  - 参数 ABI：`(int T, int E, int K, int normalize, float* logits, int* idx,
    float* weights)`；每 token 一行 `logits[T,E]` → `idx[T,K]`（降序，同分小下标优先）
    + `weights[T,K]`（数值稳定 softmax 概率；`normalize != 0` 时在 top-K 内重新归一化）。
  - 使用端：`ace_builtin_topk_softmax(dev, T, E, K, normalize, logits, idx, weights)`
    或 `ACE_INVOKE(dev, builtin_topk_softmax, ACE_DTYPE_FLOAT32, (size_t)T, ...)`。
  - CUDA/HIP：构建期静态编译 `builtin_topk_softmax`（`src/moe_device.h`，一 block 一
    token、block=128、块内归约 + K 轮 argmax；nvcc fatbin / hipcc hsaco），无
    nvcc/hipcc 时回退后端自有源码；CPU 等价模拟；OpenCL/Vulkan 自包含源码
    （一工作项一 token）。
  - 修复 Vulkan `vk_stream_destroy` 在流未提交过工作时无条件等待未触发 fence 的
    挂起问题（仅 `in_use` 时等待）。
- 验证：`ctest` 22/22 通过；新增 `MoE_TopK_Test`（8 组形状/normalize/tie/ACE_INVOKE
  × 8 设备，64/64）与 `Async_Stream_Test`（topk/gemv/attention 异步提交与同步，8/8）；
  `ACE_DEBUG_KERNEL=1` 确认 CUDA/HIP `builtin_topk_softmax` 走静态 fatbin/hsaco。

## 已完成（v1.8.3）

- 新增内置内核 `builtin_attention`（GQA + int8 KV cache 注意力，Qwen4 decode/prefill 热点）：
  - 参数 ABI：`(int M, int N, int H, int Hkv, int D, float scale, int causal, int winsz,
    T* Q, signed char* Kq, signed char* Vq, float* Ksc, float* Vsc, T* O)`；语义与
    `llm_attention_gqa_i8` 一致（GQA `hk=h/(H/Hkv)`、`k=Kq*Ksc`、`v=Vq*Vsc`、
    `cur=N-M+m`、causal `hi=min(N,cur+1)`、winsz `lo=max(0,cur-winsz+1)`、online softmax）。
  - 使用端：inline 封装 `ace_builtin_attention(dev, dtype, M, N, H, Hkv, D, scale,
    causal, winsz, Q, Kq, Vq, Ksc, Vsc, O)` 或 `ACE_INVOKE(dev, builtin_attention, ...)`。
  - CUDA/HIP：构建期静态编译 3 个入口（f32/f16/bf16），共享设备模板
    `src/attention_device.h`：一个 block 负责一个 `(m, h)`，block=1024 线程（decode 靠
    块内多 wave 并行掩盖 KV 延迟），wave 内 `shfl_xor` 归约 score、寄存器内 online
    softmax、跨 wave 共享内存合并；nvcc fatbin / hipcc hsaco 嵌入后端库，无 nvcc/hipcc
    时回退后端自有源码走 NVRTC/HIPRTC。
  - CPU：等价模拟；OpenCL/Vulkan：自包含源码（一个工作项处理一个 `(m,h)`）。
  - 基准 `bench_attention`（H=16 Hkv=4 D=128，Qwen-like）：
    - HIP：decode 92.3→0.270 ms（约 342x），prefill 118.2→4.50 ms（约 26x），
      sliding-window 23.1→0.079 ms；
    - CUDA：decode 34.3→约 0.9~1.9 ms（本机单次同步开销约 2 ms 且波动大），
      prefill 43.5→8.39 ms（约 5.2x）；`ACE_DEBUG_KERNEL=1` 确认走静态 fatbin。
- HIP INT8 GEMM `sdot4` 路径（`ACE_GEMM_DSL_HIP_I8`）：gfx906/908/90a/90c 用
  `__builtin_amdgcn_sdot4`，其余架构标量 4 字节乘加回退；`ACE_DISABLE_DP4A=1` 可强制
  回退通用路径做 A/B。`bench_gemm HIP` I8→F32 512×2048×1024 tb=0 3956→5978 GFLOPS（+51%），
  512×4096×4096 tb=1 3738→3515 GFLOPS（大 K 略低，待继续分析寄存器/占用率）。
- Vulkan 翻译器修复两处既有缺陷：
  - 按参数类型补齐 GLSL 扩展（int8/uint8/int16/uint16/int64/uint64/fp16/double），
    修复 FLOAT32 输出时 `signed char*` 参数缺 `GL_EXT_shader_8bit_storage` 的编译失败；
  - `if`/`while` 条件中裸数值标量参数自动改写为 `!= 0` / `!= 0.0` 比较，修复
    `causal && hi > cur + 1` 这类 C 风格布尔条件在 GLSL 下的 `int && bool` 编译失败。
- 修复 MoE 分组 GEMM 宏变量遮蔽：`k_gemm_grouped` 的专家索引 `_acege` 与
  `k_gemm_tile_off` 内装载循环变量同名，导致权重偏移错误（Vulkan got 38 expected 4）；
  GLSL / C / OpenCL 三处统一改名为 `_acegExp` / `_acegx`。
- 验证：`ctest` 20/20 全部通过（含原失败的 `LLM_Kernel_Test`、`GEMM_GROUPED_Test`）；
  `LLM_Kernel_Test` 新增 `builtin_attention` 覆盖（decode/prefill/window + D=64/128，
  inline 封装与 `ACE_INVOKE` 两种写法 × 8 设备 × 3 dtype）。

## 已完成（v1.8.2）

- 量化 GEMV 原语族整体「去原语、换 builtin」，统一为通用内置内核入口：
  - `builtin_gemv(dev, dtype, fmt, x, w, sc, y, N, K)`：`fmt` 为 `ace_dtype_t`
    （`Q4_K`/`Q5_K`/`Q6_K`/`Q4_0`/`Q8_0`/`Q8_PACKED`），非 `Q8_PACKED` 忽略 `sc`
    （可传 `nullptr`）；`builtin_gemv_batch(dev, dtype, fmt, x, w, y, N, K, M)`
    覆盖 small-M 投机解码验证窗口。不提供按格式拆分的独立 builtin 名称。
  - 使用端两种等价写法：inline 封装 `ace_builtin_gemv` / `ace_builtin_gemv_batch`，
    或 `ACE_INVOKE(dev, builtin_gemv, dtype, N, x, w, nullptr, y, N, K, fmt)`；
    `KInvoker` 新增 `nullptr_t` 构造以支持可选缓冲区传空。
  - 移除全部 `k_gemv_*` / `k_gemv_*_batch` 公共宏、`ace_launch_gemv_*` 与
    `ace_cpu_gemv*` 声明/实现；core 的 `engine_cpu_ops.c` 只保留 `reduce` /
    `prefix_scan` / `gemm_tile`，不再持有任何内置内核计算源码。
- 五端内置实现：
  - CPU：等价语义模拟（`cpu_builtin_kernels.c` 内解码 Q4_K/Q5_K/Q6_K/Q4_0/Q8_0/Q8_PACKED）。
  - CUDA / HIP：构建期静态编译 6 个入口（f32/f16/bf16 × gemv/batch），共享设备模板
    `src/gemv_quant_device.h`：8 元素分块、每 wave 4 行共享激活（batch 每 wave 2 行）、
    wave 内 shuffle 归约无块屏障，Q8_PACKED 走块内共享内存归约；nvcc fatbin / hipcc
    hsaco 多架构嵌入后端库，运行时直接加载，找不到编译器时回退后端自有 DSL 源码。
  - OpenCL / Vulkan：后端内置源码复用内部 GEMV DSL（不再向用户内核暴露原语）；
    非 `Q8_PACKED` 的空 `sc` 在参数绑定时以权重缓冲区占位。
- 修复与健壮性：
  - HIP `_ACEG_LDCG` 改为直接解引用（hipRTC 头文件缺少 `unsigned int*` 的 `__ldcg`
    重载），`GEMV_Q4K/Q5K/Q6K_Test` 在 HIP 上由失败转通过。
  - Vulkan / OpenCL 缓冲区分配按 16 字节对齐多分配并清零尾部：Q6_K 块 210 字节的
    最后一个缩放字节按 32 位字读取会越过逻辑长度 2 字节，Vulkan robust buffer access
    会读成 0（NVIDIA / llvmpipe 失败），填充后五端一致通过。
  - 修正 Q8_PACKED 网格为 `grid=N`（每 block 一行），而非 `ace_launch_1d(N,256)` 的
    `ceil(N/256)`。
- 验证：6 项 GEMV 测试各 24/24 通过（8 设备 × 3 dtype，含 Q4_K 的 `ACE_INVOKE` 路径
  与 small-M batch）；`ctest` 18/20，仅剩既有 `LLM_Kernel_Test` 与 `GEMM_GROUPED_Test`
  失败；`ACE_DEBUG_KERNEL=1` 确认 CUDA/HIP 走静态路径、不触发 NVRTC/HIPRTC。
  `bench_gemv_q4k HIP` M=1 151~206 GB/s，`bench_gemv_q8 HIP` 86~101 GB/s；本机 CUDA
  单次调用同步开销约 2 ms（与 GDN 旧路径一致），不代表内核吞吐。

## 已完成（v1.8.1）

- 重度性能瓶颈路径统一到 builtin：对比 `builtin_gdn_step` 与原语 `k_gdn_step`，
  builtin 在 CUDA/HIP 上更快（静态编译 fatbin/hsaco）、OpenCL/Vulkan 持平，
  因此保留性能最优的 builtin 实现方案。
- 移除 `k_gdn_step` 重度语义原语：删除公共 `k_gdn_step` 宏、`ace_launch_gdn_step`
  启动辅助、`ACE_GDN_*` 几何常量、`src/ace_gdn_dsl.h` 以及各端 DSL 注入；
  测试/benchmark 中的原语对比路径同步删除（`bench_gdn_step` 只对比 legacy 与 builtin）。
- 五端 builtin 实现完全自包含，core 不再持有任何内置内核计算源码：
  - CPU：等价模拟实现移入 `src/cpu/cpu_builtin_kernels.c`，删除 core 侧
    `ace_cpu_gdn_step`
  - OpenCL / Vulkan：S≤128 row-group 源码与 S>128 串行源码均内置在后端
    builtin 文件中；Vulkan 软件渲染器自动走无屏障串行路径
  - CUDA / HIP：保持构建期静态编译多架构 fatbin / hsaco
- 验证：`ACE_LLM_GDN_ONLY=1 ./bin/test_llm_kernels` 24/24 通过；
  `ctest` 15/20，5 项失败与既有基线一致。

## 已完成（v1.8.0）

- 新增「后端内置高性能内核（built-in kernels）」机制，用于 `k_xxx` 原语仍无法达标的高复杂度计算：
  - 核心侧只登记内核名并分发：`ace_builtin_kernel("name")` 返回与普通 `ACE_KERNEL`
    等价的句柄；注册表按 `(backend_name, kernel_name)` 索引，核心不持有任何计算源码
  - 各后端在 `ace_backend_init_extra()` 中调用内部接口 `ace_builtin_register()` 注册自己的
    实现；未实现的后端直接报 `ACE_ERROR_BACKEND`，不做隐式 JIT 回退，保证「定义即全端实现」
  - 不提供「查询某设备是否支持某内置内核」的公共 API；使用者无需了解设备差异
  - 使用端两种等价写法：`ACE_INVOKE(dev, builtin_gdn_step, ...)` 或 inline 封装
    `ace_builtin_gdn_step(dev, dtype, S, h_k, h_v, pair_mode, q, k, v, gate, beta, state, o)`，
    一份代码五端通用
- 首个内置内核 `builtin_gdn_step`，五端分别实现：
  - CPU：等价语义模拟（串行每列，无屏障）
  - CUDA / HIP：构建期静态编译。nvcc `-fatbin` 生成多架构 fatbin（sm_75/80/86/89/90 +
    compute_86），hipcc `--genco` 生成多架构 hsaco（gfx906/908/90a）；经 `cmake/bin2c.cmake`
    嵌入后端库，运行时 `cuModuleLoadData` / `hipModuleLoadData` 直接加载，彻底绕开
    NVRTC / HIPRTC。找不到 nvcc/hipcc 时回退到后端自有源码的运行时编译路径（仍属后端实现）
  - OpenCL / Vulkan：S≤128 复用 row-group `k_gdn_step` DSL，S>128 使用串行源码；
    软件 Vulkan 渲染器自动走无屏障变体
  - 内核几何采用合并访存的 row-group（block=(32,8)=256，`grid=(h_v,ceil(S/32))`），
    S≤128 每线程 16 个 state 寄存器快速路径，S>128 两遍扫描通用路径，任意 S 均有实现
- `bench_gdn_step` 新增 builtin 对比（Qwen4 geometry `S=128 h_k=16 h_v=32`）：
  CUDA FP32 339 GB/s vs `k_gdn_step` 114 GB/s（约 3x）；HIP 152 vs 130 GB/s（约 1.17x）；
  OpenCL 与原语持平（同一 DSL）
- `test_llm_kernels` 扩展 builtin 覆盖（inline 封装 ×2 pairing、`ACE_INVOKE`、S=32/160）：
  `ACE_LLM_GDN_ONLY=1` 24/24 通过；`ctest` 仍为 15/20，5 项失败与既有基线一致

## 已完成（v1.7.1）

- 新增 GDN step 语义原语 `k_gdn_step`：把示例内核 `llm_gdn_step` 升级为五端统一原语，
  使用端仍是一行 `k_gdn_step(q,k,v,gate,beta,state,o,S,h_k,h_v,pair_mode,work)`：
  - 采用 row-group 并行（CB=32 列/block、RG=8 行组/block、block=(32,8)=256 线程，
    `grid=(h_v, ceil(S/32))`），每线程只持 `S/RG ≤ 16` 个 state 寄存器，
    避免 Qwen4 `S=128` 时 `float s[128]` 在 CUDA/HIP 上 spill
  - `sk`/`o` 经 `work[256]` 共享内存归约；每 row-group 独立重算 delta，去掉一次屏障
  - `ace_launch_gdn_step(h_v, S)` 生成 2D 启动配置；CPU 参考后端改为无屏障的
    「每列一个 work-item 串行完成」实现，消除 OpenMP 共享内存竞态
  - Vulkan 软件渲染器（llvmpipe/softpipe/SwiftShader/lavapipe）改用无屏障串行 DSL 变体，
    硬件 Vulkan 设备继续走 row-group 快路径
  - 修复 Vulkan GLSL DSL 的 `while(0)`（GLSL 要求 bool 条件，改为 `while(false)`）
  - 修复 Vulkan `f32_to_f16` 与 OpenCL 同类的无符号指数下溢回绕 bug，并补齐
    `f16_to_f32` 的 subnormal 处理；GDN FLOAT16/Vulkan 由 `-inf` 转为正确值
  - 新增 `bench_gdn_step` 对比 legacy 自定义内核与 `k_gdn_step`；HIP(gfx906) 实测
    FP32 约 4x、Vulkan 硬件设备约 1.3~1.5x（CUDA 本机测量波动大，不作稳定结论）
  - `test_llm_kernels` 的 GDN 用例前移，避免既有 Vulkan attention 编译失败掩盖 GDN 覆盖；
    新增 `ACE_LLM_GDN_ONLY=1` 只跑 GDN：24/24 全通过（CPU/CUDA/OpenCL/4×Vulkan/HIP × 3 dtype）
  - `ctest` 仍为 15/20，5 项失败与 v1.7.0 基线一致（既有 Vulkan attention / GEMM_GROUPED /
    GEMV_Q4K/Q5K/Q6K），未引入新回归
- 剩余：GDN chunked scan、ab gate / out_norm 融合、每内核 launch bounds、wave32/64 自适应

## 已完成（v1.7.0）

- 新增 GDN（gated delta net）可移植核心算子，对齐 Qwen4-35B-A3B 的线性注意力层
  （48 层中 36 层为 GDN，prefill ~27% 最大单一热点）：
  - `llm_gdn_step`：delta-rule 状态递推（decay 先于 rank-1 更新，从更新后 state 读出），
    state `(S,h_v,S)` 布局 `(i,h,j)`，列并行免 barrier，一份源码五端；支持两种 head 配对
    `pair_mode=0` Qwen4 grouped / `=1` GGUF modulo
  - `llm_gdn_conv`：4-tap 因果 conv + SiLU + conv_state 原地左移（GGML-native 权重布局）
  - `llm_gdn_l2_norm`：末轴 L2 归一（`+eps` 作用于平方和）
  - `test_llm_kernels` 新增 4 个场景（step×2 pairing + conv + l2），CPU/CUDA/HIP/OpenCL
    × FLOAT32/FLOAT16/BFLOAT16 全通过；Vulkan 的 GDN 内核编译通过
  - 修复 OpenCL `f32_to_f16` 无符号指数下溢回绕 bug：小值（如 GDN readout ~1e-6）原被
    误转为 inf，改为有符号指数 + subnormal 处理；FLOAT16/OpenCL 由失败转通过
- 剩余：GDN chunked scan、ab gate / out_norm 融合、每内核 launch bounds、wave32/64 自适应

## 已完成（v1.4.0）

- 原生量化家族统一 GEMV：`ACE_DTYPE_Q4_K` / `Q5_K` / `Q6_K` / `Q4_0` / `Q8_0` / `Q8_PACKED`，
  统一入口 `k_gemv_quant` / `k_gemv_quant_batch`，用 `w = A * q + C` 归一化各格式的缩放与零点表达
  - DSL 从 4 元素分块升级为 8 元素分块：权重一次 64 位加载，元数据解码开销减半
  - 每 wave 4 行共享激活（M=1）、small-M 每 wave 2 行共享激活（M=4/8）；权重走 `__ldcg` 流式加载
  - CUDA/HIP/OpenCL 三端新增 `_ACEG_LDX8` 代码生成：native FP16 走 `__half2` / `half4`，BF16 走 `ushort4` + 位转换
  - `ACE_GEMV_QUANT_ROWS_PER_BLOCK=16`，CPU 转发层与 GPU batch 路径均改 grid-stride 行循环，修复漏行
  - 新增 `test_gemv_q5k` / `test_gemv_q6k` / `test_gemv_q4_0` / `test_gemv_q8_0`（CPU + CUDA 各 6/6 通过）
  - 修复生成代码缓冲区溢出（`conv_macros[2048]` 计入 `total_len`）与 BF16 `kmul`/`ksub` 重复注入（`test_dtype` 18/18）
- CUDA 12.9 实测（GTX 1050 Ti sm_61，`bench_gemv_q4k` 时间驱动预热/测量）：
  M=1/N=8192 FLOAT32 55.28 GB/s、FLOAT16 48.15 GB/s、BFLOAT16 47.56 GB/s；
  M=4/N=4096 FLOAT32 14.55 GB/s，M=8/N=4096 9.48 GB/s（BFLOAT16）
  - PTX/SASS 诊断确认瓶颈为 `x` 被重复读取而非算术指令，多行共享后 M=1 从约 29 提升到约 50 GB/s
- CUDA sm_61+ INT8 GEMM 自动切换 `__dp4a` 专用 DSL：A/B 按 `[行/列][K 组]` 打包 int8 进共享内存、
  int32 累加，内层 4 次 `__dp4a` 替代 16 次 FFMA；使用端 `k_gemm_tile(..., 1)` 一份源码不变
  - 512×4096×4096 tb=1 从 666.94 提升到 941.15 GFLOPS（+41.1%）；`ACE_DISABLE_DP4A=1` 可回退 A/B
  - `bench_gemm` 新增 INT8→FLOAT32 用例；`test_gemm_int8` 在两条路径下均 6/6 通过
- 新增可移植 MoE 分组 GEMM `k_gemm_grouped`：复用 `k_gemm_tile` 自动继承各后端优化，
  host 侧 `ace_group_layout` 按 64 对齐专家 token、`ace_launch_gemm_grouped` 启动；
  设备侧按 `BID_Y` 查专家并给 B 加 `e*K*N` 偏移；五端注入（OpenCL 裸展开、Vulkan `k_gemm_tile_off`）；
  修复 CPU 共享内存检测未识别新原语的问题；`test_gemm_grouped` CPU/CUDA 6/6 通过
- `docs/STRATA_QWEN4_GAP.md` 新增 3.2 / 3.3 / 3.4 节（量化 GEMV、CUDA INT8 dp4a、MoE 分组 GEMM）及实测数据

## 已完成（v1.3.0）

- 新增可移植 tiled GEMM 语义原语 `k_gemm_tile` 与启动辅助 `ace_launch_gemm(M,N)`：
  使用端一份 `ACE_KERNEL` 源码，五端自动适配
  - 块几何 64×64×16、每线程 4×4 寄存器块、FP32 累加、任意边界处理
  - 支持 `B[K,N]` 与 `B[N,K]^T`（LLM 投影权重布局）
  - HIP FLOAT16 路径使用 gfx906 `v_dot2_f32_f16`（`amd_mixed_dot`）
  - HIP BFLOAT16 使用位移转换替代软件库转换，并修正 K 循环展开导致的累加器溢出
  - CUDA FLOAT16（sm_70+）/ BFLOAT16（sm_80+）在代码生成阶段自动切换 `nvcuda::wmma` Tensor Core 路径（内部 128×128 块，启动时自动把 64×64 网格减半）
  - Vulkan `k_gemm_tile` 升级为 GLSL 共享内存分块路径（64×64 块，自动注入 shared 声明与屏障）
  - 新增 `GEMM_Test`（24/24）与 `bench_gemm` 吞吐基准；gfx906 实测 3.0~4.3 TFLOPS，CUDA FP16/BF16 WMMA 大形状实测约 4.7~5.6 TFLOPS
  - 设计文档 `docs/GEMM_DESIGN.md`（含 Tensor Core / rocWMMA 接入路线）
- 新增量化 GEMV 语义原语 `k_gemv_q8`（打包 INT8 权重 + 每 32 元素 float 缩放，五端统一）与 `GEMV_Q8_Test`、`bench_gemv_q8`；Vulkan 支持同内核混合参数指针类型
- 新增 `docs/STRATA_QWEN4_GAP.md`：对照 Strata-gfx906/Qwen4-35B-A3B 热点的差距分析与改进顺序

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

1. **GEMM 性能深化（按后端自动选择，保持使用端不变）**
   - 大线程块（8×4/8×8 分块）与寄存器预算控制，配合双缓冲/异步加载（CUDA cp.async、HIP 向量加载）。
   - CUDA Tensor Core 路径已接入基础 WMMA（FP16/BF16）；继续优化大 tile、双缓冲与 TF32/PTX MMA。
   - AMD MFMA / rocWMMA 路径（gfx908+ 自动启用；gfx906 继续使用 `v_dot2_f32_f16`）。
   - INT8/INT4 量化 GEMM：CUDA `dp4a` 已完成；继续补 HIP `v_dot4_i32_i8` 与反量化加载辅助，并评估 CUDA INT8 Tensor Core 路径。
   - 量化 GEMV 已覆盖 Q4_K/Q5_K/Q6_K/Q4_0/Q8_0/Q8_PACKED，并实现 8 元素分块与多行共享激活；继续补 IQ4_XS/Q3_K/Q2_K。
   - `k_gemm_grouped` 已支持按 64 对齐的专家偏移/变长 M；继续做 tile 按实际 token 数动态分配与 combine 辅助。
   - OpenCL `k_gemm_tile` 地址空间错误已修复（`ACE_GEMM_GLOBAL`）；OpenCL 全后端崩溃（原误判为 GEMV DSL 段错误）根因已查明并修复：Intel UHD 630 声明支持 `cl_khr_subgroups` 但其 `sub_group_*` 内建在 `clBuildProgram` 触发驱动段错误。现默认走可移植 workgroup fallback（`ACE_OCL_SUBGROUPS=1` 可强制启用原生 subgroup），并按需注入 DSL。20/20 测试全通过。
   - Vulkan GLSL 量化 GEMV 同步 8 元素分块与子组归约。
   - MoE 分组 GEMM（专家偏移/变长 M）与 attention 模板（在线 softmax、int8 KV、窗口掩码）。
   - 混合输出 dtype（BF16/FP16 输入 + FP32 输出或反向）与 epilogue 融合（bias/激活/量化）。
   - 小 M 形状（decode/GEMV）与 split-K/Stream-K 支持。
2. **块内归约与 LLM 内核**
   - 用已提供的 `k_reduce_sum`/`k_prefix_scan` 重写 RMSNorm/softmax 的行并行版本。
   - 为 QKV 投影、SwiGLU、MoE expert 矩阵乘提供基于 `k_gemm_tile` 的可复用内核写法。
3. **OpenCL/Vulkan 补齐**
   - Vulkan GEMM 已接入共享内存分块路径；继续优化大 tile、向量化装载与转置布局。
   - OpenCL 动态本地内存与 FP16 向量化优化。
4. **CPU 块级调度性能**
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
