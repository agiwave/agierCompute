# AgierCompute 后端状态

## 后端实现状态

| 后端 | 状态 | 说明 |
|------|------|------|
| CUDA | ✅ 完整 | NVRTC 运行时编译，表驱动架构 |
| HIP | ✅ 完整 | hipRTC 运行时编译，表驱动架构，支持 AMD gfx906 等架构；静态编译内置内核（hsaco）启用，offload 架构默认按本机 GPU 自动检测（`-DACE_HIP_ARCHS="gfx906;gfx90a;..."` 可覆盖，无 GPU 的构建机回退 gfx906/908/90a） |
| OpenCL | ✅ 完整 | 运行时编译，表驱动架构 |
| Vulkan | ✅ 完整 | SPIR-V 编译（需 shaderc），表驱动架构 |
| CPU | ✅ 完整 | 宏展开为源码字符串 + C++ 类模板，统一内核直接执行 |
| Metal | ❌ 未实现 | 未实现 |

## 内置内核性能（HIP/gfx906 实测）

### Q8_PACKED GEMV（v1.10.0，核心优化见 docs/QWEN4_ROOFLINE_2026-12.md §3.6b）

**核心优化**：
- `uint4` 一次读 16 个 int8 权重，`AceXLoader::load_aligned` 向量加载 8 元素激活
- 每 wavefront 处理 RQ=2/1 行，激活在行间复用；host/device 共享几何公式
- 持久 grid 上限每 CU 2 个 block（v1.16.0 起，原为 512；见更新日志）+ grid-stride；
  回退 HIPRTC/NVRTC DSL 单独保持 `grid=N`
- 有符号字节解包用"左移 24-js + 算术右移 24"（每元素 2 条指令）。v1.23.0 复测
  移位更快（N=8192 F16 470 → 531 GB/s），见更新日志；v1.10 时代的
  "掩码+条件减法更快"结论已过期
- v1.17.0：F32 激活在 block 起始搬进 LDS（`ace_gemv_stage_x_f32`），主循环从
  LDS 读激活（只对 F32 且 K<=4096 启用，F16/BF16 无收益不启用）

**性能数据**（MI50 / gfx906，`bench_gemv_q8 HIP`，K=4096）：
| 形状 | v1.23.0 | 之前 |
|------|---------|------|
| FLOAT32 N=4096 / N=8192 | 388 / 537 GB/s | 366 / 452 |
| FLOAT16 N=4096 / N=8192 | 379 / 531 GB/s | 372 / 470 |
| BFLOAT16 N=4096 / N=8192 | 385 / 570 GB/s | 360 / 460 |

`bench_strata HIP` decode 投影（v1.23.0，两轮）：2048→8192 464~469 GB/s
（0.041 ms），2048→4096 335~367 GB/s（0.027 ms），4096→2048 279~302 GB/s
（0.032 ms），head 2048→248320 736~759 GB/s（0.76 ms）。小形状
（2048→512、512→2048 约 0.015 ms）在启动地板上，不受解包方式影响。

**batch 说明**：`builtin_gemv_batch` ABI 没有 `sc` 参数，五端统一不支持
`Q8_PACKED`（返回 `ACE_ERROR_INVALID`），旧 462~534 GB/s 数字是无效空转，已删除。
受支持的 Q4_K batch 见下节（v1.12.0/v1.13.0 后 M=7 为 64~72 GB/s）。

**正确性**：GEMV_Q8_Test 24/24 全绿（覆盖 K=1/33/48/70/256 尾部/非整缩放块形状）

### K 量化单列 GEMV（Q4_K / Q5_K / Q6_K，v1.14.0 / v1.15.0）

decode（M=1）主路径 `ace_gemv_kquant_fast`（`src/gemv_quant_device.h`）：
一份共用骨架 + 每个格式一个解码器（`AceQ4KFastDec` / `AceQ5KFastDec` /
`AceQ6KFastDec`），CUDA/HIP 共用同一份设备端代码，host 只各算 grid。

**根因（A/B 实测 + 指令构成分析，MI50 gfx906）**：旧的
`ace_gemv_quant_body<AceFmt*>` 每 8 个元素都重算 super-block 基址、`b/kk/j/g`
与量化字偏移，再用非对齐拼字读出载荷，并在寄存器里逐元素合成 `w = A*q + C`
再乘激活。N=8192/K=4096/F16 单列：Q4_K 205.8、Q5_K 167.0、Q6_K 90.1 GB/s。

**新路径**（K%256==0、K>=1024、K/32 至少一个 wavefront、x/wq 16 字节对齐时
启用，否则回落通用路径）：
- 每 lane 一次处理 32 个元素。因为 `waveSize*32` 是 256 的倍数，lane 在
  super-block 内的布局（`j`、`g`、量化字偏移、半字节/位位置）与 K 循环无关，
  全部提到循环外；
- Q4_K/Q5_K 的块步长 144/176 字节都是 16 的倍数，块内载荷是一次 `uint4` 读
  （Q4_K 相邻两个 lane 命中同一段 32 字节，半字节各取一半）；Q6_K 的 210 字节
  步长只保证 2 字节对齐，沿用 32 位拼字读，高位与低位在同一整字里合成；
- 改用点积形式：`y += A*Σ(x·q) + C*Σx`。`Σx` 每轮只算一次、RQ 行共享，
  每元素只剩 移位 + 掩码 + 转 float + FMA 各一条；
- 每 wavefront 处理 RQ=4/2/1 行（按 N 选），激活加载一次在行间复用；
- host grid 限制成**每 CU 2 个 block** 的持久块（整张 grid 一次驻留），
  两条路径都是行组 grid-stride，所以任何 grid 都正确；
- Q5_K/Q6_K 走各自的内核入口（`builtin_gemv_q5k_*` / `builtin_gemv_q6k_*`）：
  三条快路径都内联进同一个入口会让寄存器分配取三者的并集，MI50 实测 Q4_K
  的 F32/BF16 从 317/344 掉到 230/250 GB/s、Q6_K 的 F16 从 455 掉到 360。
- v1.17.0：F32 激活在 block 起始搬进 LDS（同 Q8 系列的做法），主循环从 LDS
  读 32 个 float。K 量化每元素权重只有 0.56~0.82 字节，F32 激活的字节数是
  权重流的 5~7 倍，重复读原来全落在 L1 上与权重流争端口。

**性能**（`bench_gemv_q4k HIP <fmt>`，K=4096，M=1，MI50）：

| 格式 | 形状 | 优化前 | v1.15.0 | v1.17.0（F32 走 LDS） |
|------|------|--------|---------|------------------------|
| Q4_K | FLOAT16 N=4096 / N=8192 | 158.7 / 205.8 GB/s | 281.4 / 358.8 GB/s | 281.1 / 358.7 GB/s |
| Q4_K | BFLOAT16 N=8192 | 204.8 GB/s | 344.8 GB/s | 344.4 GB/s |
| Q4_K | FLOAT32 N=4096 / N=8192 | (未测) / 213.0 GB/s | 247.7 / 317.3 GB/s | 278.7 / 363.4 GB/s |
| Q5_K | FLOAT16 N=4096 / N=8192 | 136.3 / 167.0 GB/s | 324.8 / 413.7 GB/s | 324.6 / 413.6 GB/s |
| Q5_K | BFLOAT16 N=8192 | 165.7 GB/s | 291.9 GB/s | 291.5 GB/s |
| Q5_K | FLOAT32 N=4096 / N=8192 | (未测) / 176.5 GB/s | 221.0 / 268.9 GB/s | 233.5 / 297.4 GB/s |
| Q6_K | FLOAT16 N=4096 / N=8192 | 75.3 / 90.1 GB/s | 293.9 / 360.4 GB/s | 293.6 / 360.2 GB/s |
| Q6_K | BFLOAT16 N=8192 | 90.0 GB/s | 366.0 GB/s | 366.3 GB/s |
| Q6_K | FLOAT32 N=4096 / N=8192 | (未测) / 90.8 GB/s | 250.9 / 310.5 GB/s | 292.0 / 388.0 GB/s |

**余量（已实测的边界，未做）**：把解码全部去掉、只留权重流的对照实验在 Q4_K
同形状是 409 GB/s，即当前内核已到该几何下访存上限的 88%；同形状 Q8_0 单列
507 GB/s。再往上需要把激活量化成 Q8_1 用 `v_dot4_i32_i8` 做整数点积
（Strata/llama.cpp 的做法，每元素约 1 条指令），代价是激活量化精度（F32 用例的
1e-3 容差会顶不住），留作单独评估。

**正确性**：GEMV_Q4K/Q5K/Q6K_Test 各 18/18 全绿（Q4_K 补 512×4096、4096×1024，
Q5_K/Q6_K 补 512×2048（RQ=2）、4096×2048（RQ=4）；原有 N=37/1/9/16 覆盖通用
回退路径）。

### small-M batch GEMV（v1.12.0 / v1.13.0）

投机验证窗口（M=2..8 行激活共享一次权重解码）的主路径
`ace_gemv_quant_batch_lds_body` / `ace_gemv_q4k_batch_lds_body`。

**根因（rocprofv3 + ISA 统计，MI50 gfx906）**：
- 旧实现每个行组都把 M 行激活从全局/L1 重读一遍：K=4096、M=7 时激活读取量
  约为权重字节的 12 倍，而 gfx906 的 L1 只有 16KB，装不下 M×K 激活；
  31% 的周期停在内存单元，VALU 发射率仅约 0.2/cycle。
- v1.12.0 每个 8 元素块的 ISA 里 422 条指令中只有 128 条是真正的 FMA
  （3.3 条/MAC），其余是每次重算的 super-block 基址、`b/kk/j` 与
  `j<4 / j>=4` 两条缩放取法。

**做法**：
- 激活按 `SLAB=512`（Q4_K 专用路径为 `8*waveSize`）切片、block 内协作转 fp32
  写入 LDS，权重仍从全局流式读取、每字节只读一次；激活的重复读取落在 LDS。
- `__launch_bounds__(256, 4)`（64 VGPR、4 waves/SIMD）：占用率比省 spill 更重要，
  MI50 上把 M=8 从 0.161 压到 0.117 ms（代价是约 80~90 个 VGPR spill）。
- MPAD 按 M 选 2/4/8；Q4_K 且 MPAD<=4 走专用路径（super-block 基址与
  `j/g/l0/p0` 提到 K 循环外、缩放用 cndmask 无分支），MPAD=8 走通用路径
  （专用路径在 4 waves/SIMD 目标下退化，实测 0.344 ms）。
- `ace_bf16bits_to_f32` 改走 `__bfloat162float`：原 `uint_as_float(u<<16)` 在
  gfx906 上展开成逐元素移位/掩码，batch M=8 实测 166 us → 119 us。

**性能**（`bench_gemv_q4k HIP`，N=4096 K=4096 Q4_K，MI50）：
| 形状 | v1.11 | 现测 |
|------|-------|------|
| FLOAT16 M=4 | 0.170 ms | 0.077 ms |
| FLOAT16 M=8 | 0.279 ms | 0.117 ms |
| BFLOAT16 M=8 | 0.178 ms | 0.118 ms |

`bench_strata HIP` GEMVb Q4_K M=7：2048→8192 0.134 ms / 71.7 GB/s
（改前 0.199 ms / 48.1），4096→2048 0.075 ms / 63.6 GB/s（改前 0.144 / 33.5）。
剩余差距：fp32 FMA 指令下限约 1.5 条/MAC，当前 3.3 条/MAC、发射率约 0.5/cycle，
再往下需要 int8 dp4a（激活需先量化，精度待评估）。

**回退条件**：`M>8`、`K%8!=0`、`Q4_0`、以及 `Q8_0` 的 `K%32!=0`/`M>8`/`N<64`
仍走旧 `ace_gemv_quant_batch_body`（Q8_0 的整块形状见下面 v1.36.0 那一节）；
`Q5_K/Q6_K` 走通用 LDS 分块路径。

#### Q8_PACKED 的 small-M（v1.25.0）

投机验证窗口的投影 / head / 共享专家都是 Q8_PACKED，而旧的 batch ABI 里没有
行缩放 `sc`，五端一律 `ACE_ERROR_INVALID`——等于没有这条路径。

**API**：仍是唯一的 `ace_builtin_gemv_batch(dev, dtype, fmt, x, w, sc, y, N, K, M)`
（`include/ace.h`）。`ACE_DTYPE_Q8_PACKED` 用 `sc`（每行 `(K+31)/32` 个 float），
其余格式传 `NULL`。按格式换函数的事由后端 launcher 自己分流，调用方不感知：
Q8_PACKED 走带缩放的静态入口 `builtin_gemv_batch_q8`，其余把参数表压回 7 项
交给原内核（原内核源码与行为一字未改）。

**做法**：`ace_gemv_q8_batch_lds_body`（`src/gemv_quant_device.h`），与 Q4_K 的
LDS 分块同构——激活按 `SLAB=512` 切片进 LDS、每 wave `R=2` 行、每 8 元素块解
`R` 行权重后对 `MPAD` 行激活做 FMA。Q8_PACKED 的 8 元素块正好 2 个字（一次
`uint2` 读），整块共用一个缩放，符号扩展用左移 24 + 算术右移 24。`MPAD` 按 M
精确取 1/2/3/4/8（用大一档就是白算 FMA）。`K%8!=0` 或 `w` 非 8 字节对齐回退
`ace_gemv_q8_batch_rows`（每 wave 一行、M 行顺序、标量尾）。

**性能**（`bench_gemv_q8 HIP`，F16，iters=10，权重字节只算一次）：

| 形状（Qwen4 decode 实际用的） | M=1 | M=2 | M=3 | M=4 |
|------|-----|-----|-----|-----|
| 12352×2048 GDN 融合投影 | 0.079 ms / 360 GB/s | 0.091 / 312 | 0.110 / 258 | 0.116 / 246 |
| 5120×2048 QSA 融合投影 | 0.048 / 247 | 0.050 / 237 | 0.059 / 199 | 0.059 / 199 |
| 2048×4096 out 投影 | 0.060 / 158 | 0.058 / 162 | 0.071 / 132 | 0.065 / 144 |
| 248320×2048 lm head | 1.085 / 527 | 1.285 / 445 | 1.628 / 351 | 1.777 / 322 |

同样形状做两次单列调用要 2×0.079=0.158 ms，M=2 一次 batch 是 0.091 ms，
即投影层面 2 token 只多付 15%。**小 N 是地板**：N=2048/512/256 时 batch 只有
130~250 GB/s，明显低于单列内核的同形状（335~367 GB/s），所以 M=1 的 batch
比单列慢约 30%，小 N 的调用（router、共享专家）也吃这个地板。

**正确性**：`test_gemv_q8` 新增 5 个 batch 形状（16×256 M=2、24×512 M=3、
9×40 M=5、37×70 M=4 走回退、7×33 M=1），三档 dtype × 全部后端。

#### Q8_0 的 small-M（v1.36.0）

Q8_0 的 batch 一直是旧实现 `ace_gemv_quant_batch_body<AceFmtQ80>`：每 wave 只解
2 行权重，其余列把整行激活重读一遍，且解码走 `AceFmtQ80::load8` 的逐字节拼字
（每 8 元素 6 次以上带分支的字节读）。这正好是 Strata 侧 A/B 里 ace 落后最多的
一格——2048→8192 的 6 列 261 us，Strata 的 `native_mmvq` 98.2 us
（`Strata-gfx906/engine/docs/ACE_INTEGRATION.md`）。

**做法**：`ace_gemv_q8_0_batch_lds_body`（`src/gemv_quant_device.h`），几何与
Q8_PACKED 的 LDS 分块同构——lane 在 K 上协作、一行的权重读是连续的、激活按
`SLAB=512` 切片搬进 LDS；每 wave `R=4` 行、`MPAD` 按 M 取 2/4/6/8。解码换成
单列快路径那套「2 字节对齐的 32 位读」（`ace_ld_u32_b2`：每 8 元素 2 次读 +
每 32 元素一次块头）。**两件必须一起改**：v1.27.0 只搬 LDS 分块、留着旧的
逐字节解码，实测反而更慢（2048→512 的 4 列 28.9→20.5 GB/s），所以当时回退了。

**入口**：新增静态入口 `builtin_gemv_batch_q80_f32/f16/bf16`（同一份 hsaco /
fatbin 里的新函数入口，API 与参数表不变），`fmt=Q8_0 && K%32==0 && M<=8 && N>=64`
时由 launcher 选它，其余形状仍走原通用 batch 路径（`ACE_BQ80=0` 可强制旧路径做
同日对照）。block=256（4 wave、每块 16 行）：实测 256 线程优于 128/64 线程
（2048→8192 的 6 列 118.4 / 132.7 / 223.2 us），也不再按 N 自适应。

**性能**（`bench_gemv_q8_0 HIP <cols> batch`，F32 激活，MI50，us；括号是同一
构建 `ACE_BQ80=0` 的旧路径）：

| 形状 | M=1 | M=4 | M=6 |
|------|-----|-----|-----|
| 2048→8192 | 55.9（167.3）| 84.5（221.6）| **118.9（256.8）** |
| 2048→4096 | 33.8（90.3）| 51.6（124.3）| 71.1（142.4）|
| 2048→2048 | 27.3（56.4）| 37.9（76.6）| 46.6（83.7）|
| 4096→2048 | 38.9（86.0）| 52.9（112.5）| 73.9（139.3）|
| 2048→512 | 11.1（18.4）| 17.3（23.6）| 23.4（29.1）|
| 512→2048 | 10.1（30.8）| 19.1（34.9）| 26.1（40.1）|
| 4096→4096 | 61.1（139.4）| 80.7（188.4）| 113.1（232.0）|

即 6 列全形状 1.2~2.2 倍、M=1 最多 3.0 倍。F16/BF16 的 6 列同形状
（2048→8192 … 4096→4096）：115.3 / 93.6 与 101.0 / 93.9 us，与 F32 同量级。

**正确性**：`test_gemv_q8_0` 新增 5 个 batch 形状（64×128 M=6 走新路径、
37×128 M=3、70×70 M=4 与 1×32 M=8 走回退、33×256 M=1），三档 dtype ×
全部后端（CPU/CUDA/HIP/Vulkan）。求和顺序变了（每个 8 元素块一个部分和），
逐元素解码语义不变，测试用整数数据逐位一致。

### MoE GEMM（v1.8.9 staging 优化）

- HIP 静态编译启用 `__builtin_amdgcn_sdot4` 加速
- decode 投影：60.7 ms → 3.06 ms（+1983%）
- prefill MoE：148 ms → 10.35 ms（+1430%）

### T=1 专家 FFN 两段（decode 的 MoE 主路径，v1.37.0）

引擎 decode 的 MoE 不走 `builtin_moe_gemm`，而是 `ace_llm_moe_gu`（gate/up +
SwiGLU）+ `ace_llm_moe_down`（down + combine）两段：Qwen4 一层是 8 个路由专家
加共享专家，全部权重只读一遍，所以这两段就是纯权重带宽。

**口径**（`bench_moe_gemm HIP`，新增 `gu`/`down` 两行；MI50/gfx906，F16 与
F32 各一份，权重 int8 + 每 32 元素一个 float 缩放，Ktop=8 与 9 两档）：

| 段 | 形状 | v1.37.0 前 | 现测 |
|----|------|-----------|------|
| down | Ktop=8 H=2048 I=512 **F32** | 36.13 us / 261.2 GB/s | **25.68 us / 367.5 GB/s** |
| down | Ktop=8 H=2048 I=512 F16 | 21.53 us / 438.3 GB/s | 21.54 us / 438.1 GB/s（不变） |
| gu | Ktop=8 H=2048 I=512 F32 / F16 | 35.2 / 33.2 us | 35.1 / 33.4 us（不变） |
| gu | Ktop=9（含共享专家）F16 | 37.8 us | 37.8 us / 561.9 GB/s |

- **down 的 F32 快路径**（`ace_moe_dec_down16x2_body`）：原来 dn16 每个
  (行, 专家) 都把 16 个元素的激活读一遍，I=512 时激活字节与权重字节 1:1 争
  同一个 LSU 端口；改成半个 wavefront（32 lane）承担 2 行后激活只读一次被
  两行复用、每专家的连续段从 1 KB 变 2 KB。累加顺序与 dn16 相同，输出逐位
  一致。F16 的激活只有一半字节，dn16 反而快 6%，所以 F16 不换
  （`ACE_MOE_DOWN_X2=0` 可回退做同日对照）。这条快路径目前只在 HIP 上启用：
  CUDA 仍走 dn16（本次没有 NVIDIA 卡可验证，不把未测过的路径放进默认）。
- **顺手修掉一个会算错形状的判据**：dn16 / dn16x2 内层只有 `I/512` 轮、
  没有尾部补齐，而 launcher 原来只要求 `I%16==0`——`I=768`（Qwen3.6 的
  n_ff）会被误选，算出来的整行都是错的。现在要求 `I%512==0`，其它 I 走
  8 元素/lane 的通用入口（有尾部循环）。
- **gu 已接近带宽上限**：F16 565 GB/s、F32 538 GB/s（同机 Q8_PACKED 单列
  GEMV 2048→8192 为 27.7 us / 682 GB/s）。试过把整行激活搬进 LDS
  （v1.17.0 给单列 GEMV 做的同一件事）：F16 33.2 → 35.1 us，**更慢**，
  已回退——激活本来就在 L1，LDS 版多付了一次屏障和共享内存读。
- **正确性**：新增 `test_llm_ops` 的 `moe decode ffn`（三档 dtype × 两个形状
  × 全部后端，含 `idx=-1` 的空 slot）。CPU 与 HIP 全绿；Vulkan 跳过——这个
  头文件内核的可移植源码仍不能被 shaderc 编译（`main:190: boolean expression
  expected`，本次之前没有用例覆盖到它）。
- 同时补上 CPU 可移植内核的 `e < 0` 跳过（GPU 内置版本一直有，CPU 版读取
  越界，属实测发现的缺陷）。

#### v1.38.0：topk 的 K 轮去掉一半 shuffle（默认开启，逐位一致）

`builtin_topk_softmax_w4`（E ≤ ws*4 的 MoE 路由）每轮 top-K 原来要在 6 步蝶形里
同时交换 `(float 值, int 下标)` 两个量。gfx906 上一次 `__shfl` 实测约 80 个
周期，K=8 的 8 轮 × 6 步就是 5.8 us，占了整个内核的六成。现在只对**值**做
float 蝶形（6 步），蝶形结束后每个 lane 都知道 `bv`，下标改用
`__ballot(自己的值 == bv && 该位置可用)` + `__ffsll` 在整 wave 内一次定出，
同分取最小编号——与原比较器（值降序、同值小下标优先）逐位一致。

- 图内重放（同一内核连续 200 次，排除主机发射）：**9.67 → 6.68 us/call**。
  空内核在同一图里的地板是 1.32 us。拆开看：只做 float 蝶形 3.62 us，
  带下标蝶形 9.47 us，`expf` 占其中 1.6 us。
- 走 ace 的微基准（`/tmp` 探针，同日同 harness）：`topk E=256 K=8`
  **12.06 → 9.21 us/层**。
- 整模型 `bench_qwen4_decode HIP`（同一可执行文件，交替替换后端 .so 做同日
  A/B，4 轮）：**9.514 → 9.405 ms（−109 us，105.0 → 106.3 tok/s）**。

#### v1.38.0：down 的 int8 激活 + dp4a（默认关闭，`ACE_MOE_DOWN_I8=1`）

Strata 的量化点积全走 dp4a（int8 权重 × int8 激活），而 ace 的 decode 专家段
是 int8 权重 × F16 激活、每元素「左移 24 + 算术右移 24」符号扩展再 float
FMA。新增 `ace_moe_dec_down16_i8_body`：块首把 `Ktop*I` 个激活按 32 元素量化
进 LDS（不额外启动内核），主循环用 `v_dot4_i32_i8`。

- **down 段**（ace 的 MoE 探针，同日 A/B）：**21.05 → 20.13 us（448 → 469 GB/s）**。
- 独立内核探针（hipcc 单编、不含主机发射）：21.8 → **19.5 us（433 → 485
  GB/s）**；把量化那一步去掉是 17.0 us / 557 GB/s，说明每个 block 重读一遍
  激活（8 KB，256 个 block）是这块收益的主要代价，而量化自身必须留在这条
  路径上（单独一个量化内核要一次 3.9 us 的发射，比省下的还多）。
- **整模型不可测**：`ACE_MOE_DOWN_I8` 开/关各 5 轮交替，9.3506 vs 9.3442 ms
  （差 6 us，低于噪声），尽管内核探针与 MoE 探针都显示这一段在变快。默认
  关闭，等找到端到端能兑现的形态（例如把量化并进 gu）再讨论打开。
- **数值**：与「同一套 int8 量化」的参考实现只差 0.05%（实现正确）；量化本身
  在随机激活 + 随机权重上最大相对差约 14%（大量抵消），真实 SwiGLU 激活约
  1%。所以默认路径保持逐位一致，这条路径 opt-in，并新增 `test_llm_ops` 的
  `moe decode ffn i8 down`（对比量化参考、容差 2e-2、只跑 HIP）。
- 结论：**T=1 的专家段不是 ALU 瓶颈**（8.4M MAC/层在 20 us 里只有 6% 的
  ALU 占用），dp4a 这类指令效率手段在这里换不到时间；它对应的是 Strata 在
  prefill/批量形状上的优势。

### 对标 Strata Qwen4 q4_lite

- **decode 投影**：大中形状已接近 Strata 同形状（2048→8192 ~438 vs ~453 GB/s，
  2048→4096 ~345 vs ~351 GB/s，4096→2048 ~293 vs ~293 GB/s）
- **MoE 专家 FFN（T=1、一层、top-8、H=2048/I=512，第五次 A/B）**：ace 两个内核入一条流
  61.9 us / 458 GB/s，Strata 同精度 70.4 us / 380 GB/s（ace 快 1.14 倍；加上 Strata 的
  输入激活量化是 1.31 倍）。**但 Strata 真实量化（Q4_K/Q5_K）62.4 us**，字节少 43%——
  ace 缺 Q4_K/Q5_K 专家内核，这是这条线现在最大的缺口。
- **batch**：Q8_PACKED batch ABI 缺 `sc`，五端返回 INVALID；Q4_K batch（M=7）
  2048→8192 71.7 GB/s、4096→2048 63.6 GB/s（v1.12.0/v1.13.0 前为 48.1 / 33.5）
- **attention**：D=256 已可运行（bench_strata M=1 N=4096 0.305 ms / 220 GFLOPS）。
  D=128 的 decode 已做 GQA 合并（v1.11.0，bench_attention HIP M=1 N=2048
  0.057 ms）；prefill（M>=16）两侧都走融合式 flash 路径，同一形状 HIP
  0.29 ms / 7.2 TFLOPS、CUDA 0.61 ms / 3.4 TFLOPS。
  v1.30.0 起长上下文有稀疏入口 `builtin_attention_sel`：同一形状（H=16 Hkv=2
  D=256）prefill 32k 每层 256.5 → 18.0 ms、decode 128k 1.425 → 0.146 ms，
  见上面的更新日志。（数字是 2048 个位置已知时的注意力本身，不含 indexer。）
- **indexer（选择端）**：v1.32.0 起 `builtin_qsa_block_score` +
  `builtin_qsa_block_topk` 补上「选哪些位置」。同形状（Hq=4 D=128 块 4
  预算 2048）MI50 每层：prefill 32k 8.2 ms（打分 7.44 + 选择 0.76）、
  decode 32k 0.22 ms、decode 128k 0.58 ms。所以一层 attention 的实际总时间
  是 indexer + 稀疏注意力：prefill 32k 为 8.2+18.0 = 26.2 ms（对 dense
  256.5 ms，9.8×）、decode 128k 为 0.58+0.15 = 0.73 ms（对 dense 1.425 ms，
  2.0×）。decode 的长上下文里 indexer 已经是主要成本，见
  docs/QWEN4_ROOFLINE_2026-12.md 的下一步。

## 数据类型支持矩阵

| 数据类型 | 大小 | CUDA | HIP | OpenCL | Vulkan | CPU | 说明 |
|----------|------|------|-----|--------|--------|-----|------|
| **FLOAT32** | 4B | ✅ | ✅ | ✅ | ✅ | ✅ | 单精度浮点 - 完全支持 |
| **FLOAT64** | 8B | ✅ | ✅ | ✅ | ✅ | ✅ | 双精度浮点 - 完全支持 |
| **INT32** | 4B | ✅ | ✅ | ✅ | ✅ | ✅ | 32 位整数 - 完全支持 |
| **INT64** | 8B | ✅ | ✅ | ✅ | ✅ | ✅ | 64 位整数 - 完全支持 |
| **FLOAT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | 半精度浮点 - AI 推理常用 |
| **BFLOAT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | Brain 浮点 - AI 训练常用 |
| **INT8** | 1B | ✅ | ✅ | ✅ | ✅ | ✅ | 8 位整数 - 量化常用 |
| **UINT8** | 1B | ✅ | ✅ | ✅ | ✅ | ✅ | 8 位无符号整数 |
| **INT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | 16 位整数 |
| **BOOL** | 1B | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ✅ | 布尔值 - 有限支持 |

## 后端架构

### 表驱动设计

所有后端采用统一的表驱动架构：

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
│  │ device-> │ device-> │ device-> │ device-> │ templates  │  │
│  │ dtype_   │ dtype_   │ dtype_   │ dtype_   │ + dispatch │  │
│  │ table    │ table    │ table    │ table    │  loop      │  │
│  │ ops_     │ ops_     │ ops_     │ ops_     │            │  │
│  │ table    │ table    │ table    │ table    │            │  │
│  │ (global) │ (global) │ (global) │ (global) │            │  │
│  └──────────┴──────────┴──────────┴──────────┴────────────┘  │
└─────────────────────────────────────────────────────┘
```

每个后端包含：
- **数据类型表** (`*_dtype_table.h/c`): **设备级别**，根据设备能力动态初始化
  - 类型名称、扩展、转换函数、宏定义
  - 根据设备能力自动判断是否需要模拟实现
  - 每个设备有独立的类型表实例
- **内核操作表** (`*_kernel_ops_table.h/c`): **全局唯一**，操作注入逻辑通用
  - 每个操作一个 inject 函数，高内聚实现
  - 根据类型信息参数自动生成原生或模拟实现

### 架构优势

1. **高内聚**: 每个操作的完整实现在一个 inject 函数内
2. **低耦合**: 类型和操作完全隔离
3. **易扩展**: 添加新类型只需在类型表中添加条目
4. **易维护**: 所有类型/操作相关逻辑集中在表中
5. **多设备支持**: 每个设备独立管理自己的类型表，适应不同硬件能力

## 后端状态详情

### CUDA ✅
- **编译方式**: NVRTC 运行时编译
- **依赖**: NVIDIA CUDA Toolkit
- **表驱动实现**:
  - `cuda_dtype_table.h/c`: 数据类型表（设备级别，根据计算能力初始化）
  - `cuda_kernel_ops_table.h/c`: 内核操作表（全局唯一）
- **特性**:
  - 完整的内核编译和执行支持
  - FLOAT16/BFLOAT16 根据计算能力选择原生或模拟实现
  - 自动启用 `-use_fast_math` 优化性能
  - `k_gemm_tile`：FLOAT32 / 旧架构走共享内存分块 + 4×4 寄存器块；FLOAT16（sm_70+）与
    BFLOAT16（sm_80+）自动使用 `nvcuda::wmma` Tensor Core 路径（16×16×16，FP32 累加）
  - INT8 输入（`in_dtype=1`）在 sm_61+ 自动切换 `__dp4a` 专用路径（int8 打包共享内存 + int32 累加），
    与 Tensor Core 路径互斥；`ACE_DISABLE_DP4A=1` 可回退通用 int8→float 路径做 A/B
  - Tensor Core 路径内部使用 128×128 块，启动时自动把 64×64 网格 X/Y 减半，使用端不变
  - 修复了后端重复定义 `__CUDA_ARCH__` 导致 CUDA 头文件走入旧架构分支的问题
  - 实测（RTX A3000 Laptop，sm_86，`bench_gemm CUDA`，机器另有 GPU 负载）：512×4096×4096
    FLOAT16 约 4.9~5.6 TFLOPS，BFLOAT16 约 4.7~5.6 TFLOPS；`ACE_DEBUG_KERNEL=1` 可打印生成的 CUDA 源码
- **最低要求**: CUDA Compute Capability 6.0+ (推荐 FP16 支持)

### HIP ✅
- **编译方式**: hipRTC 运行时编译
- **依赖**: AMD ROCm/HIP（默认 `/opt/rocm`，可用 `-DHIP_ROOT_DIR` 指定）
- **表驱动实现**:
  - `hip_dtype_table.h/c`: 数据类型表
  - `hip_kernel_ops_table.h/c`: 内核操作表
- **特性**:
  - 使用 `hipGetDeviceProperties` 获取设备架构（如 `gfx906`），自动传给 hipRTC 的 `--offload-arch`
  - FLOAT16 使用 `__half`，BFLOAT16 使用 `__hip_bfloat16`
  - 支持标量参数、内存读写和同步，与 CUDA 后端行为一致
- **已验证**: AMD Radeon gfx906 上全部核心测试通过
- **GEMM (`k_gemm_tile`)**: 共享内存分块 + 4×4 寄存器块；FLOAT16 自动使用
  `v_dot2_f32_f16`（`amd_mixed_dot`）；BFLOAT16 使用位搬运转换；gfx906 实测
  FLOAT32 2.96~3.90 TFLOPS、FLOAT16 3.81~4.32 TFLOPS、BFLOAT16 3.11~3.73 TFLOPS
  （`bench_gemm HIP`）；`ACE_DEBUG_KERNEL=1` 可打印生成的 HIP 源码

### OpenCL ✅
- **编译方式**: 运行时编译
- **依赖**: OpenCL SDK
- **表驱动实现**:
  - `opencl_dtype_table.h/c`: 数据类型表（设备级别，根据扩展支持初始化）
  - `opencl_kernel_ops_table.h/c`: 内核操作表（全局唯一）
- **特性**:
  - 跨平台 GPU/CPU 支持
  - FLOAT16 通过 `cl_khr_fp16` 扩展检测
  - BFLOAT16 使用 `ushort` 存储 + 转换函数
  - 自动为指针参数添加 `__global` 限定符
- **注意**: 某些设备可能不支持 `cl_khr_fp16` 扩展
- **GEMM 地址空间修复**：`k_gemm_tile` 原先把 `__global` 指针隐式转成 generic `void*`，OpenCL C 不允许；
  现由 `ACE_GEMM_GLOBAL` 宏按后端注入地址空间限定符（OpenCL `__global`、CUDA/HIP 空），
  `test_gemm` / `test_gemm_int8` / `test_gemm_grouped` 在 OpenCL 上均由失败转为 9/9 通过

### Vulkan ✅
- **编译方式**: SPIR-V 编译（shaderc）
- **依赖**: Vulkan SDK + shaderc
- **表驱动实现**:
  - `vulkan_dtype_table.h/c`: 数据类型表（设备级别，根据特性检测初始化）
  - `vulkan_kernel_ops_table.h/c`: 内核操作表（全局唯一）
- **特性**:
  - 支持所有 Vulkan 设备
  - 设备能力检测（shaderFloat16/shaderInt64 等）
  - 根据设备能力自动选择原生或模拟实现
  - 正确的 push constants 对齐处理
- **扩展要求**:
  - FLOAT16: `GL_EXT_shader_explicit_arithmetic_types_float16`
  - INT64: `GL_EXT_shader_explicit_arithmetic_types_int64`

- **GEMM (`k_gemm_tile`)**: GLSL 共享内存分块路径（64×64 块、B 行步长 72、`ace_barrier()`）；翻译器自动注入 shared 声明；实测 RADV VEGA20 FLOAT32 约 1.78 TFLOPS（小形状），Intel ARL FLOAT32 约 0.39 TFLOPS

### CPU ✅
- **状态**: 完整实现，无需运行时动态编译
- **设备数量**: 1（本机 CPU）
- **实现方式**: `ACE_KERNEL` 宏同时展开内核源码字符串和 C++ 类模板，CPU 后端按数据类型实例化并执行
- **分发实现**: 用户文件中的 `ACE_KERNEL` 只生成单线程执行回调 `_ace_cpu_thread_*`；回调通过核心桥接 `src/core/engine_cpu.c` 转发到 CPU 后端的 `src/cpu/cpu_dispatch.c`。grid/block 循环、线程数和 OpenMP 并行调度全部位于 CPU 后端，不在 `ace.h` 中。
- **并行性**: 后端通过 CMake 自动检测 OpenMP（`ACE_CPU_ENABLE_OPENMP` 默认 ON），逻辑线程数 >= 4096 时并行执行，否则串行执行；线程数由标准 `OMP_NUM_THREADS` 控制。`GID/LID/BSIZE` 为线程局部变量，OpenMP 并行安全。
- **共享内存/屏障**: 支持 `ACE_SHARED(type, name, count)` 与 `BARRIER()`；检测到内核使用这两个原语时自动切换为块级调度（每个 block 用 OpenMP 线程组执行，默认 256KB 块共享缓冲区，可由 `cfg.shared_mem` 调整）。该模式要求编译时启用 OpenMP。
- **限制**: 块级模式每个 block 创建 `BSIZE` 个线程，应使用合理块大小；未启用 OpenMP 时共享内存内核返回 `ACE_ERROR_BACKEND`；`GID` 按 `x + nx*(y + ny*z)` 线性化，与 GPU 后端的 1D `GID` 约定在 1D 启动下一致
- **使用方式**: 与其他后端完全一致；定义 `ACE_KERNEL` 的源文件需按 C++ 编译
- **支持**: 全部数据类型、标量参数、内存读写和同步；`test_kernel`、`test_dtype`、`test_memory` 均把 CPU 作为真实设备逐一运行

## 测试状态

当前环境（CPU + NVIDIA CUDA 13.1 + AMD HIP/ROCm + OpenCL + Vulkan）运行 `ctest`：
**20/20 测试通过**，核心用例按设备统计如下：
- `API_Test`：6/6 通过
- `Memory_Test`：40/40 通过（含拷贝与越界检查）
- `Kernel_Test`：80/80 通过（2D/3D 索引一致性、共享内存/屏障归约）
- `Data_Type_Test`：72/72 通过（9 dtype × 操作矩阵）
- `LLM_Kernel_Test`：24/24 通过（RMSNorm/SwiGLU/softmax/matvec × FLOAT32/FLOAT16/BFLOAT16）
- `Portability_Test`：120/120 通过（warp/atomic/块归约/前缀扫描 × 8 设备）
- `GEMM_Test`：24/24 通过（`k_gemm_tile` × FLOAT32/FLOAT16/BFLOAT16 × 8 设备）
- `GEMM_INT8_Test`：24/24 通过（INT8 输入 × 输出 FLOAT32/FLOAT16/BFLOAT16 × 8 设备）
- `GEMM_GROUPED_Test`：24/24 通过（`k_gemm_grouped` MoE 分组 GEMM × FLOAT32/FLOAT16/BFLOAT16 × 8 设备）
- `GEMV_Q8_Test`：24/24 通过（`builtin_gemv` Q8_PACKED × FLOAT32/FLOAT16/BFLOAT16 × 8 设备）
- `GEMV_Q4K_Test`：24/24 通过（`builtin_gemv` / `builtin_gemv_batch` Q4_K × FLOAT32/FLOAT16/BFLOAT16 × 8 设备，含 `ACE_INVOKE` 路径）
- `GEMV_Q5K_Test`：24/24 通过（Q5_K 原生 K 量化 GEMV × FLOAT32/FLOAT16/BFLOAT16 × 8 设备）
- `GEMV_Q6K_Test`：24/24 通过（Q6_K 原生 K 量化 GEMV × FLOAT32/FLOAT16/BFLOAT16 × 8 设备）
- `GEMV_Q4_0_Test`：24/24 通过（Q4_0 原生 GEMV × FLOAT32/FLOAT16/BFLOAT16 × 8 设备）
- `GEMV_Q8_0_Test`：24/24 通过（Q8_0 原生 GEMV × FLOAT32/FLOAT16/BFLOAT16 × 8 设备）
- `MultiDevice_Test`：1/1 通过（CPU/CUDA/OpenCL/HIP 跨设备拷贝与内核执行）
- 示例测试：`Example_DeviceEnum`、`Example_UserKernels`、`Demo_CPP`、`Example_RuntimeAdvanced` 均通过

> Vulkan 后端已在当前环境构建并验证：9/9 测试通过（使用本地安装的 `libvulkan-dev` + `libshaderc-dev`；官方 apt 包同样适用）。

### 本机 Windows + CUDA 12.9 验证（v1.4）

本机 CUDA 12.9.41（`C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9`，GTX 1050 Ti，`sm_61`），
以 CPU + CUDA 隔离目录运行（避免 OpenCL 运行时崩溃干扰），逐个 exe 结果：
- `test_gemv_q4k` / `test_gemv_q5k` / `test_gemv_q6k` / `test_gemv_q4_0` / `test_gemv_q8_0` / `test_gemv_q8`：各 6/6 通过
- `test_gemm` / `test_gemm_int8` / `test_api` / `test_llm_kernels`：各 6/6 通过
  （`test_gemm_int8` 在 dp4a 与 `ACE_DISABLE_DP4A=1` 回退路径下均 6/6）
- `test_dtype`：18/18 通过（`kmul`/`ksub` 重复注入修复后）
- `test_kernel`：20/20 通过；`test_memory`：10/10 通过；`test_portability`：30/30 通过

Git Bash 会话的 `CUDA_PATH`/`PATH` 可能仍指向 v11.6；构建时需显式传入 CUDA 12.9 的
`CUDAToolkit_ROOT` / `CUDA_INCLUDE_DIR` / `NVRTC_INCLUDE_DIR`，运行时前置 v12.9/bin 到 `PATH`。

### 后端测试覆盖
- CPU: ✅ 通过（单线程静态模板执行）
- CUDA: ✅ 通过（本机 Windows CUDA 12.9 / GTX 1050 Ti；前述 8 设备统计使用 `/usr/local/cuda-13.1`）
- HIP: ✅ 通过
- OpenCL: ✅ 通过

### 数据类型测试 (`test_dtype`)
- **覆盖范围**: FLOAT32/FLOAT64/INT32/INT64/FLOAT16/BFLOAT16/INT8/UINT8/INT16
  × ADD/SUB/MUL/DIV/SQUARE/ABS/SCALE/MAX/MIN/EQ/NE/LT/LE/GT/GE
- **验证内容**: 通用 double 期望值、dtype 归一化、输出 guard 越界检查、重复编译缓存
- **测试结果**: CPU/CUDA/OpenCL/HIP 四个后端设备下 36 passed, 0 failed, 0 skipped

### 功能测试 (`test_kernel`)
- 二元算术：ADD/SUB/MUL/DIV
- 标量参数：SCALE/FILL
- 内存搬运：COPY
- 激活与数学函数：ReLU/Sigmoid/ABS/SQUARE/sqrt/exp/sin/cos/log/pow
- 边界 guard、1D launch 配置、重复调用缓存命中、大尺寸并行分发

## 性能基准

运行基准测试：
```bash
cd build && ./bin/benchmark
```

测试项目：
- 向量加法带宽
- 向量乘法带宽

输出每个设备的有效带宽（GB/s）并校验结果；基准测试不纳入 CTest。

### Q4_K GEMV（`bench_gemv_q4k CUDA`，CUDA 12.9 / GTX 1050 Ti sm_61）

时间驱动预热至少 300ms、测量累计至少 200ms，规避 GPU 时钟爬升带来的顺序偏差。
统一量化入口 `k_gemv_quant`（v1.8.2 起已统一为内置内核 `builtin_gemv`，见更新日志），8 元素分块 + 每 wave 4 行共享激活（M=1）/ 每 wave 2 行（M=4/8）：

| x dtype | M=1, N=4096 | M=1, N=8192 | M=4, N=4096 | M=8, N=4096 |
|---------|------------|------------|------------|------------|
| FLOAT32 | 50.25 GB/s（0.188 ms） | 55.28 GB/s（0.342 ms） | 14.55 GB/s（0.658 ms） | 7.97 GB/s（1.218 ms） |
| FLOAT16 | 42.36 GB/s（0.223 ms） | 48.15 GB/s（0.393 ms） | 11.77 GB/s（0.808 ms） | 7.42 GB/s（1.289 ms） |
| BFLOAT16 | 43.79 GB/s（0.216 ms） | 47.56 GB/s（0.397 ms） | 14.19 GB/s（0.670 ms） | 9.48 GB/s（1.010 ms） |

`bench_gemv_q8 CUDA`：FLOAT32 33.46 / 34.20 GB/s，FLOAT16 25.70 / 28.65 GB/s，BFLOAT16 34.65 / 36.56 GB/s。

瓶颈定位（PTX/SASS）：核心 FFMA/LDG 指令数在三种 dtype 下接近，差异主要来自 `x` 被每个 block 重复读取；
因此从每 wave 一行改为多行共享 `x` 后，M=1 FLOAT32 从约 29 GB/s 提升到约 50 GB/s，
M=4 从约 6.8 GB/s 提升到约 14.6 GB/s，M=8 从约 3.7 GB/s 提升到约 8.0 GB/s。

### INT8 GEMM（`bench_gemm CUDA`，CUDA 12.9 / GTX 1050 Ti sm_61）

`k_gemm_tile(..., in_dtype=1)` 在 sm_61+ 自动选择 `__dp4a` 路径（`ACE_DISABLE_DP4A=1` 可回退 A/B）：

| 形状 | 通用路径 | `__dp4a` 路径 | 提升 |
|------|---------|--------------|------|
| 512×2048×1024, tb=0 | 897.64 GFLOPS（2.392 ms） | 976.85 GFLOPS（2.198 ms） | +8.8% |
| 512×4096×4096, tb=1 | 666.94 GFLOPS（25.759 ms） | 941.15 GFLOPS（18.254 ms） | +41.1% |

## Qwen4 端到端 decode 链路（v1.18.0，`bench_qwen4_decode`）

此前只有单算子数字（`bench_gemv` / `bench_moe_gemm` / `bench_attention` /
`bench_gdn_step`），没有"整层 + 整模型"的实测。`tests/bench_qwen4_decode.c` 用
ace 公开接口把一层 decode 的全部算子按真实数据流串起来（前一步输出就是后一步
输入），跑 48 层 + LM head + 采样，得到每 token 的时间。

**几何**（与 `docs/QWEN4_ROOFLINE_2026-12.md` §0、`bench_strata.c` 一致）：
n_embd 2048、48 层（36 GDN + 12 QSA，每 4 层一个 QSA）、GDN S=128 h_k=16 h_v=32、
QSA H=16 Hkv=2 D=256 int8 KV ctx=4096、MoE 256 专家 top8 n_ff=512 + 共享专家、
词表 248320。投影权重 Q8_PACKED、专家权重走 `ace_llm_moe_ffn_i8` 的 int8 布局，
**权重是合成数据**（不对模型质量负责，只对时间/字节/流量负责）。

**实测**（MI50 / gfx906，`bench_qwen4_decode HIP`，3 次/iters）：

| 指标 | v1.18.0 | v1.19.0 | v1.20.0 | v1.20.1 | v1.20.2 | v1.21.0 | v1.22.0 | v1.23.0 | v1.24.0 |
|------|---------|---------|---------|---------|---------|---------|---------|---------|---------|
| 单 token 前向 | 118.5 ms → 8.44 tok/s | 38.8 ms → 25.8 tok/s | 17.7 ms → 56.3 tok/s | 16.0 ms → 62.3 tok/s | 15.6 ms → 64.2 tok/s | 13.9 ms → 71.9 tok/s | 11.9 ms → 84.0 tok/s | 10.64~10.67 ms → 93.7~94.0 tok/s | **9.50~9.59 ms → 104.3~105.3 tok/s** |
| 每 token 权重流量 | 3.75 GB | 3.75 GB | 3.75 GB | 3.75 GB | 3.75 GB | 3.75 GB | 3.75 GB | 3.75 GB | 3.75 GB |
| 有效权重带宽 | 31.7 GB/s | 96.6 GB/s | 210.9 GB/s | 234 GB/s | 241 GB/s | 270 GB/s | 315 GB/s | 352 GB/s | **394 GB/s** |
| KV 流量 | 51.1 MB（12 层 QSA，int8，ctx 4096） | 同 | 同 | 同 | 同 | 同 | 同 | 同 | 同 |
| 每层平均 | 2.47 ms | 0.808 ms | 0.368 ms | 0.333 ms | 0.324 ms | 0.289 ms | 0.248 ms | 0.222 ms | **0.198 ms** |

**逐阶段（`QWEN4_ABLATE=1`，逐个关掉一类阶段重跑整 token，差值是真实代价）**：

| 阶段 | v1.18.0 | v1.19.0 | v1.20.0 | v1.20.1 | v1.20.2 | v1.21.0 | v1.22.0 | v1.23.0 | v1.24.0 | 占比 |
|------|---------|---------|---------|---------|---------|---------|---------|---------|---------|------|
| RMSNorm | 73.1 | 1.6 | 0.76 | 0.72 | 0.71 | 0.71 | 0.75 | 0.40 | **≈0（只剩第 0 层 1 次）** | 0% |
| 投影 GEMV（96 次） | 6.1 | 5.6 | 3.81 | 3.69 | 3.75 | 3.71 | 3.81 | 3.40 | **2.56** | 26.9% |
| gdn_step（36 次） | 0.8 | 0.7 | 0.45 | 0.39 | 0.47 | 0.46 | 0.44 | 0.42 | 0.46 | 4.8% |
| 注意力（12 次） | 0.9 | 0.9 | 0.82 | 0.72 | 0.74 | 0.71 | 0.81 | 0.75 | 0.79 | 8.2% |
| rope + KV 量化（24 次） | 1.5 | 1.4 | 1.22 | 0.07 | 0.03 | 0.05 | 0.05 | 0.06 | 0.06 | 0.6% |
| router（48 次） | 0.6 | 0.5 | 0.20 | 0.14 | 0.20 | 0.19 | 0.19 | 0.19 | ≈0.2（消融不可加，见下） | 2.1% |
| MoE 专家 FFN（48 次，含 topk 与 9 槽 gate/up） | 22.4 | 22.0 | 6.65 | 6.01 | 5.56 | 5.60 | 3.72 | 3.28 | **3.51** | **36.8%** |
| 共享专家 FFN（48 次，只剩 down） | 10.7 | 2.3 | 0.99 | 1.04 | 0.95 | 0.99 | 0.94 | 0.77 | **0.19** | 2.0% |
| 残差 + 归一化（96 次） | 1.3 | 1.3 | 0.10 | 0.19 | 0.18 | 0.17 | 0.18 | 0.35 | **0.73** | 7.7% |
| 九阶段合计 | 117.4 | 36.3 | 15.0 | 13.0 | 12.8 | 12.6 | 10.9 | 9.6 | 8.5 | — |

v1.24.0 起残差与紧随其后的 RMSNorm 融成一次发射（96 次内核代替原先的
144 次残差 + 97 次归一化），投影按真实 checkpoint 的融合张量一次算完
（96 次 GEMV 代替 264 次），共享专家的 gate/up 并进路由专家的同一次 gu
内核（专家张量多留一个槽，topk 只写 8 个路由专家，第 9 槽固定指向共享专家），
所以"残差"两行按新口径合并统计、归一化只剩第 0 层的那一次、共享专家只剩
down 一次 GEMV。整 token 的内核调用数 877 → 518。

router 那一行不可加：跳过它时 topk 读到的是初始填充值，选中的专家集合会变，
其它阶段的代价跟着变；它的真实代价见微基准（2048→256 的 Q8 GEMV 约 4~5 us/次，
48 次约 0.2 ms）。

"九阶段之外"的差额是 LM head 与采样：v1.24.0 单 token 9.55 ms − 九阶段
8.5 ms = 1.05 ms，其中 head GEMV 约 0.76 ms（572 MB，736~759 GB/s）、
vocab 采样 27 us，剩下约 0.26 ms 是消融差值不完全可加的部分（关掉一个阶段时
它自己的启动开销也一起消失）。v1.22.0 时 head GEMV 是 846 us（677 GB/s）。



注意：`QWEN4_PROFILE=1` 的"每次调用前后同步"表会把总时间放大 2.5 倍
（一次 token 有 776 次调用，逐次同步本身就要几百 us），只能看单次调用的量级；
判断"某阶段占多少"要看上面的消融表。v1.18.0 的 118.5 ms 由消融重新量过，
与当时的 profile 表（合计 301 ms）不是同一个口径。

**根因与修法**：
1. `ace_llm_rmsnorm` 是"每行一个线程"，decode 只有 1 行 → 整个 GPU 只有 1 个
   lane 在跑 2048 个元素的标量循环（每次加载都等满内存延迟），消融实测
   73.1 ms/token。v1.19.0 给 HIP/CUDA 注册同名内置内核
   （`ACE_BUILTIN_RMSNORM_SRC`，一个块一行、块内 shuffle 归约），1.6 ms/token。
2. 共享专家（E=1）原本也走 `ace_llm_moe_ffn_i8` 的 9 次启动（topk/route/
   tile_alloc/gather/3×grouped GEMM/swiglu/combine），而它本质就是稠密
   SwiGLU FFN。v1.19.0 新增 `ace_llm_ffn_i8`（4 次启动：gate/up 各一次
   GEMV、swiglu、down GEMV），10.7 → 2.3 ms/token。
3. 剩下的是路由专家 MoE：22.0 ms/token（56.6%）。链路逐步实测（T=1、
   E=256、top8、H=2048、I=512，MI50）：
   topk_softmax 32 us、moe_route 18 us、**moe_tile_alloc 66 us**、
   moe_gather 18 us、每个 grouped GEMM ~100 us（三个共 300 us）、swiglu 10 us、
   moe_combine 15 us，合计 ~460 us/层。其中前端四个内核（148 us）搬的只是
   8 个 token 的路由信息；三个 GEMM 读 25 MB 权重用 300 us（80 GB/s，离
   带宽地板还有 5 倍）。**注意：每层 13 块 scratch 的 alloc+free 实测只有
   28 us**（我此前把它当主因是错的，v1.18.0 文档已按实测更正）。
   下一步：T=1 时把 topk/route/tile_alloc/gather 合成一个内核（或直接走
   "8 个专家的 GEMV"），并把 combine 融进 down GEMM 的结尾。
4. v1.20.0 按这个思路做掉：T=1 的专家 FFN 本质是"8 个不同权重矩阵、同一个
   激活向量"的 GEMV 链，所以把整条链路压成 **2 个内核**
   （`ace_llm_moe_gu`：每 wavefront 处理同一专家的 2 行 gate/up 并把 SwiGLU
   就地算掉；`ace_llm_moe_down`：每 wavefront 一行输出，8 个专家行逐个累加、
   路由权重提前乘进 lane 局部和，最后只做一次 wavefront 归约，combine 因此
   不需要单独启动），加上原来的 topk_softmax 共 3 次启动。MoE 22.0 → 6.65
   ms/token。同一份权重两种接口通用（Q8_PACKED 的字节布局就是行主序 int8）。
   顺带修正了一处精度损失：旧分组 GEMM 走 dec2 时会先把激活量化成 int8，
   与 float 参考值差 2.1（0.9%）；新内核直接算 float 点积，差 3.9e-05。
5. v1.20.0 的另一半是**固定开销**：逐次同步（`hipDeviceSynchronize`）实测
   **约 10 us/次且与内核大小无关**——resid_add 处理 8 个元素也要 10.4 us，
   2048 元素 19.7 us，而 2048×2048 的 GEMV 才 21.4 us。一个 token 有 776 次
   内核调用，所以固定开销占了数毫秒。新增 `ace_set_active_stream(dev, stream)`
   （`include/ace.h`）：设置后 `ace_kernel_invoke` / `ace_kernel_launch` 把内核
   异步入队到该流，只在调用方 `ace_finish` 时同步一次。同一内核流上连续发射
   实测：resid 2048 19.7 → 2.2 us、GEMV 2048×2048 21.4 → 11.4 us。bench 的
   `q4_run` 因此把整 token 放在一条流上，38.8 → 17.7 ms/token。
   语义变化写在接口注释里：设置期间内核返回时结果不保证可见；后端不提供
   `kernel_launch_async` 时该接口返回 `ACE_ERROR_NOT_SUPPORTED`，不改变任何状态。
6. v1.24.0 的三项（10.65 → 9.78 ms/token）：
   - **缓冲区切片 + 投影张量融合**（最大的一项，−0.81 ms）。真实 checkpoint 的
     qkv 是一个张量，而 ace 是"一 buffer 一算子"；新增 `ace_buffer_slice` 后
     引擎能直接按段调用，`bench_qwen4_decode` 把 `[q;k;v;z;ab]` 拼成 12352 行、
     `[q;k;v]` 拼成 5120 行各一次 GEMV 算完（投影 264 → 96 次发射）。
     这同时说明"小形状的启动地板"确实值钱：GDN 层的 ab（2048→64）单独发一次
     要 5.2 us，融进大矩阵后是 0。
   - **共享专家的 down 投影改走内置单列 GEMV**。Ktop=1 时 `ace_llm_moe_down`
     一个 wavefront 只做一行、每 lane 每专家 8~16 个元素，在途读太少；而它
     等价于一次普通 Q8_PACKED GEMV（布局逐字节相同）。MI50 实测同形状
     8.4 → 4.0 us，共享专家 0.77 → 0.66 ms/token。两条路径的输出实测最大
     相对差 7.8e-4（fp16 舍入，量级 1e4）。
   - **残差 + RMSNorm 融合**（`ACE_BUILTIN_RESID_RMSNORM_SRC`，三路残差可选）：
     每层原来是"resid1 → norm → … → resid → resid → norm"共 5 次发射，现在
     2 次（`x2 = x + mixer` 与 `x = x2 + moe + sh` 后面各带一次归一化）。
     MI50 单次：resid 2048 2.55 us、norm 2048 3.96 us，融合后两路 5.91、
     三路 6.14 us；每层省 3.5 us → 整 token 省 0.17 ms（实测 10.65 → 10.55）。
   - 两个**否定结论**（都已实测，别再试）：
     - 整 token 图捕获重放（`QWEN4_GRAPH=1`）**没有收益**：10.704 vs 10.669 ms。
       也就是说 token 时间不是 CPU 发射开销或内核间隙主导的，GPU 确实在算。
     - 注意力 KV 分片数已是默认 30 最优（`ACE_ATTN_GQA_NS` 扫 1/8/15/30/45/60：
       注意力 15.6/2.06/1.20/0.72/0.95/0.87 ms），再分只会被 combine 吃掉。


内核本身不慢：同一次运行里 300 次投影 GEMV 平均 18 us、注意力 19 us、
gdn_step 15 us，都在 `bench_strata` 的单算子范围内。

## 使用示例

### FLOAT16 使用示例
```c
#include "ace.h"

// 定义内核（使用泛型 T）
ACE_KERNEL(vec_add_fp16,
    void vec_add(int n, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);

// 执行 FLOAT16 内核
void* args[] = {&n, buf_a, buf_b, buf_c};
int types[] = {ACE_VAL, ACE_BUF, ACE_BUF, ACE_BUF};
ace_kernel_invoke(dev, _ace_get_vec_add_fp16(),
                  ACE_DTYPE_FLOAT16, N, args, types, 4);
```

### 标量参数示例（SCALE 操作）
```c
ACE_KERNEL(vec_scale,
    void vec_scale(int n, T alpha, T* a, T* c) {
        int i = GID;
        if (i < n) c[i] = alpha * a[i];
    }
);

// FLOAT32
float alpha = 2.0f;
ace_kernel_invoke(dev, _ace_get_vec_scale(), ACE_DTYPE_FLOAT32, N,
                  (void*[]){&n, &alpha, buf_a, buf_c},
                  (int[]){sizeof(int), sizeof(float), 0, 0}, 4);

// FLOAT16
uint16_t alpha = float_to_float16(2.0f);
ace_kernel_invoke(dev, _ace_get_vec_scale(), ACE_DTYPE_FLOAT16, N,
                  (void*[]){&n, &alpha, buf_a, buf_c},
                  (int[]){sizeof(int), sizeof(uint16_t), 0, 0}, 4);
```

## 更新日志

### v1.37.0 (最新)
- ✅ **MoE 专家 FFN 的 A/B（第五次，T=1、一层、top-8、H=2048/I=512，MI50 gfx906）**：
  `ace_llm_moe_gu` + `ace_llm_moe_down` 入同一条流 61.9 us（28.31 MB，458 GB/s），
  Strata 的 `native_expert_grouped` + `native_moe_combine` 同精度（int8）是 70.4 us
  （26.74 MB，380 GB/s）——**ace 快 1.14 倍，算上 Strata 还要做的输入 q8_1 量化
  （10.7 us）是 1.31 倍**。默认路径（每次调用同步）69.3 us，差的 7.4 us 全是同步。
  但 Strata 在真实量化（Q4_K/Q5_K，字节少 43%）上 62.4 us，ace 没有这两个格式的
  专家内核，所以集成到 Qwen4 的 UD-Q4_K_M 目前不划算（int8 专家权重多 74% 字节）。
  完整表在 `Strata-gfx906/engine/docs/ACE_INTEGRATION.md`。
- ✅ **T=1 专家 FFN 的 down 段换「每 lane 2 行」几何：F32 激活 36.1 → 25.7 us
  （261 → 368 GB/s，1.41×）**。新内核 `ace_moe_dec_down16x2_body`
  （`src/moe_device.h`）：半个 wavefront（32 lane）承担 2 行，激活读一次被
  两行复用，每专家的连续段从 1 KB 变 2 KB；累加顺序与 dn16 相同，输出逐位
  一致。F16 的激活字节只有一半，dn16 仍快 6%，所以 F16 保留 dn16
  （`ACE_MOE_DOWN_X2=0` 回退对照）。
- ✅ **修掉 dn16 的形状判据**：内层只有 `I/512` 轮且无尾部补齐，而 launcher
  只检查 `I%16==0`，`I=768` 会被误选、整行结果全错。现在要求 `I%512==0`，
  其余走有尾部循环的 8 元素/lane 通用入口（新增用例覆盖 H=320/I=768）。
- ✅ `bench_moe_gemm` 增加 `gu` / `down` 两行（`ace_llm_moe_gu` /
  `ace_llm_moe_down` 分开计时、按真实权重字节算 GB/s）；gu 的 GB/s 原来只
  按一份矩阵算，少算了一半。
- ✅ 新增 `test_llm_ops` 的 `moe decode ffn`（三档 dtype × 两个形状 × 全部
  后端，含 `idx=-1` 空 slot）；同时补上 CPU 可移植内核的 `e < 0` 跳过
  （GPU 内置版本一直有，CPU 版会越界读）。
- ❌ 试过把 gu 的整行激活搬进 LDS（v1.17.0 给单列 GEMV 做的同一件事）：
  F16 33.2 → 35.1 us、更慢，已回退。gu 现在 F16 565 GB/s / F32 538 GB/s，
  同机 Q8_PACKED 单列 GEMV 2048→8192 是 682 GB/s。

### v1.36.0
- ✅ **Q8_0 的 small-M batch（多列）换成「LDS 激活分块 + lane 协作读权重」：
  2048→8192 的 6 列 256.8 → 118.6 us（2.2×），M=1 最多 3.0×**。旧路径每 wave
  只解 2 行权重、其余列把整行激活重读一遍（M=6、K=2048 时激活流量是权重的
  11 倍），解码还是逐字节拼字。新内核 `ace_gemv_q8_0_batch_lds_body`
  （`src/gemv_quant_device.h`）几何与 Q8_PACKED 的 LDS 分块同构（lane 在 K 上
  协作、激活按 SLAB=512 切片进 LDS、每 wave R=4 行、MPAD 按 M 取 2/4/6/8），
  解码改用 2 字节对齐的 32 位读。新静态入口
  `builtin_gemv_batch_q80_{f32,f16,bf16}`（同一 hsaco/fatbin 里的函数入口，
  API 不变），`fmt=Q8_0 && K%32==0 && M<=8 && N>=64` 时 launcher 选它，
  `ACE_BQ80=0` 可强制旧路径。逐形状数据见「small-M batch GEMV」的 Q8_0 小节。
- ✅ `bench_gemv_q8_0` 增加 `batch` 参数（第三项）：一次 `ace_builtin_gemv_batch`
  算 cols 列，与 Strata 侧 A/B 的调用形态一致，采样走异步接口。
- 同一轮试过但没留下的几何（已回退）：**每个 lane 独占一整行输出**（行内顺序
  推进、激活靠同址广播只读一遍、完全不用跨 lane 归约）——2048→8192 的 6 列实测
  265.5 us，和旧路径 256.8 打平、比 LDS 版 118.9 慢一倍多。原因是 64 个 lane 各
  读一行，一条访存指令要跨 64 个 32 字节扇区（协作几何是 8 个），扇区请求数变成
  8 倍，带宽掉到 83 GB/s。Q8_0 的 34 字节块只有 2 字节对齐，也没法让每 lane 一次
  读满 16 字节来摊薄。
- ✅ `test_gemv_q8_0` 增加 batch 覆盖（5 个形状 × 3 dtype × 全部后端），
  新路径与回退路径各有用例。

### v1.35.0
- ✅ **QSA 块打分（`builtin_qsa_block_score`）：增加「多 query × 同一块」的
  寄存器分块版，prefill 32k 7.45 → 1.43 ms（5.2×）**。原版一个 wave 算一个
  (m, b)：K[b] 被 4 个 head 组各读一遍、每个 (m, b) 还要重读一次，prefill 32k
  的全局流量 8.6 GB、实测 1.16 TB/s（贴着 MI50 的带宽），所以只有 577 GFLOPS。
  新入口 `builtin_qsa_block_score_tile`（同一 hsaco/fatbin 里的第二个函数，
  launcher 在 Hq=4、D=128、M≥32 时选它）让 **4 个 lane 一组持一条 query**：
  每个 lane 4 个 head × 32 维，K 的一块 32 维读一次给 4 个 head 共用（4 次乘加
  / 一个 float），Q 的 4×32 个 float 常驻寄存器，一个 workgroup 的 32 组同时
  挂在 32 条 query 上。grid = (块分片, ceil(M/32))、block = 128。
  实测（MI50 gfx906，`bin/bench_attention HIP`，每层，Hq=4 D=128 块 4 预算
  2048，FLOAT32，score 一栏）：

  | 形状 | 块数 | v1.34.0 | v1.35.0 |
  |---|---|---|---|
  | prefill M=512 N=32768 | 8192 | 7.445 ms（577 GFLOPS） | 1.424 ms（3015 GFLOPS） |
  | prefill M=512 N=8192 | 2048 | 1.889 ms | 0.404 ms |
  | decode M=1 N=32768 | 8192 | 0.040 ms | 0.018 ms |
  | decode M=1 N=131072 | 32768 | 0.127 ms | 0.038 ms |

  indexer 合计（score+topk）：prefill 32k 8.14 → 2.13 ms、prefill 8k 2.03 →
  0.55 ms、decode 32k 0.078 → 0.056 ms、decode 128k 0.191 → 0.101 ms；一层
  32k prefill（indexer + 稀疏，H=16）26.1 → 20.1 ms、128k decode 0.30 →
  0.21 ms。
- ✅ **同一个内核把 decode（M<32）也接进来**：32 个 lane 组按「QG 条 query ×
  BG 个块」铺开（QG×BG = 32）。prefill 取 QG=32/BG=1（一组一条 query、所有组
  读同一块，读被合并）；decode 取 QG=1/BG=32（一组一个块、同一 wave 里 32 个
  块在飞，K 只读一遍，而原版是 4 个 head 组各读一遍）。目标 workgroup 数按
  CU 数取：prefill 每个 CU 8 个，decode 每个 CU 一个（decode 没有跨 query 的
  K 复用，每个 workgroup 都要重读那条 query 的 2 KB Q，480 → 60 实测 0.050 →
  0.038 ms）。
- 同一轮试过但没接的两条（都已回退）：
  - **归约组缩到 4 lanes、每 lane 2 个 head**：归约 12 → 5 次，但每 lane 只有
    64 次乘加、K 的读翻倍（1 float 供 2 次乘加），prefill 32k 实测 2.72 ms。
  - **`__launch_bounds__(128, 3)` 强塞 3 个 workgroup**：171 → 170 VGPR 就要
    溢出 scratch，实测 9.20 ms。
  - 每轮算两个块（8 条独立累加链压归约延迟）有收益：8-lane 版 1.58 → 1.42 ms；
    最终版再用「每 head 4 条累加链」拿到 1.437 → 1.425 ms。
  - 归约是剩下的墙：同一份代码把 8 次 shuffle 归约去掉后 prefill 32k 是
    0.83 ms（5172 GFLOPS），gfx906 上一次 `ds_bpermute` 约等于 5 次乘加的发射
    时间。

### v1.34.0
- ✅ **QSA 块选择（`builtin_qsa_block_topk`）：把块内串行段并行化，decode 换
  1024 线程（模板参数 `NT`）**。上一版测出「固定开销 ≈0.09 ms」并把原因归给
  「一行只有一个 workgroup」，实际拆开看，固定开销的大头是**每行都用线程 0
  串行扫**：4 级各一次 256 桶降序扫描、两段 256 项前缀和、边界块的两段归约，
  四段加起来在 1.5 GHz 上是几十微秒。这一版把四段全换成块内并行原语
  （`ace_qsa_block_scan`：wave 内 shfl 扫描 + 跨 wave 一次 LDS；`ace_qsa_pick_bucket`：
  wave 0 每 lane 持 `256/warpSize` 个桶，扫 + 归约 + 广播；`ace_qsa_block_maxu`/
  `minu` 做边界块归约），并把「一次发起几份未完成访存」的展开从 4 加到 8。
  另外 topk 主体改成 `ace_qsa_block_topk_body<NT>`，编出 256 / 1024 两个实例：
  decode（M<=16）用 1024 线程把单行访存并行度拉满，prefill 保持 256 线程的
  占用率，由 launcher 按 M 选。
  实测（MI50 gfx906，`bin/bench_attention HIP`，每层，Hq=4 D=128 块 4 预算
  2048，FLOAT32，topk 一栏）：

  | 形状 | 块数 | v1.32/v1.33 | v1.34.0 |
  |---|---|---|---|
  | prefill M=512 N=32768 | 8192 | 0.761 ms | 0.699 ms |
  | prefill M=512 N=8192 | 2048 | 0.303 ms | 0.146 ms |
  | decode M=1 N=32768 | 8192 | 0.180 ms | 0.038 ms |
  | decode M=1 N=131072 | 32768 | 0.451 ms | 0.064 ms |

  decode 128k 的 indexer 合计从 0.578 → 0.191 ms，一层长上下文 attention
  （indexer + 稀疏）从 0.73 → 0.30 ms（H=16）。prefill 变化小，因为它本来就
  是 512 行并行、串行段互相重叠，只有 p8k 因为 nblk 小、串行占比高而降了 2×。
- ✅ **键缓存（每线程的块键读进寄存器）**：`ace_qsa_block_topk_body<NT, PER>`。
  decode 只有一行时，4 级直方图 + 计数 + 边界块 + 输出共 6 遍都要回全局，而
  单个 workgroup 的全局有效带宽实测只有约 4.5 GB/s，所以「读几遍」直接决定
  耗时。PER > 0 时把 `ceil(nbid/1024)` 个键（8 或 16 个）一次读进寄存器，
  后面 5 遍都不再回全局；launcher 按 `nblk` 选 `_c8`（nblk≤8192）、`_c16`
  （nblk≤16384）或通用版。实测（独立程序，纯内核时间，背靠背提交）：nbid=8192
  全相同/分散/全不同 0.071/0.039/0.054 → 0.059/0.030/0.034 ms；nbid=16384
  0.125/0.065/0.097 → 0.109/0.047/0.056 ms。bench 里 decode 32k 0.052 →
  0.038 ms。
  **128k（每线程 32 个键）用不了**：1024 线程下 `__launch_bounds__(1024)` 只给
  64 个 VGPR，实测溢出 272 B scratch，缓存版 0.127 vs 通用版 0.133 ms，白做，
  所以不接。
- ✅ **decode 长上下文（块数 >16384）改成每行多 workgroup**：128k 的键放不进
  寄存器（见下一条），一行一个 workgroup 只能做到 0.176 ms。这条路径把一行的块
  切成 nchunk 段（每段至少 1024 块，最多 32 段），一次调用里串 6 次提交：
  `hist(level 0..3) × 4 → count → emit`，grid = (nchunk, M)，block = 1024。
  - 每级 hist 先把上一级的分片直方图（`part[chunk][256]`，普通写不用原子）合并、
    选出本级桶前缀（每个 workgroup 冗余做，结果一致，省掉一次「归约内核」），
    再统计本段；跨内核状态只有「前缀 + 已计数的更大键数」，双缓冲
    `state[2][2]` 避免同一次提交里读到自己写的值。
  - count 合并最后一级分片得到完整 32 位阈值，写本段的 key>thr / ==thr 个数与
    「低于阈值的最大键 + 其最小下标」；emit 按段前缀算写位。
  - 实测（MI50 gfx906，bench 的 d128k）：topk 0.176 → **0.064 ms**，indexer
    合计 0.303 → 0.191 ms。逐段耗时（host 侧事件计时，含启动）：hist 9~13 µs
    各段、count 17 µs、emit 26 µs。
  - 踩到的四个坑，都写进代码注释了：(a) scratch 必须按行分离（`M>1` 时各行会
    互相覆盖分片直方图）；(b) level 0 也要把「前缀=0、已计数=0」写回，否则下一
    级读到上一次调用留下的脏值（表现为阈值退化、`ncells` 变成随机数）；(c) count
    里的 gt/eq 是每线程自己的计数，必须做块内求和；(d) emit 最初让每个线程扫
    整段，是 O(段长²)（32768 块时 243 µs），改成「段内再按线程切连续区间 +
    块内前缀」后降到 26 µs；(e) 边界块造成的位移是全局的：整段都在边界块之后
    时 `shift_base = rem`，不能只看「本段内的 bnd」。
  - CUDA 侧没有接这条路径（本机没有 NVIDIA 卡，不愿提交未实测的多内核启动
    代码），CUDA 仍是 256/1024 线程的单 workgroup 版，正确性未变。
- ❌ **否定结论（第二次）：LDS 直方图分片仍然无收益**。这次按桶交错存放
  （`hist[bucket*NSH + 片号]`，让同一个桶的不同片落在相邻 bank 上，避免整段
  256 项分隔时同 bank），8 片下 bench 的全 0 分数（最坏分布，32768 个键撞
  同一个桶）0.241 → 0.238 ms。加上 v1.33 按 wave 分 4 片那次的 0.451 → 0.450，
  可以确定 LDS 原子冲突从来不是这个内核的瓶颈，代码已回退。
- ⚠️ **踩到的坑：并行选桶时「更大的桶已够数」的 lane 也会命中**。第一版写的是
  `if (acc + c[i] >= need) 命中`，于是所有位于命中段之下的 lane（它们上方的
  桶数已经 ≥ need）全部报告命中，`gt` 被多个 lane 的 XOR 归约重复累加
  （实测 16922 = 474 + 32×514），阈值随之退化成一个不存在的小数
  （0x80ffffff），解码结果偏了一个块。修法是先判 `acc < need` 再进扫描，
  让命中唯一；`bnd` 那一路同样保持「只有一个块命中」。这个用例
  （M=4 N=2060 mode=0，同分很多）现在是 `test_llm_kernels` 的回归覆盖。
- ✅ **测试**：`test_llm_kernels` 15/15、ctest 24/24 全绿（五后端逐字节比对
  不变，RTC 源 `ACE_BUILTIN_QSA_TOPK_SRC` 未改动）。CUDA 侧同一模板实例化
  了 256/1024 两个内核并同样按 M 选，但本机没有 NVIDIA 卡，未实测。

### v1.33.0
- ✅ **稀疏注意力 decode：wave 内按 16 lane 分组，4 个 token 同时在飞**
  （`ace_attention_gqa_grp_tile_body`，模板参数 `NC`/`LG`/`NW`）。前两代都是
  「整 wave 算一个 token」：点积归约 6 步 shuffle，随后的在线 softmax（比较、
  exp、den/acc 缩放）也占满整个 wave。这一版把 wave 切成 NG = ws/LG = 4 组，
  每组各持自己的 mx/den/acc、各管一组 token：归约降到 4 步，4 个 token 的
  softmax 与 acc 更新在同一条指令里一起推进，在线 softmax 的依赖链也变成 4 条
  并行；循环结束每组状态经 LDS 逐组并入组 0（NG-1 轮，每轮 2 个 exp + NC 个
  acc 合并）。代价是每个 lane 要持 NC = D/LG 个维度的 q 与 acc（D=256 时
  16+16 个寄存器），所以一个 wave 只算一个 head。
  实测（MI50，每层，FLOAT32/16 一致）：decode 128k gq=8 0.146 → 0.106 ms
  （+27%）、gq=12 0.168 → 0.128 ms（+24%）；prefill 32k 反而变慢
  （gq=8 18.0 → 21.4 ms、gq=12 27.9 → 31.5 ms），所以**只在 M<16 时启用**
  （prefill 的行并行本来就够，且分组版没法在多 head 间复用 K/V 转换）。
  `ACE_ATTN_SEL_GRP=0` 关闭。只在 HIP 静态内核上接线；CUDA 的同一模板可复用
  但未接入、也没有实测数字。
- ❌ **否定结论：把多 head 复用也塞进分组版没有收益**（模板加 NH 参数，
  实例化 LG=32/NH=2：2 个 token 在飞 + 一个 lane 转换一次 K/V 给 2 个 head
  用）。MI50：prefill p32k16 18.0 → 18.2 ms、decode 128k 0.106 → 0.115 ms，
  两档都不如现有选择，所以没有保留入口。加上前面两轮，逐 head 18.0、
  4 head/wave 19.2、分组 18.2、2 head×2 token 18.2 —— prefill 在 18~19 ms
  附近不动，说明它既不是归约/softmax、也不是转换复用卡的（30 GB/s 的 unique
  流量、948 GFLOPS，两头都远未饱和），下一轮要看反汇编与 stall 采样。
- ⚠️ **踩到的坑：跨组状态缓冲不能按 lane 号共享**。第一版把 4 个 wave 的
  分组状态都按 `lane`（0..63）写进同一块 LDS，而同一个 block 的 4 个 wave
  是 4 个不同 head，写进去立刻互相覆盖——表现为「K 全 0 的均匀权重用例
  完全正确、真实数据全错」。改成按 `wave` 分段后逐字节吻合。另一版用
  `__shfl(v, src)`（按 lane 号跨组取值）合并，在本机也没得到正确结果，最后
  统一改成 LDS 逐组并入。

### v1.32.0
- ✅ **新增内置内核 `builtin_qsa_block_score` + `builtin_qsa_block_topk`（Qwen4
  QSA 的选择端：选哪些 KV 位置）**。至此 QSA 的两半都在 ace 里：选择端产出
  `cells/ncells`，消费端 `builtin_attention_sel` 直接吃这份列表。
  - `ace_builtin_qsa_block_score(dev, M, nblk, Hq, D, Q, K, S, sstride)`：
    `S[m][b] = Σ_h relu(dot(K[b], Q[m,h]))`（relu 逐 head，求和在后）。
    Hq 是 2 的幂时一个 wave 按 head 切成 Hq 组并行算，一次 6 步波内归约出整块
    分数。文献路径（Strata）里 indexer key 是 FP32，所以这条路径没有
    f16/bf16/量化实例，与 `dtype` 参数无关。
  - `ace_builtin_qsa_block_topk(dev, M, N, block, top_k, nblk, S, sstride,
    cells, ncells, sel_stride)`：`n_kv = N - M + 1 + m`（与
    `builtin_attention_sel` 的 `cur+1` 同口径），宽度
    `width = min(n_kv, top_k + block - 1)`，取分数最大的 width 个 cell、同分
    按 cell 下标升序、尾部不足一个块的 cell 永远入选，输出升序绝对位置。
    GPU 版是 4 级 8 位基数选择 + 块内并行扫描；`cells` 的写位由「更小下标的
    已保留块数」决定，与设备上原子到达顺序无关，跨后端逐字节一致。
  - 五个后端全部实现（不做隐式 JIT 回退）：CUDA/HIP 走静态 fatbin/hsaco
    （`src/qsa_select_device.h`），CPU 为等价参考实现（块排序 + 边界块取前
    rem 个），OpenCL/Vulkan/HIPRTC/CUDA-RTC 共用
    `ACE_BUILTIN_QSA_SCORE_SRC` / `ACE_BUILTIN_QSA_TOPK_SRC`（一工作项一行，
    float 二分找阈值，不依赖 float 位重解释与局部指针，Vulkan 也能编译）。
  - 实测（MI50 gfx906，`bin/bench_attention HIP`，每层，Hq=4 D=128 块 4
    预算 2048，FLOAT32）：prefill M=512 N=32768（8192 块）打分 7.44 ms
    （577 GFLOPS）、选择 0.76 ms；prefill 8k 1.89 + 0.30 ms；decode N=32768
    0.040 + 0.180 ms、N=131072 0.127 + 0.451 ms。
  - 与稀疏注意力合起来就是一层长上下文 attention 的真实成本：prefill 32k
    indexer 8.2 + 稀疏 18.0 = 26.2 ms（对 dense 256.5 ms，9.8×）；decode
    128k 0.58 + 0.15 = 0.73 ms（对 dense 1.425 ms，2.0×）。
- ⚠️ **发现的坑：`MAX_BUILTIN_KERNELS` 固定 64 条会被填满**。新增两个内置
  内核后 (后端, 内核) 条目从 65 涨到 75，表满后**后注册的内核静默失效**
  （表现为 HIP 的 `builtin_gemm`/MoE 返回 `ACE_ERROR_BACKEND`）。已把上限提到
  128 并写明「新增内置内核时注意这个上限」。
- ⚠️ **gfx906 上 `atomicMin`/`atomicMax` 作用在 LDS 上实测无效**（同一 kernel
  里的 `atomicAdd` 正常）：边界块的选择必须先落成「每线程一个槽 + 线程 0
  归约」，不能靠共享内存原子。另外共享标量跨 `__syncthreads()` 传值要加
  `volatile`，否则 hipcc 会把读缓存在寄存器里，值偶尔读不到。
- ✅ **测试**：`test_llm_kernels` 新增 `builtin_qsa_block_score/topk` 9 组用例
  （整行为尾部 cell、恒等选择、刚过预算、1025 块超预算、小预算、分数全不同、
  分数全相同、Hq=2/D=64），数据用 {-1,0,1} 整数向量使 512 项点积在 float 里
  精确，host 参考按来源的逐 cell 语义（尾部 +1e9）做 lexsort 严格比对；
  `bench_attention` 新增 QSA indexer 的 score/topk 分步计时（p32k/p8k/d32k/
  d128k）。ctest 24/24 全绿。

### v1.31.0
- ✅ **稀疏注意力：一个 wave 管 4 个 head（K/V 只读一次、只转换一次）**。
  原实现是「一个 wave 一个 head」，gq 个 wave 共用 LDS 里的一份 KV tile——全局
  流量省了，但每个 head 仍各付一遍 int8→float 转换。新增
  `ace_attention_gqa_mh_tile_body`：保留 32-token tile 预取结构，把一个 wave
  负责的 head 数从 1 提到 NH=4（blockDim = wave × NW，NW = gq/NH）。
  实测（MI50，每层，FLOAT32/16 一致）：gq=12 的 prefill 32k 32.47 → 27.81 ms
  （+17%）、decode 128k 0.162 → 0.146 ms（+11%）、gq=8 的 decode 128k
  0.147 → 0.120 ms（+22%）；gq=8 的 prefill 32k 18.03 → 19.15 ms（-6%），
  所以 gq=8 只在 decode（M<16）时走多 head 版。
- ❌ **否定结论：先试的「多 head + 直接读全局」版本更慢**（prefill 32k
  18.0 → 28.7 ms）。去掉 LDS tile 后每个 token 都要等一次 ~500 周期的全局
  延迟；把入口的 `__launch_bounds__` 从 1024 放宽到 512（否则 96 个寄存器
  被压到 64、溢出到 scratch）只把它从 86 ms 救回到 28.7 ms。
- 📉 **结论修正**：这一轮说明「每个 head 重复 int8→float」**不是**主导项。
  4 个 head 共享转换后 prefill 几乎没变，说明 per-head、per-token 的固定成本
  在别处：6 步波内归约（12 条指令）+ 在线 softmax（~10 条），这两项按 head
  各算、无法共享。下一步要动的是它们（一次算 4 个 token 的 score 再合并
  max/exp、或缩小归约组到 8~16 lane）。

### v1.30.0
- ✅ **新增内置内核 `builtin_attention_sel`（Qwen4 QSA 的稀疏注意力消费端）**。
  长上下文（智能体场景一上来 30k 输入、窗口常到 256k）里 dense 注意力是绝对
  主导：MI50 上 M=512/N=32768 dense 每层 256.5 ms、decode N=131072 每层
  1.425 ms。QSA 的做法是每行 query 只 attend indexer 选出的 512 块 × 4 = 2048
  个位置，注意力 FLOPs 直接除以 16。
  新增入口 `ace_builtin_attention_sel(dev, dtype, M, N, H, Hkv, D, scale,
  causal, winsz, Q, Kq, Vq, Ksc, Vsc, cells, ncells, sel_stride, O)`：
  `cells` 是形状 `[M, sel_stride]` 的 int32 升序绝对位置，`ncells[m]` 是该行
  有效个数，`ncells[m] < 0` 表示这一行不稀疏（按因果窗口全量算，短序列不必造
  列表）。五个后端全部实现（不做隐式 JIT 回退）：CUDA/HIP 复用
  `ace_attention_gqa_decode_body` 的新模板参数 `SEL`（位置由 `cells` 给出，
  `SEL=0` 与旧行为逐位相同），一个 block 一行、block 内 gq 个 wave 各管一个
  q head 共用 LDS KV tile；CPU 为等价的逐 (m,h) 实现；OpenCL/Vulkan 走
  `ACE_BUILTIN_ATTENTION_SEL_SRC`。
  实测（MI50 gfx906，`bin/bench_attention HIP`，每层，FLOAT32/16 一致）：
  H=16 Hkv=2 D=256 下 prefill M=512 N=32768 dense 256.5 ms → 稀疏 18.0 ms
  （14.2×，稀疏侧 948 GFLOPS）；decode M=1 N=131072 dense 1.425 ms → 稀疏
  0.146 ms（9.8×）。真实 Qwen4 头布局（H=24 Hkv=2 D=256）稀疏单列：prefill
  32k 32.5 ms/层、decode 128k 0.160 ms/层。
  **口径**：2048 个位置是给定的选择结果，indexer 的投影/打分/top-512 选择
  （`builtin_qsa_index`）还没做，端到端收益要扣掉这部分。
- ✅ **HIP gq 快路径的 `__launch_bounds__` 检查修正**。launcher 原来一律按
  1024 判断线程数，而 `gqa*` / `gqam*` 入口声明的是 512：H=24（Qwen4 QSA，
  gq=12、wave64）给出 768 线程，launch 直接失败并返回 `ACE_ERROR_LAUNCH`，
  dense 在 Qwen4 形状上整条快路径不可用（实测每层 1390 ms）。现在上限按入口
  区分（gq* = 512、gqm2/fn/split = 1024），超出就落到下一条路径。
- ✅ **测试**：`test_llm_kernels` 新增 5 个 `builtin_attention_sel` 用例
  （选择列表、纯 dense、列表降序、D=256 的 prefill 形状、N=2060 跨池化块），
  与 host 参考逐元素比对 4×tolerance；`bench_attention` 新增 Qwen4 QSA 形状的
  dense/稀疏长上下文对照（32k prefill、128k decode）与 H=24 的稀疏单列数字。

### v1.25.0
- ✅ **Q8_PACKED 的 small-M batch GEMV**（投机验证窗口的投影 / head / 共享专家）。
  旧 batch ABI 没有行缩放 `sc`，Q8_PACKED 在五端一律 `ACE_ERROR_INVALID`，多
  token 前向等于没有投影路径。现在 `ace_builtin_gemv_batch` 带上 `sc`（Q8_PACKED
  用它，其余格式传 NULL），调用方只用一个入口；后端 launcher 自己按 fmt 分流到
  带缩放的静态入口或把参数表压回 7 项交给原内核（原内核一字未改）。
  设备端新增 `ace_gemv_q8_batch_lds_body`（与 Q4_K 的 LDS 分块同构，8 元素块
  一次 `uint2` 读、整块共用一个缩放、MPAD 按 M 精确取 1/2/3/4/8）。
  实测（MI50 F16，权重字节只算一次）：12352×2048 投影 M=1/2/3/4 =
  0.079/0.091/0.110/0.116 ms（360/312/258/246 GB/s），5120×2048 =
  0.048/0.050/0.059/0.059，2048×4096 = 0.060/0.058/0.071/0.065，
  head 248320×2048 = 1.085/1.285/1.628/1.777。同样形状做两次单列调用要
  0.158 ms，M=2 一次 batch 是 0.091 ms。小 N（≤2048）仍是地板：
  batch 只有 130~250 GB/s，低于单列同形状的 335~367 GB/s。
- ✅ **投机验证窗口（M≥2）的注意力路径**。gqa 内核的 block 内布局是
  `wave = m*gq+hh`，Qwen4 QSA（H=16/Hkv=2/D=256）下 M=2 就是 bdim=1024，
  而入口是 `__launch_bounds__(512)` → launch 失败并回退到 legacy 逐 (m,h)
  路径，每层 0.49 ms（gqa 是 0.07 ms）。新增 `GQ_IN_GRID` 模板参数与
  `builtin_attention_gqam_*` / `gqam256_*` 入口：m 进 `grid.z`、block 内只放
  gq 个 wave，blockDim 与 M 无关。`GQ_IN_GRID=0` 与旧行为逐位一致。
  MTP 基准里注意力阶段 5.90 → 2.16 ms（含每次同步开销，仅供定位）。
- ✅ **新增 `bench_qwen4_mtp`（Qwen4 MTP / 投机验证端到端）**：一次前向吃
  M = 1 + 草稿数个 token（投影/head/共享专家/router 走 batch Q8、GDN 用
  `gdn_scan` 一次推进 M 步、QSA 用 M 查询注意力、MoE 的 gu/down 仍按 token
  分别调用），并单独测 MTP head（enorm/hnorm + eh_proj + 一层 + lm head）与
  各接受率下的有效吞吐 / 盈亏平衡接受率。
  实测（MI50 F16，iters=3）：同一套 batch 代码的 1 token 基线 14.62 ms
  （68.4 tok/s），验证 2 token 20.48 ms（1.40×）、3 token 26.93 ms（1.84×），
  MTP head 一次草稿 1.45 ms；盈亏平衡接受率 1 草稿 0.50、2 草稿 0.52，
  接受率 1.0 时 91.2 / 100.6 tok/s。
  **否定结论（实测）**：与 `bench_qwen4_decode` 的单 token 前向 9.53 ms
  （单列内核）相比，M=2 验证 20.48 ms 已超过两次单 token 的 19.1 ms——MoE 的
  专家权重按 token 线性增长（每 token 8 个专家，占单 token 的 37%），batch
  摊不掉这部分。投机要在本机成立，得先做 MoE 的多 token 合并（同专家复用）
  与 M=1 的 batch 小 N 地板，这两项都还没做。
- ✅ **`builtin_gdn_scan` 支持跨 token 的 qkv 跨度**（`qkv_stride`，0 = 按段长）。
  多 token 的 GDN 投影在一个融合张量里，q/k/v 只是它的三段，以前只能按段拆成
  5 次小 N 的 batch GEMV（N=2048/4096 时 batch 只有 130~250 GB/s）。现在一次
  12352 行的大 N + 基址切片交给扫描。
  MTP 基准实测（MI50 F16，iters=3）：基线 14.62 → 13.99 ms（71.48 tok/s），
  验证 2 token 20.48 → 20.11 ms（1.44× 基线），3 token 26.93 → 26.32 ms
  （1.88× 基线），MTP head 一次草稿 1.45 ms，盈亏平衡接受率 0.54。
  同时修掉 HIP 落地路径（S≠128 逐 token 调 step）里硬编码的参数下标——插入
  stride 后 `args[5]` 变成 int 指针被当成缓冲区解引用，S=32 的用例直接
  aperture violation。
- ✅ **内核模块缓存键冲突**：`builtin_gemv_batch_q8` 与 `builtin_attention`
  （HIP/CUDA）、以及 OpenCL/Vulkan 的 `builtin_gemv` 与 `builtin_gdn_scan`
  共用同一个 id，模块按 id 缓存时会互相串用。改成未占用的号。
- ✅ **长上下文注意力实测**（v1.29.0，MI50 gfx906，bench_strata HIP）。智能体
  场景一上来就是 30k 输入、窗口常到 256k，所以单独把这一档量出来：
  prefill（M=128/512）在 N=4096/16384/32768 上是 953/1072/1088 GFLOPS，
  M=512 N=32768 是 1098 GFLOPS（250.3 ms 一层）——**效率不随 N 衰减**，但只有
  fp16 峰值的 8%。decode（M=1）N=32768 是 0.437 ms/层（76.8 GB/s KV）、
  N=131072 是 1.646 ms/层（81.6 GB/s），换到单 token 前向就是 12 层
  5.2 ms / 19.7 ms：**256k 窗口下 decode 的注意力会超过别的所有项**。
- ❌ **长上下文 decode 加大 split 数 —— 更慢**。原来固定 480 wave（每 CU 8
  wave、25% 占用），长 N 只有 76~82 GB/s，怀疑并行度不足；按 N 提到 1200/2400
  wave 后 N=32768 反而 0.436→0.778 ms、N=131072 1.644→2.871 ms（每片变短后
  prologue 与 scratch 的写读放大盖过收益）。**长上下文慢的原因是内核指令效率，
  不是并行度**——与 prefill 同为峰值的 ~9%。真正要做的是 wave 内复用：
  一个 wave 持 8 个 head 的 q（32 个寄存器），KV 读一次、int8→float 转一次，
  供 8 个 head 共用，省掉现在每个 head 各付一遍的转换与读。
  LDS 里存 float 的做法已排除：LDS 读量会涨 4 倍，比省下的转换指令更贵。
- ✅ **prefill 每 block 放 2 个 m**（v1.28.0）：M=128 N=4096 D=256
  877→953 GFLOPS；D>=192 才启用（D=128 实测退步 10%）。踩到的坑：block 级
  `lo_min/hi_max` 原来直接取本 wave 的可见区间，两个 m 往同一块 LDS 装不同
  内容会让三个 dtype 全部数值错乱；改成取这几个 m 的并集、各 wave 再按自己的
  区间掩码。
- ✅ **与 Strata 的第三次 A/B 实测**（v1.27.0，同日同一次运行，MI50 gfx906
  60 CU，`Strata/engine/docs/ACE_INTEGRATION.md` 有完整表）。Q8_0 GEMV 单列：
  4096→2048（8.91 MB）ace 315.3 GB/s 对 Strata 166.7，**快 1.9 倍**（上一版文档
  是 1.07 倍，ace 的单列快路径改过之后结论变了）；2048→8192（17.83 MB）ace
  454.1 对 562.5，仍慢 1.24 倍；2048→512（1.11 MB）ace 69.7 对 204.9，慢 2.94
  倍，是 1 MB 级形状的发射地板。GDN：T=1 上 ace 递推 27.37 + Strata 的
  out_norm 13.94 = 41.31 us，对 `fused_gdn_step_norm` 25.54 us 仍慢 1.62 倍；
  **T=8 上 58.80 us 对 `gdn_step_norm_multi` 82.38 us，快 1.41 倍**（5.53 对
  10.30 us/token），窗口越长 ace 越占优。
- ❌ **Q8_0 的多列（验证窗口 4/6 列）照 Q8_PACKED 分块搬一版 —— 退步**。
  4 列 81.5 GB/s、6 列 68.2 GB/s，是 ace 现在唯一落后 Strata 3 倍以上的形状
  （Strata 332.6 / 181.6）。每 wave 一行权重、MPAD 列并行时，LDS 每列都要重读
  同一段激活，列越多 LDS 越成瓶颈：2048→512 的 4 列 28.9→20.5、
  6 列 68.2→55.0 GB/s。要赢必须换几何（每 lane 一行、激活用寄存器或 shuffle
  广播），不是把分块搬过来。判据与注释留在 `ace_gemv_batch_dispatch` 里。
- ❌ **F16/BF16 也走整行激活 LDS 暂存（K≤4096）—— 退步**。16 KB 静态 LDS 把每
  CU 的 block 数从 8 压到 4：2048→8192 476→466、4096→2048 305→293、248320 行
  753→746 GB/s。F32 用它的结论不变（那边是 2 block/CU 的持久 grid，占用率不受
  影响）。
- ✅ **Q8 batch 按 N 选分块**（v1.26.0）。中小 N 慢的因子是 LDS 分块的屏障
  次数，不是并行度：R=1 与 blockDim 128/512 都无改善（512 还因
  `launch_bounds(256)` 直接失败），每 lane 16 元素（一次 `uint4`）因寄存器
  压力全面退步（12352×2048 M=1 360→268 GB/s、head 527→374，路径保留但默认
  不用）。SLAB 512→1024 后 K=2048 只剩 2 次屏障，但 32KB 静态 LDS 把每 CU 的
  block 数压到 2，大 N 反而慢（head 1.085→1.365 ms），所以 N≤4096 用
  `builtin_gemv_batch_q8s_*`（SLAB=1024），否则用原入口。
  实测（MI50 F16，权重字节只算一次，M=1/2/3/4）：N=256 0.023/0.023/0.025/
  0.028 → 0.017/0.018/0.021/0.022 ms；N=2048×4096 0.060/0.058/0.071/0.065 →
  0.052/0.055/0.068/0.072；N=5120 与 12352 持平；head 持平。
  MTP 窗口：基线 13.99→13.38 ms（74.75 tok/s），2 token 20.11→20.07 ms
  （1.50× 基线），盈亏平衡接受率 0.61。**小 N 的改善同时落在基线与窗口上，
  投机比值没变**——窗口时间主要花在按 token 线性增长的 MoE 上。
- 验证：ctest 24/24 全绿；`bench_qwen4_decode HIP 3` 仍 9.534 ms /
  104.89 tok/s（单 token 路径无回归）；`test_gemv_q8` 覆盖 batch 的快路径与
  回退路径（三档 dtype × 全部后端），并补 N=8192 K=256 M=2 覆盖 SLAB=512 分支。

### v1.24.0
- ✅ **共享专家并入路由专家的 gu 内核**（−0.24 ms）：专家张量多留一个槽给
  共享专家（下标 `NEXP`），`topk_softmax` 仍只写 KTOP 个路由专家，第 KTOP 个
  槽在初始化时写死一次；gate/up 一次内核算 8 路由 + 1 共享，共享专家的 down
  仍是一次单列 GEMV（读 act 的第 KTOP 槽切片）。gu 的 Ktop 是运行时参数、
  没有 KTOP 专门化，所以 9 槽不会带来寄存器代价；down 保持 KTOP=8 的展开入口
  不变。共享专家 0.65 → **0.19 ms**，MoE 阶段 3.24 → 3.51 ms（并入了 gu）。
- ✅ **新增 `ace_buffer_slice`（缓冲区切片）**：真实 checkpoint 的 qkv 就是一个
  `[3H, K]` 张量，而 ace 是"一 buffer 一算子"；没有切片只能把融合张量拷贝拆开。
  切片不拷贝、不分配设备内存，共享底层分配，释放时只释放句柄。写法按后端而定
  （HIP/CUDA 的 `buf->ptr` 是后端缓冲对象、CPU 是裸地址、OpenCL/Vulkan 是不透明
  对象），所以由可选的后端 op `mem_slice` / `mem_slice_free` 建立视图，
  OpenCL/Vulkan 返回 `ACE_ERROR_NOT_SUPPORTED`；公开头里一直缺的
  `ACE_ERROR_NOT_SUPPORTED`（-10）也一并补上。
- ✅ **投影张量融合**：`bench_qwen4_decode` 把 `[q;k;v;z;ab]`（12352 行）与
  `[q;k;v]`（5120 行）各拼成一个权重张量、用切片取各段句柄，GDN 层少发 4 次
  内核、QSA 层少发 2 次（投影 264 → 96 次），一次 GEMV 就把 12352 行的权重流
  排满：投影 3.38 → **2.56 ms**，有效带宽 355 → 385 GB/s。
- ✅ **残差 + RMSNorm 融合**（`ace_llm_resid_rmsnorm`，源码
  `ACE_BUILTIN_RESID_RMSNORM_SRC`，HIP/CUDA 同名内置 + 可移植回退）：
  decode 每层是"x2 = x + mixer；xn = rmsnorm(x2)…x = x2 + moe + sh；xn = rmsnorm(x)"
  的固定配对，原来是 5 次发射（resid/norm/resid/resid/norm），现在是 2 次
  （第二、三次残差合成一次三路）。resid 的三个输入读进寄存器就算平方和，
  残差输出与归一化输出从同一批寄存器写出。MI50 单次实测（活动流、1000 次）：
  resid 2048 2.55 us、norm 2048 3.96 us，融合后两路 5.91、三路 6.14 us。
- ✅ **共享专家的 down 投影改走内置单列 GEMV**：Ktop=1 时 `ace_llm_moe_down`
  一个 wavefront 只做一行、每 lane 每专家 8~16 元素，在途读太少，而同形状的
  `builtin_gemv`（Q8_PACKED，布局逐字节相同）实测 8.4 → 4.0 us；共享专家
  0.77 → 0.65 ms/token。两条路径输出实测最大相对差 7.8e-4（fp16 舍入）。
- 实测（MI50，`bench_qwen4_decode HIP 10` 各 3 轮）：A/B 同机同轮，
  改前 10.649 / 10.664 / 10.651 ms，四项全上后
  **9.501 / 9.525 / 9.592 ms → 104.3~105.3 tok/s**，有效权重带宽 394 GB/s。
  四项各自的贡献：切片+融合投影 −0.81、共享专家并入 gu −0.24、残差/归一化
  融合与共享专家 down 换 GEMV −0.10。
- 否定结论（都实测过，别再试）：
  - **整 token 图捕获重放没有收益**：`bench_qwen4_decode` 新增 `QWEN4_GRAPH=1`
    （整 token 捕获成一张图、之后每 token 重放一次），10.704 vs 10.669 ms。
    说明 token 时间既不是 CPU 发射开销、也不是内核间隙（每内核约 2.5 us 地板，
    resid 8 个元素也是 2.5 us）主导的，GPU 确实在算。
  - **注意力 KV 分片数已是默认最优**：`ACE_ATTN_GQA_NS` 扫 1/8/15/30/45/60，
    注意力阶段 15.64/2.06/1.20/0.72/0.95/0.87 ms，默认 30（=60 块）最好，
    再分只被 combine 与每片 prologue 吃掉。

### v1.23.0
- ✅ **RMSNorm 的 2048 维快路径：单次 6.63 → 3.46 us**（97 次/ token，0.75 →
  0.40 ms）。原来两遍扫描：第一遍读 x 求平方和，屏障后第二遍再读 x、读 weight、
  写 out，第二遍的两次读与归约是串行的，全等内存延迟。现在 dim == BSIZE*8
  （decode 的 2048 = 256×8）时第一遍就把 x 的 8 个元素与 weight 的 8 个元素
  都读进寄存器（weight 的加载与归约重叠），第二遍不再碰内存。其它 dim 仍走
  两遍扫描。128 线程（每 lane 16 元素）实测 3.65 us，更差，保持 256 线程。
- ✅ **Q8 GEMV 的有符号字节解包改"左移+算术右移"**：`ace_q8_dot8` 原来用
  "掩码 + 条件减法"（每元素 4 条指令），改成 `((int)(w << (24-js))) >> 24`
  （2 条，算术右移自带符号扩展，值逐位一致）。`bench_gemv_q8 HIP`（K=4096）：
  N=8192 F32 452 → 537、F16 470 → 531、BF16 460 → 570 GB/s；N=4096
  F32 366 → 388、F16 372 → 379、BF16 360 → 385 GB/s。head（2048→248320）
  656~719 → 736~759 GB/s（0.85 → 0.76 ms）。**v1.10 时代记的"掩码更快"
  结论已经过期**（那时还没有 LDS 激活暂存、RQ 选择也不同），本版按新数字取移位。
- ✅ **MoE 三段（gu / down / down16）同样改移位解包**：gu 36.78 → 33.25 us
  （59 → 54 寄存器）、down 24.00 → 20.99 us（Ktop=8、H=2048、I=512，MI50，
  同一 hsaco 加载器的 300 次×3 轮）。共享专家（Ktop=1）：gu 10.11 → 9.42、
  down 7.52 → 7.15 us。
- ✅ **gu 去掉不会执行的尾部补齐循环**：H=2048 是 8 的倍数，尾部标量循环一次
  都不跑，但它让编译器把两个累加器、三个行指针与两组缩放指针都保活到循环之后
  （59 → 63 寄存器）。新增 `TAIL` 编译期开关与 `ace_llm_moe_gu_nt_*` 入口，
  host 只在 H % 8 == 0 时选它：40.8 → 36.7 us（12%）。
- 实测（MI50，`bench_qwen4_decode HIP`，两轮 10.668 / 10.641 ms）：11.90 →
  **10.65 ms/token（84.0 → 93.8 tok/s）**，有效权重带宽 315 → 352 GB/s。
- 试过但**更慢**（记录以免重试，都是 gu 的几何变体，同一加载器）：
  ① 四个 wave 分 gate/up（每 lane 16 元素 = 16 B、每 wave 每步 1 KB 连续，
     4 个标量经 LDS 一次屏障交换）36.4 → 45.5 us：激活被 4 个 wave 重复读，
     gate/up 两条流的行本来就不连续；
  ② 一次把 4 步的权重与激活都发出去（提高在途读）36.4 → 57.1 us：寄存器溢出；
  ③ 共享专家把一行的 K 切 2 份给两个 wave（split-K，LDS 合并）8.78 → 8.76 us：
     并行度本来就不是瓶颈；切 4 份 9.86 us。
- **Q8 单列的"一行一个 wavefront + 整行激活搬 LDS"是隔离微基准的假收益**：
  单独一个内核里实测很漂亮（N=8192 K=2048 443 → 655 GB/s、head 552 → 750、
  N=2048 K=4096 反而 445 → 355），但装进生产入口后：
  ① 内联进 `builtin_gemv_*`（与 Q8_0/Q4_K/Q5_K/Q6_K 共享寄存器预算）
     端到端 10.65 → **10.82 ms**（head 0.76 → 0.884 ms、2048→8192 464 → 434 GB/s）；
  ② 按 Q5_K/Q6_K 的先例另编一个 `builtin_gemv_q8lds_*` 独立入口（16KB LDS、
     每 CU 4 块、N>=4096 时启用）后回到 10.661 ms —— 与不改完全一样
     （2048→4096 343 → 380 GB/s 赚，2048→8192 439 → 397 亏，正好抵消）。
  两版都已回退。**并已排掉"LDS 编址"这个猜测**：同几何、同数据、只差 LDS
  取得方式（`extern __shared__` / 静态 `__shared__` / 静态 `__shared__` 经函数
  参数传入，即生产入口的写法）三个内核实测完全一样（2048x8192、4 块/CU：
  26.35 / 26.35 / 26.28 us，718 GB/s；不经 LDS 的对照是 36.92 us、511 GB/s）。
  所以差距不在 ds_read 直接编址，而在"这些形状在整 token 里与前后内核交错"时
  的 L2/DRAM 状态——隔离微基准里权重流可以从空载的显存里跑满，整 token 里
  拿不到。要再捡这条线，必须在 bench_qwen4_decode 里加开关做 A/B，而不是
  用隔离微基准的绝对数字。
- **Q8_PACKED 批量 GEMV 的可行性数字**（隔离微基准，`/tmp` 里的一次性实验，
  未入库）：block 起始把 M 行激活搬进 LDS、每 wavefront 一行权重、每 lane
  16 个 int8。N=8192 K=2048 的权重流 18.87 MB：M=1 28.8 us、M=2 36.3 us、
  M=4 54.1 us——即 2 token 是 1 token 的 1.26 倍、4 token 是 1.88 倍，
  折合每 token 0.63 / 0.47 倍。这是"投机解码把密集部分摊薄"的上界估计；
  注意同几何在微基准里比生产入口快约 20~30%（见上一条），真实收益要打折。
  MoE 一侧没有这个折扣：2 token 会命中最多 16 个专家，专家权重流量接近翻倍
  （每 token 专家权重 1.36 GB），所以端到端倍率会明显低于密集部分。
- grid 上限复测（无尾部循环版）：gu 仍是每 CU 4 块最好（2 块 46.4、3 块 40.5、
  4 块 36.7、6 块 38.1、8 块 37.3 us），down 8 块（23.99）与 12 块（23.95）持平。
- **口径更正**：v1.22.0 记的"gu 183 → 233 GB/s"少算了一半——gu 同时读 gate 与
  up 两条权重流，字节数是 `2 × Ktop × I × (H + 4×H/32)`，所以真实值是
  **366 → 465 GB/s**（按当时 51.7 / 40.6 us）；共享专家 gu 同理是 250 GB/s
  而不是 125。本版 gu 33.25 us 对应 **568 GB/s**，down 20.99 us 对应 447 GB/s
  （down 只读一条流，原口径没错）。同几何只读权重不解包的对照实测是
  13.6 us（694 GB/s），即 gu 现在到该形态访存上限的 82%、down 的 65%。

### v1.22.0
- ✅ **MoE 两段的 grid 上限分开调**：原来统一按每 CU 2 个 block，但每个 wavefront
  的在途读太少（gu 每 lane 每次只发 8 字节 × gate/up 两条流，down 每次一行）。
  MI50 扫描（Ktop=8、H=2048、I=512）：gu 每 CU 4 块最好 51.7 → 40.6 us
  （183 → 233 GB/s，6 块反而 43.4 us；**这两个带宽值少算一半，真实是 366 →
  465 GB/s，见 v1.23.0 的口径更正**）；down 每 CU ≥5 块就饱和 40.4 → 23.8 us
  （234 → 396 GB/s，5~24 块都在 396 附近）。两者最优点不同，所以 `gu=4`、
  `down=8` 分开给。block 大小 128/256 无差别。顺带修正 gu 的 grid 依据：
  迭代数是 `Ktop*I`（每个 wavefront 一次迭代产 1 个 act），原来用 `Ktop*I/2`，
  共享专家（Ktop=1）因此白丢一半并行度。
- ✅ **小 E 路由改"一个 wave 一个 token"**：`builtin_topk_softmax` 用 2 个 wavefront
  的块内 LDS 树，每轮 top-K 要 9 次 `__syncthreads()`，而 gfx906 上 128 线程的
  块内屏障实测约 0.18 us：E=256/K=8 的 MoE 路由要 23 us，而同一形状 K=1 只要
  8 us、空内核地板也是 8 us——代价全在屏障上。新增
  `builtin_topk_softmax_w`（grid=T、block=warpSize）：max / sum(exp) / K 轮
  argmax 全部用 `__shfl_xor` 蝶形完成，K 轮里一次屏障都没有，只在需要归一化时
  用一次 `__syncthreads()` 保证 lane 0 写的 weights 对其他 lane 可见。
  再把 logit 读进寄存器（`w4` / `w8` 两个形状，每 lane 4 / 8 个），K 轮不再碰
  全局内存：E=256/K=8 **23 → 10.3 us**。E>512 仍走 LDS 版（单 wave 版在大 E 上
  更慢：E=8192 时 361 vs 55 us，因为每个 lane 要串行扫 E/64 个元素）。
- 实测（MI50，`bench_qwen4_decode HIP 8`，两轮 11.90 / 11.91 ms）：MoE 段
  5.60 → **3.72 ms/token**，端到端 13.9 → **11.9 ms/token（72.1 → 84.0 tok/s）**，
  有效权重带宽 270 → 315 GB/s。

### v1.21.0
- ✅ **大词表采样改两段式 top-K：vocab 采样 1377 → 27 us，13.9 ms/token
  （71.9 tok/s）**。把整 token 的九个阶段都消融掉之后，剩下 2.61 ms 里有一半
  不是 head GEMV：`builtin_topk_softmax` 对 E=248320 只用 **一个 block 的
  128 个 lane** 把全词表扫三遍（max / sum(exp) / top-K 各一遍），3×248 KB 的
  读全压在这 128 个 lane 的延迟上，MI50 实测 1375.9 us。大词表采样其实只要
  "全局 max + 全局 sum(exp) + top-K 候选"，三件事都能分段并行：
  - P1（`builtin_topk_softmax_p1`，grid = nblk，block = 128）：每块只看自己那
    一段 logits，算段 max、段 `sum(exp(x-段max))`、段内 top-K；
  - P2（`builtin_topk_softmax_p2`，grid = 1）：段 max 归并成全局 max，各段
    和乘 `exp(段max-全局max)` 折算后相加（数值上就是对全词表求和），再把
    `nblk*K` 个候选按同一比较器做 K 轮归并。
  段内候选与全局归并用同一个比较器（值降序、同值小下标优先），所以结果与
  单 block 版逐位一致（`tests/test_moe.c` 加了 E=65536/200000/12000 三个形状，
  含跨段 tie-break，55 个用例全过）。设备端代码在 `src/moe_device.h`，分段
  结果放在每设备只分配一次、按 K≤64 预留的暂存区里（62 KB），K>64 或 E<8192
  仍走单 block 版。MI50 上 1375.9 → **26.7 us**（51 倍），端到端
  15.6 → **13.9 ms/token（64.2 → 71.9 tok/s）**，有效权重带宽 241 → 270 GB/s。
  顺带把"九阶段之外"的账算清楚：head GEMV 846 us（572 MB，677 GB/s）+ 采样
  27 us，不再有 1.3 ms 的采样黑洞。

### v1.20.2
- ✅ **down+combine 改 16 元素/lane、每个 wavefront 两行**：同一专家的相邻两行
  在内存里连续，让 32 个 lane 负责一行、wavefront 的另一半负责下一行，每 lane
  一条 16 字节读，整 wave 读 1 KB 连续（原来每 lane 8 字节、每个 wavefront 一行）。
  微基准（MI50，预热后 300 次平均）down 48.8 → 40.4 us（194 → 234 GB/s），
  端到端 MoE 6.01 → 5.56 ms/token，**16.0 → 15.6 ms/token（64.2 tok/s）**。
- 试过但回退：同样思路做 gate/up 反而更慢，两个变体都记下来以免重试——
  ① gu16（每 lane 16 元素、一个 wavefront 两行）51.2 → 53.2 us：一个 wavefront
  里 gate 与 up 两套 16 字节读、8 个解包量同时活跃，寄存器压力抵消访存收益；
  ② gu2（半个 wavefront 做 gate、另半做 up）51.2 → 58.0 us：每个 wavefront
  只处理一行，并行度减半，且 gate 行与 up 行不在同一段连续内存里。
  原因不同但结论一致：gu 保持"每 wavefront 一行、每 lane 8 元素"的形态最好。

### v1.20.1
- ✅ **专家 FFN 两段改走构建期静态内核**（`ace_llm_moe_gu_*` /
  `ace_llm_moe_down_*`，实现在 `src/moe_device.h`，入口带 `__launch_bounds__(256)`）。
  v1.20.0 那两份走运行期 RTC，小形状下 VGPR 预算没约束：MI50 微基准里
  gu 125 us / down 106 us（75/89 GB/s），改静态后 51 / 50 us（184/190 GB/s），
  与内置 GEMV 同一待遇。集成到端到端后 MoE 6.65 → 6.01 ms/token。
- ✅ **int8 KV 量化改块并行内置内核**（`ACE_BUILTIN_KVQ_SRC`）：旧 DSL 版
  是"一工作项一个 (token,head)"，decode 时 N=1、H=2，整个 GPU 只有 2 个线程
  在跑（一次 50 us）。现在一个线程块处理一个 (token,head)、256 线程分摊
  D=256 个元素、wave 内 shuffle 求 amax。rope+kv 量化 1.22 → **0.07 ms/token**。
- ✅ **共享专家（单专家 FFN）改两次启动**：新增 `ace_llm_ffn_dense_i8`
  （`ace_llm_moe_gu`/`down` 在 idx/wt 为空时按专家 0、权重 1 处理），
  替代原来的 4 次 GEMV + 1 次 swiglu。
- 实测（MI50，`bench_qwen4_decode HIP 6`，三轮 15.97 / 16.12 / 16.12 ms）：
  **17.7 → 16.0 ms/token（56.3 → 62.3 tok/s）**，有效权重带宽 210.9 → 234 GB/s。
- 试过但**回退**的两项（记录以免重试）：
  1. 把 MoE 内核的权重读改成 16 字节向量读（`__builtin_memcpy` 到局部数组、
     或 `uint4` 直接读），内层一旦引入局部数组就落到 local memory，
     MI50 上 gu 从 127 us 变成 917 us；
  2. 把激活搬进 LDS（8 KB/块）后同样慢 7 倍；`ACE_SHARED` 的静态分配
     与循环里的条件读破坏了寄存器提升。
- 试过但**无收益回退**：topK softmax 改成"一个 wavefront 一个 token、全
  shuffle 无屏障"（MI50 上 40 → 33 us，另一版寄存器缓存候选反而 47 us，
  都不如原实现的一半以下），原因未定位（单 block 单 CU 的固定代价似乎
  在 10~20 us 量级），保持原实现。

### v1.20.0
- ✅ **T=1 专家 FFN 压成 2 个内核：MoE 22.0 → 6.65 ms/token**。T=1 时
  `ace_llm_moe_ffn_i8` 的 9 次启动里，route/tile_alloc/gather/combine 四个
  只是在搬 8 个 token 的路由信息，三次分组 GEMM 的 tile 里每专家只有 1 行
  有效。新增 `ace_llm_moe_gu`（gate/up 各 2 行一个 wavefront、SwiGLU 就地算）
  与 `ace_llm_moe_down`（每 wavefront 一行输出、8 个专家行累加后只归约一次，
  combine 融进来），HIP/CUDA 用同名内置内核覆盖（`ACE_BUILTIN_MOE_GU_SRC` /
  `ACE_BUILTIN_MOE_DOWN_SRC`），CPU/OpenCL/Vulkan 走 `include/ace_llm.h` 的
  可移植源码。宿主封装 `ace_llm_moe_decode_i8`（topk_softmax + 两个内核）。
- ✅ **设备级活动流（`ace_set_active_stream`）**：逐次同步实测约 10 us/次且
  与内核大小无关（resid_add 8 个元素 10.4 us、2048 元素 19.7 us，而 2048×2048
  GEMV 21.4 us），一个 token 776 次调用使固定开销达数毫秒。设置活动流后内核
  异步入队，只在 token 边界同步一次：resid 19.7 → 2.2 us、GEMV 21.4 → 11.4 us。
- 实测（MI50，`bench_qwen4_decode HIP 6`，三轮 17.59 / 17.77 / 17.84 ms）：
  **38.8 → 17.7 ms/token（25.8 → 56.3 tok/s）**，有效权重带宽 96.6 →
  210.9 GB/s。消融：MoE 6.65 ms（37.4%）、投影 3.81（21.4%）、rope+kv 量化
  1.22（6.8%）、共享专家 0.99（5.6%）、注意力 0.82、norm 0.76、gdn 0.45、
  router 0.20、残差 0.10。
- 正确性：新增的 `ace_llm_moe_decode_i8` 与旧链路的差异来自旧链路 dec2 的
  int8 激活量化（相对 float 参考差 2.1，即 0.9%）；新内核差 3.9e-05，即更准。
  `ctest` 24/24 全绿。
- 已知未做：gu/down 在微基准里只有 75/89 GB/s（同机 GEMV 异步 397 GB/s），
  topk_softmax 单次仍 37 us（1 token 一个 block 的串行 argmax）；试过把权重读
  改成 16 字节向量读、把激活搬进 LDS，两者都让内核慢了 7~8 倍（局部数组落到
  local memory / LDS 提高占用率压力），已回退，留作后续定位。

### v1.19.0
- ✅ **decode RMSNorm 走 block 并行内置内核：118.5 → 46.9 ms/token（8.44 → 21.3
  tok/s）**。`ace_llm_rmsnorm` 原来是"一工作项一行"，decode（rows=1）时整行
  两遍循环只有单 lane 在跑，每次加载都等满内存延迟——消融实测 2048 维一次
  754 us、每 token 97 次 73.1 ms（占 62%）。做法：`src/builtin_rtc_src.h` 新增
  `ACE_BUILTIN_RMSNORM_SRC`（一个线程块一行、block=256、wave 内 shuffle 归约、
  每个 wave 的部分和进 shared 后广播），HIP/CUDA 用**同名** `ace_llm_rmsnorm`
  注册内置实现，`ace_engine_try_builtin` 优先命中；DSL 那份保持原样给
  CPU/OpenCL/Vulkan（不用 shared/barrier——Vulkan 的 `k_wave_size()`/shuffle 与
  硬件 lane 不保证一致，实测会算错；CPU 无 OpenMP 时 `ACE_SHARED` 直接
  `ACE_ERROR_BACKEND`）。norm 阶段 73.1 → 1.6 ms/token。
- ✅ **bench 增加消融测量（`QWEN4_ABLATE=1` / `QWEN4_SKIP=a,b`）**：原来
  `QWEN4_PROFILE=1` 每次调用前后都同步，776 次同步把总时间放大 2.5 倍
  （各阶段相加 301 ms vs 实际 118 ms），据此得出的占比是错的。消融（关掉
  一类阶段重跑整 token，取差值）不受同步开销影响，各阶段相加与实际总时间
  一致。`QWEN4_PROFILE=1` 保留，仅用于看单次调用量级。
- 实测（MI50，`bench_qwen4_decode HIP 3`，消融）：MoE 专家 22.1 ms（47.3%）、
  共享专家 10.4 ms（22.1%）为当前最大瓶颈，投影 GEMV 5.1 ms，其余合计 3.7 ms。
  正确性：`ctest` 24/24 全绿（`test_llm_ops` 覆盖五端 × 三种 dtype 的
  rmsnorm 精度，内置路径与 DSL 参考实现对齐）。
- ✅ **共享专家改走稠密 FFN（`ace_llm_ffn_i8`）**：E=1 的"MoE"也是 9 次内核
  启动，而它本质就是 gate/up/swiglu/down 四次。新增 `ace_llm_ffn_i8`
  （T=1，Q8_PACKED 权重，gate/up 暂存由调用方给，不自己分配），共享专家
  10.7 → 2.3 ms/token，端到端 46.9 → **38.8 ms/token（25.8 tok/s）**。
- 实测更正：MoE 每层 13 块 scratch 的 alloc+free 只有 **28 us**（v1.18.0 把它
  当主因是错的）；真正的大头是 9 次内核启动本身，其中 tile_alloc 66 us、
  每个 grouped GEMM ~100 us（读 25 MB 权重 300 us，80 GB/s）。
- 下一步（按收益）：① T=1 时把 MoE 前端四个内核（topk/route/tile_alloc/
  gather，148 us/层）合成一个，或直接走"8 个专家的 GEMV"；② combine 融进
  down GEMM 结尾；③ grouped GEMM 在 T=1 时的 4~5 倍带宽差距。

### v1.18.0 (最新)
- ✅ **Qwen4 端到端 decode 链路基准（`bench_qwen4_decode`）**：把 48 层
  （36 GDN + 12 QSA）+ MoE（256 专家 top8）+ LM head 的 decode 前向用 ace
  公开接口串起来实测。MI50：**118.5 ms/token（8.44 tok/s）**，每 token 权重
  流量 3.75 GB（有效 31.7 GB/s），其中 head 0.57 GB、路由专家 1.36 GB。
  逐阶段见上文「Qwen4 端到端 decode 链路」。
  这一步的价值是定位：内核算力都在单算子基准范围内（投影 GEMV 31.8 us、
  注意力 48 us、gdn_step 24.5 us），**时间全花在 GEMM/GEMV 之外的框架开销上**
  ——`ace_llm_rmsnorm` 每行一个线程（decode 只有 1 行，1.17 ms/次 × 97 次）、
  `ace_llm_kv_quantize` 只有 2 个线程、`ace_llm_moe_ffn_i8` 每次调用自己
  分配/释放 13 块 scratch（838 us/层）。
  下一步（按收益）：① wave 并行的 decode RMSNorm/RoPE/KV 量化内核；
  ② MoE FFN 的可复用持久工作区（去掉 per-call 分配）；③ norm+残差融合。
  正确性：`ctest` 24/24 全绿（新基准是手动工具，不进 ctest）。

### v1.17.0
- ✅ **单列 GEMV 的 F32 激活搬进 LDS（Q8_0 / Q8_PACKED / Q4_K / Q5_K / Q6_K）**：
  F32 激活每元素 4 字节，单列快路径里每个行组都要把整行 `x` 读一遍——
  Q8_0（每 32 元素 34 字节权重）的激活读量是权重流的约 1.9 倍，K 量化
  （每元素 0.56~0.82 字节）是 5~7 倍；gfx906 的 L1 只有 16KB，这些重复读
  全部与权重流争同一个端口。
  做法（`src/gemv_quant_device.h`）：block 起始用 256 个线程按 16 字节把整行
  激活拷进 LDS（`ace_gemv_stage_x_f32`，一次 `__syncthreads`），主循环的
  激活读改成 `ds_read_b128`。暂存区由 F32 内核入口声明
  （`__shared__ float xs[4096]`，16KB），F16/BF16 入口传 NULL 不占 LDS；
  K>4096 时回退原来的全局路径。F16/BF16 实测无收益，仍然从全局读。
  实测（MI50 / gfx906，单列 M=1，GB/s；每个形状 20 次迭代，改动前后各跑
  3 次进程取范围）：

  | 基准 / 形状 | 改动前 | 改动后 |
  |-------------|--------|--------|
  | `bench_gemv_q8_0` F32 8192×2048 | 387 | 455~459 |
  | `bench_gemv_q8_0` F32 4096×2048 | 246~262 | 302~435（该形状波动大） |
  | `bench_gemv_q8_0` F32 2048×2048 | 219 | 300~302 |
  | `bench_gemv_q8_0` F32 2048×4096 | 244 | 381~384 |
  | `bench_gemv_q8_0` F32 4096×4096 | 325~392 | 513~519 |
  | `bench_gemv_q8_0` F32 512×2048 | 121 | 157~159 |
  | `bench_gemv_q8_0` F32 2048×512 | 131~134 | 143~145 |
  | `bench_gemv_q8` F32 N=4096 / N=8192（K=4096） | 332 / 413 | 369~375 / 438~472 |
  | `bench_gemv_q4k` F32 N=4096 / N=8192（Q4_K） | 247.7 / 317.3 | 278.7 / 363.4 |
  | `bench_gemv_q4k q5k` F32 N=4096 / N=8192 | 221.0 / 268.9 | 233.5 / 297.4 |
  | `bench_gemv_q4k q6k` F32 N=4096 / N=8192 | 250.9 / 310.5 | 292.0 / 388.0 |

  F16/BF16 同一轮测量与改动前一致（Q8_0 8192×2048 502/477、4096×4096
  561/445；Q4_K 281/359、Q6_K 294/360 GB/s），batch 路径未改。`ctest` 24/24 全绿。

### v1.16.0
- ✅ **Q8 系列单列 GEMV 的持久 grid 从 512 收到每 CU 2 个 block（HIP）**：
  `Q8_PACKED`/`Q8_0` 两条内核都是行组 grid-stride，host 侧把 grid 封顶在
  512 块。MI50 上 120 个 block 就驻满（block=256、4 wave、每 CU 2 块），
  512 块等于跑 4.27 批，最后一批只剩 32 块。封顶改成 `2 × CU`（gfx906 = 120）
  后同一份内核不再有多余批次。同进程交替 A/B（临时环境变量切换封顶值，
  对比完已删除，20 次迭代/形状，GB/s，512 → 120，`bench_gemv_q8_0 HIP` 单列 M=1）：
  F16 8192×2048 473 → 500、4096×2048 410 → 464、2048×4096 355 → 420、
  4096×4096 506 → 559；BF16 458 → 479、397 → 447、344 → 407、491 → 528；
  F32 379 → 388、370 → 392（F32 在 120/240/360 之间差异落在噪声内）。
  `bench_gemv_q8 HIP`（Q8_PACKED，K=4096）：F16 8192 444、4096 367；
  F32 8192 410、4096 332；BF16 8192 428、4096 392。
  无内核改动、语义不变，`ctest` 24/24 全绿。

### v1.15.0
- ✅ **decode 注意力支持 D=256（Qwen4 QSA head_dim）**：第一代 GQA 合并路径
  写死 D<=128，D=256 只能落回 split 路径——每个 (m,h) 各读一遍 KV，MI50
  N=4096 Hkv=2 实测 0.329 ms（有效 KV 带宽 12.8 GB/s，而 KV 只有 4 MB）。
  把每 lane 的 D 槽位数与 LDS tile 行宽提成模板参数，按 D<=128 / D<=256
  各实例化一份；同时修掉 tile 搬运轮数写死 2 轮（D=256 时一个 tile 有
  512 个 int4、blockDim=128 只搬一半）与 combine 启动 blockDim 没按 D 选
  的旧问题。**0.329 → 0.115 ms**。
- ✅ **decode 注意力第二代内核**（`ace_attention_gqa2_decode_body`，M=1 且
  D == NC*waveSize）：tile 搬入时把 K/V 反量化成 fp32 并乘上量化缩放
  （gq 个 q head 共用一份）、内循环无 per-token 分支、softmax 改成 tile 级
  （一 tile 一次 max/exp/acc 缩放）、exp 走硬件 `v_exp_f32`、LDS 行宽错开
  bank、去掉运行期整数除法。实测（MI50, `bin/bench_strata HIP`,
  M=1 N=4096 H=16 Hkv=2）：**D=128 0.096 → 0.066 ms，D=256 0.115 → 0.078 ms**；
  `bench_attention` window 形状 0.039 → 0.029 ms；prefill 不变。
  回退开关 `ACE_ATTN_GQA2=0`。剩余空间见 `docs/QWEN4_ROOFLINE_2026-12.md` §3.5。

### v1.11.0
- ✅ **decode 注意力 GQA 合并（HIP）**：`builtin_attention` 在 M*H 很小
  （decode）时新增快路径——一个 block =（KV head, KV 分片），block 内一个
  wave 负责一个 (m, h)，同一个 KV head 组的 gq 个 q head 共享 LDS 里的同一份
  K/V tile，DRAM 只读一遍；K/V tile 用 int4 搬入并做寄存器双缓冲（算 tile t
  的同时把 t+1 的全局读发出去）。原来 split 路径让 gq 个 q head 各读一遍 KV。
  实测（MI50 gfx906, `bin/bench_attention HIP`, H=16 Hkv=4 D=128）：
  decode M=1 N=2048 0.123 → 0.057 ms（有效带宽 70 → 151 GB/s），
  window M=1 N=4096 winsz=512 0.073 → 0.039 ms；prefill 不变。
  回退开关 `ACE_ATTN_GQA=0`，分片数覆盖 `ACE_ATTN_GQA_NS`。
- ✅ **combine 内核去串行化**：`ace_attention_combine_body` 改成 4 个一组、
  去分支地读各分片的部分状态，让组内 3 次读互相独立可流水。它只有 M*H 个
  block（decode 时 16 个），在 60 CU 上几乎没有并行度，原来每次读都要等一次
  完整 DRAM 延迟。实测这一核单独 15.0 → 6.3 us（rocprofv3），语义不变。
- ✅ **CUDA 补齐融合式（flash）prefill 注意力**：CUDA 之前没有 flash 入口，
  M>=16 的 prefill 只能走"一个工作项一个 (m, h)、逐 token 串行"的朴素实现。
  现在与 HIP 共用 `src/attention_flash_device.h`，CUDA 侧改用动态共享内存
  （这套 LDS 约 58 KB，超过 sm_86 的 48 KB 静态上限，host 端用
  `cuFuncSetAttribute` 放开）。实测（RTX A3000 Laptop sm_86,
  `bin/bench_attention CUDA`, H=16 Hkv=4 D=128）：prefill M=128 N=2048
  5.17 → 0.61 ms（0.40 → 3.4 TFLOPS，8.5×）；decode 0.066 ms 不变。
  仍未对齐 HIP 的 0.29 ms / 7.2 TFLOPS，主要差在 CUDA 没有 `v_dot2_f32_f16`
  这类 half2 点积累加指令（退回 2 次 fp32 乘加）。
- ✅ 测试：`test_llm_kernels` 补 M>=16 的内置注意力覆盖（此前 M 最大只到 8，
  flash 路径完全没被测试到），含 D=64/128、causal/非 causal、多分片(N=512)。
  全量 `ctest` 24/24、`test_llm_kernels` 24/24（CPU/CUDA/OpenCL/Vulkan/HIP）。

### v1.8.9
- ✅ `builtin_moe_gemm` afmt=T 路径共享内存分块 staging 优化（CUDA/HIP
  静态内核）：block 内协作量化（每 32 元素块由前 BM 个线程分摊，int8 值 +
  块缩放写共享内存），`__syncthreads` 后所有列线程读共享量化激活做
  dp4a/sdot4，量化开销从 O(TM·K)/线程降为 O(TM·K/128)/线程；行组循环
  （`rb += BM`）支持任意 TM；尾块协作缺口修复（N 非 128 倍数时量化单元
  按有效线程数 `active` 分摊）。staging 启用条件同时覆盖 CUDA 与 HIP
  （`__CUDA_ARCH__ >= 300` 或 `__HIP_DEVICE_COMPILE__`）。
- ✅ 实测（RTX A3000 Laptop, CUDA, `bin/bench_moe_gemm CUDA`）：decode
  形状（K=2048, rows=32）afmt=T 从 ≈148 ms 降至 ≈0.69 ms（≈215×）；
  prefill 形状（K=768, rows=2048）afmt=T 从 ≈148 ms 降至 ≈9.1 ms
  （0.71 TFLOPS，≈16×，与 afmt=I8 持平略优）。
- ✅ 实测（AMD Radeon Graphics gfx906, HIP, `bin/bench_moe_gemm HIP`）：
  修复 HIP staging 编译守卫后，decode 形状（K=2048, rows=32）FLOAT32
  afmt=T 从 60.7 ms（0.01 TFLOPS）降至 ≈3.06 ms（≈20×，0.03 TFLOPS）；
  prefill 形状（K=768, rows=2048）FLOAT32 afmt=T 从 ≈148 ms（0.04
  TFLOPS）降至 ≈10.35 ms（0.62 TFLOPS，≈14×），与 afmt=I8 的 0.44
  TFLOPS 形成明显优势。
- ✅ CPU 后端内置内核 OpenMP 并行化：`builtin_moe_gemm` / `builtin_gemm` /
  `builtin_topk_softmax` / `builtin_gemv` / `builtin_gemv_batch` /
  `builtin_attention` / `builtin_moe_gather` / `builtin_moe_combine` 的
  外层无竞争循环加 `#pragma omp parallel for schedule(static)`（受
  `ACE_CPU_USE_OPENMP` 守卫）。实测 prefill afmt=T 从 ≈5942 ms 降至
  ≈442 ms（≈13×），decode afmt=T 从 ≈92 ms 降至 ≈10 ms（≈9×）。
- ✅ Vulkan 翻译器：`rewrite_c_casts` 类型名与操作数间补空格（避免
  `int(expr)` 被重写为 `intexpr` 标识符）；记录 shaderc/spirv-cross 不
  支持 main 内 `shared` 声明的工具链限制。
- ✅ 测试：`MoE_Ops_Test` 336/336、`LLM_Ops_Test` 48/48、全量 `ctest`
  24/24（五端）。

### v1.8.8
- ✅ `builtin_moe_gemm` afmt=T 路径性能深化：T 激活在每 32 元素缩放块内做
  对称 int8 量化（amax/127，round-to-nearest，饱和 [-127,127]，与
  `ace_llm_quantize_q8` 同语义），与解包权重 int8 用 dp4a/sdot4 做 int32
  点积，块末乘 (块缩放 x 权重缩放)；CUDA/HIP 静态内核（BM=4 行复用权重
  解码）、OpenCL/Vulkan 回退源码、CPU 模拟实现与测试主机参考逐位一致，
  五端语义收敛。
- ✅ 新增基准工具 `tests/bench_moe_gemm.c`（`bin/bench_moe_gemm [设备]`）：
  MoE grouped GEMM decode/prefill 形状（afmt=T/I8）与 `ace_llm_moe_ffn_i8`
  全链路（Qwen4 类形状 E=64/H=2048/I=768/K_top=4，T=8/512）。
- ✅ 实测（RTX A3000 Laptop, CUDA）：prefill 形状 afmt=I8 ≈10.2 ms
  （0.63 TFLOPS）、afmt=T ≈148 ms（0.04 TFLOPS）；gfx906（HIP）afmt=I8
  ≈14.6 ms（0.44 TFLOPS）。afmt=T 进一步提速（共享内存 staging、更大
  BM）列为 v1.8.9 方向。
- ✅ 测试：`MoE_Ops_Test` 336/336、`LLM_Ops_Test` 48/48、全量 `ctest`
  24/24（五端）。

### v1.8.7
- ✅ 内置 GEMM 内核统一为通用入口：`builtin_gemm` / `builtin_moe_gemm`，
  权重格式由 `fmt`、激活格式由 `afmt`（`ACE_ACT_FMT_T` / `ACE_ACT_FMT_INT8`）
  选择；移除 `builtin_gemm_i8`、`builtin_gemm_i8_a8`、`builtin_moe_gemm_i8`
  三个按格式命名的内核名，后续格式扩展不再新增内核名。
- ✅ `builtin_moe_gemm` 新增 int8 量化激活分组路径（`afmt=ACE_ACT_FMT_INT8`），
  CUDA/HIP 用 `__dp4a` / `sdot4` 做 32 元素块 int32 点积，OpenCL/Vulkan/CPU
  等价实现；五端全部支持。
- ✅ 公共 API：`ace_builtin_gemm` / `ace_builtin_moe_gemm` 及 `_async` 版本；
  `ace_llm.h` 与测试同步迁移。
- ✅ Vulkan 翻译器参数解析上限 16→24（分组 GEMM 17 参数）。
- ✅ 测试：`MoE_Ops_Test` 336/336、`LLM_Ops_Test` 48/48、全量 `ctest` 24/24。

### v1.8.6
- ✅ 新增内置内核 `builtin_moe_gemm_i8`（MoE 分组/变长 INT8 GEMM，按 tile 列表
  动态调度，权重按专家分片 `[E,N,kw]`/`[E,N,scw]`），CPU/CUDA/HIP/OpenCL/Vulkan
  五端全部实现；CUDA/HIP 静态编译（BM=4 行复用权重解码）。
- ✅ 新增内置内核 `builtin_gemm_i8_a8`（int8 激活 + 每 32 K 元素缩放 × Q8_PACKED
  权重），CUDA 用 `__dp4a`、HIP gfx906+ 用 `sdot4` 做 int32 点积，其余后端等价
  标量累加；五端全部实现。
- ✅ 新增可复用 LLM 算子头文件 `include/ace_llm.h`：RMSNorm、residual add、
  SwiGLU、softmax、RoPE、embedding、Q8 量化、KV cache 量化及 `ace_llm_moe_ffn_i8`
  MoE FFN 全链路编排。
- ✅ Vulkan 翻译器支持 `(signed char)` / `(unsigned char)` 多词强转重写；内核缓冲
  参数上限 8→12。
- ✅ 测试：`MoE_Ops_Test` 296/296、`LLM_Ops_Test` 48/48、全量 `ctest` 24/24。

### v1.8.5
- ✅ 新增 5 个内置内核（CPU/CUDA/HIP/OpenCL/Vulkan 五端全部实现）：
  `builtin_moe_route`、`builtin_moe_tile_alloc`、`builtin_moe_gather`、
  `builtin_moe_combine`、`builtin_gemm_i8`；核心仅登记名称，各后端分别实现高性能版本
  （CUDA/HIP 构建期静态编译进 fatbin/hsaco，OpenCL/Vulkan 自包含源码，CPU 等价模拟）。
- ✅ 新增公共封装 `ace_builtin_moe_{route,tile_alloc,gather,combine}`、
  `ace_builtin_gemm_i8` 及对应 `_async` 流版本。
- ✅ 修复后端内核缓存键冲突：`ace_kernel_cache_key` 并入名称哈希；OpenCL/Vulkan 新增
  内核使用唯一缓存 id；Vulkan 内核缓存上限 64→256，GLSL 调试打印改为
  `ACE_DEBUG_KERNEL=1` 才输出。
- ✅ 新增 `MoE_Ops_Test`（208/208 通过）；全量 `ctest` 23/23 通过。

### v1.8.4
- ✅ 内置内核异步执行与 stream 支持：内置启动回调增加 `void* stream`（`NULL` 同步，
  非空后端原生流）；`ace_kernel_invoke_async` 支持 builtin 分发；新增 `ACE_INVOKE_ASYNC`
  与 `ace_builtin_{gdn_step,gemv,gemv_batch,attention,topk_softmax}_async`。CUDA/HIP
  真正异步入队（非空 stream 不 `cuCtxSynchronize`/`hipDeviceSynchronize`），OpenCL 入队
  流队列不 `clFinish`，Vulkan 先同步流内先前工作再提交，CPU 同步语义。
- ✅ decode split-KV 注意力（CUDA/HIP）：`M*H < 64 && N >= 256` 时按每片 256 token
  （最多 16 片）拆分 KV，split 内核写部分 `(max, den, acc)` 到 scratch，combine 内核
  合并；新增 `ace_attention_split_body` / `ace_attention_combine_body` 与 6 个静态入口。
  `bench_attention HIP` decode FLOAT32 0.270→0.094 ms（约 2.9x）。
- ✅ 新增内置内核 `builtin_topk_softmax`（MoE 路由）：ABI `(T, E, K, normalize,
  logits, idx, weights)`，数值稳定 softmax + top-K（同分小下标优先）+ 可选 top-K 内
  归一化；CUDA/HIP 静态编译（`src/moe_device.h`，一 block 一 token，block=128），
  CPU 等价模拟，OpenCL/Vulkan 自包含源码（一工作项一 token）。使用端
  `ace_builtin_topk_softmax(...)` 或 `ACE_INVOKE(dev, builtin_topk_softmax, ...)`。
- ✅ 修复 Vulkan `vk_stream_destroy` 对未提交 fence 的无限等待（仅 `in_use` 时等待）。
- ✅ 验证：`ctest` 22/22 通过；新增 `MoE_TopK_Test`（64/64）与 `Async_Stream_Test`
  （8/8）；`ACE_DEBUG_KERNEL=1` 确认 CUDA/HIP topk 走静态 fatbin/hsaco。

### v1.8.3
- ✅ 新增内置内核 `builtin_attention`（GQA + int8 KV cache 注意力）：
  `ace_builtin_attention(dev, dtype, M, N, H, Hkv, D, scale, causal, winsz,
  Q, Kq, Vq, Ksc, Vsc, O)` 或 `ACE_INVOKE(dev, builtin_attention, ...)`。
  CUDA/HIP 构建期静态编译 f32/f16/bf16 三入口（共享模板 `src/attention_device.h`，
  一 block 一 `(m,h)`、block=1024、wave 级 KV 并行 + 寄存器 online softmax + 跨 wave
  合并）；CPU 等价模拟；OpenCL/Vulkan 自包含源码。`bench_attention HIP` decode
  92.3→0.270 ms、prefill 118.2→4.50 ms、window 23.1→0.079 ms。
- ✅ HIP INT8 GEMM `sdot4` 路径（`ACE_GEMM_DSL_HIP_I8`，gfx906/908/90a/90c 用
  `__builtin_amdgcn_sdot4`，其余标量回退，`ACE_DISABLE_DP4A=1` 可强制回退）；
  `bench_gemm HIP` I8→F32 tb=0 3956→5978 GFLOPS（+51%）。
- ✅ Vulkan 翻译器修复：按参数类型补齐 GLSL 扩展（int8/16/64/fp16/double），
  `if`/`while` 条件中裸数值标量参数改写为 `!= 0` 比较；修复 MoE 分组 GEMM 宏变量
  `_acege` 遮蔽（GLSL/C/OpenCL 三处改 `_acegExp`/`_acegx`）。
- ✅ 验证：`ctest` 20/20 通过（原失败的 `LLM_Kernel_Test`、`GEMM_GROUPED_Test` 修复）；
  `LLM_Kernel_Test` 新增 `builtin_attention` 覆盖（decode/prefill/window、D=64/128、
  inline 与 `ACE_INVOKE`）；新增 `bench_attention` 基准。

### v1.8.2
- ✅ 量化 GEMV 原语族整体「去原语、换 builtin」：统一通用入口
  `builtin_gemv(dev, dtype, fmt, x, w, sc, y, N, K)` 与
  `builtin_gemv_batch(dev, dtype, fmt, x, w, y, N, K, M)`，`fmt` 为 `ace_dtype_t`
  （`Q4_K`/`Q5_K`/`Q6_K`/`Q4_0`/`Q8_0`/`Q8_PACKED`，非 `Q8_PACKED` 时 `sc` 传 `nullptr`）。
  不提供按格式拆分的独立 builtin 名称；使用端可用 inline 封装或
  `ACE_INVOKE(dev, builtin_gemv, ...)`，`KInvoker` 支持 `nullptr_t` 可选缓冲区。
- ✅ 移除全部 `k_gemv_*` / `*_batch` 公共宏、`ace_launch_gemv_*` 与 `ace_cpu_gemv*`；
  core `engine_cpu_ops.c` 只保留 `reduce` / `prefix_scan` / `gemm_tile`，不持有内置
  内核源码。各端在 `ace_backend_init_extra()` 注册 `builtin_gemv` / `builtin_gemv_batch`。
- ✅ 五端内置实现：CPU 等价模拟；CUDA/HIP 构建期静态编译 6 个入口（f32/f16/bf16 ×
  gemv/batch），共享设备模板 `src/gemv_quant_device.h`（8 元素分块、每 wave 4 行共享
  激活、batch 每 wave 2 行、shuffle 归约无块屏障、Q8_PACKED 块内归约）；OpenCL/Vulkan
  后端内置源码复用内部 DSL，空 `sc` 以权重缓冲区占位。
- ✅ 修复 HIP `__ldcg` 缺少 `unsigned int*` 重载（`_ACEG_LDCG` 改直接解引用），
  HIP 上 `GEMV_Q4K/Q5K/Q6K_Test` 转通过；Vulkan/OpenCL 缓冲区按 16 字节对齐多分配并清零
  尾部，修复 Q6_K 210 字节块末尾字读取越界（NVIDIA/llvmpipe robust buffer access 读 0）；
  Q8_PACKED 网格修正为 `grid=N`。
- ✅ 验证：6 项 GEMV 测试各 24/24 通过；`ctest` 18/20（仅剩既有 `LLM_Kernel_Test`、
  `GEMM_GROUPED_Test`）；`ACE_DEBUG_KERNEL=1` 确认 CUDA/HIP 不触发运行时编译；
  `bench_gemv_q4k HIP` M=1 151~206 GB/s，`bench_gemv_q8 HIP` 86~101 GB/s。

### v1.8.1
- ✅ 重度性能瓶颈路径统一到 builtin：`builtin_gdn_step` 在 CUDA/HIP 上优于原语
  `k_gdn_step`（静态编译），OpenCL/Vulkan 持平，保留 builtin 作为唯一重度实现。
- ✅ 移除 `k_gdn_step` 语义原语：删除 `include/ace.h` 的 `k_gdn_step` /
  `ace_launch_gdn_step` / `ACE_GDN_*`，删除 `src/ace_gdn_dsl.h` 及
  CUDA/HIP/OpenCL/Vulkan 的 DSL 注入；测试与 benchmark 的原语路径同步移除。
- ✅ 各端 builtin 实现自包含：CPU 模拟移入 `src/cpu/cpu_builtin_kernels.c` 并删除
  core 侧 `ace_cpu_gdn_step`；OpenCL/Vulkan 内置 row-group（S≤128）与串行（S>128）
  源码，Vulkan 软件渲染器自动走串行路径；CUDA/HIP 继续静态编译。
- ✅ 验证：`ACE_LLM_GDN_ONLY=1 ./bin/test_llm_kernels` 24/24 通过；
  `ctest` 15/20，5 项既有失败与基线一致。

### v1.8.0
- ✅ 新增后端内置高性能内核（built-in kernels）机制：核心只保留内核名表与
  `(backend, kernel_name)` 分发（`ace_builtin_kernel`），不持有任何实现源码；
  各后端在 `ace_backend_init_extra()` 中用内部接口 `ace_builtin_register()` 注册。
  内置内核缺实现时直接报 `ACE_ERROR_BACKEND`，不隐式回退 JIT；不提供查询设备
  支持情况的公共 API，使用端无需了解后端差异。
- ✅ 首个内置内核 `builtin_gdn_step`：使用端可用 `ACE_INVOKE(dev, builtin_gdn_step, ...)`
  或 inline 封装 `ace_builtin_gdn_step(...)`。五端全部实现：CPU 等价模拟；
  CUDA/HIP 构建期静态编译（nvcc fatbin / hipcc hsaco 多架构嵌入后端库，
  运行时 `cuModuleLoadData` / `hipModuleLoadData`，完全绕开 NVRTC/HIPRTC）；
  OpenCL/Vulkan 复用 row-group DSL（S≤128）与串行源码（S>128）。
- ✅ 内置内核采用合并访存 row-group 几何（block=(32,8)，`grid=(h_v,ceil(S/32))`），
  S≤128 寄存器快速路径、S>128 两遍扫描通用路径。`bench_gdn_step` 新增 builtin 对比：
  CUDA FP32 339 vs 114 GB/s（约 3x），HIP 152 vs 130 GB/s（约 1.17x），OpenCL 持平。
- ✅ `test_llm_kernels` 扩展 builtin 覆盖（inline 封装 ×2 pairing、`ACE_INVOKE`、
  S=32/160）：`ACE_LLM_GDN_ONLY=1` 24/24 通过；`ctest` 仍为 15/20，5 项失败与基线一致。

### v1.7.1
- ✅ 新增 `k_gdn_step` 语义原语（五端统一，使用端一行调用）：row-group 并行
  （CB=32/RG=8，block=256，`grid=(h_v,ceil(S/32))`），每线程 ≤16 个 state 寄存器，
  `work[256]` 共享内存归约；去掉 delta 广播屏障，每 row-group 独立重算 delta。
  `ace_launch_gdn_step(h_v,S)` 提供 2D 启动配置；CPU 参考后端改为无屏障串行列实现，
  修复 OpenMP 竞态。DSL 注入覆盖 CUDA/HIP/OpenCL/Vulkan。
- ✅ Vulkan：`ACE_GDN_STEP_DSL_VK` 的 `while(0)` 改为 GLSL 合法的 `while(false)`；
  软件渲染器（llvmpipe/softpipe/SwiftShader/lavapipe）自动使用无屏障串行 DSL 变体，
  硬件 Vulkan 保持 row-group 快路径。修复 `f32_to_f16` 无符号指数下溢回绕并补齐
  `f16_to_f32` subnormal 处理，GDN FLOAT16/Vulkan 由 `-inf` 转为正确值。
- ✅ 新增 `bench_gdn_step`：Qwen4 geometry `S=128 h_k=16 h_v=32`，对比 legacy 与 `k_gdn_step`。
  HIP(gfx906) FP32 约 29.75→123.32 GB/s（~4x），Vulkan 硬件设备约 1.3~1.5x；
  CUDA 本机多次测量波动大（0.05~2 ms），暂不作稳定加速比结论。
- ✅ `test_llm_kernels` 的 GDN 用例前移到 attention 之前，避免既有 Vulkan attention
  编译失败掩盖 GDN 覆盖；`ACE_LLM_GDN_ONLY=1` 下 24/24 全通过
  （CPU/CUDA/OpenCL/4×Vulkan/HIP × FLOAT32/FLOAT16/BFLOAT16）。
- ⚠️ `ctest` 仍为 15/20，5 项失败与 v1.7.0 基线完全一致（LLM/GEMM_GROUPED/GEMV_Q4K/Q5K/Q6K），
  未新增回归；其中 LLM 失败来自既有 Vulkan attention 的 `acc[128]` 与 `int && bool` GLSL 编译错误。

### v1.7.0
- ✅ 新增 GDN（gated delta net）可移植核心算子（面向 Qwen4 线性注意力层）：
  `llm_gdn_step`（delta-rule 状态递推，列并行免 barrier，state `(i,h,j)` 布局，
  支持 Qwen4 grouped 与 GGUF modulo 两种 head 配对）、`llm_gdn_conv`（4-tap 因果 conv
  + SiLU + conv_state 原地左移）、`llm_gdn_l2_norm`（末轴 L2 归一）。一份 `ACE_KERNEL`
  源码五端一致；`test_llm_kernels` 覆盖 4 场景 × 3 dtype，CPU/CUDA/HIP/OpenCL 全通过，
  Vulkan GDN 内核编译通过。
- ✅ 修复 OpenCL `f32_to_f16` 下溢回绕 bug：无符号 `exp - 112u` 对小值（FP32 指数 <112，
  如 GDN readout ~1e-6）回绕成巨大值误判为 inf；改为有符号指数并正确处理 subnormal，
  FLOAT16/OpenCL 的 GDN 由 `-inf` 转为正确值，`test_llm_kernels` FLOAT16/OpenCL 由失败转通过。
- ⚠️ 本机既有问题（与本版本无关）：当前 Vulkan 设备（Intel ARL / shaderc）对既有
  `llm_attention` 的 `acc[128]` 局部数组与 `llm_attention_gqa_i8` 的 `int && bool` 报
  GLSL 编译错误；`ctest` 为 15/20 通过（5 项既有失败：LLM/GEMM_GROUPED/GEMV_Q4K/Q5K/Q6K）。
  A/B 验证（stash 前后）确认这些失败在修改前即存在。

### v1.6.0
- ✅ 新增 QSA-like 可移植注意力 `llm_attention_gqa_i8`（单份 `ACE_KERNEL` 源码五端）：
  GQA（H query head 共享 Hkv KV head，组映射 `h/(H/Hkv)`）、int8 K/V cache
  （`signed char` + per-(token,head) float scale，内核内反量化）、causal 与
  sliding-window mask、在线 flash-style softmax。`test_llm_kernels` 覆盖
  decode(M=1)/prefill(M=N)/sliding-window 三种场景 × 三种 dtype × CPU/CUDA/OpenCL。
- ✅ 新增可移植 RoPE 内核 `llm_rope`：Qwen interleaved（相邻维度配对）与 LLaMA
  half-split 两种布局，cos/sin 表 host 预算；三后端 × 三 dtype 全通过。
- ✅ 记录两条五端内核编写陷阱：内核体内顶层逗号（如 `int a, b;`）会被 `ACE_KERNEL`
  宏当成参数分隔符而编译失败，须拆成单变量声明；`half`/`cos`/`sin` 在 OpenCL 是
  保留字/内建名，不能作变量或参数名。

### v1.5.0
- ✅ 新增可移植 decode attention 基础版 `llm_attention`：单份 `ACE_KERNEL` 源码的
  scaled dot-product attention，在线（flash-style）softmax 免存 score 数组、数值稳定；
  Q/O `[M,H,D]`、K/V `[N,H,D]`；一个 work-item 处理一个 (query, head)。
  `test_llm_kernels` 覆盖 CPU/CUDA/OpenCL × FLOAT32/FLOAT16/BFLOAT16，含 N=8 与
  非对齐 N=17 两种 KV 长度，9/9 通过。
- ✅ 修复 CUDA 异步内核启动段错误：`ace_kernel_invoke_async` 的 `kernel_def.config`
  未初始化（同步路径有设置），后端读到栈上野指针导致 NVRTC 崩溃；补齐后
  `example_runtime_advanced` CUDA 多流/graph replay 均通过。修复在 core 转发层，
  对 HIP/OpenCL/Vulkan 异步路径同样生效。
- ✅ 三后端覆盖验证：本机 CUDA 12.9（NVRTC 12.9 + GTX 1050 Ti）PATH 正确配置后，
  `ctest` 20/20 全部通过（CPU/CUDA/OpenCL 真实三端，非隔离降级）。

### v1.4.0
- ✅ 补齐原生量化家族统一 GEMV：`ACE_DTYPE_Q4_K` / `Q5_K` / `Q6_K` / `Q4_0` / `Q8_0` / `Q8_PACKED`，
  统一入口 `k_gemv_quant` / `k_gemv_quant_batch`，`w = A * q + C` 归一化为不同格式的缩放/零点表达
- ✅ DSL 从 4 元素分块升级为 8 元素分块：权重一次 64 位加载，元数据解码开销减半；
  新增 `_ACEG_LDX8` / `_ACEG_LDX8_SAFE` / `_ACEG_DOT8X` / `_ACEG_ROW_ACC` / `_ACEG_WAVE_STORE` / `_ACEG_B2_*`
- ✅ 每 wave 4 行共享激活（M=1）与 small-M 每 wave 2 行共享激活（M=4/8），权重用 `_ACEG_LDCG`（`__ldcg`）流式加载避免污染 `x` 缓存
- ✅ 三后端（CUDA/HIP/OpenCL）新增 `_ACEG_LDX8` 生成：FLOAT32 用两个 `float4`；
  native FLOAT16 用 `__half2`（CUDA/HIP）/ `half4`（OpenCL）；BFLOAT16 用 `ushort4` + `_ACEG_U2F`
- ✅ 修复生成代码缓冲区溢出：`conv_macros[2048]` 构建前移到 `total_len` 计算之前并计入长度
- ✅ 修复 CUDA/HIP dtype 操作函数重复注入导致 BFLOAT16 `kmul`/`ksub` 重定义（`test_dtype` 18/18）
- ✅ CPU 转发层改 grid-stride 行循环以适配 `ACE_GEMV_QUANT_ROWS_PER_BLOCK=16` 的新启动配置；batch 路径补行循环，修复漏行
- ✅ `bench_gemv_q4k` 改为时间驱动预热/测量；本机 CUDA 12.9 GTX 1050 Ti 实测 M=1/N=8192 达 55.28 GB/s
- ✅ 新增 `tests/test_gemv_q5k.c` / `test_gemv_q6k.c` / `test_gemv_q4_0.c` / `test_gemv_q8_0.c` 与 `tests/lib/ace_bench.h` 可移植计时器
- ✅ CUDA sm_61+ INT8 GEMM 自动选 `__dp4a` 专用 DSL（使用端一份源码不变）：512×4096×4096 从 666.94 提升到 941.15 GFLOPS（+41.1%）；`ACE_DISABLE_DP4A=1` 可回退对比
- ✅ `bench_gemm` 新增 INT8→FLOAT32 用例与时间驱动预热/测量；`total_len` 改为按实际选中的 GEMM DSL 计算，避免缓冲区长度不匹配
- ✅ 新增可移植 MoE 分组 GEMM `k_gemm_grouped`：复用 `k_gemm_tile`（自动继承 dp4a/Wmma 等后端优化），
  `ace_group_layout` 按 64 对齐专家 token，`ace_launch_gemm_grouped` 启动；五端注入（OpenCL 裸展开变体、Vulkan `k_gemm_tile_off`）；
  修复 CPU 后端共享内存检测未识别 `k_gemm_grouped(` 导致结果全 0 的问题；`test_gemm_grouped` 6/6 通过
- ✅ 修复 OpenCL `k_gemm_tile` 地址空间编译错误：新增 `ACE_GEMM_GLOBAL` 限定符宏，GEMM 三项测试在 OpenCL 上 9/9 通过；
  CUDA INT8 dp4a 吞吐无回归（512×4096×4096 934.43 GFLOPS）
- ✅ 修复 OpenCL 全后端 `clBuildProgram` 段错误（原误判为 GEMV DSL 段错误）。真实根因有两层：
  1. `snprintf` 格式串 `%s` 数量与参数数量不匹配（注入 DSL 从 8 个改为 1 个时未同步格式串），读取野指针导致崩溃；现改为单一 `%s` 动态拼装 DSL，从结构上消除这类不匹配。
  2. Intel UHD 630 声明支持 `cl_khr_subgroups`，但其 `sub_group_*`（如 `sub_group_get_size`）内建在 `clBuildProgram` 触发驱动段错误；现默认走可移植 workgroup fallback（wave=1，语义正确），`ACE_OCL_SUBGROUPS=1` 可显式启用原生 subgroup。
  同时改为按需注入 DSL（只注入内核实际引用的语义原语）。`ctest` 20/20 全部通过，`test_portability` 30/30、`test_gemm*` 9/9、六个 GEMV 用例全通过。
- ✅ 修复 CUDA 异步内核启动段错误：`ace_kernel_invoke_async`（`engine_runtime.c`）构造的
  `kernel_def` 未初始化 `config` 字段（同步 `ace_kernel_invoke` 有设置），后端读到栈上野指针
  导致 NVRTC 编译时崩溃。补齐 `kernel_def.config` 后，`example_runtime_advanced` 的 CUDA
  多流并发与 graph replay 均通过；修复位于 core 转发层，对 HIP/OpenCL/Vulkan 异步路径同样生效。
- 🔧 待办：Vulkan GLSL 量化 GEMV 仍为逐元素 grid-stride，需同步 8 元素分块与子组归约。

### v1.3.0
- ✅ 新增可移植 tiled GEMM 语义原语 `k_gemm_tile` 与 `ace_launch_gemm(M, N)`，五端统一
- ✅ CUDA FLOAT16（sm_70+）/ BFLOAT16（sm_80+）自动选择 `nvcuda::wmma` Tensor Core 路径，内部 128×128 块、启动自动适配网格，使用端代码不变
- ✅ 修复 CUDA 后端手动定义 `__CUDA_ARCH__` 的错误；消除 Tensor Core B 共享内存转置 bank 冲突
- ✅ Vulkan `k_gemm_tile` 从全局内存降级路径升级为 GLSL 共享内存分块路径（64×64 块，自动注入 shared 声明）
- ✅ HIP FLOAT16 路径在 gfx906 使用 `v_dot2_f32_f16`；BFLOAT16 位搬运转换；unroll 2 抑制寄存器溢出
- ✅ 新增 `GEMM_Test`、`bench_gemm` 性能基准与 `docs/GEMM_DESIGN.md`
- ✅ 新增量化 GEMV 语义原语 `k_gemv_q8`（五端统一，打包 INT8 权重 + 块缩放）与 `GEMV_Q8_Test`、`bench_gemv_q8`
- ✅ Vulkan buffer 声明改为按参数指针类型生成（支持同内核混用 `T*`、`unsigned int*`、`float*`）
- ✅ 新增 `docs/STRATA_QWEN4_GAP.md`：对照 Strata-gfx906/Qwen4 热点的能力差距与优先级
- ✅ GGUF Q4_K GEMV 与统一量化入口 `k_gemv_quant(x, w, fmt, y, N, K, work)`：`fmt` 为 `ace_dtype_t`（`ACE_DTYPE_Q4_K` / `ACE_DTYPE_Q8_PACKED`）；新增 `ACE_DTYPE_Q4_0`（`k_gemv_q4_0`，sidecar float 缩放）与 `ACE_DTYPE_Q8_0`（复用 `k_gemv_q8` 路径，host 侧 fp16→float 预转换）；`bench_gemv_q4k` HIP FLOAT16 约 520/570 GFLOPS（M=1）、M=4 约 264 GFLOPS、M=8 约 173 GFLOPS
- ✅ 打包尺寸查询：`ace_dtype_pack_info` / `ace_dtype_packed_size` / `ace_dtype_packed_count`（Q4_K=144/256，Q8_PACKED=36/32，Q4_0=18/32，Q8_0=34/32）
- ✅ Vulkan GLSL Q4_K batch 重写为 shuffle 归约（RADV wave64：M=8 约 0.76 ms，较之前 8.5 ms 提升约 11x）
- ✅ CPU 重型原语迁出头文件；仅 `ace_cpu_gemv` / `ace_cpu_gemv_batch` 等 API 转发
- ✅ HIP 后端支持 `ACE_DEBUG_KERNEL=1` 打印生成代码

### v1.2.1
- ✅ 新增 `ACE_SHARED` 共享内存与可移植 `BARRIER()`：CUDA/HIP/OpenCL/CPU 全部支持
- ✅ CPU 检测到共享内存/屏障内核时自动切换块级 OpenMP 调度（调度细节留在 CPU 后端）
- ✅ GPU 后端参数上限从 16 提升到 32，并检查 OpenCL `clSetKernelArg` 错误
- ✅ 内核代码生成调试输出默认关闭，设置 `ACE_DEBUG_KERNEL=1` 后开启
- ✅ `Kernel_Test` 新增共享内存块归约测试

### v1.2.0
- ✅ 统一 1D/2D/3D 索引语义：`GID_X/Y/Z`、`LID_X/Y/Z`、`BID_X/Y/Z`、`BSIZE`、`NBLOCKS`、`GRID_X/Y/Z`
- ✅ 新增 LLM 类型转换与数学辅助函数：`k_to_float`、`k_from_float`、`kexp`、`krsqrt` 等
- ✅ 新增 `ace_buffer_copy`（同设备后端直拷、跨设备自动经主机暂存）和缓冲区越界检查
- ✅ 修复 CUDA 多设备上下文切换下内存读/写/释放的上下文选择
- ✅ 新增 LLM 内核测试（RMSNorm/SwiGLU/softmax/行向量线性层）和多设备测试
- ✅ 新增 `docs/LLM_GUIDE.md` 与 `docs/ROADMAP.md`

### v1.1.0
- ✅ 重构：将数据类型表从全局改为设备级别
  - CUDA: 根据计算能力动态初始化
  - OpenCL: 根据设备扩展支持动态初始化
  - Vulkan: 根据设备特性动态初始化
- ✅ 测试：实现整数类型的 DIV 和 SCALE 操作测试
- ✅ 修复：UINT8 减法测试的无符号溢出回绕验证

### v1.0.0
- ✅ 完成三后端表驱动架构重构
- ✅ 修复 Vulkan 后端 FLOAT16/BF16/INT64/FLOAT64 支持
- ✅ 修复 Vulkan push constants 对齐问题
- ✅ 修复 OpenCL `__global` 限定符位置
- ✅ 修复 OpenCL 标量参数传递
- ✅ 测试体系重构：4 个核心测试 + 3 个示例测试，全部通过
