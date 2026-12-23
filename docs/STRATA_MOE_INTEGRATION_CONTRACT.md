# Strata 的 MoE 专家段换成 ace：集成契约

只读分析（2026-12-24）。两个仓库都没改代码，没有申请显存。

回答一个问题：**要把 Strata 的 MoE 专家计算换成 ace 的，具体要动什么。**

所有结论带 `文件:行号`。分四类标注可信度：

- **[核实]** 读到了代码本体
- **[公式]** 从同一处的算式反推（不是显式常量）
- **[未核实]** 只找到一个调用点/没找到，写清"没有证据"，不猜
- **[没有对应物]** ace 侧确实没有这个能力

---

## 0. 一句话结论

- **decode（T=1）能最小替换**：ace 有一条 K-quant 专家快路径，权重布局就是
  Strata 手里的 GGUF 原始块，`ace_buffer_wrap` 直接包，不用复制。见 §4。
- **prefill（M>1）不能最小替换**：ace 的分组 GEMM 只吃 `Q8_PACKED` 权重，
  K-quant 分组能力**没有对应物**，先把专家权重 repack（一次复制）或者补能力，
  否则只能整体替换。见 §3.1、§4。
- 两边的**激活块布局是同一个**（36 B / 32 值），这一处是零成本的。见 §2.3。

---

## 1. 逐处函数映射

### 1.1 Strata 侧的实际路径（只有一条专家实现）

| 步骤 | Strata 的位置 | 说明 |
|---|---|---|
| 唯一的调用点 | [prefill.cpp:8299](file:///home/bing/Strata-gfx906/engine/src/prefill/prefill.cpp#L8299) | `native_expert_i8(...)`，**全仓库只有这一处** [核实] |
| 专家 FFN 入口 | [iq_kernels.cu:8470](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/iq_kernels.cu#L8470) | `native_expert_i8(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch, out, stream)` |
| gate/up 的 launch | [iq_kernels.cu:8550](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/iq_kernels.cu#L8550) 前后（`check("native_expert_i8/gu")`） | 跳到 `i8_launch` / `i8b_launch` |
| down 的 launch | [iq_kernels.cu:8561](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/iq_kernels.cu#L8561)（`check("native_expert_i8/down")`） | 同一个 wrapper，`GU=false` |
| gate/up 内核 | [i8_expert.cuh:568](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L568) `i8_kernel<T, GU=true, ...>` / [i8_expert.cuh:942](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L942) `i8b_kernel<T, true>`（128 行一 tile 的变体 B） | 模板参数 T = 行内条目数、TM = tile 码 [核实] |
| down 内核 | 同上，`GU=false` | [核实] |
| SwiGLU | **融合在 gate/up 内核里**：GU 分支写 `hq`（量化后的 H）与 `out`，[i8_expert.cuh:1194-1208](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L1194-L1208) 的 launch 参数可见 `x → hq → out` | 没有独立的 SwiGLU 内核 [核实] |
| 激活量化（进入 gate/up 之前） | 调用方送进来的就是量化后的激活 `const block_q8_1* x`（[i8_expert.cuh:1162](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L1162)）；生产者未在本文件内 | 见 §1.3 [未核实] |
| 专家分组 / tile 表 | 调用方给 `grp_ptr / grp_start / n_groups / ent_tok / ent_dst`（[i8_expert.cuh:1159-1166](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L1159-L1166)）；tile 表由 wrapper 自己从 scratch 里切（[iq_kernels.cu:8421-8423](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/iq_kernels.cu#L8421-L8423)） | 路由的 `off/cnt/order` 在 [prefill.cpp:7831-7841](file:///home/bing/Strata-gfx906/engine/src/prefill/prefill.cpp#L7831-L7841) [核实] |
| combine（按路由权重加权求和） | **没有独立的 combine 内核**：down 用 `ent_dst` 直接写目标槽位（[i8_expert.cuh:1217-1230](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L1217-L1230)） | 路由权重在哪一步乘上**未核实**（`I8Args` 里没有权重数组）[未核实] |

### 1.2 ace 侧的对应入口

| 步骤 | ace 的入口 | 说明 |
|---|---|---|
| 分组 GEMM（prefill 用） | `ace_builtin_moe_gemm` [ace.h:1392-1413](file:///home/bing/agierCompute/include/ace.h#L1392-L1413)，内置名 `builtin_moe_gemm` | 参数 `E/N/K/TM/cap` + tile/route 元数据 + `sorted_x/sorted_xsc/w/sc/sorted_y`；权重固定 `Q8_PACKED` |
| 全链路（Q8_PACKED，M 行） | `ace_llm_moe_ffn_i8` [ace_llm.h:419-500](file:///home/bing/agierCompute/include/ace_llm.h#L419-L500) | topk → route → tile_alloc → gather → gu → swiglu → down → combine，七次启动 |
| gate/up（decode，Q8_PACKED） | `ace_llm_moe_gu` [ace_llm.h:527-660](file:///home/bing/agierCompute/include/ace_llm.h#L527-L660) | 融合 SwiGLU，输出 `act` |
| down（decode，Q8_PACKED） | `ace_llm_moe_down` 同上 | 融合 combine |
| gate/up + SwiGLU（decode，**K-quant**） | `ace_llm_moe_gu_kq` [ace_llm.h:682-696](file:///home/bing/agierCompute/include/ace_llm.h#L682-L696) | 权重 `[E, I, (H/256)×块字节]`，原始 GGUF 块，无缩放数组 |
| down + combine（decode，**K-quant**） | `ace_llm_moe_down_kq` [ace_llm.h:698-712](file:///home/bing/agierCompute/include/ace_llm.h#L698-L712) | `out[h] = Σ_s wt[s]·dot(down 行(e=idx[s], h), act[s])` |
| 整链（decode，K-quant） | `ace_llm_moe_ffn_kq` [ace_llm.h:714-728](file:///home/bing/agierCompute/include/ace_llm.h#L714-L728) | topk_softmax → gu → down，三次启动 |
| 激活量化 | `ace_llm_quantize_q8` [ace_llm.h:158-190](file:///home/bing/agierCompute/include/ace_llm.h#L158-L190) | 一工作项一个 32 值块 |
| 路由 / 分组 / 收集 / 合并 | `ace_builtin_moe_route` / `_tile_alloc` / `_gather` / `_combine` [ace.h:1278-1345](file:///home/bing/agierCompute/include/ace.h#L1278-L1345) | 与 Strata 的 `off/cnt/order` 是同一套语义，但布局是 ace 自己的 |

### 1.3 对不上的地方（逐条）

1. **激活量化谁来产生**：Strata 在调用专家段之前就把激活量化成 `block_q8_1` 并传进来
   （[i8_expert.cuh:1162](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L1162)）；ace 的 K-quant 路径是**在核内**从 float 激活量化
   （[ace_llm.h:663-671](file:///home/bing/agierCompute/include/ace_llm.h#L663-L671) 注释"权重换成 GGUF 原始 K-quant 块"，`x` 是 `dtype` 激活）。
   → 想在 decode 上复用 Strata 已经量化好的激活，**没有对应物**（见 §3.5）。
2. **combine**：Strata 侧找不到独立 combine（[未核实]）；ace 有 `ace_builtin_moe_combine`，
   K-quant 侧的 combine 融在 `ace_llm_moe_down_kq` 里（[ace_llm.h:709](file:///home/bing/agierCompute/include/ace_llm.h#L698)）。
3. **SwiGLU**：两边都融合在 gate/up 里，语义一致（`silu(gate)·up`）。
4. **专家权重格式**：见 §2.1，prefill 侧是硬缺口。

---

## 2. 缓冲与格式

### 2.1 专家权重（Strata → ace）

| 项 | Strata | ace | 能否直接吃 |
|---|---|---|---|
| 形态 | 每个专家一块连续 blob，块内是**原样 GGUF 量化块**；`gu_type / d_type` 是 GGUF 类型 id，没有单独缩放数组；每格式的偏移由 `I8Off{o8,o4,o1,oh,o0,o2}` 决定（[i8_expert.cuh:147](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L147)） | `ACE_DTYPE_Q4_K/Q5_K/Q6_K/IQ4_XS` 就是同一批块（[ace.h:280-286](file:///home/bing/agierCompute/include/ace.h#L280-L286)：144/176/210/136 B 每 256 元素） | **能**，`ace_buffer_wrap` 不校验 `size % 块字节`（设计稿 §1.5），raw blob 可以整块包 |
| 每专家排布 | 一个专家的 gate/up/down 在**同一块**里，按 `up_off / down_off / bytes` 算（CPU 对照实现 [native_expert.cpp:62-75](file:///home/bing/Strata-gfx906/engine/src/hy4flash_gguf/cpu/native_expert.cpp#L62-L75)） | `gate_w`、`up_w`、`down_w` 是**三个独立缓冲**，各自 `[E, I, (H/256)×块]` / `[E, H, (I/256)×块]`（[ace_llm.h:668-671](file:///home/bing/agierCompute/include/ace_llm.h#L668-L671)） | **要看交错方式**：块内若是 [gate I 行][up I 行][down H 行] 首尾相接，ace 的 `E` 步长（= I 行）对不上，只能**逐专家调用**（`E=1`）或用切片后自己拼；**不需要复制**，但发射次数 ×E |
| 格式混合 | 一层里 120 个张量实际是 Q4_K 48 / Q5_K 48 / Q6_K 8 / IQ4_XS 16（[KERNEL_BENCH.md:952](file:///home/bing/agierCompute/docs/KERNEL_BENCH.md#L952)） | 一次调用一个 `fmt`；`ace_llm_is_kquant` **不含 IQ4_XS**（[ace_llm.h:677-680](file:///home/bing/agierCompute/include/ace_llm.h#L677-L680)） | **不能**：IQ4_XS 那 16 个没有入口；同层混 fmt 时按 fmt 分批调用（或逐专家） |
| 对齐 | 未见显式对齐断言 [未核实] | `ace_dtype_align`：Q4_K/Q5_K/IQ4_XS → 16 B，Q6_K → 2 B；`ace_buffer_wrap` 不满足返 `INVALID` | 块起点由 GGUF 自然满足；包之前要按该 dtype 的 `align` 校验一次基址 |

### 2.2 激活（进入 gate/up 的 H）

| 项 | Strata | ace | 能否直接吃 |
|---|---|---|---|
| GPU 侧布局 | `const block_q8_1* x`（[i8_expert.cuh:1162](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L1162)）；行字节 = `max(H,I)/32×36`（[iq_kernels.cu:8478](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/iq_kernels.cu#L8478) 的 4 GiB 检查算式）[公式] | `ACE_ACT_FMT_INT8` = int8 + 每 32 个 K 值一个 float 缩放（[ace.h:293](file:///home/bing/agierCompute/include/ace.h#L293)、[ace.h:1356](file:///home/bing/agierCompute/include/ace.h#L1356)）；`ACE_DTYPE_Q8_PACKED` 的块正好是 36 B/32（[ace.h:317](file:///home/bing/agierCompute/include/ace.h#L317)） | **同一块布局** → 可零拷贝 reinterpret（在 Q8_PACKED 的 `afmt=INT8` 路径上） |
| CPU 原生路径 | 40 B / 32 值（`{float d; float s; int8 q[32]}`，[native_expert.cpp:17-31](file:///home/bing/Strata-gfx906/engine/src/hy4flash_gguf/cpu/native_expert.cpp#L17-L31)） | 36 B | **不能**直接喂；这条路径要转换 |
| 进了 K-quant 路径之后 | — | 只能吃 float 激活，核内自己量化 | Strata 已量化的 q8_1 **用不上**，要保留 float 激活（Strata 有 `mixed`，[prefill.cpp:7865](file:///home/bing/Strata-gfx906/engine/src/prefill/prefill.cpp#L7865)） |

> 集成第一件事：把两边的块大小做一次 `static_assert`/运行期核对（36 对 36、40 对 36 都要写清），
> 别靠"看起来一样"。

### 2.3 down 的输出与 combine

- Strata：down 用 `ent_dst` 写目标槽位，`out` 是 float（[i8_expert.cuh:1217-1230](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L1217-L1230)）[核实]；路由权重乘在哪一步 [未核实]。
- ace：`ace_llm_moe_down_kq` 第三条参数是 `wt`，**在核内做 combine**（[ace_llm.h:698-712](file:///home/bing/agierCompute/include/ace_llm.h#L698-L712)）。
- 含义：替换 down 之后，Strata 侧不能再自己 combine，否则重复加权；替换 gate/up 时则相反。

---

## 3. 接口缺口（只写缺什么能力，不写要加什么名字）

| # | 缺的能力 | 证据 | 影响 |
|---|---|---|---|
| 3.1 | **K-quant（含 IQ4_XS）权重的分组 GEMM，M>1、多专家** | `builtin_moe_gemm` 只接受 `Q8_PACKED`，其它 fmt 直接 `INVALID`（[hip_builtin_kernels.c:3282-3349](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3282-L3349)）；K-quant 只有 T=1 的三件套（[ace_llm.h:663-748](file:///home/bing/agierCompute/include/ace_llm.h#L663-L748)） | **prefill 无法替换**，除非先 repack 成 Q8_PACKED（一次复制，专家字节数 ×1.156/0.56 ≈ 2×） |
| 3.2 | **IQ4_XS 的 T=1 专家路径** | `ace_llm_is_kquant` 只认 Q4_K/Q5_K/Q6_K（[ace_llm.h:677-680](file:///home/bing/agierCompute/include/ace_llm.h#L677-L680)） | Strata 的 16 个 IQ4_XS 专家张量（[KERNEL_BENCH.md:952](file:///home/bing/agierCompute/docs/KERNEL_BENCH.md#L952)）只能留在 Strata 或先转格式 |
| 3.3 | **一次调用里混多种权重 fmt** | 签名里 `fmt` 是单个值（[ace_llm.h:682](file:///home/bing/agierCompute/include/ace_llm.h#L686)） | 同层混 fmt 时按 fmt 分批；层内是否均匀 [未核实] |
| 3.4 | **专家间步长 != I 行**（专家内 gate/up 交错） | ace 的专家步长是隐式的：`E` 维按 `I` 行 / `H` 行（[ace_llm.h:668-671](file:///home/bing/agierCompute/include/ace_llm.h#L668-L671)） | 交错布局只能 `E=1` 逐专家调用：8 专家 × 40 层 = 320 次发射/token |
| 3.5 | **吃已量化的 q8_1 激活的 K-quant GEMM** | K-quant 路径在核内量化（[ace_llm.h:663-671](file:///home/bing/agierCompute/include/ace_llm.h#L663-L671)） | Strata 的量化激活白做一次；同一行必须保留 float 版本 |
| 3.6 | **独立的 combine 入口（K-quant 侧）** | combine 融在 down 里（[ace_llm.h:709](file:///home/bing/agierCompute/include/ace_llm.h#L698)） | 想"只换 gate/up、保留 Strata 的 down+combine"时，ace 侧没有分开的形态 |
| 3.7 | **分组 GEMM 的容量/上限查询** | 容量只校验、不足返 `INVALID`（[engine_moe.c:104-125](file:///home/bing/agierCompute/src/core/engine_moe.c#L104-L125)） | 调用方无法在规划期问"这个 E/rows/TM 行不行"，只能试 |
| 3.8 | **权重 blob 的显式行/专家步长参数** | 步长由 dtype + `I`/`H` 推出 | 有 padding 的对齐友好布局无法表达（只能靠连续布局） |

**不提议**的东西（按要求）：不新增带具体 dtype 的内核名（`..._q4k` 之类），
不新增与 `ace_dtype_t` 并列的 pack 结构体，不新增访问类型枚举——3.1 要用
"同一入口 + 显式 stride/offset 参数"或 `ACE_DTYPE_*` 表达，3.5 要用既有
`ACE_ACT_FMT_INT8` 表达。

---

## 4. 最小集成路径：**能，但只能在 decode、逐专家**

### 4.1 可行的最小改动（只换 down，一个专家）

为什么这条能成立：

- ace 的 `ace_llm_moe_down_kq` 一次只做 `H` 行输出、`K_top` 个专家
  （[ace_llm.h:698-712](file:///home/bing/agierCompute/include/ace_llm.h#L698-L712)），
  形状门槛是 `H % 256 == 0 && I % 256 == 0`——Qwen4 是 2048 / 512，**过**。
- 它的权重布局就是"某专家 down 的 GGUF 原始块、行宽 `(I/256)×块字节`"，
  Strata 的 blob 里 down 段就是这份字节 → `ace_buffer_slice` +
  `ace_buffer_wrap(ACE_BUF_F_DEVICE | ACE_BUF_F_READONLY, dtype=ACE_DTYPE_Q5_K ...)`
  直接包，**零复制**。
- ace 侧不需要 Strata 的 `ent_dst / tile 表`：`K_top=1`、`idx={0}`、`wt={1.0}`
  时它退化成"单专家 GEMV + combine"，语义与 Strata 对一个专家的一次 down 相同。

步骤（可编译、可对拍，先只动 down）：

1. 在 Strata 里给 `native_expert_i8` 加一个旁路开关（`STRATA_ACE_DOWN=1`），
   只在 `L.n_embd % 256 == 0 && L.n_ff % 256 == 0` 且该层 `d_type ∈ {Q4_K,Q5_K,Q6_K}`
   时生效，否则原样走老路径。
2. 对每个 (token, expert) 调 `ace_llm_moe_down_kq(dev, ACE_DTYPE_FLOAT32, fmt,
   K_top=1, H=L.n_embd, I=L.n_ff, act, idx, wt, down_w, out)`：
   `act` 用 Strata 的 float SwiGLU 输出（不是 q8_1），`down_w` 是 down 段的 wrap 切片。
3. 用 `ace_buffer_wrap` 缓存这些切片（每层每专家一个句柄，进程期常驻；
   释放顺序按 `docs/API.md` 的"关停 → 先切片后根"）。
4. 关闭开关 = 原路径，保证默认路径字节不变。

对拍：

- **数值**：同一 batch 同一路由，跑 `STRATA_ACE_DOWN=0/1` 两次，逐 token 比
  `out` 向量：目标是**逐字节相同**（同一份权重字节、同一 `I` 长度、同一归约顺序）。
  若归约顺序不同（ace 用 wave 内不同分组），退到 `max|Δ| / max|x| ≤ 1e-5`
  并**在文档里写明退让原因**。
- **性能**：只比 MoE 段的 down 时间，不比整链（§5）。

### 4.2 只换 gate/up 的一半为什么不行

`ace_llm_moe_gu_kq` 一次算 gate+up 并**融合 SwiGLU**（[ace_llm.h:682-696](file:///home/bing/agierCompute/include/ace_llm.h#L682-L696)），
ace 没有"只算 gate"或"只算 up"的入口，也没有"两个 half 分开后自己拼"的形态。
要"半个"只能调用两次再自己减一半，反而更慢、且合并处的数值与 Strata 不一致。
**结论：gate/up 的最小单位是"一对"，不是"一半"。**

### 4.3 prefill 为什么必须整体换（或先 repack）

`ace_builtin_moe_gemm` 的权重只有 `Q8_PACKED`（§3.1）。Strata 的 prefill 专家段吃的是
原样 GGUF 块（`gu_type/d_type` 全 4-bit/5-bit/6-bit）。两条路：

- 先 repack 成 `Q8_PACKED`：一次性复制、字节数从 0.56~0.82 B/元素涨到 1.156 B/元素
  （专家段 20.149 GB → 约 29~41 GB 显存），**32 GB 卡装不下**（见 §6 的核算），不可行。
- 补"K-quant 分组 GEMM"能力（§3.1），或按 decode 那样逐专家调用——prefill 每层
  512 行 × 8 专家 = 4096 次 GEMV，发射开销会把收益吃光（数量级判断，未测）。

所以 prefill 的替换是**能力问题**，不是接线问题。

---

## 5. 度量口径：怎么判断"没有退化"

**先定基线（既有测量，别自己造）**：

- 段级：`docs/KERNEL_BENCH.md` 的 decode MoE 段（40 层）、prefill MoE 段、
  PLE 段 4 ms（0.5%）——同一次测量里的分段数字。
- 端到端：`docs/KERNEL_BENCH.md` 的 decode 表（web/code 各一组 tok/s）与
  `docs/QWEN4_ROOFLINE_2026-12.md` 的前向分解。

**硬规定**：

1. **同一天、同一构建、同一台机**跑对照（`STRATA_ACE_DOWN=0/1` 交替），
   每组 3 次取中位数；不同天的数不比（`AGENTS.md` 已经这么要求）。
2. **只看三项**：MoE 段 ms、单 token 端到端 ms、以及权重字节数（wrap 之后
   有没有多一份）。tok/s 只作展示，不作为判据。
3. **容差**：
   - 数值：逐字节相同是目标；做不到就 `max|Δ|/max|x| ≤ 1e-5`，并在报告里写明。
   - 性能：段级与端到端都允许 **±2%**（同机同日重复测量的噪声量级）；
     超过 2% 退化即判"有退化"，不例外；超过 10% 需要给出解释或撤回。
   - 显存：新的驻留量不得超过 `--vram-reserve-mib 512` 的余量，
     且不得让 `10240` 专家槽位下降到 `auto` 档以下（否则是"换了个模型跑"）。
4. **必须同时报"没测"的部分**：prefill、（如果只做了 §4.1）gate/up、
   以及任何没有在硬件上跑过的后端。

---

## 6. 落地顺序（给下一个做的人）

1. 先做 §4.1 的 down 旁路（decode，逐专家），拿到数值对拍与段级时间。
2. 再决定要不要补 §3.1 的 K-quant 分组能力——**这一步才决定 prefill 能不能换**。
3. 激活块布局的核对（§2.2）在第一步就要做，别到第二步才发现 36 对 40。
4. IQ4_XS 的 16 个张量（§3.2）单独列出来：要么留在 Strata，要么在
   "补能力"里一起解决。

## 7. 本文没查清的地方（照实记）

- Strata 侧的 combine 在哪一步乘路由权重：没有找到独立 combine，
  `I8Args` 里也没有权重数组 [未核实]。
- Strata 是否 decode 与 prefill 共用 `native_expert_i8`：全仓库只有一个调用点
  [prefill.cpp:8299](file:///home/bing/Strata-gfx906/engine/src/prefill/prefill.cpp#L8299)，
  但它用了 `i8_rows / i8_groups` 两个量，看起来两种行数都走这里 [未核实]。
- 专家权重 blob 的显式对齐断言：没找到 [未核实]；`I8Off` 只说明按格式算偏移。
- 同层内不同专家的 fmt 是否真的混（KERNEL_BENCH 的 120 个张量统计是整模型的）
  [未核实]。
