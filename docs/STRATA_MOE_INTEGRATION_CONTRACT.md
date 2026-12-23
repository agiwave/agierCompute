# Strata 的 MoE 专家段换成 ace：集成契约

只读分析（2026-12-24）。两个仓库都没改代码，没有申请显存。

回答一个问题：**要把 Strata 的 MoE 专家计算换成 ace 的，具体要动什么。**

所有结论带 `文件:行号`。分四类标注可信度：

- **[核实]** 读到了代码本体
- **[公式]** 从同一处的算式反推（不是显式常量）
- **[未核实]** 只找到一个调用点/没找到，写清"没有证据"，不猜
- **[没有对应物]** ace 侧确实没有这个能力

### 更正记录（第一版错了一处，直接决定结论）

第一版写"`ace_builtin_moe_gemm` 只吃 `Q8_PACKED`、K-quant 分组 GEMM 没有对应物"。**这是错的**：

- 该入口在**原始块分支**上接受 Q4_K/Q5_K/Q6_K/IQ4_XS + int8 激活
  （[hip_builtin_kernels.c:3319-3342](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3319-L3342)）；
  `fmt != Q8_PACKED → INVALID`（[同文件:3343](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3343)）
  只是**最后**那条兜底分支。
- `tests/bench_moe_gguf.c` 就是拿真实 GGUF 的 120 个专家张量（原样块）、M=1044 跑通的。
- 错因：只读了 `engine_moe.c` 的调用面和 `hip_builtin_kernels.c` 的兜底分支，
  没读它前面的原始块分支，也没读那个 bench 文件。

下面 §0 / §1.2 / §1.3 / §2.1 / §2.2 / §3 / §4.3 都已按事实改过。

---

## 0. 一句话结论

- **decode（T=1）能最小替换**：ace 有一条 K-quant 专家快路径，权重布局就是
  Strata 手里的 GGUF 原始块，`ace_buffer_wrap` 直接包，不用复制。见 §4。
- **prefill（M>1）是接线活**：`ace_builtin_moe_gemm` 接受原样 GGUF 块
  （Q4_K/Q5_K/Q6_K/IQ4_XS）+ int8 激活，`tests/bench_moe_gguf.c` 就是拿真实张量
  跑通的；缺的只是"融合形态"的公开入口。见开头的更正记录与 §3.0。
- **不能说"K-quant 分组 GEMM 没有对应物"** —— 这是本文第一版的错误，已更正，见开头的更正记录。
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
| 分组 GEMM（prefill 用，**公开**） | `ace_builtin_moe_gemm` [ace.h:1392-1413](file:///home/bing/agierCompute/include/ace.h#L1392-L1413)，内置名 `builtin_moe_gemm` | 参数 `E/N/K/TM/cap` + tile/route 元数据 + `sorted_x/sorted_xsc/w/sc/sorted_y`；**权重两种都收**：`Q8_PACKED`，或原始块（Q4_K/Q5_K/Q6_K/IQ4_XS，要求 `afmt=INT8`、`K%256==0`、`N%128==0`、`TM<=128`） |
| gu 融合段（**内部**） | `ace_moe_gu_stage` [engine_moe_internal.h:33](file:///home/bing/agierCompute/src/core/engine_moe_internal.h#L33)，调用见 [bench_moe_gguf.c:474](file:///home/bing/agierCompute/tests/bench_moe_gguf.c#L474) | 编排：先试 decode 快路径，再试融合内核 `builtin_moe_gu_sw`（[engine_moe.c:297](file:///home/bing/agierCompute/src/core/engine_moe.c#L297)），不成立就退回两次 `ace_builtin_moe_gemm`（[engine_moe.c:320-325](file:///home/bing/agierCompute/src/core/engine_moe.c#L320-L325)）。`src/` 下的头，**不在 `include/`** |
| down 融合段（**内部**） | `ace_moe_down_stage` [engine_moe_internal.h:48](file:///home/bing/agierCompute/src/core/engine_moe_internal.h#L48)，调用见 [bench_moe_gguf.c:480](file:///home/bing/agierCompute/tests/bench_moe_gguf.c#L480) | 只有 Q4_K 走它；其余格式 bench 直接用公开的 `ace_builtin_moe_gemm`（[bench_moe_gguf.c:483](file:///home/bing/agierCompute/tests/bench_moe_gguf.c#L483)），说明融合是可选的加速形态，不是唯一通路 |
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
   → **分组 GEMM 能吃** Strata 已量化的 36 B 块（`afmt=INT8`，§2.2）；只有 T=1 快路径
   不接收已量化的激活。不是缺口，是两条路的选择。
2. **combine**：Strata 侧找不到独立 combine（[未核实]）；ace 有 `ace_builtin_moe_combine`，
   K-quant 侧的 combine 融在 `ace_llm_moe_down_kq` 里（[ace_llm.h:698-712](file:///home/bing/agierCompute/include/ace_llm.h#L698-L712)）。
3. **SwiGLU**：两边都融合在 gate/up 里，语义一致（`silu(gate)·up`）。
4. **专家权重格式**：**不是缺口**——公开的分组 GEMM 直接接受原样 GGUF 块（§2.1、§3.0）。
   唯一的用法约束是一次调用一个 `fmt`，所以按 fmt 分批。

---

## 2. 缓冲与格式

### 2.1 专家权重（Strata → ace）

| 项 | Strata | ace | 能否直接吃 |
|---|---|---|---|
| 形态 | 每个专家一块连续 blob，块内是**原样 GGUF 量化块**；`gu_type / d_type` 是 GGUF 类型 id，没有单独缩放数组；每格式的偏移由 `I8Off{o8,o4,o1,oh,o0,o2}` 决定（[i8_expert.cuh:147](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L147)） | `ACE_DTYPE_Q4_K/Q5_K/Q6_K/IQ4_XS` 就是同一批块（[ace.h:280-286](file:///home/bing/agierCompute/include/ace.h#L280-L286)：144/176/210/136 B 每 256 元素） | **能**，`ace_buffer_wrap` 不校验 `size % 块字节`（设计稿 §1.5），raw blob 可以整块包 |
| 每专家排布 | 一个专家的 gate/up/down 在**同一块**里，按 `up_off / down_off / bytes` 算（CPU 对照实现 [native_expert.cpp:62-75](file:///home/bing/Strata-gfx906/engine/src/hy4flash_gguf/cpu/native_expert.cpp#L62-L75)） | `gate_w`、`up_w`、`down_w` 是**三个独立缓冲**，各自 `[E, I, (H/256)×块]` / `[E, H, (I/256)×块]`（[ace_llm.h:668-671](file:///home/bing/agierCompute/include/ace_llm.h#L668-L671)） | **要看交错方式**：块内若是 [gate I 行][up I 行][down H 行] 首尾相接，ace 的 `E` 步长（= I 行）对不上，只能**逐专家调用**（`E=1`）或用切片后自己拼；**不需要复制**，但发射次数 ×E |
| 格式混合 | 一层里 120 个张量实际是 Q4_K 48 / Q5_K 48 / Q6_K 8 / IQ4_XS 16（[KERNEL_BENCH.md:952](file:///home/bing/agierCompute/docs/KERNEL_BENCH.md#L952)） | 一次调用一个 `fmt`；分组 GEMM 覆盖 IQ4_XS（[hip_builtin_kernels.c:3278](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3278)），T=1 快路径不覆盖（[ace_llm.h:677-680](file:///home/bing/agierCompute/include/ace_llm.h#L677-L680)） | 分组 GEMM **能**，按 fmt 分批调用（一次一个 fmt 是硬约束）；T=1 快路径对 IQ4_XS **不能**，见 §3.2 |
| 对齐 | 未见显式对齐断言 [未核实] | `ace_dtype_align`：Q4_K/Q5_K/IQ4_XS → 16 B，Q6_K → 2 B；`ace_buffer_wrap` 不满足返 `INVALID` | 块起点由 GGUF 自然满足；包之前要按该 dtype 的 `align` 校验一次基址 |

### 2.2 激活（进入 gate/up 的 H）

| 项 | Strata | ace | 能否直接吃 |
|---|---|---|---|
| GPU 侧布局 | `const block_q8_1* x`（[i8_expert.cuh:1162](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L1162)）；行字节 = `max(H,I)/32×36`（[iq_kernels.cu:8478](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/iq_kernels.cu#L8478) 的 4 GiB 检查算式）[公式] | `ACE_ACT_FMT_INT8` = int8 + 每 32 个 K 值一个 float 缩放（[ace.h:293](file:///home/bing/agierCompute/include/ace.h#L293)、[ace.h:1356](file:///home/bing/agierCompute/include/ace.h#L1356)）；`ACE_DTYPE_Q8_PACKED` 的块正好是 36 B/32（[ace.h:317](file:///home/bing/agierCompute/include/ace.h#L317)） | **同一块布局** → 可零拷贝 reinterpret（在 Q8_PACKED 的 `afmt=INT8` 路径上） |
| CPU 原生路径 | 40 B / 32 值（`{float d; float s; int8 q[32]}`，[native_expert.cpp:17-31](file:///home/bing/Strata-gfx906/engine/src/hy4flash_gguf/cpu/native_expert.cpp#L17-L31)） | 36 B | **不能**直接喂；这条路径要转换 |
| 分组 GEMM 的 int8 激活 | 与上面同一种块 | `afmt=ACE_ACT_FMT_INT8` 时就是"int8 + 每 32 个 K 值一个 float 缩放"（[ace.h:1356](file:///home/bing/agierCompute/include/ace.h#L1356)），原始块分支要求 `afmt==INT8`（[hip_builtin_kernels.c:3320](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3320)） | **能**：Strata 已量化好的 36 B 块可以直接喂分组 GEMM，不用保留 float 版本（这一点第一版也写错了） |
| T=1 快路径的激活 | — | 只吃 float 激活，核内自己量化（[ace_llm.h:663-671](file:///home/bing/agierCompute/include/ace_llm.h#L663-L671)） | 只用快路径时 Strata 的 q8_1 用不上；走分组 GEMM（M=1 也能走）则用得上 |

> 集成第一件事：把两边的块大小做一次 `static_assert`/运行期核对（36 对 36、40 对 36 都要写清），
> 别靠"看起来一样"。

### 2.3 down 的输出与 combine

- Strata：down 用 `ent_dst` 写目标槽位，`out` 是 float（[i8_expert.cuh:1217-1230](file:///home/bing/Strata-gfx906/engine/src/kernels/cuda/i8_expert.cuh#L1217-L1230)）[核实]；路由权重乘在哪一步 [未核实]。
- ace：`ace_llm_moe_down_kq` 第三条参数是 `wt`，**在核内做 combine**（[ace_llm.h:698-712](file:///home/bing/agierCompute/include/ace_llm.h#L698-L712)）。
- 含义：替换 down 之后，Strata 侧不能再自己 combine，否则重复加权；替换 gate/up 时则相反。

---

## 3. 能力分类：**能力存在** vs **没有对外入口**（这一节是更正后的）

先把两件事分开，别混：

### 3.0 prefill 这条路：能力在库里，已经验证过

| 环节 | 公开 API 够不够 |
|---|---|
| 路由 / 分组 / tile 表 / combine | 够：`ace_builtin_moe_route` / `_tile_alloc` / `_gather` / `_combine`（[ace.h:1278-1345](file:///home/bing/agierCompute/include/ace.h#L1278-L1345)） |
| 激活量化 | 够：`ace_llm_quantize_q8`（[ace_llm.h:347-356](file:///home/bing/agierCompute/include/ace_llm.h#L347-L356)） |
| gate/up、down 的分组 GEMM（原样 GGUF 块、int8 激活、M>1、多专家） | 够：`ace_builtin_moe_gemm`（[ace.h:1392-1413](file:///home/bing/agierCompute/include/ace.h#L1392-L1413)）+ 原始块分支（[hip_builtin_kernels.c:3319-3342](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3319-L3342)） |
| 证据 | [bench_moe_gguf.c](file:///home/bing/agierCompute/tests/bench_moe_gguf.c) 用真实 GGUF 的 120 个专家张量（Q4_K/Q5_K/Q6_K/IQ4_XS 原样块）、M=1044 跑通；316.3 ms / 63.7 GB/s（[KERNEL_BENCH.md:1612](file:///home/bing/agierCompute/docs/KERNEL_BENCH.md#L1612)，MI50） |

**所以：接 Strata 的 prefill 是接线活，不是补内核活。** 只有下面 §3.2 那一条
"融合形态"要补一个公开入口，而它不影响正确性，只影响是否多一次 H 的往返。

### 3.1 真缺口（能力不存在，必须写内核或换算法）

| # | 缺的能力 | 证据 |
|---|---|---|
| 3.1.1 | **T=1 快路径上没有 IQ4_XS 内核** | HIP 只注册了 3 种：`kq_fmt[3] = {"q4k","q5k","q6k"}`（[hip_builtin_kernels.c:2549](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L2549)）；CPU/CUDA 侧未见 `moe_gu_kq` 内核注册 [未核实-未找到]；`test_llm_ops.c:1301` 也只测 3 种。所以谓词把 IQ4_XS 挡在外面是**如实反映**，不是漏（详见 §3.3） |
| 3.1.2 | **一次调用里混多种权重 fmt** | 签名里 `fmt` 是单值（[ace_llm.h:682](file:///home/bing/agierCompute/include/ace_llm.h#L682)、[ace.h:1392](file:///home/bing/agierCompute/include/ace.h#L1392)）；`hips` 侧按 fmt 分派不同内核（`hip_moe_aff_blk_bytes`，[hip_builtin_kernels.c:3274-3282](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3274-L3282)）。**这不是缺陷**，但调用方必须按 fmt 分批 |
| 3.1.3 | **独立的 combine（K-quant / 原始块侧）**：分组 GEMM 只算 GEMM，combine 要单独调 | 有公开的 `ace_builtin_moe_combine`（[ace.h:1331](file:///home/bing/agierCompute/include/ace.h#L1331)），**能力在**；但 T=1 的 `down_kq` 把 combine 融进去了（[ace_llm.h:698-712](file:///home/bing/agierCompute/include/ace_llm.h#L698-L712)），两者不能同时用，否则重复加权。这是**用法约束**，不是缺口 |
| 3.1.4 | **分组 GEMM 的容量/上限查询** | 容量只校验、不足返 `INVALID`（[engine_moe.c:104-125](file:///home/bing/agierCompute/src/core/engine_moe.c#L104-L125)）；原始块分支的 `TM<=128`、`K%256`、`N%128` 也是硬校验（[hip_builtin_kernels.c:3320-3321](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3321)）。规划期问不到"这个形状行不行" |

### 3.2 能力已在库里、只是没有对外入口（**接线就能用**）

| # | 能力 | 现在在哪 | 要补的是什么（按能力描述） |
|---|---|---|---|
| 3.2.1 | **原样 GGUF 块的分组 GEMM（M>1、多专家）** | **公开**：`ace_builtin_moe_gemm` | 什么都不用补。第一版把它当缺口是错的 |
| 3.2.2 | **已量化的 int8 激活直接进 GEMM** | **公开**：同一入口的 `afmt=INT8` | 什么都不用补 |
| 3.2.3 | **gate/up + SwiGLU + H 量化的融合段**（省一次 H 往返） | **内部**：`ace_moe_gu_stage`（[engine_moe_internal.h:33](file:///home/bing/agierCompute/src/core/engine_moe_internal.h#L33)），实现见 [engine_moe.c:231-330](file:///home/bing/agierCompute/src/core/engine_moe.c#L231-L330) | 要补的是"对外可调用"这件事本身：① 一份公开的**两阶段分组 GEMM 编排**契约（分组元数据 + 两个权重切片 + int8 激活 + 输出融合激活与其缩放，参数形状写进公开头）；② 一个**融合是否可用**的查询（融合是可选的加速形态，调用方要能在规划期决定走融合还是走两次 GEMM）；③ 切片/带步长权重的表达能力（现在靠调用方自己算偏移）；④ 失败码语义：形状不满足时**回退到两次 GEMM** 还是报错，要写死。**不需要**新内核、不需要新 dtype、不需要并列的 pack 结构体 |
| 3.2.4 | **down 的融合段** | **内部**：`ace_moe_down_stage`（[engine_moe_internal.h:48](file:///home/bing/agierCompute/src/core/engine_moe_internal.h#L48)） | 同 3.2.3；且注意 bench 只用它做 Q4_K，其余格式走公开的 `ace_builtin_moe_gemm`（[bench_moe_gguf.c:478-487](file:///home/bing/agierCompute/tests/bench_moe_gguf.c#L478-L487)）——说明融合不是必需 |

### 3.3 IQ4_XS 的核实（结论：**不改谓词**）

要求的做法是"先确认路径本身能不能用，能才改谓词"。核实结果：**路径不能用**，因此不改。

| 检查 | 结果 |
|---|---|
| 原始块分组 GEMM 覆盖 IQ4_XS？ | 覆盖，136 B（[hip_builtin_kernels.c:3278](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3278)）；`test_moe_ops.c:1317` 有 IQ4_XS 的用例 |
| T=1 快路径覆盖 IQ4_XS？ | **不覆盖**：HIP 只注册 q4k/q5k/q6k（[hip_builtin_kernels.c:2549](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L2549)）；内核按格式名分别注册 |
| 测试覆盖？ | `tests/test_llm_ops.c:1301` 只跑 Q4_K/Q5_K/Q6_K；IQ4_XS 未进这条路径 |
| 谓词改动的影响 | 若改成"也收 IQ4_XS"，HIP/CUDA 会走到不存在的内核名 → 运行时取内核失败（不是干净的 `NOT_SUPPORTED`）；且 `ace_llm_moe_gu_kq` 的错误码语义会被破坏 |

所以 §1.2 表里的"`ace_llm_is_kquant` 不含 IQ4_XS"保持原样；IQ4_XS 的 16 个张量
**走分组 GEMM 路径**（M=1 也能走，只是没有专用快路径），不需要新入口。

### 3.4 不提议（按要求）

不新增带具体 dtype 的内核名（`..._q4k` 之类）；不新增与 `ace_dtype_t` 并列的
pack 结构体；不新增访问类型枚举。3.2.3 的"公开化"用既有参数形态表达，
3.1.2 的"混 fmt"用多次调用来表达。

## 4. 最小集成路径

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

### 4.3 prefill：**接线活**（第一版说"必须整体替换"，错了）

公开 API 已经把 prefill 专家段需要的东西给全了（§3.0）：路由 → 分组 → 收集 →
量化 → 两次分组 GEMM → combine。Strata 侧要动的是"换调用"，不是"换内核"：

1. 权重：`ace_buffer_wrap(F_DEVICE|READONLY)` 包住真实 GGUF 块（Q4_K/Q5_K/Q6_K/IQ4_XS），
   按层按 fmt 分批（一次调用一个 fmt）。
2. 激活：Strata 已经量化好的 36 B q8_1 块**直接喂** `afmt=INT8`；不要先转 float。
3. 形状门槛要对齐：`K % 256 == 0`、`N % 128 == 0`、`TM <= 128`
   （[hip_builtin_kernels.c:3320-3321](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3321)）。
   Qwen4 的 gu：`K=H=2048`、`N=I=512` 过；down：`K=I=512`、`N=H=2048` 过。
4. 想省一次 H 往返就等 3.2.3 的公开入口；不等也能跑，只是多一次写读。
5. 对拍：同一个 prefill batch，与 `bench_moe_gguf.c` 的指纹法一致——
   先比 `out` 的 FNV-1a 指纹，不同再逐元素找第一处差异；数值目标见 §5。

> repack 成 `Q8_PACKED` 这条路**不需要**（第一版把它当成唯一出路，是错的）：
> 原样块已经被接受，字节数不会从 0.56~0.82 B/元素 涨到 1.156 B/元素。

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

1. **prefill 先接线**（§4.3）：公开 API 已经够用，改动量就是换调用 + wrap 权重 +
   对齐形状门槛。这是收益最大、风险最小的一步（能力已在 bench 里验证过）。
2. decode 的 down 旁路（§4.1）作为第二步，用来交叉验证 prefill 的接线对不对。
3. 激活块布局的核对（§2.2）在第一步就要做，别等对拍失败才发现 36 对 40。
4. IQ4_XS 的 16 个张量：走分组 GEMM（§3.3），不要等 T=1 快路径补内核。
5. 想要"省一次 H 往返"再去推 §3.2.3 的公开化，它不影响正确性。

## 7. 本文没查清的地方（照实记）

- Strata 侧的 combine 在哪一步乘路由权重：没有找到独立 combine，
  `I8Args` 里也没有权重数组 [未核实]。
- Strata 是否 decode 与 prefill 共用 `native_expert_i8`：全仓库只有一个调用点
  [prefill.cpp:8299](file:///home/bing/Strata-gfx906/engine/src/prefill/prefill.cpp#L8299)，
  但它用了 `i8_rows / i8_groups` 两个量，看起来两种行数都走这里 [未核实]。
- 专家权重 blob 的显式对齐断言：没找到 [未核实]；`I8Off` 只说明按格式算偏移。
- 同层内不同专家的 fmt 是否真的混（KERNEL_BENCH 的 120 个张量统计是整模型的）
  [未核实]。
- CPU/CUDA 后端的 T=1 K-quant 快路径是否注册了内核：只核实了 HIP 的注册表
  （3 种格式），CPU/CUDA 侧未找到可供核对的注册代码 [未核实]。
- `ace_builtin_moe_gemm` 原始块分支在 CUDA 后端是否等价可用（本文的 316.3 ms
  来自哪张卡、哪条后端，以 bench 自己的输出为准，本文未复跑）[未核实]。
