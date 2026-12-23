# MoE 专家段的两阶段公开契约（设计，未实现）

2026-12-24。只写设计：**不改代码，不碰 `include/ace.h` / `include/ace_llm.h`**。

上游事实见 [STRATA_MOE_INTEGRATION_CONTRACT.md](STRATA_MOE_INTEGRATION_CONTRACT.md)：
prefill 是接线活，能力已经在库里（`ace_builtin_moe_gemm` 的原始块分支 +
`builtin_moe_gu_sw` 融合内核），缺的只有"融合形态"没有对外入口。

---

## 0. 先把两个东西删掉：一个是陷阱，一个已经不必要

### 0.1 "融合是否可用"的查询：不能公开

它是**路径外溢**，有两次返工的记录：

- `docs/PROCESS_REVIEW_2026-12.md` §2：把"选路径 / 选 tile"的符号放进
  `include/ace.h`，再挪到 `include/ace_llm.h`，两次都被撤回。
- `docs/WEIGHT_LAYOUT_SPEC.md` §6："不允许：走哪条实现路径（融合 / 四段、A / B、
  v1 / v2）"。

所以本设计**不加** `caps & ACE_CAPF_MOE_GU_FUSED` 这种位，也不加"路径名"参数。

### 0.2 "临时缓冲需求"的查询：引擎自己拥有中间 H，不需要

一度打算用"需要多少临时字节"来替代路径查询（功能量而非路径）。查了实现之后
这一步也不需要了：中间 H 早已由引擎按设备缓存并复用——

- `moe_dec_h_get(dev, bytes)`：[engine_moe.c:121-133](file:///home/bing/agierCompute/src/core/engine_moe.c#L121-L133)，
  每设备一块、够用就复用、不够就换大的（`ACE_MOE_DEC_H_MAX_DEV = 8`，[:113](file:///home/bing/agierCompute/src/core/engine_moe.c#L113)）。
- GU 阶段就是用它在算 H：[engine_moe.c:154](file:///home/bing/agierCompute/src/core/engine_moe.c#L154)
  `moe_dec_h_get(dev, rows * N * es)`。

调用方**没有任何资源决策要做**：给权重、激活、输出，其余由引擎自备。于是公开面
只剩下面两个入口，一个查询都不需要。承诺语义改为一句可测的话：

> 同设备、同参数下，入口要么完整完成（`ACE_OK`），要么给可回退的
> `NOT_SUPPORTED`（能力/几何），要么给调用方的错（`INVALID` / `MEM`）；
> **不会要求调用方为内部实现准备任何缓冲，也不会因为内部选了哪条路而返回
> `NOT_SUPPORTED`。**

---

## 1. 调用方要表达什么

一层 MoE 的专家段（Qwen4：E=256、top-8、H=2048、I=512）分成四组参数：

| 组 | 参数 | 形状 / 单位 | 从哪来 |
|---|---|---|---|
| 分组元数据 | `E`、`n_ent`、`TM`、`cap`、`off`、`nt`、`te`、`tr` | `off[int32 E+1]` 每专家激活行段起点；`nt[int32 1]` tile 数；`te[int32 cap]` tile→entry 段首；`tr[int32 cap]` tile→专家；`TM` 每专家行数上限；`cap` tile 表容量 | `ace_builtin_moe_route` / `_tile_alloc` 的输出，原样传 |
| 维度 | `H`（K）、`I`（N）、`n_ent`（总 entry 行数，同一 token 的多个专家各占一行） | 元素个数 | 模型 |
| 已量化的激活 | `xq`（int8）、`xsc`（每 32 个 K 值一个 float） | `xq[n_ent×H]`、`xsc[n_ent×H/32]` | `ace_llm_quantize_q8` 的输出 |
| 两个权重切片 + 每专家步长 | `gate_w`、`up_w`（可选 `gate_sc`、`up_sc`）、`gate_w_stride`、`up_w_stride` | 基址是**第一个专家**那段；`*_stride` = 每专家跨过的**字节**数，`0` = 紧凑（即现在 `builtin_moe_gemm` 的隐式步长） | 加载器拼好的专家 blob，用 `ace_buffer_wrap` 包住 |
| 输出 | GU：`act_q`（int8）+ `act_sc`；DOWN：`wt` + `out` | `act_q[n_ent×I]`、`act_sc[n_ent×I/32]`；`out` 的大小由 `wt` 决定 | 调用方分配 |

**"不被迫知道融合是否可用、不被迫选择算法"** 由三件事保证：

1. 签名里没有任何选择器；内部走融合还是两段由引擎按设备+格式+形状决定。
2. 没有"临时缓冲"参数（§0.2），所以没有"要按哪条路分配"的问题。
3. 唯一的规划期信息是**错误码**，而 `NOT_SUPPORTED` 一律可回退（§4）。

---

## 2. 两个公开符号

单位与类型全部沿用既有：`ace_buffer_t`、`ace_dtype_t`、`int64_t`。没有新结构体、
没有新枚举、没有新注册名。

```c
/* gate/up + SwiGLU + 量化激活：
 *   act_q[s*I + r] = quant8( silu(gate 行(r, e=idx[s]) · xq[s])
 *                          * (up   行(r, e=idx[s]) · xq[s]) )
 * act_sc 每 32 个 I 值一个 float。idx 来自 off/te/tr 的分组元数据。 */
ace_error_t ace_llm_moe_gu_sw_i8(ace_device_t dev, ace_dtype_t dtype,
                                 ace_dtype_t fmt, int E, int n_ent,
                                 int H, int I, int TM, int cap,
                                 ace_buffer_t off, ace_buffer_t nt,
                                 ace_buffer_t te, ace_buffer_t tr,
                                 ace_buffer_t xq, ace_buffer_t xsc,
                                 ace_buffer_t gate_w, ace_buffer_t gate_sc,
                                 int64_t gate_w_stride,
                                 ace_buffer_t up_w, ace_buffer_t up_sc,
                                 int64_t up_w_stride,
                                 ace_buffer_t act_q, ace_buffer_t act_sc);

/* down + combine：
 *   out[h] = sum_s wt[s] * dot( down 行(e=idx[s], h) , act_q[s] ) */
ace_error_t ace_llm_moe_down_i8(ace_device_t dev, ace_dtype_t dtype,
                                ace_dtype_t fmt, int E, int n_ent,
                                int H, int I, int TM, int cap,
                                ace_buffer_t off, ace_buffer_t nt,
                                ace_buffer_t te, ace_buffer_t tr,
                                ace_buffer_t act_q, ace_buffer_t act_sc,
                                ace_buffer_t wt, ace_buffer_t out,
                                ace_buffer_t down_w, ace_buffer_t down_sc,
                                int64_t down_w_stride);
```

**语义等价物**（实现必须与它们一致）：

- GU = 两次 `ace_builtin_moe_gemm`（`fmt` 原样、`afmt=ACE_ACT_FMT_INT8`）
  → SwiGLU → `ace_llm_quantize_q8`。
- DOWN = 一次 `ace_builtin_moe_gemm` → `ace_builtin_moe_combine`。

**数值承诺要分 dtype 说清**（这也是实现时必须钉住的一张表）：

| `dtype` | 融合路径 vs 两段路径 | 理由 |
|---|---|---|
| 16 位（F16/BF16） | **逐字节相同** | 融合内核内部的 H 就是 16 位，两段路径按同一 dtype 落 H，归约顺序一致 |
| F32 | 只承诺 `max|Δ|/max|x| ≤ 1e-5` | 两段路径的 H 精度更高，融合路径没有 32 位 H |

对拍方法与容差沿用 [STRATA_MOE_INTEGRATION_CONTRACT.md](STRATA_MOE_INTEGRATION_CONTRACT.md) §5。

---

## 3. 切片与步长：只用一个标量，不做新结构

- **按专家切片**：`gate_w` / `up_w` / `down_w` 的基址是"第一个专家那段"的起点，
  跨到下一个专家用 `*_stride` 个**字节**。`0` 表示紧凑（专家间无空隙，等于现在
  `builtin_moe_gemm` 的隐式 `I×行宽` / `H×行宽`）。这一个标量就表达了
  "Strata 的 blob 里 gate/up/down 三段首尾相接"，**不需要偏移表、不需要 repack**。
- **按行带步长**：不需要新参数。行宽由 `ace_dtype_pack_info(fmt)` 决定
  （`ceil(K/elems)×bytes`），这是 `ace_dtype_t` 的既有承诺；`ace_buffer_wrap`
  不检查 `size % 块字节`，整块 blob 能包住。
- **只看一层**：用既有 `ace_buffer_slice`，切片自动继承 `ACE_BUF_F_READONLY`；
  释放顺序按 `docs/API.md`（先切片后根，或 wrap 的反序）。
- **不做**：不传"专家偏移数组"（会逼调用方学我们的寻址）、不传"行步长"
  （dtype 已经决定）、不新增 `*_layout` / `*_desc` 结构体。

---

## 4. 错误码（按 `CAPABILITY_OWNERSHIP_DESIGN.md` §2.3.1）

| 情形 | 返回码 | 判据来源 |
|---|---|---|
| 必需参数为 NULL / `E、n_ent、H、I、TM、cap ≤ 0` / 缓冲区越界 | `INVALID` | §2.3.1 参数行 |
| 权重基址不满足 `ace_dtype_align(fmt)` | `INVALID` | 参数行（与既有实现一致：[hip_builtin_kernels.c:3326-3327](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3326-L3327)） |
| tile 容量不足（`cap < E + ceil(n_ent/TM)` 且读了 `nt[0]` 确认超出） | `INVALID` | 容量行（[engine_moe.c:219-232](file:///home/bing/agierCompute/src/core/engine_moe.c#L219-L232)、调用点 `:244`） |
| 引擎自备的中间 H 分配失败 | `ACE_ERROR_MEM` | 资源（调用方无法补救，但不是它的参数错；与 `ace_buffer_wrap` 的句柄分配失败同码） |
| 格式的"形状类"认出来（每 256 值一块），但本后端没实现 | `NOT_SUPPORTED` | 能力行 |
| 数据面不满足：原始块只做 int8 激活、`K%256≠0`、`N%128≠0`、`TM>128` | `NOT_SUPPORTED` | 几何行（[hip_builtin_kernels.c:3322-3323](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3322-L3323)） |

**两处口径要评审确认**：

1. 你写的是"参数/容量/形状 → INVALID"，而 §2.3.1 把"几何不支持"归到
   `NOT_SUPPORTED`（可回退）。本文按 §2.3.1：形状不合时调用方可以换 tile 或换
   算法，属于可回退；只有"调用方写错"才 `INVALID`。若要一律 `INVALID`，改的是
   三处判定位置，签名不变。
2. `ACE_ERROR_MEM` 出现在阶段入口里是新情况（既有阶段入口没有自备缓冲）。
   备选是"saturating 到 `NOT_SUPPORTED`"——不推荐，那会让"显存不够"看起来像
   "能力缺失"，调用方会白白回退一次。

---

## 5. 快照影响与变更说明

声明放 `include/ace_llm.h`（与 `ace_llm_moe_ffn_i8` 同族），**不进** `include/ace.h`。

| 快照段 | 变化 | 项数变化 |
|---|---|---|
| `header ace_llm.h` | SHA 变（2 个声明 + 注释） | 0（仍是一行） |
| `header ace.h` | 不变 | 0 |
| `enum ACE_DTYPE_* = n` | 不变 | 0 |
| `pack ACE_DTYPE_* = {bytes, elems}` | 不变 | 0 |
| `registry <后端> <名字>` | **不变**（复用 `builtin_moe_gu_sw` / `builtin_moe_gemm`） | 0 |
| 总项数 | 150 → 150 | 0 |

变更分类：**新增符号（向后兼容）**。按《变更流程》（`WEIGHT_LAYOUT_SPEC.md` §8）
在提交说明写清：

1. 新增 2 个函数声明；无删除、无改名、`registry` 与格式表零变化；
2. 为什么这不是路径选择：公开面只有"功能 + 数据 + 形状"，没有选择器（§0）；
3. `--update` 之后应**只有** `header ace_llm.h` 一行变；多于一行就是外溢，停下查；
4. 新增任何 `registry` 项都按 `BACKEND_CONTRACT.md` §4 的 ②③④ 直接判不过。

---

## 6. 命名评审四条（逐个符号）

四条来自 `docs/BACKEND_CONTRACT.md` §4：①算法/形状 vs 数据、②加格式族是否被迫
加名、③是否漏到对外、④同一逻辑是否多份。

| 符号 | ① | ② | ③ | ④ | 结论 |
|---|---|---|---|---|---|
| `ace_llm_moe_gu_sw_i8` | ⚠️ `_i8` 是数据词，但指的是**激活元素类型**，不是权重格式 | 否（`fmt` 是参数） | 公开函数，语义是"算 gate/up + SwiGLU + 量化输出"，无选择器 | 否（复用融合内核 + 分组 GEMM，不新写计算体） | **有条件通过**：与本族 `ace_llm_moe_ffn_i8` / `ace_llm_moe_decode_i8` 同口径。若要零数据词，备选 `ace_llm_moe_gu_sw_act`（更糊，不推荐） |
| `ace_llm_moe_down_i8` | 同上 | 否 | 同上 | 否 | 同上 |
| 复用 `builtin_moe_gu_sw`（不新增） | 形状 + 策略 | 否 | 已半公开，不动 | 否 | 通过 |
| 复用 `builtin_moe_gemm`（不新增） | 形状 | 否 | 已半公开，不动 | 否 | 通过 |
| `ACE_CAPF_MOE_*`（**否决**） | — | — | — | — | 违 `WEIGHT_LAYOUT_SPEC.md` §6，见 §0.1 |
| `ace_llm_moe_stage_scratch`（**否决**） | 功能量 | 否 | 不泄漏路径 | 否 | 技术上能过，但**不必要**（§0.2），删掉少一个对外符号 |

`_i8` 与已被否决的 `ace_llm_moe_gu_kq` 的差别要写进判定记录：`kq` 是**权重格式族**
（加一种格式就得加一个名字，②必挂）；`i8` 是**激活元素类型**（格式仍是参数，②不挂）。

---

## 7. 将被改动的文件与行级范围（实现时）

| 文件 | 范围 | 内容 |
|---|---|---|
| `include/ace_llm.h` | `ace_llm_moe_ffn_kq` 之后、文件末 `#endif` 之前（当前 :748 附近），+~65 行 | 2 个声明 + 契约注释（形状表、错误码表、数值承诺表） |
| `src/core/engine_moe_internal.h` | :33、:48 两处内部声明，+6 行 | 内部 stage 加 `int64_t w_stride`（GU 两个、DOWN 一个）；注释写明"公开面是这里的子集" |
| `src/core/engine_moe.c` | 文件末 +~70 行 | 2 个函数体：参数校验 → 调 `ace_moe_gu_stage` / `ace_moe_down_stage` → 错误码归一；容量判定复用 :219-232 |
| `src/core/engine_moe.c`（内部） | :121-133 | `moe_dec_h_get` 的可见性/命名按需调整（现已是静态、按设备缓存；prefill 尺寸只需保证"不够就换大的"这条路径可用） |
| `src/hip/hip_builtin_moe.cpp`、`src/cuda/`、`src/cpu/` | 各 +~10 行 | 把"该 fmt 有没有融合内核"收成**内部**判定，供 stage 决定走融合还是两段（不改计算体） |
| `tests/check_api_snapshot.py --update` | 1 行 | 只允许 `header ace_llm.h` 变 |
| `tests/test_llm_ops.c` | +~110 行 | 正例（融合 vs 两段对拍，见 §2 的表）+ 三条失败路径（几何 `NOT_SUPPORTED`、容量 `INVALID`、对齐 `INVALID`） |
| `docs/API.md`、`docs/LLM_GUIDE.md`、`docs/BACKEND_CONTRACT.md` §4、`docs/WEIGHT_LAYOUT_SPEC.md` §8 | 各 +3~15 行 | 用法、命名判定记录、变更记录 |

**不动**：任何内核的计算体、`registry` 白名单、`ace_dtype_t`、格式表、后端 GEMM 内核。

---

## 8. 如果现在实现，最小改动是什么

不需要新内核、不需要新格式、不需要 `registry` 变化。

1. **两个声明**：`include/ace_llm.h`（§7 第一行）。
2. **一个内部参数**：stage 内部签名加 `int64_t w_stride` —— 这是唯一"新能力"，
   它让 Strata 的专家 blob（gate/up/down 三段首尾相接）不用 repack。
3. **两个薄封装**：校验 → 调内部 → 归一错误码；融合与否由内部既有判定决定
   （[engine_moe.c:231-330](file:///home/bing/agierCompute/src/core/engine_moe.c#L231-L330)）。
4. **一个用例**：取真实块权重，同一 `xq/xsc`，分别走"两次 `builtin_moe_gemm` +
   自写 SwiGLU + `ace_llm_quantize_q8`"与 `ace_llm_moe_gu_sw_i8`，对 `act_q` /
   `act_sc` 逐字节比较（`dtype` 取 16 位）；DOWN 同法对 `out` 比较。不同即失败，
   打印第一处差异。
5. **一行快照**：`--update` 后确认只有 `header ace_llm.h`。

规模：约 150 行代码 + 1 行快照 + 1 个用例。没有内核工作，没有新硬件需求。

---

## 9. 待评审点头

1. **不给**"融合可用"这个查询（§0.1）：它是路径外溢，`PROCESS_REVIEW` 已因同类
   事情返工两次。若不同意，请说明如何不违 `WEIGHT_LAYOUT_SPEC.md` §6。
2. **不给**"临时字节数"查询（§0.2）：中间 H 已由引擎按设备缓存，调用方没有资源
   决策要做；少一个对外符号。
3. §4 的口径：几何不满足归 `NOT_SUPPORTED`（按 §2.3.1），不是 `INVALID`；
   引擎自备缓冲失败用 `ACE_ERROR_MEM`。
4. §6 的 `_i8`：有条件通过，理由是与本族既有两个 `_i8` 一致；要零数据词则用备选名。
