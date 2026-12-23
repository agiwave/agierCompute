# MoE 专家段的两阶段公开契约（设计 v2，未实现）

2026-12-24。只写设计：**不改代码，不碰 `include/ace.h` / `include/ace_llm.h`**。

上游事实见 [STRATA_MOE_INTEGRATION_CONTRACT.md](STRATA_MOE_INTEGRATION_CONTRACT.md)：
prefill 是接线活，能力已经在库里（`ace_builtin_moe_gemm` 的原始块分支 +
`builtin_moe_gu_sw` 融合内核），缺的只有"融合形态"没有对外入口。

v2 相对 v1 改了三处（按评审）：

1. **签名里删掉 `off/nt/te/tr/TM/cap`**：`TM` 是内部 tile 高度、`cap` 是内部容量，
   `te/tr` 是 tile 表——这些是内部分块方式，进公开面等于强迫调用方先选算法。
   对外只收**语义层路由结果**（每 token 每 slot 的专家 id 与权重），分组、tile
   分配、容量规划全部由库内部做（§2.3）。
2. **F32 的容差删掉**：查实 F32 **有**融合变体，且融合路径的 H 是 int8 + float
   缩放（不是 16 位）。结论与依据见 §2.4。
3. `_i8` 保留，但"它指激活元素类型、不是权重格式"与"新增一种权重格式永远不新增
   名字"这两条**写进契约正文**（§2.5），不只在评审表里。

v3（按评审）再改一处：**中间激活缓冲可省**。`act_q`/`act_sc` 传 `NULL` 时用库自己
按设备缓存的 H（按需扩容，失败 `MEM`），传非 `NULL` 时用调用方的；两种情形数值
逐字节相同（§2.6）。

---

## 0. 三处减法（都请评审确认）

### 0.1 "融合是否可用"的查询：不能公开

它是**路径外溢**，有两次返工的记录：

- `docs/PROCESS_REVIEW_2026-12.md` §2：把"选路径 / 选 tile"的符号放进
  `include/ace.h`，再挪到 `include/ace_llm.h`，两次都被撤回。
- `docs/WEIGHT_LAYOUT_SPEC.md` §6："不允许：走哪条实现路径（融合 / 四段、A / B、
  v1 / v2）"。

所以不加 `caps & ACE_CAPF_MOE_GU_FUSED` 这种位，也不加"路径名"参数。

### 0.2 "临时缓冲需求"的查询：引擎自己拥有中间缓冲，不需要

中间 H 早已由引擎按设备缓存并复用：

- `moe_dec_h_get(dev, bytes)`：[engine_moe.c:121-133](file:///home/bing/agierCompute/src/core/engine_moe.c#L121-L133)，
  每设备一块、够用就复用、不够就换大的（`ACE_MOE_DEC_H_MAX_DEV = 8`，[:113](file:///home/bing/agierCompute/src/core/engine_moe.c#L113)）。
- GU 阶段就是用它在算 H：[engine_moe.c:154](file:///home/bing/agierCompute/src/core/engine_moe.c#L154)。

调用方没有任何资源决策要做，少一个对外符号。

### 0.3 `TM` / `cap` / tile 表：不进公开面

这是 v2 的主要改动。公开面里只出现"这次算什么"，不出现"怎么分块"：

- `TM`（每专家行数上限）是内核的 tile 高度，属于 `WEIGHT_LAYOUT_SPEC.md` §6 明令
  不许外溢的那一类（"tile 行数、tile 面积、stage 切分、LDS 预算"）。
- `cap`（tile 表容量）与 `te/tr/nt`（tile 表本身）是同一个东西的容量与内容。
  ace 自己分配这张表（复用 §0.2 的按设备缓存），分配不到给 `ACE_ERROR_MEM`。
- 如果内部这一步慢（每 token 重排一次 tile 表），**去优化内部**（缓存 tile 表、
  按 E 与 rows 的分布预先算上界），不要把代价写成调用方的契约。

承诺语义也一并简化成一句可测的话：

> 同设备、同参数下，入口要么完整完成（`ACE_OK`），要么给可回退的
> `NOT_SUPPORTED`（能力/几何），要么给调用方的错（`INVALID`）或资源不足
> （`MEM`）；**不会要求调用方为内部分块或内部实现准备任何东西，也不会因为内部
> 选了哪条路而返回 `NOT_SUPPORTED`。**

---

## 1. 调用方要表达什么

一层 MoE 的专家段（Qwen4：E=256、top-8、H=2048、I=512）只剩四组参数：

| 组 | 参数 | 形状 / 单位 | 从哪来 |
|---|---|---|---|
| 语义层路由 | `T`（token 数）、`K_top`、`E`、`idx`、`wt` | `idx[int32 T×K_top]` 每 token 每 slot 的专家 id（token 主序：`idx[t*K_top+s]`）；`wt[float T×K_top]` 路由权重 | 调用方自己的路由输出，原样摊平 |
| 维度 | `H`（K）、`I`（N） | 元素个数 | 模型 |
| 权重 | `gate_w`、`up_w`、`down_w`（+ 可选 `*_sc`）、三个 `*_stride` | 基址 = 第一个专家那段；`*_stride` = 每专家跨过的**字节**数，`0` = 紧凑 | 加载器拼好的专家 blob，用 `ace_buffer_wrap` 包住 |
| 数据 | GU：`x`（`dtype`，`[T×H]`，行步长 = H）；DOWN：`act_q/act_sc`、`out`（`dtype`，`[T×H]`） | GU 输出 `act_q[int8 T×K_top×I]`、`act_sc[float T×K_top×I/32]` | **可传 NULL**：由库按设备缓存的 H 顶上（§2.6）；非 NULL 时用调用方的。`act_q/act_sc` 由 GU 产出、只能整体交给 DOWN |

**被内部吸收的东西**（调用方不表达、也不知道）：专家分组、tile 分配与容量、
gather（按专家重排）、激活的 int8 量化、`act_q` 的行顺序，以及**中间 H 的内存**
（`act_q/act_sc` 可以传 NULL）。

三条保证"不被迫选择算法"：

1. 签名里没有任何选择器；融合还是两段由引擎按设备 + 格式 + 形状决定。
2. 没有临时缓冲、没有 tile 容量、没有 tile 高度——调用方无从选起。
3. 唯一需要处理的规划结果是错误码，而 `NOT_SUPPORTED` 一律可回退（§4）。

---

## 2. 两个公开符号

类型全部沿用既有（`ace_buffer_t`、`ace_dtype_t`、`int64_t`）。没有新结构体、没有
新枚举、没有新注册名、没有 tile 参数。

### 2.1 签名

```c
/* gate/up + SwiGLU + 量化激活（H 落 int8 + 每 32 个 I 值一个 float 缩放）：
 *   内部：分组 → gather(T×H → T*K_top×H) → int8 量化 → 两次分组 GEMM
 *         → SwiGLU → H 量化；融合可用时这段在一条内核里完成，输出与两段法一致。
 *   x[t*H + k] 是第 t 个 token 的第 k 个输入特征；act_q 的行顺序由库内部决定，
 *   调用方不得解释，只能整体传给 ace_llm_moe_down_i8。
 *   act_q / act_sc 可同时传 NULL：库用自己按设备缓存的 H（§2.6）。 */
ace_error_t ace_llm_moe_gu_sw_i8(ace_device_t dev, ace_dtype_t dtype,
                                 ace_dtype_t fmt, int E, int T, int K_top,
                                 int H, int I,
                                 ace_buffer_t idx,
                                 ace_buffer_t x,
                                 ace_buffer_t gate_w, ace_buffer_t gate_sc,
                                 int64_t gate_w_stride,
                                 ace_buffer_t up_w, ace_buffer_t up_sc,
                                 int64_t up_w_stride,
                                 ace_buffer_t act_q, ace_buffer_t act_sc);

/* down + combine：
 *   out[t*H + h] = sum_s wt[t*K_top+s] * dot(down 行(e=idx[t*K_top+s], h), act 行)
 *   act_q / act_sc 传 NULL 时读库内部缓存（即紧接的 GU(NULL) 的结果，§2.6）。 */
ace_error_t ace_llm_moe_down_i8(ace_device_t dev, ace_dtype_t dtype,
                                ace_dtype_t fmt, int E, int T, int K_top,
                                int H, int I,
                                ace_buffer_t idx, ace_buffer_t wt,
                                ace_buffer_t act_q, ace_buffer_t act_sc,
                                ace_buffer_t down_w, ace_buffer_t down_sc,
                                int64_t down_w_stride,
                                ace_buffer_t out);
```

### 2.2 与既有实现的语义等价物

- GU = `ace_builtin_moe_route`/`_tile_alloc`（内部）→ `ace_builtin_moe_gather`
  → `ace_llm_quantize_q8` → 两次 `ace_builtin_moe_gemm`（`fmt` 原样、
  `afmt=ACE_ACT_FMT_INT8`）→ SwiGLU → `ace_llm_quantize_q8`。
- DOWN = 一次 `ace_builtin_moe_gemm` → `ace_builtin_moe_combine`。
- 这两条正是 `ace_llm_moe_ffn_i8`（[ace_llm.h:419-500](file:///home/bing/agierCompute/include/ace_llm.h#L419-L500)）
  已经做过的事；新的只是"权重换成 `fmt` 原样块"与"分组在内部"。

### 2.3 为什么输入是 float 激活、而不是调用方量化好的 int8

一度想让调用方直接把 q8_1 传进来（省一次量化）。查实现后否掉：**gather 只做
`dtype` 类型**（内核 [hip_builtin_moe.cpp:62](file:///home/bing/agierCompute/src/hip/hip_builtin_moe.cpp#L62)、
实例只有 f32/f16/bf16 三个 [同文件:111-113](file:///home/bing/agierCompute/src/hip/hip_builtin_moe.cpp#L111-L113)），
没有 int8 的 gather；要支持就得新增一个元素宽 1 的 gather 内核，`registry` 就会
多一项，而 `BACKEND_CONTRACT.md` §4 的 ①③④ 都会挂。因此：

- **输入是 float 激活**（`dtype`），量化在 gather 之后、由库内部做。
- 这不是"多干一次活"：调用方现在的量化也是在自己的 gather 之后做的，两者等量。
- 顺带的好处：调用方不用再关心 q8_1 的 36 B 块布局（契约文档 §2.2 里那处核对
  从接线工作里消失了）。

### 2.4 数值承诺：F32 有融合变体，H 不是 16 位

评审要求把这条钉死。查实的事实：

- F32 **有**融合变体：`builtin_moe_gu_sw_f32`([hip_builtin_kernels.c:2521](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L2521))，
  f16/bf16 各一（:2522-2523）。
- 融合 GUI 的输出本来就是**量化后的 H**：内核签名末尾是
  `signed char* hq, float* hsc`（[hip_builtin_moe.cpp:232-239](file:///home/bing/agierCompute/src/hip/hip_builtin_moe.cpp#L232-L239)），
  不是浮点 H。所以"融合的 H 是 16 位"这个前提不成立——16 位只出现在"两段路径把
  H 按 `dtype` 落盘"的时候。

于是承诺表：

| `dtype` | 融合变体 | 融合 vs 两段 |
|---|---|---|
| F32 | 有 | **逐字节相同**（两条路的 H 都是 float32 值再走同一个 int8 量化；融合只是不落盘） |
| F16 / BF16 | 有 | 逐字节相同（两段路径的 H 按该 16 位格式落盘，融合在同一累加精度上量化） |
| 后端无 `gu_sw`（如 Vulkan/OpenCL/CPU 的某些形态） | 无 | 逐字节相同（自己和自己） |

**不再有"F32 用 1e-5"这条**。如果实测发现某档不一致，那是实现缺陷（两段路径的 H
累加精度与融合不一致），要修实现，不是在契约里留一条容差。测试按 §8 的逐字节
比较，失败时打印第一处差异。

### 2.5 `_i8` 的含义，以及"格式不加名"这条写进契约

- `_i8` 指的是**激活/H 的元素类型**（int8 + 每 32 值一个 float 缩放），
  **不是权重格式**。权重格式永远是 `fmt` 参数（`ace_dtype_t`）。
- **契约正文**（不只是评审表）：**新增一种权重格式永远不新增公开符号、也不新增
  注册名**；它只让 `ace_dtype_t` 多一个值、格式表多一行，两条入口的签名与行为不变。
  这与 `WEIGHT_LAYOUT_SPEC.md` §2/§7 的"格式是参数、解码在内核里"一致。
- 已注册的 `kq` 系列（`ace_llm_moe_gu_kq`/`_down_kq`）是历史遗留的单列项，
  本设计不新增同类，也不在此改名（改名是另一个提交）。

### 2.6 中间激活缓冲：可以不给

v2 把 `act_q/act_sc` 写成必填，等于又把"准备多大中间缓冲"推回调用方——而这件事
库内部本来就有（§0.2 的按设备 H 缓存，`moe_dec_h_get`，[engine_moe.c:121-133](file:///home/bing/agierCompute/src/core/engine_moe.c#L121-L133)）。
v3 改成**可省**：

| 情形 | 行为 |
|---|---|
| `act_q`、`act_sc` 都非 NULL | 用调用方的缓冲；库不分配，**不会**因为缓冲返回 `MEM` |
| `act_q`、`act_sc` 都 NULL | 库用自己按设备缓存的 H；不够就扩容；扩容失败返回 `ACE_ERROR_MEM` |
| 一个 NULL 一个非 NULL | `INVALID`（不成对，无法确定用哪一份） |

语义三条，缺一不可：

1. **数值完全相同**：NULL 与非 NULL 两条路的输出**逐字节相同**。中间缓冲只决定
   数据放在哪，不参与任何算术或精度选择（H 都是 int8 + 每 32 值一个 float 缩放）。
2. **NULL 链是"紧接"的**：`DOWN(NULL)` 读的是该设备上**紧接的前一次** `GU(NULL)`
   的结果。中间若插入了同设备上的另一次 stage 调用，那份缓存内容即失效（单槽、
   按设备、按需扩容）。这不是隐藏状态泄漏——调用方本来就拿不到这个缓冲，也就
   不应该在两次调用之间依赖它。
3. **`MEM` 的处理方式是缩小请求或自己给缓冲**：减小 `T`，或改用非 NULL 的
   `act_q/act_sc`，或先释放自己的其它缓冲。这是资源问题，不是能力问题，所以不用
   `NOT_SUPPORTED`（那会让调用方白回退一次）。

为什么不做成"返回一个句柄"：那会把中间缓冲变成对外生命周期对象（谁释放、跨线程
谁拥有），正好是 `PROCESS_REVIEW_2026-12` §2 两次返工要避免的那类外溢。单槽缓存 +
"紧接"规则是零新增对象的最小解。

---

## 3. 切片与步长：只用一个标量

- **按专家切片**：三个权重缓冲的基址 = 第一个专家那段的起点，跨到下一个专家用
  `*_stride` 个**字节**。`0` = 紧凑（等于现在 `builtin_moe_gemm` 的隐式
  `I×行宽` / `H×行宽`）。这一个标量表达了 Strata 的"gate/up/down 三段首尾相接"，
  **不需要偏移表、不需要 repack**。
- **按行带步长**：不需要新参数。行宽由 `ace_dtype_pack_info(fmt)` 决定
  （`ceil(K/elems)×bytes`），`ace_dtype_t` 的既有承诺；`ace_buffer_wrap` 不检查
  `size % 块字节`，整块 blob 能包住。
- **只看一层**：既有 `ace_buffer_slice`，自动继承 `ACE_BUF_F_READONLY`；释放顺序
  见 `docs/API.md`。
- **不做**：不传专家偏移数组、不传行步长、不新增 `*_layout` / `*_desc`。

---

## 4. 错误码（按 `CAPABILITY_OWNERSHIP_DESIGN.md` §2.3.1）

| 情形 | 返回码 |
|---|---|
| 必需参数为 NULL、`E/T/K_top/H/I ≤ 0`、`K_top > E`、缓冲区越界、`x` 行步长不是 H（非连续） | `INVALID` |
| `act_q` 与 `act_sc` 一个 NULL 一个非 NULL（§2.6） | `INVALID` |
| 权重基址不满足 `ace_dtype_align(fmt)`（既有实现同判：[hip_builtin_kernels.c:3326-3327](file:///home/bing/agierCompute/src/hip/hip_builtin_kernels.c#L3326-L3327)） | `INVALID` |
| 内部缓冲（gather 缓冲、tile 表、H 缓冲）分配失败；只在调用方把 `act_q/act_sc` 传 NULL 时可能发生 | `ACE_ERROR_MEM` |
| 格式的"形状类"认出来（每 256 值一块）但本后端没实现 | `NOT_SUPPORTED` |
| 数据面不满足：原始块只做 int8 激活、`K%256≠0`、`N%128≠0` | `NOT_SUPPORTED` |

**tile 容量这一行消失了**：`cap` 不再是对外参数，容量规划在内部（§0.3），
不足就是 `MEM`。这正是把"内部分块代价"从调用方契约里拿掉的直接结果。

`TM>128` 也不再是调用方的错：内部早就这么做了——融合 GU 段把调用方的 TM 只当
容量提示，"不够时在这里按 128 行重建 tile 列表"，tile 表自己分配、自己重建
（[engine_moe.c:270-292](file:///home/bing/agierCompute/src/core/engine_moe.c#L270-L292)）。
这也说明 §0.3 的删除与现有实现一致，不是新增负担。

---

## 5. 快照影响与变更说明

声明放 `include/ace_llm.h`（与 `ace_llm_moe_ffn_i8` 同族），**不进** `include/ace.h`。

| 快照段 | 变化 | 项数 |
|---|---|---|
| `header ace_llm.h` | SHA 变（2 个声明 + 注释） | 0（仍一行） |
| `header ace.h` | 不变 | 0 |
| `enum ACE_DTYPE_* = n` | 不变 | 0 |
| `pack ACE_DTYPE_* = {bytes, elems}` | 不变 | 0 |
| `registry <后端> <名字>` | **不变**（复用 `builtin_moe_gu_sw` / `builtin_moe_gemm` / `builtin_moe_gather` / `builtin_moe_combine`） | 0 |
| 总项数 | 150 → 150 | 0 |

变更分类：**新增符号（向后兼容）**。按 `WEIGHT_LAYOUT_SPEC.md` §8 在提交说明写清：
新增 2 个声明、无删除/改名、`registry` 与格式表零变化；`--update` 后应只有
`header ace_llm.h` 一行变，多于一行就是外溢，停下查。

---

## 6. 命名评审四条

①算法/形状 vs 数据、②加格式族是否被迫加名、③是否漏到对外、④同一逻辑是否多份
（`docs/BACKEND_CONTRACT.md` §4）。

| 符号 | ① | ② | ③ | ④ | 结论 |
|---|---|---|---|---|---|
| `ace_llm_moe_gu_sw_i8` | ⚠️ `_i8` 是数据词，但指**激活/H 元素类型**（§2.5） | 否（`fmt` 是参数，见 §2.5 的契约正文） | 公开函数；无选择器、无 tile 参数、无路径参数 | 否（复用融合内核 + 分组 GEMM，不新写计算体） | **通过（带 §2.5 的明文约束）** |
| `ace_llm_moe_down_i8` | 同上 | 否 | 同上 | 否 | 同上 |
| 复用 `builtin_moe_gu_sw` / `builtin_moe_gemm` / `builtin_moe_gather` / `builtin_moe_combine` | 形状 / 策略 | 否 | 已半公开，不动 | 否 | 通过（不新增注册名） |
| `ACE_CAPF_MOE_*`（否决） | — | — | — | — | 违 §6，见 §0.1 |
| `ace_llm_moe_stage_scratch`（否决） | 功能量 | 否 | 不泄漏路径 | 否 | 不必要（§0.2） |
| 公开签名带 `TM`/`cap`/`te`/`tr`（否决） | 内部分块 | — | **是**（强迫调用方选算法） | — | 违 §6，v2 已删（§0.3） |

与已被否决的 `ace_llm_moe_gu_kq` 的差别写进判定记录：`kq` 是**权重格式族**
（加一种格式就要加一个名字，②必挂）；`i8` 是**激活元素类型**（②不挂）。

---

## 7. Strata 换算到语义层要做多少工作

结论：**几乎不用重排，净工作减少。**

| 它现在有的 | 换成新契约要做什么 |
|---|---|
| 每 token 的 top-k 专家 id 与权重（路由输出） | 摊平成 `idx[T*K_top]`、`wt[T*K_top]`（token 主序）。T=1044、K_top=8 时是 8352 个 int + 8352 个 float ≈ 67 KB 的一次写；更好的是让路由内核直接写这两个数组，**代价为零** |
| float 激活（token 主序，`[T×H]`） | 直接传 `x`。**不要再自己做 gather**——ace 内部会做 |
| 它自己的 q8_1 量化（在 gather 之后做） | 删掉这一路（ace 内部做）。省下的是同一份工作量 |
| 它自己的分组/tile 表（`m.off/m.cnt/order`、`i8_groups`） | **不传**给 ace；保留只用于它自家 i8b_kernel 的 A/B 对照与回退 |
| 它自己的 down 后 combine | 删掉（`ace_llm_moe_down_i8` 内部做，`wt` 传进去即可） |

**唯一可能的重排**：如果它的路由输出是按专家分组后的 `order` 序（不是 token 主序），
摊平成 `idx/wt` 需要一次反向置换，量级是 `T*K_top` 个 int/float（67 KB），位置在
它的专家段入口（[prefill.cpp:8299](file:///home/bing/Strata-gfx906/engine/src/prefill/prefill.cpp#L8299)
调用 `native_expert_i8` 之前）。激活的重排在 ace 内部（gather），它不用做。

未核实的两点（如实记）：它的 top-k 是否本来就是 token 主序；它的 `m.mixed` 是否
就是 gather 之前的 token 主序激活。这两点决定"零重排"还是"一次 67 KB 置换"，
但都不影响结论——两种都在噪声里。

---

## 8. 将被改动的文件与行级范围（实现时）

| 文件 | 范围 | 内容 |
|---|---|---|
| `include/ace_llm.h` | `ace_llm_moe_ffn_kq` 之后、文末 `#endif` 之前（当前 :748 附近），+~60 行 | 2 个声明 + 契约注释（形状表、错误码、数值承诺、`_i8` 与"格式不加名"两条） |
| `src/core/engine_moe_internal.h` | :33、:48 两处，+8 行 | 内部 stage 加 `int64_t w_stride`；加一句"公开面是这里的子集" |
| `src/core/engine_moe.c` | 文件末 +~120 行 | 2 个函数体：校验（含 `K_top>E`、`x` 连续）→ 内部 route/tile_alloc/gather/quantize → 调 stage → 错误码归一；tile 表与 gather 缓冲走 §0.2 的按设备缓存（不够就换大的，失败 `MEM`） |
| `src/core/engine_moe.c`（内部） | :113-160 | 把"单块 H 缓存"扩成"阶段工作区缓存"（H + gather + tile 表）；对外不可见 |
| `src/hip/hip_builtin_moe.cpp`、`src/cuda/`、`src/cpu/` | 各 +~10 行 | 把"该 fmt 有没有 `gu_sw`"收成**内部**判定，供 stage 选路（不改计算体） |
| `tests/check_api_snapshot.py --update` | 1 行 | 只允许 `header ace_llm.h` 变 |
| `tests/test_llm_ops.c` | +~110 行 | 正例：同权重、同 `idx/wt`，分别走"两段（route/gather/quantize/两次 gemm/自写 swiglu/quantize）"与新入口，对 `act_q/act_sc` **逐字节**比较；DOWN 同法对 `out` 比较。失败路径：几何 `NOT_SUPPORTED`、对齐 `INVALID`、`K_top>E` 的 `INVALID`、`act_q/act_sc` 一 NULL 一非 NULL 的 `INVALID`；再一条：**NULL 与非 NULL 两条路逐字节相同** |
| `docs/API.md`、`docs/LLM_GUIDE.md`、`docs/BACKEND_CONTRACT.md` §4、`docs/WEIGHT_LAYOUT_SPEC.md` §8 | 各 +3~15 行 | 用法、命名判定记录、变更记录 |

**不动**：任何内核的计算体、`registry` 白名单、`ace_dtype_t`、格式表。

---

## 9. 如果现在实现，最小改动是什么

不需要新内核、不需要新格式、不需要 `registry` 变化、不需要 tile 参数。

1. **两个声明**：`include/ace_llm.h`（§8 第一行）。
2. **一个内部参数**：stage 加 `int64_t w_stride` —— 唯一"新能力"，让 Strata 的
   三段相接 blob 不 repack。
3. **两个薄封装**：校验 → 内部 route/tile_alloc/gather/quantize → 调既有 stage →
   归一错误码。融合与否由内部既有判定决定（[engine_moe.c:231-330](file:///home/bing/agierCompute/src/core/engine_moe.c#L231-L330)）。
4. **一个工作区缓存扩容**：`moe_dec_h_get` 由"单块 H"扩成"H + gather + tile 表"
   （仍按设备、仍复用，对外不可见）。
5. **一个用例**：逐字节对拍（§8 最后一段）。
6. **一行快照**：`--update` 后确认只有 `header ace_llm.h`。

规模：约 200 行代码（比 v1 多 ~50 行，因为分组搬进了库内部）+ 1 行快照 + 1 个用例。

---

## 10. 待评审点头

1. §0.3：`TM/cap/te/tr` 全部从公开面删除，分组与容量由库内部做（内部若慢则优化内部）。
2. §2.3：输入是 **float 激活**，不是调用方量化好的 int8——因为 gather 只做
   `dtype` 类型，加 int8 gather 会动 `registry`。
3. §2.4：F32 有融合变体、H 是 int8 + float 缩放，所以**不留 F32 容差**，一律逐字节。
4. §2.5：`_i8` 指激活/H 元素类型；"新增一种权重格式永远不新增名字"写进契约正文。
5. §2.6：中间激活缓冲可传 NULL（库缓存 + "紧接"规则 + `MEM` 处理方式），
   两条路逐字节相同；不做"返回缓冲句柄"。
