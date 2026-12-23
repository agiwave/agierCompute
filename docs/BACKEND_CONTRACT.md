# 里程碑门槛与集成契约（ace 作为 Strata 后端）

本文两件事：先把"什么时候算达标"写成可判定的门槛，再评估 ace 现有的对外能力够
不够 Strata 直接调用、缺哪些。门槛与归一化的量化依据见
[KERNEL_BENCH.md](KERNEL_BENCH.md) §0.5（L0/L1/L2 分级）、§9.2/§9.3（归一算式）。

## 1. 里程碑门槛（可判定）

**达标条件（三条同时成立，且必须写明在哪个共同布局上判定）：**

判定条件：**共同布局 = `ACE_DTYPE_Q8_PACKED`**（A 与 B 都能读的那一种），同形状
（M = 1024 / 4096 / 16384）、同口径（L0 内核微基准，逐阶段同步求和）、同机同日、
**3 次取中位数**。

1. **B 不慢于 A**：在上述共同布局下，B 的 `moe_gu` 与 `moe_down` 都不高于 A。
2. **正确性通过**：L1 对拍全绿（`test_moe_ops`、`test_llm_ops`）。
3. **不许优化细节外溢**（口径见 [CAPABILITY_OWNERSHIP_DESIGN.md](CAPABILITY_OWNERSHIP_DESIGN.md) §0）：
   不得把私有 tile 常量、LDS 大小、参数顺序、单端特调泄漏到公开语义；声明真实
   能力的接口允许新增，条件是显式更新 `tests/api_snapshot.txt` 并在提交说明里
   列出新增清单与理由，既有符号只增不改。

第 3 条的检查方式：`ctest -R API_Snapshot` 通过，且本次快照差异**只有**声明真实
能力的新增项。

### 1.1 判定结果（2026-12-23，4K，Q8_PACKED 共同布局）

| 段 | A（四段链路） | B（融合，移植支） | B/A |
|---|---|---|---|
| `moe_gu` | 1199.1 / 1199.8 / 1199.2，中位 **1199.2 ms** | 584.7 / 584.3 / 584.1，中位 **584.3 ms** | **0.487（B 快 2.05×）** |
| `moe_down` | 498.1 / 498.7 / 499.0，中位 **498.7 ms** | 489.0 / 488.3 / 488.0，中位 **488.3 ms** | **0.979（B 快 2.1%）** |

**门槛第 1 条：通过**（B 在两段上都不慢于 A）。判定用的布局是共同布局，不是模型
布局；这条对比与"模型上多快"无关。

### 1.2 Q4_K 单独记账（不与 A 比）

Q4_K 是"新增能力"，没有 A 的参照（A 只吃 Q8_PACKED），所以只做两件事：

- **正确性对拍**：`test_moe_ops` 的"Q4_K vs CPU 反量化参考"，容差 = 反量化误差，
  且与 Q8_PACKED 结果不逐位相等。
- **自身前后对比**（L0，同一内核、同一形状）：4K `moe_gu` 1406.9 → 1245.0 ms
  （溢出清零后，-11.5%）；1K 625.0 → 567.6；16K 5028.6 → 4215.2。

同布局下 Q4_K 比 Q8_PACKED 慢（4K `moe_gu` 1245.0 对 584.3），原因是每 (entry ×
权重行 × 32 值子块) 多 1 条 `mul24` 与 1 条 fma（9 → 11）。这是"新增能力的成本"，
不是"基线退化"。

### 1.3 规矩：门槛必须写明判定条件

任何门槛都要写清"在哪个共同布局、哪些共同条件下判定"。此前用"A 跑不了 Q4_K"
去否定门槛是错的：A 不需要跑 Q4_K，门槛本来就该在两者都能读的布局上判。

### 1.4 规矩：移植不得退化能力

移植的目标是"同等覆盖"，不是"能跑就行"。Strata 侧（按其源码
`engine/src/kernels/cuda/i8_expert.cuh`）的支持集合与移植支的覆盖对照：

| 维度 | Strata 的支持集合（源码依据） | 移植支（B）现有覆盖 | 缺口 | 补齐代价 |
|---|---|---|---|---|
| 段 | GU（gate+up+SwiGLU+H 量化融合）与 DOWN，两条各有 4 种 tile | GU、DOWN | 无 | — |
| tile | `tm==8` → `i8b_kernel`（128 行）；`tm<=2` → tile 2；`tm==3` → 3；其余 → 4；`tm==5` → Volta 张量核（非 gfx906 路径） | 只有 8（128 行） | tile 2/3/4（行数少的专家用） | 中：LDS 与 tile 列表要按 tm 参数化，取数与 epilogue 不变 |
| 格式 | `I8NR`/`I8NW` 特化了 T = 6,7,8,12,13,14（`i8_expert.cuh:74-75`）；4K trace 里实测出现 `i8b_kernel<12,·>`(Q4_K)、`<13,·>`、`<14,·>`(Q6_K)、`<23,·>`(IQ4_XS) | Q8_PACKED、Q4_K | Q5_K、Q6_K、IQ4_XS、Q4_0、Q8_0（prefill 分组 GEMM 无实现；decode 侧有 K-quant 解码器） | 每格式一行 dtype 表 + 一个 stage 解码分支；Q6_K 因 210 B 不对齐要单独写取数 |
| 后端 | CUDA 与 HIP（fork 面向 gfx906） | 只有 HIP | CUDA | 小：内核代码共用 `src/moe_device.h`，加符号/launch/注册与资源核对 |
| 融合形态 | 除 GU 融合外，还有 `i8b_kernel<13,true>`（down 与 gate/up 的另一半融合，§7.2 81.8 ms@4K） | 只有 GU 融合 | 该第三种形态 | 大：要改累加器布局与 epilogue |

结论：移植支在"段"上等价，在 tile、格式、后端上**不等价**，缺口与代价如上。
"移植完成"的定义按本节：上表每一行都要达到同等覆盖，或者明确写明不覆盖的理由。

**规矩：任何"整族统一"的约束（例如"块格式一律 16 字节对齐"）必须先逐格式验证
边界才能写成规范；Q6_K 的 210 字节块（210 不是 16 的倍数，逐块错位）就是反例。**

## 2. 集成契约现状评估（只评估，不改代码）

问题：Strata 要把 prefill/decode 的专家段与其它算子交给 ace，ace 现在够不够？

### 2.1 已经够用的部分

| Strata 需要的东西 | ace 现有接口 | 位置 | 结论 |
|---|---|---|---|
| 设备与后端发现 | `ace_init` / `ace_enumerate_devices` / `ace_device_get_info` | `include/ace.h` | 够 |
| 我自己的分配器里的显存零拷贝交给 ace | `ace_buffer_wrap` / `ace_buffer_wrap_caps` | `include/ace.h` | **已提供**（CPU 主机内存 + `OWN_FREE`；HIP/CUDA 设备地址；OpenCL/Vulkan `NOT_SUPPORTED`，见 CAPABILITY_OWNERSHIP_DESIGN.md §9） |
| 在同一 stream 上交错提交 | `ace_stream_create` / `ace_set_active_stream` / `ace_*_async` | `include/ace.h:932-945` | 够 |
| 按名字取内置内核并自己传参 | `ace_builtin_kernel(name)` + `ace_kernel_invoke` | `include/ace.h:920,965` | 够（但是 ABI 级逃生口，见 2.3） |
| 分组/变长专家 GEMM（int8 激活） | `ace_builtin_moe_gemm` | `include/ace.h`（`_ace_get_builtin_moe_gemm`） | 够，但 fmt 只认 Q8_PACKED |
| 路由 / tile 分配 / gather / combine | `ace_builtin_moe_route` / `moe_tile_alloc` / `moe_gather` / `moe_combine` | `include/ace.h` | 够 |
| 激活量化 / RMSNorm / SwiGLU / RoPE / KV 量化 / softmax | `ace_llm_*` 一整套 | `include/ace_llm.h` | 够 |
| 注意力 / GDN / QSA 选择 | `ace_builtin_attention(_sel)` / `gdn_step` / `gdn_scan` / `qsa_block_score` / `qsa_block_topk` | `include/ace.h` | 够 |
| decode 的 K-quant 专家段 | `ace_llm_moe_gu_kq` / `down_kq` / `moe_ffn_kq` / `is_kquant` | `include/ace_llm.h:674-714` | 够 |
| **prefill 的融合专家段（B）** | 只有内部入口 `ace_moe_gu_stage` / `ace_moe_down_stage` | `src/core/engine_moe_internal.h:33,48` | **不在公开头里** |

### 2.2 缺的部分（按对集成的阻塞程度排序）

1. **没有"包装外部显存"的接口**。`ace_buffer_t` 只能来自 `ace_buffer_alloc`
   （`include/ace.h:847`），没有 `ace_buffer_wrap(ptr, size)` 或 import。Strata 持有
   的 58 GB 权重在它自己的分配器里，ace 要么复制一份（不可接受），要么由 ace
   重新分配并让 Strata 把权重读进 ace 的 buffer（可行，但等于把权重所有权交给
   库，且要求一次性读盘路径改走 `ace_buffer_write`）。
   **（2026-12-24 已解决）** 公开头新增 `ace_buffer_wrap` + `ace_buffer_wrap_caps`
   （`include/ace.h`，语义见 `docs/API.md` 的"零拷贝导入已有内存"与
   CAPABILITY_OWNERSHIP_DESIGN.md §1/§9）：CPU 收主机地址并可收所有权，HIP/CUDA
   收设备地址，OpenCL/Vulkan 返回 `NOT_SUPPORTED` 且 caps = 0。
2. **没有能力查询**。"这个后端、这个算子、这个 fmt 能不能跑"没有 API；现状只能
   发一次调用看返回码，而**返回码语义不一致**：非 HIP 后端对 `fmt=Q4_K` 返回
   `ACE_ERROR_INVALID`（`src/hip/hip_builtin_kernels.c`、`cuda_builtin_kernels.c`、
   `vulkan_builtin_kernels.c` 的格式检查），既可能是"格式不支持"也可能是"参数
   错了"。Strata 要做"失败就回退到自己的实现"，必须能区分这两者（应为
   `ACE_ERROR_NOT_SUPPORTED`）。
3. **格式描述不完整**。`ace_dtype_pack_info()`（`include/ace.h:303`）只有
   {块字节, 块值数}；缺对齐（Q4_K 的取数是 `uint4` 读，要求块基址 16 字节对齐）
   与"块内布局"的可判定描述。集成契约只能靠"逐字节照抄 GGUF 的块"这句话，
   没有机器可校验的字段。
4. **prefill 专家段没有公开入口**。B 的融合内核只在 `ace_moe_gu_stage` /
   `ace_moe_down_stage`（内部头）后面；公开头冻结的约束下，Strata 要用它只有
   `ace_builtin_kernel("builtin_moe_gu_kq")` + `ace_kernel_invoke`（17 个参数、
   动态 LDS 53248 B、H 量化的输出布局都要自己拼）。
5. **没有版本号**。`include/ace.h` 没有 `ace_version()`；后端与内核符号名一旦变化，
   Strata 侧无法在运行时判断兼容性。

### 2.3 在不改公开头的前提下，切换 B 的三条路（现状可行性与代价）

| 方式 | 做法 | 代价 |
|---|---|---|
| ① 名字调用 | `ace_builtin_kernel("builtin_moe_gu_kq")` + `ace_kernel_invoke`，Strata 自己算 tile 列表与 LDS 大小 | 无库改动；但 ABI 写死（17 个参数、顺序、LDS 常量），名字是后端特有的，ace 换实现就断 |
| ② 走公开的分组 GEMM | `ace_builtin_moe_gemm(fmt=Q4_K)` | 需要库内把那处 `fmt != Q8_PACKED → INVALID` 改成按表分派（属库内改动，不动公开头） |
| ③ 导出内部入口 | 把 `ace_moe_gu_stage` 提到公开头 | **不可行**：公开头冻结 + API 快照检查 |

结论：集成契约的最小缺口是 **①包装外部显存、②能力查询 + 统一返回码、③块描述
补对齐**三项；在没有这三项之前，Strata 只能走"①名字调用"这条 ABI 级路径，且
权重必须由 ace 分配。这些都不需要改公开头的前两条其实是新符号（另计），第三条
是既有 struct 的字段（公开头，需按快照流程处理）。

## 3. 里程碑之后的顺序

1. 先做集成契约（本文 §2 的缺口逐条落实；不改公开头的先行）。
2. 等契约跑通，再开 ace 自身的向上优化与多端同步。

## 4. 内置内核命名：四条评审项

新增或改名任何 builtin 内核（`ace_builtin_register` 的注册名，或
`src/core/engine_builtin.c` 白名单里的一项）之前，逐条对照下表，把结论写进提交
说明。四条不过关就不加名字，改为把差异做成参数。

| # | 评审项 | 不合格长什么样 |
|---|---|---|
| ① | 名字描述的是**算法或形状**差异，还是**数据**差异 | 名字里出现 `q4_k`、`q8_packed`、`kq5`、`iq4` 这类格式词 |
| ② | 新增一个**格式族**时，是否被迫再加一个名字 | 加一种块格式就要加一个注册名（`builtin_moe_gu_kq5` 就是这条路走出来的） |
| ③ | 名字是否会**漏到对外接口** | 公开头里的内联函数把内建名当字符串用（`include/ace.h` 与 `include/ace_llm.h` 的 `ace_builtin_kernel("…")`） |
| ④ | 是否导致**同一逻辑出现多份实现** | 同一 tile 几何、同一内层循环、同一 epilogue 却有两份内核体 |

命名语法：`<域>_<形状类>_<策略>`。例：`builtin_moe_gu_sw` = 内置 / MoE 专家
gate-up 融合 128 行 tile / Strata `i8b_kernel` 移植的融合策略。**数据格式永远
不进入名字**：它是 `ace_dtype_t` 参数，经唯一格式表（`ace_dtype_pack_info` 与
`ace_dtype_align`）进入同一条路径。

判定记录（2026-12-23）：

| 名字 | ① | ② | ③ | ④ | 结论 |
|---|---|---|---|---|---|
| `builtin_moe_gu_sw` | 形状 + 策略 | 否 | 半公开 | 否 | 保留，吸收全部数据格式 |
| `builtin_moe_gu_kq` | 数据 | 是 | 半公开 | 是 | v1.46.0 已删除（并入 `builtin_moe_gu_sw`） |
| `builtin_moe_gemm` | 形状 | 否 | 半公开 | 否 | 保留 |
| `builtin_moe_gemm_kq`（hsaco 符号，未注册） | 数据 | 是 | 否 | 是 | v1.46.0 已按几何改名 `builtin_moe_gemm_t128_*` |
| `ace_llm_moe_gu_kq` / `ace_llm_moe_down_kq` | 数据 | 是 | 是（公开函数名） | 是 | 单列，涉及公开头改名 |
| `builtin_moe_gu_kq5` / `_kq6` / `_kqi` | 数据 | 是 | 是 | 是 | 禁止 |
| `builtin_moe_dec_gu` / `builtin_moe_dec_dn` | 形状（T=1 decode）+ 策略（K 按 lane 分摊、一个 warp 出行） | 否 | 半公开 | 否 | v1.49.0 新增：四个块格式 + Q8_PACKED 都是这两个内核的参数；行数判据在库内（`ACE_MOE_DEC_ROW`，见 KERNEL_BENCH §9.26） |

检查手段两条，缺一不可：

- `tests/check_api_snapshot.py` 的 `registry` 段：注册名集合进快照。**补格式的
  提交必须零变化**；收敛或改名允许变小，但要在提交说明里写清。
- `tests/test_api.c` 的 `builtin_kernel_names` 用例：钉住被否决过的按格式分名
  （`ace_builtin_kernel("…")` 必须返回 `NULL`）。

别名政策：默认不留别名。内建名不是对外契约（§2.3 已写明"名字是后端特有的，
ace 换实现就断"），留别名会让"集合不变"的检查失效。若将来确有外部消费者，别名
在快照里以 `alias:` 前缀单列、不计入注册集合，并在同一大版本内删除。
