# kernel 级基准表（固定 shape、固定口径、一条命令重跑）

本文是性能结论的**唯一数据入口**。任何写进文档或提交说明的性能数字，必须能对应
到本文的一条目 + 一条可重跑命令 + 一个同日参照；没有这三样就不写。

## 1. 工作规则（长期）

1. **改动之前先写三件事**（写进提交说明或文档，不是写在心里）：
   这一步要解决的**具体问题**、判定成功的**可测量判据**、不成立时的**回退方式**。
2. **一个提交只做一件事。** 混在一起就没法归因，也就没法回退。
3. **依据不足、判据写不出来时，先补测量或先提出不确定点**，不要先把代码写出来
   再验证——本仓库已经因此返工过一轮（见 [PROCESS_REVIEW_2026-12.md](PROCESS_REVIEW_2026-12.md)）。
4. **任何需要调用方知情才能成立的"优化"都不算优化。** 对外只表达"要什么功能、
   数据是什么"（见 [WEIGHT_LAYOUT_SPEC.md](WEIGHT_LAYOUT_SPEC.md) §6）。
5. 性能结论必须附：本文的条目号 + 同日参照（Strata 的当期数字或本文的上一版）。

## 2. 口径（改这里等于改基准，必须写进提交说明）

- **shape 集合固定**：M = 1 / 128 / 1024 / 4096 / 16384（依据见 §3）。
- **预热**：每个 shape 先跑一次丢弃。
- **重复**：连跑 3 次，取 tok/s 的**中位数**（脚本里是一条 `sort -g | median`）。
- **两次测量分开**：端到端 tok/s 取中位数；kernel 级分段取一次 `rocprofv3
  --kernel-trace`，profiler 下的 tok/s **不与中位数混用**。
- **前向数**：bench 的口径是"预热 1 次 + iters 次计时"，所以 trace 里的前向数 =
  iters + 1（prefill `iters=2` → 3 个前向，decode `iters=5` → 6 个）。
- **环境**：`ACE_BACKEND_DIR=build/lib`，prefill 走默认路径（`QWEN4_PREFILL_GU=1`
  是默认值）。
- **设备**：MI50 32GB（gfx906，60 CU）。换设备必须重新出表。

一条命令重跑：

```sh
tests/bench_kernel_table.sh HIP 3 /tmp/kt.tsv     # 结果同时打印到 stderr 与 TSV
python3 tests/kernel_table.py <trace.csv> M=4096 --forward-div 3   # 单看某个 trace 的分段
```

## 3. shape 集合的来源（两处，不自拟）

### 3.1 来源一：Qwen4 的真实张量形状

`trunk40-UD-Q4_K_M.gguf` 的元数据（`python3` 读 GGUF KV 段得到；字段名照抄）：

| 字段 | 值 | 用途 |
|---|---|---|
| `qwen4exp.block_count` | 40 | 层数（另有 1 层 nextn/MTP，推理时单独跑） |
| `qwen4exp.embedding_length` | 2048 | `n_embd`，专家 GEMM 的 K（gate/up）/ N（down） |
| `qwen4exp.expert_feed_forward_length` | 512 | `n_ff`，专家 GEMM 的 N（gate/up）/ K（down） |
| `qwen4exp.expert_shared_feed_forward_length` | 512 | 共享专家 |
| `qwen4exp.expert_count` / `expert_used_count` | 256 / 8 | 专家数与 top-K（决定每个专家的行数） |
| `qwen4exp.attention.head_count` / `head_count_kv` | 16 / 2 | 注意力（GQA 比 8） |
| `qwen4exp.attention.key_length` / `value_length` | 256 / 256 | 注意力头维 |
| `qwen4exp.full_attention_interval` | 4 | 每 4 层一个全注意力 → 10 QSA + 30 GDN |
| `qwen4exp.embedding_length_per_layer_input` | 128 | PLE 每层输入维 |

上下文长度对应的实际 M：1K/4K/16K prompt 的 prefill 就是 M = 1024 / 4096 / 16384
个 token 一次前向；decode 一步是 M = 1。

### 3.2 来源二：Strata 内核实际的调用形状与 launch 参数

源码常量（`engine/src/kernels/cuda/i8_expert.cuh`）+ 本机 profiler trace 里读到的
launch 参数（`Workgroup_Size_X`、`Grid_Size_X/Y`、`LDS_Block_Size`、`VGPR_Count`）：

| 内核 | BM（权行）× entry | wg（`I8_NT`） | K 方向分块 | 动态 LDS | grid | trace 里实测 |
|---|---|---|---|---|---|---|
| `i8b_kernel`（tile 8） | 128 × 128 | 256 | `I8B_KS` = 64 值/stage，双缓冲，行距 `I8B_LD` = 20 dword | 53792 B | `(tiles, n_ff/64 = 8)`（GU）、`(tiles, n_embd/128 = 16)`（down） | wg 256、VGPR 172/180/188、scratch 0 |
| `i8_kernel`（tile 4） | 64 × 64 | 256 | `I8_KS` = 128 值/stage，行距 `I8_LD` = 36 dword | 51216 B | `(tiles, 16)` / `(tiles, 32)` | wg 256、VGPR 108~128 |
| `i8_kernel`（tile 3） | 48 × 48 | 256 | 同上 | 45584 B | 同上 | VGPR 108~124 |
| `i8_kernel`（tile 2） | 32 × 32 | 256 | 同上 | 39952 B | 同上 | VGPR 84~96 |

GEMM 的 M/N/K：GU 段 M = 该 tile 的 entry 数（≤ 128）、N = `n_ff` = 512、K =
`n_embd` = 2048；DOWN 段 M 同上、N = `n_embd` = 2048、K = `n_ff` = 512。
tile 的选择规则（源码）：`tm = (avg >= 96 && b_ok) ? 8 : clamp(2, 4, (avg+8)/16)`，
`avg` = 该次调用的 entry 数 / 组数。

### 3.3 数据集机制（Qwen4 只是第一个数据集）

上面 §3.1 的字段是**数据集**，不是机制：脚本与文档都按"数据集描述 + shape 集合"
接收参数，Qwen4 的这份描述是第一个数据集（来源见 §3.1），换模型只换数据集。
同理，量化格式见 [WEIGHT_LAYOUT_SPEC.md](WEIGHT_LAYOUT_SPEC.md) §2 的块描述表，
换权重族只加表项。写死具体数值的位置与处置见
[GENERALIZATION_AUDIT.md](GENERALIZATION_AUDIT.md)。

### 3.4 由两处推出 shape 集合（含覆盖的边界）

| 基准条目 | 来源 | 覆盖的边界 |
|---|---|---|
| M = 1 | decode 一步（词表外的全部层） | 每个专家 0~1 行；tile 利用率最低点 |
| M = 128 | Strata tile 8 的 entry 边长 | **M 恰为一个 tile 的整数倍**（M/128 = 1）；同时每专家平均 4 行（1024 pairs / 256 专家），即 **M 远小于 tile** 的对照点 |
| M = 1024（1K 上下文） | 1K prompt | M/128 = 8 个 tile；每专家 32 行（TM64 tile 半满） |
| M = 4096（4K 上下文） | 4K prompt | M/128 = 32；每专家 128 行（TM128 tile 恰好填满） |
| M = 16384（16K 上下文） | 16K prompt | M/128 = 128；每专家 512 行（跨多个 tile） |

调整判据（什么时候该改这张表）：模型几何（§3.1 任一字段）变化；或内核 tile 的
行数/entry 数变化，导致"M 与 tile 的整除关系"落点变化；或 Strata 侧 tile 规则
（§3.2 的选择公式）变化。三者之一发生就必须重出表并在提交说明里写清。

## 4. 结果表（2026-12-23，MI50 32GB，`build/` 同一构建）

端到端（3 次中位数）与 kernel 级分段（一次 trace，除以 3 个前向）：

| shape | tok/s（中位数） | 内核总时间 ms/前向 | moe_gu | moe_dn | proj | gdn | attn | moe_aux | norm |
|---|---|---|---|---|---|---|---|---|---|
| M = 1 | 125.5（decode 枚/秒） | 8.2 | — | — | 4.05 | 0.26 | 0.12 | — | 0.65 |
| M = 128 | 493.7 | 254.9 | 138.1 | 32.5 | 61.9 | 7.3 | 1.3 | 12.9 | 0.9 |
| M = 1024 | 1231.4 | 823.9 | 299.1 | 139.1 | 283.3 | 55.6 | 8.1 | 34.0 | 4.7 |
| M = 4096 | 1693.6 | 2408.2 | 585.7 | 467.0 | 968.5 | 220.4 | 47.0 | 107.3 | 12.4 |
| M = 16384 | 1504.6 | 10875.6 | 1974.6 | 1769.1 | 5099.1 | 906.5 | 657.8 | 426.8 | 41.7 |

（单位 ms；`moe_aux` = 路由/重排/合并/激活量化/swiglu；`proj` = 投影 + 稠密 GEMM
含 router 与共享专家；M=1 的 `moe_gu`/`moe_dn` 在 decode 路径里合并在 `proj`
与分组 GEMV 里，本表未拆。）

**同日参照**（Strata-gfx906，同一份 Q4_K_M 权重，其自身 harness 口径）：
1K / 4K / 16K = **1132 / 1458 / 1513 tok/s**；同一批 prompt 的 kernel trace 内核
总时间 868 / 2815 / 11127 ms（折算 1179 / 1455 / 1472 tok/s）。
按上表：1K 1231（+8.8%）、4K 1694（+16.2%）、16K 1505（−0.6%）。

## 5. 结果入库方式

- 每次出表把 CSV 存到 `build/kernel_table_<时间戳>.tsv`（脚本默认路径），并把
  §4 的表按日期追加一节，写清构建（`git rev-parse --short HEAD`）与设备。
- 不在本文写"未测"的推断值；需要推断时单独标 `推算`，并给出推算依据的那一列。

## 6. 4K 的 1391 → 1693.6 是怎么来的（口径核对，2026-12-23）

上一轮文档里的 4K 是 1391/1392.5，本轮基准表是 1693.6。**差异全部来自"走的是
哪条路径"，不是测量口径。** 同一天、同一构建、同一 bench、同一口径（每个进程
预热 1 次 + 2 次计时、bench 报均值、三个进程取中位数）实测四条路径：

| 路径 | 开关 | 4K tok/s（中位） | 三次原始值 |
|---|---|---|---|
| B 融合 v2（当前默认） | 默认 | **1694.5** | 1694.03 / 1694.53 / 1695.17 |
| A 四段（公开链路） | `QWEN4_PREFILL_GU=0` | **1394.9** | 1395.18 / 1394.92 / 1394.87 |
| 库内四段（融合被关） | `ACE_MOE_GU_FUSED=0` | 1367.0 | 1366.25 / 1367.81 / 1367.04 |
| v1（照搬 i8b 几何） | `ACE_MOE_GU_V=1` | 1456.4 | 1454.94 / 1456.35 / 1456.42 |

逐项排除：

- **口径**：上一轮是"一个进程、2 iter、均值"，本轮是"三个进程、各 2 iter 均值、
  取中位"。三个进程之间的分散 ≤0.3%（1694.03~1695.17、1394.87~1395.18），
  解释不了 21% 的差。
- **权重格式**：两条路径用的都是同一份合成 `Q8_PACKED` 专家权重
  （`make_q8p`，1.125 B/值），差别只有 tile 几何与融合边界。
- **上次测偏**：A 四段今天仍复现 1394.9（对上一轮的 1392.5 差 0.2%），说明上一轮
  的数字没测错，它测的就是当时的默认路径 A。
- **对应的代码改动**：`6f08a88`（"融合 gate/up 降占用变体：4K prefill
  1392→1691 tok/s"），它把默认从 A 四段切到 B 融合 v2，提交说明里记的就是这
  两个数。本轮的 1693.6 与它一致。

由此得到两条结论边界：

1. **4K 的 1694 只能与同 bench 口径的 1391 相比**（+21.5% 确实是路径切换带来的）。
2. **它不能当作"4K 已反超 Strata"的依据**：Strata 的 1458 是它自己 harness 的
   口径（真实 Q4_K_M 权重、真实路由、KV int8、含 dflash2 drafter），我们的 bench
   是合成权重 + 合成路由（活跃专家 256/256，1K 时单专家最多 536 行，分布比真实
   路由更偏）。跨口径只作量级参照，结论以"同口径的 kernel 级分段"为准——那一条
   在 4K 上是：专家段仍落后（见 §7），非专家段领先。两者同时成立，不矛盾。

## 7. Strata 侧逐内核行（同一脚本抓取）

抓取方式（与 §2 同一脚本、同一聚合器）：

```sh
STRATA_CMD='/tmp/strata_pf.sh /tmp/tok_@M@.txt' tests/bench_kernel_table.sh STRATA 1 /tmp/kts.tsv
```

- 脚本对每个 M 跑 `rocprofv3 --kernel-trace`，再交给 `tests/kernel_table.py` 聚合，
  `--forward-div 1`（Strata 的一次 generate 只有一个 prefill 前向；trace 里另含
  1 个 decode token）。
- Strata 的 harness 不在本仓库（在 `Strata-gfx906` 里，且需要它自己的 pack、权重
  与 token 文件），所以命令模板由外部传入并写进结果表；这与"同一脚本"的要求
  不冲突：抓取与聚合是同一条命令、同一口径。
- **M = 1 / 128：未取得。** Strata 的单次 generate 没有这两个口径，不用推算值填空。

### 7.1 外部停顿的剔除（唯一允许的剔除）

同一内核名在本次 trace 里出现 ≥5 次、且某一次派发耗时 > 该内核名派发中位数的
10 倍 → 该次派发视为外部停顿，从求和里剔除并单独报出。本次实际剔除：

| M | 被剔派发 | 该次耗时 | 同内核其它派发 | 不剔除时该 M 的内核总时间 |
|---|---|---|---|---|
| 1024 | `i8_kernel<14,false,3>`（Q6_K down） | 3295.6 ms | 0.24~0.34 ms（8 次） | 4170.9 ms |
| 4096 | `widen_rows_f16_fast` | 0.4 ms | 同量级 | 2756.9 ms |
| 16384 | `i8b_kernel<13,false>` | 10410.7 ms | 8~30 ms（656 次） | 30601.6 ms |
| 16384 | `gdn_rec_quad_pp_kernel` | 9071.4 ms | 约 100 ms 量级（59 次） | （同上） |

剔除后：**816.5 / 2756.6 / 11061.5 ms**，与 17:51 那批独立 trace
（868.2 / 2814.6 / 11127.4 ms）一致到 0.5~6%，说明剔除规则没有削掉真实工作量。

### 7.2 逐内核行（ms/前向，括号里是运行条件）

LDS 一列：trace 里给出的是**静态** LDS；`i8b_kernel` / `i8_kernel` 是动态申请
（trace 记为 0），括号里的值按源码 `I8BSmem<T>::bytes` / `I8Smem<T,TM>::bytes` 算。

| 段 | 内核 | M=1024 | M=4096 | M=16384 | 运行条件 |
|---|---|---|---|---|---|
| 专家 GU | `i8b_kernel<12,true>` | 42.8（48 次） | 250.4（168 次） | 948.8（445 次） | wg 256、LDS 0(动态 53792)、VGPR 180、grid (tiles,8) |
| 专家 GU | `i8b_kernel<23,true>`（IQ4_XS） | 16.5（53 次） | 95.3（78 次） | 359.8（213 次） | wg 256、动态 53792、VGPR 172、grid (tiles,8) |
| 专家 GU | `i8_kernel<12,true,4>` | 23.6（44 次） | 14.8（27 次） | 14.6（26 次） | wg 256、动态 51216、VGPR 120、grid (tiles,16) |
| 专家 GU | `i8_kernel<12,true,3>` | 13.1（31 次） | — | — | wg 256、动态 45584、VGPR 116、grid (tiles,16) |
| 专家 GU | `i8_kernel<12,true,2>` | 17.8（67 次） | — | — | wg 256、动态 39952、VGPR 84、grid (tiles,16) |
| 专家 DOWN | `i8b_kernel<13,false>` | 25.4（52 次） | 244.6（246 次） | 1082.3（657 次） | wg 256、动态 53792、VGPR 188、grid (tiles,16) |
| 专家 DOWN | `i8b_kernel<14,false>`（Q6_K） | — | 67.7（51 次） | 276.6（172 次） | wg 256、动态 53792、VGPR 188、grid (tiles,16) |
| 专家 DOWN | `i8_kernel<13,false,2/3/4>` | 12.8/18.8/20.3 | 14.7（tile4） | — | wg 256、39952/45584/51216、VGPR 96/124/128、grid (tiles,32) |
| 专家 DOWN（融合了 gate/up 的另一半） | `i8b_kernel<13,true>` | 15.3（17 次） | 84.4（51 次） | 337.3（172 次） | wg 256、动态 53792、VGPR 188、grid (tiles,8) |
| 注意力 | `attn_chunk_kernel<1,…>` | 39.5（330 次） | 384.8（1290 次） | 1966.6（5130 次） | wg 256、**静态 LDS 10752**、VGPR 44、grid (8448,2) |
| 注意力 | `attn_merge_kernel` | 14.9（330 次） | 59.8（1290 次） | 243.9（5130 次） | wg 256、LDS 0、VGPR 12 |
| 路由/QSA 选择 | `block_scores_kernel` | <10（未入前 40） | 15.5（160 次） | 225.5（640 次） | wg 256、LDS 0、VGPR 24、grid 16~64 种 |
| 路由/QSA 选择 | `block_topk_kernel` | <10 | <10 | 89.3（640 次） | wg 256、静态 LDS 3584、VGPR 32 |
| 路由/norm | `gr_write_norm_rs_kernel` | 10.7（78 次） | 39.7（78 次） | 157.1（156 次） | wg 256、静态 LDS 8704、VGPR 36 |
| 路由/norm | `gr_mix_r_kernel` | <10 | 36.2（80 次） | 143.8（160 次） | wg 256、LDS 0、VGPR 28 |
| 路由/MoE 合并 | `moe_combine4_kernel` | <10 | 18.4（40 次） | 75.4（80 次） | wg 256、LDS 0、VGPR 48 |
| norm/rope | `rms_rope_rows_kernel` | <10 | <10 | 24.0（60 次） | wg 256、静态 LDS 1536、VGPR 20 |

分段合计（同一批 trace，剔除停顿后）：`proj` 319.3 / 987.9 / 3709.7，
`moe_gu` 192.6 / 480.8 / 1682.1，`moe_dn` 75.8 / 335.2 / 1378.9，
`attn` 56.8 / 453.8 / 2246.8，`gdn` 65.4 / 248.5 / 974.6 ms。
"<10（未入前 40）"是本次抓取没有进入前 40 行的条目，未取得精确值，不用推算值替代。

## 8. 下一步的判据（用 Strata 的实测校准，先定判据再动手）

对象：给 MoE 分组 GEMM 加"原始 K-quant 块"表项（`ACE_DTYPE_Q4_K` 先行），
让权重在显存里保持 checkpoint 的原样块（0.5625 B/值）而不是展开成 int8
（1.125 B/值）。规范见 [WEIGHT_LAYOUT_SPEC.md](WEIGHT_LAYOUT_SPEC.md) §2、§7。

### 8.1 基线（同一天、同一批 trace，都是"每前向 ms"）

| 段 | ace 现状（v2 默认，Q8_PACKED） | Strata 实测（原始 K-quant 块） |
|---|---|---|
| 专家 GU @1K | 299.1 | 192.6 |
| 专家 GU @4K | 585.7 | 480.8 |
| 专家 GU @16K | 1974.6 | 1682.1 |
| 专家 DOWN @1K | 139.1 | 75.8 |
| 专家 DOWN @4K | 467.0 | 335.2 |
| 专家 DOWN @16K | 1769.1 | 1378.9 |

### 8.2 判据（可测量、可回退）

1. **通过与不通过的线**：`tests/bench_kernel_table.sh HIP 3` 的三个 prefill 条目里，
   `moe_gu` 与 `moe_dn` 都必须 **≤ Strata 实测值**（上表右列，允许 3% 的测量噪声）。
   这是"复现"的判据，也是本轮的硬门槛。
2. **收益的量级预期**：字节数减半（1.125 → 0.5625 B/值），若仍是带宽主导，
   `moe_gu` 应从 585.7 ms 掉到 ~300 ms（4K）。达标线取"≤480.8"是下限，
   "≤330"是这轮要争取的实质收益；两者都要在结果里分别写清是否达到。
3. **不得回归**：`proj`/`attn`/`gdn`/`norm` 各段不变（同一天对比，偏差 ≤3%）；
   端到端 M=1/128/1024/4096/16384 的 tok/s 中位数不低于本轮基线
   （125.5 / 493.7 / 1231.4 / 1693.6 / 1504.6）。
4. **正确性**：`test_moe_ops` 与 `test_llm_ops` 全绿；Q4_K 表项的结果与"CPU 参考
   反量化 + 同一 int8 量化语义"逐元素对齐（容差 = 反量化误差，不是零；
   与现有 Q8_PACKED 路径的结果**不应**逐位相等，因为块的量化格点不同）。
5. **回退方式**：Q4_K 只是表里的一条。若实测没有达标，删除该表项与解码器、
   保留本文的实测记录与 `docs/PROCESS_REVIEW` 式的"无收益记录"，默认回到
   Q8_PACKED；不保留半成品开关。

### 8.3 验证方式（照 §2 口径）

```sh
# 1) kernel 级与端到端（同一脚本，含同日参照）
tests/bench_kernel_table.sh HIP 3 /tmp/kt_q4k.tsv
# 2) 正确性
./build/bin/test_moe_ops HIP && ./build/bin/test_llm_ops HIP
# 3) 对照：同一天再跑一次 Strata 侧（§7 的命令），确认参照没过期
STRATA_CMD='/tmp/strata_pf.sh /tmp/tok_@M@.txt' tests/bench_kernel_table.sh STRATA 1 /tmp/kts.tsv
```
