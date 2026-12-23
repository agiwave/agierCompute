# kernel 级基准表（固定 shape、固定口径、一条命令重跑）

本文是性能结论的**唯一数据入口**。任何写进文档或提交说明的性能数字，必须能对应
到本文的一条目 + 一条可重跑命令 + 一个同日参照；没有这三样就不写。

## 0. 测试标准（唯一参照，2026-12-23 重定）

### 0.1 唯一优先口径

**本地现成的 Qwen4-35B-A3B Q4_K_M**（`trunk40-UD-Q4_K_M.gguf`，与 Strata 跑的那
份同一份权重）：真实权重、原始块布局（Q4_K 144 B 块原样喂入）、真实路由，
M = 1024 / 4096 / 16384 三个 prompt 长度。

**Strata 在同一模型、同一权重、同一 prompt、同一测量点上的数字是唯一参照系。**
跨模型、跨格式、跨口径的数字一律不参与比较。

两个测量点（只有这两个）：

| 测量点 | 定义 | ace 侧现状 | Strata 侧现状 |
|---|---|---|---|
| prefill 首 token | 一个 prompt 的 prefill 前向耗时 / token 数（不含 decode） | **未取得**（没有端到端 harness，见 §11） | 1131.9 / 1458 / 1513 tok/s（`bench/results/mi50-mtp-best-prefill.json`，n=3，中位数） |
| decode 稳态 | 上下文就绪后连续 N 步 decode 的 tok/s | **未取得**（同上） | 见 Strata 同日 decode 记录 |

每条数字必须注明：模型、权重文件、格式、prompt 长度、测量点、重复次数。

### 0.2 其它格式的实验：暂停

除 Q4_K 原始块以外的 pack / 量化格式（Q8_PACKED 展开布局、Q5_K、Q6_K、IQ4_XS、
以及任何 repack 数据）的实验**全部暂停**。已有条目留在文档里，但统一标注
"暂停、无参照、不作为门槛"。恢复条件：先有 §0.1 的端到端 harness，并且用它
证明该格式值得测。

### 0.3 历史结论的处理

按 §12 的清单：基于合成权重或 repack 数据的结论，逐条标为**作废**，或降级为
**内核微基准**（只回答"这个内核在这个 shape/格式下多快"），并明确"不再参与
达标判定"。

### 0.4 重建后的基准表（模板，等端到端 harness）

| 模型 | 权重 | 格式 | 测量点 | M | ace | Strata（参照） | 条件与重复次数 |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | trunk40-UD-Q4_K_M.gguf | 原始块（逐层 Q4_K/IQ4_XS/Q6_K，原样） | prefill 首 token | 1024 | 待 harness | 1131.9 tok/s | 同日同机，n=3 中位数 |
| 同上 | 同上 | 同上 | prefill 首 token | 4096 | 待 harness | 1458 tok/s | 同上 |
| 同上 | 同上 | 同上 | prefill 首 token | 16384 | 待 harness | 1513 tok/s | 同上 |
| 同上 | 同上 | 同上 | decode 稳态 | — | 待 harness | 待抄录同日 decode | 同上 |

表里只有一列参照（Strata），没有第二列，也不允许把微基准数字塞进来。

**跑法（唯一入口）**：`ACE_BACKEND_DIR=$PWD/build/lib tests/run_l0.sh build/bin/<bench> [args]`。
脚本强制要求 `ACE_BACKEND_DIR` 已设置、是目录、且目录里有 `libace_be_hip.so`，缺任何
一条直接退出（退出码 2）；bench 所在目录若含 `ace_be_*.so` 也退出。原因是引擎先扫
`ACE_BACKEND_DIR`、再扫可执行文件所在目录，把 bench 放在 `/tmp` 这类留着旧插件的地方
会**静默加载旧后端**：数字看着正常，其实跑的是别的构建（实测把 8.918 ms 的融合内核
量成 30.987 ms——融合内核返回 -7 后静默回退到四段链路）。任何 L0 数字都要能追到
`ACE_BACKEND_DIR` 指向的那个构建。

### 0.6 里程碑门槛

"ace 有资格作为 Strata 标准后端"的判定条件写在
[BACKEND_CONTRACT.md](BACKEND_CONTRACT.md) §1：B 在真实模型（Q4_K_M 混合块）上
不慢于 A、正确性通过、"不许优化细节外溢"（口径已修正：声明真实能力的新增接口
允许，须显式更新 API 快照并说明理由），三条同时成立。注意 A 只吃 int8 展开布局，
在真实块布局下跑不起来，所以这一条目前的状态是**未判定**（不是"通过"）。

### 0.5 三级测试（2026-12-23 定，三级都不做布局转换）

"布局真实"与"数值真实"是两件事，按下表拆开，互不替代：

| 级别 | 名字 | 形状 | 布局 | 数值 | 跑法 | 判据 | 允许的近似 |
|---|---|---|---|---|---|---|---|
| **L0** | 内核微基准 | 取自模型元数据（§3.1） | **必须真实**：Q4_K 144 B 块，按真实混量化比例混排（同一段里同时有 Q4_K / IQ4_XS / Q6_K 的行） | 可合成 | 每次改动都跑；单档形状毫秒级 | 只比同类别的上一次（同一 shape、同一格式），或"资源用量符合预期"（VGPR/无 spill） | 数值可合成；路由可合成；只跑单层或少数几层 |
| **L1** | 正确性对拍 | 覆盖真实张量形状 | 真实块布局（同一份块，不做转换） | 合成数值 + CPU 参考逐元素对齐 | 每次改动都跑 | 容差 = 反量化误差（不是零），且不与另一格式逐位相等 | 数值合成；层数可截断 |
| **L2** | 端到端 | 真实 prompt 1K/4K/16K | 真实权重原样喂入 | 真实 | 只在里程碑跑一次，记录日期 | 与 Strata 同一模型/权重/prompt/测量点的数字对比（§0.1） | **不允许近似**；不许拿 L0/L1 数字推断 |

三级共同的红线：**任何一级都不做布局转换**（不展开成 int8、不做 repack）。L0/L1
不加载 58 GB 权重，只用合成或截断数据；L2 才是唯一能回答"模型多快"的级别。

### 0.5 微基准的定位（保留但降级）

`bench_qwen4_prefill`、`bench_kernel_table.sh`、`bench_*` 仍是内核实现在开发时的
唯一抓手，但它们只属于"内核微基准"：合成权重、合成路由、模型元数据给的 shape。
输出必须标"合成数据"，**不得作为模型性能结论，不得与 §0.4 的表同表比较，不参与
达标判定**。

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

## 4. 结果表（微基准；2026-12-23，MI50 32GB，`build/` 同一构建；合成权重）

> **暂停、无参照、不作为门槛**（按 §0.2）：本表的 Q8_PACKED 展开布局条目只作
> 内核实现在开发时的横向参考，不参与 §0.4 的达标判定。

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

## 6. 4K 的 1391 → 1693.6 是怎么来的（微基准内部的口径核对，2026-12-23）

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

## 7. Strata 侧逐内核行（端到端 trace，真实模型）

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

## 8. 下一步的判据（**已作废**：本节把微基准与端到端混用，见 §12；判据按 §0 重定）

保留原文只为记录当初的判据写法。任何仍要使用的判据必须按 §0 分好类别再写。

对象：给 MoE 分组 GEMM 加"原始 K-quant 块"表项（`ACE_DTYPE_Q4_K` 先行），
让权重在显存里保持 checkpoint 的原样块（0.5625 B/值）而不是展开成 int8
（1.125 B/值）。规范见 [WEIGHT_LAYOUT_SPEC.md](WEIGHT_LAYOUT_SPEC.md) §2、§7。

### 8.1 基线（同一天、同一批 trace，都是"每前向 ms"）

| 段 | ace 旧默认（v2，Q8_PACKED，已于 v1.43.0 删除） | Strata 实测（原始 K-quant 块） |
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

## 9. prefill 专家段的四条路径（2026-12-23 收敛为一条）

历史上并行过四条"跑一层 MoE 专家 FFN"的实现。下表是它们的身份与出处，逐条都能
用文件行与提交号核对。**结论：只保留一条 B（移植支 + Q4_K 数据面），其余三条
删除或冻结，冻结项没有任何默认可达的入口。**

| 路径 | 引入提交 | 内核函数 / 符号 | 派生自 | 实际读的权重格式与字节 | 现有引用点 |
|---|---|---|---|---|---|
| B 移植支（**唯一基线**） | `6b3d4e9` | `ace_moe_gemm_gu_body`（[moe_device.h](../src/moe_device.h) `/builtin_moe_gu_sw`） | 移植 Strata `i8b_kernel`（`engine/src/kernels/cuda/i8_expert.cuh:941`）：`I8B_BM=128` 行 tile、`I8B_KS=64` 值/stage、`I8_NT=256`、权重与激活各解一份进 LDS 双缓冲、4 行权重 ×16 entry、激活在 LDS 被整个 tile 共享 | 两个表项：Q8_PACKED int8 打包 + 旁路 float 缩放（1.125 B/值）；Q4_K 原始块 144 B/256 值（0.5625 B/值） | `engine_moe.c` 唯一分派 |
| v1.42 占用变体（已删除） | `6f08a88` | `ace_moe_gemm_gu2_body` / `builtin_moe_gu_sw2` | ace 自研：在移植支上把 tile 128→64 行、双缓冲→单缓冲、寄存器 tile 4×16→4×8 | Q8_PACKED 1.125 B/值 | 已删除（内核体、符号、句柄、注册、环境开关全部移除） |
| A 四段（基准侧，冻结） | 分组 GEMM `1f3c250`、int8 激活主体 `6b3d4e9` | `builtin_moe_gemm`（gate/up 各一次）+ `ace_llm_swiglu` + `ace_llm_quantize_q8` | 无（ace 自有分组 GEMM `ace_moe_gemm_q8_a8_body`） | Q8_PACKED 1.125 B/值；gate 与 up 各读一遍 | 只有 `QWEN4_PREFILL_GU=0` 显式打开，默认不走 |
| 库内四段（回退） | 同上 | 同 A，位于 `ace_moe_gu_stage` 的回退分支 | 同上 | 同上 | 只在融合内核返回 NOT_SUPPORTED（后端/形状不满足）时触发 |

B 的身份用一条命令输出：

```sh
ACE_BACKEND_DIR=build/lib ./build/bin/bench_qwen4_prefill HIP 4096 1 2>/dev/null | sed -n '5p'; git log -1 --format='引入提交 %h %s' 6b3d4e9
```

（第五行打印 `专家 GU=B 融合内核（builtin_moe_gu_sw/kq，128 行 tile）`、权重格式
与每层专家字节数；第二条给出内核的引入提交。）

**B 读的是不是 144 B 的 Q4_K 块？** 数据面补完之前不是：`builtin_moe_gu_sw` 取数
是 `const uint4* p = (const uint4*)(wrow + wo)` 加 `srow[...]` 的旁路 float 缩放，
即 int8 打包（1.125 B/值）；Strata 的 `i8b_kernel<12,·>` 取数是
`i8_load_bp<12>(wrowb + bi*144, ib, r)`（`i8_expert.cuh:1015`），块首 16 字节 +
128 字节 4 位码。所以此前"移植"只移植了**几何、发射配置与激活共享**，数据面是
ace 自己的 Q8_PACKED。v1.43.0 补上 Q4_K 表项后，B 才第一次直接读 144 B 块
（`ace_q4k_stage32`，[moe_device.h](../src/moe_device.h)），解码逐字段与
`i8_pack<12>`/`i8_convert<12>` 一致。

## 10. 分段分解（**跨类别，已作废，只留记录**：ace 列是微基准，Strata 列是端到端）

口径与限制（先读这一段，否则数字会被误用）：

- **测量点**：M 个 token 的一次 prefill 前向（不含 decode）。
- **ace 列**：本仓库 `bench_qwen4_prefill`，今日 MI50 32GB，`QWEN4_PREFILL_PROFILE=1`
  逐阶段同步求和；**权重是合成数据**，专家用 Q4_K 表项、投影/head 用 F16 稠密。
  形状来自 §3.1 的模型元数据（40 层、n_embd 2048、n_ff 512、E=256、top-8）。
- **Strata 列**：同日 `rocprofv3 --kernel-trace` 全量求和（§7.2），**真实
  `trunk40-UD-Q4_K_M.gguf`**，剔除 4 次外部停顿（§7.1）；tok/s 取同日实测
  `prefill_tps_median`（`bench/results/mi50-mtp-best-prefill.json`）。
- 两列**不是同一份权重、也不是同一套非专家实现**：ace 的投影是 F16 稠密（每层
  字节数比 Q4_K 大一倍，却仍更快，说明差在实现不在口径），Strata 的投影是
  Q4_K/IQ4_XS 逐层混格式直接解码。逐段对比只在专家两段上严格同义。
- 所有格子都是**全量求和**，没有采样外推；<10 ms 的条目在 §7.2 里标了"未入前
  40"，本表把那些行合进"其余"。

| 段 | ace 1K | Strata 1K | 倍数 | ace 4K | Strata 4K | 倍数 | ace 16K | Strata 16K | 倍数 |
|---|---|---|---|---|---|---|---|---|---|
| 投影 + 共享专家 | 262.1 | 319.3 | 0.82 | 806.6 | 987.9 | 0.82 | 3140.9 | 3709.7 | 0.85 |
| GDN | 55.7 | 65.4 | 0.85 | 220.7 | 248.5 | 0.89 | 907.2 | 974.6 | 0.93 |
| 注意力（含 KV） | 24.8 | 56.8 | 0.44 | 184.5 | 453.8 | 0.41 | 2543.2 | 2246.8 | 1.13 |
| 路由/norm/rope/combine/其余 | 17.5 | 106.6 | 0.16 | 49.2 | 250.4 | 0.20 | 136.4 | 1069.4 | 0.13 |
| **专家 GU** | 625.0 | 192.6 | **3.25** | 1406.9 | 480.8 | **2.93** | 5028.6 | 1682.1 | **2.99** |
| **专家 DOWN** | 216.8 | 75.8 | **2.86** | 385.8 | 335.2 | **1.15** | 1118.5 | 1378.9 | **0.81** |
| 合计 | 1187.7 | 816.5 | 1.45 | 3037.8 | 2756.6 | 1.10 | 12846.1 | 11061.5 | 1.16 |
| tok/s（实测） | 862.2 | 1131.9 | 0.76 | 1348.4 | 1458 | 0.92 | 1275.4 | 1513 | 0.84 |

（单位 ms/前向。ace 的"其余"= norm/actq/ropekv/resid/head；Strata 的"其余"=
§7.2 里未列进五段的那些内核行，两个"其余"不严格同义。）

**差距按贡献排序**（ace − Strata，正数=ace 更慢）：

| 排序 | 1K | 4K | 16K |
|---|---|---|---|
| 1 | 专家 GU **+432.4** | 专家 GU **+926.1** | 专家 GU **+3346.5** |
| 2 | 专家 DOWN +141.0 | 专家 DOWN +50.6 | 注意力 +296.4 |
| 3 | 注意力 −32.0（更快） | 投影 −269.3…−181.3（更快） | 专家 DOWN −260.4（更快） |
| 4 | 投影 −57.2（更快） | 其余 −201.2（更快） | 其余 −933.0（更快） |
| 净 | +371.2 | +281.2 | +1784.6 |

**专家内核与注意力的比重**（占各自总时长）：

| | ace 1K | Strata 1K | ace 4K | Strata 4K | ace 16K | Strata 16K |
|---|---|---|---|---|---|---|
| 专家 GU+DOWN | 70.9% | 32.9% | 59.0% | 29.6% | 47.8% | 27.7% |
| 注意力 | 2.1% | 7.0% | 6.1% | 16.5% | 19.8% | 20.3% |

**"只追平专家段"的上限**（其余段保持 ace 现测值）：

| | 现在 | 追平后 | 上限 tok/s | 对照 Strata |
|---|---|---|---|---|
| 1K | 1187.7 ms | 614.3 ms | 1667 | 1132 |
| 4K | 3037.8 ms | 2061.1 ms | 1987 | 1458 |
| 16K | 12846.1 ms | 9760.0 ms | 1679 | 1513 |

（16K 一行里 ace 的 DOWN 已经比 Strata 快 260.4 ms，按"取两边较好值"算。）

结论：整机差距几乎全部来自**专家 GU**（三个 shape 都是第 1 名，2.9~3.3 倍），
专家 DOWN 只在 1K 显著；注意力在 16K 才成为第二项（1.13 倍），1K/4K 反而比
Strata 快 2.4 倍。若只把专家两段追平，端到端就到 1679~1987 tok/s，比 Strata
的 1132~1513 快 11%~48%，所以"先追专家 GU"是唯一正确的下一步。

## 11. 权重重打包与 GGUF 的分层事实（2026-12-23 核对）

- **库内没有 GGUF 解析。** 全树 `grep -rn gguf` 命中 0 处（`src/`、`include/`、
  `tests/` 都没有）。§3.1 的张量形状是用 python 离线读 GGUF KV 段得到的，不是
  库行为。
- **库内没有 K-quant→int8 重打包。** 全树没有 pack/encode/反量化函数，只有
  `include/ace.h:357` 的格式名字表。int8 展开只出现在测试/基准：
  `tests/bench_qwen4_prefill.c:231` 的 `make_q8p()`（合成权重）与
  `tests/test_moe_ops.c` 里手工构造的 Q8/Q4_K 缓冲（对拍用）。
- **库对外接受的输入**：`(缓冲区, ace_dtype_t fmt)` + 形状。
  `ace_dtype_pack_info()`（`include/ace.h:303`）只描述 {块字节, 块值数}；
  `ace_builtin_moe_gemm` 与 `ace_moe_gu_stage` 都是"调用方给已经排好的字节"，
  引擎不认 GGUF、不做隐式转换。decode 侧本来就有原生块路径
  （`builtin_moe_gu_kq` + `AceQ4KFastDec`，`tests/test_gemv_q4k.c` 覆盖）。
- **因此"每层专家 22.7 MB"是 bench 侧口径**，不是库行为：它等于
  `3 × 256 × 512 × 2048 × 1.125 B / 40 层`（Q8_PACKED），Q4_K 表项下是 11.3 MB。
  真实模型是**逐层混格式**（Strata 的 trace 里同一段同时出现 `i8b_kernel<12>`
  Q4_K、`i8b_kernel<23>` IQ4_XS、`i8b_kernel<14>` Q6_K），每层专家字节数不是常数。
- **目标分层与现状的差（4 处）**：
  1. 块描述缺"对齐"字段——Q4_K 的取数是 `uint4` 读，要求块基址 16 字节对齐，
     API 没写，靠调用方自觉；
  2. `Q8_PACKED` 不是自洽的块格式——它要旁路 float 缩放张量（每 32 值一个），
     按目标分层应表达成"块 = 32 个码 + 1 个 float = 36 字节"；
  3. 能力表缺失——Q4_K 只有 HIP 的 prefill 专家内核认，其它后端返回
     `ACE_ERROR_INVALID` 而不是 `NOT_SUPPORTED`，"格式×后端"没有统一表达；
  4. 库内会改调用方的 tile 列表（`ace_moe_gu_stage` / `ace_moe_down_stage`
     按 128 行重排进调用方的 buffer），是隐式副作用，应改成库内自持或显式句柄。

## 12. 历史数字重新归属（2026-12-23，按 §0 的类别）

**作废（拿微基准与端到端比较得出的结论）：**

| 条目 | 位置 | 为什么作废 |
|---|---|---|
| "4K prefill 1694 tok/s 对 Strata 1458" | §6、§8.1、以及此前所有引用 | 左边是 ace 微基准（合成权重、F16 投影、Q8_PACKED 专家），右边是 Strata 端到端（真实模型、原始块）。同 shape 不同输入，倍数无意义 |
| §8.1 的整张对照表（moe_gu/moe_dn 三档倍数） | §8.1 | 同上：ace 列是微基准，Strata 列是端到端 trace |
| §10 整张表、"差距按贡献排序"、"专家与注意力占比"、"只追平专家段的上限 tok/s" | §10 | 同上。ace 侧没有端到端 harness，任何"整机差距"结论都不成立 |
| "Q4_K 让 moe_gu 从 585.7 掉到 ~300（带宽主导预期）" | §8.2 第 2 条 | 微基准实测反了：Q4_K 在同一内核上更慢（见下方"仍成立"），带宽主导的假设不成立 |
| 会话中"移植支 Q8 1K 528.3 / 16K 3580.3 ms"等 Q8_PACKED 展开布局的专家段数字 | 未入正文 | 布局是内部展开形态，不能代表模型；且已删掉该选项（bench 只用原始块） |

**仍成立（同一类别内部、或与类别无关的实现事实）：**

| 条目 | 类别 | 说明 |
|---|---|---|
| §4 的 kernel 级各表 | 微基准（暂停、无参照、不作为门槛；除 Q4_K 原始块外） | 同一工具、同一合成数据，纵向对比成立；不得当模型结论 |
| §6 的 1391→1693.6 | 微基准 | 同一内核新旧形状之间的差分（v2 已删除，数字只留作历史） |
| §7 的 Strata 逐内核行与分段合计 | 端到端 | 真实模型 trace 全量求和；只能与另一个端到端数字比较 |
| §9 的四条路径身份、B 的身份命令 | 实现事实 | 与测量类别无关 |
| §11 的 GGUF/重打包分层事实 | 实现事实 | 同上 |
| **同一内核、同一 shape 下 Q4_K 原始块比 Q8_PACKED 更慢**（4K：moe_gu 1081.6→1406.4 ms、moe_dn 489.2→385.1 ms；64 行形态 678.1→1101.5 ms） | 微基准 | 这是同一类别内的 A/B，成立。结论：Q4_K 的数据面已补完，**但在这套内核上不划算**，收益方向要另找（见 §13） |
| 内核的资源事实：`builtin_moe_gu_sw_f16` = 151 VGPR + 336 B/lane scratch（HEAD 与本次一致），`builtin_moe_gu_kq_f16` = 181 VGPR + 272 B scratch | 实现事实 | `hipcc -Rpass-analysis=kernel-resource-usage` 导出；Strata 的 `i8b_kernel` 是 180 VGPR、无 spill（其源码注释 `I8_BLK_UNROLL 1` 记录过同一坑） |

## 13. 下一步（按 §0 的类别各做一件）

1. **端到端 harness**：本仓库没有。要回答"模型在这个库上多快"，必须先有读原始
   GGUF 块 + 真实路由的 runner（归上层，见 §11 的目标分层）；在那之前不写任何
   整机结论。
2. **微基准内部**：只追平专家段已经没有意义（§8.1 作废），但同一个内核上
   "Q4_K 更慢"是可复现的事实，且 `builtin_moe_gu_sw` 带着 336 B/lane 的 spill
   跑——这与 Strata 的 180 VGPR 无 spill 不是同一份实现。下一步在这个内核上
   消除 spill（属"移植补完"），仍然只在微基准类别里报数。

### 9.1 移植是否已等价（2026-12-23，v1.44.0 的寄存器收敛之后）

`builtin_moe_gu_sw`（B 的 Q8_PACKED 表项）与 `builtin_moe_gu_kq`（Q4_K 表项）在
这一轮之前各带 336 B/lane 与 272 B/lane 的 scratch 溢出，而 Strata 的
`i8b_kernel` 是 180 VGPR、零溢出。根因有两处，都在 `src/moe_device.h`：

1. epilogue 里 `for (int half = 0; half < 2; half++)` 带 `#pragma unroll 1`，于是
   `acc[j][half]` 变成运行期下标，**整个 64 个 float 的累加器被赶到 scratch**；
   改成展开 + 常量下标即可（`acc[j][0]` / `acc[j][1]`）。
2. `uint4 wraw[2]` / `uint4 araw[2]` 被 Q4_K 的解码函数按引用写入（`uint4 (&)[2]`），
   数组一旦被取地址就落到 scratch；改成两个独立 `uint4` 并让解码函数收两个引用，
   剩余溢出清零。

资源前后对照（`hipcc --genco -Rpass-analysis=kernel-resource-usage`，gfx906）：

| 内核 | 改动前 | 改动后 | Strata `i8b_kernel` |
|---|---|---|---|
| `builtin_moe_gu_sw_f16`（Q8_PACKED） | 151 VGPR / **336 B spill** | **166 VGPR / 0 B** | 180 VGPR / 0 B |
| `builtin_moe_gu_kq_f16`（Q4_K） | 181 VGPR / **272 B spill** | **183 VGPR / 0 B** | 180 VGPR / 0 B |
| `builtin_moe_gemm_kq_f16`（down） | 183 VGPR / 0 B | 183 VGPR / 0 B | 188 VGPR / 0 B |

指令配比（每个 entry × 每个权重行 × 每个 32 值子块）：

| 格式 | dp4a | 整数缩放 | float fma | 合计 |
|---|---|---|---|---|
| Q8_PACKED（FMT=0） | 8 | 0 | 1 | 9 |
| Q4_K（FMT=1，本仓库） | 8 | 1（`__mul24` ×sc） | 2（d·sc·Σqa、min 项） | 11 |
| Strata `i8b_kernel<12,·>` | 8 | 1（`__mul24(s1,rc.y)+__mul24(s0,rc.x)`） | 2 | 11 |

**结论（只说能说的）：形态与资源已等价**——同一份 144 B 块逐字段解码、128 行
tile、256 线程、K 64 值一个 stage 双缓冲、激活在 LDS 里被整个 tile 共享、LDS
53248 B（Strata 53776 B，差的是它的解码表与源行表）、指令配比相同、VGPR 同量级
且零溢出。**性能上还不能下等价结论**：4K 的 `moe_gu`（L0，Q4_K 表项）从 1406.9
降到 1245.0 ms（-11.5%，1K -9.2%、16K -16.2%），但同类别里没有 Strata 的对照
数字（Strata 的 480.8 ms 是端到端 trace 的和，属 L2，不能比），所以"等价"目前
只覆盖形态/资源，不覆盖速度。

另记一条回归：`moe_down` 4K 从 385.8 升到 403.7 ms（+4.6%，三档一致），来自
暂存数组拆成独立变量后的寄存器分配变化，量级在 5% 内，留作下一轮的条目。

### 9.2 同类别归一（4K，Q4_K 表项，2026-12-23）

归一所需的计数不是估算，是 bench 每层累计出来的（`-- 归一` 段，40 层全量）：

| 量 | 值 | 来源 |
|---|---|---|
| gate/up 发射次数 | 40（每层 1 次） | `bench_qwen4_prefill` 的 `-- 归一` 段 |
| gate/up tile 数 | 15360（每层 384，128 行/tile） | 同上（由 `offsets` 全量累加） |
| 特征 tile（grid.y） | 8（每个 64 列，gate 64 + up 64） | `IFF/64` |
| gate/up block 数 | 122880 | 15360 × 8 |
| down tile 数 | 15360（同一份 128 entry 的 tile 列表） | 同上 |
| down 特征 tile | 16（每个 128 列，NW=2048） | `NW/128` |
| down block 数 | 245760 | 15360 × 16 |

由 `moe_gu` = 1243 ms、`moe_down` = 405 ms 折出：

```
gate/up : 每发射 1243 / 40      = 31.08 ms
          每 tile 1243 / 15360  = 0.0809 ms
          每 block 1243e3 / 122880 = 10.117 us          （总量/块数，已对 60 CU 平均）
          每 CU 墙上 = 10.117 us × 60 = 607 us
          每 block 权重字节 = 128 行 × 1152 B = 147456 B（Q4_K，K=2048）
down    : 每 tile 405 / 15360   = 0.0262 ms
          每 block 405e3 / 245760 = 1.640 us
```

### 9.3 与 Strata 同类别数字的对比（口径先说清）

Strata 侧能拿到的只有 §7.2 的"每发射耗时 / 发射次数"：

| Strata 内核 | 覆盖段 | 4K 总耗时 | 发射次数 | 每发射 |
|---|---|---|---|---|
| `i8b_kernel<12,true>` | Q4_K gate/up | 250.4 ms | 168 | 1.490 ms |
| `i8b_kernel<13,false>` | Q4_K down | 244.6 ms | 246 | 0.994 ms |
| `i8b_kernel<14,false>` | Q6_K down | 67.7 ms | 51 | 1.327 ms |
| `i8b_kernel<23,true>` | IQ4_XS gate/up | 95.3 ms | 78 | 1.222 ms |

**这两组不能直接相除。** ace 的一次发射是"一层 × 全部门/上特征 × 全部 tile"；Strata
的一次发射是"某一层、某一格式、某一段"，而 4K 下它 40 层共 168 次 gate/up 发射
（≈4.2 次/层），意味着每次发射覆盖的 tile 数远小于 384。**Strata 每次发射的 tile
数与 grid.x 具体值未取得**（§7.2 只记了 `(tiles,8)` 的符号形式，原始 trace 已不在
盘上，`.rocprofv3` 为空），所以"每发射"这一层的比率不成立，不做除法。

能成立的只有"每层每前向"这一层，且右侧必须标明来自 L2（端到端 trace）：

```
ace    gate/up 每层每前向 = 31.08 ms（Q4_K 表项，1 次发射/层）
Strata gate/up 每层每前向 = 480.8 ms / 40 = 12.02 ms（§7.2 分段合计，L2）
                                                        -> 2.59×
ace    down    每层每前向 = 405 / 40 = 10.13 ms
Strata down    每层每前向 = 335.2 / 40 = 8.38 ms        -> 1.21×
```

### 9.4 逐项核对剩余差异（能算的算，算不出的标未取得）

| 项 | ace | Strata `i8b_kernel` | 结论 |
|---|---|---|---|
| 动态 LDS | 53248 B | 53776 B（多 528 B：解码表 + 源行表） | 两者都 > 32 KiB，都不构成限制 |
| 每 CU 驻留块数（LDS 限） | 1 | 1 | 相同 |
| 每 CU 驻留块数（VGPR 限） | 166 × 256 = 42496 VGPR，也是 1 | 180 × 256 = 46080，也是 1 | 相同 |
| KS 双缓冲 | 计算 st 时用寄存器预取 st+1，`__syncthreads` 每 stage 一次 | 同（`load_w/load_a(st+1)` 后再 `store_*`、`__syncthreads`） | 相同 |
| 每 stage 的 dp4a 条数/线程 | 2 blk × 16 entry × 4 行 × 8 = **1024**，另加激活码和 8 | 同结构：2 × 16 × 4 × 8 = **1024**（其 `i8_two_scales` 分支也是 8 条/行） | 相同 |
| 每 stage 的 ds_read 条数/线程 | 2 × (4 行 × 2 + 4 条记录 + 16 entry × (2 激活 + 2 标量)) = **152** | 同结构 = **152** | 相同 |
| epilogue | SwiGLU + 32 lane 蝶形 + 每 (entry, half) 一次 1 B 码写 + lane0 写 1 个 float | SwiGLU + 同蝶形 + 写 36 B 的 q8_1 块 | 等价 |
| **权重重读倍数** | 每层 tile 384 × 128 行 × 8 特征 tile = 393216 行读，最小需 262144 → **1.50×**（tile 平均 85 行/128，利用率 66%） | tile 内行数利用率 / 每层 tile 数 **未取得** | ace 侧量得出 1.5× 的重读，是剩余差异里唯一被量出来的项 |
| 单块 MAC | 128 entry × 128 权重行 × 2048 = 33.55M MAC/block | 同形态（若其 tile 也是 128 行） | 相同形态 |
| 端到端可达带宽 | 122880 block × 147456 B / 1.243 s = **14.6 GB/s** | 未取得 | ace 侧这个数字说明瓶颈不在 HBM（远低于卡的可达带宽），而在内核本身 |

### 9.5 `moe_down` +4.6% 的回归：查清了，未修

- **不是噪声**：profile 模式连跑 3 次，`moe_down` = 406.1 / 405.9 / 406.5 ms（散度
  0.15%），回归前是 385.8 ms，即真实 +5.2%。
- **不是工作量变化**：down 的 tile 数、block 数与回归前相同（15360 tile × 16）。
- **不是资源变化**：`builtin_moe_gemm_kq_f16` 回归前后都是 183 VGPR / 0 B spill。
- 唯一相关的改动是 down 与 gate/up 共用的 Q4_K 取块函数 `ace_q4k_stage32` 的签名
  （`uint4 (&)[2]` → 两个 `uint4&`）。资源相同而耗时升 5%，只能解释为寄存器分配/
  指令调度变化，**没有找到一行修法**；要修得给 down 单独恢复数组写法（约 10 行），
  本轮不做，记录在此。

### 9.6 packed prefill 的 tile 行数 8 → 128：量过了，不快，保持 8 行

问题：packed（`ACE_DTYPE_Q8_PACKED`）prefill 的专家段用 8 行 tile
（`ace_moe_gemm_i8_body` 的 `TM_MAX = 8`）。每专家 128 行时同一份权重被读 16 次
（4K、每专家 256 行时 32–33 次）。把 tile 提到 128 行能不能把重读降到 1 次？

量法：gfx906（MI50），同一构建，每次 3 次取中位；形状 E=128、top-8、T=4096、
H=2048、I=512、F16；权重 151 MB/GEMM（Q8_PACKED 码 + 每 32 值一个缩放）。

| 对象 | 8 行 tile | 128 行 tile | 结果 |
| --- | --- | --- | --- |
| down GEMM 单独（`builtin_moe_gemm`） | 11.145 ms（33 倍重读 = 445 GB/s） | 14.197 ms（同样 33 倍 = 350 GB/s） | 128 行慢 27% |
| 整条 `ace_llm_moe_ffn_i8` | 43.504 ms | 57.223 ms | 128 行慢 32% |

判读：如果 128 行 tile 真把重读降到 1 倍，down 应该约 151 MB / 445 GB/s ≈ 0.34 ms；
实测 14.2 ms，说明重读没变。代码里对得上：`ace_moe_gemm_i8_body` 的权重取数在
`for (tb = row0; tb < row_end; tb += TM_MAX)` 内部，tile 行数变大只是让这个循环
多转几圈，每 8 行照样重读一遍权重；tile 数却从 4096 掉到 256，并行度同时下降。

对照（同一形状，packed 的 gate/up）：

| 做法 | 三次（ms） | 带宽 |
| --- | --- | --- |
| 两次分组 GEMM，8 行 tile | 25.898 / 25.152 / 25.163，中位 25.404 | 重读流量 390.8 GB/s（33 倍） |
| 融合 gate/up（`builtin_moe_gu_sw`，128 行 tile，权重进 LDS） | 8.909 / 8.928 / 8.919，中位 8.918 | 权重只读一遍（33.9 GB/s），15.4 TFLOPS |

结论：packed 的 down 在 8 行几何下已经是 445 GB/s 的重读流量，**128 行 tile 不改这个
流量、只会更慢，因此保持 8 行几何**（判据是"三次中位退化 ≤1% 才留"，实测 +27%，不留）。
要拿 down 的余量（按 gate/up 的 15.4 TFLOPS 折算，下界约 4.5 ms），得把 `gu_sw` 那套
"一个 block 覆盖 128 行、权重按 K 分块进 LDS 只读一次"的结构移植到 down，那是新内核体，
不是改 tile 参数；另开一项。`ace_llm_moe_ffn_i8` 目前不走融合 gate/up（只有
`ace_moe_gu_stage` 走），换成融合路径会改这条 API 的数值（激活要量化成 int8），
需要 opt-in，本轮不动。

### 9.7 packed 的 down 换成 128 行 staging：−45.5%，重读从 33 倍降到 2 倍

§9.6 的下一步已做：`ace_moe_gemm_dn_body` 本来就有 FMT=0（打包 int8、缩放外置）
的特化，只是没有 128 行 tile 的符号。新增 `builtin_moe_gemm_t128_ext_<dt>`（名字只
表达形状 t128 + 策略 ext，不带格式词），在 `builtin_moe_gemm` 的 packed 分支里按
"`afmt=INT8` 且 `TM>8` 且 `K%64==0`、`N%128==0`、`TM<=128`" 路由；`TM<=8` 与
`afmt=T` 的调用（decode、`ace_llm_moe_ffn_i8`）仍走旧内核，数值逐位不变。

形状同 §9.6（E=128、top-8、T=4096、H=2048、I=512、F16、`afmt=INT8`），三次取中位：

| down 单段 | 三次（ms） | 中位 | 权重流量 | 实际带宽 |
| --- | --- | --- | --- | --- |
| 旧内核，TM=8 | 11.150 / 11.151 / 11.151 | 11.151 | 4096 tile × 1 MB ≈ 5.0 GB（33 倍） | 448 GB/s |
| 旧内核，TM=128 | 14.150 / 14.187 / 14.232 | 14.190 | 同样 33 倍（每 8 行重读） | 350 GB/s |
| 新内核，TM=128 | 6.063 / 6.050 / 6.112 | **6.075（−45.5%）** | 256 tile × 1 MB ≈ 0.30 GB（2 倍） | 49 GB/s（不再是瓶颈） |

判读：重读从 33 倍降到 2 倍（每专家 256 行 ÷ TM=128），权重流量 5.0 GB → 0.30 GB，
带宽从 448 GB/s 掉到 49 GB/s，说明**这一档已经算力受限**：68.7 GFLOP / 6.075 ms =
11.3 TFLOPS（gate/up 的融合内核同形状是 15.4 TFLOPS，下界约 4.5 ms，还剩 1.35×）。

其它口径：LDS 53248 B（与 `builtin_moe_gu_sw`、t128 同额）→ gfx906 每 CU 仍是 1 个
block，占用没有因为这次改动再降一档；`ace_llm_moe_ffn_i8`（`afmt=T`、TM=8）三次中位
43.935 / 44.219 / 44.741 ms，与改动前的 43.504 ms 同在一个噪声带内，且它走的内核与
发射参数一行未变。Q4_K 的 down（t128）代码零改动。

### 9.8 128 行 tile 的 prefill 补上 Q5_K：一个符号、stage 粒度分派（2026-12-23，v1.47.0）

**做了什么**：`builtin_moe_gemm_t128_<dt>`（down）与 `builtin_moe_gu_sw_aff_<dt>`
（gate/up）此前只实现 Q4_K（144 B / 256 值）。这次让同一个符号也吃 Q5_K
（176 B / 256 值），**不为新格式复制内核、也不加注册名**：tile 循环、LDS 布局、
epilogue 一份，只在 stage 粒度（每 64 个 K 值一次）按运行期参数 `fmt` 选一个解码
原语（`ace_kq_stage32` → `ace_q4k_stage32` / `ace_q5k_stage32`）。

依据是 Q5_K 的块布局与 Q4_K 同构（`AceQ5KFastDec` 早已按这一套读 decode）：

| 字节 | 内容 | 与 Q4_K 的关系 |
| --- | --- | --- |
| 0..3 | d(fp16) \| dmin(fp16) | 逐字节相同 |
| 4..15 | 12 B 的 6 位 sc/mn | 逐字节相同（同一套打包） |
| 16..47 | qh：每元素一位高位，位号 `2*(s>>1)+(s&1)`，字节号 = 子块内下标 | Q5_K 独有 |
| 48..175 | qs：每字节两个 4 位码 | 排列与 Q4_K 的 qs（16..143）相同 |

所以两个原语产出同一形态（8 个 dword 的 0..31 码 + `sc` 整数 + `d` + `−dmin·m`），
内层 dp4a 循环与 epilogue 一个字都不用改。down 的 ABI 里没有 `wblk_bytes`，块字节数
在设备端按 `fmt` 取常量（144 / 176），host 侧 `hip_moe_aff_blk_bytes` 用唯一表
`ace_dtype_pack_info` 核对一遍：表若漂移就返回 NOT_SUPPORTED，不会按错的步长静默
读错。

**判据与结果**（MI50 32GB / gfx906 60 CU，`build/` 同一份构建；down 的 shape 同
§9.6/§9.7：E=128、top-8、T=4096、H=2048、I=512、F16、`afmt=INT8`、TM=128；
每次进程跑三次取中位，再取三次进程的中位）：

| 项目 | 改前 | 改后 | 判据 |
| --- | --- | --- | --- |
| down（Q4_K）单段三次中位 | 7.661 / 7.556 / 7.606 ms → **7.606** | 7.555 / 7.635 / 7.689 ms → **7.635**（+0.4%） | ≤2% ✅（另一次改后 7.586，−0.3%，都在噪声带内） |
| `builtin_moe_gemm_t128_f16` 资源 | 183 VGPR / 0 B spill | **182 VGPR / 0 B spill** | 0 B spill ✅ |
| `builtin_moe_gu_sw_aff_f16` 资源 | 182 VGPR / 0 B spill | **182 VGPR / 0 B spill** | 0 B spill ✅ |
| Q4_K 输出指纹（FNV-1a） | down 小形状 `9fdbe367162c9506`、gate/up `10d8826533233e50`、down 大形状 `0f2053016bde2409` | **三个都逐位不变** | 逐字节不变 ✅ |
| Q5_K 同形状 down | — | 7.673 / 7.748 / 7.695 ms → **7.695**（权重 96 MB，68.7 GFLOP → 8.9 TFLOPS） | 跑通并记录 ✅ |

资源数字用 `hipcc --genco -Rpass-analysis=kernel-resource-usage` 导出（与
`builtin_moe_gu_sw_f16` 的 166 VGPR 同量级，LDS 53248 B 不变，占用没变）。

**正确性**（`tests/test_moe_ops.c`，HIP 上全绿；其它后端没有这一项能力时 SKIP）：

1. `moe_gemm Q4_K/Q5_K 原始块 vs CPU 反量化参考`：按 GGUF 布局造块（Q5_K 的 qh 填满
   8 个高位面），CPU 参考逐元素对拍，容差 `2e-2 + 2e-3·|ref|`；同时要求与该矩阵
   重打包成 Q8_PACKED 的结果**不逐位相等**（否则说明表项没生效）。
2. `moe_gemm 块格式护栏`：格式清单从 `ace_dtype_pack_info(...).elems == 256` 枚举，
   每种格式按它自己的块字节数造权重与参考；后端接受就必须对上 CPU 参考，没有参考
   就失败（这次就是它先报出"接受了 q5_k 但没有参考"）。
3. `moe Q5_K/Q4_K 镜像（qh 全零）逐位等价`：把 Q4_K 块搬到 Q5_K 的对应位置、qh 置零，
   两种格式解码出的码与标量完全相同 → down 与 gate/up 两条路的输出必须**逐位相等**。
   gate/up 没有逐元素参考（它的输出是 SwiGLU 之后再量化一次），这一条给它零容差护栏。
   做了变异核对：把 stage 分派强制回 Q4_K 解码，L1 对拍、护栏、镜像三条同时失败。

**没做的**：Q6_K（210 B / 256 值，2 字节对齐，`ql/qh` 要按 16 位拼字读）仍未实现，
`hip_moe_aff_covered` 不含它，路由返回 NOT_SUPPORTED；IQ4_XS 同理。Q5_K 的
decode（`builtin_moe_*_kq`）走的是既有的 `AceQ5KFastDec` 实例化，本次未动。



