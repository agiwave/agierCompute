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

### 3.3 由两处推出 shape 集合（含覆盖的边界）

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
