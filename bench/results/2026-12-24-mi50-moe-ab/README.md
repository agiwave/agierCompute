# 2026-12-24 MI50：与 Strata 同 prompt 的 MoE 段对比（P1 素材）

目的：给「同 prompt、同路由、同字节」的 MoE 段对比准备 Strata 侧的参照——固定
prompt 的 token id、Strata 在同 prompt 上贪心生成的 64 个 token、以及（待补）每层
每 token 的 top-8 专家选择。**这不是模型质量或端到端性能结论**，只是一次跑通的
固定工况与参照数据。

## 设备与版本

- 卡：Radeon Instinct MI50 32GB（gfx906，ROCm 下 60 CU）。
- Strata 引擎：`/home/bing/Strata-gfx906/build-906-merged/strata`（2026-12-19 构建）。
- 权重（原样，不 repack、不转格式）：`trunk40-UD-Q4_K_M.gguf`、专家 pack
  `pack-trunk40`、PLE 分片 `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`、
  `expert-profile-40x256.bin`，均在 `/home/bing/文档/Strata/Models/qwen4-35b-a3b/`。
- ace 侧：本仓库提交 `695b8b0`（口径修正）之后的工作树。

## 固定 prompt 怎么来的

`prompt_text.txt` 是 2688 个字符的确定文本（一行引导语 + 重复的 JS 片段，
与 Strata `bench/prefill_ab.py` 的造 prompt 方式一致，但没有随机 nonce）：

```
Describe this code in one paragraph.
export function rule(i) { return i === 0 ? 1 : i - 1; }
...（重复到 2688 字符）
```

分词用模型自己的分词器（Strata 仓库里的实现），**不是**另写一套：

```sh
cd /home/bing/Strata-gfx906/terminal/tools
/home/bing/Strata-gfx906/.venv-strata/bin/python -c "
import sys; sys.path.insert(0,'.')
import strata_tokenizer as ST
tok = ST.Tokenizer.from_gguf('/home/bing/文档/Strata/Models/qwen4-35b-a3b/trunk40-UD-Q4_K_M.gguf')
text = open('/tmp/p1/prompt_text.txt').read()
ids = tok.encode(text, parse_special=True)
print(len(ids)); open('/tmp/p1/prompt_text_ids.txt','w').write(' '.join(map(str,ids))+'\n')
"
```

结果 **1045 个 token**，与 Strata 那份 1024 组基线（1045/1047）同量级；`prompt_text_ids.txt`
就是这 1045 个 id。注意 `python3`（3.14）装不了分词器依赖的 `regex`，必须用
Strata 自带的 `.venv-strata`。

## 引擎怎么跑的（generate 模式，贪心，64 新 token）

```sh
cd /home/bing/Strata-gfx906
M=/home/bing/文档/Strata/Models/qwen4-35b-a3b
./build-906-merged/strata --gpu 0 \
  --pack $M/pack-trunk40 --native $M/trunk40-UD-Q4_K_M.gguf \
  --native-dense-gguf $M/trunk40-UD-Q4_K_M.gguf \
  --ple-gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --expert-profile $M/expert-profile-40x256.bin \
  --expert-cache auto --vram-reserve-mib 512 --max-context 262144 --kv int8 \
  --spec 2 --prefill 8192 \
  --tokens-file /tmp/p1/prompt_text_ids.txt --greedy --max-new 64
```

（这个构建的入口不要写 `generate` 子命令，直接给参数；多写一个 `generate` 会被
当成未知参数拒绝。）

### 读数（本机，一次运行）

| 项 | 数 |
| --- | --- |
| prompt | 1045 token（引擎回显与本目录的 `prompt_text_ids.txt` 逐项相同） |
| prefill | 1044 token / 837.9 ms → **1246.0 tok/s**（TTFT 1134.7 ms） |
| decode | 64 token / 411.6 ms → **155.5 tok/s**（`--spec 2`，即 2-token 验证窗） |
| 输出 token | `gen_ref_ids.json` 里的 `output_ids`（贪心，可逐项复现） |

## 已知限制（会直接影响对比口径，必须跟着数字一起引用）

1. **拿不到"关闭投机"的 Strata decode**：这个 IQ pack 强制 `--spec T (T >= 2)`。
   不是命令行解析层的限制，是代码里的硬条件：`engine/src/program/generate.cpp:6994`
   的 `if (o.native_preset.empty() || o.spec < 2 || ...)` 直接 `return 2`。
   `--spec 0` 与 `--spec 1` 都试过，都在
   `strata generate: .../pack-trunk40 is a native (IQ) pack: it needs --native
   SHARD1, --spec T (T >= 2) and --prefill CHUNK` 处退 2，原文见
   `spec0_refused_err.txt` / `spec1_refused_err.txt`。`--no-spec` 之类没有这个开关。
   所以上面 155.5 tok/s 是验证窗的每 token 墙钟，不是纯逐 token decode；要"无投机"
   只能换非 native 的 pack（本项目这一轮不做）。
2. **1024 组那份基线（74.9 / 76.2 / 79.8 tok/s）也带投机**：同日引擎日志里同三条
   计速行都写着 `drafts accepted 2 of 6` / `2 of 4` / `2 of 6`。`71.6 tok/s` 那条是
   另一次短跑（65-token prompt、192 generated、`drafts accepted 4 of 16`）。因此
   任何"我们 vs Strata 的 decode"都必须写明两边各自的投机状态，否则不成立。
3. **routing trace 只覆盖 decode 位置**：`--dump-routing` 的记录是专家池
   （`drive_pool` / `drive_pool_multi_impl`，`engine/src/program/generate.cpp:1945`
   与 `:2009`）写出来的，prompt 路径把非驻留专家交给 `prefill.cpp` 的 CPU share，
   不经过这两个函数，所以 **prefill 的 token 一条记录也没有**。取法见下节。
4. prefill 837.9 ms 含 PLE 查表与专家经主机 arena 上卡（PLE 10.7 GiB 在 RAM、专家
   arena 18.77 GiB 在 RAM），**不含**权重加载与分词；ace 侧的对应数目前还不含 PLE。

## routing trace：`routing.bin`（decode 每层每 token 的 top-8）

### 为什么必须改一个参数才拿得到

满驻留（`--expert-cache auto`，10240 slots = 全部 40×256 个专家都在 VRAM）时，
命中端点直接在 GPU 上算完一层，**根本不叫专家池**，于是 `--dump-routing` 写出 0 条
（第一次就是这么失败的：`routing dumped ... (0 records)`）。把缓存降到装不下全部
专家（本例 `--expert-cache 256`，引擎自己定到 300 slots）之后，每个 token 的每一层
都要向池子要专家，记录才出现。缓存大小只影响"专家在哪儿算"，不影响路由本身。

### 命令（与上面那次读数只差 `--expert-cache` 和 `--dump-routing`）

```sh
cd /home/bing/Strata-gfx906
M=/home/bing/文档/Strata/Models/qwen4-35b-a3b
./build-906-merged/strata --gpu 0 \
  --pack $M/pack-trunk40 --native $M/trunk40-UD-Q4_K_M.gguf \
  --native-dense-gguf $M/trunk40-UD-Q4_K_M.gguf \
  --ple-gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --expert-profile $M/expert-profile-40x256.bin \
  --expert-cache 256 --vram-reserve-mib 512 --max-context 262144 --kv int8 \
  --spec 2 --prefill 8192 --dump-routing routing.bin \
  --tokens-file .../prompt_text_ids.txt --greedy --max-new 64
```

日志：`route_stdout.txt`、`route_stderr.txt`。这一次的读数：prefill 1044 token /
3995.3 ms（261.3 tok/s）、decode 64 token / 1025.6 ms（62.4 tok/s）——比满驻留那次
慢得多，因为专家要过 PCIe，**这两个数不是性能参照，只有 trace 是产出**。

### 记录格式与解析

每条 = `int32 layer, int32 k, k×int32 ids, k×float32 weights`（`k=8`）。decode 的
记录权重全 0（池子把权重融进 kernel 了），**0 表示单位权重，不是"没有专家"**。

```sh
python3 parse_routing.py routing.bin     # -> routing_positions.txt, routing_summary.json
```

- `routing.bin`：195840 B = 2720 条 = 68 个位置 × 40 层。
- `routing_positions.txt`：每行 `位置 层 e0..e7`，给 C 测具（`fscanf` 直接用）。
- `routing_summary.json`：20 个验证窗、窗内位置数 `[1,1,1,3,2,4×15]`。
- 68 个位置 = 64 个已提交 token + 4 个被拒绝的草稿位置（`drafts accepted 44 of 48`）。
  位置号不等于 token 号；P2 把每个位置当作"一次 T=1 的 MoE 前向"来做。
- 68×40×8 个路由里出现了 256 个专家中的全部 256 个。

### 这一份 trace 的成色

同一次运行的 64 个输出 token 与满驻留那次（`gen_ref_ids.json`）**逐项相同**，所以
trace 里的 hidden state 序列就是参考生成的那个序列，不是另一条分支。但严格说，
专家由 CPU 算还是 GPU 算会使 hidden state 有极小差异；本文只声称"输出 token 相同"，
不声称"逐位相同"。

## 真实 GGUF 的专家张量表（P2 的输入）

`trunk40-UD-Q4_K_M.gguf` 的 tensor 表（只读解析表头，未改文件）：

- 40 层 × 3 个路由专家张量 = **120 个**：`blk.N.ffn_gate_exps.weight`、
  `ffn_up_exps.weight`（形状 `[2048, 512, 256]`）、`ffn_down_exps.weight`
  （`[512, 2048, 256]`），dims 按 GGML 顺序即"行内 2048 个值 × 512 行 × 256 个专家"。
- 类型分布：**Q4_K 48、Q5_K 48、Q6_K 8、IQ4_XS 16**（共 120）。
  注意这与 C6 时按"48/49/8/16（121 个）"归一出的 48/49/8/15 **不同**；真实表是
  48/48/8/16。C6 的差异在 `bpe` 上折算约 0.13%，P2 直接用真实逐张量表，不再估算。
- 另有每层 12 个 ffn 相关张量共 480 个，其中 `*_shexp`（共享专家）与
  `ffn_gate_inp`（路由门）不是路由专家，P2 不读它们。

## P2：按同一路由、同一份真实 GGUF 专家张量跑我们的 MoE 段

测具：`tests/bench_moe_gguf.c`（新文件，只调用既有入口，库内路径一行未改；详细口径与
发现写在 `docs/KERNEL_BENCH.md` §9.13）。

```sh
# 本机：MI50 32GB / gfx906 60 CU，HIP，权重全驻留显存（rocm-smi 峰值 20.56 GB）
MOE_GGUF="/home/bing/文档/Strata/Models/qwen4-35b-a3b/trunk40-UD-Q4_K_M.gguf" \
MOE_ROUTING=bench/results/2026-12-24-mi50-moe-ab/routing_positions.txt \
  build/bin/bench_moe_gguf HIP both 1044        # prefill M=1044 再逐位置 decode
  build/bin/bench_moe_gguf HIP decode           # 只 decode（工作区按 M=1，cap 更小）
```

权重按 GGUF 的 tensor 表逐张 `mmap` 只读上传：**Q4_K 48 / Q5_K 48 / Q6_K 8 /
IQ4_XS 16，共 120 个张量 / 20.149 GB**（与上面那张表一致）。

| 工况 | 墙钟 | 物理权重字节 | GB/s | 折算 tok/s |
| --- | --- | --- | --- | --- |
| prefill M=1044（3 次中位） | 598.2 ms | 20.149 GB | 33.7 | 1745.6 |
| decode T=1（68 个位置中位） | 12.98 ms/位置 | 0.6297 GB/位置 | 48.5 | 77.0 |

**修正记录（2026-12-24）**：先前写在这张表里的 818.4 ms / 24.6 GB/s（decode
119.27 ms / 5.3 GB/s）**作废**。原因是测具缺陷：`ace_moe_gu_stage` 会把 tile 列表按
128 行重排，而 down 段当时仍按 `TM=16` 理解同一份列表，每个 tile 只算头 16 行，
其余 15/16 的行没算（同构建连跑两次输出有 51% 元素不同并出现 inf）。测具固定
`TM=128` 后的真实基线是 **623.6 ms / 32.3 GB/s**，再叠加"死 tile 提前返回"才是
上表的 598.2 / 33.7（decode 从 117.13 ms 降到 12.98 ms）。细节见
`docs/KERNEL_BENCH.md` §9.14。

日志：`moe_gguf_both_stdout.txt` / `moe_gguf_both_stderr.txt`（prefill + decode）、
`moe_gguf_decode_stdout.txt`（只 decode）。

### 与 Strata 并列（**不可相减**，理由在下面）

| | Strata（端到端整模型） | ace（只有 MoE 段） |
| --- | --- | --- |
| prefill | 1044 token / 837.9 ms → 1246.0 tok/s | 1044 token / 598.2 ms |
| 专家权重 | 18.77 GiB ≈ 20.16 GB 在 VRAM | 20.149 GB 在 VRAM |
| **MoE 单段有效带宽** | **58.4 GB/s**（345 ms／专家 GEMM 本身 69.5） | **33.7 GB/s** |
| decode | 64 token / 411.6 ms → 155.5 tok/s（带投机） | 12.98 ms/位置（T=1） |

1. **MoE 对 MoE 差 1.7 倍**（33.7 对 58.4 GB/s）。之前拿 Strata 整模型的 24.1 GB/s
   当参照是错的：它那 862 ms 里 MoE 只占 40%（实测分阶段见表下）。
2. **两列不能相减**：Strata 是整模型，我们是 MoE 段；端到端我们缺的是**注意力
   337 ms 和 hc 141 ms**，而 **PLE 只有 4 ms（0.5%）**——把 PLE 当大头是误判。
3. Strata 分阶段实测（`STRATA_PREFILL_TIMING=1`，862 ms）：MoE 345（40.0%）、
   注意力 337（39.1%）、hc 141（16.4%）、embed 36（4.2%）、PLE 4（0.5%）。
4. 门槛：MoE 段 ≤ 345 ms 才算不退化，290 ms 是拉伸目标；现状 598.2 ms。

### decode 从 117 ms 降到 12.98 ms 的原因

- 修的是 `cap` 里的死 tile：`cap` 是 grid 维度，tile 数常小于 `cap`，原来 `nv==0`
  的块照样把 128 行 × K 的 stage 循环跑完。现在 `nv <= 0` 整块返回（块内一致、
  在全部屏障之前）。实测 117.13 → 12.98 ms/位置（9.0 倍），cap=782 与 cap=261
  从 2.84 倍差距收敛到 1.05 倍。详见 `docs/KERNEL_BENCH.md` §9.14。
- 剩下的 12.98 ms/位置里，T=1 仍走 prefill 那条分组 GEMM：GU 内核的寄存器 tile 是
  4 个权重行 × 16 个激活行（`ACE_GU_BM 128`），1 行有效 = 16 行空转——这是下一步
  （按 wave 谓词化）要拿回的部分。
- 引擎真正的 T=1 分派 `ace_llm_moe_decode_i8` 只吃 Q8_PACKED，要真实 K 块就得先
  repack，本轮禁止；所以这张表的 decode 是"真实块格式走分组 GEMM 在 T=1 的代价"，
  不是引擎 decode 分派的能力。

## 下一步

(1) 死 tile 提前退出已完成（见上，§9.14）。(2) T=1 真实块格式：把 dp4a 累加按 wave
谓词化，让空行不参与乘加；(3) 注意力/KV/采样链路，否则端到端始终不可比。
