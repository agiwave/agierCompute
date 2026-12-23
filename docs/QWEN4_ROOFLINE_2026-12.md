# Qwen4 后端性能差距分析（2026-12-22，gfx906）

本文记录本轮为「把 AgierCompute 作为 Qwen4-35B-A3B 推理后端」所做的深度调优结果，
并用 roofline 方法给出每个热点离设备理论上限还有多远、离 Strata-gfx906 还有多远。

## 0. 测量条件

- 设备：AMD Instinct MI50 32GB（gfx906，60 CU，HBM2 4096-bit）。
  实测坐标：`amd-smi static --vram` = 32752 MB，`gfx906`。
- 理论峰值（MI50 规格）：HBM2 1024 GB/s、FP32 13.3 TFLOPS、FP16 26.5 TFLOPS、
  INT8 53 TOPS（= 26.5 TMAC/s）、LDS 64 KB/CU。
  本仓库文档记录的 HBM 稳态实测约 685 GB/s，本文以 685 GB/s 作为**可达**带宽上限。
- 工具：`bin/bench_strata HIP`（与 Strata 同形状：E=256、K_top=8、n_ff=512、
  n_embd=2048、H=16、Hkv=2、D=128/256）、`bin/bench_moe_gemm HIP`、
  `bin/bench_gemv_q8|q4k HIP`、`bin/bench_gemm HIP`。
- 正确性：`ctest` 24/24 通过；`test_moe_ops` 336/336、`test_llm_kernels` 24/24。
  同一份 `src/moe_device.h` / `src/attention_device.h` 同时供 CUDA 与 HIP 静态内核使用，
  两个后端都能构建并全绿。

## 1. 本轮改动与实测收益

| 项目 | 改动 | 改前 | 改后 | 倍数 |
|---|---|---|---|---|
| MoE gate/up prefill（rows=4096） | 见 §2.1 | 28.62 ms / 0.30 TFLOPS | **2.41 ms / 3.56 TFLOPS** | **11.9×** |
| MoE decode 窗口（rows=64） | 同上 | 2.01 ms | **0.40 ms** | 5.0× |
| MoE afmt=INT8（N=2048 K=768 rows=2048） | 见 §2.2 | 11.45 ms / 0.56 TFLOPS | **1.18 ms / 5.47 TFLOPS** | 9.7× |
| MoE ffn 全链路（T=512, FP16） | 组合收益 | 11.03 ms | **7.27 ms**（2.66 TFLOPS） | 1.5× |
| Attention prefill（M=128 N=4096 D=128） | 见 §2.3 | 13.37 ms / 322 GFLOPS | **12.30 ms / 349 GFLOPS** | 1.09× |
| Attention decode（M=1 N=4096 D=128） | 同上 | 0.216 ms | 0.215 ms | ≈1 |
| CUDA 后端构建 | 见 §2.4 | 构建失败 | 构建成功，MoE 用例全绿 | — |

## 2. 每项改动的根因与做法

### 2.1 MoE 分组 GEMM（`ace_moe_gemm_i8_body`，afmt=T）

三个叠加的根因，按影响排序：

1. **权重每次只取 32 字节**。每 lane 负责一列输出，按 32 元素缩放块推进，每次从
   `wrow[k>>2]` 取 8 个 32 位字中的一部分。同一 128 字节 cache line 被分 4 次取，
   L1 装不下时 DRAM 流量放大 4 倍。改为 **一次取满 128 字节（4 个 32 元素块 = 8 个
   `int4`）并保持 4 个独立 int32 累积器**，行循环外只有一次取数。
2. **只有 4 行共享一次权重读取**（BM=4）。改为 **8 行（BM=8）**，同一 tile 只读一遍权重。
3. **共享内存 36 KB，1 block/CU**。`TM_MAX` 16→8、量化激活按 32 字节对齐存放，
   LDS 降到 18 KB，gfx906 每 CU 可放 3 个 block。

另外把每 lane 的激活读取从「4 次字节加载 + 移位拼接」改成从 LDS 直接读 32 位字
（wave 内同址广播）。量化语义与顺序未变，因此结果与旧版逐位一致。

同时修掉一个**真实 bug**：通用路径尾部元素的权重下标 `wbase[k >> 2]` 未减去 `k0`
的字偏移，K 非 32 倍数（测试里 K=45）时读到错位的权重——这正是此前 `test_moe_ops`
两条 CUDA 用例失败的根因。

### 2.2 MoE 量化激活 GEMM（`ace_moe_gemm_q8_a8_body`，afmt=INT8）

原来是最朴素实现：每 32 元素取 32 字节权重、每 4 行重读一次、逐字节拼激活。
按 §2.1 同构重写后 **0.56 → 5.47 TFLOPS（9.7×）**，现在比 afmt=T 路径更快
（因为不需要在 kernel 内重量化激活）。这对 Qwen4 有意义：一次量化激活、gate/up/down
三个 GEMM 复用同一份 int8 激活，是下一步端到端提速的正路。

### 2.3 注意力（`ace_attention_body` / split 路径）

一次性改了三处：

- `DMAX` 由 `(ws == 64) ? 4 : 8` 改成后端编译期常量 `ACE_ATT_DMAX`
  （HIP wave64 = 4，warp32 = 8）。原写法是变量长度数组，nvcc 直接拒绝编译，
  CUDA 后端因此构建失败；真正的 D≤256 覆盖能力保留。
- KV 循环 **4 路展开**（`NU=4`）：先发 4 个 token 的取数，再对 4 条 score 链并行做
  wave shuffle 归约。
- 在线 softmax 每 token 由 2 次 `expf` 降为 1 次：`score <= mx` 时 `alpha` 恰为
  `exp(0)=1`，反之 `p` 恰为 1，可以直接写字面量（逐位等价）。

只有 8% 收益，说明**注意力不是「单 token 依赖链」一个原因**，详见 §3.4。

### 2.4 其它

- `attention_device.h` 的变量长度数组导致 CUDA fatbin 无法生成（v1.9.2 回归），已修。
- `test_moe_ops` 两条既有失败（T=5 K=3 E=8 N=7 KD=45）由 §2.1 的尾部下标 bug 修复，
  现在 336/336 全绿。

## 3. Roofline：每个热点离上限还有多远

### 3.1 MoE gate/up prefill（E=256, N=512, K=2048, rows=4096）

- 有效计算量：M×N×K = 4.30 GMAC = 8.59 GFLOP。
- 现测 2.414 ms → 3.56 TFLOPS = **INT8 峰值的 6.7%**、FP32 峰值的 27%。
- 该形状下每个 tile 必须读满一个专家的 Q8_PACKED 权重 + 缩放：
  N×(K/4×4 B + K/32×4 B) = 512×2304 B = 1.18 MB。rows/专家=16 或 17、TM=8 →
  585 个有效 tile（不是 E=256 或 512）→ 权重流量 690 MB，按 tile 计有效带宽
  **294.6 GB/s（可达带宽的 43%）**（GB/s 列含 x/y）。
- 内存下限：690 MB / 685 GB/s ≈ **1.01 ms**（≈8.5 TFLOPS）。当前离它 2.4×。
- 下一步杠杆（按收益）：TM 16（权重流量再减半，但 LDS 回到 32 KB，需要权衡）；
  K 方向 split 提升并行度；把 down 投影一起做 tile 融合以减少重读。
- **TM 实测（v1.16.0，E=64 N=2048 K=768 rows=2048，`bench_moe_gemm HIP`）**：
  TM=8 1.818 ms / TM=16 1.932 / TM=32 2.058（F16 1.344 / 1.495 / 1.647）。
  增大 TM 反而变慢：TM>8 超出 `TM_MAX=8` 的 LDS 容量，tile 要按 TM_MAX 分块
  重复 staging，「第二次读命中 L2」的假设不成立，额外开销盖过 tile 数减半的收益。
  所以 prefill 保持 TM=8，权重复用要换别的路子（K 方向 split 或 down 投影融合）。

### 3.2 MoE decode 窗口（rows=64）

- 0.405 ms。8 token × top-8 = 64 个 token-expert 行，但其中 9 行落在已有专家上，
  去重后活跃专家 55 个、有效 tile 55 个（每专家 1~2 行，仍只占 1 个 TM=8 tile）；
  权重按 tile 读 55 × 1.18 MB = 64.9 MB → **161.0 GB/s**。
- 内存下限 64.9 MB / 685 GB/s ≈ 0.095 ms，当前离它 4.3×。decode 的 MoE 是纯带宽题，
  下一步应做「每专家 1 行」专用 GEMV 化内核（更多列并行 + 权重流式 `__ldcg`），
  而不是复用 prefill 的 tile 结构。v1.10 试过把 staging tile 改成 256 线程：
  decode rows=32 的 F32 T/I8 由 ~0.276 ms 退化到 ~0.30 ms，prefill 虽有收益但
  I8 部分形状退化，已整体回退、保留 128 线程。
- **v1.16.0**：decode 内核每组同时处理的列数 NC 改为按激活元素宽度选（F32 取 2、
  F16 取 4），原因是列数越多摊薄的块量化越多，但同时打开的权重流也越多、互相抢
  DRAM 行，最优点随元素宽度移动。实测（MI50，`bench_moe_gemm HIP`，E=64 N=768
  K=2048 rows=32，同一构建当日对照）：

  | 激活 | NC=1 | NC=2 | NC=4 | NC=8 |
  | --- | --- | --- | --- | --- |
  | F32 T | 0.209 ms | **0.156 ms** | 0.194 ms | 0.201 ms |
  | F16 T | 0.360 ms | 0.249 ms | **0.235 ms** | 0.240 ms |

  全链路 `ffn T=8`：F32 0.738 → **0.669 ms**，F16 0.967 → 0.953 ms。
  同轮验证无收益并回退的三项：block 128→256（`gpb` 8，0.193 ms）、`RQ` 2→1
  （0.201 ms）、afmt=INT8 的 NC（仍为 1，8 列会退化）。

### 3.3 MoE afmt=INT8（N=2048, K=768, rows=2048）

- 5.47 TFLOPS = INT8 峰值 10.3%。权重流量：E=64 专家、每专家 rows/64=32 行、
  TM=8 → 4 tile/专家 → 256 tile × (2048×768 B = 1.5 MB) = 393 MB → 333 GB/s
  （可达带宽 49%）。**已经把「读权重」压到接近上限**，继续提速只能靠提高
  每字节权重的 MAC 数（更大 TM）或更宽的 tile。

### 3.4 注意力 prefill（bench_attention 形状：M=128, N=2048, H=16, Hkv=4, D=128）

- 旧路径（一个 (m,h) 一块 + 逐 token wave 内 shuffle 归约）：**6.22 ms**，
  334 GFLOPS。真正瓶颈是 shuffle 归约/指令延迟，不是带宽（171 GB/s）。
- 新路径（v1.9.7 默认开启，`ACE_ATTN_LEGACY=1` 可回退）：prefill 拆成
  1) `S = Q·Kᵀ` 稠密 GEMM（fp32，复用自研 GEMM）
  2) 行 softmax + causal/window 掩码（`builtin_attn_softmax`）
  3) `O = P·V` 稠密 GEMM（fp16）
  → 1.95 ms / 1066 GFLOPS（3.2×）。
- 再把一个 KV head 的 gq 个 q head 合成一次 GEMM（A 的行按 [head][token] 排列，
  B 是同一个 K/V）→ **0.859 ms / 2422 GFLOPS，相对旧路径 7.2×**，启动次数
  从 48 降到 8。顺带修掉 `trans_b=0` 时 A 用 B 布局载入的越界 bug。
- 折算到 4K prompt（32 个 M=128 chunk）：每层注意力 ~195 ms → **~25 ms**，
  对 Strata gfx906 记录的 ~12.7 ms/层 差距从 ~15× 收到 **~2×**。
- 仍差的部分：分数 GEMM 的 K 只有 128，效率低（2422 GFLOPS = 峰值 9%）；
  还没有 KV 的 block-union 复用（多个 M chunk 共用一个 KV 块）。

### 3.4b 融合式 flash 注意力（v1.9.8，默认开启，`ACE_ATTN_FLASH=0` 回退）

把 S 计算、在线 softmax、P·V 全部融合进一个 block（一个 (M tile, KV head)），
KV 按 BK=32 分块进 LDS，P·V 直接在寄存器累加，P/V 往返与 split-K 复制消失。

- bench_attention 形状（M=128, N=2048, H=16, Hkv=4, D=128）：
  旧 shuffle 6.22 ms / 334 GFLOPS → GEMM 式 0.859 ms / 2422 GFLOPS →
  **flash 0.290 ms / 7167 GFLOPS（相对最初 21.4×，设备峰值 27%）**。
- decode（M=1）0.124 ms，未回归。
- bench_strata 形状（M=128, N=4096, H=16, Hkv=2, D=128）：0.472 ms /
  9108 GFLOPS；D=256：0.298 ms / 224.8 GFLOPS（decode）。
- ctest 24/24 全绿（flash 开关两侧）。
- 剩余瓶颈：VGPR=119 → 一个 SIMD 只能跑 2 个 wave（occupancy 50%）。
  尝试过把每线程从 4 行降到 2 行 + KV 并行度 16→32 + BK 32→64，
  VGPR 降到 97 但 prefill 反而 0.290 → 0.386 ms（tile 开销盖过收益），
  已回退；4-wave 版本仍待设计。
- **v1.11.0：CUDA 端也装配了同一条路径**（共用 `attention_flash_device.h`，
  LDS 约 58 KB 超过 sm_86 的 48 KB 静态上限，CUDA 侧改走动态共享内存 +
  `cuFuncSetAttribute`）。实测（RTX A3000 Laptop sm_86，`bench_attention
  CUDA`，M=128 N=2048 H=16 Hkv=4 D=128）：**5.17 → 0.61 ms（3.4 TFLOPS）**。
  与 HIP 的 0.29 ms / 7.2 TFLOPS 仍差 2×，主要因为 CUDA 没有
  `v_dot2_f32_f16`，half2 点积退回 2 次 fp32 乘加。

### 3.5 注意力 decode（M=1, N=4096, D=128）

- 0.215 ms（含 host 侧同步）。`rocprofv3` 分解：split 主核 0.073 ms、
  combine 0.008 ms，其余是每次调用的启动/同步开销。
- 唯一 KV 2 MB；因 8 个 q head 各读一份，实际 16 MB → 74 GB/s。
- 下限（合并 GQA 后）：2 MB / 685 GB/s ≈ 3 µs + 启动开销。差距主要来自
  **每块 1024 线程 × 16 块 = 并行度太低** 与 GQA 重复读取。
- 实用建议：decode 走异步流（`ace_builtin_attention_async`），把
  启动/同步开销摊到层间流水里。

**v1.11.0：GQA 合并 + combine 去串行化（已实施）**

- block 改成（KV head, KV 分片），块内一个 wave 一个 (m, h)，gq 个 q head
  共享 LDS 里同一份 K/V tile，DRAM 只读一遍；tile 用 int4 搬入 + 寄存器
  双缓冲把下一 tile 的全局读叠到当前 tile 的计算上。
- combine 只有 M*H 个 block（decode 时 16 个），原来串行读各分片部分状态，
  每次都要等一次完整 DRAM 延迟：15.0 → 6.3 µs（rocprofv3 单独计时）。
- 实测（MI50 gfx906，`bin/bench_attention HIP`，H=16 Hkv=4 D=128）：
  decode M=1 N=2048 **0.123 → 0.057 ms**（有效带宽 70 → 151 GB/s）；
  window M=1 N=4096 winsz=512 0.073 → 0.039 ms；prefill 不变。
- 仍剩空间：gqa 主核 39.7 µs 里绝大部分是"每 token 6 次 shuffle 归约"
  与每 token 的分支掩码（ISA 里 `s_and_saveexec`/`s_cbranch_execz` 占两成）。

**v1.14.0 / v1.15.0：D=256 支持 + 第二代 decode 内核（已实施）**

`bench_strata HIP`（Qwen4 q4_lite 形状：M=1 N=4096 H=16 Hkv=2，int8 KV）：

| 形状 | v1.13 | v1.14（D=256 走 gqa） | v1.15（第二代） |
|---|---|---|---|
| decode D=128 | 0.096 ms | 0.096 ms | **0.066 ms** |
| decode D=256 | 0.329 ms | 0.115 ms | **0.078 ms** |

`bench_attention HIP`（H=16 Hkv=4 D=128）：window M=1 N=4096 winsz=512
0.039 → **0.029 ms**；decode N=2048 0.057 → 0.057 ms（该形状 bdim=256，
主核已不是瓶颈）；prefill 不变（0.290 ms / 7230 GFLOPS）。

第一代的根因（rocprofv3 + 反汇编，D=256）：每个 token 约 156 条指令，
真正做 MAC 的不到两成——8 次 `ds_read_i8` + 8 次 int8→float 转换（每个 q
head 都重复付）、每 token 一次 6 步 shuffle 归约、每 token 一次在线 softmax
更新、每 token 一组掩码分支，外加精确 `expf` 在 gfx906 上展开成 10 条指令。
有效 KV 带宽只有 43 GB/s（KV 仅 4 MB）。

第二代的四件事：

1. tile 搬入时就把 K/V 反量化成 fp32 存进 LDS 并乘上 `Ksc*scale` / `Vsc`，
   gq 个 q head 复用同一份反量化结果，转换与缩放每元素只付一次；
2. 内循环按 TK 编译期展开且无 per-token 分支：尾部空槽搬入写 0、无效 token
   的 score 置 -inf，`exp(-inf)=0` 自然把 p 归零；
3. softmax 改成 tile 级（一个 tile 一次 max、一次 exp、一次 acc 缩放），
   exp 走硬件 `v_exp_f32`，`alpha = __expf(mx-nmx)` 省掉 select；
4. LDS 行宽 `DCAP+4` 让不同 token 的行错开 bank；tile 内下标用常量 `nq`
   求商，去掉每次搬入都展开成倒数序列的运行期整数除法。

TK（每 tile 的 token 数）实测最优：D=128 用 32、D=256 用 16（受 64 KB LDS
上限约束）。分片数扫描（D=256）：NS=20/30/40/60 → 0.098/0.079/0.086/0.082 ms，
NS=30 附近最优点；combine 随 NS 线性变贵（NS=30 约 11 µs），所以不宜盲目加块。

剩余空间：4 MB KV 的内存下限约 6 µs，主核（D=256）当前 67 µs。瓶颈已从
"并行度不够"变成"每 token 指令数"（LDS 8 次读 + 8 次 MAC + 6 步归约 + 2 次
屏障）。下一步：K/V tile 改 fp16 + `v_dot2_f32_f16` 做 QK（每 token 少 4 条）、
把归约从 6 步压到 4 步（每 lane 16 维、4 个 token 并行），以及 tile 双缓冲
把全局读叠到计算上。

### 3.5b 长上下文稀疏注意力（`builtin_attention_sel`，v1.30.0）

智能体场景一上来就是 30k 输入、窗口常到 256k，attention 在长 N 下是绝对主导
（§3.4b 之后仍如此：dense prefill M=512 N=32768 每层 250~257 ms，decode
M=1 N=131072 每层 1.42~1.65 ms）。Strata 的做法是 QSA：每行 query 只用
indexer 选出的 512 块 × 4 = 2048 个位置，attention 的 FLOPs 直接除以 16，
剩下的是"不规则 gather 的 2048 个位置"和 indexer 本身。

`builtin_attention_sel` 就是这个消费端（五端都实现，`cells`/`ncells` 描述
每行的位置集合，`ncells[m] < 0` 退化为 dense）。MI50 实测（`bench_attention
HIP`，每层，FLOAT32 与 FLOAT16 一致，dense 走同形状的最快路径）：

| 形状（H=16 Hkv=2 D=256） | dense | 稀疏 2048 位置 | 加速 |
|---|---|---|---|
| prefill M=512 N=32768 | 256.5 ms（1063 GFLOPS） | 18.0 ms（948 GFLOPS） | 14.2× |
| decode M=1 N=131072 | 1.425 ms | 0.146 ms | 9.8× |

真实 Qwen4 头布局（H=24 Hkv=2，gq=12 → 768 线程）稀疏单列：prefill 32k
32.5 ms/层（788 GFLOPS）、decode 128k 0.160 ms/层。这一档 dense 没有可比的
快路径（`gqa*` 入口声明 512 线程，768 会被拒绝后落到逐 (m,h) 的 fn 路径，
每层 1390 ms），所以不做同形状 A/B。

读一下 roofline：稀疏 prefill 每层从 KV 只读 512 行 × 2048 位置 × 2 个 KV head
× 256 B ≈ 537 MB，18.0 ms 对应 30 GB/s 的**唯一**流量——远低于 685 GB/s，
也就是说现在既不 bound 在带宽上、也不 bound 在 FLOPs 上（948 GFLOPS 是 fp16
峰值的 3.6%），而是和 dense prefill 一样的指令效率问题（每个 head 各付一遍
int8→float 转换与 6 步归约）。下一步优先级：一个 wave 持多个 head 的 q、
K/V tile 用 fp16 + `v_dot2_f32_f16`。

**口径与未做的部分**：(1) 2048 个位置是给定的选择结果；(2) bench 里的位置集合是
"N 等分 512 段、每段取前 4 个"，与真实 top-512 的分布同类（scattered 4-token
块）但不是同一条轨迹；(3) 36 层或 48 层换算、以及和其它阶段的重叠都还没测。
indexer 本身已实现在 §3.5d，端到端要把那里的每层数字加上去。

#### 3.5c 多 head 共享 K/V 的实测（v1.31.0）

上一版把「每个 head 各付一遍 int8→float 转换」列为首要瓶颈，并预计 wave 内
多 head 复用能拿 2~4 倍。**这个判断被实测否掉了**：

| 版本 | p32k16 (gq=8) | d128k16 | p32k24 (gq=12) | d128k24 |
|---|---|---|---|---|
| 逐 head + LDS tile（v1.30） | 18.0 ms | 0.147 ms | 32.5 ms | 0.162 ms |
| 4 head/wave，直接读全局 | 28.7 ms | — | — | — |
| 4 head/wave + LDS tile（v1.31） | 19.2 ms | 0.120 ms | 27.8 ms | 0.146 ms |

两件事清楚了：

1. **去掉 LDS tile 预取是灾难**（18.0 → 28.7 ms）。逐 head 版把 32-token 的
   K/V tile 先搬进 LDS，全局延迟和计算重叠；直接读全局时每个 token 都要等
   一次 ~500 周期，多 head 省下的转换指令完全不够补。寄存器也紧：入口的
   `__launch_bounds__(1024)` 只给 64 个 VGPR，NH=4 的 q+acc 就要 32+，放宽到
   512 之后才从 86 ms 回到 28.7 ms。
2. **共享转换几乎没有收益**（18.0 → 19.2，还慢了一点）。这就反过来说明
   per-head、per-token 的固定成本不在转换上，而在 6 步波内归约（12 条指令）
   与在线 softmax（~10 条）——它们按 head 各算，共享不了。真正的收益出现在
   并行度本来就差的地方：gq=12 的 prefill（32.5 → 27.8，block 内 wave 从 12
   降到 3）和 decode（0.147 → 0.120，同样的 block 里 wave 更少、每 wave 干的
   活更多）。现在 launcher 按形状选：gq>=12 或 M<16 走多 head 版，gq=8 的
   prefill 留在逐 head 版。

下一步该动的是归约与 softmax，而不是转换：把一次算 4 个 token 的 score 再统一
做 max/exp（softmax 从 ~10 条/token 降到 ~3 条），以及把归约组从整 wave(64)
缩到 8~16 lane（12 条 → 3~4 条，代价是每个 lane 要持 16 个维度的 q）。

#### 3.5e 归约组缩到 16 lane + 4 token 同时在飞（v1.33.0，实测）

上面那两件事做了（`ace_attention_gqa_grp_tile_body`），结果与估算**不一致**：

| 形状 | 4 head/wave + LDS tile（v1.31） | 16 lane 一组、4 token 并行（v1.33） |
|---|---|---|
| p32k16（prefill） | 19.2 ms | 21.4 ms（慢 11%） |
| p32k24（prefill） | 27.8 ms | 31.5 ms（慢 13%） |
| d128k16（decode） | 0.146 ms | 0.106 ms（快 27%） |
| d128k24（decode） | 0.146 ms | 0.128 ms（快 24%） |

按 SASS 估算本该在 prefill 也赢，实际反了。读数：

1. **prefill 不缺并行度，缺的是每 token 的固定成本能被多 head 摊**。v1.31 的
   4 head/wave 里，同一 token 的 int8→float 转换和 LDS 读做一次给 4 个 head
   用；分组版一个 wave 只算一个 head，这部分回到 1/4 复用率，正好抵掉归约
   与 softmax 省下的指令。
2. **prefill 的寄存器更紧**：NC=D/16=16，q 与 acc 各 16 个，加上 tile 的
   int4 暂存，占用率比 v1.31 低；M 大时本来已经有足够多的 block 在跑，
   占用率一降就直接体现在时间上。
3. **decode 正好相反**：M=1 时行并行度只有 1，v1.31 的 4 head/wave 让 block
   里只剩 1~2 个 wave，GPU 填不满；分组版把 4 个 token 的活压进一个 wave，
   指令级并行和 occupancy 都上来了，所以拿到 24~27%。

现在的选择：`M < 16`（decode）走分组版，prefill 留在 v1.31 的 4 head/wave
（gq=12）或逐 head（gq=8）。合并后一层长上下文的成本：prefill 32k 仍是
8.2 + 18.0 = 26.2 ms，decode 128k 变成 0.58 + 0.11 = 0.69 ms（对 dense
1.425 ms，2.1×）。

#### 3.5f 把两版合起来：分组版里一个 wave 两个 head（v1.33.0，实测否定）

§3.5e 的读数指向「prefill 需要多 head 复用 K/V 转换」，所以接着试了把两件事
放进同一个内核：分组版的模板加了 NH 参数，实例化 LG=32 / NH=2（NG=2 个 token
在飞、一个 wave 2 个 head、NC=D/32 个维度，q/acc 各 16 个寄存器），一个 lane
转换一次 K/V 给 2 个 head 用。MI50 实测：

| 形状 | 当前选择 | LG=32/NH=2 |
|---|---|---|
| p32k16（prefill，gq=8） | 18.0 ms（逐 head） | 18.2 ms |
| d128k16（decode） | 0.106 ms（LG=16/NH=1） | 0.115 ms |

两档都没有收益（prefill 基本持平、decode 更慢），所以没有保留入口
（`ACE_ATTN_SEL_GRP` 现在只有「开/关」，模板里的 NH 参数留着备用；gq=12 需要
NH=3 才能让一个 block 落在同一个 KV head 内，也没试）。

这条也说明了同一件事的第三面：**prefill 的 18 ms 不是被归约、softmax 或
转换复用卡住的**。三版（逐 head 18.0、4 head/wave 19.2、分组 18.2、2 head×2
token 18.2）在 18~19 ms 附近几乎不动，说明瓶颈在别处——每层 537 MB 的 KV
unique 流量对应 30 GB/s（远低于 685 GB/s）、948 GFLOPS 是 fp16 峰值的 3.6%，
所以既不是带宽也不是 FLOPs，而是**指令吞吐与延迟暴露**：32-token tile 的
LDS 往返、int8 解包的 ds_read_i8、以及 block 内 wave 之间的屏障。下一轮该测
的是反汇编里的指令构成与 stall 原因（`rocprof` 的 `SQ_INSTS_*`、`TCC_*`），
而不是继续换归约形状。

#### 3.5d indexer（选择端：`builtin_qsa_block_score` + `builtin_qsa_block_topk`，v1.32.0）

QSA 的另一半是「选哪些 KV 位置」。语义（与 Strata 的 `qsa_index` + `topk_512`
一致，逐行核对过 `include/strata/kernels/qsa.hpp`、`native_qsa_indexer.hpp`、
`qsa_select.hpp` 与 `src/kernels/cuda/qsa.cu`）：

- 块分数 `score[b] = Σ_h relu(dot(K[b], Q[h]))`：**逐 head 取 relu 再求和**
  （不是先和后 relu），Q/K 都是 FP32（Strata 明确拒绝 f16/int8，选择边界对
  舍入敏感），没有 1/sqrt(d) 缩放。
- 宽度 `width = min(n_kv, top_k + block - 1)`：`top_k=2048` 个位置、`block=4`，
  所以长上下文时恰好 2051 个 cell；不足一个块的尾部 cell 永远入选（来源里是
  `score + 1e9`）。
- 同分按 cell 下标升序。等价于「块按 (分数降, 下标升) 排序后取前 kb 个整块，
  再取下一个块的前 rem 个 cell」，输出按绝对位置升序——ace 的 GPU 版就是按这个
  等价形式实现的（4 级 8 位基数选择 + 块内并行扫描），CPU/RTC 版按逐 cell 语义
  实现，五端输出逐字节一致。

实测（MI50 gfx906，`bin/bench_attention HIP`，每层，Hq=4 D=128 block=4
top_k=2048，FLOAT32；`score` 与 `topk` 是两个独立内核）：

| 形状 | 块数 | score | topk | 合计 |
|---|---|---|---|---|
| prefill M=512 N=32768 | 8192 | 1.42 ms（3015 GFLOPS） | 0.70 ms | 2.13 ms |
| prefill M=512 N=8192 | 2048 | 0.40 ms | 0.15 ms | 0.55 ms |
| decode M=1 N=32768 | 8192 | 0.018 ms | 0.038 ms | 0.056 ms |
| decode M=1 N=131072 | 32768 | 0.038 ms | 0.063 ms | 0.101 ms |

（v1.35.0 的读数；v1.34.0 的 score 是 7.45 / 1.88 / 0.040 / 0.127 ms，
v1.32.0 的 topk 是 0.76 / 0.30 / 0.180 / 0.451 ms。）

把它加回稀疏注意力，才是「一层长上下文 attention 的真实成本」：

| 形状 | dense | indexer + 稀疏 | 相对 dense |
|---|---|---|---|
| prefill M=512 N=32768（H=16 Hkv=2 D=256） | 256.5 ms | 2.13 + 18.0 = 20.1 ms | 12.8× |
| prefill M=512 N=32768（H=24 Hkv=2 D=256） | —（无同形快路径） | 2.13 + 27.9 = 30.0 ms | — |
| decode M=1 N=131072（H=16 Hkv=2 D=256） | 1.425 ms | 0.101 + 0.106 = 0.21 ms | 6.9× |
| decode M=1 N=131072（H=24 Hkv=2 D=256） | — | 0.101 + 0.128 = 0.23 ms | — |

两点读数：

1. **prefill 上 indexer 已经不再是主项**（2.13 vs 18.0），端到端 12.8×；indexer
   的分数与 H 无关（indexer 只有 Hq=4 个 head），所以 H=24 时它占比更低
   （2.13/30.0）。v1.34.0 时这个比值还是 8.14 vs 18.0。
2. **decode 上 indexer 已经和稀疏 attention 打平**（0.101 vs 0.106），差距从
   v1.34.0 的 2.8× 收掉。原来 decode 的 score 是 0.127 ms（128k）：它要给所有
   32768 个块打分，每个块读 512B 的 K 再乘 4 个 head，等于把 16 MB 的 K 读 4
   遍。v1.35.0 把 decode 也接进分块打分版（QG=1/BG=32：一组一个块、同一 wave
   里 32 个块在飞），K 只读一遍：128k 0.127 → 0.038 ms、32k 0.040 → 0.018 ms。
   还有一点空间：0.038 ms 读 16 MB 是 420 GB/s + 每个 workgroup 2 KB 的 Q
   重读，理论上 20 多 µs 到底，但收益已经很小。

已经测过的优化与结论：

- ✅ **串行段并行化 + decode 换 1024 线程（v1.34.0 实测）**：上一轮把「固定开销
  0.09 ms」归给「一行只有一个 workgroup」，拆开看主因是**每行都用线程 0 串行
  扫**——4 级各一次 256 桶降序扫描、两段 256 项前缀和、边界块两段归约。换成
  块内并行原语（wave 内 shfl 扫描 + wave 0 每 lane 持 256/warpSize 个桶选桶）
  后：decode 128k 0.451 → 0.176 ms（2.6×）、decode 32k 0.180 → 0.052 ms
  （3.5×）、prefill 8k 0.303 → 0.146 ms、prefill 32k 0.761 → 0.701 ms。主体
  另外改成 `NT` 模板（256 / 1024 两个实例），decode 用 1024 线程把单行访存
  并行度拉满、prefill 保持 256 线程占用率，展开从 4 路加到 8 路。
- ✅ **score 改成「多 query × 同一块」的寄存器分块（v1.35.0 实测）**：原版一个
  wave 算一个 (m, b)，K[b] 被 4 个 head 组各读一遍、每个 (m, b) 还要重读一次，
  prefill 32k 的全局流量 8.6 GB、实测 1.16 TB/s（已经贴着 MI50 的带宽），所以
  只有 577 GFLOPS（峰值的 4%）。新入口 `builtin_qsa_block_score_tile` 让
  **4 个 lane 一组持一条 query**（每个 lane 4 个 head × 32 维，K 的一块 32 维
  读一次给 4 个 head 共用 = 4 次乘加/float，Q 的 4×32 个 float 常驻寄存器，
  一条 query 只读一次），一个 workgroup 的 32 组同时挂在 32 条 query 上，
  K[b] 的读在组间被合并、L1 里留得住：**prefill 32k 7.45 → 1.43 ms（5.2×，
  3015 GFLOPS）、prefill 8k 1.88 → 0.40 ms（4.7×）**，indexer 合计 8.14 →
  2.13 ms。launcher 只按 Hq=4、D=128 选路，其它形状走原版。
- ✅ **decode 也接进分块打分版（v1.35.0 实测）**：同一份内核把 32 个 lane 组
  按「QG 条 query × BG 个块」铺开（QG×BG=32）。decode（M<32）取 QG=1/BG=32：
  一组一个块、同一 wave 里 32 个块在飞，K 只读一遍（原来 4 个 head 组各读
  一遍）：128k 0.127 → **0.038 ms**（3.3×）、32k 0.040 → **0.018 ms**（2.2×），
  indexer 合计 0.191 → 0.101 ms。目标 workgroup 数按 CU 数取（每个 CU 一个）：
  480 → 60 实测 0.050 → 0.038 ms，因为 decode 没有跨 query 的 K 复用，每个
  workgroup 都要把那条 query 的 2 KB Q 重读一遍。
- ❌ **归约组放到 16 lane、每 lane 2 个 head（32 维）**：归约从 12 次降到 5 次，
  但每 lane 只有 64 次乘加、K 的读翻倍（1 float 供 2 次乘加），实测 prefill 32k
  **2.72 ms**，比 8-lane 版还慢，已回退。
- ✅ **每轮算两个块（v1.35.0 实测）**：8-lane 版每 lane 每块只有 64 次乘加、8 条
  累加链，归约的延迟直接暴露在后面。改成 2 块 × 4 head = 16 条链之后 1.58 →
  1.42 ms；最终版（4-lane、128 维/4）用 4 条链 1.437 → 1.425 ms。
- ❌ **`__launch_bounds__(128, 3)` 强塞 3 个 workgroup**：171 → 170 VGPR 就要
  溢出，实测 prefill 32k **9.20 ms**（scratch 换入换出），已回退。
- ❌ 换映射：从「一个 wave 一个 (query, 块)、逐 head 各做一遍 6 步归约」改成
  「一个 wave 一条 query、按 head 切成 Hq 组并行算，一次归约出整块分数」，
  prefill 32k 的 score 从 10.1 → 7.44 ms（424 → 577 GFLOPS），decode 32k
  0.069 → 0.040 ms。（v1.32.0）
- ❌ 把 topk 的 workgroup 从 256 线程加到 512：几乎没变（prefill 0.76 → 0.88、
  decode 0.45 → 0.41），已回退。当时归因于「每行只有一个 workgroup + LDS 桶
  冲突」，v1.34.0 证明真正的原因是串行段：同样的 256 线程，只把串行段并行化
  + 展开加到 8 路就拿到 decode 2.6×。
- ❌ **否定结论：LDS 直方图分片无收益**（v1.33 按 wave 分 4 片 0.451 → 0.450；
  v1.34 改成按桶交错、避开同 bank 的 8 片，bench 里最坏的全 0 分布 0.241 →
  0.238 ms）。桶冲突两次都不是瓶颈，代码都已回退。
- ✅ **键缓存（v1.34.0 实测）**：decode 只有一行，6 遍扫描全要回全局，而单个
  workgroup 的全局有效带宽实测约 4.5 GB/s。把每线程那 `nbid/1024` 个键（8 或
  16 个）一次读进寄存器，后面 5 遍不再回全局：纯内核时间（背靠背提交，三种
  分数分布「全相同/分散有同分/全不同」）nbid=8192 0.071/0.039/0.054 →
  0.059/0.030/0.034 ms、nbid=16384 0.125/0.065/0.097 → 0.109/0.047/0.056 ms；
  bench 的 decode 32k 0.052 → 0.038 ms。**128k 用不了**：每线程 32 个键在
  `__launch_bounds__(1024)` 的 64 个 VGPR 下溢出 272 B scratch，实测
  0.127 vs 通用版 0.133 ms，没有收益，所以不接。
- ✅ **decode 长上下文改用每行多 workgroup（v1.34.0 实测）**：块数 >16384 时
  一行切成 nchunk 段（每段 ≥1024 块，最多 32 段），一次调用串 6 次提交
  （hist×4 → count → emit），把 6 遍全局读取摊到 32 个 workgroup 上。bench 的
  d128k：0.176 → **0.064 ms**（2.75×），indexer 合计 0.303 → 0.191 ms。逐段
  耗时（host 事件计时，含启动）：hist 9~13 µs、count 17 µs、emit 26 µs。
  这里踩到五个坑：(a) 分片直方图与状态必须按行分离；(b) 第一级也要把状态清零
  写回；(c) count 的 gt/eq 要块内求和；(d) emit 每个线程只该扫自己那段
  （扫整段是 O(段长²)，243 µs）；(e) 边界块造成的位移是全局的，整段在边界块
  之后时要单独处理。

下一步（按预期收益排序，都还没实现、没测量）：

1. **decode 长上下文的 topk 还能再快**：现在（v1.34.0 的每行多 workgroup 版）
   128k 是 0.064 ms，逐段耗时 hist 9~13 µs / count 17 µs / emit 26 µs，6 段
   里面有 5 段是「有依赖的短内核」，单段 9~13 µs 里相当一部分是 workgroup 启动
   与排空。两条可选路线：(a) 11 位基数（2048 桶）把 4 级压成 3 级，少一次提交；
   (b) 32 段时所有 workgroup 都在卡上驻留，可以用一次「原子栅栏」把 6 段合成
   一个内核（cooperative launch），但要先确认驻留与死锁边界，不冒进。
2. **score 剩下的墙是归约（DS 单元）**：同一份分块打分代码把 8 次 shuffle 归约
   去掉后 prefill 32k 是 0.83 ms（5172 GFLOPS），带上就是 1.43 ms——归约在
   gfx906 上落到 ds_bpermute，实测一次约等于 5 次乘加的发射时间。要再去掉它只能
   换写法：让一个 lane 独占一个 (query, 块) 的全部 128 维（4 个 head 共 16 个
   累加器、Q/K tile 进 LDS、完全不跨 lane 归约），按 LDS 带宽估比例 2~3.2、
   上限约 0.6~0.8 ms，还没实现、没测量。现在的 4-lane 写法另一个代价是
   Q 占 128 个 VGPR（整核 171 个），一个 CU 只驻留 2 个 workgroup（5 个 wave），
   换成不占寄存器的 LDS 版也顺便把这部分占用率拿回来。
3. **decode 的 score 还是原版**（32k 0.041 / 128k 0.127 ms，128k 时 K 要读 16 MB）。
   分块打分版按 32 条 query 分组，M=1 只有一组、31 组空转，所以没接；要接就得
   把组按块分（每组一个块、同一 wave 里 32 个块同时在飞），值得单独测。
4. indexer 的投影（`q_proj`/`k_proj`、RMSNorm、RoPE、4-token 池化）目前由调用
   方用 `builtin_gemm` / `builtin_norm` 组合出来，还没有合成一个 fused 内核；
   这部分没有测量。

### 3.6 其它热点

| 热点 | 现测 | 上限/参照 | 差距 |
|---|---|---|---|
| 稠密 GEMM 512×4096×4096 FP16 | 4.58 TFLOPS | FP16 峰值 26.5 | 5.8× |
| 稠密 GEMM 512×4096×4096 INT8 | 5.97 TFLOPS（tb=0） | INT8 峰值 53 | 8.9× |
| 单行 GEMV Q8（N=8192 K=4096, F16/BF16） | 436~470 GB/s | 685 GB/s | ≈1.5× |
| 单行 GEMV Q8（N=4096 K=4096, F16/BF16） | 373~378 GB/s | 685 GB/s | ≈1.8× |
| 批量 GEMV M=7（bench_strata, Q4_K） | 64~72 GB/s | 685 GB/s | ≈10× |
| Q4_K GEMV M=1（N=4096） | 168 GB/s | 685 GB/s | 4.1× |

> 批量 GEMV 旧表里的 462~535 GB/s 是 Q8_PACKED 批次的无效空转（batch ABI 没有
> `sc` 参数，CPU 早已拒绝、CUDA/HIP/OpenCL/Vulkan 静默返回，没有实际计算）。
> v1.10.0 起五端统一拒绝 `builtin_gemv_batch(..., Q8_PACKED)`；bench_strata 改用
> 受支持的 Q4_K 批次。v1.12.0/v1.13.0（激活搬 LDS + 占用率目标 + Q4_K 专用
> 解码）后为 64~72 GB/s，见 §3.6c。

### 3.6c small-M batch GEMV（v1.12.0 / v1.13.0）

投机验证窗口（M=2..8）的权重复用路径。旧实现让每个行组重读一遍 M 行激活，
K=4096/M=7 时激活读取量约为权重字节的 12 倍且放不进 16KB 的 L1；rocprofv3
显示 31% 周期停在内存单元、VALU 发射率约 0.2/cycle；ISA 统计每个 8 元素块
422 条指令里只有 128 条是 FMA（3.3 条/MAC）。

改动与实测（MI50，`bench_gemv_q4k HIP` N=4096 K=4096 Q4_K）：

| 形状 | v1.11 | v1.12.0 | v1.13.0 |
|---|---|---|---|
| FLOAT16 M=4 | 0.170 ms | 0.097 ms | 0.077 ms |
| FLOAT16 M=8 | 0.279 ms | 0.117 ms | 0.117 ms |
| BFLOAT16 M=8 | 0.178 ms | 0.178 ms | 0.118 ms |

手段：激活按 512 元素（Q4_K 专用路径 8×waveSize）切片转 fp32 进 LDS、
权重全局只读一次；`__launch_bounds__(256, 4)` 把占用率从 2 提到 4 waves/SIMD
（比省 spill 更重要）；Q4_K 且 MPAD<=4 时把 super-block 基址与 j/g/l0/p0
提到 K 循环外并去掉缩放分支；bf16 转换改走 `__bfloat162float`。
`bench_strata` GEMVb M=7：2048→8192 48.1 → 71.7 GB/s，4096→2048 33.5 → 63.6 GB/s。

剩余空间：fp32 路径的指令下限约 1.5 条/MAC（当前 3.3、发射率约 0.5/cycle），
再往下需要 int8 dp4a（激活需先量化，测试容差 1e-3 下精度待评估）。

### 3.6b 单行 Q8_PACKED GEMV（v1.10.0）

`bench_gemv_q8 HIP`（N=4096/8192，K=4096，3 次运行范围）：

| dtype | N=4096 | N=8192 |
|---|---|---|
| FLOAT32 | 321~355 GB/s | 414~445 GB/s |
| FLOAT16 | 377~378 GB/s（0.050 ms） | 417~461 GB/s（0.082 ms，常见 ~460） |
| BFLOAT16 | 373~376 GB/s | 436~470 GB/s |

`bench_strata HIP` 的 Qwen4 decode 投影形状（FLOAT16 激活）：
2048→8192 0.043 ms / 438.1 GB/s，2048→4096 0.027 ms / 344.9 GB/s，
4096→2048 0.032 ms / 292.7 GB/s，2048→512 0.015 ms / 78.6 GB/s，
512→2048 0.021 ms / 57.3 GB/s，head 2048→248320 0.797~0.873 ms / 656~719 GB/s。
大中投影已接近 Strata 同形状（0.042 / 0.027 / 0.032 ms），小 shape 与 head 的
调度开销仍略高。

实现（`src/gemv_quant_device.h` + HIP/CUDA 静态内核启动几何）：
- 权重按 `uint4` 一次取 16 个 int8，激活用 `AceXLoader::load_aligned` 向量加载；
  每 wavefront 处理 RQ 行（`K%16==0` 且 `N>=4096 && N%2==0`，或
  `N>=2048 && N%2==0 && K<=1024` 时 RQ=2），激活在 RQ 行间复用。
- 持久 grid：host 与设备共享几何公式，grid 上限 512，wave 按 grid-stride 遍历行组；
  K 非 16 倍数或指针未对齐时退回落后的 32 元素块 + 标量尾路径，语义不变。
- HIPRTC/NVRTC 回退 DSL 仍是每 block 一行，回退路径单独保持 `grid=N`，与静态
  hsaco/fatbin 的新几何解耦。

A/B 与回退记录：
- 去掉 RQ=4（实测 N=8192 约 300 GB/s，明显慢于 RQ=2 的 ~500 GB/s）；RQ=2 保留条件
  如上，避免 N=2048 大 K 时并行度不足。
- 专用 Q8 静态内核（把 Q8 从通用静态模板拆出）实测严重退化：反汇编显示它每 2 条
  权重 load 就 `s_waitcnt vmcnt(1)`，缺乏通用模板的 MLP，已整体回退。
- Q8 主循环 `#pragma unroll 2` 实测退化，已回退。
- 有符号字节解包两种写法（左移+算术右移 vs 掩码+条件减法）：v1.10 时代后者
  F16/BF16 N=4096 稳定 ~373~378 GB/s（前者 ~364），当时保留掩码形式；v1.23.0
  在加了 LDS 激活暂存与新的 RQ 规则之后复测结论反转——移位形式 N=8192
  F16 470 → 531、BF16 460 → 570、F32 452 → 537 GB/s，N=4096 也全面更快，
  已改成移位形式（见 docs/BACKEND_STATUS.md 的 v1.23.0）。
- MoE tile 256 线程实验：decode 退化、I8 部分 prefill 退化，已回退（见 §3.2）。

Strata 的稠密 prompt 路径直接调 rocBLAS（`STRATA_HIP_PROMPT_F16`）+ 实测解表，
这是它 4K prefill 能达到 1396 tok/s 的重要一环；AgierCompute 目前没有 BLAS 互操作，
大 K 稠密 GEMM 仍是 P1 差距。

## 4. 与 Strata 的整体位置

- Strata 参考（MI50、Qwen4-35B-A3B、UD-Q4_K_M、KV int8、全调优开关）：
  prefill 1K/4K/16K = 1088/1396/1474 tok/s，decode 中位 115.9 tok/s（含 DFlash2
  投机，一次前向验证 2~3 token）；4K prefill 墙钟 ≈2.93 s（48 层），按全部
  prefill FLOPs（≈9.9 TFLOP）折算端到端只有 **≈3.4 TFLOPS**。
- **decode 端到端（实测，v1.24.0 `bench_qwen4_decode HIP`）**：
  9.50~9.59 ms/token = **104.3~105.3 tok/s**，每 token 读 3.75 GB 权重，
  有效权重带宽 394 GB/s。Strata 的 115.9 tok/s 是投机窗口，按 2.5 token/前向
  折算约 21 ms/前向；同一口径（都不投机、一次前向一个 token）AgierCompute
  快约 2.2 倍。阶段分布：MoE 专家 37%、投影 27%、注意力 8%、残差+归一化 8%、
  共享专家 2%，其余为 gdn/router/rope/head。
- 本轮之后，AgierCompute 的 MoE gate/up 单个 GEMM 已达 **3.56 TFLOPS**
  （Strata 最热的一项），MoE 量化激活路径 5.47 TFLOPS——**在这一项上已到/超过
  Strata 的整体水平**。
- flash 默认开启后，4K prefill 注意力从 ~195 ms/层 降到 ~25 ms/层（×48 层 ≈ 1.2 s），
  已不再独占端到端预算；Strata 整个 4K prefill 墙钟 ≈ 2.93 s。剩余差距主要在
  MoE decode 单行带宽与稠密 GEMM 的窄形状；注意力的 4-wave 占用率优化仍待做。

## 5. 下一轮优先级（v1.24.0 之后的实际状态）

1. **已做：注意力结构改造**（gqa2 + KV 分片）。decode 注意力现在 0.72~0.75
   ms/token（12 层，KV 51 MB），分片数已扫到最优（`ACE_ATTN_GQA_NS` 1~60 里
   30 最好）。距离 §3 的内存下限还有约 2 倍，但最近的实验只找到分片维度，
   再往下要动 block 内的 tile 与反量化。
2. **已做：decode MoE 单行内核**（`ace_llm_moe_gu` / `_down`，159 → 569 /
   447 GB/s）。下一步只能靠提高在途读（多行/更多元素每 lane）或 int8 dp4a，
   收益不确定。
3. **已做：固定开销**（`ace_set_active_stream`，逐次同步 10 us → 流上排队）。
   再往上靠减少内核数量：v1.24.0 加了 `ace_buffer_slice`，把 `[q;k;v;z;ab]`
   拼成一个张量一次算（投影 264 → 96 次发射，3.38 → 2.56 ms）。同一条路还能
   继续走：router 与共享专家的 gate/up 也可以并进相邻的大矩阵。
4. **P1 rocBLAS 互操作**：大 K 稠密 GEMM（attention proj、shared expert）交给
   rocBLAS + 解表，与 `k_gemm_tile` 并存。
5. **P1 TM=16 MoE tile**：在 LDS 允许的前提下把 prefill 权重流量再减半。
6. **P2 单行 GEMV**：Q8_PACKED 已达 ~531-570 GB/s（N=8192，§3.6b、v1.23.0）；
   剩余 Q4_K 单行约 168 GB/s，需要同样做对齐向量加载与多行共享激活。
7. **P2 投机解码**：这是 tok/s 这个数字上追平 Strata 115.9 的唯一途径
   （它的窗口里一次前向验证 2~3 token）。可行性数字已测：Q8_PACKED 批量
   GEMV 的 M=2 权重流 36.3 us 对 M=1 28.8 us（每 token 0.63 倍），但 MoE 侧
   2 token 最多 16 个专家、专家权重流量翻倍，端到端倍率会低不少。真正实施
   需要批量 GEMV 的 ABI（缺 sc）、MoE 的 M>1 slot 布局、KV 接受/回滚。
8. **已做：buffer 视图**（v1.24.0 `ace_buffer_slice`，见上）。剩余可做的就是
   把 router（2048→256）与共享专家的 gate/up 也并进相邻的大矩阵。
9. **进行中：QSA 的另一半是 indexer**。v1.30.0 已落地消费端
   `builtin_attention_sel`（§3.5b，32k prefill 14.2×、128k decode 9.8×），
   但"选哪些位置"还是调用方给的。下一步按 Strata 的 `qsa.cuh` 做
   `builtin_qsa_index`：每 4 个 token 一个池化块、4 个 128 维 indexer head
   打 relu 分、每行取 top-512 块，再拼上本地窗口写进 `cells`/`ncells`。
   这一步决定端到端收益的折扣率。

## 5b. 端到端剖面的实测结论（2026-12-23，MI50/gfx906）

全部数字来自同一台机器的同一天测量；墙钟用 `bench_qwen4_decode HIP`（一条流，
token 边界同步一次），单核设备时间用**图捕获重放**（`hipStreamBeginCapture` →
图里连放 50~200 次 → 一次同步），因此不含主机发射开销。

### 5b.1 现状与逐阶段代价

基线 **9.407~9.445 ms/token（105.9~106.3 tok/s）**，每 token 读 3.75 GB 权重
= 有效带宽 399 GB/s。`QWEN4_ABLATE=1` 逐阶段关掉再跑整 token（差值即该阶段
在链路里的真实代价）：

| 阶段 | ms/token | 占比 | 说明 |
|------|----------|------|------|
| moe | 3.382 | 35.9% | gu 1.85（490 GB/s）+ down 1.01（448 GB/s）+ topk 0.32 |
| proj | 2.664 | 28.3% | 合计 1621 MB ⇒ **609 GB/s**（含 GDN/QSA 的 out 投影） |
| resid+norm | 0.748 | 7.9% | 96 次发射，每次 7.8 us |
| attn | 0.723 | 7.7% | 12 层 × 60 us |
| gdn | 0.431 | 4.6% | 36 × 12 us |
| router | 0.175 | 1.9% | 48 × 3.6 us（0.59 MB/次） |
| sh | 0.137 | 1.5% | 48 × 2.9 us，已经是地板 |
| ropekv | 0.052 | 0.6% | 24 次 |
| head | ≈0.80~1.1 | 8~12% | 572 MB，单核 0.758 ms（754.6 GB/s），不在消融表内 |

### 5b.2 结论一：每内核发射地板 2.5~3 us，每 token 518 次内核

图内空载测量的地板（同一内核连放 200 次）：

| 内核 | 规模 | 设备时间/次 |
|------|------|-------------|
| `resid_rmsnorm` | dim=256（8 倍小于 2048） | 3.05 us |
| `resid_rmsnorm` | dim=2048 | 4.61 us |
| attention combine | nsplit=1（每线程 1 次读） | 2.10 us |

dim 从 2048 降到 256（数据少 8 倍）只省 1.5 us ⇒ **地板约 2.5~3 us**。
每 token 的内核数是 518（GDN 层 10 个、QSA 层 13 个，加 head 与采样），
即 **1.3~1.55 ms（14~16%）是纯发射地板**，与算子和带宽无关。
想再往上走，减少内核数量与提高单核带宽同等重要。

### 5b.3 结论二：投影已经贴着单核上限，MoE 还有 30%

单列 Q8_PACKED GEMV（F16 激活，图内）：

| 形状 | 时间 | 带宽 |
|------|------|------|
| head 248320×2048 | 0.758 ms | 754.6 GB/s |
| GDN proj 12352×2048 | 0.040 ms | 711.7 GB/s |
| QSA proj 5120×2048 | 0.019 ms | 615.3 GB/s |
| router 256×2048 | 0.003 ms | 179.7 GB/s（地板） |

链路里 proj 合计 609 GB/s（含两个 2048×4096 的 out 投影，后者孤立只有
355~420 GB/s），已到该几何的 86%。**投影只剩 10~15% 的余量**。
MoE 的 gu 490 / down 448 GB/s 是下一个缺口（孤立上限 711），理论省 0.9 ms。

### 5b.4 结论三：decode 注意力受并行度上限限制，不在 shuffle

N 扫描（M=1、H=16、Hkv=2、D=256、int8 KV，图内）：

| N | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|----|-----|-----|-----|------|------|------|
| us | 25.7 | 23.9 | 24.0 | 25.0 | 27.1 | 36.3 | 60.2 |

拆开两段：N=4096 时主核 50.6 us、combine 9.8 us（N=64 时 combine 2.1 us）。
主核固定 nsplit 扫描（N=4096）4/8/16/24/30 = 334/173/94/69/60 us，拟合
**时间 ≈ 1510/nsplit + 17 us** ⇒ 60 个 block 正好一 CU 一个，已经到并行度上限；
再快只能让每 CU 塞下 2 个 block（当前 114 VGPR、33.3 KB LDS，需要 ≤64 VGPR
且 ≤32 KB），或者减少每 token 的指令数。

两个假设被实测否证，记录在此避免重走：

- **「每 token 的 6 步蝶形归约是主因」**：把它整段去掉，N=4096 图内只从
  60.2 降到 50.9 us（−9.3 us），即 shuffle 只占 15%。gfx906 上一次
  `__shfl_xor` 在这个内核里约 19 周期，不是 100 周期。
- **「combine 是延迟链，全读进寄存器就快」**：把 UN=4 改成按 nsplit 全展开
  （32 个分片一次读，71 VGPR 无溢出），图内 N=4096 从 60.2 → 58.9 us，
  但 N=512 从 25.0 → 27.4；整链路四轮交替 A/B（同一可执行文件、只换
  `libace_be_hip.so`）**9.471/9.472/9.473/9.487 对基线 9.430/9.419/9.435/9.445**，
  即 +0.04 ms 的回退，已回退。combine 在链路里不是主因。

### 5b.5 结论四：这套几何上投机解码不划算（`bench_qwen4_mtp`）

| 工况 | ms | 每 token |
|------|----|----------|
| MTP 基线的单 token 前向（走 batch GEMV） | 13.076 | 13.08 |
| 一次前向验证 2 token | 19.920 | 9.96 |
| 一次前向验证 3 token | 25.812 | 8.60 |
| MTP head（一次草稿） | 1.427 | — |

接受率 0.8 时 84.3（1 草稿）/ 90.7（2 草稿）tok/s，**低于单列路径的 106 tok/s**。
原因有两层：专家权重随 token 线性增长（每 token 8 个专家，1.53 GB 摊不掉），
以及一次草稿的 MTP head 要 1.43 ms。同时注意：MTP 基线的 13.076 ms 比单列
路径的 9.407 ms 慢 3.6 ms，说明 **M=1 不应该走 batch GEMV**。

### 5b.6 由此得到的下一步优先级

1. **减少内核数**（地板 1.3~1.55 ms）：router+topk 合成一次发射（−48 次）、
   共享专家的 down 并进 `KTOP=9` 的 MoE down（−48 次）、rope 与 kv_quantize
   融合（−12 次）、resid 并进产生它的 GEMV（−96 次）。
2. **把 norm 并进消费它的投影 GEMV**（块内先算 inv_rms，再在主循环里乘上），
   可以整个去掉 96 次 norm 发射（0.748 ms 的 resid+norm 里，约 0.35 ms 是
   norm 自身）。代价是热路径每元素多一次乘。
3. **decode 注意力提到每 CU 2 个 block**（≤64 VGPR、≤32 KB LDS），主核
   50.6 us → 约 32 us，12 层省 0.22 ms。
4. **MoE 专家换 Q4_K/Q5_K**（1.53 GB → 0.76 GB）：这是与 Strata 最大的差距，
   但需要给 gu/down 两段加 4 位解包路径。

### 5b.7 out 投影（2048×4096）的 432 GB/s：另两个假设也被否证

`gdn out` / `qsa out` 是同一形状（N=2048、K=4096、Q8_PACKED、F16 激活），
图内单次 **0.022 ms = 432.5 GB/s**（9.4 MB）；同族 12352×2048 是 711.5、
head 248320×2048 是 757.5。48 次（36 + 12）合计 453 MB ≈ 1.06 ms，
是 proj 阶段 2.66 ms 里最大的一块，所以先攻它。两个假设都被实测否证：

- **「N=2048 时 RQ 应该是 2」**：把 host 与设备端两条 `rows_per_wave` 规则
  同步改成 K<=4096 也取 2，432.5 → **383.7 GB/s（−11%）**。与 v1.10 的
  旧注释一致（大 K 时 grid 只有 256 组，RQ=2 的行组数不够摊平尾部）。
- **「K=4096 的损失是激活被挤出 L1，搬进 LDS 就好」**：给 F16/BF16 入口
  也声明并传入 LDS 暂存（搬入时转 float，主循环不变），结果全线退步：
  out 432.5 → **367.6（−15%）**、12352×2048 711.5 → 663.1、
  5120×2048 613.4 → 537.4、router 179.7 → 121.0，head 不变。
  所以 v1.17.0「F16/BF16 无收益」不是漏测：代价在搬入/屏障/LDS 读取本身，
  不在 L1 压力。

结论：这条形状要提速只能改几何（例如同一 wave 连续吃两行、把行组按
DRAM 连续段切给 block），不是开关级调参；留作单独评估。

### 5b.8 router GEMV 与 top-K 融合（v1.39.0，已实施）

§5b.2 的第一条结论是「每内核发射 2.5~3 us，减少内核数是主要杠杆」，最直接
的一处是 MoE 路由：每层一次 `2048 -> 256` 的 Q8_PACKED 单列 GEMV（图内
3.4 us）紧跟 256 个 logit 的 top-8 softmax（图内 6.68 us，其中真正的工作
只有约 4 us）。融合成一个内核后省掉后面那次发射。

做法（`src/hip/hip_builtin_gemv.cpp` 的 `builtin_gemv_q8_topk_*`、host 在
`src/hip/hip_builtin_kernels.c`）：GEMV 的每个块结束时 `__threadfence()` +
`atomicAdd` 计数，抢到最后一个的块做 top-K 收尾并顺手把计数清零（留给下一次，
所以设备端计数器只需在分配时清一次）。因为收尾时其余块已经返回，收尾段里
**不能有 `__syncthreads`**：`src/moe_device.h` 的 top-K 主体因此改成按 lane
显式参数化、归一化段由 lane 0 一次算完（原来是「屏障 + 每 lane 各乘一个」，
数值逐位不变）。

- `include/ace.h` 新增 `ace_builtin_gemv_topk`（Q8_PACKED 权重、logits 类型
  与激活一致）。CPU/OpenCL/Vulkan/CUDA 以「GEMV + topk」两步等价实现，
  只有 HIP 走融合内核（形状不满足时 HIP 也自动退回两步）。
- 实测（MI50 gfx906，`bench_qwen4_decode HIP`，同一可执行文件、`QWEN4_FUSE`
  开关交替三轮，每次 3 token）：
  **9.440 / 9.440 / 9.430 → 9.325 / 9.336 / 9.330 ms**（105.9 → 107.2 tok/s，
  −0.105 ms，即每次融合省约 2.2 us）。
- 顺带修掉一个真实的健壮性缺陷：logit 为 NaN 时所有比较都为 false，K 轮选
  不出候选，下标停在 `INT_MAX`，调用方（MoE 的 gu/down 用它取专家行）直接
  越界。现在加载 logit 时把 NaN 当 `-inf`（`ace_topk_sane`），有限输入的
  结果逐位不变。这个问题是 `bench_qwen4_decode` 用随机字节填充激活时暴露的
  （rmsnorm 之后整条链路都是 NaN）。
- 同一轮把 bench 的激活/缩放/状态类缓冲改成有限值填充（字节数与访存完全
  不变）：随机字节填充会让 router 的 logits 全变 NaN，MoE 于是只读到一个
  专家矩阵，top-8 的字节数就失真了。改前改后基线都是 9.43~9.44 ms，说明
  只影响数据、不影响计时。
- 验证：`ctest` 24 项里 22 通过，`LLM_Ops_Test` 46 passed / 1 failed
  （`moe decode ffn FLOAT32 [CPU]`，改动前同样失败）、`LLM_Kernel_Test` 300 s
  超时（同样预存在）。未测：CUDA/OpenCL/Vulkan 的融合入口（这三个后端走
  两步等价实现，语义同原有路径）。

### 5c. 2026-12-23：与 Strata 的同机同工况基线 + 原生 K-quant 专家 decode（v1.40.0）

同一天、同一台机器（MI50 32GB gfx906、Ultra 7 265K、45 GiB 内存）上两边各测一遍。
Strata 用它的仓库脚本（`tools/start-chat.sh` + `tuning/best.json`，纯 gfx906、
`--kv int8 --expert-cache auto`、MTP 草稿），测法用它的 `bench/decode_ab.py` 与
`bench/prefill_ab.py`（9 次 decode 取中位、prefill 每个长度 3 次取中位）。

| 工况 | 结果 |
|---|---|
| Strata decode（MTP 投机，接受率 33%，1.01 token/窗口） | **71.6 tok/s**（61.7~75.0），14.34 ms/窗口 |
| Strata prefill（1K / 4K / 16K） | **1132 / 1458 / 1513 tok/s** |
| ace decode，专家 Q8_PACKED（3.75 GB/token） | **105.2 tok/s**（9.51 ms/token） |
| ace decode，专家 Q4_K 原生（2.96 GB/token） | **101.3 tok/s**（9.88 ms/token） |

Strata 这个 71.6 是**今天**的读数，比它文档里的 115.9 tok/s 低不少（那组是
Qwen3.8 + DFlash2 的窗口；本机只有 MTP，接受率 33%，tokens/window 1.01）。
所以门槛按同日读数算：**decode 上 ace 已不低于 Strata（101~105 对 71.6）**；
prefill 在 ace 侧还没有端到端口径的数字（见下面的开口项）。

**v1.40.0 的原生 K-quant 专家 decode**（`ace_llm_moe_gu_kq` / `ace_llm_moe_down_kq`，
权重是 GGUF 原始块，解码器复用 `AceQ4K/Q5K/Q6KFastDec`；真实 UD-Q4_K_M 的
121 个专家张量里 Q4_K 48 / Q5_K 49 / Q6_K 8 / IQ4_XS 16）：

- 正确性：`test_llm_ops` 新增「moe decode kquant」，用**独立的主机反量化参考**
  （Q4_K/Q5_K 按 GGUF 布局逐元素、Q6_K 按本仓的块首缩放布局）对拍 H=2048、I=512、
  F32/F16/BF16 × 三种格式，HIP 全过（F32 相对误差 ~1e-7、F16/BF16 只受存放精度限制）。
- 几何调优（rocprofv3 逐内核读数；48 层，每次前向 96 个 gu + 96 个 down 调用）：

  | 版本 | gu | down | 说明 |
  |---|---|---|---|
  | 首版（1 行/wavefront） | 36.30 us | 31.33 us | 48/64 VGPR，gu 480 块、down 128 块 |
  | gu 4 行 / down 8 行共享激活 | 64.62 us | 58.21 us | **更慢**：136/140 VGPR，占用掉到 1/3，块数掉到 64/16 |
  | down 激活搬 LDS + 4 行 | 36.61 us | 34.34 us | LDS 8 KB，块数仍只有 32 |
  | **down 激活搬 LDS + 2 行（保留）** | 36.61 us | **26.53 us** | down 比首版快 15% |
  | Q8_PACKED 参照（dn16/down） | 38.54 us | 21.04 us | 每 token 1.53 GB 专家权重 |

  端到端（同一台机器、同日、`QWEN4_EXP_FMT` 切换）：

  | 专家权重 | ms/token | tok/s | 每 token 权重 |
  |---|---|---|---|
  | Q8_PACKED | 9.365 | **106.78** | 3.75 GB |
  | Q4_K 原生 | 9.473 | **105.56** | 2.96 GB |
  | Q5_K 原生 | 9.772 | 102.34 | 3.13 GB |
  | Q6_K 原生 | 10.290 | 97.18 | 3.31 GB |

  也就是说：字节数降了 21%，耗时只差 1.2%——**带宽收益没有兑现**（Q8 是 400 GB/s，
  Q4_K 是 312 GB/s）。两条否证记录：①「多行共享激活」在这个 GPU 上被寄存器占用反噬
  （RQ=4/8 时 VGPR 136/140，wavefront 占用从 ~20 波掉到 7 波，块数也塌了）；
  ②「激活搬 LDS」只对 down 有 15% 收益，gu 没有动（gu 的激活是 4 KB、权重 2.3 KB，
  比 down 的 1 : 3.5 好得多）。
- 根因（读数明确）：Q4_K 的 32 元素/lane 布局下，**每 16 B 量化字要配一次 16 B 的块头
  读取**，且 low/high 半字节分组的两个 lane 读同一段字节（wave 级广播浪费一半通道），
  于是同样的 L1 请求数只搬了一半的字节；Q8_PACKED 每 16 元素一次 uint4 + 一个 float
  缩放，命中率天然好。这与 `§3.6c` 里 K 量化 GEMV 只有 168 GB/s 是同一件事。
- 下一步（按预期收益）：把 Q4_K 在**加载时 repack 成「Q4_PACKED」**——半字节按 16
  元素一组预先排好、每 32 元素一个 fp16 缩放，于是热循环可以复用现成的 Q8 路径
  （uint4/uint2 加载 + int8 点积），不再有块头读取与广播浪费；磁盘上仍是 GGUF 原始
  权重，字节数不变。IQ4_XS 解码器与 Q6_K repack 同批做。
- 未实现的后端：CPU / OpenCL / Vulkan 目前没有这条路径（返回 NOT_SUPPORTED），
  CUDA 只差入口与注册；Q6_K 的块布局是本仓的「缩放前置」变体，直接喂 GGUF 原始
  Q6_K 张量前需要 repack，IQ4_XS 还没有解码器（16/121 个专家张量）。

**开口项（已补，见 §5d）**：ace 侧原先没有端到端的 prefill 基准
（`bench_qwen4_decode` 只跑 1 token 前向）。`tests/bench_qwen4_prefill.c` 补上了
这一项，以及它与 Strata 的可比性核对。

## 5d. 2026-12-23：ace 侧的端到端 prefill 口径（v1.41.0）

`tests/bench_qwen4_prefill.c`（`bench_qwen4_prefill HIP <M> <iters>`）把一次
**M 行前向**按真实数据流串起来，与 `bench_qwen4_decode` 同一套几何、同一份合成
权重约定（只对时间 / 字节 / FLOPs 负责）：

- 投影与共享专家走稠密 GEMM（`builtin_gemm`，M 行一次发射），路由专家走分组
  GEMM 链路（route -> tile_alloc -> gather -> gate/up -> swiglu -> down -> combine，
  每层各一次发射），注意力走 `builtin_attention` 的 M 查询 causal 路径；
- GDN 用 `builtin_gdn_scan` 一次推进 M 个 token；
- LM head 只算**最后一个位置**（真实 prefill 只需要一个 next token 的 logits）。

**与 Strata 读数的可比性核对**（同日同机 MI50、UD-Q4_K_M、KV int8）：

| Strata 读数 | 来源 | 与本口径的差异 |
|---|---|---|
| 1132 / 1458 / 1513 tok/s @1K/4K/16K | 2026-12-23 本机 `bench/prefill_ab.py` | 同一模型几何与量化；它含 tokenize/首 token 等端到端开销（对 tok/s 是减分项），权重是 4 位 K-quant 解表到 F16 |
| 1331 / 1330 / 1311 tok/s @3.9K，1417 @8.4K | `bench/results/2026-12-17-cross-backend-split.md`（单卡 MI50 列） | 同上，另加 `--spec 6` 等 decode 专用开关（不影响 prompt_ms）；**这一列与 1458 属于同一量级，取 1330~1458 作为 4K 门槛** |
| 179-183 MB/session、split 1.15x | 同上 | 跨后端交接，与单卡 prefill 不可比 |

Strata 的 4K prefill 墙钟 ≈ 2.9 s，按本 bench 的 FLOPs 口径（`pf_flops`：
投影 12.0 + 专家 9.9 + 注意力 1.65 + GDN 0.46 TFLOP ≈ 24 TFLOP）折算端到端
**≈8.3 TFLOPS**。

**ace 现状**（`QWEN4_PREFILL_TM=8`，2 次平均）：

| M | 墙钟 | tok/s | 有效 TFLOPS | Strata 同日 | 差距 |
|---|---|---|---|---|---|
| 1024 | 1.51 s | **680** | 3.99 | 1132 | 1.66× |
| 4096 | **6.62 s** | **619** | **3.81** | 1458 | 2.35× |
| 16384 | 44.3 s | **370** | 2.73 | 1513 | 4.1× |

三个长度都跑同一套内核，M 越大差距越大，原因就是下面两条根因里的第二条：
注意力的 FLOPs 随 M² 增长，而它在 D=256 上没有 flash 路径。16K 时注意力一项
≈28 s（占 44.3 s 的 63%），MoE ≈3.6 s。

**4K 的逐阶段代价**（`QWEN4_PREFILL_ABLATE=1`，关掉一类阶段重跑，差值即代价）：

| 阶段 | ms | 占比 | 该阶段的 TFLOPS |
|---|---|---|---|
| MoE 路由专家（分组 GEMM 全链） | 3557 | 53.8% | 2.8 |
| 注意力（12 × QSA，causal 4K） | 1774 | 26.8% | 0.93 |
| 投影（含 router） | 836 | 12.6% | 14.4 |
| GDN 扫描 | 238 | 3.6% | 1.9 |
| 共享专家 | 96 | 1.4% | 12.9 |
| 其余（norm/rope/kv/head/采样） | ≈20 | 0.3% | — |

两条根因（都有读数）：

1. **稠密 `builtin_gemm` 的 Q8_PACKED 内核只有 0.14 TFLOPS**。首版把投影也挂在
   Q8_PACKED 上（与 decode 一致），M=256 的 GDN 投影一次 92 ms，整次前向
   18.0 s；换成「权重解表成 F16 + 稠密 GEMM」（真实引擎与 Strata 在 prefill 前
   都是这么做的，见其 `STRATA_HIP_PROMPT_F16`）后同一形状 1.9 ms，整次前向
   472 ms。根因在 `src/moe_device.h` 的 `ace_gemm_i8_body` / `ace_gemm_i8_a8_body`：
   一个线程管 4 行输出，权重逐字节解包、激活逐字节取出，纯粹是标量循环——
   **prefill 的 Q8_PACKED 稠密 GEMM 目前没有可用实现，P1 的 rocBLAS 互操作要补的
   就是它**。
2. **注意力在 D=256 上不走 flash**。`hip_builtin_kernels.c` 的 flash 选路条件
   是 `D <= 128 && M >= 16`，Qwen4 的 QSA 是 D=256，于是 4K prefill 落到
   GEMM 式路径（物化 score、KV 分片），每层 148 ms、0.93 TFLOPS，占端到端 27%。
   §3.4b 的 flash 数字（M=128/N=2048/D=128）在这条链路上拿不到。

**下一步（按可省时间排序）**：
1. **flash 注意力支持 D=256**：16K 上可省 ≈25 s、4K 上 ≈1.5 s。Qwen4 的 QSA 就是
   D=256，这条限制让长 prompt 直接退到物化 score 的路径，是当前最大的一项。
2. **MoE 分组 GEMM 从 2.8 提到 ≥8 TFLOPS**（4K ≈2.4 s，16K ≈2.7 s）—— 两个窄形状
   （N=512 的 gate/up、K=512 的 down）与 tile 几何要重做。
3. **prefill 形状的 Q8_PACKED 稠密 GEMM**（P1 的 rocBLAS 互操作）：现在靠"解表成
   F16"绕过，已经到 14.4 TFLOPS，不是瓶颈；但权重 4 位时解表要多读一倍字节，
   长 prompt 的带宽项要复核。
4. 三项都做到位后 4K 约 2.7~2.9 s ≈ 1450~1500 tok/s，才谈得上与 Strata 打平。

### 5d.1 已做的两项：激活量化与 MoE 路由换成并行内置内核

用 rocprofv3 抓 M=1024 一次前向的逐内核时间（`--kernel-trace`，两次前向的合计）
才发现除了三个分组 GEMM，还有两个"看起来很便宜"的项：

| 内核 | 次数 | 合计 | 单次 |
|---|---|---|---|
| `builtin_moe_gemm_f16`（gate/up/down） | 288 | 1.038 s | 3.6 ms |
| `ace_llm_quantize_q8`（DSL 版） | 192 | 0.505 s | 2.6 ms |
| `builtin_moe_route`（单块版） | 96 | 0.370 s | 3.9 ms |
| `builtin_gemm_dense_f16` + rocBLAS（投影） | 528 | 0.623 s | — |
| `builtin_attention_gqm2_f16`（非 flash） | 24 | 0.245 s | 10.2 ms |

两项的根因都在几何上，和算子语义无关：

- **`ace_llm_quantize_q8` 的 DSL 版**是"一工作项一个 32 元素块、块内标量循环"，
  在 M*K_top 行上只有 **19 GB/s**（一次 2.6 ms，每层两次、48 层 ≈0.25 s/pass）。
  换成同名内置内核（4 个相邻 lane 管一个 32 元素块，块内两次 `k_shuffle_xor`
  归约 amax，无 LDS、无屏障；`ACE_BUILTIN_QUANTQ8_SRC`）。
- **`builtin_moe_route` 是单块**：每个线程负责若干专家、对每个专家把 total=T*K
  个位置整个扫一遍（O(E·T·K)，只有一个 CU 在跑）。换成两个内核
  （`_cnt`：LDS 原子加直方图 + 前缀和；`_map`：一个 wave 管一个专家、每 lane 连续
  分段 + 段内顺序写），组内顺序仍是 (t,k) 扫描序，与 CPU 参考逐位一致。

结果（同一台机器、同日、`QWEN4_PREFILL_TM=8`）：

| M | 改前 | 改后 | 提升 |
|---|---|---|---|
| 1024 | 1.51 s / 680 tok/s | **1.09 s / 938 tok/s** | +38% |
| 4096 | 6.62 s / 619 tok/s | **4.99 s / 820 tok/s** | +32% |

改后 4K 的剩余构成（按上面那次抓取的同一口径外推）：MoE 分组 GEMM ≈2.1 s、
注意力 ≈1.5 s、投影 ≈0.84 s、GDN ≈0.24 s、其余 ≈0.3 s。也就是说 §5d 的两条主线
（分组 GEMM、D=256 的注意力）就是剩下的全部。

### 5d.2 D=256 的 prefill 注意力改走分块的 GEMM 式路径

**根因不在算子，在选路**：`hip_builtin_kernels.c` 里 gqa 系列（`gqm2`）排在
flash 与 GEMM 式路径之前，只要它能启动就直接返回。`gqm2` 是给投机验证那种小 M
设计的（2 token 一个 block），Qwen4 的 QSA（D=256）在 prefill 上却一律落到它：
M=1024 时每层 10.8 ms、0.8 TFLOPS。而 GEMM 式路径（S=Q·Kᵀ → softmax → O=P·V，
gq 个 q head 共享一份 K/V）本来就支持 D≤256，却因为**一次物化全部 M 行的 S/P**
（gq·M·N 个 float，4K 就要 6.1 GB、16K 24 GB）被 `need <= 1 GB` 的守卫挡掉，
在 prefill 规模上永远走不到。

两处改动（`src/hip/hip_builtin_kernels.c`）：

1. **选路**：`gemm_first = D>128 && M>=64` 时跳过 gqa 系列，交给 GEMM 式路径。
   D≤128 保持原顺序（flash 在 GEMM 之前，M=128/N=2048 实测 flash 更快）。
2. **M 方向分块**：按内存预算（起点 512 行，按实际 `need` 折半，上限 768 MB）
   逐块算行区间 `[m0, m0+mc)`，第 c 块只看到 `Nv = N - M + m0 + mc` 个 KV 位置
   ——softmax 里的 `cur = Nv - mc + m` 正是整块一次算完的 `N - M + m0 + m`，
   causal 语义逐位不变。K/V 只反量化一次（Kh 按 `[hk][n][d]` 排布，第 c 块要的
   `0..Nv-1` 是它的连续前缀），Q 每块转一次。
   非 causal（window）不分块：那种形状每行看得到全部 N，`cur` 只用来定左边界，
   分块会改掉它。

同机同日、`QWEN4_PREFILL_TM=8`、2 次平均：

| M | 改前 | 改后 | attention 单项 | Strata 同日 | 差距 |
|---|---|---|---|---|---|
| 1024 | 1.09 s / 938 tok/s | **0.986 s / 1038 tok/s** | 129.9 → **28.8 ms**（4.5×） | 1132 | 1.09× |
| 4096 | 4.99 s / 820 tok/s | **3.44 s / 1192 tok/s** | 1778.6 → **221.9 ms**（8.0×） | 1458 | 1.22× |
| 16384 | 37.72 s / 434 tok/s | **15.58 s / 1052 tok/s** | 27.9 s → **3.05 s**（9.1×） | 1513 | 1.44× |

折算的注意力算力：4K 的 12 层 QSA 从 0.93 TFLOPS 提到 **7.4 TFLOPS**
（causal 有效 FLOPs 1.65 TFLOP / 0.222 s），与 flash 在 D=128 上的 9.1 TFLOPS
同一量级；16K 是 6.6 TFLOPS。分块形状：4K 每块 512 行（8 块）、16K 每块 128 行
（128 块），每块三次稠密 GEMM × Hkv(=2) 次发射，S 的 GEMM 形状是
`(gq·mc) × Nv × D`。

正确性：`test_llm_kernels` 新增三条 D=256 用例（M=64 单块、M=520 两块 causal、
M=520 两块非 causal window），与 host 参考逐元素一致；`ctest` 24/24、
`test_moe_ops` / `test_llm_ops` 全绿。

## 5e. 2026-12-23：与 Strata 的 kernel 级逐段对照（同机、同权重、同 prompt 长度）

§5d 之前所有 tok/s 都是**48 层**口径，而真实模型的 GGUF 元数据是
`qwen4exp.block_count = 41` / `nextn_predict_layers = 1`，即 40 层 trunk 加 1 层
MTP 草稿层（Strata 的 `pack-trunk40` 与引擎日志 "40 of 40 layers" 也是 40 层）。
本节统一改到 40 层，两个口径的数字不可直接比（同一套内核，40 层比 48 层少 17%
的层数）。

### 5e.1 两边的取数方式

**ace 侧**：`bench_qwen4_prefill HIP <M> 1`，`QWEN4_PREFILL_PROFILE=1`（每次发射
前后各同步一次，如实测与墙钟差 ≤0.5%，因为发射次数少、同步开销可忽略），
`QWEN4_PREFILL_TM=8`。一次前向 M 行，投影/共享专家走稠密 GEMM，路由专家走分组
GEMM 全链，注意力走分块 GEMM 式路径，GDN 走 `builtin_gdn_scan`。

**Strata 侧**：不经过 server，直接跑引擎的 prompt 路径并用 rocprofv3 抓逐内核时间：

```sh
rocprofv3 --kernel-trace -f csv -o /tmp/pf_4096 -- \
  /tmp/strata_pf.sh /tmp/tok_4096.txt      # 参数见下
```

参数与 `strata-gfx906-qwen4.json` + `tuning/best.json` 一致（`--kv int8
--kv-resident 20480 --expert-cache auto --vram-reserve-mib 512 --max-context
262144 --prefill auto --native/-native-dense-gguf/-ple-gguf/-expert-profile`
同一份文件，外加 `STRATA_Q8_PACKED=1 / STRATA_HIP_PROMPT_F16=1 /
STRATA_RDNA2_SGEMM=all / STRATA_GR_FUSE=1 / ...` 全套），只去掉 `--serve` 专属项，
一次 `generate` 读一个 prompt 后只生成 1 个 token。

**这份 trace 与 1132/1458/1513 tok/s 是同工况**：trace 的内核总时间是
1K **868 ms**、4K **2815 ms**、16K **11127 ms**，折算 1179 / 1455 / 1472 tok/s，
与基线差 ≤3%（基线里 PLE 表命中、trace 有采样开销，两个方向相抵）。

两处**不能混进对照**的项，下面所有 Strata 数字都已把它们排除在内核时间之外：

- **PLE 表**（每层一次 n-gram 行查表，10.7 GiB 常驻 RAM）：合成 token id 的随机性
  会让它冷读到 4K 859 ms、16K 6465 ms（热起来后 1K 只要 1.4 ms）；真实文本重复
  度高，基线里这项接近 0。内核 trace 里它表现为 `widen_rows_f16_fast` 等搬运内核
  与主机空档，已单列。
- **CPU 专家池**：`--expert-cache auto` 把 10240 个专家全部驻 VRAM，prompt 期间
  CPU 池 0 次派发（引擎日志 "on the CPU 0 (share 0.00)"），所以没有跨 PCIe 的项。

### 5e.2 逐段耗时（同一批 prompt，1K/4K/16K，单位 ms）

| 段 | 1K ace | 1K Strata | 倍 | 4K ace | 4K Strata | 倍 | 16K ace | 16K Strata | 倍 |
|---|---|---|---|---|---|---|---|---|---|
| 专家 GU（gate+up） | 339.1 | **192.4** | **1.76×** | 1128.5 | **481.6** | **2.34×** | 4362.1 | **1683.3** | **2.59×** |
| 专家 DOWN | 136.2 | **75.8** | **1.80×** | 487.3 | **333.5** | **1.46×** | 1893.2 | **1379.5** | **1.37×** |
| 注意力（10 层 QSA） | 23.0 | 55.1 | 0.42× | **186.2** | 448.5 | 0.42× | 2542.1 | 2218.1+225.2 | 1.04× |
| GDN（30 层） | 55.6 | 65.3 | 0.85× | 220.5 | 248.9 | 0.89× | 906.0 | 989.5 | 0.92× |
| 稠密投影 + 共享专家 + router | 272.7 | 317.2+7.4 | 0.84× | 836.9 | 989.4+7.4 | 0.84× | 3217.5 | 3711.6+90.1 | 0.85× |
| 残差 + norm（融合） | 5.1 | 27.2 | 0.19× | 12.9 | 87.5 | 0.15× | 41.9 | 316.2 | 0.13× |
| memset/fill（引擎内部的清零） | — | 98.4 | — | — | 159.6 | — | — | 427.7 | — |
| **合计（内核时间）** | **833** | **868** | 1.04× | **2875** | **2815** | 1.02× | **12944** | **11127** | 1.16× |

rope/kv 写入、head 与采样两边都在小量级：ace 1K/4K/16K 是 1.8 / 3.9 / 12.1 ms，
Strata 是 3.1 / 3.1 / 35.3 ms（其中 kv 的环形写 0.7 ms）。Strata 的 memset/fill
是引擎自己的缓冲区清零（16K 上 428 ms、3.8%），ace 没有对应项（缓冲区复用不重新
清零），这一列不计入任何一侧的算子比较。

**「残差 + norm」这一行不是 ace 的胜利**：Strata 的这组里含超连接
（hyper-connection，模型每层 4 路 `hc_*` 低秩读写，跑在
`gr_write_norm_rs_kernel` / `gr_mix_r_kernel` / `gr_read_*` 上），ace 的基准没有
建模这一路，所以它少算了工作量。同理 `--ple-gguf` 的逐层 n-gram 表 ace 也没做。
这两项都记在 §6 的局限里，不并入算子对照。

折算 tok/s：1K ace 1246 / Strata 1179、4K 1431 / 1455、16K 1263 / 1472。
Strata 的注意力在 16K 列了两个数：分块注意力 2218 ms + 稀疏 indexer
（`block_scores_kernel`，模型的 `attention.indexer.top_k = 2048`）225 ms，
**ace 侧没有 indexer，走的是 dense 注意力**，所以 16K 这一行对 ace 是偏乐观的。

### 5e.3 形态表（同一个 MoE 链，两边的组织方式）

| 环节 | Strata（gfx906 上实际跑的 `i8b_kernel` / `i8_kernel`） | ace（`ace_moe_gemm_i8_body`） |
|---|---|---|
| 权重格式 | 直接吃 GGUF K-quant（Q4_K 12 / Q5_K 13 / Q6_K 14 / IQ4_XS 23），内核里解 | Q8_PACKED（每元素 1.156 B），内核里解 |
| 激活格式 | q8_1 块（`{float d; int8 q[32]}`，MMQ 的量化数），**进 LDS**，每块只量化一次 | int8 + 每 32 元素一个 fp32 scale，量化后放全局内存，内核再逐块取 |
| tile 行数（一次解码权重覆盖的 (token,专家) 行数） | **128 行**（`I8B_BM`）；`i8_kernel` 的 tile 按 TM=2/3/4 × 32 行 | **8 行**（TM=8，受 LDS 限制） |
| K 方向分块 | 每 stage 64 个值（`i8b`）/ 128 个值（`i8`），权重按 stage 解成 int8 进 LDS，双缓冲 | 每 lane 一次取满 128 B（4 个 32 元素块 = 8 个 int4），4 个 int32 累加器，权重不进 LDS |
| 每 lane 负责什么 | 8 元素切片、2 个权重行/线程（tile-8 变体），对 128 行的寄存器 tile 做 dp4a | 一个输出列，对该列的 8 行做 dp4a |
| 权重解码次数（每层、每专家） | 4K 1 次、16K 4 次（= 行数/128） | 4K 16 次、16K 64 次（= 行数/8） |
| gate/up | **一个内核**：一个线程持同一 feature 的 32 门行 + 32 上行，epilogue 直接算 SwiGLU 并把 H 量化成 q8_1，H 不落内存 | **两个内核**（gate、up 各一次），再两次独立内核做 swiglu、量化 H |
| down | 单独一次发射，`grid.y = n_embd/64 = 32` 个输出块，输出 FP32 | 单独一次发射，128 列一块 |
| LDS / 块大小 | `i8b` 约 53 KB/块、256 线程（4 个 wave），每 CU 1 个块 | 18 KB/块、128 线程，每 CU 3 个块 |
| 输出 | gate/up 走 H 的 q8_1；down 直接 FP32 到 combine | 同 |

### 5e.4 差在哪、差几倍、是形态还是实现

**结论：落后只落在专家 GEMM，而且是形态问题，不是实现问题。**

- **专家 GU：1.76× / 2.34× / 2.59×（1K/4K/16K），唯一显著落后的段。**
  根因是「一次解码的权重覆盖多少行」：ace 一个 tile 只覆盖 8 行，Strata 覆盖
  128 行，于是**同一个权重块被解码的次数是 16 倍**（4K：ace 16 次/专家、Strata
  1 次；16K：64 次 vs 4 次）。ptx 级看，权重块解出来的成本（K-quant 的位解包 +
  两组整数 scale + 一次 fp32 fma）与 dp4a 本身同量级，所以复用行数直接决定
  ALU 里有多少比例在做有用的乘加。
  另外 Strata 把 gate 与 up 融合进一个内核、SwiGLU 与 H 的 q8_1 量化都在 epilogue
  完成；ace 是 4 次发射、H 落内存再读回（4K 时 H 是 32768×512 的 FP16 = 33.5 MB，
  一去一回 67 MB，约 0.1 ms/层，不是主因但与主因同向）。
- **专家 DOWN：1.37×~1.80×。** 同一形态问题，但 down 的 K 只有 512（一行权重
  512 B），每 stage 就能把整行装进 LDS，解码成本占比低，所以差距比 GU 小。
- **注意力：ace 在 1K/4K 快 2.4×，16K 持平。** 这一项 ace 已经不比 Strata 差，
  差距来自 Strata 的 16K 用了稀疏 indexer 而 ace 是 dense——**这一项不需要移植
  Strata 的做法**（它快的部分 ace 用分块 GEMM 已经拿到）。
- **GDN、投影、共享专家：ace 持平或更快**（0.84×~0.92×）。投影之所以能持平，
  是两边同一条路（权重解表成 F16 + rocBLAS / 自研 dense F16 GEMM）。
- 因此「ace 的 prefill 为什么不如 Strata」的答案只有一条：**专家 GU 的 tile
  行数 8 vs 128**。4K 上它值 647 ms（2.34× 的那部分），16K 上值 2679 ms，
  正好是整个 16K 差距（12944 vs 11127 = +1817 ms）的量级。

### 5e.5 两段的 roofline（同一批 prompt，MI50）

FLOPs 口径：每层每行 gate+up = 2×2×512×2048、down = 2×2×2048×512，
行数 = token 数 × top-8，层数 40。

| 项 | 4K 计算量 | ace | Strata | 差 | 权重流量（下限） | ace 有效带宽 | Strata 有效带宽 |
|---|---|---|---|---|---|---|---|
| 专家 GU | 5.50 TFLOP | 4.87 TFLOPS | **11.42 TFLOPS** | 2.34× | 24.8 GB | 22 GB/s | 52 GB/s |
| 专家 DOWN | 2.75 TFLOP | 5.64 TFLOPS | **8.24 TFLOPS** | 1.46× | 12.4 GB | 25 GB/s | 37 GB/s |
| 16K 专家 GU | 22.0 TFLOP | 5.04 TFLOPS | **13.07 TFLOPS** | 2.59× | 24.8 GB | 5.7 GB/s | 14.7 GB/s |

按本仓库沿用的 INT8 峰值口径（26.5 TMAC/s = 53 TFLOPS，见 §0），Strata 的 GU 是
峰值的 **25%**、ace 是 **9%**；若按 AMD 标称的 26.5 TOPS（= 13.25 TMAC/s）算，
两者分别是 49% 与 18%。两个读法的差别只是 dp4a 是 1 还是 2 MAC/lane·cycle，
**相对关系不变**：ace 的 GU 只有 Strata 的四成。

带宽两项都远低于 HBM 实测 685 GB/s（最高 52 GB/s，7.6%），所以**这不是带宽题**：
同一批权重被反复解码，瓶颈在解码 ALU 与每 tile 的复用，而不在把权重读进来。

### 5e.6 可执行的改法（只改落后的一段，借鉴来源写在括号里）

1. **把专家 GEMM 的 tile 行数从 8 提到 64/128，权重解出来的 int8 块进 LDS。**
   按 Strata `i8b_kernel` 的形状（`engine/src/kernels/cuda/i8_expert.cuh`：
   `I8B_BM=128` 行、`I8B_KS=64` 个 K 值一个 stage、256 线程、双缓冲 LDS 约 53 KB，
   每 CU 1 块），ace 现有的 `ace_moe_gemm_i8_body`（`src/moe_device.h`）里
   `TM_MAX=8` 的约束来自"激活量化块放 LDS"，把权重也放进 LDS 之后激活只占
   128×64 B×2 = 16 KB，剩下的给权重，54 KB 的 LDS 够用。
2. **gate 与 up 融合成一个内核**：一个线程持同一 feature 的 gate/up 行，epilogue
   直接 SwiGLU + 量化 H（同上文件的 `GU=true` 分支），省一次发射、一次激活读、
   两次全量 H 访存。
3. **DOWN 同样 tile 化**（K=512 一个 stage 装完，LDS 需求更小）。
4. 接口不动：`ace_builtin_moe_gemm(dev, dt, wfmt, afmt, E, N, K, TM, cap, ...)` 的
   签名与语义不变，只改 `src/moe_device.h` 的内核主体与后端发射时的
   LDS/线程数选择，跨设备抽象不引入单卡分支。

预期（按 §5e.5 的下限）：4K 的专家 GU 从 1128 ms 落到 ≈490 ms，16K 从 4362 ms
落到 ≈1700 ms；加上 DOWN 的收益，4K 端到端 ≈2.3 s（≈1780 tok/s）、16K ≈8.9 s
（≈1840 tok/s）。这两条要在实现后用同一套 bench 复测，做不到就回退。

## 6. 局限说明
- §1~§3 的单核数字来自 `bench_strata`/`bench_moe_gemm`；**端到端已有实测**
  （v1.18.0 起 `tests/bench_qwen4_decode.c`：48 层 + LM head + 采样按真实数据流
  串起来，v1.24.0 为 9.50~9.59 ms/token = 104.3~105.3 tok/s、有效权重带宽
  394 GB/s，见 docs/BACKEND_STATUS.md 的端到端小节）。端到端用合成权重，
  只对时间/字节负责；每 token 读 3.75 GB 权重，与真实 UD-Q4_K_M 同量级但不是
  同一个 checkpoint。
- Strata 的数字来自其仓库文档（不同日期、同一台 MI50），不是同场 A/B；
  它的 115.9 tok/s 含 DFlash2 投机（一次前向验证 2~3 token），按 2.5 token/前向
  折算约 21 ms/前向。**同工况（都不投机）的前向时间 AgierCompute 现在快约
  2.2 倍，但 tok/s 这个数字上仍不如它——要把两者对齐必须先做投机解码。**
- bench 的 GB/s 列按「每 tile 读取量」计，不等于 DRAM 实际流量；本文 §3 的内存
  下限按「实际权重/KV 字节数」重算过。MoE 的流量现按有效 tile 数（而非全部 E 个
  专家）统计，decode 窗口已去掉重复专家造成的虚高。

## 7. 外部 BLAS 互操作（v1.9.5）

Strata 的 prompt 路径直接调 rocBLAS（`STRATA_HIP_PROMPT_F16` + 实测解表），
这是我们之前缺的一环。现在已接入，但**对使用者完全透明**：没有新增接口，
仍然是同一个 `ace_builtin_gemm` 调用，只是 `fmt` 传稠密权重格式
（`ACE_DTYPE_FLOAT32` / `FLOAT16` / `BFLOAT16`，权重布局 `w[N, K]`）。

- HIP 后端内部把稠密 `builtin_gemm` 交给 rocBLAS（`rocblas_gemm_ex`）。
  行主序按列主序 BLAS 的标准做法换位调用（`C^T = B^T A^T`），不做转置拷贝。
- 构建期探测 rocBLAS（`src/hip/CMakeLists.txt`）：找不到时不注册这条快路径，
  行为与改动前一致（返回 `ACE_ERROR_INVALID`），量化路径完全不受影响。
- 正确性：`M=64 K=128 N=96` 的 FLOAT16 用例与 CPU 参考逐元素完全一致
  （max abs err = 0）。

实测（MI50，MI50 的 FP16 峰值 26.5 TFLOPS）：

| 形状（FLOAT16 稠密） | 自研 `k_gemm_tile` | rocBLAS（`builtin_gemm` 稠密） | 加速 |
|---|---|---|---|
| 512 × 4096 × 4096 | 4.58 TFLOPS | **7.50 TFLOPS** | 1.64× |
| 512 × 2048 × 1024 | 4.31 TFLOPS | **9.46 TFLOPS** | 2.19× |
| 4096 × 2048 × 2048 | — | **13.78 TFLOPS**（FP16 峰值 52%） | — |
| 128 × 4096 × 4096 | — | 6.35 TFLOPS | — |
| 1 × 4096 × 4096 | — | 0.12 TFLOPS（GEMV 形状，rocBLAS 不擅长） | — |

结论：prefill 的稠密投影（attention QKV/O、shared expert）现在可以走 rocBLAS，
达到 FP16 峰值的 30–52%；`M = 1` 的 decode 形状不要走这条路（rocBLAS 的 GEMV
比自研 GEMV 慢，decode 仍用 `builtin_gemv` / 量化路径）。

## 8. 自研稠密 GEMM（v1.9.6）

目标：不把性能完全押在 rocBLAS 上，自有 kernel 至少要在 Qwen4 最关键的
prefill 投影形状上打平/超过 rocBLAS。

实现（`src/gemm_dense_device.h` + `src/hip/hip_builtin_gemm.cpp`，静态 hsaco）：
- tile 128×64×BK=32，512 线程，每线程 4×4 输出，8B 向量载入、8B 计算读取，
  `v_dot2_f32_f16` 一条指令算 2 个 MAC。
- **占用是主瓶颈，不是 LDS**：K 循环 unroll=4 时用 84 个 VGPR，只能放 1 个
  block/CU（2 waves/SIMD）；unroll=1 后降到 63 VGPR → 2 blocks/CU
  （4 waves/SIMD）。M=2048 9.60 → 12.99、M=1024 8.99 → 10.94 TFLOPS。
- 双缓冲 LDS：BK=32 时 27.6 KB；BK=16 时 15.4 KB 但屏障翻倍，中 M 反而更慢
  （M=512：BK16 8.33 vs BK32 9.23），最终用 BK=32。
- **LDS 无 bank 冲突**：每线程的 4 行/4 列按 stride 16 取，行距 18 字与 32 bank
  互质，16 个 lane 的 8B 读正好铺满 32 bank。相邻 4 行时 lane 间隔 72 字
  ≡ 8 (mod 32)，是 8 路冲突（曾使 6.98 卡住）。
- split-K：块数 < 240 且 M ≥ 128 时把 K 切 2~8 段写 float 部分和再归约。

实测（MI50，FLOAT16，10 次平均；`ACE_GEMM_FORCE_OWN/BLAS` 可强制对拍）：

| 形状（M×N×K） | 自研 kernel | rocBLAS | 自研/rocBLAS |
|---|---|---|---|
| 64×4096×4096 | 2.04 | **5.13** | 40% |
| 128×4096×4096 | 5.12 | **5.49** | 93% |
| 256×4096×4096 | 6.07 | **6.68** | 91% |
| 512×4096×4096 | **9.23** | 7.49 | **123%** |
| 1024×4096×4096 | **11.31** | 10.38 | **109%** |
| 2048×4096×4096 | **12.64** | 11.12 | **114%** |
| 512×11008×4096 | **12.05** | 7.52 | **160%** |
| 128×11008×4096 | **8.67** | 5.36 | **162%** |
| 2048×11008×4096 | 13.49 | **15.91** | 85% |
| 4096×2048×2048 | 12.13 | **13.78** | 88% |
| 512×4096×1024（短 K） | 8.19 | **9.55** | 86% |

端到端（自动取快者）：512×4096 **9.24**、1024 **11.35**、2048 **12.70**、
512×11008 **12.05**、128×11008 **8.61**、4096×2048×2048 13.62 TFLOPS。

透明选路（仍在后端内部，使用者无感），按上表实测规则：
- 走自研：`K ≥ 2048` 且（`N ≥ 8192` 且 128 ≤ M ≤ 1536）或
  （`N ≥ 4096` 且 384 ≤ M ≤ 2048 且块数 ≤ 2000）。
- 其余（短 K、M 很大而 N 小、M ≤ 256、超大块数）走 rocBLAS。
`ACE_GEMM_FORCE_OWN=1` / `ACE_GEMM_FORCE_BLAS=1` 可强制，便于对拍。

结论：
1. 关键 prefill 形状全面超过 rocBLAS：512×4096 **9.23 vs 7.49（+23%）**，
   512×11008 **12.05 vs 7.52（+60%）**，128×11008 **8.67 vs 5.36（+62%）**；
   相对最初 `k_gemm_tile`（4.58）提升 2.0~2.6×。
2. 仍落后 rocBLAS 的形状：M ≤ 256 的窄形状（5~9%）、短 K（14%）、
   M 很大而 N 小（12%）、超大块数（15%）。128×128 tile + 1024 线程试过更慢
   （LDS 2 路冲突 + 32 waves 的屏障开销）。
3. 离设备 FP16 上限（26.5 TFLOPS）：自研最好 12.70（48%），单形状最高
   15.79（60%，rocBLAS 在 2048×11008）。离峰值还有约 2×。

## 6. §5f 移植 Strata 的 i8b 专家几何：实测没有收益，已回退（2026-12-23）

### 6.1 做了什么

按 §5e 的结论（唯一显著落后的是专家 gate/up，根因是 tile 只覆盖 8 行），把
Strata-gfx906 `engine/src/kernels/cuda/i8_expert.cuh` 的 `i8b_kernel` 几何搬进
ace：`src/moe_device.h` 的 `ace_moe_gemm_gu_body` + HIP 静态入口
`builtin_moe_gu_sw`（`src/hip/hip_builtin_moe.cpp`）。形态与原作一致：

- 一个 block（256 线程）覆盖**一个专家 tile 的 128 行 x（64 gate + 64 up）特征**，
  即 128 个权重行、最多 128 个激活行；
- K 按 64 个值一个 stage 推进（两个 32 元素缩放块），权重与激活各自解一份进
  LDS、双缓冲；LDS 45056 B（sw 2x128x20 + sa 2x128x20 + 两组缩放）；
- 每线程 4 行权重 x 16 个激活行的寄存器 tile，权重读一次服务 16 行，激活读
  一次（同 32 lane 组内同址广播）服务 4 行；
- gate/up/SwiGLU/H 的 int8 量化在一个内核里完成，H 不落浮点中间 buffer。

ISA 核对（`hipcc --genco --save-temps`，gfx906）：151 VGPR、无 scratch 读写
（无 spill）、每 stage 每线程 1024 条 `v_dot4_i32_i8` + 80 次 `ds_read_b128` +
约 512 条浮点指令——与 Strata i8b 注释里的配比（512 dots 对 40 次 b128 读）等价。

### 6.2 实测（MI50 32GB，40 层 trunk，M=4096，同日同一构建）

| 配置 | moe_gu 段 | moe_down 段 | 整次前向 | tok/s |
|---|---|---|---|---|
| 旧链路，TM=16（默认） | 1199 ms | 499 ms | 2945 ms | **1391** |
| 旧链路，TM=128 | 1428 ms | 578 ms | 3251 ms | 1260 |
| 融合内核，TM=128 | 1526 ms | 567 ms | 3304 ms | 1239 |

同一 TM=128 下融合内核比四段链路**慢 7%**（1526 对 1428），加上 TM=128 本身
对旧内核的伤害，端到端从 1391 掉到 1239 tok/s。按"没收益就回退"，融合路径
默认关闭（`ACE_MOE_GU_FUSED=1` 才启用），生产路径仍是原来的四段链路；
`ctest`/`test_llm_ops` 里新增了这条内核与四段链路的逐元素对拍（F32/F16/BF16）。

### 6.3 根因：不是权重流量，是占用与延迟

- 移植的前提（权重每个 tile 只读一次）成立了：GU 段权重流量从 16 次重读降到
  1 次，但耗时没有下降——说明这条链在 MI50 上**不是权重带宽受限**（§5e 已测：
  ace 22 GB/s、Strata 52 GB/s，可达 685）。
- 真正的差别是**占用**：融合内核 LDS 44 KB → 每 CU 只放 1 个 block（4 个 wave，
  每个 SIMD 1 个 wave），8 条独立 dp4a 链不足以遮盖 sdot4 的延迟；旧 q8_a8
  内核不用 LDS、128 线程一块、每 CU 能放多个块，延迟被更多 wave 摊掉。
- TM 的副作用同样说明这点：TM 16→128 让旧内核每块串行处理 8 倍的行、并发块数
  从 9216 降到 2064，GU 段反而慢 19%。
- 下一步方向（若继续追这一段）：先把占用提上去——每线程 8 个激活行（acc 从
  64 个 float 降到 32）+ 单缓冲（LDS 22 KB）→ 约 100 VGPR / 2 block 每 CU，
  再谈 tile 复用；或走 Strata 的另一半（量化权重解码进 LDS + 每 lane 4 行）。

### 6.4 接口边界（本轮教训）

- 公开头文件只表达"要什么功能"：`ace_llm_moe_ffn_i8` 依旧是"跑一层 MoE 专家
  FFN"，`include/ace.h`、`include/ace_llm.h` 这一轮**没有任何新增或修改的符号**。
- "走哪套实现、tile 怎么分"沉到库内部：`src/core/engine_moe.c` 的
  `ace_moe_gu_stage`，声明只在 `src/core/engine_moe_internal.h`（不安装），
  只给仓库内部的基准与测试做分段计时/对拍用。
- 为什么当初会外溢到第二个头文件：先把它写成了 `ace.h` 的 inline 封装（成了
  对外接口），被指出后又只是把**同一个"选路径"的符号**挪到 `ace_llm.h`，把
  "基准需要 A/B"当成了接口需求。正确的落点是库内部：能力判定（形状 + 后端）
  与分段入口都放在 `src/core`，公开头文件保持稳定。

## 7. §5g 降占用换取并发：融合 gate/up 段 1369 → 671 ms（2026-12-23）

§6 的结论是"瓶颈在占用（44 KB LDS → 每 CU 1 块、每 SIMD 1 wave）"。按此做
v1.42 的低占用变体（`ace_moe_gemm_gu2_body`，`builtin_moe_gu_sw2_*`），只改
占用、不改算术顺序（结果与 v1 逐位一致）：

| 项 | v1（§6） | v2（本节） |
|---|---|---|
| 每 32 lane 组的激活行 | 16 | 8（寄存器 tile 4x8，累积器 64→32 个 float） |
| 一个 block 的激活行 | 128 | 64 |
| LDS | 45056 B（双缓冲） | 16896 B（单缓冲） |
| 每 stage 的 `__syncthreads` | 1 | 2 |
| VGPR | 151 | ~110 |
| 每 CU 驻留 block | 1 | 2（LDS 允许 3，VGPR 卡在 2） |
| 每 SIMD 的 wave | 1 | 2 |

另外把 tile 行数改成**库内自己决定**：`ace_moe_gu_stage` 发现调用方给的 TM
小于内核形态时，用 `builtin_moe_tile_alloc` 按 64 行重建 tile 列表（down 段仍
用调用方几何），调用方不需要、也无法选。

实测（MI50 32GB gfx906，40 层 trunk，2 iter 取均值）：

| prompt | 默认四段链路 | 融合 v2 | 收益 |
|---|---|---|---|
| 1K | 1192.7 tok/s | **1228.3** | +3% |
| 4K | 1392.5 tok/s | **1690.6** | +21% |
| 16K | 1251.7 tok/s | **1503.1** | +20% |

4K 的分段：moe_gu 1369 → **671 ms**（2.04×），moe_down 499 → 560 ms（TM 仍是
16，down 未受影响；GU 的 tile 在库内按 64 重建）。按"谁更接近峰值就用谁"，
融合 v2 成为默认（`ACE_MOE_GU_FUSED=0` 关闭，`ACE_MOE_GU_V=1` 回到 v1 对照）。

与 Strata-gfx906 的参照值（1132 / 1458 / 1513 tok/s @1K/4K/16K，Strata 自己的
口径与权重布局）对比：1K +8%、4K +16%、16K −0.7%。16K 仍略低，下一步正是
kernel 级的口径对齐（见 §8 的待办）。

## 9. §5h 复现 Strata 的运行条件：参照表与 kernel 级对齐（2026-12-23）

§7 之后 ace 的 prefill 已到 1230 / 1694 / 1503 tok/s（1K/4K/16K，`bench_qwen4_prefill`
同一构建、同日）。但"端到端比 Strata 快"不等于"内核复现了 Strata 的性能"：本节
把口径压到 **kernel 级**，先抓 Strata 侧每条主链内核的真实运行条件（内核名、wg、
动态/静态 LDS、VGPR、scratch、grid、每 CU 驻留块数、单核时间），再在 ace 侧按同一
条件复现，最后逐项归因。

### 5h.1 抓取方法（同机、同权重、同 prompt）

两侧都用 `rocprofv3 --kernel-trace -f csv`，trace 里带 `LDS_Block_Size`、
`VGPR_Count`、`Scratch_Size`、`Workgroup_Size_{X,Y,Z}`、`Grid_Size_{X,Y,Z}`：

```sh
# Strata（参数见 §5e.1；同一份 trunk40-UD-Q4_K_M、KV int8、max-new 1）
rocprofv3 --kernel-trace -f csv -o /tmp/pf_<M>  -- /tmp/strata_pf.sh /tmp/tok_<M>.txt
# ace（首次 warmup + 1 次计时，trace 里是 2 次前向，下表已按 2 除）
rocprofv3 --kernel-trace -f csv -o /tmp/ace_pf_<M>_<变体> -- \
  env ACE_BACKEND_DIR=build/lib QWEN4_PREFILL_GU=1 ACE_MOE_GU_V=<1|2> \
  ./build/bin/bench_qwen4_prefill HIP <M> 1
```

- **只比内核时间，不比 profiler 下的墙钟**：Strata 4K 在 profiler 下墙钟 3907 ms，
  无 profiler 时 2810 ms（比值 1455 tok/s），差值全是发射间隙。
- Strata 的 trace 含 1 个 decode token（1K 时约占内核总时间的 6%，4K/16K 可忽略）。
- 静态 LDS 由 trace 给（两侧都是 0：都在 launch 的第三个参数里动态申请）；
  动态 LDS 按各自源码的常量算（Strata `I8BSmem<T>::bytes` / `I8Smem<T,TM>::bytes`，
  ace `ACE_GU_LDS_BYTES` = 45056 / `ACE_GU2_LDS_BYTES` = 16896）。
- 每 CU 驻留块数按 MI50 的 64 KB LDS、256 KB VGPR/CU 算（gfx906：每 CU 4 个 SIMD、
  VGPR 分配粒度 4、每 wave 64 lane）。

### 5h.2 Strata 侧参照表：运行条件 + 单核时间

专家段是唯一的主链热点，它按"每专家平均 entry 数"自动选 4 种 tile
（`native_expert_i8` 里 `tm = (avg >= 96 && b_ok) ? 8 : clamp(2, 4, (avg+8)/16)`）；
下表是同一批 trace 里出现过的全部实例（`i8b` = 128 行 × 128 entry，`i8` = tile 2/3/4）：

| 内核实例 | 用途 | BM（权行） × entry | wg | 动态 LDS | VGPR | scratch | grid | 每 CU 块 | 每前向 ms 1K / 4K / 16K |
|---|---|---|---|---|---|---|---|---|---|
| `i8b_kernel<12,true>` | GU（Q4_K） | 128 × 128 | 256 | 53792 B | 172/180/188 | 0 | (tiles, 8) | 1 | 60.8 / 430.7 / 1647.1 |
| `i8b_kernel<13,false>` | DOWN（Q5_K） | 128 × 128 | 256 | 53792 B | 188 | 0 | (tiles, 16) | 1 | 34.4 / 310.5 / 1359.5 |
| `i8_kernel<12,true,4>` | GU | 64 × 64 | 256 | 51216 B | 108/120/128 | 0 | (tiles, 16) | 1 | 43.7 / 30.6 / 29.2 |
| `i8_kernel<12,true,3>` | GU | 48 × 48 | 256 | 45584 B | 108/116/124 | 0 | (tiles, 16) | 1 | 26.6 / 8.5 / 6.8 |
| `i8_kernel<12,true,2>` | GU | 32 × 32 | 256 | 39952 B | 84/96 | 0 | (tiles, 16) | 1 | 39.4 / 7.5 / 1.7 |
| `i8_kernel<13,false,4>` | DOWN | 64 × 64 | 256 | 51216 B | 124/128 | 0 | (tiles, 32) | 1 | 26.0 / 18.1 / 17.5 |
| `i8_kernel<13,false,3>` | DOWN | 48 × 48 | 256 | 45584 B | 120/124 | 0 | (tiles, 32) | 1 | 15.4 / 4.9 / 4.4 |
| `i8_kernel<13,false,2>` | DOWN | 32 × 32 | 256 | 39952 B | 96 | 0 | (tiles, 32) | 1 | 21.9 / 4.3 / 0.9 |

三条与性能直接相关的事实（源码 + trace 双向核对）：

1. **四种 tile 全部是每 CU 1 个 block**。最小的 tile 2 也要 39952 B（2 块 = 78 KB >
   64 KB）。Strata 的取舍是"一个大块、每块把权重读一遍"，用 tile 面积换权重流量，
   不追求占用。
2. **权重是 GGUF 原始块，不在显存里展开**：Q4_K 144 B/256 值（0.5625 B/值）、
   Q5_K 176 B/256 值，缩放与最小值（6 位 sc/mn、fp16 d、fp16 dmin）都在块内；
   内核把 4 位码解成 int8 放进 LDS，同时把每 32 值的 int8 缩放和 float `min` 放进
   缩放记录（`s_r`）。DRAM 上每个值 0.5625 B，不是 1 B。
3. **双缓冲 + 1 次屏障/stage**：`i8b_kernel` 每 stage 先把下一 stage 的权重码读进
   寄存器（`load_w`）和激活（`load_a`），再跑当前 stage 的点积，stage 末只
   `__syncthreads()` 一次；空 entry 按 16 entry 一组整组跳过。

### 5h.3 ace 侧同条件：A / B 两条路径的实测形态

ace 现在有两条内部路径（都不对外暴露，`engine_moe.c` 内部判定）：A = 四段公开链路
（gate GEMM + up GEMM + swiglu + 量化）；B = 融合内核，两个变体：v1（128 行 × 128
entry，LDS 45056 B，几何照搬 `i8b_kernel`）与 v2（默认，128 行 × 64 entry，LDS
16896 B）。实测形态：

| 内核 | wg | 动态 LDS | VGPR | scratch | grid | 每 CU 块 | 每前向 ms 1K / 4K / 16K |
|---|---|---|---|---|---|---|---|
| `builtin_moe_gu_sw2_f16`（v2，默认） | 256 | 16896 B | 144 | 0 | (cap, 8) | **3** | 299.7 / 586.7 / 1978.3 |
| `builtin_moe_gu_sw_f16`（v1） | 256 | 45056 B | 152 | **336 B** | (cap, 8) | 1 | 496.5 / 990.1 / 3236.2 |
| `builtin_moe_gemm_f16`（down，A/B 共用） | 128 | 18944 B | 96 | 528 B | (N/128, cap) | 1 | 139.8 / 468.1 / 1773.1 |
| A：四段链路（gu+up+down 合计） | — | — | — | — | — | — | 472.7 / 1569.0 / 5879.7 |

v2 的 3 块/CU 与 v1 的 1 块/CU 是本轮唯一改动（§7），占用差在这一组数据里是干净的
单变量：同 128 行 tile、同 wg、同融合边界，1K 的 gu 从 496.5 降到 299.7（1.66×）。

### 5h.4 kernel 级对齐：等式两边差在哪一项

把 v1（几何与 Strata 的 `i8b` 完全一致：128 行 × 128 entry、wg 256、单块/CU、
gate/up 融合 + SwiGLU + H 量化在 epilogue）与 Strata `i8b` 逐层比：

| 项 | ace v1 | Strata `i8b` | 比值 |
|---|---|---|---|
| 每层 gu（1K / 4K / 16K） | 12.41 / 24.75 / 80.90 ms | 4.81 / 12.04 / 42.08 ms | 2.58 / 2.06 / 1.92 |
| 每层权重字节（按两边的 tile 数算） | 17.0 / 22.7 / 68.0 MB | 8.5 / 11.3 / 34.0 MB | **2.00** |
| 有效带宽（字节 / 时间，每层） | 54.7 / 36.6 / 33.6 GB/s | 79.8 / 37.6 / 32.3 GB/s | 0.69 / 0.97 / 1.04 |
| 有效算力（真值 FLOPs / 时间，每层） | 2.77 / 5.55 / 6.80 TFLOPS | 7.14 / 11.41 / 13.07 TFLOPS | 0.39 / 0.49 / 0.52 |

（tile 数按本机实测的路由分布算：`bench_qwen4_prefill` 在 `QWEN4_PREFILL_PROFILE=1`
下打印活跃专家与各 tile 行数的 tile 数，1K 时 256/256 活跃、TM16=622 / TM64=320 /
TM128=288，4K 是 2158 / 618 / 384，16K 是 8313 / 2177 / 1154。Strata 侧同样用
`bm=128` 的 tile 数即 288 / 384 / 1154。）

对齐结论：**同几何下两者的"每字节效率"已经打平（0.97~1.04×）**，差距几乎全部
是字节数（2.00×）加低 entry 数时的每块开销（1K 那段 0.69×）。逐项拆开：

| 项 | 证据 | 占 1K 差距的比例（估） |
|---|---|---|
| 权重布局：1.125 B/值 vs 0.5625 B/值 | ace `Q8_PACKED` = int8 + 每 32 值一份 float32 缩放（独立张量）；Strata = GGUF Q4_K 块 | 主要项：4K/16K 的 2.0× 字节全在这 |
| stage 缓冲：v1 双缓冲 / v2 单缓冲 | v2 每 stage 2 次 `__syncthreads`，fill 与点积不重叠；Strata 每 stage 1 次且预取重叠 | 1K（平均 28 entry/tile，点积很短）里是主因 |
| 寄存器溢出 | v1 trace `Scratch_Size` = 336 B/线程，Strata 0 | 1K/4K 的次要项 |
| 空 entry 跳过粒度 | Strata 每 wave 16 entry、整组跳过；ace v2 每 wave 8 entry、逐 entry 谓词 | 1K 有效 entry 只占 tile 的 40%，组跳过省得更多 |
| 占用 | v2 3 块/CU vs 其余全部 1 块/CU | 已在 §7 单独量化：1.66×（1K） |

注：Strata 的 1K 那列其实混了 tile 2/3/4（它的 avg 判据在 1K 选到小 tile），
所以 1K 的 i8b 单项只覆盖了 40 层里的 17 层左右；上表的 1K 对比按"全用 i8b"归一，
对 Strata 是**偏保守**的（它实际更快）。

### 5h.5 4K 那 5% 的拆分与 16K 补测

§7 之前 4K 是 1391 tok/s 对 Strata 1458（差 4.6%），现在是 1694。**这 21% 来自
路径切换（A 四段 → B 融合 v2，commit `6f08a88`），不是口径差异**：同一天同一
口径复测 A 四段仍是 1394.9（见 KERNEL_BENCH.md §6 的四条路径对照）。但 1694 与
Strata 的 1458 是**跨口径**（我们是合成权重 + 合成路由，Strata 是真实权重 + 真实
路由），所以这里不写"4K 已反超"，结论只用同口径的 kernel 级分段。
把当时的 4.6% 按本节证据拆开（每项都在上表的某一列可验）：

| 项 | 拆分方式 | 占 4.6% 的份额 |
|---|---|---|
| 占用（1 块/CU → 3 块/CU） | v1→v2 的 gu 990.1 → 586.7 ms（-403 ms，4K 前向 2942 → 2412 ms） | 全部 4.6% 以上（单独就把差距翻成 +16%） |
| 权重布局（int8 vs Q4_K） | 4K 每层 gu 字节 22.7 MB vs 11.3 MB，同带宽下值 2× | 被上一项掩盖，仍全额存在（见 §5h.6） |
| stage 缓冲 / 溢出 / 组跳过 | 只影响 v1，v2 已绕开 | 0（相对 v2） |

16K 补测：ace 1503.1 vs Strata 1513（−0.7%）。分段看是 MoE 3751.4 vs 3062.8
（1.22×），非 MoE 7137.5 vs 8064.6（0.88×）。也就是说 16K 仍有小幅落后**只在专家段**，
其余段已经领先 12%。

### 5h.6 结论与下一步（融合两边的更优处）

- 保留 ace 的 v2 几何（128 行 × 64 entry、16896 B、3 块/CU）——它是"更多并发 +
  更少屏障"的赢家，非 MoE 段已经领先。
- 借 Strata 的**权重布局**：权重在显存里保持 4 位（DB 内已有 `ACE_DTYPE_Q4_K` /
  `Q5_K` / `Q6_K` 与 GEMV 解码，缺的是 prefill 的分组 GEMM 版本），内核内解成
  int8 + 每 32 值缩放/min 记录（Strata 的 `s_r` 形态）。按本节数字，gu 段字节从
  1.125 B/值 降到 0.5625 B/值，4K/16K 的 gu 段有 2× 的字节余量。
- 顺手补 v2 的单缓冲：权重已不需要解码，可以直接进寄存器（Strata 是"解码必须
  过 LDS"，ace 没有这个必要），LDS 只留激活（64 × 20 dword = 5120 B，双缓冲
  10240 B），每 CU 可到 6 块——这是下一步要实测的形态，不实测不写进默认路径。

## 10. §5i pack 格式对照：ace 能否直接吃 Strata 的权重（2026-12-23）

问题：Strata 的 pack / 专家 blob 能不能被 ace 零拷贝消费？下面全部按两边源码核对。

### 5i.1 Strata 的专家 blob（`NativeExpertLayout`）

`engine/include/strata/kernels/iq_kernels.hpp` 与 `engine/src/kernels/cuda/iq_kernels.cu`
的 `native_expert_layout()`：

```
L.gu_row   = iq_row_bytes(gu_type, n_embd)      // 每行 = n_embd/块值 × 块字节
L.up_off   = n_ff * gu_row                       // gate 行之后是 up 行
L.down_off = 2 * up_off                          // 再之后是 down 行
L.bytes    = down_off + n_embd * d_row
```

即**每个专家一个连续 blob：gate 行（n_ff 行）→ up 行（n_ff 行）→ down 行（n_embd 行）**，
行内就是 GGUF 原始量化块，**不重排、不分离缩放**。Q4_K 行 = n_embd/256 × 144 B
（2048 → 1152 B），Q5_K 行 = ×176 B，Q6_K 行 = ×210 B。块内字段（GGUF 定义）：
`d`(fp16) `dmin`(fp16) + 12 B 的 8 组 6 位 `sc`/`mn` + 128 B 的 4 位码 = 144 B / 256 值，
**非对称**（有最小值），缩放是 6 位定点、按 32 值一组，位置在块首。

### 5i.2 ace 的 `Q8_PACKED`

`include/ace.h` 的 `ace_dtype_pack_t` = `{36, 32}`，实际是两个张量：

```
w : N × (K/4) uint32      // 4 个 int8 一包，行主序，行宽 K 字节
sc: N × (K/32) float32    // 每 32 值一个 float 缩放，独立张量
```

**对称量化、无零点、无最小值**（`scale = amax/127`），缩放是 float32、按 32 值一组、
存放在另一个张量里（不是块内前置）。`1.125 B/值`。

### 5i.3 ace 的 `Q4_K` / `Q5_K` / `Q6_K`

`ace_dtype_pack_t` = `{144,256}` / `{176,256}` / `{210,256}`，语义与 GGUF 完全一致
（`gemv_quant_device.h` 的 `ace_q4k_dot16` 等按 `d`/`dmin`/6 位 `sc`/`mn` 解），
但**只有 GEMV（M ≤ 8）路径**用过它，分组 GEMM（MoE prefill）没有这条分支。

### 5i.4 逐字段对照

| 字段 | Strata 专家 blob | ace `Q8_PACKED` | ace `Q4_K` |
|---|---|---|---|
| 块大小（值） | 256 | 32 | 256 |
| 每块字节 | 144 / 176 / 210 | 36（+ 独立缩放 4 B/32 值） | 144 |
| 元素宽度 | 4 / 5 / 6 位 | 8 位 | 4 位 |
| 缩放类型 | fp16 `d` + 6 位定点 `sc` | float32 | fp16 `d` + 6 位 `sc` |
| 缩放位置 | 块首、块内 | 独立张量、行内按 32 值 | 块首 |
| 最小值/零点 | fp16 `dmin` + 6 位 `mn`（非对称） | **无**（对称） | fp16 `dmin` + 6 位 `mn` |
| 张量维序 | 每专家 blob，gate→up→down 行序 | `[N, K]` 行主序 + 缩放 `[N, K/32]` | `[N, K]` 行主序 |
| 对齐/padding | 行宽 16 的倍数（144/176/210 都满足 16B 对齐的读法），无额外 padding | 行宽 K 字节，`K%4` 补齐到 4 值 | 同上 |
| 元数据入口 | `NativeExpertLayout{gu_type, d_type, n_embd, n_ff, gu_row, d_row, up_off, down_off, bytes, tail_off}` | 由 `N,K` 推出 | 由 `N,K` 推出 |

### 5i.5 三个结论

1. **不能零拷贝互用。** ace 的 `Q8_PACKED` 与 Strata 的 blob 在元素宽度（8 vs 4 位）、
   缩放存放（独立 float32 张量 vs 块内 6 位）、是否有最小值（无 vs 有）三处都不同；
   ace 的 `Q4_K` 与 Strata 的 blob **字段语义相同、容器不同**（ace 按 `[N,K]` 张量，
   Strata 按专家 blob 的 gate/up/down 三段 + 行步长）。后者只差一个"指针 + 步长"
   的视图，不是数据变换。
2. **若走 `Q8_PACKED`，最小 repack 是 3 步且不可能无损**：解 4 位码 → 反量化到实数
   （含 `min`）→ 按 32 值求对称缩放再量化。`min` 项在新布局里没有位置，除非额外
   加一份 per-32 float（+0.125 B/值 → 1.25 B/值，比 4 位还大一倍多）。所以
   **repack 成 Q8_PACKED 在字节数上是负收益**，只在"复用现成 int8 内核"时有意义。
   一次性开销：全部专家 256 个 × 1.90 MB（Q4_K gate/up + Q5_K down）读 486 MB、
   写 856 MB（`Q8_PACKED` 的 3.34 MB/专家），按 600 GB/s 约 2.2 s，可完全放在
   权重加载期，不影响每 token 路径。
3. **B 路径当前吃的是 ace 自己的缓冲，跑的是 Strata 的算法。** `builtin_moe_gu_sw*`
   的 ABI 是 `gw/gsc/uw/usc`（Q8_PACKED int8 + 独立 float32 缩放），tile 几何、融合
   边界（gate/up + SwiGLU + H 量化）、stage 切分（KS=64）来自 `i8b_kernel`，但
   **权重布局是 ace 的**——这正是 §5h.4 里那 2.0× 字节差的来源。要让 B 路径真正
   复现 Strata 的运行条件，下一步不是改内核形状，而是给它一条"原始 K-quant 行"的
   权重入口（沿用既有的 `fmt` 参数传 `ACE_DTYPE_Q4_K`，不新增公开符号），内核里
   解 4 位码、算每 32 值的 `int8 sc` 与 `float min` 记录，其余几何不动。

### 5i.6 布局选型：按可量化维度的对照与推荐

判据只用可核对的量，逐项对齐两套候选（A = Strata 的 K-quant 原始块 blob；
B = ace 的 `Q8_PACKED`）：

| 维度 | A：K-quant 原始块 blob（Strata） | B：`Q8_PACKED`（ace 现用） | 取值依据 |
|---|---|---|---|
| 每元素字节 | Q4_K **0.5625**、Q5_K 0.6875、Q6_K 0.8203、IQ4_XS 0.5313 | **1.125**（32 值 32 B + 4 B 缩放） | `144/256`、`176/256`、`210/256`、`136/256` vs `36/32` |
| 缩放/元数据开销占比 | Q4_K 12.5%（`d`+`dmin`+12 B sc/mn） | 11.1%（4 B/32 值） | 与上一行同源 |
| 量化精度损失 | **零**（就是 checkpoint 里的位） | 有：按 32 值对称重量化；且 `min` 无位置（要么丢，要么 +0.125 B/值） | GGUF 块字段 vs `scale = amax/127` |
| 每 lane 解码指令（每 32 值） | 12 个 dword 取数 + 展开/符号修正（`i8_load_bp<12>` + `i8_convert`），结果写 LDS 供 dot | **0**（码本身就是 int8，取数后直接 `v_dot4`） | Strata `i8_expert.cuh`；ace `ace_dp4a_i8` |
| 能否用 dot 类指令 | 解码后同样落到 `v_dot4_i32_i8`，与 B 完全一致 | `v_dot4_i32_i8` | §5h.2 的 `i8b` 点积段 |
| 块大小与 LDS 访问宽度 | 块 144/176 B（16 的倍数，可 16 B 对齐读）；**Q6_K 的 210 B 不是 16 的倍数**，只能用 32/16/8 位零散读；进 LDS 后统一展开成 int8 行、行距 20 dword（16 用 + 4 填，16 B 读无 bank 冲突） | 行距 = K 字节（2048 → 16 B 对齐），进 LDS 同样 20 dword 行距 | 两边 LDS 侧完全同构，差异只在 DRAM 侧 |
| 混合量化（Q4_K/Q5_K/Q6_K/IQ4_XS 混排） | **天然支持**：每个专家 blob 自带 `gu_type`/`d_type`，逐层不同（本机 `trunk40-UD-Q4_K_M.gguf` 的专家张量实测就混了四种：Q4_K 24 个 gate/up、Q5_K 8 个 gate/up + 32 个 down、Q6_K 8 个 down、IQ4_XS 8 个 gate/up） | 不支持：所有来源先归一成 int8 + 对称缩放，混排信息在加载期就丢了 | Strata 按 `gu_type`/`d_type` 分派 12 个模板实例（§5h.2 的 trace 里同时出现 `i8b_kernel<12,true>`、`<13,false>`、`i8_kernel<23,...>`） |
| 对齐/向量化约束 | 行首 16 B 对齐；块内需要 32/16 位零散读（Q6_K 尤甚） | 全部 16 B 对齐、可 `uint4` 整取 | 同上 |
| repack 一次性成本 | **0**（直接吃 checkpoint 的块，只做"每专家拼接"） | 全部专家：读 486 MB + 写 806 MB，按 600 GB/s ≈ 2.2 s，可全放在加载期 | §5i.5 第 2 条 |
| 在 CUDA/CPU 后端实现难度 | 中：需要按类型模板化的解码（每种类型一份 `load_bp` + `convert`，且要逐位对齐 GGUF 语义）；CPU 侧 ggml 已有现成反量化，可复用 | 低：一个格式、一套代码，所有后端共用 | 两边现成代码量为证 |

**推荐结论（定案）**

1. **默认表项用 A：Strata 的"原始量化块 blob"（按专家 gate→up→down 三段连续）。**
   注意这是**表驱动机制下的默认一条**，不是能力边界：任何自带块内缩放的 4~6 位
   格式（Q4_K/Q5_K/Q6_K/IQ4_XS、将来的新格式）都按同一张表项接入，新增类型只加
   一条表项与一个解码器（见 `docs/WEIGHT_LAYOUT_SPEC.md` §2 与
   `docs/GENERALIZATION_AUDIT.md`）。
   理由是可量化的两条：每元素 0.5625 B 对 1.125 B（**2.0×** 差异，§5h.4 已证明这
   2.0× 就是当前专家段差距的全部来源），以及对 checkpoint **零精度损失**、对混
   量化天然支持（本机权重本身就是四种类型混排）。它的唯一代价是每 lane 每 32 值
   多十几条解码指令，而 §5h.4 的实测说明这项代价已经被摊掉：同几何下 A 的
   "每字节效率"是 B 的 0.97~1.04×，也就是解码没有拖慢每字节的吞吐。
2. **权重只留一套格式：A。** 不存在"两套权重布局并存的默认路径"。GGUF 加载期
   一次性落到 A 的布局（每专家 gate→up→down 三段连续、块保持原样），移植过来的
   内核原生消费它；ace 现有的 int8 分组 GEMM 要么改成消费同一布局（在 LDS 里
   解出来的 int8 行与现在的 `Q8_PACKED` 行完全同构，见 §5i.4 的 LDS 一行），要么
   在加载期由 A 一次性解出 `Q8_PACKED` 供它使用——两条路都在加载期完成，
   **每 token 路径上没有格式转换**。
3. **B（`Q8_PACKED`）剩下的唯一角色是激活格式**：激活已经是 q8 + 每 32 值 float
   缩放（`xq/xsc`），与 Strata 的 `block_q8_1` 语义等价，两侧点积段共用这一份
   约定，与权重布局无关。权重侧不再有 B。
4. **A 也沿用既有公开类型枚举**：`ACE_DTYPE_Q4_K/Q5_K/Q6_K`（§5i.3）已经是公开
   类型，MoE 入口沿用它传 `fmt`，不新增符号、不新增"选路径/选格式"的开关；
   加载期成形，运行期只读。
5. 落地顺序：先给分组 GEMM 加 Q4_K 一种类型（覆盖 40 层里 24 个 gate/up 专家
   张量），把 §5h.4 的 2.0× 字节差实测兑现；再补 Q5_K / Q6_K / IQ4_XS 的类型
   分派。每加一种都要同时给出"`test_moe_ops` 与 `bench_qwen4_prefill` 两侧的
   对拍 + 单核时间"，不实测不进默认路径。
6. 基线定义同步更新：**"最合理的 pack（A）+ 最快的内核（v2 的占用与屏障形态）"
   这一组合**才是后续优化的起点，不再把"int8 权重 + Strata 几何"当作参照。
