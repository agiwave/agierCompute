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
- 现测 2.41 ms → 3.56 TFLOPS = **INT8 峰值的 6.7%**、FP32 峰值的 27%。
- 该形状下每个 tile 必须读满一个专家的 N×K = 1 MB 权重（rows/专家=16、TM=8 →
  512 个 tile）→ 实际权重流量 512 MB，即 **212 GB/s（可达带宽的 31%）**。
- 内存下限：512 MB / 685 GB/s = **0.75 ms**（≈11.5 TFLOPS）。当前离它 3.2×。
- 下一步杠杆（按收益）：TM 16（权重流量再减半，但 LDS 回到 32 KB，需要权衡）；
  K 方向 split 提升并行度；把 down 投影一起做 tile 融合以减少重读。

### 3.2 MoE decode 窗口（rows=64）

- 0.40 ms。每 token top-8 专家、每专家只有 1 行 → 权重必须全读：
  64 个专家 × 1 MB = 64 MB → **159 GB/s**。
- 内存下限 0.093 ms，当前离它 4.3×。decode 的 MoE 是纯带宽题，
  下一步应做「每专家 1 行」专用 GEMV 化内核（更多列并行 + 权重流式 `__ldcg`），
  而不是复用 prefill 的 tile 结构。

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

### 3.5 注意力 decode（M=1, N=4096, D=128）

- 0.215 ms（含 host 侧同步）。`rocprofv3` 分解：split 主核 0.073 ms、
  combine 0.008 ms，其余是每次调用的启动/同步开销。
- 唯一 KV 2 MB；因 8 个 q head 各读一份，实际 16 MB → 74 GB/s。
- 下限（合并 GQA 后）：2 MB / 685 GB/s ≈ 3 µs + 启动开销。差距主要来自
  **每块 1024 线程 × 16 块 = 并行度太低** 与 GQA 重复读取。
- 实用建议：decode 走异步流（`ace_builtin_attention_async`），把
  启动/同步开销摊到层间流水里。

### 3.6 其它热点（本轮未动）

| 热点 | 现测 | 上限/参照 | 差距 |
|---|---|---|---|
| 稠密 GEMM 512×4096×4096 FP16 | 4.58 TFLOPS | FP16 峰值 26.5 | 5.8× |
| 稠密 GEMM 512×4096×4096 INT8 | 5.97 TFLOPS（tb=0） | INT8 峰值 53 | 8.9× |
| 单行 GEMV Q8（N=8192 K=4096） | 225 GB/s | 685 GB/s | 3.0× |
| 批量 GEMV M=7（bench_strata） | 462~535 GB/s | 685 GB/s | ≈1.3× |
| Q4_K GEMV M=1（N=4096） | 168 GB/s | 685 GB/s | 4.1× |

Strata 的稠密 prompt 路径直接调 rocBLAS（`STRATA_HIP_PROMPT_F16`）+ 实测解表，
这是它 4K prefill 能达到 1396 tok/s 的重要一环；AgierCompute 目前没有 BLAS 互操作，
大 K 稠密 GEMM 仍是 P1 差距。

## 4. 与 Strata 的整体位置

- Strata 参考（MI50、Qwen4-35B-A3B、UD-Q4_K_M、KV int8、全调优开关）：
  prefill 1K/4K/16K = 1088/1396/1474 tok/s，decode 中位 115.9 tok/s；
  4K prefill 墙钟 ≈2.93 s（48 层），按全部 prefill FLOPs（≈9.9 TFLOP）折算
  端到端只有 **≈3.4 TFLOPS**。
- 本轮之后，AgierCompute 的 MoE gate/up 单个 GEMM 已达 **3.56 TFLOPS**
  （Strata 最热的一项），MoE 量化激活路径 5.47 TFLOPS——**在这一项上已到/超过
  Strata 的整体水平**。
- 但端到端仍无法匹配：只算注意力，我们 4K prefill 约 195 ms/层 × 48 层 ≈ 9.4 s，
  已超过 Strata 整个 4K prefill 的 2.93 s。**注意力是现在唯一挡在端到端对标前面的
  P0 项**；其次是稠密 GEMM（无 BLAS 互操作）与 decode MoE 的单行带宽。

## 5. 下一轮优先级（建议）

1. **P0 注意力结构改造**：一个块覆盖一个 (m, KV head) 的全部 gq=8 个 q head
   （qv/acc 按 head 展开），KV 流量直接除以 8；内存下限 0.39 ms，预计 3~5× 收益。
   同一次改造顺带解决 decode 的 GQA 重复读取。
2. **P0 decode MoE 单行内核**：每专家 1 行的专用路径（列并行 + `__ldcg` 流式 +
   8 行以内不分配 LDS），目标 159 → 400+ GB/s。
3. **P1 rocBLAS 互操作**：大 K 稠密 GEMM（attention proj、shared expert）交给
   rocBLAS + 解表，与 `k_gemm_tile` 并存。
4. **P1 TM=16 MoE tile**：在 LDS 允许的前提下把 prefill 权重流量再减半。
5. **P2 单行 GEMV**：wave 级并行 + `float4` 激活读取，目标 225 → 400 GB/s。

## 6. 局限说明

- 以上都是单内核基准（`bench_strata`/`bench_moe_gemm`），**没有跑完整模型**；
  端到端 tok/s 是按 Strata 公开的分层占比与本文单核数据推算，不是实测。
- Strata 的数字来自其仓库文档（不同日期、同一台 MI50），不是同场 A/B。
- bench 的 GB/s 列按「每 tile 读取量」计，不等于 DRAM 实际流量；本文 §3 的内存
  下限按「实际权重/KV 字节数」重算过。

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
