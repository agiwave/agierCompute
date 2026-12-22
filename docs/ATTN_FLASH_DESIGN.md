# 融合式（flash）注意力内核设计 — 待实现

现状（bench_attention prefill M=128, N=2048, H=16, Hkv=4, D=128）：
**0.477 ms / 4358 GFLOPS**，分三段：分数 GEMM 0.12、PV GEMM 0.24、softmax 0.04、其余 0.07。

## 为什么必须融合

PV 的输出只有 D=128 列 → 8 个 tile，必须 split-K 8 片才填满 60 CU；8 片让
P(2 MB/head) 与 V(0.5 MB/head) 各读 8 遍（4 个 head 合计 ~80 MB），且 reduce 再走
一遍 float scratch。P 是中间结果，本来不该落内存。

## 设计

- 一个块 =（M tile 32 行 token × 全部 gq 个 q head，即 128 行） × 一个 KV head。
  bench 形状 → 4 个 M tile × 4 KV head = 16 块；靠 KV 分片（每片 256 token）补到
  ~128 块，末尾用现成的 combine 内核（`builtin_attention_combine_*`）合并
  log-sum-exp 与部分输出。
- 线程 512（8 waves）：warp 0..3 负责分数（每 warp 32 个 token），warp 4..7 负责
  D 方向。分数用 lane 独占整行（lane = token），cross-lane 归约只在每个 KV tile
  结束做一次，不是每 token 一次。
- LDS：Q tile 128×128 half（32 KB）+ K tile 32×128 half（8 KB）+ V tile 8 KB
  + P 128×32 float（16 KB）≈ 64 KB，正好一档。
- 循环：KV tile（32 token）→ 分数 → 在线 softmax（mx/den 寄存器）→ P·V 累加
  在 acc[4][4] 寄存器里。**Q tile 与 acc 全程驻留寄存器/LDS，中间结果不落内存。**

## 工作量与验证

- 约 200 行设备代码 + 宿主编排（复用现有 combine）。
- 开关 `ACE_ATTN_FLASH=1`，默认关闭；先跑 bench 看是否到 ~0.2 ms，再跑
  `ctest`（已有的 M=32/24/20 用例会覆盖正确性，f32/f16/bf16）。
- 预期：0.477 → ~0.2 ms（峰值约 50%），PV 的 80 MB 复制与 reduce 全部消失。
