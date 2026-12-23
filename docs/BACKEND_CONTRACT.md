# 里程碑门槛与集成契约（ace 作为 Strata 后端）

本文两件事：先把"什么时候算达标"写成可判定的门槛，再评估 ace 现有的对外能力够
不够 Strata 直接调用、缺哪些。门槛与归一化的量化依据见
[KERNEL_BENCH.md](KERNEL_BENCH.md) §0.5（L0/L1/L2 分级）、§9.2/§9.3（归一算式）。

## 1. 里程碑门槛（可判定）

**达标条件（三条同时成立）：**

1. **不慢于 A**：在真实模型（`trunk40-UD-Q4_K_M.gguf`，逐层混量化块）上，移植支
   B 的 prefill 专家段（gate/up 与 down）耗时 **不高于** 自研支 A（四段链路）；
   同模型、同布局、同口径、同测量点，重复 3 次取中位数。
2. **正确性通过**：L1 对拍全绿——`test_moe_ops` 里 Q4_K 表项 vs CPU 反量化参考
   逐元素对齐（容差 = 反量化误差），`test_llm_ops` 全绿。
3. **不许优化细节外溢**（口径已按 [CAPABILITY_OWNERSHIP_DESIGN.md](CAPABILITY_OWNERSHIP_DESIGN.md) §0
   修正，不再是"公开头零改动"）：不得把私有的 tile 常量、LDS 大小、参数顺序、
   单端特调开关泄漏到公开语义里；而"声明真实能力"的接口（所有权、能力查询、
   块描述）**允许新增**，条件是显式更新 `tests/api_snapshot.txt`、在提交说明与
   文档里列清新增清单与理由，且既有符号只增不改。

三条同时成立，ace 才有资格作为 Strata 的标准后端；任一条不成立，ace 只能作为
"可与 Strata 自身实现并存的一条可选路径"。

第 3 条的检查方式相应改成：`ctest -R API_Snapshot` 通过，且本次提交里的快照差异
**只有**"声明真实能力"的新增项（逐项在提交说明里列出理由），没有既有符号的签名
或语义变化。

**A 在真实权重下能不能跑（必须先说清，否则第 1 条无从比较）：**

- A 是四段链路（gate 分组 GEMM → up 分组 GEMM → SwiGLU → 量化 H），它读的权重
  是 `ACE_DTYPE_Q8_PACKED`：int8 打包 + 旁路 float 缩放（1.125 B/值），这是**内部
  展开布局**，不是 checkpoint 的原始块。
- 真实 GGUF 的专家张量是 K-quant 块（Q4_K 144 B / IQ4_XS / Q6_K 210 B）。
  分组 GEMM（`ace_builtin_moe_gemm`）对 `fmt=Q4_K` 在 HIP 上走的是另一个符号
  （`builtin_moe_gemm_kq`），而 A 的四段链路里 gate/up 用的是 `builtin_moe_gemm`，
  它在 `src/hip/hip_builtin_kernels.c` 里对非 `Q8_PACKED` 返回
  `ACE_ERROR_INVALID`。**所以 A 在真实权重布局下跑不起来**——它必须先有人把
  原始块展开成 int8 副本。
- 因此第 1 条的结论只能写成：**在 Q4_K_M 的原始块布局下，B 是唯一可用的专家段
  路径**；不能写成"A 测过且 B 更快"。要让"B 不慢于 A"成为可测量的比较，必须先
  有一份 A 能吃的布局（展开副本），而那份布局正是 2026-12-23 起被禁止参与计时
  的（[KERNEL_BENCH.md](KERNEL_BENCH.md) §0.2）。
- 当前唯一能给的量化依据（L0，Q4_K 表项，4K，见 §9.2/§9.3）：

| 段 | B（Q4_K 原始块） | A（Q8_PACKED 展开布局，仅供对照，不计入门槛） |
|---|---|---|
| gate/up 每层每前向 | 31.08 ms（40 次发射 / 15360 tile / 122880 block） | 无同布局数据 |
| down 每层每前向 | 10.13 ms | 无同布局数据 |

判定第 1 条需要的"同布局 A"目前不存在，所以门槛的状态是**未判定**，不是"通过"。

## 2. 集成契约现状评估（只评估，不改代码）

问题：Strata 要把 prefill/decode 的专家段与其它算子交给 ace，ace 现在够不够？

### 2.1 已经够用的部分

| Strata 需要的东西 | ace 现有接口 | 位置 | 结论 |
|---|---|---|---|
| 设备与后端发现 | `ace_init` / `ace_enumerate_devices` / `ace_device_get_info` | `include/ace.h` | 够 |
| 我自己的分配器里的显存零拷贝交给 ace | **无** | — | **缺（见 2.2 第 1 条）** |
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
