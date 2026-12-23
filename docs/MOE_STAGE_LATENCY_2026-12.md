# MoE gate/up 内核：一个 stage 为什么只搬 0.7 GB/s/CU —— 时间线、ISA 与计数器（2026-12-24，MI50）

本文只回答一个问题：库内 `builtin_moe_gu_sw_aff_f16`（`src/hip/hip_builtin_moe.cpp`
的宏生成，模板体 `ace_moe_gemm_gu_body`）每个 stage 搬 6 KB 要花 8.6 µs
（≈0.7~0.8 GB/s/CU），而同一套读法的独立只读代理每 stage 搬 12 KB 只花 1.56 µs
（≈7.9 GB/s/CU）。**只读分析：没有改任何源码、没有改 `include/ace.h`、没有新增注册名。
两次重编译都写到 `/tmp`，仓库里的构建产物与源码一个字节没动。**

---

## 0. 结论（先给根因）

根因是**结构性的：这个 tile 把 DRAM 延迟的暴露面做成了"每 stage 一次、而且只有 1/4 的
机器在盖"**，三件事相乘：

1. **流水只有一级。** 权重在 LDS 里是 2×64 个 K 值的双缓冲
   （`ACE_GU_KS = 64`，`src/moe_device.h:1339`），`store_stage(st+1)` 依赖本 stage
   的全部全局取数，它后面紧接 `__syncthreads()`
   （`src/moe_device.h:1850-1851`）。也就是"下一 stage 的 6 KB 必须全部落地才能过屏障"，
   块内没有第二个 stage 的请求顶上来；LDS 53248 B（`src/hip/hip_builtin_kernels.c:3477`
   按动态 LDS 下发）又让每 CU 只能驻留 **1 个 block**（§9.16 的 `hipOccupancy` 实测；
   本轮 CSV 里 `LDS_Block_Size` 报 0，因为动态 LDS 不计入静态占用统计），CU 上也没有
   别的块顶上来。
2. **一个 stage 的请求集是碎片。** 128 行权重、行步长 1152 B（K=2048、Q4_K），每行每
   stage 只取 48 B（16 B 块头 + 32 B 载荷），散布在 147 KB 的 tile 里；一个 stage 的
   20 条 wave 级取数指令展开成 **54 个 128 B 请求 / 6 964 B**（下表实测），而唯一字节
   只有 4 608 B。
3. **盖延迟的窗口只有设计值的 1/4。** `ej < nv`（`src/moe_device.h:1816`）配合
   `ebase = 16 * wave`（`:1785`）：M=1044 时每专家均值 32.6 行，于是 8 个软件
   wave 组里只有 0、1 两组（= **硬件 wavefront 0**，gfx906 的 wavefront 是 64 lane）
   有活，另外 3 个硬件 wavefront 整段计算被 `s_cbranch_execz` 跳空，只剩
   "取数 → 解码 → 写 LDS → 等屏障"。也就是说 1024 条 dp4a 只由 1/4 的机器发射，
   它能盖住的延迟也只有 1/4。

把这三条换成 Little's law：实测每 CU 0.76 GB/s、DRAM 延迟取 700 ns
⇒ **在飞请求 ≈ 4 个（约 530 B）**；同一台机器上只读代理是 7.9 GB/s
⇒ **在飞请求 ≈ 43 个**。差 10 倍就在"在飞请求数"这一项上，而不在带宽、LDS 冲突、
ALU 吞吐或死 block（这几条 §9.16~§9.19 已各自否掉，本轮用计数器复核仍然成立）。

---

## 1. 口径与已复现的基线

| 项 | 值 | 来源 |
| --- | --- | --- |
| 设备 | gfx906 / MI50 32 GB / 60 CU / `Wave_Front_Size 64` / `Simd_Per_Cu 4` / LDS 64 KB / 1725 MHz | `rocprofv3` 的 `p_agent_info.csv` |
| 真实权重工况 | M=1044、40 层、256 专家 top8、K=2048、N=512、I=512，20.149 GB 专家张量 | `tests/bench_moe_gguf.c` |
| 复现的基线 | MoE 段 **598.1 ms**、33.7 GB/s、指纹 `54b027c97b480a` | `MOE_GGUF=<…>/trunk40-UD-Q4_K_M.gguf tests/run_l0.sh build/bin/bench_moe_gguf HIP prefill 1044` |
| 计数器工况 | 合成 Q4_K 原始块（同布局同几何，省掉 20 GB 上传），gu 每 launch **10.03 ms** | `QWEN4_PREFILL_WFMT=q4k tests/run_l0.sh build/bin/bench_qwen4_prefill HIP 1044 1` |
| 反汇编对象 | `build/src/hip/hip_builtin_moe.hsaco`（02:28 生成，运行时由 `libace_be_hip.so` 内嵌加载） | 见 §3 |

真实工况 598.1 ms / 33.7 GB/s 与既有记录逐位相同（指纹一致），所以下面的按 launch
口径可以直接换算回那张表：gu 9.39~10.03 ms/launch，÷1092 stage/CU = **8.6~9.2 µs/stage**。

---

## 2. 一个 stage 实际发生了什么（时间线，含行号）

`ace_moe_gemm_gu_body`（`src/moe_device.h:1632`）的一个 `st`（每 block `ns = K/64 = 32` 个）：

| # | 谁 | 做什么 | 读/写字节 | 屏障 |
| --- | --- | --- | --- | --- |
| 0 | 全块 256 线程 | 读 `tile_expert[tile]`/`tile_row0[tile]`/`offsets[e+1]`/`num_tiles[0]`（`:1663-1673`）；死 tile 直接 `return`（`:1681`） | 4 个标量，**每 block 一次，不在 stage 循环里** | 无 |
| 1 | 线程 (wr=tid>>1, wp=tid&1) | `load_stage(st+1)`：Q4_K 载荷 2×16 B（`:1384-1394`）+ 块头 4×4 B（`:1395-1398`），`wp=0/1` 两条线程读的是**同一段 32 B**（`ib=0` 与 `ib=1` 都落 `blk+16`，只有移位不同） | 48 B/线程；唯一 6 144 B/block；两线程重复 → 合并成同一请求 | 无 |
| 2 | 线程 ea=tid>>1 < nv | 同一 `load_stage` 里的激活：2×16 B int8 + 1 个缩放，外加 8 条 dp4a 求码和（`:1734-1752`） | ~33 行 × 68 B ≈ 2.2 KB/block（8 个 nb 块各读一遍） | 无 |
| 3 | 同上 | `ace_kq_stage32` 按**运行期** `kfmt` 分派（`:1608-1622`）：Q4_K/Q5_K/Q6_K/IQ4_XS 四份解码原语都内联在 `load_stage` 里 | — | 无 |
| 4 | 全块 | `store_stage(st+1)`：2 条 `ds_write_b128` 权重码 + 1 条 16 B 记录 + 激活 2 条 + 2 个标量（`:1756-1776`） | 写 LDS | 无 |
| 5 | 4 个硬件 wavefront | 内层：`blk=0,1` ×〔4 行权重 12 条 LDS 读；16 个 `j` 各 2 条激活 LDS 读 + 2 个标量 + 32 条 dp4a + 2 `mul24` + 2 `fma`〕（`:1800-1849`）。`ej < nv` 只有 wave 组 0、1 为真 | 读 LDS | 无 |
| 6 | 全块 | `__syncthreads()`（`:1851`，ISA `0x70824`）| — | **1 次/stage** |

屏障等谁：等 4 个硬件 wavefront 都到齐。到达时刻极不对称——硬件 wavefront 0（行 0~31）
要跑完 1 024 条 dp4a + 88 条 LDS 读（`:1814-1848` 的全部算术），另外 3 个在
`store_stage` 之后就到了，`s_cbranch_execz` 把整段计算跳掉（ISA 里 4 处
`s_cbranch_execz`，如 `0x71070`、`0x716b4`）。**所以"屏障等最慢 wave"实际是
"3/4 的机器等 1/4 的机器算完"，而不是"两边都在算"。**

epilogue（SwiGLU + H 的 int8 量化，`:1857-1883`）在 stage 循环之外，每 block 一次，
占每 block 的 LDS/ALU 很小一部分，本轮不计入 stage 成本。

---

## 3. 新证据 1：反汇编（`llvm-objdump` 其实装了）

既有记录（`docs/KERNEL_BENCH.md` §9.19）说"`llvm-objdump` 没装，连静态代码体积也拿不到"。
**这条要更正**：ROCm 10.4 的 `llvm-objdump`、`clang-offload-bundler` 在
`/opt/rocm/llvm/bin` 下，只是不在 PATH 上。

```sh
/opt/rocm/llvm/bin/clang-offload-bundler -unbundle -type=o \
    -targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    -input=build/src/hip/hip_builtin_moe.hsaco -output=/tmp/moe_gfx906.o
/opt/rocm/llvm/bin/llvm-objdump -d --no-show-raw-insn /tmp/moe_gfx906.o > /tmp/moe.s
```

`builtin_moe_gu_sw_aff_f16`（就是 live 的那个符号）：

| 量 | 值 |
| --- | --- |
| 代码体积 | **25 908 B**（`0x6534`），4 519 条指令 |
| `s_barrier` | **2 条**：`0x7077C`（prologue，对应 `:1789`）、`0x70824`（stage 循环，对应 `:1851`） |
| stage 循环回边 | `0x71920 → 0x70814`，**循环体 4 364 B / 726 条静态指令**（37 条全局取数、24 条 `ds_read`、6 条 `ds_write`、136 条 `v_dot4`、47 条 `s_waitcnt`、28 条分支、1 条屏障） |
| 四个格式解码原语 | 都内联在 `load_stage` 里，stage 循环体内有 4 个分支目标（`kfmt` 分派），每次 stage 只走一份 |
| `s_waitcnt vmcnt(4/3/2/1/0)` 序列 | 取数被拆成若干小组，组间插等待（例：`0x700A8-0x700F8`） |
| 计算段的整波跳过 | `s_cbranch_execz` ×4（`0x71070`、`0x716b4`、`0x718f4`…） |
| VGPR / scratch | 192 / 0（与 §9.15 记录的 192 一致） |

另有两点**否掉**的静态怀疑（对应用户点名的可疑点）：

- **没有每 stage 的间接寻址/依赖读**：tile 表、`offsets`、`num_tiles` 只在
  `:1663-1673` 读一次，ISA 里是 prologue 的 4 条 `s_load_dword` +
  `s_waitcnt lgkmcnt(0)`（`0x6FD58`~`0x6FD94`），全在第一条屏障之前。stage 循环里
  没有"读表再取数"的链。
- **没有把块头读法变成"每 j 重新取一次"**：见 §4 的取数指令计数（20.3 条/stage，
  与源码意图 14~23 条相符，没有 4 倍膨胀）。

关于行号归属：`-g` 与 `-gline-tables-only` 都会改变这份代码的寄存器分配与体积
（25 908 → 30 204 / 30 120 B，+17% / +16%），**所以行号归属只在调试构建上做参考，
本文所有字节数、指令数、计数器都取自发货的那份 hsaco**，不混用。

---

## 4. 新证据 2：计数器（本轮实测，4 计数器单遍采集）

命令（一次 4 个计数器，单遍；8 个计数器会因内核重放太慢）：

```sh
QWEN4_PREFILL_WFMT=q4k ACE_BACKEND_DIR=$PWD/build/lib \
rocprofv3 --pmc SQ_INSTS_VMEM_RD SQ_INSTS_LDS SQ_WAIT_INST_LDS TCC_EA_RDREQ \
          --kernel-trace -f csv -o /tmp/mp4/p -- ./build/bin/bench_qwen4_prefill HIP 1044 1
# 第二遍：SQ_INSTS_VALU SQ_INSTS_SALU VALUBusy TCP_TCP_TA_DATA_STALL_CYCLES
# 第三遍：ALUStalledByLDS MemUnitStalled VALUBusy MemUnitBusy
```

`builtin_moe_gu_sw_aff_f16`，每 launch（80 次 dispatch 完全一致，取首次）：

| 计数 | 每 launch | 折算到"每 stage 每 block"（2048 活 block × 32 stage） |
| --- | --- | --- |
| `SQ_INSTS_VALU` | 197 895 104 | 3 020 |
| `SQ_INSTS_SALU` | 32 452 688 | 495 |
| `SQ_INSTS_LDS` | 17 394 240 | 265 |
| `SQ_WAIT_INST_LDS` | 7 958 477 | **121**（占 LDS 指令的 46%） |
| `SQ_INSTS_VMEM_RD` | 1 328 640 | **20.3** |
| `TCC_EA_RDREQ` | 3 566 722 | **54.4 个请求 / 6 964 B** |
| `VALUBusy` / `MemUnitBusy` | 19.11% / 7.69% | — |
| `ALUStalledByLDS` / `MemUnitStalled` | 0.018% / 0.041% | — |
| 墙钟 | 10.03 ms | **9.19 µs/stage** |

口径核对（三条独立自洽）：

- 活 block = 256 tile × 8 个 nb（`N/64 = 512/64`）= 2048；2048/60 CU × 32 stage =
  **1 092 stage/CU**，与既有记录的 1 092 相同。
- 请求字节 54.4 × 128 B = 6 964 B，唯一权重字节 4 608 B/stage ⇒ **1.51 倍**，
  与 §9.17 记录的 gu 实测 1.50 倍一致。这 1.51 倍的构成也可以算清：
  一个 144 B 块被 4 个 stage 各读 16 B 块头 + 32 B 载荷 = 192 B ⇒ **1.33 倍**是
  "块头与载荷分开读"的税，剩下的 ~1.13 倍是 64 B 行粒度。
- 0.76 GB/s/CU（6 964 B ÷ 9.19 µs）× 60 CU ÷ 1.51 = 30 GB/s，与真实工况 33.7 GB/s 同量级。

**最有信息量的一行**：每 stage 每 block 只有 20.3 条全局取数指令、54.4 个请求，
而指令和请求都远没有把任何管道打满（VALUBusy 19%、MemUnitBusy 7.7%）——块在等，
不是在算、也不是在抢带宽。

---

## 5. 根因：在飞请求数只有 ~4 个，代理有 ~43 个

| 量 | 库内 gu | §9.17/§9.16 只读代理（1 block/CU、每 stage 一次屏障） |
| --- | --- | --- |
| 每 CU 有效吞吐 | **0.76 GB/s** | **7.9 GB/s** |
| 每 stage 字节 | 6 964 B | 12 288 B |
| 每 stage 时间 | 9.19 µs | 1.56 µs |
| 在飞请求（700 ns 延迟，Little's law） | **≈4 个 / 530 B** | **≈43 个 / 5.5 KB** |
| 屏障 | 1 次/stage | 1 次/stage（相同） |
| 每 CU 驻留 block | 1（LDS 53248 B） | 1（dynLDS 48 KB，实测相同） |
| 每 stage 全局取数指令 | 20.3 | 9（每线程 9 dword） |
| 计算窗口 | 1 024 条 dp4a，**只由 1/4 硬件 wavefront 发射** | 8 组全活 / 无 |

代理与库内在"屏障次数、每 CU 块数、每 stage 取数指令数"三项上几乎相同，唯一成体系
的差别是**每波取数覆盖的行距与在飞请求数**：

- 代理是"每线程一个 144 B 块"，一个 wave 的 32 条 lane 落在**连续 4.6 KB**里，
  一个 stage 的 9 条取数指令全部互不依赖、同时可发；
- 库内是"每行一个 lane 对"，一个 wave 的 32 条 lane 落在 **36 KB 跨度**的 16 行上
  （行距 1152 B），一个 stage 的 20 条指令被 `kfmt` 的 4 份原语分支切成若干小组，
  组间插 `s_waitcnt vmcnt(k)`，再叠上"3/4 的 wavefront 无计算可做"。

三条合起来就是 §0 的第 1~3 条。**字节层面它不是"白读"问题**（1.51 倍，值 1.5 倍），
**也不是"指令多"问题**（每 stage 3 800 条指令，按 1.7 GHz、每次发射 1 条算是
2.2 µs，实测 9.19 µs，IPC 0.24），而是"每个 stage 只允许 ~4 个请求同时在飞"。

本机能拿到的账（诚实版）：

| 项 | 每 stage | 依据 |
| --- | --- | --- |
| 指令发射（VALU+SALU+LDS+VMEM） | 3 800 条 ≈ 2.2 µs | 计数器实测条数，按 1 条/cycle 折算 |
| LDS 等待 | 121 次等待 ≈ 0.9~1.5 µs | `SQ_WAIT_INST_LDS` 实测次数 × 20~30 cycle（LDS 延迟假设） |
| 全局取数延迟 | 2~3 个串行回合约 1.5~2 µs | ISA 里取数被切成带等待的小组（推断） |
| 合计 | 4.6~5.7 µs / 9.19 µs | 余下 3.5~4.6 µs **本文没有定量**（见 §6） |

---

## 6. 拿不到的证据（明说，不用别的数充）

1. **gfx906 上没有 VMEM 等待/屏障等待的原因分解。** 本机 `rocprofv3 --list-avail`
   的 145 个计数器里，与"等"有关的只有 `SQ_WAIT_INST_LDS`、`ALUStalledByLDS`、
   `MemUnitStalled`、`TCP_TCP_TA_DATA_STALL_CYCLES`，**没有** `SQ_WAIT_INST_VMEM`
   一类、也没有屏障计数（超出既有记录的结论：LDS 那条有，其余没有）。
2. **两个 LDS 计数互相矛盾，不能同时按字面用。** `SQ_WAIT_INST_LDS` 说每 launch
   7.96 M 条指令在等 LDS（占 LDS 指令 46%），`ALUStalledByLDS` 说只有 0.018%。
   至少有一个在本机不可用于定量。**因此 §9.19 用 `ALUStalledByLDS ≈ 0` 否掉
   "LDS 卡住"的那一步，证据强度要降级**（本文也没有用它下结论，LDS 只列为待定量项）。
3. **i-cache 仍然量不到**：145 个计数器里没有 `SQC_ICACHE_MISSES` 或等价物。
   能拿到的只有静态体积（25 908 B、stage 循环体 4 364 B），它说明"stage 循环体的
   代码足迹是 4.4 KB"，但不等于"i-cache 未命中多少"。
4. **DRAM 延迟 700 ns 是假设，不是本机实测**（论文值量级）。Little's law 那一行
   的绝对数随它线性变化，但"库内比代理少约 10 倍在飞请求"这个比值不随它变
   （两边用同一个延迟）。
5. **理想化代理的缺项**：既有阶梯（§9.17/§9.18）用的是"每线程一个连续 144 B 块"的
   映射，**没有测过库内真实的跨 lane 行距（1152 B）**；也没有测过"每 stage 只有
   1/4 的 wavefront 有计算"这一档。这两项正是本文判定的根因所在，所以下一个实验就
   是补这两档。

---

## 7. 最小验证实验（每个只改一处、可回退、有可测判据）

### E1（先做，不动内核，判据最尖）——只读代理补两档真实几何

改 `tests/bench_read_pattern.hip` 一处：新增 `MODE 5`，把取数映射换成库内真实的那套
（`wr = tid>>1`、`wp = tid&1`、行距 1152 B、每 stage 每线程 16 B 块头 + 32 B 载荷、
32 stage、每 stage 一次 `__syncthreads()`、1 block/CU、53 248 B LDS），`MODE 6` 在
`MODE 5` 上再加"只有 2/8 软件组执行 1 024 条 dp4a"。

- **判据**：`MODE 5` 落到 ≤ 80 GB/s（≤1.3 GB/s/CU）⇒ 根因在取数几何 + 一级流水，
  内核体（解码、dp4a、epilogue）不是主因；`MODE 5` 仍在 ≥ 250 GB/s ⇒ 几何不是主因，
  直接跳 E3。
- **回退**：`git checkout -- tests/bench_read_pattern.hip`（测具文件，不进库）。
- 成本：一次 `hipcc` + 一次运行，无 20 GB 上传。

### E2（若 E1 判"几何"）——预取深度 1 → 2（只加深 global→寄存器，LDS 不动）

改 `src/moe_device.h` 一处：`load_stage(st+2)` 放在计算之前、`store_stage(st+1)`
放在计算之后（`:1791-1852` 的循环体重排），LDS 仍是 2 个缓冲，寄存器多 8 个 VGPR。

- **判据**：`rocprofv3 --kernel-trace` 的 gu 每 launch ≥ 1.4 倍变快；
  `MOE_DUMP_OUT` 指纹仍为 `54b027c97b480a`；`TCC_EA_RDREQ` 变化 ≤ ±2%
  （证明只是把请求提早在飞，没有多读）；`Scratch_Size` 仍为 0（不 spill）。
- **回退**：`git checkout -- src/moe_device.h`。

### E3（若 E1 判"不是几何"，或想单独定"1/4 机器"这一项）——行到 wave 组的映射改交织

改 `src/moe_device.h` 两处（计算与 epilogue 的 `ej`）：`ebase = 16 * wave` /
`ej = ebase + j`（`:1785`、`:1816`、`:1860`）改成 `ej = j * 8 + wave`，让 8 个软件组
轮流拿行（同组内仍是同一行，epilogue 的"32 lane = 一个量化块"假设不破）。

- **判据（这一步是判别器，不是修复）**：若每 stage 时间**变长**，说明是延迟受限
  （算得更快反而盖不住延迟）⇒ 走 E2；若**变快**，说明瓶颈在计算窗口的发射
  （1/4 机器干全部 dp4a），下一步该改内层而不是流水深度。
- **回退**：`git checkout -- src/moe_device.h`。

顺序建议：**E1 → E3 → E2**。E1 最便宜且直接补上"代理从没测过的几何"；E3 用一次
A/B 把剩下的两个候选（延迟受限 vs 计算窗口受限）分开；E2 才是真正的修复候选。

---

## 8. 附：本轮用到的命令

```sh
# 基线（真实权重）
MOE_GGUF="/home/bing/文档/Strata/Models/qwen4-35b-a3b/trunk40-UD-Q4_K_M.gguf" \
  ACE_BACKEND_DIR=$PWD/build/lib tests/run_l0.sh build/bin/bench_moe_gguf HIP prefill 1044

# 计数器（合成 Q4_K，同几何；4 个/遍）
QWEN4_PREFILL_WFMT=q4k ACE_BACKEND_DIR=$PWD/build/lib \
  rocprofv3 --pmc SQ_INSTS_VMEM_RD SQ_INSTS_LDS SQ_WAIT_INST_LDS TCC_EA_RDREQ \
            --kernel-trace -f csv -o /tmp/mp4/p -- ./build/bin/bench_qwen4_prefill HIP 1044 1

# 反汇编（见 §3）
/opt/rocm/llvm/bin/clang-offload-bundler -unbundle -type=o \
  -targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  -input=build/src/hip/hip_builtin_moe.hsaco -output=/tmp/moe_gfx906.o
/opt/rocm/llvm/bin/llvm-objdump -d --no-show-raw-insn /tmp/moe_gfx906.o
```

注：`rocprofv3` 起进程时若报 `ASan runtime does not come first`，加
`LD_PRELOAD=/usr/lib/gcc/x86_64-linux-gnu/15/libasan.so ASAN_OPTIONS=detect_leaks=0`；
一次挂 8 个计数器会让内核重放把 20 GB 权重的工况拖到十几分钟，**按 4 个一遍分开跑**。
