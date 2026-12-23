# 所有权与能力层：设计（未实现）

状态：**设计稿，等确认后再改头文件与实现。** 本文只给接口签名、语义、错误码
矩阵与对现有后端的影响，不含任何代码改动。

范围：三项本来是一层——ace 要说清"这块内存是谁的、这块格式我能不能吃、这个块
要求什么对齐"。三项一起设计，避免各写一套。

## 0. 接口演进规则（先修正口径）

原来的表述是"公开头零外溢"，这条太死：它把"能力缺了也不能声明"当成了原则，反而
逼出 ABI 级逃生口（§2.3 的"名字调用"）。改为：

- **红线是"不许优化细节外溢"**：不得把某个内核的私有形状、tile 常量、LDS 大小、
  参数顺序泄漏到公开语义里，也不得为了某一端特调而加只有它用的开关。
- **声明真实能力的接口是允许的新增**：所有权、能力查询、块描述这类"调用方必须
  知道才能正确使用库"的东西，该在公开头里。条件是——
  1. 显式更新 `tests/api_snapshot.txt` 并在提交说明里写明新增清单；
  2. 在文档里写清"为什么必须在公开层"（不给替代做法）；
  3. 新增符号只增不改：已有符号的语义与签名不动。
- 已经冻结的部分（既有 35 个快照项）仍然不许改语义；结构性调整（如给
  `ace_dtype_pack_t` 加字段）必须单独一条提交、单独说明 ABI 影响。

（里程碑门槛里"公开接口零外溢"的表述按本条替换，见
[BACKEND_CONTRACT.md](BACKEND_CONTRACT.md) §1。）

## 1. 缓冲区零拷贝包装

### 1.1 现状

`ace_buffer_t` 只能来自 `ace_buffer_alloc`（`include/ace.h:847`）。Strata 的权重
在它自己的分配器里（一次读盘、58 GB），交给 ace 只有两条路：复制（不可接受）或
让 ace 重新分配、把权重读进 ace 的 buffer（等于把所有权转给库）。两条都不该是
唯一选项。

### 1.2 提议接口

```c
/* 缓冲区的所有权归属 */
typedef enum {
    ACE_BUF_OWN_NONE = 0,  /* ace 不释放底层内存；调用方保证其生命周期 */
    ACE_BUF_OWN_FREE = 1,  /* ace 用后端的释放接口释放（仅 CPU 的 host 内存与
                              由 ace 自己分配的设备内存允许） */
} ace_buffer_own_t;

/* 缓冲区的访问权限（只影响后端选择的路径与断言，不改变数据） */
#define ACE_BUF_F_READONLY  0x1u  /* 只读（权重）：不得作为输出参数 */
#define ACE_BUF_F_DEVICE    0x2u  /* ptr 是设备指针（否则是 host 指针） */

/* 包装一段外部内存成 ace_buffer_t（不拷贝） */
ACE_API ace_error_t ace_buffer_wrap(ace_device_t dev, void* ptr, size_t size,
                                    ace_buffer_own_t own, unsigned int flags,
                                    ace_buffer_t* out);
```

### 1.3 语义

| 项 | 规定 |
|---|---|
| 谁释放 | `own == ACE_BUF_OWN_NONE`：`ace_buffer_free(handle)` 只回收句柄，**绝不**释放 `ptr`；调用方必须在所有已入队的内核完成后才能释放它（在其 stream 上同步）。`own == ACE_BUF_OWN_FREE`：由 ace 释放，仅接受 CPU host 内存 |
| 引用计数 | 句柄带引用计数；`ace_buffer_slice` 增加、`free` 减少，底层只在 `own == FREE` 且归零时释放 |
| 对齐 | `ptr` 必须满足该格式的块对齐（§3 的 `align`）与 4 字节的行步长要求；不满足返回 `ACE_ERROR_INVALID`（不静默降级） |
| 只读权重 | `ACE_BUF_F_READONLY` 时，任何把该 buffer 当输出参数的调用返回 `ACE_ERROR_INVALID`（debug 断言 + release 下也可检）；后端可据此选只读路径 |
| 可写激活 | 不加该标志的 buffer 可写；同一 buffer 同时作为输入输出（in-place）不在本设计范围，调用方自理 |
| 地址空间 | CPU：host 指针；CUDA/HIP：必须是当前 device context 下的设备指针（`hipMalloc`/`cudaMalloc`/`hipHostMalloc` 的 UVA 地址）；OpenCL/Vulkan：返回 `ACE_ERROR_NOT_SUPPORTED`（不透明句柄，与 `ace_buffer_slice` 的既有约定一致） |
| 与 slice 的关系 | wrap 之后仍可 slice（slice 只是句柄，不释放底层） |

### 1.4 明确不做的事

- 不做跨设备的自动迁移（`ace_buffer_copy` 已覆盖显式拷贝）。
- 不做长度校验以外的内容校验；不检查 `ptr` 是否真的是设备指针（各后端 API 会
  在第一次使用时失败，返回 `ACE_ERROR_DEVICE`）。
- 不为 wrap 出来的 buffer 加"每 token 转换"路径（违反既有铁律）。

## 2. 能力查询

### 2.1 现状

"这个后端 + 这个格式 + 这个形状能不能跑"没有 API；调用方只能发一次真调用看返回
码。更糟的是返回码语义不一致：非 HIP 后端对 `fmt=Q4_K` 返回
`ACE_ERROR_INVALID`（`src/hip/hip_builtin_kernels.c`、`cuda/cuda_builtin_kernels.c`、
`vulkan/vulkan_builtin_kernels.c` 的格式检查），把"能力缺失"与"参数错误"混成
一个码，调用方无法据此决定回退。

### 2.2 提议接口

```c
typedef enum {
    ACE_CAP_SUPPORTED   = 0,  /* 该后端能跑，参数也在范围内 */
    ACE_CAP_UNSUPPORTED = 1,  /* 能力缺失：格式未实现 / 形状超出该路径的限制 */
    ACE_CAP_INVALID     = 2,  /* 参数本身不合法（空指针、负数、E/N/K=0 等） */
} ace_capability_t;

/* 能力位（返回给调用方做路径选择的附加信息） */
#define ACE_CAPF_ASYNC        0x1u  /* 支持 _async 提交 */
#define ACE_CAPF_NEEDS_ALIGN  0x2u  /* 需要块对齐（见 §3） */
#define ACE_CAPF_FUSED_GU     0x4u  /* gate/up + SwiGLU + H 量化一次发射 */

typedef struct {
    /* in */
    ace_device_t   device;
    const char*    op;         /* "moe_gemm" / "moe_gu_stage" / "gemv" / ... */
    ace_dtype_t    fmt;        /* 权重格式；标量算子填激活 dtype */
    ace_act_fmt_t  afmt;       /* 激活格式；不适用的算子填 ACE_ACT_FMT_T */
    int E, N, K, TM;           /* 形状约束；填 0 表示"不关心这一维" */
    /* out */
    ace_capability_t verdict;
    unsigned int   flags;
    size_t         lds_bytes;  /* 该 op 的动态 LDS 需求（0 = 不用） */
    int            k_multiples;/* K 必须是它的整数倍（1 = 无约束） */
    int            tm_multiples;/* TM 必须是它的整数倍（1 = 无约束） */
} ace_cap_query_t;

ACE_API ace_error_t ace_capability_query(ace_cap_query_t* q);
```

- 返回 `ACE_OK`：查询本身成功，`q->verdict` 给出结论（注意：**查询成功不等于
  支持**）。
- 返回非 `ACE_OK`：查询不成立（`q` 为空、`op` 名字不认识、`device` 无效）。
- `verdict == ACE_CAP_INVALID` 表示"你给的形状/格式组合本身矛盾"（如 `K=0`），
  与 `UNSUPPORTED`（"这台机器/这个后端做不到"）严格分开。

### 2.3 错误码矩阵（现状 → 目标）

`ace_error_t` 现有值：`ACE_OK(0)`、`MEM(-2)`、`DEVICE(-3)`、`COMPILE(-4)`、
`LAUNCH(-5)`、`IO(-6)`、`BACKEND(-7)`、`NOT_FOUND(-8)`、`INVALID(-9)`、
`NOT_SUPPORTED(-10)`。

| 调用 | 现状返回 | 目标返回 |
|---|---|---|
| `ace_builtin_moe_gemm(fmt=Q4_K)` @HIP | `INVALID`（`builtin_moe_gemm` 只认 Q8_PACKED） | `ACE_OK`，内部按格式表分派到 `builtin_moe_gemm_kq` |
| `ace_builtin_moe_gemm(fmt=Q4_K)` @CUDA/OpenCL/Vulkan/CPU | `INVALID` | `NOT_SUPPORTED` |
| `ace_builtin_moe_gemm(fmt=Q5_K/Q6_K)` 任意后端 | `INVALID` | `NOT_SUPPORTED`（prefill 分组 GEMM 没有这两条实现；decode 有） |
| `ace_builtin_moe_gemm(fmt=Q8_PACKED)` 且 `K%32!=0` | `INVALID` 或越界 | `INVALID`，并由 `k_multiples` 提前挡掉 |
| `ace_buffer_wrap` @OpenCL/Vulkan | 新符号 | `NOT_SUPPORTED` |
| `ace_buffer_wrap` 且 `ptr` 未达 `align` | 新符号 | `INVALID` |

规则写死两条，后续所有新增算子沿用：

1. **格式/形状超出该后端实现范围 → `ACE_ERROR_NOT_SUPPORTED`**（可回退）。
2. **调用参数本身不合法 → `ACE_ERROR_INVALID`**（不可回退，是调用方的 bug）。

### 2.3.1 判据表（2026-12-23 定稿，逐条对得上代码）

"能力缺失"与"这条路径的几何/数据面不支持"都算**可回退**，返回
`ACE_ERROR_NOT_SUPPORTED`；"参数"与"容量"都是**调用方的错**，返回
`ACE_ERROR_INVALID`。两类不允许混用，混用会让调用方要么白回退、要么带着 bug
继续跑。

| 情形 | 返回码 | 判据（代码落点） |
|---|---|---|
| 格式的"形状类"认出来了（每 256 值一块），但本后端没实现这一种 | `NOT_SUPPORTED` | `src/hip/hip_builtin_kernels.c:3286`（down）、`:3407`（gate/up）；CPU/CUDA/OpenCL/Vulkan 的 `*_builtin_moe_gemm_launch` 同一条 |
| 数据面不支持：原始块只做 int8 激活（`afmt != INT8`） | `NOT_SUPPORTED` | `src/hip/hip_builtin_kernels.c:3289` |
| 几何不支持：down 要求 `K%256==0`、`N%128==0`、`TM<=128` | `NOT_SUPPORTED` | `src/hip/hip_builtin_kernels.c:3290`（gate/up 是 `N%64`、`:3408`） |
| 几何不支持：Q4_K 的 down 段要求调用方 tile 行数 ≤128 | `NOT_SUPPORTED` | `src/core/engine_moe.c:245` |
| 参数不合法：空指针、`E/N/K/TM/cap<=0`、`afmt` 取值非法 | `INVALID` | 各 `*_builtin_*_launch` 的入口校验 |
| 参数不合法：权重基址不满足该格式的对齐（`ace_dtype_align`） | `INVALID` | `src/hip/hip_builtin_kernels.c:3294`、`:3412` |
| 容量不足：tile 列表容量 `cap < num_tiles[0]` | `INVALID` | `src/core/engine_moe.c:117-126`（两个阶段入口各判一次） |
| 缓冲区越界：读写/切片/拷贝超过 `ace_buffer_t.size` | `INVALID` | `src/core/engine_memory.c:38,82,90,97`、`engine_runtime.c:307,320,333` |

容量的判定方式（不加每次发射的同步）：`cap >= E + ceil(rows/TM)`（tile 数上界）
时直接放行，不做设备读；只有小于上界时才读一次 `num_tiles[0]`（4 B，每次阶段
调用最多一次），确实超出就 `INVALID`，且在发射任何计算之前返回。

### 2.4 调用方（Strata）的用法

```
for 每个算子:
    q = {device, op, fmt, afmt, E, N, K, TM};
    if (ace_capability_query(&q) != ACE_OK || q.verdict != ACE_CAP_SUPPORTED)
        -> 走自己的实现（回退）
    else
        -> 调 ace；真调用若返回 NOT_SUPPORTED，也回退（与查询结果不一致时以调用
           结果为准，并把这次不一致记日志——用于发现能力表与实现漂移）
INVALID 一律不回退，作为 bug 报出。
```

## 3. 对齐是 dtype 的属性，不引入新类型（2026-12-23 定稿，撤回 _info2/_ex）

**撤回上一稿的做法**：不加 `ace_dtype_pack_t` 字段、不加 `ace_dtype_pack_info2()`、
不加 `*_ex + struct_size`。理由：pack 的身份由 `ace_dtype_t` 承担，一个概念只对应
一个类型；再加一层结构体会让"每新增一种量化格式"要同步改两处。

### 3.1 定稿接口

```c
/* 该 dtype 的块基址最小对齐（字节）。由块字节数派生，不另存一份数据。
 * 只是查询，不改任何既有符号的签名。 */
static inline void ace_dtype_align(ace_dtype_t dtype, size_t* align);
```

- 实现（v1.46.0，`include/ace.h`）：取 `ace_dtype_pack_info(dtype).bytes`，返回
  "不超过 16 的最大 2 的幂因子"；`align` 为空时什么都不写。头文件内联，没有
  新增 ABI 符号，也不进 `ACE_API`。
- 现有 `ace_dtype_pack_info()` 与 `ace_dtype_pack_t` 原样不动。

### 3.2 新增一种量化格式的操作路径（规范）

一处定义、四处引用，不允许再出现第二套类型：

1. **`ace_dtype_t` 加一个枚举值**（`include/ace.h`）；
2. **dtype 表加一行**：块字节、块值数（`ace_dtype_pack_info()`）、对齐
   （`ace_dtype_align()`）、解码器入口（`src/gemv_quant_device.h` 里的
   `Ace*FastDec` 类，或 prefill 侧的 stage 解码函数）；
3. 各后端的能力表加一条（§2.3 的矩阵）；
4. L1 对拍加一条用例。

### 3.3 逐格式对齐表（实测，写死不得"整族统一"）

全部由块字节数派生（`ace_dtype_align`），逐格式核对过（`tests/test_api.c` 的
`dtype_metadata` 用例逐条断言）：

| 格式 | 块字节 | 块值数 | align | 依据 |
|---|---|---|---|---|
| Q4_K | 144 | 256 | 16 | prefill 与 decode 都用 `uint4` 取载荷 |
| Q5_K | 176 | 256 | 16 | 同上（decode 侧） |
| Q6_K | 210 | 256 | **2** | 210 = 2×3×5×7，只含一个因子 2：第 2 个块基址 ≡ 2 (mod 16)，16 字节读会越界；只能按 16 位拼字读 |
| IQ4_XS | 136 | 256 | **8** | 136 = 8×17；块内码在 `8 + 16·ib` ≡ 8 (mod 16)，按 32 位读，不能 16 字节整取 |
| Q4_0 | 18 | 32 | 2 | 18 = 2×9，块头是 fp16 |
| Q8_0 | 34 | 32 | **2** | 34 = 2×17，只有 2 字节对齐 |
| Q8_PACKED | 36 | 32 | **4** | 36 = 4×9；码按 dword 读，旁路 float 缩放是独立张量 |
| F16/BF16 | 2 | 1 | 2 | 按类型 |
| F32/INT32 | 4 | 1 | 4 | 按类型 |
| F64/INT64 | 8 | 1 | 8 | 按类型 |

不对齐时的策略：**直接拒绝（`ACE_ERROR_INVALID`），不做慢路径**——慢路径等于
每 token 路径上的格式转换，违反既有铁律。需要时由上层在加载期把张量对齐
（GGUF 的每个张量本来就在 32 B 边界上，逐张量 wrap 不会触发）。

### 3.4 现有代码里"同一件事被描述两遍"的地方（已核实，标注待收）

| 描述对象 | 第一处 | 第二处 | 第三处 |
|---|---|---|---|
| Q4_K 块字节/块值数 | `include/ace.h:313`（`ace_dtype_pack_info` → {144, 256}） | `src/moe_device.h:1352-1353`（`ACE_Q4K_BLK_BYTES 144` / `ACE_Q4K_BLK_VALS 256`） | `src/gemv_quant_device.h:1203`（`AceQ4KFastDec::BLK_BYTES = 144`） |
| Q5_K | `ace.h`（176/256） | `gemv_quant_device.h:1233`（`BLK_BYTES = 176`） | — |
| Q6_K | `ace.h`（210/256） | `gemv_quant_device.h:1266`（`BLK_BYTES = 210`） | — |

处理进度（v1.46.0）：prefill 的 gate/up 体已不再引用 `ACE_Q4K_BLK_BYTES`——
块字节数由 host 从 `ace_dtype_pack_info()` 读出后作为 `wblk_bytes` 参数下发，
设备端没有第二张表；`ACE_Q4K_BLK_VALS` 改名 `ACE_KQ_BLK_VALS`（形状类约束）。
仍待收：down 体与 `Ace*FastDec::BLK_BYTES`。下一轮`moe_device.h` 的宏与 `Ace*FastDec::BLK_BYTES`
改为从 `ace_dtype_pack_info()` / `ace_dtype_align()` 派生，做到一处定义；
在收掉之前，任何一处改动都必须在同一提交里同步另两处。

## 4. 对现有后端的影响

| 后端 | wrap | capability | align |
|---|---|---|---|
| CPU | host 指针直接存；`OWN_FREE` 可用 | 静态表，全部标量算子 SUPPORTED；块格式按现有 CPU 模拟路径 | 4 B（标量） |
| HIP | 设备指针 + 引用计数；OpenCL/Vulkan 式的句柄不涉及 | 由现有 launch 函数的格式/形状检查生成（`hip_builtin_moe_*_launch` 里已有的判断就是表的来源） | 见表 §3.1 |
| CUDA | 同 HIP（须同一 context） | 同上（`cuda_builtin_kernels.c` 的检查） | 同上 |
| OpenCL / Vulkan | `NOT_SUPPORTED` | `UNSUPPORTED` 全集（除标量算子） | 同上 |

改动量估计：
- `include/ace.h`：+2 符号（`ace_buffer_wrap`、`ace_capability_query`）、+2 enum、
  +2 结构体、`pack_info` 或 `pack_info2` 一处；快照 35 → 37/38 项。
- 每个后端：wrap 一个函数（10~20 行）；capability 一个静态表 + 一个查询函数
  （40~80 行），表内容直接搬现有的 launch 函数里的 `return ACE_ERROR_INVALID`
  判断，改成 `NOT_SUPPORTED` 并集中到表里。
- 测试：`test_moe_ops` 里 Q4_K 用例当前的"INVALID 也算跳过"可以收回成
  `NOT_SUPPORTED` 才跳过；快照测试更新。

## 5. 定稿决定（2026-12-23）

1. **不引入新类型**：不加 `ace_dtype_pack_t` 字段、不加 `_info2`、不加 `*_ex`。
   对齐走独立的 `ace_dtype_align(dtype, &align)`；既有符号只增不改。
2. **wrap 对齐不满足直接拒绝**（`ACE_ERROR_INVALID`），不做慢路径。
3. **能力查询用字符串 op 名**：未知名字返回 `ACE_ERROR_INVALID`，能力缺失返回
   `ACE_ERROR_NOT_SUPPORTED`。
