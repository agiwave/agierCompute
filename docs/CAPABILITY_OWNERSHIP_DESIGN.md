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

## 3. 块描述补对齐字段

### 3.1 现状与实测事实

`ace_dtype_pack_t`（`include/ace.h:296-301`）只有 `{bytes, elems}`。实际内核按
最宽宽度取数：

| 格式 | 块字节 | 块值数 | 内核的实际取数 | 需要的最小块对齐 |
|---|---|---|---|---|
| Q4_K | 144 | 256 | `uint4`（16 B）× 2 + 4 个 dword 头 | **16 B** |
| Q5_K | 176 | 256 | 同上（decode 侧；prefill 无实现） | 16 B |
| Q6_K | 210 | 256 | dword（210 不是 16 的倍数，块基址逐块错位，不能用 16 B 读） | **4 B** |
| Q8_0 | 34 | 32 | dword | 4 B |
| Q8_PACKED | 36 | 32 | `uint4`（码）+ float（旁路缩放，独立张量） | 16 B（行首 4 B） |
| 标量 F16/BF16/F32 | 2/2/4 | 1 | 按类型 | 2/2/4 B |

Q6_K 这一行是这条设计的存在理由：**210 不是 16 的倍数**，所以"块格式一律 16 字节
对齐"是错的；调用方（或上层 GGUF 解析）如果把 Q6_K 紧密排布，第 2 个块的基址
就是 210 ≡ 2 (mod 16)，16 字节读会越界。

### 3.2 提议改动

```c
typedef struct {
    size_t bytes;   /* 每个打包块的字节数（不变） */
    size_t elems;   /* 每个打包块包含的逻辑元素数（不变） */
    size_t align;   /* 新增：块基址的最小对齐（字节）；0 视为无要求 */
} ace_dtype_pack_t;
```

- `ace_dtype_pack_info()` 的返回值补上 `align`（上表右列）。
- 行步长：`row_bytes = ceil(K / elems) * bytes`，要求 `row_bytes % 4 == 0`
  （dword 访问）；不满足的 K 由 `ace_capability_query` 的 `k_multiples` 提前挡。
- **不对齐时的策略：直接拒绝**（`ACE_ERROR_INVALID`），不做自动慢路径。
  理由：慢路径等于"每 token 路径上的格式转换"，违反既有铁律；需要时由上层
  在加载期把张量对齐（GGUF 的每个张量本来就在 32 B 边界上，逐张量 wrap 不会
  触发这个问题，只有在"把多个块紧凑拼在一起再 wrap"时才会）。

### 3.3 ABI 影响（必须单独说明）

`ace_dtype_pack_t` 由 `static inline` 函数按值返回，给它加字段会改变已编译调用方
看到的 struct 大小与布局。处理方式：

1. 单独一条提交，`tests/api_snapshot.txt` 显式更新并写明"struct 加字段"；
2. 调用方必须重新编译（源码级兼容，二进制不兼容）；
3. 若需要二进制兼容，替代方案是新增 `ace_dtype_pack_info2()` 返回新 struct，
   旧的保持不变——**推荐这条**，代价是多一个符号。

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

## 5. 待确认的三个决定

1. `ace_dtype_pack_t` 加字段，还是新增 `ace_dtype_pack_info2()`（推荐后者）。
2. `ace_buffer_wrap` 的对齐不满足时：拒绝（本文推荐）还是允许慢路径。
3. 能力查询的 `op` 用字符串还是枚举（字符串便于新增不改头，枚举便于编译期检查；
   本文用字符串，与 `ace_builtin_kernel(name)` 一致）。
