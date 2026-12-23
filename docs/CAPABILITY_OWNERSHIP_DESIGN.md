# 所有权与能力层：设计（已实现 §1，其余仍是设计）

状态：**§1 的零拷贝导入已实现（2026-12-24）**；§2 的算子能力表仍是设计稿。
§1、§6~§8 是实现口径，§9 是实现记录（与设计稿的偏差、验证与未验证项）。

范围：三项本来是一层——ace 要说清"这块内存是谁的、这块格式我能不能吃、这个块
要求什么对齐"。三项一起设计，避免各写一套。

**版本 2（2026-12-24）**：§1 从 40 行雏形扩写成完整的零拷贝导入设计（所有权与
生命周期、只读/读写、对齐与布局、错误码、能力查询、与 `ace_dtype_t` 的关系），
新增 §6（快照影响）、§7（文件与行级范围）、§8（最小改动清单）。修订而不是另写
一份文档，理由是仓库明令禁止"两边各说一套"（[WEIGHT_LAYOUT_SPEC.md](WEIGHT_LAYOUT_SPEC.md) §0）；
本文对 wrap 的签名与语义是唯一权威，v1 雏形里的写法以本文为准。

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
- 已经冻结的部分（当前快照 150 行：3 行 header 摘要 + 17 行 `enum` + 17 行
  `pack` + 113 行 `registry`）仍然不许改语义；结构性调整（如给
  `ace_dtype_pack_t` 加字段）必须单独一条提交、单独说明 ABI 影响。

（里程碑门槛里"公开接口零外溢"的表述按本条替换，见
[BACKEND_CONTRACT.md](BACKEND_CONTRACT.md) §1。）

## 1. 零拷贝导入外部内存

本节回答一个问题：调用方已经有一段内存（Strata 的权重分配器、留在主机内存的
Qwen4 PLE 表 10.7 GiB、KV/arena），怎样让 ace 在**不复制**的前提下用它，而且
"谁释放、能不能写、对齐够不够、失败怎么回退"四件事都不含糊。

### 1.1 现状（逐条对得上代码）

- `ace_buffer_t` 只能来自 `ace_buffer_alloc`（`include/ace.h:866`）。切片
  `ace_buffer_slice`（`include/ace.h:878`）只在同一底层分配内换偏移。没有 import。
- 核心层把 `buf->ptr` 原样交给后端（`src/core/engine_kernel.c:205`、
  `src/core/engine_runtime.c:126`），而 `buf->ptr` 的**含义按后端而变**：CPU 是裸
  地址（`src/cpu/cpu_backend.c:162`），HIP/CUDA 是 `hip_buffer_t*` /
  `cuda_buffer_t*` 视图对象（`src/hip/hip_backend.h:46-49`、
  `src/cuda/cuda_backend.h:47-50`），OpenCL/Vulkan 是不透明对象。所以"让句柄指向
  外部内存"不是改一个指针，而是**要后端造一个自己的视图对象**。这一条决定了后面
  的最小改动落在后端 ops 上，而不是只改核心层。
- 跨进程导入 `ace_buffer_import_mem_handle`（`include/ace_runtime.h:126`）返回的是
  **裸指针**，不是 `ace_buffer_t`；HIP/OpenCL/Vulkan 三条实现都返回
  `ACE_ERROR_NOT_SUPPORTED`（`src/hip/hip_runtime_ext.c:239-251`、
  `src/opencl/opencl_runtime_ext.c:289-299`、`src/vulkan/vulkan_runtime_ext.c:434-441`），
  只有 CUDA 真导入了 IPC 句柄（`src/cuda/cuda_runtime_ext.c:269-288`）。它解决的是
  "另一个进程的显存"，不是"本进程已有的内存"。
- `ace_buffer_alloc_managed`（`src/core/engine_runtime.c:399`）是**分配**，不是导入：
  它替你申请，所以改变不了"这块内存已经在调用方手里"这个前提。

结论：缺的入口就一个——把已有内存变成 `ace_buffer_t`，不拷贝，并说清谁释放。

### 1.2 提议接口

```c
/* 底层内存归谁释放 */
typedef enum {
    ACE_BUF_OWN_NONE = 0,  /* 调用方持有；ace_buffer_free 只回收句柄（默认） */
    ACE_BUF_OWN_FREE = 1,  /* 所有权转移给 ace，由 ace 释放（v1 仅 CPU host 内存） */
} ace_buffer_own_t;

#define ACE_BUF_F_READONLY 0x1u  /* 只读视图：不得作为写/拷贝目标 */
#define ACE_BUF_F_DEVICE   0x2u  /* ptr 是内核可直接寻址的地址（否则是主机地址） */

ACE_API ace_error_t ace_buffer_wrap(ace_device_t dev, void* ptr, size_t size,
                                    ace_dtype_t dtype, ace_buffer_own_t own,
                                    unsigned int flags, ace_buffer_t* out);

/* 包装前的能力查询：caps 是 ACE_CAPF_WRAP_* 的位或，0 = 不支持任何形式 */
#define ACE_CAPF_WRAP_HOST   0x8u   /* 接受主机地址（malloc 或页锁定主机内存） */
#define ACE_CAPF_WRAP_DEVICE 0x10u  /* 接受设备地址 */
#define ACE_CAPF_WRAP_FREE   0x20u  /* 接受 ACE_BUF_OWN_FREE */

ACE_API ace_error_t ace_buffer_wrap_caps(ace_device_t dev, unsigned int* caps);
```

三个参数最容易被理解错，先钉死：

| 参数 | 语义 | **不是**什么 |
|---|---|---|
| `dtype` | **只声明基址对齐粒度**：`align = ace_dtype_align(dtype)`，用它校验 `ptr` | 不是"这块内存的内容类型"；不存进句柄，不校验 `size % 块字节`（理由见 §1.5） |
| `own` | 谁释放 `ptr` | 不是引用计数，不代表"导入后可以立刻释放" |
| `flags` | 视图属性（只读、地址空间） | 不是路径开关，不选内核、不改取数方式 |

### 1.3 所有权与生命周期

| 项 | 规定 |
|---|---|
| 谁释放 `ptr` | `OWN_NONE`：**调用方**。`ace_buffer_free` 只回收句柄与后端视图对象，一次 `free`/`munmap`/`clRelease` 都不做。`OWN_FREE`：ace 释放；v1 只接受 CPU host 内存，且 `ptr` 必须是 `malloc`/`calloc`/`aligned_alloc` 的**分配起点**（不是分配中间的偏移） |
| 引用计数 | **不加**。现状 `struct ace_buffer_` 只有 `owns_mem` 与 `base` 两个字段（`src/core/engine_internal.h:62-69`），`ace_buffer_slice` 本身也不计数。只给 wrap 加计数会得到"slice 有、alloc 没有"的半套语义，比不加更危险 |
| 导入后能否立刻释放原缓冲 | **不能**（`OWN_NONE`）。`OWN_FREE` 是"所有权转移"（ace 在释放时替你 free），不是"立刻放手" |
| 后端是否需要 retain/release | **不需要**。裸指针不带分配器身份，无法"加一次引用"；CUDA 的 `cuMemRetainAllocationHandle` 只对 VMM 分配有效，HIP 没有对应物。给一部分后端加、另一部分不加，会让同一段调用方代码在不同后端有不同的生命期规则，这正是要避免的"每端一套" |
| 唯一承诺的顺序 | ① `ace_finish(dev)`（或同一 stream 的 `ace_stream_sync`）保证用过它的内核已结束；② `ace_buffer_free` 先所有 slice、再根句柄；③ 仅 `OWN_NONE`：此时才由调用方释放 `ptr` |
| 导入失败时原缓冲的状态 | 任何非 `ACE_OK` 返回都保证：**没有创建句柄、没有改动 `ptr` 指向的内存、没有改变所有权、`*out` 不被写**。调用方可以原样改用别的路径（复制、`ace_buffer_alloc`+`write`、回退到自己的实现），不需要清理 |
| 导入成功但后续失败 | 只读视图下内存内容不变；可写视图下可能已被部分写入。ace 不做事务，不回滚 |

`ace_buffer_free` 是 `void`（`include/ace.h:869`），所以"释放失败"没有返回码可
报；这也是 `OWN_FREE` 只放开 CPU host 内存的一个原因——GPU 端的释放失败在 HIP/CUDA
上只能打印，而 CPU 的 `free` 没有可失败路径。

### 1.4 只读与读写：一个 bit，不新造枚举

权重映射只读，KV/arena 需要读写。表达方式只有一条：`ACE_BUF_F_READONLY` 一个
bit，**缺省可写**。

- 不新增 `ace_buf_access_t { READ, WRITE, READ_WRITE }` 这类枚举：三值会造出
  `READ|WRITE` 这种需要额外规则才说得通的非法组合，而"只读/可写"本来就是一个
  布尔性质。
- 沿用既有属性写法：`unsigned int flags` 位词（`ace_event_create(dev, int flags, …)`、
  `ace_compile_config_t.flags`（`include/ace.h:488`）都是这个形状），不再立第二套。
- 传播：`ace_buffer_slice` 产生的切片**继承** READONLY（切片不能把只读变可写）。
- 强制点放在核心层的写入口，不在内核里猜：
  `ace_buffer_write`（`src/core/engine_memory.c:79`）、
  `ace_buffer_write_async`（`src/core/engine_runtime.c:303`）、
  `ace_buffer_copy` 的 `dst`（`src/core/engine_memory.c:95`）、
  `ace_buffer_copy_async` 的 `dst`（`src/core/engine_runtime.c:329`）返回
  `ACE_ERROR_INVALID`。读操作不受限。
- 诚实边界：`ace_kernel_invoke` 的参数表只有"是不是 buffer"这一条信息
  （`ACE_ARG_BUFFER`，`include/ace.h:461`），没有输入/输出角色。所以"把只读 buffer
  当输出"在内核路径上**不会被拦**；需要角色信息的公开封装（如
  `ace_builtin_moe_gemm` 的输出参数）可以在自己的入口判。这是本设计的已知上限，
  不靠加参数方向位来补（那会把角色语义塞进 `types` 数组，属于外溢）。
- 只读对后端的作用只有一个：允许后端选只读路径。v1 不改变任何内核的取数。

### 1.5 对齐与布局

对齐值不是一张新表，就是 `ace_dtype_align`（`include/ace.h:349-360`，由块字节数
派生），`tests/test_api.c:142-165` 逐条断言：

| 格式 | 块字节 | align |
|---|---|---|
| Q4_K / Q5_K | 144 / 176 | **16** |
| IQ4_XS | 136 | **8** |
| Q8_PACKED | 36 | **4** |
| Q6_K | 210 | **2** |
| Q4_0 / Q8_0 | 18 / 34 | **2** |
| 标量 | 按类型 | 元素字节数 |

**更正一条口径**：Q6_K 的 210 B 块只能保证 **2 B** 对齐，不是 4 B。210 = 2·3·5·7，
只含一个因子 2，`ace_dtype_align(ACE_DTYPE_Q6_K)` 返回 2。"4 B"这条称不住：块 `k`
的基址是 `ptr + 210k`，即使 `ptr` 本身 4 对齐，奇数 `k` 也落在 `≡ 2 (mod 4)`，32 位
读照样越界。所以对外只写 2，内核按 16 位拼字读。以代码与
`WEIGHT_LAYOUT_SPEC.md` §4 为准。

声明与校验：

1. 调用方按"这块内存能保证的基址对齐粒度"填 `dtype`（混合容器见第 3 条）。
2. `align = ace_dtype_align(dtype)`；`(uintptr_t)ptr % align != 0` → `ACE_ERROR_INVALID`。
3. **不校验 `size % 块字节 == 0`**。反例是主容器本身：Q4_K gate/up + Q5_K down 的
   单专家 blob 是 `1,900,544` B（按 `WEIGHT_LAYOUT_SPEC.md` §3.3 的行宽算出），既不是
   144 的整数倍也不是 176 的，要求整除会把专家 blob 挡在门外。真正的逐张量校验留在
   发射入口（`src/hip/hip_builtin_kernels.c:3294`、`:3412` 的 `ace_dtype_align` 判断），
   wrap 只做"基址"这一层，避免成为第二个判据。
4. 不做慢路径：不对齐就拒绝，不在取数时补对齐处理（那等于每 token 路径上的格式
   处理，违反 `WEIGHT_LAYOUT_SPEC.md` §1 的铁律）。需要对齐的张量在加载期对齐
   （GGUF 的每个张量本来就在 32 B 边界上）。
5. 行内偏移由块字节累加，所以"行基址对齐"与"块对齐"是同一个数（`include/ace.h:354`
   的注释），不需要第二个对齐参数。

### 1.6 错误码（按 §2.3.1 判据表，不混用）

判据只有两条：**能力缺失 → `ACE_ERROR_NOT_SUPPORTED`（可回退）；参数／容量／形状
不合法 → `ACE_ERROR_INVALID`（调用方的 bug，不回退）**。

| # | 情形 | 返回 | 判据（代码落点） | 调用方动作 |
|---|---|---|---|---|
| 1 | `dev`/`ptr`/`out` 为空、`size == 0`、`own` 不是 0/1、`flags` 含未定义位、`dtype` 未定义 | `INVALID` | 入口校验，尚未碰后端 | 报 bug |
| 2 | 后端没有 wrap：`ops.mem_ext == NULL` 或 `mem_ext->wrap == NULL`（OpenCL/Vulkan） | `NOT_SUPPORTED` | 与 `ace_buffer_slice` 的既有约定一致（`src/core/engine_memory.c:39-41`） | 回退：复制或自己跑 |
| 3 | 地址空间不匹配：`F_DEVICE` 未置位而后端无 `ACE_CAPF_WRAP_HOST`（HIP/CUDA） | `NOT_SUPPORTED` | `mem_ext->wrap_caps` | 回退；或改用设备地址 |
| 4 | 地址空间不匹配：`F_DEVICE` 置位而后端无 `ACE_CAPF_WRAP_DEVICE`（CPU） | `NOT_SUPPORTED` | 同上 | 回退 |
| 5 | `OWN_FREE` 而后端无 `ACE_CAPF_WRAP_FREE`（HIP/CUDA/OpenCL/Vulkan） | `NOT_SUPPORTED` | 同上 | 保留所有权，或改用 `ace_buffer_alloc` |
| 6 | `ptr % align != 0` | `INVALID` | `ace_dtype_align` | **不回退**：加载期对齐后重试 |
| 7 | 句柄或后端视图对象分配失败 | `MEM` | 核心层 `calloc` / 后端视图 `malloc` | 报错 |
| 8 | 成功 | `OK` | — | `*out` 可用 |

检查顺序写死为 **1 → 2 → 3/4/5 → 6 → 7**。理由：参数错误优先（不然一个空指针会
被"回退"掩盖）；能力判定先于对齐判定（后端根本不做这件事时，返回可回退的码比返回
调用方的 bug 更有用）；对齐最后（它是唯一需要 dtype 派生的判定）。

### 1.7 能力查询：先问，不靠错误码猜

```c
unsigned int caps = 0;
if (ace_buffer_wrap_caps(dev, &caps) != ACE_OK) { /* 查询不成立，不是能力结论 */ }
if (caps & ACE_CAPF_WRAP_DEVICE) { ...零拷贝... } else { ...回退... }
```

- `ACE_OK` 只表示"查询成立"，**不等于支持**；`caps == 0` 是合法的"什么都不支持"。
- `caps` 是**承诺**：`caps & X` ⇒ 对应的 wrap 调用不会以能力理由返回
  `NOT_SUPPORTED`；`!(caps & X)` ⇒ 一定会返回 `NOT_SUPPORTED`。这条由测试钉住
  （5 个后端 × `F_DEVICE` 开/关 × `OWN_NONE/FREE`），所以"能力位与实现漂移"会红在
  测试里，而不是红在生产环境的回退路径上。
- **不带 dtype**：wrap 只做指针与映射，和格式无关；"某 dtype 能不能直接吃外部
  内存"这个问题分两半——传输侧看 `caps`，计算侧看该算子对该 dtype 的能力（§2 的
  op 查询）。合成一张"dtype × wrap"矩阵会造出并不存在的差别。测试反过来钉住这一点：
  17 个 dtype 的 `caps` 必须完全相同。
- 与 §2 的 `ace_capability_query` 是**同一份数据**：都读 `mem_ext->wrap_caps` 这一个
  字段。将来 `op = "buffer_wrap"` 落地时，`ace_buffer_wrap_caps` 变成它的薄封装，
  不建第二张能力表。

### 1.8 与 `ace_dtype_t` 的关系

- `ace_dtype_t` 仍然是格式的**唯一键**：wrap 只读 `ace_dtype_pack_info` 与
  `ace_dtype_align`，不引入第二套块描述。
- **不新增**与它并列的 pack 结构体（`ace_dtype_pack_ex_t` / `*_info2` 一律不许，
  §5 已定稿），不新增带具体 dtype 的内核注册名（`registry` 段必须零变化，
  `tests/test_api.c` 的 `builtin_kernel_names` 钉住被否决过的按格式分名）。
- 唯一新增的 dtype 相关内联是 `ace_dtype_is_valid(ace_dtype_t)`：`ace_dtype_pack_info`
  的 `default:` 返回 `{4,1}`（`include/ace.h:330`），未知 dtype 会被**静默**当成
  FLOAT32、对齐 4。边界 API 不能接受这种静默，所以 `ace_buffer_wrap` 先用它挡一次。
- 实现方式是对着枚举表最大值做范围检查（`ACE_DTYPE_FLOAT32 … ACE_DTYPE_IQ4_XS`），
  **不新增 `ACE_DTYPE_COUNT`**：那会在快照的 enum 段多出一行
  `enum ACE_DTYPE_COUNT = 17`，属于格式表变动，正是"补格式零变化"要避免的事。

### 1.9 与既有 IPC 导入的关系

- `ace_buffer_import_mem_handle` 返回裸指针，可以接着用 `ACE_BUF_F_DEVICE` 包成
  `ace_buffer_t`，这条组合是允许的（CUDA 已真实现）。
- 但**映射的生命期仍由调用方负责**：`ace_buffer_release_mapped_ptr` 在核心层是空
  操作（`src/core/engine_runtime.c:564-572`），CUDA 侧 `cuda_release_mapped_ptr` 也是
  空操作（`src/cuda/cuda_runtime_ext.c:291-296`）。wrap 不接管映射，也不改变这一点。
- 缺口记在这里，不在本设计里修：`release_mapped_ptr` 没有把设备上下文传下去，
  CUDA 的 `cuIpcCloseMemHandle` 目前无处可调。

### 1.10 明确不做的事

- 不做跨设备自动迁移（`ace_buffer_copy` 已覆盖显式拷贝）。
- 不做内容校验、不检查 `ptr` 是否真是设备指针（第一次使用时由后端 API 失败，
  返回 `ACE_ERROR_DEVICE`）。
- 不做隐式页锁定：HIP/CUDA 接受的是**已经**可寻址的地址（`hipMalloc`、
  `hipHostMalloc` 映射、注册过的内存）。`hipHostRegister` 会改进程级状态、有成本、
  失败路径复杂，留给调用方或后续独立设计。PLE 表的用法因此是：调用方用
  `hipHostMalloc` 分配，按 `ACE_BUF_F_DEVICE` 传入。这条路有一个**微基准**
  （§9.5：按行随机取 21.0 GB/s，同数据在显存里 75.8 GB/s），但**端到端没有测**，
  在 Strata 里按 `KERNEL_BENCH.md` 的口径跑过之前不写成"够用"的结论。
- 不为 wrap 出来的 buffer 加"每 token 转换"路径（违反既有铁律）。
- 不做 in-place 同一 buffer 既输入又输出的特殊语义，调用方自理。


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
| `ace_buffer_wrap` @OpenCL/Vulkan | 新符号 | `NOT_SUPPORTED`（详见 §1.6 第 2 行） |
| `ace_buffer_wrap` 且 `ptr` 未达 `align` | 新符号 | `INVALID`（§1.6 第 6 行） |
| `ace_buffer_wrap` 且地址空间与后端不匹配 | 新符号 | `NOT_SUPPORTED`（§1.6 第 3/4 行） |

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

| 后端 | wrap 的实现 | `wrap_caps` | 为什么 |
|---|---|---|---|
| CPU | `ptr` 就是裸地址（`src/cpu/cpu_backend.c:162`），wrap 不额外分配，视图就是调用方的指针 | `HOST｜FREE` | 主机内存由 `malloc` 得来时释放路径可判定；设备地址在 CPU 上没有意义 |
| HIP | 新建一个 `hip_buffer_t{ptr,size}` 视图（24 字节 `calloc`），`buf->ptr` 指向调用方的设备地址 | `DEVICE` | 核心层要求 `buf->ptr` 是后端对象，视图这一步省不掉；不隐式页锁定（§1.10） |
| CUDA | 同 HIP，`cuda_buffer_t{CUdeviceptr,size}`，须与 wrap 时的 context 一致 | `DEVICE` | 同上 |
| OpenCL | `NOT_SUPPORTED`（ops 留 NULL） | `0` | `cl_mem` 不透明，没有"给一段地址"的做法；SVM 只存在于 `alloc_managed`（`src/opencl/opencl_runtime_ext.c:307`） |
| Vulkan | `NOT_SUPPORTED`（ops 留 NULL） | `0` | `VK_EXT_external_memory_host` 未启用；`vk_import_mem_handle` 现在也是 `NOT_SUPPORTED`（`src/vulkan/vulkan_runtime_ext.c:434-441`） |

`align` 一列对五个后端相同：都是 `ace_dtype_align(dtype)`，由核心层在调用后端之前
检查，后端不重复实现。

改动量（v2，逐条落在 §7/§8）：

- `include/ace.h`：+2 个符号（`ace_buffer_wrap`、`ace_buffer_wrap_caps`）、+1 个
  枚举（2 值）、+2 个 flag 宏、+3 个能力位宏、+1 个内联（`ace_dtype_is_valid`）。
  快照项数不变（150），只有 `header ace.h` 一行变。
- 核心层：wrap 与 caps 约 90 行，`free`/`write`/`copy` 的分支约 12 行，
  `struct ace_buffer_` +3 个字段。
- 每个后端：wrap + wrap_free 约 20~25 行，ops 表 +3 行；OpenCL/Vulkan **0 行**。
- 测试：`test_memory` +6 个用例（约 180 行），`test_api` +3 行，快照 1 行。
- 与 §2 的能力层关系：本文只落地 `buffer_wrap` 这一项。§2 的算子能力表仍是设计稿，
  两者的数据源分开但同构（`mem_ext->wrap_caps` 与将来的算子能力表），不互相阻塞。

## 5. 定稿决定

### 5.1 v1（2026-12-23）

1. **不引入新类型**：不加 `ace_dtype_pack_t` 字段、不加 `_info2`、不加 `*_ex`。
   对齐走独立的 `ace_dtype_align(dtype, &align)`；既有符号只增不改。
2. **wrap 对齐不满足直接拒绝**（`ACE_ERROR_INVALID`），不做慢路径。
3. **能力查询用字符串 op 名**：未知名字返回 `ACE_ERROR_INVALID`，能力缺失返回
   `ACE_ERROR_NOT_SUPPORTED`。

### 5.2 v2（2026-12-24）对 §1 的增补

4. `ace_buffer_wrap` 增加 `ace_dtype_t dtype` 参数，**只作对齐声明**：不存进句柄、
   不校验 `size % 块字节`（专家 blob 的反例见 §1.5 第 3 条）。
5. **不加句柄引用计数**，生命周期用 §1.3 的顺序承诺；`OWN_NONE` 下调用方不得在
   `ace_finish` 之前释放原缓冲。后端不做 retain/release。
6. 只读/读写用**一个 bit**（`ACE_BUF_F_READONLY`，缺省可写），不新增访问权枚举。
7. 能力查询先落地窄接口 `ace_buffer_wrap_caps(dev, &caps)`；它和 §2 的
   `ace_capability_query(op="buffer_wrap")` 读**同一个字段** `mem_ext->wrap_caps`，
   不建第二张表。能力位是承诺，由测试对拍。
8. 错误码检查顺序写死：参数（`INVALID`）→ 能力（`NOT_SUPPORTED`）→ 对齐
   （`INVALID`）→ 分配（`MEM`）。
9. `OWN_FREE` 只放开 CPU host 内存；GPU 端要"交出所有权"就用
   `ace_buffer_alloc` + `ace_buffer_write`，不为 wrap 造第二条所有权路径。

## 6. 快照影响与变更说明

### 6.1 新增的公开声明（全部在 `include/ace.h`）

| 类别 | 名字 | 形态 | 为什么必须在公开层 |
|---|---|---|---|
| 函数 | `ace_buffer_wrap` | `ACE_API`，+1 ABI 符号 | 调用方必须能把已有内存交给库，没有替代做法（复制不可接受，重新分配等于夺取所有权） |
| 函数 | `ace_buffer_wrap_caps` | `ACE_API`，+1 ABI 符号 | 不给它，调用方只能用错误码试（try-and-fallback），而 `INVALID` 与 `NOT_SUPPORTED` 一旦混用就会带着 bug 继续跑（§2.1 已记录这个现状） |
| 枚举 | `ace_buffer_own_t`（`ACE_BUF_OWN_NONE/FREE`） | 2 值 | "谁释放"是调用方必须知道的契约，不是内部细节 |
| 宏 | `ACE_BUF_F_READONLY`、`ACE_BUF_F_DEVICE` | flag 位 | 只影响断言与后端路径选择，不表达 tile/LDS/算法 |
| 宏 | `ACE_CAPF_WRAP_HOST/DEVICE/FREE` | 能力位（0x8/0x10/0x20） | 与 §2.2 的 `ACE_CAPF_*` 同一个位词；0x1~0x4 留给 §2，值不冲突 |
| 内联 | `ace_dtype_is_valid` | `static inline`，不进 ABI | 挡住 `ace_dtype_pack_info` 对未知 dtype 静默返回 `{4,1}`（§1.8） |

### 6.2 `tests/api_snapshot.txt` 的差异（可逐条核对）

快照现在是 150 行：3 行 header 摘要 + 17 行 `enum` + 17 行 `pack` + 113 行
`registry`。本设计落地后仍然是 **150 行**，差异只有一行：

```
- header ace.h 7754c1062584f17b2c7162d3cc69ad0e9bb0082a4a6e5a43efb4aed237d65190
+ header ace.h <改动后的 SHA-256>
```

- `enum` 段零变化：`ace_buffer_own_t` **不会**新增快照行——`check_api_snapshot.py:57`
  的正则只抓 `ACE_DTYPE_` 前缀的枚举。
- `pack` 段零变化：`ace_dtype_pack_info` 一行不动。
- `registry` 段零变化：本设计不新增任何内置内核注册名（§1.8），这是硬要求。
- 不为快照新增检查项：脚本只抓 header 摘要、格式表、注册名。要把"新增符号"也变成
  自动拦截，需要在脚本里加 `symbol` 段（抓 `ACE_API` 声明；现在 `ace.h` 29 条、
  `ace_runtime.h` 32 条），那是一次独立变更、会一次增加约 60 行快照，不与本设计
  同批。

### 6.3 这次变更属于哪一类

按 §0 与 `BACKEND_CONTRACT.md` §1 的分类口径，四类写死如下，避免"顺手改一点"
被当成同一类：

| 类 | 定义 | 本次 |
|---|---|---|
| **A 声明真实能力的新增** | 只增不改；既有符号的签名与语义不动；快照只多/改 header 行 | **是（唯一一类）** |
| B 结构性调整／语义改动 | 改既有结构体字段、改既有符号签名或语义 | 否 |
| C 格式表变动 | `ace_dtype_t` 枚举或 `ace_dtype_pack_t` 的块参数变化 | 否（零变化） |
| D 注册名集合变动 | 内置内核注册名增删改名 | 否（零变化） |

### 6.4 提交说明必须附的六项

按 `WEIGHT_LAYOUT_SPEC.md` §8 与 `BACKEND_CONTRACT.md` §1 第 3 条：

1. 新增清单：§6.1 的表原样贴出，逐个写"为什么必须在公开层、没有替代做法"。
2. 快照差异：`header ace.h` 的 before/after SHA，并声明其余三段零变化。
3. 两条零变化的运行输出：`python3 tests/check_api_snapshot.py`（只有 1 组 `-/+`）
   与 `ctest -R API_Snapshot_Check`。
4. 对齐判据：`ace_dtype_align` 的逐格式值（§3.3 表），以及 Q6_K = 2 的理由。
5. `NOT_SUPPORTED` 清单：OpenCL/Vulkan 全不支持；CPU 不支持设备地址；HIP/CUDA
   不支持 host-only 地址与 `OWN_FREE`。
6. 验证记录：跑了什么、没跑什么（哪些后端没有硬件）。性能数字若没有按
   `KERNEL_BENCH.md` 口径测，就写"未测"，不许给估计值。

## 7. 将被改动的文件与行级范围

行号以当前工作区为准（`include/ace.h` 1640 行、`src/core/engine_memory.c`
128 行、`tests/api_snapshot.txt` 150 行）。

| # | 文件 | 位置（当前行号） | 改动 | 估计行数 |
|---|---|---|---|---|
| 1 | `include/ace.h` | L349-360 之后（`ace_dtype_align` 之后） | 新增 `ace_dtype_is_valid` 内联 | +5 |
| 2 | `include/ace.h` | L861-888 之后（`ace_buffer_copy` 声明之后） | 新增 `ace_buffer_own_t`、2 个 `ACE_BUF_F_*`、3 个 `ACE_CAPF_WRAP_*`、2 个函数声明 | +45 |
| 3 | `src/ace_backend_api.h` | L192-212（`ace_mem_ext_ops_t`） | 新增 3 个成员：`wrap_caps`、`wrap`、`wrap_free` | +6 |
| 4 | `src/core/engine_internal.h` | L62-69（`struct ace_buffer_`） | 新增 `external`、`free_external`、`flags` 三个字段 | +5 |
| 5 | `src/core/engine_memory.c` | L9-32（`ace_buffer_alloc`）之后 | 新增 `ace_buffer_wrap`、`ace_buffer_wrap_caps`（含 §1.6 的检查顺序） | +90 |
| 6 | `src/core/engine_memory.c` | L35-60（`ace_buffer_slice`） | 传播 `READONLY`；wrap 出来的根仍可切片 | +3 |
| 7 | `src/core/engine_memory.c` | L63-77（`ace_buffer_free`） | 外部内存分支：`external` 走 `wrap_free`，不碰底层 | +10 |
| 8 | `src/core/engine_memory.c` | L79-93（`write`/`read`） | `READONLY` → `INVALID` | +2 |
| 9 | `src/core/engine_memory.c` | L95-122（`ace_buffer_copy`） | `dst` 为 `READONLY` → `INVALID` | +2 |
| 10 | `src/core/engine_runtime.c` | L303-313、L329-345 | `write_async`、`copy_async(dst)` 同第 8/9 条 | +2 |
| 11 | `src/cpu/cpu_backend.c` | L170-172 之后；L245-262（`cpu_ops`，现在没有 `.mem_ext`） | `cpu_mem_wrap`/`cpu_mem_wrap_free` + 一张 `g_cpu_mem_ext_ops` 挂到 `cpu_ops.mem_ext` | +25 |
| 12 | `src/hip/hip_memory.c` | L88-91 之后；`src/hip/hip_backend.h` L46-49 附近 | `hip_mem_wrap`/`hip_mem_wrap_free` + 声明 | +28 |
| 13 | `src/hip/hip_runtime_ext.c` | L300-310（`g_hip_mem_ext_ops`） | `.wrap_caps = ACE_CAPF_WRAP_DEVICE`、`.wrap`、`.wrap_free` | +3 |
| 14 | `src/cuda/cuda_memory.c` | L82-85 之后；`src/cuda/cuda_backend.h` L47-50 附近 | 同 HIP | +28 |
| 15 | `src/cuda/cuda_runtime_ext.c` | L346-356（`g_cuda_mem_ext_ops`） | 同第 13 条 | +3 |
| 16 | `src/opencl/opencl_runtime_ext.c` | L369-390（`g_ocl_mem_ext_ops`） | **不改代码**；`wrap`/`wrap_caps` 为 NULL/0，注释写一句原因 | +1（注释） |
| 17 | `src/vulkan/vulkan_runtime_ext.c` | L559-580（`g_vk_mem_ext_ops`） | 同第 16 条 | +1（注释） |
| 18 | `tests/test_memory.c` | 文件末尾追加用例 | 6 个用例，见 §8 第 11 步 | +180 |
| 19 | `tests/test_api.c` | L99-170（`dtype_metadata`） | `ace_dtype_is_valid` 断言（含未知值返回 0） | +4 |
| 20 | `tests/api_snapshot.txt` | L1 | `header ace.h` 的 SHA | 1 行改 |
| 21 | `docs/API.md` | 内存管理小节 | `ace_buffer_wrap` 的用法与生命期顺序、错误码表 | +45 |
| 22 | 本文 | §1、§4~§8 | 定稿状态改为"已实现"并补验证记录 | 状态行 |
| 23 | `docs/BACKEND_CONTRACT.md` | §2.1 的表（"零拷贝"一行）、§2.2 第 1 条 | 实现后把"缺"改成"已提供"，避免两份文档各说一套 | 2 行 |

不进快照、但必须同批改的：`src/ace_backend_api.h`、`src/core/*`、各后端
`*_memory.c` 都在 `src/` 下，`check_api_snapshot.py` 只扫注册名，所以这些改动不会
引起快照差异——**这正是要在提交说明里写清单的原因**。

## 8. 最小改动清单（如果现在就要实现）

目标是"能零拷贝导入、能事先问、错得清楚"，不做算子能力表、不做 refcount、不做
页锁定。按顺序：

| 步 | 改哪里 | 内容 |
|---|---|---|
| 1 | `include/ace.h` | 加 `ace_dtype_is_valid` 内联、`ace_buffer_own_t`、`ACE_BUF_F_*`、`ACE_CAPF_WRAP_*`、两个函数声明（§6.1） |
| 2 | `src/ace_backend_api.h` | `ace_mem_ext_ops_t` 加 `unsigned int wrap_caps; ace_error_t (*wrap)(void* dev, void* external_ptr, size_t size, void** out_ptr); void (*wrap_free)(void* dev, void* view_ptr, int free_external);` |
| 3 | `src/core/engine_internal.h` | `struct ace_buffer_` 加 `external`、`free_external`、`flags` |
| 4 | `src/core/engine_memory.c` | `ace_buffer_wrap`：按 §1.6 顺序检查，调 `mem_ext->wrap` 拿后端视图，填句柄；`ace_buffer_wrap_caps`：`mem_ext ? mem_ext->wrap_caps : 0` |
| 5 | 同上 | `ace_buffer_free` 加 `external` 分支；`write`/`copy` 加 `READONLY` 判定；`slice` 传播 `READONLY` |
| 6 | `src/core/engine_runtime.c` | `write_async`、`copy_async` 的 `dst` 加 `READONLY` 判定 |
| 7 | CPU：`src/cpu/cpu_backend.c` | `cpu_mem_wrap`：`*out_ptr = external_ptr`（不分配，CPU 的 `buf->ptr` 就是裸地址）；`cpu_mem_wrap_free`：`if (free_external) free(view_ptr);`。`wrap_caps = ACE_CAPF_WRAP_HOST｜ACE_CAPF_WRAP_FREE`。挂接方式二选一：`cpu_ops` 没有 `mem_ext` 指针（`src/cpu/cpu_backend.c:245-262` 里没有 `.mem_ext`），所以要新增一个小静态表 `g_cpu_mem_ext_ops`，或在 `ace_backend_ops_t` 里直接加两项——**推荐前者**，与另外四端同构 |
| 8 | HIP：`src/hip/hip_memory.c` + `hip_backend.h` + `hip_runtime_ext.c` | `hip_mem_wrap`：`calloc` 一个 `hip_buffer_t`，`ptr = external_ptr`、`size = size`；`hip_mem_wrap_free`：只 `free` 视图（`OWN_FREE` 不会进来）。`wrap_caps = ACE_CAPF_WRAP_DEVICE` |
| 9 | CUDA：`src/cuda/cuda_memory.c` + `cuda_backend.h` + `cuda_runtime_ext.c` | 同 HIP，`cuda_buffer_t{CUdeviceptr,size}`，wrap 时 `cuCtxSetCurrent(d->context)` |
| 10 | OpenCL、Vulkan | **0 行代码**：`mem_ext->wrap = NULL`、`wrap_caps = 0`，于是 `ace_buffer_wrap` 走 §1.6 第 2 行返回 `NOT_SUPPORTED`，`ace_buffer_wrap_caps` 返回 `ACE_OK` + `caps = 0`。只补一句注释说明原因（SVM 只在 `alloc_managed` 路径；Vulkan 的 host 外部内存扩展未启用） |
| 11 | `tests/test_memory.c` | 6 个用例：① CPU host wrap 读写回环；② `READONLY` 下 `write`/`copy` 返回 `INVALID`；③ 故意错位指针 → `INVALID`（Q6_K 用 `ptr+1`，Q4_K 用 `ptr+8`）；④ wrap → slice → free 的顺序；⑤ `OWN_FREE` 只在 CPU 为 `OK`，其余后端 `NOT_SUPPORTED`；⑥ caps 对拍：`caps & X` ⇒ 调用不返回 `NOT_SUPPORTED`、`!(caps & X)` ⇒ 返回 `NOT_SUPPORTED`，且 17 个 dtype 的 caps 完全相同 |
| 12 | `tests/test_api.c` | `ace_dtype_is_valid` 对 0..16 全真、对 17 与 -1 全假 |
| 13 | `tests/api_snapshot.txt` | `python3 tests/check_api_snapshot.py --update`，确认只有 1 行变化 |

五个后端各自的结果，一句话：

| 后端 | 要动的地方 | 结果 |
|---|---|---|
| CPU | `cpu_mem_wrap`/`cpu_mem_wrap_free` + 一张 3 行 `mem_ext` 表 | host 指针零拷贝 + `OWN_FREE`；设备地址 `NOT_SUPPORTED` |
| HIP | `hip_memory.c` 两个函数 + 声明 + ops 表 3 行 | 设备地址零拷贝（含 `hipHostMalloc` 的映射地址，按 `F_DEVICE` 传）；host-only 与 `OWN_FREE` 为 `NOT_SUPPORTED` |
| CUDA | 同 HIP，`cuda_buffer_t` | 同上（须同一 context） |
| OpenCL | 无 | 全部 `NOT_SUPPORTED`，caps = 0 |
| Vulkan | 无 | 全部 `NOT_SUPPORTED`，caps = 0 |

验证命令（改完就跑，失败项写进提交说明）：

```sh
cmake --build build -j
ctest --test-dir build -R "Memory_Test|API_Test|API_Snapshot_Check" --output-on-failure
python3 tests/check_api_snapshot.py     # 期望：只报 1 组 -/+（header ace.h）
```

没有硬件的后端（OpenCL/Vulkan，以及没有 CUDA 卡的机器）只能验证"返回
`NOT_SUPPORTED`、caps = 0"，这一点要在提交说明里写明"未在硬件上验证"，不许
写成"已验证"。

## 9. 实现记录（2026-12-24）

本节只记实际做出来的东西：落地到哪些文件、与设计的偏差、跑了什么没跑什么。

### 9.1 落地范围（三个提交，每个都能单独编译）

| 提交 | 内容 | 文件 |
|---|---|---|
| 1/3 接口与内存层 | `ace_dtype_is_valid`、`ace_buffer_own_t`、`ACE_BUF_F_*`、`ACE_CAPF_WRAP_*`、`ace_buffer_wrap`/`_caps`、句柄三个字段、四个写入口的只读判定、切片传播 `READONLY`、后端表三个成员 | `include/ace.h`、`src/ace_backend_api.h`、`src/core/engine_internal.h`、`src/core/engine_memory.c`、`src/core/engine_runtime.c` |
| 2/3 各后端 | CPU/HIP/CUDA 的 wrap + wrap_free + `wrap_caps`；OpenCL/Vulkan 只加注释 | `src/cpu/cpu_backend.c`、`src/hip/{hip_memory.c,hip_backend.h,hip_runtime_ext.c}`、`src/cuda/{cuda_memory.c,cuda_backend.h,cuda_runtime_ext.c}`、`src/opencl/opencl_runtime_ext.c`、`src/vulkan/vulkan_runtime_ext.c` |
| 3/3 测试与文档 | `test_memory` 6 个用例、`test_api` 的 `ace_dtype_is_valid` 断言、快照 1 行、文档 | `tests/test_memory.c`、`tests/test_api.c`、`tests/api_snapshot.txt`、`docs/API.md`、`docs/BACKEND_CONTRACT.md`、本文 |

### 9.2 与设计稿的偏差

| # | 设计稿写法 | 实际做法 | 为什么 |
|---|---|---|---|
| 1 | §1.7 的 caps 数据源写作 `mem_ext ? mem_ext->wrap_caps : 0` | 同 | 无偏差；OpenCL/Vulkan 的 `mem_ext` 表存在但 `wrap_caps` 为 0，结果一致 |
| 2 | §1.6 第 7 行只说视图对象分配失败返回 `MEM` | 核心层句柄 `calloc` 失败时先调 `wrap_free(dev, view, 0)` 回收刚建好的后端视图，且明确 `free_external = 0` | 失败不变式要求"不改变所有权"：`OWN_FREE` 在 `MEM` 时底层内存仍归调用方 |
| 3 | §8 第 6 步只说切片传播 `READONLY` | 切片只传播 `ACE_BUF_F_READONLY`，不传播 `ACE_BUF_F_DEVICE` | 句柄上的 flags 只用于核心层的写入口判定与后端路径选择；`F_DEVICE` 描述的是根地址的来源，切片再传播没有判定用途，留着反而多一条需要同步的语义 |
| 4 | §8 第 11 步"6 个用例" | `test_memory.c` 6 个用例，一条对应用例（①读回环 ②GEMV 对拍 ③只读拒绝写 ④对齐拒绝 ⑤caps 承诺 ⑥切片与释放顺序） | 无偏差；②的对拍用 `ace_builtin_gemv`（FLOAT32 激活、Q8_PACKED 权重），按**逐字节**比较——同一算子、同一份权重字节，逐字节相同即逐位相同 |
| 5 | §1.10 "`hipHostMalloc` 按 `F_DEVICE` 传" | 测试里的设备地址取自 ace 自己的分配（`ace_buffer_native_ptr` 的裸地址）再包成 `F_DEVICE` 视图 | 测试进程里没有第二个显存分配器；wrap 不复制、地址来源对语义没有影响。`hipHostMalloc` 的真实路径按 §1.10 属于调用方，未在测试里造（见 9.3） |

### 9.3 验证记录

跑了什么（本机：CPU、CUDA 13.1 @ NVIDIA RTX A3000 Laptop、HIP 9.0 @ gfx906、
Vulkan 3 个设备；本机没有 OpenCL 插件，OpenCL 后端未编译）：

```sh
cmake --build build -j                       # 通过
ctest --test-dir build -R "Memory_Test|API_Test|API_Snapshot_Check" --output-on-failure
#   API_Test / Memory_Test / API_Snapshot_Check 全过
#   Memory_Test：72 passed（6 条既有 + 6 条 wrap，每条在 CPU/CUDA/HIP/Vulkan 各跑一遍）
python3 tests/check_api_snapshot.py          # 快照一致（150 行）
```

- 零拷贝导入的每条用例在 CPU（主机地址）、CUDA/HIP（设备地址）上真跑过；Vulkan
  的 caps = 0，用例只验证"提前返回、返回 `NOT_SUPPORTED`"。
- GEMV 对拍：CPU/CUDA/HIP 三端的输出与复制路径**逐字节**相同。
- 失败路径：`Q6_K` 用 `ptr+1`、`Q4_K` 用 `ptr+8` 得 `INVALID` 且不写 `*out`；
  设备地址交给 CPU 得 `NOT_SUPPORTED`；`OWN_FREE` 只在 CPU 为 `OK`；只读视图下
  `write`/`write_async`/`copy(dst)`/`copy_async(dst)` 全 `INVALID`，读不受限。
- 快照差异：`header ace.h 7754c106…d65190` → `header ace.h aaa5f2f7…a919428f`，
  其余三段（`enum`/`pack`/`registry`）零变化，总行数 150 不变，与 §6.2 的预测一致。
- `python tools/check`（Strata 仓库）里没有读本仓库源码的步骤：它构建的是 Strata
  engine，与本仓库只通过 `STRATA_ACE_ROOT` 链接 ABI（opt-in 的 `ace_gdn_ab`，默认
  关），所以这一步与本变更无关；本仓库对应的检查就是上面的 build + ctest + 快照。

没跑什么、不许写成的结论：

- **OpenCL 后端没有编译、也没有设备**：只能从代码上确认 `wrap = NULL`、
  `wrap_caps = 0`，没有在硬件上跑过。
- **PLE 那条路径的吞吐**：微基准已测（§9.5，1 GiB/4 GiB 表、按行随机取，
  锁页主机 21.0 GB/s 对显存 75.8 GB/s）；**端到端仍未测**——真实 PLE 的取数与
  后续乘加、层间流水都没在里面。所以"够用"这个结论仍然不成立，按
  `KERNEL_BENCH.md` 的口径在 Strata 里跑过之后才能写；10.7 GiB 的真实表大小
  也没跑（§9.5 写了原因）。
- Vulkan 的 3 个设备只验证了"caps = 0、`NOT_SUPPORTED`"；`VK_EXT_external_memory_host`
  仍是未启用的（本设计不碰它）。

### 9.4 后续（本设计不覆盖）

- §2 的算子能力表（`ace_capability_query`）仍是设计稿；将来 `op = "buffer_wrap"`
  落地时，`ace_buffer_wrap_caps` 变成它的薄封装，读同一个 `mem_ext->wrap_caps`。
- 跨进程 IPC 的 `release_mapped_ptr` 缺口（§1.9）照旧。
- 隐式页锁定（`hipHostRegister`）不在本设计内。

### 9.5 PLE 路径微基准（2026-12-24，MI50）

补的正是 §1.10 里"未测吞吐"那一条。被测的是真实用法形态：调用方
`hipHostMalloc` 锁页分配的表，按 `ACE_BUF_F_DEVICE | ACE_BUF_F_READONLY` 交给
`ace_buffer_wrap`，内核**按行随机取**（不是顺序扫全表），对照组是同一份数据放
设备显存、同一个内核同一批行号。

工具：`tests/bench_ple_wrap.c`，原始输出与读数在
`bench/results/2026-12-24-mi50-ple-wrap/`（README 里有完整口径）。

```sh
cmake --build build -j --target bench_ple_wrap
./build/bin/bench_ple_wrap                              # 1 GiB 表
./build/bin/bench_ple_wrap --rows 1048576 --iters 30    # 4 GiB 表
```

环境：MI50 32GB（gfx906）、HIP 9.0、PCIe 4.0 x16（空闲降到 2.5 GT/s x4）、
45 GiB 主机内存；表 262144 行 × 4096 B（另测 1048576 行），每次发射 1024 个
token、行号在整表上均匀随机、20~30 次发射取中位数；运行时 GPU 使用率 0%。

| 用例 | 每次发射（1/4 GiB 表） | 有效带宽（1/4 GiB 表） |
|---|---|---|
| 设备显存，随机行号 | 0.055 / 0.056 ms | **75.8 / 75.3 GB/s** |
| 设备显存，顺序行号 | 0.032 / 0.032 ms | 130.4 / 130.5 GB/s |
| 锁页主机（`F_DEVICE`），随机行号 | 0.199 / 0.198 ms | **21.0 / 21.2 GB/s** |
| 锁页主机（`F_DEVICE`），顺序行号 | 0.202 / 0.201 ms | 20.8 / 20.8 GB/s |

单 token（一次发射只取一行，墙钟含一次发射 0.0091 ms）：设备显存 0.0164 ms、
锁页主机 0.0263 ms；扣掉发射后一行 7.26 µs 对 17.16 µs。一行 4 KiB 由 64 线程
各取 16 次、累加是依赖链，所以这两个数是 16 次依赖加载的和，折算单次依赖加载
454 ns 对 1073 ns——**不是一次访存的延迟**。

读数（只写这两次测量支持的）：

- 随机行号与顺序行号在锁页主机上没有差别（21.0 对 20.8 GB/s，差 1%）：这个形态
  下瓶颈是主机↔设备这条路，行号离散度不是变量。设备显存上两者差 1.7 倍，那是
  显存局部性。
- 随机行号：锁页主机 21.0 GB/s 对设备显存 75.8 GB/s（3.6 倍）；单 token 的行读
  墙钟 17.16 µs 对 7.26 µs（2.4 倍）。
- 表从 1 GiB 加到 4 GiB，四个数字都在噪声内（21.0 → 21.2 GB/s）：这区间里表多大
  不是变量。

限制（不许省略）：

- **微基准，不是端到端**；表内容是合成的按行求和，不是真实 PLE 的取数形态。
  不换算 tok/s，不和任何模型的实测比。要写"够用"，得在 Strata 里按
  `KERNEL_BENCH.md` 的口径跑端到端——**那一步没做**。
- **10.7 GiB 的真实表大小没跑**：跑它要同时占 10.7 GiB 锁页内存 + 10.7 GiB 显存
  做对照，会挤掉同机另一条会话的测量；1 GiB/4 GiB 一致只说明这区间不是变量，
  10.7 GiB 严格来说未验证。
- 只有这一张卡、这一条 PCIe 链路；其他硬件上没测。
- 每次运行都核对 8 个随机行的行和（主机算的值对设备返回的部分和），两路都 OK。

