#!/usr/bin/env python3
"""把 rocprofv3 的 kernel-trace CSV 聚合成固定分段的耗时表（Qwen4 口径）。

用法：python3 tests/kernel_table.py <kernel_trace.csv> [标签]

分段与本仓库 Qwen4 的链路一一对应：
  moe_gu   = 专家 gate/up 段（融合内核，或四段链路里的 gate/up 两次 GEMM）
  moe_dn   = 专家 down 段
  moe_aux  = 路由/重排/合并/激活量化/swiglu
  proj     = 投影与稠密 GEMM（含 router/共享专家）
  attn     = 注意力（含 topk/rope/kv 量化）
  gdn      = GDN 扫描
  norm     = 归一化/残差
  other    = 其余（含 memset/copy）

口径：本脚本只做"按内核名分组求和"，不做任何重采样；一次运行里如果 bench
做了 2 次前向（warmup + 计时），请用 --forward-div 2 除。
"""
import collections
import csv
import sys

FUSED_GU = False   # 由 main 按 trace 里是否出现融合内核决定


def seg(name: str) -> str:
    n = name
    if "moe_gu_sw" in n or ("i8b_kernel" in n and ", true" in n) or ("i8_kernel" in n and ", true" in n):
        return "moe_gu"
    if ("i8b_kernel" in n and ", false" in n) or ("i8_kernel" in n and ", false" in n):
        return "moe_dn"
    if "moe_gemm" in n:
        if FUSED_GU:
            return "moe_dn"      # 融合路径下 moe_gemm 只服务 down
        return "moe_gu4"         # 四段路径：gate/up/down 同一符号，无法按名拆
    if any(k in n for k in ("moe_route", "moe_gather", "moe_combine", "moe_tile_alloc",
                            "quantize_q8", "swiglu")):
        return "moe_aux"
    if "gdn" in n:
        return "gdn"
    if "attn" in n or "topk_softmax" in n or "rope" in n or "kv_quantize" in n:
        return "attn"
    if "rmsnorm" in n or "resid" in n:
        return "norm"
    if any(k in n for k in ("gemm_dense", "dense_split", "dense_reduce", "Cijk_", "gemv", "gemm")):
        return "proj"
    if any(k in n for k in ("memset", "copy", "fill")):
        return "other"
    return "other"


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    global FUSED_GU
    path = argv[1]
    label = argv[2] if len(argv) > 2 else path
    div = 1
    if "--forward-div" in argv:
        div = max(1, int(argv[argv.index("--forward-div") + 1]))
    t = collections.Counter()
    c = collections.Counter()
    n = 0
    rows = list(csv.DictReader(open(path, newline="")))
    FUSED_GU = any("moe_gu_sw" in r["Kernel_Name"] for r in rows)
    for r in rows:
        n += 1
        d = (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e6  # ns -> ms
        s = seg(r["Kernel_Name"])
        t[s] += d
        c[s] += 1
    tot = sum(t.values())
    print(f"== {label}: {n} dispatches, 内核总时间 {tot / div:.1f} ms/前向")
    print(f"{'段':10s} {'ms/前向':>10s} {'占比':>7s} {'发射数':>7s}")
    for s in sorted(t, key=lambda k: -t[k]):
        print(f"{s:10s} {t[s] / div:10.2f} {100 * t[s] / tot:6.1f}% {c[s] // div:7d}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
