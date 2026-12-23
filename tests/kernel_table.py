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

口径：按内核名分组求和，不做重采样；一次运行里如果 bench 做了 N 次前向
（warmup + 计时），请用 --forward-div N 除。

外部停顿的剔除规则（唯一允许的剔除，必须一起报出来）：同一内核名在本次 trace
里出现 ≥5 次、且某一次派发的耗时超过该内核名派发中位数的 10 倍，则该次派发视为
外部停顿（别的进程抢 GPU、页错误、profiler 缓冲刷新等），从求和里剔除并单独
打印一行被剔除的毫秒数。实测例：Strata 1K 的一次 `i8_kernel<14,false,3>` 派发
3295.6 ms，而同一内核其它 8 次都是 0.24~0.34 ms。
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
        r["_ms"] = (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e6

    # 外部停顿的剔除（规则见文件头）：先按内核名求派发中位数，再标记离群派发
    per = collections.defaultdict(list)
    for r in rows:
        per[r["Kernel_Name"]].append(r["_ms"])
    med = {k: sorted(v)[len(v) // 2] for k, v in per.items()
           if len(v) >= 5 and sorted(v)[len(v) // 2] > 0}
    stall = 0.0
    stalls = collections.Counter()
    stalls_ms = collections.Counter()
    for r in rows:
        m = med.get(r["Kernel_Name"])
        r["_stall"] = bool(m and r["_ms"] > 10.0 * m)
        if r["_stall"]:
            stall += r["_ms"]
            stalls[r["Kernel_Name"]] += 1
            stalls_ms[r["Kernel_Name"]] += r["_ms"]
    for name, k in stalls.items():
        print(f"  [剔除外部停顿] {k} 次 / {stalls_ms[name]:.1f} ms  {name[:60]}", file=sys.stderr)

    for r in rows:
        if r["_stall"]:
            continue
        d = r["_ms"]
        s = seg(r["Kernel_Name"])
        t[s] += d
        c[s] += 1
    tot = sum(t.values())
    if "--per-kernel" in argv:
        # 逐内核行：名字、次数、耗时，以及 trace 里能读到的运行条件
        top = 40
        if argv.index("--per-kernel") + 1 < len(argv):
            try:
                top = int(argv[argv.index("--per-kernel") + 1])
            except ValueError:
                pass
        print(f"== {label}: {n} dispatches, 内核总时间 {tot / div:.1f} ms/前向")
        print(f"{'ms/前向':>10s} {'次数':>6s} {'wg':>4s} {'LDS':>7s} {'VGPR':>5s} {'scr':>4s}  {'grid':>16s}  内核")
        rows2 = collections.defaultdict(lambda: [0.0, 0, set(), set(), set(), set(), set()])
        for r in rows:
            if r["_stall"]:
                continue
            d = r["_ms"]
            e = rows2[r["Kernel_Name"]]
            e[0] += d
            e[1] += 1
            e[2].add(r.get("Workgroup_Size_X", ""))
            e[3].add(r.get("LDS_Block_Size", ""))
            e[4].add(r.get("VGPR_Count", ""))
            e[5].add(r.get("Scratch_Size", ""))
            e[6].add((r.get("Grid_Size_X", ""), r.get("Grid_Size_Y", "")))
        for name, e in sorted(rows2.items(), key=lambda x: -x[1][0])[:top]:
            wg = "/".join(sorted(e[2]))
            lds = "/".join(sorted(e[3]))
            vg = "/".join(sorted(e[4]))
            sc = "/".join(sorted(e[5]))
            gx = sorted(e[6])
            g = f"({gx[0][0]},{gx[0][1]})" if len(gx) == 1 else f"({len(gx)} 种)"
            short = name if len(name) <= 70 else name[:67] + "..."
            print(f"{e[0] / div:10.2f} {e[1] // div:6d} {wg:>4s} {lds:>7s} {vg:>5s} {sc:>4s}  {g:>16s}  {short}")
        return 0
    print(f"== {label}: {n} dispatches, 内核总时间 {tot / div:.1f} ms/前向")
    print(f"{'段':10s} {'ms/前向':>10s} {'占比':>7s} {'发射数':>7s}")
    for s in sorted(t, key=lambda k: -t[k]):
        print(f"{s:10s} {t[s] / div:10.2f} {100 * t[s] / tot:6.1f}% {c[s] // div:7d}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
