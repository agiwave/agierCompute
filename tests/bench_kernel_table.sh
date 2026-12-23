#!/usr/bin/env bash
# kernel 级基准表：固定 shape 集合 + 固定口径，一条命令可重跑。
#
# 用法：
#   tests/bench_kernel_table.sh [后端=HIP] [重复次数=3] [输出 TSV 路径]
#
# 固定口径（改这里等于改基准的口径，必须同时在 docs/KERNEL_BENCH.md 说明）：
#   1) shape 集合固定为 M = 1 / 128 / 1024 / 4096 / 16384。M=1 走 decode 基准，
#      其余走 prefill 基准（一次前向 M 行）。
#   2) 每个 shape 先跑一次丢弃（预热），再连跑 REP 次，取 tok/s 的中位数。
#   3) 端到端 tok/s 与 kernel 级分段各取一次：kernel 级用 rocprofv3 抓
#      kernel-trace，再由 tests/kernel_table.py 聚合。抓取有 profiler 开销，
#      所以 profiler 下的 tok/s 只作参考，不与第 2 步的中位数混用。
#   4) 环境：ACE_BACKEND_DIR=build/lib，prefill 走默认路径（QWEN4_PREFILL_GU=1
#      是默认值，写明只为可读性）。
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BE=${1:-HIP}
REP=${2:-3}
OUT=${3:-$ROOT/build/kernel_table_$(date +%Y%m%d-%H%M).tsv}
SHAPES="1 128 1024 4096 16384"

PRE=$ROOT/build/bin/bench_qwen4_prefill
DEC=$ROOT/build/bin/bench_qwen4_decode
for b in "$PRE" "$DEC"; do
    [ -x "$b" ] || { echo "缺少基准程序：$b（先 cmake --build build）" >&2; exit 1; }
done

export ACE_BACKEND_DIR=$ROOT/build/lib
median() { sort -g | awk '{a[NR]=$1} END {print (NR%2) ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}'; }

run_bench() {          # $1 = shape, $2 = 额外环境变量
    local m=$1 extra=${2:-}
    if [ "$m" = 1 ]; then
        env $extra "$DEC" "$BE" 5 2>&1
    else
        env $extra "$PRE" "$BE" "$m" 2 2>&1
    fi
}

fwds() {               # 该 shape 在 trace 里的前向数（预热 + iters）
    [ "$1" = 1 ] && echo 6 || echo 3
}

: > "$OUT"
printf 'shape\ttok_per_s_median\tkernel_ms_per_fwd\ttag\n' >> "$OUT"

echo "# 设备：$(amd-smi static --vram 2>/dev/null | head -1 || echo '未知')" >&2
echo "# 输出：$OUT" >&2

for M in $SHAPES; do
    run_bench "$M" "QWEN4_PREFILL_GU=1" >/dev/null 2>&1 || true   # 预热（丢弃）
    vals=""
    for _ in $(seq 1 "$REP"); do
        v=$(run_bench "$M" "QWEN4_PREFILL_GU=1" | sed -n 's/.*-> *\([0-9.]*\) tok\/s.*/\1/p' | head -1)
        [ -n "$v" ] && vals="$vals$v
"
    done
    med=$(printf '%s' "$vals" | median)
    FWDS=$(fwds "$M")
    if command -v rocprofv3 >/dev/null 2>&1; then
        TR=/tmp/kt_${M}_$$
        run_bench "$M" "QWEN4_PREFILL_GU=1" >/dev/null 2>&1 || true
        if [ "$M" = 1 ]; then
            rocprofv3 --kernel-trace -f csv -o "$TR" -- env ACE_BACKEND_DIR=$ROOT/build/lib "$DEC" "$BE" 5 >/dev/null 2>&1 || true
        else
            rocprofv3 --kernel-trace -f csv -o "$TR" -- env ACE_BACKEND_DIR=$ROOT/build/lib QWEN4_PREFILL_GU=1 "$PRE" "$BE" "$M" 2 >/dev/null 2>&1 || true
        fi
        kms=""
        if [ -f "${TR}_kernel_trace.csv" ]; then
            # bench 的口径是"预热 1 次 + iters 次计时"，所以 trace 里的前向数 =
            # iters + 1（prefill 用 iters=2 → 3；decode 用 iters=5 → 6）。
            kms=$(python3 "$ROOT/tests/kernel_table.py" "${TR}_kernel_trace.csv" "M=$M" --forward-div "$FWDS" \
                  | sed -n 's/.*内核总时间 \([0-9.]*\) ms.*/\1/p' | head -1)
            python3 "$ROOT/tests/kernel_table.py" "${TR}_kernel_trace.csv" "M=$M" --forward-div "$FWDS" >&2
            rm -f "${TR}"_*.csv
        fi
    else
        kms="n/a(rocprofv3 缺失)"
    fi
    printf '%s\t%s\t%s\t%s\n' "$M" "${med:-n/a}" "${kms:-n/a}" "$(date +%Y-%m-%dT%H:%M)" | tee -a "$OUT"
done

echo "# 结果已写入 $OUT" >&2
