#!/bin/sh
# L0 基准的唯一入口：强制 ACE_BACKEND_DIR（口径见 docs/KERNEL_BENCH.md §0.4）。
#
# 为什么强制：引擎启动时先扫"ACE_BACKEND_DIR"，再扫可执行文件所在目录，凡匹配
# ace_be_*.so 的都加载。二进制放在 /tmp 之类留着旧插件的地方时，会静默加载旧后端：
# 数字看着正常，其实是另一个构建（实测把 8.9 ms 的融合内核量成了 31.0 ms 的四段
# 链路，融合内核报 -7 后静默回退）。所以这里要求显式给出后端目录，且目录里必须真有
# libace_be_hip.so；不满足就退出，不猜、不回退。
#
# 用法：
#   ACE_BACKEND_DIR=$PWD/build/lib tests/run_l0.sh build/bin/bench_qwen4_prefill HIP 4096

set -eu

if [ -z "${ACE_BACKEND_DIR:-}" ]; then
    echo "run_l0: ACE_BACKEND_DIR 未设置。L0 数字必须在明确的后端目录下取。" >&2
    echo "        例：ACE_BACKEND_DIR=\$PWD/build/lib $0 build/bin/bench_qwen4_prefill HIP 4096" >&2
    exit 2
fi
if [ ! -d "$ACE_BACKEND_DIR" ]; then
    echo "run_l0: ACE_BACKEND_DIR=$ACE_BACKEND_DIR 不是目录。" >&2
    exit 2
fi
if [ ! -f "$ACE_BACKEND_DIR/libace_be_hip.so" ]; then
    echo "run_l0: $ACE_BACKEND_DIR 下没有 libace_be_hip.so，不是后端目录。" >&2
    exit 2
fi

if [ "$#" -lt 1 ]; then
    echo "run_l0: 缺少要跑的程序。" >&2
    exit 2
fi
bench=$1
shift
if [ ! -x "$bench" ]; then
    echo "run_l0: $bench 不存在或不可执行。" >&2
    exit 2
fi

# 可执行文件所在目录也在扫描范围里：放着插件时会被先加载，等于绕开了上面的检查。
bench_dir=$(dirname "$bench")
for pat in "$bench_dir"/ace_be_*.so "$bench_dir"/libace_be_*.so; do
    [ -e "$pat" ] || continue
    echo "run_l0: $bench_dir 里有 $(basename "$pat")：加载器会先扫可执行文件所在目录，" >&2
    echo "        可能加载旧插件。把 bench 放到不含后端插件的目录（如 build/bin）。" >&2
    exit 2
done

echo "run_l0: $bench $*（ACE_BACKEND_DIR=$ACE_BACKEND_DIR）" >&2
exec env ACE_BACKEND_DIR="$ACE_BACKEND_DIR" "$bench" "$@"
