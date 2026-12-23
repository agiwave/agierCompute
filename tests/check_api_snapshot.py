#!/usr/bin/env python3
"""公开头文件与格式表的快照检查。

目的：让"公开接口被顺手扩了一笔"和"量化格式被顺手改了"变成一次**有意的、
留痕的**动作，而不是靠人在 review 里发现（本仓库已经因为外溢返工过两次，
见 docs/PROCESS_REVIEW_2026-12.md）。

快照包含两部分：
  1. include/ 下每个头文件的内容摘要（SHA-256，CRLF 归一化后）；
  2. 格式表摘要：include/ace.h 里 ace_dtype_t 的枚举名与值，以及
     ace_dtype_pack_t 的 {块字节, 块值数} —— 这两者决定磁盘与显存里的权重布局，
     属于对外契约；
  3. 内置内核的注册名集合：每个后端的 ace_builtin_register 注册名，以及
     src/core/engine_builtin.c 的白名单 —— 名字只能表达形状或策略，不得表达
     数据格式（docs/BACKEND_CONTRACT.md §4）。补一个格式必须让这一段零变化；
     收敛/改名允许变小，且必须在提交说明里写清。

用法：
    python3 tests/check_api_snapshot.py            # 检查（不一致则退出码 1）
    python3 tests/check_api_snapshot.py --update    # 显式更新快照（必须写进提交说明）

快照文件：tests/api_snapshot.txt（文本、可 diff）。
"""
import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INC = os.path.join(ROOT, "include")
SRC = os.path.join(ROOT, "src")
SNAP = os.path.join(ROOT, "tests", "api_snapshot.txt")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_norm(path: str) -> str:
    with open(path, "rb") as f:
        return f.read().decode("utf-8", "replace").replace("\r\n", "\n")


def header_lines() -> list:
    out = []
    for name in sorted(os.listdir(INC)):
        if not name.endswith((".h", ".hpp")):
            continue
        out.append(f"header {name} {sha(read_norm(os.path.join(INC, name)))}")
    return out


def format_lines() -> list:
    """格式表：枚举值与 pack_t 的 {块字节, 块值数}。"""
    ace = read_norm(os.path.join(INC, "ace.h"))
    out = []
    for m in re.finditer(r"(ACE_DTYPE_[A-Z0-9_]+)\s*=\s*(\d+)", ace):
        out.append(f"enum {m.group(1)} = {m.group(2)}")
    for m in re.finditer(r"case\s+(ACE_DTYPE_[A-Z0-9_]+):\s*return\s+\(ace_dtype_pack_t\)\s*\{\s*(\d+)\s*,\s*(\d+)\s*\}", ace):
        out.append(f"pack {m.group(1)} = {{{m.group(2)}, {m.group(3)}}}")
    return out


def registry_lines() -> list:
    """内置内核注册名集合：后端注册表 + 核心白名单。

    名字的评审标准见 docs/BACKEND_CONTRACT.md §4（形状或策略可以用，数据格式
    不可以用）。这段快照让"新增一个注册名"变成一次有意的、留痕的动作。
    """
    out = []
    for root, dirs, files in os.walk(SRC):
        dirs.sort()
        for name in sorted(files):
            if not name.endswith((".c", ".cpp", ".cu", ".h")):
                continue
            path = os.path.join(root, name)
            for m in re.finditer(r'ace_builtin_register\s*\(\s*"([^"]+)"\s*,\s*"([^"]+)"',
                                 read_norm(path)):
                out.append(f"registry {m.group(1)} {m.group(2)}")
    core = read_norm(os.path.join(SRC, "core", "engine_builtin.c"))
    m = re.search(r"g_builtin_kernel_names\[\]\s*=\s*\{(.*?)\};", core, re.S)
    if m:
        for name in re.findall(r'"([^"]+)"', m.group(1)):
            out.append(f"registry core {name}")
    return sorted(out)


def snapshot() -> list:
    return header_lines() + format_lines() + registry_lines()


def main(argv) -> int:
    update = "--update" in argv
    cur = snapshot()
    if update:
        with open(SNAP, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(cur) + "\n")
        print(f"快照已更新：{os.path.relpath(SNAP, ROOT)}（{len(cur)} 行）")
        return 0
    if not os.path.exists(SNAP):
        print(f"缺少快照文件 {os.path.relpath(SNAP, ROOT)}；用 --update 生成")
        return 1
    old = [l for l in read_norm(SNAP).split("\n") if l.strip()]
    if old == cur:
        print(f"公开头文件与格式表快照一致（{len(cur)} 项）")
        return 0
    olds, curs = set(old), set(cur)
    print("公开接口/格式快照不一致：")
    for l in old:
        if l not in curs:
            print(f"  - {l}")
    for l in cur:
        if l not in olds:
            print(f"  + {l}")
    print("\n如果这是有意的改动：把它写进提交说明，然后运行")
    print("    python3 tests/check_api_snapshot.py --update")
    print("并确认改动符合 docs/WEIGHT_LAYOUT_SPEC.md §6（对外只表达功能与数据，")
    print("不表达路径、tile、stage、LDS 预算、grid、解码器做法或 repack 步骤）。")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
