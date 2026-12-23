#!/usr/bin/env python3
"""Parse a Strata `--dump-routing` trace into per-position, per-layer top-k expert lists.

The trace is what `engine/src/program/generate.cpp` writes (see `drive_pool` and
`drive_pool_multi_impl` there): one record per layer per position,

    int32 layer, int32 k, k x int32 ids, k x float32 weights

written in layer order inside each verify window, so a window is 40 consecutive layer
GROUPS of n_tok records each.  The pool dispatch fuses the router weights into its
kernel, so decode records carry zero weights: zero means "unit weight", not "no
expert".

Usage:
    python3 parse_routing.py routing.bin            # writes routing_positions.txt + routing_summary.json
    python3 parse_routing.py routing.bin --check    # only print what it found
"""

import argparse
import json
import struct
import sys


def read_records(path):
    blob = open(path, 'rb').read()
    off = 0
    out = []
    while off < len(blob):
        if off + 8 > len(blob):
            raise SystemExit('truncated record header at byte %d' % off)
        layer, k = struct.unpack_from('<ii', blob, off)
        off += 8
        if k <= 0 or k > 128:
            raise SystemExit('record at byte %d has k=%d' % (off - 8, k))
        need = off + 8 * k
        if need > len(blob):
            raise SystemExit('truncated record payload at byte %d' % off)
        ids = struct.unpack_from('<%di' % k, blob, off)
        off += 4 * k
        w = struct.unpack_from('<%df' % k, blob, off)
        off += 4 * k
        out.append((layer, k, ids, w))
    return out, len(blob)


def to_windows(records, n_layers):
    """Group records into verify windows: 40 layer groups of n_tok records each.

    Returns [(n_tok, [[ids per layer] for each position])].
    """
    windows = []
    pos = 0
    while pos < len(records):
        groups = []
        # 40 groups in layer order 0..39, all the same length
        for expect in range(n_layers):
            n = 0
            while pos + n < len(records) and records[pos + n][0] == expect:
                n += 1
            groups.append(records[pos:pos + n])
            pos += n
            if n == 0:
                raise SystemExit('window at record %d is missing layer %d' % (pos, expect))
            if n != len(groups[0]):
                raise SystemExit('window at record %d has %d positions on layer %d but %d on layer 0'
                                 % (pos, n, expect, len(groups[0])))
        n_tok = len(groups[0])
        ks = {r[1] for g in groups for r in g}
        if len(ks) != 1:
            raise SystemExit('a window has more than one k: %s' % sorted(ks))
        windows.append((n_tok, [[g[p][2] for g in groups] for p in range(n_tok)]))
    return windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--layers', type=int, default=40)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--positions', default='routing_positions.txt')
    ap.add_argument('--summary', default='routing_summary.json')
    args = ap.parse_args()

    records, nbytes = read_records(args.trace)
    windows = to_windows(records, args.layers)
    positions = [p for _, pots in windows for p in pots]
    k = records[0][1] if records else 0
    nz = sum(1 for r in records for x in r[3] if x != 0.0)

    print('records %d (%d bytes), windows %d, positions %d, layers %d, k %d, nonzero weights %d'
          % (len(records), nbytes, len(windows), len(positions), args.layers, k, nz))
    for i, (n_tok, _) in enumerate(windows):
        print('  window %2d: %d positions' % (i, n_tok))
    distinct = len({e for p in positions for layer in p for e in layer})
    print('distinct experts routed: %d of %d' % (distinct, 256))
    if args.check:
        return

    with open(args.positions, 'w') as f:
        for pi, pot in enumerate(positions):
            for li, ids in enumerate(pot):
                f.write('%d %d %s\n' % (pi, li, ' '.join(str(e) for e in ids)))
    with open(args.summary, 'w') as f:
        json.dump({
            'source': args.trace,
            'trace_bytes': nbytes,
            'record': 'int32 layer, int32 k, k int32 ids, k float32 weights (0.0 = unit weight)',
            'records': len(records),
            'layers': args.layers,
            'k': k,
            'windows': [n for n, _ in windows],
            'positions': len(positions),
            'positions_per_window': [n for n, _ in windows],
            'distinct_experts': distinct,
        }, f, indent=2)
        f.write('\n')
    print('wrote %s and %s' % (args.positions, args.summary))


if __name__ == '__main__':
    sys.exit(main())
