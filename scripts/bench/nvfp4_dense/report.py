#!/usr/bin/env python3
"""Check the sample grid and compare warm median time by shape."""

import csv
import math
import sys
from collections import defaultdict
from statistics import median


def report(rows):
    by_shape = defaultdict(list)
    tiles = {(16, 16, 1, 1), (32, 32, 1, 4), (32, 32, 2, 4), (64, 32, 1, 2)}
    for row in rows:
        m, n, k = map(int, (row["m"], row["n"], row["k"]))
        tile = tuple(int(row[name]) for name in ("tile_m", "tile_n", "stages", "waves"))
        if (n, k) != ((35, 48) if m == 19 else (21504, 5376)) or tile not in tiles:
            raise ValueError("unexpected shape")
        for name in (
            "deq_ms",
            "blas_ms",
            "direct_ms",
            "max_diff",
            "base_fp32",
            "direct_fp32",
        ):
            if not math.isfinite(float(row[name])) or float(row[name]) < 0:
                raise ValueError(name)
        by_shape[m, tile].append(row)
    grid = {16, 19, 32, 64, 128, 512, 2048}
    if set(by_shape) != {(m, t) for m in grid for t in tiles}:
        raise ValueError("incomplete grid")
    for (m, _), group in by_shape.items():
        if sorted(int(r["pair"]) for r in group) != list(range(1 if m == 19 else 5)):
            raise ValueError("incomplete pairs")
    for m in sorted(grid - {19}):

        def times(tile, m=m):
            return [float(r["direct_ms"]) for r in by_shape[m, tile]]

        tile = min(sorted(tiles), key=lambda t: median(times(t)))
        group = by_shape[m, tile]
        deq = [float(r["deq_ms"]) for r in group]
        blas = [float(r["blas_ms"]) for r in group]
        baseline = [a + b for a, b in zip(deq, blas)]
        r = group[0]

        def spread(values):
            return f"{median(values):.3f} [{min(values):.3f}, {max(values):.3f}]"

        print(
            f"| {m} | {'/'.join(map(str, tile))} | {median(deq):.3f} | {median(blas):.3f} | {spread(baseline)} | {spread(times(tile))} | {r['changed']} | {r['max_diff']} | {r['base_fp32']} / {r['direct_fp32']} |"
        )


if __name__ == "__main__":
    report(csv.DictReader(sys.stdin))
