#!/usr/bin/env python3
# Copyright 2025-2026 Lablup Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reduce `nsys_kernel_table.py` kernel CSVs of the #2834 M4 stage to one row
per shape and arm, and check the fused kernel against the #3518 bars.

Usage:
  fused_norm_m4_summarize.py --before BEFORE.csv --out SUMMARY.csv SET.csv [SET.csv ...]

Each SET.csv is one `m4-nsys-kernels*.csv` (three captures standalone, three
through MLX with graphs off). A capture's figure is its median launch duration;
a shape's figure is the median of the captures of every set given, with the
smallest and largest capture beside it. BEFORE.csv is the capture set taken
before #3510 (`cuda-oxide-fused-norm-gb10-2026-11-27/m4-nsys-kernels.csv`),
reduced the same way; its fused kernel time is the first bar.

Arms, at bf16 and width 2048:
  fused        the NVRTC fused kernel through MLX
  oxide        the cuda-oxide entry through MLX
  oxide_alone  the cuda-oxide entry from the standalone driver-API program
  binary_vv    the graph path's `add`
  rms_norm     the graph path's `rms_norm_small`
  graph        binary_vv + rms_norm, the second bar

The fused kernel passes a shape when it is at or below the earlier fused time
or below `graph`. The summary's `bar` rows carry both comparisons, on the
medians. Every arm of a capture runs in one process, so the `paired` row
counts the captures in which the fused kernel was below that capture's own
`binary_vv` + `rms_norm`.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys

ROWS = (1, 4, 128, 512, 2048)

# MLX's elementwise kernel launches over elements, not rows: the (grid, block)
# it picks for `rows * 2048` bf16 elements.
BINARY_VV = {
    1: ("1x1x1", "256x1x1"),
    4: ("1x1x1", "1024x1x1"),
    128: ("32x1x1", "1024x1x1"),
    512: ("128x1x1", "1024x1x1"),
    2048: ("512x1x1", "1024x1x1"),
}


def arm_of(row: dict[str, str]) -> tuple[str, int] | None:
    """The (arm, rows) a kernel row belongs to, or None for any other kernel."""
    kernel, grid, block = row["kernel"], row["grid"], row["block"]
    through_mlx = row["label"].startswith("mlx-")
    extents = [int(v) for v in grid.split("x")]
    if kernel.startswith("custom_kernel_mlxcel_fused_add_rms_norm"):
        # One block per row: on grid z before #3518, on grid x since.
        rows = max(extents)
        return ("fused", rows) if through_mlx and rows in ROWS else None
    if kernel == "fused_add_rms_norm_bf16":
        rows = extents[0]
        if rows not in ROWS:
            return None
        return ("oxide" if through_mlx else "oxide_alone", rows)
    if kernel == "rms_norm_small" and through_mlx and extents[0] in ROWS:
        return ("rms_norm", extents[0])
    if kernel == "binary_vv" and through_mlx:
        for rows, shape in BINARY_VV.items():
            if shape == (grid, block):
                return ("binary_vv", rows)
    return None


def capture_medians(paths: list[str]) -> dict[tuple[str, int], list[float]]:
    """Per (arm, rows): the median of each capture, in file order."""
    medians: dict[tuple[str, int], list[float]] = {}
    for path in paths:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                key = arm_of(row)
                if key is not None:
                    medians.setdefault(key, []).append(float(row["median_us"]))
    return medians


def captures_below_graph(paths: list[str], rows: int) -> tuple[int, int]:
    """(captures with the fused kernel below its own graph pair, captures)."""
    below = total = 0
    for path in paths:
        captures: dict[tuple[str, str], dict[str, float]] = {}
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                key = arm_of(row)
                if key is not None and key[1] == rows:
                    captures.setdefault((row["stage"], row["label"]), {})[key[0]] = float(row["median_us"])
        for arms in captures.values():
            if {"fused", "binary_vv", "rms_norm"} <= arms.keys():
                total += 1
                below += arms["fused"] < arms["binary_vv"] + arms["rms_norm"]
    return below, total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--before", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("sets", nargs="+")
    args = parser.parse_args()

    before = capture_medians([args.before])
    now = capture_medians(args.sets)
    arms = ("fused", "oxide", "oxide_alone", "binary_vv", "rms_norm")
    missing = [f"{arm} rows={rows}" for arm in arms for rows in ROWS if (arm, rows) not in now]
    if missing or any(("fused", rows) not in before for rows in ROWS):
        print(f"fused_norm_m4_summarize: captures lack {missing or 'the earlier fused kernel'}", file=sys.stderr)
        return 1

    failed = 0
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh, lineterminator="\n")
        out.writerow(["record", "rows", "name", "captures", "median_us", "min_us", "max_us", "verdict"])
        for rows in ROWS:
            for arm in arms:
                values = now[(arm, rows)]
                out.writerow(["arm", rows, arm, len(values), f"{statistics.median(values):.3f}",
                              f"{min(values):.3f}", f"{max(values):.3f}", ""])
            fused = statistics.median(now[("fused", rows)])
            graph = statistics.median(now[("binary_vv", rows)]) + statistics.median(now[("rms_norm", rows)])
            earlier = statistics.median(before[("fused", rows)])
            out.writerow(["arm", rows, "graph", "", f"{graph:.3f}", "", "", ""])
            below_earlier, below_graph = fused <= earlier, fused < graph
            out.writerow(["bar", rows, "fused_before_3510", len(before[("fused", rows)]), f"{earlier:.3f}", "", "",
                          "pass" if below_earlier else "miss"])
            out.writerow(["bar", rows, "graph", "", f"{graph:.3f}", "", "", "pass" if below_graph else "miss"])
            verdict = "pass" if below_earlier or below_graph else "miss"
            failed += verdict == "miss"
            out.writerow(["bar", rows, "either", "", f"{fused:.3f}", "", "", verdict])
            below, total = captures_below_graph(args.sets, rows)
            out.writerow(["paired", rows, "fused_below_graph", total, "", "", "", f"{below} of {total}"])
            print(f"rows={rows:5d} fused={fused:8.3f} oxide={statistics.median(now[('oxide', rows)]):8.3f} "
                  f"before_3510={earlier:8.3f} graph={graph:8.3f} {verdict}")
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
