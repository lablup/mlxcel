# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check gfx1151 view regression traces and summarize the paired runs."""

import csv
import sys
from pathlib import Path
from statistics import median


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(directory):
    traces = [
        [row["Kernel_Name"] for row in read(directory / f"trace{v}_kernel_trace.csv")]
        for v in (0, 1)
    ]
    wide = [sum("qmv_wide_kernel" in name for name in trace) for trace in traces]
    copies = [
        sum("strided_row_copy_kernel" in name for name in trace) for trace in traces
    ]
    # Two calls per eligible view (comparison and timed call), plus an
    # independently packed reference. Packed and rejected cases stay unchanged.
    expected = 2 * (2 * 2 + 3 * 2)
    if not wide[0] or wide[0] != wide[1] or copies[0] - copies[1] != expected:
        raise ValueError(
            f"unexpected launches for gfx1151: wide={wide}, copies={copies}"
        )
    print(f"wide={wide}, copies={copies}")
    for arm in ("0", "1", "wmma", "no-wide"):
        if len(read(directory / f"check-{arm}.csv")) != 26:
            raise ValueError(f"incomplete layout checks for {arm}")


def summarize(directory):
    for arm in ("0", "1", "qmv", "wmma", "gemm"):
        runs = [read(directory / f"bench-{i}-{arm}.csv") for i in range(1, 6)]
        if any(len(rows) != 10 for rows in runs):
            raise ValueError(f"incomplete measurements for {arm}")
        for rows in zip(*runs, strict=True):
            times = [float(row["us"]) for row in rows]
            peaks = [int(row["peak_extra_bytes"]) for row in rows]
            print(
                arm,
                rows[0]["layout"],
                rows[0]["m"],
                median(times),
                min(times),
                max(times),
                max(peaks),
            )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    verify(root)
    summarize(root)
