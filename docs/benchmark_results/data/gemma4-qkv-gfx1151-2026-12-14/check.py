# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check all captured pairs and display medians for the default row boundary."""

import csv
from itertools import product
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
THRESHOLDS = (1, 2, 4, 8, 16, 32, 64)
SHAPES = ([(b, 1, 0) for b in (1, 2, 4, 8, 15, 16, 17, 32, 64)]
          + [(1, length, 0) for length in (16, 32, 64, 128)] + [(4, 4, 8)])


def rows(name):
    with (ROOT / name).open() as source:
        yield from csv.DictReader(source)


def spread(values):
    return f"{median(values):.0f} ({min(values):.0f}–{max(values):.0f})"


def main():
    pairs = range(1, 6)
    arms = (0, 1)
    expected = set(product(pairs, arms, THRESHOLDS))
    for row in rows("load.csv"):
        arm = int(row["enabled"])
        expected.remove((int(row["pair"]), arm, int(row["min_rows"])))
        assert int(row["active_delta_bytes"]) == arm * 16384 * 5376 * 2, row
    assert not expected, expected

    timings = {}
    for row in rows("projections.csv"):
        keys = ("pair", "enabled", "min_rows", "b", "l", "pad", "q_stride", "mismatch_mask")
        pair, arm, limit, batch, length, pad, stride, mask = (int(row[k]) for k in keys)
        fused = arm and batch * length >= limit
        assert stride == (16384 if fused else 8192), row
        # This dataset records the observed K and V drift at 128 tokens.
        assert mask == (6 if fused and length == 128 else 0), row
        key = (pair, arm, limit, (batch, length, pad))
        assert key not in timings, row
        timings[key] = median(int(row[f"us{i}"]) for i in range(1, 6))
    assert timings.keys() == set(product(pairs, arms, THRESHOLDS, SHAPES))
    for shape in SHAPES:
        off, on = ([timings[i, arm, 16, shape] for i in pairs] for arm in arms)
        delta = median(100 * (y / x - 1) for x, y in zip(off, on))
        print(shape, spread(off), spread(on), f"{delta:+.1f}%")

    hashes = {}
    for row in rows("server.csv"):
        key = tuple(int(row[k]) for k in ("pair", "enabled", "clients"))
        assert key not in hashes, row
        hashes[key] = row["token_sha256"]
    assert hashes.keys() == set(product(pairs, arms, (1, 4)))
    for clients in (1, 4):
        matches = sum(hashes[i, 0, clients] == hashes[i, 1, clients] for i in pairs)
        print(f"c={clients} matching token digests in {matches}/5 pairs")


if __name__ == "__main__":
    main()
