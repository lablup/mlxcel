# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Summarize slot runs against the same model, case, run and client at four slots."""

import csv
import json
import math
import statistics
import sys
from pathlib import Path


def tails(xs):
    return [
        round(sorted(xs)[math.ceil(len(xs) * q) - 1], 2) if xs else ""
        for q in (0.5, 0.95, 0.99)
    ]


def summarize(records):
    groups = {}
    for row in records:
        if "skipped" in row:
            continue
        key = row["model"], row["case"], row["slots"]
        group = groups.setdefault(key, {})
        if row["run"] in group or row["failures"]:
            raise ValueError("duplicate or failed run")
        group[row["run"]] = row
    for (model, case, slots), group in sorted(groups.items()):
        base = groups[model, case, 4]
        if group.keys() != base.keys():
            raise ValueError("incomplete pairs")
        diffs = 0
        for run, row in group.items():
            for a, b in zip(row["requests"], base[run]["requests"], strict=True):
                if a["prompt_sha256"] != b["prompt_sha256"] or a["seed"] != b["seed"]:
                    raise ValueError("unpaired prompt")
                if not all(len(r["token_ids"]) == r["output_tokens"] for r in (a, b)):
                    raise ValueError("missing token IDs")
                diffs += a["token_ids"] != b["token_ids"]
        requests = [r for row in group.values() for r in row["requests"]]
        speeds = [row["tok_s"] for row in group.values()]
        waits = [w / 1000 for row in group.values() for w in row["wait_us"] or []]
        yield [
            model,
            case,
            slots,
            len(group),
            len(requests),
            diffs,
            *[round(f(speeds), 2) for f in (min, statistics.median, max)],
            *tails([r["ttft_ms"] for r in requests]),
            *tails([r["tpot_ms"] for r in requests]),
            *tails(waits),
            round(max(r["peak_vram_bytes"] for r in group.values()) / 2**30, 2),
            sum(r["spill_log_lines"] for r in group.values()),
        ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "model",
            "case",
            "slots",
            "runs",
            "clients_total",
            "changed",
            "min_tps",
            "median_tps",
            "max_tps",
            "ttft50",
            "ttft95",
            "ttft99",
            "tpot50",
            "tpot95",
            "tpot99",
            "wait50",
            "wait95",
            "wait99",
            "peak_GiB",
            "spill_log_lines",
        ]
    )
    for name in sys.argv[1:]:
        with Path(name).open() as source:
            writer.writerows(summarize(map(json.loads, source)))
