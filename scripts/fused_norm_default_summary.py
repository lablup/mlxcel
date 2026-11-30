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
"""`summarize --experiment cuda-default` for `oxide_fused_norm_rounds.py` (#3586).

Arms: `graph` and `graph-null` (`MLXCEL_FUSED_ADD_RMSNORM=0`) and `fused`
(`=1`). Per model, cell (path, batch, prompt) and metric, over kept rounds:

- median, min and max of each arm;
- the paired per-round delta of `fused` against `graph`, positive = better
  (lower TTFT and peak memory, higher tok/s): median, min and max;
- the null spread: the largest absolute paired delta of `graph-null` against
  `graph` in that cell and metric;
- the verdict of the #3586 decision rule:
    unresolved   fewer than 3 kept rounds, or a non-finite value;
    flagged      paired median < 0, |median| > null spread, and fused worse in
                 at least n-1 of the n rounds. A flagged cell is a reproducible
                 regression when it has at least `--base-rounds` + 3 kept rounds
                 and was already flagged in the `--first-pass` summary CSV (the
                 summary written before the 3 extra rounds ran);
    no regression otherwise (gains inside the null spread included).

A round is kept when every run of that model in that round is idle in
`host-state.csv` and the round holds every arm of every cell. Dropped rounds
are counted and printed, never interpolated.
"""
import csv
import math
import os
import statistics

import fused_norm_host_state as hs

ARMS = ("graph", "graph-null", "fused")
# metric -> True when a larger value is better
METRICS = {"decode_tok_s": True, "ttft_ms": False, "prefill_tok_s": True,
           "peak_memory_bytes": False}
MIN_ROUNDS = 3
EXTRA_ROUNDS = 3


def cell_of(row):
    return (row["path"], row["batch"], row["prompt_target_len"])


def cell_name(cell):
    return f"{cell[0]} B={cell[1]} prompt {cell[2]}"


def kept_rounds(rows, idle, model):
    """(kept, dropped) round ids of `model`, with the reason for each drop."""
    mine = [r for r in rows if r["model"] == model]
    cells = {cell_of(r) for r in mine}
    kept, dropped = [], {}
    for rnd in sorted({r["round"] for r in mine}, key=int):
        have = {(cell_of(r), r["arm"]) for r in mine if r["round"] == rnd}
        if not idle.get((model, rnd), False):
            dropped[rnd] = "a run was not idle" if (model, rnd) in idle else "no host state"
        elif any((c, a) not in have for c in cells for a in ARMS):
            dropped[rnd] = "incomplete (an arm or cell is missing)"
        else:
            kept.append(rnd)
    return kept, dropped


def values(rows, model, rounds, cell, arm, metric):
    return {r["round"]: float(r[metric]) for r in rows
            if r["model"] == model and r["round"] in rounds and r["arm"] == arm
            and cell_of(r) == cell}


def paired(a, ref, higher_better):
    out = []
    for rnd in sorted(ref, key=int):
        if rnd in a and ref[rnd] > 0:
            d = (a[rnd] - ref[rnd]) / ref[rnd]
            out.append((d if higher_better else -d) + 0.0)
    return out


def verdict(deltas, null, values_all, base_rounds, flagged_before):
    n = len(deltas)
    finite = all(map(math.isfinite, deltas + null + values_all))
    if n < MIN_ROUNDS or not finite or len(null) != n:
        return "unresolved"
    med = statistics.median(deltas)
    spread = max(abs(d) for d in null)
    worse = sum(1 for d in deltas if d < 0)
    if med < 0 and abs(med) > spread and worse >= n - 1:
        if n >= base_rounds + EXTRA_ROUNDS and flagged_before:
            return "REPRODUCIBLE regression"
        return f"flagged (run {EXTRA_ROUNDS} more rounds)"
    return "no regression"


def fmt(metric, v):
    if metric == "peak_memory_bytes":
        return f"{v / 2**30:.3f}"
    return f"{v:.2f}"


def summarize(a):
    rows = load_rows(a.csv)
    idle = hs.load_idle(a.host_state or os.path.join(os.path.dirname(a.csv) or ".",
                                                     "host-state.csv"))
    base = dict(m.split("=", 1) for m in a.base_rounds_for)
    first = set()
    if a.first_pass:
        first = {(r["model"], r["path"], r["batch"], r["prompt_target_len"], r["metric"])
                 for r in load_rows(a.first_pass) if r["verdict"].startswith("flagged")}
    models = sorted({r["model"] for r in rows})
    out_rows, kept_all = [], set()
    for model in models:
        kept, dropped = kept_rounds(rows, idle, model)
        kept_all.update((model, k) for k in kept)
        base_rounds = int(base.get(model, a.base_rounds))
        print(f"\n## {model}\n\nkept rounds: {len(kept)} ({', '.join(kept) or 'none'}); "
              f"dropped: {len(dropped)}"
              + "".join(f"\n- round {k}: {v}" for k, v in dropped.items()))
        print("\n| cell | metric | " + " | ".join(f"{n} median (min..max)" for n in ARMS)
              + " | fused vs graph paired median (min..max) | rounds worse | null spread"
              " | verdict |")
        print("|" + " --- |" * (len(ARMS) + 6))
        cells = sorted({cell_of(r) for r in rows if r["model"] == model},
                       key=lambda c: (c[0], int(c[1]), int(c[2])))
        for cell in cells:
            for metric, hb in METRICS.items():
                v = {arm: values(rows, model, kept, cell, arm, metric) for arm in ARMS}
                d = paired(v["fused"], v["graph"], hb)
                null = paired(v["graph-null"], v["graph"], hb)
                all_v = [x for arm in ARMS for x in v[arm].values()]
                verd = verdict(d, null, all_v, base_rounds,
                               (model, *cell, metric) in first)
                txt = []
                for arm in ARMS:
                    xs = list(v[arm].values())
                    txt.append(f"{fmt(metric, statistics.median(xs))} ({fmt(metric, min(xs))}"
                               f"..{fmt(metric, max(xs))})" if xs else "n/a")
                med = statistics.median(d) if d else float("nan")
                spread = max(abs(x) for x in null) if null else float("nan")
                worse = sum(1 for x in d if x < 0)
                rng = f"{min(d) * 100:+.2f}..{max(d) * 100:+.2f}" if d else "n/a"
                print(f"| {cell_name(cell)} | {metric} | " + " | ".join(txt)
                      + f" | {med * 100:+.2f} % ({rng}) | {worse}/{len(d)} | "
                      f"{spread * 100:.2f} % | {verd} |")
                rec = {"model": model, "path": cell[0], "batch": cell[1],
                       "prompt_target_len": cell[2], "metric": metric, "rounds": len(d)}
                for arm in ARMS:
                    xs = list(v[arm].values())
                    for k, f in (("median", statistics.median), ("min", min), ("max", max)):
                        rec[f"{k}_{arm}"] = f"{f(xs):.4f}" if xs else ""
                rec.update({
                    "fused_vs_graph_paired_median_pct": f"{med * 100:.3f}",
                    "fused_vs_graph_paired_min_pct": f"{min(d) * 100:.3f}" if d else "",
                    "fused_vs_graph_paired_max_pct": f"{max(d) * 100:.3f}" if d else "",
                    "fused_rounds_worse": worse,
                    "null_spread_max_abs_pct": f"{spread * 100:.3f}",
                    "verdict": verd,
                })
                out_rows.append(rec)
        print_digests(rows, model, kept, cells)
    print("\nPaired deltas are signed so that positive is better (lower TTFT and peak "
          "memory, higher tok/s).")
    if a.out and out_rows:
        with open(a.out, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(out_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(out_rows)
    if a.kept_out:
        with open(a.kept_out, "w", newline="") as fh:
            # The committed end-to-end.csv already carries a kept column; recompute it.
            fields = [f for f in (list(rows[0]) if rows else []) if f != "kept"] + ["kept"]
            writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow({**r, "kept": str((r["model"], r["round"]) in kept_all).lower()})


def print_digests(rows, model, kept, cells):
    print(f"\n| cell | {' | '.join(f'{arm} digests' for arm in ARMS)} | distinct across arms "
          "| token-identical |")
    print("|" + " --- |" * (len(ARMS) + 3))
    for cell in cells:
        per = []
        union = set()
        for arm in ARMS:
            ds = sorted({r["tokens_sha256_16"] for r in rows
                         if r["model"] == model and r["round"] in kept and r["arm"] == arm
                         and cell_of(r) == cell})
            union.update(ds)
            per.append(", ".join(ds) or "n/a")
        same = "yes" if len(union) == 1 else ("n/a" if not union else "NO")
        print(f"| {cell_name(cell)} | " + " | ".join(per) + f" | {len(union)} | {same} |")


def load_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
