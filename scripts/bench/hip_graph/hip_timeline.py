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
"""Reduce rocprofv3 CSVs to intervals between observed completion frames."""
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rocm_decode_profile import Dispatch, busy_ns, read_trace  # noqa: E402


def category(name):
    if "Launch" in name and "HostFunc" not in name:
        return "launch"
    if "Synchronize" in name or "WaitEvent" in name:
        return "sync"
    if name in ("hipEventQuery", "hipStreamQuery"):
        return "poll"
    if "Malloc" in name or "Free" in name or "MemAlloc" in name:
        return "alloc"
    if "ModuleLoad" in name or "Compile" in name:
        return "load"
    if "Memcpy" in name:
        return "copy"
    return "other"


def reduce_window(kernels, copies, api, lo, hi):
    """Overlap each API class with GPU idle. Classes may overlap one another."""
    if hi <= lo:
        raise ValueError("empty frame interval")
    gpu = sorted(kernels + copies, key=lambda d: d.start)
    busy = busy_ns(gpu, lo, hi)
    row = dict(wall=hi - lo, kernels=len(kernels), kernel_ns=busy_ns(kernels, lo, hi),
               copies=len(copies), idle=hi - lo - busy)
    d2h = [d for d in copies if "DEVICE_TO_HOST" in d.name.upper()]
    row.update(d2h=len(d2h), d2h_ns=busy_ns(sorted(d2h, key=lambda d: d.start), lo, hi))
    for kind in ("launch", "sync", "poll", "alloc", "load", "copy"):
        calls = [d for d in api if category(d.name) == kind]
        row[kind] = len(calls)
        row[kind + "_idle"] = busy_ns(sorted(gpu + calls, key=lambda d: d.start), lo, hi) - busy
    return row


def records(path, spans):
    with path.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        op = header.index("Function" if "Function" in header else "Operation")
        begin, finish = header.index("Start_Timestamp"), header.index("End_Timestamp")
        for r in reader:
            start, end = int(r[begin]), int(r[finish])
            if any(start < hi and end > lo for lo, hi in spans):
                yield Dispatch(sys.intern(r[op]), start, end)


def frames(root):
    kernels = read_trace(root / "decode_kernel_trace.csv")
    windows = {}
    for batch in (1, 4):
        rows = json.loads((root / f"{batch}-1.json").read_text())["rows"]
        start = max(r["times"][0] for r in rows)
        end = min(r["times"][-1] for r in rows)
        times = [t for t in rows[0]["times"] if start <= t <= end]
        if len(times) < 2:
            raise ValueError("no steady serving overlap")
        windows[batch] = times
    spans = [(ts[0], ts[-1]) for ts in windows.values()]
    api = list(records(root / "decode_hip_api_trace.csv", spans))
    memory = root / "decode_memory_copy_trace.csv"
    copies = list(records(memory, spans)) if memory.exists() else []
    for batch, times in windows.items():
        for i, (lo, hi) in enumerate(zip(times, times[1:])):
            def clip(ds):
                return [d for d in ds if d.start < hi and d.end > lo]

            row = reduce_window(clip(kernels), clip(copies), clip(api), lo, hi)
            if not row["kernels"]:
                raise ValueError("no kernel overlap, check clock and frame boundaries")
            yield dict(batch=batch, interval=i, start_ns=lo, copy_trace=int(memory.exists()), **row)


if __name__ == "__main__":
    writer = None
    for row in frames(Path(sys.argv[1])):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
