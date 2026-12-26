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

"""Replay paired idle-wake traces against the native completion endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
import threading
import time
from urllib.request import urlopen

from bench_rocm_pair import make_prompt, percentiles, stream

TRACES = {"cold": [0], "serial": [0], "sync": [0] * 4, "jitter": [0, 1, 2, 3]}


def probe(text):
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    events = []
    for line in clean.splitlines():
        if "admission_wake" in line or "admission_prefill" in line:
            events.append({k: int(v) for k, v in re.findall(
                r"(expected|received|queue_depth|wait_us)=(\d+)", line)})
    return events


def trace(pool, port, requests, offsets, vram):
    barrier = threading.Barrier(len(offsets))

    def client(request, delay):
        barrier.wait(timeout=5)
        if delay:
            time.sleep(delay / 1000)
        # monotonic() ticks every 15.6 ms on Windows, so a short trace took 0 s.
        start = time.perf_counter()
        result = stream(port, request)
        if (result["output_tokens"] != 6 or result["input_tokens"] != 32
                or result["stop"] != "limit" or result["truncated"]
                or len(result["token_ids"]) != 6):
            raise ValueError(result)
        return start, time.perf_counter(), result

    jobs = [pool.submit(client, r, delay) for r, delay in zip(requests, offsets, strict=True)]
    peak = None
    if vram.is_file():
        while True:
            peak = max(peak or 0, int(vram.read_text()))
            if not wait(jobs, timeout=.01).not_done:
                break
    rows = [job.result() for job in jobs]
    first = min(start for start, _, _ in rows)
    wall = max(end for _, end, _ in rows) - first
    return dict(peak_vram_bytes=peak, tok_s=round(6 * len(rows) / wall, 3),
                sent_ms=[round((start - first) * 1000, 3) for start, _, _ in rows],
                ttft_ms=[round(r["ttft_ms"], 3) for _, _, r in rows],
                ids=[r["token_ids"] for _, _, r in rows])


def replay(port, args, gap, pid, log, output):
    with ThreadPoolExecutor(4) as pool, log.open() as events:
        for run in range(args.runs + 1):
            groups = {}
            for i, (name, offsets) in enumerate(TRACES.items()):
                seeds = [run * 100 + i * 10 + j for j in range(len(offsets))]
                groups[name] = [dict(prompt=make_prompt(port, 32, seed), seed=seed,
                                     temperature=0, top_k=1, top_p=1.0, stream=True,
                                     ignore_eos=True, cache_prompt=False, n_predict=6)
                                for seed in seeds]
            for name, offsets in TRACES.items():
                if name in ("cold", "sync") and run:
                    time.sleep(1.1)
                events.seek(0, 2)
                row = trace(pool, port, groups[name], offsets, args.vram)
                if run:
                    status = Path(f"/proc/{pid}/status").read_text()
                    peak = int(re.search(r"VmHWM:\s+(\d+)", status)[1])
                    print(json.dumps(dict(gap=gap, run=run, case=name, peak_rss_kib=peak,
                                          events=probe(events.read()), **row)),
                          file=output, flush=True)


def summarize(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault((row["case"], row["gap"]), {})
        if row["run"] in group:
            raise ValueError("duplicate trace")
        group[row["run"]] = row
    for (case, gap), runs in sorted(groups.items()):
        ref = groups.get((case, 5000))
        if not ref or ref.keys() != runs.keys():
            raise ValueError("missing paired reference")
        rates = [row["tok_s"] for row in runs.values()]
        times = percentiles([t for row in runs.values() for t in row["ttft_ms"]])
        changes = sum(a != b for run, row in runs.items()
                      for a, b in zip(row["ids"], ref[run]["ids"], strict=True))
        waits = [e["wait_us"] for row in runs.values()
                 for e in row["events"] if "wait_us" in e]
        yield dict(case=case, gap=gap, runs=len(runs), ttft_ms=times,
                   tok_s=[min(rates), median(rates), max(rates)],
                   changed_streams=changes, wait_us=percentiles(waits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--vram", type=Path, default=Path("/sys/class/drm/card0/device/mem_info_vram_used"))
    parser.add_argument("--autotune-cache", type=Path, help="reuse a pre-tuned MLXCEL_CACHE_DIR")
    parser.add_argument("--summary", action="store_true", help="summarize an existing output directory")
    args = parser.parse_args()
    if args.summary:
        with (args.out / "raw.jsonl").open() as f:
            for row in summarize(map(json.loads, f)):
                print(json.dumps(row))
        return
    if not args.server or not args.model:
        parser.error("--server and --model required for replay")
    if not os.environ.get("ROCM_GPU_GUARD_LOCK_HELD") or args.runs < 1:
        parser.error("use rocm_gpu_guard.sh and a positive run count")
    args.out.mkdir(mode=0o700)
    with (args.out / "raw.jsonl").open("x") as output:
        for gap in [5000, 0, 2000, 500, 1000]:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            env = dict(os.environ, MLXCEL_CACHE_DIR=str((args.autotune_cache or args.out).resolve()),
                       MLXCEL_AUTOTUNE="cache" if args.autotune_cache else "off",
                       MLXCEL_TUNING_PROFILE="off",
                       MLXCEL_ADMISSION_COALESCE_US=str(gap),
                       MLXCEL_MAX_BATCH_PREFILL_TOKENS="2048",
                       RUST_LOG="info,mlxcel::admission_probe=debug")
            cmd = [args.server, "-m", args.model, "--host", "127.0.0.1",
                   "--port", str(port), "--parallel", "4"]
            log = args.out / f"{gap}.log"
            with log.open("w") as out, subprocess.Popen(
                    cmd, stdout=out, stderr=out, env=env) as proc:
                try:
                    deadline = time.monotonic() + 90
                    while proc.poll() is None and time.monotonic() < deadline:
                        try:
                            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                                break
                        except OSError:
                            time.sleep(.2)
                    else:
                        raise RuntimeError(f"server unavailable, see {log}")
                    replay(port, args, gap, proc.pid, log, output)
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()


if __name__ == "__main__":
    main()
