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
"""Sweep the padded prefill budget with one isolated server per setting (#3983)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import threading
import time
from urllib.request import urlopen

from bench_rocm_pair import make_prompt, percentiles, stream, tune

ARMS = ("default", "off", "legacy", "2048", "4096", "8192", "16384", "scatter")


def policy(arm):
    # An explicit token cap also suppresses the automatic 64-row cap. Pin
    # the latter when varying only the padded-token budget.
    env = {"MLXCEL_GEMMA4_COHORT_PREFILL": "0" if arm == "off" else "1",
           "MLXCEL_PREFILL_COHORT_CAPS": "0" if arm == "legacy" else "1",
           "MLXCEL_PAGED_PREFILL_ROWS": "1" if arm == "scatter" else "0"}
    if arm.isdecimal():
        env["MLXCEL_MAX_BATCH_PREFILL_TOKENS"] = arm
        return env, ["--max-batch-prefill", "64"]
    return env, []


def lengths(case, clients):
    if case == "equal":
        return [512] * clients
    if case == "uneven":
        return [512 if i % 2 == 0 else 256 for i in range(clients)]
    return [4096] + [512] * (clients - 1)


@contextmanager
def server(args, arm):
    settings, flags = policy(arm)
    env = dict(os.environ)
    env.pop("MLXCEL_MAX_BATCH_PREFILL_TOKENS", None)
    env.update(settings, RUST_LOG="info,mlxcel::server::batch::scheduler::prefill=debug",
               MLXCEL_AUTOTUNE=args.autotune, MLXCEL_TUNING_PROFILE="off")
    if args.tune:
        env["MLXCEL_CACHE_DIR"] = str(args.out / "tactics")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    path = args.out / f"{arm}.log"
    cmd = [str(args.server), "--host", "127.0.0.1", "--port", str(port),
           "-m", str(args.model), "--parallel", str(max(args.clients)), *flags]
    with path.open("wb") as writer, path.open("rb") as reader, subprocess.Popen(
            cmd, env=env, stdout=writer, stderr=writer) as proc:
        try:
            deadline = time.monotonic() + 900
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                        break
                except OSError:
                    time.sleep(.2)
            else:
                raise RuntimeError(f"server unavailable, see {path}")
            yield port, reader, settings, flags
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


def batched(log):
    return [(int(n), int(width)) for n, width in re.findall(
        rb"batched prefill: (\d+) requests, padded to (\d+)", log)]


def burst(port, log, sizes, seed, tokens, vram):
    requests = [dict(prompt=make_prompt(port, length, seed + i), seed=seed + i,
                     temperature=0, top_k=1, top_p=1, stream=True, ignore_eos=True,
                     cache_prompt=False, n_predict=tokens) for i, length in enumerate(sizes)]
    barrier = threading.Barrier(len(sizes) + 1, timeout=20)

    def send(request):
        barrier.wait()
        return stream(port, request)

    peak = None
    with ThreadPoolExecutor(len(sizes)) as pool:
        tasks = [pool.submit(send, req) for req in requests]
        log.seek(0, 2)
        start = time.monotonic()
        barrier.wait()
        while not all(task.done() for task in tasks):
            if vram.is_file():
                peak = max(peak or 0, int(vram.read_text()))
            time.sleep(.005)
        wall = time.monotonic() - start
        rows = [task.result() for task in tasks]
    for length, row in zip(sizes, rows):
        if (row["input_tokens"] != length or row["output_tokens"] != tokens
                or row["stop"] != "limit" or row["truncated"] or len(row["token_ids"]) != tokens):
            raise ValueError(f"invalid completion for length {length}: {row}")
    trace = log.read()
    if re.search(rb"prompt-cache: request completed: cached=[1-9]", trace):
        raise ValueError("unexpected cached tokens in fresh prompt burst")
    cohorts = batched(trace)
    return dict(real=sum(sizes), cohorts=cohorts, batch_tokens=sum(b*w for b, w in cohorts),
                peak_vram_bytes=peak, seed=seed, tok_s=len(rows)*tokens/wall,
                p95_ttft_ms=percentiles([r["ttft_ms"] for r in rows])["p95"],
                max_tpot_ms=max(r["tpot_ms"] for r in rows),
                ids=[r["token_ids"] for r in rows])


def report(path):
    """Compare complete bursts to the default arm by workload, run and seed."""
    with path.open() as file:
        data = [json.loads(line) for line in file]
    groups = {}
    for row in data:
        key = row["clients"], row["case"], row["arm"]
        runs = groups.setdefault(key, {})
        pair = row["run"], row["seed"]
        if pair in runs:
            raise ValueError(f"duplicate run {pair} for {key}")
        runs[pair] = row
    print("| c | Input | Arm | Bursts | Output tok/s (range) | p95 TTFT ms | Peak GiB | Max TPOT ms | Changed streams vs default |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for (clients, case, arm), runs in groups.items():
        reference = groups.get((clients, case, "default"))
        if reference is None or runs.keys() != reference.keys():
            raise ValueError(f"missing paired default runs for {case} c={clients} {arm}")
        changed = sum(a != b for pair, row in runs.items()
                      for a, b in zip(row["ids"], reference[pair]["ids"], strict=True))
        speeds = [r["tok_s"] for r in runs.values()]
        peaks = [r["peak_vram_bytes"] for r in runs.values()]
        vram = f"{max(peaks)/2**30:.3f}" if None not in peaks else "n/a"
        ttft = statistics.median(r["p95_ttft_ms"] for r in runs.values())
        tpot = statistics.median(r["max_tpot_ms"] for r in runs.values())
        print(f"| {clients} | {case} | {arm} | {len(runs)} | {statistics.median(speeds):.2f} "
              f"({min(speeds):.2f}–{max(speeds):.2f}) | {ttft:.1f} | {vram} | {tpot:.1f} "
              f"| {changed}/{len(runs)*clients} |")


def replay_alone(port, log, row, vram):
    """Replay the same prompts one at a time after timing has finished."""
    sizes = lengths(row["case"], row["clients"])
    return [burst(port, log, [size], row["seed"] + i, len(ids), vram)["ids"][0]
            for i, (size, ids) in enumerate(zip(sizes, row["ids"], strict=True))]


def prepare_tactics(args):
    """Profile decode once, before the first server and outside all bursts."""
    directory = args.out / "tactics"
    directory.mkdir(mode=0o700)
    env = dict(os.environ, MLXCEL_CACHE_DIR=str(directory), MLXCEL_AUTOTUNE="cache",
               MLXCEL_TUNING_PROFILE="off")
    contexts = {size for case in args.cases for n in args.clients for size in lengths(case, n)}
    shapes = argparse.Namespace(clients=args.clients, prompt=512, contexts=sorted(contexts))
    tune(args.server.resolve().parent, args.model, env, directory, shapes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="summarize an existing raw.jsonl and exit")
    for flag in ("server", "model", "out"):
        parser.add_argument("--"+flag, type=Path)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--cases", nargs="+", choices=("equal", "uneven", "outlier"),
                        default=["equal", "uneven", "outlier"])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--verify-alone", action="store_true",
                        help="save single-request traces after each arm")
    parser.add_argument("--tune", action="store_true", help="profile paged decode in a private cache")
    parser.add_argument("--autotune", choices=["cache", "off"], default="cache")
    parser.add_argument("--vram", type=Path, default=Path("/sys/class/drm/card0/device/mem_info_vram_used"))
    args = parser.parse_args()
    if args.report:
        return report(args.report)
    if not all((args.server, args.model, args.out)):
        parser.error("--server, --model and --out are required to run a benchmark")
    if not os.environ.get("ROCM_GPU_GUARD_LOCK_HELD"):
        parser.error("use scripts/rocm_gpu_guard.sh")
    if min(*args.clients, args.rounds) < 1 or args.tokens < 2:
        parser.error("positive clients and rounds, two or more output tokens required")
    if args.tune and args.autotune == "off":
        parser.error("--tune needs --autotune cache")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if args.tune:
        prepare_tactics(args)
    with (args.out / "raw.jsonl").open("w") as file:
        for arm in args.arms:
            with server(args, arm) as (port, log, settings, flags):
                measured = []
                for case in args.cases:
                    for n in args.clients:
                        sizes = lengths(case, n)
                        values = []
                        for i in range(args.rounds+1):
                            data = burst(port, log, sizes, 3983000+i*100, args.tokens, args.vram)
                            if i:
                                data.update(arm=arm, settings=settings, flags=flags, case=case,
                                            clients=n, run=i, autotune=args.autotune, tuned=args.tune)
                                print(json.dumps(data), file=file, flush=True)
                                values.append(data["tok_s"])
                                if args.verify_alone:
                                    measured.append(data)
                        print(arm, case, n, statistics.median(values), data["cohorts"], flush=True)
                if measured:
                    with (args.out / f"{arm}-alone.jsonl").open("w") as control:
                        for row in measured:
                            ids = replay_alone(port, log, row, args.vram)
                            print(json.dumps(dict(case=row["case"], seed=row["seed"], ids=ids,
                                                  matches=ids == row["ids"])), file=control)


if __name__ == "__main__":
    main()
