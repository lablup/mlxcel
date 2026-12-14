#!/usr/bin/env python3
# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare fixed client loads over independent slot counts on gfx1151."""

import argparse
import json
import os
import re
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.request import urlopen

from bench_rocm_pair import serve_level

VRAM = Path("/sys/class/drm/card0/device")
GIB = 1 << 30


def budget(model, slots):
    # Upper envelope for the two local short-context fixtures only.
    weights = sum(p.stat().st_size for p in model.glob("*.safetensors"))
    if not weights or weights > 6 * GIB:
        raise ValueError("expected a local E2B or Qwen3 8B 4-bit checkpoint")
    total = int((VRAM / "mem_info_vram_total").read_text())
    used = int((VRAM / "mem_info_vram_used").read_text())
    host = (
        int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
        * 1024
    )
    return host >= 8 * GIB and used + weights * 2 + (8 + slots) * GIB <= total * 0.75


def sweep(args, slots, log):
    if not budget(args.model, slots):
        print(json.dumps({"slots": slots, "skipped": "budget"}), flush=True)
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [
        str(args.server),
        "-m",
        str(args.model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--parallel",
        str(slots),
        "--ctx-size",
        "16384",
    ]
    if args.unified:
        cmd.append("--kv-unified")
    env = dict(
        os.environ,
        RUST_LOG="info,mlxcel::admission_probe=debug",
        MLXCEL_TUNING_PROFILE="off",
        MLXCEL_AUTOTUNE="off",
    )
    if args.profile:
        env["MLXCEL_TUNING_PROFILE"] = str(args.profile.resolve(strict=True))
        env["MLXCEL_AUTOTUNE"] = "cache"
    with (
        log.open("w") as out,
        subprocess.Popen(cmd, env=env, stdout=out, stderr=out) as p,
    ):
        try:
            for _ in range(900):
                if p.poll() is not None:
                    raise RuntimeError(log.read_text()[-1600:])
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("startup")
            workloads = [
                ("single", 1, 64, False),
                ("burst", 4, 64, False),
                ("mixed", 8, 128, True),
                ("holdout", 4, 256, True),
            ]
            if args.long:
                workloads.append(("long", 1, 4096, False))
            for case, clients, length, mixed in workloads:
                args.prompt = length
                for run in range(args.runs + 1):
                    offset = log.stat().st_size
                    done = threading.Event()
                    samples = []

                    def monitor(done=done, samples=samples):
                        while not done.is_set():
                            samples.append(
                                int((VRAM / "mem_info_vram_used").read_text())
                            )
                            done.wait(0.02)

                    watcher = threading.Thread(target=monitor)
                    watcher.start()
                    try:
                        result = serve_level(port, args, clients, "greedy", mixed, run)
                    finally:
                        done.set()
                        watcher.join()
                    if result["failures"]:
                        raise RuntimeError(result)
                    if not run:
                        continue
                    text = log.read_bytes()[offset:].decode(errors="replace")
                    waits = [int(v) for v in re.findall(r"wait_us=(\d+)", text)]
                    print(
                        json.dumps(
                            dict(
                                model=args.model.name,
                                case=case,
                                slots=slots,
                                run=run,
                                peak_vram_bytes=max(samples),
                                wait_us=waits or None,
                                spill_log_lines=sum(
                                    "spill" in line.lower()
                                    for line in text.splitlines()
                                ),
                                **result,
                            )
                        ),
                        flush=True,
                    )
        finally:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--unified", action="store_true")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--slots",
        type=int,
        nargs="+",
        choices=[1, 2, 4, 8, 16, 32],
        default=[4, 1, 8, 2, 16, 32],
    )
    parser.set_defaults(seed=3980, output_tokens=8)
    a = parser.parse_args()
    if not os.environ.get("ROCM_GPU_GUARD_LOCK_HELD") or a.runs < 1:
        parser.error("run under rocm_gpu_guard.sh with positive --runs")
    with tempfile.TemporaryDirectory() as tmp:
        for count in a.slots:
            sweep(a, count, Path(tmp) / "server.log")
