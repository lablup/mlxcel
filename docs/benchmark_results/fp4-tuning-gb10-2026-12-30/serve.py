#!/usr/bin/env python3
# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay the measured GPT-OSS profile on GB10. Run under gpu-lock."""

import concurrent.futures
import json
import os
from pathlib import Path
import random
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

PORT = 19896
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
WORDS = " time river system light number garden market theory signal window history engine forest language pattern silver machine energy".split()


def request(base, model, seed, width, length):
    rng = random.Random(seed)
    prompt = "".join(" " + rng.choice(WORDS) for _ in range(width))
    body = json.dumps(dict(model=model, prompt=prompt, stream=True,
                           temperature=0, max_tokens=length, ignore_eos=True,
                           stream_options={"include_usage": True})).encode()
    req = urllib.request.Request(base + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    first = usage = None
    with HTTP.open(req, timeout=600) as resp:
        for line in resp:
            if not line.startswith(b"data:") or line.strip().endswith(b"[DONE]"):
                continue
            event = json.loads(line[5:])
            if event.get("usage"):
                usage = event["usage"]
            if first is None and any(c.get("text") for c in event.get("choices", [])):
                first = time.monotonic()
    end = time.monotonic()
    if not usage or first is None or (usage["prompt_tokens"], usage["completion_tokens"]) != (width, length):
        raise RuntimeError(f"expected {width}+{length}, got {usage}, first={first}")
    return [(first-start)*1000, (end-first)*1000/(length-1), (end-start)*1000]


def counters(base):
    with HTTP.open(base + "/metrics", timeout=30) as resp:
        return {k: int(float(v)) for line in resp.read().decode().splitlines()
                if line.startswith(("mlxcel_batch_prefill_chunks_total ", "mlxcel_mlx_peak_bytes "))
                for k, v in [line.split()]}


def run(binary, model, profile, arm, log):
    env = dict(os.environ, MLXCEL_TUNING_PROFILE=profile, RUST_LOG="info")
    for key in ("MLXCEL_FP4_MODE", "MLXCEL_FP4_TRACE", "MLXCEL_AUTOTUNE"):
        env.pop(key, None)
    if arm == "rollback":
        env["MLXCEL_FP4_MODE"] = "w4a16"
    port = PORT if arm == "profile" else PORT + 1
    base = f"http://127.0.0.1:{port}"
    cmd = [binary, "serve", "-m", model, "--host", "127.0.0.1", "--port", str(port),
           "--parallel", "32", "--ctx-size", "81920", "--prefill-chunk-size", "512", "--metrics"]
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    with log.open("w") as out:
        child = subprocess.Popen(cmd, env=env, stdout=out, stderr=out)
    try:
        for _ in range(180):
            if child.poll() is not None:
                raise RuntimeError(log.read_text()[-1200:])
            try:
                with HTTP.open(base + "/health", timeout=2):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("health")
        request(base, model, 0, 512, 64)
        text = log.read_text()
        if ("precision profile applied:" in text) != (arm == "profile") or "tuning profile '" not in text:
            raise RuntimeError("unexpected profile decision: " + text[-1200:])
        for clients, width, length in [(1, 2048, 256), (8, 512, 64), (32, 512, 64)]:
            with concurrent.futures.ThreadPoolExecutor(clients) as pool:
                for repeat in range(3):
                    before = counters(base)
                    start = time.monotonic()
                    jobs = [pool.submit(request, base, model, clients * 10000 + repeat * 100 + i, width, length)
                            for i in range(clients)]
                    rows = [j.result() for j in jobs]
                    elapsed = time.monotonic()-start
                    after = counters(base)
                    chunks = "mlxcel_batch_prefill_chunks_total"
                    ttft, tpot, total = map(statistics.mean, zip(*rows))
                    print(json.dumps(dict(arm=arm, clients=clients, input=width, output=length,
                                          repeat=repeat, ttft_ms=ttft, tpot_ms=tpot, total_ms=total,
                                          tok_s=clients*length/elapsed, chunks=after[chunks]-before[chunks],
                                          peak_bytes=after["mlxcel_mlx_peak_bytes"])), flush=True)
    finally:
        child.terminate()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] not in ("profile", "rollback")):
        sys.exit("usage: serve.py BINARY MODEL PROFILE [profile|rollback]")
    with tempfile.TemporaryDirectory() as tmp:
        for mode in sys.argv[4:] or ("profile", "rollback"):
            run(*sys.argv[1:4], mode, Path(tmp) / "server.log")
