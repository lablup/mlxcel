#!/usr/bin/env python3
"""Short-prompt prefill latency A/B for #2784: main-a / new / main-b, rotated.

One fresh server per (round, arm), prompt cache off. For each target prompt
length L a raw /v1/completions prompt of exactly L tokens (usage.prompt_tokens,
calibrated per server) is sent with max_tokens=1, non-streaming; the request
wall time (prefill + one sampled token) is timed REPS times after one discarded
request, and the median is kept. Each L uses its own prompt text, the same in
every arm.
"""
import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

WORDS = (
    "the river bends around an old stone mill where the miller keeps a ledger of grain "
    "brought by farmers from the valley each autumn and the children count the sacks "
    "while the water turns the wheel slowly through the cold morning fog that hangs over "
    "the fields until noon when the sun finally burns it away and the market opens in the "
    "square with bread cheese apples honey wool rope candles and iron tools for sale to "
    "travelers who come down from the mountain passes before the snow closes the roads "
    "for the long winter months ahead of the spring thaw and the planting season begins "
    "again with ploughs oxen seed and the songs of the workers in the wet brown earth"
).split()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def gpu_temp():
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return float(out.splitlines()[0])


def start(binary, model, port, log, env=None):
    cmd = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(port), "--no-prompt-cache"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, **(env or {})))
    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(1)
    proc.kill()
    raise RuntimeError("server did not become healthy")


def text_for(n_words, offset):
    return " ".join(WORDS[(offset + i) % len(WORDS)] for i in range(n_words))


def request(port, prompt):
    body = json.dumps({"model": "default", "prompt": prompt, "max_tokens": 1, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        obj = json.loads(resp.read())
    dt = time.perf_counter() - t0
    return dt, obj["usage"]["prompt_tokens"], obj["choices"][0].get("text", "")


def calibrate(port, target, offset):
    """Word count whose prompt is exactly `target` tokens (or the closest below)."""
    best = None
    lo, hi = 1, target
    while lo <= hi:
        mid = (lo + hi) // 2
        _, n, _ = request(port, text_for(mid, offset))
        if n == target:
            return mid, n
        if n < target:
            best = (mid, n)
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--lengths", default="8,16,32,64,96,127,128,256")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    arms = [("main-a", args.main), ("new", args.new), ("main-b", args.main)]
    rows = []
    log = open(args.out + ".server.log", "w")
    calib = {}
    for rnd in range(args.rounds):
        order = arms[rnd % 3:] + arms[:rnd % 3]
        for arm, binary in order:
            t0 = time.time()
            while gpu_temp() > 60 and time.time() - t0 < 120:
                time.sleep(2)
            port = free_port()
            log.write(f"=== round {rnd} arm {arm} {binary}\n")
            log.flush()
            proc = start(binary, args.model, port, log)
            try:
                request(port, text_for(40, 0))  # warm-up, discarded
                for li, L in enumerate(lengths):
                    offset = 7 * li
                    if L not in calib:
                        calib[L] = calibrate(port, L, offset)
                    words, ntok = calib[L]
                    prompt = text_for(words, offset)
                    request(port, prompt)  # discarded
                    ts, texts = [], set()
                    for _ in range(args.reps):
                        dt, n, txt = request(port, prompt)
                        assert n == ntok, (n, ntok)
                        ts.append(dt * 1000)
                        texts.add(txt)
                    row = {"round": rnd, "arm": arm, "target": L, "prompt_tokens": ntok,
                           "ms_median": round(statistics.median(ts), 2), "ms_min": round(min(ts), 2),
                           "ms_max": round(max(ts), 2), "first_token": sorted(texts)}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
            finally:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    summary = []
    for L in lengths:
        def vals(a):
            return [r["ms_median"] for r in rows if r["target"] == L and r["arm"] == a]
        m = vals("main-a") + vals("main-b")
        n = vals("new")
        summary.append({"target": L, "prompt_tokens": calib[L][1], "main": m, "new": n,
                        "main_median": statistics.median(m), "new_median": statistics.median(n),
                        "new_vs_main_pct": round(100 * (statistics.median(n) / statistics.median(m) - 1), 2),
                        "null_spread_pct": round(100 * abs(statistics.median(vals("main-a")) / statistics.median(vals("main-b")) - 1), 2)})
    with open(args.out, "w") as fh:
        json.dump({"rows": rows, "summary": summary, "calibration": calib}, fh, indent=1)
    for s in summary:
        print(json.dumps(s), flush=True)


if __name__ == "__main__":
    sys.exit(main())
