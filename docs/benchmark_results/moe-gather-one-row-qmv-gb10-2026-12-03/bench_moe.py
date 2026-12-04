#!/usr/bin/env python3
"""Aggregate decode tok/s A/B for #2784: main-a / each --fix arm / main-b, rotated.

One fresh server per (round, arm). Each cell sends B concurrent streaming chat
completions, each with a DIFFERENT prompt (so rows route to different
experts), greedy with ignore_eos, and reports the aggregate decode rate over
the window in which every row is streaming (latest first token to earliest
last token), as in docs/benchmark_results/issue-3385-qwen3-8b-gb10-2026-11-24.

Clock gate: before each cell the GPU must be at or under GATE_TEMP_C (polled
up to 120 s), and nvidia-smi samples SM clock, power and temperature every
500 ms during the cell; the median SM clock is stored with the cell.
"""
import argparse
import hashlib
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

PROMPTS = [
    "Explain in detail how a modern CPU pipeline handles branch misprediction, with examples.",
    "Write a long short story about a lighthouse keeper who discovers a message in a bottle.",
    "Describe the history of the Roman Empire from its founding to the fall of the West.",
    "Give a step-by-step recipe for a traditional Korean kimchi stew and explain each ingredient.",
    "Write a Python tutorial that implements a binary search tree with insertion and deletion.",
    "Compare the economic policies of Keynesian and Austrian schools of thought at length.",
    "Explain how photosynthesis works at the molecular level, including the Calvin cycle.",
    "Plan a two-week travel itinerary through Japan, with daily activities and food tips.",
]
GATE_TEMP_C = float(os.environ.get("GATE_TEMP_C", "60"))
# Host gate: the decode step's lazy graph is built on the host every step, so a
# busy host (another build) slows both arms by different amounts. Wait up to
# GATE_LOAD_MAX_S for the 1-minute load average to fall to GATE_LOAD.
GATE_LOAD = float(os.environ.get("GATE_LOAD", "4"))
GATE_LOAD_MAX_S = float(os.environ.get("GATE_LOAD_MAX_S", "1800"))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def gpu_temp():
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return float(out.splitlines()[0])


def gate():
    start = time.time()
    while os.getloadavg()[0] > GATE_LOAD and time.time() - start < GATE_LOAD_MAX_S:
        time.sleep(10)
    t0 = time.time()
    t = gpu_temp()
    while t > GATE_TEMP_C and time.time() - t0 < 120:
        time.sleep(2)
        t = gpu_temp()
    return round(time.time() - start, 1), t


class Sampler:
    def __init__(self):
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu",
             "--format=csv,noheader,nounits", "-lms", "500"],
            stdout=subprocess.PIPE, text=True)
        self.rows = []
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.rows.append([float(v) for v in line.strip().split(",")])
            except ValueError:
                pass

    def stop(self):
        self.proc.terminate()
        self.proc.wait()
        if not self.rows:
            return {}
        clk = [r[0] for r in self.rows]
        pw = [r[1] for r in self.rows]
        tp = [r[2] for r in self.rows]
        return {"sm_mhz_median": statistics.median(clk), "sm_mhz_min": min(clk),
                "power_w_median": statistics.median(pw), "temp_c_max": max(tp)}


def stream(port, prompt, max_tokens, out, idx):
    body = json.dumps({
        "model": "default", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True}, "ignore_eos": True,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    stamps, usage, text = [], None, []
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("choices"):
                d = obj["choices"][0].get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    stamps.append(time.perf_counter())
                    text.append(piece)
    out[idx] = (stamps, usage, "".join(text))


def cell(port, batch, max_tokens, check=True):
    out = [None] * batch
    threads = [threading.Thread(target=stream, args=(port, PROMPTS[i], max_tokens, out, i))
               for i in range(batch)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    completion, digests = [], []
    for stamps, usage, text in out:
        if usage is None or len(stamps) < 8:
            raise RuntimeError("a row returned no usage or too few chunks")
        completion.append(usage["completion_tokens"])
        digests.append(hashlib.sha256(text.encode()).hexdigest()[:12])
    lo = max(s[0] for s, _, _ in out)
    hi = min(s[-1] for s, _, _ in out)
    if check and hi - lo < 1.0:
        raise RuntimeError(f"rows overlap for only {hi - lo:.2f} s")
    rate = 0.0
    for stamps, usage, _ in out:
        per_chunk = usage["completion_tokens"] / len(stamps)
        inside = sum(1 for t in stamps if lo < t <= hi)
        rate += inside * per_chunk / (hi - lo)
    return rate, completion, digests, hi - lo


def start(binary, model, port, log, parallel, env=None):
    cmd = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(port),
           "--parallel", str(parallel), "--no-prompt-cache"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, **(env or {})))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--fix", action="append", required=True,
                    help="NAME=BINARY[:VAR=VAL[,VAR=VAL]]; repeatable")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--batches", default="1,4,8")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    batches = [int(b) for b in args.batches.split(",")]
    fixes = []
    for spec in args.fix:
        name, rest = spec.split("=", 1)
        binary, _, envs = rest.partition(":")
        env = dict(kv.split("=", 1) for kv in envs.split(",") if kv)
        fixes.append((name, binary, env))
    arms = [("main-a", args.main, {})] + fixes + [("main-b", args.main, {})]
    results = []
    log = open(args.out + ".server.log", "w")
    for rnd in range(args.rounds):
        r = rnd % len(arms)
        order = arms[r:] + arms[:r]
        for arm, binary, env in order:
            port = free_port()
            log.write(f"=== round {rnd} arm {arm} {binary} {env}\n")
            log.flush()
            proc = start(binary, args.model, port, log, max(batches), env)
            try:
                cell(port, 2, 32, check=False)  # warm-up (prefill shapes, graph capture), discarded
                for batch in batches:
                    cell(port, batch, 64, check=False)  # per-batch warm-up so the cell replays captured graphs
                    waited, temp0 = gate()
                    load0 = os.getloadavg()[0]
                    s = Sampler()
                    rate, completion, digests, window = cell(port, batch, args.max_tokens)
                    clocks = s.stop()
                    clocks["load1_before"] = round(load0, 2)
                    clocks["load1_after"] = round(os.getloadavg()[0], 2)
                    row = {"round": rnd, "arm": arm, "batch": batch,
                           "decode_tok_s": round(rate, 2), "window_s": round(window, 2),
                           "completion_tokens": completion, "text_sha": digests,
                           "gate_wait_s": waited, "gate_temp_c": temp0, **clocks}
                    results.append(row)
                    print(json.dumps(row), flush=True)
            finally:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    summary = []
    for batch in batches:
        def vals(arm):
            return [r["decode_tok_s"] for r in results if r["batch"] == batch and r["arm"] == arm]
        a, b = vals("main-a"), vals("main-b")
        m = a + b
        row = {"batch": batch, "main_a": a, "main_b": b,
               "main_median": statistics.median(m),
               "null_spread_pct": round(100 * abs(statistics.median(a) / statistics.median(b) - 1), 2)}
        for name, _, _ in fixes:
            f = vals(name)
            row[name] = f
            row[f"{name}_median"] = statistics.median(f)
            row[f"{name}_vs_main_pct"] = round(100 * (statistics.median(f) / statistics.median(m) - 1), 2)
            row[f"{name}_min_over_main_max"] = min(f) > max(m)
        summary.append(row)
    with open(args.out, "w") as fh:
        json.dump({"rows": results, "summary": summary}, fh, indent=1)
    for s in summary:
        print(json.dumps(s), flush=True)


if __name__ == "__main__":
    sys.exit(main())
