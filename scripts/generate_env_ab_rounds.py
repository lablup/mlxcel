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
"""Interleaved A/B rounds for `mlxcel generate` with a per-arm environment.

`scripts/engine_bench_rounds.py` varies the flags of `mlxcel-bench-engine`;
this varies environment variables on `mlxcel generate`, for switches MLX
latches into a static at first use (`MLXCEL_SDPA_DETERMINISTIC`,
`MLXCEL_SDPA_VECTOR_GQA`, `MLX_USE_CUDA_GRAPHS`), which only a fresh process
can change.

Every run is a fresh process, under `gpu-lock run` unless `--no-lock` says the
caller already holds the lock around the whole invocation. Each round runs
every arm once plus a repeat of the first arm (the null arm, same binary and
same environment), in an order rotated by one position per round. A record
carries the decode rate of `mlxcel generate --profile` (the decode loop alone;
the plain `[Generated ...]` line times the prefill too) and a SHA-256 of the
generated text, so the same runs count as cross-process repeatability samples.
An A/B delta inside the null arm's range is unresolved.

  scripts/generate_env_ab_rounds.py --bin target/release/mlxcel \\
      --model models/qwen3-4b-4bit --prompt-file prompt.txt --rounds 5 \\
      --max-tokens 200 --out out.jsonl --arm default= \\
      --arm switch=MLXCEL_SDPA_DETERMINISTIC=1 \\
      --arm upstream-pass=MLXCEL_SDPA_DETERMINISTIC=1,MLXCEL_SDPA_VECTOR_GQA=0

The output is one JSON record per line. Commit a CSV of it, not the stream
(`scripts/ci/check_benchmark_raw_logs.py`).
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time

PROFILE = re.compile(
    r"\[Profile Results\]\s+Prompt tokens:\s+(\d+)\s+Generated tokens:\s+(\d+)\s+"
    r"Prefill:\s+([0-9.]+) ms \(([0-9.]+) tok/s\)\s+Decode:\s+([0-9.]+) ms \(([0-9.]+) tok/s\)")
# Cleared from the inherited environment so that an arm sets exactly what it
# names and nothing leaks in from the caller's shell.
SWITCHES = ("MLXCEL_SDPA_DETERMINISTIC", "MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE",
            "MLXCEL_SDPA_VECTOR_GQA", "MLXCEL_SDPA_PLAN_SKIP", "MLX_CUDA_USE_CUDNN_SDPA",
            "MLX_USE_CUDA_GRAPHS")


def parse_arm(spec):
    name, sep, envs = spec.partition("=")
    if not sep or not name:
        raise argparse.ArgumentTypeError(f"--arm expects NAME=ENV=V[,ENV=V], got {spec!r}")
    env = {}
    for item in filter(None, envs.split(",")):
        k, _, v = item.partition("=")
        env[k] = v
    return name, env


def run_once(a, name, env, round_no, prompt):
    full_env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    full_env.update(env)
    lock = [] if a.no_lock else ["gpu-lock", "run", "--tag", a.tag, "--wait", str(a.lock_wait), "--"]
    cmd = lock + [a.bin, "generate", "-m", a.model, "-p", prompt, "-n", str(a.max_tokens),
           "--temp", "0", "--profile"] + a.extra
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=full_env, timeout=a.run_timeout)
    if proc.returncode != 0:
        sys.stderr.write("STDERR: " + proc.stderr[-3000:] + "\nSTDOUT-TAIL: " + proc.stdout[-300:])
        raise SystemExit(f"arm {name} round {round_no} failed with exit {proc.returncode}")
    m = PROFILE.search(proc.stdout)
    if m is None:
        sys.stderr.write(proc.stdout[-2000:] + proc.stderr[-2000:])
        raise SystemExit(f"arm {name} round {round_no} printed no profile block")
    # The generated text sits between the "Generating..." banner and the
    # profile block; everything before it carries load timings.
    text = proc.stdout[:m.start()]
    text = text[text.index("Generating...") + len("Generating..."):] if "Generating..." in text else text
    return {"arm": name, "round": round_no, "env": env, "prompt_tokens": int(m.group(1)),
            "tokens": int(m.group(2)), "prefill_ms": float(m.group(3)),
            "prefill_tok_s": float(m.group(4)), "decode_ms": float(m.group(5)),
            "tok_s": float(m.group(6)),
            "sha": hashlib.sha256(text.encode()).hexdigest()[:16], "started": started,
            "wall_s": round(time.time() - started, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--arm", action="append", type=parse_arm, required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="generate-env-ab")
    ap.add_argument("--lock-wait", type=int, default=1800)
    ap.add_argument("--run-timeout", type=float, default=2400)
    ap.add_argument("--no-null", action="store_true")
    ap.add_argument("--no-lock", action="store_true",
                    help="the caller already holds gpu-lock around the whole invocation")
    ap.add_argument("--round-offset", type=int, default=0,
                    help="number the rounds from here, for a round run in its own lock hold")
    ap.add_argument("--extra", default="--no-chat-template")
    a = ap.parse_args()
    a.extra = a.extra.split() if a.extra else []
    prompt = open(a.prompt_file).read()
    arms = list(a.arm)
    schedule0 = arms if a.no_null else arms + [(arms[0][0] + "-null", arms[0][1])]
    records = []
    with open(a.out, "a") as out:
        out.write(json.dumps({"kind": "header", "model": a.model, "prompt_file": a.prompt_file,
                              "prompt_chars": len(prompt), "max_tokens": a.max_tokens,
                              "extra": a.extra, "arms": dict(arms), "time": time.time()}) + "\n")
        for r in range(a.round_offset, a.round_offset + a.rounds):
            shift = r % len(schedule0)
            for name, env in schedule0[shift:] + schedule0[:shift]:
                rec = run_once(a, name, env, r, prompt)
                rec.update(model=os.path.basename(a.model), prompt=os.path.basename(a.prompt_file))
                records.append(rec)
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(f"  r{r} {name:<14} {rec['tok_s']:8.2f} tok/s  {rec['prompt_tokens']}+{rec['tokens']} tok  "
                      f"prefill {rec['prefill_tok_s']:.0f} tok/s  {rec['sha']}",
                      flush=True)
    base = arms[0][0]
    by = {}
    for rec in records:
        by.setdefault(rec["arm"], {})[rec["round"]] = rec
    print(f"== {os.path.basename(a.model)} {os.path.basename(a.prompt_file)}")
    for name, _ in schedule0:
        rows = by[name]
        vals = [x["tok_s"] for x in rows.values()]
        deltas = [(rows[r]["tok_s"] / by[base][r]["tok_s"] - 1) * 100 for r in rows if r in by[base]]
        shas = sorted({x["sha"] for x in rows.values()})
        print(f"  {name:<14} median {statistics.median(vals):8.2f} ({min(vals):.2f}..{max(vals):.2f})  "
              f"paired vs {base}: median {statistics.median(deltas):+.2f}% "
              f"({min(deltas):+.2f}..{max(deltas):+.2f})  outputs {len(shas)}")


if __name__ == "__main__":
    main()
