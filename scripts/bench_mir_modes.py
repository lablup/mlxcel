#!/usr/bin/env python3
"""Time MIR's decode modes and self-speculation block lengths on this device.

usage: bench_mir_modes.py MLXCEL_BINARY MODEL_DIR [--tokens 160] [--reps 1] [--blocks 8,16,32]

Each row is one `mlxcel generate` process, so any backend the binary was built
for can be measured. Runs are greedy, and `same as ar` compares the token ids
with the autoregressive ones: a near-tie can differ, a lossy change differs
early and everywhere. On a shared GPU, run it under that host's GPU lock.
"""
import argparse
import os
import re
import statistics
import subprocess

PROMPTS = {
    "code": "Write a Python class for an LRU cache with get and put methods, "
    "without using functools. Include short comments.",
    "en": "Give practical advice for preparing a first job interview.",
    "ko": "첫 직장 면접을 준비하는 방법을 구체적으로 알려 주세요.",
}


def run(args, prompt, extra):
    command = [args.binary, "generate", "-m", args.model, "-p", prompt, "-n", str(args.tokens),
               "--temp", "0", *extra]
    env = {**os.environ, "MLXCEL_PRINT_TOKEN_IDS": "1"}
    done = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
    text = done.stdout + done.stderr
    speed = re.search(r"Generated \d+ tokens in [\d.]+s = ([\d.]+) tok/s", text)
    if done.returncode or not speed:
        raise SystemExit(f"failed: {' '.join(command)}\n{text[-2000:]}")
    ids = [line for line in text.splitlines() if "token ids" in line]
    numbers = re.findall(r"\d+", ids[-1].split(":", 1)[-1]) if ids else []
    return float(speed[1]), numbers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--tokens", type=int, default=160)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--blocks", default="8,16,32")
    args = parser.parse_args()
    modes = {"ar": ["--generation-mode", "ar"]}
    for block in args.blocks.split(","):
        modes[f"self-speculative, block {block}"] = [
            "--generation-mode", "linear_speculative", "--diffusion-block-length", block]
    print("| prompt | mode | tok/s (median) | x ar | same as ar |\n|---|---|---:|---:|---|")
    for name, prompt in PROMPTS.items():
        base = None
        for mode, extra in modes.items():
            runs = [run(args, prompt, extra) for _ in range(args.reps)]
            speed, ids = statistics.median(r[0] for r in runs), runs[0][1]
            base = base or (speed, ids)
            same = next((i for i, (a, b) in enumerate(zip(ids, base[1])) if a != b), None)
            verdict = "no ids" if not ids else "yes" if same is None else f"to token {same}"
            print(f"| {name} | {mode} | {speed:.1f} | {speed / base[0]:.2f} | {verdict} |", flush=True)


if __name__ == "__main__":
    main()
