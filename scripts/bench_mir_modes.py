#!/usr/bin/env python3
"""Time MIR's decode modes and self-speculation block lengths on this device.

usage: bench_mir_modes.py MLXCEL_BINARY MODEL_DIR [--tokens 128] [--reps 1] [--blocks 6,8,16,32]
                          [--cooldown 0] [--baseline MODEL_DIR ...]

Block diffusion skips a block length of 6, which only self-speculation takes.

Self-speculation returns the answer of `ar`. Block diffusion does not: it writes
its own, so read its speed together with `distinct 4-grams`, which drops when
the answer falls into a repetition loop and the speed stops meaning much.

Each row is one `mlxcel generate` process, so any backend the binary was built
for can be measured. Runs are greedy, and `same as ar` compares the token ids
with the autoregressive ones: a near-tie can differ, a lossy change differs
early and everywhere. On a shared GPU, run it under that host's GPU lock.

On a laptop, pass `--cooldown 60`: sustained load slows the modes unequally.
"""
import argparse
import itertools
import os
import platform
import re
import statistics
import subprocess
import time

PROMPTS = {
    "code": "Write a Python class for an LRU cache with get and put methods, "
    "without using functools. Include short comments.",
    "en": "Give practical advice for preparing a first job interview.",
    "ko": "첫 직장 면접을 준비하는 방법을 구체적으로 알려 주세요.",
}


def output(*command):
    """First line a command prints, or None on failure."""
    try:
        done = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                              check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = done.stdout.strip().splitlines()
    return lines[0].strip() if done.returncode == 0 and lines else None


def device():
    if platform.system() == "Darwin":
        return output("sysctl", "-n", "machdep.cpu.brand_string") or platform.machine()
    name = output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
    return name or output("sh", "-c", "rocminfo | sed -n 's/^ *Marketing Name: *//p' | tail -n 1") \
        or f"unknown GPU, {platform.machine()}"


def run(args, model, prompt, extra):
    command = [args.binary, "generate", "-m", model, "-p", prompt, "-n", str(args.tokens),
               "--temp", "0", *extra]
    env = {**os.environ, "MLXCEL_PRINT_TOKEN_IDS": "1"}
    time.sleep(args.cooldown)
    done = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                          check=False, env=env)
    text = done.stdout + done.stderr
    speed = re.search(r"Generated \d+ tokens in [\d.]+s = ([\d.]+) tok/s", text)
    ids = re.findall(r"\[token ids \(\d+\): ([\d ]*)\]", text)
    if done.returncode or not speed or not ids:
        raise SystemExit(f"failed: {' '.join(command)}\n{text[-2000:]}")
    per_pass = re.search(r"Tokens per pass: ([\d.]+)", text)
    return float(speed[1]), ids[-1].split(), per_pass[1] if per_pass else "1.00"


def distinct(ids, n=4):
    """Share of distinct n-token windows: well under 100% means a repetition loop."""
    windows = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 100 * len(set(windows)) / max(len(windows), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--blocks", default="6,8,16,32")
    parser.add_argument("--cooldown", type=float, default=0, help="seconds to wait before each run")
    parser.add_argument("--baseline", action="append", default=[], metavar="MODEL_DIR",
                        help="another model to time autoregressively (repeatable)")
    args = parser.parse_args()
    if args.cooldown < 0:
        parser.error("--cooldown must not be negative")
    modes = {"ar": ["--generation-mode", "ar"]}
    for label, mode in (("self-speculative", "linear_speculative"), ("block diffusion", "diffusion")):
        for block in map(int, args.blocks.split(",")):
            if mode == "diffusion" and block == 6:
                continue
            modes[f"{label}, block {block}"] = [
                "--generation-mode", mode, "--diffusion-block-length", str(block), "--profile"]
    print(f"{device()}, {platform.system()}, {output(args.binary, '--version') or args.binary}, "
          f"{os.path.basename(os.path.normpath(args.model))}, {args.tokens} tokens, "
          f"{args.reps} run(s), {args.cooldown:g} s cooldown\n")
    print("| prompt | mode | tok/s (median) | x ar | tokens per pass | distinct 4-grams | same as ar |")
    print("|---|---|---:|---:|---:|---:|---|")
    for name, prompt in PROMPTS.items():
        base = None
        for mode, extra in modes.items():
            runs = [run(args, args.model, prompt, extra) for _ in range(args.reps)]
            speed, ids, per_pass = statistics.median(r[0] for r in runs), *runs[0][1:]
            base = base or (speed, ids)
            pairs = enumerate(itertools.zip_longest(ids, base[1]))
            differs = next((i for i, (a, b) in pairs if a != b), None)
            verdict = "yes" if differs is None else f"to token {differs}"
            print(f"| {name} | {mode} | {speed:.1f} | {speed / base[0]:.2f} | {per_pass} | "
                  f"{distinct(ids):.0f}% | {verdict} |", flush=True)
        for model in args.baseline:
            runs = [run(args, model, prompt, []) for _ in range(args.reps)]
            speed, ids = statistics.median(r[0] for r in runs), runs[0][1]
            print(f"| {name} | {os.path.basename(os.path.normpath(model))} | {speed:.1f} | "
                  f"{speed / base[0]:.2f} | 1.00 | {distinct(ids):.0f}% | n/a |", flush=True)


if __name__ == "__main__":
    main()
