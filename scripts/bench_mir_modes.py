#!/usr/bin/env python3
"""Time MIR's decode modes and self-speculation block lengths on this device.

usage: bench_mir_modes.py MLXCEL_BINARY MODEL_DIR [--tokens 128] [--reps 1] [--blocks 6,8,16,32]

Use --blocks default to let the CLI choose each block length, --prompt for
a single prompt and --baseline MODEL_DIR for a second model in AR mode.
Block diffusion skips a block length of 6, which only self-speculation takes.

Self-speculation returns the answer of `ar`. Block diffusion does not: it writes
its own, so read its speed together with `distinct 4-grams`, which drops when
the answer falls into a repetition loop and the speed stops meaning much.

Pass --bench-decode with the mlxcel-bench-decode binary for a same-process
warmup and fixed-length measurement. Otherwise each repetition uses mlxcel
generate and stops at EOS. Runs are greedy, and `same as ar` compares the token ids
with the autoregressive ones: a near-tie can differ, a lossy change differs
early and everywhere. On a shared GPU, run it under that host's GPU lock.
On a laptop, pass --cooldown 60: sustained load slows the modes unequally.
"""
import argparse
import csv
import itertools
import os
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

PROMPTS = {
    "code": "Write a Python class for an LRU cache with get and put methods, "
    "without using functools. Include short comments.",
    "en": "Give practical advice for preparing a first job interview.",
    "ko": "첫 직장 면접을 준비하는 방법을 구체적으로 알려 주세요.",
}


class Run(NamedTuple):
    speed: float
    ids: list[str]
    per_pass: float
    block: str
    device: str
    prompt_tokens: int
    prefill_ms: float
    decode_ms: float


def parse_profile(text, mode):
    device = re.search(r"^Runtime device: (.+)$", text, re.MULTILINE)
    ids = re.findall(r"\[token ids \(\d+\): ([\d ]*)\]", text)
    profile = re.search(r"Decode:\s+([\d.]+) ms \(([\d.]+) tok/s\)", text)
    if profile:
        speed = profile[2]
        decode_ms = float(profile[1])
        prompt = re.search(r"Prompt tokens:\s+(\d+)", text)
        prefill = re.search(r"Prefill:\s+([\d.]+) ms", text)
        if not prompt or not prefill:
            raise ValueError("missing prompt profile")
        prefill_ms = float(prefill[1])
    else:
        generated = re.search(r"Generated \d+ tokens in ([\d.]+)s = ([\d.]+) tok/s", text)
        prompt = re.search(r"Prompt: (\d+) tokens in ([\d.]+)s", text)
        if not generated or not prompt or mode == "ar":
            raise ValueError("missing generation profile")
        speed = generated[2]
        prefill_ms = float(prompt[2]) * 1000
        decode_ms = float(generated[1]) * 1000
    block = re.search(r"Block length: (\d+)", text)
    per_pass = re.search(r"Tokens per pass: ([\d.]+)", text)
    if mode != "ar" and (not block or not per_pass):
        raise ValueError("missing MIR profile")
    if not speed or float(speed) <= 0 or not ids or not ids[-1].strip():
        raise ValueError("missing decode rate or generated token ids")
    return Run(float(speed), ids[-1].split(), float(per_pass[1]) if per_pass else 1.0,
               block[1] if block else "", device[1] if device else "unknown",
               int(prompt[1]), prefill_ms, decode_ms)


def chip_name():
    """The Mac's chip, which the binary reports only as "Apple GPU"."""
    if platform.system() != "Darwin":
        return None
    done = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                          encoding="utf-8", check=False)
    return done.stdout.strip() or None


def run(args, model, prompt, mode, block):
    command = [args.binary]
    if args.bench_decode:
        command.extend(["--ignore-eos", "--warmup-tokens", str(args.warmup_tokens)])
    else:
        command.extend(["generate", "--temp", "0", "--profile"])
    command.extend(["-m", model, "-p", prompt, "-n", str(args.tokens), "--generation-mode", mode])
    if block is not None:
        command.extend(["--diffusion-block-length", str(block)])
    # NO_COLOR: the patterns above match at the start of a line.
    env = {**os.environ, "MLXCEL_PRINT_TOKEN_IDS": "1", "NO_COLOR": "1"}
    time.sleep(args.cooldown)
    done = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                          check=False, env=env)
    text = done.stdout + done.stderr
    try:
        done.check_returncode()
        result = parse_profile(text, mode)
        if args.bench_decode and len(result.ids) != args.tokens:
            raise ValueError(f"expected {args.tokens} tokens, got {len(result.ids)}")
        return result._replace(device=chip_name() or result.device)
    except (ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"failed: {' '.join(command)}\n{exc}\n{text[-2000:]}") from exc


def distinct(ids, n=4):
    """Share of distinct n-token windows: well under 100% means a repetition loop."""
    windows = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 100 * len(set(windows)) / max(len(windows), 1)


def compare(ids, reference):
    pairs = enumerate(itertools.zip_longest(ids, reference))
    differs = next((i for i, (a, b) in pairs if a != b), None)
    return "yes" if differs is None else f"prefix {differs}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--blocks", default="6,8,16,32")
    parser.add_argument("--prompt")
    parser.add_argument("--bench-decode", action="store_true", help="use mlxcel-bench-decode with --ignore-eos")
    parser.add_argument("--warmup-tokens", type=int, default=20)
    parser.add_argument("--cooldown", type=float, default=0, help="seconds to wait before each run")
    parser.add_argument("--baseline", help="second model to measure in AR mode")
    parser.add_argument("--csv", type=Path, help="write each repetition to a new CSV")
    args = parser.parse_args()
    if args.reps < 1 or args.tokens < 1:
        parser.error("--reps and --tokens must be positive")
    if args.warmup_tokens < 0:
        parser.error("--warmup-tokens cannot be negative")
    if args.cooldown < 0:
        parser.error("--cooldown cannot be negative")
    blocks = [None] if args.blocks == "default" else list(map(int, args.blocks.split(",")))
    modes = [(args.model, "ar", None)]
    for mode in ("linear_speculative", "diffusion"):
        for block in blocks:
            if mode == "diffusion" and block == 6:
                continue
            modes.append((args.model, mode, block))
    if args.baseline:
        modes.append((args.baseline, "ar", None))
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as output:
            csv.writer(output, lineterminator="\n").writerow(["prompt", "model", "device", "mode", "block", "rep", "max_tokens",
                                         "warmup_tokens", "prompt_tokens", "prefill_ms", "generated_tokens", "decode_ms", "tok_s", "tokens_per_pass",
                                         "distinct_4gram_pct", "same_as_mir_ar"])
    prompts = {"custom": args.prompt} if args.prompt is not None else PROMPTS
    print("| prompt | model | device | mode | block | tokens | tok/s (median) | x MIR ar | tokens per pass | distinct 4-grams | same as MIR ar |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for name, prompt in prompts.items():
        base = None
        for model, mode, block in modes:
            runs, verdicts = [], []
            for rep in range(args.reps):
                result = run(args, model, prompt, mode, block)
                runs.append(result)
                verdict = "n/a"
                if model == args.model:
                    verdict = compare(result.ids, base[rep].ids) if base else "yes"
                verdicts.append(verdict)
                if args.csv:
                    with args.csv.open("a", newline="", encoding="utf-8") as output:
                        csv.writer(output, lineterminator="\n").writerow([
                            prompt, model, result.device, mode, result.block, rep + 1, args.tokens,
                            args.warmup_tokens if args.bench_decode else "", result.prompt_tokens,
                            result.prefill_ms, len(result.ids), result.decode_ms, result.speed, result.per_pass,
                            round(distinct(result.ids), 2), verdict,
                        ])
            base = base or runs
            speed = statistics.median(r.speed for r in runs)
            ratio = speed / statistics.median(r.speed for r in base)
            count = statistics.median(len(r.ids) for r in runs)
            passes = statistics.median(r.per_pass for r in runs)
            diversity = statistics.median(distinct(r.ids) for r in runs)
            verdict = ", ".join(dict.fromkeys(verdicts))
            print(f"| {name} | {Path(model).name} | {runs[0].device} | {mode} | "
                  f"{runs[0].block} | {count:g} | {speed:.1f} | "
                  f"{ratio:.2f} | {passes:.2f} | {diversity:.0f}% | {verdict} |", flush=True)


if __name__ == "__main__":
    main()
