#!/usr/bin/env python3
"""Record the MLX eager RWKV7 greedy continuation as an XLA oracle (issue #3355).

The HF remote code (`modeling_rwkv7.py`) routes its time mix through `fla`
Triton kernels, which cannot run on CPU, so the whole-model reference for the
OpenXLA token-exact gate is mlxcel's own MLX eager model (`src/models/rwkv7.rs`),
as the issue's "User decisions" section permits. This script runs the production
CLI with the MLX backend at temperature 0 and writes the result in the
`oracle_continuation.py` JSON format `xla_oracle_check` and `xla_batch_bench`
consume unchanged.

Run on a host with an MLX build (a plain build without a GPU feature runs MLX on
the CPU). The checkpoint must be float32 or its tensors read as f32, because the
XLA path widens bf16 to f32 at load; pass `--model` at a checkpoint whose tensors
are already f32 (an exact bf16 -> f32 widening) to compare like with like.

Usage:
    python spike/openxla/rwkv7_mlx_oracle.py \\
        --model models/hf/rwkv7-0.1b-f32 --bin target/release/mlxcel \\
        --prompt "The capital of France is" --max-new 40 --out oracle.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def token_line(stderr: str, label: str) -> list[int]:
    matches = re.findall(r"\[" + re.escape(label) + r" \((\d+)\): ([0-9 ]*)\]", stderr)
    if len(matches) != 1:
        raise SystemExit(f"expected exactly one prompt/token ids line for {label!r}: {stderr}")
    count, body = matches[0]
    ids = [int(x) for x in body.split()]
    if len(ids) != int(count):
        raise SystemExit(f"{label}: count {count} != {len(ids)} ids")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bin", type=Path, required=True, help="the mlxcel binary")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new", type=int, default=40)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    env = os.environ.copy()
    env.update(
        MLXCEL_PRINT_TOKEN_IDS="1",
        MLXCEL_BACKEND="mlx",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "8"),
    )
    command = [
        str(args.bin),
        "generate",
        "-m",
        str(args.model),
        "-p",
        args.prompt,
        "-n",
        str(args.max_new),
        "--temp",
        "0",
        "--no-chat-template",
    ]
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    sys.stderr.write(result.stderr)
    if result.returncode != 0:
        raise SystemExit(f"mlxcel generate exited {result.returncode}")
    prompt_ids = token_line(result.stderr, "prompt ids")
    token_ids = token_line(result.stderr, "token ids")
    oracle = {
        "prompt_text": args.prompt,
        "prompt_ids": prompt_ids,
        "ref_token_ids": token_ids,
    }
    args.out.write_text(json.dumps(oracle) + "\n")
    print(f"wrote {args.out}: {len(prompt_ids)} prompt ids, {len(token_ids)} oracle ids")


if __name__ == "__main__":
    main()
