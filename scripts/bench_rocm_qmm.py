#!/usr/bin/env python3
"""Paired ROCm QMM measurements. See docs/notes/rocm-qmm-sweep.md."""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from statistics import median

# N, K for bf16 inputs and transposed packed weights. Identical K/V and
# gate/up layouts share a fixture. Gemma uses different local/global heads.
SHAPES = {
    "qwen3-8b.q": (4096, 4096),
    "qwen3-8b.kv": (1024, 4096),
    "qwen3-8b.o": (4096, 4096),
    "qwen3-8b.gate_up": (12288, 4096),
    "qwen3-8b.down": (4096, 12288),
    "qwen3-8b.head": (151936, 4096),
    "gemma4-31b.q": (8192, 5376),
    "gemma4-31b.kv": (4096, 5376),
    "gemma4-31b.o": (5376, 8192),
    "gemma4-31b.global_q": (16384, 5376),
    "gemma4-31b.global_kv": (2048, 5376),
    "gemma4-31b.global_o": (5376, 16384),
    "gemma4-31b.gate_up": (21504, 5376),
    "gemma4-31b.down": (5376, 21504),
    "gemma4-31b.head": (262144, 5376),
    "odd": (129, 384),
    "invalid": (127, 129),
}
LAYOUTS = {
    "affine32": ("affine", 32),
    "affine64": ("affine", 64),
    "affine128": ("affine", 128),
    "nvfp4": ("nvfp4", 16),
    "mxfp4": ("mxfp4", 32),
}
ARMS = {
    "auto": {},
    "qmv": {"MLX_ROCM_WMMA_QMM": "0", "MLX_ROCM_QMM_DEQUANT_GEMM": "0"},
    "wmma": {"MLX_ROCM_WMMA_QMM": "1"},
    "gemm": {
        "MLX_ROCM_WMMA_QMM": "0",
        "MLX_ROCM_QMM_DEQUANT_GEMM": "1",
        "MLX_ROCM_QMM_DEQUANT_M_THRESHOLD": "1",
    },
}


def supported(layout, arm, m, n, k):
    if k % LAYOUTS[layout][1]:
        return False
    if arm == "wmma":
        return layout == "affine64" and m > 1 and n % 16 == 0
    return arm != "gemm" or layout != "mxfp4"


def trace_stats(kernels):
    # One warmup and one sampled dispatch. Limit setup attribution by
    # starting at the final QMM or dequantization kernel.
    for i in reversed(range(len(kernels))):
        name = kernels[i]["Kernel_Name"].lower()
        if "dequantize" in name:
            route = (
                "gemm"
                if any(
                    re.search("cijk|gemm", row["Kernel_Name"], re.IGNORECASE)
                    for row in kernels[i + 1 :]
                )
                else "unknown"
            )
        elif "qmm_wmma" in name:
            route = "wmma"
        elif "qmv" in name:
            route = "qmv"
        else:
            continue
        tail = kernels[i:]
        return {
            "observed": route,
            "kernels": [r["Kernel_Name"].split("<")[0] for r in tail],
            "scratch_bytes": max(int(r["Scratch_Size"]) for r in tail),
            "copy_kernels": sum("copy" in r["Kernel_Name"] for r in tail),
            "dequant_ns": sum(
                int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
                for r in tail
                if "dequantize" in r["Kernel_Name"]
            ),
        }
    return {"observed": "unknown"}


def profile(binary, m, env):
    if not shutil.which("rocprofv3"):
        return {"observed": "no profiler"}
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "rocprofv3",
            "--kernel-trace",
            "-f",
            "csv",
            "-d",
            tmp,
            "-o",
            "qmm",
            "--",
            binary,
            str(m),
            "1",
            "1",
        ]
        try:
            subprocess.run(cmd, cwd=tmp, env=env, check=True, stdout=subprocess.DEVNULL)
            with (Path(tmp) / "qmm_kernel_trace.csv").open() as f:
                return trace_stats(list(csv.DictReader(f)))
        except (
            OSError,
            subprocess.CalledProcessError,
            csv.Error,
            KeyError,
            ValueError,
        ) as exc:
            # Keep the paired samples if the separately injected profiler fails.
            return {"observed": "unknown", "profile_error": str(exc)}


def sample(binary, m, t, env):
    out = subprocess.check_output(
        [binary, str(m), str(t), "1"],
        text=True,
        env=dict(env, CHECK="1", QMM_REPORT="1"),
    )
    report = json.loads(
        next(
            line.removeprefix("QMM_REPORT ")
            for line in out.splitlines()
            if line.startswith("QMM_REPORT ")
        )
    )
    err, ref = re.search(r"max \|err\| (\S+) of max \|ref\| (\S+)", out).groups()
    us = next(
        float(line.split()[4])
        for line in out.splitlines()
        if line.startswith("custom") and "rows" not in line
    )
    return dict(report, max_err=float(err), max_ref=float(ref), us=us)


def sweep(args, m, metadata):
    n, k = SHAPES[args.shape]
    mode, group = LAYOUTS[args.layout]
    env = dict(
        os.environ,
        MODE=mode,
        GROUP_SIZE=str(group),
        SHAPE=f"{n},{k}",
        QMM_REPEAT_ROW=str(int(args.repeat_row)),
        MLX_USE_HIP_GRAPHS="0",
    )
    for key in ["CHECK", "QMM_REPORT", *(key for arm in ARMS.values() for key in arm)]:
        env.pop(key, None)
    arms = [a for a in args.arms if supported(args.layout, a, m, n, k)]
    samples = {a: [] for a in arms}
    for i in range(args.pairs):
        for arm in arms[::-1] if i % 2 else arms:
            samples[arm].append(
                sample(args.binary, m, args.iterations, env | ARMS[arm])
            )
    for arm in args.arms:
        row = dict(
            shape=args.shape,
            layout=args.layout,
            m=m,
            n=n,
            k=k,
            dtype="bf16",
            requested=arm,
            **metadata,
            repeat_row=args.repeat_row,
            t=args.iterations,
            settings={
                key: val
                for key, val in (env | ARMS[arm]).items()
                if key.startswith(
                    ("MLX_ROCM_QMM_", "MLX_ROCM_WMMA_QMM", "MLXCEL_AUTOTUNE")
                )
            },
        )
        if arm not in arms:
            yield dict(row, status="unsupported")
            continue
        trace = (
            profile(args.binary, m, env | ARMS[arm])
            if args.trace
            else {"observed": "untraced"}
        )
        us = [s["us"] for s in samples[arm]]
        status = "measured"
        if trace["observed"] not in ARMS:
            status = "unverified"
        elif arm != "auto" and arm != trace["observed"]:
            status = "fallback"
        yield dict(
            row,
            **trace,
            status=status,
            samples=samples[arm],
            median_us=median(us),
            min_us=min(us),
            max_us=max(us),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--shape", choices=SHAPES, default="qwen3-8b.kv")
    p.add_argument("--layout", choices=LAYOUTS, default="affine64")
    p.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    p.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 8, 9, 16, 32, 64, 128, 512],
    )
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--iterations", type=int, default=64)
    p.add_argument("--repeat-row", action="store_true")
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    if min(args.pairs, args.iterations, *args.rows) < 1 or len(set(args.arms)) != len(
        args.arms
    ):
        p.error("require positive counts and distinct arms")
    args.binary = args.binary.resolve(strict=True)
    arch = subprocess.check_output(["rocm_agent_enumerator"], text=True).split()
    linked = subprocess.check_output(["ldd", args.binary], text=True)
    metadata = {
        "arch": arch,
        "hip_version": subprocess.check_output(["hipconfig", "-v"], text=True).strip(),
        "linked_blas": [
            line.strip() for line in linked.splitlines() if "blas" in line.lower()
        ],
    }
    for m in args.rows:
        for row in sweep(args, m, metadata):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
