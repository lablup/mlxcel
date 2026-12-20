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
"""Measure the M1/M2 few-row dense GEMV route against upstream dispatch.

Issue #3774. The Metal matmul overlay (#2587) runs a dense product of up to
`MLXCEL_DENSE_GEMV_ROWS` rows (default 2) as a batched GEMV on Apple GPU
generations 13 and 14. That cap was measured before ml-explore/mlx#4961 gave
few-row steel GEMM a 32x32 tile, and the branch runs first, so this decides
whether the cap still earns its keep.

Two subcommands:

  run        On an M1 or M2 host, boot each arm in ABBA order (default:
             `default 0 0 default`, where `default` leaves the variable unset)
             and, per arm, run `dense_matmul_batch_probe` once and the serving
             ladder (`bench_serving_concurrency.py`, B = 1,2,4, 512-token
             prompt, 128 new tokens, as in the 2026-11-01 M1 Ultra record)
             against `mlxcel-server --parallel 4` for each checkpoint. One
             discarded warm-up ladder precedes the measured ones on every boot.
  summarize  Read a run directory and print Markdown tables (median per arm)
             for the results document under docs/benchmark_results/.

Nothing is built here. Build first:

  cargo build --release --features metal,accelerate
  cargo build --release -p mlxcel-core --example dense_matmul_batch_probe --features metal,accelerate

Run on a quiet machine, once:

  INDEXER_RESUME_DEADLINE=7200 ./scripts/with_indexers_paused.sh \\
      python3 scripts/bench_dense_gemv_rows.py run
  python3 scripts/bench_dense_gemv_rows.py summarize bench-results/dense-gemv-rows/<stamp>

Quantized projections do not take the dense route, so the 4-bit checkpoint is
a control: it should not move between arms.
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ENV_VAR = "MLXCEL_DENSE_GEMV_ROWS"
DEFAULT_CAP = 2
DEFAULT_ARMS = "default 0 0 default"
DEFAULT_MODELS = ("models/llama-3.2-1b-instruct-bf16", "models/qwen3-4b-4bit")
LADDER_ARGS = ("--concurrency", "1,2,4", "--prompt-tokens", "512", "--max-tokens", "128")


# ---------------------------------------------------------------------------
# Parsing (pure, unit-tested)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeRow:
    dtype: str
    shape: str
    batch: int
    ms: float
    bitwise: bool


@dataclass(frozen=True)
class LadderRow:
    concurrency: int
    ok: int
    fail: int
    aggregate_tok_s: float


def parse_arm(token: str) -> str:
    """Validate one ARMS token: `default` or a non-negative integer cap."""
    if token == "default" or re.fullmatch(r"\d{1,3}", token):
        return token
    raise ValueError(f"invalid arm {token!r}: expected 'default' or a row cap such as 0 or 4")


def arm_env(arm: str, base: dict[str, str]) -> dict[str, str]:
    """The environment for one arm; `default` removes the variable."""
    env = {k: v for k, v in base.items() if k != ENV_VAR}
    if arm != "default":
        env[ENV_VAR] = arm
    return env


def is_gemv_route_chip(brand: str) -> bool:
    """True for the chips the route applies to: M1 and M2 (generations 13, 14)."""
    return re.search(r"\bApple M[12]\b", brand) is not None


def parse_probe(text: str) -> list[ProbeRow]:
    """Rows of `dense_matmul_batch_probe` output; other lines are ignored."""
    rows = []
    pattern = re.compile(
        r"^(\w+)\s+(\w+)\s+(\d+)\s+([\d.]+) ms\s+[\d.]+x bitwise=(true|false)$"
    )
    for line in text.splitlines():
        match = pattern.match(line.strip())
        if match:
            dt, shape, batch, ms, bitwise = match.groups()
            rows.append(ProbeRow(dt, shape, int(batch), float(ms), bitwise == "true"))
    return rows


def parse_ladder(text: str) -> list[LadderRow]:
    """The summary table of `bench_serving_concurrency.py`.

    Raises when the run recorded a request error or a level with failures, so
    a partial ladder is never averaged as if it were complete.
    """
    if "request error:" in text.lower() or "HARNESS-FAILED" in text:
        raise ValueError("ladder recorded a request error or harness failure")
    rows = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 7 or not all(f.isdigit() for f in fields[:3]):
            continue
        try:
            values = [float(f) for f in fields[3:]]
        except ValueError:
            continue
        conc, ok, fail = (int(f) for f in fields[:3])
        if fail or ok != conc:
            raise ValueError(f"concurrency {conc}: {ok} ok, {fail} failed")
        rows.append(LadderRow(conc, ok, fail, values[3]))
    if not rows:
        raise ValueError("no ladder table found")
    return rows


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _arm_of(path: Path) -> str:
    match = re.search(r"-arm-([0-9a-z]+)", path.name)
    if not match:
        raise ValueError(f"cannot read the arm from {path.name}")
    return match.group(1)


def _arm_order(arms) -> list[str]:
    return sorted(set(arms), key=lambda a: (a != "default", int(a) if a.isdigit() else -1))


def summarize(out: Path) -> str:
    """Markdown tables of median probe ms and median ladder tok/s per arm."""
    probe: dict[tuple[str, str, int], dict[str, list[float]]] = {}
    not_bitwise: list[str] = []
    for path in sorted(out.glob("*-probe.txt")):
        arm = _arm_of(path)
        for row in parse_probe(path.read_text()):
            probe.setdefault((row.dtype, row.shape, row.batch), {}).setdefault(arm, []).append(row.ms)
            if not row.bitwise:
                not_bitwise.append(f"{path.name}: {row.dtype} {row.shape} B={row.batch}")

    ladder: dict[tuple[str, int], dict[str, list[float]]] = {}
    skipped: list[str] = []
    for path in sorted(out.glob("*-ladder*.txt")):
        if "-warmup" in path.name:
            continue
        model = re.sub(r"^boot\d+-arm-[0-9a-z]+-|-ladder\d+\.txt$", "", path.name)
        arm = _arm_of(path)
        try:
            rows = parse_ladder(path.read_text())
        except ValueError as err:
            skipped.append(f"{path.name}: {err}")
            continue
        for row in rows:
            ladder.setdefault((model, row.concurrency), {}).setdefault(arm, []).append(row.aggregate_tok_s)

    arms = _arm_order(a for cells in list(probe.values()) + list(ladder.values()) for a in cells)
    label = {a: (f"unset ({DEFAULT_CAP})" if a == "default" else a) for a in arms}
    lines = []
    if probe:
        lines += [
            f"### `dense_matmul_batch_probe`, median ms per product, by `{ENV_VAR}`",
            "",
            "| dtype | shape | B | " + " | ".join(label[a] for a in arms) + " |",
            "|---|---|---:|" + "---:|" * len(arms),
        ]
        for (dt, shape, batch), cells in probe.items():
            values = [f"{statistics.median(cells[a]):.3f}" if a in cells else "" for a in arms]
            lines.append(f"| {dt} | {shape} | {batch} | " + " | ".join(values) + " |")
        lines.append("")
    if ladder:
        lines += [
            f"### Serving ladder, median aggregate tok/s, by `{ENV_VAR}`",
            "",
            "| checkpoint | B | " + " | ".join(label[a] for a in arms) + " |",
            "|---|---:|" + "---:|" * len(arms),
        ]
        for (model, conc), cells in sorted(ladder.items()):
            values = [
                f"{statistics.median(cells[a]):.1f} (n={len(cells[a])})" if a in cells else ""
                for a in arms
            ]
            lines.append(f"| {model} | {conc} | " + " | ".join(values) + " |")
        lines.append("")
    if not_bitwise:
        lines += ["Rows not bitwise equal to the same rows run one at a time:", ""]
        lines += [f"- {item}" for item in not_bitwise] + [""]
    if skipped:
        lines += ["Ladder files left out:", ""] + [f"- {item}" for item in skipped] + [""]
    if not lines:
        raise ValueError(f"no probe or ladder output in {out}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Run (macOS only)
# ---------------------------------------------------------------------------


def _sysctl(name: str) -> str:
    return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()


def _port_busy(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _wait_ready(proc: subprocess.Popen, port: int, timeout_s: float = 600) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("server exited during startup; see its log")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5):
                return
        except OSError:
            time.sleep(2)
    raise RuntimeError(f"server not ready after {timeout_s:.0f}s")


def _stop(proc: subprocess.Popen, grace_s: float = 60) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    time.sleep(5)  # let the port close and the GPU settle


def run(args: argparse.Namespace) -> int:
    arms = [parse_arm(t) for t in args.arms.split()]
    if sys.platform != "darwin":
        print("run needs macOS on Apple Silicon", file=sys.stderr)
        return 2
    brand = _sysctl("machdep.cpu.brand_string")
    if not is_gemv_route_chip(brand) and not args.any_chip:
        print(f"{brand!r} is not M1 or M2; the route only runs on GPU generations 13 and 14 "
              "(pass --any-chip to measure anyway)", file=sys.stderr)
        return 2
    if ENV_VAR in os.environ:
        print(f"this shell exports {ENV_VAR}={os.environ[ENV_VAR]}, which would collapse the arms; "
              "unset it and rerun", file=sys.stderr)
        return 2
    probe_bin = REPO / "target/release/examples/dense_matmul_batch_probe"
    server_bin = REPO / "target/release/mlxcel-server"
    missing = [str(p) for p in (probe_bin, server_bin) if not os.access(p, os.X_OK)]
    if missing:
        print("missing binaries (see the build commands in --help): " + ", ".join(missing), file=sys.stderr)
        return 2
    models = [Path(m) if Path(m).is_absolute() else REPO / m for m in (args.model or DEFAULT_MODELS)]
    absent = [str(m) for m in models if not m.is_dir()]
    if absent:
        print("checkpoints not found: " + ", ".join(absent), file=sys.stderr)
        return 2
    if _port_busy(args.port):
        print(f"something is already listening on port {args.port}; stop it or pass --port", file=sys.stderr)
        return 2

    out = Path(args.out) if args.out else REPO / "bench-results/dense-gemv-rows" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    memory_gb = int(_sysctl("hw.memsize") or 0) / 2**30
    (out / "env.txt").write_text("\n".join([
        f"date: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"host: {brand}, {memory_gb:.0f} GB",
        f"macos: {subprocess.run(['sw_vers', '-productVersion'], capture_output=True, text=True).stdout.strip()}",
        f"commit: {git('rev-parse', '--short', 'HEAD')} ({git('rev-parse', '--abbrev-ref', 'HEAD')})",
        f"arms: {' '.join(arms)}",
        f"models: {' '.join(str(m) for m in models)}",
        f"ladder: {' '.join(LADDER_ARGS)}, parallel 4, passes per boot: {args.passes} (+1 warm-up)",
        "inherited env: " + " ".join(sorted(f"{k}={v}" for k, v in os.environ.items() if k.startswith(("MLXCEL_", "MLX_")))),
        "",
    ]))

    failures = 0
    for boot, arm in enumerate(arms, 1):
        env = arm_env(arm, dict(os.environ))
        tag = f"boot{boot}-arm-{arm}"
        print(f"=== {tag}: {ENV_VAR}={'unset' if arm == 'default' else arm} ===", flush=True)
        with open(out / f"{tag}-probe.txt", "w") as log:
            if subprocess.run([str(probe_bin)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode:
                failures += 1
                print(f"  probe failed for {tag}", file=sys.stderr)
        for model in models:
            name = model.name
            with open(out / f"{tag}-{name}-server.log", "w") as log:
                proc = subprocess.Popen(
                    [str(server_bin), "-m", str(model), "--port", str(args.port), "--parallel", "4"],
                    env=env, stdout=log, stderr=subprocess.STDOUT,
                )
            try:
                _wait_ready(proc, args.port)
                for p in range(args.passes + 1):
                    suffix = "warmup" if p == 0 else str(p)
                    path = out / f"{tag}-{name}-ladder{suffix}.txt"
                    with open(path, "w") as log:
                        rc = subprocess.run(
                            [sys.executable, str(REPO / "scripts/bench_serving_concurrency.py"),
                             "--port", str(args.port), *LADDER_ARGS],
                            stdout=log, stderr=subprocess.STDOUT,
                        ).returncode
                    if rc:
                        with open(path, "a") as log:
                            log.write(f"HARNESS-FAILED rc={rc}\n")
                        failures += 1
            except RuntimeError as err:
                print(f"  {tag} {name}: {err}", file=sys.stderr)
                failures += 1
            finally:
                _stop(proc)
    print(f"results in {out}")
    if failures:
        print(f"WARNING: {failures} step(s) failed; the arms are not balanced", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="measure both arms on this Mac")
    run_p.add_argument("--arms", default=DEFAULT_ARMS, help=f"boot order (default: {DEFAULT_ARMS!r})")
    run_p.add_argument("--model", action="append", help="checkpoint directory; repeat for more "
                       f"(default: {', '.join(DEFAULT_MODELS)})")
    run_p.add_argument("--passes", type=int, default=2, help="measured ladders per boot (default: 2)")
    run_p.add_argument("--port", type=int, default=8117)
    run_p.add_argument("--out", help="output directory (default: bench-results/dense-gemv-rows/<stamp>)")
    run_p.add_argument("--any-chip", action="store_true", help="do not refuse a chip other than M1/M2")
    sum_p = sub.add_parser("summarize", help="print Markdown tables for a run directory")
    sum_p.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            return run(args)
        except ValueError as err:
            print(err, file=sys.stderr)
            return 2
    try:
        print(summarize(args.out))
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
