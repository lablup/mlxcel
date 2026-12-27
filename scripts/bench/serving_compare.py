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

"""Serving comparison of mlxcel-server against vLLM and SGLang (issue #3663).

One command reproduces the cross-engine serving table that CUDA performance
PRs report. For every engine the driver starts the server from a per-engine
command template (or uses an already-running one with ``--external``), waits
for its health endpoint, runs every (shape, concurrency) cell with the
``vllm bench serve`` client, and stops the server. The same third-party client
drives every engine, so the client is never a variable.

Per cell: one warmup run (``--num-prompts`` equal to the concurrency,
discarded), then the measured run with 16 prompts at c=1 and ``4 * c``
otherwise, random dataset, ``--ignore-eos``, OpenAI chat endpoint, and a per-cell
seed derived from ``--seed`` that is identical for every engine. Outputs: the raw client JSON per cell under
``--out-dir``, a Markdown table on stdout, and one CSV row per comparable cell
appended to ``--csv``.

A cell whose run is not what it claims prints ``NOT COMPARABLE: <reason>`` and
writes no CSV row: any failed request, fewer output tokens than
``num_prompts * output_len`` (an EOS leaked through ``--ignore-eos``), or, for
mlxcel, a ``/metrics`` scrape around the cell that shows no decode steps.

The driver is standard library only. ``scripts/bench/serving_compare.md`` has
the venv setup for the client and the other engines.

Examples::

    # Print every server and client command without launching anything.
    python3 scripts/bench/serving_compare.py --dry-run \\
        --engine mlxcel --engine vllm --engine sglang \\
        --model nvidia/Gemma-4-31B-IT-NVFP4

    # The epic #3671 comparison, on hosts with gpu-lock wrapped in it.
    gpu-lock run --tag serving-compare -- python3 scripts/bench/serving_compare.py \\
        --engine mlxcel --engine vllm --engine sglang \\
        --model nvidia/Gemma-4-31B-IT-NVFP4 --concurrency 1,8,32 --shapes 512x128

    # Benchmark a server the operator started (for example under nsys).
    python3 scripts/bench/serving_compare.py --engine mlxcel \\
        --external http://127.0.0.1:8080 --model models/gemma-4-31b-it-nvfp4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import datetime as dt
import http.client
import json
import math
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from bench_serving_metrics import BATCH_METRICS, batch_delta, parse_metrics  # noqa: E402

ENGINES = ("mlxcel", "vllm", "sglang")
HEALTH_PATHS = {"mlxcel": "/health", "vllm": "/health", "sglang": "/v1/models"}
DEFAULT_CONCURRENCY = "1,8,32"
DEFAULT_SHAPES = "512x128,8192x128"
STOP_GRACE_S = 30.0

CSV_COLUMNS = (
    "run_id",
    "date",
    "engine",
    "engine_version",
    "git_sha",
    "gpu",
    "model",
    "input_len",
    "output_len",
    "concurrency",
    "num_prompts",
    "mean_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "p99_tpot_ms",
    "mean_itl_ms",
    "output_tok_s",
    "request_tok_s",
    "server_args",
)


class EngineError(RuntimeError):
    """An engine could not be benchmarked; the driver moves to the next one."""


@dataclass(frozen=True)
class Shape:
    input_len: int
    output_len: int

    @property
    def label(self) -> str:
        return f"{self.input_len}x{self.output_len}"


@dataclass
class CellResult:
    engine: str
    shape: Shape
    concurrency: int
    num_prompts: int
    status: str  # "ok", "not-comparable", "failed"
    reason: str = ""
    metrics: dict = field(default_factory=dict)
    result_path: Path | None = None


# --- argument parsing -------------------------------------------------------


def parse_concurrency(text: str) -> list[int]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value < 1:
            raise argparse.ArgumentTypeError(f"concurrency must be >= 1, got {value}")
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("empty concurrency list")
    return values


def parse_shapes(text: str) -> list[Shape]:
    shapes = []
    for part in text.split(","):
        part = part.strip().lower()
        if not part:
            continue
        inp, sep, out = part.partition("x")
        if not sep:
            raise argparse.ArgumentTypeError(f"shape {part!r} is not INPUTxOUTPUT")
        shape = Shape(int(inp), int(out))
        if shape.input_len < 1 or shape.output_len < 1:
            raise argparse.ArgumentTypeError(f"shape {part!r} needs positive lengths")
        shapes.append(shape)
    if not shapes:
        raise argparse.ArgumentTypeError("empty shape list")
    return shapes


def measured_prompts(concurrency: int) -> int:
    """16 prompts at c=1, four waves of the concurrency otherwise."""
    return 16 if concurrency == 1 else 4 * concurrency


# --- commands ---------------------------------------------------------------


def venv_bin(venv: str, name: str) -> str:
    return str(Path(os.path.expanduser(venv)) / "bin" / name)


MLXCEL_PARALLEL = 32
MLXCEL_CTX_SIZE = 65536
TEMPLATE_HEADROOM = 256


def mlxcel_slots(extra: list[str]) -> int:
    """How many slots split ``--ctx-size``: the operator's batch size or parallelism, else 32."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--parallel", type=int, default=MLXCEL_PARALLEL)
    parser.add_argument("--max-batch-size", type=int)
    given, _ = parser.parse_known_args(extra)
    slots = given.parallel if given.max_batch_size is None else given.max_batch_size
    return slots if slots > 0 else MLXCEL_PARALLEL  # --parallel -1 lets the server choose


def mlxcel_ctx_size(shapes: list[Shape], slots: int = MLXCEL_PARALLEL) -> int:
    """``--ctx-size`` for mlxcel-server: 65536 (the epic's setting) unless a shape needs more.

    An explicit ``--parallel N`` splits ``--ctx-size`` into N per-slot windows,
    so each slot holds ``ctx / N`` tokens (2048 at the default). A shape fits
    when input + output + template headroom is within one slot; the 8192x128
    long-prompt shape gets per-slot windows of the next power of two.
    """
    need = max(s.input_len + s.output_len for s in shapes) + TEMPLATE_HEADROOM
    if need * slots <= MLXCEL_CTX_SIZE:
        return MLXCEL_CTX_SIZE
    per_slot = 1
    while per_slot < need:
        per_slot *= 2
    return per_slot * slots


def vllm_max_model_len(shapes: list[Shape]) -> int:
    """``--max-model-len`` for vLLM: 8192 (the epic's setting) unless a shape needs more.

    The chat template adds a few dozen tokens around the random prompt, so a
    shape fits when input + output + 256 is within the window. The 8192x128
    long-prompt shape does not fit 8192 and gets the next power of two.
    """
    need = max(s.input_len + s.output_len for s in shapes) + TEMPLATE_HEADROOM
    length = 8192
    while length < need:
        length *= 2
    return length


def server_command(engine: str, args: argparse.Namespace, port: int) -> list[str]:
    """The launch command for one engine, with the operator's extra args appended."""
    if engine == "mlxcel":
        slots = mlxcel_slots(shlex.split(args.mlxcel_args or ""))
        cmd = [
            args.mlxcel_bin,
            "-m",
            args.model,
            "--parallel",
            str(MLXCEL_PARALLEL),
            "--ctx-size",
            str(mlxcel_ctx_size(args.shapes, slots)),
            "--metrics",
            "--host",
            args.host,
            "--port",
            str(port),
        ]
        extra = args.mlxcel_args
    elif engine == "vllm":
        cmd = [
            venv_bin(args.vllm_venv, "vllm"),
            "serve",
            args.model,
            "--quantization",
            "modelopt",
            "--max-model-len",
            str(vllm_max_model_len(args.shapes)),
            "--gpu-memory-utilization",
            "0.85",
            "--host",
            args.host,
            "--port",
            str(port),
        ]
        extra = args.vllm_args
    elif engine == "sglang":
        cmd = [
            venv_bin(args.sglang_venv, "python"),
            "-m",
            "sglang.launch_server",
            "--model-path",
            args.model,
            "--quantization",
            "modelopt_fp4",
            "--host",
            args.host,
            "--port",
            str(port),
        ]
        extra = args.sglang_args
    else:  # pragma: no cover - argparse restricts the choices
        raise ValueError(engine)
    return override_flags(cmd, shlex.split(extra or ""))


def override_flags(template: list[str], extra: list[str]) -> list[str]:
    """Append ``extra`` to ``template``, dropping template flags that ``extra`` sets again.

    mlxcel-server (clap) rejects a value flag given twice, so
    ``--mlxcel-args='--ctx-size 131072'`` has to replace the template's
    ``--ctx-size`` rather than repeat it. ``--host`` and ``--port`` stay owned
    by the driver, which probes them; set them with the driver's own options.
    """
    given = {tok.split("=", 1)[0] for tok in extra if tok.startswith("--")}
    owned = given & {"--host", "--port"}
    if owned:
        raise SystemExit(
            f"set {' and '.join(sorted(owned))} with the driver's own option, not in *-args"
        )
    out: list[str] = []
    i = 0
    while i < len(template):
        tok = template[i]
        if tok.startswith("--") and tok in given:
            has_value = i + 1 < len(template) and not template[i + 1].startswith("--")
            i += 2 if has_value else 1
            continue
        out.append(tok)
        i += 1
    return out + extra


def version_command(engine: str, args: argparse.Namespace) -> list[str]:
    if engine == "mlxcel":
        return [args.mlxcel_bin, "--version"]
    if engine == "vllm":
        return [venv_bin(args.vllm_venv, "vllm"), "--version"]
    return [
        venv_bin(args.sglang_venv, "python"),
        "-c",
        "import sglang; print(sglang.__version__)",
    ]


def client_binary(args: argparse.Namespace) -> str:
    return args.client or venv_bin(args.vllm_venv, "vllm")


def cell_seed(base_seed: int, shape: Shape, concurrency: int, warmup: bool) -> int:
    """Client seed for one cell, identical for every engine.

    ``vllm bench serve``'s random dataset draws its prompts in order from the
    seed alone, and the server stays up between cells. One seed for every
    cell would make each cell's prompts a prefix of the next larger cell's
    (c=1's 16 are the first 16 of c=8's 32) and give each long-shape prompt
    the same leading tokens as the short-shape prompt at its index, so prefix
    caches would serve repeats. Every (shape, concurrency) cell therefore
    gets its own seed, derived only from the base seed and the cell, and the
    warmup takes the next one so no measured prompt is sent ahead of time.
    """
    key = f"{shape.input_len}x{shape.output_len}@{concurrency}".encode()
    cell_id = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") >> 2
    return base_seed + 2 * cell_id + (1 if warmup else 0)


def client_command(
    args: argparse.Namespace,
    base_url: str,
    shape: Shape,
    concurrency: int,
    num_prompts: int,
    result_dir: Path | None,
    result_filename: str | None,
) -> list[str]:
    """A ``vllm bench serve`` invocation; ``result_dir=None`` is the warmup.

    The seed is per cell and per warmup (see ``cell_seed``) so no prompt is
    repeated against the same server; it is the same for every engine.
    """
    seed = cell_seed(args.seed, shape, concurrency, warmup=result_dir is None)
    cmd = [
        client_binary(args),
        "bench",
        "serve",
        "--backend",
        "openai-chat",
        "--base-url",
        base_url,
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        args.model,
        "--dataset-name",
        "random",
        "--random-input-len",
        str(shape.input_len),
        "--random-output-len",
        str(shape.output_len),
        "--num-prompts",
        str(num_prompts),
        "--max-concurrency",
        str(concurrency),
        "--ignore-eos",
        "--seed",
        str(seed),
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,99",
    ]
    if args.tokenizer:
        cmd += ["--tokenizer", args.tokenizer]
    if result_dir is not None:
        cmd += ["--save-result", "--result-dir", str(result_dir)]
        if result_filename:
            cmd += ["--result-filename", result_filename]
    return cmd + shlex.split(args.client_args or "")


# --- attribution guard ------------------------------------------------------


def comparability_reason(
    result: dict,
    num_prompts: int,
    output_len: int,
    decode_steps: float | None = None,
    require_decode_steps: bool = False,
) -> str | None:
    """Why a cell's client result cannot be reported, or ``None`` when it can.

    ``result`` is the JSON ``vllm bench serve --save-result`` wrote.
    ``decode_steps`` is the mlxcel ``/metrics`` decode-step delta around the
    measured run (``None`` if either counter sample was unavailable or invalid);
    ``require_decode_steps`` is set for mlxcel only, where a cell that ran no
    decode step did not measure the decode path it claims to.
    """
    completed = int(result.get("completed", 0) or 0)
    failed = result.get("failed")
    if failed is None:
        failed = max(num_prompts - completed, 0)
    failed = int(failed)
    errors = [e for e in result.get("errors", []) or [] if e]
    if failed > 0 or completed < num_prompts:
        detail = f"; first error: {str(errors[0])[:200]}" if errors else ""
        return f"{max(failed, num_prompts - completed)} of {num_prompts} requests failed{detail}"
    if errors:
        return f"{len(errors)} request(s) reported an error: {str(errors[0])[:200]}"

    expected = num_prompts * output_len
    total_out = int(result.get("total_output_tokens", 0) or 0)
    if total_out < expected:
        return (
            f"{total_out} output tokens < {num_prompts} prompts x {output_len} = {expected} "
            "(an EOS ended a request early; --ignore-eos was not honoured)"
        )

    if require_decode_steps:
        if decode_steps is None or not math.isfinite(decode_steps):
            return "/metrics decode-step counter is unavailable or invalid"
        if decode_steps < 0:
            return "/metrics decode-step counter decreased across the cell"
        if decode_steps == 0:
            return "/metrics shows no decode steps across the cell"
    return None


# --- server lifecycle -------------------------------------------------------


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((host, port)) == 0


def http_get(host: str, port: int, path: str, timeout: float = 5.0) -> tuple[int, str]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def tail(path: Path, lines: int = 20) -> str:
    try:
        text = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(text[-lines:])


def wait_healthy(
    engine: str,
    host: str,
    port: int,
    timeout_s: float,
    proc: subprocess.Popen | None,
    log_path: Path | None,
) -> None:
    path = HEALTH_PATHS[engine]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            log_tail = tail(log_path) if log_path else ""
            raise EngineError(
                f"{engine} server exited with code {proc.returncode} before it became healthy"
                + (f"; log tail:\n{log_tail}" if log_tail else "")
            )
        try:
            status, _ = http_get(host, port, path, timeout=5.0)
            if status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(2.0)
    raise EngineError(
        f"{engine} server was not healthy at http://{host}:{port}{path} within {timeout_s:.0f} s"
    )


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop_server(proc: subprocess.Popen, grace_s: float = STOP_GRACE_S) -> None:
    """Stop the server's whole process group: SIGTERM, then SIGKILL after the grace period.

    The server runs in its own session (``start_new_session=True``), so its
    pid is the process group id. vLLM and SGLang keep GPU-holding children in
    that group, which can outlive the leader, so the group is polled rather
    than the leader. SIGINT and SIGTERM are ignored while stopping, so a
    second Ctrl-C or a supervisor's SIGTERM cannot skip the SIGKILL and leave
    a server holding the GPU after the driver exits.
    """
    pgid = proc.pid
    previous = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous[sig] = signal.signal(sig, signal.SIG_IGN)
        except ValueError:  # not the main thread
            pass
    try:
        for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, grace_s)):
            if not group_alive(pgid):
                break
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                proc.poll()  # reap the leader so the group can empty
                if not group_alive(pgid):
                    break
                time.sleep(0.2)
        proc.poll()
        if group_alive(pgid):
            print(f"  warning: process group {pgid} survived SIGKILL", flush=True)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def engine_version(engine: str, args: argparse.Namespace) -> str:
    try:
        out = subprocess.run(
            version_command(engine, args),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    lines = [ln.strip() for ln in (out.stdout or out.stderr).splitlines() if ln.strip()]
    if out.returncode != 0 or not lines:
        return "unknown"
    version = lines[-1]
    # `mlxcel-server --version` prints "mlxcel-server 0.9.0"; keep the number.
    if engine == "mlxcel" and " " in version:
        version = version.rsplit(" ", 1)[1]
    return version


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return out.stdout.strip() or "unknown"


def gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    names = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    return names[0] if names else "unknown"


def scrape_decode_steps(host: str, port: int) -> dict[str, float] | None:
    try:
        status, body = http_get(host, port, "/metrics", timeout=10.0)
    except (OSError, http.client.HTTPException):
        return None
    if status != 200:
        return None
    metrics = parse_metrics(body, BATCH_METRICS)
    # batch_delta treats a missing sample as zero; attribution needs both samples.
    steps = metrics.get("mlxcel_batch_decode_steps_total")
    if steps is None or not math.isfinite(steps) or steps < 0:
        return None
    return metrics


# --- cells ------------------------------------------------------------------


def run_client(cmd: list[str], timeout_s: float, log_path: Path) -> int:
    with log_path.open("a") as log:
        log.write(f"$ {shlex.join(cmd)}\n")
        log.flush()
        try:
            proc = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s, check=False
            )
        except subprocess.TimeoutExpired:
            log.write(f"client timed out after {timeout_s:.0f} s\n")
            return -1
    return proc.returncode


def run_cell(
    args: argparse.Namespace,
    engine: str,
    host: str,
    port: int,
    shape: Shape,
    concurrency: int,
    out_dir: Path,
) -> CellResult:
    base_url = f"http://{host}:{port}"
    num_prompts = measured_prompts(concurrency)
    cell = CellResult(engine, shape, concurrency, num_prompts, status="failed")
    log_path = out_dir / f"{engine}_client.log"
    tag = f"{engine} {shape.label} c={concurrency}"

    warmup = client_command(args, base_url, shape, concurrency, concurrency, None, None)
    rc = run_client(warmup, args.cell_timeout, log_path)
    if rc != 0:
        cell.reason = f"warmup client exited with {rc} (see {log_path})"
        return cell

    before = scrape_decode_steps(host, port) if engine == "mlxcel" else None
    filename = f"{engine}_{shape.label}_c{concurrency}.json"
    measured = client_command(
        args, base_url, shape, concurrency, num_prompts, out_dir, filename
    )
    rc = run_client(measured, args.cell_timeout, log_path)
    after = scrape_decode_steps(host, port) if engine == "mlxcel" else None
    if rc != 0:
        cell.reason = f"client exited with {rc} (see {log_path})"
        return cell

    result_path = out_dir / filename
    try:
        result = json.loads(result_path.read_text())
    except (OSError, ValueError) as exc:
        cell.reason = f"client wrote no readable result JSON at {result_path}: {exc}"
        return cell
    cell.result_path = result_path

    decode_steps = None
    if before is not None and after is not None:
        delta = batch_delta(before, after)
        decode_steps = delta.decode_steps if delta is not None else None
    reason = comparability_reason(
        result,
        num_prompts,
        shape.output_len,
        decode_steps=decode_steps,
        require_decode_steps=engine == "mlxcel",
    )
    cell.metrics = result
    if reason:
        cell.status = "not-comparable"
        cell.reason = reason
        print(f"  {tag}: NOT COMPARABLE: {reason}", flush=True)
        return cell
    cell.status = "ok"
    print(
        f"  {tag}: TPOT {result.get('mean_tpot_ms', 0):.2f} ms, "
        f"TTFT {result.get('mean_ttft_ms', 0):.1f} ms, "
        f"output {result.get('output_throughput', 0):.1f} tok/s",
        flush=True,
    )
    return cell


def portable_command(text: str) -> str:
    """``server_args`` without this machine's paths: repo-relative, then ``~``."""
    text = text.replace(str(REPO_ROOT) + os.sep, "")
    home = os.path.expanduser("~")
    if home and home != "~":
        text = text.replace(home + os.sep, "~" + os.sep)
    return text


def csv_row(
    cell: CellResult,
    run_id: str,
    date: str,
    version: str,
    sha: str,
    gpu: str,
    model: str,
    server_args: str,
) -> dict[str, str]:
    m = cell.metrics

    def num(key: str) -> str:
        value = m.get(key)
        return "" if value is None else f"{float(value):.4f}"

    return {
        "run_id": run_id,
        "date": date,
        "engine": cell.engine,
        "engine_version": version,
        "git_sha": sha,
        "gpu": gpu,
        "model": model,
        "input_len": str(cell.shape.input_len),
        "output_len": str(cell.shape.output_len),
        "concurrency": str(cell.concurrency),
        "num_prompts": str(cell.num_prompts),
        "mean_ttft_ms": num("mean_ttft_ms"),
        "p99_ttft_ms": num("p99_ttft_ms"),
        "mean_tpot_ms": num("mean_tpot_ms"),
        "p99_tpot_ms": num("p99_tpot_ms"),
        "mean_itl_ms": num("mean_itl_ms"),
        "output_tok_s": num("output_throughput"),
        "request_tok_s": num("request_throughput"),
        "server_args": portable_command(server_args),
    }


def append_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


# --- table ------------------------------------------------------------------


def table_columns(concurrency: list[int]) -> list[tuple[str, int, str]]:
    """Summary columns: (header, concurrency, result key).

    With the default ladder 1,8,32 this is the epic's layout: TPOT c=1,
    TTFT c=1, output tok/s c=8, output tok/s c=32, TPOT c=32.
    """
    cols: list[tuple[str, int, str]] = []
    if 1 in concurrency:
        cols += [("TPOT c=1", 1, "mean_tpot_ms"), ("TTFT c=1", 1, "mean_ttft_ms")]
    multi = [c for c in concurrency if c > 1]
    for c in multi:
        cols.append((f"output tok/s c={c}", c, "output_throughput"))
    if multi:
        top = max(multi)
        cols.append((f"TPOT c={top}", top, "mean_tpot_ms"))
    return cols


def format_value(key: str, value: float) -> str:
    if key == "output_throughput":
        return f"{value:.1f}"
    if key == "mean_ttft_ms":
        return f"{value:.1f} ms"
    return f"{value:.2f} ms"


def render_table(
    cells: list[CellResult],
    engines: list[str],
    labels: dict[str, str],
    shape: Shape,
    concurrency: list[int],
) -> str:
    cols = table_columns(concurrency)
    lines = [
        "| Engine | " + " | ".join(h for h, _, _ in cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    by_key = {(c.engine, c.concurrency): c for c in cells if c.shape == shape}
    for engine in engines:
        row = [labels.get(engine, engine)]
        for _, conc, key in cols:
            cell = by_key.get((engine, conc))
            if cell is None:
                row.append("not run")
            elif cell.status == "not-comparable":
                row.append("NOT COMPARABLE")
            elif cell.status != "ok":
                row.append("failed")
            else:
                row.append(format_value(key, float(cell.metrics.get(key, 0.0))))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


# --- main -------------------------------------------------------------------


def parse_external(url: str) -> tuple[str, int]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "") or not parsed.hostname:
        raise SystemExit(f"--external needs an http://HOST:PORT URL, got {url!r}")
    return parsed.hostname, parsed.port or 80


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Values of the *-args options start with '--', so pass them with '=': "
            "--mlxcel-args='--max-batch-prefill 4'."
        ),
    )
    p.add_argument("--engine", action="append", choices=ENGINES, required=True,
                   help="engine to benchmark; repeat for several (run in the given order)")
    p.add_argument("--model", required=True,
                   help="checkpoint path or HF id, passed to the server and the client")
    p.add_argument("--tokenizer", default=None,
                   help="tokenizer for the client when --model is not loadable by it")
    p.add_argument("--concurrency", type=parse_concurrency,
                   default=parse_concurrency(DEFAULT_CONCURRENCY),
                   help=f"comma-separated concurrency ladder (default {DEFAULT_CONCURRENCY})")
    p.add_argument("--shapes", type=parse_shapes, default=parse_shapes(DEFAULT_SHAPES),
                   help=f"comma-separated INPUTxOUTPUT token shapes (default {DEFAULT_SHAPES})")
    p.add_argument("--seed", type=int, default=0, help="client seed, same for every engine")
    p.add_argument("--host", default="127.0.0.1", help="host the launched servers listen on")
    p.add_argument("--port", type=int, default=8000, help="port for launched servers")
    p.add_argument("--external", default=None, metavar="URL",
                   help="benchmark an already-running server instead of launching one "
                        "(one --engine only; an mlxcel server needs --metrics for the guard)")
    p.add_argument("--mlxcel-bin", default=str(REPO_ROOT / "target/release/mlxcel-server"))
    p.add_argument("--vllm-venv", default="~/venvs/vllm",
                   help="venv holding vLLM; its `vllm` is also the default client")
    p.add_argument("--sglang-venv", default="~/venvs/sglang")
    p.add_argument("--mlxcel-args", default="", help="extra mlxcel-server args (appended)")
    p.add_argument("--vllm-args", default="", help="extra `vllm serve` args (appended)")
    p.add_argument("--sglang-args", default="", help="extra sglang.launch_server args (appended)")
    p.add_argument("--client", default=None,
                   help="path to the `vllm` executable used as the client "
                        "(default: VLLM_VENV/bin/vllm)")
    p.add_argument("--client-args", default="", help="extra `vllm bench serve` args (appended)")
    p.add_argument("--startup-timeout", type=float, default=900.0,
                   help="seconds to wait for a launched server's health endpoint")
    p.add_argument("--cell-timeout", type=float, default=3600.0,
                   help="seconds one client run may take before the cell fails")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="raw result directory (default bench_results/serving/<UTC timestamp>/)")
    p.add_argument("--csv", type=Path,
                   default=REPO_ROOT / "docs/benchmark_results/serving_compare.csv",
                   help="CSV the comparable rows are appended to")
    p.add_argument("--dry-run", action="store_true",
                   help="print the server and client commands and exit without launching")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    engines: list[str] = list(dict.fromkeys(args.engine))
    if args.external and len(engines) != 1:
        raise SystemExit("--external benchmarks one running server: pass exactly one --engine")

    now = dt.datetime.now(dt.timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out_dir or (REPO_ROOT / "bench_results" / "serving" / run_id)

    if args.external:
        host, port = parse_external(args.external)
    else:
        host, port = args.host, args.port

    if args.dry_run:
        print(f"# out-dir: {out_dir}")
        print(f"# csv: {args.csv}")
        for engine in engines:
            print(f"\n## {engine}")
            if args.external:
                print(f"# external server at http://{host}:{port} (no launch)")
            else:
                print(f"server: {shlex.join(server_command(engine, args, port))}")
            print(f"health: GET http://{host}:{port}{HEALTH_PATHS[engine]}")
            print(f"version: {shlex.join(version_command(engine, args))}")
            for shape in args.shapes:
                for c in args.concurrency:
                    n = measured_prompts(c)
                    base = f"http://{host}:{port}"
                    fname = f"{engine}_{shape.label}_c{c}.json"
                    warm = client_command(args, base, shape, c, c, None, None)
                    meas = client_command(args, base, shape, c, n, out_dir, fname)
                    print(f"warmup  {shape.label} c={c}: {shlex.join(warm)}")
                    print(f"measure {shape.label} c={c}: {shlex.join(meas)}")
        return 0

    client = client_binary(args)
    if not (os.path.isfile(client) and os.access(client, os.X_OK)):
        print(
            f"error: the `vllm bench serve` client was not found at {client}. Install vLLM "
            "in its own venv (see scripts/bench/serving_compare.md) and pass --vllm-venv or "
            "--client.",
            file=sys.stderr,
        )
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"# run {run_id}: raw results in {out_dir}", flush=True)
    sha = git_sha()
    gpu = gpu_name()
    date = now.strftime("%Y-%m-%d")

    # Turn SIGTERM (gpu-lock, a supervisor) into the same cleanup path as Ctrl-C.
    def _on_term(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_term)

    cells: list[CellResult] = []
    labels: dict[str, str] = {}
    rows_written = 0
    aborted: list[str] = []
    interrupted = False
    for engine in engines:
        proc: subprocess.Popen | None = None
        log_file = None
        try:
            if args.external:
                cmd_text = f"external:{args.external}"
                print(f"\n## {engine}: external server at http://{host}:{port}", flush=True)
                wait_healthy(engine, host, port, args.startup_timeout, None, None)
            else:
                cmd = server_command(engine, args, port)
                cmd_text = shlex.join(cmd)
                if not os.path.exists(cmd[0]):
                    raise EngineError(f"{engine} server executable not found: {cmd[0]}")
                if port_in_use(host, port):
                    raise EngineError(
                        f"port {port} on {host} is already in use; stop that server or pass "
                        "--port, or use --external to benchmark it"
                    )
                log_path = out_dir / f"{engine}_server.log"
                log_file = log_path.open("w")
                print(f"\n## {engine}: {cmd_text}", flush=True)
                proc = subprocess.Popen(
                    cmd,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                start = time.monotonic()
                wait_healthy(engine, host, port, args.startup_timeout, proc, log_path)
                print(f"  healthy after {time.monotonic() - start:.0f} s", flush=True)

            version = engine_version(engine, args)
            labels[engine] = f"{engine} {version}" if version != "unknown" else engine
            for shape in args.shapes:
                for c in args.concurrency:
                    cell = run_cell(args, engine, host, port, shape, c, out_dir)
                    cells.append(cell)
                    if proc is not None and proc.poll() is not None:
                        # Later cells would only measure connection refusals.
                        raise EngineError(
                            f"{engine} server exited with code {proc.returncode} during "
                            f"{shape.label} c={c} (an OOM kill shows as -9); log tail:\n"
                            + tail(out_dir / f"{engine}_server.log", 5)
                        )
                    if cell.status == "failed":
                        print(f"  {engine} {shape.label} c={c}: FAILED: {cell.reason}",
                              flush=True)
                    elif cell.status == "ok":
                        # Appended per cell so an interrupt keeps the finished cells.
                        append_csv(
                            args.csv,
                            [csv_row(cell, run_id, date, version, sha, gpu, args.model, cmd_text)],
                        )
                        rows_written += 1
        except EngineError as exc:
            aborted.append(engine)
            print(f"  {engine}: aborted: {exc}", flush=True)
        except KeyboardInterrupt:
            interrupted = True
            print(f"\n  interrupted during {engine}; stopping", flush=True)
        finally:
            if proc is not None:
                stop_server(proc)
            if log_file is not None:
                log_file.close()
        if interrupted:
            break

    print(f"\n# Serving comparison ({args.model}, gpu {gpu}, git {sha})")
    for shape in args.shapes:
        print(f"\n### {shape.label} (input x output tokens)\n")
        print(render_table(cells, engines, labels, shape, args.concurrency))
    print(f"\n{rows_written} CSV row(s) appended to {args.csv}")
    bad = [c for c in cells if c.status != "ok"]
    if interrupted:
        return 130
    if aborted:
        print(f"aborted engine(s): {', '.join(aborted)}")
    return 1 if bad or aborted or not cells else 0


if __name__ == "__main__":
    sys.exit(main())
