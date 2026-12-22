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
"""Interleave two ROCm release builds and a repeat of the first (issue #3981).

Run under scripts/rocm_gpu_guard.sh. See docs/notes/rocm-paired-benchmark.md.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import statistics
import subprocess
import sys
import time
from urllib.request import Request, urlopen

MODELS = ["gemma-4-31b-it-" + fmt for fmt in ("4bit", "nvfp4", "mxfp4")] + [
    "gemma-4-e2b-it-4bit", "qwen3-8b-4bit"]
SAMPLERS = {"greedy": (0, 1, 1.0), "sampled": (1, 64, 0.95)}
TIMEOUT = 900


def arm_order(run):
    return ("before", "after", "repeat") if run % 2 else ("after", "before", "repeat")


def percentiles(values):
    ordered = sorted(values)
    return {f"p{p}": ordered[math.ceil(p * len(values) / 100) - 1]
            for p in (50, 95, 99)} if ordered else {}


def parse_direct(output):
    def number(field, pattern=r"([0-9.]+)"):
        match = re.search(r"^\s*" + field + r":\s*" + pattern, output, re.M)
        if not match:
            raise ValueError("missing benchmark field " + field)
        return float(match[1])
    return dict(input_tokens=int(number("Prompt tokens")), output_tokens=int(number("Generated tokens")),
                ttft_ms=number("Prefill"), pp_tok_s=number("Prefill", r".*\(([0-9.]+) tok/s"),
                tok_s=number("Decode", r".*\(([0-9.]+) tok/s"), peak_mlx_gb=number("MLX peak memory"))


def geometries(config):
    text = config.get("text_config", config)
    local = (text["head_dim"], text["num_attention_heads"], text["num_key_value_heads"])
    yield local
    full = (text.get("global_head_dim", local[0]), local[1],
            text.get("num_global_key_value_heads") or local[2])
    if full != local:
        yield full


def tune(binary, model, env, directory, args):
    """Populate each build's own cache before timed runs, never in a measured step."""
    config = json.loads((model / "config.json").read_text())
    for dim, q, kv in geometries(config):
        log = directory / f"{model.name}-{dim}-{q}-{kv}.log"
        cmd = [str(binary / "mlxcel"), "tune", "--op", "paged-decode-splits",
               "--head-dim", str(dim), "--q-heads", str(q), "--kv-heads", str(kv),
               "--batch-sizes", ",".join(map(str, sorted({1, *args.clients}))),
               "--context-lengths", ",".join(map(str, sorted({args.prompt, *args.contexts})))]
        result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=TIMEOUT)
        log.write_text(json.dumps(cmd) + "\n" + result.stdout)
        if result.returncode or "skipped (no usable measurement)" in result.stdout or "best_us" not in result.stdout:
            raise ValueError(f"unavailable tactic measurement, see {log}")


def post(port, path, body):
    request = Request(f"http://127.0.0.1:{port}/{path}", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    return urlopen(request, timeout=TIMEOUT)


def make_prompt(port, length, seed):
    """Use the running tokenizer rather than an English word-count approximation."""
    rng = random.Random(seed)
    words = [rng.choice("red blue sky cloud hill sun sea tree rock sand river".split())
             for _ in range(length)]
    for _ in range(5):
        text = " ".join(words)
        with post(port, "tokenize", dict(content=text, add_special=True)) as response:
            delta = length - len(json.load(response)["tokens"])
        if not delta:
            return text
        words = words[:delta] if delta < 0 else words + ["red"] * delta
    raise ValueError("could not construct requested prompt length")


def stream(port, request):
    start = time.monotonic()
    first = None
    ids = []
    with post(port, "completion", request) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            frame = json.loads(line[5:])
            if frame.get("stop"):
                elapsed = time.monotonic() - start
                count = frame["tokens_predicted"]
                if first is None or count < 2:
                    raise ValueError("no measurable token interval")
                return dict(ttft_ms=1000 * first, tpot_ms=1000 * (elapsed - first) / (count - 1),
                            output_tokens=count, input_tokens=frame["tokens_evaluated"],
                            token_ids=ids, stop=frame["stop_type"], truncated=frame.get("truncated"))
            if frame.get("tokens") or frame.get("content"):
                if first is None:
                    first = time.monotonic() - start
                ids.extend(frame.get("tokens", []))
    raise ValueError("missing completion stop frame")


def serve_level(port, args, clients, sampler, mixed, run):
    temperature, k, p = SAMPLERS[sampler]
    lengths = [args.prompt // 2 if mixed and i % 2 else args.prompt for i in range(clients)]
    requests = []
    for i, length in enumerate(lengths):
        seed = args.seed + run * 100000 + clients * 100 + i + 10000 * mixed
        prompt = make_prompt(port, length, seed)
        requests.append(dict(prompt=prompt, seed=seed, temperature=temperature, top_k=k,
                             top_p=p, stream=True, ignore_eos=True, cache_prompt=False,
                             n_predict=args.output_tokens))
    with concurrent.futures.ThreadPoolExecutor(clients) as pool:
        start = time.monotonic()
        futures = [pool.submit(stream, port, request) for request in requests]
        concurrent.futures.wait(futures)
        wall = time.monotonic() - start
    rows = []
    for request, length, future in zip(requests, lengths, futures):
        row = {"seed": request["seed"], "target": length,
               "prompt_sha256": hashlib.sha256(request["prompt"].encode()).hexdigest()}
        if future.exception():
            row["error"] = str(future.exception())
        else:
            row.update(future.result())
            if (row["output_tokens"] != args.output_tokens or row["input_tokens"] != length
                    or row["stop"] != "limit" or row["truncated"]):
                row["error"] = "unexpected token count, truncation or stop"
        rows.append(row)
    good = [r for r in rows if "error" not in r]
    return dict(requests=rows, failures=clients - len(good), wall_s=wall,
                tok_s=sum(r["output_tokens"] for r in good) / wall,
                ttft_ms=percentiles([r["ttft_ms"] for r in good]),
                tpot_ms=percentiles([r["tpot_ms"] for r in good]))


def server(binary, model, env, args, emit, run, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [str(binary / "mlxcel-server"), "-m", str(model), "--host", "127.0.0.1",
           "--port", str(port), "--parallel", str(args.slots)]
    with log.open("w") as out, subprocess.Popen(cmd, stdout=out, stderr=out, env=env) as proc:
        try:
            deadline = time.monotonic() + TIMEOUT
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited, see {log}")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                        break
                except OSError:
                    time.sleep(.2)
            else:
                raise TimeoutError(f"server readiness, see {log}")
            for sampler in args.samplers:
                for clients in args.clients:
                    for mixed in ([False, True] if clients > 1 and args.mixed else [False]):
                        warm = serve_level(port, args, clients, sampler, mixed, 0)
                        if warm["failures"]:
                            raise ValueError(f"warm-up failed: {warm['requests']}")
                        result = serve_level(port, args, clients, sampler, mixed, run)
                        status = Path(f"/proc/{proc.pid}/status").read_text()
                        peak = int(re.search(r"VmHWM:\s+(\d+)", status)[1])
                        emit(path="serve", sampler=sampler, clients=clients, slots=args.slots,
                             target=args.prompt, mixed=mixed, peak_server_rss_kib=peak,
                             command=cmd, **result)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


def direct(binary, model, env, args, emit, log):
    for sampler in args.samplers:
        temperature, k, p = SAMPLERS[sampler]
        for target in args.contexts:
            cmd = [str(binary / "mlxcel-bench-decode"), "-m", str(model), "-p", "benchmark",
                   "--prompt-tokens", str(target), "-n", str(args.output_tokens), "--ignore-eos",
                   "--temperature", str(temperature), "--top-k", str(k), "--top-p", str(p)]
            meta = dict(path="direct", clients=1, slots=1, sampler=sampler, target=target,
                        mixed=False, command=cmd)
            with log.open("a") as out:
                result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, timeout=TIMEOUT)
                out.write(result.stdout)
            if result.returncode:
                emit(**meta, error=f"exit {result.returncode}, see {log}")
                continue
            values = parse_direct(result.stdout)
            if values["input_tokens"] != target or values["output_tokens"] != args.output_tokens:
                values["error"] = "unexpected token count"
            emit(**meta, **values)


def compare(rows):
    groups = {}
    for row in rows:
        if row.get("error") or row.get("failures"):
            continue
        key = tuple(row[k] for k in ("model", "path", "sampler", "target", "mixed", "clients", "slots"))
        groups.setdefault(key, {}).setdefault(row["run"], {})[row["arm"]] = row
    for key, runs in groups.items():
        complete = [arms for arms in runs.values() if len(arms) == 3]
        if not complete:
            continue
        result = dict(case=key, pairs=len(complete))
        for metric in ("tok_s", "pp_tok_s"):
            if metric not in complete[0]["before"]:
                continue
            before, after, null = ([a[name][metric] for a in complete]
                                   for name in ("before", "after", "repeat"))
            if min(before) <= 0:
                continue
            delta = [100 * (b / a - 1) for a, b in zip(before, after)]
            noise = max(100 * abs(r / a - 1) for a, r in zip(before, null))
            change = statistics.median(delta)
            result[metric] = dict(before=statistics.median(before), after=statistics.median(after),
                                  delta_pct=change, range_pct=[min(delta), max(delta)],
                                  null_max_pct=noise, resolved=len(complete) >= 5 and abs(change) > noise)
        if key[1:3] == ("serve", "greedy"):
            mismatches = incomplete = 0
            for arms in complete:
                for triple in zip(*(arms[a]["requests"] for a in ("before", "after", "repeat"))):
                    if any(len(r["token_ids"]) != r["output_tokens"] for r in triple):
                        incomplete += 1
                    elif len({(r["prompt_sha256"], tuple(r["token_ids"])) for r in triple}) > 1:
                        mismatches += 1
            result.update(greedy_mismatches=mismatches, incomplete_traces=incomplete)
        yield result


def provenance(worktree):
    def git(*args):
        return subprocess.check_output(["git", "-C", worktree, *args], text=True).strip()
    return dict(revision=git("rev-parse", "HEAD"),
                overlay=git("rev-parse", "HEAD:src/lib/mlxcelverse/overlays/rocm"))


def benchmark(args):
    root = args.out.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    builds = {arm: provenance(getattr(args, arm)) for arm in ("before", "after")}
    card = Path("/sys/class/drm") / args.card / "device"
    hardware = {}
    for field in ("mem_info_vram_total", "mem_info_gtt_total", "power_dpm_force_performance_level"):
        try:
            hardware[field] = (card / field).read_text().strip()
        except OSError:
            hardware[field] = None
    metadata = dict(argv=sys.argv, builds=builds, hardware=hardware, device=args.device,
                    rocm=args.rocm, cache=args.tune, samplers=SAMPLERS)
    (root / "manifest.json").write_text(json.dumps(metadata, indent=2))
    rows = []
    with (root / "raw.jsonl").open("w") as out:
        for name in args.models:
            model = (args.model_dir / name).resolve()
            base = dict(model=name, device=args.device, rocm=args.rocm,
                        output_target=args.output_tokens, seed=args.seed, autotune=args.tune)

            def emit(**values):
                row = {**base, **values}
                rows.append(row)
                print(json.dumps(row), file=out, flush=True)
                print({k: v for k, v in row.items() if k in
                       ("arm", "model", "run", "path", "clients", "tok_s", "failures", "error")},
                      flush=True)

            if not (model / "config.json").is_file() or not list(model.glob("*.safetensors")):
                emit(error="checkpoint unavailable")
                continue
            index = model / "model.safetensors.index.json"
            if index.exists():
                weights = set(json.loads(index.read_text())["weight_map"].values())
                if any(not (model / f).is_file() for f in weights):
                    emit(error="incomplete checkpoint")
                    continue
                base["weight_index_sha256"] = hashlib.sha256(index.read_bytes()).hexdigest()
            config = (model / "config.json").read_bytes()
            base["config_sha256"] = hashlib.sha256(config).hexdigest()
            cfg = json.loads(config)
            base["dtype"] = cfg.get("dtype", cfg.get("torch_dtype"))
            base["quantization"] = cfg.get("quantization", cfg.get("quantization_config"))
            for run in range(1, args.rounds + 1):
                for arm in arm_order(run):
                    build = "before" if arm == "repeat" else arm
                    binary = getattr(args, build).resolve() / "target/release"
                    directory = root / build
                    directory.mkdir(mode=0o700, exist_ok=True)
                    env = dict(os.environ, MLXCEL_CACHE_DIR=str(directory),
                               MLXCEL_AUTOTUNE="cache" if args.tune else "off",
                               MLXCEL_TUNING_PROFILE="off")
                    base.update(arm=arm, run=run, **builds[build])
                    if args.tune and run == 1 and arm != "repeat":
                        try:
                            tune(binary, model, env, directory, args)
                        except (ValueError, KeyError, OSError, subprocess.TimeoutExpired) as error:
                            emit(path="tune", error=str(error))
                            return 1
                    for path in args.paths:
                        log = root / f"{model.name}-{run}-{arm}-{path}.log"
                        try:
                            if path == "direct":
                                direct(binary, model, env, args, emit, log)
                            else:
                                server(binary, model, env, args, emit, run, log)
                        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired,
                                KeyError, TimeoutError) as error:
                            emit(path=path, error=str(error))
    summary = list(compare(rows))
    (root / "comparison.json").write_text(json.dumps(summary, indent=2))
    return int(not summary or any(r.get("error") or r.get("failures") for r in rows)
               or any(r.get("greedy_mismatches") or r.get("incomplete_traces") for r in summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("before", "after", "out", "model-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--rocm", required=True)
    parser.add_argument("--card", default="card0")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--paths", nargs="+", choices=["direct", "serve"], default=["direct", "serve"])
    parser.add_argument("--samplers", nargs="+", choices=SAMPLERS, default=list(SAMPLERS))
    parser.add_argument("--contexts", nargs="+", type=int, default=[128, 512, 2048, 8192, 32768])
    parser.add_argument("--prompt", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--clients", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3981)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--tune", action="store_true", help="pre-tune paged decode, measure cache-only")
    args = parser.parse_args()
    if min(args.rounds, args.slots, *args.clients, *args.contexts) < 1 or min(args.prompt, args.output_tokens) < 2:
        parser.error("counts must be positive and prompt and output length at least two")
    if args.tune and "MLXCEL_PAGED_DECODE_SPLITS" in os.environ:
        parser.error("unset MLXCEL_PAGED_DECODE_SPLITS before tuning")
    if not os.environ.get("ROCM_GPU_GUARD_LOCK_HELD"):
        parser.error("run inside scripts/rocm_gpu_guard.sh")
    return benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
