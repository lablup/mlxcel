# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Paired mlxcel serve A/B for one ROCm switch or a QMM tuning profile."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "scripts"))
from bench_rocm_pair import serve_level

BIN = repo / os.environ.get("AB_BIN", "target/release/mlxcel")
MODEL = repo / os.environ.get("AB_MODEL", "models/qwen3-8b-4bit")
OUT = Path(sys.argv[1])
exp = sys.argv[2]


def run_server(env_extra, slots, clients, run, tag):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, **env_extra)
    cmd = os.environ.get("AB_PREFIX", "").split() + [
        str(BIN),
        "serve",
        "-m",
        str(MODEL),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--parallel",
        str(slots),
    ]
    log = OUT / f"{tag}.log"
    with (
        log.open("w") as f,
        subprocess.Popen(cmd, stdout=f, stderr=f, env=env, cwd=repo) as p,
    ):
        try:
            t = time.monotonic()
            while True:
                if p.poll() is not None:
                    raise RuntimeError(f"server exited {log}")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                        break
                except OSError:
                    if time.monotonic() - t > 600:
                        raise TimeoutError
                    time.sleep(0.3)
            a = SimpleNamespace(
                prompt=64,
                output_tokens=int(os.environ.get("AB_TOKENS", "96")),
                seed=7300,
            )
            serve_level(port, a, clients, "greedy", False, 0)  # warm
            return serve_level(port, a, clients, "greedy", False, run)
        finally:
            p.terminate()
            try:
                p.wait(15)
            except subprocess.TimeoutExpired:
                p.kill()


res = []
if exp == "direct":
    for i in range(1, int(os.environ.get("AB_PAIRS", "5")) + 1):
        for b in ("0", "1") if i % 2 else ("1", "0"):
            r = run_server(
                {os.environ.get("AB_VAR", "MLX_ROCM_QMV_DIRECT_ROWS"): b},
                int(os.environ.get("AB_SLOTS", "4")),
                int(os.environ.get("AB_CLIENTS", "4")),
                i,
                f"{os.environ.get('AB_TAG', 'direct')}-{i}-{b}",
            )
            row = {
                "exp": exp,
                "run": i,
                "arm": b,
                "tok_s": r["tok_s"],
                "tpot": r["tpot_ms"],
                "fail": r["failures"],
                "ids": [q.get("token_ids") for q in r["requests"]],
            }
            print(json.dumps({k: v for k, v in row.items() if k != "ids"}), flush=True)
            res.append(row)
else:
    prof = str(repo / "benchmarks/rocm_3996_gfx1151/full.json")
    arms = [
        ("off", {"MLXCEL_TUNING_PROFILE": "off"}),
        ("prof", {"MLXCEL_TUNING_PROFILE": prof, "MLXCEL_ROCM_QMM_TRACE": "1"}),
        ("off2", {"MLXCEL_TUNING_PROFILE": "off"}),
    ]
    for i in range(1, 4):
        for name, env in arms if i % 2 else arms[::-1]:
            r = run_server(env, 9, 9, i, f"qmm-{i}-{name}")
            row = {
                "exp": exp,
                "run": i,
                "arm": name,
                "tok_s": r["tok_s"],
                "tpot": r["tpot_ms"],
                "fail": r["failures"],
                "ids": [q.get("token_ids") for q in r["requests"]],
            }
            print(json.dumps({k: v for k, v in row.items() if k != "ids"}), flush=True)
            res.append(row)
(OUT / f"{os.environ.get('AB_TAG', exp)}.json").write_text(json.dumps(res))
