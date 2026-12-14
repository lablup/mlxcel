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
"""Run the affine control with one shared, pre-populated tuning cache."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from bench_rocm_pair import server, tune

binary, model, root = map(Path, sys.argv[1:])
args = argparse.Namespace(slots=4, clients=[1, 4], samplers=["greedy"], mixed=False,
                          prompt=128, output_tokens=16, seed=3985, contexts=[])
cache = root / "tuning"
cache.mkdir(mode=0o700)
base = dict(os.environ, MLXCEL_AUTOTUNE="cache", MLXCEL_TUNING_PROFILE="off",
            MLXCEL_CACHE_DIR=str(cache.resolve()))
tune(binary, model, base, cache, args)

for run in range(1, 6):
    for flag in ("01" if run % 2 else "10"):
        env = dict(base, MLXCEL_GEMMA4_FUSED_QKV=flag, MLXCEL_GEMMA4_FUSED_QKV_MIN_ROWS="16")

        def emit(**r):
            assert not r["failures"], r
            ids = [q["token_ids"] for q in r["requests"]]
            assert all(len(t) == 16 for t in ids)
            digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            print(run, flag, r["clients"], round(r["ttft_ms"]["p50"], 3),
                  round(r["tpot_ms"]["p50"], 3), round(r["tok_s"], 3),
                  r["peak_server_rss_kib"], digest, sep=",", flush=True)
        server(binary, model, env, args, emit, run, root / f"{run}-{flag}.log")
