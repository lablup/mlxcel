#!/usr/bin/env python3
# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check greedy token isolation on a local mlxcel-server started with --metrics.

Use --parallel 2 --prefill-chunk-size 64 --ctx-size 4096 and enable
MLXCEL_FP4_TRACE on the server. Preserve stderr to confirm the actual kernels.
The probe prints counter deltas so an ineligible device cannot count as replay.
"""

import argparse
import concurrent.futures
import json
import urllib.request


def probe(port: int, rounds: int, require_replay: bool) -> dict:
    base = f"http://127.0.0.1:{port}"

    def counters():
        with urllib.request.urlopen(base + "/metrics", timeout=30) as response:
            lines = response.read().decode().splitlines()
        metrics = {}
        for line in lines:
            if line.startswith("mlxcel_batch_"):
                name, value = line.split()[:2]
                if name in {
                    "mlxcel_batch_decode_graph_replays_total",
                    "mlxcel_batch_decode_graph_captures_total",
                    "mlxcel_batch_prefill_chunks_total",
                    "mlxcel_batch_decode_steps_total",
                }:
                    metrics[name] = int(float(value))
        return metrics

    def complete(case):
        prompt, length = case
        body = json.dumps({
            "prompt": prompt, "n_predict": length, "temperature": 0,
            "seed": 17, "cache_prompt": False, "ignore_eos": True,
            "return_tokens": True,
        }).encode()
        request = urllib.request.Request(
            base + "/completion", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            tokens = json.load(response)["tokens"]
        if len(tokens) != length:
            raise RuntimeError(f"expected {length} tokens, received {len(tokens)}")
        return tokens

    cases = [
        ("The capital of France is", 16),
        ("A red apple fell from a tree. " * 32 + "The fruit was", 9),
    ]
    before = counters()
    reference = [complete(case) for case in cases]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(rounds):
            order = [0, 1] if i % 2 == 0 else [1, 0]
            results = list(pool.map(complete, [cases[j] for j in order]))
            for j, tokens in zip(order, results):
                if tokens != reference[j]:
                    raise RuntimeError(
                        f"round {i} case {j}: {tokens} differs from isolated {reference[j]}"
                    )
    after = counters()
    delta = {key: after[key] - value for key, value in before.items()}
    if delta["mlxcel_batch_prefill_chunks_total"] <= 2 * (rounds + 1):
        raise RuntimeError(f"no evidence of chunked prefill: {delta}")
    if require_replay and delta["mlxcel_batch_decode_graph_replays_total"] == 0:
        raise RuntimeError(f"no graph replay: {delta}")
    return {"rounds": rounds, "isolated_tokens": reference, "counter_delta": delta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--require-replay", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    print(json.dumps(probe(args.port, args.rounds, args.require_replay)))
