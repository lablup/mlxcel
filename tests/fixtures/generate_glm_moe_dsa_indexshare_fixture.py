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
"""Generate the GLM-5.2 IndexShare parity fixture (issue #2964).

Builds a tiny random-weight `glm_moe_dsa` model with the pinned mlx-lm
reference, whose `indexer_types` schedule has `shared` layers that reuse the
top-k selection of the nearest earlier `full` layer, and writes:

- `glm_moe_dsa_indexshare/config.json` and `model.safetensors`: a tiny
  checkpoint in the mlx-community layout (`embed_q` / `unembed_out`, no
  indexer weights on the shared layers);
- `glm_moe_dsa_indexshare/expected.json`: the reference logits for full
  prefill, decode and a second prompt, the logits the same weights give when
  every shared layer attends densely (what an implementation that ignores the
  schedule computes), the producer layers' top-k sets, and the reference
  `indexer_types` resolution for a table of schedule configs.

Reference: ml-explore/mlx-lm `mlx_lm/models/glm_moe_dsa/` at commit
3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca (cross-layer sharing landed in
4e9a1de64e, ml-explore/mlx-lm#1410). Run with mlx 0.32.5 and that mlx-lm:

    uv venv venv && VIRTUAL_ENV=venv uv pip install 'mlx[cuda13]' \
        'mlx-lm @ git+https://github.com/ml-explore/mlx-lm@3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca'
    MLX_ENABLE_TF32=0 venv/bin/python tests/fixtures/generate_glm_moe_dsa_indexshare_fixture.py
"""

from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.glm_moe_dsa import Model, ModelArgs

REFERENCE_REPO = "ml-explore/mlx-lm"
REFERENCE_COMMIT = "3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca"
SEED = 3099
OUT = Path(__file__).resolve().parent / "glm_moe_dsa_indexshare"

# Eight layers on GLM-5.2's own schedule (`index_topk_freq` 4,
# `index_skip_topk_offset` 3): F F F S S S F S. Layer 6 is a second producer
# after three consumers, and layer 7 consumes it. `indexer_types` is left out
# so the reference derives it from the scheduling fields.
CONFIG = {
    "model_type": "glm_moe_dsa",
    "vocab_size": 32,
    "hidden_size": 16,
    "intermediate_size": 24,
    "moe_intermediate_size": 8,
    "num_hidden_layers": 8,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "n_shared_experts": 1,
    "n_routed_experts": 4,
    "routed_scaling_factor": 1.0,
    "kv_lora_rank": 8,
    "q_lora_rank": 12,
    "qk_rope_head_dim": 4,
    "v_head_dim": 4,
    "qk_nope_head_dim": 4,
    "topk_method": "noaux_tc",
    "scoring_func": "sigmoid",
    "norm_topk_prob": True,
    "n_group": 1,
    "topk_group": 1,
    "num_experts_per_tok": 2,
    "moe_layer_freq": 1,
    "first_k_dense_replace": 8,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "attention_bias": False,
    "tie_word_embeddings": False,
    "index_head_dim": 8,
    "index_n_heads": 8,
    "index_topk": 4,
    "indexer_rope_interleave": True,
    "index_topk_freq": 4,
    "index_skip_topk_offset": 3,
    "index_topk_pattern": None,
    "index_share_for_mtp_iteration": True,
    # Sparse prefill only changes how the masked attention is evaluated; the
    # masked dense path is the definition it is checked against.
    "sparse_prefill": False,
}

PROMPT_A = [3, 17, 5, 29, 11, 2, 23, 8, 14, 31, 6, 19]
DECODE_A = [9, 26, 4, 12]
PROMPT_B = [7, 1, 28, 13, 22, 10, 30, 15, 24, 18]
DECODE_B = [27, 0, 21, 16]

# (num_hidden_layers, extra config) -> reference `indexer_types`.
SCHEDULE_CASES = [
    (8, {}),
    (8, {"index_topk_freq": 4, "index_skip_topk_offset": 3}),
    (78, {"index_topk_freq": 4, "index_skip_topk_offset": 3}),
    (10, {"index_topk_freq": 3, "index_skip_topk_offset": 1}),
    (6, {"index_topk_freq": 2, "index_skip_topk_offset": 0}),
    (6, {"index_topk_freq": 2, "index_skip_topk_offset": 5}),
    (5, {"index_topk_pattern": "FSSFS"}),
    (4, {"index_topk_pattern": ["full", "shared", "full", "shared"]}),
    (6, {"index_topk_pattern": "FFSSFS", "index_topk_freq": 4}),
    (
        6,
        {
            "indexer_types": ["full", "shared", "full", "full", "shared", "shared"],
            "index_topk_pattern": "FSSSSS",
            "index_topk_freq": 4,
            "index_skip_topk_offset": 3,
        },
    ),
]


def schedule_case(layers: int, extra: dict) -> dict:
    cfg = dict(CONFIG, num_hidden_layers=layers, **extra)
    cfg.setdefault("index_topk_pattern", None)
    for key in ("index_topk_freq", "index_skip_topk_offset", "index_topk_pattern"):
        if key not in extra:
            cfg.pop(key, None)
    args = ModelArgs.from_dict(cfg)
    fields = {"num_hidden_layers": layers, **extra}
    return {"config": fields, "indexer_types": list(args.indexer_types)}


def build_model() -> Model:
    args = ModelArgs.from_dict(CONFIG)
    model = Model(args)
    mx.random.seed(SEED)
    params = []
    for name, value in tree_flatten(model.parameters()):
        if name.endswith("norm.weight") or "layernorm" in name:
            new = 1.0 + 0.1 * mx.random.normal(value.shape)
        elif name.endswith("norm.bias"):
            new = 0.1 * mx.random.normal(value.shape)
        else:
            new = 0.5 * mx.random.normal(value.shape)
        params.append((name, new.astype(mx.float32)))
    model.load_weights(params)
    mx.eval(model.parameters())
    return model


def make_cache(model: Model) -> list:
    return model.make_cache()


def run_layers(model: Model, tokens: list[int], cache: list, share: bool, record=None):
    """The reference forward, with an opt-out for the sharing handoff.

    `share=False` hands every shared layer `None`, so it attends densely: the
    computation an implementation that loads no indexer for a shared layer
    and falls back to dense attention performs.
    """
    inner = model.model
    x = mx.array([tokens])
    h = inner.embed_tokens(x)
    from mlx_lm.layers.attention import create_attention_mask

    mask = create_attention_mask(h, cache[0][0], return_array=True)
    prev = None
    for idx, (layer, c) in enumerate(zip(inner.layers, cache)):
        shared = layer.self_attn.skip_topk
        h, topk = layer(h, mask, c, prev if (share or not shared) else None)
        if record is not None and not shared:
            record[idx] = topk
        prev = topk
    return model.lm_head(inner.norm(h))


def top_sets(record: dict, row: int) -> dict:
    out = {}
    for idx, topk in record.items():
        if topk is None:
            out[str(idx)] = None
        else:
            out[str(idx)] = sorted(int(v) for v in topk[0, 0, row].tolist())
    return out


def boundary_margin(model: Model, tokens: list[int]) -> float:
    """Smallest gap between the k-th and (k+1)-th indexer score, relative to
    the row's largest score, over every producer layer and causal row with
    more than `index_topk` valid keys. Pass prompt plus decode tokens: a
    decode step scores exactly the row a causal prefill would."""
    inner = model.model
    args = model.args
    cache = make_cache(model)
    x = mx.array([tokens])
    h = inner.embed_tokens(x)
    from mlx_lm.layers.attention import create_attention_mask

    mask = create_attention_mask(h, None, return_array=True)
    gaps = []
    prev = None
    for layer, c in zip(inner.layers, cache):
        attn = layer.self_attn
        if attn.indexer is not None:
            idx = attn.indexer
            xn = layer.input_layernorm(h)
            qr = attn.q_a_layernorm(attn.q_a_proj(xn))
            b, s, _ = xn.shape
            q = idx.wq_b(qr).reshape(b, s, idx.n_heads, idx.head_dim).swapaxes(1, 2)
            k = idx.k_norm(idx.wk(xn)).reshape(b, 1, s, idx.head_dim)
            q = idx.rope(q)
            k = idx.rope(k)
            scores = q @ k.swapaxes(-1, -2)
            w = idx.weights_proj(xn) * (idx.n_heads**-0.5 * idx.softmax_scale)
            w = w.swapaxes(-1, -2)[..., None]
            scores = (mx.maximum(scores, 0) * w).sum(axis=1, keepdims=True)
            for row in range(s):
                valid = row + 1
                if valid <= args.index_topk:
                    continue
                vals = sorted(scores[0, 0, row, :valid].tolist(), reverse=True)
                gap = vals[args.index_topk - 1] - vals[args.index_topk]
                gaps.append(gap / max(abs(vals[0]), 1e-6))
        h, prev = layer(h, mask, c, prev)
    return min(gaps)


def logits_list(logits: mx.array) -> list:
    return [[round(float(v), 6) for v in row] for row in logits[0].tolist()]


def scenario(model: Model, prompt: list[int], decode: list[int], share: bool):
    cache = make_cache(model)
    record: dict = {}
    prefill = run_layers(model, prompt, cache, share, record)
    mx.eval(prefill)
    prefill_sets = top_sets(record, len(prompt) - 1)
    steps = []
    decode_sets = []
    for token in decode:
        record = {}
        step = run_layers(model, [token], cache, share, record)
        mx.eval(step)
        steps.append(logits_list(step)[0])
        decode_sets.append(top_sets(record, 0))
    return logits_list(prefill), steps, prefill_sets, decode_sets


def main() -> int:
    model = build_model()
    kinds = ["shared" if a.self_attn.skip_topk else "full" for a in model.model.layers]
    assert kinds == ["full", "full", "full", "shared", "shared", "shared", "full", "shared"], kinds

    # The reference's own consistency: a chunked prefill reproduces the
    # full-prefill logits of the later chunk.
    full = run_layers(model, PROMPT_A, make_cache(model), True)
    cache = make_cache(model)
    run_layers(model, PROMPT_A[:5], cache, True)
    chunk = run_layers(model, PROMPT_A[5:], cache, True)
    chunk_diff = float(mx.max(mx.abs(chunk[0] - full[0, 5:])).item())
    assert chunk_diff < 1e-4, chunk_diff

    a_prefill, a_decode, a_prefill_sets, a_decode_sets = scenario(model, PROMPT_A, DECODE_A, True)
    b_prefill, b_decode, _, _ = scenario(model, PROMPT_B, DECODE_B, True)
    d_prefill, d_decode, _, _ = scenario(model, PROMPT_A, DECODE_A, False)
    sharing_gap = max(
        abs(x - y)
        for row_s, row_d in zip(a_prefill + a_decode, d_prefill + d_decode)
        for x, y in zip(row_s, row_d)
    )
    margin = min(
        boundary_margin(model, PROMPT_A + DECODE_A),
        boundary_margin(model, PROMPT_B + DECODE_B),
    )

    OUT.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(OUT / "model.safetensors"), weights, metadata={"format": "mlx"})
    config = {k: v for k, v in CONFIG.items() if k != "sparse_prefill"}
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    expected = {
        "reference": {
            "repo": REFERENCE_REPO,
            "commit": REFERENCE_COMMIT,
            "mlx": importlib.metadata.version("mlx"),
            "mlx_lm": importlib.metadata.version("mlx-lm"),
            "seed": SEED,
        },
        "indexer_types": kinds,
        "prompt_a": PROMPT_A,
        "decode_a": DECODE_A,
        "prompt_b": PROMPT_B,
        "decode_b": DECODE_B,
        "a_prefill_logits": a_prefill,
        "a_decode_logits": a_decode,
        "b_prefill_logits": b_prefill,
        "b_decode_logits": b_decode,
        "a_dense_consumer_prefill_logits": d_prefill,
        "a_dense_consumer_decode_logits": d_decode,
        "a_prefill_last_row_topk": a_prefill_sets,
        "a_decode_topk": a_decode_sets,
        "sharing_vs_dense_max_abs_diff": round(sharing_gap, 6),
        "min_topk_boundary_margin": round(margin, 6),
        "schedule_cases": [schedule_case(n, extra) for n, extra in SCHEDULE_CASES],
    }
    (OUT / "expected.json").write_text(json.dumps(expected) + "\n")
    print(
        f"wrote {OUT}: sharing-vs-dense {sharing_gap:.4f}, "
        f"top-k boundary margin {margin:.4f}, chunk diff {chunk_diff:.2e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
