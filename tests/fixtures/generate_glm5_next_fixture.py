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
"""Generate the GLM-5 Next (`glm5_next`) parity fixture (issue #2403).

Builds a tiny random-weight `glm5_next` VLM with the pinned mlx-vlm reference
and writes `tests/fixtures/glm5_next/`:

- `config.json` and `model.safetensors`: a tiny checkpoint in the Hugging Face
  layout the published `mlx-community/GLM-5.3-Flash-4bit` conversion ships
  (`model.language_model.*`, `model.visual.*`, unfused q/k/v and f_a/b/g_a
  projections, per-expert MoE planes, `kv_b_proj`, `hc_{attn,ffn}_{fn,base,
  scale}`, PyTorch conv layouts, plus one MTP layer the loader must drop). The
  reference's own `sanitize` is run on it and the result loaded back, and the
  round trip is checked against the generated parameters before anything is
  computed, so the layout is the reference's, not this script's guess.
- `expected.safetensors`: inputs and reference outputs for one KDA layer
  (prefill and step-by-step decode), the pooled indexer (uncached and cached
  top-k token indices, always-kept tail included), the 4-layer model (prefill
  and teacher-forced decode logits, plus the logits the same weights give when
  the `shared` sparse layer attends densely instead of reusing the previous
  top-k), and the vision tower on a 2-frame and a 4-frame clip.
- `expected.json`: token ids and the processor geometry table
  (`smart_resize` and the content box) for a set of image and video sizes.

Reference: Blaizzy/mlx-vlm `mlx_vlm/models/glm5_next/` at 466069f5. Run from a
throwaway venv with that checkout installed editable:

    uv venv --python 3.12 venv
    VIRTUAL_ENV=venv uv pip install -e <mlx-vlm checkout>
    venv/bin/python tests/fixtures/generate_glm5_next_fixture.py
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_vlm.models.cache import ArraysCache, CacheList, KVCache, PoolingCache
from mlx_vlm.models.glm5_next.config import ModelConfig
from mlx_vlm.models.glm5_next.glm5_next import Model
from mlx_vlm.models.glm5_next.processing import _resize_geometry

SEED = 2403
OUT = Path(__file__).resolve().parent / "glm5_next"

# Four layers: KDA, sparse with its own indexer, KDA, sparse `shared` (reuses
# layer 1's top-k). Layer 0 is the dense-MLP prefix (`first_k_dense_replace`).
TEXT = {
    "model_type": "glm5_next_text",
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "moe_intermediate_size": 16,
    "num_hidden_layers": 4,
    "num_nextn_predict_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "n_shared_experts": 1,
    "n_routed_experts": 4,
    "routed_scaling_factor": 2.5,
    "kv_lora_rank": 16,
    "q_lora_rank": 24,
    "qk_rope_head_dim": 0,
    "qk_nope_head_dim": 8,
    "v_head_dim": 8,
    "n_group": 1,
    "topk_group": 1,
    "num_experts_per_tok": 2,
    "norm_topk_prob": True,
    "rms_norm_eps": 1e-5,
    "index_topk": 8,
    "index_head_dim": 8,
    "index_n_heads": 2,
    "index_kpool": 4,
    "index_kpool_always_select_tail": True,
    "layer_types": [
        "linear_attention",
        "deepseek_sparse_attention",
        "linear_attention",
        "deepseek_sparse_attention",
    ],
    "indexer_types": ["full", "full", "full", "shared"],
    "first_k_dense_replace": 1,
    "swiglu_limit": 2.0,
    "linear_attn_config": {
        "num_heads": 2,
        "head_dim": 32,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
    },
    "hc_mult": 4,
    "hc_eps": 1e-6,
    "hc_sinkhorn_iters": 20,
    "mla_use_nope": True,
    "eos_token_id": [1],
    "pad_token_id": 0,
    "tie_word_embeddings": False,
}

VISION = {
    "model_type": "glm5_next_vision",
    "depth": 2,
    "hidden_size": 32,
    "num_heads": 2,
    "in_channels": 3,
    "patch_size": 14,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "out_hidden_size": 32,
    "intermediate_size": 48,
    "projection_intermediate_size": 40,
    "swiglu_limit": 2.0,
    "rms_norm_eps": 1e-5,
    "attention_bias": True,
}

CONFIG = {
    "architectures": ["Glm5NextForConditionalGeneration"],
    "model_type": "glm5_next",
    "text_config": TEXT,
    "vision_config": VISION,
    "image_token_id": 60,
    "video_token_id": 61,
    "image_start_token_id": 56,
    "image_end_token_id": 57,
    "video_start_token_id": 58,
    "video_end_token_id": 59,
    "tie_word_embeddings": False,
}

PROMPT_LEN = 23
DECODE_STEPS = 4
KDA_LEN = 9
INDEXER_LEN = 23
INDEXER_PREFILL = 18


def randomize(model: Model) -> None:
    """Replace every parameter with a seeded random tensor of a sane scale.

    The reference zero-initializes several gates (`A_log`, `dt_bias`, the
    hyper-connection planes, the pool compressor, the router); zeros would
    leave most of the arithmetic this fixture exists to pin unexercised.
    """
    params = dict(tree_flatten(model.parameters()))
    updates = []
    for index, (name, value) in enumerate(sorted(params.items())):
        sub = mx.random.key(SEED * 1000 + index)
        shape = value.shape
        noise = mx.random.normal(shape, key=sub)
        leaf = name.rsplit(".", 1)[-1]
        if "norm" in name and leaf == "weight":
            new = 1.0 + 0.1 * noise
        elif "norm" in name and leaf == "bias":
            new = 0.05 * noise
        elif leaf == "A_log":
            new = 0.5 * noise
        elif leaf == "dt_bias":
            new = 0.5 * noise
        elif name.endswith((".attn_hc.fn", ".ffn_hc.fn")):
            new = 0.2 * noise
        elif name.endswith((".attn_hc.base", ".ffn_hc.base")):
            new = 0.5 * noise
        elif name.endswith((".attn_hc.scale", ".ffn_hc.scale")):
            new = 1.0 + 0.2 * noise
        elif leaf == "index_kpool_compress_ape":
            new = noise
        elif leaf == "e_score_correction_bias":
            new = 0.1 * noise
        elif leaf == "bias":
            new = 0.05 * noise
        elif len(shape) >= 2:
            new = noise * (shape[-1] ** -0.5)
        else:
            new = 0.5 * noise
        updates.append((name, new.astype(mx.float32)))
    model.load_weights(updates)
    mx.eval(model.parameters())


def to_hf_layout(model: Model, config: ModelConfig) -> dict:
    """Write the model's parameters in the published Hugging Face layout."""
    text = config.text_config
    params = dict(tree_flatten(model.parameters()))
    hf = {}
    p = text.linear_num_heads * text.linear_head_dim
    hd = text.linear_head_dim
    nh = text.linear_num_heads
    for name, value in params.items():
        if name.startswith("vision_tower."):
            rest = name[len("vision_tower.") :]
            if rest == "patch_embed.proj.weight":
                value = value.transpose(0, 4, 1, 2, 3)
            elif rest == "downsample.weight":
                value = value.transpose(0, 3, 1, 2)
            hf["model.visual." + rest] = value
            continue
        if name == "language_model.lm_head.weight":
            hf["lm_head.weight"] = value
            continue
        rest = name[len("language_model.model.") :]
        target = "model.language_model." + rest
        for site in ("attn", "ffn"):
            for leaf in ("fn", "base", "scale"):
                target = target.replace(f".{site}_hc.{leaf}", f".hc_{site}_{leaf}")
        if rest.endswith("self_attn.qkv_proj.weight"):
            base = target[: -len("qkv_proj.weight")]
            for i, src in enumerate(("q_proj", "k_proj", "v_proj")):
                hf[f"{base}{src}.weight"] = value[i * p : (i + 1) * p]
        elif rest.endswith("self_attn.qkv_conv.conv.weight"):
            base = target[: -len("qkv_conv.conv.weight")]
            for i, src in enumerate(("q_conv1d", "k_conv1d", "v_conv1d")):
                hf[f"{base}{src}.weight"] = value[i * p : (i + 1) * p].moveaxis(1, 2)
        elif rest.endswith("self_attn.fbg_a_proj.weight"):
            base = target[: -len("fbg_a_proj.weight")]
            hf[f"{base}f_a_proj.weight"] = value[:hd]
            hf[f"{base}b_proj.weight"] = value[hd : hd + nh]
            hf[f"{base}g_a_proj.weight"] = value[hd + nh :]
        elif rest.endswith("self_attn.qkv_a_proj.weight"):
            base = target[: -len("qkv_a_proj.weight")]
            hf[f"{base}q_a_proj.weight"] = value[: text.q_lora_rank]
            hf[f"{base}kv_a_proj_with_mqa.weight"] = value[text.q_lora_rank :]
        elif rest.endswith("self_attn.embed_q.weight"):
            base = target[: -len("embed_q.weight")]
            wv = params[name.replace("embed_q", "unembed_out")]
            wk = value.swapaxes(-1, -2)
            kv_b = mx.concatenate([wk, wv], axis=1)
            hf[f"{base}kv_b_proj.weight"] = kv_b.reshape(-1, text.kv_lora_rank)
        elif rest.endswith("self_attn.unembed_out.weight"):
            continue
        elif rest.endswith("gate_up_proj.weight"):
            base = target[: -len("gate_up_proj.weight")]
            half = value.shape[0] // 2
            hf[f"{base}gate_proj.weight"] = value[:half]
            hf[f"{base}up_proj.weight"] = value[half:]
        elif ".mlp.switch_mlp." in rest:
            base, proj = target.split(".mlp.switch_mlp.")
            proj = proj[: -len(".weight")]
            for expert in range(value.shape[0]):
                hf[f"{base}.mlp.experts.{expert}.{proj}.weight"] = value[expert]
        else:
            hf[target] = value
    # One MTP layer past `num_hidden_layers`, which the loader must drop.
    mtp = f"model.language_model.layers.{text.num_hidden_layers}"
    hf[f"{mtp}.eh_proj.weight"] = mx.zeros((text.hidden_size, 2 * text.hidden_size))
    hf[f"{mtp}.enorm.weight"] = mx.ones((text.hidden_size,))
    hf[f"{mtp}.hnorm.weight"] = mx.ones((text.hidden_size,))
    return hf


def check_round_trip(model: Model, config: ModelConfig, hf: dict) -> Model:
    reloaded = Model(config)
    reloaded.load_weights(list(reloaded.sanitize(dict(hf)).items()))
    mx.eval(reloaded.parameters())
    want = dict(tree_flatten(model.parameters()))
    got = dict(tree_flatten(reloaded.parameters()))
    assert want.keys() == got.keys(), want.keys() ^ got.keys()
    for name, value in want.items():
        assert mx.array_equal(value, got[name]).item(), name
    return reloaded


def kda_fixture(model: Model, key: mx.array, out: dict) -> None:
    attn = model.language_model.model.layers[0].self_attn
    x = mx.random.normal((1, KDA_LEN, TEXT["hidden_size"]), key=key)
    prefill = attn(x)
    cache = ArraysCache(size=2)
    steps = [attn(x[:, t : t + 1], cache=cache) for t in range(KDA_LEN)]
    out["kda.x"] = x
    out["kda.prefill"] = prefill
    out["kda.decode"] = mx.concatenate(steps, axis=1)
    # The same layer with the KDA gate lower bound dropped (softplus gate).
    bound = attn.lower_bound
    attn.lower_bound = None
    out["kda.prefill_unbounded"] = attn(x)
    attn.lower_bound = bound


def indexer_fixture(model: Model, key: mx.array, out: dict) -> None:
    indexer = model.language_model.model.layers[1].self_attn.indexer
    k1, k2 = mx.random.split(key)
    x = mx.random.normal((1, INDEXER_LEN, TEXT["hidden_size"]), key=k1)
    q_resid = mx.random.normal((1, INDEXER_LEN, TEXT["q_lora_rank"]), key=k2)
    out["idx.x"] = x
    out["idx.q_resid"] = q_resid
    out["idx.topk"] = indexer(x, q_resid)
    valid_cache = KVCache()
    pool_cache = PoolingCache(indexer.index_kpool)
    rows = [
        indexer(
            x[:, :INDEXER_PREFILL],
            q_resid[:, :INDEXER_PREFILL],
            None,
            valid_cache,
            pool_cache,
            0,
        )
    ]
    for t in range(INDEXER_PREFILL, INDEXER_LEN):
        rows.append(
            indexer(x[:, t : t + 1], q_resid[:, t : t + 1], None, valid_cache, pool_cache, t)
        )
    out["idx.topk_cached"] = mx.concatenate(rows, axis=1)


def model_fixture(model: Model, key: mx.array, out: dict, expected: dict) -> None:
    lm = model.language_model
    tokens = mx.random.randint(2, 56, (PROMPT_LEN + DECODE_STEPS,), key=key)
    expected["tokens"] = tokens.tolist()
    prompt = tokens[None, :PROMPT_LEN]
    out["model.prefill"] = lm(prompt).logits

    cache = lm.make_cache()
    rows = [lm(prompt, cache=cache).logits[:, -1]]
    for t in range(PROMPT_LEN, PROMPT_LEN + DECODE_STEPS):
        rows.append(lm(tokens[None, t : t + 1], cache=cache).logits[:, -1])
    # Row 0 is the prefill's last position; rows 1.. are the decode steps.
    out["model.decode"] = mx.concatenate(rows, axis=0)

    # The `shared` layer attending densely (every causal key) instead of
    # reusing layer 1's top-k: what an implementation that ignores the
    # schedule computes.
    layer = lm.model.layers[3]
    layer_cls = type(layer)
    layer_call = layer_cls.__call__

    def dense(self, x, mask=None, cache=None, prev_topk_indices=None):
        if self is not layer:
            return layer_call(self, x, mask, cache, prev_topk_indices)
        positions = mx.arange(x.shape[1])
        causal = mx.where(positions[None, :] <= positions[:, None], positions[None, :], -1)
        return layer_call(self, x, mask, cache, causal[None].astype(mx.int32))

    layer_cls.__call__ = dense
    out["model.prefill_dense_shared"] = lm(prompt).logits
    layer_cls.__call__ = layer_call

    # Layer 1's own top-k over the prompt (the set layer 3 reuses).
    captured = {}
    attn1 = lm.model.layers[1].self_attn
    attn_call = type(attn1).__call__

    def capture(self, *a, **k):
        result = attn_call(self, *a, **k)
        if self is attn1:
            captured["topk"] = result[1]
        return result

    type(attn1).__call__ = capture
    lm(prompt)
    type(attn1).__call__ = attn_call
    out["model.layer1_topk"] = captured["topk"]


def vision_fixture(model: Model, key: mx.array, out: dict) -> None:
    patch_dim = 3 * 2 * 14 * 14
    k1, k2 = mx.random.split(key)
    two = mx.random.normal((1 * 4 * 4, patch_dim), key=k1)
    four = mx.random.normal((2 * 4 * 6, patch_dim), key=k2)
    out["vis.pixels_2f"] = two
    out["vis.out_2f"] = model.vision_tower(two, model._video_grid(mx.array([[1, 4, 4]])))
    out["vis.pixels_4f"] = four
    out["vis.out_4f"] = model.vision_tower(four, model._video_grid(mx.array([[2, 4, 6]])))
    out["vis.out_image"] = model.vision_tower(two, mx.array([[1, 4, 4]]))


def geometry_table(expected: dict) -> None:
    cases = []
    settings = {
        "patch_size": 14,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "patch_expand_factor": 1,
    }
    for frames, height, width, min_tokens, max_tokens in [
        (2, 448, 448, 16, 8000),
        (2, 480, 640, 16, 8000),
        (2, 1080, 1920, 16, 8000),
        (2, 4000, 3000, 16, 8000),
        (2, 20, 300, 16, 8000),
        (2, 50, 50, 16, 8000),
        (2, 7000, 20, 16, 8000),
        (16, 360, 640, 16, 240000),
        (32, 720, 1280, 16, 240000),
        (8, 1080, 1920, 16, 240000),
    ]:
        target_h, target_w, content_h, content_w = _resize_geometry(
            frames,
            height,
            width,
            min_image_tokens=min_tokens,
            max_image_tokens=max_tokens,
            **settings,
        )
        cases.append(
            {
                "frames": frames,
                "height": height,
                "width": width,
                "min_image_tokens": min_tokens,
                "max_image_tokens": max_tokens,
                "target": [target_h, target_w],
                "content": [content_h, content_w],
            }
        )
    expected["geometry"] = cases


def main() -> None:
    mx.random.seed(SEED)
    config = ModelConfig.from_dict(json.loads(json.dumps(CONFIG)))
    model = Model(config)
    key = mx.random.key(SEED)
    keys = mx.random.split(key, 6)
    randomize(model)
    hf = to_hf_layout(model, config)
    model = check_round_trip(model, config, hf)

    OUT.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(OUT / "model.safetensors"), hf, metadata={"format": "mlx"})
    (OUT / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")

    out: dict = {}
    expected: dict = {"reference": "Blaizzy/mlx-vlm 466069f5", "seed": SEED}
    kda_fixture(model, keys[1], out)
    indexer_fixture(model, keys[2], out)
    model_fixture(model, keys[3], out, expected)
    vision_fixture(model, keys[4], out)
    geometry_table(expected)
    mx.eval(out)
    mx.save_safetensors(str(OUT / "expected.safetensors"), out)
    (OUT / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    print(f"wrote {OUT}")
    for name, value in sorted(out.items()):
        print(f"  {name}: {tuple(value.shape)} {value.dtype}")


if __name__ == "__main__":
    main()
