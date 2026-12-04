#!/usr/bin/env python3
"""Regenerate the Qwen4-MoE (`qwen4_moe`, Qwen4-35B-A3B) layout fixtures.

Out-of-band tooling: nothing in mlxcel's request path runs Python.

The public Qwen4-35B-A3B checkpoints store one model in three tensor layouts
that no `config.json` field tells apart. This script builds one tiny float32
`qwen4_moe` model in mlx-vlm and writes it twice:

* `hf_layout.safetensors`: the Hugging Face layout (`model.language_model.*`,
  `model.visual.*`, fused `mlp.experts.gate_up_proj`, `shard_K` n-gram row
  shards with the hash-state tensors, zero-centered norms stored as `w`, a
  PyTorch-order patch embedding and depthwise convolution, one `mtp.*`
  tensor). It is checked by feeding it back through mlx-vlm's own
  `Model.sanitize` and requiring the exact parameters the model started from.
* `mlx_lm_layout.safetensors`: what ml-explore/mlx-lm#2140 and
  ml-explore/mlx-lm#2141 save. The Hugging Face tensors go through that
  branch's `Model.sanitize` and the loaded model's parameters are written
  out, which is what `mlx_lm.convert` does: bare `model.*` keys, the block
  inject merged into `input_mix_weight_down`, one n-gram table per head with
  the hash state dropped, norms folded to `1 + w`, and the vision tower under
  `model.vision_tower.*` with a 2-D patch embedding.

`reference.json` records the config and mlx-vlm's logits for a prefill plus
eight decode steps. Before anything is written, the mlx-lm model loaded from
the converted weights must reproduce those logits, so a fixture can only be
produced from two upstream implementations that agree.

Usage (both checkouts at the revisions recorded in `reference.json`):

    uv venv /tmp/q4moe && uv pip install --python /tmp/q4moe/bin/python mlx numpy
    uv pip install --python /tmp/q4moe/bin/python --no-deps -e <mlx-vlm checkout>
    uv pip install --python /tmp/q4moe/bin/python --no-deps -e <mlx-lm checkout of pull/2141/head>
    /tmp/q4moe/bin/python -I tests/fixtures/qwen4_moe/generate_fixtures.py
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

FIXTURE_DIR = Path(__file__).resolve().parent

EOS = 1
IMAGE_TOKEN, VIDEO_TOKEN, VISION_START, VISION_END = 44, 45, 46, 47

# The released text config's shape at toy size: `full_attention` layer names,
# `rope_parameters` with `rope_type` and `mrope_interleaved`, no
# `norm_topk_prob`, and an index budget small enough that the prompt below
# reaches the sparse QSA branch.
TEXT_CONFIG = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 16,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "hidden_act": "silu",
    "linear_num_value_heads": 2,
    "linear_num_key_heads": 1,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "shared_expert_intermediate_size": 12,
    "moe_intermediate_size": 8,
    "rms_norm_eps": 1e-6,
    "vocab_size": 48,
    "max_position_embeddings": 4096,
    "hc_count": 4,
    "hc_lowrank": 6,
    "full_attention_interval": 4,
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ],
    "ple_layer_ids": [2],
    "ple_embed_dim": 16,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 30,
    "make_ngram_vocab_size_divisible_by": 8,
    "split_ngram_parts": 3,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 8,
    "indexer_budget": 16,
    "indexer_compress_ratio": 4,
    "output_gate_type": "sigmoid",
    "bos_token_id": EOS,
    "eos_token_id": EOS,
    "tie_word_embeddings": False,
    "mtp_num_hidden_layers": 1,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [1, 1, 0],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
}

VISION_CONFIG = {
    "model_type": "qwen4_moe_vision",
    "depth": 1,
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_heads": 2,
    "out_hidden_size": TEXT_CONFIG["hidden_size"],
    "patch_size": 2,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 16,
    "hidden_act": "gelu_pytorch_tanh",
    "deepstack_visual_indexes": [],
}

FULL_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "language_model_only": False,
    "tie_word_embeddings": False,
    "image_token_id": IMAGE_TOKEN,
    "video_token_id": VIDEO_TOKEN,
    "vision_start_token_id": VISION_START,
    "vision_end_token_id": VISION_END,
    "text_config": TEXT_CONFIG,
    "vision_config": VISION_CONFIG,
}

# 40 tokens with two EOS inside, so the n-gram context resets mid-prompt and
# the QSA index passes its budget of four complete blocks.
PROMPT = [3, 7, 11, 12, 13, 5, 9, 21, 33, 40, 41, 2, 8, 19, 23, 29, 31, 37, EOS, 3,
          5, 7, 6, 4, 10, 14, 15, 16, 17, 18, EOS, 20, 22, 24, 25, 26, 27, 28, 30, 32]
DECODE_STEPS = 8
FIRST_SEED = 3767
# Both upstream ports run the same float32 arithmetic in a different order.
CROSS_PORT_TOLERANCE = 2e-4

ZERO_CENTERED = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)


def init_scale(name: str, shape: tuple[int, ...]) -> tuple[float, float]:
    """Scale and offset of one parameter, chosen so activations stay O(1)."""
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "A_log":
        return 0.5, 0.0
    if leaf == "dt_bias":
        return 0.5, 1.0
    if name.endswith("linear_attn.norm.weight"):
        return 0.1, 1.0
    if name.endswith(ZERO_CENTERED):
        # Stored as `w` for a `1 + w` scale. Far enough from zero that a
        # checkpoint read with the wrong fold is a visibly different model.
        return 0.3, 0.0
    if "vision_tower" in name and "norm" in name:
        return 0.1, 1.0 if leaf == "weight" else 0.0
    if "conv1d" in name:
        return 0.4, 0.0
    if "ngram_embedding" in name or name.endswith("embed_tokens.weight"):
        return 1.0, 0.0
    if leaf == "bias":
        return 0.1, 0.0
    return 1.0 / math.sqrt(shape[-1]), 0.0


def randomize(model, seed: int) -> None:
    rng = np.random.default_rng(seed)
    updates = []
    for name, value in tree_flatten(model.parameters()):
        if value.dtype != mx.float32:
            continue
        scale, offset = init_scale(name, value.shape)
        data = rng.uniform(-1.0, 1.0, size=value.shape).astype(np.float32)
        updates.append((name, mx.array(data * np.float32(scale) + np.float32(offset))))
    model.update(tree_unflatten(updates))
    mx.eval(model.parameters())


def to_hugging_face(params: dict[str, mx.array]) -> dict[str, mx.array]:
    """mlx-vlm parameter names and layouts back to the released checkpoint's."""
    out: dict[str, mx.array] = {}
    experts: dict[str, dict[str, mx.array]] = {}
    for key, value in params.items():
        if key.startswith("language_model.model."):
            key = "model.language_model." + key[len("language_model.model.") :]
        elif key.startswith("language_model.lm_head."):
            key = key[len("language_model.") :]
        elif key.startswith("vision_tower."):
            key = "model.visual." + key[len("vision_tower.") :]
        else:
            raise ValueError(f"unexpected mlx-vlm parameter {key}")

        if ".mlp.switch_mlp." in key:
            base, rest = key.split(".mlp.switch_mlp.")
            experts.setdefault(base, {})[rest.removesuffix(".weight")] = value
            continue
        if ".ngram_embedding.shards." in key:
            key = key.replace(".ngram_embedding.shards.", ".ngram_embedding.shard_")
        if key.endswith("conv1d.weight"):
            value = value.moveaxis(1, 2)  # mlx (C, K, 1) to torch (C, 1, K)
        if key.endswith("patch_embed.proj.weight"):
            value = value.transpose(0, 4, 1, 2, 3)  # to torch (O, C, T, H, W)
        out[key] = value
    for base, parts in experts.items():
        out[f"{base}.mlp.experts.gate_up_proj"] = mx.concatenate(
            [parts["gate_proj"], parts["up_proj"]], axis=-2
        )
        out[f"{base}.mlp.experts.down_proj"] = parts["down_proj"]
    # The released checkpoint also carries the MTP head; one tensor is enough
    # to show every loader drops it.
    out["mtp.fc_hidden.weight"] = mx.zeros((2, 2), dtype=mx.float32)
    mx.eval(out)
    return out


def run(forward, prompt: list[int]) -> tuple[np.ndarray, list[int], list[np.ndarray]]:
    """Prefill logits, the greedy tokens fed back, and each decode step's logits."""
    logits = forward(mx.array([prompt], dtype=mx.int32))
    prefill = np.array(logits[0].astype(mx.float32))
    token = int(np.argmax(prefill[-1]))
    tokens, steps = [], []
    for _ in range(DECODE_STEPS):
        tokens.append(token)
        step = np.array(forward(mx.array([[token]], dtype=mx.int32))[0, -1].astype(mx.float32))
        steps.append(step)
        token = int(np.argmax(step))
    return prefill, tokens, steps


def git_revision(module) -> str:
    root = Path(module.__file__).resolve().parent.parent
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> None:
    import mlx_lm
    import mlx_vlm
    from mlx_lm.models.qwen4_exp.model import Model as LmModel
    from mlx_lm.models.qwen4_exp.model import ModelArgs as LmArgs
    from mlx_vlm.models.qwen4_moe import Model as VlmModel
    from mlx_vlm.models.qwen4_moe import ModelConfig as VlmConfig

    def build(seed: int):
        vlm = VlmModel(VlmConfig.from_dict(json.loads(json.dumps(FULL_CONFIG))))
        vlm.eval()
        randomize(vlm, seed=seed)
        vlm_params = dict(tree_flatten(vlm.parameters()))
        hf = to_hugging_face(vlm_params)

        # The Hugging Face tensors must be what mlx-vlm's own sanitize turns
        # back into the parameters the model holds.
        restored = vlm.sanitize(dict(hf))
        assert set(restored) == set(vlm_params), sorted(set(restored) ^ set(vlm_params))
        for key, value in vlm_params.items():
            assert mx.array_equal(restored[key], value), key

        cache = vlm.language_model.make_cache()
        prefill, tokens, steps = run(
            lambda ids: vlm.language_model(ids, cache=cache).logits, PROMPT
        )

        lm = LmModel(LmArgs.from_dict(json.loads(json.dumps(FULL_CONFIG))))
        lm.eval()
        lm.load_weights(list(lm.sanitize(dict(hf)).items()), strict=True)
        mx.eval(lm.parameters())
        lm_cache = lm.make_cache()
        lm_prefill, lm_tokens, lm_steps = run(lambda ids: lm(ids, cache=lm_cache), PROMPT)
        cross = max(
            float(np.abs(lm_prefill - prefill).max()),
            max(float(np.abs(a - b).max()) for a, b in zip(lm_steps, steps)),
        )
        return hf, lm, prefill, tokens, steps, lm_tokens, cross

    # QSA scores are a sum of ReLUs, so in a toy model several blocks can score
    # exactly zero at the top-k cut, and the two ports break that tie
    # differently (mlx-vlm partitions `scores`, mlx-lm `-scores`). A real
    # checkpoint does not sit on such ties, and a fixture that did would test
    # tie-breaking rather than the layout. Take the first seed where the two
    # ports agree everywhere, sparse positions included.
    for seed in range(FIRST_SEED, FIRST_SEED + 64):
        hf, lm, prefill, tokens, steps, lm_tokens, cross = build(seed)
        if lm_tokens == tokens and cross < CROSS_PORT_TOLERANCE:
            break
        print(f"seed {seed}: ports disagree by {cross:.3e} (a zero-score top-k tie), skipped")
    else:
        raise SystemExit("no seed in range gives agreeing ports")

    lm_params = dict(tree_flatten(lm.parameters()))
    mx.save_safetensors(str(FIXTURE_DIR / "hf_layout.safetensors"), hf)
    mx.save_safetensors(
        str(FIXTURE_DIR / "mlx_lm_layout.safetensors"), lm_params, metadata={"format": "mlx"}
    )
    reference = {
        "provenance": {
            "mlx": importlib.metadata.version("mlx"),
            "mlx_vlm": {
                "repository": "https://github.com/Neywa-Labs/mlx-vlm",
                "revision": git_revision(mlx_vlm),
            },
            "mlx_lm": {
                "repository": "https://github.com/ml-explore/mlx-lm",
                "pull_request": "ml-explore/mlx-lm#2141 (stacked on ml-explore/mlx-lm#2140)",
                "revision": git_revision(mlx_lm),
            },
            "reference": "mlx-vlm",
            "seed": seed,
            "mlx_lm_vs_mlx_vlm_max_abs_logit_diff": cross,
        },
        "config": FULL_CONFIG,
        "prompt": PROMPT,
        "prefill_logits": prefill.reshape(-1).tolist(),
        "decode_tokens": tokens,
        "decode_logits": [step.tolist() for step in steps],
        "layouts": {
            "hf_layout.safetensors": sorted(hf),
            "mlx_lm_layout.safetensors": sorted(lm_params),
        },
    }
    (FIXTURE_DIR / "reference.json").write_text(json.dumps(reference, indent=1) + "\n")
    print(f"mlx-lm vs mlx-vlm max |logit diff| = {cross:.3e}")
    for name in ("hf_layout.safetensors", "mlx_lm_layout.safetensors", "reference.json"):
        print(f"{name}: {(FIXTURE_DIR / name).stat().st_size} bytes")


if __name__ == "__main__":
    main()
