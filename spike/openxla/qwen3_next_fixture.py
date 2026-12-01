#!/usr/bin/env python3
"""Build the tiny synthetic Qwen3-Next checkpoint for the OpenXLA gates (issue #3353).

Four layers: three GatedDeltaNet (`linear_attention`) layers and one gated full
attention layer, a softmax-routed MoE (four experts plus a gated shared expert)
on the odd layers and a dense SwiGLU MLP on the even ones. The weights are
deterministic (a small arithmetic seed, no RNG) so the checkpoint and every
downstream token stream are reproducible from this file alone.

The file carries BOTH expert layouts so it loads under either reader:

* ``mlp.switch_mlp.{gate,up,down}_proj`` -- the mlx-lm stacked layout the
  mlxcel OpenXLA loader reads (`MoeConfig.weight_prefix = "mlp"`).
* ``mlp.experts.{gate_up,down}_proj`` -- the fused layout transformers'
  ``Qwen3NextExperts`` reads, so ``spike/openxla/qwen3_next_oracle.py`` can
  produce an HF reference for the same weights.

Usage:
    python3 spike/openxla/qwen3_next_fixture.py --out /tmp/qwen3-next-tiny
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from safetensors.numpy import save_file

# Dimensions shared with `tests/xla_hybrid_qwen3_next.rs`.
HIDDEN = 16
VOCAB = 32
LAYERS = 4
N_Q = 4
N_KV = 2
HEAD_DIM = 8
INTER = 24
HK = 2
HV = 4
DK = 8
DV = 8
KERNEL = 4
KEY_DIM = HK * DK
VALUE_DIM = HV * DV
CONV_DIM = 2 * KEY_DIM + VALUE_DIM
EXPERTS = 4
TOP_K = 2
EXPERT_INTER = 12
SHARED_INTER = 20
EOS = 31
# Layer 3 is the full-attention layer (3 delta + 1 attention).
LAYER_TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
MOE_LAYERS = {1, 3}

CONFIG = {
    "architectures": ["Qwen3NextForCausalLM"],
    "model_type": "qwen3_next",
    "hidden_size": HIDDEN,
    "num_hidden_layers": LAYERS,
    "intermediate_size": INTER,
    "num_attention_heads": N_Q,
    "num_key_value_heads": N_KV,
    "head_dim": HEAD_DIM,
    "vocab_size": VOCAB,
    "max_position_embeddings": 32,
    "rms_norm_eps": 1e-5,
    "hidden_act": "silu",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "tie_word_embeddings": True,
    "use_cache": True,
    "eos_token_id": EOS,
    "linear_num_key_heads": HK,
    "linear_num_value_heads": HV,
    "linear_key_head_dim": DK,
    "linear_value_head_dim": DV,
    "linear_conv_kernel_dim": KERNEL,
    "num_experts": EXPERTS,
    "num_experts_per_tok": TOP_K,
    "decoder_sparse_step": 2,
    "moe_intermediate_size": EXPERT_INTER,
    "shared_expert_intermediate_size": SHARED_INTER,
    "norm_topk_prob": True,
    "mlp_only_layers": [],
    "layer_types": LAYER_TYPES,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
    },
}


def values(elements: int, seed: int, scale: float) -> np.ndarray:
    """Deterministic small values in `[-scale, scale]`."""
    index = np.arange(elements, dtype=np.int64)
    return ((((index * 7 + seed * 13) % 31) - 15) / 15.0 * scale).astype(np.float32)


def positive(elements: int, seed: int, lo: float, hi: float) -> np.ndarray:
    index = np.arange(elements, dtype=np.int64)
    frac = ((index * 5 + seed * 3) % 11) / 10.0
    return (lo + (hi - lo) * frac).astype(np.float32)


def build() -> dict[str, np.ndarray]:
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": values(VOCAB * HIDDEN, 1, 0.8).reshape(VOCAB, HIDDEN),
        "model.norm.weight": positive(HIDDEN, 2, 0.6, 1.4),
    }
    for layer in range(LAYERS):
        p = f"model.layers.{layer}."
        s = 10 * (layer + 1)
        tensors[p + "input_layernorm.weight"] = positive(HIDDEN, s, 0.6, 1.4)
        tensors[p + "post_attention_layernorm.weight"] = positive(HIDDEN, s + 1, 0.6, 1.4)
        if LAYER_TYPES[layer] == "linear_attention":
            qkvz = 2 * KEY_DIM + 2 * VALUE_DIM
            tensors[p + "linear_attn.in_proj_qkvz.weight"] = values(
                qkvz * HIDDEN, s + 2, 0.35
            ).reshape(qkvz, HIDDEN)
            tensors[p + "linear_attn.in_proj_ba.weight"] = values(
                2 * HV * HIDDEN, s + 3, 0.35
            ).reshape(2 * HV, HIDDEN)
            tensors[p + "linear_attn.conv1d.weight"] = values(
                CONV_DIM * 1 * KERNEL, s + 4, 0.6
            ).reshape(CONV_DIM, 1, KERNEL)
            tensors[p + "linear_attn.dt_bias"] = positive(HV, s + 5, 0.05, 0.4)
            tensors[p + "linear_attn.A_log"] = positive(HV, s + 6, 0.2, 1.5)
            tensors[p + "linear_attn.norm.weight"] = positive(DV, s + 7, 0.6, 1.4)
            tensors[p + "linear_attn.out_proj.weight"] = values(
                HIDDEN * VALUE_DIM, s + 8, 0.35
            ).reshape(HIDDEN, VALUE_DIM)
        else:
            tensors[p + "self_attn.q_proj.weight"] = values(
                N_Q * 2 * HEAD_DIM * HIDDEN, s + 2, 0.3
            ).reshape(N_Q * 2 * HEAD_DIM, HIDDEN)
            tensors[p + "self_attn.k_proj.weight"] = values(
                N_KV * HEAD_DIM * HIDDEN, s + 3, 0.3
            ).reshape(N_KV * HEAD_DIM, HIDDEN)
            tensors[p + "self_attn.v_proj.weight"] = values(
                N_KV * HEAD_DIM * HIDDEN, s + 4, 0.3
            ).reshape(N_KV * HEAD_DIM, HIDDEN)
            tensors[p + "self_attn.o_proj.weight"] = values(
                HIDDEN * N_Q * HEAD_DIM, s + 5, 0.3
            ).reshape(HIDDEN, N_Q * HEAD_DIM)
            tensors[p + "self_attn.q_norm.weight"] = positive(HEAD_DIM, s + 6, 0.6, 1.4)
            tensors[p + "self_attn.k_norm.weight"] = positive(HEAD_DIM, s + 7, 0.6, 1.4)
        if layer in MOE_LAYERS:
            gate = values(EXPERTS * EXPERT_INTER * HIDDEN, s + 9, 0.2).reshape(
                EXPERTS, EXPERT_INTER, HIDDEN
            )
            up = values(EXPERTS * EXPERT_INTER * HIDDEN, s + 10, 0.2).reshape(
                EXPERTS, EXPERT_INTER, HIDDEN
            )
            down = values(EXPERTS * HIDDEN * EXPERT_INTER, s + 11, 0.2).reshape(
                EXPERTS, HIDDEN, EXPERT_INTER
            )
            tensors[p + "mlp.gate.weight"] = values(EXPERTS * HIDDEN, s + 12, 0.25).reshape(
                EXPERTS, HIDDEN
            )
            # mlx-lm stacked layout (the mlxcel loader reads this).
            tensors[p + "mlp.switch_mlp.gate_proj.weight"] = gate
            tensors[p + "mlp.switch_mlp.up_proj.weight"] = up
            tensors[p + "mlp.switch_mlp.down_proj.weight"] = down
            # HF fused layout (transformers' Qwen3NextExperts reads this).
            tensors[p + "mlp.experts.gate_up_proj"] = np.concatenate([gate, up], axis=1)
            tensors[p + "mlp.experts.down_proj"] = down
            tensors[p + "mlp.shared_expert.gate_proj.weight"] = values(
                SHARED_INTER * HIDDEN, s + 13, 0.2
            ).reshape(SHARED_INTER, HIDDEN)
            tensors[p + "mlp.shared_expert.up_proj.weight"] = values(
                SHARED_INTER * HIDDEN, s + 14, 0.2
            ).reshape(SHARED_INTER, HIDDEN)
            tensors[p + "mlp.shared_expert.down_proj.weight"] = values(
                HIDDEN * SHARED_INTER, s + 15, 0.2
            ).reshape(HIDDEN, SHARED_INTER)
            tensors[p + "mlp.shared_expert_gate.weight"] = values(HIDDEN, s + 16, 0.25).reshape(
                1, HIDDEN
            )
        else:
            tensors[p + "mlp.gate_proj.weight"] = values(
                INTER * HIDDEN, s + 9, 0.25
            ).reshape(INTER, HIDDEN)
            tensors[p + "mlp.up_proj.weight"] = values(
                INTER * HIDDEN, s + 10, 0.25
            ).reshape(INTER, HIDDEN)
            tensors[p + "mlp.down_proj.weight"] = values(
                HIDDEN * INTER, s + 11, 0.25
            ).reshape(HIDDEN, INTER)
    return tensors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="output checkpoint directory")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)
    tensors = build()
    # A tiny fixed-vocab tokenizer by id is enough; the oracle feeds ids directly.
    save_file(tensors, os.path.join(args.out, "model.safetensors"))
    print(f"wrote {len(tensors)} tensors to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
