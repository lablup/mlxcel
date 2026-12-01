"""Independent float64 RWKV7 reference and synthetic XLA fixtures (issue #3355).

The HF remote code (`modeling_rwkv7.py`) routes its time mix through the `fla`
Triton kernels, which cannot run on CPU, so the whole-model oracle for the
OpenXLA gate is mlxcel's own MLX eager model. This script is the operator-level
cross-check: it re-implements the reference forward in float64 directly from
`src/models/rwkv7.rs` (the MLX eager model), writes a tiny synthetic checkpoint
under the literal fla-hub HF tensor names, and records the greedy trajectory
with its per-step logits for `tests/xla_rwkv7.rs`.

Every semantic that the emitter must reproduce is exercised by the fixture:

* a prompt longer than one WKV7 scan chunk (the recurrence crosses a chunk
  boundary), and a shorter one;
* distinct `x_r/x_w/x_k/x_v/x_a/x_g` shifts and non-trivial `w_lora` / `a_lora`
  / `g_lora` / `v_lora` (the value residual) contributions;
* the layer-0 pre-norm and the untied LM head.

Run with the shared oracle venv (torch 2.12.1+cpu):
    python spike/openxla/rwkv7_oracle.py --out spike/openxla/rwkv7_reference/synthetic-fixture
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

torch.set_default_dtype(torch.float64)

DECAY_COEF = 0.606531
L2_EPS = 1e-7
GROUP_NORM_EPS = 6.4e-4

CONFIG = {
    "model_type": "rwkv7",
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_hidden_layers": 2,
    "vocab_size": 24,
    "head_dim": 4,
    "num_heads": 5,  # deliberately not hidden/head_dim, like the 0.1B export
    "a_low_rank_dim": 3,
    "v_low_rank_dim": 2,
    "gate_low_rank_dim": 3,
    "decay_low_rank_dim": 2,
    "norm_eps": 1e-5,
    "hidden_act": "sqrelu",
    "tie_word_embeddings": False,
    "xla_chunk_size": 4,
}

H = CONFIG["hidden_size"]
D = CONFIG["head_dim"]
HEADS = H // D
INTER = CONFIG["intermediate_size"]
VOCAB = CONFIG["vocab_size"]
LAYERS = CONFIG["num_hidden_layers"]
RANKS = {
    "w_lora": CONFIG["decay_low_rank_dim"],
    "a_lora": CONFIG["a_low_rank_dim"],
    "v_lora": CONFIG["v_low_rank_dim"],
    "g_lora": CONFIG["gate_low_rank_dim"],
}


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


def lora(w: dict, prefix: str, x: torch.Tensor, act: str) -> torch.Tensor:
    h = x @ w[f"{prefix}.lora.0.weight"].T
    if act == "tanh":
        h = torch.tanh(h)
    elif act == "sigmoid":
        h = torch.sigmoid(h)
    out = h @ w[f"{prefix}.lora.2.weight"].T
    bias = w.get(f"{prefix}.lora.2.bias")
    return out + bias if bias is not None else out


def group_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # LayerNormPerHead: mean/variance over the head width, eps 6.4e-4.
    mean = x.mean(-1, keepdim=True)
    centered = x - mean
    var = centered.pow(2).mean(-1, keepdim=True)
    normed = centered / torch.sqrt(var + GROUP_NORM_EPS)
    return normed * w + b


def token_shift(x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    return torch.cat([state[None, :], x[:-1, :]], dim=0)


def time_mix(w: dict, prefix: str, x, shift, v_first, layer):
    a = prefix
    prev = token_shift(x, shift)
    xx = prev - x
    shifted = {}
    for name in ("r", "w", "k", "v", "a", "g"):
        vector = w[f"{a}x_{name}"].reshape(-1)
        shifted[name] = x + xx * vector
    key = (shifted["k"] @ w[f"{a}k_proj.weight"].T).reshape(-1, HEADS, D)
    value = (shifted["v"] @ w[f"{a}v_proj.weight"].T).reshape(-1, HEADS, D)
    r = (shifted["r"] @ w[f"{a}r_proj.weight"].T).reshape(-1, HEADS, D)
    iclr = sigmoid(lora(w, f"{a}a_lora", shifted["a"], "none")).reshape(-1, HEADS, D)
    gate = lora(w, f"{a}g_lora", shifted["g"], "sigmoid")
    if layer == 0:
        v_first_out = value.clone()
    else:
        vv = sigmoid(lora(w, f"{a}v_lora", shifted["v"], "none")).reshape(-1, HEADS, D)
        value = value + (v_first - value) * vv
        v_first_out = v_first
    decay = sigmoid(lora(w, f"{a}w_lora", shifted["w"], "tanh")).reshape(-1, HEADS, D)
    decay = torch.exp(-DECAY_COEF * decay)
    kk = key * w[f"{a}k_k"].reshape(HEADS, D)
    kk = kk / torch.maximum(kk.pow(2).sum(-1, keepdim=True).sqrt(), torch.tensor(L2_EPS, dtype=torch.float64))
    key_adjusted = key * (1.0 + (iclr - 1.0) * w[f"{a}k_a"].reshape(HEADS, D))
    return {
        "r": r,
        "w": decay,
        "k": key_adjusted,
        "v": value,
        "a": -kk,
        "b": kk * iclr,
        "key": key,
        "gate": gate,
        "v_first": v_first_out,
    }


def wkv_step(t: dict, state: torch.Tensor):
    # S' = S diag(w) + (S a) b^T + v k^T; y = S' r, applied one timestep at a
    # time exactly as the MLX eager model does (the recurrence is sequential).
    ys = []
    current = state
    for step in range(t["r"].shape[0]):
        a, b_vec = t["a"][step], t["b"][step]
        v, k = t["v"][step], t["k"][step]
        sa = (current @ a[..., None]).squeeze(-1)
        sab = sa[..., :, None] * b_vec[..., None, :]
        vk = v[..., :, None] * k[..., None, :]
        kept = current * t["w"][step][..., None, :]
        current = kept + vk + sab
        ys.append((current @ t["r"][step][..., None]).squeeze(-1))
    return torch.stack(ys, dim=0), current


def forward(w: dict, tokens: list[int]) -> torch.Tensor:
    x = w["model.embeddings.weight"][torch.tensor(tokens)]
    shifts = [(torch.zeros(H), torch.zeros(H)) for _ in range(LAYERS)]
    states = [torch.zeros(HEADS, D, D) for _ in range(LAYERS)]
    v_first = None
    for layer in range(LAYERS):
        p = f"model.layers.{layer}."
        a = f"{p}attn."
        if layer == 0:
            x = rms(x, w[f"{p}pre_norm.weight"], CONFIG["norm_eps"])
        hn = rms(x, w[f"{p}attn_norm.weight"], CONFIG["norm_eps"])
        t = time_mix(w, a, hn, shifts[layer][0], v_first, layer)
        y, states[layer] = wkv_step(t, states[layer])
        y = group_norm(y, w[f"{a}g_norm.weight"].reshape(HEADS, D),
                       w[f"{a}g_norm.bias"].reshape(HEADS, D))
        rk = (t["r"] * t["key"] * w[f"{a}r_k"].reshape(HEADS, D)).sum(-1, keepdim=True)
        y = (y + rk * t["v"]).reshape(-1, H) * t["gate"]
        x = x + y @ w[f"{a}o_proj.weight"].T
        hf = rms(x, w[f"{p}ffn_norm.weight"], CONFIG["norm_eps"])
        prev = token_shift(hf, shifts[layer][1])
        xx = hf + (prev - hf) * w[f"{p}ffn.x_k"].reshape(-1)
        key = xx @ w[f"{p}ffn.key.weight"].T
        relu2 = torch.relu(key).pow(2)
        x = x + relu2 @ w[f"{p}ffn.value.weight"].T
        v_first = t["v_first"]
        shifts[layer] = (hn[-1].clone(), hf[-1].clone())
    x = rms(x, w["model.norm.weight"], CONFIG["norm_eps"])
    return (x @ w["lm_head.weight"].T)[-1]


def random_weights(gen: torch.Generator) -> dict[str, torch.Tensor]:
    def r(*shape, scale=0.15):
        return (torch.rand(*shape, generator=gen) * 2 - 1) * scale

    def pos(*shape, scale=0.1):
        return torch.rand(*shape, generator=gen) * scale + 0.5

    w = {
        "model.embeddings.weight": r(VOCAB, H, scale=0.4),
        "model.norm.weight": pos(H, scale=0.2),
        "lm_head.weight": r(VOCAB, H, scale=0.4),
    }
    for layer in range(LAYERS):
        p = f"model.layers.{layer}."
        a = f"{p}attn."
        w[f"{p}attn_norm.weight"] = pos(H, scale=0.2)
        w[f"{p}ffn_norm.weight"] = pos(H, scale=0.2)
        if layer == 0:
            w[f"{p}pre_norm.weight"] = pos(H, scale=0.2)
        for name in ("r", "w", "k", "v", "a", "g"):
            w[f"{a}x_{name}"] = r(1, 1, H, scale=0.3)
        w[f"{a}k_k"] = pos(H, scale=0.2)
        w[f"{a}k_a"] = r(H, scale=0.2)
        w[f"{a}r_k"] = r(HEADS, D, scale=0.3)
        for name in ("r_proj", "k_proj", "v_proj", "o_proj"):
            w[f"{a}{name}.weight"] = r(H, H)
        w[f"{a}g_norm.weight"] = pos(H, scale=0.2)
        w[f"{a}g_norm.bias"] = r(H, scale=0.1)
        for name, rank in RANKS.items():
            if name == "v_lora" and layer == 0:
                continue
            w[f"{a}{name}.lora.0.weight"] = r(rank, H)
            w[f"{a}{name}.lora.2.weight"] = r(H, rank)
            if name != "g_lora":
                w[f"{a}{name}.lora.2.bias"] = r(H, scale=0.1)
        w[f"{p}ffn.key.weight"] = r(INTER, H)
        w[f"{p}ffn.value.weight"] = r(H, INTER)
        w[f"{p}ffn.x_k"] = r(H, scale=0.3)
    return w


def trajectory(w: dict, prompt: list[int], steps: int) -> dict:
    logits = []
    generated = []
    tokens = list(prompt)
    for _ in range(steps):
        row = forward(w, tokens)
        logits.append([float(x) for x in row])
        token = int(torch.argmax(row))
        generated.append(token)
        tokens.append(token)
    return {"prompt": prompt, "generated": generated, "logits": logits}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3355)
    args = parser.parse_args()
    gen = torch.Generator().manual_seed(args.seed)
    w = random_weights(gen)
    model = args.out / "synthetic"
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
    # The reference computes in float64; the checkpoint is f32 (the dtype the
    # XLA loader widens every checkpoint to).
    save_file({name: tensor.float().contiguous() for name, tensor in w.items()},
              str(model / "model.safetensors"))
    cases = [
        trajectory(w, [3], 1),                        # a single row: no scan composition
        trajectory(w, [3, 7], 1),                     # two rows inside one chunk
        trajectory(w, [3, 7, 11], 1),                 # three rows inside one chunk
        trajectory(w, [3, 7, 11, 2], 1),              # a full chunk
        trajectory(w, [3, 7, 11, 2, 19], 6),          # crosses the chunk boundary

        trajectory(w, [1, 5], 4),                     # shorter than one chunk
        trajectory(w, [9, 0, 12, 4, 21, 6, 8], 3),    # longer prompt, short decode
    ]
    (args.out / "oracle.json").write_text(json.dumps(cases) + "\n")
    print(f"wrote {model} and {args.out / 'oracle.json'}")


if __name__ == "__main__":
    main()
