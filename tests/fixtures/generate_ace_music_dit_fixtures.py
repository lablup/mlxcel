#!/usr/bin/env python3
"""Reference outputs for the ACE-Music DiT port and the shared parts under it.

Run with the environment of ACE-Music-V1-Flash (https://github.com/ACE-Music/
ACE-Music-V1-Flash, commit d51f48d9; mlx 0.32.5) and a checkout of it on
PYTHONPATH:

    PYTHONPATH=<checkout> python tests/fixtures/generate_ace_music_dit_fixtures.py \
        --tokenizer <checkpoint>/dit/tokenizer

The models are tiny and their weights are not stored: `det` is a closed form
that `imagegen::testing::det` repeats in Rust, keyed by tensor name. Upstream's
own classes compute every value here. Two things are replaced to make that
possible: the refiner extractor, which hard-codes 24 layers of width 2048, and
the tokenizer of the tiny model.

Writes, under tests/fixtures/:
    qwen3_5_sequence_tower/refs.safetensors  Gated Delta Net and tower outputs
    ace_music_dit/refs.safetensors           encoder, velocity and latent outputs
    ace_music_dit/refs.json                  configs, prompts, token ids, and the
                                             distance of upstream's BF16 results
                                             from its own float32 results
    diffusion/ab3_apg.json                   solver and guidance values
"""

import argparse
import json
import os
import tempfile
import types
from pathlib import Path

import mlx.core as mx
import numpy as np

import acemusic.backend.mlx.dit as dit
from acemusic.lm.conditions import Condition, format_condition
from acemusic.solver import ab3, ab_weights

OUT = Path(__file__).resolve().parent
NATIVE = mx.bfloat16
LAYER = {
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "full_attention_interval": 4,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
        "type": "default",
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
    },
}
CONFIG = {
    "patch_size": 1,
    "tower": {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 8, **LAYER},
    "text_tower": {
        "hidden_size": 128,
        "intermediate_size": 192,
        "num_hidden_layers": 4,
        "vocab_size": 50,
        **LAYER,
    },
    "sampler": {
        "guidance_mode": "apg",
        "shift": 3.0,
        "apg_momentum": -0.75,
        "apg_eta": 0.5,
        "apg_norm_threshold": 2.5,
        "cfg_interval_start": 0.0,
        "cfg_interval_end": 1.0,
        "num_steps": 50,
    },
}
CAPTION_IDS = [3, 17, 4, 4, 41, 0, 9, 26, 33, 12, 49]
LYRIC_IDS = [7, 21, 8, 30, 2, 45, 11]
TOKENS = [5, 32767, 0, 812, 4096, 31000, 77, 77, 1234, 20000, 9, 15000, 640]


def fnv1a32(text):
    h = 0x811C9DC5
    for b in text.encode():
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def det(name, shape, scale=1.0, offset=0.0):
    """Closed-form tensor keyed by ``name``; `imagegen::testing::det` in Rust."""
    phase = (fnv1a32(name) % 6283) / 1000.0
    i = np.arange(int(np.prod(shape)), dtype=np.float64)
    v = (np.sin(0.37 * i + phase) + 0.5 * np.cos(1.13 * i + 2.0 * phase)) / 1.5
    return mx.array((offset + scale * v).astype(np.float32).reshape(shape))


def tensor(name, shape):
    """A weight; `tiny_weight` in qwen3_5_sequence_tower_tests.rs is the same rule."""
    if name.endswith("linear_attn.norm.weight"):
        scale, offset = 0.2, 1.0
    elif name.endswith("norm.weight"):
        scale, offset = 0.2, 0.0
    elif name.endswith("refiner_scale"):
        scale, offset = 0.1, 0.5
    elif name.endswith((".A_log", "conv1d.weight")) or "embed" in name.split(".")[-2:][0]:
        scale, offset = 0.5, 0.2
    elif name.endswith(".weight"):
        scale, offset = 0.8 / np.sqrt(shape[1]), 0.0
    else:
        scale, offset = 0.3, 0.0
    value = det(name, shape, scale, offset)
    wide = name.endswith("refiner_scale") or name == "silence_latents"
    return value if wide else value.astype(NATIVE)


def tower_shapes(c, prefix):
    h, ff = c["hidden_size"], c["intermediate_size"]
    head = c["head_dim"]
    q, kv = c["num_attention_heads"] * head, c["num_key_value_heads"] * head
    lh = c["linear_num_value_heads"]
    k, v = c["linear_num_key_heads"] * c["linear_key_head_dim"], lh * c["linear_value_head_dim"]
    out = {}
    for i in range(c["num_hidden_layers"]):
        p = f"{prefix}layers.{i}."
        out |= {
            p + "input_layernorm.weight": (h,),
            p + "post_attention_layernorm.weight": (h,),
            p + "mlp.gate_proj.weight": (ff, h),
            p + "mlp.up_proj.weight": (ff, h),
            p + "mlp.down_proj.weight": (h, ff),
        }
        if (i + 1) % c["full_attention_interval"]:
            out |= {
                p + "linear_attn.in_proj_qkv.weight": (2 * k + v, h),
                p + "linear_attn.in_proj_z.weight": (v, h),
                p + "linear_attn.in_proj_b.weight": (lh, h),
                p + "linear_attn.in_proj_a.weight": (lh, h),
                p + "linear_attn.out_proj.weight": (h, v),
                p + "linear_attn.conv1d.weight": (2 * k + v, 1, c["linear_conv_kernel_dim"]),
                p + "linear_attn.A_log": (lh,),
                p + "linear_attn.dt_bias": (lh,),
                p + "linear_attn.norm.weight": (c["linear_value_head_dim"],),
            }
        else:
            out |= {
                p + "self_attn.q_proj.weight": (2 * q, h),
                p + "self_attn.k_proj.weight": (kv, h),
                p + "self_attn.v_proj.weight": (kv, h),
                p + "self_attn.o_proj.weight": (h, q),
                p + "self_attn.q_norm.weight": (head,),
                p + "self_attn.k_norm.weight": (head,),
            }
    return out


def checkpoint():
    c, t = CONFIG["tower"], CONFIG["text_tower"]
    h, th = c["hidden_size"], t["hidden_size"]
    shapes = tower_shapes(c, "model.transformer.")
    for i in range(2, 8):
        p = f"model.transformer.layers.{i}."
        shapes |= {p + "refiner_key": (16, h), p + "refiner_value": (16, h), p + "refiner_scale": ()}
    for e in ("prompt_encoder", "lyrics_encoder"):
        shapes |= tower_shapes(t, e + ".transformer.")
        shapes |= {e + ".norm.weight": (th,), e + ".embed_tokens.weight": (t["vocab_size"], th)}
    for name, out, inp in (
        ("target_proj", h, 128),
        ("src_proj", h, 128),
        ("flow_head", 128, h),
        ("prompt_proj", h, th),
        ("lyric_proj", h, th),
        ("t_embed.mlp.0", h, 256),
        ("t_embed.mlp.2", h, h),
    ):
        shapes |= {f"model.{name}.weight": (out, inp), f"model.{name}.bias": (out,)}
    shapes |= {
        "model.final_norm.weight": (h,),
        "model.proj_in.weight": (h, 4 * h, 1),
        "model.proj_in.bias": (h,),
        "model.proj_out.weight": (h, h, 1),
        "model.proj_out.bias": (h,),
        "model.embeddings.ace_music_token_embed.weight": (32768, 4),
        "model.embeddings.ace_music_token_proj.weight": (h, 4),
        "model.embeddings.mask_embed.weight": (2, h),
        "model.embeddings.time_embed.weight": (200, h),
        "model.vocal_ref_encoder.null_token": (1, 1, h),
        "prompt_null_emb": (1, th),
        "lyrics_null_emb": (1, th),
        "silence_latents": (1, 10, 128),
    }
    return {name: tensor(name, shape) for name, shape in shapes.items()}


def refiner_constants(weights, config, *, bidirectional):
    """Upstream's extractor without its hard-coded geometry."""
    result = {}
    for i in range(config["num_hidden_layers"]):
        if f"layers.{i}.refiner_key" not in weights:
            continue
        key, value, scale = (weights.pop(f"layers.{i}.refiner_{f}") for f in ("key", "value", "scale"))
        attention = (i + 1) % config["full_attention_interval"] == 0
        heads = config["num_attention_heads" if attention else "linear_num_key_heads"]
        views = [x.reshape(16, heads, -1).transpose(1, 0, 2) for x in (key, value)]
        result[i] = (*views, scale)
    return result


class Wide:
    """`mlx.core` for upstream's module with BF16 replaced by float32."""

    bfloat16 = mx.float32

    def __getattr__(self, name):
        return getattr(mx, name)

    @staticmethod
    def load(path):
        return {
            k: v.astype(mx.float32) if v.dtype == mx.bfloat16 else v for k, v in mx.load(path).items()
        }


class TinyTokenizer:
    def __call__(self, text, truncation, max_length):
        return {"input_ids": CAPTION_IDS if max_length == 512 else LYRIC_IDS}


def build(assets, bits, wide=False):
    import transformers

    os.environ["ACEMUSIC_WEIGHT_BITS"] = str(bits)
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: TinyTokenizer())
    dit._refiner_constants = refiner_constants
    dit.mx = Wide() if wide else mx
    return dit.AceMusicFlashDiT(assets)


REQUEST = {"caption": "c", "lyrics": "la la", "duration_seconds": 1.0, "vocal_language": "en"}


def run(model):
    """Every reference of the DiT, in the model's own precision."""
    refs = {}
    (caption, lyrics), _ = model.conditions(REQUEST)
    refs["caption"], refs["lyrics"] = caption, lyrics

    captured = []
    forward = model.forward

    def spy(*args):
        out = forward(*args)
        if not captured:
            captured.append(args)
        return out

    reference = det("reference", (6, 128))
    noise = det("noise", (13, 128))
    none = mx.zeros((0, 128))
    for name, frames, ref, options in (
        ("whole_odd", 13, none, {"full_context": True, "redo": 0, "scale": 1.0}),
        ("whole_even_guided", 12, none, {"full_context": True, "redo": 0, "scale": 3.0}),
        ("window", 13, none, {"redo": 0, "scale": 1.0}),
        ("window_redo", 13, reference, {"redo": 3, "scale": 1.0}),
        ("window_locked_guided", 13, reference, {"redo": 0, "scale": 2.0}),
    ):
        captured.clear()
        model.forward = spy
        latents, _ = model.generate(
            TOKENS[:frames], REQUEST, ref, seed=0, steps=15, noise=noise[:frames], **options
        )
        model.forward = forward
        refs[f"latents.{name}"] = latents
        if name in ("whole_odd", "window"):
            x, static, music, text, _, attention, reverse = captured[0]
            x = det("latent", x.shape)
            value = model.forward(x, static, music, text, mx.array(0.6), attention, reverse)
            refs[f"velocity.{name}"] = value[:frames]
            refs[f"text.{name}"] = text
    mx.eval(refs)
    return refs


def rel_rms(a, b):
    a, b = (np.array(x.astype(mx.float32), dtype=np.float64) for x in (a, b))
    return float(np.sqrt(((a - b) ** 2).sum() / (b**2).sum()))


def sequence_outputs(wide):
    c = CONFIG["tower"]
    dit.mx = Wide() if wide else mx
    dit._refiner_constants = refiner_constants
    dtype = mx.float32 if wide else NATIVE
    prefix = "tower."
    weights = {
        n.removeprefix(prefix): tensor(n, s).astype(dtype) for n, s in tower_shapes(c, prefix).items()
    }
    norm = tensor("tower.norm.weight", (64,)).astype(dtype)
    refs = {}
    x = det("x", (1, 19, 64)).astype(NATIVE).astype(dtype)
    valid = 14
    index = mx.arange(19)
    reverse = mx.where(index < valid, valid - 1 - index, index)
    mask = mx.where(index < valid, 0.0, -mx.inf).astype(dtype)[None, None, None]
    for name, bidirectional in (("causal", False), ("bidirectional", True)):
        tower = dit.Tower(c, dict(weights), norm=norm, bidirectional=bidirectional)
        if bidirectional:
            refs["bidirectional"] = tower.forward(x, mask, reverse)[:, :valid]
            kernel = dit.gated_delta.gated_delta_kernel
            gdn = tower.layers[1].linear_attn
            refs["gdn.output"], refs["gdn.query"] = dit._gdn(gdn, x, kernel)
            out, query = dit._gdn(gdn, x[:, reverse], kernel)
            refs["gdn.reversed.output"], refs["gdn.reversed.query"] = out[:, reverse], query[:, reverse]
        else:
            refs["causal"] = tower.forward(x, "causal")
    mx.eval(refs)
    return refs


def sequence_refs():
    """BF16 outputs, and `floor.<name>`: their distance from the float32 ones."""
    refs, wide = sequence_outputs(False), sequence_outputs(True)
    return refs | {f"floor.{name}": mx.array(rel_rms(refs[name], wide[name])) for name in wide}


def solver_json():
    grid = mx.linspace(1, 0, 16)
    grid = (3.0 * grid / (1 + 2.0 * grid)).tolist()
    evaluations = []

    def velocity(x, t, step, midpoint):
        evaluations.append([t, step, midpoint])
        return x * np.sin(3 * t) + t

    final = ab3(np.array([1.0, -0.5]), grid, velocity, lambda s, v, d: s - d * v)
    out = {
        "grid": grid,
        "weights_ab2": ab_weights(grid[1::-1], grid[1], grid[2]),
        "weights_ab3": ab_weights(grid[2::-1], grid[2], grid[3]),
        "evaluations": evaluations,
        "final": final.tolist(),
    }
    cond, uncond = (det(n, (6, 4), 2.0).astype(NATIVE) for n in ("apg.cond", "apg.uncond"))
    valid = (mx.arange(6) < 5)[:, None]
    previous = mx.zeros((6, 4), dtype=NATIVE)
    steps = []
    for _ in range(2):
        guided, previous = dit._apg(cond, uncond, previous, valid, -0.75, 0.5, 2.5, 3.0)
        steps.append(
            {
                "guided": guided.flatten().tolist(),
                "delta": previous.astype(mx.float32).flatten().tolist(),
            }
        )
        uncond = uncond * 0.5
    out["apg"] = steps
    return out


def condition_json(tokenizer_dir):
    cases = [
        {
            "caption": "A warm lo-fi track, 90s drums & Rhodes",
            "lyrics": "[verse]\nHello — 안녕\n",
            "duration_seconds": 61.2,
            "bpm": 92,
            "timesignature": "4 time signature",
            "keyscale": " C minor ",
            "vocal_language": "en",
        },
        {
            "caption": "Ambient",
            "lyrics": "",
            "duration_seconds": 30,
            "bpm": -1,
            "timesignature": " time signature",
            "keyscale": "null",
            "vocal_language": "zxx",
        },
        {
            "caption": "slow strings " * 400,
            "lyrics": "night rain falls " * 1200,
            "duration_seconds": 180.0,
            "bpm": None,
            "timesignature": "3/4",
            "keyscale": "",
            "vocal_language": "en",
        },
    ]
    tokenizer = None
    if tokenizer_dir:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    out = []
    for case in cases:
        # The prompt builder would identify the language of these lyrics otherwise.
        texts = format_condition(Condition(**case))
        entry = dict(case) | {k: None if case[k] is None else str(case[k]) for k in ("bpm", "timesignature")}
        long = len(texts[0]) > 4000
        if long:
            # Keep the file small: the test repeats the units.
            entry["caption"], entry["lyrics"] = "", ""
            entry["repeat"] = [["slow strings ", 400], ["night rain falls ", 1200]]
        else:
            entry["texts"] = list(texts)
        if tokenizer:
            ids = [
                tokenizer(text, truncation=True, max_length=limit)["input_ids"]
                for text, limit in zip(texts, (512, 2048))
            ]
            entry["lengths"] = [len(i) for i in ids]
            entry["ids"] = [i[-24:] if long else i for i in ids]
        out.append(entry)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    conditions = condition_json(args.tokenizer)

    refs, floor = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        assets = Path(tmp)
        (assets / "config.json").write_text(json.dumps(CONFIG))
        mx.save_safetensors(str(assets / "weights.safetensors"), checkpoint())
        native = run(build(assets, 16))
        wide = run(build(assets, 16, wide=True))
        floor = {name: rel_rms(native[name], wide[name]) for name in native}
        refs |= native
        refs |= {f"wide.{n}": v for n, v in wide.items() if not n.startswith("text")}
        for bits in (8, 4):
            (caption, lyrics), _ = build(assets, bits).conditions(REQUEST)
            refs |= {f"caption.{bits}bit": caption, f"lyrics.{bits}bit": lyrics}
    refs["noise.seed7"] = mx.random.normal((4, 128), key=mx.random.key(7))

    for path in ("ace_music_dit", "qwen3_5_sequence_tower", "diffusion"):
        (OUT / path).mkdir(exist_ok=True)
    mx.save_safetensors(str(OUT / "ace_music_dit/refs.safetensors"), refs)
    mx.save_safetensors(str(OUT / "qwen3_5_sequence_tower/refs.safetensors"), sequence_refs())
    tiny = {"config": CONFIG, "caption_ids": CAPTION_IDS, "lyrics_ids": LYRIC_IDS, "tokens": TOKENS}
    document = {"bf16_floor": floor, "tiny": tiny, "conditions": conditions}
    (OUT / "ace_music_dit/refs.json").write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    (OUT / "diffusion/ab3_apg.json").write_text(json.dumps(solver_json(), indent=1) + "\n")
    print(json.dumps(floor, indent=1))


if __name__ == "__main__":
    main()
