#!/usr/bin/env python3
"""Architecture-generic HF fp32 greedy oracle for the OpenXLA token-exactness gate
(issue #496).

Given a checkpoint (bf16 / f16 / f32, or an MLX quantized checkpoint: affine at
2 to 8 bits, mxfp4 or nvfp4, resolved per tensor like the Rust loader), this produces the external reference the `xla_oracle_check` example
diffs against: the pure next-token-argmax trajectory for N steps with NO EOS stop,
loaded and run in fp32 (the exact widening the XLA path applies to its weights).
The first generated token is the argmax after the FULL prompt, matching
`XlaReferenceEngine::prefill_first`.

For a quantized checkpoint it first dequantizes the packed weights to f32 offline
(the "offline dequant to f32 oracle" step), using the same affine formula the Rust
loader applies (`src/lib/mlxcel-xla/src/weights.rs::dequantize_affine`:
`w = q * scale + bias`, `q` unpacked low-order-first, f16 scales/biases), so the
oracle weights match what the engine dequantizes to and token-exactness is
meaningful.

Usage:
    # bf16 / f32 checkpoint (no dequant needed):
    spike/openxla/.venv/bin/python spike/openxla/oracle_continuation.py \\
        --model /models/qwen2.5-0.5b-bf16 --out /tmp/oracle.json \\
        --prompt "The capital of France is" --max-new 40

    # MLX 4-bit / 8-bit checkpoint (dequantized to f32 first):
    ... --model /models/qwen2.5-0.5b-4bit --out /tmp/oracle.json

    # verify the dequant math mirrors the Rust loader (numpy only, no model):
    ... --selftest

The prompt is tokenized as serving does it, BOS included (`serving_prompt_ids`,
issue #4248). `--prompt` is used as written. `--chat-prompt` replaces it with a
user message rendered through the checkpoint's chat template, when it has one: an
instruction-tuned model given a bare sentence may only repeat a word, and then
matching it proves little.

HF is a reference, not ground truth: transformers can be wrong, and two correct
implementations can break a tie differently. The output JSON therefore carries
the logits behind every step, not only the tokens:

    oracle_kind       "hf" (`examples/xla_traj_dump.rs` writes "xla")
    prompt_text, prompt_ids, ref_token_ids
    ref_top2_ids      the runner-up token at each step
    ref_top2_gaps     top-1 minus top-2 logit at each step (issue #3343)
    ref_top5_ids      the five best tokens at each step, best first
    ref_top5_logits   their logits
    final_logit_softcap  the model's cap on those logits, or null
    model_name, token_count  what the stream belongs to; `validate_arch.sh` checks
                      them before it reuses a file

`xla_oracle_check` and `near_tie_check.py` use them to judge a divergence.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import tempfile

import numpy as np


def dequantize_affine(
    packed: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    bits: int,
    group_size: int,
) -> np.ndarray:
    """Dequantize one MLX affine-quantized weight to row-major ``[out, in]`` f32.

    Mirrors ``src/lib/mlxcel-xla/src/weights.rs::dequantize_affine`` exactly so the
    oracle and the XLA engine dequantize to identical f32 weights.

    Args:
        packed: ``[out, in_packed]`` uint32 weight (``in_packed = in * bits / 32``),
            with ``bits``-wide codes packed low-order-first per u32.
        scales: ``[out, in / group_size]`` per-group scale (widened to f32).
        biases: ``[out, in / group_size]`` per-group bias (widened to f32).
        bits: 4 or 8.
        group_size: input columns sharing one scale/bias.

    Returns:
        ``[out, in]`` float32 array, ``w[o, i] = q[o, i] * scale[o, i // group_size]
        + bias[o, i // group_size]``.
    """
    if bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError(f"unsupported quantization bits {bits} (expected 2-6 or 8)")
    out, in_packed = packed.shape
    in_ = in_packed * 32 // bits
    n_groups = scales.shape[1]
    if group_size <= 0 or in_ != n_groups * group_size:
        raise ValueError(
            f"group_size {group_size} x n_groups {n_groups} != in dimension {in_}"
        )
    if 32 % bits == 0:
        per_u32 = 32 // bits
        mask = np.uint32((1 << bits) - 1)
        shifts = np.arange(per_u32, dtype=np.uint32) * np.uint32(bits)
        # [out, in_packed, per_u32]: code j of packed[o, p] is (u >> (bits*j)) & mask.
        codes = (packed[:, :, None] >> shifts[None, None, :]) & mask
        codes = codes.reshape(out, in_).astype(np.float32)
    else:
        # 3/5/6-bit: one little-endian bit stream per row (issue #4193).
        row_bits = np.unpackbits(
            packed.astype("<u4").view(np.uint8).reshape(out, -1), axis=1, bitorder="little"
        )
        codes = row_bits[:, : in_ * bits].reshape(out, in_, bits)
        weights = (1 << np.arange(bits)).astype(np.uint32)
        codes = (codes.astype(np.uint32) * weights).sum(axis=2).astype(np.float32)
    scale_full = np.repeat(scales.astype(np.float32), group_size, axis=1)
    bias_full = np.repeat(biases.astype(np.float32), group_size, axis=1)
    return codes * scale_full + bias_full


_FP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _e4m3_to_f32(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.int32)
    sign = np.where(b & 0x80, -1.0, 1.0).astype(np.float32)
    exp = (b >> 3) & 0xF
    mant = (b & 0x7).astype(np.float32)
    normal = np.ldexp(1.0 + mant / 8.0, exp - 7).astype(np.float32)
    sub = (mant * np.float32(2.0**-9)).astype(np.float32)
    v = sign * np.where(exp == 0, sub, normal)
    return np.where((exp == 0xF) & ((b & 0x7) == 0x7), np.float32(np.nan), v).astype(np.float32)


def dequantize_block_float(
    packed: np.ndarray, scales: np.ndarray, mode: str, global_scale: float | None
) -> np.ndarray:
    """MXFP4 / NVFP4 to ``[out, in]`` f32, as ``weights_block_float.rs`` and
    MLX's ``fp_dequantize`` do (issue #4193)."""
    out, in_packed = packed.shape
    shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
    nib = ((packed[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(out, -1)
    vals = _FP4_LUT[nib]
    group = 16 if mode == "nvfp4" else 32
    if mode == "nvfp4":
        sc = _e4m3_to_f32(scales)
        if global_scale is not None:
            sc = (sc * np.float32(global_scale / (448.0 * 6.0))).astype(np.float32)
    else:
        e = scales.astype(np.int32)
        sc = np.where(e == 0xFF, np.float32(np.nan), np.ldexp(np.float32(1.0), e - 127)).astype(
            np.float32
        )
    return (vals * np.repeat(sc, group, axis=1)).astype(np.float32)


def resolve_spec(quant: dict, module: str, wshape, sshape, scales_u8: bool) -> tuple[str, int, int]:
    """``(mode, bits, group_size)`` of one packed tensor, with the rules of
    ``mlxcel_model_spec::quant::QuantPlan::for_tensor``: a uint8 scale plane is
    block-float by its word / group ratio; otherwise affine with the module's
    (or top-level) group size and bits solved from the shapes."""
    if scales_u8:
        ratio = wshape[-1] // sshape[-1]
        mode = {2: "nvfp4", 4: "mxfp4"}.get(ratio)
        if mode is None:
            raise ValueError(f"{module}: unsupported block-float ratio {ratio}")
        return mode, 4, 16 if mode == "nvfp4" else 32
    entry = quant.get(module)
    group = int(entry.get("group_size", 64)) if isinstance(entry, dict) else int(quant["group_size"])
    bits = wshape[-1] * 32 // (sshape[-1] * group)
    return "affine", bits, group


def _selftest() -> None:
    """Assert the numpy dequant matches the Rust ``weights.rs`` hand-examples."""
    # 4-bit: u32 0x8765_4321 -> nibbles [1..8] low-first; groups (2.0, +10), (0.5, -1).
    packed4 = np.array([[0x87654321]], dtype=np.uint32)
    scales = np.array([[2.0, 0.5]], dtype=np.float32)
    biases = np.array([[10.0, -1.0]], dtype=np.float32)
    w4 = dequantize_affine(packed4, scales, biases, 4, 4)
    want4 = np.array([[12.0, 14.0, 16.0, 18.0, 1.5, 2.0, 2.5, 3.0]], dtype=np.float32)
    assert np.array_equal(w4, want4), f"4-bit mismatch: {w4}"

    # 8-bit: u32 0x281E_140A -> bytes [10, 20, 30, 40] low-first; same two groups.
    packed8 = np.array([[0x281E140A]], dtype=np.uint32)
    w8 = dequantize_affine(packed8, scales, biases, 8, 2)
    want8 = np.array([[30.0, 50.0, 14.0, 19.0]], dtype=np.float32)
    assert np.array_equal(w8, want8), f"8-bit mismatch: {w8}"

    # NVFP4: nibbles 7 (6.0) x16 then 9 (-0.5) x16; E4M3 scales 1.0, 0.5.
    nib = [7] * 16 + [9] * 16
    words = [sum(n << (4 * j) for j, n in enumerate(nib[i : i + 8])) for i in range(0, 32, 8)]
    packed = np.array([words], dtype=np.uint32)
    w = dequantize_block_float(packed, np.array([[0x38, 0x30]], dtype=np.uint8), "nvfp4", None)
    assert np.all(w[0, :16] == 6.0) and np.all(w[0, 16:] == -0.25), f"nvfp4 mismatch: {w}"
    w = dequantize_block_float(packed, np.array([[128]], dtype=np.uint8), "mxfp4", None)
    assert np.all(w[0, :16] == 12.0) and np.all(w[0, 16:] == -1.0), f"mxfp4 mismatch: {w}"

    # Llama 4 (issue #4201): the split MLX bank re-fuses so HF's
    # ``bmm(x, gate_up_proj).chunk(2)`` gives back gate then up.
    e, i, h = 2, 3, 4
    gate = np.arange(e * i * h, dtype=np.float32).reshape(e, i, h)
    up = -gate
    down = np.arange(e * h * i, dtype=np.float32).reshape(e, h, i)
    t = {
        "model.layers.0.feed_forward.experts.gate_proj.weight": gate,
        "model.layers.0.feed_forward.experts.up_proj.weight": up,
        "model.layers.0.feed_forward.experts.down_proj.weight": down,
    }
    _fuse_llama4_experts(t)
    x = np.ones((e, 1, h), dtype=np.float32)
    g_hf, u_hf = np.split(x @ t["model.layers.0.feed_forward.experts.gate_up_proj"], 2, axis=-1)
    assert np.array_equal(g_hf[:, 0], np.einsum("eih,eh->ei", gate, x[:, 0])), "llama4 gate"
    assert np.array_equal(u_hf[:, 0], np.einsum("eih,eh->ei", up, x[:, 0])), "llama4 up"
    assert t["model.layers.0.feed_forward.experts.down_proj"].shape == (e, i, h), "llama4 down"
    assert _llama4_tensor_name("language_model.model.norm.weight") == "model.norm.weight"
    assert _llama4_tensor_name("vision_model.patch_embedding.linear.weight") is None


def read_quantization(model_dir: str) -> dict | None:
    """Return ``{"bits", "group_size"}`` if ``config.json`` marks an MLX-quantized
    checkpoint, else ``None``."""
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    q = cfg.get("quantization") or cfg.get("quantization_config")
    if not q or "quant_method" in q:
        return None
    return q


def _shard_files(model_dir: str) -> list[tuple[str, list[str]]]:
    """``[(safetensors_path, [tensor_name...])]`` for a single-file or sharded
    checkpoint."""
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
        by_file: dict[str, list[str]] = {}
        for name, filename in weight_map.items():
            by_file.setdefault(filename, []).append(name)
        return [(os.path.join(model_dir, fn), names) for fn, names in by_file.items()]
    single = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(single):
        from safetensors import safe_open

        with safe_open(single, framework="numpy") as f:
            return [(single, list(f.keys()))]
    raise FileNotFoundError(f"no model.safetensors or index.json in {model_dir}")


def _stacked_expert_stem(name: str) -> str | None:
    """The stacked-bank infix of a 3-D expert tensor name, or ``None``.

    mlx-lm stacks experts under ``switch_mlp``; dots.llm1 conversions keep the
    stacked bank under ``experts`` (``mlp.experts.gate_proj.weight``).
    """
    if ".switch_mlp." in name:
        return ".switch_mlp."
    for proj in ("gate_proj", "up_proj", "down_proj"):
        if f".experts.{proj}." in name:
            return ".experts."
    return None


# Families whose HF module tree differs from the mlx-lm layout beyond the
# per-expert split (issue #4200); ``_remap_for_hf`` rewrites them whole.
_REMAPPED_FAMILIES = ("lfm2", "lfm2_moe", "granitemoehybrid")


def _torch_depthwise(w: np.ndarray) -> np.ndarray:
    """An mlx-lm ``[C, K, 1]`` depthwise conv weight as torch's ``[C, 1, K]``."""
    if w.ndim == 3 and w.shape[2] == 1 and w.shape[1] != 1:
        return np.ascontiguousarray(w.transpose(0, 2, 1))
    return w


def _fuse_bank(
    tensors: dict[str, np.ndarray],
    names: tuple[str, str, str],
    gate_up_to: str,
    down_to: str,
    axis: int,
) -> None:
    """Join every split ``(gate, up, down)`` MLP named by the ``names`` suffixes
    into HF's fused gate-then-up tensor along ``axis`` and rename its down."""
    gate, up, down = names
    for name in [n for n in tensors if n.endswith(gate)]:
        stem = name[: -len(gate)]
        g = tensors.pop(name)
        u = tensors.pop(stem + up)
        tensors[stem + gate_up_to] = np.ascontiguousarray(np.concatenate([g, u], axis=axis))
        tensors[stem + down_to] = tensors.pop(stem + down)


def _remap_for_hf(model_type: str, tensors: dict[str, np.ndarray]) -> None:
    """Rewrite an mlx-lm LFM2 / LFM2-MoE / GraniteMoeHybrid tensor dict into
    the names and layouts the transformers modules load (issue #4200).

    The depthwise convs go back to torch's ``[C, 1, K]``. LFM2-MoE's dense
    SwiGLU returns to ``w1`` / ``w3`` / ``w2`` and its stacked ``switch_mlp``
    to the fused ``experts.gate_up_proj`` / ``experts.down_proj`` parameters.
    GraniteMoeHybrid's split dense MLP returns to the fused ``shared_mlp``
    ``input_linear`` (gate rows, then up rows) / ``output_linear``, and its
    stacked bank to ``block_sparse_moe.input_linear`` / ``output_linear``.
    """

    conv = ".mamba.conv1d.weight" if model_type == "granitemoehybrid" else ".conv.conv.weight"
    for name in [n for n in tensors if n.endswith(conv)]:
        tensors[name] = _torch_depthwise(tensors[name])
    if model_type == "lfm2_moe":
        _fuse_bank(
            tensors,
            (
                ".feed_forward.switch_mlp.gate_proj.weight",
                ".feed_forward.switch_mlp.up_proj.weight",
                ".feed_forward.switch_mlp.down_proj.weight",
            ),
            ".feed_forward.experts.gate_up_proj",
            ".feed_forward.experts.down_proj",
            axis=1,
        )
        for mlx, hf in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
            suffix = f".feed_forward.{mlx}.weight"
            for name in [n for n in tensors if n.endswith(suffix)]:
                tensors[name[: -len(suffix)] + f".feed_forward.{hf}.weight"] = tensors.pop(name)
    elif model_type == "granitemoehybrid":
        _fuse_bank(
            tensors,
            (".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight"),
            ".shared_mlp.input_linear.weight",
            ".shared_mlp.output_linear.weight",
            axis=0,
        )
        _fuse_bank(
            tensors,
            (
                ".block_sparse_moe.switch_mlp.gate_proj.weight",
                ".block_sparse_moe.switch_mlp.up_proj.weight",
                ".block_sparse_moe.switch_mlp.down_proj.weight",
            ),
            ".block_sparse_moe.input_linear.weight",
            ".block_sparse_moe.output_linear.weight",
            axis=1,
        )


def _fuse_gpt_oss_experts(tensors: dict[str, np.ndarray]) -> None:
    """Re-fuse an MLX gpt-oss expert bank into the HF layout (issue #4198).

    The MLX conversion splits HF's ``mlp.experts.gate_up_proj`` ``[E, H, 2I]``
    (gate in the even columns, up in the odd ones) into ``gate_proj`` /
    ``up_proj`` ``[E, I, H]`` and stores ``down_proj`` as ``[E, H, I]``; HF's
    ``down_proj`` is ``[E, I, H]``. The biases follow the same interleave.
    """
    for name in [n for n in tensors if n.endswith(".mlp.experts.gate_proj.weight")]:
        base = name[: -len("gate_proj.weight")]
        gate = tensors.pop(f"{base}gate_proj.weight")
        up = tensors.pop(f"{base}up_proj.weight")
        down = tensors.pop(f"{base}down_proj.weight")
        gate_b = tensors.pop(f"{base}gate_proj.bias")
        up_b = tensors.pop(f"{base}up_proj.bias")
        e, i, h = gate.shape
        fused = np.empty((e, h, 2 * i), dtype=np.float32)
        fused[:, :, 0::2] = np.transpose(gate, (0, 2, 1))
        fused[:, :, 1::2] = np.transpose(up, (0, 2, 1))
        fused_b = np.empty((e, 2 * i), dtype=np.float32)
        fused_b[:, 0::2] = gate_b
        fused_b[:, 1::2] = up_b
        tensors[f"{base}gate_up_proj"] = fused
        tensors[f"{base}gate_up_proj_bias"] = fused_b
        tensors[f"{base}down_proj"] = np.ascontiguousarray(np.transpose(down, (0, 2, 1)))
        tensors[f"{base}down_proj_bias"] = tensors.pop(f"{base}down_proj.bias")


_LLAMA4_TYPES = ("llama4", "llama4_text")


def _llama4_tensor_name(name: str) -> str | None:
    """The Llama 4 text-decoder name of an MLX checkpoint tensor, or ``None``
    for the vision tower and projector (issue #4201).

    A ``llama4`` wrapper conversion stores the decoder under
    ``language_model.``; a text-only (or truncated) one has no prefix.
    """
    if name.startswith("language_model."):
        return name[len("language_model.") :]
    if name.startswith(("vision_model.", "multi_modal_projector.")):
        return None
    return name


def _fuse_llama4_experts(tensors: dict[str, np.ndarray]) -> None:
    """Re-fuse an MLX Llama 4 expert bank into the HF layout (issue #4201).

    MLX splits HF's ``feed_forward.experts.gate_up_proj`` ``[E, H, 2I]``
    (gate in the first ``I`` columns, up in the last, ``gate_up.chunk(2)``)
    into ``gate_proj`` / ``up_proj`` ``[E, I, H]`` and stores ``down_proj``
    as ``[E, H, I]``; HF's ``down_proj`` is ``[E, I, H]``.
    """
    for name in [n for n in tensors if n.endswith(".feed_forward.experts.gate_proj.weight")]:
        base = name[: -len("gate_proj.weight")]
        gate = tensors.pop(f"{base}gate_proj.weight")
        up = tensors.pop(f"{base}up_proj.weight")
        down = tensors.pop(f"{base}down_proj.weight")
        fused = np.concatenate([np.transpose(gate, (0, 2, 1)), np.transpose(up, (0, 2, 1))], axis=2)
        tensors[f"{base}gate_up_proj"] = np.ascontiguousarray(fused)
        tensors[f"{base}down_proj"] = np.ascontiguousarray(np.transpose(down, (0, 2, 1)))


def _llama4_text_config(cfg: dict) -> dict:
    """A ``llama4`` wrapper config as the ``llama4_text`` config HF's
    ``Llama4ForCausalLM`` loads (a text-only config passes through)."""
    if cfg.get("model_type") == "llama4":
        text = dict(cfg["text_config"])
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            text.setdefault(key, cfg.get(key))
    else:
        text = dict(cfg)
    text["model_type"] = "llama4_text"
    text["architectures"] = ["Llama4ForCausalLM"]
    # Released configs write `attn_temperature_tuning: 4`; transformers 5
    # validates the field as a bool and reads it for truthiness.
    if "attn_temperature_tuning" in text:
        text["attn_temperature_tuning"] = bool(text["attn_temperature_tuning"])
    return text


# The multimodal Gemma 4 wrappers: E2B / E4B / 26B-A4B / 31B and the unified 12B.
_GEMMA4_TYPES = ("gemma4", "gemma4_unified")

# Module names of the vision and audio parts, which a text oracle never runs.
_TOWER_PARTS = frozenset(
    (
        "visual",
        "vision_tower",
        "vision_model",
        "vision_embedder",
        "embed_vision",
        "audio_tower",
        "embed_audio",
        "multi_modal_projector",
    )
)


def _is_tower_tensor(name: str) -> bool:
    return not _TOWER_PARTS.isdisjoint(name.split("."))


def _wrapped_tensor_name(name: str) -> str | None:
    """The HF name of a tensor of an MLX Gemma 4 or ``mistral3`` checkpoint, or
    ``None`` for the vision and audio parts, whose layouts differ (issues #4248,
    #4282).

    MLX stores the decoder under ``language_model.model.``; HF's
    ``...ForConditionalGeneration`` classes under ``model.language_model.``.
    """
    if _is_tower_tensor(name):
        return None
    for mlx, hf in (
        ("language_model.model.", "model.language_model."),
        ("language_model.lm_head.", "lm_head."),
    ):
        if name.startswith(mlx):
            return hf + name[len(mlx) :]
    return name


def _fuse_gemma4_experts(tensors: dict[str, np.ndarray]) -> None:
    """Re-fuse a Gemma 4 26B-A4B expert bank (issue #4248): MLX's
    ``experts.switch_glu`` gate / up ``[E, I, H]`` into HF's
    ``experts.gate_up_proj`` ``[E, 2I, H]``. ``down_proj`` is ``[E, H, I]`` on
    both sides."""
    _fuse_bank(
        tensors,
        (
            ".experts.switch_glu.gate_proj.weight",
            ".experts.switch_glu.up_proj.weight",
            ".experts.switch_glu.down_proj.weight",
        ),
        ".experts.gate_up_proj",
        ".experts.down_proj",
        axis=1,
    )


def dequant_checkpoint(model_dir: str, out_dir: str, quant: dict) -> None:
    """Write an HF-loadable f32 checkpoint (dequantized weights, no quantization
    block) into ``out_dir``."""
    import torch
    from safetensors import safe_open
    from safetensors.numpy import save_file

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(model_dir, "config.json")) as f:
        model_type = json.load(f).get("model_type", "")
    remapped = model_type in _REMAPPED_FAMILIES
    gpt_oss = model_type == "gpt_oss"
    llama4 = model_type in _LLAMA4_TYPES
    gemma4 = model_type in _GEMMA4_TYPES
    tensors: dict[str, np.ndarray] = {}
    for path, names in _shard_files(model_dir):
        nameset = set(names)
        # numpy handle for the uint32 packed weights; torch handle so bf16 / f16
        # copy-through tensors and f16 scales/biases widen to f32 exactly.
        with (
            safe_open(path, framework="numpy") as fnp,
            safe_open(path, framework="pt") as fpt,
        ):
            for name in names:
                if name.endswith((".scales", ".biases", ".global_scale")):
                    continue  # consumed with the paired .weight
                out_name = name
                if llama4:
                    out_name = _llama4_tensor_name(name)
                elif gemma4 or model_type == "mistral3":
                    out_name = _wrapped_tensor_name(name)
                if out_name is None:
                    continue  # the vision and audio towers are not part of the oracle
                base = name[: -len(".weight")] if name.endswith(".weight") else None
                if base is not None and f"{base}.scales" in nameset:
                    packed = fnp.get_tensor(name).astype(np.uint32)
                    # numpy has no bfloat16, so the scale plane's dtype and shape
                    # come from the torch handle; only a block-float (uint8)
                    # plane is read through numpy.
                    scales_pt = fpt.get_tensor(f"{base}.scales")
                    scales_u8 = scales_pt.dtype == torch.uint8
                    raw_scales = fnp.get_tensor(f"{base}.scales") if scales_u8 else None
                    mode, bits, group = resolve_spec(
                        quant, base, packed.shape, tuple(scales_pt.shape), scales_u8
                    )
                    lead = packed.shape[:-1]
                    flat = packed.reshape(-1, packed.shape[-1])
                    if mode == "affine":
                        scales = fpt.get_tensor(f"{base}.scales").float().numpy()
                        biases = fpt.get_tensor(f"{base}.biases").float().numpy()
                        w = dequantize_affine(
                            flat,
                            scales.reshape(-1, scales.shape[-1]),
                            biases.reshape(-1, biases.shape[-1]),
                            bits,
                            group,
                        )
                    else:
                        gs = None
                        if f"{base}.global_scale" in nameset:
                            gs = fpt.get_tensor(f"{base}.global_scale").float().numpy().reshape(-1)
                        sc = raw_scales.reshape(-1, raw_scales.shape[-1])
                        if gs is not None and len(lead) == 2:
                            rows = lead[1]
                            w = np.concatenate(
                                [
                                    dequantize_block_float(
                                        flat[e * rows : (e + 1) * rows],
                                        sc[e * rows : (e + 1) * rows],
                                        mode,
                                        float(gs[e]),
                                    )
                                    for e in range(lead[0])
                                ]
                            )
                        else:
                            w = dequantize_block_float(
                                flat, sc, mode, None if gs is None else float(gs[0])
                            )
                    w = w.reshape(*lead, -1)
                    # gpt-oss and the remapped families keep their stacked
                    # bank; it is re-fused below.
                    keep = remapped or gpt_oss or llama4 or gemma4
                    stem = _stacked_expert_stem(name) if w.ndim == 3 and not keep else None
                    if stem is not None:
                        # The HF reference reads one tensor per expert.
                        for e in range(w.shape[0]):
                            tensors[name.replace(stem, f".experts.{e}.")] = w[e]
                    else:
                        tensors[out_name] = w
                else:
                    tensors[out_name] = fpt.get_tensor(name).float().numpy()
    if remapped:
        _remap_for_hf(model_type, tensors)
    if gpt_oss:
        _fuse_gpt_oss_experts(tensors)
    if llama4:
        _fuse_llama4_experts(tensors)
    if gemma4:
        _fuse_gemma4_experts(tensors)
    save_file(tensors, os.path.join(out_dir, "model.safetensors"))

    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    if llama4:
        cfg = _llama4_text_config(cfg)
    cfg.pop("quantization", None)
    cfg.pop("quantization_config", None)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # Tokenizer + generation config so the dequantized dir loads like the original.
    passthrough = {
        "generation_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "chat_template.jinja",
    }
    for fn in os.listdir(model_dir):
        if fn.startswith("tokenizer") or fn in passthrough:
            shutil.copy(os.path.join(model_dir, fn), os.path.join(out_dir, fn))


def _causal_lm_class(model_dir: str):
    """The HF class that loads ``model_dir`` and exposes ``.logits`` for
    ``input_ids``.

    Most checkpoints load through ``AutoModelForCausalLM``. Qwen3.5 ships as a
    VLM wrapper (``Qwen3_5ForConditionalGeneration``) whose forward runs the text
    model when only ``input_ids`` are given, and its language model lives under
    ``model.language_model`` (issue #3353). Qwen3-Next loads through its own
    causal-LM class, which ``AutoModelForCausalLM`` also resolves; naming it
    keeps a future auto-class default from silently changing the reference.
    """
    import json

    from transformers import AutoModelForCausalLM

    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    model_type = cfg.get("model_type")
    architectures = cfg.get("architectures") or []
    if model_type == "qwen3_5" or "Qwen3_5ForConditionalGeneration" in architectures:
        import transformers

        cls = getattr(transformers, "Qwen3_5ForConditionalGeneration", None)
        if cls is not None:
            return cls
    if model_type == "mistral3":
        # Ministral 3 and Devstral Small 2 (#4282): no causal-LM auto class.
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def _read_json(path: str) -> dict:
    try:
        with open(path) as f:
            loaded = json.load(f)
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _install_missing_bos(tok, config: dict) -> None:
    """Prepend the BOS a Gemma-class ``tokenizer.json`` export dropped, under
    the conditions of ``ensure_bos_post_processor`` in ``src/tokenizer/mod.rs``."""
    from tokenizers.processors import TemplateProcessing

    add_bos = config.get("add_bos_token")
    gemma = config.get("tokenizer_class") in ("GemmaTokenizer", "GemmaTokenizerFast")
    if add_bos is False or not (add_bos is True or gemma):
        return
    bos = config.get("bos_token")
    if isinstance(bos, dict):
        bos = bos.get("content")
    bos_id = tok.token_to_id(bos) if isinstance(bos, str) and bos else None
    if bos_id is None or tok.encode("bos probe").ids[:1] == [bos_id]:
        return
    tok.post_processor = TemplateProcessing(
        single=f"{bos} $A", pair=f"{bos} $A {bos}:1 $B:1", special_tokens=[(bos, bos_id)]
    )


def serving_prompt_ids(model_dir: str, prompt: str) -> list[int]:
    """The ids ``mlxcel generate`` gives a raw ``prompt`` (issue #4248), the rule
    of ``MlxcelTokenizer::encode_prompt`` in ``src/tokenizer/mod.rs``.

    transformers applies its own BOS rules per tokenizer class, and for Gemma 4
    it adds none, so this reads ``tokenizer.json`` with the same library the
    Rust side uses. A checkpoint without that file keeps the AutoTokenizer ids.
    """
    path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.exists(path):
        from transformers import AutoTokenizer

        return list(AutoTokenizer.from_pretrained(model_dir)(prompt).input_ids)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(path)
    tok.no_padding()
    tok.no_truncation()
    _install_missing_bos(tok, _read_json(os.path.join(model_dir, "tokenizer_config.json")))
    # The BOS is the id every encode starts with, an empty one included.
    empty, probe = tok.encode("").ids[:1], tok.encode("a").ids[:1]
    bos = tok.id_to_token(empty[0]) if empty and empty == probe else None
    carries_bos = prompt.startswith(("<bos>", "<s>")) or bool(bos and prompt.startswith(bos))
    return tok.encode(prompt, add_special_tokens=not carries_bos).ids


def chat_prompt_text(tok, message: str) -> str | None:
    """``message`` as one user turn of the checkpoint's chat template, ready for
    the reply, or ``None`` when ``tok`` has no template."""
    if not getattr(tok, "chat_template", None):
        return None
    turn = [{"role": "user", "content": message}]
    return tok.apply_chat_template(turn, tokenize=False, add_generation_prompt=True)


def top_logits(logits, count: int = 5) -> tuple[list[int], list[float]]:
    """The ``count`` best ``(ids, logits)`` of one torch logits row, best first.
    The argmax leads: topk orders an exact tie arbitrarily, and with more tied
    logits than ``count`` it can leave the argmax out."""
    import torch

    argmax = int(torch.argmax(logits).item())
    best = torch.topk(logits, min(count, logits.shape[0]))
    rest = [(int(i), float(v)) for i, v in zip(*map(torch.Tensor.tolist, reversed(best)))]
    pairs = [(argmax, float(logits[argmax]))] + [pair for pair in rest if pair[0] != argmax]
    ids, values = zip(*pairs[: len(rest)])
    return list(ids), list(values)


def final_logit_softcap(config) -> float | None:
    """The ``cap * tanh(x / cap)`` an HF text config puts on its final logits
    (Gemma 2 and later, RecurrentGemma)."""
    text = config.get_text_config()
    cap = getattr(text, "final_logit_softcapping", None) or getattr(text, "logits_soft_cap", None)
    return float(cap) if cap else None


def check_loaded(info: dict) -> None:
    """Refuse a reference model with text weights the checkpoint did not supply.

    ``from_pretrained`` only warns and leaves such a weight at its random
    initial value, so the reference would be noise (issue #4248). The vision
    and audio towers are dropped on purpose and never run.
    """

    def names(key: str) -> list[str]:
        found = [e if isinstance(e, str) else str(e[0]) for e in info.get(key) or []]
        return sorted(n for n in found if not _is_tower_tensor(n))

    problems = {key: names(key) for key in ("missing_keys", "mismatched_keys")}
    if not any(problems.values()):
        return
    shown = "; ".join(f"{len(v)} {k} (first {v[:4]})" for k, v in problems.items() if v)
    raise RuntimeError(
        f"the HF module did not load the whole text model: {shown}; "
        f"unexpected_keys (first {names('unexpected_keys')[:4]})"
    )


def hf_greedy_oracle(
    model_dir: str, prompt: str, n_new: int, chat_prompt: str | None = None
) -> dict:
    """Run HF fp32 greedy (pure argmax, no EOS stop) for ``n_new`` steps.

    Besides the argmax trajectory, the result records the five best tokens with
    their logits at every step, and from them the runner-up token and the top-1
    minus top-2 logit gap. ``chat_prompt`` replaces ``prompt`` for a checkpoint
    with a chat template.
    """
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    if chat_prompt is not None:
        prompt = chat_prompt_text(tok, chat_prompt) or prompt
    prompt_ids = serving_prompt_ids(model_dir, prompt)
    print(f"[oracle] prompt ({len(prompt_ids)} tokens): {prompt!r}", flush=True)
    model, info = _causal_lm_class(model_dir).from_pretrained(
        model_dir, torch_dtype=torch.float32, output_loading_info=True
    )
    check_loaded(info)
    model.eval()

    ids = torch.tensor([prompt_ids])
    ref: list[int] = []
    top5_ids: list[list[int]] = []
    top5_logits: list[list[float]] = []
    with torch.no_grad():
        for _ in range(n_new):
            logits = model(ids).logits[0, -1, :]  # [V]
            best_ids, best_logits = top_logits(logits)
            nxt = best_ids[0]
            ref.append(nxt)
            top5_ids.append(best_ids)
            top5_logits.append(best_logits)
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return {
        "prompt_text": prompt,
        "prompt_ids": prompt_ids,
        "ref_token_ids": ref,
        "top5_ids": top5_ids,
        "top5_logits": top5_logits,
        "final_logit_softcap": final_logit_softcap(model.config),
        "decoded": tok.decode(ref),
    }


def oracle_payload(result: dict, model_dir: str) -> dict:
    """The oracle JSON for one ``hf_greedy_oracle`` result on ``model_dir``."""
    ids, logits = result["top5_ids"], result["top5_logits"]
    return {
        "oracle_kind": "hf",
        "prompt_text": result["prompt_text"],
        "prompt_ids": result["prompt_ids"],
        "ref_token_ids": result["ref_token_ids"],
        "ref_top2_ids": [step[1] for step in ids],
        "ref_top2_gaps": [step[0] - step[1] for step in logits],
        "ref_top5_ids": ids,
        "ref_top5_logits": logits,
        "final_logit_softcap": result["final_logit_softcap"],
        "model_name": os.path.basename(os.path.realpath(model_dir)),
        "token_count": len(result["ref_token_ids"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="checkpoint directory")
    ap.add_argument("--out", help="output oracle JSON path")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument(
        "--chat-prompt",
        default=None,
        help="user message that replaces --prompt when the checkpoint has a chat template",
    )
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument(
        "--dequant-dir",
        default=None,
        help="where to write the dequantized f32 checkpoint (default: a temp dir "
        "removed on exit); implies --keep-dequant if set",
    )
    ap.add_argument(
        "--keep-dequant",
        action="store_true",
        help="do not remove the dequantized checkpoint afterwards",
    )
    ap.add_argument(
        "--top2",
        action="store_true",
        help="accepted for older command lines; the margins are always written",
    )
    ap.add_argument(
        "--selftest",
        action="store_true",
        help="verify the dequant math mirrors the Rust loader (numpy only), then exit",
    )
    args = ap.parse_args()

    if args.selftest:
        _selftest()
        print("oracle_continuation self-test: OK (dequant matches weights.rs)")
        return 0

    if not args.model or not args.out:
        ap.error("--model and --out are required (unless --selftest)")

    if args.dequant_dir and os.path.realpath(args.dequant_dir) == os.path.realpath(args.model):
        ap.error("--dequant-dir must not be the model directory: it would be overwritten")

    # A plain SIGTERM would skip the cleanup of the temporary checkpoint.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))

    quant = read_quantization(args.model)
    source = args.model
    tmp_dir = None
    try:
        if quant is not None:
            source = args.dequant_dir or tempfile.mkdtemp(prefix="mlxcel-dequant-")
            tmp_dir = None if (args.dequant_dir or args.keep_dequant) else source
            print(
                f"[oracle] {args.model} is MLX-quantized (mode={quant.get('mode', 'affine')}, "
                f"bits={quant['bits']}, group_size={quant['group_size']}, per-tensor specs "
                f"from the headers); dequantizing to f32 -> {source}",
                flush=True,
            )
            dequant_checkpoint(args.model, source, quant)
        print(
            f"[oracle] HF fp32 greedy from {source}: max_new={args.max_new}",
            flush=True,
        )
        result = hf_greedy_oracle(source, args.prompt, args.max_new, args.chat_prompt)
    finally:
        # Also on a failed load: the f32 copy of a large model is tens of GB.
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    with open(args.out, "w") as f:
        json.dump(oracle_payload(result, args.model), f)
    ref = result["ref_token_ids"]
    print(
        f"[oracle] wrote {args.out}: {len(result['prompt_ids'])} prompt tokens, "
        f"{len(ref)} reference tokens",
        flush=True,
    )
    print(f"[oracle] continuation: {result['decoded']!r}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
