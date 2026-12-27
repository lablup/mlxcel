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
"""Quantize the bf16 Hugging Face `Qwen/Qwen4-35B-A3B` checkpoint per component.

Writes a Hugging Face-layout affine checkpoint that mlxcel loads directly,
with one `[bits, group_size]` pair per component group (issue #3795):

    G1  routed experts          mlp.experts.{gate_up_proj,down_proj}
    G2  n-gram table            ple.ple_embedding.ngram_embedding.shard_K
    G3  GatedDeltaNet           linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}
    G4  embeddings and head     embed_tokens, lm_head
    G5  hyper-connection mixers {attn,mlp}_hyper_connection.*, hyper_connection_mixer.*
    G6  QSA attention           self_attn.{q,k,v,o}_proj, self_attn.indexer.index_qk_proj
    G7  shared expert           mlp.shared_expert.{gate,up,down}_proj, mlp.shared_expert_gate
    G8  PLE projections         ple.{key_proj,value_proj}

Anything else (the router `mlp.gate`, norms, convolutions, `A_log`,
`dt_bias`, the PLE index tensors, the MTP head and the vision tower) is
copied unchanged. The default recipe is the one docs/supported-models.md
recommends; `--recipe` overrides any subset of groups:

    python3 scripts/quantize_qwen4_moe.py --src Qwen4-35B-A3B --dst out \\
        --recipe '{"G2": [8, 64], "G5": "dense"}'

Works one source shard at a time, so peak memory is about one shard plus its
quantized output. Needs the `mlx` Python package.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import mlx.core as mx

TEXT = r"^model\.language_model\."
LAYER = TEXT + r"layers\.\d+\."
# Every key prefix of the Hugging Face export: text, vision, MTP head, LM head.
HF_KEY = r"^(model\.language_model\.|model\.visual\.|mtp\.|lm_head\.)"

GROUPS: dict[str, list[str]] = {
    "G1": [LAYER + r"mlp\.experts\.(gate_up_proj|down_proj)$"],
    "G2": [LAYER + r"ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$"],
    "G3": [
        LAYER
        + r"linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)\.weight$"
    ],
    "G4": [TEXT + r"embed_tokens\.weight$", r"^lm_head\.weight$"],
    "G5": [
        LAYER
        + r"(attn|mlp)_hyper_connection\."
        + r"(input_mix_weight_down|input_mix_weight_up|block_inject_weight)\.weight$",
        TEXT
        + r"hyper_connection_mixer\.(input_mix_weight_down|input_mix_weight_up)\.weight$",
    ],
    "G6": [LAYER + r"self_attn\.((q|k|v|o)_proj|indexer\.index_qk_proj)\.weight$"],
    "G7": [
        LAYER + r"mlp\.(shared_expert\.(gate|up|down)_proj|shared_expert_gate)\.weight$"
    ],
    "G8": [LAYER + r"ple\.(key_proj|value_proj)\.weight$"],
}

# Measured against the bf16 model on the issue #3795 protocol (table in
# docs/supported-models.md): the hyper-connection mixers (G5) cause most of
# the loss at 4 bits with group size 64. Group size 32 recovers it within one
# decided position of 8 bits for 0.15 GB less, so G5 takes [4, 32] and every
# other group the 4-bit public builds' [4, 64].
DEFAULT_RECIPE: dict[str, list[int] | str] = {g: [4, 64] for g in GROUPS} | {
    "G5": [4, 32]
}

VALID_BITS = (2, 3, 4, 5, 6, 8)
VALID_GROUP_SIZES = (32, 64, 128)
NON_WEIGHT_SKIP = {"model.safetensors.index.json", "config.json"}


class QuantizeError(Exception):
    """A refused input, reported by name."""


def classify(key: str, groups: dict[str, list[str]] | None = None) -> str | None:
    """Return the group `key` belongs to, or None when it stays dense."""
    groups = GROUPS if groups is None else groups
    hits = [
        g for g, patterns in groups.items() if any(re.search(p, key) for p in patterns)
    ]
    if len(hits) > 1:
        raise ValueError(f"{key} matches groups {' and '.join(hits)}")
    return hits[0] if hits else None


def parse_recipe(text: str | None) -> dict[str, tuple[int, int] | None]:
    """Merge a `--recipe` JSON object over the default recipe.

    Returns group -> (bits, group_size), or None for a dense group.
    """
    recipe: dict = dict(DEFAULT_RECIPE)
    if text:
        try:
            given = json.loads(text)
        except json.JSONDecodeError as error:
            raise QuantizeError(f"--recipe is not valid JSON: {error}") from error
        if not isinstance(given, dict):
            raise QuantizeError(
                "--recipe must be a JSON object of group -> [bits, group_size]"
            )
        for group in given:
            if group not in GROUPS:
                raise QuantizeError(
                    f"--recipe names unknown group {group}; known: {', '.join(GROUPS)}"
                )
        recipe.update(given)
    resolved: dict[str, tuple[int, int] | None] = {}
    for group, value in recipe.items():
        if value == "dense":
            resolved[group] = None
            continue
        if (
            not isinstance(value, list)
            or len(value) != 2
            or value[0] not in VALID_BITS
            or value[1] not in VALID_GROUP_SIZES
        ):
            raise QuantizeError(
                f'--recipe {group} must be "dense" or [bits, group_size] with bits in '
                f"{VALID_BITS} and group_size in {VALID_GROUP_SIZES}, got {value!r}"
            )
        resolved[group] = (value[0], value[1])
    return resolved


def module_path(key: str) -> str:
    """The module a quantized tensor key belongs to, in Hugging Face naming."""
    return key.removesuffix(".weight")


def read_index(src: Path) -> dict[str, str]:
    index_file = src / "model.safetensors.index.json"
    if not index_file.is_file():
        raise QuantizeError(f"{src} has no model.safetensors.index.json")
    weight_map = json.loads(index_file.read_text())["weight_map"]
    foreign = [key for key in weight_map if not re.match(HF_KEY, key)]
    if foreign or not any(re.match(TEXT, key) for key in weight_map):
        example = foreign[0] if foreign else "no `model.language_model.` key"
        raise QuantizeError(
            f"{src} is not a Hugging Face layout checkpoint ({example}): text keys must start "
            "with `model.language_model.`; convert from the bf16 Qwen/Qwen4-35B-A3B export, "
            "not from an mlx-lm or mlx-vlm conversion"
        )
    return weight_map


def quantize_tensor(
    key: str, value: mx.array, pair: tuple[int, int]
) -> dict[str, mx.array]:
    bits, group_size = pair
    if value.ndim < 2 or value.shape[-1] % group_size != 0:
        raise QuantizeError(
            f"{key} has shape {tuple(value.shape)}: its input width is not a multiple of "
            f"group_size {group_size}"
        )
    weight, scales, biases = mx.quantize(value, group_size=group_size, bits=bits)
    module = module_path(key)
    return {
        f"{module}.weight": weight,
        f"{module}.scales": scales,
        f"{module}.biases": biases,
    }


def check_widths(src: Path, weight_map: dict[str, str], recipe) -> None:
    """Refuse an incompatible width before any shard is written."""
    for fname in sorted(set(weight_map.values())):
        with open(src / fname, "rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(length))
        for key, info in header.items():
            group = classify(key) if key != "__metadata__" else None
            pair = recipe.get(group) if group else None
            shape = info["shape"] if pair else []
            if pair and (len(shape) < 2 or shape[-1] % pair[1] != 0):
                raise QuantizeError(
                    f"{key} has shape {tuple(shape)}: its input width is not a multiple "
                    f"of {group}'s group_size {pair[1]}"
                )


def quantization_block(modules: dict[str, str], recipe) -> dict | None:
    """The config's `quantization` block for the modules actually quantized.

    The global pair is G1's: the loader resolves the experts through the
    default, because the split `switch_mlp` keys have no override. Every other
    quantized module gets its own override, keyed by its Hugging Face module
    path, so a default that differs from its group cannot apply to it.
    """
    if not modules:
        return None
    block: dict = {}
    if recipe.get("G1"):
        bits, group_size = recipe["G1"]
        block.update({"group_size": group_size, "bits": bits, "mode": "affine"})
    for module, group in sorted(modules.items()):
        if group == "G1":
            continue
        bits, group_size = recipe[group]
        block[module] = {"group_size": group_size, "bits": bits, "mode": "affine"}
    return block


def copy_non_weights(src: Path, dst: Path) -> None:
    for path in src.iterdir():
        if path.name in NON_WEIGHT_SKIP or path.suffix == ".safetensors":
            continue
        if path.is_dir():
            shutil.copytree(path, dst / path.name)
        elif path.is_file():
            shutil.copy2(path, dst / path.name)


def convert(src: Path, dst: Path, recipe) -> dict[str, int]:
    if dst.exists():
        raise QuantizeError(
            f"output directory {dst} already exists; refusing to overwrite it"
        )
    weight_map = read_index(src)
    # copy_non_weights would recursively copy the output back into itself.
    if any(p.is_dir() and p.samefile(src) for p in dst.resolve().parents):
        raise QuantizeError(f"output directory {dst} must be outside the source {src}")
    check_widths(src, weight_map, recipe)
    dst.mkdir(parents=True)

    out_map: dict[str, str] = {}
    quantized: dict[str, str] = {}
    counts = {g: 0 for g in GROUPS} | {"dense": 0}
    total = 0
    for fname in sorted(set(weight_map.values())):
        out: dict[str, mx.array] = {}
        for key, value in mx.load(str(src / fname)).items():
            group = classify(key)
            pair = recipe.get(group) if group else None
            if pair is None:
                out[key] = value
                counts["dense"] += 1
                continue
            parts = quantize_tensor(key, value, pair)
            mx.eval(*parts.values())
            out.update(parts)
            quantized[module_path(key)] = group
            counts[group] += 1
        mx.save_safetensors(str(dst / fname), out, metadata={"format": "mlx"})
        total += sum(v.nbytes for v in out.values())
        out_map.update({k: fname for k in out})
        print(f"wrote {fname} ({len(out)} tensors)", flush=True)
        del out

    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": out_map}, indent=2)
    )
    config = json.loads((src / "config.json").read_text())
    block = quantization_block(quantized, recipe)
    # The loader prefers a text_config block over the top-level one.
    for scope in (config, config.get("text_config") or {}):
        scope.pop("quantization", None)
        scope.pop("quantization_config", None)
    if block is not None:
        config["quantization"] = block
        config["quantization_config"] = block
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    copy_non_weights(src, dst)
    counts["total_bytes"] = total
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--src", required=True, type=Path, help="bf16 Hugging Face checkpoint"
    )
    parser.add_argument(
        "--dst", required=True, type=Path, help="new output directory outside --src"
    )
    parser.add_argument(
        "--recipe",
        default=None,
        help='JSON object of group -> [bits, group_size] or "dense"; unnamed groups keep the default',
    )
    args = parser.parse_args(argv)
    try:
        recipe = parse_recipe(args.recipe)
        print(
            "recipe: "
            + json.dumps({g: list(p) if p else "dense" for g, p in recipe.items()})
        )
        counts = convert(args.src, args.dst, recipe)
    except (QuantizeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"done: {json.dumps(counts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
