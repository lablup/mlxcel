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
"""Tests for scripts/quantize_qwen4_moe.py (issue #3795).

Run with an interpreter that has `mlx` installed:

    python3 scripts/quantize_qwen4_moe_test.py

Every case builds a small synthetic checkpoint with the real Hugging Face
`Qwen/Qwen4-35B-A3B` key names (shapes shrunk), runs the quantizer on it as a
subprocess, and reads the output back.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import mlx.core as mx
except ModuleNotFoundError:
    sys.exit(
        "quantize_qwen4_moe_test.py needs the `mlx` Python package (pip install mlx)"
    )

SCRIPT = Path(__file__).resolve().parent / "quantize_qwen4_moe.py"
P = "model.language_model."
L = P + "layers."

# key -> (shape, group). `None` means the key must stay dense.
BF16_KEYS: dict[str, tuple[tuple[int, ...], str | None]] = {
    "lm_head.weight": ((256, 128), "G4"),
    P + "embed_tokens.weight": ((256, 128), "G4"),
    P + "hyper_connection_mixer.hc_norm.weight": ((128,), None),
    P + "hyper_connection_mixer.input_mix_weight_down.weight": ((64, 128), "G5"),
    P + "hyper_connection_mixer.input_mix_weight_up.weight": ((128, 128), "G5"),
    L + "0.attn_hyper_connection.block_inject_weight.weight": ((4, 128), "G5"),
    L + "0.attn_hyper_connection.hc_norm.weight": ((128,), None),
    L + "0.attn_hyper_connection.input_mix_weight_down.weight": ((64, 128), "G5"),
    L + "0.attn_hyper_connection.input_mix_weight_up.weight": ((128, 128), "G5"),
    L + "0.mlp_hyper_connection.block_inject_weight.weight": ((4, 128), "G5"),
    L + "0.mlp_hyper_connection.hc_norm.weight": ((128,), None),
    L + "0.mlp_hyper_connection.input_mix_weight_down.weight": ((64, 128), "G5"),
    L + "0.mlp_hyper_connection.input_mix_weight_up.weight": ((128, 128), "G5"),
    L + "0.linear_attn.A_log": ((4,), None),
    L + "0.linear_attn.dt_bias": ((4,), None),
    L + "0.linear_attn.conv1d.weight": ((64, 1, 4), None),
    L + "0.linear_attn.norm.weight": ((32,), None),
    L + "0.linear_attn.in_proj_qkv.weight": ((64, 128), "G3"),
    L + "0.linear_attn.in_proj_z.weight": ((64, 128), "G3"),
    L + "0.linear_attn.in_proj_a.weight": ((4, 128), "G3"),
    L + "0.linear_attn.in_proj_b.weight": ((4, 128), "G3"),
    L + "0.linear_attn.out_proj.weight": ((128, 128), "G3"),
    L + "0.mlp.gate.weight": ((4, 128), None),
    L + "0.mlp.experts.gate_up_proj": ((4, 64, 128), "G1"),
    L + "0.mlp.experts.down_proj": ((4, 128, 128), "G1"),
    L + "0.mlp.shared_expert.gate_proj.weight": ((32, 128), "G7"),
    L + "0.mlp.shared_expert.up_proj.weight": ((32, 128), "G7"),
    L + "0.mlp.shared_expert.down_proj.weight": ((128, 64), "G7"),
    L + "0.mlp.shared_expert_gate.weight": ((1, 128), "G7"),
    L + "1.ple.conv1d.weight": ((128, 1, 4), None),
    L + "1.ple.norm_conv.weight": ((128,), None),
    L + "1.ple.norm_key.weight": ((128,), None),
    L + "1.ple.norm_query.weight": ((128,), None),
    L + "1.ple.key_proj.weight": ((128, 128), "G8"),
    L + "1.ple.value_proj.weight": ((128, 128), "G8"),
    L + "1.ple.ple_embedding.ngram_embedding.shard_0.weight": ((96, 128), "G2"),
    L + "1.ple.ple_embedding.ngram_embedding.shard_1.weight": ((96, 128), "G2"),
    L + "3.self_attn.q_proj.weight": ((128, 128), "G6"),
    L + "3.self_attn.k_proj.weight": ((32, 128), "G6"),
    L + "3.self_attn.v_proj.weight": ((32, 128), "G6"),
    L + "3.self_attn.o_proj.weight": ((128, 128), "G6"),
    L + "3.self_attn.indexer.index_qk_proj.weight": ((32, 128), "G6"),
    L + "3.self_attn.indexer.k_layernorm.weight": ((32,), None),
    L + "3.self_attn.indexer.q_layernorm.weight": ((32,), None),
    L + "3.self_attn.k_norm.weight": ((32,), None),
    L + "3.self_attn.q_norm.weight": ((32,), None),
    # Same suffixes as quantized groups, outside the text model: stay dense.
    "mtp.layers.0.mlp.experts.gate_up_proj": ((4, 64, 128), None),
    "mtp.layers.0.self_attn.q_proj.weight": ((128, 128), None),
    "mtp.fc_hidden.weight": ((128, 128), None),
    "model.visual.blocks.0.attn.qkv.weight": ((96, 128), None),
}
I64_KEYS = {
    L + "1.ple.ple_embedding.layer_multipliers": [1, 2, 3],
    L + "1.ple.ple_embedding.ngram_heads_offsets": [0, 96],
    L + "1.ple.ple_embedding.ngram_heads_vocab_sizes": [96, 96],
}
ALL4 = {f"G{i}": [4, 64] for i in range(1, 9)}


def module_of(key: str) -> str:
    return key.removesuffix(".weight")


def make_source(root: Path, keys=None) -> Path:
    src = root / "src"
    src.mkdir()
    keys = BF16_KEYS if keys is None else keys
    mx.random.seed(3795)
    tensors = {
        k: mx.random.normal(shape).astype(mx.bfloat16) for k, (shape, _) in keys.items()
    }
    tensors.update({k: mx.array(v, dtype=mx.int64) for k, v in I64_KEYS.items()})
    names = sorted(tensors)
    half = len(names) // 2
    weight_map = {}
    for i, part in enumerate((names[:half], names[half:]), start=1):
        fname = f"model-0000{i}-of-00002.safetensors"
        mx.save_safetensors(str(src / fname), {k: tensors[k] for k in part})
        weight_map.update({k: fname for k in part})
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    config = {"model_type": "qwen4_moe", "text_config": {"hidden_size": 128}}
    (src / "config.json").write_text(json.dumps(config))
    (src / "tokenizer_config.json").write_text("{}")
    (src / "tokenizer-compat").mkdir()
    (src / "tokenizer-compat" / "vocab.txt").write_text("a\n")
    return src


def run(src: Path, dst: Path, recipe) -> subprocess.CompletedProcess:
    args = [sys.executable, str(SCRIPT), "--src", str(src), "--dst", str(dst)]
    if recipe is not None:
        args += ["--recipe", recipe if isinstance(recipe, str) else json.dumps(recipe)]
    return subprocess.run(args, capture_output=True, text=True, check=False)


def load_all(dst: Path) -> dict:
    index = json.loads((dst / "model.safetensors.index.json").read_text())
    out = {}
    for fname in sorted(set(index["weight_map"].values())):
        out.update(mx.load(str(dst / fname)))
    assert set(out) == set(index["weight_map"]), "index and shards disagree"
    return out


class QuantizeQwen4MoeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = make_source(self.root)
        self.source = {}
        for fname in (
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ):
            self.source.update(mx.load(str(self.src / fname)))

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, recipe, name="dst"):
        dst = self.root / name
        result = run(self.src, dst, recipe)
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads((dst / "config.json").read_text())
        return dst, config, load_all(dst)

    def test_script_exists(self):
        self.assertTrue(SCRIPT.is_file(), f"{SCRIPT} does not exist")

    def test_every_listed_key_lands_in_exactly_one_group(self):
        spec = importlib.util.spec_from_file_location("quantize_qwen4_moe", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for key, (_, group) in BF16_KEYS.items():
            self.assertEqual(module.classify(key), group, key)
        for key in I64_KEYS:
            self.assertIsNone(module.classify(key), key)
        overlapping = {"A": [r"\.q_proj\.weight$"], "B": [r"self_attn\.q_proj"]}
        with self.assertRaisesRegex(ValueError, "matches groups A and B"):
            module.classify(L + "3.self_attn.q_proj.weight", overlapping)

    def test_router_norms_and_outside_keys_stay_dense_and_unchanged(self):
        _, _, out = self.build(ALL4)
        for key, (_, group) in BF16_KEYS.items():
            if group is not None:
                continue
            self.assertNotIn(module_of(key) + ".scales", out, key)
            self.assertEqual(out[key].dtype, mx.bfloat16, key)
            self.assertTrue(mx.array_equal(out[key], self.source[key]).item(), key)
        for key, values in I64_KEYS.items():
            self.assertEqual(out[key].dtype, mx.int64, key)
            self.assertEqual(out[key].tolist(), values, key)

    def test_global_pair_is_g1_and_overrides_use_hf_module_paths(self):
        recipe = dict(ALL4, G1=[8, 64], G7=[8, 32])
        dst, config, out = self.build(recipe)
        for block in ("quantization", "quantization_config"):
            quant = config[block]
            self.assertEqual((quant["bits"], quant["group_size"]), (8, 64), block)
            self.assertEqual(quant["mode"], "affine")
            overrides = {k: v for k, v in quant.items() if isinstance(v, dict)}
            expected = {
                module_of(k): group
                for k, (_, group) in BF16_KEYS.items()
                if group not in (None, "G1")
            }
            self.assertEqual(set(overrides), set(expected), block)
            for module, group in expected.items():
                self.assertTrue(module == "lm_head" or module.startswith(P), module)
                self.assertEqual(
                    [overrides[module]["bits"], overrides[module]["group_size"]],
                    recipe[group],
                    module,
                )
        self.assertIn(L + "1.ple.ple_embedding.ngram_embedding.shard_0", overrides)
        self.assertIn(L + "0.mlp.experts.gate_up_proj.weight", out)
        self.assertIn(L + "0.mlp.experts.gate_up_proj.scales", out)
        self.assertNotIn(L + "0.mlp.experts.gate_up_proj", out)
        self.assertEqual(out[L + "0.mlp.experts.gate_up_proj.scales"].shape, (4, 64, 2))
        self.assertEqual(
            out[L + "0.mlp.experts.gate_up_proj.scales"].dtype, mx.bfloat16
        )
        self.assertTrue((dst / "tokenizer_config.json").is_file())
        self.assertTrue((dst / "tokenizer-compat" / "vocab.txt").is_file())

    def test_dequantize_round_trip_within_expected_error(self):
        mean_error = {}
        for bits in (4, 8):
            _, _, out = self.build(
                {f"G{i}": [bits, 64] for i in range(1, 9)}, f"dst{bits}"
            )
            checked, total, count = 0, 0.0, 0
            for key, (shape, group) in BF16_KEYS.items():
                if group is None:
                    continue
                module = module_of(key)
                scales = out[module + ".scales"].astype(mx.float32)
                # MLX has no fused dequantize kernel on the CPU backend: it
                # evaluates multiply then add in the scale dtype, so bf16
                # scales add an intermediate bf16 rounding the Metal kernel
                # does not. Cast the scales and biases to float32 so every
                # backend runs the same fp32 affine step and the one-step
                # bound below stays exact.
                restored = mx.dequantize(
                    out[module + ".weight"],
                    out[module + ".scales"].astype(mx.float32),
                    out[module + ".biases"].astype(mx.float32),
                    group_size=64,
                    bits=bits,
                ).astype(mx.float32)
                self.assertEqual(restored.shape, shape, key)
                source = self.source[key].astype(mx.float32)
                grouped = (*shape[:-1], -1, 64)
                error = mx.abs(restored - source).reshape(grouped)
                magnitude = mx.abs(source).reshape(grouped).max(axis=-1)
                # MLX's affine quantizer keeps zero exact, which can cost up to
                # one step instead of half; the bf16 output adds one rounding
                # of the value itself.
                bound = mx.abs(scales) + magnitude * 2.0**-7
                self.assertTrue(
                    mx.all(error.max(axis=-1) <= bound).item(), f"{key} at {bits} bits"
                )
                total += error.sum().item()
                count += error.size
                checked += 1
            self.assertEqual(checked, sum(1 for _, g in BF16_KEYS.values() if g))
            mean_error[bits] = total / count
        # Sixteen times the levels: the 8-bit error must be far below 4-bit's.
        self.assertLess(mean_error[8], mean_error[4] / 8, mean_error)

    def test_default_recipe_keeps_the_mixers_at_group_size_32(self):
        _, config, _ = self.build(None)
        quant = config["quantization"]
        self.assertEqual((quant["bits"], quant["group_size"]), (4, 64))
        for key, (_, group) in BF16_KEYS.items():
            if group in (None, "G1"):
                continue
            pair = quant[module_of(key)]
            expected = (4, 32) if group == "G5" else (4, 64)
            self.assertEqual((pair["bits"], pair["group_size"]), expected, key)

    def test_dense_g1_writes_no_global_pair(self):
        recipe = {g: "dense" for g in ALL4} | {"G2": [4, 64]}
        _, config, out = self.build(recipe)
        quant = config["quantization"]
        self.assertNotIn("bits", quant)
        self.assertNotIn("group_size", quant)
        self.assertEqual(
            set(quant),
            {
                L + "1.ple.ple_embedding.ngram_embedding.shard_0",
                L + "1.ple.ple_embedding.ngram_embedding.shard_1",
            },
        )
        self.assertIn(L + "0.mlp.experts.gate_up_proj", out)
        self.assertNotIn(L + "0.mlp.experts.gate_up_proj.scales", out)

    def test_all_dense_writes_no_quantization_block(self):
        _, config, out = self.build({g: "dense" for g in ALL4})
        self.assertNotIn("quantization", config)
        self.assertNotIn("quantization_config", config)
        self.assertFalse(any(k.endswith(".scales") for k in out))

    def test_output_must_be_outside_source(self):
        self.build(ALL4, "src-q4")  # A sibling with the same prefix is fine.
        alias = self.root / "alias"
        alias.symlink_to(self.src / "tokenizer-compat", target_is_directory=True)
        destinations = [self.src / "q4", self.src / "outputs" / "q4", alias / "q4"]
        if (self.root / "SRC").is_dir():  # Case-insensitive filesystem.
            destinations.append(self.root / "SRC" / "q8")
        for dst in destinations:
            with self.subTest(dst=dst):
                result = run(self.src, dst, ALL4)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("outside the source", result.stderr)
                self.assertFalse(dst.exists())
        self.assertFalse((self.src / "outputs").exists())

    def test_refusals(self):
        cases = {
            "unknown group": ({"G9": [4, 64]}, "unknown group G9"),
            "bad pair": ({"G3": [7, 64]}, "G3"),
            "incompatible width": ({"G7": [4, 128]}, "shared_expert.down_proj"),
        }
        for name, (recipe, message) in cases.items():
            result = run(self.src, self.root / name.replace(" ", "_"), recipe)
            self.assertNotEqual(result.returncode, 0, name)
            self.assertIn(message, result.stderr, name)

        existing = self.root / "existing"
        existing.mkdir()
        result = run(self.src, existing, ALL4)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)

        mlx_lm_root = self.root / "mlxlm"
        mlx_lm_root.mkdir()
        renamed = {
            "model." + k[len(P) :] if k.startswith(P) else k: v
            for k, v in BF16_KEYS.items()
        }
        mlx_lm_src = make_source(mlx_lm_root, renamed)
        result = run(mlx_lm_src, mlx_lm_root / "dst", ALL4)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not a Hugging Face layout", result.stderr)


if __name__ == "__main__":
    unittest.main()
