"""Run with NumPy: python3 scripts/requantize_mlp_test.py"""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import requantize_mlp
else:
    import requantize_mlp


INDEX = "model.safetensors.index.json"


class RequantizeMlpTest(unittest.TestCase):
    def write_checkpoint(self, src, shard):
        module = "model.layers.0.mlp.gate_proj"
        defaults = {"bits": 4, "group_size": 64, "mode": "affine"}
        q = {**defaults, module: {**defaults, "bits": 8}}
        # One group spanning 0..15 with unit scale and zero bias.
        tensors = {
            f"{module}.weight": ("U32", [1, 16], bytes(range(16)) * 4),
            f"{module}.scales": ("BF16", [1, 1], b"\x80\x3f"),
            f"{module}.biases": ("BF16", [1, 1], b"\x00\x00"),
        }
        src.mkdir()
        size = requantize_mlp.write_safetensors(src / shard, tensors, None)
        weight_map = dict.fromkeys(tensors, shard)
        idx = {"metadata": {"total_size": size}, "weight_map": weight_map}
        cfg = {"quantization": q, "quantization_config": q}
        (src / INDEX).write_text(json.dumps(idx))
        (src / "config.json").write_text(json.dumps(cfg))
        (src / "tokenizer.json").write_text("{}")
        (src / "extra.safetensors").write_bytes(b"sidecar")
        return module, defaults, weight_map

    def test_rejects_in_place_requantization(self):
        for symlink in (False, True):
            with self.subTest(symlink=symlink), tempfile.TemporaryDirectory() as root:
                src = Path(root) / "src"
                self.write_checkpoint(src, "model.safetensors")
                dst = src
                if symlink:
                    dst = Path(root) / "alias"
                    dst.symlink_to(src, target_is_directory=True)

                before = {p.name: p.read_bytes() for p in src.iterdir()}
                args = ["requantize_mlp.py", "--src", str(src), "--dst", str(dst)]
                err = io.StringIO()
                with patch.object(sys, "argv", args), patch.object(sys, "stderr", err):
                    with self.assertRaises(SystemExit) as exit_error:
                        requantize_mlp.main()
                self.assertEqual(exit_error.exception.code, 2)
                self.assertIn("--dst must be a different directory from --src", err.getvalue())
                self.assertEqual({p.name: p.read_bytes() for p in src.iterdir()}, before)

    def test_copy_preserves_requantized_shard(self):
        for shard, existing in (
            ("model.safetensors", False),
            ("./custom.safetensors", False),
            ("model.safetensors", True),
        ):
            with self.subTest(shard=shard, existing=existing), tempfile.TemporaryDirectory() as root:
                src, dst = Path(root) / "src", Path(root) / "dst"
                module, defaults, weight_map = self.write_checkpoint(src, shard)
                if existing:
                    dst.mkdir()

                args = ["requantize_mlp.py", "--src", str(src), "--dst", str(dst)]
                with patch.object(sys, "argv", args):
                    self.assertEqual(requantize_mlp.main(), 0)

                header, payload, _ = requantize_mlp.read_safetensors(dst / shard)
                self.assertEqual(header[f"{module}.weight"]["shape"], [1, 8])
                packed = bytes.fromhex("10 32 54 76 98 ba dc fe") * 4
                self.assertEqual(payload.tobytes(), packed + b"\x80\x3f\x00\x00")
                out_index = json.loads((dst / INDEX).read_text())
                self.assertEqual(out_index["metadata"]["total_size"], payload.nbytes)
                self.assertEqual(out_index["weight_map"], weight_map)
                config = json.loads((dst / "config.json").read_text())
                self.assertEqual(config["quantization"], defaults)
                self.assertEqual(config["quantization_config"], defaults)
                self.assertEqual((dst / "tokenizer.json").read_text(), "{}")
                self.assertEqual((dst / "extra.safetensors").read_bytes(), b"sidecar")

    def requantize(self, root, modules, cfg, group=32, match=".", extra=()):
        """Convert a one-shard checkpoint of 8-bit modules; return its header and config."""
        parts = {
            "weight": ("U32", [1, 16], bytes(range(16)) * 4),
            "scales": ("BF16", [1, 1], b"\x80\x3f"),
            "biases": ("BF16", [1, 1], b"\x00\x00"),
        }
        tensors = {f"{m}.{part}": spec for m in modules for part, spec in parts.items()}
        tensors.update(extra)  # adds tensors or replaces those above
        shard = "model.safetensors"
        src, dst = Path(root) / "src", Path(root) / "dst"
        src.mkdir()
        size = requantize_mlp.write_safetensors(src / shard, tensors, None)
        idx = {"metadata": {"total_size": size}, "weight_map": dict.fromkeys(tensors, shard)}
        (src / f"{shard}.index.json").write_text(json.dumps(idx))
        (src / "config.json").write_text(json.dumps(cfg))

        args = ["requantize_mlp.py", "--src", str(src), "--dst", str(dst)]
        args += ["--target-group-size", str(group), "--match", match]
        with patch.object(sys, "argv", args):
            self.assertEqual(requantize_mlp.main(), 0)
        header, _, _ = requantize_mlp.read_safetensors(dst / shard)
        return header, json.loads((dst / "config.json").read_text())

    def test_updates_nested_quantization_metadata(self):
        # The tensors carry the wrapper prefix, which config keys may omit.
        bare_gate, bare_down = "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.down_proj"
        gate, down = f"language_model.{bare_gate}", f"language_model.{bare_down}"
        old = {"bits": 8, "group_size": 64}
        defaults = {"bits": 4, "group_size": 32}
        block_float = {**defaults, "mode": "mxfp4"}  # never describes the affine output
        # The last pattern selects only the bare key, which no tensor carries.
        for group, match in ((32, "gate_proj$"), (64, "gate_proj$"), (32, r"^model\.")):
            with self.subTest(group=group, match=match), tempfile.TemporaryDirectory() as root:
                cfg = {
                    "quantization": {**block_float, gate: old, bare_gate: old, down: old},
                    "quantization_config": {"quant_method": "gptq", **old},
                    "text_config": {
                        "hidden_size": 64,
                        "quantization": {**defaults, bare_gate: old, bare_down: old},
                        # Both modules are 8-bit here through the defaults alone.
                        "quantization_config": dict(old),
                    },
                }
                header, config = self.requantize(root, (gate, down), cfg, group, match)
                self.assertEqual(header[f"{down}.weight"]["shape"], [1, 16])
                # Only entries of a converted gate_proj may differ from the source config.
                if match == "gate_proj$":
                    self.assertEqual(header[f"{gate}.scales"]["shape"], [1, 64 // group])
                    new = {"bits": 4, "group_size": group}
                    text = cfg["text_config"]
                    cfg["quantization"][gate] = cfg["quantization"][bare_gate] = new
                    text["quantization_config"][gate] = new
                    if new == defaults:
                        del text["quantization"][bare_gate]
                    else:
                        text["quantization"][bare_gate] = new
                self.assertEqual(config, cfg)

    def test_nested_block_follows_its_own_declaration(self):
        gate = "model.layers.0.mlp.gate_proj"
        old, new = {"bits": 8, "group_size": 64}, {"bits": 4, "group_size": 32}
        defaults = {"bits": 4, "group_size": 64}
        for nested, added in (
            ({"quant_method": "optiq", **defaults}, {}),  # external formats stay as they are
            ({"mode": "optiq", **defaults}, {}),
            ({"mode": "AFFINE", **defaults}, {}),
            ({"mode": " affine ", **defaults}, {}),
            ({"mode": "", **defaults}, {}),
            ({"quant_method": " affine ", **defaults}, {gate: new}),
            ({"group_size": 32}, {}),  # implicit 4 bits already match
            ({"quant_method": "AFFINE", **defaults}, {gate: new}),  # names an MLX scheme
            ({gate: old}, {gate: new}),  # implicit group 64 cannot replace the entry
        ):
            with self.subTest(nested=nested), tempfile.TemporaryDirectory() as root:
                cfg = {"quantization": {**new, gate: old}, "text_config": {"quantization": nested}}
                _, config = self.requantize(root, [gate], cfg)
                self.assertEqual(config["quantization"], new)
                self.assertEqual(config["text_config"], {"quantization": {**nested, **added}})

    def test_omitted_quantization_defaults(self):
        gate = "model.layers.0.mlp.gate_proj"
        new = {"bits": 4, "group_size": 32}
        for nested in ({"mode": "affine", "bits": 8}, {"group_size": 64}, {}):
            with self.subTest(nested=nested), tempfile.TemporaryDirectory() as root:
                cfg = {
                    "quantization": {gate: {"bits": 8}},
                    "text_config": {"quantization": nested, "quantization_config": nested},
                }
                _, config = self.requantize(root, [gate], cfg)
                self.assertEqual(config["quantization"], {gate: new})
                text = config["text_config"]
                self.assertEqual(text["quantization"], {**nested, gate: new})
                self.assertEqual(text["quantization_config"], nested)

    def test_rejects_inexact_root_mode_before_writing(self):
        gate = "model.layers.0.mlp.gate_proj"
        for mode in ("AFFINE", " affine ", ""):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                cfg = {"quantization": {"mode": mode, gate: {"bits": 8, "group_size": 64}}}
                with self.assertRaisesRegex(SystemExit, "only MLX quantization"):
                    self.requantize(root, [gate], cfg)
                self.assertFalse((Path(root) / "dst").exists())

    def test_rejects_external_root_quantization(self):
        gate = "model.layers.0.mlp.gate_proj"
        old = {"bits": 8, "group_size": 64}
        cfg = {"quantization": {"quant_method": "optiq", "bits": 4, "group_size": 64, gate: old}}
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(SystemExit, "optiq"):
                self.requantize(root, [gate], cfg)
            self.assertFalse((Path(root) / "dst").exists())

    def test_keeps_override_of_unselected_module(self):
        # Both names have tensors here, so neither key is another spelling of the other.
        bare = "model.layers.0.mlp.gate_proj"
        wrapped = f"language_model.{bare}"
        old, new = {"bits": 8, "group_size": 64}, {"bits": 4, "group_size": 32}
        for selected, other in ((bare, wrapped), (wrapped, bare)):
            # The other module is 8-bit by its own entry, by the selected one's or by default.
            for nested in (
                {**new, other: old},
                {other: old},  # implicit 4-bit group 64
                {"bits": 8},  # implicit group 64
                {**new, selected: old},
                {"bits": 4, "group_size": 128, selected: old},  # as many bits per group as `old`
                old,
                {**old, other: True},
            ):
                with self.subTest(selected, nested=nested), tempfile.TemporaryDirectory() as root:
                    cfg = {
                        "quantization": {**new, selected: old, other: old},
                        "text_config": {"quantization": nested},
                    }
                    header, config = self.requantize(
                        root, (bare, wrapped), cfg, match=f"^{selected}$"
                    )
                    self.assertEqual(header[f"{selected}.weight"]["shape"], [1, 8])
                    self.assertEqual(header[f"{other}.weight"]["shape"], [1, 16])
                    # Without an entry of its own, either would load with the other's.
                    cfg["quantization"][selected] = new
                    cfg["text_config"]["quantization"] = {**nested, selected: new, other: old}
                    self.assertEqual(config, cfg)

    def test_unselected_module_that_is_not_8_bit(self):
        gate = "model.layers.0.mlp.gate_proj"
        other = f"language_model.{gate}"  # has tensors of its own but no entry
        new = {"bits": 4, "group_size": 32}
        defaults = {"bits": 4, "group_size": 64, "mode": "affine"}
        packed = ("U32", [1, 8], bytes(32))  # 4-bit, as the defaults say
        dense = ("BF16", [1, 64], bytes(128))
        for modules, weight, group, entries in (
            ((gate, other), packed, 64, {}),
            ((gate, other), packed, 32, {gate: new, other: defaults}),
            ((gate,), dense, 32, {gate: new}),
        ):
            with self.subTest(entries=entries), tempfile.TemporaryDirectory() as root:
                block = {**defaults, gate: {"bits": 8, "group_size": 64}}
                cfg = {"quantization": block, "text_config": {"quantization": block}}
                extra = {f"{other}.weight": weight}
                _, config = self.requantize(root, modules, cfg, group, extra=extra)
                self.assertEqual(config["quantization"], {**defaults, **entries})
                self.assertEqual(config["text_config"], {"quantization": {**defaults, **entries}})

    def test_true_at_exact_key_uses_block_defaults(self):
        gate = "model.layers.0.mlp.gate_proj"
        other = f"language_model.{gate}"
        old, kept = {"bits": 8, "group_size": 64}, {"bits": 8, "group_size": 32}
        block = {**kept, gate: old, other: True}
        cfg = {
            "quantization": {**block, other: kept},
            "text_config": {"quantization": block},
        }
        extra = {
            f"{other}.scales": ("BF16", [1, 2], bytes(4)),
            f"{other}.biases": ("BF16", [1, 2], bytes(4)),
        }
        with tempfile.TemporaryDirectory() as root:
            header, config = self.requantize(root, (gate, other), cfg, 32, "^model", extra)
            self.assertEqual(header[f"{other}.scales"]["shape"], [1, 2])
            self.assertEqual(config["text_config"]["quantization"][other], kept)

    def test_unselected_affine_fallback_keeps_declared_four_bits(self):
        gate = "model.layers.0.mlp.gate_proj"
        other = f"language_model.{gate}"
        old = {"bits": 8, "group_size": 64}
        source = {"bits": 4, "group_size": 16}
        for group in (32, 64, 128):
            with self.subTest(group=group), tempfile.TemporaryDirectory() as root:
                cfg = {
                    "quantization": {gate: old, other: {"bits": 4, "group_size": group}},
                    "text_config": {"quantization": {**source, gate: old, other: True}},
                }
                count = 128 // group
                extra = {
                    f"{other}.{key}": ("BF16", [1, count], bytes(2 * count))
                    for key in ("scales", "biases")
                }
                header, config = self.requantize(root, (gate, other), cfg, 32, "^model", extra)
                self.assertEqual(header[f"{other}.weight"]["shape"], [1, 16])
                # The loader recovers the repacked group size from the declared bit width.
                self.assertEqual(config["text_config"]["quantization"][other], source)

    def test_true_at_bare_key_uses_wrapped_fallback(self):
        bare = "model.layers.0.mlp.gate_proj"
        wrapped = f"language_model.{bare}"
        old = {"bits": 8, "group_size": 64}
        new = {"bits": 4, "group_size": 32}
        block = {**new, bare: True, wrapped: old}
        cfg = {
            "quantization": {**new, bare: old, wrapped: old},
            "text_config": {"quantization": block},
        }
        with tempfile.TemporaryDirectory() as root:
            header, config = self.requantize(root, (bare, wrapped), cfg, 32, "^language_model")
            self.assertEqual(header[f"{bare}.weight"]["shape"], [1, 16])
            self.assertEqual(header[f"{bare}.scales"]["shape"], [1, 1])
            self.assertEqual(config["text_config"]["quantization"], {**new, bare: old, wrapped: new})

    def test_keeps_inherited_group_of_unselected_module(self):
        gate = "model.layers.0.mlp.gate_proj"
        other = f"language_model.{gate}"
        partial = {"bits": 8}
        block = {"group_size": 32, gate: partial}
        cfg = {
            "quantization": {
                gate: {"bits": 8, "group_size": 64},
                other: {"bits": 8, "group_size": 32},
            },
            "text_config": {"quantization": block},
        }
        extra = {
            f"{other}.scales": ("BF16", [1, 2], bytes(4)),
            f"{other}.biases": ("BF16", [1, 2], bytes(4)),
        }
        with tempfile.TemporaryDirectory() as root:
            header, config = self.requantize(root, (gate, other), cfg, 32, "^model", extra)
            self.assertEqual(header[f"{other}.weight"]["shape"], [1, 16])
            self.assertEqual(header[f"{other}.scales"]["shape"], [1, 2])
            new = {"bits": 4, "group_size": 32}
            expected = {**block, gate: new, other: partial}
            self.assertEqual(config["text_config"]["quantization"], expected)

    def test_unselected_module_infers_bits_from_fallback_group(self):
        bare = "model.layers.0.mlp.gate_proj"
        wrapped = f"language_model.{bare}"
        old, kept = {"bits": 8, "group_size": 64}, {"bits": 4, "group_size": 64}
        for selected, other in ((bare, wrapped), (wrapped, bare)):
            # Eight words per scale fit both 8/32 and 4/64. The selected key's
            # original override supplies group 64 for the other module.
            nested = {"bits": 8, "group_size": 32, selected: old}
            cfg = {
                "quantization": {**nested, other: kept},
                "text_config": {"quantization": nested},
            }
            extra = {f"{other}.weight": ("U32", [1, 8], bytes(32))}
            for group in (32, 64):
                with self.subTest(selected, group=group), tempfile.TemporaryDirectory() as root:
                    header, config = self.requantize(
                        root, (bare, wrapped), cfg, group, f"^{selected}$", extra
                    )
                    self.assertEqual(header[f"{other}.weight"]["shape"], [1, 8])
                    self.assertEqual(header[f"{other}.scales"]["shape"], [1, 1])
                    new = {"bits": 4, "group_size": group}
                    expected = {**nested, selected: new, other: kept}
                    self.assertEqual(config["quantization"], expected)
                    self.assertEqual(config["text_config"]["quantization"], expected)


if __name__ == "__main__":
    unittest.main()
