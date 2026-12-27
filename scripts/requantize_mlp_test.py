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


if __name__ == "__main__":
    unittest.main()
