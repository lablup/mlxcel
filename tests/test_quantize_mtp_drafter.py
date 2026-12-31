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

"""Check the drafter quantizer's mode handling without installing MLX."""

import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "tools" / "quantize_mtp_drafter.py"


class DrafterModeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.src, self.tgt, self.dst = root / "src", root / "tgt", root / "dst"
        self.src.mkdir()
        self.tgt.mkdir()
        (self.src / "config.json").write_text("{}")
        self.mx = Mock()
        self.weight = SimpleNamespace(ndim=2, shape=(1, 64), nbytes=128)
        self.mx.load.return_value = {"fc.weight": self.weight}
        self.mx.quantize.return_value = (
            SimpleNamespace(shape=(1, 8), nbytes=32),
            Mock(nbytes=2),
            Mock(nbytes=2),
        )

    def convert(self, scheme):
        (self.tgt / "config.json").write_text(json.dumps({"quantization": scheme}))
        modules = {"mlx": SimpleNamespace(core=self.mx), "mlx.core": self.mx}
        argv = [str(p) for p in (SCRIPT, self.src, self.tgt, self.dst)]
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv):
            runpy.run_path(str(SCRIPT), run_name="__main__")

    def test_rejects_non_affine_before_loading_or_creating_output(self):
        for mode, group, bits in (("mxfp4", 32, 4), ("mxfp8", 32, 8), ("nvfp4", 16, 4)):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(SystemExit, f"{mode}.*affine"):
                    self.convert({"group_size": group, "bits": bits, "mode": mode})
                self.mx.load.assert_not_called()
                self.mx.save_safetensors.assert_not_called()
                self.assertFalse(self.dst.exists())

    def test_unknown_mode_preserves_existing_output(self):
        self.dst.mkdir()
        for name in ("config.json", "model.safetensors"):
            (self.dst / name).write_bytes(b"original")
        with self.assertRaisesRegex(SystemExit, "unknown.*affine"):
            self.convert({"group_size": 64, "bits": 4, "mode": "unknown"})
        self.mx.load.assert_not_called()
        self.mx.save_safetensors.assert_not_called()
        for name in ("config.json", "model.safetensors"):
            self.assertEqual((self.dst / name).read_bytes(), b"original")

    def check_affine(self, **options):
        self.convert({"group_size": 64, "bits": 4, **options})
        self.mx.quantize.assert_called_once_with(self.weight, group_size=64, bits=4)
        packed, scales, biases = self.mx.quantize.return_value
        self.mx.save_safetensors.assert_called_once_with(
            str(self.dst / "model.safetensors"),
            {"fc.weight": packed, "fc.scales": scales, "fc.biases": biases},
        )
        cfg = json.loads((self.dst / "config.json").read_text())
        self.assertEqual(cfg["quantization"], {"group_size": 64, "bits": 4, "mode": "affine"})

    def test_explicit_affine(self):
        self.check_affine(mode="affine")

    def test_omitted_mode_defaults_to_affine(self):
        self.check_affine()


if __name__ == "__main__":
    unittest.main()
