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

"""Tests for the f32 reference checkpoint writer."""
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from scripts import make_f32_reference as f32ref


def write_model(root: Path, tensors: dict, config: dict | None = None) -> None:
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config or {"model_type": "llama"}))
    header, body = {"__metadata__": {"format": "mlx"}}, b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [len(body), len(body) + len(raw)],
        }
        body += raw
    encoded = json.dumps(header).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + body)


def read_tensors(path: Path) -> dict:
    data = path.read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + length])
    header.pop("__metadata__")
    return {
        name: (info["dtype"], info["shape"], data[8 + length :][slice(*info["data_offsets"])])
        for name, info in header.items()
    }


class MakeF32ReferenceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_every_f16_value_widens_exactly(self):
        raw = struct.pack("<65536H", *range(65536))
        wide = struct.unpack("<65536f", f32ref.widen_f16(raw))
        for got, want in zip(wide, struct.unpack("<65536e", raw)):
            self.assertTrue(got == want or math.isnan(got) and math.isnan(want))
            self.assertEqual(math.copysign(1, got), math.copysign(1, want))

    def test_bf16_is_the_high_half_of_f32(self):
        raw = struct.pack("<4H", 0x3F80, 0xC049, 0x7F80, 0x0001)
        wide = struct.unpack("<4I", f32ref.widen_bf16(raw))
        self.assertEqual(wide, (0x3F800000, 0xC0490000, 0x7F800000, 0x00010000))

    def test_copy_widens_floats_and_keeps_the_rest(self):
        ids = struct.pack("<2i", 7, -1)
        write_model(
            self.root / "m",
            {
                "a": ("BF16", [2], struct.pack("<2H", 0x3F80, 0x4000)),
                "ids": ("I32", [2], ids),
                "b": ("F16", [1, 2], struct.pack("<2e", 0.5, -3.0)),
            },
        )
        pooling = self.root / "m" / "1_Pooling"
        pooling.mkdir()
        (pooling / "config.json").write_text("{}")
        before = (self.root / "m" / "model.safetensors").read_bytes()
        self.assertEqual(f32ref.make_reference(self.root / "m", self.root / "out"), 2)
        got = read_tensors(self.root / "out" / "model.safetensors")
        self.assertEqual(got["a"], ("F32", [2], struct.pack("<2f", 1.0, 2.0)))
        self.assertEqual(got["b"], ("F32", [1, 2], struct.pack("<2f", 0.5, -3.0)))
        self.assertEqual(got["ids"], ("I32", [2], ids))
        self.assertTrue((self.root / "out" / "1_Pooling" / "config.json").is_file())
        self.assertEqual((self.root / "m" / "model.safetensors").read_bytes(), before)

    def test_refusals_leave_no_output(self):
        half = {"a": ("BF16", [1], b"\x80\x3f")}
        write_model(self.root / "q", half, {"quantization": {"bits": 4}})
        write_model(self.root / "f32", {"a": ("F32", [1], b"\0\0\x80\x3f")})
        write_model(self.root / "cut", {"a": ("BF16", [1], b"\x80\x3f")})
        weights = self.root / "cut" / "model.safetensors"
        weights.write_bytes(weights.read_bytes()[:-2])
        write_model(self.root / "ok", half)
        for model, output in (
            ("q", "out"),
            ("f32", "out"),
            ("cut", "out"),
            ("ok", "ok/inside"),
            ("ok", "f32"),
        ):
            with self.subTest(model=model, output=output), self.assertRaises(ValueError):
                f32ref.make_reference(self.root / model, self.root / output)
        self.assertEqual(
            sorted(path.name for path in self.root.iterdir()), ["cut", "f32", "ok", "q"]
        )


if __name__ == "__main__":
    unittest.main()
