# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Extract the gate projection from NVIDIA Gemma 4 31B NVFP4 without transcoding."""

import json
import math
import struct
import sys
from pathlib import Path

PREFIX = "model.language_model.layers.0.mlp.gate_proj."
TENSORS = [
    ("weight_scale_2", "F32", [], 4),
    ("weight_scale", "F8_E4M3", [21504, 336], 1),
    ("weight", "U8", [21504, 2688], 1),
]


def read_tensor(path, name, dtype, shape, width):
    with path.open("rb") as shard:
        (size,) = struct.unpack("<Q", shard.read(8))
        if size > 100_000_000:
            raise ValueError("Oversized safetensors header")
        header = json.loads(shard.read(size))[name]
        start, end = header["data_offsets"]
        count = math.prod(shape) * width
        if (
            header["dtype"] != dtype
            or header["shape"] != shape
            or start < 0
            or end - start != count
        ):
            raise ValueError(f"Unexpected layout for {name}")
        shard.seek(8 + size + start)
        data = shard.read(count)
        if len(data) != count:
            raise ValueError(f"Truncated {name}")
        return data


def extract(root, output):
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with output.open("xb") as out:
        for suffix, dtype, shape, width in TENSORS:
            name = PREFIX + suffix
            path = (root / index[name]).resolve()
            if path.parent != root.resolve():
                raise ValueError("Shard outside checkpoint")
            out.write(read_tensor(path, name, dtype, shape, width))


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
