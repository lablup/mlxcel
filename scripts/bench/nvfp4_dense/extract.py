#!/usr/bin/env python3
"""Extract the raw ModelOpt layer-zero gate projection for probe.hip."""

import argparse
import json
import struct
from pathlib import Path


def extract(model, dest):
    prefix = "model.language_model.layers.0.mlp.gate_proj."
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with dest.open("xb") as out:
        for suffix, dtype, shape, size in [
            ("weight_scale_2", "F32", [], 4),
            ("weight", "U8", [21504, 2688], 21504 * 2688),
            ("weight_scale", "F8_E4M3", [21504, 336], 21504 * 336),
        ]:
            name = prefix + suffix
            with (model / index[name]).open("rb") as f:
                (length,) = struct.unpack("<Q", f.read(8))
                entry = json.loads(f.read(length))[name]
                lo, hi = entry["data_offsets"]
                if (entry["dtype"], entry["shape"], hi - lo) != (dtype, shape, size):
                    raise ValueError(name)
                f.seek(8 + length + lo)
                data = f.read(size)
                if len(data) != size:
                    raise EOFError(name)
                out.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.model, args.output)
