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
"""Copy a checkpoint with its bf16 and f16 tensors widened to f32.

The copy is the reference arm for `examples/logit_trace`: the widening is
exact, so a trace of the copy shows which of two dtypes or kernels is closer
to f32. Other tensors and files are copied unchanged, and quantized
checkpoints are refused.

Usage:
    make_f32_reference.py MODEL_DIR OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
from array import array
from pathlib import Path

CHUNK = 1 << 20
WIDENED = ("BF16", "F16")


def widen_bf16(raw: bytes) -> bytes:
    out = bytearray(len(raw) * 2)
    out[2::4] = raw[0::2]
    out[3::4] = raw[1::2]
    return bytes(out)


def widen_f16(raw: bytes) -> bytes:
    wide = array("f", struct.unpack(f"<{len(raw) // 2}e", raw))
    if sys.byteorder == "big":
        wide.byteswap()
    return wide.tobytes()


WIDEN = {"BF16": widen_bf16, "F16": widen_f16}


def widen_file(source: Path, target: Path) -> int:
    """Write `source` to `target` in f32 and return how many tensors changed."""
    with source.open("rb") as src, target.open("wb") as dst:
        (length,) = struct.unpack("<Q", src.read(8))
        header = json.loads(src.read(length))
        metadata = header.pop("__metadata__", None)
        tensors = sorted(header.items(), key=lambda item: item[1]["data_offsets"][0])
        out, offset, changed = {}, 0, 0
        if metadata is not None:
            out["__metadata__"] = metadata
        for name, info in tensors:
            begin, end = info["data_offsets"]
            wide = info["dtype"] in WIDENED
            size = (end - begin) * (2 if wide else 1)
            out[name] = {
                "dtype": "F32" if wide else info["dtype"],
                "shape": info["shape"],
                "data_offsets": [offset, offset + size],
            }
            offset += size
            changed += wide
        encoded = json.dumps(out).encode()
        encoded += b" " * (-len(encoded) % 8)
        dst.write(struct.pack("<Q", len(encoded)) + encoded)
        for name, info in tensors:
            begin, end = info["data_offsets"]
            src.seek(8 + length + begin)
            left = end - begin
            while left:
                raw = src.read(min(CHUNK, left))
                if not raw:
                    raise ValueError(f"{source}: {name} is truncated")
                left -= len(raw)
                dst.write(WIDEN.get(info["dtype"], bytes)(raw))
    return changed


def make_reference(model: Path, output: Path) -> int:
    model, output = model.resolve(), output.resolve()
    config = json.loads((model / "config.json").read_text())
    if any(key in config for key in ("quantization", "quantization_config")):
        raise ValueError(f"{model} is quantized; an f32 copy would not be a reference")
    if output == model or model in output.parents:
        raise ValueError("the output must be outside the model directory")
    if output.exists():
        raise ValueError(f"{output} already exists")
    files = []
    for root, dirs, names in os.walk(model):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        files += [Path(root, name) for name in names if not name.startswith(".")]
    weights = [path for path in files if path.suffix == ".safetensors"]
    if not weights:
        raise ValueError(f"{model} has no safetensors files")
    output.parent.mkdir(parents=True, exist_ok=True)
    needed = sum(path.stat().st_size for path in files) + sum(
        path.stat().st_size for path in weights
    )
    if shutil.disk_usage(output.parent).free < needed:
        raise ValueError(f"the copy can need {needed / 1e9:.1f} GB, more than is free")

    partial = output.with_name(output.name + ".partial")
    partial.mkdir()
    changed = 0
    try:
        for path in files:
            target = partial / path.relative_to(model)
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".safetensors":
                changed += widen_file(path, target)
            else:
                shutil.copyfile(path, target)
        if not changed:
            raise ValueError(f"{model} has no bf16 or f16 tensors")
        partial.rename(output)
    except BaseException:
        shutil.rmtree(partial)
        raise
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        changed = make_reference(args.model, args.output)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{args.output}: {changed} tensors widened to f32")
    return 0


if __name__ == "__main__":
    sys.exit(main())
