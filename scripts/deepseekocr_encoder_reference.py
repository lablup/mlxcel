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

"""Generate the reference signatures used by tests/deepseekocr_encoder_parity.rs."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm.utils import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Local mlx-community/DeepSeek-OCR-4bit checkpoint")
    args = parser.parse_args()
    # Only the vision towers run here; load_model skips tokenizer and
    # processor resolution, which depends on the installed transformers.
    model = load_model(Path(args.checkpoint))

    pixels = (np.arange(1024 * 1024 * 3) % 255).astype(np.float32)
    pixels = ((pixels / 255 - 0.5) / 0.5).reshape(1, 1024, 1024, 3)
    x = mx.array(pixels).astype(mx.bfloat16)
    sam = model.sam_model(x)
    clip = model.vision_model(x, patch_embeds=sam)
    for name, output in [("SAM", sam), ("CLIP", clip)]:
        absmean = mx.abs(output.astype(mx.float32)).mean().item()
        print(f"{name}: shape={output.shape} absmean={absmean:.5f}")


if __name__ == "__main__":
    main()
