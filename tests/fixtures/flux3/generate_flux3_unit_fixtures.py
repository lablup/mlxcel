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
"""Print the upstream values the FLUX.3 unit tests embed.

Runs mlx-vlm's own FLUX.3 code (``mlx_vlm.models.flux3``) on inputs both sides
can build without a checkpoint:

- ``timesteps(16, 6.93)``;
- the first values and the sum of ``normal((1, 16, 128), key(42))`` rounded
  through bf16 (the initial noise of a 64x64 image, seed 42);
- the tiny random transformer (2 early and 2 single blocks, hidden 32) in f32,
  with every weight ``w[i] = ((i * 7919 + k * 104729) % 2001 - 1000) / 1000 *
  0.05`` for the ``k``-th tensor in sorted key order, on three cases: text
  only and text plus one reference on a flow map, and text only without one;
- ``prepare_reference`` sizes, crops and a pixel checksum for synthetic
  references.

Usage (mlx-vlm checkout on PYTHONPATH):

    python tests/fixtures/flux3/generate_flux3_unit_fixtures.py
"""

import json
import math

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from PIL import Image

from mlx_vlm.models.flux2.latent import prepare_grid_ids  # noqa: F401
from mlx_vlm.models.flux2.prompt import prepare_text_ids
from mlx_vlm.models.flux3.config import Flux3Config
from mlx_vlm.models.flux3.pipeline import image_ids, prepare_reference, timesteps
from mlx_vlm.models.flux3.transformer import Flux3Transformer

TINY = dict(
    hidden=32,
    heads=2,
    depth=2,
    depth_single=2,
    mlp_ratio=3.0,
    axes_dim=(4, 4, 4, 4),
    theta=10000,
    in_channels={"image": 8, "image_cond": 8, "text": 12},
    image_rope_scale=0.5,
)


def formula(count, k, scale=0.05):
    i = np.arange(count, dtype=np.int64)
    return (((i * 7919 + k * 104729) % 2001 - 1000) / 1000 * scale).astype(np.float32)


def tiny_model(flow_map):
    model = Flux3Transformer(Flux3Config(**TINY, flow_map=flow_map))
    params = dict(tree_flatten(model.parameters()))
    weights = []
    for k, name in enumerate(sorted(_bfl_name(n) for n in params)):
        shape = params[_module_name(name)].shape
        weights.append(
            (_module_name(name), mx.array(formula(math.prod(shape), k).reshape(shape)))
        )
    model.load_weights(weights, strict=True)
    return model


def _bfl_name(name):
    return name.replace("adaLN_modulation.layers.1.", "adaLN_modulation.1.")


def _module_name(name):
    return name.replace("adaLN_modulation.1.", "adaLN_modulation.layers.1.")


def tokens(shape, k):
    return mx.array(formula(math.prod(shape), k, scale=1.0).reshape(shape))


def tiny_cases():
    out = {}
    text = tokens((1, 5, 12), 1001)
    text_ids = prepare_text_ids(text)
    image = tokens((1, 6, 8), 1002)
    ids_image = image_ids(32, 48)
    cond = tokens((1, 4, 8), 1003)
    ids_cond = image_ids(32, 32, reference=0)
    flow = tiny_model(True)
    base = tiny_model(False)
    out["text_only"] = flow(
        {"image": image, "text": text},
        {"image": ids_image, "text": text_ids},
        0.7,
        target_timestep=0.55,
    )
    out["with_reference"] = flow(
        {"image": image, "image_cond": cond, "text": text},
        {"image": ids_image, "image_cond": ids_cond, "text": text_ids},
        0.7,
        target_timestep=0.55,
    )
    out["base_text_only"] = base(
        {"image": image, "text": text},
        {"image": ids_image, "text": text_ids},
        0.7,
    )
    return {k: np.array(v.astype(mx.float32)).reshape(-1).tolist() for k, v in out.items()}


def references():
    out = []
    for w, h in [(512, 512), (20, 18), (10, 7), (1000, 750), (5000, 100), (3000, 2000)]:
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        rgb = np.stack([(x * 7 + y * 13) % 256, (x * 3 + y * 5) % 256, (x + y) % 256], -1)
        image = Image.fromarray(rgb.astype(np.uint8))
        single, crop = prepare_reference(image)
        multi, _ = prepare_reference(image, multi=True)
        arr = np.asarray(single).astype(np.int64)
        weights = (np.arange(arr.size, dtype=np.int64) % 9973).reshape(arr.shape)
        out.append(
            dict(
                size=(w, h),
                single=single.size,
                crop=crop,
                multi=multi.size,
                checksum=int((arr * weights).sum()) if w * h <= 1024 * 1024 else None,
            )
        )
    return out


def main():
    noise = (
        mx.random.normal((1, 16, 128), key=mx.random.key(42))
        .astype(mx.bfloat16)
        .astype(mx.float32)
    )
    noise = np.array(noise).reshape(-1)
    print(
        json.dumps(
            dict(
                timesteps=timesteps(16, 6.93).tolist(),
                noise_head=noise[:8].tolist(),
                noise_sum=float(noise.astype(np.float64).sum()),
                tiny=tiny_cases(),
                references=references(),
            )
        )
    )


if __name__ == "__main__":
    main()
