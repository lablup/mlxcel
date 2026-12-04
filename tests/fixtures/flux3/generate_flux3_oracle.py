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
"""Write the upstream oracle the ignored FLUX.3 parity tests read.

Runs mlx-vlm's ``Flux3Image`` (``upsample_prompt=False``) on a local package
and writes, into ``OUT``:

- ``tokens.json``: token ids and masks of the test prompts;
- ``teapot_features.safetensors`` / ``edit_features.safetensors``: upstream's
  text features (bf16 bits as uint16) and text ids;
- ``noise_512_seed42.safetensors``: the initial noise of a 512x512 image;
- ``step0.safetensors``: the first step's velocity on that noise and the
  teapot features, with ``t`` and the target time;
- ``teapot_512.png``: the 16-step 512x512 Klein image, seed 42;
- ``edit_512.png`` and ``edit_reference_tokens.safetensors``: the edit of
  that image ("Make the teapot cobalt blue", seed 42) and its encoded
  reference;
- ``base_512.png`` when ``--base`` names a base package.

Usage:

    python generate_flux3_oracle.py MODEL_DIR OUT [--base BASE_DIR]
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from mlx_vlm.models.flux3.pipeline import Flux3Image, image_ids, timesteps

TEAPOT = "A studio photograph of a red ceramic teapot"
EDIT = "Make the teapot cobalt blue"


def bf16_bits(a):
    return np.array(a.astype(mx.bfloat16).view(mx.uint16))


def save(path, **arrays):
    mx.save_safetensors(str(path), {k: mx.array(v) for k, v in arrays.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--base")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pipe = Flux3Image(args.model, upsample_prompt=False)
    tokens = {}
    for name, prompt in (("teapot", TEAPOT), ("edit", EDIT), ("empty", "")):
        ids, mask = pipe.tokenizer.tokenize(prompt)
        tokens[name] = {
            "input_ids": np.array(ids)[0].tolist(),
            "attention_mask": np.array(mask)[0].tolist(),
        }
    (out / "tokens.json").write_text(json.dumps(tokens))

    for name, prompt in (("teapot", TEAPOT), ("edit", EDIT)):
        embeds, ids = pipe._encode_prompt(prompt)
        save(
            out / f"{name}_features.safetensors",
            embeds_bf16_bits=bf16_bits(embeds),
            text_ids=np.array(ids).astype(np.int32),
        )

    noise = (
        mx.random.normal((1, 32 * 32, 128), key=mx.random.key(42))
        .astype(mx.bfloat16)
        .astype(mx.float32)
    )
    save(out / "noise_512_seed42.safetensors", noise=np.array(noise))

    from mlx_vlm.models.flux3.weights import load_transformer, load_vae

    pipe.transformer = load_transformer(pipe.model_path, pipe.config)
    pipe.vae = load_vae(pipe.model_path)
    embeds, text_ids = pipe._encode_prompt(TEAPOT)
    schedule = timesteps(16, pipe.config.alpha).tolist()
    velocity = pipe.transformer(
        {"image": noise, "text": embeds},
        {"image": image_ids(512, 512), "text": text_ids},
        schedule[0],
        target_timestep=schedule[1],
    )
    save(
        out / "step0.safetensors",
        velocity=np.array(velocity.astype(mx.float32)),
        t=np.array([schedule[0], schedule[1]], dtype=np.float32),
    )

    teapot = pipe.generate(TEAPOT, seed=42, width=512, height=512)
    teapot.save(out / "teapot_512.png")

    with Image.open(out / "teapot_512.png") as reference:
        pixels = mx.array(np.asarray(reference.convert("RGB")).astype(np.float32) / 127.5 - 1)
    save(
        out / "edit_reference_tokens.safetensors",
        tokens=np.array(pipe.vae.encode(pixels[None]).astype(mx.float32)),
    )
    edited = pipe.edit(EDIT, [str(out / "teapot_512.png")], seed=42)
    edited.save(out / "edit_512.png")

    if args.base:
        pipe = None
        mx.clear_cache()
        base = Flux3Image(args.base, upsample_prompt=False)
        image = base.generate(TEAPOT, seed=42, width=512, height=512)
        image.save(out / "base_512.png")


if __name__ == "__main__":
    main()
