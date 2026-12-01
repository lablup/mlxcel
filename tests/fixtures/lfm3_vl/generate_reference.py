# Copyright 2025-2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the LFM3-VL mlx-vlm parity references.

    python generate_reference.py FLOAT_MODEL INT8_MODEL OUT

Writes ``reference.safetensors`` (float32 tower output, projector output and
last-position logits for one image prompt and one 8-frame video prompt) and
``prompts.json`` (rendered prompts, expanded token ids, grids and the 8-bit
greedy traces) into OUT. Copy both next to this script to update the fixtures.

Pinned inputs:

- Blaizzy/mlx-vlm e8035ae3b9740d5e3fc6cb0de4894132d60c8682
- LiquidAI/LFM3-VL-2B 23387beda43c60310348e83e25f78f33c3140d3a (FLOAT_MODEL)
- LiquidAI/LFM3-VL-2B-MLX-8bit 6990b981e8235d1a41a3aa3c50b3402631659abb (INT8_MODEL)
- ``code.png`` next to this script, drawn by ``generate_fixture.py``

Pass local snapshots of the two checkpoint revisions. The script prints the
MLX device it ran on. The mlxcel tests that read the references are
``loading::vlm::lfm3_vl::tests::real_f32_image_and_video`` and
``real_eight_bit_greedy`` (both ``#[ignore]``, run with ``-- --ignored``).
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm.models.lfm3_vl.processing_lfm3_vl import Lfm3VlProcessor
from mlx_vlm.utils import load_model
from PIL import Image


def main(float_dir, quant_dir, out):
    print("mlx reference device:", mx.default_device(), flush=True)
    mx.set_cache_limit(1024**3)
    mx.set_memory_limit(36 * 1024**3)
    processor = Lfm3VlProcessor.from_pretrained(float_dir)
    with Image.open(Path(__file__).with_name("code.png")) as source:
        image = source.convert("RGB")
    out.mkdir(parents=True, exist_ok=True)
    # Every time group has different spatial and channel data. Use an aligned
    # grid so parity measures the encoder, not a particular resize library.
    y, x = np.indices((64, 96))
    frames = [Image.fromarray(np.stack([(x * 2 + 13*i) % 256, (y * 3 + i) % 256,
                                        (x + y + i * 17) % 256], axis=-1).astype("uint8"))
              for i in range(8)]
    model = load_model(float_dir, lazy=True)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    values, records = {}, {}
    for kind, prompt, media in [
        ("image", "What code is written next to the red square?", {"images": [image]}),
        ("video", "Describe this video.", {"videos": [frames], "fps": 2.0}),
    ]:
        chat = [{"role":"user","content":[{"type":kind},{"type":"text","text":prompt}]}]
        rendered = processor.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        data = processor(text=rendered, **media)
        ids = data["input_ids"]
        pixels = data["pixel_values" if kind == "image" else "pixel_values_videos"]
        grid = data["image_grid_thw" if kind == "image" else "video_grid_thw"]
        tower = model.vision_tower(pixels, grid)
        projected = model.multi_modal_projector(tower)
        embeds = model._merge(model.language_model.model.embed_tokens(ids), ids, projected,
                              getattr(model.config, kind + "_token_id"))
        logits = model.language_model(ids, inputs_embeds=embeds).logits[0, -1]
        mx.eval(tower, projected, logits)
        for name, array in [("tower", tower), ("projector", projected), ("logits", logits)]:
            values[kind + "." + name] = array.astype(mx.float32)
        records[kind] = {"prompt":prompt, "rendered":rendered,
                         "grid":np.asarray(grid).tolist(), "ids":np.asarray(ids)[0].tolist()}
        print(kind, pixels.shape, grid, flush=True)
    mx.save_safetensors(str(out / "reference.safetensors"), values)
    del model, values, tower, projected, embeds, logits
    mx.clear_cache()
    model = load_model(quant_dir, lazy=True)
    # Keep both the checkpoint's thinking mode and the direct-answer interface
    # from the LFM3-VL release (mlx-vlm 38fe39a3, --enable-thinking was opt-in).
    # Compare real generation: the reasoning prompt uses the full 32-token
    # budget; the direct answer reaches EOS earlier. Include EOS in the oracle.
    from mlx_vlm.prompt_utils import apply_chat_template
    direct = apply_chat_template(processor, model.config, records["image"]["prompt"],
                                 num_images=1, enable_thinking=False)
    records["image"]["direct"] = {"rendered": direct}
    for record in [records["image"], records["image"]["direct"]]:
        data = processor(text=record["rendered"], images=[image])
        ids = data["input_ids"]
        record["ids"] = np.asarray(ids)[0].tolist()
        cache = model.make_cache()
        embeds = model.get_input_embeddings(ids, pixel_values=data["pixel_values"],
                                            image_grid_thw=data["image_grid_thw"]).inputs_embeds
        greedy = []
        for i in range(32):
            row = model.language_model(ids, inputs_embeds=embeds if i == 0 else None,
                                       cache=cache).logits[0, -1]
            token = int(mx.argmax(row).item())
            greedy.append(token)
            if token == processor.tokenizer.eos_token_id:
                break
            ids = mx.array([[token]])
        record["greedy"] = greedy
        print(processor.tokenizer.decode(greedy), flush=True)
    (out / "prompts.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
