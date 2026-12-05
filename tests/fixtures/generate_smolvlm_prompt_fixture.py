#!/usr/bin/env python3
"""Generate tests/fixtures/smolvlm_prompt/hf_processor_ids.json (issue #3800).

The reference is transformers' ``AutoProcessor`` (``Idefics3Processor``) for
HuggingFaceTB/SmolVLM-256M-Instruct. For each case it records the rendered
chat template, the per-image tile grid the image processor chose, and the
processor's ``input_ids`` (run-length encoded as ``[id, count]`` pairs so the
64-token ``<image>`` runs stay readable). ``tests/smolvlm_parity.rs`` expands
the same rendered text with mlxcel's prompt builder and the checkpoint's own
tokenizer and compares the ids.

Token ids depend only on the tile grid, not on pixel values, so the images are
solid-colour canvases of the recorded sizes.

Usage (no torch needed):

    python3 -I tests/fixtures/generate_smolvlm_prompt_fixture.py \\
        <SmolVLM-256M-Instruct dir> tests/fixtures/smolvlm_prompt/hf_processor_ids.json

Recorded with transformers 5.26.0 and tokenizers 0.23.3 from
HuggingFaceTB/SmolVLM-256M-Instruct revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3.
"""

import json
import pathlib
import re
import sys

import tokenizers
import transformers
from PIL import Image
from transformers import AutoProcessor

# (name, do_image_splitting, user content). Image entries are (width, height).
CASES = [
    ("split_640x480", True, [(640, 480), "Describe this image in detail."]),
    ("unsplit_640x480", False, [(640, 480), "Describe this image in detail."]),
    ("split_wide_1000x200", True, [(1000, 200), "What is written here?"]),
    ("split_tall_200x1000", True, [(200, 1000), "What is written here?"]),
    (
        "split_two_images",
        True,
        [(640, 480), "Compare this", (480, 640), "with this one."],
    ),
]


def run_length(ids):
    runs = []
    for token in ids:
        if runs and runs[-1][0] == token:
            runs[-1][1] += 1
        else:
            runs.append([token, 1])
    return runs


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <model-dir> <output.json>")
    model_dir, output = sys.argv[1], pathlib.Path(sys.argv[2])
    processor = AutoProcessor.from_pretrained(model_dir)

    cases = []
    for name, split, content in CASES:
        sizes = [item for item in content if isinstance(item, tuple)]
        images = [Image.new("RGB", size, (120, 40, 200)) for size in sizes]
        message = [
            {"type": "image"} if isinstance(item, tuple) else {"type": "text", "text": item}
            for item in content
        ]
        text = processor.apply_chat_template(
            [{"role": "user", "content": message}], add_generation_prompt=True
        )
        grids = processor.image_processor(
            [images], do_image_splitting=split, return_row_col_info=True
        )
        ids = processor(text=text, images=[images], do_image_splitting=split)["input_ids"][0]
        ids = [int(token) for token in ids]
        cases.append(
            {
                "name": name,
                "do_image_splitting": split,
                "images": [list(size) for size in sizes],
                "rows": [int(r) for r in grids["rows"][0]],
                "cols": [int(c) for c in grids["cols"][0]],
                "text": text,
                "num_ids": len(ids),
                "input_ids_rle": run_length(ids),
            }
        )

    fixture = {
        "source": "transformers AutoProcessor (Idefics3Processor), HuggingFaceTB/SmolVLM-256M-Instruct",
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "cases": cases,
    }
    text = json.dumps(fixture, indent=1, ensure_ascii=False)
    # One `[id, count]` run per line.
    text = re.sub(r"\[\s+(\d+),\s+(\d+)\s+\]", r"[\1, \2]", text)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n")


if __name__ == "__main__":
    main()
