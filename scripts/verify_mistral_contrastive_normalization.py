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

"""Check image/text usage and raw and default embeddings against a running Mistral Multimodal Embed server."""

import argparse
import json
import math
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint", help="Full /v1/embeddings URL")
    parser.add_argument("model", help="Served model name")
    parser.add_argument("variant", choices=["bf16", "4bit"])
    args = parser.parse_args()
    # First four components and full L2 norm from Neywa-Labs/mlx-vlm c745aa70,
    # get_text_features(normalize=False), nativ-community exports 625384b8/c7cbea8b.
    norm, prefix = {
        "bf16": (228.194, [5.21875, 0.52734, -0.16211, -0.47461]),
        "4bit": (224.112, [4.8125, 1.05469, 0.00100, -0.42578]),
    }[args.variant]

    # An 8x2 16-bit grayscale PNG: [0,1,127,254,255,256,32768,65535]
    # and its reverse. Pillow saturates values above 255 when converting to RGB.
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAgAAAACEAAAAAAQbx5yAAAAHUlEQVR4nAXBAQEA"
        "AAgCIFxeyzOAGKexWu0KdUZ4p54J+V3K6toAAAAASUVORK5CYII="
    )
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}
    caption = {"type": "text", "text": "An astronaut in an orange space suit."}
    # After keep-ratio resize, the 448x112 image has 16x4 merged patches.
    # The caption has ten token IDs including BOS and EOS.
    inputs = [caption, image]
    expected_tokens = 10 + 16 * 4

    def embed(**options):
        payload = {"model": args.model, "input": inputs, **options}
        request = Request(args.endpoint, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
        usage = result["usage"]
        if any(usage[key] != expected_tokens for key in ("prompt_tokens", "total_tokens")):
            raise ValueError(f"Expected {expected_tokens} tokens for the mixed batch: {usage}")
        rows = result["data"]
        if [row["index"] for row in rows] != list(range(len(inputs))):
            raise ValueError("Expected one embedding per input in request order")
        vectors = [row["embedding"] for row in rows]
        if any(len(v) != 1024 or not all(map(math.isfinite, v)) for v in vectors):
            raise ValueError("Expected finite 1024-dimensional embeddings")
        return vectors

    # Image reference: visual_projection(max(contrastive_pre_norm(patches))).
    # Both exports use the same BF16 vision tower.
    references = [(norm, prefix), (27.79763, [-0.33789, -0.40430, 0.26172, -0.05859])]
    raw = embed(embd_normalize=-1)
    default = embed()
    for item, vector, normalized, (norm, prefix) in zip(inputs, raw, default, references):
        kind = item["type"]
        raw_norm = math.hypot(*vector)
        if not math.isclose(raw_norm, norm, rel_tol=0.01) or math.dist(vector[:4], prefix) > 0.2:
            raise ValueError(f"{kind} raw projection differs: {raw_norm=}, prefix={vector[:4]}")
        if math.dist(normalized, [v / raw_norm for v in vector]) > 1e-5:
            raise ValueError(f"{kind} default vector differs from the normalized raw projection")
        print(f"{args.variant} {kind}: raw norm {raw_norm:.4f}, default norm {math.hypot(*normalized):.6f}")
    print(f"{args.variant} mixed batch: {expected_tokens} prompt and total tokens")


if __name__ == "__main__":
    main()
