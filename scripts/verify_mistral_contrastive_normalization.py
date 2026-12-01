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

"""Check raw and default embeddings against a running Mistral Multimodal Embed server."""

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

    def embed(**options):
        payload = {"model": args.model, "input": "An astronaut in an orange space suit.", **options}
        request = Request(args.endpoint, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            vector = json.load(response)["data"][0]["embedding"]
        if len(vector) != 1024 or not all(map(math.isfinite, vector)):
            raise ValueError("Expected a finite 1024-dimensional text vector")
        return vector

    raw = embed(embd_normalize=-1)
    raw_norm = math.hypot(*raw)
    if not math.isclose(raw_norm, norm, rel_tol=0.01) or math.dist(raw[:4], prefix) > 0.2:
        raise ValueError(f"Raw projection differs from reference: {raw_norm=}, prefix={raw[:4]}")
    default = embed()
    if math.dist(default, [v / raw_norm for v in raw]) > 1e-5:
        raise ValueError("Default vector differs from the normalized raw projection")
    print(f"{args.variant}: raw norm {raw_norm:.4f}, default norm {math.hypot(*default):.6f}")


if __name__ == "__main__":
    main()
