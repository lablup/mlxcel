#!/usr/bin/env python3
# Copyright 2025-2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate pillow_cases.txt: Pillow LANCZOS RGBA resizes and mlx-vlm IDOL
preprocess_image outputs for small synthetic images (Pillow 13.0.0).

    python generate_pillow_cases.py <mlx-vlm checkout> > pillow_cases.txt
"""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from PIL import Image
from mlx_vlm.models.idol.preprocess import preprocess_image

def pattern(w, h, alpha):
    y, x = np.mgrid[0:h, 0:w]
    rgba = np.stack([(x * 37 + y * 11) % 256, (x * 5 + y * 53 + 7) % 256,
                     (x * y * 3 + 101) % 256, alpha(x, y)], -1).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")

def dump(name, im):
    a = np.asarray(im).reshape(-1)
    print(f"{name} {im.mode} {im.size[0]}x{im.size[1]} " + ",".join(map(str, a.tolist())))

soft = lambda x, y: np.clip(255 - (abs(x - 3) + abs(y - 2)) * 60, 0, 255)
opaque = lambda x, y: np.full_like(x, 255)
im = pattern(7, 5, soft)
dump("src_soft", im)
dump("soft_4x3", im.resize((4, 3), Image.LANCZOS))
dump("soft_11x8", im.resize((11, 8), Image.LANCZOS))
# Same size: Pillow returns a copy without the lossy RGBa round trip.
dump("soft_7x5", im.resize((7, 5), Image.LANCZOS))
tall = pattern(4, 12, opaque)
dump("src_tall", tall)
dump("tall_3x5", tall.resize((3, 5), Image.LANCZOS))
# Upstream preprocessing of a small real-alpha image at image_size 16.
blob = lambda x, y: np.where(((x - 14) ** 2) / 64 + ((y - 9) ** 2) / 25 <= 1, 200, 0)
src = pattern(30, 20, blob)
dump("blob_src", src)
dump("blob_synthetic_16", preprocess_image(src, None, image_size=16, crop_margin=1.2))
dump("blob_real_16", preprocess_image(src, None, image_size=16, crop_margin=1.7))
# A translucent rectangle whose short side is already image_size and whose
# synthetic crop is exactly image_size square: both resizes keep the size.
edge = lambda x, y: np.where((x >= 5) & (x <= 20) & (y >= 3) & (y <= 14),
                             np.clip(40 + 9 * x + 5 * y, 0, 254), 0)
src = pattern(24, 16, edge)
dump("edge_src", src)
dump("edge_synthetic_16", preprocess_image(src, None, image_size=16, crop_margin=1.2))
dump("edge_real_16", preprocess_image(src, None, image_size=16, crop_margin=1.7))
