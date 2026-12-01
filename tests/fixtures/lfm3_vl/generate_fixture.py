# Copyright 2025-2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the LFM3-VL real-checkpoint prompt images.

    python3 tests/fixtures/lfm3_vl/generate_fixture.py

The red-square image is the OCR criterion of issue #3208: the model must read
"CODE 5739". The blue-circle image is the second image of the multi-image
prompt check.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent


def font():
    try:
        return ImageFont.load_default(size=44)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def main() -> None:
    f = font()
    red = Image.new("RGB", (640, 320), "white")
    draw = ImageDraw.Draw(red)
    draw.rectangle([40, 70, 240, 270], fill=(220, 20, 20))
    draw.text((290, 135), "CODE 5739", fill=(0, 0, 0), font=f)
    red.save(HERE / "red_square_code_5739.png")

    blue = Image.new("RGB", (600, 240), "white")
    draw = ImageDraw.Draw(blue)
    draw.ellipse([30, 40, 170, 180], fill=(20, 60, 220))
    draw.text((200, 95), "BLUE 1142", fill=(0, 0, 0), font=f)
    blue.save(HERE / "blue_circle_code_1142.png")


if __name__ == "__main__":
    main()
