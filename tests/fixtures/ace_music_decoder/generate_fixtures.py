#!/usr/bin/env python3
"""Regenerate the ACE-Music audio decoder fixtures from the upstream classes.

    MLX_CONV_WINOGRAD=0 python tests/fixtures/ace_music_decoder/generate_fixtures.py \
        <ACE-Music-V1-Flash clone>

Needs mlx and numpy. The clone is
https://github.com/ACE-Music/ACE-Music-V1-Flash at commit
d51f48d9be1702b4ce6c01e91276eb4918281b09.

Writes, next to this script:

- ``config.json`` and ``weights.safetensors``: a decoder directory with the
  released network layout but ``width`` 1 and 4 latent channels, seeded random
  weights stored in FP16 (so FP16 and FP32 runs read the same values), and
  chunks of 3 frames that overlap by 2;
- ``expected.safetensors``: FP32 upstream outputs.

Inputs are not stored. ``pattern`` below and in ``decoder_tests.rs`` compute
the same f32 values.
"""

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, sys.argv[1])

import mlx.core as mx  # noqa: E402
from acemusic.backend.mlx.audio_decoder import STRIDES, AceMusicFlashAudioDecoder  # noqa: E402
from acemusic.backend.mlx.istft import FFT_SIZE, overlap_add  # noqa: E402

WIDTH, LATENT, FRAMES = 1, 4, 4
CONFIG = {
    "width": WIDTH,
    "latent_channels": LATENT,
    "fft_size": 4096,
    "hop_size": 480,
    "samples_per_latent": 1920,
    "chunk_frames": 3,
    "chunk_overlap": 2,
}
CHANNELS = (8, 4, 4, 4, 2, 2, 1)


def pattern(*shape):
    index = np.arange(np.prod(shape), dtype=np.int64)
    values = (index * 7919 % 4001).astype(np.float32) / np.float32(2000) - np.float32(1)
    return mx.array(values.reshape(shape))


def random_weights():
    rng = np.random.default_rng(3941)
    weights = {}

    def add(name, shape, fan_in):
        weights[f"{name}.weight"] = rng.standard_normal(shape) / np.sqrt(fan_in)
        weights[f"{name}.bias"] = rng.standard_normal(shape[0]) * 0.05

    def snake(name, size):
        weights[f"{name}.alpha"] = rng.uniform(0.5, 2.0, size)
        weights[f"{name}.inverse_beta"] = rng.uniform(0.1, 0.6, size)

    hidden = 64 * WIDTH
    snake("bottleneck_block.act", LATENT)
    add("bottleneck_block.conv1", (hidden, LATENT), LATENT)
    snake("bottleneck_block.act2", hidden)
    add("bottleneck_block.conv2", (hidden, hidden), hidden)
    add("bottleneck_block.shortcut", (hidden, LATENT), LATENT)

    def block(name, stride, bins, inputs, outputs):
        kernel = [3 if s == 1 else 2 * s for s in stride]
        snake(f"{name}.act", bins)
        add(f"{name}.conv1", (outputs, 3, 3, inputs), 9 * inputs)
        taps = kernel[0] * kernel[1] / (stride[0] * stride[1])
        add(f"{name}.transposed_conv", (outputs, *kernel, outputs), taps * outputs)
        add(f"{name}.projection", (outputs, inputs), inputs)

    block("pre_split_block", (1, 1), 8, 8 * WIDTH, 16 * WIDTH)
    bins, inputs = 8, 8 * WIDTH
    for index, (stride, channels) in enumerate(zip(STRIDES, CHANNELS)):
        block(f"decoder_stream.{index}", stride, bins, inputs, channels * WIDTH)
        bins, inputs = bins * stride[1], channels * WIDTH
    add("output_conv", (2, 7, 7, inputs), 49 * inputs)
    return {name: mx.array(value.astype(np.float16)) for name, value in weights.items()}


def bottleneck(decoder, x):
    name = "bottleneck_block"
    y = decoder._linear(decoder._snake(x, f"{name}.act"), f"{name}.conv1")
    y = decoder._linear(decoder._snake(y, f"{name}.act2"), f"{name}.conv2")
    return y + decoder._linear(x, f"{name}.shortcut")


def main():
    (HERE / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
    mx.save_safetensors(str(HERE / "weights.safetensors"), random_weights())
    decoder = AceMusicFlashAudioDecoder(HERE, dtype=mx.float32)

    expected = {"bottleneck": bottleneck(decoder, pattern(1, 3, LATENT))[0]}
    for name, stride, shape in (
        ("pre_split_block", (1, 1), (1, 3, 8, 8)),
        ("decoder_stream.0", (2, 2), (2, 2, 8, 8)),
        ("decoder_stream.2", (1, 2), (2, 2, 32, 4)),
        ("decoder_stream.4", (1, 4), (2, 2, 128, 4)),
    ):
        expected[name] = decoder._block(pattern(*shape), name, stride, staged=True)
    expected["output_conv"] = (
        mx.conv2d(pattern(2, 3, 9, 1), decoder.weights["output_conv.weight"], padding=3)
        + decoder.weights["output_conv.bias"]
    )
    # One latent frame: 4 spectrum frames, with the zero Nyquist bin appended.
    parts = pattern(1, 4, FFT_SIZE // 2, 2)
    bins = mx.pad(parts[..., 0] + 1j * parts[..., 1], [(0, 0), (0, 0), (0, 1)])
    expected["istft"] = overlap_add(mx.fft.irfft(bins, n=FFT_SIZE), 1920)
    # Two overlapping chunks, interleaved stereo.
    expected["pcm"] = decoder.decode(pattern(FRAMES, LATENT))
    mx.save_safetensors(str(HERE / "expected.safetensors"), expected)
    for name, value in expected.items():
        print(name, value.shape, f"rms {float(mx.sqrt(mx.mean(value**2))):.4f}")


if __name__ == "__main__":
    main()
