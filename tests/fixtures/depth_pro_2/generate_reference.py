#!/usr/bin/env python3
# Copyright 2025-2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generate the Depth Pro 2 parity references with mlx-vlm.

The inputs are crops of the DAVIS frames in
``tests/fixtures/video_depth_anything/davis_40_frames.safetensors``:

* ``image``: frame 0, rows 0-89 and columns 0-119 (90x120, a multiple of 32
  on neither side, so the model edge-pads both).
* ``clip``: frames 0-5, rows 28-67 and all 128 columns (40x128, wide enough
  that the focal estimator centre-crops its input).
* ``portrait``: ``image`` transposed (120x90, W < H), so the focal length is
  taken from the horizontal angle.
* ``portrait_tall``: the clip's first frame transposed (128x40, tall enough
  that the estimator crops vertically and restores the vertical angle).

Every case records the focal-normalized inverse depth, the focal length in
pixels and the field-of-view angles the estimator produced. Only ``s.image``
also stores upstream's metric depth, which pins the depth formula; the other
cases' depth follows from their inverse depth and focal length.
"""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors.numpy import load_file, save_file

PRESETS = {"s": "DepthPro2-S", "b": "DepthPro2-B", "l": "DepthPro2-L", "h": "DepthPro2-H"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_predictor(path):
    from mlx_vlm.models.depth_pro_2 import Model, ModelConfig
    from mlx_vlm.models.depth_pro_2.generate import DepthPro2Predictor

    config = ModelConfig.from_dict(json.loads((path / "config.json").read_text()))
    model = Model(config)
    weights = mx.load(str(path / "model.safetensors"))
    model.load_weights(list(model.sanitize(weights).items()))
    model.eval()
    return DepthPro2Predictor(model)


def as_numpy(value):
    return np.asarray(value.astype(mx.float32) if isinstance(value, mx.array) else value, dtype=np.float32)


def focal_angles(predictor, frames):
    pixels = predictor.processor(np.stack(frames))["pixel_values"]
    return as_numpy(predictor.focal_model(pixels))


def image_case(predictor, image):
    result = predictor.infer(image)
    return {
        "inverse_depth": as_numpy(result["inverse_depth"]),
        "depth": as_numpy(result["depth"]),
        "focallength_px": as_numpy(result["focallength_px"]).reshape(1),
        "fov_degrees": focal_angles(predictor, [image]),
    }


def clip_case(predictor, frames, **options):
    results = list(predictor.infer_video(list(frames), **options))
    assert len(results) == len(frames)
    focal = {float(as_numpy(result["focallength_px"])) for result in results}
    assert len(focal) == 1, focal
    window = options.get("window", 16)
    return {
        "inverse_depth": np.stack([as_numpy(result["inverse_depth"]) for result in results]),
        "depth": np.stack([as_numpy(result["depth"]) for result in results]),
        "focallength_px": np.array([focal.pop()], dtype=np.float32),
        "fov_degrees": focal_angles(predictor, list(frames[:window])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path, help="tests/fixtures")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--mlx-vlm-source", type=Path, help="checkout to record the commit of")
    args = parser.parse_args()
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)

    frames = load_file(str(args.fixtures / "video_depth_anything/davis_40_frames.safetensors"))
    frames = frames["frames_nhwc_u8"]
    image = np.ascontiguousarray(frames[0, 0:90, 0:120])
    clip = np.ascontiguousarray(frames[0:6, 28:68, :])
    portraits = {
        "portrait": np.ascontiguousarray(image.transpose(1, 0, 2)),
        "portrait_tall": np.ascontiguousarray(clip[0].transpose(1, 0, 2)),
    }

    tensors = {}
    checkpoints = {}
    for key, name in PRESETS.items():
        path = args.checkpoints / name
        predictor = load_predictor(path)
        for field, value in image_case(predictor, image).items():
            tensors[f"{key}.image.{field}"] = value
        if key != "s":
            del tensors[f"{key}.image.depth"]
        if key == "s":
            for case, still in portraits.items():
                for field, value in image_case(predictor, still).items():
                    if field != "depth":
                        tensors[f"s.{case}.{field}"] = value
            buffered = clip_case(predictor, clip, window=4, overlap=2)
            unbuffered = clip_case(predictor, clip, window=4, mode="unbuffered")
            for field, value in buffered.items():
                if field != "depth":
                    tensors[f"s.clip_buffered.{field}"] = value
            for field, value in unbuffered.items():
                if field != "depth":
                    tensors[f"s.clip_unbuffered.{field}"] = value
        checkpoints[name] = {
            "revision": (path / "REVISION").read_text().split()[-1] if (path / "REVISION").exists() else None,
            "model.safetensors": sha256(path / "model.safetensors"),
            "config.json": sha256(path / "config.json"),
        }
        del predictor
        mx.clear_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({key: np.ascontiguousarray(value) for key, value in sorted(tensors.items())}, str(args.output))
    commit = None
    if args.mlx_vlm_source:
        commit = subprocess.run(
            ["git", "-C", str(args.mlx_vlm_source), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    import mlx_vlm

    provenance = {
        "mlx_vlm_commit": commit,
        "mlx_vlm_version": getattr(mlx_vlm, "__version__", None),
        "mlx_version": mx.__version__,
        "numpy_version": np.__version__,
        "device": args.device,
        "python": platform.python_version(),
        "inputs": {
            "frames": "tests/fixtures/video_depth_anything/davis_40_frames.safetensors",
            "frames_sha256": sha256(args.fixtures / "video_depth_anything/davis_40_frames.safetensors"),
            "image": "frame 0, rows 0:90, columns 0:120",
            "clip": "frames 0:6, rows 28:68, columns 0:128",
            "portrait": "image transposed to 120x90 (W < H)",
            "portrait_tall": "clip frame 0 transposed to 128x40",
            "clip_buffered": {"window": 4, "overlap": 2, "mode": "buffered"},
            "clip_unbuffered": {"window": 4, "mode": "unbuffered"},
        },
        "checkpoints": checkpoints,
        "output_sha256": sha256(args.output),
        "tensors": {key: list(value.shape) for key, value in sorted(tensors.items())},
    }
    args.output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({key: value for key, value in provenance.items() if key != "tensors"}, indent=2))


if __name__ == "__main__":
    main()
