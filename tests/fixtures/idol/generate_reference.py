#!/usr/bin/env python3
# Copyright 2025-2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generate the IDOL parity references with mlx-vlm (Blaizzy/mlx-vlm#2644).

``reference.safetensors`` (committed) needs only ``speridlabs/idol``:

* ``sample``: a random condition (``mx.random.seed(1234)``, then
  ``feature1 [1, 4101, 1280]`` and ``feature2 [1, 4101, 128]`` standard
  normals) and the sampler noise (``mx.random.seed(7)``, then ``latent`` and
  ``camera``), integrated for 4 steps with ``rescale_t`` 3.0: with the
  default guidance 3.0, with and without ``batch_cfg``, and unguided. The condition and noise
  are not stored: mlxcel regenerates them from the same seeds with MLX's
  generator, and the test checks the leading values recorded here first.
* ``decode``: the 4-step latent decoded at 32,768 Gaussians after
  ``mx.random.seed(11)``. Every uniform the octree sampler draws (one offset
  per cell and level, then the in-cell jitter) is recorded in draw order, with
  the sampled points and the activated Gaussians. Only the first 4,096
  Gaussians are stored, with the sum of each full attribute. A replay of the
  octree with the same offsets also records, per level, the cells entering it
  (``cells_<depth>``), their point counts and their child counts.
* ``gelu``: ``nn.GELU(approx="tanh")`` on 8,193 f16 values in ``[-8, 8]``,
  once per GPU backend, because its compiled kernel rounds 30 of them
  differently on Metal than on CUDA (issue #3797): ``gelu.y`` from CUDA and
  ``gelu.y_metal`` from Metal. ``--gelu-only`` records the running backend's
  output into an existing reference and keeps every other tensor, so the
  Metal half needs only a Mac with ``mlx``, not the checkpoints. The
  provenance names the backend and MLX version behind each output.

``--encoders`` writes a separate, uncommitted reference that also needs the
gated DINOv3-H+ and FLUX.2-dev VAE checkpoints: the BiRefNet alpha of an RGB
image, the prepared image, DINOv3 ``feature1``, the VAE posterior mean and
log-variance, and ``feature2`` for a recorded posterior noise.

    python generate_reference.py --mlx-vlm <checkout> --weights <speridlabs/idol dir>
    python generate_reference.py --mlx-vlm <checkout> --weights <dir> \\
        --encoders <out.safetensors> --image <RGBA image> \\
        --dinov3 <dinov3 dir> --flux2-vae <FLUX.2-dev dir>
    python generate_reference.py --gelu-only   # on each GPU backend
"""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def git_head(path):
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


# The reference key of each backend's tanh GELU output.
GELU_KEYS = {"cuda": "gelu.y", "metal": "gelu.y_metal"}


def gelu_backend(mx):
    """The GPU backend MLX runs on: one of ``GELU_KEYS``."""
    if mx.metal.is_available():
        return "metal"
    if mx.cuda.is_available():
        return "cuda"
    raise SystemExit("the gelu reference is recorded on a Metal or CUDA GPU")


def gelu_reference(mx, nn, x):
    """``(key, output, provenance)`` of mlx.nn's compiled tanh GELU here."""
    backend = gelu_backend(mx)
    y = nn.GELU(approx="tanh")(x)
    mx.eval(y)
    return GELU_KEYS[backend], y, {"backend": backend, "mlx": mx.__version__}


def gelu_only(args):
    """Record this backend's GELU output into ``args.out``, keeping the rest."""
    import mlx.core as mx
    import mlx.nn as nn

    tensors, metadata = mx.load(str(args.out), return_metadata=True)
    provenance = json.loads(metadata["provenance"])
    key, y, source = gelu_reference(mx, nn, tensors["gelu.x"])
    tensors[key] = y
    provenance.setdefault("gelu", {})[key] = source
    mx.save_safetensors(str(args.out), tensors, metadata={"provenance": json.dumps(provenance)})
    args.out.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance["gelu"]))


def record_uniforms(mx):
    """Wrap ``mx.random.uniform`` so every draw is kept in order."""
    draws, original = [], mx.random.uniform

    def uniform(*args, **kwargs):
        value = original(*args, **kwargs)
        mx.eval(value)
        draws.append(value)
        return value

    mx.random.uniform = uniform
    return draws, lambda: setattr(mx.random, "uniform", original)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlx-vlm", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--weights-revision", default="2731c2291fc65a797c5cb627a5e5526fc1490902"
    )
    parser.add_argument("--out", type=Path, default=HERE / "reference.safetensors")
    parser.add_argument("--encoders", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--dinov3", type=Path)
    parser.add_argument("--flux2-vae", type=Path)
    parser.add_argument("--gelu-only", action="store_true")
    args = parser.parse_args()
    if args.gelu_only:
        return gelu_only(args)
    if args.mlx_vlm is None or args.weights is None:
        parser.error("--mlx-vlm and --weights are required without --gelu-only")
    sys.path.insert(0, str(args.mlx_vlm))

    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx_vlm.models.idol.decoder import OctreeProbabilityFixedlenDecoder, systematic_sample
    from mlx_vlm.models.idol.pipeline import IdolPipeline
    from mlx_vlm.models.idol.sampler import sample_flow

    pipe = IdolPipeline(args.weights, local_files_only=True)
    if args.encoders:
        return encoders(args, mx, np, pipe)

    out = {}
    mx.random.seed(1234)
    cond = {
        "feature1": mx.random.normal((1, 4101, 1280)),
        "feature2": mx.random.normal((1, 4101, 128)),
    }
    mx.random.seed(7)
    noise = {
        "latent": mx.random.normal((1, 8192, 16)),
        "camera": mx.random.normal((1, 1, 5)),
    }
    out["sample.feature1_head"] = cond["feature1"].reshape(-1)[:64]
    out["sample.feature2_head"] = cond["feature2"].reshape(-1)[:64]
    out["sample.noise_latent_head"] = noise["latent"].reshape(-1)[:64]
    out["sample.noise_camera"] = noise["camera"]
    for name, batch_cfg, cfg in (
        ("sample", False, 3.0),
        ("sample_batch_cfg", True, 3.0),
        ("sample_unguided", False, 0.0),
    ):
        result = sample_flow(
            pipe.denoiser, dict(noise), cond, steps=4, cfg_strength=cfg,
            rescale_t=3.0, batch_cfg=batch_cfg,
        )
        out[f"{name}.latent"] = result["latent"]
        out[f"{name}.camera"] = result["camera"]

    latent = out["sample.latent"]
    draws, restore = record_uniforms(mx)
    mx.random.seed(11)
    points = OctreeProbabilityFixedlenDecoder.sample(
        pipe.decoder, latent, 32768 // 32, pipe.config["max_voxel_level"]
    )
    restore()
    features = pipe.decoder_gs(points, latent)
    gaussian = pipe.decoder_gs.to_representation(points, features)[0]
    for i, draw in enumerate(draws):
        out[f"decode.uniform_{i}"] = draw
    out["decode.points"] = points
    # Replay the octree with the recorded offsets and keep, per level, the cells
    # entering it, their point counts and the child counts they split into.
    coords = np.zeros((1, 1, 3), dtype=np.int32)
    counts = np.full((1, 1), 32768 // 32, dtype=np.int32)
    children = np.array(
        [[i, j, k] for k in range(2) for j in range(2) for i in range(2)], dtype=np.int32
    )
    for depth in range(1, pipe.config["max_voxel_level"] + 1):
        centers = (mx.array(coords).astype(mx.float32) + 0.5) / (1 << (depth - 1))
        probs = mx.softmax(pipe.decoder(centers, mx.full((1,), 1 << depth), latent), axis=-1)
        sampled = np.array(systematic_sample(probs, mx.array(counts), draws[depth - 1]))
        out[f"decode.cells_{depth}"] = mx.array(coords)
        out[f"decode.counts_{depth}"] = mx.array(counts)
        out[f"decode.sampled_{depth}"] = mx.array(sampled.astype(np.int32))
        sampled = sampled.reshape(1, -1)
        child = (coords[:, :, None] * 2 + children).reshape(1, -1, 3)
        valid = sampled > 0
        coords, counts = child[valid][None], sampled[valid][None].astype(np.int32)
    replayed = mx.array(np.repeat(coords[0], counts[0], axis=0)[None]).astype(mx.float32)
    replayed = (replayed + draws[-1]) / (1 << pipe.config["max_voxel_level"])
    replay_matches = bool(mx.array_equal(replayed, points).item())

    keep = 4096
    for name in ("xyz", "features_dc", "scaling", "rotation", "opacity"):
        value = getattr(gaussian, name).astype(mx.float32)
        value = value.reshape(value.shape[0], -1)
        out[f"decode.{name}"] = value[:keep]
        out[f"decode.{name}_sum"] = value.astype(mx.float32).sum(axis=0)
    # mlx.nn's compiled tanh GELU on every f16 value in [-8, 8], under this
    # backend's key; the other backend's output carries over from --out.
    x = mx.linspace(-8, 8, 8193).astype(mx.float16)
    out["gelu.x"] = x
    gelu_key, out[gelu_key], gelu_source = gelu_reference(mx, nn, x)
    gelu_sources = {gelu_key: gelu_source}
    if args.out.exists():
        previous, metadata = mx.load(str(args.out), return_metadata=True)
        previous_sources = json.loads(metadata["provenance"]).get("gelu", {})
        for key in set(GELU_KEYS.values()) - {gelu_key}:
            if key in previous and mx.array_equal(previous["gelu.x"], x).item():
                out[key] = previous[key]
                gelu_sources[key] = previous_sources.get(key, {})
    mx.eval(out)
    provenance = {
        "mlx": mx.__version__,
        "mlx_vlm_commit": git_head(args.mlx_vlm),
        "weights": f"speridlabs/idol@{args.weights_revision}",
        "python": platform.python_version(),
        "uniform_draws": len(draws),
        "octree_replay_matches_sample": replay_matches,
        "gelu": gelu_sources,
    }
    mx.save_safetensors(str(args.out), out, metadata={"provenance": json.dumps(provenance)})
    args.out.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


def encoders(args, mx, np, pipe):
    from PIL import Image
    from mlx_vlm.models.idol.birefnet import BiRefNet
    from mlx_vlm.models.idol.conditioning import ImageEncoder
    from mlx_vlm.models.idol.preprocess import preprocess_image

    rgba = Image.open(args.image).convert("RGBA")
    # An RGB photo of the object on white, so background removal has work to do.
    photo = Image.new("RGB", rgba.size, (255, 255, 255))
    photo.paste(rgba, mask=rgba.split()[3])
    photo.save(args.encoders.with_suffix(".png"))
    width, height = photo.size
    scale = 1024 / min(width, height)
    resized = photo.convert("RGBA").resize(
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        Image.LANCZOS,
    )
    import mlx.nn as nn

    # With MLX_ENABLE_TF32=0, MLX 0.32.4's CUDA backend finds no cuDNN plan for
    # some f32 BiRefNet convolutions ("No execution plans support the graph").
    # Evaluate each convolution as it is built and run only those on the CPU.
    plain_conv = nn.Conv2d.__call__

    def conv(self, x):
        y = plain_conv(self, x)
        try:
            mx.eval(y)
        except RuntimeError:
            with mx.stream(mx.cpu):
                y = plain_conv(self, x)
                mx.eval(y)
        return y

    nn.Conv2d.__call__ = conv
    remover = BiRefNet()
    remover.load_weights(list(remover.sanitize(mx.load(str(args.weights / "birefnet.safetensors"))).items()))
    remover.eval()
    removed = remover.remove_background(resized.convert("RGB"))
    prepared = preprocess_image(
        photo.convert("RGBA"), remover, image_size=1024, crop_margin=1.2
    )
    nn.Conv2d.__call__ = plain_conv
    encoder = ImageEncoder(str(args.dinov3), str(args.flux2_vae), local_files_only=True)
    pixels = mx.array(np.asarray(prepared, dtype=np.float32) / 255)[None]
    normalized = (pixels - mx.array((0.485, 0.456, 0.406))) / mx.array((0.229, 0.224, 0.225))
    dtype = encoder.dinov3.embeddings.patch_embeddings.weight.dtype
    tokens = encoder.dinov3(normalized.astype(dtype)).astype(mx.float32)
    feature1 = mx.fast.layer_norm(tokens, None, None, eps=1e-5)
    vae_input = pixels.astype(mx.bfloat16) * 2 - 1
    mean, logvar = encoder.flux2_vae.moments(vae_input)
    mx.random.seed(5)
    noise = mx.random.normal(mean.shape, dtype=mean.dtype)
    feature2 = encoder.flux2_vae(vae_input, noise=noise)
    out = {
        "resized_rgb": mx.array(np.asarray(resized.convert("RGB"))),
        "alpha": mx.array(np.asarray(removed.getchannel(3))),
        "prepared": mx.array(np.asarray(prepared)),
        "feature1": feature1,
        "vae_mean": mean.astype(mx.float32),
        "vae_logvar": logvar.astype(mx.float32),
        "vae_noise": noise.astype(mx.float32),
        "feature2": feature2,
    }
    mx.save_safetensors(str(args.encoders), out)
    print("wrote", args.encoders)


if __name__ == "__main__":
    main()
