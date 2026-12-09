# IDOL fixtures

Parity references for `src/vision/dense/idol`, produced by mlx-vlm's IDOL port
(Blaizzy/mlx-vlm#2644, `mlx_vlm/models/idol`).

## `pillow_cases.txt`

Pillow 13.0.0 LANCZOS resizes of small RGBA patterns (premultiplied alpha, an
upscale, a resize to the same size, which Pillow returns as a copy, and a tall
image whose vertical pass runs first) and mlx-vlm's `preprocess_image` at
`image_size` 16 for both crop margins on a 30x20 RGBA ellipse and on a 24x16
translucent rectangle whose resizes keep the size (the short side is already
16, and the synthetic crop is exactly 16 square). One case per line:
`name mode WxH v,v,...`. Regenerate with

```bash
python generate_pillow_cases.py <mlx-vlm checkout> > pillow_cases.txt
```

The patterns are recomputed in the Rust tests, which check them against the
`src_*`, `blob_src` and `edge_src` lines first.

## `reference.safetensors`

Needs only the `speridlabs/idol` checkpoint (revision
`2731c2291fc65a797c5cb627a5e5526fc1490902`). See the docstring of
`generate_reference.py` for the exact contents; `reference.provenance.json`
records the versions used. The random inputs are not stored: the tests
regenerate them from the same seeds with MLX's generator and compare the
recorded leading values first.

```bash
python generate_reference.py --mlx-vlm <checkout> --weights <speridlabs/idol dir>
MLXCEL_TEST_IDOL_DIR=<speridlabs/idol dir> cargo test --profile test-fast \
  vision::dense::idol::real_tests -- --ignored --test-threads=1
```

## Encoder reference (not committed)

BiRefNet, DINOv3-H+ and the FLUX.2-dev VAE need the gated encoder checkpoints,
whose outputs are not redistributed here. Generate the reference locally and
point the ignored encoder test at it:

```bash
python generate_reference.py --mlx-vlm <checkout> --weights <speridlabs/idol dir> \
  --encoders /tmp/idol-encoders.safetensors --image <RGBA object image> \
  --dinov3 <dinov3-vith16plus dir> --flux2-vae <FLUX.2-dev dir>
MLXCEL_TEST_IDOL_DIR=... MLXCEL_TEST_IDOL_ENCODER_REFERENCE=/tmp/idol-encoders.safetensors \
MLXCEL_TEST_IDOL_DINOV3=... MLXCEL_TEST_IDOL_FLUX2_VAE=... cargo test --profile test-fast \
  vision::dense::idol::real_tests::encoders_match_mlx_vlm -- --ignored
```
