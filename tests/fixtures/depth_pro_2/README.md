# Depth Pro 2 reference fixtures

`reference.safetensors` holds mlx-vlm's float32 outputs for the opt-in parity
tests in `src/vision/dense/depth_pro_2/real_tests.rs`. It adds no input media:
the inputs are crops of the DAVIS `car-turn` frames already committed as
`tests/fixtures/video_depth_anything/davis_40_frames.safetensors`.

| Case | Input | Settings |
| --- | --- | --- |
| `s.image`, `b.image`, `l.image`, `h.image` | frame 0, rows 0-89, columns 0-119 (90x120) | `infer` on the still |
| `s.portrait` | the still transposed (120x90, W < H) | `infer` on the still |
| `s.portrait_tall` | frame 0 of the clip transposed (128x40) | `infer` on the still |
| `s.clip_buffered` | frames 0-5, rows 28-67, all 128 columns (40x128) | `infer_video(window=4, overlap=2)` |
| `s.clip_unbuffered` | the same clip | `infer_video(window=4, mode="unbuffered")` |

Neither side of the still is a multiple of 32, so the model edge-pads both, and
the clip is wide enough (3.2:1) that the focal estimator centre-crops its input
and restores the angles afterwards. The two portrait stills have W < H, so the
focal length comes from the horizontal angle; the tall one (1:3.2) is cropped
vertically, so its vertical angle is the restored one. Each case stores `inverse_depth`,
`focallength_px` and `fov_degrees` (`[horizontal, vertical]` per frame the
estimator saw: the image, or the clip's first window); `s.image` also stores
upstream's metric `depth`. Its inverse depth contains exact zeros, so that case
also pins infinite depth.

## Pinned sources

- `Blaizzy/mlx-vlm` commit `e8035ae3b9740d5e3fc6cb0de4894132d60c8682`
  (`mlx_vlm/models/depth_pro_2`, added in Blaizzy/mlx-vlm#2777 at `22592742`
  and unchanged since), MLX 0.32.5, NumPy 2.5.5, run on the MLX CPU device.
- Checkpoints, with their `model.safetensors` SHA-256 in
  `reference.provenance.json`:

| Directory | Repository | Revision |
| --- | --- | --- |
| `DepthPro2-S` | `nativ-community/DepthPro2-S` | `afe5619f98faa2e3209819b775927fe901bef6a8` |
| `DepthPro2-B` | `nativ-community/DepthPro2-B` | `103a0df6e0372f25bc322893056e195c308b885c` |
| `DepthPro2-L` | `nativ-community/DepthPro2-L` | `3fb644fbedac3d928d55dea37946526f595860fc` |
| `DepthPro2-H` | `nativ-community/DepthPro2-H` | `e38ec16bd7efa6db312fd37e5159952cb5954a98` |
| `DepthPro2-focal` | `apple/DepthPro2-focal` | `622659d44a2002cf9ae4333f2569afa938290d9a` |
| `apple-DepthPro2-S` | `apple/DepthPro2-S` | `903a1c1ade918831d138adcc4aedbcc8f4da0078` |

The last two are used only by the test that loads the PyTorch-layout
checkpoint with the standalone focal estimator; the generator does not read
them. All six are under the Apple Machine Learning Research Model license.

## Running the tests

```sh
export MLXCEL_TEST_DEPTH_PRO_2_ROOT=/path/to/checkpoints   # the six directories above
cargo test --profile test-fast --features cuda --lib depth_pro_2 -- --include-ignored --test-threads=1
```

## Regeneration

```sh
python generate_reference.py --checkpoints /path/to/checkpoints \
  --fixtures .. --output reference.safetensors --device cpu \
  --mlx-vlm-source /path/to/mlx-vlm
```

with `mlx_vlm` importable from that checkout. The script writes
`reference.provenance.json` beside the output.
