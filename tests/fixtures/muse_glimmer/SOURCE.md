Muse Glimmer fixture source
===========================

Source: local verified checkpoint at `models/mlx/muse-glimmer-30b`.

Revision: `97c77dff50b2797bcc558fa2d909761dbc575c59`.

Files:

- `chat_template.jinja`
  - checkpoint path: `chat_template.jinja`
  - SHA-256: `114f55ebdc1804c1af371197b9fdf2d6bb925966c9dfe46b73782a71bc07965e`
- `generation_config.json`
  - checkpoint path: `generation_config.json`
  - SHA-256: `1fa51889b1f8d3659802dedaa27e005b81e5c58483f13ecf13f2d97306bc6e35`

- `video_reference.json` (issue #4323): Glimmer 1.0 video from transformers `fe275240` (torch 2.12.1+cpu, torchvision 0.27.1+cpu) and the checkpoint above.
  - Clips are four frames of the 1.5 fixture's synthetic pattern (`tests/fixtures/muse_glimmer_1_5/SOURCE.md`) with `x` shifted by 0, 7, 14 and 21, so each clip is two pairs.
  - `resized`: `MuseGlimmerVideoProcessor` built from the checkpoint's `video_processor` block, `do_sample_frames=False`, on 640x360 and 1280x720 frames. Both resize to 448x252, grid `[2, 18, 32]`. Stored: three patch rows per pair as 8-bit levels, `round((value * 0.5 + 0.5) * 255)`.
  - `cases`: the 448x252 clip through the vision tower, adapter, projection and `perception_emb_norm` in FP32 on CPU, as one `[2, 18, 32]` grid. Stored per pair: the 144 output rows' four projections (as in the 1.5 fixture) and the first 256 values of three rows.
