Muse Glimmer 1.5 fixture source
===============================

Source: `meta-models/Muse-Glimmer-1.5-30B-INT4`, local checkpoint at `models/muse-glimmer-1.5-30b-int4`.

Revision: `a40eef960bfbb0afd41ced4ba1fc168f46d968bf`.

Files:

- `chat_template.jinja`
  - checkpoint path: `chat_template.jinja`
  - SHA-256: `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`
- `vision_reference.json` (issue #4130)
  - The ExecuTorch reference vision encoder at commit `3c0b0e2a0c` (`examples/models/muse-glimmer/model/vision_tower.py`, `MuseGlimmerVisionEncoder` with `hidden_size = 6656`), run in FP32 on CPU with PyTorch 2.16. Inputs come from `vision/precompute.py` `precompute_vision_inputs` with `pos_emb_ij = True`.
  - Weights are the release's `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (SHA-256 `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827`), loaded under the GGUF names `loaders/checkpoint_loader.py` maps, with the two patch planes concatenated as `[W0, W1]` and the Q4_1 and Q8_0 tensors dequantized by the `gguf` package. Every dequantized tensor equals the safetensors release's value (after undoing the GGUF's interleaved Q/K row order).
  - Images: the integer RGB pattern `r = 255x / (w - 1)`, `g = 255y / (h - 1)`, `b = ((x / 28 + y / 20) % 3) * 90 + (x * y) % 37` at 252x392 and 560x700, normalized as `(v / 255 - 0.5) / 0.5`. Both sizes are multiples of 28, so the processor does not resample them.
  - Stored per image: every output row's dot products with the four projections `((j * (2k + 3) + k) % 11 - 5) / 5`, `k = 0..3`, and the first 256 values of four rows.
