# Technical Report: PR #4177 - Muse Glimmer 1.5 vision encoder

**Date**: 2026-12-21
**Status**: Complete (closes #4130, part of epic #4136)
**Languages**: Rust, Python (reference scripts, not committed), Markdown
**Risk Level**: Medium (new load path for the 1.5 tower; the shared image grid rule changes for 1.0 too)

## Executive Summary

`meta-models/Muse-Glimmer-1.5-30B-INT4` now loads as the VLM and takes images on the CLI and server. On two non-square images its projected vision features match the ExecuTorch reference encoder run in FP32 to a relative L2 error of 4.5e-5 and 3.9e-5. The image processor's grid rule now follows the reference for both releases, which changes Glimmer 1.0 image token counts for most image sizes.

## 1. Problem

The 1.5 release refused to load as a VLM (#4129). Its tower differs from 1.0: it samples the learned position table in row-major (`ij`) order, and its attention and MLP linears are post-training quantized (INT4 affine and INT8 symmetric, groups of 32). Loading it with the 1.0 order misplaces the position embeddings of every non-square image with no error.

## 2. Technical Decisions

- **Position order.** `vision_config.use_ij_pos_encoding` selects the `ij` order (`PositionGridOrder`); 1.0 keeps `xy`. The bilinear sampling and zero padding are unchanged.
- **Packed tower.** `loading::muse_glimmer_vision_packed` converts INT4 linears to MLX affine 4-bit (`biases = weight_min`) and INT8 linears to MLX affine 8-bit (codes + 128, `biases = -128 * scale`), with FP32 scales and biases so every weight dequantizes exactly to the release value. It runs before the text conversion. The 1.0 tower still refuses quantized linears.
- **Patch kernel.** The safetensors kernel `[1536, 1176]` equals the mmproj's two planes side by side (checked bitwise), so no change was needed; a still image fills both temporal slots.
- **Grid rule (behavior change for 1.0).** mlxcel rounded the cell grid per side below the 4096-cell cap. HF, mlx-vlm and ExecuTorch instead take the floor/ceil grid closest to the image's aspect ratio, ties broken in CPython set order. mlxcel now does the same for both releases, so a 300x400 image takes 11x15 cells (165 visual tokens) instead of 11x14 (154).
- **Precision.** The tower runs in FP32 as 1.0 does. The reference's own BF16 run differs from its FP32 run by a relative L2 of 0.18 to 0.21, so FP32 is the bound used.
- **Drafters.** Server startup keeps refusing any drafter on 1.5.

## 3. Review Findings

- **Security, MEDIUM-HIGH, fixed.** Tower linear shapes were not checked against the config, so a checkpoint with a wrong q/k/v/proj, fc1 or fc2 shape (or bias length) loaded and then aborted MLX at the first image. Every tower linear is now checked at load, dense and packed alike.
- **Security, MEDIUM, fixed.** The new grid rule's fallback (no candidate fits, only for extreme aspects) did not hold the 4096-cell cap; it now does. The reference has the same uncapped fallback, so this is a deliberate departure.
- **Correctness, MEDIUM, fixed.** The 1.5 drafter refusal had no test; one now covers the 1.0 assistant and the draft knobs on a 1.5 config.
- **Correctness, LOW, fixed.** 1.5 sidecars are accepted only for the six packed tower linears; docs name the parity test by its real path and describe the dequantization precisely.

## 4. Verification (M3 Ultra, Metal)

- Reference: ExecuTorch 3c0b0e2a0c `MuseGlimmerVisionEncoder` with `pos_emb_ij=True`, weights from the release mmproj GGUF (every tensor equal to the safetensors values after undoing the GGUF's interleaved Q/K rows), CPU torch FP32.
- 252x392: relative L2 4.5e-5, worst row cosine 0.99999996. 560x700: 3.9e-5, 0.99999997. With the `xy` order the error is 0.65.
- Ignored test `glimmer_15_parity_tests` on a committed fixture: worst projection error 7.5e-6 (bound 1e-4); the `xy` order gives 4e-2.
- CLI: a 448x210 image of a red square and a blue circle answered "On the left is a red square, and on the right is a blue circle" at 24 tok/s.
- Tests (re-run after merging main): Glimmer selectors (one #4171 memory test is flaky in parallel runs and passes alone), `batched_decode_coverage_tests`, `mlx_test_guard_coverage`, `check_used_by.py`, fmt, clippy `-D warnings`.

## 5. Known Limits

- The mmproj GGUF itself is not a load path; the safetensors release carries the same weights.
- Video input is #4131. CUDA and Linux were not run.
