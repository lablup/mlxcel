# Technical Report: PR #4179 - Muse Glimmer 1.5 video input

**Date**: 2026-12-21
**Status**: Complete (closes #4131, part of epic #4136)
**Languages**: Rust, Python (reference scripts, not committed), Markdown
**Risk Level**: Medium (new untrusted-media path; Glimmer 1.0 keeps refusing video)

## Executive Summary

Muse Glimmer 1.5 takes video on the CLI and the server, mixed with images and text, with the ExecuTorch reference's sampling, timestamp text, prompt layout and budgets. One synthetic frame pair matches the reference encoder to a projection error of 1.9e-6, and a CLI run on a clip of a red square moving right described the motion as left to right. Glimmer 1.0 declares no video processor and still refuses video on both fronts.

## 1. Problem

mlxcel refused `--video` and `video_url` for Glimmer by name. The 1.5 release ships a video processor (2 fps, up to 600 frames, compression 4), and the reference serves video mixed with images in one prompt.

## 2. Technical Decisions

- **Capability per checkpoint.** 1.0 and 1.5 share `MuseGlimmerVLM`, so `model_has_native_video` adds a path check: a checkpoint is video-capable when its `processor_config.json` declares the 1.5 video processor. Server media detection and both CLI decisions read it.
- **Sampling and labels.** `max(2, floor(min(600, n, 2d) / 2) * 2)` samples at `k * (n - 1) / (samples - 1)`, paired in order, labelled `Time: {t:.1}s` with `t` the first index times `d / n` (the reference's `sample_pairs`). `d` is `n / fps` from the probe.
- **Encoding.** All pairs of a clip share one grid of 56-pixel cells under 256 cells. A pair fills the patch kernel's two temporal slots, and the tower output is averaged per 2x2 block before the image path's 2x2 shuffle, so each cell becomes one token. This equals the reference's `pixel_perm` plan.
- **Prompt.** Each `<|video|>` marker becomes `<|vid_start|>`, then per pair a frame separator (all but the first), the label tokens and the video slots, then `<|vid_end|>`. Image and video features scatter in prompt order through one union mask.
- **Budgets.** 8 images and 8 videos, 20 MiB of encoded media, 16 Mi decoded still-image pixels (1.5 image-only prompts too), 96 Mi pixels including every resized sampled frame, 18,000 source frames per clip. The 96 Mi figure is the reference code's `kMaxMuseGlimmerVideoPixels`; its README says 16 Mi.
- **Prefix cache.** Video requests never reuse the prompt-prefix cache in mlxcel, so the reference's frame-hashing prefix identity has nothing to match.
- **Multi-image.** Two images in one tower call match the reference image by image, which is the qualification the old refusal waited for.

## 3. Review Findings

- **Security, HIGH, fixed.** Each clip got its own decode budget, so eight clips could hold about 32 GiB of frames; one request budget now covers every clip.
- **Security, MEDIUM, fixed.** Clips decoded at full resolution; ffmpeg now downscales above twice the largest pair frame, with a geometry check that keeps the clip's grid. Pixel values of sources above about 1.6 Mpx can differ slightly from the reference's direct Lanczos resize.
- **Security, MEDIUM, fixed.** Frames were cloned into pairs and pair graphs stayed lazy until the prompt forward; frames now move into pairs and each pair is evaluated at once.
- **Correctness, MEDIUM, fixed.** Still-image limits applied only with video and counted resized pixels; they now count decoded pixels, as the reference does, and apply to 1.5 image-only prompts.
- **Correctness, LOW, fixed.** One shared capability helper, clearer errors, a warning for ignored fps and frame-count options, and a test of which feature rows land in which slots.
- **Left.** The pixel budget is checked after decode rather than before (decode itself is bounded by the request budget). The parity test drives the tower, pooling and fusion directly rather than through the VLM object, which needs the 30B text model.

## 4. Verification (M3 Ultra, Metal)

- Reference: ExecuTorch 3c0b0e2a0c encoder with `enable_video`, mmproj weights, FP32. One 448x336 pair: worst projection error 1.9e-6, sampled-row cosine 1.0. Two images batched: 7.5e-6 and 5.6e-6, the same as alone.
- Sampling, labels and grids unit-tested against the reference formulas in Python (30 frames over 3 s gives indices 0, 5, 11, 17, 23, 29 and labels 0.0, 1.1, 2.3 s; 16:9 gives 1176x672).
- CLI, 4 s 15 fps clip of a red square moving right (8 samples, 4 pairs): the answer tracked the square moving from left to right, at 22.7 tok/s; a 1080p clip of a blue square (downscaled while decoding) answered "The blue object moves to the right."
- Tests (re-run after merging main, which brought #4175 and #4180): Glimmer selectors, the ffmpeg decode-budget tests,, `server::startup`, detection, CLI video tests, `batched_decode_coverage_tests`, `mlx_test_guard_coverage`, `check_used_by.py`, `make verify-env-var-docs`, fmt, clippy `-D warnings`.

## 5. Known Limits

- A per-video `fps` and `--video-num-frames` / `--video-min-frames` are ignored with a warning: the sampler is the reference's fixed rule.
- Timestamps use `n / fps`, so they are approximate for variable-frame-rate clips, as in the reference.
- CUDA and Linux were not run.
