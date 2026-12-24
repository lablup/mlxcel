# Technical Report: PR #3651 - LLaVA-OneVision image and video support

**Date**: 2026-12-02
**Status**: Completed
**Languages**: Rust
**Risk Level**: Low
**Issue**: #2395

## Summary

The CLI and server recognize Hugging Face checkpoints with model type `llava_onevision`. Their shared loader joins a SigLIP tower and a two-layer GELU projector to a Qwen2 decoder. The checkpoint supplies a learned newline vector that marks spatial rows and clip boundaries.

## Problem

The existing LLaVA loader could construct the component models, but OneVision requires a specific mapping between visual features and language tokens. Large images can exceed the checkpoint's AnyRes feature budget. A video uses a pooled feature grid for each frame. Miscounting either stream shifts the text positions or causes the scatter into the prompt to fail.

## Implementation

- Normalize original Hugging Face and nested Transformers weight names. Honor the decoder's embedding-sharing setting, apply SigLIP's default tanh GELU when omitted, and use exact GELU in the projector.
- Assemble AnyRes tiles into a feature grid, remove symmetric padding, and apply the checkpoint's downsampling rule. Use the same spatial dimensions for prompt expansion and packing. Append a newline per spatial row and prepend the base tile.
- Pool each video frame's 27×27 grid to 14×14 and append one newline to each clip. Expand and validate each media type's placeholders separately so multiple images and clips can be interleaved in one prompt.

## Reference measurement

With the real 0.5B OV checkpoint, mlx-vlm 0.8.1 processed a 1536×1152 image as 13 tiles and produced 7,309 image rows. Its teacher-forced trace covered 32 positions, nine with a top-two logit gap of at least 2. Disabling only feature downsampling produced 9,558 rows and failed the placeholder count check. Disabling both packing and prompt downsampling changed the prompt length from 7,321 to 9,570 tokens.

## Runtime verification

The ROCm CLI and HTTP server both described a single image, identified the two different subjects in a pair of images (including the sign reading “The Golden Crust Bakery”), and described a sampled three-frame video. The Rust and mlx-vlm runs produced identical expanded prompt IDs and agreed on all 32 teacher-forced top tokens, including nine decided positions. The focused suite passed all 31 tests, including a separate run of the opt-in LLaVA 1.5 7B checkpoint test. The real-checkpoint run used the 0.5B OV model.

On a 2304×2304 image containing seven rows of five-digit groups in 13 px DejaVu Sans Mono, the processor selected 37 tiles. With default downsampling the Rust trace matched the mlx-vlm expanded prompt and disagreed on 1/125 top tokens and 0/15 decided positions. Raising the cap to 100 patches disabled downsampling, increased the prompt length from 7,394 to 27,158, and produced 67/125 disagreements including 2/15 decided positions. Both Rust runs used the same weights, image, transcription prompt and teacher-forced targets.
