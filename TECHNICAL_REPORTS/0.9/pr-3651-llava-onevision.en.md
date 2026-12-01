# PR #3651 · LLaVA-OneVision image and video support

2026-12-02 · Issue #2395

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
