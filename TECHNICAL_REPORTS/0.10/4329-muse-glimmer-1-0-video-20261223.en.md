# PR #4329 - Process Muse Glimmer 1.0 video without compression

**Date**: 2026-12-23

**Status**: Complete, report recorded before merge (closes #4323)

**Languages**: Rust (video processor, pair encoder, CLI refusal, tests), Markdown (docs)

**Risk Level**: Medium (changes the tokens and pixels of every video sent to the original 1.0 release; the 1.5 path is unchanged)

## Executive Summary

The original Muse Glimmer 1.0 release declares a video processor without `video_compression_ratio`. mlxcel read the missing ratio as 4 and ran the Glimmer 1.5 method: 56-pixel cells and a 2x2 average. 1.0 video now follows its reference, transformers `fe275240`: 28-pixel cells and no average. Prompt length, sampling and encoder features match transformers. No performance was measured.

## 1. Problem Statement

| Source | Reference (28 px) | mlxcel before (56 px) |
|---|---|---|
| 640x360 | 448x252, 144 tokens per pair | 616x336, 66 tokens |
| 1280x720 | 448x252, 144 tokens | 896x504, 144 tokens |
| 224x224 | 224x224, 64 tokens | 224x224, 16 tokens |

The docs and several comments said that 1.0 has no video processor, which is true only of MLX conversions that drop the block.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| Read every missing ratio as 1 | Rejected: a 1.5 checkpoint that lost its ratio would silently get the 1.0 method |
| Decide by `video_processor_type` | Not enough: 1.0 and 1.5 name the same class |
| **Chosen: the ratio selects the method; `config.json` settles a missing one (1.0 means 1, 1.5 means 4)** | 1.5 is recognized by `fractional_q4` weights or `use_ij_pos_encoding`, which a re-quantized 1.5 keeps |

A malformed or unsupported ratio fails the load by name, as an unsupported one did before. So does a missing ratio with an unknown processor class. A 1.5 config without a ratio keeps the 1.5 method.

## 3. Implementation Details

| Area | Change |
|---|---|
| `muse_glimmer_video.rs` (processor) | Ratio 1 or 4, cell size `patch * merge * sqrt(ratio)`, release-specific defaults, refusal reasons |
| `muse_glimmer_vlm_video.rs` | Ratio 1 skips the 2x2 average |
| `generate.rs` | `--video` refusal prints the actual reason |
| Fixture `muse_glimmer/video_reference.json` | transformers pixel levels and FP32 features for synthetic clips |

## 4. Verification

Real checkpoint `muse-glimmer-30b` (bf16) on GB10 CUDA, greedy.

| Check | Result |
|---|---|
| 6 s clip at 1280x720 and 640x360, CLI and server | 6 pairs, 864 video tokens (144 per pair); server prompt 976 tokens, equal to transformers |
| Frame sizes, sampled indices and labels for these clips | Equal to transformers |
| Resized pixels against transformers | Mean 0.05 to 0.07 levels, worst 7 at hard edges |
| Encoder features, FP32 weights | Projection error 1.9e-6 |
| Encoder features, bf16 weights as loaded | Projection error 8.5e-3, cosine 0.9996 |
| Still image, CLI and server | Described correctly |
| `-4bit` and `-optiq-4bit` conversions | Refuse video |

The pixel difference comes from the resizers. PIL clamps to 8 bits between its two passes and the `image` crate does not. A numpy version with that clamp stays within 2 levels of transformers.

The scenes, colors, order, the horizontal motion and the growth of the triangle were described correctly. Two details were not:

- One fast red circle was described as two pink circles. transformers, run on the same clip, also began with "first two pink/red circles on white background moving to right". The two temporal halves of the patch kernel are nearly equal (cosine 0.99), so a pair is close to an average of its two frames, half a second apart.
- A square moving slowly down was described as nearly still. This was not compared with transformers.

## 5. Caveats and Follow-ups

- ffmpeg downscales sources above about 0.23 Mpx while decoding. Against a direct resize this changes the test clips by 0.22 to 0.25 levels on average, up to 42 at edges.
- transformers samples with a float32 `linspace`, which lands one frame lower in about 1% of clip lengths. mlxcel keeps the exact integer rule.
- The original 1.0 release is also held to the image-only limits introduced for 1.5 (8 images, 16 Mi pixels), because it has a video processor. This predates the change and is unchanged.
