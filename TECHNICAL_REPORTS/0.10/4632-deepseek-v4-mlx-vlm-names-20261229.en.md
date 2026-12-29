# Technical Report: PR #4632 - DeepSeek-V4 and MIR checkpoints saved by mlx-vlm

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge
**Languages**: Rust, documentation
**Risk Level**: Medium (changes tensor renaming on every DeepSeek-V4, V4.1 and MIR load, and adds three load-time refusals)

## Executive Summary

DeepSeek-V4 and MIR checkpoints saved by mlx-vlm, such as `kwonhan/MIR-11B-preview-MLX-BF16`, now load. Before, all 1,108 tensors of that conversion were reported missing. Checkpoints whose names or quantization settings are ambiguous are now refused at load.

## 1. Cause

mlx-vlm saves every tensor of a DeepSeek-V4 model as `language_model.model.*` or `language_model.lm_head.*`, and writes per-layer quantization paths with the same prefix. The DeepSeek-V4 loader, which MIR uses, knew only the unprefixed names. DeepSeek-V4.1 already removed the prefix from tensor names but looked up quantization settings only under the plain path.

## 2. Shared Helpers

| Helper | Role | Users |
|---|---|---|
| `strip_mlx_vlm_prefix` | Removes `language_model.` before any other rename | DeepSeek-V4 and V4.1 sanitizers |
| `insert_unique` | Inserts a renamed tensor, or fails if the name is taken | DeepSeek-V4 and V4.1 sanitizers |
| `QuantizationV4::override_for` | Finds a module's settings under the plain or the prefixed path; the first entry that holds settings counts | DeepSeek-V4 and V4.1 configs |
| `QuantizationV4::check_override_names` | Refuses a module whose two spellings declare different settings | DeepSeek-V4 and V4.1 configs |
| `LimitedSwitchGlu::check_input_widths` | Checks each expert stack's input width against the config | DeepSeek-V4 and V4.1 MoE |

Both load routes of DeepSeek-V4 and MIR pass through the same sanitizer. DeepSeek-V4.1 now uses the V4 `QuantOverride` type in place of its own copy.

## 3. New Refusals

All three apply to DeepSeek-V4, V4.1 and MIR.

1. **Two tensors for one name**, whether the names are equal once the prefix is removed, after a rename, after the experts are stacked, or once `.scale` becomes `.scales`. Before, the order of a hash map chose which tensor was served. The tensor name in the error is escaped and shortened.
2. **Two different quantization settings for one module**, listed with and without the prefix.
3. **An expert quantization of another input width.** An override of 32/8 (group size and bits) for a plane saved as 64/4 has the same packed size, so it passed the load check and the process aborted in `gather_qmm` at the first forward.

## 4. Verification

With the published conversion on an M3 Ultra:

- Its 1,108 tensors are byte-identical to those of `lablup/MIR-11B-preview`. Only the names, the shards and the stacked shapes differ.
- `ar`, `linear_speculative` and `diffusion` print the same 48-token greedy answer from both checkpoints.
- `main` refuses a copy of the original checkpoint under these names, and this branch loads it.

Tests compare the logits of a small model, plain and quantized, under both spellings of the names, and cover the three refusals and the dropping of prefixed MTP tensors. `deepseek-v4-flash-4bit` and `DeepSeek-V4.1-Flash-MLX-2bit` were loaded and answered during the implementation review.

### A quantized mlx-vlm conversion

`lablup/MIR-11B-preview` was converted locally with mlx-vlm 0.8.6 (`mlx_vlm convert -q --q-bits 4 --q-group-size 64`), which applies its DeepSeek-V4 recipe: MXFP4 routed experts and MXFP8 shared experts and attention (both at group size 32), and affine 4-bit at group size 64 for everything else. The result averages 6.77 bits per weight, about 10 GB, and its config lists every per-layer setting under `language_model.model.layers.N...`. A binary built from `2dcc896e9` loads it (9.34 GB resident) and answers in all three modes. The checkpoint is local and not published.

Decode speed on an M3 Ultra, 128 tokens, with the prompts of `scripts/bench_mir_modes.py`:

| `ar`, tok/s | Code | English | Korean |
|---|---:|---:|---:|
| 4-bit | 37.5 | 37.1 | 37.5 |
| BF16 | 23.2 | 23.4 | 22.5 |

- `linear_speculative` returned the token IDs of `ar` for the code and Korean prompts, and differed from token 107 on the English prompt. The cause was not examined.
- Block diffusion fell into a repetition loop on the code prompt: 24% of its 4-grams were distinct, against 90% for BF16.

## 5. Limits and Open Points

- The quantized conversion was not compared logit by logit with a reference. The `linear_speculative` divergence and the block diffusion loop on it are unexplained.
- mlx-vlm writes DeepSeek-V4.1 override paths as `layers.N.ffn...`, which the V4.1 loader does not look up.
- CUDA and ROCm were not run.
- Older and unchanged: a 0-dimensional or misshapen legacy `.scale` or expert plane can still abort the process during the DeepSeek-V4 renames, and the DSpark drafter loader and the offloaded engram table of DeepSeek-V4.1 still keep one of two colliding names.
