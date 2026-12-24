# Technical Report: PR #4434 - Open Gemma 4 image blocks on sliding layers for 31B and 26B-A4B

**Date**: 2026-12-25
**Status**: Completed (item 2 of #4273; one known memory limitation, see section 4)
**Languages**: Rust, Markdown
**Risk Level**: Medium (changes image replies on 31B, 26B-A4B and the 12B; text-only greedy token ids are unchanged)

## Executive Summary

The `gemma4` 31B and 26B-A4B checkpoints declare `use_bidirectional_attention: "vision"`, but the Gemma 4 VLM path never passed block ids to the text model, so images were prefilled causally. This PR derives per-image block ids for `gemma4` with the code the 12B already used, and applies one layer rule to `gemma4` and `gemma4_unified`: the image block opens only on sliding-attention layers, bounded by the 1024-token window for keys behind a query.

## 1. Problem

### 1.1 The three items of issue #4273

| # | Affected | Problem | Status |
|---|---|---|---|
| 1 | 31B, 26B-A4B, DiffusionGemma | `std_bias` / `std_scale` ignored by the vision encoder | Merged earlier in #4316; its tests re-run on CUDA here (`standardize`, 3 passed) |
| 2 | 31B, 26B-A4B | Attention stayed causal inside an image | This PR |
| 3 | E2B, E4B | Per-layer input projection read the placeholder embedding | Merged earlier in #4338; its tests re-run on CUDA here (within `vision::gemma4`) |

Items 1 and 3 had been verified only on Metal before this PR.

### 1.2 Open question

For item 2 the implementations disagreed on which layers open. The previous mlxcel overlay (used by the 12B) and [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/gemma4) open both sliding and full-attention layers. [transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) `create_masks_for_vision_model`, which `generate` uses, opens only the sliding layers.

## 2. Technical Decisions

### 2.1 Layer rule

| Option | Result |
|---|---|
| Causal (previous 31B / 26B-A4B behavior) | Wrong on the 12B: the reply describes a flag instead of three shapes |
| All layers (previous 12B behavior) | Correct replies |
| **Chosen: sliding layers only, window-bounded** | Correct replies; matches transformers `generate` |

First-token top-5 log-probs from `/v1/chat/completions` with `top_logprobs: 5`, greedy, thinking off, `tests/fixtures/test_image_shapes.png`, 275 prompt tokens, GB10 CUDA, 4-bit checkpoints. Values are bf16-coarse. Main is 34c0aee43.

| Model | Mask | Top-5 (logprob) | top1 - top2 |
|---|---|---|---|
| 26B-A4B | causal (= main) | This -1.0, A -1.0, An -1.5, The -4.125, In -6.625 | 0.0 |
| 26B-A4B | sliding only (this PR) | This -1.125, A -1.125, An -1.25, The -4.125, In -6.375 | 0.0 |
| 26B-A4B | all layers | A -0.875, This -1.125, An -1.375, The -4.125, In -6.625 | 0.25 |
| 31B | causal (= main) | An -0.875, This -1.5, The -1.75, A -1.75, Three -7.125 | 0.625 |
| 31B | sliding only (this PR) | An -0.875, This -1.375, The -1.625, A -1.75, Three -6.5 | 0.5 |
| 31B | all layers | An -1.0, A -1.25, This -1.75, The -2.0, Three -6.5 | 0.25 |
| 12B | causal | The -1.0, A -1.25, This -2.0, I -2.25, An -2.625 | 0.25 |
| 12B | sliding only (this PR) | A -0.75, The -1.375, An -2.125, This -2.25, In -4.375 | 0.625 |
| 12B | all layers (= main) | A -0.875, The -1.125, An -1.75, This -2.125, In -4.125 | 0.25 |

The numbers separate causal from the other two on the 12B reply, but do not choose between sliding-only and all-layers: all three models describe the image correctly under both, and the first-token differences are at the bf16 step size. The PR therefore follows the transformers `generate` rule.

**Reference limitation.** No transformers or mlx-vlm forward pass was run: the oracle environment had no torch, and no dequantized export was available. The layer rule rests on reading the transformers source, and the table shows only how much each rule moves mlxcel's own output. The issue asked for feature and logit parity against a reference; that was not done.

### 2.2 Other decisions

- The 12B changes too: it used to open both layer kinds, so its image replies differ from main.
- DiffusionGemma keeps its own all-layer, unbounded overlay.
- The image block is window-bounded because an image can take up to 1120 soft tokens against a 1024-token window.
- E2B and E4B declare no bidirectional field and stay causal.

## 3. Implementation

- The 12B block-id derivation moved to `gemma4_unified_mask::vision_block_ids_array` and is called by both `Gemma4VLModel` and the Unified runtime. It covers the CLI, the scheduler (`forward_layer_state`) and the last-logits prefill paths.
- `overlay_block_bidirectional_windowed` in `src/models/gemma4.rs` opens same-block pairs, closing keys that lie `window` or more positions behind the query. It builds no `[L, L]` int32 distance matrix or full zero mask.
- A vision prefill starts from the text-prefill masks. Full-attention layers keep them unchanged; sliding layers get an explicit dense base for the overlay.
- The comment on `use_bidirectional_attention` and `docs/supported-models.md` are corrected.

## 4. Known Limitation

An image prompt longer than 4096 tokens keeps one dense `[L, L]` f32 sliding-layer mask alive for the whole prefill (256 MiB at 8k tokens, 4 GiB at 32k). On CUDA, ROCm and Metal shapes outside MLX's native window kernel, a text prompt of the same length already builds that mask inside each sliding layer, so the image prompt holds at most one extra mask through the full-attention layers. Where the Metal native window kernel runs, the whole mask is extra. Gemma 4 Unified previously kept two dense masks and now keeps one. Bounding it requires building the overlay per query chunk inside the shared attention in `mlxcel-core`, which needs its own design.

## 5. Verification

GB10, CUDA, release lib tests, `MLX_ENABLE_TF32=0 --test-threads=1 --skip honest`.

| Check | Result |
|---|---|
| `vision::gemma4` plus `windowed_overlay` filter at the final code | 32 passed, 9 ignored |
| `vision::gemma4`, `models::gemma4`, `diffusion_gemma`, `gemma4_unified`, `standardize` (security pass) | 264 passed, 0 failed, 27 ignored |
| `cargo fmt --check`, clippy `--release --features cuda --lib --tests -D warnings` | Clean |
| `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py` | Pass |

Not run: Metal, ROCm, the workspace-wide suite, a reference-implementation forward pass, and the VLM benchmark rows in `docs/benchmark_results/` (they record speed and token counts; stopping points can move).

### 5.1 Real checkpoints: replies before and after

The first "before" binary was stale, so its outputs were discarded and a true baseline was built from 34c0aee43. All "main" results come from that rebuild.

| Model | Main | This PR |
|---|---|---|
| 26B-A4B | "This image features three large, solid-colored geometric shapes set against a light gray background: Top Left: A bright red square. Top Right: A blue circle. Bottom Center: A green triangle." | "...light gray background. In the top left, there is a **red square**. In the top right, there is a **blue circle**. At the bottom, centered below the other two shapes, is a **green triangle**." |
| 31B | "An image with a light gray background featuring three basic geometric shapes: a red square in the top left, a blue circle in the top right, and a green triangle centered at the bottom." | Same, with "colorful" in place of "basic" |
| 12B | "A simple graphic featuring three geometric shapes on a light gray background: a pink square in the upper left, a blue circle in the upper right, and a green triangle at the bottom center." | "...In the upper left, there is a large, light pink square. To its right is a blue circle. Below these two shapes is a light green triangle, which is centered horizontally between the square and the circle." |
| E2B | Baseline | Byte-identical (96 CLI token ids, top-5, server reply) |

Text-only greedy token ids (`MLXCEL_PRINT_TOKEN_IDS=1`, "The capital of France is") are identical to main on all four checkpoints (26B-A4B 8 ids, 12B 8, E2B 27, 31B 1). A text request sent to the server while an image request was in flight gave the same tokens and log-probs as main.

## 6. Change Summary

| Category | Summary |
|---|---|
| Correctness | Image blocks open on sliding layers for 31B and 26B-A4B; 12B follows the same rule |
| Memory | Two full-size overlay transients removed; one dense sliding mask retained above 4096 tokens |
| Tests | New `gemma4_vl_bidirectional_tests` (all four prefill entry points, full layer, causal checkpoint, adjacent images, window bound) and a windowed-overlay unit test |
| Documentation | `docs/supported-models.md`, source comments |
