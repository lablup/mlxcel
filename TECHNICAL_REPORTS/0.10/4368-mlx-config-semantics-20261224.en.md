# Technical Report: PR #4368 - Settle MLX routing, norm and MoE-layer config rules

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4302)
**Languages**: Rust, documentation
**Risk Level**: Medium (expert routing of full-size DeepSeek-V2 and the LongCat computation change)

## Executive Summary

Three config values were read differently by the MLX models and by the checkpoints' modeling code. Full-size DeepSeek-V2 checkpoints now route to the experts their own gate picks, LongCat-Flash and Mistral 4 latent norms use the fixed epsilon of their references, and Llama 4 follows `moe_layers` and no longer panics on a zero interleave step. Checkpoints that do not use these values produce the same tokens as before.

## 1. Problem Statement

PR #4297 settled eight config semantics and left these three open.

| Value | MLX before | Reference |
|---|---|---|
| DeepSeek-V2 `topk_method: group_limited_greedy` | Ignored, always a global top-k | The shipped `MoEGate.forward` picks only from the `topk_group` groups with the largest single score |
| Latent norm epsilon, LongCat-Flash and Mistral 4 | `rms_norm_eps` (1e-5 on published LongCat) | Fixed 1e-6 in `modeling_longcat_flash.py` and transformers' `Mistral4RMSNorm` |
| Llama 4 `moe_layers`, `interleave_moe_layer_step` | List ignored, step 0 panicked | The list overrides the step (transformers); a zero step has no MoE layer (vLLM) |

## 2. Technical Decisions

| Decision | Reason |
|---|---|
| The V2 rule is `ExpertSelection::deepseek_v2` in `mlxcel-model-spec` | Both backends resolve the method with the same code. OpenXLA still refuses a limit that drops groups, because its router has no group mask |
| `group_mask_scores_by` takes the group ranking as a parameter | DeepSeek-V3 ranks groups by the sum of their top two scores and V2 by the maximum. One masking routine serves both, and existing callers keep the sum |
| The group-limited gate scores in f32 | The shipped gate does. In half precision, close scores round together, which can drop a whole group. The weights return in the activation dtype, so the residual is not promoted |
| `noaux_tc` keeps the plain top-k | DeepSeek-VL2 27B needs a sigmoid gate, which #4303 adds |
| The partition profile falls back to the step on a malformed list | It only estimates sizes; the loader reports the error |

## 3. Implementation

| File | Change |
|---|---|
| `mlxcel-model-spec/src/moe_router.rs` | `ExpertSelection` and its errors |
| `src/models/switch_layers.rs` | `GroupScore` and `group_mask_scores_by` |
| `src/models/deepseek_v2.rs` | Three config fields, the masked f32 gate, a load error for a pick count out of range |
| `src/models/longcat_flash_ngram.rs`, `mistral4.rs` | `LATENT_NORM_EPS` in all four latent norms |
| `src/models/llama4.rs` | `moe_layers`, a default step of 1, `TextArgs::is_moe_layer`, dense layers loaded from `feed_forward` |
| `partition_profile_heuristics.rs` | The same MoE mask as the loader |

The Llama 4 loader asked for dense layers under `mlp`. The Maverick 4-bit conversion stores them under `feed_forward`, so its dense layers could not load.

## 4. Verification

GB10, CUDA, greedy, builds before and after the change.

| Checkpoint (4-bit) | Result |
|---|---|
| deepseek-v2-lite, mistral-small-4-119b-2603, llama-4-scout | Identical on the issue's prompt (which ends after 1 to 8 tokens) and over 128 tokens of a longer one |
| deepseek-vl2-small | Identical over 48 tokens |
| longcat-flash-lite | Coherent. Splits at token 2 and token 48, where the same two candidates lead on both builds, at most 0.25 apart |

A teacher-forced LongCat trace over 4,096 positions:

| Quantity | Value |
|---|---|
| Top-1 disagreements at decided positions (gap of 2 or more) | 0 of 1,569 |
| Top-1 disagreements elsewhere | 140 of 2,527, largest gap 0.75 |
| Perplexity, before and after | 24.94 and 24.91 |

For the V2 rule, the `MoEGate` class shipped with V2.5-1210 was run in PyTorch on synthetic weights with the published routing (160 experts, 8 groups, 3 kept, 6 picks). The unit test expects the same picks from the MLX gate, on a row where the plain top-k and the top-two sum both pick differently.

The tests for the three items fail on the old code and pass on the new. `models::` (4,403 tests), `distributed::pipeline` (454) and `loading::` (519) pass on CUDA.

## 5. Caveats and Follow-ups

- No `group_limited_greedy` checkpoint was run. The 4-bit V2.5-1210 is 132.7 GB and does not fit a GB10. Maverick was not run either.
- `models::` sometimes aborts on CUDA with an illegal memory access in the `muse_glimmer::prefill` tests: 1 of 4 runs on the old code and 2 of 6 on the new.
- The Llama 4 tensor-parallel plan still names dense layers under `mlp`. No runtime uses that plan yet.
- Metal was not run.
