# Technical Report: PR #4376 - Route DeepSeek-VL2 27B with its sigmoid correction-bias gate

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4303)
**Languages**: Rust, documentation
**Risk Level**: Medium (changes the output of DeepSeek-VL2 27B; adds load errors for DeepSeek-V2 checkpoints)

## Executive Summary

DeepSeek-VL2 27B declares a sigmoid router with a correction bias, but the MLX decoder routed it with a plain softmax top-k and dropped the bias tensors without an error. It now runs the DeepSeek-V3 gate that mlxcel already has. On the 3-bit checkpoint, perplexity falls from 51.4 to 35.6 on technical documentation and from 19.7 to 14.5 on English fiction. The other DeepSeek-V2 checkpoints tested produce the same tokens as before.

## 1. Problem Statement

`deepseek_vl_v2` loads its text decoder through `deepseek_v2`. That decoder had no field for `scoring_func`, and since PR #4368 it treated `topk_method: noaux_tc` as a plain top-k until this change.

| Step | Shipped `MoEGate.forward` | mlxcel before |
|---|---|---|
| Scores | sigmoid | softmax |
| Selection | scores plus `e_score_correction_bias` | scores only |
| Weights of the 6 picks | renormalized, then multiplied by 2.0 | renormalized only |

This affected 29 of the 30 layers. The model still wrote fluent text, so the defect was not visible in short answers.

## 2. Technical Decisions

| Decision | Reason |
|---|---|
| Reuse `deepseek_v3::MoEGate` | It already implements these steps. A second copy would have to be kept in step |
| One resolver, `DeepSeekV2Router::resolve`, in `mlxcel-model-spec` | Both backends read `scoring_func` and `topk_method` the same way. OpenXLA has no such router for this family and refuses it by name |
| Refuse every other pair of the two values | The shipped code would run some of them, but none of the three published VL2 configs declares one |
| Combine through `moe_weighted_sum` | The V3 gate returns f32 weights, which would promote an f16 residual to f32 |
| Refuse a bias that does not fit the router | A missing or unused bias means the config and the tensors disagree, which is how this defect stayed hidden |

## 3. Implementation

| File | Change |
|---|---|
| `mlxcel-model-spec/src/moe_router.rs` | `DeepSeekV2Router` and its group checks |
| `src/models/deepseek_v2.rs` | `scoring_func`, a gate that is either router, and load checks on the bias and on the row count of `gate.weight` |
| `mlxcel-xla/src/emitter/moe_families.rs` | Resolves through the shared function |
| `tensor_parallel/plan_generator.rs` | Llama 4 dense layers are named under `feed_forward`, as the checkpoints store them. No runtime uses this plan yet |

## 4. Verification

GB10, CUDA, builds from before and after the change.

Teacher-forced traces of `deepseek-vl2-3bit`, 4,096 positions each:

| Text | Perplexity before | Perplexity after | Top-1 changed |
|---|---|---|---|
| `docs/architecture.md` | 51.41 | 35.62 | 32.0% |
| English fiction | 19.73 | 14.54 | 27.2% |

| Checkpoint | Greedy output |
|---|---|
| `deepseek-vl2-3bit` | Coherent, and it describes the test image correctly |
| `deepseek-vl2-small-4bit`, `deepseek-vl2-tiny-4bit` | Identical on two text prompts and one image prompt |
| `deepseek-v2-lite-4bit` | Identical on two text prompts |

- The four new router tests fail on the old code and pass on the new. The shipped `MoEGate` class, run in PyTorch on the same inputs, returns the values they expect.
- On CUDA, `models::` (4,408 passed, 131 ignored) and every test matching `deepseek` pass. The first `models::` run aborted in a `muse_glimmer::prefill` test, which is #4369.
- The `mlxcel-model-spec` and `mlxcel-xla` library tests pass.

## 5. Caveats and Follow-ups

- The shared gate multiplies in the checkpoint dtype and scores in f32. The reference also multiplies in f32. The effect on close scores was not measured.
- No grouped sigmoid DeepSeek-V2 checkpoint exists among those checked, so only unit tests cover that case.
- The Llama 4 plan still names the router `gate`, while the checkpoints use `router`.
- Metal was not run.
