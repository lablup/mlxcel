# PR #4378 - Apply the Ministral 3 lm_head and long-context query scale

**Date**: 2026-12-24
**Status**: Complete (closes #4358)
**Languages**: Rust
**Risk Level**: Medium (touches the Llama 3 attention many families share; without a beta its graph is unchanged)

## Executive Summary

Two loader defects made `mistral3` checkpoints with a `ministral3` decoder compute wrong logits without an error. Devstral Small 2 loaded text-only ignored its stored `lm_head` and generated unrelated tokens; it now agrees with its vision route at every decided position. The vision route, the default one, ignored `llama_4_scaling_beta` and now scales queries past the original context as the text-only model does.

## 1. Problem

- **Head.** `tie_word_embeddings` was read from `text_config` alone and defaults to true there. Devstral declares `false` only at the config root, so the text-only routes projected through the embedding. The published config has a `vision_config`, so this needs `language_model_only: true` or a text-only export.
- **Query scale.** The vision route runs the decoder as `Llama3Model`, which had no `llama_4_scaling_beta`. Queries should be multiplied by `1 + beta * ln(1 + floor(pos / original_max_position_embeddings))`. With beta 0.1 that starts at position 16384 for Ministral 3 and 8192 for Devstral Small 2.
- **Adapter route.** It looked for unprefixed keys, so these wrappers failed with a missing weight before the head mattered.

## 2. Technical Decisions

| Topic | Decision | Reason |
|---|---|---|
| Where the scale goes | `Llama3Model`'s attention, not a switch to `Ministral3Model` | The switch needs a new embeddings prefill, rewind hooks and rope overrides, and could lose batched prefill and paged decode |
| Formula | Shared with `Ministral3Model` | The two routes cannot drift apart |
| Factor of 1 everywhere | The multiply is skipped | Short prompts and models without a beta keep their graph bit for bit |
| Fused rope launchers | Bypassed when a scale is set | One of them attends in C++ before the scale could be applied |
| Beta without an original context | Load error | The factor is undefined, and a guess would be silent |
| Root config keys | Fill `tie_word_embeddings` and `quantization` only where `text_config` lacks them | An explicit nested value stays authoritative |
| Per-tensor FP8 on the adapter route | Refused | The prefix fix removed the accidental error that had stopped it, and the raw bytes would have been read as weights |

## 3. Verification

On gfx1151 (Radeon 8060S, ROCm 10.0.0), teacher-forced logit traces of the text-only route against the vision route. "Decided" means a top-two gap of at least 2.

| Model, context | Decided positions that disagree, before | After | p90 logit delta, before | After |
|---|---|---|---|---|
| Devstral Small 2, from 0 | 42 of 42 | 0 of 42 | outside top 8 | 0.125 |
| Ministral 3 3B, from 16800 | 0 of 31 | 0 of 31 | 0.25 | 0.0625 |

- The scale moves little just past the threshold (a factor of 1.07), so the Ministral 3 3B row alone does not prove the fix. The synthetic test does: before it, every position from the threshold on differed and none below it did. It covers single-pass, chunked, batched and embeddings prefill, and single and batched decode.
- Byte-identical before and after: Ministral 3 3B below the threshold on both routes, its text-only route at 16800, and Devstral on the vision route.
- Image input works on Ministral 3 3B in `mlxcel generate` and `mlxcel-server`.
- Full local ROCm gate on the fix commit: static checks, clippy, smoke run, and 229 test binaries with 21,960 passed, 0 failed, 697 ignored. The first attempt was stopped by the harness on low memory, so clippy, the build and the tests were rerun one at a time on the same commit.

## 4. Known Limits

- **Behavior change**: a wrapper that declares an untied head only at its root and stores none used to load text-only with its embedding. It is now a missing-weight error, as on the vision route.
- Not run: Metal, CUDA, a LoRA adapter on a real Mistral 3 wrapper, and real checkpoints past position 16928 (the trace tool's single-pass prefill ran out of memory at 36000).
- A config with both a flat `rope_scaling` and a beta only in `rope_parameters` loses the beta on the vision route, because the flat block replaces the nested one. No such checkpoint was found.
- The text-only model still accepts an original context of 0 and computes NaN from it. That predates this PR.
