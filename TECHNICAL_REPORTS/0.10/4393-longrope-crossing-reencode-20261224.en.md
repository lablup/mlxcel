# Technical Report: PR #4393 - Re-encode a sequence at the LongRoPE threshold

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4381)
**Languages**: Rust, documentation
**Risk Level**: Medium (changes every decode loop and the server tick, but only for models with a LongRoPE table switch)

## Executive Summary

Decode that crossed position 4096 on Phi-3.5 broke down into punctuation and repetition, because new tokens used the long LongRoPE table while the cached keys kept the short one. mlxcel now empties the KV state at 4096 held positions and prefills the same tokens with the long table. Text stays coherent across the crossing in the CLI and the server, for one pause of about 0.7 s on Phi-3.5 mini. The full-model drafter had the same mixing in its own prefill; its acceptance on long prompts went from about 0.005 to between 0.53 and 0.67 for a Phi-3.5 MoE target.

## 1. Problem Statement

The model is trained with one table per sequence: short up to 4096 positions, long above. A cached key keeps the rotation it was written with, so decode past the threshold compared long-table queries with short-table keys. Separately, `FullModelDrafter` fed its context in chunks without announcing the whole length, so the first chunks of a long context took the short table.

## 2. Measurements

GB10, teacher-forced mean negative log-likelihood per token, `phi-3.5-mini-instruct-4bit`, 8 texts.

| Positions | Switch in place (before) | Re-encode | Stay short | Re-rotate cached keys |
|---|---|---|---|---|
| 4096 to 4160 | 9.50 | 1.75 | 1.64 | 2.20 |
| 4352 to 5120 | 9.75 | 1.83 | 4.04 | 1.99 |
| 8192 to 12288 | 10.29 | 1.55 | 10.14 | 1.57 |

All 10 prompts of 4040 to 4092 tokens broke down before and are coherent now. The 3000-token controls are byte-identical.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Stay on the short table | Rejected: good for about 250 positions, then collapses on Phi-3.5 mini and MoE |
| Re-rotate the cached keys | Rejected: no prefill, but the values still come from the short table and quality drops right after the crossing |
| Choose the table from prompt plus `max_tokens` | Rejected without measuring: it changes short replies that only allow a long one |
| **Adopted: re-encode once at the threshold** | Matches a fresh long-table prefill; costs one prefill of 4096 tokens per crossing sequence |

The table a sequence uses follows from its length alone, so no path needs extra state to know what a cache holds. That is also what makes a crossed reply valid for the prompt cache.

## 4. Implementation

| File | Change |
|---|---|
| `src/lib/mlxcel-core/src/engine/rope_reencode.rs` | The rule: when a re-encode is due, how many tokens fit before it, and emptying the state in place |
| `src/lib/mlxcel-core/src/engine/direct*.rs`, `speculative*.rs` | Pipelines drain at the threshold, verify blocks stop there, then the sequence is prefilled again |
| `src/server/batch/scheduler/rope_reencode.rs` | One prefill chunk per tick while other rows decode; blocks reserved in the paged budget |
| `src/server/batch/scheduler/prompt_cache.rs`, `prefill.rs` | A crossed reply is stored under the long-table tag; a padded cohort that needs two tables is prefilled row by row |
| `src/lib/mlxcel-core/src/speculative/full_model_drafter.rs` | Announces the whole context and feeds it again when it outgrows the short table |
| `src/models/`, `src/vision/` | `rope_table_threshold` on Phi-3, PhiMoE and the three Phi VLM wrappers |

## 5. Verification

- With the fix disabled, the 9 engine and scheduler tests and the 2 drafter tests fail. With it, all pass.
- Real checkpoints: Phi-3.5 mini (CLI, server with paged and dense KV, prompt lookup, batch, five-turn chat), Phi-3.5 MoE, Phi-3.5 Vision and Phi-4 multimodal with an image.
- CUDA gate with required checkpoints: 21973 passed, 20 failed. 17 need checkpoints missing on the host, 2 DSpark tests pass once `MLXCEL_SDPA_DETERMINISTIC=1` is set, and one bit-exactness test in `q4_attention_tests` fails the same way on plain main.
- After the last merge of main, the affected modules were run again and pass; the full gate and the real-checkpoint runs were not repeated.

## 6. Caveats and Follow-ups

- The pause is 0.75 to 0.84 s on the server and 1.2 s when two rows cross together. Rows that do not cross are not held up beyond one chunk per tick.
- A multimodal row is re-encoded in one piece, so other rows wait for that whole prefill.
- With `--context-shift` on a 2048-token window, text degrades before the crossing with and without this change, so quality there is not established.
- Phi4 SigLIP was not run on a real checkpoint. Metal and ROCm were not run.
