# Technical Report: PR #4380 - Rotate verify blocks per LongRoPE side of the threshold

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4371)
**Languages**: Rust, documentation
**Risk Level**: Low (only a speculative verify block that crosses the threshold changes)

## Executive Summary

Phi-3.5 and PhiMoE rotate positions below 4096 with a short LongRoPE table and later ones with a long table. A speculative verify block that crossed position 4096 used the long table for every row, so its first rows gave wrong logits and `--prompt-lookup` text differed from plain decode. The block is now split at the threshold. With `MLXCEL_SDPA_DETERMINISTIC=1` on CUDA it is byte-identical to single-token decode on Phi-3.5 mini and Phi-3.5 Vision.

## 1. Problem Statement

`SuRope::table_for` picks one table per forward, from its last position. That is right for a prefill, where the whole prompt must share one table. A verify block is several decode steps in one forward, and each of those steps would pick its own table. The accepted rows also left long-table keys in the cache.

## 2. Measurements

GB10, 4092-token prompt, width 8, the four rows below position 4096, switch on.

| Checkpoint | Before: max logit difference, KL, changed top tokens | After |
|---|---|---|
| `phi-3.5-mini-instruct-4bit` | 12.1, 1.69, 3 of 4 | 0, 0, none |
| `phi-3.5-vision-instruct-4bit` (text only) | 6.7, 1.00, 2 of 4 | 0, 0, none |
| `phi-3.5-moe-instruct-4bit` | 8.3, 2.68, 4 of 4 | 0.10, 0.0003, none |

The 3000-token control is the same before and after. `--prompt-lookup` text on Phi-3.5 mini, 10 prompts of 4040 to 4092 tokens: 8 differed from plain text before, none after.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Choose the table per row in every multi-token pass | Rejected: a prompt longer than the threshold must use the long table throughout |
| Split in each model | Rejected: Phi-3 and PhiMoE would each carry the rule |
| Rotate twice after one projection | Rejected: the fused 4-bit launcher projects and rotates in one call, and decode uses that launcher |
| **Adopted: one `SuRope` helper that runs projection and rotation once per side** | Splits only inside the speculative append scope and without an announced prefill span |

## 4. Implementation

| File | Change |
|---|---|
| `src/models/phi3.rs` | `SuRope::qkv_per_table`; the fused and composed Q/K/V paths go through it |
| `src/models/phimoe.rs` | Projection and rotation move into `rotated_qkv`, called through the helper |
| `src/models/longrope_verify_block_tests.rs` | Block against single steps, logits and cached keys, on tiny Phi-3 and PhiMoE, float and 4-bit |
| `docs/` | The notes that listed this case as not covered now give the measurements |

## 5. Verification

- With the split disabled, the crossing test fails for all four tiny models and the non-crossing and prefill tests pass. With it, all pass.
- Phi, dense verify block, prefill span and prompt-lookup tests pass on CUDA after merging `main`.
- fmt, clippy for the main and core crates, and the env-var and benchmark-data checks are clean.

## 6. Caveats and Follow-ups

- On all 10 crossing prompts plain decode itself breaks down at about position 4096. mlxcel does not re-encode the sequence there, as transformers does. The block now matches that output and does not repair it.
- `FullModelDrafter` prefills in chunks without announcing the prompt length, so a LongRoPE drafter with a prompt over 4096 tokens still mixes tables. This can lower acceptance, not change output.
- PhiMoE keeps the block-width difference of its expert layers.
- No test covers an active runtime LoRA adapter across the threshold. Metal and ROCm were not run.
