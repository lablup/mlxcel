# Technical Report: PR #4347 - Compare Gemma 4 MTP with paged classic decode

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4331)
**Languages**: Rust (tests, one hidden loader), documentation
**Risk Level**: Low (no kernel or runtime behavior changes)

## Executive Summary

Gemma 4 classic decode on paged sliding layers gives different greedy tokens from dense layer state on CUDA. The cause is bf16 rounding, not a defect in the paged read: in f32 both storages pick the same token at every step, and in bf16 both are equally far from the f32 run. The differences are larger than the 0.05 near-tie limit, which stays as it is. The parity test now covers paged storage, and the documentation no longer claims a 0.125 bound.

## 1. Problem Statement

PR #4330 moved the classic reference of the Gemma 4 MTP parity test to dense layer state, so nothing compared MTP with the paged storage the server decodes from. The two storages were known to part, but the margins had not been recorded.

## 2. Measurements

GB10, `gemma-4-31b-it-4bit` and `gemma-4-12b-it-4bit`, 8 prompts each, up to 128 tokens.

| Quantity | 31B | 12B |
|---|---|---|
| Prompts that diverge in bf16 | 6 of 8 | 5 of 8 |
| Margins at the first difference, both storages | 0 to 1.44 | 0 to 0.94 |
| One bf16 step there, softcap undone | 0.07 to 0.72 | 0.08 to 0.19 |
| Steps where f32 paged and f32 dense agree | 856 of 856 | 898 of 898 |
| Mean bf16 logit error against f32, paged / dense | 0.6399 / 0.6399 | 0.4860 / 0.4853 |
| Choices that agree with f32, paged / dense | 826 / 841 | 875 / 870 |

With `MLXCEL_PAGED_ATTENTION_NATIVE=0` both storages are bit-identical, so the fused read is the only source. `MLXCEL_SDPA_DETERMINISTIC=1` changes neither. The PR body lists every divergence with its candidates.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Raise the near-tie limit for bf16 | Rejected: a limit that accepts margins of 1.44 would also accept real defects |
| Disable the fused read | Rejected: slower, and no more accurate |
| Fail on every bf16 divergence | Rejected: 11 of 16 rows would fail from rounding alone |
| **Adopted: judge in f32, bound the error in bf16** | The 0.05 rule can resolve a tie in f32. In bf16 the paged error may be at most 1.25 times the dense one |

Widening only the input does not give an f32 run, because MLX's CUDA build promotes bf16 with f32 to bf16. `Gemma4Model::load_widened_to_f32` therefore casts every 16-bit weight.

## 4. Implementation

| File | Change |
|---|---|
| `tests/speculative_parity/gemma4_paged.rs` | New arm: B=4 MTP against classic decode on a `CachePool` sequence. Asserts that sliding layers are paged and that the fused read ran |
| `tests/speculative_parity.rs` | Compiles the near-tie rule from the source in `mlxcel-xla`, without depending on that optional crate |
| `paged_fp8_tests.rs` | New test: the paged read rounds the f32 attention to nearest bf16 |
| `docs/environment-variables.md` | `MLXCEL_PAGED_SLIDING` states the measured numbers |

## 5. Verification

GB10, CUDA, with `origin/main` merged.

- The issue's test filter (`gemma4_batched --include-ignored`): 4 passed, none skipped. The exact dense comparison holds on both pairs, and all 16 f32 rows of the new arm are equal.
- With the fused read made to skip the first key of its window, a temporary change, the new arm fails: all 16 f32 rows are rejected as not near-ties, and the bf16 error is 4.92 against a dense 0.64 on 31B and 1.90 against 0.49 on 12B. When the fused read is refused and decode falls back to gather, the arm fails too.
- Core tests matching `paged_`: 293 passed, 1 ignored.
- Clippy for the main, core and OpenXLA crates, fmt and the env-var docs check are clean.

## 6. Caveats and Follow-ups

- On 31B, where only one storage misses the f32 choice, it is the paged one at 20 steps and the dense one at 5. The mean error is the same, and on 12B the counts are 2 and 7.
- At 16 query heads per KV head (12B global layers) dense single-query SDPA falls back to bf16 arithmetic, because the grouped decode kernel takes groups of at most 8. 36% to 64% of its outputs are not the nearest bf16 value. Extending the kernel would change dense decode and MTP verify output, so this PR leaves it.
- Metal and ROCm were not run.
