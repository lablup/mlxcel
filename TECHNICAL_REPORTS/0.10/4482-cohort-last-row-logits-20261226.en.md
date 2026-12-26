# PR #4482 - Project only the sampled row in every batched prefill

**Date**: 2026-12-26
**Status**: Complete (closes #4477)
**Languages**: Rust, Markdown
**Risk Level**: Medium (the shared prefill path of every family that batches prompts)

## Executive Summary

When the server prefills several prompts in one forward, it needs one row of logits per prompt. Every family except Gemma 4 computed the logits of every position and used one row of them. All families now select the sampled positions before the LM head, through one shared function. Four concurrent prompts of 4060 tokens peak at 5.10 GiB instead of 10.95 on Llama 3.2 1B, and at 9.79 GiB instead of 17.68 on Qwen 3 0.6B. The first token comes 10 to 18% sooner in every batched case measured.

## 1. Changes

| Item | Change |
|---|---|
| Selector | `RowSelection` (`All`, `Same`, `PerRow`) and `select_rows` in `mlxcel-core/src/generate.rs`. The single-request helper `select_row` calls it and builds the same slice as before. |
| Hook | `LanguageModel::forward_batched_last_rows` carries one position per row to Llama 3, Helium, Qwen 3, Arcee and Inkling 2. The vision and enum wrappers forward it. |
| Layer-state families | Qwen 3.5 and Gemma 4 read the positions from their request. Gemma 4's own selection code is replaced by the shared one. |
| Engine | `Engine::prefill_cohort` checks the positions before any state changes and always returns `[B, 1, vocab]`. `supports_cohort_last_row` is removed. |
| Gemma 4 mask | The row-by-row fallback passed a whole `[B, L, L]` mask to each row, which aborts the process. Each row now takes its slice. No server path sends such a mask today. |

## 2. Design decisions

- **A hook that can decline instead of a flag.** The default returns `None` before any cache changes. The engine then runs the old forward and selects the rows from its logits, so an unconverted family stays correct and only loses the saving.
- **A test finds the families that lose it.** `cohort_last_row_coverage_tests.rs` scans every `LanguageModel` implementation in `src` and fails when one supports batched prefill without taking the positions.
- **Logits of an unexpected shape fail the whole cohort.** The rows have advanced by then, so prefilling them again one by one would be wrong.

## 3. Results

Apple M3 Ultra, Metal, release builds, prompt cache off, 4-bit checkpoints. Medians of 9 cohorts over 3 server processes per binary, in alternating order.

| Model | Case | Peak before | Peak after | First token before | First token after |
|---|---|---|---|---|---|
| Llama 3.2 1B | 4 x 4060 | 10.95 GiB | 5.10 GiB | 2001 ms | 1644 ms |
| Llama 3.2 1B | 8 x 512 | 6.55 GiB | 4.66 GiB | 569 ms | 478 ms |
| Llama 3.2 1B | 4000, 2500, 1200, 300 | 11.81 GiB | 5.07 GiB | 1973 ms | 1620 ms |
| Qwen 3 0.6B | 4 x 4060 | 17.68 GiB | 9.79 GiB | 1403 ms | 1191 ms |
| Qwen 3 0.6B | 8 x 512 | 12.11 GiB | 10.07 GiB | 507 ms | 456 ms |
| Qwen 3 0.6B | 4000, 2500, 1200, 300 | 17.54 GiB | 9.77 GiB | 1375 ms | 1165 ms |
| Qwen 3.5 4B | 4 x 512 | 6.33 GiB | 5.18 GiB | 833 ms | 722 ms |
| Qwen 3.5 4B | 4 x 2000 | 13.80 GiB | 7.31 GiB | 3333 ms | 2902 ms |

The Qwen 3.5 case of 2000 tokens ran with `MLXCEL_MAX_BATCH_PREFILL_TOKENS=16384`, because its default budget is 2048 padded tokens.

**Output.** No greedy token changed between the old and the new cohort. For Llama 3.2 and Qwen 3, the new cohort's first-token log probabilities equal the single-request ones exactly; the old cohort differed by up to 0.0078 and 0.0625.

**Single requests** keep their time and output. The first measurement showed the Qwen 3 peak 0.15 GiB higher. The benchmark client sent a 724 KB text to `/tokenize` before the prompt, and the difference was there after that call, before any inference. Without it, the new binary's peak is about 20 MiB lower.

## 4. Behavior to know about

- `/tokenize` with very large texts leaves host memory in use, up to about 1 GiB in 50 calls of 724 KB, and then stops growing. This was measured on the build before this PR.
- Later tokens can still differ between a single request and a cohort at a near tie, as before this PR.

## 5. Verification

Seven family tests fail on the old code because 9 or 6 positions reach the LM head instead of 1. Selecting a wrong row or position fails eight of the nine family tests. Not run: CUDA, ROCm and the full suites. Arcee and Helium have no local checkpoint; Inkling 2, Gemma 4 and the vision wrappers were tested with small models only.

## 6. Open follow-ups

- #4474 measures the cohort prefill caps on CUDA. The logits were one of its suspected memory costs.
- `Lfm3AudioModel` has no last-row path, so its single-request prefill projects every position (reported by the review, not checked further).
