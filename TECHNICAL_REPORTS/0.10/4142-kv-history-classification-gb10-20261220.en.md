# Technical Report: PR #4142 - Classify plain versus block-built KV history per element

**Date**: 2026-12-20
**Status**: Complete (closes #4121)
**Languages**: Rust (diagnostic example, Qwen3 stage captures), Markdown
**Risk Level**: Low (the only runtime change is capture calls in the Qwen3 dense layer, which read one thread-local outside a diagnostic scope)

## Executive Summary

`examples/kv_history_divergence.rs` reported that one-token appends and block appends leave byte-different K/V from block width 16 up, but it could not say whether the difference was rounding or corrupted contents, which is the reopening trigger of #2778. This PR adds the per-element comparator that `docs/kv-contents-reproducer-spec.md` specifies, calibrates its bounds on GB10, and runs it on Qwen3-0.6B-4bit. Every reproducible run with `W >= 16` is rounding-equivalent, so no code fix was made; the temperature 0 document and the #2778 CHANGELOG known issues now state the GB10 result. Metal was not measured.

## 1. Problem

The earlier evidence for "rounding scale" rested on logits: the top-1 logit consumed at most 5.5% of its margin. The K/V tensors themselves differed in up to 74% of elements, so a byte count could neither confirm nor exclude a write-path bug. #4121 asked for a classification per element, a calibrated bound, the op that switches with block width, Qwen3 rows in the survey, and then either a fix or a documented limit.

## 2. Technical Decisions

- **Channel scale, not row scale.** `ulp_span` divides the delta by the bf16 step at the largest magnitude of each (head, head_dim index) over all positions. Qwen3's K has outlier channels up to 494, so a row scale made one step 2.0 for every element of a row holding one and hid the deltas elsewhere.
- **Bound rule.** Both bounds are the smallest power of two at least twice the largest span in the `W < 16` calibration runs, kept below the row-shift control. `ULP_BOUND = 256` (calibration maximum 115, shift control 466 to 479). `ORIGIN_ULP_BOUND = 8` for layer 0, whose inputs are identical in both arms (calibration maximum 4.0).
- **Further rules.** No clipped element, no growth of `max_abs_delta` with position (Kendall tau-b and a last-quarter/first-quarter ratio), the same rows written in both arms, and byte-identical context rows. A run whose plain arm does not reproduce itself is reported `unreliable` with exit 1, not classified.
- **Controls in every run.** A row shifted one position must be `corrupted`; plain against its own repeat must be `equal`.

## 3. Results (GB10, CUDA 13.0, MLX pin `6371f1ce`, bf16 KV)

- 64 tokens at `W = 16`, 32 and 33, and 448 tokens at `W = 16` and 32 with deterministic SDPA: rounding-equivalent, largest span 111, layer 0 at most 4.0, no growth.
- 448 tokens with the default environment: unreliable, because past 256 cache positions the plain one-row decode runs cuDNN, which does not reproduce run to run.
- Kernel switches on CUDA: attention leaves `sdpa_vector` at 4 query rows, and the quantized projections move from `qmv` to `qmm_sm80` at 8 rows. There is no step between 8 and 16.
- Argmax flips occur at near-ties (margin 0.125 or 0.25, top-1 moves 0.125 to 0.375). The 35-logit swing of #2778 was not reproduced.

## 4. Verification

- `cargo test --release --features cuda --example kv_history_divergence`: 12 passed, including the shift and repeat controls on synthetic tensors.
- The `qwen3::` lib tests (13) and `survey_block_vs_chain` in default, deterministic and diag modes pass.
- `cargo clippy --release --features cuda --lib --example kv_history_divergence -- -D warnings`, `cargo fmt --check`, `make verify-used-by`, `make verify-benchmark-raw-logs` and `make verify-env-var-docs` pass.

## 5. Known Limits

- The Metal result is open. The M1 Pro step between `W = 8` and `W = 16`, its kernel, and the original M1 Ultra report are tracked in a follow-up issue.
- int8 and Turbo KV arms on Qwen3 were out of scope.
- The CHANGELOG sentence was appended to the #2778 entries of released sections (v0.10.0-beta.1, v0.8.1, v0.8.0), as #4121 named those lines.
- Record: `docs/benchmark_results/kv-history-classification-qwen3-gb10-2026-12-19.md`.
