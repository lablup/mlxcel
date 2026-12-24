# Technical Report: PR #3545 - Build Qwen3-VL MRoPE tables once per forward

**Date**: 2026-11-29
**Status**: PR open, draft (closes #1686, follow-up #3546). Verified on GB10 CUDA only; Metal was not run
**Languages**: Rust, Python
**Risk Level**: Low

## Executive Summary

`qwen3_vl.rs` and `qwen3_vl_moe.rs` rebuilt the interleaved MRoPE cos/sin tables inside every layer's attention, from the same position ids. A 36-layer model therefore computed identical arrays 36 times per forward. The PR moves `InterleavedMRoPE` from `Attention` to the model, builds `(cos, sin)` once per forward from the resolved `position_ids`, and passes the pair through `DecoderLayer::forward` into `Attention::forward`. This is the pattern `qwen2_vl.rs` received in `5946fa58`. The native batched decode group now reads the model-level MRoPE instead of the first layer's. DeepStack injection and the text-only fast path are unchanged.

Output is byte-identical by construction and by measurement. On GB10, image-prompt decode on `qwen3-vl-4b-4bit` rose from a 67.27 to a 74.51 tok/s median (about 10%). The PR also replaces a "standing optimization target" note in `docs/benchmark_results/model_tests_m5max.md` with the outcome of #1686.

## 1. Problem Statement

#1686 tracked the Qwen VL decode falloff with context length. Earlier commits (`5946fa58`) removed `repeat_kv` before the fused SDPA, skipped the all-zero decode mask, and hoisted MRoPE for `qwen2_vl` only. The remaining code item was that `qwen3_vl` and `qwen3_vl_moe` each held an `InterleavedMRoPE` per `Attention` and called `mrope.forward(position_ids)` in every layer. The tables depend only on the position ids and the (layer-independent) rope config, so every call after the first per forward was redundant work and extra graph nodes.

Scope matters: only image prompts, and decode after an image prefill (which keeps its MRoPE state), reach this path. Text-only runs take `forward_text_only_hidden` with plain RoPE.

## 2. Change Summary

| File | Change |
|---|---|
| `src/models/qwen3_vl.rs` | Remove `mrope` from `Attention`; add `mrope: InterleavedMRoPE` to `Qwen3VLModel`, built from `config.head_dim()`, `rope_theta`, `mrope_section()`. `Attention::forward` and `DecoderLayer::forward` take `cos, sin` instead of `position_ids`. The forward builds the pair once after the sequence's MRoPE entry has been resolved. Native batched decode uses `self.mrope` rather than `layers.first().attn.mrope`. |
| `src/models/qwen3_vl_moe.rs` | Same change for `Qwen3VLMoeModel`. |
| `docs/benchmark_results/model_tests_m5max.md` | Replace the "standing optimization target" paragraph with the resolution, the M5 Max per-length curve from `5946fa58`, and a note scoping the per-forward MRoPE credit to `qwen2_vl`, with `qwen3_vl` and `qwen3_vl_moe` credited to this PR. |

3 files, +61 / -41. No new test.

## 3. Technical Decisions

- **Model owns the MRoPE, tables are threaded as arguments.** This matches `qwen2_vl.rs` and mlx-vlm. The alternative, caching tables inside the model keyed by position ids, adds mutable state and invalidation rules for no gain over a value computed at the top of the forward.
- **Build after `position_ids` resolution.** `forward_with_sequence_id` still picks the row's MRoPE entry first; the tables are computed from that result, so per-sequence state semantics (mlx-vlm PR #1095) are untouched.
- **Removing the per-layer field removes a latent trap.** The batched decode path previously reached into `layers.first()` and carried an `expect` for the zero-layer case. Reading the model field drops both.
- **No new test, deliberately.** The change relocates where identical arrays are computed. Reverting it changes no observable output, so a test could not distinguish the two. Evidence is the byte-identical trace comparison. Existing native batched decode tests cover the MRoPE scatter path that now reads the model-level tables.

## 4. Verification

All on GB10 (sm_121, CUDA 13, release, `--features cuda`), base `163fcffe`.

- **Equivalence** (greedy `generate -n 64 --temp 0`, plus `logit_trace` top-8 logits, compared with `scripts/compare_logit_traces.py` and a max-abs-diff script): `qwen3-vl-4b-4bit` and `qwen3-vl-30b-a3b-4bit` (qwen3_vl_moe) give identical text and image outputs and max abs diff 0.0 on 256 text and 128 image positions, with 0 top-1 disagreements.
- **Decode speed** on `qwen3-vl-4b-4bit` (alternating before/after runs, medians): text prompt 64, 81.90 vs 80.62; text prompt 2048, 74.17 vs 72.55; image prompt 80 (6 runs), 67.27 vs 74.51. The text rows run untouched code, so their gap is host noise (other builds were running). After beat before in all six image pairs.
- `cargo test --profile test-fast --features cuda --lib models::qwen3_vl`: 22 passed. clippy `-D warnings`, fmt and the repository check scripts pass.
- **Earlier #1686 changes** (width-1 decode behind a 2048-token context, three arms: pre `bc627ed7`, fix `5946fa58`, head = this PR; pre and fix arms needed a throwaway `MLXCEL_TRACE_START_TOKEN` patch): no top-1 disagreement at any decided position (gap >= 2) on `qwen2.5-vl-3b-4bit` or `qwen3-vl-4b-4bit`. On `qwen3-vl-4b-4bit` the 0.125 delta (one bf16 ulp near a logit of 22) comes from `5946fa58`, and fix vs head is 0.0. The 0.27 on `qwen2.5-vl-3b-4bit` against head comes from unrelated intervening commits.

## 5. Open Items and Risks

- **Metal not run.** The M5 Max profile at 64 and 2048 prompt tokens on `qwen2.5-vl-3b-4bit` is deferred to #3546. The M5 Max curve in the doc is quoted from `5946fa58`, not re-measured here.
- **Speedup is CUDA-measured only.** On Metal the lazy graph may fuse or deduplicate some of the repeated table construction, so the gain there could be smaller. Unverified.
- **Text-only numbers are not evidence.** They sit in the PR as sanity checks and drifted downward within each arm.
- The 36-layer repeated build was only ever hit by image workloads, so the user-visible effect is limited to VLM image prompts and their decode.

## 6. Learning Points

- Anything computed from per-forward inputs and layer-independent config belongs at model level; per-layer ownership of a shared table is easy to miss because each call is individually cheap.
- When a change is a pure relocation of identical computation, byte-identical logit traces are stronger evidence than a unit test that cannot fail on revert.
- Benchmark rows that exercise untouched code are a noise estimate. Alternating arms and reversing order for part of the runs separates drift from effect.
