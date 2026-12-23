# Technical Report: PR #3906 - Validate SenseNova-Loop-9B 4-bit and unequal-length batched decode

**Date**: 2026-12-13
**Status**: Open draft at the time of writing (closes #3899)
**Languages**: Rust, Markdown
**Risk Level**: Low (two unit tests added, no runtime change)

## Executive Summary

PR #3866 added `sensenova_loop` and left two validation gaps: a quantized checkpoint, and rows of different prompt lengths sharing one native decode step. This PR closes both without changing runtime code. Two unit tests cover the `mlx_vlm.convert -q` weight layout and unequal-length batched decode, and a real 4-bit checkpoint was validated on GB10 against mlx-vlm. The 4-bit teacher-forced traces show 0/42 decided disagreements on the image and 3/3231 on text, inside the bf16 range from #3866 (0/47 and 2/3298). One text outlier and one prompt-cache flip on bf16 are recorded as follow-ups.

## 1. Problem Statement

### 1.1 Background

PR #3866 validated only the bf16 checkpoint and equal-length batched rows. Issue #3899 asks for a 4-bit checkpoint run and a batched decode with rows of different prompt lengths.

### 1.2 Existing Issues

- **No quantized arm.** The mHC router is refused when quantized, so the converted layout had to be shown to keep routers in float32 while the rest stays quantized.
- **No unequal-length batch.** The #3866 batched check used equal-length rows.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Quantized planes or routers mishandled by `prepare_text_weights` | High | Low |
| Unequal-length rows diverge from solo decode in the shared step | High | Low |

## 2. Technical Review

### 2.1 Security

No runtime change, so no new attack surface.

### 2.2 Performance

No throughput comparison was made. Load of the 4-bit checkpoint on GB10 took 2.4 s at 4.70 GB. On the server, two concurrent 96-token requests used 95 decode steps for 192 tokens, with `n_busy_slots_per_decode` 2.

### 2.3 Compatibility & Dependencies

- **Breaking changes**: none.
- **New dependencies**: none.
- **Model store (outside the repo)**: `~/models-101/mlx/SenseNova-Loop-9B-4bit` (5.6 GB, affine 4-bit, group 64), `manifest.tsv` row `vlm qwen3_5 6 101 sensenova_loop`, links rebuilt on both hosts.

### 2.4 Code Quality

The new tests live in `src/models/sensenova_loop_batch_tests.rs`, mounted as a submodule of `sensenova_loop_tests.rs` through `#[path]` so that file stops growing.

## 3. Technical Decisions

### 3.1 Validation only, no runtime change

**Context:** both gaps could hide a bug in the loader or the batched path.

**Rationale:** the tests and real-checkpoint traces found no disagreement outside the bf16 range, so no code change was warranted.

### 3.2 Pass criterion for the traces

**Rationale:** decided disagreements (top-2 logit gap of at least 2.0) must stay in the bf16 baseline's range from #3866, and far from the identity-plan arm (182/3298).

## 4. Implementation Details

### 4.1 Architecture Changes

None.

### 4.2 Key Code Changes

- `quantized_non_router_weights_load_beside_float32_routers`: `prepare_text_weights` on the `mlx_vlm.convert -q` layout keeps quantized planes as stored and casts bf16 routers to float32 value for value.
- `unequal_length_rows_prefilled_alone_decode_together_like_the_solo_rows`: prompts of length 5 and 9 prefilled alone on `tiny_model(true, true)`, then 3 batched decode steps, match the solo rows to 1e-5.
- `src/models/sensenova_loop_tests.rs`: 4 lines mounting the submodule.

### 4.3 Data Model Changes

None.

## 5. Learning Points

### 5.1 Quantization keeps the router in float32

**Concept:** the converter stores all 96 router tensors as F32 with no sidecars, so the quantized load path needs no router dequantization.

**Application:** the unit test pins that layout so a converter change shows up as a test failure.

### 5.2 A restored snapshot is only as good as its capture

**Concept:** a prefix snapshot captured while another row was active can differ from one captured alone.

**Application:** see Follow-up item 2.

## 6. Further Learning

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| Teacher-forced trace | per-position logits compared against a reference | the pass criterion |
| Decided position | top-2 logit gap of at least 2.0 | separates real errors from bf16 ties |

Related: issue #3899; PR #3866 and its report; issue #3217.

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 2 |
| Lines added | +145 |
| Lines deleted | 0 |
| Tests added | 2 |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Test | 2 | quantized sanitize, unequal-length batched decode |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `0d8cbe119` | test | cover SenseNova-Loop quantized sanitize and unequal-length decode |

## 8. Follow-up Actions

### Required
- [ ] None blocking.

### Monitoring Required
- Text trace outlier: one decided disagreement at chunk 3, position 853 (mlxcel log-likelihood off by 6.5, dNLL 6.5) was not investigated. The same target token scores equally at its 15 other positions.
- Prompt cache on bf16: a sequential request restored a 35-token prefix snapshot that was captured during a concurrent two-row run, and flipped one token at a 0.125-nat top-two gap. A snapshot captured by the request itself restores exactly. This is filed separately as a server prompt-cache follow-up.

### Future Improvements
- No-YaRN arm past 262,144 tokens: KV fits (about 15.5 GB at 270k) but the mlx-vlm reference needs 130 GB of bf16 logits, above GB10's 121 GB. A chunked-cache reference would be new tooling and hold the GPU lock for hours, so this was not run.
- A literal left-padded batch and video input remain out of scope.

## Appendix

### A. Test Results

`cargo test --profile test-fast --features cuda -p mlxcel --lib sensenova -- --test-threads=1`: 36 passed. Clippy `-D warnings` (lib and tests), `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py` and `check_cross_repo_refs.py` are clean.

### B. Real checkpoint validation

GB10, `--profile test-fast --features cuda`, `MLX_ENABLE_TF32=0` on both sides. Converted with mlx-vlm `4a59281a` (`mlx` 0.32.5) on the auto_map-stripped scratch copy.

| arm | top-1 | decided (gap >= 2.0) | perplexity |
|---|---|---|---|
| image, "Describe the image.", 274 tokens (ids identical; #3866 used 277) | 2 / 128 | 0 / 42 | +0.30% |
| text, `docs/benchmarks.md`, `2048 4 8 6144` | 487 / 8192 | 3 / 3231 | -0.16% |

Two decided text disagreements have gap 2.0 with the reference's choice at rank 2 or 3. The third is the outlier in Follow-up.

Server (`models/SenseNova-Loop-9B-4bit`, thinking off, temperature 0): an image reply (277 prompt tokens) and a text reply (23 prompt tokens) were coherent and correct. Prompts of 20 and 42 tokens, 96 tokens each, run concurrently then sequentially, gave identical output. On bf16 with `--no-prompt-cache` the same test was identical, also 95 steps at B=2.

### C. References

PR #3866 report `3866-sensenova-loop-9b-vlm-support-20261210`; mlx-vlm `4a59281a`.
