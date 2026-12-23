# Technical Report: PR #4034 - Keep the gated-delta decode state float32 on CUDA

**Date**: 2026-12-14
**Status**: Partial (open PR at the time of writing; refs #3961, which stays open for the position 746 item; Metal and ROCm not run)
**Languages**: Rust, C++ (MLX bridge), Markdown
**Risk Level**: Medium (CUDA greedy decode output changes for every family that uses the step)

## Executive Summary

The fused single-token gated-delta step returned a bf16 state on CUDA, because the CUDA dtype overlay types bf16 with float32 as bf16. Every decode step rounded long-memory heads. This PR casts every operand to float32 when the state or gate is float32, in both compiled closures and in the masked fallback. On the SenseNova-Loop-9B decode-shaped trace against the mlx-vlm reference, top-1 diffs fall from 182 to 109, decided disagreements from 1 / 2577 to 0 / 2577, and the perplexity delta from +0.818% to -0.011%. Decode throughput change is inside the null arm. The position 746 flip from #3961 is not root-caused, so the PR says `Refs` and the issue stays open.

---

## 1. Problem Statement

### 1.1 Background

PR #3945 made `compute_g` cast the softplus term to float32, which fixed the SenseNova outlier in CUDA chunked prefill. Its report left two items, filed as #3961: the decode state dtype on CUDA, and a new bf16 trace disagreement at position 746.

### 1.2 Existing Issues

- **bf16 decode state on CUDA**: `gated_delta_step` documents `new_state` as float32, but its fast path calls `fused_gated_delta_decode_step`, whose compiled closures combined the float32 state with bf16 `q`, `k` and `v` without a cast. Upstream MLX promotes bf16 with float32 to float32. The CUDA overlay (`overlays/cuda/mlx/dtype.cpp`) types it as bf16, so the returned state was bf16. A head with decay near 0.999 moves by less than one bf16 step (2^-8 relative), so each step rounded the state.
- **Failing dtype tests**: `gated_delta_step_output_shape_and_dtype` and `gated_delta_ops_single_token_output_shape` failed on CUDA on their state-dtype asserts, before and after #3945. The prefill trace cannot see this.
- **Position 746**: after #3945 the bf16 trace flipped at chunk 1, position 746 (NLL 0.0003 to 2.53). Unexplained.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Decode state rounding accumulates over long generations on long-memory heads | Medium | High on CUDA |
| float32 state costs decode throughput | Medium | Low (42 MiB extra per token, measured within noise) |
| Output change surprises users of the affected families | Low | Certain (greedy decode output changes on CUDA) |

---

## 2. Technical Review

### 2.1 Performance

The 42 gated-delta states of SenseNova-Loop-9B are 32 x 128 x 128 each, so float32 adds 42 MiB of state reads and 42 MiB of writes per token. Weights read per token are several GB even at 4-bit.

Decode throughput (`mlxcel-bench-decode`, 256 tokens, EOS ignored, temperature 0, `MLX_ENABLE_TF32=0`, GB10, kernel 7.0.0-1019-nvidia, driver 580.178.04). Arms are old, null (the old binary again) and new, order rotated each round. The host was loaded (load 2 to 14), so single runs scatter by up to 30%.

| Model | Rounds | old median (tok/s) | null median | new median | null vs old (paired median) | new vs old (paired median) |
|---|---|---|---|---|---|---|
| SenseNova-Loop-9B | 10 | 4.61 | 4.63 | 4.60 | +0.4% [-5.1, +31.9] | +0.3% [-25.1, +28.5] |
| SenseNova-Loop-9B-4bit | 10 | 6.71 | 6.98 | 6.89 | +1.0% [-11.2, +6.6] | +0.9% [-5.8, +9.4] |

The new arm sits inside the null arm's spread on both models, which is the adoption criterion from #3961.

### 2.2 Compatibility

- **Breaking changes**: none in API. CUDA greedy decode output changes for Qwen3.5 including SenseNova Loop, Qwen3Next, KimiLinear, KimiK3, BailingMoeV3, OlmoHybrid, Omoikane and Raon. Qwen4-Exp already ran float32.
- **Metal**: expected unchanged. MLX already promotes bf16 with float32 to float32 there and inserts the same casts. With no float32 operand nothing is cast. Not run.
- **ROCm**: expected unchanged. The ROCm build has no dtype overlay, so upstream promotion already gives float32. Not run.

### 2.3 Code Quality

- One new test, `gated_delta_decode_steps_track_the_float32_state_recurrence`. The existing precision test file was refactored to share a recurrence oracle and a relative L2 helper between the prefill and decode tests.
- Technical debt: decreased. The masked fallback and the fused path now return the same state dtype.

---

## 3. Technical Decisions

### 3.1 Adopt float32 decode state

**Context:** #3961 asks to adopt float32 unless decode loses more than the null arm's spread.

| Option | Pros | Cons |
|--------|------|------|
| Keep bf16 state on CUDA | No output change, no extra bandwidth | Rounds long-memory heads each step; state dtype differs from the documented contract and from Metal |
| **Chosen: cast operands to float32 when any is float32** | Matches upstream promotion; exact cast; closer to the reference | 42 MiB extra state traffic per token; greedy output changes on CUDA |

**Rationale:** the trace metrics improve and throughput stays inside the null arm.

**Trade-offs:** output changes for nine families on CUDA, accepted because the new output is closer to the reference.

### 3.2 Cast only when a float32 operand is present

`gated_delta_step_operands` returns the inputs unchanged when none is float32. Where MLX promotion already gives float32 the added casts are the ones MLX inserts, so the Metal and CPU graphs do not change.

---

## 4. Implementation Details

### 4.1 Key Code Changes

**File: `src/lib/mlxcel-core/cpp/mlx_cxx_bridge.cpp`.** New helper `gated_delta_step_operands` casts all operands to float32 if any is float32. Both compiled closures (scalar gate and per-dim gate) call it first.

**File: `src/models/gated_delta.rs`.** The masked fallback in `gated_delta_step` promotes the same way, using `PreciseOperands` and `to_float32(state)`, so the returned state dtype no longer depends on whether a mask is set. The doc comments on `gated_delta_step` and `PreciseOperands` describe the rule.

**File: `src/models/gated_delta_gate_precision_tests.rs`.** Adds the decode recurrence test and shared helpers.

### 4.2 Files

| File | Change |
|------|--------|
| `src/lib/mlxcel-core/cpp/mlx_cxx_bridge.cpp` | operand promotion helper, used by both compiled closures |
| `src/models/gated_delta.rs` | masked fallback promotion, doc comments |
| `src/models/gated_delta_gate_precision_tests.rs` | 512-step decode test, shared oracle helpers |

---

## 5. Learning Points

### 5.1 Overlay dtype rules change promotion

The CUDA overlay's bf16-with-float32 rule differs from upstream MLX. Code that relies on implicit promotion to keep a carried state float32 is correct on Metal and wrong on CUDA. Cast explicitly at the point where the state is produced.

### 5.2 Position 746: width of the forward decides the row

I swept the split point with a scratch probe (not committed) that scores row 2794 (position 746 of chunk 1) after context pieces of chosen widths. Findings:

- On current main the `2048 4 8 6144` trace has 0 / 3294 decided disagreements and scores the row at NLL 0.0038 with the same 2048 + 2048 split, so the flip no longer reproduces.
- Splits at 2048, 2049, 2050, 1985, 2113, 513 and 2753 score below 0.01. Splits at 1025 and 2561 (row as the last token) and 1537 (trace width) score 4.9 to 7.2. They land on the same alternative tokens (1584, 1767, 2310, 19524) that mlx-vlm's own single 4096-wide forward picks (NLL 7.06).
- Controlled pairs rule out the carried state. Split 1025 gives 0.0037 when 3071 tokens follow and 5.57 when 1770 follow. Split 2561 gives 0.0004 against 4.87. The first piece is identical within each pair, so the width of the forward holding the row decides it.
- Per-visit last-row hidden states, split vs single forward: relative L2 grows from 6e-4 to 3e-2 over visits 0 to 9, then jumps to 0.57 to 0.67 at visit 10 (layer 10, a gated-delta layer) in every split, including those that do not flip. Non-flipping splits re-converge (0.07 by visit 24); flipping ones end near 1.2. The #3945 probe found mlx-vlm's single and split runs diverging at the same visit.

Not done: the op at visit 10 that amplifies the difference is not named, and the commit that moved the row back between `eeeadb5bf` and main was not bisected. #3890 changed CUDA SDPA prefill in that window.

---

## 6. Further Learning

### Key Terms

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| gated-delta step | single-token recurrence `state = state * g + k * delta` | the op whose state dtype this PR fixes |
| dtype overlay | `overlays/cuda/mlx/dtype.cpp` promotion rules | source of the bf16 state |
| null arm | the old binary run again in the A/B | sets the noise floor for the throughput claim |

### Related PRs/Issues

- PR #3945: float32 gate in chunked prefill; its report sections 1.3, 2.3 and 8 list these follow-ups.
- Issue #3961: this work; stays open for position 746 and Metal.
- PR #3890: changed CUDA SDPA prefill in the window where the row moved.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 3 |
| Lines added | +233 |
| Lines deleted | -50 |
| Tests added | 1 (decode recurrence), plus refactored prefill test |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Bug fix | 2 | fused closures and masked fallback keep a float32 state |
| Tests | 1 | 512-step decode recurrence test |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `595508eab` | fix | keep the gated-delta decode state float32 on CUDA |

---

## 8. Follow-up Actions

### Required

- [ ] Root-cause position 746: name the amplifying op at visit 10 and bisect the commit that moved the row (#3961).
- [ ] Run Metal and confirm output is unchanged.
- [ ] Run ROCm and confirm the graph is unchanged.

### Monitoring Required

- CUDA greedy output of the nine affected families differs from before this PR; refresh any pinned expected outputs.

---

## Verification

Run on GB10 (CUDA, `--include-ignored --test-threads=1`).

**Decode-shaped trace.** `MLXCEL_TRACE_BATCH_ROWS=1 logit_trace MODEL corpus 2048 1 8 P` for P = 2048, 4096, 6144: 6144 width-one decode steps over rows 2048 to 8191, scored against the #3945 mlx-vlm `4a59281a` bf16 reference (corpus `fdca3e58d`), `MLX_ENABLE_TF32=0`.

| Arm | Top-1 diffs | Decided (gap >= 2) | Perplexity delta | Mean abs dNLL |
|---|---|---|---|---|
| bf16 state (before) | 182 / 6144 | 1 / 2577 (row 5585: NLL 11.4 vs 0.0) | +0.818% | 0.061 |
| f32 state (after) | 109 / 6144 | 0 / 2577 | -0.011% | 0.029 |

The prefill trace (`2048 4 8 6144`) is byte-identical before and after.

**New test.** `gated_delta_decode_steps_track_the_float32_state_recurrence` runs 512 decode steps on a long-memory head against an f64 recurrence. State relative L2 is 3.49e-2 on the old code (fails the 1e-2 bound) and 3.0e-3 on the new code.

**Existing tests.** `gated_delta_step_output_shape_and_dtype` and `gated_delta_ops_single_token_output_shape` fail on the old code and pass now.

**Gate filters** (each run separately): gated_delta 37, sensenova 37, qwen3_next 26, kimi_linear 25, olmo_hybrid 16, bailing_moe_v3 25, raon 75, omoikane 12, qwen4_exp::parity 22, recurrent_batch 3, prompt_cache::hybrid_ssm 23 and prompt_cache::state_snapshot 21 pass. qwen3_5 passes 94 of 95 and kimi_k3 120 of 121. The two failures fail the same way on the old binary: `long_probe_draw_sees_the_verify_rope_hazard_and_passes_with_the_fix` (also listed in the #3945 report) and `kimi_k3_tower_real_weights` (checkpoint missing on this host).

**Static checks.** clippy `-D warnings` (lib and tests), `cargo fmt --check`, `check_used_by.py` and `check_cross_repo_refs.py` pass. `check_env_var_docs.py` fails on `MLXCEL_KV_SCATTER_FP8_ENCODE` and `MLXCEL_SDPA`, which are already on main and outside this diff.

Metal and ROCm were not run.

### Orchestrator gate

Orchestrator gate on GB10 at 819bc1947 (main merged in), `MLX_ENABLE_TF32=0`, `--include-ignored --test-threads=1`: CI scripts and `cargo fmt --check` pass, clippy clean. gated_delta 37, sensenova 37, qwen3_next 26, kimi_linear 25, olmo_hybrid 16, bailing_moe_v3 25, recurrent_batch 3, prompt_cache::hybrid_ssm 23 and prompt_cache::state_snapshot 21 pass. qwen3_5 100/101 and kimi_k3 120/121: the failures are `long_probe_draw_sees_the_verify_rope_hazard_and_passes_with_the_fix` (fails the same way on the old binary, listed in the #3945 report) and `kimi_k3_tower_real_weights` (checkpoint not on this host).

---

## Appendix

### C. References

- `TECHNICAL_REPORTS/0.10/3945-gated-delta-float32-gate-20261213.en.md`, sections 1.3, 2.3 and 8
- `src/lib/mlxcelverse/overlays/cuda/mlx/dtype.cpp`
