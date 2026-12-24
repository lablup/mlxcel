# Technical Report: PR #3945 - Keep the gated-delta decay gate float32 on CUDA

**Date**: 2026-12-13
**Status**: Needs Follow-up (open at the time of writing; closes #3931; measured on GB10 sm_121 only; Metal not run; one new bf16 trace disagreement at chunk 1, position 746 is unexplained; CUDA single-token decode still keeps the gated-delta state bf16)
**Languages**: Rust
**Risk Level**: Medium (CUDA numerics, and so greedy output, change for every `compute_g` caller: Qwen3Next, Qwen3.5 including SenseNova Loop, KimiLinear, KimiK3 without a lower bound, and OlmoHybrid)

## Executive Summary

PR #3906 left one outlier in the `SenseNova-Loop-9B-4bit` teacher-forced text trace: at chunk 3, position 853 (0-based chunk, absolute row 6997) mlxcel's log-likelihood was off by 6.5 nats from mlx-vlm. The cause is in `compute_g` (`src/models/gated_delta.rs`), which builds the gated-delta decay gate as the float32 `exp(A_log)` times the softplus of the bf16 `a + dt_bias`. Upstream MLX promotes that product to float32. mlxcel's CUDA dtype overlay (`src/lib/mlxcelverse/overlays/cuda/mlx/dtype.cpp`) types bf16 with f32 as bf16, so on CUDA the chunked prefill received a bf16 gate. Near 1 bf16 steps by 2^-8, so a long-memory decay of about 0.999 rounds to exactly 1.0 and the head stops decaying; the error compounds through the recurrence. The fix casts the softplus term to float32 before the multiply and folds the duplicate `compute_g_float32`, which already did this for Qwen4-Exp only, into `compute_g`. On GB10 the 4-bit trace went from 3/3231 to 0/3231 decided disagreements (row 6997 NLL 6.55 to 0.042) and the bf16 trace from 2/3294 to 1/3294 (perplexity delta +0.62% to +0.12%), both inside the #3866 baseline. Two new tests pin the float32 gate dtype and a 512-token prefill against an f64 recurrence; both fail on the previous code.

---

## 1. Problem Statement

### 1.1 Background
The Qwen3.5 family (including SenseNova Loop), Qwen3Next, KimiLinear, KimiK3, OlmoHybrid and Qwen4-Exp use gated-delta linear attention. Each token decays the per-head state by `g = exp(-exp(A_log) * softplus(a + dt_bias))` before the delta-rule update. Long-memory heads have `g` close to 1, so the gate's precision near 1 sets how fast those heads forget. On CUDA the chunked prefill runs the ops path, whose scan is float32, so the gate's dtype is the only point where bf16 rounding enters the decay.

The CUDA build carries a dtype overlay that makes bf16 with f32 promote to bf16 (issues #2087/#2093). Its contract is that code which needs float32 casts explicitly. `compute_g` relied on implicit promotion instead.

### 1.2 Existing Issues
- PR #3906 (#3899) reported 3/3231 decided disagreements (top-2 gap >= 2.0) for the 4-bit text arm. Two were near-ties; the third, at chunk 3 position 853, scored the target `lm` (after `` `bench_mlx ``) 6.5 nats worse than mlx-vlm while the same token scored normally at its 15 other positions.
- The #3866 bf16 run had 2/3298 and did not show this row.
- Issue #2739 had already found the same promotion gap for Qwen4-Exp and fixed it there only, by adding `compute_g_float32`. Every other caller kept the bf16 gate on CUDA.

### 1.3 Risk Assessment
| Risk | Severity | Description |
|------|----------|-------------|
| Greedy output changes on CUDA | Medium | Every `compute_g` caller except Qwen4-Exp gets a different gate on CUDA; outputs move toward the float32 reference but are not byte-identical to before |
| Metal behavior | Low | MLX already inserts the same cast on Metal, so the graph should be unchanged there; not run |
| New bf16 trace disagreement | Low | Chunk 1 position 746 flips in the bf16 trace where the reference itself is unstable; unexplained |
| Decode path | Medium (pre-existing) | CUDA single-token decode keeps the gated-delta state bf16 through the same overlay; not addressed here |

---

## 2. Technical Review

### 2.1 Localization
The investigation ruled out each candidate in turn, using the issue's reproduction (GB10, `--profile test-fast --features cuda`, `MLX_ENABLE_TF32=0`, mlx-vlm `4a59281a`, corpus `docs/benchmarks.md` at `fdca3e58d`, `logit_trace ... 2048 4 8 6144`):

| Question | Evidence | Conclusion |
|----------|----------|------------|
| Is "chunk 3" 0- or 1-based? | TSV | 0-based, absolute row 6997 |
| Quantization or model code? | bf16 checkpoint NLL at the row 0.00004 | Only the 4-bit arm shows it |
| Chunk split or state carry? | One 8192-wide mlxcel forward: NLL 7.38 | Not the chunk boundary |
| Quantized kernels? | Dense copy dequantized from the 4-bit weights: 3.97; float32 mlx-vlm on the same weights: 0.025 | Not the qmm kernels; the dequantized weights make the row bf16-sensitive |
| Which op? | Each op in layers 0 to 2 fed mlxcel's own inputs, compared with mlx-vlm bf16 | Only the gated-delta core diverges: 4.4%, 11.6%, 13.2% relative L2 from a float32 gate, against 0.2% for mlx-vlm bf16 |
| Is the gate the whole story? | Round the gate to bf16 inside mlx-vlm | Reproduces mlxcel's core output within 0.05 to 0.12% |

Against the float32 mlx-vlm reference, mlx-vlm bf16 is itself 0.2 to 5% off through visit 40 and 21 to 30% at visits 48 to 55, so the row is fragile in the reference too. Before the fix mlxcel was 1.6 times mlx-vlm bf16's distance at visit 0, 2.6 times at visit 1 and 6 to 12 times mid-stack; after it, mlxcel is at parity with mlx-vlm bf16. The 4-bit arm flipped and the bf16 arm did not, which fits a row that the dequantized weights leave closer to the decision boundary.

### 2.2 Why bf16 near 1 is the failure mode
bf16 has an 8-bit significand, so in `[0.5, 1)` its spacing is 2^-8 (about 0.0039), and values within half a step of 1 round to 1.0. A head with `exp(A_log) * softplus(...)` around 0.001 has `g` about 0.999, which rounds to 1.0: the state never decays for that head, and a context-length-dependent error builds up row after row. Ordinary heads (decay well below 1) lose only relative precision and stay close. This is why the error is concentrated in long contexts and late rows.

### 2.3 Trace results
GB10, `MLX_ENABLE_TF32=0`, mlx-vlm `4a59281a`, corpus at `fdca3e58d`, `2048 4 8 6144`:

| Arm | Decided | Top-1 differences | Perplexity delta | Mean abs dNLL | Row 6997 NLL |
|-----|---------|-------------------|------------------|---------------|--------------|
| 4-bit before | 3 / 3231 | 487 | -0.16% | 0.113 | 6.55 |
| 4-bit after | 0 / 3231 | 168 | -0.12% | 0.036 | 0.042 |
| bf16 before | 2 / 3294 | 418 | +0.62% | 0.097 | 0.00004 |
| bf16 after | 1 / 3294 | 143 | +0.12% | 0.032 | 0.00003 |

The #3866 bf16 baseline was 2 / 3298, +0.41%, 0.0953; both arms are inside it. Top-1 differences fall by roughly two thirds in both arms, which is consistent with a systematic error removed rather than one row patched.

One bf16 decided disagreement is new: chunk 1, position 746 (NLL 0.0003 before, 2.53 after, reference gap 7.9). The reference is unstable there: mlx-vlm bf16 gives 7.06 with one 4096-wide forward and 0.003 with the 8192-wide one, and float32 gives 0.005. One 4096-wide mlxcel forward gives 0.002, so the flip appears only with mlxcel's 2048 + 2048 split. mlx-vlm's own split run gives 0.005, so the row is not cleared and is listed under Follow-up.

### 2.4 Compatibility & Dependencies
- Affected on CUDA: Qwen3Next, Qwen3.5 (including SenseNova Loop), KimiLinear, KimiK3 without a lower bound, and OlmoHybrid (the latter two through `compute_g_lower_bounded` with `lower_bound = None`).
- Qwen4-Exp: unchanged, since `compute_g_float32` had the same body as the new `compute_g`.
- Metal: expected unchanged because MLX already promotes the product to float32; not run. The Metal gated-delta kernel stores the gate in the activation dtype by design, which this PR does not touch.
- No API, config, or environment variable changes.

### 2.5 Code Quality
- The fix is a single `astype` on the softplus term plus removal of the duplicate function, so there is one gate implementation for all policies.
- The doc comment on `compute_g` now states why the cast exists, names the overlay file and the #2087/#2093 contract, and lists every caller (the second commit adds OlmoHybrid, which `check_used_by.py` tracks).
- Both new tests compare against host-side f64 arithmetic, not against another device path, so they cannot pass by sharing the same rounding.

---

## 3. Technical Decisions

### 3.1 Cast explicitly in `compute_g` rather than change the overlay
**Context:** The overlay deliberately makes bf16 with f32 promote to bf16 on CUDA, and the #2087/#2093 contract puts the burden on code that needs float32.

**Alternatives considered:**
1. Revert the overlay rule for this op class.
   - Pros: matches upstream promotion everywhere.
   - Cons: changes every mixed-dtype op on CUDA, far beyond this bug.
2. Cast the softplus term in `compute_g` (chosen).
   - Pros: one line, exact, matches what MLX does on Metal.
   - Cons: other mixed-dtype sites can hide the same gap (see the decode follow-up).

**Rationale:** The fix follows the existing contract and scopes the numeric change to the gate.

### 3.2 Fold `compute_g_float32` into `compute_g`
**Context:** #2739 added `compute_g_float32` for Qwen4-Exp and left the others on the old body, so two functions computed the same quantity with different dtypes on CUDA.

**Rationale:** With the cast in `compute_g`, the two bodies are identical. Keeping one removes a per-model choice that had no reason to differ and keeps Qwen4-Exp bit-identical.

**Trade-off:** Five families change CUDA output in one PR rather than opting in one at a time.

### 3.3 Test against an f64 recurrence, not a device path
**Context:** A device-vs-device comparison could share the overlay's rounding.

**Rationale:** The prefill test rounds the inputs to bf16 on the device, reads the rounded values back, and runs the sequential delta rule in f64. With a long-memory head (decay about 0.999) and an ordinary head, the old gate is 3.25e-2 relative L2 from the oracle and the new one 3.6e-3 (the bf16 output rounding); the bound is 1e-2. The test returns early where the Metal kernel is available, since that kernel stores the gate in the activation dtype by design.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
compute_g:          sp = softplus(a + dt_bias)            # bf16
                    g  = exp(-exp(f32(A_log)) * sp)       # bf16 on CUDA (overlay), f32 on Metal
compute_g_float32:  same with f32(sp)                     # Qwen4-Exp only

[After]
compute_g:          sp = f32(softplus(a + dt_bias))
                    g  = exp(-exp(f32(A_log)) * sp)       # f32 on every backend
gated_delta_update_precise -> compute_g
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/models/gated_delta.rs` | `compute_g` casts the softplus term to float32; `compute_g_float32` removed and `gated_delta_update_precise` calls `compute_g`; doc comment explains the overlay and the 2^-8 step, and lists OlmoHybrid as a caller; registers the new test module |
| `src/models/gated_delta_gate_precision_tests.rs` (new) | `compute_g_keeps_a_float32_gate_for_bf16_activations` (dtype plus value check within 2e-6 of an f64 oracle) and `gated_delta_prefill_tracks_the_float32_gate_recurrence` (512 tokens, 2 heads, relative L2 bound 1e-2) |

### 4.3 Data Model Changes
None.

---

## 5. Learning Points

### 5.1 A local dtype overlay makes implicit promotion a bug class
**Concept:** When a build changes the promotion table, code that relied on upstream promotion is silently wrong on that build only.

**Application in this PR:** `compute_g` was correct on Metal and against the Python reference, and wrong on CUDA. The same gap had been found and fixed for one model (#2739) without auditing the shared function. Every mixed-dtype product that needs float32 on CUDA must cast explicitly.

### 5.2 Precision near 1 matters more than average precision
**Concept:** For a multiplicative decay applied thousands of times, the absolute spacing near 1 decides the effective memory length.

**Application in this PR:** bf16's 2^-8 step near 1 turns a 0.999 decay into no decay. Average relative error on the gate looks small; the compounded effect on long-memory heads is 4 to 13% at the core output.

### 5.3 Localize by elimination, then reproduce the bug in the reference
**Concept:** A suspected cause is confirmed when injecting it into the reference reproduces the symptom.

**Application in this PR:** Each candidate (chunk split, quantized kernels, per-op parity) was removed with one measurement, and rounding the gate to bf16 inside mlx-vlm reproduced mlxcel's core output within 0.12%, which ties the divergence to the gate rather than to correlation.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `compute_g` | Gated-delta decay gate `exp(-exp(A_log) * softplus(a + dt_bias))` | The fixed function |
| CUDA dtype overlay | `overlays/cuda/mlx/dtype.cpp`: bf16 with f32 gives bf16 | Source of the bf16 gate |
| Decided disagreement | Trace row where top-1 differs and the top-2 gap is >= 2.0 | Acceptance metric from #3866 |
| `gated_delta_update_precise` | Qwen4-Exp's precise policy | Now uses `compute_g` |
| `MLX_ENABLE_TF32=0` | Disables TF32 matmul | Required for the trace comparisons |

### Related PRs/Issues
- Issue #3931: this work.
- PR #3906 (#3899): SenseNova Loop quantized validation that reported the outlier.
- Issue #3866: bf16 SenseNova Loop trace baseline.
- Issues #2087/#2093: the CUDA dtype overlay and its explicit-cast contract.
- Issue #2739: the same promotion gap fixed for Qwen4-Exp only.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 2 |
| Lines added | +189 |
| Lines deleted | -28 |
| Tests added | 2 (`compute_g_keeps_a_float32_gate_for_bf16_activations`, `gated_delta_prefill_tracks_the_float32_gate_recurrence`) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Bug fix | 1 | Float32 decay gate on CUDA |
| Refactor | 1 | `compute_g_float32` folded into `compute_g` |
| Tests | 2 | Gate dtype and value; prefill vs f64 recurrence |
| Documentation | 1 | `compute_g` doc comment and caller list |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `c2c9ad2b5` | fix | keep the gated-delta decay gate float32 on CUDA |
| `c2e113edf` | update | list OlmoHybrid as a compute_g caller |

The branch also carries a merge of main (`fe7942c64`), not described here.

---

## 8. Follow-up Actions

### Required
- [ ] CUDA single-token decode keeps the gated-delta state bf16 through the same overlay; `gated_delta_step_output_shape_and_dtype` and `gated_delta_ops_single_token_output_shape` fail on CUDA before and after this PR for that reason. The prefill trace cannot see it.
- [ ] Explain the new bf16 disagreement at chunk 1, position 746 under mlxcel's 2048 + 2048 split (mlx-vlm's split run gives 0.005 there).
- [ ] Run the trace and the new tests on Metal to confirm the graph is unchanged there.

### Monitoring Required
- Greedy output on CUDA changes for Qwen3Next, Qwen3.5, SenseNova Loop, KimiLinear, KimiK3 and OlmoHybrid; downstream golden outputs or byte-exact comparisons recorded before this PR need refreshing.

### Future Improvements
- Audit other mixed bf16/f32 products on CUDA paths that rely on implicit promotion.
- Measure prefill throughput for the affected families; the extra cast is not expected to matter but was not measured.

---

## Appendix

### A. Test Results
- From the PR body, on GB10 with `--include-ignored --test-threads=1`: the 2 new `gate_precision` tests fail on the previous `compute_g` (gate dtype bf16; prefill 3.25e-2) and pass after (3.6e-3). `models::gated_delta` 26/28, `models::qwen3_5` 79/80, and all of `kimi_k3` 36, `sensenova` 36, `qwen3_next` 20, `kimi_linear` 23, `qwen4_exp::parity` 22, `olmo_hybrid` 15, `bailing_moe_v3` 24, `raon` 65 pass. The three failures (`gated_delta_step_output_shape_and_dtype`, `gated_delta_ops_single_token_output_shape`, `long_probe_draw_sees_the_verify_rope_hazard_and_passes_with_the_fix`) reproduce identically on the previous code.
- `mlxcel-server` on `SenseNova-Loop-9B-4bit` (thinking off, temperature 0): image and text replies coherent; two concurrent requests identical to the same requests run sequentially.
- clippy `-D warnings` (lib and tests), `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py` clean.
- Orchestrator gate: passed on fe7942c64 (head merged with main; GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` clean; filters gate_precision 2, gated_delta 20, qwen3_5 62, qwen3_next 26, kimi_linear 25, kimi_k3 120, sensenova 36, qwen4_exp 284, olmo_hybrid 16, bailing_moe_v3 25, raon 75 passed (691 total), 0 failed, 36 ignored (the three ignored tests that fail under `--include-ignored` fail the same way before this change, per the implementer); contract checks and `cargo fmt --check` green

### B. Performance Benchmarks
Not measured. The change adds one elementwise cast per gated-delta layer call.

### C. References
- Issue #3931, the PR body of #3945, and the #3906 report (`TECHNICAL_REPORTS/0.10/3906-sensenova-loop-quantized-batched-validation-20261213.en.md`).
