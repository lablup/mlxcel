# Technical Report: PR #4058 - Record the Nano Omni MTP re-measurement and the 255/256 cause

**Date**: 2026-12-15
**Status**: Partial (open PR at the time of writing; closes #3960; plain NemotronH arm unmeasured; Metal, ROCm and CUDA parts other than sm_121 not run)
**Languages**: Markdown
**Risk Level**: Low (documentation only, no code change)

## Executive Summary

With the burst abort fixed in #4055, the two items of #3960 it blocked were run on GB10. A four-round interleaved measurement of classic, null, forced and adaptive servers on `NemotronHNanoOmniVLM` shows every forced round (23.0 to 26.3 tok/s) and every adaptive round above the null range (13.4 to 13.6 tok/s), so the wrapper arm stays in `mtp_verify_batches_weight_reads`. The positions 255/256 divergence is explained as a tie in the CUDA one-row decode attention, reproducible on a classic server alone, and no code change follows. The live hint-v5 re-profile under `MLXCEL_GEMV_ROWS=0` was confirmed.

---

## 1. Problem Statement

### 1.1 Background

#3960 asked for a re-measurement of the MTP default for the Nemotron-H family and an explanation of the adaptive-only divergence at positions 255 and 256 recorded in #3929. Both were blocked by the server abort found on the default path, fixed in #4055 (`gemm_rows_cp` shared-memory request above GB10's opt-in limit). This PR records the results in `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`. It adds 133 lines and changes no code.

### 1.2 Existing Issues

- **Default unverified**: the `NemotronHNanoOmniVLM` row in `mtp_verify_batches_weight_reads` rested on #3929 rows measured before the abort fix, and the default path could not be re-run.
- **Unexplained divergence**: #3929 tied a split at positions 255/256 to the adaptive profiling window. That attribution had not been tested against a classic-only server.
- **Hint v5 not seen live**: the persisted-verdict invalidation (re-profile when `verify_batches_weight_reads` changes) had only unit coverage.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Default MTP stays on for a model where it loses to classic | High | Low (measured gain 1.7 to 1.9x) |
| Operators read the 255/256 split as an MTP correctness bug | Medium | Medium before this record |
| Plain `NemotronH` keeps the default by inference only | Low | Present |

---

## 2. Technical Review

### 2.1 Performance

Setup: mlxcel `3291f33b0` (main after #4055), `test-fast --features cuda`, CUDA architecture 121 (`MLX_CUDA_ARCHITECTURES` unset), kernel 7.0.0-1019-nvidia, driver 580.178.04. Every server ran under `gpu-lock`, one at a time, with its own `MLXCEL_CACHE_DIR` so each adaptive server profiled. Code and prose prompts, 256 tokens, temperature 0, tok/s from `predicted_per_second`, no `--ctx-size` (startup reads `kv_unified=true` with no KV budget, where bursts still run; no decline line appeared). Arm order rotated per round.

`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, block 4, tok/s by round 1 to 4:

| Arm | Code | Prose | Burst rounds (code / prose) |
|---|---|---|---|
| Classic | 13.2, 13.6, 13.5, 13.5 | 13.4, 13.7, 13.5, 13.5 | none |
| Null (classic again) | -, 13.4, 13.4, 13.5 | -, 13.5, 13.6, 13.4 | none |
| Forced | 25.7, 26.3, 25.4, 25.9 | 23.0, 24.4, 24.2, 23.9 | 68 / 74 every round |
| Adaptive | 26.0, 25.2, 26.0, 26.2 | 24.5, 23.1, 23.4, 24.3 | 69, 68, 68, 68 / 74 |

Drafts accepted: 188 of 204 on code and 181 of 222 on prose for every forced and settled adaptive request. Every adaptive server reported `settled` / `enable` after 4 samples before the measured requests. The round 1 null server was lost to an edit of the measurement script while it ran; rounds 2 to 4 are complete. Host load at arm start fell from 11.8 (round 1, unrelated test process and runner job) to 1.6 to 4.9 in rounds 3 and 4; the runner's WebUI Activity gate took the GPU lock twice between arms and never overlapped one.

### 2.2 Compatibility

- **Breaking changes**: none, documentation only.
- **Measured**: sm_121 only. Metal, ROCm and other CUDA architectures not run.
- **Plain `NemotronH`**: no checkpoint on this host loads as `LoadedModel::NemotronH` with an MTP head, so that arm is unmeasured.

### 2.3 Code Quality

No code or tests changed. The PR ran clippy, fmt, `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py` and `check_technical_reports_layout.py`, plus lib filters `mtp_policy`, `speculative_burst`, `mtp_block_verify` and `nemotron_h` (test-fast, cuda, `--test-threads=1`).

---

## 3. Technical Decisions

### 3.1 Keep `NemotronHNanoOmniVLM` in `mtp_verify_batches_weight_reads`

**Context:** the arm decides whether the adaptive policy treats block verify as batching weight reads.

| Option | Pros | Cons |
|--------|------|------|
| Drop the wrapper arm | Conservative | Contradicted by every measured row |
| **Chosen: keep, no code change** | Slowest forced round (23.0) is above the fastest null round (13.6); all adaptive rounds too | Plain `NemotronH` rests on inference |

**Rationale:** the ranges do not touch on either prompt. The plain `NemotronH` arm runs the same `NemotronHModel` decoder and plan probe, so it keeps the default as an untested inference. A plain-pack checkpoint with `mtp.*` tensors would test it.

### 3.2 No code change for positions 255/256

**Context:** #3929 recorded adaptive servers diverging from classic at positions 255/256.

The profiling-window attribution did not hold. On this tree the code split sits at generated token 246 (prompt 22 tokens, 268 keys): text A has `**Base case**:`, text B has `**Base case:**`. Each row received the code prompt N times with `cache_prompt: false`:

| Server | Default attention | `MLXCEL_SDPA_DETERMINISTIC=1` |
|---|---|---|
| Classic, two servers, 8 requests each | A 9, B 7 (A on both first requests, then mixed) | B 4 of 4 |
| Forced, two servers, 8 each | B 16 of 16 | B 4 of 4 |
| Adaptive, two servers, 12 each | settled: B 16 of 16; profiling: B 7, A 1 | not run |
| First code request per sweep server | classic and null: A 7 of 7; forced: B 4 of 4; adaptive: B 3, A 1 | |

A classic server alone alternates between A and B on the same request, so the burst and the profiling window are not required. Across every server in the record a fresh classic server's first request returned A 10 of 10, while forced and settled adaptive requests returned B in 41 of 42 (the exception is the round 1 adaptive server, 187 of 205 drafts accepted) and profiling requests in 8 of 9. The classic text from the blocked #3960 round 1 (PR #4035 tree) is A, so the texts did not change; which arm lands on which did.

Token 246 is an exact tie at the reported resolution: with `n_probs: 5` on a deterministic classic server, `:**` and `**:` are both at log-probability -1.0. The prose split (generated token 255) was not probed this way, because the deterministic prose text already departs earlier at another near-tie.

`MLXCEL_SDPA_PLAN_DEBUG=1` shows that after prefill (`q=1x32x128x128`, `causal=1`) every cuDNN-routed attention call is the one-row decode SDPA (`q=1x32x1x128`, `decode=1`), on the classic path and inside burst verify alike. From 257 keys (`k_extent=512`) the plan uses engine `eng8_k40=0_k41=2_k24=2_k38=1_k27=0`, the stream-K engine of #2128, whose summation order varies between calls. `MLXCEL_SDPA_DETERMINISTIC=1 MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1` (no stream-K, still cuDNN) stopped the alternation (B on requests 2 to 8) but the first request still returned A. The switch alone, which moves decode to `sdpa_vector`, removed both.

**Rationale:** the divergence is default CUDA one-row decode attention past 256 keys deciding an exact logit tie, as already recorded for Mellum (#2128). Temperature-0 output is reproducible only with `MLXCEL_SDPA_DETERMINISTIC=1`. Stream-K does not account for all of it: why a fresh classic server's first request and the burst usually land on opposite sides of the tie was not isolated, and is a candidate follow-up.

**Trade-offs:** no fix means default-attention temperature-0 output can differ between requests past 256 keys; the deterministic switch is the documented way out at a decode cost.

### 3.3 Hint v5 confirmed live

A settled adaptive cache directory (round 1, `enable` earned on the batched plan) restarted twice. Default environment: log reads `adaptive MTP policy: loaded persisted verdict Enable`, policy stays `settled`, request bursts (68 rounds). With `MLXCEL_GEMV_ROWS=0`: the probe proves the per-row plan, the log reads `ignoring persisted verdict Enable ... it was settled with verify_batches_weight_reads=true, now false; re-profiling`, and the endpoint reports `profiling` with one sample after the first request (13.1 tok/s, burst during the window).

---

## 4. Implementation Details

### 4.1 Key Changes

**File: `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`.** Three sections appended: "Re-measurement after the burst fix (issue #4036)", "Positions 255 and 256" and "Hint v5 on a real server". A cross-reference was added to the earlier profiling-window paragraph, noting the attribution did not hold.

### 4.2 Files

| File | Change |
|------|--------|
| `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md` | +133 lines |

---

## 5. Learning Points

### 5.1 A null arm and a classic-only repeat

Rotating arm order and repeating the classic arm as a null server is what showed the 255/256 split was not specific to the burst. Without the classic-only repeats the adaptive-only reading looked sound.

### 5.2 Exact ties amplify last-bit differences

At temperature 0 an exact logit tie is decided by the last bit of the attention output. Any kernel whose reduction order varies between calls (stream-K) can flip it, so "output differs between arms" is not evidence of a burst correctness bug until a classic-only server is checked.

---

## 6. Further Learning

### Key Terms

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `mtp_verify_batches_weight_reads` | model match that tells the policy block verify batches weight reads | the arm kept for `NemotronHNanoOmniVLM` |
| `MLXCEL_SDPA_DETERMINISTIC` | switch moving decode to `sdpa_vector` | removes the alternation and the first-request skew |
| `MLXCEL_SDPA_PLAN_DEBUG` | prints cuDNN SDPA plans | showed the stream-K engine from 257 keys |
| stream-K engine | cuDNN decode engine of #2128 with call-varying summation order | one source of the alternation |

### Related PRs/Issues

- Issue #3960: this work.
- PR #4055 (issue #4036): fixed the burst abort that blocked the re-measurement.
- #3929: the original rows and the profiling-window attribution.
- #2128: stream-K decode engine and the Mellum tie record.
- PR #4035: the tree of the blocked round 1.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 1 |
| Lines added | +133 |
| Lines deleted | 0 |
| Tests added | 0 |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Documentation | 1 | re-measurement table, 255/256 record, hint v5 check |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `db0efee93` | docs | record the Nano Omni MTP re-measurement and the 255/256 cause |
| `89807f1f1` | docs | scope the 255/256 explanation to what the traces show |

---

## 8. Follow-up Actions

### Required

- [ ] Measure the plain `NemotronH` arm when a plain-pack checkpoint with `mtp.*` tensors is available.

### Future Improvements

- Isolate why a fresh classic server's first request and the burst usually land on opposite sides of the tie at token 246.
- Prose token 255 was not probed with `n_probs`.
- Metal, ROCm and other CUDA architectures were not measured.

---

## Verification

15 sweep servers, 13 diagnostic servers and 2 hint restarts on GB10 (sm_121), all under `gpu-lock`. Not run: Metal, ROCm, CUDA parts other than sm_121.

### Orchestrator gate

On 0c45ac6a9 (main 965ba17a4 merged in), `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py` and `check_technical_reports_layout.py` pass. The PR touches only one doc, so the unit's lib filters on main 3291f33b0 stand: mtp_policy 68, speculative_burst 76, mtp_block_verify 10 and nemotron_h 118 passed (test-fast, cuda, `--test-threads=1`, gpu-lock). Main moved only by #4050 (server tool-call parsing), which this doc does not depend on. Not run: Metal, ROCm, CUDA parts other than sm_121.

---

## Appendix

### C. References

- `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`
