# Technical Report: PR #4055 - Fit the gemm_rows_cp ring in GB10 shared memory and log burst declines

**Date**: 2026-12-15
**Status**: Partial (open PR at the time of writing; closes #4036, whose #3960 re-measurement item stays with #3960; ROCm and Metal not run)
**Languages**: CUDA C++ (MLX overlay), Rust, Markdown
**Risk Level**: Medium (CUDA multi-row bf16/f16 matmul launch path on every sm_80+ device; output is unchanged by design)

## Executive Summary

Serving the Nemotron-H Super VL checkpoint on GB10 with the MTP drafter aborted the server on the second request with `cudaGraphAddKernelNode ... invalid argument`. The cause is `gemm_rows_cp`, a five-stage cp.async skinny GEMM added to the CUDA overlay by #3650, which needs 102400 bytes of dynamic plus 4096 bytes of static shared memory while GB10 allows 101376 per block; the `cudaFuncSetAttribute` result was ignored, so every launch failed. The launcher now picks the deepest ring that fits (4 stages on GB10, still 5 on sm_80/90/100), checks the attribute call per device and falls back to `gemv_mma_rows`. The second defect, a silent decline of the speculative burst under a shared KV budget, keeps its gate and now logs the first decline once per server.

---

## 1. Problem Statement

### 1.1 Background

#4036 was found during #3960. On `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (GB10, sm_121, no `--ctx-size`) the first speculative burst succeeded and the next request aborted the process. With `MLX_USE_CUDA_GRAPHS=0` the message became `cudaLaunchKernelExC ... invalid argument`, and with `MLXCEL_GEMV_ROWS=0` the abort moved to the startup MTP exactness probe. It reproduced on forced and adaptive servers. Classic decode worked.

### 1.2 Existing Issues

- **Shared memory overrun**: the root cause was found with a gdb `catch throw` on the live server, not by the bisect the issue suggested. The throw came from `mlxcel_gemv_mma_rows`, called from `Matmul::eval_gpu` during the drafter's accept step. The five-stage `gemm_rows_cp` ring needs 102400 B dynamic plus 4096 B static, 106496 B in total, against GB10's per-block opt-in limit of 101376 B. The `cudaFuncSetAttribute` return was discarded, so the request for the larger limit failed silently and every launch returned `invalid argument`. `git log -S gemm_rows_cp` names #3650.
- **Reach**: any bf16/f16 matmul of 2 to 8 rows with `K % 256 == 0` and `N % 32 == 0` on a device whose opt-in limit is below 106496 B (sm_86, sm_89, sm_120, sm_121). On the server the drafter accept step (2 to 4 tokens through dense projections) hits it. Under `MLXCEL_GEMV_ROWS=0` the verify block's M=4 projections hit it at the startup probe.
- **Silent decline**: with `--ctx-size` and auto `--parallel`, startup sets `kv_unified=true` and `try_speculative_burst` returns early when a shared KV budget is set, with no log line. Startup still logged "Speculative decoding active", so MTP silently never ran. This hid the crash from every run that passed `--ctx-size`.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Server abort on any 2 to 8 row bf16/f16 matmul with the aligned shapes on a 99 KiB-class device | High | High on GB10 |
| Burst declined silently, operator believes MTP is running | Medium | High with `--ctx-size` |
| Removing the burst gate lets burst KV exceed the shared budget | Medium | Not shown safe |

---

## 2. Technical Review

### 2.1 Performance

No throughput claim is made. The 4-stage ring is slower or equal to the 5-stage one on the parts that fit five (an earlier report measured c=8 server step 8.47 ms for 5 stages against 8.56 ms for 4), but on GB10 the alternative was a crash. The #3960 re-measurement rows (classic, null, forced, adaptive) stay with #3960.

### 2.2 Compatibility

- **Breaking changes**: none. Output is unchanged: the stage count sets how many K tiles are in flight, and each tile is still added in K order, so K-tile summation order does not depend on the depth.
- **sm_80, sm_90, sm_100**: still select 5 stages.
- **3-stage branch**: never selected on current sm_80+ parts and has not run.
- **ROCm and Metal**: untouched, not run.

### 2.3 Code Quality

- One new integration test failing first on unfixed code, plus three unit tests for the decline log and one structure-test update.
- Technical debt: decreased. An ignored CUDA return value is now checked and has a fallback.

---

## 3. Technical Decisions

### 3.1 Choose the ring depth from the device limit

**Context:** the ring depth was a compile-time constant of 5.

| Option | Pros | Cons |
|--------|------|------|
| Disable `gemm_rows_cp` on GB10 | Smallest change | Loses the cp.async path on a part that can run a 4-stage ring |
| **Chosen: deepest ring that fits (5/4/3), then `gemv_mma_rows`** | Same code on all devices; GB10 keeps the cp.async path | Adds a per-device query and cache |

**Rationale:** the limit is a device property, so the launcher reads `cudaDevAttrMaxSharedMemoryPerBlockOptin` once per device and compares it with dynamic plus static bytes for 5, 4 and 3 stages. If the query fails it assumes 48 KiB. The attribute call is checked per device and per stage count; on failure the error is cleared and the launcher falls through to `gemv_mma_rows`.

### 3.2 Keep the burst gate under a shared KV budget

**Context:** #4036 asks whether `kv_unified` should block the burst at all.

| Option | Pros | Cons |
|--------|------|------|
| Remove the gate | Burst runs with `--ctx-size` | The burst appends KV outside `shared_kv_live_tokens`, which counts only the active batch and the parked chunked prefill; safety not shown |
| **Chosen: keep the gate, log the first decline once per server** | No budget overrun risk; operator sees why | Speculative requests decode classically under a shared budget |

**Rationale:** the condition is a set budget, not `kv_unified` alone: without `--ctx-size` the log shows `kv_unified=true` and bursts still run. The line is emitted only for a request the burst would otherwise have taken, at INFO, and points at `--no-kv-unified`, which gives split per-slot windows where the burst runs. `docs/CONTINUOUS_BATCHING.md` documents it.

---

## 4. Implementation Details

### 4.1 Key Code Changes

**File: `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/gemms/gemv.cu`.** New `kCpStaticSmem`, `cp_stages(device)` and `cp_smem_attribute_set<T, S>(device)`, each cached per device behind a mutex. The launch site dispatches on the chosen stage count through a `launch_cp` lambda templated on `std::integral_constant<int, S>`, and only sets `done` when a launch was added.

```cpp
// Before
constexpr int S = 5;
static const bool attr = [&] { cudaFuncSetAttribute(kernel, ..., smem); return true; }();

// After
switch (mlxcel_gemv::cp_stages(dev)) { case 5: ...; case 4: ...; case 3: ...; default: break; }
// launched == false falls through to gemv_mma_rows
```

**File: `src/server/batch/scheduler/shared_budget.rs`.** New `shared_budget_declines_burst(budget, dispatch, seq, logged)` returns true whenever a budget is set and logs once through a new `shared_budget_burst_decline_logged` scheduler field (`mod.rs`, `config.rs`). `speculative_finalize.rs` calls it in place of the bare early return.

### 4.2 Files

| File | Change |
|------|--------|
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/gemms/gemv.cu` | stage selection, checked attribute, fallback |
| `src/server/batch/scheduler/shared_budget.rs` | decline helper and unit tests |
| `src/server/batch/scheduler/{mod,config,speculative_finalize,structure_tests}.rs` | flag field, call site, structure test |
| `tests/cuda_gemm_rows_cp_smem.rs` | regression test |
| `docs/CONTINUOUS_BATCHING.md` | documents the decline and `--no-kv-unified` |

---

## 5. Learning Points

### 5.1 Check `cudaFuncSetAttribute`

Dynamic shared memory above 48 KiB needs an opt-in through `cudaFuncSetAttribute`, and the opt-in limit differs by architecture (227 KiB on sm_90, 99 KiB on sm_86/89/120/121). Static shared memory counts against the same limit. Ignoring the return code turns a capacity problem into an `invalid argument` at launch, far from the cause, and under CUDA graphs the failure surfaces at `cudaGraphAddKernelNode`.

### 5.2 A catch-throw beat the bisect

The issue suspected #3650's paged FP8 KV scatter, which was wrong. A `catch throw` in gdb on the live server named the kernel launcher directly, and `git log -S` then named the commit.

Short 2-token replies do not reproduce the crash, which is why the first request after warmup passed. Why that first round avoided the failing launch was not traced.

---

## 6. Further Learning

### Key Terms

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `gemm_rows_cp` | cp.async ring GEMM for 2 to 8 rows | the kernel whose launch failed |
| opt-in shared memory | per-block dynamic limit above 48 KiB | 101376 B on GB10 |
| shared KV budget | `--kv-unified` with a bounded context | gates the speculative burst |

### Related PRs/Issues

- Issue #4036: this work.
- PR #3650: added `gemm_rows_cp`.
- Issue #3960 and PR #4035: where the crash was found; the re-measurement stays with #3960.
- PR #3964: its Nemotron replay used `--ctx-size 32768` and never ran the burst.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 8 |
| Lines added | +360 |
| Lines deleted | -27 |
| Tests added | 1 integration, 3 unit (decline log), 1 structure update |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Bug fix | 1 | ring depth chosen from the device limit, attribute checked, fallback |
| Observability | 1 | burst decline logged once per server |
| Tests | 2 | GB10 regression test, decline unit tests |
| Documentation | 1 | `docs/CONTINUOUS_BATCHING.md` |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `73d0649d2` | fix | fit the gemm_rows_cp ring in GB10 shared memory and log burst declines |

---

## 8. Follow-up Actions

### Required

- [ ] Re-measure the #3960 classic, null, forced and adaptive rows (next unit, tracked in #3960).
- [ ] Run the release-profile and `mlxcel-core` unit tests; neither was run for this PR.

### Future Improvements

- Account for burst KV in the shared budget so the gate can be removed.
- Run the 3-stage branch on a device that needs it, or delete it.
- ROCm and Metal were not touched or run.

---

## Verification

Run on GB10 (sm_121, CUDA graphs on, default env unless noted), checkpoint `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`.

**Regression test.** `tests/cuda_gemm_rows_cp_smem.rs` covers M=2..8, bf16 and f16, shapes reaching both kernels, against float32 per-row products. On the unfixed overlay it failed at M=2, K=256, N=32 with `cudaGraphAddKernelNode ... invalid argument`; it passes now.

**Live server, 16 chat requests of up to 256 tokens in a row, no `--ctx-size`.**

| Run | Completed | Aborts | Notes |
|-----|-----------|--------|-------|
| forced (`MLXCEL_ENABLE_MTP_B1=1`) | 16 / 16 | 0 | 17 burst finalizations; 13 of 16 multi-round, up to 77 rounds, 188 accepted drafts; the other 3 were a 3-token reply |
| adaptive | 16 / 16 | 0 | policy settled `enable` after 4 samples |

**Other runs.**

| Run | Result |
|-----|--------|
| `--ctx-size 8192` | decline line logged once, no burst |
| `--ctx-size 8192 --no-kv-unified` | `kv_unified=false`, burst runs (68 rounds) |
| `MLXCEL_GEMV_ROWS=0` | startup probe passes, 256-token burst completes |

**Tests.** GB10 lib filters `nemotron_h`, `mtp_block_verify`, `mtp_policy`, `mellum`, `mtp_b1`, `speculative_burst`, `speculative_exactness`, `scheduler_burst_snapshot` and `gemv_rows_direct_layouts` pass (test-fast profile, `--test-threads=1`). The decline unit tests (once across two requests; silent without a budget or burst-eligible dispatch) and the structure test pass. Clippy, fmt and the CI scripts pass.

Not run: release profile, `mlxcel-core` unit tests, the 3-stage path, ROCm, Metal.

### Orchestrator gate

Orchestrator gate on GB10 at 14fa0d561 (main merged in), `--profile test-fast --features cuda`, `--test-threads=1`: CI scripts, `cargo fmt --check` and clippy (`--lib --tests -D warnings`) pass. Integration tests `cuda_gemm_rows_cp_smem` 1, `gemv_rows_direct_layouts` 1 and `cuda_sdpa_determinism` 7 pass. Lib filters nemotron_h 118, mtp_block_verify 10, mtp_policy 68, mellum 34, mtp_b1 4, speculative_burst 76, speculative_exactness 28, scheduler_burst_snapshot 8, prompt_cache 436, server::batch::scheduler 415 and qwen3_5 79 pass with no abort. The wider filters were added because the ring change reaches every 2 to 8 row bf16/f16 matmul on GB10.

---

## Appendix

### C. References

- `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/gemms/gemv.cu`
- `docs/CONTINUOUS_BATCHING.md`, speculative burst section
