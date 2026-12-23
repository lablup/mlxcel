# Technical Report: PR #4035 - Scope the Nemotron-H B=1 MTP default to the measured plan

**Date**: 2026-12-14
**Status**: Partial (open PR at the time of writing; refs #3960, which stays open; the re-measurement and the positions 255/256 root cause are not done)
**Languages**: Rust, Markdown
**Risk Level**: Low (narrows a default and adds a hint field; no kernel or numeric change)

## Executive Summary

PR #3936 turned the server B=1 MTP burst on by default for Nemotron-H on CUDA. This PR narrows that default to the one verify plan that was measured, `BATCHED`, and makes a persisted adaptive `enable` depend on that plan, so it can no longer outlive `MLXCEL_GEMV_ROWS=0` or `MLXCEL_MTP_VERIFY_BLOCK=0`. Three of the five acceptance items of #3960 are done. The Nano Omni re-measurement and the positions 255/256 root cause are not, because a server abort on current main blocks any burst measurement. The issue stays open.

---

## 1. Problem Statement

### 1.1 Background

The #3936 default keys on `NemotronHModel::mtp_verify_batches_weight_reads`. It was measured on GB10 with the `BATCHED` verify plan only. Issue #3960 lists three gaps on that path.

### 1.2 Existing Issues

- **Default wider than measured**: `BlockVerifyPlan::batches_weight_reads()` is true for `ROW_ROUTER` and `ROW_ROPE` as well as `BATCHED`. Those two rungs batch the projections and the LM head but were never measured.
- **Persisted enable outlives kill switches**: `MtpPolicy::from_parts` restored `Settled` from the stored hint, and only afterwards did the scheduler call `with_verify_batches_weight_reads`. The hint carried no plan, so under `MLXCEL_GEMV_ROWS=0` a saved v4 `enable` kept the burst on the slower per-row plan.
- **Unexplained divergence**: without `MLXCEL_SDPA_DETERMINISTIC=1`, servers that ran the adaptive profiling window differ from classic at positions 255 and 256 of the Nemotron code prompt.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Burst stays on a per-row plan that is slower than classic | Medium (throughput loss, no wrong output) | Low (needs a saved enable plus a kill switch) |
| `ROW_ROUTER` or `ROW_ROPE` hosts get a default nobody measured | Medium | Low |

---

## 2. Technical Review

### 2.1 Scope of the static default

`BlockVerifyWidths::runs_measured_batched_plan(width)` returns true only when `proven_plan(width) == Some(BlockVerifyPlan::BATCHED)`. `NemotronHModel::mtp_verify_batches_weight_reads` uses it, so `ROW_ROUTER` and `ROW_ROPE` now decline. `BlockVerifyPlan::batches_weight_reads()` is kept for tests and marked `cfg_attr(not(test), allow(dead_code))`.

### 2.2 Hint v5

`PolicyHint` gains `verify_batches_weight_reads`, and `HINT_VERSION` goes from 4 to 5. The value is passed into `MtpPolicy::initialize` and `from_parts` and the stored hint is filtered on it before the state is chosen. A hint settled under a different value is ignored with an info log and the pairing re-profiles. A forced policy (`force` set) skips the filter and the log. Every v4 hint is ignored once, since it has no plan.

The builder `with_verify_batches_weight_reads` is removed. It ran after hint restore, which is the ordering that let a saved enable outlive a kill switch, and removing it keeps that ordering from coming back.

### 2.3 Switch scope

`MLXCEL_ENABLE_MTP_B1=0` is still the only switch that always keeps the burst off, because a re-profile runs the burst for its window. `docs/environment-variables.md` and `docs/mtp-policy-api.md` say so. `scheduler/config.rs` and `scheduler/prefill.rs` pass the value into `initialize` at attach time, and `nemotron_h_mtp_probe.rs` and `speculative_burst.rs` comments were updated.

### 2.4 Compatibility

No public API change. One re-profile per existing pairing after upgrade. No new dependencies.

---

## 3. Technical Decisions

### 3.1 Record the plan in the hint

| Option | Pros | Cons |
|--------|------|------|
| Keep v4 and re-check the plan after restore | No format change | Needs a second reset path; ordering stays fragile |
| **Chosen: record the plan in the hint, filter before restore** | One rule; a hint can only be reused under the plan it was earned on | Every v4 hint re-profiles once |

**Rationale:** The bug was an ordering bug. Passing the value in before the hint is read removes the ordering dependency.

### 3.2 Keep both Nemotron-H arms

**Context:** The issue assumes the #3936 rows came from the plain text pack. They came from `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, which loads as `NemotronHNanoOmniVLM`. So the wrapper arm is the measured one, and the plain `NemotronH` arm is the unmeasured one. No plain checkpoint with an MTP head exists on this host.

**Decision:** Keep both arms in the match. Removing the wrapper arm, as the issue's rule would have done on a failed measurement, would drop the only measured arm. The measurement itself is blocked (section 8).

---

## 4. Implementation Details

### 4.1 Flow

```
[Before]
from_parts: load hint -> restore Settled -> scheduler sets verify_batches_weight_reads
default-on if proven plan batches weight reads (BATCHED, ROW_ROUTER, ROW_ROPE)

[After]
scheduler passes verify_batches_weight_reads -> initialize/from_parts
from_parts: load hint -> drop if recorded value differs -> restore or profile
default-on only if proven plan == BATCHED
```

### 4.2 Files

| File | Change |
|------|--------|
| `src/models/mtp_block_verify.rs` | `runs_measured_batched_plan`, doc comments |
| `src/models/nemotron_h_mtp_probe.rs` | uses the new predicate |
| `src/server/batch/mtp_policy.rs` | hint v5, field, filter before restore, builder removed |
| `src/server/batch/speculative_burst.rs` | comments and predicate wiring |
| `src/server/batch/scheduler/config.rs`, `prefill.rs` | pass the value into `initialize` |
| `src/models/mtp_block_verify_tests.rs`, `src/server/batch/mtp_policy_tests.rs`, `src/server/batch/scheduler_burst_snapshot_tests.rs` | tests |
| `docs/environment-variables.md`, `docs/mtp-policy-api.md` | switch scope |
| `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md` | record of the blocked re-measurement |

---

## 5. Learning Points

### 5.1 Persisted verdicts need their inputs

A cached verdict is only valid for the inputs it was computed under. Here the static-default input (the verify plan) was left out of the key, so an environment change could not invalidate it. Record every input the verdict depends on, and apply the check before the state is restored.

### 5.2 Check which arm a measurement covered

The issue's premise was backwards: the measured checkpoint hit the wrapper arm, not the plain one. Reading the model-type routing of the measured checkpoint changed the right fix from "maybe remove the wrapper arm" to "keep both and record the gap".

---

## 6. Further Learning

### Related PRs/Issues

- PR #3936 / issue #3929: the B=1 MTP default for Nemotron-H.
- Issue #3960: this work. The PR uses `Refs`, so the issue stays open.
- #2128, #3898: cuDNN decode SDPA order dependence past 256 keys.
- #3650: first suspect for the burst abort; not bisected.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 12 |
| Lines added | +301 |
| Lines deleted | -63 |
| Tests added | 3 (`only_the_batched_plan_runs_the_measured_b1_default`, `enable_earned_with_batched_verify_is_not_reused_without_it`, `v4_hint_without_a_plan_is_ignored`) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Bug fix | 2 | BATCHED-only default, plan-keyed hint |
| Tests | 3 | see above |
| Documentation | 3 | env vars, policy API, benchmark record |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `a7518ebb2` | fix | scope the Nemotron-H B=1 MTP default to the measured plan |
| `e6c5706d5` | docs | describe the BATCHED-only Nemotron-H default in code comments |
| `a349b6943` | docs | record the #3960 default scope and the blocked Nemotron re-measurement |

---

## 8. Follow-up Actions

### Required

- [ ] **Re-measure the Nano Omni arm.** Not done. With `--ctx-size` and auto `--parallel` the server enables `kv_unified`, and `try_speculative_burst` returns silently, so no burst runs. Without `--ctx-size` the burst runs once and the next request aborts with `cudaGraphAddKernelNode ... invalid argument` (`cudaLaunchKernelExC ... invalid argument` with `MLX_USE_CUDA_GRAPHS=0`). It reproduces on forced and adaptive servers with several env variants, and `MLXCEL_GEMV_ROWS=0` aborts in the startup exactness probe. The cause was not bisected. Classic servers are unaffected. The null-arm numbers recorded before the block (round 1, code/prose): classic 13.57/13.53 tok/s, null 13.64/13.67 tok/s.
- [ ] **Positions 255/256.** Not root-caused, and not reproducible while the burst aborts. One plausible but undemonstrated mechanism: past 256 keys the CUDA decode SDPA uses a cuDNN engine whose summation order varies (#2128, #3898), which would fit the difference disappearing under `MLXCEL_SDPA_DETERMINISTIC=1`.
- [ ] **Live hint-v5 re-profile check** on a real server under `MLXCEL_GEMV_ROWS=0`. Not done, since the server aborts before it settles. Unit tests cover the logic.
- [ ] A plain `NemotronH` checkpoint with an MTP head, to measure the unmeasured arm.

---

## Verification

GB10, `--profile test-fast --features cuda`, under gpu-lock, `--test-threads=1`. Passing filters: mtp_policy 68, speculative_burst 76, mtp_block_verify 10, nemotron_h 118, mellum 34, mtp_b1 4, scheduler_burst_snapshot_tests 8, speculative_exactness 28. clippy `-D warnings` clean. No Metal, ROCm, or non-sm_121 CUDA run.

### Orchestrator gate

Orchestrator gate on GB10 at 75ce788d2 (main merged in), `--test-threads=1`: CI scripts and `cargo fmt --check` pass, clippy clean. mtp_policy 68, speculative_burst 76, mtp_block_verify 10, nemotron_h 118, mellum 34, mtp_b1 4, scheduler_burst_snapshot_tests 8 and speculative_exactness 28 pass. The live Nemotron re-measurement stays blocked by the burst crash filed as #4036.

---

## Appendix

### C. References

- `TECHNICAL_REPORTS/0.10/3936-nemotron-h-mtp-b1-default-20261213.en.md`, sections 1.3, 2.2, 2.4 and 8
- `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`
