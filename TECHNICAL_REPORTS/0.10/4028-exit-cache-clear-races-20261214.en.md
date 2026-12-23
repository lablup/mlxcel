# Technical Report: PR #4028 - Close the remaining exit-time cache-clear races on CUDA and ROCm

**Date**: 2026-12-14
**Status**: Needs Follow-up (open PR at the time of writing; closes #3962; the ROCm change is unbuilt and unverified)
**Languages**: Rust, C++ (CUDA and ROCm allocator overlays), Markdown
**Risk Level**: Low (test-only Rust changes; allocator exit-path changes guarded by an atomic flag and a bounded lock)

## Executive Summary

PR #3955 gated `CudaAllocator::clear_cache` so a cache clear racing process exit no longer aborts CUDA test runs, and left four follow-ups. This PR closes all four. Route-test `ModelProvider`s now wait (up to 5 s) for their worker-exit watcher on drop. The CUDA exit handler takes its gate with a 5 s `try_lock_for`, so a clear stuck in the runtime cannot hang exit. A comment lists what else the watcher reaches. `RocmAllocator::clear_cache` gets the same gate. The ROCm allocator change was not built or run: no ROCm host was available.

---

## 1. Problem Statement

### 1.1 Background

`observe_worker_exit` in `src/server/model_provider.rs` spawns a watcher that joins the worker thread and then calls `mlxcel_core::memory::clear_cache()`. PR #3955 made that call safe against exit on CUDA by registering an `atexit` handler that closes a gate and by making `clear_cache` return once the gate is closed.

### 1.2 Existing Issues

- **Route tests leak watcher threads**: `ModelProvider::drop` only sends the shutdown signal. Providers built by `recording_for_route_tests_inner`, `closed_worker_for_route_tests` and `scripted_streaming_for_route_tests_inner` left the watcher running into exit. The recorded abort came from `server::reasoning_echo::tests::route::prompt_cache_off_leaves_content_only_history_untouched` under `--lib prompt_cache`.
- **ROCm not examined**: `RocmAllocator::clear_cache` clears `buffer_cache_`, whose free path calls `hipFree` or `hipFreeAsync`, with no exit gate.
- **Gate covers `clear_cache` only**: nobody had listed what else a detached watcher can reach during exit.
- **Exit can hang**: `close_exit_gate` blocked on a `std::mutex` while a clear sat in `cudaStreamSynchronize`, so a hung stream hung exit.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Test binary aborts at exit with "driver shutting down" | Medium (flaky CI and local runs) | Medium |
| Process hangs at exit on a stuck stream | Medium | Low |
| ROCm crash inside the HIP runtime at exit | Medium | Unknown (never observed or tested) |

---

## 2. Technical Review

### 2.1 Test-provider watchers

A `#[cfg(test)]` field `wait_for_watcher_on_drop` on `ModelProvider` is set by the recording, closed-worker and scripted route-test providers. When set, `Drop` calls `WorkerExitObserver::wait_timeout(TEST_DROP_WATCHER_TIMEOUT)` (5 s) after sending the shutdown signal and prints a line naming the provider if the wait times out. Production `Drop` is unchanged, because the field does not exist outside test builds. `slow_to_start_worker_for_tests` and the hand-rolled providers in `model_provider_tests.rs` keep the old behavior (flag false), since they intentionally outlive or never start a worker.

### 2.2 Bounded exit gate (CUDA)

`exit_gate_mutex()` is now a leaked `std::timed_mutex`. `close_exit_gate` uses `std::unique_lock` with `defer_lock` and `try_lock_for(5 s)`, then sets `process_exiting` whether or not it got the lock. `clear_cache` re-checks `process_exiting` before the test hold, before clearing `buffer_cache_`, and at the top of each iteration over `mem_pools_`. After a timeout, only a CUDA call already inside the runtime can still race teardown.

### 2.3 Calls reachable from the watcher

A comment beside the CUDA gate lists them:

- `clear_memory_cache` calls `clear_cache`: gated.
- `memory::snapshot()` (called twice) reads allocator counters under `mutex_` and calls no CUDA API on Linux. The host-shadow counter is a ROCm-only bridge stub that returns zeros on CUDA. Not gated, CUDA-free.
- `tracing::debug!` and the observer's mutex and condvar touch neither MLX nor CUDA.

Two residuals are named and not fixed:

- On Windows, `get_memory_limit` queries the WDDM budget through `cudaMemPoolGetAttribute`.
- If the watcher's call is the process's first use of `allocator()`, constructing it initializes the CUDA runtime.

Production joins every watcher before `main` returns and test providers now wait for theirs, so neither residual has a known trigger.

### 2.4 ROCm gate

`RocmAllocator::clear_cache` holds the leaked `timed_mutex` for its whole body and returns without freeing once `process_exiting` is set. `allocator()` registers `close_exit_gate` with `std::atexit` right after `new RocmAllocator()`. The constructor has already called into the HIP runtime, so the runtime's own teardown was registered earlier and runs later. The change is recorded as item 84 in `overlays/rocm/LOCAL_FIXES.md`. It was not built or run. No ROCm host was available, and `tests/cuda_clear_cache_at_exit.rs` has no ROCm port. Verification needs that port run on the gfx1151 host.

### 2.5 Compatibility

No public API change. The new environment variable `MLXCEL_TEST_CLEAR_CACHE_HOLD_MS` is test-only and documented in `docs/environment-variables.md`. On timeout the exit gate no longer guarantees mutual exclusion with a clear in flight; that is the intended trade for not hanging.

---

## 3. Technical Decisions

### 3.1 Bound the wait instead of waiting forever

**Context:** A clear stuck in the CUDA runtime held the gate mutex, so the `atexit` handler never returned.

| Option | Pros | Cons |
|--------|------|------|
| Keep `std::mutex` | Exclusion always holds | Exit hangs on a stuck stream |
| Skip the lock, only set the flag | Never blocks | A clear in flight races teardown on the normal path too |
| **Chosen: `try_lock_for(5 s)`, then set the flag** | Normal clears finish before exit; a stuck clear costs at most 5 s | After a timeout one in-flight CUDA call can still race teardown |

**Rationale:** A healthy clear finishes well inside 5 s, so the common case keeps full exclusion. The re-checks inside `clear_cache` shrink the window after a timeout to a call already inside the runtime.

### 3.2 Wait for watchers in test providers only

**Context:** The watcher must be joined for the test binary to exit without aborting, but blocking `Drop` in production could stall a server shutdown path.

**Rationale:** A `#[cfg(test)]` flag keeps production drop non-blocking and puts the wait only where the leak was recorded. Hand-rolled providers that do not start a worker keep the default.

**Trade-offs:** A new test provider constructor must set the flag by hand. The 5 s timeout prints a line instead of failing, so a missed wait shows up in test output rather than as a red test.

---

## 4. Implementation Details

### 4.1 Exit flow

```
[Before]
exit -> close_exit_gate: lock(mutex) forever -> set flag
clear in cudaStreamSynchronize holds mutex -> exit hangs

[After]
exit -> close_exit_gate: try_lock_for(5 s) -> set flag (lock or not)
clear_cache: check flag -> hold (test) -> check flag -> buffer_cache_.clear()
             -> per pool: check flag -> CUDA call
```

### 4.2 Test hook

`MLXCEL_TEST_CLEAR_CACHE_HOLD_MS=<ms>` makes each clear sleep inside the gate before it calls the runtime, in both the CUDA and ROCm overlays. It is read once and unset, `0` or non-numeric means no hold.

### 4.3 Files

| File | Change |
|------|--------|
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/allocator.cpp` | timed gate, flag re-checks, hold hook, reachable-calls comment |
| `src/lib/mlxcelverse/overlays/rocm/mlx/backend/rocm/allocator.cpp` | new gate, `atexit` registration, hold hook |
| `src/lib/mlxcelverse/overlays/rocm/LOCAL_FIXES.md` | item 84 |
| `src/server/model_provider.rs` | `wait_for_watcher_on_drop` field, `Drop` wait |
| `src/server/model_provider_test_support.rs` | set the flag in three route-test providers |
| `src/server/model_provider_tests.rs` | field initializer for hand-rolled providers |
| `src/server/model_provider_drop_tests.rs` | 3 new tests |
| `tests/cuda_clear_cache_at_exit.rs` | hold-case child process test |
| `docs/environment-variables.md` | `MLXCEL_TEST_CLEAR_CACHE_HOLD_MS` row |

---

## 5. Learning Points

### 5.1 Exit-time races need a bound on both sides

An `atexit` gate that waits without a bound trades an abort for a hang. A bounded wait plus a flag re-checked by the worker keeps both failure modes small, at the cost of exclusion after a timeout.

### 5.2 A test must fail without the fix

The hold test requires the child to run at least 5 s, so it cannot pass if the hold never engaged. With an untimed gate the child was still running at the 30 s deadline. The drop tests fail with the flag off, because the watcher has not yet been observed at drop.

---

## 6. Further Learning

### Related PRs/Issues

- PR #3955: added the CUDA exit gate; its report section 8 lists the four follow-ups.
- Issue #3962: this work.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 9 |
| Lines added | +330 |
| Lines deleted | -6 |
| Tests added | 4 (3 in `server::model_provider::drop_tests`, 1 in `cuda_clear_cache_at_exit`) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Bug fix | 4 | test watcher wait, bounded CUDA gate, ROCm gate, reachable-calls audit |
| Tests | 4 | see above |
| Documentation | 2 | env var row, LOCAL_FIXES item 84 |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `36df20dba` | fix | close the remaining exit-time cache-clear races on CUDA and ROCm |

---

## 8. Follow-up Actions

### Required

- [ ] Build the ROCm allocator change and port `tests/cuda_clear_cache_at_exit.rs` to ROCm; run both on the gfx1151 host.
- [ ] Windows and Metal builds were not done (Metal is untouched).

### Future Improvements

- The two residual exit paths (Windows WDDM budget query, first-use allocator construction in the watcher) are recorded in the CUDA comment and not fixed. No trigger is known.

---

## Verification

Run on GB10 (CUDA, `--profile test-fast --features cuda`, under gpu-lock, `--test-threads=1`):

- New `server::model_provider::drop_tests` (3): fail with the flag off, pass with it.
- New `a_clear_that_does_not_finish_does_not_hold_exit`: with an untimed gate the child was still running at the 30 s deadline; with the timed gate it exits 0 after the 5 s bound.
- `--lib prompt_cache` 436 passed, `--lib model_provider` 94 passed, `--lib memory` 194 passed, `--test cuda_clear_cache_at_exit` 2 passed. No "dropped before its worker-exit watcher" lines.
- clippy `-D warnings` (lib and tests), `cargo fmt --check`, `rocm_overlay.py records`, env-var, used-by and cross-repo checks.

The ROCm allocator change was not built or run, and there is no ROCm test for it.

### Orchestrator gate

Orchestrator gate on GB10. First pass on af5b0b151: clippy (`--features cuda --lib --tests -D warnings`) clean; `cuda_clear_cache_at_exit` 2/2 in each of 3 runs; `--lib prompt_cache` 436 passed in each of 4 runs with no abort; `model_provider` 94, `memory` 194, `server::batch::scheduler` 412, `server::routes` 769, `reasoning_echo` 33 and `cuda_sdpa_determinism` 7 passed. After main moved 7 commits, re-gate on 2af36cf2e: CI scripts and `cargo fmt --check` pass, clippy clean, `cuda_clear_cache_at_exit` 2/2, `prompt_cache` 436, `model_provider` 94 and `server::routes` 769 passed with no abort. All CUDA tests ran with `--test-threads=1`. The ROCm allocator change was not built or run.

---

## Appendix

### C. References

- `TECHNICAL_REPORTS/0.10/3955-cuda-clear-cache-exit-gate-20261214.en.md`, section 8
- `src/lib/mlxcelverse/overlays/rocm/LOCAL_FIXES.md`, item 84
