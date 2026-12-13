# PR #3955: Stop a cache clear racing process exit from aborting CUDA runs

**Date**: 2026-12-14
**Reviewer**: -
**Status**: Completed (open at the time of writing; no linked issue; validated on GB10 sm_121 only; Metal and ROCm builds and the full lib suite not run)
**Languages**: C++ (CUDA allocator overlay), Rust (test)
**Risk Level**: Low (the change touches only `CudaAllocator::clear_cache` and the allocator's construction; before exit the clear does the same CUDA calls as before, now serialized by one mutex; after exit begins it does nothing, which the driver makes lossless)

## Executive Summary

On CUDA builds, `cargo test --features cuda -p mlxcel --lib prompt_cache -- --test-threads=1` passed all 433 tests and then aborted at exit with `cudaMemPoolTrimTo(mem_pools_[i], 0) failed: driver shutting down` (SIGABRT). A detached thread spawned by `observe_worker_exit` in `src/server/model_provider.rs` was still inside `CudaAllocator::clear_cache` when the test harness returned from `main`; the CUDA runtime unloaded under it, `CHECK_CUDA_ERROR` threw, and the exception reached the noexcept cxx function `clear_memory_cache`, so `std::terminate` ran. The race predates the auto-impl run in which it was noticed. The PR adds an exit gate to the CUDA allocator overlay: an `atexit` handler, registered right after the allocator is constructed, closes a gate whose mutex `clear_cache` holds for its whole body, so exit waits for an in-flight clear and every later clear returns without calling CUDA. A clear that still sees `cudaErrorCudartUnloading` returns instead of throwing. A new test re-runs its own binary as a child that clears the cache from four threads while calling `process::exit(0)`; it failed every run before the fix and passes 5 of 5 with it, and `--lib prompt_cache` exited cleanly in 6 of 6 orchestrator runs.

---

## 1. Problem Statement

### 1.1 Background
`observe_worker_exit` (`src/server/model_provider.rs`) spawns a watcher thread that joins the model worker thread and then calls `mlxcel_core::memory::clear_cache()`, which reaches `CudaAllocator::clear_cache` through the cxx bridge function `clear_memory_cache` (declared in `src/lib/mlxcel-core/src/lib.rs`). The server joins every watcher before `main` returns, so in production the clear always finishes while the CUDA runtime is alive. The route tests, however, drop their scripted provider without joining the watcher, which leaves it detached.

`CudaAllocator::clear_cache` empties the buffer cache and then, for each device pool, synchronizes the free stream and calls `cudaMemPoolTrimTo(pool, 0)`, each wrapped in `CHECK_CUDA_ERROR`, which throws `std::runtime_error` on failure. A cxx bridge function that does not return `Result` is noexcept, so any throw that reaches it ends the process in `std::terminate`.

### 1.2 Existing Issues
- **Passing runs ending in SIGABRT**: when `server::reasoning_echo::tests::route::prompt_cache_off_leaves_content_only_history_untouched` runs near the end of the `prompt_cache` filter, its watcher can still be clearing the cache when the harness exits. `exit` unloads the CUDA runtime, `cudaMemPoolTrimTo` returns `cudaErrorCudartUnloading` ("driver shutting down"), and the throw reaches `clear_memory_cache`. A gdb `catch throw` run caught it after the `test result` line in a thread named "server::reasoni", with the stack `check_cuda_error` < `CudaAllocator::clear_cache` < `clear_memory_cache` < the `observe_worker_exit` closure.
- **Suspected regression that was not one**: the abort was first noticed during the 20261213T1011 auto-impl run and suspected as a regression of that run. On an idle host the base binary (85a9a7f0e) aborted 0 of 4 runs and main 3 of 4. Re-run interleaved under load, the base binary aborted 8 of 12 and main 7 of 12, and no commit in the range touched `model_provider.rs`, its test support, or the reasoning-echo route tests. The race is pre-existing; the range may have shifted its timing on an idle host, which this data does not settle.

### 1.3 Risk Assessment
| Risk | Impact | Likelihood |
|------|--------|------------|
| Exit blocks behind an in-flight clear | Low (exit waits for one stream synchronize plus pool trims) | Low: the wait is bounded by the clear already running; a hung `cudaStreamSynchronize` would now also hang exit instead of crashing it |
| Concurrent clears slower because they are serialized | Low | Low: clears are rare (worker exit, explicit memory release) and were already serialized on `mutex_` for the buffer cache |
| The fallback swallows a real error | Medium | Low: it returns only when `cudaGetDevice` reports `cudaErrorCudartUnloading`; any other error is rethrown unchanged |
| Another CUDA call from a detached thread during exit still aborts | Medium | Unknown: the gate covers `clear_cache` only |

---

## 2. Technical Review

### 2.1 Why the handler runs before the runtime teardown
`atexit` handlers and static destructors run in reverse order of registration. The handler is registered inside the `allocator()` initializer immediately after `new CudaAllocator()` returns, and the constructor has already initialized the CUDA runtime, so the runtime's own teardown was registered earlier and runs later. The handler therefore closes the gate while the runtime is still usable. The gate mutex and the flag are heap-allocated and leaked, so static destruction cannot destroy them while a detached thread still uses them.

### 2.2 Gate semantics
`clear_cache` takes the gate mutex first and holds it for the whole clear. `close_exit_gate` takes the same mutex and sets the flag. This gives two guarantees:
- The handler cannot complete while a clear is calling CUDA, so a clear that started before exit finishes against a live runtime.
- A clear that starts after the handler ran sees the flag and returns before touching the buffer cache or any CUDA API.

Skipping the clear at exit loses nothing: the driver reclaims every pool and allocation with the process, and the allocator object is already leaked on purpose to skip destructor work at exit.

### 2.3 Why tolerating the error was not enough
The first attempt wrapped the per-pool calls in try/catch only. With that change the new test's children crashed with SIGSEGV inside libcudart's `cudaStreamSynchronize`: a clear that begins after the runtime has unloaded does not get an error code back, it calls into freed runtime state. Only preventing the call fixes that, which is what the gate does. The try/catch is kept as a fallback for a runtime that begins unloading without the gate closing first (for example a teardown path that does not run `atexit` handlers in the expected order); it probes `cudaGetDevice`, clears the sticky error with `cudaGetLastError`, and returns only for `cudaErrorCudartUnloading`.

### 2.4 Compatibility and scope
- CUDA overlay only. Metal is untouched. The ROCm overlay has its own `RocmAllocator::clear_cache` (`src/lib/mlxcelverse/overlays/rocm/mlx/backend/rocm/allocator.cpp`); it was not examined for the same race and is not changed.
- No API or environment change. The test-side cause (watchers left detached by route tests) is not changed; the PR makes the allocator robust to it rather than fixing the tests, so any other detached clearer is covered too.

### 2.5 Code Quality
- The overlay header comment lists the modification, and every new block is marked `[mlxcel]`, matching the overlay convention.
- The test documents the failure history (abort, then SIGSEGV with try/catch only) in its module doc, so a future change that removes the gate has a reason not to.

---

## 3. Technical Decisions

### 3.1 Gate in the allocator instead of joining watchers in tests
**Context:** The trigger is a test-only detached watcher; production joins them.

**Alternatives considered:**
- Join the watcher in the route-test support code. This fixes the observed case but leaves any other thread that clears the cache during exit (other tests, embedders, future code) able to abort the process.
- Gate in the allocator (chosen).

**Reason for choice:** The failure is an unconditional `std::terminate` from a library call that is semantically optional at exit. Making `clear_cache` safe at exit covers every caller. Joining the test watchers remains a possible follow-up for test hygiene.

**Trade-off:** Concurrent clears are serialized by the gate mutex for the whole clear.

### 3.2 Close the gate in `atexit`, not in a static destructor or Rust shutdown hook
**Context:** The gate must close after `main` returns but before the CUDA runtime tears down.

**Reason for choice:** Registering with `atexit` right after the allocator (and thus the runtime) is initialized ties the ordering to the LIFO rule without depending on cross-translation-unit static initialization order or on every Rust entry point calling a shutdown function. A process that never builds the allocator registers nothing.

**Trade-off:** `_exit` and `quick_exit` skip the handler; those paths also skip the runtime's own teardown, so the race does not arise there.

### 3.3 Keep the error-code fallback
**Context:** The gate alone handles the observed and the tested cases.

**Reason for choice:** If the runtime starts unloading by a path that does not run the handler first, the fallback turns the abort into a skipped trim. It is narrow (one error code, checked with a separate probe) so other CUDA errors keep failing loudly.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
  watcher thread: join worker -> clear_memory_cache (noexcept FFI)
                  -> CudaAllocator::clear_cache -> cudaMemPoolTrimTo
  main returns -> exit -> CUDA runtime unloads
  race: trim fails "driver shutting down" -> throw -> std::terminate (SIGABRT)

[After]
  allocator(): new CudaAllocator() ; atexit(close_exit_gate)
  clear_cache(): lock exit_gate_mutex for the whole call
                 if process_exiting: return (no CUDA call)
                 per pool: try { sync; trim } catch runtime_error:
                     if cudaGetDevice == cudaErrorCudartUnloading: return
                     else rethrow
  exit: close_exit_gate (waits for in-flight clear, sets flag)
        -> CUDA runtime teardown
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/allocator.cpp` | Leaked `exit_gate_mutex()` and `process_exiting()` flag, `close_exit_gate()` handler; `clear_cache` holds the gate for its body and returns once the flag is set; per-pool try/catch fallback for `cudaErrorCudartUnloading`; `allocator()` registers `close_exit_gate` with `std::atexit` after construction; header modification note |
| `tests/cuda_clear_cache_at_exit.rs` (new) | `cfg(feature = "cuda")` test that re-runs its own binary 5 times with `MLXCEL_CLEAR_CACHE_AT_EXIT_CHILD` set; the child fills the cache, starts 4 threads clearing it in a loop, waits until each has cleared a few times, and calls `process::exit(0)`; the parent requires exit success and no "terminate called" in stderr |

### 4.3 Data Model Changes
None.

---

## 5. Learning Points

### 5.1 A throw across a noexcept FFI boundary is a process abort
**Concept:** cxx marks bridge functions that do not return `Result` as noexcept, so a C++ exception that reaches one calls `std::terminate`.

**Application in this PR:** `CHECK_CUDA_ERROR` inside `clear_cache` was harmless while the runtime was alive and became a SIGABRT at exit. The fix makes the call not fail in that window rather than adding error plumbing to the FFI.

### 5.2 Tolerating an error code does not make a call safe after teardown
**Concept:** Once a runtime library has unloaded, calls into it may crash instead of returning an error.

**Application in this PR:** The try/catch-only version turned exit-134 aborts into SIGSEGV in `cudaStreamSynchronize`. The working fix stops calls from starting after teardown begins, using `atexit` ordering and a mutex held across the call.

### 5.3 A regression suspicion needs a loaded, interleaved control
**Concept:** A race's hit rate depends on host load, so an idle-host A/B of a few runs can make an old bug look new.

**Application in this PR:** 0/4 versus 3/4 on an idle host pointed at the recent range; 8/12 versus 7/12 under load, plus the absence of any change to the involved code, showed the race is pre-existing.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `cudaErrorCudartUnloading` | Error the CUDA runtime returns while it is being unloaded ("driver shutting down") | The error in the abort message |
| `atexit` LIFO order | Exit handlers and static destructors run in reverse registration order | Why the handler runs before the runtime teardown |
| `observe_worker_exit` | Server helper that spawns a watcher to join the model worker and clear the allocator cache | Source of the detached clearing thread |
| `CHECK_CUDA_ERROR` | MLX macro that throws `std::runtime_error` on a CUDA error | Origin of the throw |

### Related PRs/Issues
- No linked issue. Found during the 20261213T1011 auto-impl run while gating `--lib prompt_cache`.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 2 |
| Lines added | +164 |
| Lines deleted | -4 |
| Tests added | 1 (`tests/cuda_clear_cache_at_exit.rs`) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Bug fix | 1 | Exit gate and unloading fallback in `CudaAllocator::clear_cache` |
| Tests | 1 | Child-process test that clears the cache from 4 threads during `exit` |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `049ce082f` | fix | stop a cache clear racing process exit from aborting CUDA runs |

The branch also carries `3afe0dd69`, a merge of main, which adds no change of its own.

---

## 8. Follow-up Actions

### Recommended
- [ ] Join the worker-exit watchers in the route-test support so tests do not leave detached threads running into process exit.

### Not validated in this PR
- Metal and ROCm builds; the ROCm allocator overlay was not examined for the same race.
- The full lib suite (only the filters listed in Appendix A).
- Other CUDA calls made by a detached thread during exit; the gate covers `clear_cache` only.

### Monitoring
- Any return of "driver shutting down" or a SIGSEGV in libcudart at the end of CUDA test runs would point at a CUDA call outside `clear_cache`.

---

## Appendix

### A. Test Results
- New test, before and after (GB10, CUDA build): without the fix 3 of 3 runs failed (child exit 134, "driver shutting down"); with try/catch only 3 of 3 failed (child SIGSEGV in libcudart); with the gate 5 of 5 passed.
- From the PR body, on 049ce082f: `--lib prompt_cache` 8 of 8 runs exited 0 (433 passed, 17 ignored, no "driver shutting down") on an idle host; `cuda_sdpa_determinism` 7 passed; lib filters sdpa 5, mellum 34, gated_delta 20, mtp_policy 66, model_provider 90, memory 183 passed.
- Orchestrator gate on 3afe0dd69 (main merged; GB10, gpu-lock, `--test-threads=1`): clippy `-D warnings` (lib and tests) clean; `cuda_clear_cache_at_exit` 1 passed; `cuda_sdpa_determinism` 7 passed; `--lib prompt_cache` 6 of 6 runs exited 0 with 433 passed and no abort; lib filters model_provider 90, memory 183, mtp_policy 66, gated_delta 20, mellum 34 passed, 0 failed; contract checks and `cargo fmt` green.

### B. Reproduction
```sh
cargo test --profile test-fast --features cuda --test cuda_clear_cache_at_exit -- --test-threads=1
cargo test --profile test-fast --features cuda -p mlxcel --lib prompt_cache -- --test-threads=1
```

### C. References
- `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/allocator.cpp`
- `src/server/model_provider.rs` (`observe_worker_exit`)
- `tests/cuda_clear_cache_at_exit.rs`
- PR body of #3955
