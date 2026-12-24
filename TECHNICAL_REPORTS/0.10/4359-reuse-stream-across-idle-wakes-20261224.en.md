# PR #4359 - Reuse one MLX stream across idle-sleep wakes

**Date**: 2026-12-24
**Status**: Complete (closes #4357)
**Languages**: Rust, C++ (comment only), Markdown
**Risk Level**: Low (one call in the scheduler constructor; the shared handle was already in use by `DirectEngine`)

## Executive Summary

With `--sleep-idle-seconds`, every wake left one more MLX stream on the model worker thread for the life of the server. On ROCm a stream is a HIP stream, a worker OS thread and event pools. Six wakes took a server from 2 to 8 encoders and from 39 to 45 OS threads. The scheduler now uses the process-wide stream handle, and both counts stay at 2 and 39.

## 1. Problem

The model worker thread lives as long as the server, but it drops its `BatchScheduler` when it goes to sleep and builds a new one on each wake. Each new scheduler called `new_thread_local_generation_stream()`. MLX makes one stream per handle that a thread resolves and keeps it until that thread exits, so nothing released the earlier streams.

#4256 (PR #4259) made ROCm reuse the encoders of exited threads. It does not help here, because this thread never exits. Its report listed this growth as a known limit found by reading the code.

## 2. Technical Decisions

| Topic | Decision | Reason |
|---|---|---|
| Stream handle | `BatchScheduler` takes `shared_thread_local_generation_stream()` | The handle already existed for `DirectEngine`. It resolves to one stream per thread, however many schedulers the thread builds |
| Several models | No special handling | In router mode each model has its own worker thread, so each still has its own stream |
| Fresh handles elsewhere | Unchanged for the audio, embedding, rerank, image, realtime and decision workers | Only the scheduler was in the reported path. The docs of the fresh-handle function now say when to use the shared one |

**Behavior change**: a wake no longer moves the worker off an encoder that has faulted. The scheduler already stayed on that encoder between wakes, and a severe GPU fault already needed a process restart.

## 3. Verification

Measured on gfx1151 (Radeon 8060S, ROCm 10.0.0) with `qwen3-0.6b-4bit`, `sleep_idle_seconds: 1` and the `test-fast` profile. Cycle 0 is the first load; the counts were the same awake and asleep.

| Cycle | Encoders before | OS threads before | Encoders after | OS threads after |
|---|---|---|---|---|
| 0 | 2 | 39 | 2 | 39 |
| 1 | 3 | 40 | 2 | 39 |
| 6 | 8 | 45 | 2 | 39 |

- Memory held asleep was `active_bytes=8 cache_bytes=0` in every cycle, before and after, and every greedy reply was the same.
- `schedulers_rebuilt_on_one_thread_share_one_stream` (no checkpoint needed) and `tests/server_idle_sleep_stream_reuse.rs` (six wakes through `ModelProvider`) both fail without the fix.
- The full ROCm gate ran on `0971efaa9`, before the review fixes and the rebase: static checks, clippy with `-D warnings`, the GPU smoke test and the single-threaded workspace tests. 228 test binaries, 21,873 passed, 0 failed, 697 ignored.
- On the rebased tree (`a5a7fc682`, on main `f001fd799`) clippy, the static checks, the six-wake test, `rocm_thread_encoder_lifetime` (9 passed), the `server::` lib tests (5,589 passed, 74 ignored) and the core `streams::` tests (19 passed) ran again without a failure. The full suite was not repeated. Hosted CI is down.

## 4. Known Limits

- Metal and CUDA were not run. The code suggests the same growth there, and the same fix applies, but neither was measured. The encoder and OS thread counts are asserted on ROCm only.
- The scheduler tests that are marked ignored were not run.
