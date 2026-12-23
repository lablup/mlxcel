# Technical Report: PR #4259 - Reuse the ROCm command encoders of exited threads

**Date**: 2026-12-23
**Status**: Complete (closes #4256)
**Languages**: C++ (ROCm overlay, C++ bridge), Rust (binding, tests), Markdown
**Risk Level**: Medium (every ROCm eval finds its encoder through the changed registry; other backends compile the same MLX sources as before)

## Executive Summary

On ROCm, every thread that evaluated an array left a command encoder behind for the rest of the process: a HIP stream, a worker OS thread and event pools. Running the mlxcel lib test binary in one process therefore ended in `hipStreamCreateWithFlags ... out of memory` after about 9,700 tests. The encoders of an exited thread are now retired and taken over by the next streams, so their number follows peak concurrency. 200 sequential threads make 2 encoders instead of 400, and the lib test binary (16,626 tests) completes in one process.

## 1. Problem

- MLX makes a stream for each thread that evaluates, through `default_stream()` and `ThreadLocalStream`. ROCm's `Device::encoders_` was a process-wide map keyed by stream index, and nothing removed an entry when its thread exited. CUDA keeps its encoders in `thread_local` storage and does not have this leak.
- A 500-test chunk of the lib binary created 271 HIP streams and destroyed none. The result was the same with the opt-in switches of #3980 on and off, so those switches are not the cause.
- Earlier gates avoided the failure by running the lib binary in chunks. That hid the leak from the tests, but a process that keeps starting short-lived evaluating threads has the same growth.

## 2. Technical Decisions

| Topic | Decision | Reason |
|---|---|---|
| End of life | Retire the encoder and reuse it, never destroy it | Raw references outlive the thread: `RocmBuffer::alloc_stream` in live and cached buffers, `AtomicEvent::State::stream`, the encoder-owned `Error` an `Event` points at, and `Device::rocblas_stream_`. Reuse keeps all of them valid |
| Thread-exit hook | Bookkeeping on leaked objects only, no HIP call and no wait | HIP has its own `thread_local` teardown, and a faulted device or process exit must not hang or crash the hook |
| Which streams | Only those MLX makes implicitly. A stream from `new_stream()` is not retired | Its creator may exit while other threads keep using it |
| Waiting for old work | The next stream drains a retired encoder for at most 100 ms (`kDrainBudget`), outside MLX's stream-list lock. Past that the old encoder keeps its index and a new one is made | Every new stream, CPU ones included, takes that lock. The first version waited under it without a bound, so one slow kernel could delay all of them |
| Unevaluated arrays | A retired encoder stays registered under its old stream index until it is taken | An array left lazy by an exited thread runs behind the work it depends on |
| Use from another thread | Borrow the encoder until `gpu::finalize` or `gpu::synchronize`; a borrowed encoder is not taken | Encoders have no internal locking. With borrowing disabled the churn test failed 5 of 5 runs, two of them with heap corruption |
| Faults | An encoder that ever failed is never reused | Its error state must not reach an unrelated stream |

Ruled out: destroying the encoder at thread exit (dangling references, HIP calls during teardown), and `thread_local` encoders as on CUDA (the same raw references would dangle, and an array sent to another thread would lose the stream its inputs were queued on).

`mlxcel_core::rocm_encoders::encoder_stats()` reports encoders created, destroyed, reused and idle. The overlay record is item 92 of `LOCAL_FIXES.md`.

## 3. Verification

All on gfx1151 (Radeon 8060S, ROCm 10.0.0, HIP 7.16), `--profile test-fast`.

| `rocm_thread_encoder_lifetime` | Without the fix | With the fix |
|---|---|---|
| Encoders made by 200 sequential threads, fresh process | 400 | 2 |
| OS threads during that test | 35 to 435 | 35 to 37 |
| Encoders made by 40 threads leaving a lazy array each, fresh process | 42 | 2 |

- Six of the nine new tests fail without the fix. The other three guard behavior that already worked.
- With 3.5 s of work left by an exited thread, a new CPU stream opens in 23 us and a new GPU stream in 106 ms.
- Full gate at `c9e696790`, before the last rebase (hosted CI is down): the static checks, workspace clippy with `-D warnings`, the GPU smoke, and `cargo test --workspace` single threaded: 225 test binaries, 21,521 passed, 0 failed, 684 ignored. No out-of-memory error appears in the log.
- In that run the mlxcel lib binary ran in one process: 16,252 passed, 0 failed, 374 ignored, 812 s.
- main then gained #4235 and #4261. #4235 adds code to three files this PR also edits (`mlx_cxx_bridge.{h,cpp}` and `mlxcel-core/src/lib.rs`). The rebase had no conflict and left the four commits unchanged. Clippy, the ROCm encoder, stream, concurrency and fault tests, and the tests of the code #4235 touched were rerun on the rebased tree and pass. The full suite was not repeated.

## 4. Known Limits

- The pool never shrinks below its peak. The count can exceed the peak number of concurrent threads while an exited thread's work runs past the 100 ms.
- A long-lived thread owns every `ThreadLocalStream` it resolves. With `--sleep-idle-seconds` the model worker makes one per wake, so each wake still adds an encoder. This was read in the code, not measured. A per-worker stream made outside the load loop is the likely fix.
- An eval inside a `thread_local` destructor that runs after the exit hook keeps that encoder from being reused.
- If `Event::signal` throws at the end of an eval, borrows of the streams after it stay open until the thread finalizes them again or exits. The loop is in upstream `transforms.cpp`, so this is documented and not changed.
- Not verified: Windows, several GPUs, a running server across model load and unload, and builds for CUDA, Metal and CPU. No test covers an error recorded while its encoder changes user, `clear_streams()` during an open borrow, or a lookup of the old index while a drain is running.
