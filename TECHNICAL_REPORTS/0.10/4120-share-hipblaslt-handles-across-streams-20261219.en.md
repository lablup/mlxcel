# Technical Report: PR #4120 - Share hipBLASLt matmul handles across up to 64 streams

**Date**: 2026-12-19
**Status**: Complete (closes #4117)
**Languages**: C++ (ROCm overlay), Rust, Markdown
**Risk Level**: Medium (every ROCm hipBLASLt GEMM takes its handle through the changed code)

## Executive Summary

PR #4089 gave every stream its own hipBLASLt handle, because a shared handle ran out of Stream-K flag regions in long test binaries and GEMMs then failed with `HIPBLAS_STATUS_INTERNAL_ERROR`. Each handle holds 34 MiB of device memory and handles were never destroyed, so the full mlxcel-core lib test binary held 50 handles (about 1.7 GiB) on a host whose 30 GiB is shared by CPU and GPU. Streams now take a seat on a shared handle, 64 seats per handle. The same binary ends with 2 handles. Server and decode throughput are unchanged.

## 1. Problem

The installed hipBLASLt 1.4 is a local build without source on the host, so the slot behavior was measured, not read:

- A hipcc probe with one handle and one bf16 GEMM per new, still-live stream fails on stream 65 with status 6, for several shapes. Non-Stream-K (`SK0`) kernels fail the same way: `rocblaslt_matmul_impl` claims a slot for every matmul.
- The disassembly shows a 64-entry table in the handle, keyed by the `hipStream_t` value and claimed with `lock cmpxchg`; entries are never cleared. A destroyed stream whose value is reused gets its old entry back, which is why create-destroy loops never fail and why only live-stream counts exposed the bug.
- `hipblasLtCreate` makes two fixed `hipMalloc`s: 25 MiB (passed to kernel launches) and 8 MiB (the 64 flag regions of 128 KiB). Both are immediates; no setting or environment variable shrinks them.

## 2. Technical Decisions

| Topic | Decision |
|---|---|
| Sharing unit | Up to `kStreamsPerHandle = 64` streams per handle, the measured slot count, not a fraction. Every matmul on a seated handle passes the stream it was seated for, so the seat count can only overestimate slots in use |
| Seat reuse | Never. A released stream's slot stays spent in hipBLASLt, so a seat is counted forever and only the open handle has free seats |
| Release | A full handle is destroyed when its last stream is released. Each stream is drained before its seat is dropped (review fix 55f8f200a); dropping first let a concurrent release destroy the handle while another stream still had GEMMs queued |
| Workspaces | Still one per stream. Concurrent GEMMs must not share scratch |
| Create failure | Falls back to the device handle with no seat, as before |
| Diagnostics | `MLX_ROCM_HIPBLASLT_STREAMS_PER_HANDLE` (1..4096) overrides the seat count; above 64 it prints a one-time warning. `hipblaslt_handle_stats()` (created, destroyed, streams assigned, create failures, matmul failures) reaches Rust as `mlxcel_core::rocm_hipblaslt_handles::handle_stats` |

Rejected: caching the handle per thread to skip the lock. A reused `hipStream_t` value would point the cache at a freed handle, and the per-GEMM lock plus map lookup is the same cost as on main.

One side finding: once a handle runs out, the dense callers in `matmul.cpp` catch the throw and rerun the GEMM on rocBLAS, so outputs stay correct and only speed drops. The new `matmul_failures` counter is the only place exhaustion shows, and the tests assert on it.

## 3. Verification

- `tests/rocm_hipblaslt_stream_slots.rs`, each case in a fresh child process: 136 live streams with checked GEMMs, no failed matmul, exactly 3 handles; with 65 seats per handle the 65th stream must record a failed hipBLASLt GEMM, which proves the test catches a seat count above the real slot count; the release path across `clear_streams` destroys the full handle and keeps the open one.
- Full mlxcel-core lib binary under an LD_PRELOAD `hipblasLtCreate`/`hipblasLtDestroy` counter: 50 created, 50 peak live before; 2 and 2 after.
- Security checker probe: one handle on 4 concurrent streams, top 10 algorithms for 7 bf16 shapes, 2240 outputs all match a CPU reference.
- Throughput, release builds, qwen3-8b-4bit: `mlxcel-server --parallel 4`, three waves of 24 requests, 22.5 s per wave before and after; single-stream decode of 512 tokens, 44.39 tok/s before and 44.22 after (4 alternating runs each, ranges overlap). The baseline binary predates main's last 23 commits.
- Local ROCm gate (hosted CI is down): static checks, workspace clippy with `-D warnings`, the GPU smoke, and every workspace test binary in chunks with `--test-threads=1`, 0 failures. One chunk aborted on the known `gather_rows_kernel` memory fault in `raon_dflash2::tests_mixed` (#4118); that test passes alone and the 25 tests after it were rerun and pass.

## 4. Known Limits

- The slot count and buffer sizes belong to this host's hipBLASLt 1.4 build. A build with a different slot count fails the 65-seat test, which is the signal to change `kStreamsPerHandle`.
- The release path is reached only through `clear_streams`; in normal runs command encoders live for the whole process.
- While `hipblasLtCreate` keeps failing, every GEMM on a seatless stream retries the create under `g_sh_mutex` (as on main).
- The 25 MiB buffer's upstream purpose (likely the GSU synchronizer) is a guess.
