# Technical Report: PR #4186 - Compare unsigned gather and scatter indices as unsigned, return Result from ffi::gather, stabilize the SDPA floor test

**Date**: 2026-12-21
**Status**: Complete (closes #4184)
**Languages**: C++/HIP (ROCm overlay), C++ bridge header, Rust tests, Markdown
**Risk Level**: Low (every ROCm gather and scatter passes through the changed kernels, but signed index dtypes take the same code path as before)

## Executive Summary

Closes the three LOW items PR #4164 left open. On ROCm, uint32 and uint64 index ids at or above 2^31 or 2^63 were read as negative, so the #4164 clip and drop policies picked the wrong row: a gather clamped the top-bit id to row 0 instead of the last row, and a scatter with the largest id wrapped to the last row and wrote there instead of dropping. The five gather and scatter kernels now read ids through a helper that treats unsigned dtypes as unsigned. The `ffi::gather` binding now returns `Result`, so an op-layer validation error becomes an `Err` instead of terminating the process. The SDPA chunked-prefill throughput test, which failed under concurrent load in the #4164 gate, now checks the fastest call over up to three rounds. Throughput is unchanged.

## 1. Problem

- **Unsigned ids.** The dispatch picks one of two index instantiations, `int32_t` for int32 and uint32 and `int64_t` for everything else (narrow dtypes are widened to int32 first, #1853). The kernels then did `static_cast<int64_t>(indices[...])`, so a uint32 id of 2^31 or more and a uint64 id of 2^63 or more came out negative. The negative wrap and clamp of #4164 then mapped them back into range at the wrong place. Memory stayed in bounds; the result did not follow the documented policy.
- **`ffi::gather`.** The cxx binding returned a bare `UniquePtr<MlxArray>`. MLX's `gather` throws `std::invalid_argument` on a bad axis, slice rank or slice size, and an exception across a non-`Result` cxx function terminates the process. Only tests call it today.
- **SDPA floor.** `chunked_prefill_throughput_reaches_floor` asserted the median of 5 calls against 1.1 TFLOP/s. In the #4164 chunked gate it measured 1.08 while other test binaries shared the GPU, and passed 3 of 3 alone.

## 2. Technical Decisions

| Topic | Decision | Reason |
|---|---|---|
| Unsigned handling | A runtime `bool idx_unsigned` on all five kernels, set when the index dtype is uint32 or uint64, read through `load_index` (zero-extend uint32, saturate uint64 above `INT64_MAX`) | Adds no instantiations. #1853 measured per-dtype instantiation of this file at 26 s to 348 s of compile time. The flag is uniform per launch, so the branch costs about one extend per index load |
| Saturation target | uint64 above `INT64_MAX` becomes `INT64_MAX` | Any value that large is past every axis, so the existing clamp or drop sees it as too large without new comparisons |
| Scatter general | Stop at the first out-of-range index before multiplying it by the stride | Same drop result as before, and the saturated id is never multiplied, which would overflow `int64_t` |
| Flag source | The first index array's dtype | MLX's op layer promotes all index arrays to one dtype; widened narrow dtypes are non-negative, so they keep the flag off |
| Gather binding | Return `Result<UniquePtr<MlxArray>>`; only the header signature changes | cxx's default trycatch converts the thrown exception, as for `scatter_indices` from #4164 |
| SDPA test | 3 warmup calls, then the fastest of 5 calls against the unchanged 1.1 floor, up to 3 rounds; a mutex serializes the three tests in the binary | Contention only adds time, so the fastest call tracks the kernel's own cost, while a slower kernel slows every call. The mutex keeps the 16K-key correctness test off the GPU while the throughput test runs |

Ruled out: separate unsigned instantiations (compile time), host-side checks of index values (stream sync on every gather), lowering the SDPA floor (it would stop catching the pre-#4164 kernel), and marking the test ignored (it would stop running in the gate).

## 3. Verification

- Five new ROCm-only tests in `index_bounds_tests` (row take, column take, `take_along_axis`, `put_along_axis`, general scatter), each for uint32 and uint64. With `indexing.hip` reverted to main all five failed for both dtypes: the row take of `[MAX, TOP, 3]` returned rows 7, 0, 3 instead of 7, 7, 3, and `put_along_axis` wrote the `MAX` update onto column 3. All pass after. The new `gather_binding_tests` (all backends) check one valid call and three invalid ones return `Err`; on main they do not compile.
- SDPA test on gfx1151: healthy 1.24 to 1.28 TFLOP/s, pass; beside a looping correctness-test process 1.41 to 1.59, pass; with `MLX_SDPA_NO_WMMA=1` 0.34 in all three rounds, fails as intended.
- Release A/B against the merge base `68124c1fc`, 3 runs each (before, after, means): qwen3-8b-4bit decode 40.13 and 40.16 tok/s, prefill 698.9 and 699.4 tok/s; gpt-oss-20b decode 44.11 and 44.16 tok/s, prefill 370.4 and 370.3 tok/s.
- Local ROCm gate (hosted CI is down): release build, workspace clippy with `-D warnings`, the static checks including `verify-rocm-overlay`, the GPU smoke, and every workspace test binary in chunks: 21,114 passed, 2 failed, 670 ignored. `read_only_enum_fixture_lists_every_spelling` also fails on the merge base (the `q4` KV mode from #4175 was missing from the settings fixture, fixed on main by #4188). `nixl::reader_rejects_short_extra_and_nonzero_exit_helpers` is the known broken-pipe flake and passed 3 of 3 alone. As in earlier gates, one chunk hit its time slot in the slow `sorted_gather_history_tests` group and its remaining tests passed on requeue.

## 4. Known Limits

- A GPU saturated by other work through all three rounds still fails the SDPA test, because sustained saturation looks the same as a slow kernel. Run it under `scripts/rocm_gpu_guard.sh` when it matters.
- Taking the fastest call narrows the margin between the floor and a partial regression. The pre-#4164 kernel measured 0.95 TFLOP/s as an idle median, and a boosted clock under load reached 1.59 for the current kernel, so a regression to roughly the old speed might pass on a boosted run. The full WMMA-off regression (0.34) is caught by a wide margin.
- `gather_binding_tests` fail on main by not compiling, not at runtime; the process abort on main was not reproduced, to avoid another rebuild.
- The clip and drop policies remain this backend's choice for inputs MLX leaves undefined. CPU, CUDA and Metal still read out of range.
