# Technical Report: PR #4164 - Read dynamic-slice offsets through a copy and bound gather and scatter indices

**Date**: 2026-12-21
**Status**: Complete (closes #4157)
**Languages**: C++/HIP (ROCm overlay), C++ bridge, Rust tests, Markdown
**Risk Level**: Medium (every ROCm gather and scatter, including the embedding row gather, passes through the changed kernels)

## Executive Summary

Follow-up to #4118 / PR #4128, which fixed ROCm kernels that trusted MLX's `contiguous` flag and read an index as flat storage. This PR closes the two items left as LOW there and one more found in review. `compute_dynamic_offset` now copies a broadcast or strided start index to contiguous storage first, as upstream CUDA does. The gather kernels clamp an out-of-range index into the source axis, and the scatter kernels drop an out-of-range write, so a bad index can no longer read or write arbitrary device memory. Gather and scatter with 5 to 8 index arrays now launch a kernel that matches the real count; before, gather read garbage index pointers (a memory fault at address 0) and scatter dropped every coordinate past the fourth. Throughput is unchanged.

## 1. Problem

- **Dynamic-slice offsets.** `DynamicSlice` and `DynamicSliceUpdate` compute their offset with a one-thread JIT kernel that reads `indices[i]` for `i < NIDX` flat. MLX accepts any 0-D or 1-D integer start, so a start broadcast from one element read past its buffer and a strided start (a row of a transposed matrix) read in storage order. The test-only `slice_update_dynamic` bridge hid this, because its `clip` produced a dense array.
- **Unbounded index values.** The gather kernels wrapped a negative index once and then read at it unchecked. This is how #4118 turned a layout bug into `HSA_STATUS_ERROR_MEMORY_FAULT` (the index read was the bit pattern of float `1.0`). The scatter kernels wrote at unchecked indices the same way. Upstream CUDA and Metal behave the same; MLX leaves out-of-range indices undefined.
- **Index-count dispatch (found by the reviewer).** `Gather::eval_gpu` sent 5 to 7 index arrays to the `NIDX = 8` instance, whose launch copied 8 pointers from a host vector of `nidx` entries and whose loop read unset shape and axis slots. `Scatter::eval_gpu` sent 5 or more to the `NIDX = 4` instance, which ignored the extra axes and wrote to the wrong element.

## 2. Technical Decisions

| Topic | Decision | Reason |
|---|---|---|
| Start index layout | Copy a non-row-contiguous start to a contiguous encoder temporary and recurse | Identical to upstream CUDA and Metal. The copy runs only for an unusual layout, and as an encoder temporary it is never donated to the offset |
| Gather policy | After the negative wrap, clamp to `[0, dim - slice_size]` (XLA "clip") | One `min`/`max` with no divergent branch; every read stays inside the source |
| Scatter policy | Skip the write when the index, or the update slice `[idx, idx + extent)`, leaves the output (XLA "drop") | Clamping a scatter would silently overwrite a valid row |
| Zero-length source axis | `GatherAxis` zero-fills a non-empty `take_along_axis` output | The op layer does not reject this case and no index can be clamped into an empty axis |
| Index count | General kernels take a runtime `num_idx`; the `NIDX = 8` instance serves 5 to 8, instances 0 to 4 keep a compile-time bound; more than 8 throws `invalid_argument` before launch | Covers MLX's per-axis limit without 480 extra scatter instances (120 instead), and keeps the common 1 and 2 index paths unchanged |
| Test-only bridges | `slice_dynamic` (new), `slice_update_dynamic` and `scatter_indices` (new) pass an in-range start through unchanged; the range check runs in 64 bits; a negative slice extent is an `Err` | Lets tests reach the real layouts while keeping the bridges' promise that they cannot address outside the source. The 64-bit check and the negative-extent error came from review |

Ruled out: stride-aware fast kernels (a fallback copy is enough), host-side validation that syncs the stream on every gather, and changes to the ROCm fork (fixes stay in mlxcelverse as LOCAL_FIXES items 88, 89 and 90).

## 3. Verification

- New lib tests `dynamic_slice_start_layout_tests` (all backends) and `index_bounds_tests` (ROCm only; the CPU backend still reads past the array). Each test places the wrong target inside valid memory, so the defect shows as a wrong value instead of depending on a fault. On the old overlay: the `(2, 2)` broadcast slice returned `[20, 21, 30, 31]` instead of `[22, 23, 32, 33]`; a row take of `[9, -10]` returned stored rows 13 and 2 instead of clamped rows 11 and 4; `put_along_axis` wrote onto `(2, 1)` and `(1, 2)`; a 5-index scatter wrote at 30, 20, 0 instead of 31, 21, 1; a 5-index gather faulted at address 0. All pass after.
- Release A/B against main `dcd07a646`, 3 runs each (before, after): qwen3-8b-4bit decode 40.17 and 40.17 tok/s, prefill 708.4 and 706.6 tok/s; gpt-oss-20b decode 44.10 and 44.28 tok/s, prefill 373.7 and 372.3 tok/s. The prefill differences are within the run-to-run spread (qwen3 before ranged 703 to 713).
- Local ROCm gate (hosted CI is down): release build, workspace clippy with `-D warnings`, static checks including `verify-rocm-overlay`, the GPU smoke, and every workspace test binary in chunks with `--test-threads=1`: 20,820 passed, 2 failed, 661 ignored. The two failures passed when rerun alone: `chunked_prefill_throughput_reaches_floor` (an SDPA throughput floor, measured 1.08 TFLOP/s against 1.1 under the chunk run, 3 of 3 passes alone) and `nixl::reader_rejects_short_extra_and_nonzero_exit_helpers` (a broken pipe in a helper process, 5 of 5 passes alone). Neither reaches the changed code. As in the #4120 and #4128 gates, one chunk hit its time slot inside the slow `sorted_gather_history_tests` group and its remaining tests passed on requeue.

## 4. Known Limits

- `uint32` and `uint64` indices are still read as signed, so a huge unsigned id wraps negative and clamps to 0 instead of `dim - 1`. It stays in bounds; it predates this PR.
- The `dim - slice_size` bound in `gather_general_kernel` has no test with a slice wider than 1 along an indexed axis, because `take` cannot produce one.
- The existing `ffi::gather` binding does not return `Result`, so an op-layer validation error there aborts the process instead of returning an error.
- The clamp and drop policies are this backend's choice for inputs MLX leaves undefined. CPU, CUDA and Metal still read out of range.
