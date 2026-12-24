# Technical Report: PR #4128 - Require a row-contiguous index for the row-gather fast path

**Date**: 2026-12-19
**Status**: Complete (closes #4118)
**Languages**: C++/HIP (ROCm overlay), Rust tests, Markdown
**Risk Level**: Medium (every axis-0 `take`, every ROCm `rms_norm`, and the sorted MoE `gather_mm` path pass through the changed guards)

## Executive Summary

An intermittent `HSA_STATUS_ERROR_MEMORY_FAULT` in `gather_rows_kernel` aborted the mlxcel lib test binary in `raon_dflash2` tests, but never when the test ran alone. The cause was a fast path that trusted MLX's `contiguous` flag, which is also true for broadcast and column-major views, and then read the index as a flat array of `size()` elements. An audit of the overlay found the same pattern in three more places (`rms_norm`, the sorted-rhs `gather_mm` segments, and the opt-in grouped WMMA prefill), plus a permuted-lhs correctness bug in the same `gather_mm` path. All five are fixed, each with a test that fails deterministically before the fix. Decode and prefill throughput are unchanged.

## 1. Problem

`Gather::eval_gpu` sends an axis-0 full-row gather with one index array to `gather_rows_kernel`, which reads `idx[row]` for each output row. The Raon DFlash2 selector calls `take(&predecessor, &pred_ids, 0)`, where `pred_ids` is the `[1]` bonus token broadcast across the `k` candidates. The kernel read `idx[1]` and `idx[2]` from past the 4-byte buffer, out of small-pool slot padding left by earlier allocations. An instrumented faulting run showed the faulting address was the codebook base plus `0x3F800000 * 16`, so the index it read was the bit pattern of float `1.0`. Whether it faulted depended on what earlier tests had left in the pool, which explains why it only appeared in the full binary (4 of 15 runs of the narrower filter, every first run of the `drafter` filter).

The key fact for maintainers: in MLX, `flags().contiguous` means "the stored elements form one dense block", not "the array is laid out as `size()` dense elements in row-major order". A kernel that indexes `0..size()` flat must check `row_contiguous`, or count `data_size()` instead of `size()`.

## 2. Technical Decisions

| Site | Defect | Decision |
|---|---|---|
| `indexing.hip` row gather | Broadcast index read past its buffer; column-major index returned rows in storage order | Require `idx.flags().row_contiguous`; other layouts take `gather_general_kernel`, which follows strides |
| `rms_norm.hip` packed path | Output adopts the input layout with `data_size()` elements, but the launch counted `out.size() / axis_size` rows, so a broadcast input read and wrote `R - 1` rows past both buffers | Count `x.data_size() / axis_size` rows (upstream's count); the strided path keeps `out.size()` because its output is dense |
| `matmul.cpp` `try_sorted_rhs_gather_mm` | Copied `batch` expert ids to the host and read `a` at `i * K` without layout checks | Require `a.size() == batch * K` and a row-contiguous `rhs_indices` of `batch` ids, the same guard `try_moe_segment_gather_mm` has |
| Same function, lhs | This fork sets `right_sorted_` whenever `sorted_indices` is passed, even with an explicit lhs, but the segments ignored `lhs_indices` | Copy lhs in the same stream sync as the expert ids and fall back unless it is the identity. MLX's default lhs (`arange`) always passes, so the MoE callers keep the segment GEMMs; cost is `batch * 4` bytes on an existing sync |
| `qmm.hip` grouped WMMA prefill (`MLX_ROCM_GROUPED_PREFILL=1`) | Grouping kernels read `lhs[b]`, `rhs[b]` for every `b < B` | Require both row-contiguous with `B` elements |

The fixes are guards that route unusual layouts to existing general kernels, rather than new stride-aware fast kernels. Broadcast or transposed indices do not occur on any hot path measured here, so a fallback costs nothing in practice and keeps the change small. All of them are LOCAL_FIXES items 86 and 87, kept in mlxcelverse under the fork policy.

## 3. Verification

- `gather_index_layout_tests.rs` builds each index as a view into a larger buffer whose other elements are valid but wrong rows, so the defect shows as wrong values on every run instead of depending on pool contents. Before the fix 3 of 4 row-gather tests failed (a broadcast `[0]` returned rows 0, 1, 2), the broadcast-id `gather_mm` test got expert 0 for row 1, and the permuted-lhs test returned 79.25 against 320. All 6 pass after.
- `rms_norm_broadcast_input_tests.rs`: a `[1, 256]` row broadcast to `2^18` rows faulted in `rms_norm_kernel` 3 of 3 runs before the fix; both tests pass after.
- `drafter` filter, 10 consecutive runs: 388 passed each time, no fault.
- Throughput, release builds, 3 runs each (before and after): qwen3-8b decode 40.15 and 40.16 tok/s, prefill 703 and 709 tok/s; gpt-oss-20b (MoE, exercises the sorted `gather_mm` path) decode 44.2 and 44.2, prefill 373 and 373.
- Local ROCm gate (hosted CI is down): static checks, workspace clippy with `-D warnings`, the GPU smoke, and every workspace test binary in chunks with `--test-threads=1`: 20,694 passed, 0 failed, 658 ignored. One chunk hit its time slot inside the slow `sorted_gather_history_tests` group (the same group did this on the PR #4120 run); its remaining 17 tests were rerun and pass. The `raon_dflash2` fault that aborted a chunk in the #4120 gate did not recur.

## 4. Known Limits

- `compute_dynamic_offset` in `slicing.cpp` still reads broadcast start indices as a flat array. It was rated low because its callers pass small dense index arrays; it is not fixed here.
- The gather kernels do not bounds-check index values (upstream behaves the same). This PR fixes reads past the index buffer, not out-of-range index values.
- The grouped WMMA prefill reads its environment switch once per process, so its new guard has no test.
