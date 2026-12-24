# Technical Report: PR #4387 - Ignore qmm tile overrides that do not divide the shape

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4373)
**Languages**: CUDA C++ (MLX overlay), Rust (tests), documentation
**Risk Level**: Low (output changes only when a diagnostic override does not fit the shape)

## Executive Summary

`MLXCEL_QMM_TILE_K` and `MLXCEL_QMM_TILE_N` choose the tile of the CUDA quantized matmul kernel. A tile that did not divide the matrix dimension made the kernel read past each row, and for N also write past each output row. On a released Gemma 3n checkpoint this produced only `<pad>` tokens, with no error. Such an override is now ignored for that product, with a warning. The PR also records an OpenBLAS over-read that guard-page runs hit.

## 1. Problem Statement

The kernel compares only its row index with the matrix size. The stock K and N tiles always divide the shape, because the dispatcher sends other shapes to another kernel. The overrides skipped that condition. The issue found this by reading the code and expected that wider tiles might fail to compile instead, as they did in #637.

## 2. Measurements

GB10. At the current MLX pin the wider tiles compile, so the bad accesses really happen.

| Case | Before | After |
|---|---|---|
| K tile 128 with K = 64, guard pages, plain and sorted-gather kernels | abort, illegal memory access | matches the dense reference |
| N tile 256 with N = 128, guard pages, plain and sorted-gather kernels | abort, illegal memory access | matches the dense reference |
| `gemma-3n-e2b-it-4bit`, K tile 128 | 48 `<pad>` tokens | same 48 greedy tokens as without an override |
| `gemma-3n-e2b-it-4bit`, N tile 768 | 48 `<pad>` tokens | same 48 greedy tokens as without an override |
| `gemma-3n-e2b-it-4bit`, M tile 32 | normal text | same text |

Gemma 3n is affected because `laurel.linear_right` has K = 64. The "before" model runs used a CUDA build from before #4372, which has the same override code.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Bound K and N inside the kernel | Rejected: adds work to the main kernel for a diagnostic setting |
| Stop with an error | Rejected: one model has layers of several widths, and an override can fit most of them |
| **Adopted: use the stock tile where the override does not divide** | The check runs before the module name is chosen, so an ignored override compiles nothing new |

The kernel source and the default module names are unchanged, so the JIT revision stays.

## 4. Implementation

| File | Change |
|---|---|
| `overlays/cuda/.../quantized/qmm/qmm_sm80.cu` | Both launchers check the N and K overrides against the shape. One warning per variable and process |
| `mlxcel-core/tests/cuda_guard_pages.rs` | Four new tests for the bad cases, one for dividing tiles, and the OpenBLAS note in the header |
| `docs/environment-variables.md` | Rows for `MLXCEL_QMM_TILE_M`, `_N` and `_K` |
| `autotune/ops/cuda_kernel_knobs.rs` | A comment no longer says that wider tiles fail to compile today |

## 5. The OpenBLAS Over-read

`COPY1x8` in OpenBLAS's `sgemm_tcopy_8.S` loads four floats and then loads the same addresses again as 8-byte values, so it can read 4 bytes past a matrix. Results are right. It needs an odd M and K of 8 or more. A direct call on OpenBLAS 0.3.26 crashes with M = 1, N = 1, K = 8 on the `ARMV8SVE` and `NEOVERSEV1` cores, and passes with `OPENBLAS_CORETYPE=ARMV8`. On the develop branch, small products take other routes, and the crash needs a product large enough to be packed, such as M = 65, N = 64, K = 64. mlxcel's arguments are valid, so there is no repository test.

## 6. Verification

- `cuda_guard_pages`: 6 of 6 pass on GB10. On the old code each of the four bad cases aborts.
- Clippy for `mlxcel-core` with CUDA, fmt, the NVRTC header check and the env-var docs check pass.

## 7. Caveats and Follow-ups

- A K tile of 16 or 32 divides K but fails to compile, and the process stops. This is documented and unchanged.
- The wider tiles that compile now were not timed.
- `make verify-test-cuda`, Metal and ROCm were not run.
