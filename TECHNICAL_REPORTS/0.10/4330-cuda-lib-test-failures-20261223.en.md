# Technical Report: PR #4330 - Fix three CUDA test failures and their backend causes

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4173)
**Languages**: C++ (CUDA overlay), Rust (tests)
**Risk Level**: Medium (quantized kernel inputs and f32 convolution plan choice change on CUDA)

## Executive Summary

Three tests failed on `main` with CUDA. Two exposed backend bugs: a quantized plane with one group per row aborted the process, and a cuDNN workspace of 2 GiB or more was requested with a wrapped size. The third drove Gemma 4 through a path the model now refuses. All three pass, and so does the full lib suite.

## 1. Problem Statement

| Test | Cause |
|---|---|
| `honest*` | When the group size equals the row width, scales and biases end in an axis of length 1. Broadcasting gives that axis stride 0. The arrays are still contiguous, but the `supports_*` checks compare strides literally, so every kernel refused them |
| Kokoro `speed_scales_duration` | With `MLX_ENABLE_TF32=0` (set by the test binaries), cuDNN's first plan for the text encoder's short conv1d wants 2.3 to 35 GB. MLX rounded the size into an `int`, giving either a request of almost 2^64 bytes or an undersized buffer |
| Gemma 4 MTP parity | The classic reference used a forward that does not carry the scheduler-owned layer state |

The Kokoro failure was reachable from `/v1/audio/speech`, but only on a server started with `MLX_ENABLE_TF32=0`: 500 on short sentences, and an illegal memory access on a 44-character one.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| Relax the stride checks in `qmm.cu` | Rejected: every check and kernel launcher would need the same exception |
| **Chosen: relabel contiguous planes with dense strides** | One helper in `quantized.cpp`, same buffer, no copy |
| Only widen the workspace size to `size_t` | Correct but not enough: the plan would really allocate up to 35 GB |
| **Chosen: also skip oversized plans** | A plan is skipped when it needs more than both 256 MiB and the gemm fallback's own temporary, so the fallback is never the larger one |

The plan limit applies only to f32 with TF32 off. Other convolutions keep upstream's plan choice.

## 3. Implementation Details

| File | Change |
|---|---|
| `quantized/quantized.cpp` | `with_dense_strides` for weight, scales and biases in `QuantizedMatmul` and `GatherQMM` |
| `conv.cpp` | `max_conv_workspace`, passed to `deselect_workspace_greater_than` |
| `utils.cpp` (new overlay) | `allocate_workspace` keeps the byte count in `size_t`; nothing else differs from upstream |
| `one_group_plane_tests.rs`, `conv_no_plan_tests.rs` | New core tests |
| `tests/speculative_parity/gemma4_batched.rs` | The classic reference holds the dense layer state and uses `forward_layer_state` |

The C++ files are in `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/`.

## 4. Verification

GB10, CUDA.

- Full lib binary on the final code, `--test-threads=1`: 16,352 passed, 0 failed, 379 ignored, with no test skipped by name.
- Both one-group plane tests abort without the fix. The conv1d test matches the CPU and stays under 1 GiB.
- Gemma 4 MTP parity on the 31B and 12B pairs: all 24 rows equal classic decode.
- `kokoro-82m` on a server with `MLX_ENABLE_TF32=0`: all 7 texts answered, where 3 returned 500 and 1 aborted the server before. With default settings, every request succeeded before and after.
- Clippy for the main, core and OpenXLA crates, fmt and the env-var docs check are clean. No existing expectation changed.

## 5. Caveats and Follow-ups

- **The parity test no longer covers paged storage.** Classic Gemma 4 decode on paged sliding blocks, as the server uses, gives different greedy tokens from the dense state on both pairs. The margins were not recorded. #4331 measures them.
- The `size_t` change has no test of its own, because the plan limit keeps the conv test below 2 GiB.
- Metal and ROCm code is untouched and was not run.
