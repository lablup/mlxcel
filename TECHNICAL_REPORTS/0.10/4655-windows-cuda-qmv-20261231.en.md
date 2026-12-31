# PR #4655 — Portable CUDA QMV tactic lookup

2026-12-31 · [Pull request](https://github.com/lablup/mlxcel/pull/4655) · [Issue #4066](https://github.com/lablup/mlxcel/issues/4066)

## Failure and fix

On both Windows CUDA targets, nvcc's MSVC host compiler rejected the GNU weak declaration in `qmv.cu`. A strong reference would require every standalone libmlx consumer to link the mlxcel tactic table.

The overlay now owns a C++17 inline callback initialized to null. The CUDA bridge registers the lookup at startup in the translation unit that defines the tactic setter. Linking the setter from a static archive therefore includes the registration code. Standalone callers retain the built-in layout rule. The environment override still takes precedence, and the kernel arithmetic is unchanged.

The serving tuner also limits its SIGTERM call and grace period to Unix. Windows terminates and reaps the child through Rust's standard library.

## Verification

On Linux, `make verify-cuda-runtime-dir` passed with GCC and Clang. The new tests link the callback without a bridge and with the actual tactic implementation in a static archive. A separate host probe compiled the layout selection functions from `qmv.cu`. At N = 256 and K = 2560, the default layout was 162, a table entry selected 82, forcing 42 took precedence, and invalid entry 555 fell back to 162.

These host checks cover the lookup and selection code. The [Windows build-only run](https://github.com/lablup/mlxcel/actions/runs/52928921971) checks the complete binaries. This ROCm host could not run the Linux sm_100 layout test or CUDA determinism suite.

## Windows toolkit path

The first arm64 build completed the MLX CMake step, then stopped when the Rust bridge searched for `cuda.h` under `/usr/local/cuda`. The workflow sets only `CUDA_PATH`. The bridge now takes its toolkit include directory from the same Windows layout that selects nvcc, independently of `CUDNN_PATH`. The seven Windows CUDA layout tests passed. The [second build-only run](https://github.com/lablup/mlxcel/actions/runs/52935698156) includes the header path fix.
