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

## Grouped MXFP4 on SM100

The second run passed arm64 CUDA and x64 ROCm. The x64 CUDA target also compiles SM100, where the first run failed in `mxfp4_grouped.cu`. CUTLASS 4.4.2's [SM100 builder](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/include/cutlass/gemm/collective/builders/sm100_blockscaled_umma_builder.inl#L242) selects its pointer-array collective by schedule. The automatic schedule sent a stride pointer to a dense tensor constructor. The SM100 mainloop and epilogue now use explicit one-SM pointer-array schedules. SM120 retains its automatic schedules. Tile dimensions, element types and build targets are unchanged.

A Linux compile probe used nvcc 13.4.92 and the pinned CUTLASS headers. It extracted the grouped builder, table setup and argument construction from the overlay and instantiated the CUTLASS device kernel. Before the change, SM100 failed at the same `tensor_impl.hpp:412` assertion as Windows. After the change, both BF16 and FP16 outputs compiled for `sm_100a` and `sm_120a`. This checks compilation only. The [third Windows build](https://github.com/lablup/mlxcel/actions/runs/52953138430) includes the schedule fix.

The third x64 CUDA build compiled the grouped kernel but ran out of disk space while linking extra executables. The workflow now selects the roomier of the system and runner work drives and builds only the two binaries it packages, `mlxcel` and `mlxcel-server`. The [build-only run](https://github.com/lablup/mlxcel/actions/runs/52982812274) at ba20efb58 passed x64 CUDA, arm64 CUDA and x64 ROCm. No release was published.
