# CUDA toolkit headers the NVRTC JIT reads (issue #3538), GB10, 2026-11-29

The CUDA backend compiles kernels with NVRTC on the user's machine, and until this change the kernel sources reached four CUDA toolkit headers that the CUDA EULA's Attachment A does not list as redistributable: `cooperative_groups.h` (with its `details/`), `math_constants.h`, `cuda_runtime.h` and `mma.h`. This record shows what the JIT reads before and after, that generated text and the affected kernels' results did not move, and that a cold-cache start is not slower. It unblocks the slim CUDA container image (#3484, decision on #3488).

## Setup

- Host: NVIDIA GB10 (DGX Spark), 121 GB unified memory, 20 cores, driver 580.178.04, CUDA toolkit 13.0.3 with NVRTC 13.0.88, Linux 7.0.0-1019-nvidia aarch64, strace 6.8. The host is shared; every GPU run went through `gpu-lock`, one at a time, and the 1-minute load average is recorded with each timing row.
- Builds: `MLX_CUDA_ARCHITECTURES=121 cargo build --release --features cuda --bin mlxcel`, rustc 1.100.1, MLX pin `fc344c98`. `base` is `main` at `76599fca`. `new` is the tree of the commit that adds this page; the timing rows were taken on a build that differs from it only in comments (one of them inside the Mamba1 kernel's header text), and the strace and identity runs were then repeated on the final tree with the same result. Both binaries were built in the same checkout and kept side by side, and both resolve CCCL and CUTLASS/CuTe from the same build tree.
- Checkpoints (all 4-bit, group size 64): `qwen3-4b-4bit` (`qwen3`), `gemma-3-4b-it-4bit` (`gemma3`), `llama-3.1-8b-4bit` (`llama`), `falcon-mamba-7b-4bit` (`falcon_mamba`), `ai21-jamba-reasoning-3b-4bit` (`jamba`).
- Every run used a fresh `MLXCEL_CACHE_DIR`, so every kernel module was compiled by NVRTC in that run.

## What replaced what

| Toolkit header | Reached from | Replacement |
|---|---|---|
| `cooperative_groups.h` | the fused elementwise kernels `compiled.cpp` generates, the custom-kernel default header, `device/{gather,gather_axis,scatter,scatter_axis,slice_update}.cuh` | `grid_thread_rank()` in `device/mlxcel_grid.cuh`, written from `blockIdx`, `gridDim`, `threadIdx` and `blockDim` |
| `cooperative_groups/reduce.h` | the Mamba1 selective-scan kernel | `mamba1_warp_sum`, five `__shfl_xor_sync` steps with lane distances 16, 8, 4, 2, 1 |
| `math_constants.h` | `device/unary_ops.cuh`, for `CUDART_LN2_F` in `Log2` on complex | a local constant with bit pattern `0x3F317218` |
| `cuda_runtime.h`, `mma.h` | the bundled CUTLASS (`cutlass/functional.h`, `cutlass/arch/wmma.h`, `cutlass/arch/mma_sm75.h`), from `cute_dequant.cuh` and the qmm kernels | embedded stand-ins registered under those names in `jit_module.cpp` |

Kernels compiled ahead of time with nvcc (`binary.cuh`, `reduce/*`, `layer_norm.cu`, `qmv.cu`, ...) keep `cooperative_groups.h`. They need the toolkit when mlxcel is built, not when it runs.

Two facts about NVRTC 13.0 that the design rests on, both checked with a small `ctypes` program before any source was changed:

- A header passed to `nvrtcCreateProgram` under the name `cuda_runtime.h` is what `#include <cuda_runtime.h>` resolves to, also when the include comes from a file on disk (as CUTLASS's does) and the toolkit's own `cuda_runtime.h` is on the include path. The strace below confirms it for the product: the toolkit files are not even probed.
- NVRTC predefines `CUDART_VERSION` with no header included (the probe found it defined and at least 12000). `cast_op.cuh` and `utils.cuh` branch on it, so the stand-in checks that it is defined and falls back to `cuda_runtime_api.h`, which is redistributable, if it is not.

## Toolkit headers opened, cold cache

`strace -f -e trace=openat,open` around `mlxcel generate -m <model> -p "Explain why the sky is blue." -n 96 --show-reasoning` (greedy), and around one seeded sampling run on Qwen3 (`--temp 0.8 --top-k 40 --top-p 0.9 --repetition-penalty 1.1 --seed 3538`), which reaches the `gather_axis` and `scatter_axis` kernels a greedy run does not. The table counts successful opens under `/usr/local/cuda/include`.

| Run | JIT modules compiled | Toolkit headers, `base` | Toolkit headers, `new` |
|---|---|---|---|
| Qwen3 4B | 4 (2 gather, 1 fused elementwise, `qmm_sm80`) | 21 | 11 |
| Gemma 3 4B | 5 (2 gather, 2 fused elementwise, `qmm_sm80`) | 21 | 11 |
| Llama 3.1 8B | 4 (2 gather, 1 fused elementwise, `qmm_sm80`) | 21 | 11 |
| Falcon Mamba 7B | 4 (2 gather, 1 fused elementwise, `qmm_sm80`) | 21 | 11 |
| Jamba Reasoning 3B | 7 (2 gather, 2 fused elementwise, `qmm_sm80`, `qmm_naive`, `mamba1_selective_scan_cu`) | 26 | 11 |
| Qwen3 4B, sampled | 8 (2 gather, 3 `gather_axis`, `scatter_axis`, 1 fused elementwise, `qmm_sm80`) | 21 | 11 |

The 11 headers are the same in every `new` run: `cuComplex.h`, `cuda_bf16.h`, `cuda_fp16.h`, `cuda_fp4.h`, `cuda_fp4.hpp`, `cuda_fp6.h`, `cuda_fp6.hpp`, `cuda_fp8.h`, `cuda_fp8.hpp`, `cuda_runtime_api.h`, `vector_types.h`. All are in `scripts/ci/nvrtc_header_allowlist.txt`. `base` adds `cooperative_groups.h` and seven files under `cooperative_groups/details/`, `cuda_runtime.h` and `math_constants.h`, and for Jamba `cooperative_groups/reduce.h` with four more `details/` files.

In the `new` traces no path containing `cooperative_groups`, `math_constants`, `cuda_runtime.h` or the toolkit's `mma.h` appears at all, failed opens included (`base`: 68 to 148 such lines per run). The module sources the cache keeps (`<module>.cu`) show the same split: `grid_thread_rank` is in 23 of the `new` sources and none of the `base` ones, and no `new` source has an `#include <cooperative_groups...>`. So the two arms did compile different programs.

The Mamba1 scan kernel was compiled and launched in both arms for Jamba (the module `custom_kernel_mamba1_selective_scan_cu_bfloat16_t_16_5120_bfloat16_t_<hash>` is in both caches). Falcon Mamba did not launch it in either arm.

## Output identity

| Run | Generated text, `base` against `new` | Cold against warm cache, each arm |
|---|---|---|
| Qwen3 4B, greedy | identical (752 bytes) | identical |
| Gemma 3 4B, greedy | identical (716 bytes) | identical |
| Llama 3.1 8B, greedy | identical (812 bytes) | identical |
| Falcon Mamba 7B, greedy | identical (782 bytes) | identical |
| Jamba Reasoning 3B, greedy | identical (778 bytes) | identical |
| Qwen3 4B, sampled, seed 3538 | identical (728 bytes) | not run |

The comparison is `cmp` on stdout with the three lines that carry timings or memory removed (`Model loaded in`, `[Generated`, `Wired memory`).

`cargo test --profile test-fast --features cuda -p mlxcel-core --lib mamba1_scan_parity_tests` on the final tree, with a fresh kernel cache: 7 passed, 0 failed. Two of them, `cuda_kernel_is_bit_identical_to_the_graph_scan` and `cuda_kernel_is_bit_identical_to_the_graph_scan_for_f16_x_with_float32_a`, compare the kernel with the graph scan bit for bit, and the graph scan's `gemv` still sums with `cg::reduce`.

### The other custom kernels

Every custom kernel gets the default header that lost `cooperative_groups.h` and, with it, whatever that header pulled in through `<cuda/atomic>`. The model runs above launch only the Mamba1 scan, so the rest were compiled and run through the `mlxcel-core` unit tests of their modules, on the final tree, with `MLX_PTX_CACHE_DIR` pointing at an empty directory so that each kernel was compiled by NVRTC from the new sources:

- `utils::gelu_tests`, `fused_rope_parity_tests`, `fused_norm_parity_tests`, `paged_v2::launch`, `paged_v2::cascade_launch`, `paged_v2::tests`, `cache::paged_batch_decode`, `cache::paged_turbo_tests`, `sampling_gumbel_tests`, `sampling_rejection_tests`, `ssm_update_parity_tests`, `fused_moe_parity_tests`, `compiled_dtype_cast_tests` and the BitLinear tests: 195 passed, 0 failed, 335 modules compiled.
- `test_fused_paged_decode*`, `test_pooled_paged_decode*`, `batched_paged_decode` and `paged_pool_offset_tests`: 9 passed, 0 failed.

The caches of those runs and of the model runs hold a module for 13 of the 14 `cuda_kernel` call sites in the tree: `mlxcel_fused_gelu_tanh_f32`, `mlxcel_fused_rope_qk_append`, `mlxcel_fused_add_rms_norm`, `mlxcel_paged_attention_decode`, `mlxcel_paged_attention_v2_partial`, `mlxcel_paged_attention_merge_states`, `mlxcel_turbo_packed_attention`, `mlxcel_gumbel_max_sample`, `mlxcel_rejection_sample`, `ssm_kernel_cu`, `mamba1_selective_scan_cu`, `moe_gateup_kernel_cu` and `moe_down_kernel_cu`. The fourteenth, `bitlinear_matmul_cu`, was compiled and launched by `mlxcel generate` on `bitnet-b1.58-2b-4t` (its checkpoint samples by default, so the run was seeded): text identical between `base`, a second `base` run and the final tree.

### The replacements against cooperative groups, on the device

A throwaway nvcc program (not in the tree) ran both forms in the same kernel:

- `grid_thread_rank()` against `cg::this_grid().thread_rank()` over six launch geometries, one, two and three dimensional in both grid and block (61256 threads): no mismatch, and every rank distinct.
- Warp sums against `cg::reduce(warp, v, cg::plus<float>())` on a `(32, 8, 1)` block, the Mamba1 scan's, over 200000 rows of 32 floats (uniform, exponents spread over 2^-30 to 2^30, alternating signs near 1e6, and rows with trailing zero lanes). Distances 16, 8, 4, 2, 1: 0 rows with a differing bit, with `__shfl_xor_sync` and with `__shfl_down_sync`. Distances 1, 2, 4, 8, 16: 138382 rows differ. The order is therefore part of the contract, and the kernel uses the first.
- `CUDART_LN2_F` and the local constant: both `0x3F317218`.

### Generated code

PTX per module, `base` against `new`, after replacing the per-translation-unit hash NVRTC puts in internal symbol names:

- `qmm_sm80` and `qmm_naive` modules (the CUTLASS/CuTe path, where the `cuda_runtime.h` stand-in is the only change): identical in every run.
- gather, `gather_axis`, `scatter_axis`, the fused elementwise kernels and the Mamba1 scan: different and smaller, for example `gather_uint32_int32_1` 587696 to 429216 bytes and the Mamba1 scan 304816 to 138368 bytes. `cooperative_groups.h` brought `<cuda/atomic>` and its own helpers into every such module.

Kernels this host cannot launch were compiled with NVRTC from the same instantiation names the backend uses, once with the `new` sources against only the allow-listed headers and once with the `base` sources against the whole toolkit, and compared the same way:

| Kernel | Target | PTX |
|---|---|---|
| `qmm_sm90_kernel_t<64, bfloat16_t, uint4b_t, Shape<128, 64, 64>>` (compute capability 9.x only) | `sm_90a` | identical (3.5 MB) |
| `qmm_sm80_kernel<64, bfloat16_t, uint4b_t, bfloat16_t, Shape<64, 64, 64>>` | `sm_80`, `sm_90a`, `sm_121a` | identical |
| a kernel calling `Log2` on `complex64_t` | `sm_80`, `sm_90a`, `sm_121a` | identical, raw bytes included |

The `qmm_sm90` module holds no reference to `mma_sync`, `bmma_sync` or a WMMA fragment, which is why the `mma.h` stand-in can leave them undefined.

Misuse of the stand-in fails at compile time on this NVRTC: a kernel that calls `nvcuda::wmma::mma_sync` stops with `ptxas fatal: Unresolved extern function`, and one that declares a `fragment` stops with `incomplete type ... is not allowed`.

## The check

`python3 scripts/ci/check_nvrtc_headers.py --require-nvrtc` on this host, on the final tree: 38 roots (20 embedded headers by include, the 5 indexing programs, 6 instantiated kernels, the two preludes, the Mamba1 header and the 4 distinct include sets of the program literals in the CUDA backend's own sources) compile for `sm_80`, `sm_90a` and `sm_120a` against the bundled CCCL and CUTLASS/CuTe and a directory holding only the 23 allow-listed headers; exit 0 in 1 min 48 s. The same with `--bundle-include` pointing at an `include/` laid out as the release job packages it: exit 0.

`bash scripts/ci/check_nvrtc_headers_test.sh`: 18 cases pass. The 14 static ones include six spellings that a simpler scanner would miss (raw strings with other delimiters, an ordinary string literal, `#include_next`, a literal that also includes a ROCm header, a `.cu` file). The four NVRTC cases include the real tree with the `cuda_runtime.h` stand-in taken out of `jit_module.cpp`, which fails with `reaches <cuda_runtime.h>` from the CUTLASS roots. No source of ours names that header, so only the compile sees it.

A scratch copy of the tree with `#include <cooperative_groups.h>` added to `device/gather.cuh` fails in both layers, exit 1:

```
ERROR: device/gather.cuh (sm_90a): reaches <cooperative_groups.h>, which is not an allow-listed CUDA toolkit header
ERROR: device/gather.cuh: includes <cooperative_groups.h>, which is neither embedded, bundled (CCCL, CUTLASS/CuTe) nor an allow-listed CUDA toolkit header
```

## Cold-cache time

Wall time of one `mlxcel generate ... -n 32` process, measured inside the `gpu-lock` slot. Each row of the raw data is a cold run on a fresh cache directory followed by a warm run on the same directory. The two binaries alternated, and which went first alternated between iterations. Seven iterations per model; the table gives the median and the range, in seconds. Cold minus warm, taken per row, is what a first start pays for the JIT.

| Model | Arm | Runs | Cold cache | Warm cache | Cold minus warm | Load average (1 min) |
|---|---|---|---|---|---|---|
| Qwen3 4B | `base` | 7 | 18.28 (17.40 to 21.17) | 2.21 (2.16 to 3.27) | 16.12 (15.19 to 18.94) | 0.94 to 38.68 |
| Qwen3 4B | `new` | 7 | 17.97 (16.78 to 23.66) | 2.16 (2.07 to 2.52) | 15.82 (14.70 to 21.13) | 1.04 to 45.16 |
| Jamba Reasoning 3B | `base` | 7 | 31.31 (27.92 to 34.32) | 2.29 (2.27 to 3.21) | 29.03 (25.65 to 31.64) | 1.03 to 36.39 |
| Jamba Reasoning 3B | `new` | 7 | 30.52 (27.63 to 35.85) | 2.22 (2.19 to 2.48) | 28.31 (25.43 to 33.60) | 1.02 to 43.84 |

Paired by iteration, `new` minus `base` on the cold run: Qwen3 median -0.40 s (range -2.81 to +2.49, `new` faster in 5 of 7), Jamba median -1.53 s (range -3.23 to +3.05, `new` faster in 5 of 7). The ranges of the two arms overlap in every column, so this shows no slowdown and does not establish a speedup. The smaller modules above are consistent with slightly less work for NVRTC; most of a cold start here is the CUTLASS `qmm` modules, which did not change.

Another job started on the host during iteration 4 and ran through the rest: the load average was 0.9 to 4.7 for the first fifteen rows and 12 to 45 afterwards. Iterations 5 to 7 are kept because both arms ran under the same load within each iteration.

Raw rows (seconds; `load` is the 1-minute load average read before the cold run):

| Iteration | Model | Arm | Cold | Warm | Load |
|---|---|---|---|---|---|
| 1 | Qwen3 4B | `base` | 17.40 | 2.21 | 0.94 |
| 1 | Qwen3 4B | `new` | 16.78 | 2.07 | 1.04 |
| 1 | Jamba Reasoning 3B | `base` | 27.92 | 2.27 | 1.03 |
| 1 | Jamba Reasoning 3B | `new` | 30.98 | 2.19 | 1.02 |
| 2 | Qwen3 4B | `new` | 17.97 | 2.15 | 3.04 |
| 2 | Qwen3 4B | `base` | 18.28 | 2.16 | 3.99 |
| 2 | Jamba Reasoning 3B | `new` | 30.52 | 2.22 | 4.26 |
| 2 | Jamba Reasoning 3B | `base` | 31.31 | 2.28 | 4.31 |
| 3 | Qwen3 4B | `base` | 17.87 | 2.17 | 3.67 |
| 3 | Qwen3 4B | `new` | 18.26 | 2.16 | 3.93 |
| 3 | Jamba Reasoning 3B | `base` | 30.03 | 2.27 | 3.46 |
| 3 | Jamba Reasoning 3B | `new` | 27.63 | 2.20 | 3.10 |
| 4 | Qwen3 4B | `new` | 18.54 | 2.16 | 3.06 |
| 4 | Qwen3 4B | `base` | 20.21 | 2.25 | 3.12 |
| 4 | Jamba Reasoning 3B | `new` | 30.87 | 2.39 | 4.72 |
| 4 | Jamba Reasoning 3B | `base` | 32.52 | 2.57 | 12.19 |
| 5 | Qwen3 4B | `base` | 21.17 | 2.22 | 22.49 |
| 5 | Qwen3 4B | `new` | 23.66 | 2.52 | 25.10 |
| 5 | Jamba Reasoning 3B | `base` | 34.32 | 2.68 | 36.39 |
| 5 | Jamba Reasoning 3B | `new` | 35.85 | 2.25 | 43.84 |
| 6 | Qwen3 4B | `new` | 17.76 | 2.24 | 45.16 |
| 6 | Qwen3 4B | `base` | 18.16 | 2.18 | 38.68 |
| 6 | Jamba Reasoning 3B | `new` | 28.64 | 2.21 | 34.23 |
| 6 | Jamba Reasoning 3B | `base` | 30.17 | 3.21 | 28.67 |
| 7 | Qwen3 4B | `base` | 20.78 | 3.27 | 27.26 |
| 7 | Qwen3 4B | `new` | 17.97 | 2.20 | 26.24 |
| 7 | Jamba Reasoning 3B | `base` | 31.61 | 2.29 | 24.94 |
| 7 | Jamba Reasoning 3B | `new` | 28.39 | 2.48 | 24.99 |

## Not measured

- No NVRTC other than 13.0 on Linux aarch64. The x86_64 release job and the Windows runtime bundle (NVRTC 13.4) run the same sources; the release workflow now runs the check in both Linux CUDA jobs, and the Windows bundle keeps six toolkit headers outside Attachment A until the check has run there (`scripts/package_windows_cuda_runtime.py`).
- No run with a toolkit directory that holds only the allow-listed headers under the product binary. The check compiles every JIT root that way with NVRTC; the product runs above had the whole toolkit on the include path and show by strace that nothing else was opened. A container smoke with only those headers belongs to #3484.
- The `scatter`, `masked_scatter` and `slice_update` kernels were not launched on the device. The check instantiates them; nothing compared their output before and after.
- `qmm_sm90` was compiled, not run: it needs a compute capability 9.x device.
- The `gather_gemm` kernels (`gemm_sm70.cuh`) were neither launched nor instantiated; the check compiles that header by inclusion only. If one of them needed WMMA, the `mma.h` stand-in would make it fail at compile time, not compute a wrong result.
- Timings on a quiet host. The absolute numbers come from a shared machine that another job loaded from iteration 4 on; the comparison is the within-iteration difference between the two arms.
