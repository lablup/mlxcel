// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

// CUDA body and launch geometry of the fused residual-add + RMSNorm kernel.
//
// Kept apart from `fused_norm.cpp` only for size, as `fused_norm_hip.h` is:
// the launch, and the `fast::cuda_kernel` call that compiles this string, stay
// in `fused_norm.cpp`, so `make verify-kernel-dtype-keys` keeps its pinned
// scope. This header holds data and one pure function, not a launch.
//
// Byte-identical to the graph it replaces on CUDA, `add` then MLX's
// `rms_norm` (`mlx/backend/cuda/rms_norm.cu`), for every dtype pair and row
// width the fused path accepts (#3510). `cuda_byte_identity.rs` in the parity
// tests pins that, and the cuda-oxide artifact
// (`spike/cuda-oxide-fused-norm`) is a bitwise port of this body. Before
// #3510 the kernel swept the row with `fused_norm_threads(dim)` lanes of four
// elements, which reduced the fp32 sum of squares in another order than MLX
// and left a `normed` element one or two bf16 ulps away on a few rows in ten
// thousand (#3501).
//
// What makes it identical, each point taken from the MLX kernels:
//
// - Compute dtype `TC = promote_types(T, TW)`, the dtype `fast::rms_norm`
//   casts both inputs to and returns. With this tree's promotion table
//   (`overlays/*/mlx/dtype.cpp`) bf16 with f32 is bf16, either way round,
//   while f16 with f32 and f16 with bf16 are f32. A row is read as vectors of
//   `N_READS = 16 / sizeof(TC)` elements: 8 for f16 and bf16, 4 for f32.
// - Block width `fused_norm_cuda_block(dim, N_READS)` below, which is MLX's
//   `dispatch_num_chunks` plus the `eval_gpu` threshold for the looped kernel.
// - Summation order. Thread `t` adds the squares of vectors `t`, `t + block`,
//   `t + 2 * block`, ... in ascending order, element by element, into one fp32
//   register (`acc += s * s`, one statement, so NVRTC contracts it to an FMA
//   as nvcc does for MLX's `normalizer += t * t`). `rms_norm_small` unrolls
//   the same walk over `N_CHUNKS` vectors and `rms_norm` loops over it; the
//   elements a vector has past the end of the row are zero there and skipped
//   here, which adds `+0` to a non-negative sum either way. One loop therefore
//   covers both MLX kernels.
// - Reduction. A `__shfl_xor_sync` butterfly (16 down to 1) per warp, the
//   warp totals into `local_sums`, and a second butterfly over the 32 slots
//   with the unused ones zero. That is `BlockBroadcastReduce`: `cg::reduce` on
//   a float is the same xor butterfly, and its second stage reads zero for
//   lanes past the warp count.
// - `rsqrtf(total / dim + eps)`, then `w * (TC)(x * inv)` with both factors
//   in `TC`. For a 16-bit `TC` the fp32 product of two 16-bit values is
//   exact, so rounding it once is MLX's multiply in `TC`. For `TC = f32`
//   nothing is rounded in between.
// - Casts to `TC` where the graph has them: the residual sum before it is
//   squared and scaled when `TC` is not `T` (an f32 activation under a bf16
//   weight computes in bf16), and the weight when `TC` is not `TW` (a bf16
//   activation under an f32 weight rounds the weight to bf16). `RoundX` and
//   `RoundW` say which apply, so a same-dtype launch compiles neither.
//
// Both outputs are written in the activation dtype. `new_residual` is the
// graph's `add`, which is in `T` too. `normed` is the graph's when `TC` is
// `T`, and the graph's cast to `T` otherwise (f16 under an f32 or bf16
// weight, where the graph returns f32, and f32 under a bf16 weight, where it
// returns bf16); changing the output dtype is not this kernel's business.
//
// Data movement follows `rms_norm_small` and `rms_norm` too (#3518); none of
// it changes a value:
//
// - Vectors. A thread reads `x`, `residual` and the weight, and writes both
//   outputs, one `N_READS`-element vector at a time through MLX's
//   `load_vector` / `store_vector` (`mlx/backend/cuda/device/utils.cuh`, part
//   of the custom-kernel default header). They test the pointer at run time:
//   a row whose base is a multiple of the vector's size moves as one wide
//   load, any other row (a view into a larger buffer, or a row of a width
//   that is not a whole number of vectors) element by element. The launcher
//   cannot pass an `ALIGNED` flag as `RMSNorm::eval_gpu` does, because it
//   builds the node before the inputs have device pointers. A vector is
//   `N_READS` elements of the buffer's own dtype, so it is 16 bytes only when
//   that dtype is `TC`: an f16 row under an f32 weight moves 8 bytes at a
//   time, an f32 row under a bf16 weight 32.
// - Registers, on the small path (`Chunks > 0`, a row of at most
//   `N_READS * 1024` elements). Each thread owns `Chunks = ceil(nvec /
//   Threads)` vectors, at most 8, and keeps their residual sums in registers
//   across the reduction, so the second pass reads nothing back. Vectors past
//   the end of the row load as zeros, which adds `+0` to a non-negative sum,
//   and store nothing.
// - The looped path (`Chunks == 0`, 1024 threads) reads `new_residual` back
//   for the second pass, as MLX's looped `rms_norm` re-reads its input.
// - Latency. One row is a chain of memory round trips, so two of them are
//   taken off it: the weight vectors of a thread with one or two chunks are
//   requested with the row's, and the row count is read after the first row,
//   which always exists.
//
// One block owns one row at a time, with `__syncthreads()` for the threadgroup
// barrier, and walks the rows grid-stride on x (#3518): block `b` of `gridDim.x`
// takes rows `b`, `b + gridDim.x`, ... below `n_rows[0]`. The launcher starts
// `min(rows, 65535)` blocks, so up to 65535 rows it is one block per row as
// before, and past that, where a z extent would exceed CUDA's 65535 and the
// thread count MLX's grid is given in would overflow `int`, blocks take more
// than one row. Every thread of a block runs the same iterations, so each
// barrier, the one closing an iteration included, is reached by the whole
// block. Grid mapping: MLX passes Metal-style total threads and ceil-divides
// by the threadgroup tuple (cf. `backend/cuda/custom_kernel.cpp`), so grid
// `(Threads * blocks, 1, 1)` over threadgroup `(Threads, 1, 1)` yields
// `blocks` blocks of `blockDim = (Threads, 1, 1)` with no padded threads.
//
// Template constants:
//   T       - activation dtype (also the dtype of both outputs).
//   TW      - weight dtype.
//   TC      - compute dtype, `promote_types(T, TW)`.
//   Dim     - row length D (the normalized axis).
//   Threads - block width, `fused_norm_cuda_block(Dim, 16 / sizeof(TC))`.
//   Chunks  - vectors per thread on the small path,
//             `fused_norm_cuda_chunks(Dim, 16 / sizeof(TC), Threads)`; 0 on
//             the looped path.
//   RoundX  - 1 when `TC` is not `T`, else 0.
//   RoundW  - 1 when `TC` is not `TW`, else 0.
//
// Buffers: the five of the Metal kernel, then `n_rows [1] int64`, the row
// count. It is an input rather than a template constant so that one kernel
// serves every row count.

namespace mlxcel::turbo {

inline constexpr const char* FUSED_ADD_RMS_NORM_CUDA_SOURCE = R"(
    const uint32_t lid = threadIdx.x;
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t sg = threadIdx.x / 32u;

    constexpr uint32_t dim = (uint32_t)Dim;
    constexpr uint32_t block = (uint32_t)Threads;
    constexpr int NR = 16 / (int)sizeof(TC);
    constexpr uint32_t nvec = (dim + (uint32_t)NR - 1u) / (uint32_t)NR;
    constexpr int NC = Chunks > 0 ? Chunks : 1;
    // The weight vectors of a thread that owns one or two are requested with
    // the row's, so the load is in flight across the reduction instead of
    // starting after it. A decode step's single row is all latency, and that
    // is where the kernel time is measured (width 2048 is two chunks). Wider
    // rows keep MLX's order, weight after the reduction, and their registers.
    constexpr bool EarlyWeight = Chunks > 0 && Chunks <= 2;

    __shared__ float local_sums[32];
    __shared__ float local_inv_mean[1];

    const float eps_value = eps[0];
    const float wbias = weight_bias[0];
    const uint64_t rows = (uint64_t)n_rows[0];

    // The launcher starts at most `rows` blocks, so a block's first row
    // exists: the loop tests the count after the row, and the first row's
    // loads do not wait for `n_rows`.
    uint64_t row = blockIdx.x;
    do {
        const uint64_t base = row * (uint64_t)dim;
        const T* x_row = x + base;
        const T* residual_row = residual + base;
        T* normed_row = normed + base;
        T* new_residual_row = new_residual + base;

        // The residual sums of this thread's vectors (small path only).
        AlignedVector<T, NR> sums[NC];
        AlignedVector<TW, NR> gains[NC];

        // Stage 1: residual sum, store, sum of squares.
        float acc = 0.0f;
        if (Chunks > 0) {
            #pragma unroll
            for (int i = 0; i < Chunks; i++) {
                const uint32_t v = block * (uint32_t)i + lid;
                auto xn = load_vector<NR>(x_row, v, dim, T(0));
                auto rn = load_vector<NR>(residual_row, v, dim, T(0));
                if (EarlyWeight) {
                    gains[i] = load_vector<NR>(weight, v, dim, TW(0));
                }
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    T st = (T)((float)xn[j] + (float)rn[j]);
                    sums[i][j] = st;
                    // The value the graph's rms_norm reads: the sum cast to
                    // `TC`.
                    float s = (float)st;
                    if (RoundX) {
                        s = (float)(TC)s;
                    }
                    acc += s * s;
                }
                store_vector<NR>(new_residual_row, v, sums[i], dim);
            }
        } else {
            for (uint32_t v = lid; v < nvec; v += block) {
                auto xn = load_vector<NR>(x_row, v, dim, T(0));
                auto rn = load_vector<NR>(residual_row, v, dim, T(0));
                AlignedVector<T, NR> sn;
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    T st = (T)((float)xn[j] + (float)rn[j]);
                    sn[j] = st;
                    float s = (float)st;
                    if (RoundX) {
                        s = (float)(TC)s;
                    }
                    acc += s * s;
                }
                store_vector<NR>(new_residual_row, v, sn, dim);
            }
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, o);
        }
        if (sg == 0u) {
            local_sums[lane] = 0.0f;
        }
        __syncthreads();
        if (lane == 0u) {
            local_sums[sg] = acc;
        }
        __syncthreads();
        if (sg == 0u) {
            float total = local_sums[lane];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                total += __shfl_xor_sync(0xffffffffu, total, o);
            }
            if (lane == 0u) {
                local_inv_mean[0] = rsqrtf(total / dim + eps_value);
            }
        }
        __syncthreads();

        // Stage 2: scale and apply the (weight_bias + weight) gain.
        const float inv_mean = local_inv_mean[0];
        // One element: `st` is the residual sum in `T`, `w` the weight.
        const auto element = [inv_mean, wbias](T st, TW w) -> T {
            float s = (float)st;
            if (RoundX) {
                s = (float)(TC)s;
            }
            float wv = (float)w;
            // Fold the bias in the weight's own precision so `weight_bias
            // = 1` reproduces GemmaRMSNorm's precomputed `(1 + w)` tensor,
            // then cast to `TC` as rms_norm casts its weight.
            float gain = (wbias == 0.0f) ? wv : (float)(TW)(wbias + wv);
            if (RoundW) {
                gain = (float)(TC)gain;
            }
            // Round `x * inv_mean` to the compute dtype before the gain
            // multiply, as MLX's `w * (T)y` does. The product is rounded
            // once: to `T` by the store, or to `TC` first when they
            // differ, which is the graph's multiply in `TC`.
            float scaled = (float)(TC)(s * inv_mean);
            float product = gain * scaled;
            if (RoundX) {
                product = (float)(TC)product;
            }
            return (T)product;
        };
        if (Chunks > 0) {
            #pragma unroll
            for (int i = 0; i < Chunks; i++) {
                const uint32_t v = block * (uint32_t)i + lid;
                if (!EarlyWeight) {
                    gains[i] = load_vector<NR>(weight, v, dim, TW(0));
                }
                AlignedVector<T, NR> on;
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    on[j] = element(sums[i][j], gains[i][j]);
                }
                store_vector<NR>(normed_row, v, on, dim);
            }
        } else {
            const T* sum_row = new_residual_row;
            for (uint32_t v = lid; v < nvec; v += block) {
                auto sn = load_vector<NR>(sum_row, v, dim, T(0));
                auto wn = load_vector<NR>(weight, v, dim, TW(0));
                AlignedVector<T, NR> on;
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    on[j] = element(sn[j], wn[j]);
                }
                store_vector<NR>(normed_row, v, on, dim);
            }
        }

        // Closes the iteration: the next row's writes to `local_sums` and
        // `local_inv_mean` start only once every thread has read this row's.
        __syncthreads();
        row += gridDim.x;
    } while (row < rows);
)";

// MLX's `N_READS` for a compute dtype of `compute_bytes` bytes: the elements
// of one 16-byte vector (`16 / sizeof(T)` in `RMSNorm::eval_gpu`).
constexpr int fused_norm_cuda_n_reads(int compute_bytes) {
    return 16 / compute_bytes;
}

// Block width MLX's CUDA `rms_norm` launches for a row of `dim` elements read
// as `n_reads`-wide vectors (`RMSNorm::eval_gpu` and `dispatch_num_chunks` in
// `mlx/backend/cuda/rms_norm.cu`, at the pin in `CMakeLists.txt`; re-check on
// an MLX pin bump, `cuda_byte_identity.rs` fails if it moves). Rows wider than
// `n_reads * 1024` take the looped kernel at 1024 threads. Narrower ones take
// `rms_norm_small`: 64 threads for one chunk, 128 when the vector count is a
// multiple of 128, 64 when it is a multiple of 64 only and fits eight chunks,
// 128 otherwise.
constexpr int fused_norm_cuda_block(int dim, int n_reads) {
    const int nvec = (dim + n_reads - 1) / n_reads;
    if (dim > n_reads * 1024) {
        return 1024;
    }
    if (dim <= n_reads * 64) {
        return 64;
    }
    if (nvec % 128 == 0) {
        return 128;
    }
    if (nvec % 64 == 0 && nvec <= 512) {
        return 64;
    }
    return 128;
}

// Vectors each thread of a `threads`-wide block owns on the small path,
// MLX's `N_CHUNKS_THREAD`: `ceil(nvec / threads)`, at most 8 by
// `fused_norm_cuda_block`. 0 for a row that takes the looped kernel, where a
// thread walks its vectors in a loop and keeps none in registers.
constexpr int fused_norm_cuda_chunks(int dim, int n_reads, int threads) {
    if (dim > n_reads * 1024) {
        return 0;
    }
    const int nvec = (dim + n_reads - 1) / n_reads;
    return (nvec + threads - 1) / threads;
}

// Most blocks one launch starts: CUDA's limit on `gridDim.x` is 2^31 - 1,
// but MLX's custom-kernel grid is an `int` count of threads, so `Threads *
// blocks` must fit one. 65535 keeps that below 2^26 at 1024 threads; rows
// past it are walked grid-stride by the body.
constexpr long long FUSED_NORM_CUDA_MAX_BLOCKS = 65535;

} // namespace mlxcel::turbo
