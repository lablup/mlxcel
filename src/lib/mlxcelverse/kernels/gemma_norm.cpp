// Copyright 2026 Lablup Inc.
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

// Fused Gemma sandwich-norm kernels for CUDA and opt-in wave32 HIP.
//
// A Gemma 4 decoder layer normalizes on both sides of each sublayer:
//
//   after_attn = x + post_attention_layernorm(attn)
//   mlp_in     = pre_feedforward_layernorm(after_attn)
//   out        = (after_attn + post_feedforward_layernorm(mlp)) * layer_scalar
//
// Unfused, that is three RMSNorm kernels, two adds and a multiply per layer.
// At decode each of them works on one 5376-wide row (Gemma 4 31B) and is all
// latency: the row and the norm weight are read cold after a 65 MB GEMV has
// passed through L2, and `rms_norm_small` then pays two dependent load rounds
// (6.6 us measured in the model against 1.75 us warm). The two kernels here
// cover the five ops after attention in two launches, each issuing every load
// it needs before its first reduction.
//
// Rounding follows the unfused ops so the results agree with them: MLX's
// `rms_norm_small` scales in fp32, rounds to the activation dtype, and
// multiplies by the weight in that dtype; the add and the multiply round their
// fp32 result to the activation dtype. The sum of squares uses MLX's launch
// shape and block reduction too, so each output is bit-identical to the
// separate ops, and a norm taken here equals the one the next op would take.
//
// One block per row, launched with exactly as many blocks as rows (the row
// count is `gridDim.x`); see the prologue for the two thread layouts.

#include "gemma_norm.h"
#include "kernel_tactics.h"
#include "kernel_port.h"

#include <mlx/fast.h>
#include <mlx/ops.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mlxcel::turbo {

namespace {

// Shared prologue. MLX's `rms_norm_small` runs `Lanes` threads that each load
// `Chunks` 16-byte vectors (`Lanes * i + lane`) and add their squares in
// sequence, then a BlockBroadcastReduce over those `Lanes` threads; `sumsq`
// reproduces exactly that order, so the normalizer is bit-identical to
// `fast::rms_norm`'s whatever the thread layout. Two layouts, by `PerThread`:
//
// - `PerThread == 1`: `Lanes * Chunks` threads, thread `v` owns vector `v`,
//   and `sumsq` stages the row in shared memory so the `Lanes` reducing
//   threads read MLX's vectors. Every vector has its own thread for the loads,
//   which is what a single decode row needs (128 threads of six vectors
//   measured 7% slower decode on Gemma 4 31B).
// - `PerThread == Chunks`: `Lanes` threads, thread `lane` owns MLX's vectors
//   `Lanes * i + lane` in registers and sums them with no staging and one
//   fewer barrier, like `rms_norm_small` itself. The norm weights are read
//   where they are used rather than up front, which keeps the registers to
//   two rows of vectors. With hundreds of prefill rows the GPU is filled by
//   rows rather than by threads per row: at 525 rows of 5376 bf16 on B200,
//   add_norm takes 9.5 us against 15.6 for the one-vector layout (Gemma 4
//   sm_100 report, Step 77).
//
// The row loop runs once per block: an earlier version capped the grid at
// 1024 blocks and strided over rows computed from `h_shape`, and that form
// alone cost 525-row launches 16.4 against 9.5 us.
//
// Thread `lid` owns vectors `lid + k * threads` for `k < PerThread`.
constexpr const char* GEMMA_NORM_REDUCE = R"(
    const uint32_t lid = threadIdx.x;
    constexpr uint32_t dim = (uint32_t)Dim;
    constexpr uint32_t lanes = (uint32_t)Lanes;
    constexpr uint32_t chunks = (uint32_t)Chunks;
    constexpr uint32_t pt = (uint32_t)PerThread;
    constexpr uint32_t threads = lanes * chunks / pt;
    constexpr int NR = 16 / (int)sizeof(T);
    constexpr uint32_t nvec = dim / (uint32_t)NR;
    static_assert(pt == 1u || pt == chunks, "PerThread is 1 or Chunks");
    static_assert(dim % (uint32_t)NR == 0u, "rows are whole 16-byte vectors");
    __shared__ float red[32];
    __shared__ AlignedVector<T, NR> xs[pt == 1u ? lanes * chunks : 1u];
    const uint32_t wrank = threadIdx.x % 32u;
    const uint32_t wgroup = threadIdx.x / 32u;
    auto block_sum = [&](float acc) -> float {
        float r = mlxcel_warp_sum(acc);
        if constexpr (lanes > 32u) {
            if (wrank == 0 && wgroup < lanes / 32u) {
                red[wgroup] = r;
            }
            __syncthreads();
            r = wrank < lanes / 32u ? red[wrank] : 0.0f;
            r = mlxcel_warp_sum(r);
        }
        __syncthreads();
        return r;
    };
    auto sumsq = [&](const AlignedVector<T, NR>* x) -> float {
        float acc = 0.0f;
        if constexpr (pt == 1u) {
            xs[lid] = x[0];
            __syncthreads();
            if (lid < lanes) {
                #pragma unroll
                for (uint32_t i = 0; i < chunks; i++) {
                    const uint32_t v = lanes * i + lid;
                    if (v < nvec) {
                        #pragma unroll
                        for (int j = 0; j < NR; j++) {
                            const float t = (float)xs[v][j];
                            acc += t * t;
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < chunks; i++) {
                if (lanes * i + lid < nvec) {
                    #pragma unroll
                    for (int j = 0; j < NR; j++) {
                        const float t = (float)x[i][j];
                        acc += t * t;
                    }
                }
            }
        }
        return block_sum(acc);
    };
    // Unguarded 16-byte accesses for the fast path, taken when every buffer
    // is 16-byte aligned (checked once per launch, see `vec_ok`). MLX's
    // `load_vector(p, i, size, fallback)` tests alignment and bounds at every
    // load and keeps an element-wise fallback beside each one, which held a
    // lane-layout thread at 148 registers (three 128-thread blocks an SM) and
    // ran 16K rows of 5376 at 2.3 TB/s on a B200 (Report Step 86).
    auto ldv = [&](const T* p, uint32_t v) -> AlignedVector<T, NR> {
        if (v < nvec) {
            return *reinterpret_cast<const AlignedVector<T, NR>*>(p + (size_t)v * NR);
        }
        AlignedVector<T, NR> z;
        #pragma unroll
        for (int j = 0; j < NR; j++) {
            z[j] = T(0);
        }
        return z;
    };
    auto stv = [&](T* p, uint32_t v, const AlignedVector<T, NR>& x) {
        if (v < nvec) {
            *reinterpret_cast<AlignedVector<T, NR>*>(p + (size_t)v * NR) = x;
        }
    };
    auto vec_ok = [](const void* p) {
        return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
    };
    // Slow path for unaligned buffers: element-wise, not unrolled, so it
    // costs the fast path no registers. The sum of squares reads the row
    // from global memory in the same lane and chunk order as `sumsq`, after
    // a barrier, so a row this block has just written is visible to it.
    auto sumsq_g = [&](const T* p) -> float {
        __syncthreads();
        float acc = 0.0f;
        if (lid < lanes) {
            #pragma unroll 1
            for (uint32_t i = 0; i < chunks; i++) {
                const uint32_t v = lanes * i + lid;
                if (v < nvec) {
                    #pragma unroll 1
                    for (int j = 0; j < NR; j++) {
                        const float t = (float)p[(size_t)v * NR + j];
                        acc += t * t;
                    }
                }
            }
        }
        return block_sum(acc);
    };
    // One block per row; eps comes from the template, because scalar arrays
    // built per call live in the CUDA scalar pool (managed memory), and on a
    // discrete GPU each read of one was a PCIe round trip in the decode chain.
    const uint64_t rows = gridDim.x;
)";

// The residual is read where it is added rather than with `h`, and each
// output vector is stored as soon as it is formed, so a lane-layout thread
// holds one row of vectors instead of two (148 to 80 registers in a
// standalone build). A decode row (one vector a thread) still issues the
// residual load with `h`, before the first reduction.
constexpr const char* GEMMA_NORM_ADD_NORM_BODY = R"(
    const float e1 = __int_as_float(Eps1Bits);
    const float e2 = __int_as_float(Eps2Bits);
    const bool fast = vec_ok(h) && vec_ok(residual) && vec_ok(w1) && vec_ok(w2) &&
        vec_ok(new_residual) && vec_ok(normed);
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t base = row * (uint64_t)dim;
        if (fast) {
            AlignedVector<T, NR> hv[pt];
            #pragma unroll
            for (uint32_t k = 0; k < pt; k++) {
                hv[k] = ldv(h + base, lid + k * threads);
            }
            AlignedVector<T, NR> r1p, g1p, g2p;
            if constexpr (pt == 1u) {
                r1p = ldv(residual + base, lid);
                g1p = ldv(w1, lid);
                g2p = ldv(w2, lid);
            }
            const float n1 = rsqrtf(sumsq(hv) / (float)dim + e1);
            #pragma unroll
            for (uint32_t k = 0; k < pt; k++) {
                const uint32_t v = lid + k * threads;
                const AlignedVector<T, NR> g1 = pt == 1u ? g1p : ldv(w1, v);
                const AlignedVector<T, NR> rv = pt == 1u ? r1p : ldv(residual + base, v);
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    const T y = (T)((float)hv[k][j] * n1);
                    const T nn = (T)((float)g1[j] * (float)y);
                    hv[k][j] = (T)((float)rv[j] + (float)nn);
                }
                stv(new_residual + base, v, hv[k]);
            }
            const float n2 = rsqrtf(sumsq(hv) / (float)dim + e2);
            #pragma unroll
            for (uint32_t k = 0; k < pt; k++) {
                const uint32_t v = lid + k * threads;
                const AlignedVector<T, NR> g2 = pt == 1u ? g2p : ldv(w2, v);
                AlignedVector<T, NR> o;
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    const T y = (T)((float)hv[k][j] * n2);
                    o[j] = (T)((float)g2[j] * (float)y);
                }
                stv(normed + base, v, o);
            }
        } else {
            const float n1 = rsqrtf(sumsq_g(h + base) / (float)dim + e1);
            #pragma unroll 1
            for (uint32_t k = 0; k < pt; k++) {
                const uint32_t v = lid + k * threads;
                if (v < nvec) {
                    #pragma unroll 1
                    for (int j = 0; j < NR; j++) {
                        const size_t i = base + (size_t)v * NR + j;
                        const T y = (T)((float)h[i] * n1);
                        const T nn = (T)((float)w1[(size_t)v * NR + j] * (float)y);
                        new_residual[i] = (T)((float)residual[i] + (float)nn);
                    }
                }
            }
            const float n2 = rsqrtf(sumsq_g(new_residual + base) / (float)dim + e2);
            #pragma unroll 1
            for (uint32_t k = 0; k < pt; k++) {
                const uint32_t v = lid + k * threads;
                if (v < nvec) {
                    #pragma unroll 1
                    for (int j = 0; j < NR; j++) {
                        const size_t i = base + (size_t)v * NR + j;
                        const T y = (T)((float)new_residual[i] * n2);
                        normed[i] = (T)((float)w2[(size_t)v * NR + j] * (float)y);
                    }
                }
            }
        }
    }
)";

constexpr const char* GEMMA_NORM_ADD_SCALE_BODY = R"(
    const float e = __int_as_float(EpsBits);
    const float sc = (float)scale[0];
    const bool fast = vec_ok(h) && vec_ok(residual) && vec_ok(w) && vec_ok(out);
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t base = row * (uint64_t)dim;
        if (fast) {
            AlignedVector<T, NR> hv[pt];
            #pragma unroll
            for (uint32_t k = 0; k < pt; k++) {
                hv[k] = ldv(h + base, lid + k * threads);
            }
            AlignedVector<T, NR> r1p, gp;
            if constexpr (pt == 1u) {
                r1p = ldv(residual + base, lid);
                gp = ldv(w, lid);
            }
            const float n = rsqrtf(sumsq(hv) / (float)dim + e);
            #pragma unroll
            for (uint32_t k = 0; k < pt; k++) {
                const uint32_t v = lid + k * threads;
                const AlignedVector<T, NR> g = pt == 1u ? gp : ldv(w, v);
                const AlignedVector<T, NR> rv = pt == 1u ? r1p : ldv(residual + base, v);
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    const T y = (T)((float)hv[k][j] * n);
                    const T nn = (T)((float)g[j] * (float)y);
                    const T a = (T)((float)rv[j] + (float)nn);
                    hv[k][j] = (T)((float)a * sc);
                }
                stv(out + base, v, hv[k]);
            }
        } else {
            const float n = rsqrtf(sumsq_g(h + base) / (float)dim + e);
            #pragma unroll 1
            for (uint32_t k = 0; k < pt; k++) {
                const uint32_t v = lid + k * threads;
                if (v < nvec) {
                    #pragma unroll 1
                    for (int j = 0; j < NR; j++) {
                        const size_t i = base + (size_t)v * NR + j;
                        const T y = (T)((float)h[i] * n);
                        const T nn = (T)((float)w[(size_t)v * NR + j] * (float)y);
                        const T a = (T)((float)residual[i] + (float)nn);
                        out[i] = (T)((float)a * sc);
                    }
                }
            }
        }
    }
)";

// The add_scale body followed by the next decoder layer's input RMSNorm of its
// output, so the next layer does not start with a separate `rms_norm_small`
// launch that reads the row back.
constexpr const char* GEMMA_NORM_ADD_SCALE_NORM_BODY = R"(
    const float e = __int_as_float(EpsBits);
    const float e2 = __int_as_float(Eps2Bits);
    const float sc = (float)scale[0];
    const bool fast = vec_ok(h) && vec_ok(residual) && vec_ok(w) && vec_ok(w2) &&
        vec_ok(out) && vec_ok(normed);
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t base = row * (uint64_t)dim;
        if (fast) {
            AlignedVector<T, NR> hv[pt];
            #pragma unroll
            for (uint32_t k = 0; k < pt; k++) {
                hv[k] = ldv(h + base, lid + k * threads);
            }
            AlignedVector<T, NR> r1p, gp, g2p;
            if constexpr (pt == 1u) {
                r1p = ldv(residual + base, lid);
                gp = ldv(w, lid);
                g2p = ldv(w2, lid);
            }
            const float n = rsqrtf(sumsq(hv) / (float)dim + e);
            #pragma unroll
            for (uint32_t k = 0; k < pt; k++) {
                const uint32_t v = lid + k * threads;
                const AlignedVector<T, NR> g = pt == 1u ? gp : ldv(w, v);
                const AlignedVector<T, NR> rv = pt == 1u ? r1p : ldv(residual + base, v);
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    const T y = (T)((float)hv[k][j] * n);
                    const T nn = (T)((float)g[j] * (float)y);
                    const T a = (T)((float)rv[j] + (float)nn);
                    hv[k][j] = (T)((float)a * sc);
                }
                stv(out + base, v, hv[k]);
            }
            const float n2 = rsqrtf(sumsq(hv) / (float)dim + e2);
            #pragma unroll
            for (uint32_t k = 0; k < pt; k++) {
                const uint32_t v = lid + k * threads;
                const AlignedVector<T, NR> g2 = pt == 1u ? g2p : ldv(w2, v);
                AlignedVector<T, NR> o;
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    const T y = (T)((float)hv[k][j] * n2);
                    o[j] = (T)((float)g2[j] * (float)y);
                }
                stv(normed + base, v, o);
            }
        } else {
            const float n = rsqrtf(sumsq_g(h + base) / (float)dim + e);
            #pragma unroll 1
            for (uint32_t k = 0; k < pt; k++) {
                const uint32_t v = lid + k * threads;
                if (v < nvec) {
                    #pragma unroll 1
                    for (int j = 0; j < NR; j++) {
                        const size_t i = base + (size_t)v * NR + j;
                        const T y = (T)((float)h[i] * n);
                        const T nn = (T)((float)w[(size_t)v * NR + j] * (float)y);
                        const T a = (T)((float)residual[i] + (float)nn);
                        out[i] = (T)((float)a * sc);
                    }
                }
            }
            const float n2 = rsqrtf(sumsq_g(out + base) / (float)dim + e2);
            #pragma unroll 1
            for (uint32_t k = 0; k < pt; k++) {
                const uint32_t v = lid + k * threads;
                if (v < nvec) {
                    #pragma unroll 1
                    for (int j = 0; j < NR; j++) {
                        const size_t i = base + (size_t)v * NR + j;
                        const T y = (T)((float)out[i] * n2);
                        normed[i] = (T)((float)w2[(size_t)v * NR + j] * (float)y);
                    }
                }
            }
        }
    }
)";

constexpr const char* GEMMA_NORM_HEADER = R"(
__device__ __forceinline__ float mlxcel_warp_sum(float v) {
    // Butterfly over the 32 lanes with __shfl_xor_sync, the same order and
    // operand order as cooperative_groups::reduce on a 32-wide tile (no
    // toolkit header needed at run time, see scripts/ci/check_nvrtc_headers.py).
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v = v + __shfl_xor_sync(0xffffffffu, v, m);
    }
    return v;
}
)";

int float_bits(float f) {
    int i;
    std::memcpy(&i, &f, sizeof(i));
    return i;
}

struct KernelHolder {
    std::optional<mlx::core::fast::CustomKernelFunction> kernel;
    std::once_flag flag;
};

mlx::core::fast::CustomKernelFunction& add_norm_kernel() {
    static KernelHolder holder;
    std::call_once(holder.flag, [] {
        holder.kernel = mlx::core::fast::cuda_kernel(
            "mlxcel_gemma_norm_add_norm_v2",
            {"h", "residual", "w1", "w2"},
            {"new_residual", "normed"},
            std::string(GEMMA_NORM_REDUCE) + GEMMA_NORM_ADD_NORM_BODY,
            GEMMA_NORM_HEADER);
    });
    return *holder.kernel;
}

mlx::core::fast::CustomKernelFunction& add_scale_kernel() {
    static KernelHolder holder;
    std::call_once(holder.flag, [] {
        holder.kernel = mlx::core::fast::cuda_kernel(
            "mlxcel_gemma_norm_add_scale_v2",
            {"h", "residual", "w", "scale"},
            {"out"},
            std::string(GEMMA_NORM_REDUCE) + GEMMA_NORM_ADD_SCALE_BODY,
            GEMMA_NORM_HEADER);
    });
    return *holder.kernel;
}

mlx::core::fast::CustomKernelFunction& add_scale_norm_kernel() {
    static KernelHolder holder;
    std::call_once(holder.flag, [] {
        holder.kernel = mlx::core::fast::cuda_kernel(
            "mlxcel_gemma_norm_add_scale_norm_v2",
            {"h", "residual", "w", "scale", "w2"},
            {"out", "normed"},
            std::string(GEMMA_NORM_REDUCE) + GEMMA_NORM_ADD_SCALE_NORM_BODY,
            GEMMA_NORM_HEADER);
    });
    return *holder.kernel;
}

#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
// Match the ROCm rms_norm_row tree: 256 logical lanes, four consecutive
// values per lane, then eight wave32 sums. Both GemmaNormLane tactics keep
// this exact reduction. Only the pointwise passes change ownership: 512
// threads x 2 values for tactic 0, 256 x 4 for tactic 1. Every thread reaches
// every barrier, including the extra waves that only help with output.
constexpr const char* HIP_REDUCE = R"(
    #if (defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32) || \
        (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32)
    #error "Gemma RMSNorm requires wave32"
    #endif
    const uint32_t dim = (uint32_t)w_shape[0];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % 32u;
    const uint32_t wave = tid / 32u;
    const uint64_t base = (uint64_t)blockIdx.x * dim;
    constexpr uint32_t reads = PerThread == 1 ? 2u : 4u;
    __shared__ float sums[8];
    auto inv_rms = [&](const T* x, float eps) {
        float acc = 0.0f;
        if (tid < 256u) {
            for (uint32_t i = tid * 4; i < dim; i += 1024u) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v = (float)x[base + i + j];
                    acc += v * v;
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                acc += __shfl_xor(acc, offset, 32);
            if (lane == 0) sums[wave] = acc;
        }
        __syncthreads();
        if (wave == 0) {
            acc = lane < 8 ? sums[lane] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                acc += __shfl_xor(acc, offset, 32);
            if (lane == 0) sums[0] = 1.0f / sqrtf(acc / dim + eps);
        }
        __syncthreads();
        return sums[0];
    };
)";

// Compose just the inputs and stores used by each variant. The Gemma 2/3
// wrappers already supply 1+w and a unit scale for the plain residual add.
template <bool Scale, bool Next>
mlx::core::fast::CustomKernelFunction& hip_norm_kernel() {
    static auto kernel = [] {
        std::vector<std::string> inputs{"h", "residual", "w"};
        std::vector<std::string> outputs{"out"};
        std::string source = HIP_REDUCE;
        if constexpr (Scale) {
            inputs.emplace_back("scale");
            source += "const float eps = __int_as_float(EpsBits);\n";
        } else {
            source += "const float eps = __int_as_float(Eps1Bits);\n";
        }
        source += R"(
            // The eager RMSNorm stores its product before the add. hipRTC
            // otherwise contracts the half multiply and add across the
            // assignment, losing that rounding boundary. Keep the intrinsic
            // dependent on the scalar type since hip_bfloat16 has no overload.
            auto add_weighted = [](auto r, auto gain, auto y) {
                if constexpr (__is_same(decltype(y), __half)) {
                    return __hadd_rn(r, __hmul_rn(gain, y));
                } else {
                    return r + gain * y;
                }
            };
            const float inv = inv_rms(h, eps);
            for (uint32_t i = tid * reads; i < dim; i += 1024u) {
                #pragma unroll
                for (uint32_t j = 0; j < reads; ++j) {
                    const uint32_t d = i + j;
                    const T y = (T)((float)h[base + d] * inv);
                    const T sum = add_weighted(residual[base + d], w[d], y);
        )";
        source += Scale ? "out[base + d] = sum * scale[0];" : "out[base + d] = sum;";
        source += "}}\n";
        if constexpr (Next) {
            inputs.emplace_back("w2");
            outputs.emplace_back("normed");
            source += R"(
                // The preceding stores also publish the residual to the
                // caller. Synchronize before the reducer reads other lanes.
                __syncthreads();
                const float inv2 = inv_rms(out, __int_as_float(Eps2Bits));
                for (uint32_t i = tid * reads; i < dim; i += 1024u) {
                    #pragma unroll
                    for (uint32_t j = 0; j < reads; ++j) {
                        const uint32_t d = i + j;
                        const T y = (T)((float)out[base + d] * inv2);
                        normed[base + d] = w2[d] * y;
                    }
                }
            )";
        }
        return mlx::core::fast::hip_kernel(
            !Scale ? "mlxcel_gemma_norm_add_norm_hip" :
            Next ? "mlxcel_gemma_norm_add_scale_norm_hip" :
                   "mlxcel_gemma_norm_add_scale_hip",
            inputs, outputs, source);
    }();
    return kernel;
}
#endif

constexpr KernelPorts add_norm_ports{
    .cuda = add_norm_kernel,
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    .rocm = hip_norm_kernel<false, true>,
#endif
};
constexpr KernelPorts add_scale_ports{
    .cuda = add_scale_kernel,
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    .rocm = hip_norm_kernel<true, false>,
#endif
};
constexpr KernelPorts add_scale_norm_ports{
    .cuda = add_scale_norm_kernel,
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    .rocm = hip_norm_kernel<true, true>,
#endif
};

// Lanes and vectors per lane for a row of `dim` elements in 16-byte vectors,
// chosen exactly as MLX's `dispatch_num_chunks` chooses them for
// `rms_norm_small` (mlx/backend/cuda/rms_norm.cu), so that `sumsq` adds the
// same elements in the same order. 5376 wide in bf16 is 128 lanes of six
// vectors. An earlier version summed over 672 one-vector lanes, which moved
// the last bit of a normalizer at some rows.
std::pair<int, int> launch_shape(int dim, int n_reads) {
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    // A fixed 512 or 256 threads, selected by per_thread_vectors.
    return {256, 2};
#else
    const int nvec = (dim + n_reads - 1) / n_reads;
    if (dim <= n_reads * 64) {
        return {64, 1};
    }
    if (nvec % 128 == 0 && nvec / 128 <= 8) {
        return {128, nvec / 128};
    }
    if (nvec % 64 == 0 && nvec / 64 <= 8) {
        return {64, nvec / 64};
    }
    return {128, (nvec + 127) / 128};
#endif
}

// Vectors per thread for `rows` rows: one (a thread per vector) for decode-
// sized batches, `chunks` (a thread per MLX lane) once there are enough rows
// to fill the GPU with blocks. `MLXCEL_GEMMA_NORM_LANE_ROWS` overrides the
// threshold (0 keeps one vector per thread at every size). The threshold was
// 64, which put a 64-row decode step on the lane layout: 12.4 and 13.2 us
// for add_norm and add_scale_norm on Gemma 4 31B (B200) against 5.1 and 5.8
// with a thread per vector (Report Step 85). Prefill chunks of 512 rows and
// more keep the lane layout. Without the env override, a tuned choice for this
// width and row bucket (`kernel_tactics.h`: 1 lane layout, 0 a thread per
// vector) wins over the 128-row threshold.
int per_thread_vectors(std::int64_t rows, int chunks, int dim) {
    static const std::int64_t threshold = [] {
        const char* v = std::getenv("MLXCEL_GEMMA_NORM_LANE_ROWS");
        return v != nullptr ? std::atoll(v) : std::int64_t{-1};
    }();
    if (threshold < 0) {
        const int tuned =
            mlxcel::tactics::kernel_tactic(mlxcel::tactics::Op::GemmaNormLane, dim, rows);
        if (tuned == 0 || tuned == 1) {
            return tuned == 1 ? chunks : 1;
        }
        return rows >= 128 ? chunks : 1;
    }
    return threshold > 0 && rows >= threshold ? chunks : 1;
}

bool eligible(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    std::initializer_list<const mlx::core::array*> same_dtype) {
    using mlx::core::Dtype;
    if (!gemma_norm_fused_available()) {
        return false;
    }
    const Dtype t = h.dtype();
    if (t != mlx::core::bfloat16 && t != mlx::core::float16) {
        return false;
    }
    if (residual.dtype() != t || residual.shape() != h.shape() || h.ndim() < 1) {
        return false;
    }
    const int dim = h.shape().back();
    // At most 8192 wide, the widths MLX itself serves with `rms_norm_small`
    // (at most eight vectors per lane at 128 lanes), so the launch shape and
    // the reduction order can be MLX's.
    if (dim <= 0 || dim % 8 != 0 || dim > 8192 || h.size() == 0) {
        return false;
    }
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    constexpr bool hip = true;
#else
    constexpr bool hip = false;
#endif
    if (hip && (!h.flags().row_contiguous || !residual.flags().row_contiguous ||
                h.size() / dim > std::numeric_limits<int>::max() / 512)) {
        return false;
    }
    for (const auto* a : same_dtype) {
        if (a->dtype() != t || (hip && !a->flags().row_contiguous)) {
            return false;
        }
    }
    return true;
}

} // namespace

bool gemma_norm_fused_available() {
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    static const bool enabled = [] {
        const char* v = std::getenv("MLXCEL_GEMMA_FUSED_NORMS");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!enabled) {
        return false;
    }
#endif
    return mlx::core::default_device() == mlx::core::Device::gpu &&
        has_kernel_port(add_norm_ports) && has_kernel_port(add_scale_ports) &&
        has_kernel_port(add_scale_norm_ports);
}

std::vector<mlx::core::array> gemma_norm_add_norm(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    const mlx::core::array& w1,
    float eps1,
    const mlx::core::array& w2,
    float eps2) {
    using mlx::core::fast::TemplateArg;
    if (!eligible(h, residual, {&w1, &w2})) {
        return {};
    }
    const int dim = h.shape().back();
    if (w1.ndim() != 1 || w2.ndim() != 1 || w1.shape(0) != dim ||
        w2.shape(0) != dim) {
        return {};
    }
    const auto rows = static_cast<std::int64_t>(h.size() / dim);
    auto [lanes, chunks] = launch_shape(dim, 8);
    const int per_thread = per_thread_vectors(rows, chunks, dim);
    const int threads = lanes * chunks / per_thread;
    const std::int64_t blocks = rows;
    std::vector<std::pair<std::string, TemplateArg>> template_args = {
        // Every input whose dtype can vary names it (`make
        // verify-kernel-dtype-keys`): h, residual, w1 and w2 share `T`.
        {"T", h.dtype()},
        {"Dim", dim},
        {"Lanes", lanes},
        {"Chunks", chunks},
        {"PerThread", per_thread},
        {"Eps1Bits", float_bits(eps1)},
        {"Eps2Bits", float_bits(eps2)},
    };
    return select_kernel_port(
        "gemma_norm_add_norm", "separate Gemma ops", add_norm_ports)(
        {h, residual, w1, w2},
        {h.shape(), h.shape()},
        {h.dtype(), h.dtype()},
        std::make_tuple(threads * static_cast<int>(blocks), 1, 1),
        std::make_tuple(threads, 1, 1),
        template_args,
        std::nullopt,
        false,
        mlx::core::StreamOrDevice{});
}

std::vector<mlx::core::array> gemma_norm_add_scale(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    const mlx::core::array& w,
    float eps,
    const mlx::core::array& scale) {
    using mlx::core::fast::TemplateArg;
    if (!eligible(h, residual, {&w, &scale})) {
        return {};
    }
    const int dim = h.shape().back();
    if (w.ndim() != 1 || w.shape(0) != dim || scale.size() != 1) {
        return {};
    }
    const auto rows = static_cast<std::int64_t>(h.size() / dim);
    auto [lanes, chunks] = launch_shape(dim, 8);
    const int per_thread = per_thread_vectors(rows, chunks, dim);
    const int threads = lanes * chunks / per_thread;
    const std::int64_t blocks = rows;
    std::vector<std::pair<std::string, TemplateArg>> template_args = {
        // h, residual, w and scale share `T` (checked by `eligible`).
        {"T", h.dtype()},
        {"Dim", dim},
        {"Lanes", lanes},
        {"Chunks", chunks},
        {"PerThread", per_thread},
        {"EpsBits", float_bits(eps)},
    };
    return select_kernel_port(
        "gemma_norm_add_scale", "separate Gemma ops", add_scale_ports)(
        {h, residual, w, mlx::core::reshape(scale, {1})},
        {h.shape()},
        {h.dtype()},
        std::make_tuple(threads * static_cast<int>(blocks), 1, 1),
        std::make_tuple(threads, 1, 1),
        template_args,
        std::nullopt,
        false,
        mlx::core::StreamOrDevice{});
}

std::vector<mlx::core::array> gemma_norm_add_scale_norm(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    const mlx::core::array& w,
    float eps,
    const mlx::core::array& scale,
    const mlx::core::array& w2,
    float eps2) {
    using mlx::core::fast::TemplateArg;
    if (!eligible(h, residual, {&w, &scale, &w2})) {
        return {};
    }
    const int dim = h.shape().back();
    if (w.ndim() != 1 || w.shape(0) != dim || w2.ndim() != 1 ||
        w2.shape(0) != dim || scale.size() != 1) {
        return {};
    }
    const auto rows = static_cast<std::int64_t>(h.size() / dim);
    auto [lanes, chunks] = launch_shape(dim, 8);
    const int per_thread = per_thread_vectors(rows, chunks, dim);
    const int threads = lanes * chunks / per_thread;
    const std::int64_t blocks = rows;
    std::vector<std::pair<std::string, TemplateArg>> template_args = {
        // h, residual, w, scale and w2 share `T` (checked by `eligible`).
        {"T", h.dtype()},
        {"Dim", dim},
        {"Lanes", lanes},
        {"Chunks", chunks},
        {"PerThread", per_thread},
        {"EpsBits", float_bits(eps)},
        {"Eps2Bits", float_bits(eps2)},
    };
    return select_kernel_port(
        "gemma_norm_add_scale_norm", "separate Gemma ops", add_scale_norm_ports)(
        {h, residual, w, mlx::core::reshape(scale, {1}), w2},
        {h.shape(), h.shape()},
        {h.dtype(), h.dtype()},
        std::make_tuple(threads * static_cast<int>(blocks), 1, 1),
        std::make_tuple(threads, 1, 1),
        template_args,
        std::nullopt,
        false,
        mlx::core::StreamOrDevice{});
}

} // namespace mlxcel::turbo
