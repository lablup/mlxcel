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

// Per-head RMSNorm plus RoPE over `[B, L, H * D]` projections, CUDA and wave32 HIP:
// batched decode (L = 1) and uniform prefill chunks (token `t` of row `b` at
// position offsets[b] + t).
//
// Gemma 4 attention normalizes every query, key and value head and rotates
// the queries and keys. Unfused, a decode step at batch 8 of Gemma 4 31B ran
// three `rms_norm_small` launches (q, k, v), two `rope` launches and a
// contiguous copy per layer, about 180 norm and 120 rope launches of 3 to 7 us
// each, all latency (Gemma 4 sm_100 report, Step 66). Here one block per head
// row loads it once, normalizes, and rotates it from shared memory, and
// writes the heads straight into the `[B, H, L, D]` layout attention reads:
// one launch for the queries and one for the keys and values.
//
// Rounding follows the unfused ops so the results agree with them. The norm
// reproduces MLX's `rms_norm_small` at widths up to 64 vectors (one vector per
// lane, 64 lanes, the block reduction of gemma_norm.cpp), scales in fp32,
// rounds to the activation dtype and multiplies by the weight in that dtype.
// The rotation is MLX's CUDA `rope` kernel expression for expression: angle
// `scale * position * inv_freq`, `inv_freq = exp2(-(i / half) * log2(base))`
// or `1.0 / freqs[i]`, `x1 * cos - x2 * sin` and `x1 * sin + x2 * cos` in fp32.

#include "head_norm_rope.h"
#include "kernel_tactics.h"
#include "kernel_port.h"
#include "head_norm_rope_hip.h"

#include <mlx/fast.h>
#include <mlx/ops.h>

#include <mlx/backend/cuda/cuda.h>
#include <mlx/primitives.h>

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
#include <mlx/backend/cuda/device.h>
#include <mlx/backend/cuda/jit_module.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
namespace mlx::core {
// Defined in the CUDA SDPA overlay (`scaled_dot_product_attention.cpp`).
int64_t mlxcel_sdpa_prefill_rows(int64_t len);
} // namespace mlx::core
#endif

namespace mlxcel::turbo {

namespace {

constexpr const char* HEAD_NORM_ROPE_HEADER = R"(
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

// Section selection of the two launches. The queries take one launch and
// the keys and values another, so the key path still runs beside the longer
// query projection on its own stream, as the separate ops did; one launch for
// all three waited for every projection and made the step slower.
constexpr const char* HEAD_NORM_ROPE_Q_PRELUDE = R"(
    // Block (row, token, head); token `t` sits at position offsets[row] + t.
    // The output may have more token rows than the input (`out_tokens`, the
    // grid's), padded for the attention call; their blocks write nothing.
    constexpr uint32_t groups = (uint32_t)Heads / (uint32_t)Hpb;
    const uint32_t out_tokens = gridDim.x / ((uint32_t)q_shape[0] * groups);
    const uint32_t bt = blockIdx.x / groups;
    const uint32_t h = (blockIdx.x % groups) * (uint32_t)Hpb + threadIdx.x / (blockDim.x / Hpb);
    const uint32_t row = bt / out_tokens;
    const uint32_t t = bt % out_tokens;
    if (t >= (uint32_t)q_shape[1]) {
        return;
    }
    const uint32_t tokens = out_tokens;
    const T* src = q + (int64_t)row * q_strides[0] + (int64_t)t * q_strides[1] +
        (int64_t)h * (uint32_t)Dim;
    const T* w = q_w;
    T* dst = q_out + (((uint64_t)row * (uint32_t)Heads + h) * tokens + t) * (uint32_t)Dim;
    const float e = __int_as_float(EpsBits);
    const bool plain = false;
)";

constexpr const char* HEAD_NORM_ROPE_KV_PRELUDE = R"(
    const uint32_t hk = (uint32_t)Heads;
    constexpr uint32_t groups = 2u * (uint32_t)Heads / (uint32_t)Hpb;
    // As for the queries, the outputs may have more token rows than the
    // input (`tokens`, the grid's), padded for the attention call. Keys and
    // values are read by every query, so their padding rows are written as
    // zeros, which no softmax weight can turn into a NaN.
    const uint32_t tokens = gridDim.x / ((uint32_t)k_shape[0] * groups);
    const uint32_t bt = blockIdx.x / groups;
    // Hpb divides Heads, so a block holds only key heads or only value heads.
    const uint32_t h = (blockIdx.x % groups) * (uint32_t)Hpb + threadIdx.x / (blockDim.x / Hpb);
    const uint32_t row = bt / tokens;
    const uint32_t t = bt % tokens;
    const bool plain = h >= hk;
    const uint32_t hh = plain ? h - hk : h;
    T* dst = (plain ? v_out : k_out) + (((uint64_t)row * hk + hh) * tokens + t) * (uint32_t)Dim;
    if (t >= (uint32_t)k_shape[1]) {
        const uint32_t per_head = blockDim.x / (uint32_t)Hpb;
        for (uint32_t i = threadIdx.x % per_head; i < (uint32_t)Dim; i += per_head) {
            dst[i] = T(0);
        }
        return;
    }
    const T* src;
    const T* w;
    float e;
    if (!plain) {
        src = k + (int64_t)row * k_strides[0] + (int64_t)t * k_strides[1] +
            (int64_t)h * (uint32_t)Dim;
        w = k_w;
        e = __int_as_float(EpsBits);
    } else {
        src = v + (int64_t)row * v_strides[0] + (int64_t)t * v_strides[1] +
            (int64_t)hh * (uint32_t)Dim;
        w = nullptr;
        e = __int_as_float(EpsVBits);
    }
)";

constexpr const char* HEAD_NORM_ROPE_BODY = R"(
    // Hpb heads a block, 64 threads each; the heads share the token's angles.
    const uint32_t lid = threadIdx.x % 64u;
    const uint32_t grp = threadIdx.x / 64u;
    constexpr uint32_t dim = (uint32_t)Dim;
    constexpr int NR = 16 / (int)sizeof(T);
    constexpr uint32_t nvec = dim / (uint32_t)NR;
    constexpr uint32_t half = (uint32_t)RopeHalf;
    __shared__ float red[Hpb][2];
    __shared__ T sx_all[Hpb][dim];
    T* sx = sx_all[grp];
    const uint32_t wrank = threadIdx.x % 32u;
    const uint32_t wgroup = threadIdx.x / 32u;

    // MLX `rms_norm_small` at <= 64 vectors: 64 lanes of one vector each,
    // squares added in order within the vector, then the block reduction.
    const AlignedVector<T, NR> xv = load_vector<NR>(src, lid, dim, T(0));
    // Values without a norm (Qwen 3, Gemma 3: only q and k are normalized)
    // are copied into the `[B, H, L, D]` layout as they are. A block holds
    // only value heads or only key heads, so the return is block-uniform.
    if constexpr (!VNorm) {
        if (plain) {
            if (lid < nvec) {
                store_vector<NR>(dst, lid, xv, dim);
            }
            return;
        }
    }

    // Each angle once per block, shared by the pair's two outputs and the
    // block's heads, spread over every thread and computed while the loads
    // are in flight (the angles depend only on the row's position).
    __shared__ float cos_t[half];
    __shared__ float sin_t[half];
    if (!plain) {
        const float L = __int_as_float(ScaleBits) * (float)(offsets[row] + (int)t);
        for (uint32_t p = threadIdx.x; p < half; p += blockDim.x) {
            float inv_freq;
            if constexpr (UseFreqs) {
                inv_freq = 1.0 / (double)(float)freqs[p];
            } else {
                const float d = (float)p / (float)half;
                inv_freq = exp2(-d * __int_as_float(Log2BaseBits));
            }
            const float theta = L * inv_freq;
            cos_t[p] = cos(theta);
            sin_t[p] = sin(theta);
        }
    }
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < NR; j++) {
        const float t = (float)xv[j];
        acc += t * t;
    }
    float r = mlxcel_warp_sum(acc);
    if (wrank == 0) {
        red[grp][wgroup % 2u] = r;
    }
    __syncthreads();
    r = wrank < 2u ? red[grp][wrank] : 0.0f;
    r = mlxcel_warp_sum(r);
    const float n = rsqrtf(r / (float)dim + e);

    AlignedVector<T, NR> y;
    if (w != nullptr) {
        const AlignedVector<T, NR> g = load_vector<NR>(w, lid, dim, T(0));
        #pragma unroll
        for (int j = 0; j < NR; j++) {
            const T t = (T)((float)xv[j] * n);
            y[j] = (T)((float)g[j] * (float)t);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < NR; j++) {
            y[j] = (T)((float)xv[j] * n);
        }
    }
    if (plain) {
        if (lid < nvec) {
            store_vector<NR>(dst, lid, y, dim);
        }
        return;
    }

    if (lid < nvec) {
        #pragma unroll
        for (int j = 0; j < NR; j++) {
            sx[lid * NR + j] = y[j];
        }
    }
    __syncthreads();
    if (lid >= nvec) {
        return;
    }
    AlignedVector<T, NR> o;
    #pragma unroll
    for (int j = 0; j < NR; j++) {
        const uint32_t i = lid * NR + j;
        if (i < 2u * half) {
            const uint32_t p = i < half ? i : i - half;
            const float costheta = cos_t[p];
            const float sintheta = sin_t[p];
            const float x1 = (float)sx[p];
            const float x2 = (float)sx[p + half];
            // The FMA sequence of the RoPE overlay's `rope_rotate`, so the
            // result matches `fast::rope` bit for bit (NVRTC left to itself
            // picked a different fma for a few elements in 10^4). Every RoPE
            // kernel there, `rope_single` included, rotates this way since
            // lablup/mlxcel#3825.
            float rx;
            if (i < half) {
                rx = __fmaf_rn(x1, costheta, -__fmul_rn(x2, sintheta));
            } else {
                rx = __fmaf_rn(x1, sintheta, __fmul_rn(x2, costheta));
            }
            o[j] = (T)rx;
        } else {
            o[j] = sx[i];
        }
    }
    store_vector<NR>(dst, lid, o, dim);
)";

// Prefill form (CUDA, more than one token): one warp per head row, `Rpw`
// consecutive tokens a warp, `Hpb` warps (heads) a block. The launch above
// gives each head 64 lanes of one 16-byte vector and finishes one token's
// rows before the block exits, so at head dim 256 half its lanes load nothing
// and an SM keeps about 16 KB of reads in flight; at 16k prefill rows that ran
// at about 1.4 TB/s, bound by read latency (Gemma 4 sm_100 report, Step 121).
// Here every lane loads, and a warp issues the loads of all its tokens before
// it reduces any. The arithmetic is the launch above's, value for value: lane
// l holds vectors l and l + 32, which the 64-lane layout gave to its two
// warps, each vector's squares are added in the same order, each 32-vector
// half is summed by the same butterfly, and the halves are added as that
// layout's second-stage butterfly adds them (lane 0's and lane 1's values,
// every other term zero). The rotation reads its pairs through the warp's
// own shared row, and the angles are the same expressions, once a block.
// The grid is (B * head groups) blocks by out_tokens / Rpw, so the output
// row count is gridDim.y * Rpw.
constexpr const char* HEAD_NORM_ROPE_TOK_Q_PRELUDE = R"(
    constexpr uint32_t groups = (uint32_t)Heads / (uint32_t)Hpb;
    const uint32_t warp = threadIdx.x / 32u;
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t row = blockIdx.x / groups;
    const uint32_t h = (blockIdx.x % groups) * (uint32_t)Hpb + warp;
    const uint32_t out_tokens = gridDim.y * (uint32_t)Rpw;
    const uint32_t t0 = blockIdx.y * (uint32_t)Rpw;
    const uint32_t n_in = (uint32_t)q_shape[1];
    const T* src0 = q + (int64_t)row * q_strides[0] + (int64_t)h * (uint32_t)Dim;
    const int64_t sstride = q_strides[1];
    T* dst0 = q_out + ((uint64_t)row * (uint32_t)Heads + h) * out_tokens * (uint32_t)Dim;
    const T* w = q_w;
    const float e = __int_as_float(EpsBits);
    const bool plain = false;
    const bool zero_pad = false;
)";

constexpr const char* HEAD_NORM_ROPE_TOK_KV_PRELUDE = R"(
    const uint32_t hk = (uint32_t)Heads;
    constexpr uint32_t groups = 2u * (uint32_t)Heads / (uint32_t)Hpb;
    const uint32_t warp = threadIdx.x / 32u;
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t row = blockIdx.x / groups;
    // Hpb divides Heads, so a block holds only key heads or only value heads.
    const uint32_t h = (blockIdx.x % groups) * (uint32_t)Hpb + warp;
    const uint32_t out_tokens = gridDim.y * (uint32_t)Rpw;
    const uint32_t t0 = blockIdx.y * (uint32_t)Rpw;
    const uint32_t n_in = (uint32_t)k_shape[1];
    const bool plain = h >= hk;
    const uint32_t hh = plain ? h - hk : h;
    T* dst0 = (plain ? v_out : k_out) + ((uint64_t)row * hk + hh) * out_tokens * (uint32_t)Dim;
    const T* src0 = plain
        ? v + (int64_t)row * v_strides[0] + (int64_t)hh * (uint32_t)Dim
        : k + (int64_t)row * k_strides[0] + (int64_t)h * (uint32_t)Dim;
    const int64_t sstride = plain ? v_strides[1] : k_strides[1];
    const T* w = plain ? nullptr : k_w;
    const float e = __int_as_float(plain ? EpsVBits : EpsBits);
    // Padding rows of the keys and values are written as zeros, as above.
    const bool zero_pad = true;
)";

constexpr const char* HEAD_NORM_ROPE_TOK_BODY = R"(
    constexpr uint32_t dim = (uint32_t)Dim;
    constexpr int NR = 16 / (int)sizeof(T);
    constexpr uint32_t nvec = dim / (uint32_t)NR;
    constexpr uint32_t vpl = (nvec + 31u) / 32u;
    constexpr uint32_t half = (uint32_t)RopeHalf;
    __shared__ __align__(16) float cos_t[Rpw][half];
    __shared__ __align__(16) float sin_t[Rpw][half];
    __shared__ __align__(16) T sx_all[Hpb][dim];
    T* sx = sx_all[warp];
    // The row's position, read before the head loads so its latency overlaps
    // theirs instead of following them into the angle table's barrier.
    const int pos0 = (int)offsets[row] + (int)t0;

    AlignedVector<T, NR> xv[Rpw][vpl];
    #pragma unroll
    for (int r = 0; r < Rpw; r++) {
        const uint32_t t = t0 + (uint32_t)r;
        #pragma unroll
        for (uint32_t c = 0; c < vpl; c++) {
            const uint32_t vi = lane + 32u * c;
            if (t < n_in && vi < nvec) {
                xv[r][c] = load_vector<NR>(src0 + (int64_t)t * sstride, vi, dim, T(0));
            } else {
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    xv[r][c][j] = T(0);
                }
            }
        }
    }
    AlignedVector<T, NR> gw[vpl];
    if (w != nullptr) {
        #pragma unroll
        for (uint32_t c = 0; c < vpl; c++) {
            const uint32_t vi = lane + 32u * c;
            if (vi < nvec) {
                gw[c] = load_vector<NR>(w, vi, dim, T(0));
            }
        }
    }
    // `plain` is block-uniform, so is this barrier.
    const bool rope = !plain;
    if (rope) {
        for (uint32_t idx = threadIdx.x; idx < (uint32_t)Rpw * half; idx += blockDim.x) {
            const uint32_t r = idx / half;
            const uint32_t p = idx % half;
            const float L = __int_as_float(ScaleBits) * (float)(pos0 + (int)r);
            float inv_freq;
            if constexpr (UseFreqs) {
                inv_freq = 1.0 / (double)(float)freqs[p];
            } else {
                const float d = (float)p / (float)half;
                inv_freq = exp2(-d * __int_as_float(Log2BaseBits));
            }
            const float theta = L * inv_freq;
            cos_t[r][p] = cos(theta);
            sin_t[r][p] = sin(theta);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < Rpw; r++) {
        const uint32_t t = t0 + (uint32_t)r;
        T* dst = dst0 + (uint64_t)t * dim;
        if (t >= n_in) {
            // Warp-uniform: every lane of the warp is on token t.
            if (zero_pad && t < out_tokens) {
                AlignedVector<T, NR> z;
                #pragma unroll
                for (int j = 0; j < NR; j++) {
                    z[j] = T(0);
                }
                #pragma unroll
                for (uint32_t c = 0; c < vpl; c++) {
                    if (lane + 32u * c < nvec) {
                        store_vector<NR>(dst, lane + 32u * c, z, dim);
                    }
                }
            }
            continue;
        }
        if constexpr (!VNorm) {
            if (plain) {
                #pragma unroll
                for (uint32_t c = 0; c < vpl; c++) {
                    if (lane + 32u * c < nvec) {
                        store_vector<NR>(dst, lane + 32u * c, xv[r][c], dim);
                    }
                }
                continue;
            }
        }
        float half_sum[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint32_t c = 0; c < vpl; c++) {
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < NR; j++) {
                const float v = (float)xv[r][c][j];
                acc += v * v;
            }
            half_sum[c] = mlxcel_warp_sum(acc);
        }
        const float n = rsqrtf((half_sum[0] + half_sum[1]) / (float)dim + e);
        AlignedVector<T, NR> y[vpl];
        #pragma unroll
        for (uint32_t c = 0; c < vpl; c++) {
            #pragma unroll
            for (int j = 0; j < NR; j++) {
                if (w != nullptr) {
                    const T tn = (T)((float)xv[r][c][j] * n);
                    y[c][j] = (T)((float)gw[c][j] * (float)tn);
                } else {
                    y[c][j] = (T)((float)xv[r][c][j] * n);
                }
            }
        }
        if (!rope) {
            #pragma unroll
            for (uint32_t c = 0; c < vpl; c++) {
                if (lane + 32u * c < nvec) {
                    store_vector<NR>(dst, lane + 32u * c, y[c], dim);
                }
            }
            continue;
        }
        #pragma unroll
        for (uint32_t c = 0; c < vpl; c++) {
            const uint32_t vi = lane + 32u * c;
            if (vi < nvec) {
                *reinterpret_cast<AlignedVector<T, NR>*>(sx + vi * NR) = y[c];
            }
        }
        __syncwarp();
        #pragma unroll
        for (uint32_t c = 0; c < vpl; c++) {
            const uint32_t vi = lane + 32u * c;
            if (vi >= nvec) {
                continue;
            }
            AlignedVector<T, NR> o;
            if constexpr (half % (uint32_t)NR == 0u) {
                // A vector lies wholly in one half of the rotated dims or
                // past them, so its pairs are one partner vector: one 16-byte
                // shared read, and the angles as float4s.
                const uint32_t i0 = vi * (uint32_t)NR;
                if (i0 < 2u * half) {
                    const bool lo = i0 < half;
                    const uint32_t p0 = lo ? i0 : i0 - half;
                    const AlignedVector<T, NR> pv =
                        *reinterpret_cast<const AlignedVector<T, NR>*>(sx + (lo ? i0 + half : p0));
                    float cs[NR];
                    float sn[NR];
                    #pragma unroll
                    for (int j = 0; j < NR; j += 4) {
                        *reinterpret_cast<float4*>(cs + j) = *reinterpret_cast<const float4*>(&cos_t[r][p0 + j]);
                        *reinterpret_cast<float4*>(sn + j) = *reinterpret_cast<const float4*>(&sin_t[r][p0 + j]);
                    }
                    #pragma unroll
                    for (int j = 0; j < NR; j++) {
                        const float x1 = lo ? (float)y[c][j] : (float)pv[j];
                        const float x2 = lo ? (float)pv[j] : (float)y[c][j];
                        float rx;
                        if (lo) {
                            rx = __fmaf_rn(x1, cs[j], -__fmul_rn(x2, sn[j]));
                        } else {
                            rx = __fmaf_rn(x1, sn[j], __fmul_rn(x2, cs[j]));
                        }
                        o[j] = (T)rx;
                    }
                } else {
                    o = y[c];
                }
                store_vector<NR>(dst, vi, o, dim);
                continue;
            }
            #pragma unroll
            for (int j = 0; j < NR; j++) {
                const uint32_t i = vi * NR + j;
                if (i < 2u * half) {
                    const uint32_t p = i < half ? i : i - half;
                    const float costheta = cos_t[r][p];
                    const float sintheta = sin_t[r][p];
                    const float x1 = (float)sx[p];
                    const float x2 = (float)sx[p + half];
                    // `rope_rotate`'s FMA sequence, as in HEAD_NORM_ROPE_BODY.
                    float rx;
                    if (i < half) {
                        rx = __fmaf_rn(x1, costheta, -__fmul_rn(x2, sintheta));
                    } else {
                        rx = __fmaf_rn(x1, sintheta, __fmul_rn(x2, costheta));
                    }
                    o[j] = (T)rx;
                } else {
                    o[j] = sx[i];
                }
            }
            store_vector<NR>(dst, vi, o, dim);
        }
        // The next token's rows overwrite this warp's shared row.
        __syncwarp();
    }
)";

int float_bits(float f) {
    int i;
    std::memcpy(&i, &f, sizeof(i));
    return i;
}

struct Kernels {
    std::optional<mlx::core::fast::CustomKernelFunction> q;
    std::optional<mlx::core::fast::CustomKernelFunction> kv;
    std::once_flag flag;
};

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
Kernels& tok_kernels() {
    static Kernels k;
    std::call_once(k.flag, [] {
        k.q = mlx::core::fast::cuda_kernel(
            "mlxcel_head_norm_rope_tok_q",
            {"q", "q_w", "offsets", "freqs"},
            {"q_out"},
            std::string(HEAD_NORM_ROPE_TOK_Q_PRELUDE) + HEAD_NORM_ROPE_TOK_BODY,
            HEAD_NORM_ROPE_HEADER,
            /*ensure_row_contiguous=*/false);
        k.kv = mlx::core::fast::cuda_kernel(
            "mlxcel_head_norm_rope_tok_kv",
            {"k", "v", "k_w", "offsets", "freqs"},
            {"k_out", "v_out"},
            std::string(HEAD_NORM_ROPE_TOK_KV_PRELUDE) + HEAD_NORM_ROPE_TOK_BODY,
            HEAD_NORM_ROPE_HEADER,
            /*ensure_row_contiguous=*/false);
    });
    return k;
}

// MLXCEL_HEAD_NORM_ROPE_TOK: the prefill form (default on; 0 keeps the
// per-head-block launch for prefill too). MLXCEL_HEAD_NORM_ROPE_TOK_RPW and
// MLXCEL_HEAD_NORM_ROPE_TOK_HPB set tokens a warp and warps a block.
int tok_env(const char* name, int fallback) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : fallback;
}
#endif

Kernels& kernels() {
    static Kernels k;
    std::call_once(k.flag, [] {
        k.q = mlx::core::fast::cuda_kernel(
            "mlxcel_head_norm_rope_q",
            {"q", "q_w", "offsets", "freqs"},
            {"q_out"},
            std::string(HEAD_NORM_ROPE_Q_PRELUDE) + HEAD_NORM_ROPE_BODY,
            HEAD_NORM_ROPE_HEADER,
            /*ensure_row_contiguous=*/false);
        k.kv = mlx::core::fast::cuda_kernel(
            "mlxcel_head_norm_rope_kv",
            {"k", "v", "k_w", "offsets", "freqs"},
            {"k_out", "v_out"},
            std::string(HEAD_NORM_ROPE_KV_PRELUDE) + HEAD_NORM_ROPE_BODY,
            HEAD_NORM_ROPE_HEADER,
            /*ensure_row_contiguous=*/false);
    });
    return k;
}

#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
Kernels& hip_kernels() {
    static Kernels k;
    std::call_once(k.flag, [] {
        k.q = mlx::core::fast::hip_kernel(
            "mlxcel_head_norm_rope_q",
            {"q", "q_w", "offsets", "freqs"},
            {"q_out"},
            std::string(HEAD_NORM_ROPE_Q_PRELUDE) + HEAD_NORM_ROPE_HIP_BODY,
            "", /*ensure_row_contiguous=*/false);
        k.kv = mlx::core::fast::hip_kernel(
            "mlxcel_head_norm_rope_kv",
            {"k", "v", "k_w", "offsets", "freqs"},
            {"k_out", "v_out"},
            std::string(HEAD_NORM_ROPE_KV_PRELUDE) + HEAD_NORM_ROPE_HIP_BODY,
            "", /*ensure_row_contiguous=*/false);
    });
    return k;
}
#endif

template <bool Query>
const KernelPorts& head_ports() {
    static const KernelPorts ports{
        .cuda = +[]() -> mlx::core::fast::CustomKernelFunction& {
            return Query ? *kernels().q : *kernels().kv;
        },
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
        .rocm = +[]() -> mlx::core::fast::CustomKernelFunction& {
            return Query ? *hip_kernels().q : *hip_kernels().kv;
        },
#endif
    };
    return ports;
}

// A projection's `[B, L, H * D]` tokens with a dense last axis and row and
// token strides that keep every head 16-byte aligned.
bool token_rows(const mlx::core::array& a, int batch, int tokens, int width) {
    return a.ndim() == 3 && a.shape(0) == batch && a.shape(1) == tokens &&
        a.shape(2) == width && a.strides(2) == 1 && a.strides(1) % 8 == 0 &&
        a.strides(0) % 8 == 0 && (tokens == 1 || a.strides(1) >= width);
}

// What the key/value launch of one decode step was built with, so a pool
// write that consumes its outputs can run the same arithmetic itself
// (kv_norm_rope_scatter). Keyed by the launch's primitive, held weakly: an
// entry whose graph is gone never matches again.
struct KvLaunch {
    std::weak_ptr<mlx::core::Primitive> prim;
    mlx::core::Dtype t;
    mlx::core::Dtype freq_t;
    int dim;
    int heads;
    int hpb;
    int rope_half;
    bool use_freqs;
    int eps_bits;
    int eps_v_bits;
    int log2_base_bits;
    int scale_bits;
    bool v_norm;
};

std::mutex& kv_launch_mutex() {
    static std::mutex m;
    return m;
}

std::deque<KvLaunch>& kv_launches() {
    static std::deque<KvLaunch> d;
    return d;
}

void record_kv_launch(KvLaunch launch) {
    std::lock_guard<std::mutex> lock(kv_launch_mutex());
    auto& d = kv_launches();
    // A step records one launch per layer; a few steps' worth is plenty.
    while (d.size() >= 1024 || (!d.empty() && d.front().prim.expired())) {
        d.pop_front();
    }
    d.push_back(std::move(launch));
}

std::optional<KvLaunch> find_kv_launch(const mlx::core::Primitive* prim) {
    std::lock_guard<std::mutex> lock(kv_launch_mutex());
    for (auto it = kv_launches().rbegin(); it != kv_launches().rend(); ++it) {
        auto p = it->prim.lock();
        if (p && p.get() == prim) {
            return *it;
        }
    }
    return std::nullopt;
}

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
// The key/value launch with its outputs written as FP8 E4M3 bytes straight
// into rows of the pool's K and V slabs: block (pair j, head group) reads
// source row pairs[j][0] and writes slab token row pairs[j][1]. The body is
// HEAD_NORM_ROPE_BODY with only its two stores changed, and each value is
// rounded to `T` before it is encoded, exactly as the separate launch and
// the scatter's `__nv_fp8_e4m3(x).__x` do, so the bytes are the same.
constexpr const char* KV_SCATTER_PRELUDE = R"(
    const uint32_t hk = (uint32_t)Heads;
    constexpr uint32_t groups = 2u * (uint32_t)Heads / (uint32_t)Hpb;
    const uint32_t j = blockIdx.x / groups;
    const uint32_t h = (blockIdx.x % groups) * (uint32_t)Hpb + threadIdx.x / 64u;
    const uint32_t row = (uint32_t)pairs[2 * j];
    const long long drow = (long long)pairs[2 * j + 1];
    const uint32_t t = 0;
    const bool plain = h >= hk;
    const T* src;
    const T* w;
    unsigned char* dst8;
    float e;
    if (!plain) {
        src = k + (long long)row * k_stride + (long long)h * (uint32_t)Dim;
        w = k_w;
        dst8 = dst_k + (drow * hk + h) * (uint32_t)Dim;
        e = __int_as_float(EpsBits);
    } else {
        const uint32_t hh = h - hk;
        src = v + (long long)row * v_stride + (long long)hh * (uint32_t)Dim;
        w = nullptr;
        dst8 = dst_v + (drow * hk + hh) * (uint32_t)Dim;
        e = __int_as_float(EpsVBits);
    }
)";

std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const auto at = s.find(from);
    if (at == std::string::npos || s.find(from, at + 1) != std::string::npos) {
        throw std::logic_error("[kv_norm_rope_scatter] body store not found once: " + from);
    }
    return s.replace(at, from.size(), to);
}

const char* cuda_type(mlx::core::Dtype d) {
    if (d == mlx::core::bfloat16) {
        return "__nv_bfloat16";
    }
    if (d == mlx::core::float16) {
        return "__half";
    }
    return "float";
}

class KvNormRopeScatter : public mlx::core::Primitive {
 public:
    KvNormRopeScatter(mlx::core::Stream stream, KvLaunch launch)
        : mlx::core::Primitive(stream), l_(std::move(launch)) {}

    void eval_cpu(const std::vector<mlx::core::array>&, std::vector<mlx::core::array>&) override {
        throw std::runtime_error("[kv_norm_rope_scatter] CUDA only");
    }

    void eval_gpu(
        const std::vector<mlx::core::array>& inputs,
        std::vector<mlx::core::array>& outputs) override {
        namespace cu = mlx::core::cu;
        // inputs: dst_k, dst_v, k, v, k_w, offsets, freqs, pairs
        const auto& k = inputs[2];
        const auto& v = inputs[3];
        const auto& pairs = inputs[7];
        auto& s = stream();
        auto& encoder = cu::get_command_encoder(s);
        // The slabs' buffers are adopted: the caller owns the rows written
        // (the in-place scatter's contract).
        outputs[0].copy_shared_buffer(inputs[0]);
        outputs[1].copy_shared_buffer(inputs[1]);
        const int n_pairs = pairs.shape(0);
        if (n_pairs == 0) {
            return;
        }
        // MLX caches compiled modules on disk by name, so the name carries a
        // hash of the kernel text as well as its parameters.
        static const size_t text_hash =
            std::hash<std::string>{}(std::string(KV_SCATTER_PRELUDE) + HEAD_NORM_ROPE_HEADER + HEAD_NORM_ROPE_BODY);
        const std::string name = "mlxcel_kv_norm_rope_scatter_" + std::to_string(text_hash) + "_" +
            std::string(cuda_type(l_.t)) +
            "_" + cuda_type(l_.freq_t) + "_" + std::to_string(l_.dim) + "_" +
            std::to_string(l_.heads) + "_" + std::to_string(l_.hpb) + "_" +
            std::to_string(l_.rope_half) + "_" + std::to_string(l_.use_freqs) + "_" +
            std::to_string(l_.eps_bits) + "_" + std::to_string(l_.eps_v_bits) + "_" +
            std::to_string(l_.log2_base_bits) + "_" + std::to_string(l_.scale_bits) + "_" +
            std::to_string(l_.v_norm);
        const KvLaunch l = l_;
        cu::JitModule& mod = cu::get_jit_module(encoder.device(), name, [l]() {
            std::string body = HEAD_NORM_ROPE_BODY;
            body = replace_once(body, "store_vector<NR>(dst, lid, y, dim);", "MLXCEL_STORE_FP8(y);");
            body = replace_once(body, "store_vector<NR>(dst, lid, o, dim);", "MLXCEL_STORE_FP8(o);");
            body = replace_once(body, "store_vector<NR>(dst, lid, xv, dim);", "MLXCEL_STORE_FP8(xv);");
            std::string src = R"(
#include "mlx/backend/cuda/device/utils.cuh"
#include <cuda_fp8.h>
)";
            src += HEAD_NORM_ROPE_HEADER;
            src += R"(// NR values of one lane as NR FP8 bytes (NR is 8 for 16-bit T).
#define MLXCEL_STORE_FP8(vec)                                                  \
    {                                                                          \
        alignas(8) unsigned char b_[NR];                                       \
        _Pragma("unroll")                                                      \
        for (int q_ = 0; q_ < NR; q_++) {                                      \
            b_[q_] = __nv_fp8_e4m3(vec[q_]).__x;                               \
        }                                                                      \
        *reinterpret_cast<uint2*>(dst8 + lid * NR) =                           \
            *reinterpret_cast<const uint2*>(b_);                               \
    }
namespace mlx::core::cu {
extern "C" __global__ void mlxcel_kv_norm_rope_scatter(
)";
            src += std::string("    const ") + cuda_type(l.t) + "* k, const " + cuda_type(l.t) +
                "* v, const " + cuda_type(l.t) + "* k_w, const int* offsets, const " +
                cuda_type(l.freq_t) +
                "* freqs, unsigned char* dst_k, unsigned char* dst_v, const int* pairs, "
                "long long k_stride, long long v_stride) {\n";
            src += std::string("  using T = ") + cuda_type(l.t) + ";\n";
            auto ci = [&src](const char* n, long long v) {
                src += std::string("  constexpr int ") + n + " = " + std::to_string(v) + ";\n";
            };
            ci("Dim", l.dim);
            ci("Heads", l.heads);
            ci("Hpb", l.hpb);
            ci("RopeHalf", l.rope_half);
            ci("EpsBits", l.eps_bits);
            ci("EpsVBits", l.eps_v_bits);
            ci("Log2BaseBits", l.log2_base_bits);
            ci("ScaleBits", l.scale_bits);
            src += std::string("  constexpr bool UseFreqs = ") + (l.use_freqs ? "true" : "false") +
                ";\n";
            src += std::string("  constexpr bool VNorm = ") + (l.v_norm ? "true" : "false") + ";\n";
            src += KV_SCATTER_PRELUDE;
            src += body;
            src += "\n}\n} // namespace mlx::core::cu\n";
            return std::make_tuple(
                false, src, std::vector<std::string>{"mlx::core::cu::mlxcel_kv_norm_rope_scatter"});
        });
        CUfunction kernel = mod.get_kernel("mlx::core::cu::mlxcel_kv_norm_rope_scatter");
        cu::KernelArgs args;
        args.append(k);
        args.append(v);
        args.append(inputs[4]);
        args.append(inputs[5]);
        args.append(inputs[6]);
        args.append(outputs[0]);
        args.append(outputs[1]);
        args.append(pairs);
        args.append<int64_t>(k.strides(0));
        args.append<int64_t>(v.strides(0));
        for (int i = 2; i < 8; i++) {
            encoder.set_input_array(inputs[i]);
        }
        encoder.set_output_array(outputs[0]);
        encoder.set_output_array(outputs[1]);
        const uint32_t groups = 2u * static_cast<uint32_t>(l_.heads / l_.hpb);
        encoder.add_kernel_node_raw(
            kernel,
            dim3(static_cast<uint32_t>(n_pairs) * groups, 1, 1),
            dim3(64u * static_cast<uint32_t>(l_.hpb), 1, 1),
            {},
            0,
            args.args());
    }

    const char* name() const override {
        return "KvNormRopeScatter";
    }

    bool is_equivalent(const mlx::core::Primitive& other) const override {
        const auto& o = static_cast<const KvNormRopeScatter&>(other);
        return o.l_.t == l_.t && o.l_.freq_t == l_.freq_t && o.l_.dim == l_.dim &&
            o.l_.heads == l_.heads && o.l_.hpb == l_.hpb && o.l_.rope_half == l_.rope_half &&
            o.l_.use_freqs == l_.use_freqs && o.l_.eps_bits == l_.eps_bits &&
            o.l_.eps_v_bits == l_.eps_v_bits && o.l_.log2_base_bits == l_.log2_base_bits &&
            o.l_.scale_bits == l_.scale_bits && o.l_.v_norm == l_.v_norm;
    }

    std::vector<mlx::core::Shape> output_shapes(
        const std::vector<mlx::core::array>& inputs) override {
        return {inputs[0].shape(), inputs[1].shape()};
    }

 private:
    KvLaunch l_;
};
#endif

bool kv_norm_rope_scatter_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("MLXCEL_KV_NORM_SCATTER");
        return e == nullptr || std::strcmp(e, "0") != 0;
    }();
    return on;
}

} // namespace

std::vector<mlx::core::array> kv_norm_rope_scatter(
    const mlx::core::array& dst_k,
    const mlx::core::array& dst_v,
    const mlx::core::array& k_rows,
    const mlx::core::array& v_rows,
    const mlx::core::array& pairs) {
#ifndef MLXCEL_BRIDGE_CUDA_BACKEND
    (void)dst_k;
    (void)dst_v;
    (void)k_rows;
    (void)v_rows;
    (void)pairs;
    return {};
#else
    using namespace mlx::core;
    if (!kv_norm_rope_scatter_enabled() || dst_k.dtype() != uint8 || dst_v.dtype() != uint8 ||
        !dst_k.flags().row_contiguous || !dst_v.flags().row_contiguous ||
        pairs.dtype() != int32 || pairs.ndim() != 2 || pairs.shape(1) != 2) {
        return {};
    }
    // k_rows and v_rows are `[B, 1, Hk, D]` transposes of the key/value
    // launch's two outputs.
    auto launch_output = [](const array& rows) -> std::optional<array> {
        if (!rows.has_primitive() || rows.inputs().size() != 1 ||
            dynamic_cast<const Transpose*>(&rows.primitive()) == nullptr) {
            return std::nullopt;
        }
        const array& base = rows.inputs()[0];
        if (!base.has_primitive()) {
            return std::nullopt;
        }
        return base;
    };
    const auto kb = launch_output(k_rows);
    const auto vb = launch_output(v_rows);
    if (!kb || !vb || kb->primitive_ptr().get() != vb->primitive_ptr().get()) {
        return {};
    }
    const auto launch = find_kv_launch(kb->primitive_ptr().get());
    if (!launch) {
        return {};
    }
    const auto outs = kb->outputs();
    if (outs.size() != 2 || outs[0].id() != kb->id() || outs[1].id() != vb->id()) {
        return {};
    }
    const auto& ins = kb->inputs(); // k, v, k_w, offsets, freqs
    if (ins.size() != 5 || kb->ndim() != 4 || kb->shape(2) != 1 ||
        kb->shape(1) != launch->heads || kb->shape(3) != launch->dim) {
        return {};
    }
    const int64_t row = static_cast<int64_t>(launch->heads) * launch->dim;
    if (dst_k.size() % row != 0 || dst_v.size() % row != 0) {
        return {};
    }
    auto stream = default_stream(default_device());
    std::vector<array> in = {dst_k, dst_v, ins[0], ins[1], ins[2], ins[3], ins[4], pairs};
    return array::make_arrays(
        {dst_k.shape(), dst_v.shape()},
        {dst_k.dtype(), dst_v.dtype()},
        std::make_shared<KvNormRopeScatter>(stream, *launch),
        in);
#endif
}

bool head_norm_rope_available() {
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    // Experimental until the local accuracy and latency gates pass.
    static const bool enabled = [] {
        const char* value = std::getenv("MLXCEL_HEAD_NORM_ROPE");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (!enabled) {
        return false;
    }
#endif
    return mlx::core::default_device() == mlx::core::Device::gpu &&
        has_kernel_port(head_ports<true>()) && has_kernel_port(head_ports<false>());
}

std::vector<mlx::core::array> head_norm_rope_batched(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    const mlx::core::array& q_w,
    const mlx::core::array& k_w,
    float eps,
    float eps_v,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dims,
    float base,
    float scale,
    const mlx::core::array& offsets,
    const mlx::core::array& freqs,
    bool use_freqs,
    bool v_norm,
    bool padded) {
    using mlx::core::fast::TemplateArg;
    if (!head_norm_rope_available()) {
        return {};
    }
    const auto t = q.dtype();
    if (t != mlx::core::bfloat16 && t != mlx::core::float16) {
        return {};
    }
    // Up to 64 vectors per head, the widths at which MLX's `rms_norm_small`
    // runs 64 lanes of one vector, so the reduction order matches.
    if (head_dim <= 0 || head_dim % 8 != 0 || head_dim > 512 || n_heads <= 0 ||
        n_kv_heads <= 0) {
        return {};
    }
    if (rope_dims <= 0 || rope_dims % 2 != 0 || rope_dims > head_dim ||
        (use_freqs && rope_dims != head_dim)) {
        return {};
    }
    const int batch = q.ndim() == 3 ? q.shape(0) : 0;
    const int tokens = q.ndim() == 3 ? q.shape(1) : 0;
    if (batch <= 0 || tokens <= 0 || !token_rows(q, batch, tokens, n_heads * head_dim) ||
        !token_rows(k, batch, tokens, n_kv_heads * head_dim) ||
        !token_rows(v, batch, tokens, n_kv_heads * head_dim)) {
        return {};
    }
    if (k.dtype() != t || v.dtype() != t || q_w.dtype() != t || k_w.dtype() != t ||
        q_w.ndim() != 1 || k_w.ndim() != 1 || q_w.shape(0) != head_dim ||
        k_w.shape(0) != head_dim || !q_w.flags().row_contiguous ||
        !k_w.flags().row_contiguous) {
        return {};
    }
    if (offsets.dtype() != mlx::core::int32 || offsets.ndim() != 1 ||
        offsets.shape(0) != batch || !offsets.flags().row_contiguous) {
        return {};
    }
    if (use_freqs &&
        (freqs.dtype() != mlx::core::float32 || freqs.ndim() != 1 ||
         freqs.shape(0) != head_dim / 2 || !freqs.flags().row_contiguous)) {
        return {};
    }
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    static const int threads = [] {
        const char* value = std::getenv("MLXCEL_ROCM_HEAD_NORM_ROPE_WAVES");
        return value && std::strcmp(value, "1") == 0 ? 32 : 64;
    }();
    if (head_dim != 128 && head_dim != 256 && head_dim != 512) {
        return {};
    }
#else
    const int threads = 64;
#endif
    // Heads a block: they share the RoPE angle table, which every block
    // otherwise computed alone (32 times a token for Gemma 4's queries).
    // Report Step 94. MLXCEL_HEAD_NORM_ROPE_HPB=1 restores one head a block.
    // Unset, a tuned value for this head count and row bucket applies
    // (`kernel_tactics.h`), then 4.
    static const int hpb_env = [] {
        const char* e = std::getenv("MLXCEL_HEAD_NORM_ROPE_HPB");
        const int v = e ? std::atoi(e) : 0;
        return v == 1 || v == 2 || v == 4 || v == 8 ? v : 0;
    }();
    const std::int64_t rows = static_cast<std::int64_t>(batch) * tokens;
    auto pick_hpb = [&](int heads) {
        int h = hpb_env;
        if (h == 0) {
            const int tuned = mlxcel::tactics::kernel_tactic(
                mlxcel::tactics::Op::HeadNormRopeHpb, (heads << 16) | head_dim, rows);
            h = tuned == 1 || tuned == 2 || tuned == 4 || tuned == 8 ? tuned : 4;
        }
        while (h > 1 && heads % h != 0) {
            h /= 2;
        }
        return h;
    };
    const int hpb_q = pick_hpb(n_heads);
    const int hpb_kv = pick_hpb(n_kv_heads);
    auto args = [&](int heads, int hpb) {
        return std::vector<std::pair<std::string, TemplateArg>>{
            // Every input whose dtype can vary names it (`make
            // verify-kernel-dtype-keys`): q, k, v and the weights share `T`.
            {"T", t},
            {"OffT", offsets.dtype()},
            {"FreqT", freqs.dtype()},
            {"Dim", head_dim},
            {"Heads", heads},
            {"Hpb", hpb},
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
            {"ThreadsPerHead", threads},
#endif
            {"RopeHalf", rope_dims / 2},
            {"UseFreqs", use_freqs},
            {"VNorm", v_norm},
            {"EpsBits", float_bits(eps)},
            {"EpsVBits", float_bits(eps_v)},
            {"Log2BaseBits", float_bits(std::log2(base))},
            {"ScaleBits", float_bits(scale)},
        };
    };
    // Prefill queries go into a buffer of as many rows as the attention call
    // pads them to, and the leading `tokens` rows are returned: the cuDNN
    // SDPA then reads the buffer in place instead of copying q into a padded
    // one (Gemma 4 sm_100 report, Step 78). `MLXCEL_HEAD_NORM_ROPE_PAD_Q=0`
    // writes exactly `tokens` rows.
    static const bool pad_q = [] {
        const char* e = std::getenv("MLXCEL_HEAD_NORM_ROPE_PAD_Q");
        return e == nullptr || std::strcmp(e, "0") != 0;
    }();
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    const int q_rows = (pad_q || padded) && tokens > 1
        ? static_cast<int>(mlx::core::mlxcel_sdpa_prefill_rows(tokens))
        : tokens;
#else
    const int q_rows = tokens;
    (void)pad_q;
#endif
    // `padded` asks for the keys and values in buffers of the same padded
    // row count, zero past `tokens`, and for the three whole buffers as well
    // (see the header).
    if (padded && q_rows == tokens) {
        return {};
    }
    const int kv_rows = padded ? q_rows : tokens;
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    static const bool tok_on = tok_env("MLXCEL_HEAD_NORM_ROPE_TOK", 1) != 0;
    static const int tok_rpw = [] {
        const int v = tok_env("MLXCEL_HEAD_NORM_ROPE_TOK_RPW", 2);
        return v == 1 || v == 2 || v == 4 || v == 8 ? v : 2;
    }();
    static const int tok_hpb = [] {
        const int v = tok_env("MLXCEL_HEAD_NORM_ROPE_TOK_HPB", 4);
        return v == 1 || v == 2 || v == 4 || v == 8 || v == 16 ? v : 4;
    }();
    if (tok_on && tokens > 1 && mlx::core::cu::is_available()) {
        auto& tk = tok_kernels();
        // Rpw must divide the output rows (the grid gives the row count as
        // gridDim.y * Rpw), and Hpb the head count.
        auto rpw_for = [](int rows) {
            int r = tok_rpw;
            while (r > 1 && rows % r != 0) {
                r /= 2;
            }
            return r;
        };
        auto hpb_for = [](int heads) {
            int h = tok_hpb;
            while (h > 1 && heads % h != 0) {
                h /= 2;
            }
            return h;
        };
        auto tok_args = [&](int heads, int hpb, int rpw) {
            auto a = args(heads, hpb);
            a.emplace_back("Rpw", rpw);
            return a;
        };
        const int rq = rpw_for(q_rows);
        const int hq = hpb_for(n_heads);
        const int rkv = rpw_for(kv_rows);
        const int hkv = hpb_for(n_kv_heads);
        auto q_out = (*tk.q)(
            {q, q_w, offsets, freqs},
            {{batch, n_heads, q_rows, head_dim}},
            {t},
            std::make_tuple(32 * hq * batch * (n_heads / hq), q_rows / rq, 1),
            std::make_tuple(32 * hq, 1, 1),
            tok_args(n_heads, hq, rq),
            std::nullopt,
            false,
            {});
        auto kv_out = (*tk.kv)(
            {k, v, k_w, offsets, freqs},
            {{batch, n_kv_heads, kv_rows, head_dim}, {batch, n_kv_heads, kv_rows, head_dim}},
            {t, t},
            std::make_tuple(32 * hkv * batch * (2 * n_kv_heads / hkv), kv_rows / rkv, 1),
            std::make_tuple(32 * hkv, 1, 1),
            tok_args(n_kv_heads, hkv, rkv),
            std::nullopt,
            false,
            {});
        auto q_ret = q_rows == tokens
            ? q_out[0]
            : mlx::core::slice(q_out[0], {0, 0, 0, 0}, {batch, n_heads, tokens, head_dim});
        if (padded) {
            auto lead = [&](const mlx::core::array& a) {
                return mlx::core::slice(a, {0, 0, 0, 0}, {batch, n_kv_heads, tokens, head_dim});
            };
            return {q_ret, lead(kv_out[0]), lead(kv_out[1]), q_out[0], kv_out[0], kv_out[1]};
        }
        return {q_ret, kv_out[0], kv_out[1]};
    }
#endif
    auto& q_kernel = select_kernel_port(
        "head_norm_rope_q", "separate RMSNorm and RoPE", head_ports<true>());
    auto& kv_kernel = select_kernel_port(
        "head_norm_rope_kv", "separate RMSNorm and RoPE", head_ports<false>());
    auto q_out = q_kernel(
        {q, q_w, offsets, freqs},
        {{batch, n_heads, q_rows, head_dim}},
        {t},
        std::make_tuple(threads * batch * q_rows * n_heads, 1, 1),
        std::make_tuple(threads * hpb_q, 1, 1),
        args(n_heads, hpb_q),
        std::nullopt,
        false,
        {});
    auto kv_out = kv_kernel(
        {k, v, k_w, offsets, freqs},
        {{batch, n_kv_heads, kv_rows, head_dim}, {batch, n_kv_heads, kv_rows, head_dim}},
        {t, t},
        std::make_tuple(threads * batch * kv_rows * 2 * n_kv_heads, 1, 1),
        std::make_tuple(threads * hpb_kv, 1, 1),
        args(n_kv_heads, hpb_kv),
        std::nullopt,
        false,
        {});
    if (tokens == 1 && mlx::core::cu::is_available()) {
        record_kv_launch(KvLaunch{
            kv_out[0].primitive_ptr(),
            t,
            freqs.dtype(),
            head_dim,
            n_kv_heads,
            hpb_kv,
            rope_dims / 2,
            use_freqs,
            float_bits(eps),
            float_bits(eps_v),
            float_bits(std::log2(base)),
            float_bits(scale),
            v_norm});
    }
    auto q_ret = q_rows == tokens
        ? q_out[0]
        : mlx::core::slice(q_out[0], {0, 0, 0, 0}, {batch, n_heads, tokens, head_dim});
    if (padded) {
        auto lead = [&](const mlx::core::array& a) {
            return mlx::core::slice(a, {0, 0, 0, 0}, {batch, n_kv_heads, tokens, head_dim});
        };
        return {q_ret, lead(kv_out[0]), lead(kv_out[1]), q_out[0], kv_out[0], kv_out[1]};
    }
    return {q_ret, kv_out[0], kv_out[1]};
}

} // namespace mlxcel::turbo
