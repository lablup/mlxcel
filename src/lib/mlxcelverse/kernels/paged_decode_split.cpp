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

// Single-query paged decode attention for CUDA: the dense split/combine
// kernels of the SDPA overlay (`mlxcel_sdpa_decode_split` and
// `mlxcel_sdpa_decode_combine` in
// `overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cu`) with K
// and V addressed through the paged pool's CSR page table.
//
// The v2 partial kernel (`paged_attention_v2.cpp`) gives each 32-token page a
// CTA of two warps that walks its keys one at a time, behind a chain of
// dependent loads (`request_indices`, `indptr`, `indices`), and a separate
// merge kernel folds the pages. On a B200 it took 12 to 27 us per Gemma 4 31B
// layer at 80 to 600 keys, where the dense kernels take 5.5 + 3.2 us at 768.
// Here one CTA of four warps owns one KV head, up to four of its query heads
// and one slice of the keys; each warp reads its keys as 16-byte vectors, four
// keys in flight, scores the four together and folds them into the running
// softmax with one max and one rescale, and the number of slices is fixed by
// the batch and the head count (about four CTAs per SM), not by the context,
// so a captured decode graph keeps its launch shape as the context grows.

#include "paged_decode_split.h"

#include "gpu_backend.h"

#include <mlx/fast.h>
#include <mlx/ops.h>

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mlxcel::turbo {

namespace {

constexpr const char* SPLIT_HEADER_FLOAT = R"(
template <int N> struct mlxcel_vec;
template <> struct mlxcel_vec<16> { typedef uint4 type; };
template <> struct mlxcel_vec<8> { typedef uint2 type; };
#define MLXCEL_KV(x) ((float)(x))
template <int N, typename T>
__device__ __forceinline__ void mlxcel_kv_to_f32(const T* x, float* out) {
    #pragma unroll
    for (int i = 0; i < N; i++) {
        out[i] = (float)x[i];
    }
}
)";

// Same E4M3 decode as the v2 FP8 port (`PAGED_V2_FP8_HEADER`).
constexpr const char* SPLIT_HEADER_FP8 = R"(
template <int N> struct mlxcel_vec;
template <> struct mlxcel_vec<16> { typedef uint4 type; };
template <> struct mlxcel_vec<8> { typedef uint2 type; };
__device__ __forceinline__ float mlxcel_e4m3_to_f32(unsigned char b) {
    unsigned int e = (b >> 3) & 0xFu;
    unsigned int m = b & 0x7u;
    float v;
    if (e == 0u) {
        v = (float)m * 0.001953125f;
    } else if (e == 15u && m == 7u) {
        v = __int_as_float(0x7fc00000);
    } else {
        v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    }
    return (b & 0x80u) ? -v : v;
}
#define MLXCEL_KV(x) mlxcel_e4m3_to_f32(x)
// Pairs through the hardware E4M3 conversion on sm_89 and later (exact: every
// E4M3 value, NaN included, is an f16), the scalar decode elsewhere.
template <int N, typename T>
__device__ __forceinline__ void mlxcel_kv_to_f32(const T* x, float* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const unsigned short* x2 = reinterpret_cast<const unsigned short*>(x);
    #pragma unroll
    for (int i = 0; i < N / 2; i++) {
        unsigned int h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(x2[i]));
        float lo, hi;
        asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;}"
            : "=f"(lo), "=f"(hi) : "r"(h2));
        out[2 * i] = lo;
        out[2 * i + 1] = hi;
    }
#else
    #pragma unroll
    for (int i = 0; i < N; i++) {
        out[i] = mlxcel_e4m3_to_f32(x[i]);
    }
#endif
}
)";

// Grid (in blocks): (Hq / G, Splits, B); 128 threads. Template args: Dim,
// G (query heads per CTA), NRep (query heads per KV head), PageSize, Splits,
// ScaleBits (the softmax scale's f32 bit pattern).
constexpr const char* SPLIT_SOURCE = R"(
    constexpr int D = Dim;
    // `Lpt` lanes hold one key (`VPT` values each), so a warp scores
    // `32 / Lpt` keys at a time and their dot products share one
    // `log2(Lpt)`-level reduction (Report Step 53).
    constexpr int VPT = D / Lpt;
    constexpr int KPW = 32 / Lpt;
    constexpr int W = 4;
    // Keys per warp per iteration. Gemma 4 31B FP8 pool on a B200: at eight
    // rows 4 takes the sliding layer from 22.7 to 19.0 us and 8 to 18.8, but
    // 8 costs one request 6% (134.6 against 126.1 tok/s), 4 nothing.
    constexpr int U = 4;
    constexpr int KB = VPT * (int)sizeof(k_pool[0]);
    constexpr int VEC = KB >= 16 ? 16 : 8;
    constexpr int NV = KB / VEC;
    typedef typename mlxcel_vec<VEC>::type kv_vec_t;
    struct alignas(16) q_vec_t {
        unsigned int w[4];
    };

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int sub = lane / Lpt;
    const int li = lane % Lpt;
    const int h0 = blockIdx.x * G;
    const int kvh = h0 / NRep;
    const int split = blockIdx.y;
    const int b = blockIdx.z;
    const int hq = q_shape[1];
    const int hkv = k_pool_shape[2];

    const int pb = indptr[b];
    const int pe = indptr[b + 1];
    const int fpo = first_page_offset[b];
    const int lpl = last_page_len[b];
    const int np = pe - pb;
    int seq = np > 0 ? (np - 1) * PageSize + lpl - fpo : 0;
    seq = seq > 0 ? seq : 0;
    const int chunk = (seq + Splits - 1) / Splits;
    const int t0 = split * chunk;
    const int t1 = min(seq, t0 + chunk);

    const float scale_log2 = __int_as_float(ScaleBits) * 1.44269504089f;
    float qv[G][VPT];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        q_vec_t qr[VPT * (int)sizeof(q[0]) / 16];
        const q_vec_t* qp = reinterpret_cast<const q_vec_t*>(
            q + ((size_t)b * hq + h0 + g) * D + li * VPT);
        #pragma unroll
        for (int i = 0; i < VPT * (int)sizeof(q[0]) / 16; i++) {
            qr[i] = qp[i];
        }
        auto qq = reinterpret_cast<decltype(q)>(&qr[0]);
        #pragma unroll
        for (int j = 0; j < VPT; j++) {
            qv[g][j] = scale_log2 * (float)qq[j];
        }
    }

    float m[G], l[G], o[G][VPT];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        m[g] = -1e30f;
        l[g] = 0.f;
        #pragma unroll
        for (int j = 0; j < VPT; j++) {
            o[g][j] = 0.f;
        }
    }

    const size_t token_stride = (size_t)hkv * D;
    const size_t head_off = (size_t)kvh * D + li * VPT;

    // The pool rows of the pages this slice touches, read once into shared
    // memory, so a key's address waits on no global load of its own.
    constexpr int kMaxRows = 64;
    __shared__ int s_rows[kMaxRows];
    const int first_page = (fpo + t0) / PageSize;
    const int n_rows = t1 > t0 ? (fpo + t1 - 1) / PageSize - first_page + 1 : 0;
    const bool rows_cached = n_rows <= kMaxRows;
    if (rows_cached) {
        for (int i = threadIdx.x; i < n_rows; i += W * 32) {
            s_rows[i] = indices[pb + first_page + i];
        }
    }
    __syncthreads();
    for (int t = t0 + warp * KPW + sub; t - sub < t1; t += U * W * KPW) {
        kv_vec_t kr[U][NV], vr[U][NV];
        #pragma unroll
        for (int u = 0; u < U; u++) {
            const int tt = t + u * W * KPW;
            if (tt < t1) {
                const int a = fpo + tt;
                const int pg = a / PageSize;
                const int e = a - pg * PageSize;
                const size_t row = rows_cached
                    ? (size_t)s_rows[pg - first_page]
                    : (size_t)indices[pb + pg];
                const size_t base = (row * PageSize + e) * token_stride + head_off;
                const kv_vec_t* kp = reinterpret_cast<const kv_vec_t*>(k_pool + base);
                const kv_vec_t* vp = reinterpret_cast<const kv_vec_t*>(v_pool + base);
                #pragma unroll
                for (int i = 0; i < NV; i++) {
                    kr[u][i] = __ldg(kp + i);
                    vr[u][i] = __ldg(vp + i);
                }
            } else {
                // Past the slice: zero bytes (a finite value in every KV
                // dtype), weighted by exp2(-inf) = 0 below.
                #pragma unroll
                for (int i = 0; i < NV; i++) {
                    kr[u][i] = kv_vec_t{};
                    vr[u][i] = kv_vec_t{};
                }
            }
        }
        // The scores of this block's U keys first, independent of each
        // other, then one running-max update and one rescale for the block.
        float kf[U][VPT];
        float sc[U][G];
        #pragma unroll
        for (int u = 0; u < U; u++) {
            mlxcel_kv_to_f32<VPT>(reinterpret_cast<decltype(k_pool)>(&kr[u][0]), kf[u]);
            #pragma unroll
            for (int g = 0; g < G; g++) {
                float acc = 0.f;
                #pragma unroll
                for (int j = 0; j < VPT; j++) {
                    acc += qv[g][j] * kf[u][j];
                }
                sc[u][g] = acc;
            }
        }
        #pragma unroll
        for (int off = Lpt / 2; off > 0; off /= 2) {
            #pragma unroll
            for (int u = 0; u < U; u++) {
                #pragma unroll
                for (int g = 0; g < G; g++) {
                    sc[u][g] += __shfl_xor_sync(0xffffffffu, sc[u][g], off);
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < U; u++) {
            if (t + u * W * KPW >= t1) {
                #pragma unroll
                for (int g = 0; g < G; g++) {
                    sc[u][g] = -INFINITY;
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < G; g++) {
            float nm = m[g];
            #pragma unroll
            for (int u = 0; u < U; u++) {
                nm = fmaxf(nm, sc[u][g]);
            }
            const float f = exp2f(m[g] - nm);
            m[g] = nm;
            l[g] *= f;
            #pragma unroll
            for (int j = 0; j < VPT; j++) {
                o[g][j] *= f;
            }
        }
        #pragma unroll
        for (int u = 0; u < U; u++) {
            float vf[VPT];
            mlxcel_kv_to_f32<VPT>(reinterpret_cast<decltype(v_pool)>(&vr[u][0]), vf);
            #pragma unroll
            for (int g = 0; g < G; g++) {
                const float p = exp2f(sc[u][g] - m[g]);
                l[g] += p;
                #pragma unroll
                for (int j = 0; j < VPT; j++) {
                    o[g][j] += p * vf[j];
                }
            }
        }
    }

    // Merge the warp's KPW partial states (one per key slot) into slot 0.
    #pragma unroll
    for (int off = Lpt; off < 32; off *= 2) {
        #pragma unroll
        for (int g = 0; g < G; g++) {
            const float om = __shfl_xor_sync(0xffffffffu, m[g], off);
            const float ol = __shfl_xor_sync(0xffffffffu, l[g], off);
            const float nm = fmaxf(m[g], om);
            const float fa = exp2f(m[g] - nm);
            const float fb = exp2f(om - nm);
            m[g] = nm;
            l[g] = l[g] * fa + ol * fb;
            #pragma unroll
            for (int j = 0; j < VPT; j++) {
                const float oo = __shfl_xor_sync(0xffffffffu, o[g][j], off);
                o[g][j] = o[g][j] * fa + oo * fb;
            }
        }
    }

    __shared__ float s_m[W][G];
    __shared__ float s_l[W][G];
    __shared__ float s_o[W][D];
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < G; g++) {
            s_m[warp][g] = m[g];
            s_l[warp][g] = l[g];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < G; g++) {
        float bm = s_m[0][g];
        #pragma unroll
        for (int w = 1; w < W; w++) {
            bm = fmaxf(bm, s_m[w][g]);
        }
        const float f = exp2f(m[g] - bm);
        if (sub == 0) {
            #pragma unroll
            for (int j = 0; j < VPT; j++) {
                s_o[warp][li * VPT + j] = o[g][j] * f;
            }
        }
        __syncthreads();
        const size_t p = ((size_t)b * hq + h0 + g) * Splits + split;
        for (int d = threadIdx.x; d < D; d += W * 32) {
            float a = 0.f;
            #pragma unroll
            for (int w = 0; w < W; w++) {
                a += s_o[w][d];
            }
            part_o[p * D + d] = a;
        }
        if (threadIdx.x == 0) {
            float bl = 0.f;
            #pragma unroll
            for (int w = 0; w < W; w++) {
                bl += s_l[w][g] * exp2f(s_m[w][g] - bm);
            }
            part_ml[p * 2] = bm;
            part_ml[p * 2 + 1] = bl;
        }
        __syncthreads();
    }
)";

// Grid (in blocks): (Hq, B); Dim threads. Folds the Splits partials of one
// query head exactly as `mlxcel_sdpa_decode_combine` does (no sinks).
constexpr const char* COMBINE_SOURCE = R"(
    constexpr int D = Dim;
    constexpr int NW = D / 32;
    constexpr int COLS = D / 4;
    constexpr int GROUPS = D / COLS;
    __shared__ float s_w[256];
    __shared__ float s_red[NW];
    __shared__ float s_bc[2];
    __shared__ float4 s_acc[GROUPS][COLS];
    const int hq = part_o_shape[1];
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const size_t p0 = ((size_t)b * hq + h) * Splits;
    const float mlx = t < Splits ? part_ml[(p0 + t) * 2] : -1e30f;
    const float mly = t < Splits ? part_ml[(p0 + t) * 2 + 1] : 0.f;

    float x = mlx;
    #pragma unroll
    for (int off = 16; off > 0; off /= 2) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    }
    if (lane == 0) {
        s_red[warp] = x;
    }
    __syncthreads();
    if (t == 0) {
        float bm = -1e30f;
        #pragma unroll
        for (int w = 0; w < NW; w++) {
            bm = fmaxf(bm, s_red[w]);
        }
        s_bc[0] = bm;
    }
    __syncthreads();
    const float bm = s_bc[0];
    const float w = exp2f(mlx - bm);
    if (t < 256) {
        s_w[t] = w;
    }
    float den = w * mly;
    #pragma unroll
    for (int off = 16; off > 0; off /= 2) {
        den += __shfl_xor_sync(0xffffffffu, den, off);
    }
    __syncthreads();
    if (lane == 0) {
        s_red[warp] = den;
    }
    __syncthreads();
    if (t == 0) {
        float total = 0.f;
        #pragma unroll
        for (int i = 0; i < NW; i++) {
            total += s_red[i];
        }
        s_bc[1] = total == 0.f ? 0.f : 1.f / total;
    }

    const int col = t % COLS;
    const int grp = t / COLS;
    const float4* po = reinterpret_cast<const float4*>(part_o + p0 * D) + col;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 4
    for (int sp = grp; sp < Splits; sp += GROUPS) {
        const float ws = s_w[sp];
        const float4 v = po[(size_t)sp * COLS];
        acc.x += ws * v.x;
        acc.y += ws * v.y;
        acc.z += ws * v.z;
        acc.w += ws * v.w;
    }
    s_acc[grp][col] = acc;
    __syncthreads();
    if (grp == 0) {
        const float inv = s_bc[1];
        #pragma unroll
        for (int g = 1; g < GROUPS; g++) {
            const float4 v = s_acc[g][col];
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        const size_t ob = ((size_t)b * hq + h) * D + col * 4;
        out[ob + 0] = acc.x * inv;
        out[ob + 1] = acc.y * inv;
        out[ob + 2] = acc.z * inv;
        out[ob + 3] = acc.w * inv;
    }
)";

struct Kernels {
    std::optional<mlx::core::fast::CustomKernelFunction> split_float;
    std::optional<mlx::core::fast::CustomKernelFunction> split_fp8;
    std::optional<mlx::core::fast::CustomKernelFunction> combine;
    std::once_flag once;
};

Kernels& kernels() {
    static Kernels k;
    std::call_once(k.once, [] {
        const std::vector<std::string> in = {
            "q", "k_pool", "v_pool", "indices", "indptr", "last_page_len", "first_page_offset"};
        const std::vector<std::string> out = {"part_o", "part_ml"};
        k.split_float = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split", in, out, SPLIT_SOURCE, SPLIT_HEADER_FLOAT);
        k.split_fp8 = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split_fp8", in, out, SPLIT_SOURCE, SPLIT_HEADER_FP8);
        k.combine = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_combine", {"part_o", "part_ml"}, {"out"}, COMBINE_SOURCE);
    });
    return k;
}

int sm_count() {
    static const int n = [] {
        int v = 0;
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            cudaGetLastError();
            v = 0;
        }
#endif
        return v > 0 ? v : 132;
    }();
    return n;
}

bool split_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("MLXCEL_PAGED_DECODE_SPLIT");
        return !(e && std::string(e) == "0");
    }();
    return on;
}

} // namespace

bool paged_decode_split_eligible(
    const mlx::core::array& q,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool) {
    using mlx::core::bfloat16;
    using mlx::core::float16;
    using mlx::core::uint8;
    if (!split_enabled() || mlxcel::gpu_kernel_backend() != mlxcel::GpuKernelBackend::Cuda) {
        return false;
    }
    if (q.ndim() != 4 || k_pool.ndim() != 4 || v_pool.ndim() != 4 || q.shape(2) != 1) {
        return false;
    }
    const int d = q.shape(3);
    if ((d != 256 && d != 512) || k_pool.shape(3) != d || v_pool.shape(3) != d ||
        k_pool.shape(1) != v_pool.shape(1) || k_pool.shape(2) != v_pool.shape(2)) {
        return false;
    }
    const int hq = q.shape(1);
    const int hkv = k_pool.shape(2);
    if (hkv < 1 || hq % hkv != 0) {
        return false;
    }
    const auto qd = q.dtype();
    if (qd != bfloat16 && qd != float16 && qd != mlx::core::float32) {
        return false;
    }
    if (k_pool.dtype() != v_pool.dtype()) {
        return false;
    }
    const auto kd = k_pool.dtype();
    // An f32 query reads a 16-bit pool too: widening is exact, so a 16-bit
    // query and its f32 cast give the same bytes (as v2 guarantees).
    const bool fp8 = kd == uint8;
    const bool same = kd == qd;
    const bool wide_q = qd == mlx::core::float32 && (kd == bfloat16 || kd == float16);
    return fp8 || same || wide_q;
}

mlx::core::array paged_decode_split(
    const mlx::core::array& q,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array& indices,
    const mlx::core::array& indptr,
    const mlx::core::array& last_page_len,
    const mlx::core::array& first_page_offset,
    float scale) {
    using mlx::core::Shape;
    using mlx::core::fast::TemplateArg;
    if (!paged_decode_split_eligible(q, k_pool, v_pool)) {
        throw std::invalid_argument("[paged_decode_split] ineligible geometry or dtype");
    }
    const int b = q.shape(0);
    const int hq = q.shape(1);
    const int d = q.shape(3);
    const int page_size = k_pool.shape(1);
    const int hkv = k_pool.shape(2);
    const int n_rep = hq / hkv;
    // At most four query heads per CTA (at head dim 512 eight heads'
    // accumulators do not fit in registers), and a divisor of the group.
    int g = std::min(n_rep, 4);
    while (n_rep % g != 0) {
        g--;
    }
    const int head_blocks = hq / g;
    int splits = std::max(1, (4 * sm_count()) / std::max(1, head_blocks * b));
    splits = std::min(splits, 256);
    // Lanes per key. Sixteen for two or more rows where a lane then holds at
    // most 16 values (head dim 256: the Gemma 4 31B sliding layer goes from
    // 17.4 to 14.4 us at eight rows on a B200); 32 above that, where 32
    // values per lane spill (head dim 512: 26 to 45 us), and for one row,
    // where a CTA's slice is about 16 keys and the warp merge at the end
    // costs more than it saves (TPOT 7.49 against 7.62 ms).
    // `MLXCEL_PAGED_SPLIT_LPT` (8, 16 or 32) overrides it where the head
    // divides into at most 32 values per lane.
    static const int lpt_env = [] {
        const char* v = std::getenv("MLXCEL_PAGED_SPLIT_LPT");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    int lpt = b >= 2 && d % 16 == 0 && d / 16 <= 16 ? 16 : 32;
    if ((lpt_env == 8 || lpt_env == 16 || lpt_env == 32) && d / lpt_env <= 32 &&
        d % lpt_env == 0) {
        lpt = lpt_env;
    }
    int scale_bits = 0;
    std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
    const bool fp8 = k_pool.dtype() == mlx::core::uint8;

    auto& ks = kernels();
    std::vector<std::pair<std::string, TemplateArg>> split_args = {
        {"Dim", d},
        {"G", g},
        {"NRep", n_rep},
        {"PageSize", page_size},
        {"Splits", splits},
        {"Lpt", lpt},
        {"ScaleBits", scale_bits},
        {"QType", q.dtype()},
        {"KVType", k_pool.dtype()},
        {"VType", v_pool.dtype()},
    };
    auto parts = (fp8 ? *ks.split_fp8 : *ks.split_float)(
        {q, k_pool, v_pool, indices, indptr, last_page_len, first_page_offset},
        {Shape{b, hq, splits, d}, Shape{b, hq, splits, 2}},
        {mlx::core::float32, mlx::core::float32},
        std::make_tuple(128 * head_blocks, splits, b),
        std::make_tuple(128, 1, 1),
        split_args,
        std::nullopt,
        false,
        {});
    std::vector<std::pair<std::string, TemplateArg>> combine_args = {
        {"Dim", d},
        {"Splits", splits},
        {"OType", q.dtype()},
    };
    auto out = (*ks.combine)(
        {parts[0], parts[1]},
        {Shape{b, hq, 1, d}},
        {q.dtype()},
        std::make_tuple(d * hq, b, 1),
        std::make_tuple(d, 1, 1),
        combine_args,
        std::nullopt,
        false,
        {});
    return out[0];
}

} // namespace mlxcel::turbo
