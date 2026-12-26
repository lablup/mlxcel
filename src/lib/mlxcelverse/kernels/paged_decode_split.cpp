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
#include "kernel_tactics.h"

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

// Grid (in blocks): (Hq / G, Splits, B); 128 threads, `Splits` read from
// gridDim.y. Template args: Dim, G (query heads per CTA), NRep (query heads
// per KV head), PageSize, ScaleBits (the softmax scale's f32 bit pattern).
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

// Ring variant of the tensor-core kernel (Report Step 56): each warp streams
// its 16-key tiles through a `Stages`-deep cp.async ring in dynamic shared
// memory, so `Stages - 1` tiles of K and V are in flight while one is
// computed. Fragments come from shared memory; the dims a lane owns are
// permuted so the 16-byte fragment loads of a quarter warp hit distinct
// banks (K rows D + 64 bytes apart, V rows D + 16). At head dim 512 two
// (Report Step 57) or four (Step 91) warps share a ring and a tile, syncing
// on a named barrier.
constexpr const char* TCR_SOURCE = R"(
    constexpr int D = Dim;
    static_assert(D == 256 || D == 512, "ring kernel: head dim 256 or 512");
    // WPair warps share each tile (one at head dim 256, two or four at 512):
    // each scores D / WPair of the head dims, the partial scores are added
    // through shared memory (Report Step 91), and each accumulates D / WPair
    // of the output dims.
    constexpr int WP = WPair;
    static_assert(WP == 1 || WP == 2 || WP == 4, "ring kernel: 1, 2 or 4 warps a tile");
    static_assert(D / WP >= 128 && W % WP == 0, "ring kernel: warps a tile");
    constexpr int P = W / WP;
    constexpr int KC = D / 16 / WP;
    constexpr int IH = D / 64 / WP;
    // 128-dim chunks of the output a warp accumulates, eight m-tiles each.
    constexpr int NI = D / WP / 128;
    constexpr int MT = 8 * NI;
    constexpr int RK = D + 64;
    constexpr int RV = D + 16;
    constexpr int SK = 16 * RK;
    constexpr int SV = 16 * RV;
    constexpr int STAGE = SK + SV;
    struct alignas(16) q_vec_t {
        unsigned int w[4];
    };
    // The ring's base follows the static shared arrays. At 16 bytes past a
    // 32-byte boundary the head-dim-256 loop ran 6% slower (Report Step 91),
    // so the base is aligned to 128 bytes whatever the static arrays add up to.
    extern __shared__ __align__(128) unsigned char ring_smem[];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int pr = warp / WP;
    const int wi = warp - pr * WP;
    const int g = lane >> 2;
    const int t = lane & 3;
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
    // Lane t owns K dims (4i + t) * 16 + 4w + {0..3} at mma step c = 4i + w.
    const float scale_log2 = __int_as_float(ScaleBits) * 1.44269504089f;
    unsigned int qf[KC][2];
    if (g < G) {
        const auto* qrow = q + ((size_t)b * hq + h0 + g) * D;
        #pragma unroll
        for (int i = 0; i < IH; i++) {
            constexpr int QN = 16 * (int)sizeof(q[0]) / 16;
            q_vec_t qr[QN];
            const q_vec_t* qp = reinterpret_cast<const q_vec_t*>(qrow + (4 * (wi * IH + i) + t) * 16);
            #pragma unroll
            for (int n = 0; n < QN; n++) {
                qr[n] = qp[n];
            }
            auto qq = reinterpret_cast<decltype(q)>(&qr[0]);
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                qf[4 * i + w][0] = pack_h2(scale_log2 * (float)qq[4 * w], scale_log2 * (float)qq[4 * w + 1]);
                qf[4 * i + w][1] = pack_h2(scale_log2 * (float)qq[4 * w + 2], scale_log2 * (float)qq[4 * w + 3]);
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < KC; c++) {
            qf[c][0] = 0u;
            qf[c][1] = 0u;
        }
    }

    float m_run[2] = {-1e30f, -1e30f};
    float l_run[2] = {0.f, 0.f};
    float oacc[MT][4];
    #pragma unroll
    for (int i = 0; i < MT; i++) {
        oacc[i][0] = 0.f;
        oacc[i][1] = 0.f;
        oacc[i][2] = 0.f;
        oacc[i][3] = 0.f;
    }

    const size_t token_stride = (size_t)hkv * D;
    const size_t head_off = (size_t)kvh * D;

    __syncthreads();

    unsigned char* my_ring = ring_smem + (size_t)pr * Stages * STAGE;
    const int n_tiles_all = (t1 - t0 + 15) / 16;
    const int n_my = n_tiles_all > pr ? (n_tiles_all - pr + P - 1) / P : 0;
    // The warps sharing a tile sync on named barrier 1 + pr (0 is
    // __syncthreads); one warp only needs __syncwarp.
    auto tile_sync = [&]() {
        if constexpr (WP == 1) {
            __syncwarp();
        } else {
            asm volatile("bar.sync %0, %1;" :: "r"(1 + pr), "n"(32 * WP) : "memory");
        }
    };

    // Lane lp of the tile's warps copies chunk lp % (D / 16) of keys
    // KS kk + lp / (D / 16), kk < 16 / KS, of K and of V: 32 / KS 16-byte
    // cp.async per lane per tile.
    constexpr int KS = 32 * WP / (D / 16);
    static_assert(KS >= 1 && 16 % KS == 0, "ring kernel: keys a copy step");
    const int lp = wi * 32 + lane;
    // A tile's 16 keys lie on at most two pages: their pool rows are looked
    // up once a tile and each key's address is a page base plus its offset
    // (Report Step 92: the per-key lookup, division and 64-bit products were
    // about 40 instructions a copy, as many as the tile's math).
    const int kq = lp / (D / 16);
    const int ck_off = (lp % (D / 16)) * 16;
    const int tstride = hkv * D;
    auto issue = [&](int jt) {
        const int tb = t0 + (jt * P + pr) * 16;
        unsigned char* st = my_ring + (jt % Stages) * STAGE;
        const int a0 = fpo + tb;
        const int pg0 = a0 / PageSize;
        const int pg1 = (fpo + min(tb + 15, t1 - 1)) / PageSize;
        const int r0 = rows_cached ? s_rows[pg0 - first_page] : indices[pb + pg0];
        const int r1 = pg1 == pg0 ? r0 : (rows_cached ? s_rows[pg1 - first_page] : indices[pb + pg1]);
        const size_t o0 = (size_t)r0 * PageSize * tstride + head_off + ck_off;
        const size_t o1 = (size_t)r1 * PageSize * tstride + head_off + ck_off;
        // Keys before `brk` sit on the first page.
        const int brk = (pg0 + 1) * PageSize - a0;
        const int e0 = a0 - pg0 * PageSize;
        #pragma unroll
        for (int kk = 0; kk < 16 / KS; kk++) {
            const int key = KS * kk + kq;
            const bool first = key < brk;
            const size_t base = (first ? o0 : o1) + (size_t)((first ? e0 + key : key - brk) * tstride);
            const unsigned dk = (unsigned)__cvta_generic_to_shared(st + key * RK + ck_off);
            const unsigned dv = (unsigned)__cvta_generic_to_shared(st + SK + key * RV + ck_off);
            const int nb = tb + key < t1 ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dk), "l"(k_pool + base), "r"(nb));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dv), "l"(v_pool + base), "r"(nb));
        }
    };
    auto cvt2 = [](unsigned int x16) -> unsigned int {
        unsigned int h2;
        unsigned short s = (unsigned short)x16;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(s));
        return h2;
    };

    #pragma unroll
    for (int s0 = 0; s0 < Stages - 1; s0++) {
        if (s0 < n_my) {
            issue(s0);
        }
        asm volatile("cp.async.commit_group;");
    }
    for (int j = 0; j < n_my; j++) {
        if constexpr (WP == 1) {
            if (j + Stages - 1 < n_my) {
                issue(j + Stages - 1);
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 1));
            __syncwarp();
        } else {
            // Wait for this tile's copies, then sync with the other warp:
            // its copies land and it is done with the stage refilled next.
            asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 2));
            tile_sync();
            if (j + Stages - 1 < n_my) {
                issue(j + Stages - 1);
            }
            asm volatile("cp.async.commit_group;");
        }
        const unsigned char* st = my_ring + (j % Stages) * STAGE;
        const int tb = t0 + (j * P + pr) * 16;

        // Two accumulators, so the score MMAs form two dependent chains of
        // D / 32 instead of one of D / 16 (Report Step 89).
        float sa[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int i = 0; i < IH; i++) {
            const int ki = wi * IH + i;
            const uint4 k0 = *reinterpret_cast<const uint4*>(st + g * RK + (4 * ki + t) * 16);
            const uint4 k1 = *reinterpret_cast<const uint4*>(st + (g + 8) * RK + (4 * ki + t) * 16);
            const unsigned int w0[4] = {k0.x, k0.y, k0.z, k0.w};
            const unsigned int w1[4] = {k1.x, k1.y, k1.z, k1.w};
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                const unsigned int a0 = cvt2(w0[w] & 0xffffu);
                const unsigned int a1 = cvt2(w1[w] & 0xffffu);
                const unsigned int a2 = cvt2(w0[w] >> 16);
                const unsigned int a3 = cvt2(w1[w] >> 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(sa[w & 1][0]), "+f"(sa[w & 1][1]), "+f"(sa[w & 1][2]), "+f"(sa[w & 1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qf[4 * i + w][0]), "r"(qf[4 * i + w][1]));
            }
        }
        float s[4] = {sa[0][0] + sa[1][0], sa[0][1] + sa[1][1], sa[0][2] + sa[1][2], sa[0][3] + sa[1][3]};
        if constexpr (WP > 1) {
            // Swap partial scores within the tile's warps. Every warp adds the
            // same values in the same order, so their softmax states stay
            // identical. A slot is rewritten only after the next tile_sync,
            // which every warp reaches after reading this one.
            float* xch = reinterpret_cast<float*>(ring_smem + (size_t)P * Stages * STAGE) + pr * WP * 128;
            *reinterpret_cast<float4*>(xch + (wi * 32 + lane) * 4) = make_float4(s[0], s[1], s[2], s[3]);
            tile_sync();
            float4 o = *reinterpret_cast<const float4*>(xch + lane * 4);
            #pragma unroll
            for (int w = 1; w < WP; w++) {
                const float4 x = *reinterpret_cast<const float4*>(xch + (w * 32 + lane) * 4);
                o.x += x.x;
                o.y += x.y;
                o.z += x.z;
                o.w += x.w;
            }
            s[0] = o.x;
            s[1] = o.y;
            s[2] = o.z;
            s[3] = o.w;
        }
        if (tb + g >= t1) {
            s[0] = -INFINITY;
            s[1] = -INFINITY;
        }
        if (tb + g + 8 >= t1) {
            s[2] = -INFINITY;
            s[3] = -INFINITY;
        }
        float mx0 = fmaxf(s[0], s[2]);
        float mx1 = fmaxf(s[1], s[3]);
        #pragma unroll
        for (int off = 4; off < 32; off *= 2) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
        }
        const float nm0 = fmaxf(m_run[0], mx0);
        const float nm1 = fmaxf(m_run[1], mx1);
        const float f0 = exp2f(m_run[0] - nm0);
        const float f1 = exp2f(m_run[1] - nm1);
        m_run[0] = nm0;
        m_run[1] = nm1;
        const unsigned int hp01 = pack_h2(exp2f(s[0] - nm0), exp2f(s[1] - nm1));
        const unsigned int hp23 = pack_h2(exp2f(s[2] - nm0), exp2f(s[3] - nm1));
        float r0, r1, r2, r3;
        unpack_h2(hp01, r0, r1);
        unpack_h2(hp23, r2, r3);
        l_run[0] = l_run[0] * f0 + r0 + r2;
        l_run[1] = l_run[1] * f1 + r1 + r3;
        unsigned int b0, b1;
        asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b0) : "r"(hp01));
        asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b1) : "r"(hp23));
        // Once the running max settles, f0 and f1 are exactly 1 and the
        // rescale below is the identity; skip its 4 * MT multiplies then.
        const bool rescale = __any_sync(0xffffffffu, f0 != 1.f || f1 != 1.f);
        if (rescale) {
            #pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                oacc[mt][0] *= f0;
                oacc[mt][1] *= f1;
                oacc[mt][2] *= f0;
                oacc[mt][3] *= f1;
            }
        }

        // V: lane g of warp wi owns dims (8 (NI wi + i) + g) * 16 + {0..15},
        // i < NI, of keys 2t, 2t+1, 2t+8, 2t+9; m-tile 8i + q8 reads byte
        // pair 2 q8 of those 32.
        #pragma unroll
        for (int i = 0; i < NI; i++) {
            uint4 vv[4];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const int kk = 2 * t + (r & 1) + 8 * (r >> 1);
                vv[r] = *reinterpret_cast<const uint4*>(st + SK + kk * RV + (8 * (NI * wi + i) + g) * 16);
            }
            const unsigned int* vw0 = reinterpret_cast<const unsigned int*>(&vv[0]);
            const unsigned int* vw1 = reinterpret_cast<const unsigned int*>(&vv[1]);
            const unsigned int* vw2 = reinterpret_cast<const unsigned int*>(&vv[2]);
            const unsigned int* vw3 = reinterpret_cast<const unsigned int*>(&vv[3]);
            #pragma unroll
            for (int q8 = 0; q8 < 8; q8++) {
                const int mt = 8 * i + q8;
                const unsigned int sel = (q8 & 1) ? 0x7362u : 0x5140u;
                unsigned int x01, x23;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(x01) : "r"(vw0[q8 >> 1]), "r"(vw1[q8 >> 1]), "r"(sel));
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(x23) : "r"(vw2[q8 >> 1]), "r"(vw3[q8 >> 1]), "r"(sel));
                const unsigned int a0 = cvt2(x01 & 0xffffu);
                const unsigned int a1 = cvt2(x01 >> 16);
                const unsigned int a2 = cvt2(x23 & 0xffffu);
                const unsigned int a3 = cvt2(x23 >> 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(oacc[mt][0]), "+f"(oacc[mt][1]), "+f"(oacc[mt][2]), "+f"(oacc[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        if constexpr (WP == 1) {
            __syncwarp();
        }
    }
    asm volatile("cp.async.wait_group 0;");

    #pragma unroll
    for (int off = 4; off < 32; off *= 2) {
        l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], off);
        l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], off);
    }

    // The ring is free now: reuse it for the cross-warp merge.
    __syncthreads();
    float* s_o = reinterpret_cast<float*>(ring_smem);
    __shared__ float s_m[P][G];
    __shared__ float s_l[P][G];
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        const int h = 2 * t + j;
        if (h < G) {
            if (g == 0 && wi == 0) {
                s_m[pr][h] = m_run[j];
                s_l[pr][h] = l_run[j];
            }
            #pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const int dim = (8 * (NI * wi + (mt >> 3)) + g) * 16 + 2 * (mt & 7);
                s_o[(pr * G + h) * D + dim] = oacc[mt][j];
                s_o[(pr * G + h) * D + dim + 1] = oacc[mt][2 + j];
            }
        }
    }
    __syncthreads();
    // One thread a head folds the P partial softmax states into per-warp
    // factors, so the loop below is multiply-adds over four dims at a time
    // (Report Step 91: at head dim 512 eight heads made this loop 5.2 us a
    // CTA when every element recomputed the factors).
    __shared__ float s_f[P][G];
    __shared__ float s_bm[G];
    __shared__ float s_bl[G];
    if (threadIdx.x < G) {
        const int h = threadIdx.x;
        float bm = s_m[0][h];
        #pragma unroll
        for (int w = 1; w < P; w++) {
            bm = fmaxf(bm, s_m[w][h]);
        }
        float bl = 0.f;
        #pragma unroll
        for (int w = 0; w < P; w++) {
            const float f = exp2f(s_m[w][h] - bm);
            s_f[w][h] = f;
            bl += s_l[w][h] * f;
        }
        s_bm[h] = bm;
        s_bl[h] = bl;
    }
    __syncthreads();
    static_assert(D % 4 == 0, "four dims a step");
    for (int x = 4 * threadIdx.x; x < G * D; x += 4 * W * 32) {
        const int h = x / D;
        const int d = x - h * D;
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int w = 0; w < P; w++) {
            const float f = s_f[w][h];
            const float4 o4 = *reinterpret_cast<const float4*>(&s_o[(w * G + h) * D + d]);
            a[0] += o4.x * f;
            a[1] += o4.y * f;
            a[2] += o4.z * f;
            a[3] += o4.w * f;
        }
        const float bl = s_bl[h];
#ifdef MLXCEL_TCR_DIRECT
        // One split: this CTA holds the whole softmax, so it normalizes and
        // writes the output itself and no combine kernel runs.
        const float inv = 1.f / bl;
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            out[((size_t)b * hq + h0 + h) * D + d + e] = bl == 0.f ? 0.f : a[e] * inv;
        }
#else
        const size_t p = ((size_t)b * hq + h0 + h) * Splits + split;
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            part_o[p * D + d + e] = a[e];
        }
        if (d == 0) {
            part_ml[p * 2] = s_bm[h];
            part_ml[p * 2 + 1] = bl;
        }
#endif
    }
)";

constexpr const char* TC_HEADER = R"(
// f16x2 from two floats (lo in the low half), and back, without the CUDA
// toolkit's fp16 header (lablup/mlxcel#3538).
__device__ __forceinline__ unsigned int pack_h2(float lo, float hi) {
    unsigned int r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void unpack_h2(unsigned int x, float& lo, float& hi) {
    asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi) : "r"(x));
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

// Eight warps, each with a ring of three 16-key stages of K and V
// (16 * 320 + 16 * 272 bytes per stage): 227 KB, inside the B200's 227 KB
// per-block limit. At head dim 512 the warps pair up on one ring each
// (16 * 576 + 16 * 528 bytes per stage, 207 KB). Four warps (one per scheduler) left the mma, shared
// load and FP8 conversion latencies exposed (14.3 us); four stages gained
// nothing over three, two lost 0.2 us.
constexpr int kRingWarps = 8;
constexpr int kRingStages = 3;
constexpr int kRingSmemBytes = kRingWarps * kRingStages * (16 * 320 + 16 * 272);
// Narrow variant for launches of more than one wave (Report Step 84): four
// warps of a two-deep ring, 76 KB, so three CTAs share an SM and one CTA's
// start (query and page loads, the first copies' latency) and end (merge,
// output) overlap the others' streaming. Every CTA of a one-wave launch
// streams at once, so there the eight-warp ring stays. Gemma 4 31B at 64
// rows on a B200: sliding layer 85.2 to 67.6 us, global 51.5 to 47.2 us;
// four warps of three stages (two CTAs an SM) gave 78.5 and 47.0, two warps
// of three 73.4 and 72.4, two of four 94.3 and 71.8.
constexpr int kRingWarpsNarrow = 4;
constexpr int kRingStagesNarrow = 2;
constexpr int kRingSmemBytesNarrow = kRingWarpsNarrow * kRingStagesNarrow * (16 * 320 + 16 * 272);
constexpr int kRingWarpsNarrow3 = 3;
constexpr int kRingSmemBytesNarrow3 = kRingWarpsNarrow3 * kRingStagesNarrow * (16 * 320 + 16 * 272);
// Head dim 512 runs W / WPair tiles at once; behind the ring each warp keeps
// 512 bytes for swapping partial scores (Report Step 91).
constexpr int ring512_smem(int warps, int wpair, int stages) {
    return (warps / wpair) * stages * (16 * 576 + 16 * 528) + warps * 32 * 4 * 4;
}
// Head dim 512 (Report Steps 91 and 92): the warps sharing a tile split its
// scoring. A launch of more than one wave runs four warps (two tiles) of
// three stages in 108 KB, two CTAs an SM; one wave keeps eight warps of three
// stages. Gemma 4 31B on a B200, 580 tokens: 64 rows 48.2 to 33.9 us, 32
// rows 22.8 to 19.6 us. `MLXCEL_PAGED_RING512_QUAD=1` has four warps share a
// tile instead (eight warps a CTA beyond one wave, sixteen within), which won
// before the copy issue was rewritten (Step 92) and now loses 2.7 us at 64
// rows.
constexpr int kRing512Warps = 16;
constexpr int kRing512WarpsNarrow = 8;
constexpr int kRing512Stages = 3;
constexpr int kRing512SmemNarrow =
    ring512_smem(kRing512WarpsNarrow, 4, kRing512Stages) > ring512_smem(kRingWarpsNarrow, 2, kRing512Stages)
        ? ring512_smem(kRing512WarpsNarrow, 4, kRing512Stages)
        : ring512_smem(kRingWarpsNarrow, 2, kRing512Stages);
static_assert(ring512_smem(kRing512Warps, 4, kRing512Stages) <= kRingSmemBytes,
              "ring smem at head dim 512");
static_assert(ring512_smem(kRingWarps, 2, kRingStages) <= kRingSmemBytes,
              "pair ring smem at head dim 512");

struct Kernels {
    std::optional<mlx::core::fast::CustomKernelFunction> split_float;
    std::optional<mlx::core::fast::CustomKernelFunction> split_fp8;
    std::optional<mlx::core::fast::CustomKernelFunction> split_tcr;
    std::optional<mlx::core::fast::CustomKernelFunction> split_tcr_direct;
    std::optional<mlx::core::fast::CustomKernelFunction> split_tcr_n;
    std::optional<mlx::core::fast::CustomKernelFunction> split_tcr_direct_n;
    std::optional<mlx::core::fast::CustomKernelFunction> split_tcr_n3;
    std::optional<mlx::core::fast::CustomKernelFunction> split_tcr_direct_n3;
    std::optional<mlx::core::fast::CustomKernelFunction> split_tcr_q;
    std::optional<mlx::core::fast::CustomKernelFunction> split_tcr_direct_q;
    std::optional<mlx::core::fast::CustomKernelFunction> combine;
    std::once_flag once;
};

Kernels& kernels() {
    static Kernels k;
    std::call_once(k.once, [] {
        const std::vector<std::string> in = {
            "q", "k_pool", "v_pool", "indices", "indptr", "last_page_len", "first_page_offset"};
        const std::vector<std::string> out = {"part_o", "part_ml"};
        // The split count is a runtime value (the grid's y extent, the
        // partials' third axis), not a template argument. It follows the
        // batch size (one wave of CTAs over rows x head groups), so as a
        // template argument every new batch size and KV tier compiled a new
        // split and combine kernel through NVRTC, 1.3 to 1.6 s each, inside a
        // serving step: a request that joined a wave late cost its batch
        // 100 ms to 3.5 s (Report Step 62).
        const std::string split_count = "    const int Splits = (int)gridDim.y;\n";
        k.split_float = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split", in, out, split_count + SPLIT_SOURCE,
            SPLIT_HEADER_FLOAT);
        k.split_fp8 = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split_fp8", in, out, split_count + SPLIT_SOURCE,
            SPLIT_HEADER_FP8);
        k.split_tcr = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split_tcr", in, out, split_count + TCR_SOURCE, TC_HEADER,
            true, kRingSmemBytes);
        k.split_tcr_direct = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split_tcr_direct", in, {"out"},
            std::string("#define MLXCEL_TCR_DIRECT\n") + split_count + TCR_SOURCE, TC_HEADER,
            true, kRingSmemBytes);
        k.split_tcr_n = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split_tcr_n", in, out, split_count + TCR_SOURCE, TC_HEADER,
            true, kRingSmemBytesNarrow);
        k.split_tcr_direct_n = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split_tcr_direct_n", in, {"out"},
            std::string("#define MLXCEL_TCR_DIRECT\n") + split_count + TCR_SOURCE, TC_HEADER,
            true, kRingSmemBytesNarrow);
        k.split_tcr_n3 = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split_tcr_n3", in, out, split_count + TCR_SOURCE, TC_HEADER,
            true, kRingSmemBytesNarrow3);
        k.split_tcr_direct_n3 = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split_tcr_direct_n3", in, {"out"},
            std::string("#define MLXCEL_TCR_DIRECT\n") + split_count + TCR_SOURCE, TC_HEADER,
            true, kRingSmemBytesNarrow3);
        k.split_tcr_q = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split_tcr_q", in, out, split_count + TCR_SOURCE, TC_HEADER,
            true, kRing512SmemNarrow);
        k.split_tcr_direct_q = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_split_tcr_direct_q", in, {"out"},
            std::string("#define MLXCEL_TCR_DIRECT\n") + split_count + TCR_SOURCE, TC_HEADER,
            true, kRing512SmemNarrow);
        k.combine = mlx::core::fast::cuda_kernel(
            "mlxcel_paged_decode_combine", {"part_o", "part_ml"}, {"out"},
            std::string("    const int Splits = (int)part_ml_shape[2];\n") + COMBINE_SOURCE);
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

// Ring CTAs an SM holds, from the shared memory each takes (the ring
// kernels' 32 warps a CTA at most and their registers allow more).
int ring_ctas_per_sm(int smem_bytes) {
    static const int per_sm = [] {
        int v = 0;
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) !=
                cudaSuccess) {
            cudaGetLastError();
            v = 0;
        }
#endif
        return v;
    }();
    // The driver reserves 1 KB of shared memory per CTA.
    return per_sm / (smem_bytes + 1024);
}

// The ring kernel needs the E4M3 pair conversion (sm_89) and its 227 KB
// of dynamic shared memory per block (sm_90 and later).
bool ring_supported() {
    static const bool ok = [] {
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
        int dev = 0;
        int major = 0;
        int smem = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
                cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return major >= 9 && smem >= kRingSmemBytes;
#else
        return false;
#endif
    }();
    return ok;
}

bool split_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("MLXCEL_PAGED_DECODE_SPLIT");
        return !(e && std::string(e) == "0");
    }();
    return on;
}

// The FP8 ring launch for `b` rows of `hq` query heads in GQA groups of
// `n_rep` at head dim `d`: query heads per CTA, splits, narrow ring, three
// warps, four-warp-pair (quad) tiles. The launcher and `mlxcel tune
// --kernels` (through `paged_ring_plan`) read the same plan.
struct RingPlan {
    int tg;
    int splits;
    bool narrow;
    bool w3;
    bool quad;
};

RingPlan ring_plan(int n_rep, int hq, int d, int b) {
    // A tuned (query heads per CTA, splits, narrow, three-warp) choice for
    // this GQA group, head dim and row bucket (`kernel_tactics.h`, written
    // by `mlxcel tune --kernels`) replaces the rules below; the env
    // overrides still win.
    using mlxcel::tactics::Op;
    const int geo = (n_rep << 16) | d;
    auto tuned = [&](Op op) { return mlxcel::tactics::kernel_tactic(op, geo, b); };
    int tg = std::min(n_rep, 8);
    while (n_rep % tg != 0) {
        tg--;
    }
    if (const int g_t = tuned(Op::PagedRingGroup); g_t >= 1 && g_t <= 8 && n_rep % g_t == 0) {
        tg = g_t;
    }
    const int tblocks = hq / tg;
    int tsplits = std::min(256, std::max(1, sm_count() / std::max(1, tblocks * b)));
    if (const int s_t = tuned(Op::PagedRingSplits); s_t >= 1 && s_t <= 256) {
        tsplits = s_t;
    }
    // More CTAs than one wave: the narrow ring, three CTAs per SM.
    // MLXCEL_PAGED_RING_NARROW=0 keeps eight warps, =1 forces the narrow ring.
    static const int narrow_env = [] {
        const char* v = std::getenv("MLXCEL_PAGED_RING_NARROW");
        return v ? std::atoi(v) : -1;
    }();
    const int narrow_t = narrow_env == -1 ? tuned(Op::PagedRingNarrow) : -1;
    const bool narrow = narrow_env == 1 || narrow_t == 1 ||
        (narrow_env != 0 && narrow_t != 0 && tblocks * tsplits * b > sm_count());
    static const bool quad512 = [] {
        const char* v = std::getenv("MLXCEL_PAGED_RING512_QUAD");
        return v && std::string(v) == "1";
    }();
    const bool quad = d == 512 && quad512;
    static const int w3_env = [] {
        const char* v = std::getenv("MLXCEL_PAGED_RING_W3");
        return v ? std::atoi(v) : -1;
    }();
    // Head dim 256 beyond one wave: four warps a CTA (three CTAs an SM)
    // or three (four CTAs an SM, so a CTA's slice takes about 4/3 as
    // long). A launch takes the three-warp ring when its whole waves,
    // weighted that way, finish sooner: 4 x waves(3 warps) < 3 x
    // waves(4 warps). Gemma 4 31B on a B200 (Report Step 96): three
    // warps won at 32 and 64 rows and lost at 16, 24, 48 and 96, as the
    // rule predicts; 64 rows' sliding layer 56.6 to 55.0 us.
    // `MLXCEL_PAGED_RING_W3=0` keeps four warps, `=1` forces three.
    bool w3 = false;
    if (d == 256 && narrow && w3_env != 0) {
        const int ctas = tblocks * tsplits * b;
        const int s4 = ring_ctas_per_sm(kRingSmemBytesNarrow) * sm_count();
        const int s3 = ring_ctas_per_sm(kRingSmemBytesNarrow3) * sm_count();
        const int w3_t = w3_env == -1 ? tuned(Op::PagedRingW3) : -1;
        w3 = w3_env == 1 || w3_t == 1 ||
            (w3_t != 0 && s3 > 0 && s4 > 0 &&
             4 * ((ctas + s3 - 1) / s3) < 3 * ((ctas + s4 - 1) / s4));
    }
    return {tg, tsplits, narrow, w3, quad};
}

} // namespace

void paged_ring_plan(int n_rep, int hq, int d, int b, int out[5]) {
    const RingPlan p = ring_plan(n_rep, hq, d, b);
    out[0] = p.tg;
    out[1] = p.splits;
    out[2] = p.narrow ? 1 : 0;
    out[3] = p.w3 ? 1 : 0;
    out[4] = p.quad ? 1 : 0;
}

int paged_split_sm_count() {
    return sm_count();
}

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
    auto combine = [&](const mlx::core::array& part_o,
                       const mlx::core::array& part_ml) -> mlx::core::array {
        std::vector<std::pair<std::string, TemplateArg>> combine_args = {
            {"Dim", d},
            {"OType", q.dtype()},
        };
        return (*ks.combine)(
            {part_o, part_ml},
            {Shape{b, hq, 1, d}},
            {q.dtype()},
            std::make_tuple(d * hq, b, 1),
            std::make_tuple(d, 1, 1),
            combine_args,
            std::nullopt,
            false,
            mlx::core::StreamOrDevice{})[0];
    };
    const std::vector<mlx::core::array> ins = {
        q, k_pool, v_pool, indices, indptr, last_page_len, first_page_offset};

    // An FP8 pool at head dim 256 takes the tensor-core ring kernel (Report
    // Step 56): eight warps of a three-deep ring, and one CTA per (row,
    // query-head group) slice, with as many slices as fill about one wave.
    // At eight rows of Gemma 4 31B that is one slice, which writes the
    // output itself: the sliding layer drops from 14.4 + 2.3 us (split and
    // combine) to 10.8 us on a B200. Head dim 512 (the global layers) runs
    // two warps per tile (Step 57): four slices per row at eight rows, 10.4 +
    // 2.6 us (combine) against the CUDA-core kernel's 26.3 + 3.1; one slice
    // was 22.5 us, two 13.8 + 2.5, eight 16.0 + 2.8; it now runs four warps
    // per tile (Step 91). `MLXCEL_PAGED_SPLIT_RING=0`
    // takes the CUDA-core kernel instead, `MLXCEL_PAGED_SPLIT_RING512=0` only
    // at head dim 512.
    static const bool ring_on = [] {
        const char* v = std::getenv("MLXCEL_PAGED_SPLIT_RING");
        return !(v && std::string(v) == "0");
    }();
    static const bool ring512 = [] {
        const char* v = std::getenv("MLXCEL_PAGED_SPLIT_RING512");
        return !(v && std::string(v) == "0");
    }();
    if (ring_on && fp8 && (d == 256 || (d == 512 && ring512)) && ring_supported()) {
        const RingPlan plan = ring_plan(n_rep, hq, d, b);
        const int tg = plan.tg;
        const int tblocks = hq / tg;
        const int tsplits = plan.splits;
        const bool narrow = plan.narrow;
        const bool w3 = plan.w3;
        const bool quad = plan.quad;
        const int wpair = quad ? 4 : d / 256;
        const int ring_warps = quad ? (narrow ? kRing512WarpsNarrow : kRing512Warps)
                                    : w3 ? kRingWarpsNarrow3
                                    : (narrow ? kRingWarpsNarrow : kRingWarps);
        const int stages = d == 512 ? kRing512Stages : (narrow ? kRingStagesNarrow : kRingStages);
        std::vector<std::pair<std::string, TemplateArg>> tcr_args = {
            {"Dim", d},
            {"G", tg},
            {"NRep", n_rep},
            {"PageSize", page_size},
            {"W", ring_warps},
            {"WPair", wpair},
            {"Stages", stages},
            {"ScaleBits", scale_bits},
            {"QType", q.dtype()},
            {"KVType", k_pool.dtype()},
            {"VType", v_pool.dtype()},
        };
        const auto grid = std::make_tuple(32 * ring_warps * tblocks, tsplits, b);
        const auto block = std::make_tuple(32 * ring_warps, 1, 1);
        // The narrow head-dim-512 ring (three stages) has its own shared
        // memory size; the one-wave ring at either head dim fits 227 KB.
        const bool n512 = d == 512 && narrow;
        auto& direct = n512 ? ks.split_tcr_direct_q
                       : w3     ? ks.split_tcr_direct_n3
                       : narrow ? ks.split_tcr_direct_n
                                : ks.split_tcr_direct;
        auto& split_k = n512 ? ks.split_tcr_q
                        : w3 ? ks.split_tcr_n3
                        : narrow ? ks.split_tcr_n : ks.split_tcr;
        if (tsplits == 1) {
            return (*direct)(
                ins, {Shape{b, hq, 1, d}}, {q.dtype()}, grid, block, tcr_args,
                std::nullopt, false, mlx::core::StreamOrDevice{})[0];
        }
        auto parts = (*split_k)(
            ins,
            {Shape{b, hq, tsplits, d}, Shape{b, hq, tsplits, 2}},
            {mlx::core::float32, mlx::core::float32},
            grid, block, tcr_args, std::nullopt, false, mlx::core::StreamOrDevice{});
        return combine(parts[0], parts[1]);
    }

    std::vector<std::pair<std::string, TemplateArg>> split_args = {
        {"Dim", d},
        {"G", g},
        {"NRep", n_rep},
        {"PageSize", page_size},
        {"Lpt", lpt},
        {"ScaleBits", scale_bits},
        {"QType", q.dtype()},
        {"KVType", k_pool.dtype()},
        {"VType", v_pool.dtype()},
    };
    auto parts = (fp8 ? *ks.split_fp8 : *ks.split_float)(
        ins,
        {Shape{b, hq, splits, d}, Shape{b, hq, splits, 2}},
        {mlx::core::float32, mlx::core::float32},
        std::make_tuple(128 * head_blocks, splits, b),
        std::make_tuple(128, 1, 1),
        split_args,
        std::nullopt,
        false,
        mlx::core::StreamOrDevice{});
    return combine(parts[0], parts[1]);
}

} // namespace mlxcel::turbo
