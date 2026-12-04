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
//
// Standalone NVFP4 matrix-vector microbenchmark used to design the tensor-core
// decode kernel in the CUDA overlay of mlx/backend/cuda/quantized/qmm/fp_qmv.cu
// (see docs/benchmark_results/Gemma4_sm100_Optimization_Report.md). It runs the
// Gemma 4 31B decode shapes on random NVFP4 weights, rotating eight weight
// copies so every launch streams from HBM, and checks each variant against an
// fp64 host reference.
//
//   nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a \
//       -o fp4_gemv_bench fp4_gemv_bench.cu && ./fp4_gemv_bench
//
// Variant names match the run ids in Gemma4_sm100_Optimization_Runs.csv.

// Standalone NVFP4 GEMV microbenchmark: y[n] = sum_k x[k] * fp4(w[n,k]) * e4m3(s[n,k/16])
// Layout matches MLX native nvfp4: w uint32 [N, K/8] (nibble 0 = bits 0..3),
// scales uint8 e4m3 [N, K/16], x bf16 [K], y bf16 [N].
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

static float fp4_val(uint32_t nib) {
  static const float lut[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  float v = lut[nib & 7];
  return (nib & 8) ? -v : v;
}
static float e4m3_to_float(uint8_t b) {
  __nv_fp8_e4m3 f; *reinterpret_cast<uint8_t*>(&f) = b; return float(f);
}

// ---------------- V0: upstream MLX fp_qmv_impl (nvfp4, n_per_thread=4) ----------------
__device__ __forceinline__ float fp4_dev(uint32_t nib) {
  // match cutlass converter semantics (exact)
  const float lut[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  float v = lut[nib & 7];
  return (nib & 8) ? -v : v;
}

template <int rows_per_block>
__global__ void v0_kernel(const uint32_t* mat, const uint8_t* scales_, const __nv_bfloat16* vec,
                          __nv_bfloat16* out, int rows, int cols) {
  constexpr int n_per_thread = 4, vals_per_item = 8, group_size = 16;
  constexpr int nv_per_thread = vals_per_item * n_per_thread;  // 32
  int lane = threadIdx.x;
  int row = blockIdx.y * rows_per_block + threadIdx.y;
  int packed_cols = cols / vals_per_item;
  if (row >= rows) return;
  constexpr int scales_per_step = nv_per_thread / group_size;  // 2
  constexpr int scale_step = (32 * nv_per_thread) / group_size;
  constexpr int n_per_step = n_per_thread / scales_per_step;  // 2
  const uint8_t* scales = scales_ + row * (cols / group_size) + (lane * nv_per_thread) / group_size;
  float sum = 0.f;
  for (int col = n_per_thread * lane; col < packed_cols; col += 32 * n_per_thread) {
    uint4 m4 = *reinterpret_cast<const uint4*>(mat + (size_t)row * packed_cols + col);
    const uint32_t* lm = reinterpret_cast<const uint32_t*>(&m4);
    const __nv_bfloat16* lv = vec + vals_per_item * col;
    __nv_bfloat16 v[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) *reinterpret_cast<uint4*>(v + 8 * i) = *reinterpret_cast<const uint4*>(lv + 8 * i);
#pragma unroll
    for (int i = 0; i < scales_per_step; ++i) {
      float2 ls = {0.f, 0.f};
#pragma unroll
      for (int j = 0; j < n_per_step; ++j) {
        int k = n_per_step * i + j;
        uint32_t q = lm[k];
#pragma unroll
        for (int t = 0; t < 8; t += 2) {
          ls.x += fp4_dev(q >> (4 * t)) * __bfloat162float(v[8 * k + t]);
          ls.y += fp4_dev(q >> (4 * t + 4)) * __bfloat162float(v[8 * k + t + 1]);
        }
      }
      __nv_fp8_e4m3 s; *reinterpret_cast<uint8_t*>(&s) = scales[i];
      sum += (ls.x + ls.y) * float(s);
    }
    scales += scale_step;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
  if (lane == 0) out[row] = __float2bfloat16(sum);
}

// ---------------- V1: R rows per warp, U-step unroll, half-trick dequant, fp32 FMA ----------------
// nibble -> f16 bits: sign<<15 | (e1 e0 m)<<9  == true value * 2^-14 (exact, incl. subnormal 0.5)
__device__ __forceinline__ void dq8(uint32_t q, float f[8]) {
  // produces values in order nibble 0..7 (times 2^-14)
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    uint32_t v = (q >> (4 * p)) & 0x000F000Fu;  // nibble p (low lane), nibble p+4 (high lane)
    uint32_t h = ((v & 0x00080008u) << 12) | ((v & 0x00070007u) << 9);
    __half2 h2 = *reinterpret_cast<__half2*>(&h);
    float2 ff = __half22float2(h2);
    f[p] = ff.x;
    f[p + 4] = ff.y;
  }
}

__device__ __forceinline__ uint4 ld_stream(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

template <int R, int U, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void v1_kernel(const uint32_t* __restrict__ mat,
                                                         const uint8_t* __restrict__ scales,
                                                         const __nv_bfloat16* __restrict__ vec,
                                                         __nv_bfloat16* __restrict__ out, int rows, int cols) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int row0 = (blockIdx.x * WARPS + warp) * R;
  if (row0 >= rows) return;
  const int chunks = cols / 32;  // 16B chunks (32 values) per row
  const int pc = cols / 8;       // packed words per row
  const int sc = cols / 16;      // scales per row
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  for (int c0 = lane; c0 < chunks; c0 += 32 * U) {
    uint4 w[U][R];
    uint16_t s[U][R];
    uint4 xv[U][4];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int c = c0 + 32 * u;
      bool ok = c < chunks;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        int row = min(row0 + r, rows - 1);
        w[u][r] = ok ? ld_stream(mat + (size_t)row * pc + 4 * c) : make_uint4(0, 0, 0, 0);
        s[u][r] = ok ? *reinterpret_cast<const uint16_t*>(scales + (size_t)row * sc + 2 * c) : 0;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[u][i] = ok ? *reinterpret_cast<const uint4*>(vec + 32 * c + 8 * i) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      float xf[32];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&xv[u][i]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 t = __bfloat1622float2(b[j]);
          xf[8 * i + 2 * j] = t.x;
          xf[8 * i + 2 * j + 1] = t.y;
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint32_t* q = reinterpret_cast<const uint32_t*>(&w[u][r]);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          float a0 = 0.f, a1 = 0.f;
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            float f[8];
            dq8(q[2 * g + k], f);
#pragma unroll
            for (int t = 0; t < 8; t += 2) {
              a0 = fmaf(f[t], xf[16 * g + 8 * k + t], a0);
              a1 = fmaf(f[t + 1], xf[16 * g + 8 * k + t + 1], a1);
            }
          }
          __nv_fp8_e4m3 sv; *reinterpret_cast<uint8_t*>(&sv) = (uint8_t)(s[u][r] >> (8 * g));
          acc[r] = fmaf(a0 + a1, float(sv) * 16384.f, acc[r]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0 && row0 + r < rows) out[row0 + r] = __float2bfloat16(v);
  }
}


template <int R, int U, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void ld_kernel(const uint32_t* __restrict__ mat, const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ vec, __nv_bfloat16* __restrict__ out, int rows, int cols) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int row0 = (blockIdx.x * WARPS + warp) * R;
  if (row0 >= rows) return;
  const int chunks = cols / 32, pc = cols / 8;
  uint32_t acc[R] = {};
  for (int c0 = lane; c0 < chunks; c0 += 32 * U) {
    uint4 w[U][R];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int r = 0; r < R; ++r) { int c = c0 + 32*u; w[u][r] = c < chunks ? ld_stream(mat + (size_t)min(row0+r,rows-1) * pc + 4 * c) : make_uint4(0,0,0,0); }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int r = 0; r < R; ++r) acc[r] ^= w[u][r].x ^ w[u][r].y ^ w[u][r].z ^ w[u][r].w;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) { uint32_t v = acc[r];
    for (int o = 16; o > 0; o >>= 1) v ^= __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0 && row0 + r < rows) out[row0 + r] = __float2bfloat16((float)(v & 1)); }
}

__device__ __forceinline__ float fma_nz(float a, float b, float c) {
  float d; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c)); return d;
}
__device__ __forceinline__ float mul_nz(float a, float b) {
  float d; asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d;
}
// nibble p of q -> fp32 equal to fp4 * 2^-126 (exact; e=0 lands in subnormal range)
template <int p>
__device__ __forceinline__ float nib_f(uint32_t q) {
  uint32_t mag = (p <= 5) ? ((q << (22 - 4 * p)) & 0x01C00000u) : ((q >> (4 * p - 22)) & 0x01C00000u);
  uint32_t sgn = (q << (28 - 4 * p)) & 0x80000000u;
  return __uint_as_float(mag | sgn);
}

template <int R, int U, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void v2_kernel(const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales, const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out, int rows, int cols) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int row0 = (blockIdx.x * WARPS + warp) * R;
  if (row0 >= rows) return;
  const int chunks = cols / 32, pc = cols / 8, sc = cols / 16;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  for (int c0 = lane; c0 < chunks; c0 += 32 * U) {
    uint4 w[U][R]; uint16_t s[U][R]; uint4 xv[U][4];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int c = c0 + 32 * u; bool ok = c < chunks;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        int row = min(row0 + r, rows - 1);
        w[u][r] = ok ? ld_stream(mat + (size_t)row * pc + 4 * c) : make_uint4(0, 0, 0, 0);
        s[u][r] = ok ? *reinterpret_cast<const uint16_t*>(scales + (size_t)row * sc + 2 * c) : 0;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[u][i] = ok ? *reinterpret_cast<const uint4*>(vec + 32 * c + 8 * i) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      float xf[32];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t* b = reinterpret_cast<const uint32_t*>(&xv[u][i]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          xf[8 * i + 2 * j] = __uint_as_float(b[j] << 16);
          xf[8 * i + 2 * j + 1] = __uint_as_float(b[j] & 0xFFFF0000u);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint32_t* q = reinterpret_cast<const uint32_t*>(&w[u][r]);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          float a0 = 0.f, a1 = 0.f;
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            uint32_t qq = q[2 * g + k];
            const float* xx = xf + 16 * g + 8 * k;
            a0 = fma_nz(nib_f<0>(qq), xx[0], a0); a1 = fma_nz(nib_f<1>(qq), xx[1], a1);
            a0 = fma_nz(nib_f<2>(qq), xx[2], a0); a1 = fma_nz(nib_f<3>(qq), xx[3], a1);
            a0 = fma_nz(nib_f<4>(qq), xx[4], a0); a1 = fma_nz(nib_f<5>(qq), xx[5], a1);
            a0 = fma_nz(nib_f<6>(qq), xx[6], a0); a1 = fma_nz(nib_f<7>(qq), xx[7], a1);
          }
          __nv_fp8_e4m3 sv; *reinterpret_cast<uint8_t*>(&sv) = (uint8_t)(s[u][r] >> (8 * g));
          float gs = mul_nz(a0 + a1, 8.507059173023462e37f);  // 2^126
          acc[r] = fmaf(gs, float(sv), acc[r]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0 && row0 + r < rows) out[row0 + r] = __float2bfloat16(v);
  }
}

// ---------------- TC: tensor-core GEMV, A = bf16(fp4 * e4m3) exact, fp32 accumulate ----------------
__device__ __forceinline__ void fp4x8_to_bf16(uint32_t q, uint32_t r[4]) {
  // r[p] = bf16x2 (n_p, n_{p+4}) magnitude via byte-permute LUT, then sign
  const uint32_t Ht0 = 0x3F3F3F00u, Ht1 = 0x40404040u;
  const uint32_t Lt0 = 0xC0800000u, Lt1 = 0xC0804000u;
  uint32_t q7 = q & 0x77777777u;
  uint32_t sa = __byte_perm(q7, 0, 0x0020);  // nibbles [n0,n1,n4,n5]
  uint32_t sb = __byte_perm(q7, 0, 0x0031);  // nibbles [n2,n3,n6,n7]
  uint32_t Ha = __byte_perm(Ht0, Ht1, sa), La = __byte_perm(Lt0, Lt1, sa);
  uint32_t Hb = __byte_perm(Ht0, Ht1, sb), Lb = __byte_perm(Lt0, Lt1, sb);
  r[0] = __byte_perm(La, Ha, 0x6240) | ((q << 12) & 0x80008000u);
  r[1] = __byte_perm(La, Ha, 0x7351) | ((q << 8) & 0x80008000u);
  r[2] = __byte_perm(Lb, Hb, 0x6240) | ((q << 4) & 0x80008000u);
  r[3] = __byte_perm(Lb, Hb, 0x7351) | (q & 0x80008000u);
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&s));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t e4m3_bf16x2(uint8_t b) {
  __nv_fp8_e4m3 f; *reinterpret_cast<uint8_t*>(&f) = b;
  __nv_bfloat16 h = __float2bfloat16(float(f));
  uint32_t u = *reinterpret_cast<uint16_t*>(&h);
  return u | (u << 16);
}
__device__ __forceinline__ void mma_bf16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int U, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void tc_kernel(const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales, const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out, int rows, int cols) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = lane >> 2, t = lane & 3;
  int row0 = (blockIdx.x * WARPS + warp) * 16;
  if (row0 >= rows) return;
  const int pc = cols / 8, sc = cols / 16;
  const uint32_t* wg = mat + (size_t)(row0 + g) * pc;
  const uint32_t* wh = mat + (size_t)(row0 + g + 8) * pc;
  const uint8_t* sg = scales + (size_t)(row0 + g) * sc;
  const uint8_t* sh = scales + (size_t)(row0 + g + 8) * sc;
  const bool xl = (g == 0);
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  const int iters = cols / 128;
  for (int it0 = 0; it0 < iters; it0 += U) {
    uint4 wa[U], wb[U], xv[U][4];
    uint16_t s_a[U], s_b[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u; bool ok = it < iters;
      int kc = it * 128 + 32 * t;  // first value of this thread's chunk
      wa[u] = ok ? ld_stream(wg + kc / 8) : make_uint4(0, 0, 0, 0);
      wb[u] = ok ? ld_stream(wh + kc / 8) : make_uint4(0, 0, 0, 0);
      s_a[u] = ok ? *reinterpret_cast<const uint16_t*>(sg + kc / 16) : 0;
      s_b[u] = ok ? *reinterpret_cast<const uint16_t*>(sh + kc / 16) : 0;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[u][i] = (ok && xl) ? *reinterpret_cast<const uint4*>(vec + kc + 8 * i) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const uint32_t* qa = reinterpret_cast<const uint32_t*>(&wa[u]);
      const uint32_t* qb = reinterpret_cast<const uint32_t*>(&wb[u]);
#pragma unroll
      for (int w = 0; w < 4; ++w) {  // word w = values 8w..8w+7 of the chunk, group w/2
        uint32_t sA = e4m3_bf16x2((uint8_t)(s_a[u] >> (8 * (w >> 1))));
        uint32_t sB = e4m3_bf16x2((uint8_t)(s_b[u] >> (8 * (w >> 1))));
        uint32_t R[4], S[4];
        fp4x8_to_bf16(qa[w], R);
        fp4x8_to_bf16(qb[w], S);
#pragma unroll
        for (int p = 0; p < 4; ++p) { R[p] = bmul2(R[p], sA); S[p] = bmul2(S[p], sB); }
        const uint32_t* X = reinterpret_cast<const uint32_t*>(&xv[u][w]);  // (x0,x1),(x2,x3),(x4,x5),(x6,x7)
        uint32_t B0 = __byte_perm(X[0], X[2], 0x5410), B1 = __byte_perm(X[0], X[2], 0x7632);
        uint32_t B2 = __byte_perm(X[1], X[3], 0x5410), B3 = __byte_perm(X[1], X[3], 0x7632);
        mma_bf16(c, R[0], S[0], R[1], S[1], B0, B1);
        mma_bf16(c, R[2], S[2], R[3], S[3], B2, B3);
      }
    }
  }
  if (t == 0) {
    out[row0 + g] = __float2bfloat16(c[0]);
    out[row0 + g + 8] = __float2bfloat16(c[2]);
  }
}

// TC2: block = 16 rows, W warps split K (warp w takes iterations w, w+W, ...), smem reduction.
template <int U, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void tc2_kernel(const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales, const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out, int rows, int cols) {
  __shared__ float red[WARPS][16];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = lane >> 2, t = lane & 3;
  int row0 = blockIdx.x * 16;
  const int pc = cols / 8, sc = cols / 16;
  const uint32_t* wg = mat + (size_t)(row0 + g) * pc;
  const uint32_t* wh = mat + (size_t)(row0 + g + 8) * pc;
  const uint8_t* sg = scales + (size_t)(row0 + g) * sc;
  const uint8_t* sh = scales + (size_t)(row0 + g + 8) * sc;
  const bool xl = (g == 0);
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  const int iters = cols / 128;
  for (int it0 = warp; it0 < iters; it0 += U * WARPS) {
    uint4 wa[U], wb[U], xv[U][4];
    uint16_t s_a[U], s_b[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * WARPS; bool ok = it < iters;
      int kc = it * 128 + 32 * t;
      wa[u] = ok ? ld_stream(wg + kc / 8) : make_uint4(0, 0, 0, 0);
      wb[u] = ok ? ld_stream(wh + kc / 8) : make_uint4(0, 0, 0, 0);
      s_a[u] = ok ? *reinterpret_cast<const uint16_t*>(sg + kc / 16) : 0;
      s_b[u] = ok ? *reinterpret_cast<const uint16_t*>(sh + kc / 16) : 0;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[u][i] = (ok && xl) ? *reinterpret_cast<const uint4*>(vec + kc + 8 * i) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const uint32_t* qa = reinterpret_cast<const uint32_t*>(&wa[u]);
      const uint32_t* qb = reinterpret_cast<const uint32_t*>(&wb[u]);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t sA = e4m3_bf16x2((uint8_t)(s_a[u] >> (8 * (w >> 1))));
        uint32_t sB = e4m3_bf16x2((uint8_t)(s_b[u] >> (8 * (w >> 1))));
        uint32_t R[4], S[4];
        fp4x8_to_bf16(qa[w], R);
        fp4x8_to_bf16(qb[w], S);
#pragma unroll
        for (int p = 0; p < 4; ++p) { R[p] = bmul2(R[p], sA); S[p] = bmul2(S[p], sB); }
        const uint32_t* X = reinterpret_cast<const uint32_t*>(&xv[u][w]);
        uint32_t B0 = __byte_perm(X[0], X[2], 0x5410), B1 = __byte_perm(X[0], X[2], 0x7632);
        uint32_t B2 = __byte_perm(X[1], X[3], 0x5410), B3 = __byte_perm(X[1], X[3], 0x7632);
        mma_bf16(c, R[0], S[0], R[1], S[1], B0, B1);
        mma_bf16(c, R[2], S[2], R[3], S[3], B2, B3);
      }
    }
  }
  if (t == 0) { red[warp][g] = c[0]; red[warp][g + 8] = c[2]; }
  __syncthreads();
  if (threadIdx.x < 16) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) v += red[w][threadIdx.x];
    out[row0 + threadIdx.x] = __float2bfloat16(v);
  }
}

// TC2 load-only ablation: MODE bit0 = load scales, bit1 = load x, bit2 = do math
template <int U, int WARPS, int MODE>
__global__ __launch_bounds__(32 * WARPS) void tcab_kernel(const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales, const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out, int rows, int cols) {
  __shared__ float red[WARPS][16];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = lane >> 2, t = lane & 3;
  int row0 = blockIdx.x * 16;
  const int pc = cols / 8, sc = cols / 16;
  const uint32_t* wg = mat + (size_t)(row0 + g) * pc;
  const uint32_t* wh = mat + (size_t)(row0 + g + 8) * pc;
  const uint8_t* sg = scales + (size_t)(row0 + g) * sc;
  const uint8_t* sh = scales + (size_t)(row0 + g + 8) * sc;
  const bool xl = (g == 0);
  uint32_t acc = 0;
  const int iters = cols / 128;
  for (int it0 = warp; it0 < iters; it0 += U * WARPS) {
    uint4 wa[U], wb[U], xv[U][4];
    uint16_t s_a[U], s_b[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * WARPS; bool ok = it < iters;
      int kc = it * 128 + 32 * t;
      wa[u] = ok ? ld_stream(wg + kc / 8) : make_uint4(0, 0, 0, 0);
      wb[u] = ok ? ld_stream(wh + kc / 8) : make_uint4(0, 0, 0, 0);
      if (MODE & 1) {
        s_a[u] = ok ? *reinterpret_cast<const uint16_t*>(sg + kc / 16) : 0;
        s_b[u] = ok ? *reinterpret_cast<const uint16_t*>(sh + kc / 16) : 0;
      } else { s_a[u] = s_b[u] = 0; }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[u][i] = ((MODE & 2) && ok && xl) ? *reinterpret_cast<const uint4*>(vec + kc + 8 * i) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      acc ^= wa[u].x ^ wa[u].y ^ wa[u].z ^ wa[u].w ^ wb[u].x ^ wb[u].y ^ wb[u].z ^ wb[u].w ^ s_a[u] ^ s_b[u];
#pragma unroll
      for (int i = 0; i < 4; ++i) acc ^= xv[u][i].x ^ xv[u][i].w;
    }
  }
  if (t == 0) { red[warp][g] = (float)(acc & 1); }
  __syncthreads();
  if (threadIdx.x < 16) out[row0 + threadIdx.x] = __float2bfloat16(red[0][threadIdx.x]);
}

// TC3: like TC2 but scales tile (16 x K/16 bytes) and x (K bf16) staged in shared memory up front.
template <int U, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void tc3_kernel(const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales, const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out, int rows, int cols) {
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ float red[WARPS][16];
  const int pc = cols / 8, sc = cols / 16;
  uint8_t* s_sc = smem;                                   // 16 * sc bytes
  __nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(smem + 16 * sc);  // cols bf16 (16B aligned: sc%16==0 when cols%256==0)
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = lane >> 2, t = lane & 3;
  int row0 = blockIdx.x * 16;
  {
    const uint4* src = reinterpret_cast<const uint4*>(scales + (size_t)row0 * sc);  // 16 rows contiguous
    uint4* dst = reinterpret_cast<uint4*>(s_sc);
    for (int i = threadIdx.x; i < sc; i += 32 * WARPS) dst[i] = src[i];  // 16*sc/16 = sc uint4
    const uint4* xs = reinterpret_cast<const uint4*>(vec);
    uint4* xd = reinterpret_cast<uint4*>(s_x);
    for (int i = threadIdx.x; i < cols / 8; i += 32 * WARPS) xd[i] = xs[i];
  }
  __syncthreads();
  const uint32_t* wg = mat + (size_t)(row0 + g) * pc;
  const uint32_t* wh = mat + (size_t)(row0 + g + 8) * pc;
  const uint8_t* sg = s_sc + g * sc;
  const uint8_t* sh = s_sc + (g + 8) * sc;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  const int iters = cols / 128;
  for (int it0 = warp; it0 < iters; it0 += U * WARPS) {
    uint4 wa[U], wb[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * WARPS; bool ok = it < iters;
      int kc = it * 128 + 32 * t;
      wa[u] = ok ? ld_stream(wg + kc / 8) : make_uint4(0, 0, 0, 0);
      wb[u] = ok ? ld_stream(wh + kc / 8) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * WARPS;
      if (it >= iters) break;
      int kc = it * 128 + 32 * t;
      uint16_t s_a = *reinterpret_cast<const uint16_t*>(sg + kc / 16);
      uint16_t s_b = *reinterpret_cast<const uint16_t*>(sh + kc / 16);
      uint4 xv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[i] = (g == 0) ? *reinterpret_cast<const uint4*>(s_x + kc + 8 * i) : make_uint4(0, 0, 0, 0);
      const uint32_t* qa = reinterpret_cast<const uint32_t*>(&wa[u]);
      const uint32_t* qb = reinterpret_cast<const uint32_t*>(&wb[u]);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t sA = e4m3_bf16x2((uint8_t)(s_a >> (8 * (w >> 1))));
        uint32_t sB = e4m3_bf16x2((uint8_t)(s_b >> (8 * (w >> 1))));
        uint32_t R[4], S[4];
        fp4x8_to_bf16(qa[w], R);
        fp4x8_to_bf16(qb[w], S);
#pragma unroll
        for (int p = 0; p < 4; ++p) { R[p] = bmul2(R[p], sA); S[p] = bmul2(S[p], sB); }
        const uint32_t* X = reinterpret_cast<const uint32_t*>(&xv[w]);
        uint32_t B0 = __byte_perm(X[0], X[2], 0x5410), B1 = __byte_perm(X[0], X[2], 0x7632);
        uint32_t B2 = __byte_perm(X[1], X[3], 0x5410), B3 = __byte_perm(X[1], X[3], 0x7632);
        mma_bf16(c, R[0], S[0], R[1], S[1], B0, B1);
        mma_bf16(c, R[2], S[2], R[3], S[3], B2, B3);
      }
    }
  }
  if (t == 0) { red[warp][g] = c[0]; red[warp][g + 8] = c[2]; }
  __syncthreads();
  if (threadIdx.x < 16) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) v += red[w][threadIdx.x];
    out[row0 + threadIdx.x] = __float2bfloat16(v);
  }
}

// TC4: f16 MMA. A = f16(fp4) via hardware cvt.e2m1x2 (sm_100a) times f16 scale (exact);
// x staged in smem as f16 * 2^e with e from the block's max|x| (exact for bf16 inputs), result * 2^-e.
__device__ __forceinline__ uint32_t cvt_e2m1x2(uint32_t byte) {
  uint32_t d;
  asm("{\n .reg .b8 b;\n cvt.u8.u32 b, %1;\n cvt.rn.f16x2.e2m1x2 %0, b;\n}" : "=r"(d) : "r"(byte));
  return d;
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
  __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t e4m3_h2(uint8_t b) {
  __nv_fp8_e4m3 f; *reinterpret_cast<uint8_t*>(&f) = b;
  __half h = __half(f);
  uint32_t u = *reinterpret_cast<uint16_t*>(&h);
  return u | (u << 16);
}
__device__ __forceinline__ void mma_f16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int U, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void tc4_kernel(const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales, const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out, int rows, int cols) {
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ float red[WARPS][16];
  __shared__ float wmax[WARPS];
  const int pc = cols / 8, sc = cols / 16;
  uint8_t* s_sc = smem;
  __half* s_x = reinterpret_cast<__half*>(smem + 16 * sc);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = lane >> 2, t = lane & 3;
  int row0 = blockIdx.x * 16;
  // max |x|
  float m = 0.f;
  for (int i = threadIdx.x; i < cols / 8; i += 32 * WARPS) {
    uint4 v = reinterpret_cast<const uint4*>(vec)[i];
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) { float2 f = __bfloat1622float2(b[j]); m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y))); }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  if (lane == 0) wmax[warp] = m;
  {
    const uint4* src = reinterpret_cast<const uint4*>(scales + (size_t)row0 * sc);
    uint4* dst = reinterpret_cast<uint4*>(s_sc);
    for (int i = threadIdx.x; i < sc; i += 32 * WARPS) dst[i] = src[i];
  }
  __syncthreads();
  m = 0.f;
#pragma unroll
  for (int w = 0; w < WARPS; ++w) m = fmaxf(m, wmax[w]);
  // pick 2^e so that max*2^e is in [2^14, 2^15)
  int e = (m > 0.f) ? (14 - ilogbf(m)) : 0;
  float xs = ldexpf(1.f, e), inv = ldexpf(1.f, -e);
  for (int i = threadIdx.x; i < cols / 2; i += 32 * WARPS) {
    __nv_bfloat162 b = reinterpret_cast<const __nv_bfloat162*>(vec)[i];
    float2 f = __bfloat1622float2(b);
    reinterpret_cast<__half2*>(s_x)[i] = __floats2half2_rn(f.x * xs, f.y * xs);
  }
  __syncthreads();
  const uint32_t* wg = mat + (size_t)(row0 + g) * pc;
  const uint32_t* wh = mat + (size_t)(row0 + g + 8) * pc;
  const uint8_t* sg = s_sc + g * sc;
  const uint8_t* sh = s_sc + (g + 8) * sc;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  const int iters = cols / 128;
  for (int it0 = warp; it0 < iters; it0 += U * WARPS) {
    uint4 wa[U], wb[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * WARPS; bool ok = it < iters;
      int kc = it * 128 + 32 * t;
      wa[u] = ok ? ld_stream(wg + kc / 8) : make_uint4(0, 0, 0, 0);
      wb[u] = ok ? ld_stream(wh + kc / 8) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * WARPS;
      if (it >= iters) break;
      int kc = it * 128 + 32 * t;
      uint16_t s_a = *reinterpret_cast<const uint16_t*>(sg + kc / 16);
      uint16_t s_b = *reinterpret_cast<const uint16_t*>(sh + kc / 16);
      uint4 xv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[i] = (g == 0) ? *reinterpret_cast<const uint4*>(s_x + kc + 8 * i) : make_uint4(0, 0, 0, 0);
      const uint32_t* qa = reinterpret_cast<const uint32_t*>(&wa[u]);
      const uint32_t* qb = reinterpret_cast<const uint32_t*>(&wb[u]);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t sA = e4m3_h2((uint8_t)(s_a >> (8 * (w >> 1))));
        uint32_t sB = e4m3_h2((uint8_t)(s_b >> (8 * (w >> 1))));
        uint32_t R[4], S[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          R[p] = hmul2u(cvt_e2m1x2(qa[w] >> (8 * p)), sA);  // (k 2p, 2p+1)
          S[p] = hmul2u(cvt_e2m1x2(qb[w] >> (8 * p)), sB);
        }
        const uint32_t* X = reinterpret_cast<const uint32_t*>(&xv[w]);  // (x0,x1),(x2,x3),(x4,x5),(x6,x7)
        mma_f16(c, R[0], S[0], R[1], S[1], X[0], X[1]);
        mma_f16(c, R[2], S[2], R[3], S[3], X[2], X[3]);
      }
    }
  }
  if (t == 0) { red[warp][g] = c[0]; red[warp][g + 8] = c[2]; }
  __syncthreads();
  if (threadIdx.x < 16) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) v += red[w][threadIdx.x];
    out[row0 + threadIdx.x] = __float2bfloat16(v * inv);
  }
}

template <int U, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void tc5_kernel(const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales, const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out, int rows, int cols) {
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ float red[WARPS][16];
  __shared__ float wmax[WARPS];
  const int pc = cols / 8, sc = cols / 16;
  uint8_t* s_sc = smem;
  __half* s_x = reinterpret_cast<__half*>(smem + 16 * sc);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = lane >> 2, t = lane & 3;
  // max |x|
  float m = 0.f;
  for (int i = threadIdx.x; i < cols / 8; i += 32 * WARPS) {
    uint4 v = reinterpret_cast<const uint4*>(vec)[i];
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) { float2 f = __bfloat1622float2(b[j]); m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y))); }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  if (lane == 0) wmax[warp] = m;
  __syncthreads();
  m = 0.f;
#pragma unroll
  for (int w = 0; w < WARPS; ++w) m = fmaxf(m, wmax[w]);
  // pick 2^e so that max*2^e is in [2^14, 2^15)
  int e = (m > 0.f) ? (14 - ilogbf(m)) : 0;
  float xs = ldexpf(1.f, e), inv = ldexpf(1.f, -e);
  for (int i = threadIdx.x; i < cols / 2; i += 32 * WARPS) {
    __nv_bfloat162 b = reinterpret_cast<const __nv_bfloat162*>(vec)[i];
    float2 f = __bfloat1622float2(b);
    reinterpret_cast<__half2*>(s_x)[i] = __floats2half2_rn(f.x * xs, f.y * xs);
  }
  __syncthreads();
  for (int tile = blockIdx.x; tile < rows / 16; tile += gridDim.x) {
  int row0 = tile * 16;
  {
    const uint4* src = reinterpret_cast<const uint4*>(scales + (size_t)row0 * sc);
    uint4* dst = reinterpret_cast<uint4*>(s_sc);
    for (int i = threadIdx.x; i < sc; i += 32 * WARPS) dst[i] = src[i];
  }
  __syncthreads();
  const uint32_t* wg = mat + (size_t)(row0 + g) * pc;
  const uint32_t* wh = mat + (size_t)(row0 + g + 8) * pc;
  const uint8_t* sg = s_sc + g * sc;
  const uint8_t* sh = s_sc + (g + 8) * sc;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  const int iters = cols / 128;
  for (int it0 = warp; it0 < iters; it0 += U * WARPS) {
    uint4 wa[U], wb[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * WARPS; bool ok = it < iters;
      int kc = it * 128 + 32 * t;
      wa[u] = ok ? ld_stream(wg + kc / 8) : make_uint4(0, 0, 0, 0);
      wb[u] = ok ? ld_stream(wh + kc / 8) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * WARPS;
      if (it >= iters) break;
      int kc = it * 128 + 32 * t;
      uint16_t s_a = *reinterpret_cast<const uint16_t*>(sg + kc / 16);
      uint16_t s_b = *reinterpret_cast<const uint16_t*>(sh + kc / 16);
      uint4 xv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[i] = (g == 0) ? *reinterpret_cast<const uint4*>(s_x + kc + 8 * i) : make_uint4(0, 0, 0, 0);
      const uint32_t* qa = reinterpret_cast<const uint32_t*>(&wa[u]);
      const uint32_t* qb = reinterpret_cast<const uint32_t*>(&wb[u]);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t sA = e4m3_h2((uint8_t)(s_a >> (8 * (w >> 1))));
        uint32_t sB = e4m3_h2((uint8_t)(s_b >> (8 * (w >> 1))));
        uint32_t R[4], S[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          R[p] = hmul2u(cvt_e2m1x2(qa[w] >> (8 * p)), sA);  // (k 2p, 2p+1)
          S[p] = hmul2u(cvt_e2m1x2(qb[w] >> (8 * p)), sB);
        }
        const uint32_t* X = reinterpret_cast<const uint32_t*>(&xv[w]);  // (x0,x1),(x2,x3),(x4,x5),(x6,x7)
        mma_f16(c, R[0], S[0], R[1], S[1], X[0], X[1]);
        mma_f16(c, R[2], S[2], R[3], S[3], X[2], X[3]);
      }
    }
  }
  if (t == 0) { red[warp][g] = c[0]; red[warp][g + 8] = c[2]; }
  __syncthreads();
  if (threadIdx.x < 16) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) v += red[w][threadIdx.x];
    out[row0 + threadIdx.x] = __float2bfloat16(v * inv);
  }
  __syncthreads();
  }
}

// TC6: block = T tiles of 16 rows; W warps, warp w -> tile w % T, K-split (w / T) of (W / T).
// x read from global once (raw bf16 into smem + max), converted in place to f16 * 2^e.
template <int U, int WARPS, int T>
__global__ __launch_bounds__(32 * WARPS) void tc6_kernel(const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales, const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out, int rows, int cols) {
  constexpr int KS = WARPS / T;  // K splits per tile
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ float red[WARPS][16];
  __shared__ float wmax[WARPS];
  const int pc = cols / 8, sc = cols / 16;
  uint8_t* s_sc = smem;                                       // T*16*sc bytes
  uint32_t* s_x = reinterpret_cast<uint32_t*>(smem + T * 16 * sc);  // cols/2 words
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = lane >> 2, t = lane & 3;
  int rowb = blockIdx.x * 16 * T;
  float m = 0.f;
  for (int i = threadIdx.x; i < cols / 8; i += 32 * WARPS) {
    uint4 v = reinterpret_cast<const uint4*>(vec)[i];
    reinterpret_cast<uint4*>(s_x)[i] = v;
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) { float2 f = __bfloat1622float2(b[j]); m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y))); }
  }
  {
    const uint4* src = reinterpret_cast<const uint4*>(scales + (size_t)rowb * sc);
    uint4* dst = reinterpret_cast<uint4*>(s_sc);
    for (int i = threadIdx.x; i < T * sc; i += 32 * WARPS) dst[i] = src[i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  if (lane == 0) wmax[warp] = m;
  __syncthreads();
  m = 0.f;
#pragma unroll
  for (int w = 0; w < WARPS; ++w) m = fmaxf(m, wmax[w]);
  int e = (m > 0.f) ? (14 - ilogbf(m)) : 0;
  float xs = ldexpf(1.f, e), inv = ldexpf(1.f, -e);
  for (int i = threadIdx.x; i < cols / 2; i += 32 * WARPS) {
    uint32_t u = s_x[i];
    float2 f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u));
    __half2 h = __floats2half2_rn(f.x * xs, f.y * xs);
    s_x[i] = *reinterpret_cast<uint32_t*>(&h);
  }
  __syncthreads();
  const int tile = warp % T, ks = warp / T;
  const int row0 = rowb + tile * 16;
  const uint32_t* wg = mat + (size_t)(row0 + g) * pc;
  const uint32_t* wh = mat + (size_t)(row0 + g + 8) * pc;
  const uint8_t* sg = s_sc + (tile * 16 + g) * sc;
  const uint8_t* sh = s_sc + (tile * 16 + g + 8) * sc;
  const __half* sx = reinterpret_cast<const __half*>(s_x);
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  const int iters = cols / 128;
  for (int it0 = ks; it0 < iters; it0 += U * KS) {
    uint4 wa[U], wb[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * KS; bool ok = it < iters;
      int kc = it * 128 + 32 * t;
      wa[u] = ok ? ld_stream(wg + kc / 8) : make_uint4(0, 0, 0, 0);
      wb[u] = ok ? ld_stream(wh + kc / 8) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * KS;
      if (it >= iters) break;
      int kc = it * 128 + 32 * t;
      uint16_t s_a = *reinterpret_cast<const uint16_t*>(sg + kc / 16);
      uint16_t s_b = *reinterpret_cast<const uint16_t*>(sh + kc / 16);
      uint4 xv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[i] = (g == 0) ? *reinterpret_cast<const uint4*>(sx + kc + 8 * i) : make_uint4(0, 0, 0, 0);
      const uint32_t* qa = reinterpret_cast<const uint32_t*>(&wa[u]);
      const uint32_t* qb = reinterpret_cast<const uint32_t*>(&wb[u]);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t sA = e4m3_h2((uint8_t)(s_a >> (8 * (w >> 1))));
        uint32_t sB = e4m3_h2((uint8_t)(s_b >> (8 * (w >> 1))));
        uint32_t R[4], S[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          R[q] = hmul2u(cvt_e2m1x2(qa[w] >> (8 * q)), sA);
          S[q] = hmul2u(cvt_e2m1x2(qb[w] >> (8 * q)), sB);
        }
        const uint32_t* X = reinterpret_cast<const uint32_t*>(&xv[w]);
        mma_f16(c, R[0], S[0], R[1], S[1], X[0], X[1]);
        mma_f16(c, R[2], S[2], R[3], S[3], X[2], X[3]);
      }
    }
  }
  if (t == 0) { red[warp][g] = c[0]; red[warp][g + 8] = c[2]; }
  __syncthreads();
  if (threadIdx.x < 16 * T) {
    int tl = threadIdx.x / 16, r = threadIdx.x % 16;
    float v = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < KS; ++k2) v += red[k2 * T + tl][r];
    out[rowb + threadIdx.x] = __float2bfloat16(v * inv);
  }
}

// TC7: TC4 without prologue: x given as f16 in global (prepared once per vector), scales read from global.
template <int U, int WARPS>
__global__ __launch_bounds__(32 * WARPS) void tc7_kernel(const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales, const __half* __restrict__ xh, float inv,
    __nv_bfloat16* __restrict__ out, int rows, int cols) {
  __shared__ float red[WARPS][16];
  const int pc = cols / 8, sc = cols / 16;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = lane >> 2, t = lane & 3;
  int row0 = blockIdx.x * 16;
  const uint32_t* wg = mat + (size_t)(row0 + g) * pc;
  const uint32_t* wh = mat + (size_t)(row0 + g + 8) * pc;
  const uint8_t* sg = scales + (size_t)(row0 + g) * sc;
  const uint8_t* sh = scales + (size_t)(row0 + g + 8) * sc;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  const int iters = cols / 128;
  for (int it0 = warp; it0 < iters; it0 += U * WARPS) {
    uint4 wa[U], wb[U], xv[U][4];
    uint16_t s_a[U], s_b[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int it = it0 + u * WARPS; bool ok = it < iters;
      int kc = it * 128 + 32 * t;
      wa[u] = ok ? ld_stream(wg + kc / 8) : make_uint4(0, 0, 0, 0);
      wb[u] = ok ? ld_stream(wh + kc / 8) : make_uint4(0, 0, 0, 0);
      s_a[u] = ok ? __ldg(reinterpret_cast<const uint16_t*>(sg + kc / 16)) : 0;
      s_b[u] = ok ? __ldg(reinterpret_cast<const uint16_t*>(sh + kc / 16)) : 0;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[u][i] = (ok && g == 0) ? __ldg(reinterpret_cast<const uint4*>(xh + kc + 8 * i)) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const uint32_t* qa = reinterpret_cast<const uint32_t*>(&wa[u]);
      const uint32_t* qb = reinterpret_cast<const uint32_t*>(&wb[u]);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t sA = e4m3_h2((uint8_t)(s_a[u] >> (8 * (w >> 1))));
        uint32_t sB = e4m3_h2((uint8_t)(s_b[u] >> (8 * (w >> 1))));
        uint32_t R[4], S[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          R[q] = hmul2u(cvt_e2m1x2(qa[w] >> (8 * q)), sA);
          S[q] = hmul2u(cvt_e2m1x2(qb[w] >> (8 * q)), sB);
        }
        const uint32_t* X = reinterpret_cast<const uint32_t*>(&xv[u][w]);
        mma_f16(c, R[0], S[0], R[1], S[1], X[0], X[1]);
        mma_f16(c, R[2], S[2], R[3], S[3], X[2], X[3]);
      }
    }
  }
  if (t == 0) { red[warp][g] = c[0]; red[warp][g + 8] = c[2]; }
  __syncthreads();
  if (threadIdx.x < 16) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) v += red[w][threadIdx.x];
    out[row0 + threadIdx.x] = __float2bfloat16(v * inv);
  }
}
__global__ void xprep_kernel(const __nv_bfloat16* __restrict__ x, __half* __restrict__ xh, float* inv_out, int n) {
  // single block: max then convert
  __shared__ float wm[32];
  float m = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, fabsf(__bfloat162float(x[i])));
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = m;
  __syncthreads();
  m = 0.f;
  for (int w = 0; w < (int)(blockDim.x / 32); ++w) m = fmaxf(m, wm[w]);
  int e = (m > 0.f) ? (14 - ilogbf(m)) : 0;
  float xs = ldexpf(1.f, e);
  for (int i = threadIdx.x; i < n; i += blockDim.x) xh[i] = __float2half_rn(__bfloat162float(x[i]) * xs);
  if (threadIdx.x == 0) *inv_out = ldexpf(1.f, -e);
}

// ----------------------------------------------------------------------------------------
struct Prob { int N, K; uint32_t* w; uint8_t* s; __nv_bfloat16* x; __nv_bfloat16* y; __half* xh; float inv; std::vector<float> ref; };

static void make(Prob& p, int N, int K, uint32_t seed) {
  p.N = N; p.K = K;
  std::mt19937 rng(seed);
  std::vector<uint32_t> hw((size_t)N * K / 8);
  std::vector<uint8_t> hs((size_t)N * K / 16);
  std::vector<__nv_bfloat16> hx(K);
  std::vector<float> xf(K);
  for (auto& v : hw) v = rng();
  std::uniform_real_distribution<float> sd(0.002f, 0.05f), xd(-3.f, 3.f);
  for (auto& v : hs) { __nv_fp8_e4m3 f(sd(rng)); v = *reinterpret_cast<uint8_t*>(&f); }
  for (int k = 0; k < K; ++k) { hx[k] = __float2bfloat16(xd(rng)); xf[k] = __bfloat162float(hx[k]); }
  p.ref.assign(N, 0.f);
  for (int n = 0; n < N; ++n) {
    double acc = 0;
    for (int g = 0; g < K / 16; ++g) {
      double a = 0;
      for (int t = 0; t < 16; ++t) {
        int k = g * 16 + t;
        uint32_t q = hw[(size_t)n * (K / 8) + k / 8];
        a += fp4_val(q >> (4 * (k % 8))) * xf[k];
      }
      acc += a * e4m3_to_float(hs[(size_t)n * (K / 16) + g]);
    }
    p.ref[n] = (float)acc;
  }
  CK(cudaMalloc(&p.w, hw.size() * 4)); CK(cudaMemcpy(p.w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&p.s, hs.size())); CK(cudaMemcpy(p.s, hs.data(), hs.size(), cudaMemcpyHostToDevice));
  CK(cudaMalloc(&p.x, K * 2)); CK(cudaMemcpy(p.x, hx.data(), K * 2, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&p.y, N * 2));
  CK(cudaMalloc(&p.xh, K * 2));
  float* dinv; CK(cudaMalloc(&dinv, 4));
  xprep_kernel<<<1, 1024>>>(p.x, p.xh, dinv, K);
  CK(cudaMemcpy(&p.inv, dinv, 4, cudaMemcpyDeviceToHost));
}

template <typename F>
static void run(const char* name, Prob* probs, int np, F launch) {
  // rotate across many copies so weights stream from HBM (not L2)
  for (int i = 0; i < np; ++i) launch(probs[i]);
  CK(cudaDeviceSynchronize());
  double maxrel = 0;
  {
    Prob& p = probs[0];
    std::vector<__nv_bfloat16> hy(p.N);
    CK(cudaMemcpy(hy.data(), p.y, p.N * 2, cudaMemcpyDeviceToHost));
    double num = 0, den = 0;
    for (int n = 0; n < p.N; ++n) { double d = __bfloat162float(hy[n]) - p.ref[n]; num += d * d; den += (double)p.ref[n] * p.ref[n]; }
    maxrel = sqrt(num / den);
  }
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  int iters = 50;
  cudaEventRecord(a);
  for (int it = 0; it < iters; ++it) for (int i = 0; i < np; ++i) launch(probs[i]);
  cudaEventRecord(b); CK(cudaEventSynchronize(b));
  float ms; cudaEventElapsedTime(&ms, a, b);
  double per = ms / (iters * np) * 1e-3;
  double bytes = (double)probs[0].N * probs[0].K * 0.5 + (double)probs[0].N * probs[0].K / 16 + probs[0].K * 2;
  printf("  %-28s %8.2f us  %6.2f TB/s  relerr %.2e\n", name, per * 1e6, bytes / per / 1e12, maxrel);
}

int main() {
  const int shapes[][2] = {{21504, 5376}, {5376, 21504}};
  for (auto& sh : shapes) {
    int N = sh[0], K = sh[1];
    const int NP = 8;  // 8 * 58MB = 460MB > L2 (126MB)
    Prob probs[NP];
    for (int i = 0; i < NP; ++i) make(probs[i], N, K, 1234 + i);
    printf("N=%d K=%d (%.1f MB weights)\n", N, K, N * (double)K * 0.5625 / 1e6);
    run("v0 upstream", probs, NP, [](Prob& p) {
      dim3 bd(32, 8), gd(1, (p.N + 7) / 8);
      v0_kernel<8><<<gd, bd>>>(p.w, p.s, p.x, p.y, p.N, p.K);
    });
#define V1(R, U, W) run("v1 R=" #R " U=" #U " W=" #W, probs, NP, [](Prob& p) { \
      int nb = (p.N + (R) * (W) - 1) / ((R) * (W)); \
      v1_kernel<R, U, W><<<nb, 32 * (W)>>>(p.w, p.s, p.x, p.y, p.N, p.K); });
    V1(2, 2, 4) V1(4, 2, 4)
#define LD(R, U, W) run("ldonly R=" #R " U=" #U " W=" #W, probs, NP, [](Prob& p) { \
      int nb = (p.N + (R) * (W) - 1) / ((R) * (W)); \
      ld_kernel<R, U, W><<<nb, 32 * (W)>>>(p.w, p.s, p.x, p.y, p.N, p.K); });
    LD(1, 4, 4)
#define V2(R, U, W) run("v2 R=" #R " U=" #U " W=" #W, probs, NP, [](Prob& p) { \
      int nb = (p.N + (R) * (W) - 1) / ((R) * (W)); \
      v2_kernel<R, U, W><<<nb, 32 * (W)>>>(p.w, p.s, p.x, p.y, p.N, p.K); });
#define TC(U, W) run("tc U=" #U " W=" #W, probs, NP, [](Prob& p) { \
      int nb = (p.N + 16 * (W) - 1) / (16 * (W)); \
      tc_kernel<U, W><<<nb, 32 * (W)>>>(p.w, p.s, p.x, p.y, p.N, p.K); });
#define TC2(U, W) run("tc2 U=" #U " W=" #W, probs, NP, [](Prob& p) { \
      tc2_kernel<U, W><<<p.N / 16, 32 * (W)>>>(p.w, p.s, p.x, p.y, p.N, p.K); });
    TC2(1, 8)
#define AB(U, W, M) run("ab U=" #U " W=" #W " mode=" #M, probs, NP, [](Prob& p) { \
      tcab_kernel<U, W, M><<<p.N / 16, 32 * (W)>>>(p.w, p.s, p.x, p.y, p.N, p.K); });
    AB(1, 8, 0)
#define TC3(U, W) run("tc3 U=" #U " W=" #W, probs, NP, [](Prob& p) { \
      int sm = 16 * (p.K / 16) + 2 * p.K; \
      cudaFuncSetAttribute(tc3_kernel<U, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
      tc3_kernel<U, W><<<p.N / 16, 32 * (W), sm>>>(p.w, p.s, p.x, p.y, p.N, p.K); });
    TC3(2, 8)
#define TC4(U, W) run("tc4 U=" #U " W=" #W, probs, NP, [](Prob& p) { \
      int sm = 16 * (p.K / 16) + 2 * p.K; \
      cudaFuncSetAttribute(tc4_kernel<U, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
      tc4_kernel<U, W><<<p.N / 16, 32 * (W), sm>>>(p.w, p.s, p.x, p.y, p.N, p.K); });
    TC4(1, 4) TC4(1, 16)
#define TC5(U, W, BPS) run("tc5 U=" #U " W=" #W " bps=" #BPS, probs, NP, [](Prob& p) { \
      int sm = 16 * (p.K / 16) + 2 * p.K; \
      cudaFuncSetAttribute(tc5_kernel<U, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
      int nb = std::min(p.N / 16, 148 * (BPS)); \
      tc5_kernel<U, W><<<nb, 32 * (W), sm>>>(p.w, p.s, p.x, p.y, p.N, p.K); });
#define TC6(U, W, T) run("tc6 U=" #U " W=" #W " T=" #T, probs, NP, [](Prob& p) { \
      int sm = (T) * 16 * (p.K / 16) + 2 * p.K; \
      cudaFuncSetAttribute(tc6_kernel<U, W, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); \
      tc6_kernel<U, W, T><<<p.N / (16 * (T)), 32 * (W), sm>>>(p.w, p.s, p.x, p.y, p.N, p.K); });
    TC6(1, 4, 1)
#define TC7(U, W) run("tc7 U=" #U " W=" #W, probs, NP, [](Prob& p) { \
      tc7_kernel<U, W><<<p.N / 16, 32 * (W)>>>(p.w, p.s, p.xh, p.inv, p.y, p.N, p.K); });
    TC7(1, 4) TC7(2, 4) TC7(1, 8) TC7(2, 8) TC7(1, 16) TC7(2, 16) TC7(4, 4) TC7(4, 8)
    run("xprep 1 block", probs, NP, [](Prob& p) { static float* d = nullptr; if (!d) cudaMalloc(&d, 4); xprep_kernel<<<1, 1024>>>(p.x, p.xh, d, p.K); });
  }
  return 0;
}
