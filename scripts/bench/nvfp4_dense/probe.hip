// SPDX-License-Identifier: Apache-2.0
// Isolated gfx1151 dense NVFP4 prefill experiment for #3997.
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "mlx/backend/rocm/quantized/qdequant.hpp"

#define REQUIRE(x)                                         \
  do {                                                     \
    if (!(x)) {                                            \
      fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); \
      exit(1);                                             \
    }                                                      \
  } while (0)
#define HIP(x) REQUIRE((x) == hipSuccess)

namespace mlx::core::rocm {
constexpr int kNvfp4GroupSize = 16, kNvfp4WordsPerGroup = 2;
template <typename T>
#include "decoder.inc"
}  // namespace mlx::core::rocm
using namespace mlx::core::rocm;
using BF = hip_bfloat16;
using V = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));

struct Data {
  int m, n, k;
  BF *x, *y;
  const uint64_t* packed;
  const uint8_t* scales;
};

// Each wave owns R x C tiles. gfx11 lanes 16..31 duplicate the input
// fragments of 0..15, then write the odd output rows. No LDS or barriers.
template <int R, int C, int Stages>
__global__ void tiled(Data d) {
  int lane = threadIdx.x % 32;
  int m0 = blockIdx.y * R * 16;
  int n0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * C * 16;
  if (n0 >= d.n) return;
  Acc acc[R][C] = {};
  for (int g = 0; g < d.k / 16; g += Stages) {
    V x[Stages][R], w[Stages][C];
#pragma unroll
    for (int s = 0; s < Stages; ++s) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        int m = m0 + 16 * r + lane % 16;
        x[s][r] = {};
        if (m < d.m && g + s < d.k / 16)
          __builtin_memcpy(&x[s][r], d.x + m * d.k + (g + s) * 16, 32);
      }
#pragma unroll
      for (int c = 0; c < C; ++c) {
        int n = n0 + c * 16 + lane % 16;
        int idx = n * (d.k / 16) + g + s;
        w[s][c] = {};
        if (n < d.n && g + s < d.k / 16) {
          uint64_t word = d.packed[idx];
          float scale = e4m3_to_float(d.scales[idx]) * kFp4HalfBitsScale;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            float v = fp4_e2m1_to_float_scaled((word >> (4 * j)) & 15) * scale;
            // Both operands together fit the BF16 significand exactly.
            w[s][c][j] = __float_as_uint(v) >> 16;
          }
        }
      }
    }
#pragma unroll
    for (int s = 0; s < Stages; ++s)
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c)
          acc[r][c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              x[s][r], w[s][c], acc[r][c]);
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int m = m0 + r * 16 + 2 * i + lane / 16;
        int n = n0 + c * 16 + lane % 16;
        if (m < d.m && n < d.n) d.y[m * d.n + n] = BF(acc[r][c][i]);
      }
}

template <class T>
T* upload(const std::vector<T>& host) {
  T* ptr;
  HIP(hipMalloc(&ptr, host.size() * sizeof(T)));
  HIP(hipMemcpy(ptr, host.data(), host.size() * sizeof(T),
                hipMemcpyHostToDevice));
  return ptr;
}

// Independent FP32 CPU dot product. ModelOpt packs the low nibble first.
float reference(const BF* x, const uint64_t* packed, const uint8_t* scales,
                int k) {
  constexpr float values[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
  float sum = 0;
  for (int g = 0; g < k / 16; ++g) {
    int bits = scales[g], e = (bits >> 3) & 15;
    float scale =
        std::ldexp(float((bits & 7) + (e ? 8 : 0)), std::max(e, 1) - 10);
    if (bits & 128) scale = -scale;
    for (int j = 0; j < 16; ++j) {
      int b = (packed[g] >> (4 * j)) & 15;
      sum = std::fma(float(x[g * 16 + j]),
                     (b & 8 ? -scale : scale) * values[b & 7], sum);
    }
  }
  return sum;
}

void run(rocblas_handle h, const char* file, int max_m, int n, int k) {
  REQUIRE(k % 16 == 0);
  int groups = n * k / 16;
  std::vector<uint64_t> packed(groups);
  std::vector<uint8_t> scales(groups);
  float global = .125f;
  if (file) {
    std::ifstream in(file, std::ios::binary);
    REQUIRE(in.read((char*)&global, 4));
    REQUIRE(in.read((char*)packed.data(), groups * 8));
    REQUIRE(in.read((char*)scales.data(), groups));
    REQUIRE(in.peek() == EOF && global > 0 && std::isfinite(global));
  } else {
    for (int i = 0; i < groups; ++i) {
      packed[i] = 0xfedcba9876543210ull ^ (i % 16);
      constexpr uint8_t extremes[] = {0, 1, 126, 56, 127 - 2};
      scales[i] = extremes[i % 5];
    }
  }
  fprintf(stderr, "n=%d k=%d weight_scale_2=%.9g\n", n, k, global);
  std::vector<BF> input(max_m * k), base(max_m * n), out(max_m * n);
  uint32_t seed = 3997;
  for (auto& v : input) {
    seed = seed * 1664525u + 1013904223u;
    v = BF((int(seed >> 24) - 128) / 128.f);
  }
  Data d{max_m,         n, k, upload(input), upload(out), upload(packed),
         upload(scales)};
  BF* plane;
  HIP(hipMalloc(&plane, n * k * sizeof(BF)));
  hipEvent_t start, mid, end;
  HIP(hipEventCreate(&start));
  HIP(hipEventCreate(&mid));
  HIP(hipEventCreate(&end));
  auto baseline = [&] {
    nvfp4_dequantize_kernel<BF><<<(groups + 255) / 256, 256>>>(
        (const uint32_t*)d.packed, d.scales, plane, groups);
    HIP(hipEventRecord(mid));
    float alpha = 1, beta = 0;
    constexpr auto bf = rocblas_datatype_bf16_r;
    REQUIRE(rocblas_gemm_ex(h, rocblas_operation_transpose,
                            rocblas_operation_none, n, d.m, k, &alpha, plane,
                            bf, k, d.x, bf, k, &beta, d.y, bf, n, d.y, bf, n,
                            rocblas_datatype_f32_r, rocblas_gemm_algo_standard,
                            0, 0) == rocblas_status_success);
  };
  struct Shape {
    int rows, cols, stages, waves;
    void (*kernel)(Data);
  };
  Shape shapes[] = {{16, 16, 1, 1, tiled<1, 1, 1>},
                    {32, 32, 1, 4, tiled<2, 2, 1>},
                    {32, 32, 2, 4, tiled<2, 2, 2>},
                    {64, 32, 1, 2, tiled<4, 2, 1>}};
  for (int m : {16, 32, 64, 128, 512, 2048}) {
    d.m = file ? m : max_m;
    int count = d.m * n;
    baseline();
    HIP(hipMemcpy(base.data(), d.y, count * 2, hipMemcpyDeviceToHost));
    for (const auto& shape : shapes) {
      auto [rows, cols, stages, waves, kernel] = shape;
      int width = cols * waves;
      dim3 grid((n + width - 1) / width, (d.m + rows - 1) / rows);
      int occupancy;
      HIP(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel,
                                                       waves * 32, 0));
      hipFuncAttributes attrs{};
      HIP(hipFuncGetAttributes(&attrs, (const void*)kernel));
      auto direct = [&] {
        void* args[] = {&d};
        HIP(hipLaunchKernel((const void*)kernel, grid, dim3(waves * 32), args,
                            0, nullptr));
      };
      HIP(hipMemset(d.y, 0xff, count * 2));
      direct();
      HIP(hipMemcpy(out.data(), d.y, count * 2, hipMemcpyDeviceToHost));
      auto scaled = [&](BF y) { return float(BF(float(y) * global)); };
      float max_diff = 0, ref_base = 0, ref_direct = 0;
      int changed = 0;
      for (int i = 0; i < count; ++i) {
        float a = scaled(base[i]), b = scaled(out[i]);
        REQUIRE(std::isfinite(a) && std::isfinite(b));
        max_diff = std::max(max_diff, std::abs(a - b));
        changed += a != b;
      }
      int samples = file ? 257 : count;
      for (int j = 0; j < samples; ++j) {
        int i = int(int64_t(j) * (count - 1) / (samples - 1));
        int off = (i % n) * (k / 16);
        float expected =
            global * reference(input.data() + (i / n) * k, packed.data() + off,
                               scales.data() + off, k);
        ref_base = std::max(ref_base, std::abs(scaled(base[i]) - expected));
        ref_direct = std::max(ref_direct, std::abs(scaled(out[i]) - expected));
        REQUIRE(std::abs(scaled(out[i]) - expected) <=
                .01f + .02f * std::abs(expected));
      }
      for (int rep = 0; rep < (file ? 5 : 1); ++rep) {
        float deq, blas, fused;
        for (int pass = 0; pass < 2; ++pass) {
          bool is_base = (rep + pass) % 2 == 0;
          HIP(hipEventRecord(start));
          if (is_base)
            baseline();
          else
            direct();
          HIP(hipEventRecord(end));
          HIP(hipEventSynchronize(end));
          if (is_base) {
            HIP(hipEventElapsedTime(&deq, start, mid));
            HIP(hipEventElapsedTime(&blas, mid, end));
          } else
            HIP(hipEventElapsedTime(&fused, start, end));
        }
        printf(
            "%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d,%.8g,%.8g,%.8g,%d,%d,%"
            "zu\n",
            d.m, n, k, rows, cols, stages, waves, rep, deq, blas, fused,
            changed, max_diff, ref_base, ref_direct, occupancy, attrs.numRegs,
            attrs.localSizeBytes);
        fflush(stdout);
      }
    }
    if (!file) break;
  }
  HIP(hipEventDestroy(start));
  HIP(hipEventDestroy(mid));
  HIP(hipEventDestroy(end));
  HIP(hipFree(plane));
  HIP(hipFree(d.x));
  HIP(hipFree(d.y));
  HIP(hipFree((void*)d.packed));
  HIP(hipFree((void*)d.scales));
}

int main(int argc, char** argv) {
  REQUIRE(argc == 2);
  hipDeviceProp_t prop{};
  HIP(hipGetDeviceProperties(&prop, 0));
  REQUIRE(prop.warpSize == 32 &&
          std::string(prop.gcnArchName).substr(0, 7) == "gfx1151");
  rocblas_handle h;
  REQUIRE(rocblas_create_handle(&h) == rocblas_status_success);
  puts(
      "m,n,k,tile_m,tile_n,stages,waves,pair,deq_ms,blas_ms,direct_ms,changed,"
      "max_diff,base_fp32,direct_fp32,blocks_per_cu,regs,local_bytes");
  run(h, nullptr, 19, 35, 48);
  run(h, argv[1], 2048, 21504, 5376);
  REQUIRE(rocblas_destroy_handle(h) == rocblas_status_success);
}
