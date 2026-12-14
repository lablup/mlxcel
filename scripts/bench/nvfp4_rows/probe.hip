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

// Exercise the shipped kernel directly. Build instructions and alternate
// width controls are in README.md. This probe only runs on wave32.
#include "mlx/backend/rocm/quantized/nvfp4_qmv.hip"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace r = mlx::core::rocm;

#define CHECK(call) do { hipError_t rc = (call); if (rc != hipSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(rc)); exit(1); } } while (0)

template <typename T>
T* upload(const std::vector<T>& v) {
  T* d;
  CHECK(hipMalloc(&d, v.size() * sizeof(T)));
  CHECK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

template <typename T>
void measure(int n, int k, bool scaled) {
  constexpr int lanes = r::kNvfp4LanesPerCol;
  constexpr int cols = r::kNvfp4ColsPerBlock;
  constexpr int count = 12;
  const char* dtype = std::is_same_v<T, __half> ? "fp16" : "bf16";
  std::mt19937 rng(3994);
  std::vector<uint32_t> w(n * k / 8);
  std::vector<uint8_t> scales(n * k / 16);
  std::vector<T> x(9 * k);
  constexpr uint8_t e4m3[] = {0, 48, 56, 64};
  constexpr float factors[] = {0, 0.5f, 1, 2};
  constexpr float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  for (auto& word : w) word = rng();
  for (auto& scale : scales) scale = e4m3[rng() % 4];
  for (auto& a : x) a = T((int(rng() % 17) - 8) / 16.f);

  // Independent dense reference with exactly representable products. Check
  // the ends of each large row and every column of the tail fixture.
  std::vector<T> ref(9 * n);
  for (int i = 0; i < 9; ++i) {
    for (int j = 0; j < n; ++j) {
      if (n > 129 && j > 0 && j < n - 1) continue;
      float sum = 0;
      for (int p = 0; p < k; ++p) {
        int at = j * k + p;
        auto nibble = (w[at / 8] >> (4 * (at % 8))) & 15;
        auto idx = std::find(e4m3, e4m3 + 4, scales[at / 16]) - e4m3;
        float weight = (nibble & 8 ? -1 : 1) * magnitudes[nibble & 7] * factors[idx];
        sum += float(x[i * k + p]) * weight;
      }
      ref[i * n + j] = T(sum * (scaled ? 0.5f : 1.f));
    }
  }
  auto* dw = upload(w);
  auto* ds = upload(scales);
  auto* dx = upload(x);
  auto* gs = scaled ? upload(std::vector<float>{1344.f}) : nullptr;
  std::vector<T> result(9 * n + 16, T(-1024.f));
  auto* out = upload(result);
  size_t bytes = 4 * w.size() + scales.size() + sizeof(T) * (x.size() + result.size())
      + (scaled ? 4 : 0);
  hipEvent_t start, end;
  CHECK(hipEventCreate(&start));
  CHECK(hipEventCreate(&end));

  for (int m : {1, 2, 3, 4, 5, 7, 8, 9}) {
    std::vector<T> baseline;
    auto sample = [&](auto rows_tag, int pair) {
      constexpr int rows = decltype(rows_tag)::value;
      constexpr auto kernel = &r::nvfp4_qmv_kernel<T, rows>;
      int tiles = (m + rows - 1) / rows;
      hipFuncAttributes attr{};
      CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(kernel)));
      int blocks;
      CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, lanes * cols, 0));
      auto run = [&]() {
        r::nvfp4_qmv_kernel<T, rows><<<dim3(tiles, (n + cols - 1) / cols), dim3(lanes, cols)>>>(
            dx, dw, ds, gs, nullptr, nullptr, r::Shape{}, r::Strides{}, r::Strides{},
            0, out, m, m, n, k, 1, 0, false);
        CHECK(hipGetLastError());
      };
      std::fill(result.begin(), result.end(), T(-1024.f));
      CHECK(hipMemcpy(out, result.data(), result.size() * sizeof(T), hipMemcpyHostToDevice));
      run();
      CHECK(hipMemcpy(result.data(), out, result.size() * sizeof(T), hipMemcpyDeviceToHost));
      if (baseline.empty()) baseline = result;
      for (int i = 0; i < int(result.size()); ++i) {
        bool tail = i >= m * n;
        bool known = n <= 129 || i % n == 0 || i % n == n - 1;
        if (float(result[i]) != float(baseline[i]) ||
            (tail && float(result[i]) != -1024.f) ||
            (!tail && known && float(result[i]) != float(ref[i]))) {
          fprintf(stderr, "m=%d n=%d k=%d rows=%d at=%d got=%g\n",
                  m, n, k, rows, i, float(result[i]));
          exit(2);
        }
      }
      for (int i = 0; i < 3; ++i) run();
      CHECK(hipEventRecord(start));
      for (int i = 0; i < count; ++i) run();
      CHECK(hipEventRecord(end));
      CHECK(hipEventSynchronize(end));
      float ms;
      CHECK(hipEventElapsedTime(&ms, start, end));
      printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%zu,%zu,%.3f\n",
             dtype, n, k, m, scaled, lanes, rows, pair, attr.numRegs, blocks,
             bytes, tiles * (4 * w.size() + scales.size()), ms * 1000 / count);
    };
    for (int p = 1; p <= 5; ++p) {
      if (m == 1) {
        sample(std::integral_constant<int, 1>{}, p);
        continue;
      }
      if (p % 2) sample(std::integral_constant<int, 8>{}, p);
      sample(std::integral_constant<int, 4>{}, p);
      if (m == 2) sample(std::integral_constant<int, 2>{}, p);
      if (!(p % 2)) sample(std::integral_constant<int, 8>{}, p);
    }
  }
  CHECK(hipEventDestroy(start));
  CHECK(hipEventDestroy(end));
  CHECK(hipFree(dw));
  CHECK(hipFree(ds));
  CHECK(hipFree(dx));
  CHECK(hipFree(out));
  if (gs) CHECK(hipFree(gs));
}

int main() {
  hipDeviceProp_t prop{};
  CHECK(hipGetDeviceProperties(&prop, 0));
  if (prop.warpSize != 32) return 77;
  puts("dtype,n,k,m,scaled,lanes,rows,pair,vgpr,active_blocks,allocated_bytes,weight_bytes,us");
  for (int n : {129, 4096, 21504}) {
    int k = n == 129 ? 272 : 5376;
    measure<__half>(n, k, n == 129);
    measure<hip_bfloat16>(n, k, n == 129);
  }
}
