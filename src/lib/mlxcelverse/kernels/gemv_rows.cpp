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

// Multi-row dense product with the bytes of MLX's one-row CUDA gemv
// (lablup/mlxcel#3912). See `gemv_rows.h` for the contract.
//
// What makes a row identical to `gemv_single`
// (`mlx/backend/cuda/gemms/gemv.cu` at pin 6371f1ce), each point taken from
// that kernel:
//
// - One warp per weight row, `blockDim = (32, 8)`.
// - Elements per lane step, `n`: 4 when `K % 128 == 0` and both pointers are
//   multiples of four elements, else 2 when `K % 64 == 0` and both are
//   multiples of two, else 1. MLX's launcher picks it on the host; a custom
//   kernel's launcher runs before its inputs have device pointers, so the
//   body tests them. Row `m` of `x` starts `m * K` elements after the first,
//   and `n > 1` implies `K % 64 == 0`, so every row is aligned as the first.
// - Summation order. Lane `l` walks columns `n * l + 32 * n * i + j` in
//   ascending order (`j < n`) into one fp32 register per input row with
//   `acc += (float)w * (float)x`, one statement, which NVRTC contracts to an
//   FMA as nvcc does for MLX's `sum += mat * vec`.
// - Reduction. `cg::reduce(warp, sum, cg::plus<float>{})` on a float is the
//   `__shfl_xor_sync` butterfly from 16 down to 1.
// - The fp32 total is cast to the output dtype once.
//
// `gemv_rows_matches_single_row_matmul_bitwise` (`gemv_rows_tests.rs`) pins
// all of it against `matmul` at the Nemotron-H and Mellum projection shapes.

#include "gemv_rows.h"

#include <mlx/fast.h>
#include <mlx/ops.h>

#include "kernel_port.h"

#include <cstdlib>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
namespace mlx::core::cu {
// Defined in the mlxcel overlay of MLX's CUDA gemms/gemv.cu.
bool mlxcel_gemv_direct_layout(int K, Dtype dtype);
} // namespace mlx::core::cu
#endif

namespace mlxcel::turbo {
namespace {

// Whether the one-row product this kernel mirrors is not `gemv_single` but
// one of mlxcel's direct layouts (CUDA overlay `gemms/gemv.cu`), which sum in
// another order. Such a block is computed row by row through that one-row
// path, which is the decode step's own call and so its bytes by construction.
bool one_row_is_direct(int K, mlx::core::Dtype dtype) {
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    return mlx::core::cu::mlxcel_gemv_direct_layout(K, dtype);
#else
    (void)K;
    (void)dtype;
    return false;
#endif
}

constexpr int kRowsPerBlock = 8;
// CUDA caps gridDim.y at 65535.
constexpr int64_t kMaxOutputs = int64_t{kRowsPerBlock} * 65535;

constexpr const char* GEMV_ROWS_CUDA_HEADER = R"(
namespace mlx::core::cu {

// One lane's walk over a weight row at `NPT` elements per step, for `Rows`
// input rows: the weight vector is loaded once and multiplied into every
// input row's register.
template <typename T, int Rows, int NPT>
__device__ __forceinline__ void mlxcel_gemv_rows_walk(
    const T* w_row,
    const T* x,
    int K,
    int lane,
    float* acc) {
  for (int col = NPT * lane; col < K; col += 32 * NPT) {
    auto wv = unsafe_load_vector<NPT>(w_row + col, 0);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      auto xv = unsafe_load_vector<NPT>(x + (int64_t)r * K + col, 0);
#pragma unroll
      for (int j = 0; j < NPT; ++j) {
        acc[r] += (float)wv[j] * (float)xv[j];
      }
    }
  }
}

} // namespace mlx::core::cu
)";

// Template constants: `T` (the dtype of x, w and out) and `Rows` (M).
constexpr const char* GEMV_ROWS_CUDA_SOURCE = R"(
    const int lane = threadIdx.x;
    const int N = w_shape[0];
    const int K = w_shape[1];
    const int row = blockIdx.y * 8 + threadIdx.y;
    if (row >= N) return;
    const T* w_row = w + (int64_t)row * K;

    float acc[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = 0.0f;

    if (K % 128 == 0 && is_aligned<4>(w) && is_aligned<4>(x)) {
        mlxcel_gemv_rows_walk<T, Rows, 4>(w_row, x, K, lane, acc);
    } else if (K % 64 == 0 && is_aligned<2>(w) && is_aligned<2>(x)) {
        mlxcel_gemv_rows_walk<T, Rows, 2>(w_row, x, K, lane, acc);
    } else {
        mlxcel_gemv_rows_walk<T, Rows, 1>(w_row, x, K, lane, acc);
    }

#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float sum = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        if (lane == 0) out[(int64_t)r * N + row] = (T)sum;
    }
)";

struct GemvRowsKernelCuda {
    std::optional<mlx::core::fast::CustomKernelFunction> kernel;
    std::once_flag once;

    mlx::core::fast::CustomKernelFunction& get() {
        std::call_once(once, [this] {
            kernel = mlx::core::fast::cuda_kernel(
                "mlxcel_gemv_rows",
                {"x", "w"},
                {"out"},
                GEMV_ROWS_CUDA_SOURCE,
                GEMV_ROWS_CUDA_HEADER);
        });
        return *kernel;
    }
};

GemvRowsKernelCuda& gemv_rows_kernel_cuda() {
    static GemvRowsKernelCuda holder;
    return holder;
}

// CUDA only: the contract is "the bytes of MLX's CUDA gemv", which has no
// meaning on another backend.
const mlxcel::KernelPorts& gemv_rows_ports() {
    static const mlxcel::KernelPorts ports{
        .metal = nullptr,
        .cuda = +[]() -> mlx::core::fast::CustomKernelFunction& {
            return gemv_rows_kernel_cuda().get();
        },
        .rocm = nullptr,
    };
    return ports;
}

[[noreturn]] void fail(const std::string& what) {
    throw std::invalid_argument("[gemv_rows] " + what);
}

bool supported(mlx::core::Dtype dt) {
    return dt == mlx::core::bfloat16 || dt == mlx::core::float16 || dt == mlx::core::float32;
}

// The matmul overlay's switch that sends one-row products to cuBLASLt: with
// it on there is no gemv to match.
bool gemv_dispatch_disabled() {
    static const bool disabled = [] {
        const char* e = std::getenv("MLXCEL_CUDA_DISABLE_GEMV");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return disabled;
}

} // namespace

bool gemv_rows_available() {
    return mlx::core::default_device() == mlx::core::Device::gpu &&
        mlxcel::has_kernel_port(gemv_rows_ports()) && !gemv_dispatch_disabled();
}

mlx::core::array gemv_rows(const mlx::core::array& x, const mlx::core::array& w) {
    using namespace mlx::core;
    if (w.ndim() != 2 || !supported(w.dtype())) fail("w must be a float [N, K] array");
    const int N = w.shape(0), K = w.shape(1);
    if (x.ndim() != 2 || x.shape(1) != K || x.dtype() != w.dtype()) {
        fail("x must be an [M, K] array with the weight's K and dtype");
    }
    const int M = x.shape(0);
    if (M < 1 || M > kGemvRowsMaxRows) fail("x must hold 1 to 16 rows");
    if (N < 1 || K < 1 || N > kMaxOutputs) fail("w is empty or has too many rows");
    if (one_row_is_direct(K, x.dtype())) {
        const array wt = transpose(w);
        std::vector<array> rows;
        rows.reserve(M);
        for (int m = 0; m < M; ++m) {
            rows.push_back(matmul(contiguous(slice(x, {m, 0}, {m + 1, K})), wt));
        }
        return concatenate(rows, 0);
    }
    auto& kernel =
        mlxcel::select_kernel_port("gemv_rows", "per-row matmul", gemv_rows_ports());
    const int blocks = (N + kRowsPerBlock - 1) / kRowsPerBlock;
    // The body is compiled per dtype and per row count.
    std::vector<std::pair<std::string, fast::TemplateArg>> template_args = {
        {"T", x.dtype()},
        {"Rows", M},
    };
    auto outputs = kernel(
        {x, w},
        {Shape{M, N}},
        {x.dtype()},
        std::make_tuple(32, kRowsPerBlock * blocks, 1),
        std::make_tuple(32, kRowsPerBlock, 1),
        template_args,
        std::nullopt,
        false,
        {});
    return std::move(outputs[0]);
}

} // namespace mlxcel::turbo
