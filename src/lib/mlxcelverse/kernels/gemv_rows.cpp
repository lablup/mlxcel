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
//
// mlxcel's CUDA overlay replaces `gemv_single` for most bf16/f16 shapes with
// its direct layouts, which sum in another order. For those the second kernel
// below (`GEMV_ROWS_DIRECT_CUDA_SOURCE`) follows the layout the one-row call
// takes (`mlxcel_gemv_direct_plan` in the overlay): its thread count, its
// slices per thread, its per-slice `dot8`, its warp butterfly and its
// in-order sum of the warps' partials. `gemv_rows_tests.rs` reaches the
// sm_100 one-row-per-CTA form and `tests/gemv_rows_direct_layouts.rs` the
// two-row and 32-byte forms.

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
int mlxcel_gemv_direct_plan(int N, int K, Dtype dtype, int* bs, int* kt);
} // namespace mlx::core::cu
#endif

namespace mlxcel::turbo {
namespace {

// The layout the one-row product this kernel mirrors takes when it is not
// `gemv_single` but one of mlxcel's direct bf16/f16 kernels (CUDA overlay
// `gemms/gemv.cu`): 1 for `gemv_direct`, 2 for `gemv_direct32`, 0 otherwise.
struct DirectPlan {
    int kind = 0;
    int bs = 0;
    int kt = 0;
};

DirectPlan direct_plan(int N, int K, mlx::core::Dtype dtype) {
    DirectPlan p;
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    p.kind = mlx::core::cu::mlxcel_gemv_direct_plan(N, K, dtype, &p.bs, &p.kt);
#else
    (void)N;
    (void)K;
    (void)dtype;
#endif
    return p;
}

// Weight rows per CTA for the direct layouts: the most of 8, 4, 2 and 1
// whose weight registers (16 bytes per slice) and accumulators fit the
// register file at the plan's thread count, with room for addressing.
int weight_rows_per_cta(const DirectPlan& plan, int rows) {
    const int slices = plan.kt * (plan.kind == 2 ? 2 : 1);
    for (int opb : {8, 4, 2}) {
        const int regs = opb * slices * 4 + opb * rows + 40;
        if (opb * slices <= 16 && regs <= 168 && regs * plan.bs <= 65536) {
            return opb;
        }
    }
    return 1;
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

// The direct layouts' per-row arithmetic (CUDA overlay `gemms/gemv.cu`,
// `gemv_direct` and `gemv_direct32`), for `Rows` input rows at once: one CTA
// per weight row, each thread loads its `KT` slices of that row once and
// multiplies them into every input row. Per input row the sequence is the
// one-row kernel's: `acc += dot8(w, x)` per slice in slice order (two per
// 32-byte slice), the warp butterfly from 16 down to 1, then the warps'
// partials added in warp order and cast once.
constexpr const char* GEMV_ROWS_DIRECT_CUDA_HEADER = R"(
namespace mlx::core::cu {

__device__ __forceinline__ uint4 mlxcel_gr_load(const void* p) {
  uint4 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(p));
  return r;
}

__device__ __forceinline__ void mlxcel_gr_load32(const void* p, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "ld.global.nc.L1::no_allocate.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
        "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(p));
#else
  a = mlxcel_gr_load(p);
  b = mlxcel_gr_load(static_cast<const char*>(p) + 16);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
template <int BF16>
__device__ __forceinline__ float mlxcel_gr_fma_pair(uint32_t a, uint32_t b, float c) {
  float d;
  if (BF16) {
    asm("{ .reg .b16 a0, a1, b0, b1; .reg .f32 t;\n\t"
        "mov.b32 {a0, a1}, %1;\n\t"
        "mov.b32 {b0, b1}, %2;\n\t"
        "fma.rn.f32.bf16 t, a0, b0, %3;\n\t"
        "fma.rn.f32.bf16 %0, a1, b1, t; }"
        : "=f"(d)
        : "r"(a), "r"(b), "f"(c));
  } else {
    asm("{ .reg .b16 a0, a1, b0, b1; .reg .f32 t;\n\t"
        "mov.b32 {a0, a1}, %1;\n\t"
        "mov.b32 {b0, b1}, %2;\n\t"
        "fma.rn.f32.f16 t, a0, b0, %3;\n\t"
        "fma.rn.f32.f16 %0, a1, b1, t; }"
        : "=f"(d)
        : "r"(a), "r"(b), "f"(c));
  }
  return d;
}
#endif

// A 16-byte slice through a vector load when the address allows it, else
// through 16-bit loads. Only the load differs; the arithmetic on the slice
// is the same either way.
__device__ __forceinline__ uint4 mlxcel_gr_ldg16(const void* p) {
  if ((reinterpret_cast<unsigned long long>(p) & 15) == 0) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  }
  const unsigned short* h = reinterpret_cast<const unsigned short*>(p);
  uint32_t v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = uint32_t(__ldg(h + 2 * i)) | (uint32_t(__ldg(h + 2 * i + 1)) << 16);
  }
  return make_uint4(v[0], v[1], v[2], v[3]);
}

template <typename T, int BF16>
__device__ __forceinline__ float mlxcel_gr_dot8(const uint4& a, const uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float s = 0.0f;
  s = mlxcel_gr_fma_pair<BF16>(a.x, b.x, s);
  s = mlxcel_gr_fma_pair<BF16>(a.y, b.y, s);
  s = mlxcel_gr_fma_pair<BF16>(a.z, b.z, s);
  s = mlxcel_gr_fma_pair<BF16>(a.w, b.w, s);
  return s;
#else
  const T* x = reinterpret_cast<const T*>(&a);
  const T* y = reinterpret_cast<const T*>(&b);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    s += static_cast<float>(x[i]) * static_cast<float>(y[i]);
  }
  return s;
#endif
}

} // namespace mlx::core::cu
)";

// Template constants: `T`, `BF16` (1 for bfloat16), `Rows`, `BS` (threads),
// `KT` (slices per thread), `W32` (1 for gemv_direct32's 32-byte slices) and
// `OPB` (weight rows per CTA). A CTA takes `OPB` weight rows so that each
// input slice it loads serves all of them: with one weight row per CTA the
// input is read `Rows` times per weight row, which costs more than the
// weight once `Rows` passes two.
constexpr const char* GEMV_ROWS_DIRECT_CUDA_SOURCE = R"(
    constexpr int warps = BS / 32;
    constexpr int SL = W32 ? 16 : 8;
    constexpr int NW = W32 ? 2 : 1;
    __shared__ float partial[OPB][Rows][warps];
    const int N = w_shape[0];
    const int K = w_shape[1];
    const int row0 = blockIdx.x * OPB;
    const int tid = threadIdx.x;
    // The streaming loads need 16-byte aligned rows; K is a multiple of 8,
    // so every row is aligned when the first is.
    const bool w16 = (reinterpret_cast<unsigned long long>(w) & 15) == 0;
    uint4 wv[OPB][KT][NW];
#pragma unroll
    for (int o = 0; o < OPB; ++o) {
        // A last CTA past N re-reads row N - 1 and writes nothing for it.
        const int row = row0 + o < N ? row0 + o : N - 1;
        const T* r = w + (int64_t)row * K;
#pragma unroll
        for (int t = 0; t < KT; ++t) {
            const T* p = r + (t * BS + tid) * SL;
            if (W32) {
                if (w16) {
                    mlxcel_gr_load32(p, wv[o][t][0], wv[o][t][NW - 1]);
                } else {
                    wv[o][t][0] = mlxcel_gr_ldg16(p);
                    wv[o][t][NW - 1] = mlxcel_gr_ldg16(p + 8);
                }
            } else {
                wv[o][t][0] = w16 ? mlxcel_gr_load(p) : mlxcel_gr_ldg16(p);
            }
        }
    }
    float acc[OPB][Rows];
#pragma unroll
    for (int o = 0; o < OPB; ++o) {
#pragma unroll
        for (int m = 0; m < Rows; ++m) acc[o][m] = 0.0f;
    }
#pragma unroll
    for (int t = 0; t < KT; ++t) {
#pragma unroll
        for (int m = 0; m < Rows; ++m) {
            const T* xp = x + (int64_t)m * K + (t * BS + tid) * SL;
            const uint4 x0 = mlxcel_gr_ldg16(xp);
            const uint4 x1 = W32 ? mlxcel_gr_ldg16(xp + 8) : x0;
#pragma unroll
            for (int o = 0; o < OPB; ++o) {
                acc[o][m] += mlxcel_gr_dot8<T, BF16>(wv[o][t][0], x0);
                if (W32) acc[o][m] += mlxcel_gr_dot8<T, BF16>(wv[o][t][NW - 1], x1);
            }
        }
    }
#pragma unroll
    for (int o = 0; o < OPB; ++o) {
#pragma unroll
        for (int m = 0; m < Rows; ++m) {
            float a = acc[o][m];
#pragma unroll
            for (int s = 16; s > 0; s /= 2) {
                a += __shfl_xor_sync(0xffffffffu, a, s);
            }
            if (tid % 32 == 0) partial[o][m][tid / 32] = a;
        }
    }
    __syncthreads();
    if (tid < OPB * Rows) {
        const int o = tid / Rows;
        const int m = tid % Rows;
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < warps; ++i) v += partial[o][m][i];
        if (row0 + o < N) out[(int64_t)m * N + row0 + o] = (T)v;
    }
)";

struct GemvRowsDirectKernelCuda {
    std::optional<mlx::core::fast::CustomKernelFunction> kernel;
    std::once_flag once;

    mlx::core::fast::CustomKernelFunction& get() {
        std::call_once(once, [this] {
            kernel = mlx::core::fast::cuda_kernel(
                "mlxcel_gemv_rows_direct",
                {"x", "w"},
                {"out"},
                GEMV_ROWS_DIRECT_CUDA_SOURCE,
                GEMV_ROWS_DIRECT_CUDA_HEADER);
        });
        return *kernel;
    }
};

const mlxcel::KernelPorts& gemv_rows_direct_ports() {
    static const mlxcel::KernelPorts ports{
        .metal = nullptr,
        .cuda = +[]() -> mlx::core::fast::CustomKernelFunction& {
            static GemvRowsDirectKernelCuda holder;
            return holder.get();
        },
        .rocm = nullptr,
    };
    return ports;
}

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
    const DirectPlan plan = direct_plan(N, K, x.dtype());
    if (plan.kind != 0) {
        // The one-row kernel's thread count, `opb` weight rows per CTA.
        auto& direct = mlxcel::select_kernel_port(
            "gemv_rows_direct", "per-row matmul", gemv_rows_direct_ports());
        const int opb = weight_rows_per_cta(plan, M);
        std::vector<std::pair<std::string, fast::TemplateArg>> template_args = {
            {"T", x.dtype()},
            {"BF16", x.dtype() == bfloat16 ? 1 : 0},
            {"Rows", M},
            {"BS", plan.bs},
            {"KT", plan.kt},
            {"W32", plan.kind == 2 ? 1 : 0},
            {"OPB", opb},
        };
        auto outputs = direct(
            {x, w},
            {Shape{M, N}},
            {x.dtype()},
            std::make_tuple(plan.bs * ((N + opb - 1) / opb), 1, 1),
            std::make_tuple(plan.bs, 1, 1),
            template_args,
            std::nullopt,
            false,
            mlx::core::StreamOrDevice{});
        return std::move(outputs[0]);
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
        mlx::core::StreamOrDevice{});
    return std::move(outputs[0]);
}

} // namespace mlxcel::turbo
