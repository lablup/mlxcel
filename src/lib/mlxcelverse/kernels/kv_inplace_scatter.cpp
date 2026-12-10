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

#include "kv_inplace_scatter.h"

#include <mlx/primitives.h>
#include <mlx/utils.h>

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
#include <mlx/backend/cuda/device.h>
#include <mlx/backend/cuda/jit_module.h>
#include <mlx/backend/gpu/copy.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mlxcel::turbo {

namespace mx = mlx::core;

namespace {

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
// One thread per element of the written rows. Elements are moved as raw bits
// of their width, so one kernel per width serves every dtype of that size.
constexpr const char* kScatterRowsSource = R"(
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define MLXCEL_SCATTER_ROWS(NAME, T)                                          \
extern "C" __global__ void NAME(                                             \
    const T* src, T* dst, const int* pairs, int n_pairs, long long row_elems) \
{                                                                            \
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;          \
    if (i >= (long long)n_pairs * row_elems) {                               \
        return;                                                              \
    }                                                                        \
    int j = (int)(i / row_elems);                                            \
    long long e = i - (long long)j * row_elems;                              \
    long long s = (long long)pairs[2 * j];                                   \
    long long d = (long long)pairs[2 * j + 1];                               \
    dst[d * row_elems + e] = src[s * row_elems + e];                         \
}
MLXCEL_SCATTER_ROWS(mlxcel_kv_scatter_rows_1, unsigned char)
MLXCEL_SCATTER_ROWS(mlxcel_kv_scatter_rows_2, unsigned short)
MLXCEL_SCATTER_ROWS(mlxcel_kv_scatter_rows_4, unsigned int)

// A float row written into an FP8 E4M3 byte slab, encoded on the way exactly
// as MLX's `to_fp8` (`ToFP8`: `__nv_fp8_e4m3(x).__x`), so a decode step does
// not launch a separate conversion for K and for V per layer.
#define MLXCEL_SCATTER_ROWS_FP8(NAME, T)                                      \
extern "C" __global__ void NAME(                                             \
    const T* src, unsigned char* dst, const int* pairs, int n_pairs,         \
    long long row_elems)                                                     \
{                                                                            \
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;          \
    if (i >= (long long)n_pairs * row_elems) {                               \
        return;                                                              \
    }                                                                        \
    int j = (int)(i / row_elems);                                            \
    long long e = i - (long long)j * row_elems;                              \
    long long s = (long long)pairs[2 * j];                                   \
    long long d = (long long)pairs[2 * j + 1];                               \
    dst[d * row_elems + e] = __nv_fp8_e4m3(src[s * row_elems + e]).__x;      \
}
MLXCEL_SCATTER_ROWS_FP8(mlxcel_kv_scatter_rows_fp8_bf16, __nv_bfloat16)
MLXCEL_SCATTER_ROWS_FP8(mlxcel_kv_scatter_rows_fp8_f16, __half)
MLXCEL_SCATTER_ROWS_FP8(mlxcel_kv_scatter_rows_fp8_f32, float)

// Sixteen output bytes per thread, used when every row starts 16-byte aligned
// on both sides. The one-element kernels above wrote a 4208-token cohort
// prefill (4096 FP8 bytes a token) at 0.2 TB/s on a B200, 77 us a side and
// layer (Gemma 4 sm_100 report, Step 82). `row_vecs` counts 16-byte output
// vectors per row.
extern "C" __global__ void mlxcel_kv_scatter_rows_v16(
    const uint4* src, uint4* dst, const int* pairs, int n_pairs,
    long long row_vecs)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)n_pairs * row_vecs) {
        return;
    }
    int j = (int)(i / row_vecs);
    long long e = i - (long long)j * row_vecs;
    dst[(long long)pairs[2 * j + 1] * row_vecs + e] =
        src[(long long)pairs[2 * j] * row_vecs + e];
}
#define MLXCEL_SCATTER_ROWS_FP8_V16(NAME, T)                                  \
extern "C" __global__ void NAME(                                             \
    const T* src, uint4* dst, const int* pairs, int n_pairs,                 \
    long long row_vecs)                                                      \
{                                                                            \
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;          \
    if (i >= (long long)n_pairs * row_vecs) {                                \
        return;                                                              \
    }                                                                        \
    int j = (int)(i / row_vecs);                                             \
    long long e = i - (long long)j * row_vecs;                               \
    const uint4* q = reinterpret_cast<const uint4*>(                         \
        src + ((long long)pairs[2 * j] * row_vecs + e) * 16);                \
    alignas(16) T x[16];                                                     \
    _Pragma("unroll")                                                        \
    for (int v = 0; v < (int)sizeof(T); v++) {                               \
        reinterpret_cast<uint4*>(x)[v] = q[v];                               \
    }                                                                        \
    alignas(16) unsigned char o[16];                                         \
    _Pragma("unroll")                                                        \
    for (int k = 0; k < 16; k++) {                                           \
        o[k] = __nv_fp8_e4m3(x[k]).__x;                                      \
    }                                                                        \
    dst[(long long)pairs[2 * j + 1] * row_vecs + e] =                        \
        *reinterpret_cast<const uint4*>(o);                                  \
}
MLXCEL_SCATTER_ROWS_FP8_V16(mlxcel_kv_scatter_rows_fp8_bf16_v16, __nv_bfloat16)
MLXCEL_SCATTER_ROWS_FP8_V16(mlxcel_kv_scatter_rows_fp8_f16_v16, __half)
MLXCEL_SCATTER_ROWS_FP8_V16(mlxcel_kv_scatter_rows_fp8_f32_v16, float)
)";
#endif

// `MLXCEL_KV_SCATTER_V16=0` keeps the one-element kernels (the A/B arm).
[[maybe_unused]] bool vectorized_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("MLXCEL_KV_SCATTER_V16");
    return v == nullptr || std::string(v) != "0";
  }();
  return on;
}

// Output shares input 0's buffer; rows of input 1 are written into it at the
// destinations input 2 names.
class InplaceScatterRows : public mx::UnaryPrimitive {
 public:
  // `copy_unless_donated` is the functional form (`scatter_rows`): the output
  // takes dst's buffer only when no other array still holds it, the donation
  // rule `slice_update` follows, and is a copy of dst otherwise.
  explicit InplaceScatterRows(mx::Stream stream, bool copy_unless_donated = false)
      : mx::UnaryPrimitive(stream), copy_unless_donated_(copy_unless_donated) {}

  void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::runtime_error("[inplace_scatter_rows] CUDA only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
#ifndef MLXCEL_BRIDGE_CUDA_BACKEND
    throw std::runtime_error("[inplace_scatter_rows] this build has no CUDA port");
#else
    namespace cu = mx::cu;
    const auto& dst = inputs[0];
    const auto& pairs_in = inputs[2];
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);

    // Donating directly rather than through `copy_gpu`: that registers the
    // whole slab as a graph input even when it donates, and the slab's bytes
    // then close a command buffer after nearly every write (lablup/mlxcel#3387;
    // 65 commits ahead of each eight-row prefill, Gemma 4 sm_100 report,
    // Step 82).
    if (copy_unless_donated_ &&
        !(dst.is_donatable() && dst.flags().row_contiguous &&
          dst.size() == dst.data_size())) {
      mx::copy_gpu(dst, out, mx::CopyType::Vector, s);
    } else {
      // Adopt dst's buffer: the caller guarantees no reader needs the old
      // contents of the rows written here.
      out.copy_shared_buffer(dst);
    }
    if (!out.flags().row_contiguous) {
      throw std::runtime_error(
          "[inplace_scatter_rows] the destination must be row-contiguous");
    }
    const int n_pairs = pairs_in.shape(0);
    if (n_pairs == 0) {
      return;
    }

    std::vector<mx::array> copies;
    auto contiguous = [&copies, &s](const mx::array& a) -> mx::array {
      if (a.flags().row_contiguous) {
        return a;
      }
      copies.push_back(mx::array(a.shape(), a.dtype(), nullptr, {}));
      mx::copy_gpu(a, copies.back(), mx::CopyType::General, s);
      return copies.back();
    };
    const mx::array src = contiguous(inputs[1]);
    const mx::array pairs = contiguous(pairs_in);

    // A row is one leading-axis row of `src`; `dst` is addressed as a flat
    // run of rows of that size, whatever its own shape.
    const int64_t row_elems = src.size() / src.shape(0);
    const size_t width = out.itemsize();
    // Whole 16-byte vectors per row on both sides, from 16-byte aligned bases.
    const bool fp8 = src.dtype() != out.dtype();
    const bool v16 = vectorized_enabled() &&
        (row_elems * static_cast<int64_t>(width)) % 16 == 0 &&
        (!fp8 || row_elems % 16 == 0) &&
        reinterpret_cast<uintptr_t>(mx::gpu_ptr<void>(src)) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(mx::gpu_ptr<void>(out)) % 16 == 0;
    const char* kernel_name;
    if (v16) {
      kernel_name = !fp8                   ? "mlxcel_kv_scatter_rows_v16"
          : src.dtype() == mx::bfloat16 ? "mlxcel_kv_scatter_rows_fp8_bf16_v16"
          : src.dtype() == mx::float16  ? "mlxcel_kv_scatter_rows_fp8_f16_v16"
                                        : "mlxcel_kv_scatter_rows_fp8_f32_v16";
    } else if (fp8) {
      // A float source into an E4M3 byte slab (checked at construction).
      kernel_name = src.dtype() == mx::bfloat16 ? "mlxcel_kv_scatter_rows_fp8_bf16"
          : src.dtype() == mx::float16          ? "mlxcel_kv_scatter_rows_fp8_f16"
                                                : "mlxcel_kv_scatter_rows_fp8_f32";
    } else {
      kernel_name = width == 1 ? "mlxcel_kv_scatter_rows_1"
          : width == 2         ? "mlxcel_kv_scatter_rows_2"
                               : "mlxcel_kv_scatter_rows_4";
    }
    cu::JitModule& mod =
        cu::get_jit_module(encoder.device(), "mlxcel_kv_scatter_rows_v3", []() {
          return std::make_tuple(
              false,
              std::string(kScatterRowsSource),
              std::vector<std::string>{
                  "mlxcel_kv_scatter_rows_1",
                  "mlxcel_kv_scatter_rows_2",
                  "mlxcel_kv_scatter_rows_4",
                  "mlxcel_kv_scatter_rows_fp8_bf16",
                  "mlxcel_kv_scatter_rows_fp8_f16",
                  "mlxcel_kv_scatter_rows_fp8_f32",
                  "mlxcel_kv_scatter_rows_v16",
                  "mlxcel_kv_scatter_rows_fp8_bf16_v16",
                  "mlxcel_kv_scatter_rows_fp8_f16_v16",
                  "mlxcel_kv_scatter_rows_fp8_f32_v16"});
        });
    CUfunction kernel = mod.get_kernel(kernel_name);

    cu::KernelArgs args;
    args.append(src);
    args.append(out);
    args.append(pairs);
    args.append<int32_t>(n_pairs);
    const int64_t row_units = v16 ? row_elems * static_cast<int64_t>(width) / 16 : row_elems;
    args.append<int64_t>(row_units);

    // Only the rows written count as this node's traffic: `out` aliases the
    // whole slab, but registering it as an input would charge the graph's
    // byte budget with every slab row (lablup/mlxcel#3387).
    encoder.set_input_array(src);
    encoder.set_input_array(pairs);
    encoder.set_output_array(out);
    for (const auto& t : copies) {
      encoder.add_temporary(t);
    }
    const int64_t total = static_cast<int64_t>(n_pairs) * row_units;
    constexpr uint32_t kThreads = 256;
    const uint32_t blocks =
        static_cast<uint32_t>((total + kThreads - 1) / kThreads);
    encoder.add_kernel_node_raw(
        kernel, dim3(blocks, 1, 1), dim3(kThreads, 1, 1), {}, 0, args.args());
#endif
  }

  const char* name() const override {
    return copy_unless_donated_ ? "ScatterRows" : "InplaceScatterRows";
  }

  bool is_equivalent(const mx::Primitive& other) const override {
    return copy_unless_donated_ ==
        static_cast<const InplaceScatterRows&>(other).copy_unless_donated_;
  }

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }

 private:
  bool copy_unless_donated_;
};

} // namespace

bool inplace_scatter_rows_available() {
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
  return mx::default_device() == mx::Device::gpu;
#else
  return false;
#endif
}

namespace {

mx::array scatter_rows_impl(
    const mx::array& dst,
    const mx::array& src,
    const mx::array& pairs,
    bool copy_unless_donated) {
  if (!inplace_scatter_rows_available()) {
    throw std::invalid_argument(
        "[inplace_scatter_rows] needs a CUDA build with the GPU as the default device");
  }
  // A float source may also be written into an FP8 E4M3 byte slab (`uint8`),
  // encoded as `to_fp8` encodes it.
  const bool fp8_encode = dst.dtype() == mx::uint8 &&
      (src.dtype() == mx::bfloat16 || src.dtype() == mx::float16 ||
       src.dtype() == mx::float32);
  if (dst.ndim() < 1 || src.ndim() < 1 ||
      (dst.dtype() != src.dtype() && !fp8_encode)) {
    throw std::invalid_argument(
        "[inplace_scatter_rows] dst and src must share a dtype (or be an fp8 byte slab and a float source) and have a leading row axis");
  }
  const auto itemsize = dst.itemsize();
  if (itemsize != 1 && itemsize != 2 && itemsize != 4) {
    throw std::invalid_argument(
        "[inplace_scatter_rows] only 1, 2 and 4 byte elements are supported");
  }
  const auto src_row = src.size() / std::max<int>(src.shape(0), 1);
  if (src_row == 0 || dst.size() % src_row != 0) {
    std::ostringstream msg;
    msg << "[inplace_scatter_rows] dst " << dst.shape()
        << " is not a whole number of src rows " << src.shape();
    throw std::invalid_argument(msg.str());
  }
  if (pairs.ndim() != 2 || pairs.shape(1) != 2 || pairs.dtype() != mx::int32) {
    std::ostringstream msg;
    msg << "[inplace_scatter_rows] pairs must be int32 [n, 2], got "
        << pairs.shape();
    throw std::invalid_argument(msg.str());
  }
  auto stream = mx::default_stream(mx::default_device());
  return mx::array(
      dst.shape(),
      dst.dtype(),
      std::make_shared<InplaceScatterRows>(stream, copy_unless_donated),
      {dst, src, pairs});
}

} // namespace

mx::array inplace_scatter_rows(
    const mx::array& dst,
    const mx::array& src,
    const mx::array& pairs) {
  return scatter_rows_impl(dst, src, pairs, false);
}

mx::array scatter_rows(
    const mx::array& dst,
    const mx::array& src,
    const mx::array& pairs) {
  return scatter_rows_impl(dst, src, pairs, true);
}

} // namespace mlxcel::turbo
