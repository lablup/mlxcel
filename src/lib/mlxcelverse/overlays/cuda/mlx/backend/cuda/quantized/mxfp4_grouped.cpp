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

// Sorted MXFP4 expert projection. Routing metadata remains on the device;
// only the selected activation rows are packed, and weights stay packed.

#include "mlx/backend/cuda/quantized/mxfp4_grouped.h"

#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/quantized/fp4_capability.h"
#include "mlx/backend/cuda/quantized/fp4_trace.h"
#include "mlx/backend/cuda/quantized/quantized_utils.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include <nvtx3/nvtx3.hpp>

#include <climits>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace mlx::core {

namespace {

constexpr const char* kOp = "[mlxcel_grouped_mxfp4_qmm] ";
constexpr int kMaxExperts = 1024;

[[noreturn]] void reject(const std::string& message) {
  throw std::invalid_argument(std::string(kOp) + "invalid input: " + message);
}

struct ShapeInfo {
  int pairs;
  int experts;
  int output;
  int reduction;
  int output_padded;
  int groups4;
  int64_t padded_rows;
};

ShapeInfo check_inputs(
    const array& x,
    const array& ids,
    const array& weight,
    const array& scales) {
  if (x.ndim() != 2 || (x.dtype() != bfloat16 && x.dtype() != float16)) {
    reject("x must be bf16 or f16 [pairs, reduction]");
  }
  if (ids.ndim() != 1 || ids.shape(0) != x.shape(0) ||
      (ids.dtype() != uint32 && ids.dtype() != int32)) {
    reject("sorted_ids must be uint32 or int32 [pairs]");
  }
  if (weight.dtype() != uint32 || weight.ndim() != 3) {
    reject("weight must be uint32 [experts, output, reduction/8]");
  }
  if (!weight.flags().row_contiguous || !scales.flags().row_contiguous) {
    reject("weight and scales must be row-contiguous; grouped dispatch never copies an expert bank");
  }
  const int64_t pairs = x.shape(0);
  const int64_t experts = weight.shape(0);
  const int64_t output = weight.shape(1);
  const int64_t reduction = x.shape(1);
  if (pairs < 1 || pairs > INT32_MAX) {
    reject("pair count must fit positive int32");
  }
  if (experts < 1 || experts > kMaxExperts) {
    reject("expert count must be in [1, 1024]");
  }
  if (output < 8 || output % 8 != 0 ||
      reduction < 32 || reduction % 32 != 0) {
    reject("output must be a positive multiple of 8 and reduction a positive multiple of 32");
  }
  if (int64_t(weight.shape(2)) * 8 != reduction) {
    reject("packed weight reduction width does not match x");
  }
  if (scales.dtype() != uint8 || scales.ndim() != 3 ||
      scales.shape(0) != experts || scales.shape(1) != output ||
      int64_t(scales.shape(2)) * 32 != reduction) {
    reject("scales must be uint8 [experts, output, reduction/32]");
  }
  if (pairs * output > INT32_MAX) {
    reject("output element count overflows int32");
  }
  const int64_t output_padded = ((output + int64_t{127}) / 128) * 128;
  const int64_t groups = reduction / 32;
  const int64_t groups4 = ((groups + 3) / 4) * 4;
  if (output_padded > INT32_MAX || groups4 > INT32_MAX) {
    reject("padded CUTLASS dimensions overflow int32");
  }
  if (experts > INT32_MAX / output_padded ||
      experts * output_padded > INT32_MAX / groups4) {
    reject("tiled expert scale plane exceeds int32 elements");
  }
  const int64_t padded = mlxcel_mxfp4_grouped_padded_rows(pairs, experts);
  if (padded < pairs || padded > INT32_MAX ||
      padded > INT32_MAX / (reduction / 2) ||
      padded > INT32_MAX / groups4) {
    reject("padded activation layout overflows int32");
  }
  return {
      static_cast<int>(pairs), static_cast<int>(experts),
      static_cast<int>(output), static_cast<int>(reduction),
      static_cast<int>(output_padded), static_cast<int>(groups4), padded};
}

array cached_tiled_scales(
    const array& scales,
    cu::CommandEncoder& encoder,
    const Stream& stream) {
  struct Key {
    int device;
    const void* buffer;
    bool operator==(const Key& other) const {
      return device == other.device && buffer == other.buffer;
    }
  };
  struct Hash {
    size_t operator()(const Key& key) const noexcept {
      size_t hash = std::hash<int>{}(key.device);
      hash ^= std::hash<const void*>{}(key.buffer) + 0x9e3779b9 +
          (hash << 6) + (hash >> 2);
      return hash;
    }
  };
  static std::mutex mutex;
  static std::unordered_map<Key, std::pair<array, array>, Hash> cache;
  const Key key{encoder.device().cuda_device(), scales.buffer().ptr()};
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto entry = cache.find(key);
    if (entry != cache.end() && entry->second.first.shape() == scales.shape()) {
      return entry->second.second;
    }
  }
  array tiled = mlxcel_mxfp4_grouped_tile_weight_scales(scales, encoder, stream);
  std::lock_guard<std::mutex> lock(mutex);
  cache.insert_or_assign(key, std::make_pair(scales, tiled));
  return tiled;
}

class MlxcelGroupedMxfp4Qmm : public UnaryPrimitive {
 public:
  explicit MlxcelGroupedMxfp4Qmm(Stream stream) : UnaryPrimitive(stream) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error(std::string(kOp) + "CUDA only");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    nvtx3::scoped_range range("MlxcelGroupedMxfp4Qmm::eval_gpu");
    auto& stream = this->stream();
    auto& encoder = cu::get_command_encoder(stream);
    if (!mlxcel_mxfp4_grouped_compiled() ||
        !cu::fp4_kernel_available(cu::Fp4KernelVariant::MxDense, encoder.device())) {
      throw std::runtime_error(std::string(kOp) + "no compatible compiled kernel for device");
    }
    array x = ensure_row_contiguous(inputs[0], encoder, stream);
    array ids = ensure_row_contiguous(inputs[1], encoder, stream);
    // Expert banks were required to be contiguous while constructing the
    // primitive. Never materialize a full-bank copy in the decode hot path.
    array weight = inputs[2];
    array scales = inputs[3];
    const ShapeInfo shape = check_inputs(x, ids, weight, scales);

    auto allocate = [&](Shape dims, Dtype dtype) {
      int64_t elements = 1;
      for (int dim : dims) {
        elements *= dim;
      }
      array value(cu::malloc_async(elements * size_of(dtype), encoder), std::move(dims), dtype);
      encoder.add_temporary(value);
      return value;
    };

    array rows = allocate({shape.experts}, int32);
    array padded_offsets = allocate({shape.experts}, int32);
    array compact_offsets = allocate({shape.experts}, int32);
    mlxcel_mxfp4_grouped_layout(
        ids, rows, padded_offsets, compact_offsets,
        shape.pairs, shape.experts, encoder);

    array packed = allocate(
        {static_cast<int>(shape.padded_rows), shape.reduction / 8}, uint32);
    array activation_scales = allocate(
        {static_cast<int>(shape.padded_rows), shape.groups4}, uint8);
    if (!mlxcel_mxfp4_grouped_quantize(
            x, ids, padded_offsets, compact_offsets, packed,
            activation_scales, shape.pairs, shape.padded_rows,
            shape.reduction, encoder)) {
      throw std::runtime_error(std::string(kOp) + "activation quantizer rejected validated shape");
    }

    array weight_scales = cached_tiled_scales(scales, encoder, stream);
    const int64_t workspace_bytes = mlxcel_mxfp4_grouped_workspace_bytes(
        shape.experts, encoder.device().cuda_device());
    if (workspace_bytes < 0 || workspace_bytes > INT32_MAX) {
      throw std::runtime_error(std::string(kOp) + "CUTLASS workspace exceeds int32 bytes");
    }
    array workspace = allocate(
        {static_cast<int>(std::max<int64_t>(workspace_bytes, 1))}, uint8);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    if (!mlxcel_mxfp4_grouped_gemm(
            packed, activation_scales, weight, weight_scales, rows,
            padded_offsets, compact_offsets, out, shape.experts,
            shape.output, shape.reduction, workspace, encoder)) {
      throw std::runtime_error(std::string(kOp) + "grouped GEMM rejected validated shape");
    }
    if (fp4_trace::enabled()) {
      fp4_trace::execution_once(
          fp4_trace::kGroupedMxW4a4,
          "mxfp4",
          "routed_moe",
          shape.experts,
          shape.pairs,
          shape.output,
          shape.reduction,
          encoder.device().compute_capability_major(),
          encoder.device().compute_capability_minor(),
          "mxfp4_cutlass_grouped_gemm",
          "w4a4",
          nullptr);
    }
  }

  const char* name() const override {
    return "MlxcelGroupedMxfp4Qmm";
  }

  bool is_equivalent(const Primitive&) const override {
    return true;
  }
};

} // namespace

MLX_API bool mlxcel_grouped_mxfp4_qmm_available() {
  auto stream = to_stream({});
  return stream.device.type == Device::gpu && mlxcel_mxfp4_grouped_compiled() &&
      cu::fp4_kernel_available(
          cu::Fp4KernelVariant::MxDense, cu::device(stream.device));
}

// Inputs are sorted pair rows x [P, K], sorted expert ids [P], packed MXFP4
// weights [E, N, K/8] and E8M0 scales [E, N, K/32]. Output [P, N] preserves
// sorted order. A malformed or descending id vector fails closed to zeros on
// the device without a host synchronization. The caller adds per-expert linear
// biases and retains any activation between grouped stages.
MLX_API array mlxcel_grouped_mxfp4_qmm(
    const array& x,
    const array& sorted_ids,
    const array& weight,
    const array& scales,
    StreamOrDevice stream_or_device) {
  const ShapeInfo shape = check_inputs(x, sorted_ids, weight, scales);
  if (!mlxcel_mxfp4_grouped_compiled()) {
    throw std::runtime_error(std::string(kOp) + "this build has no grouped MXFP4 kernel");
  }
  auto stream = to_stream(stream_or_device);
  if (stream.device.type != Device::gpu ||
      !cu::fp4_kernel_available(
          cu::Fp4KernelVariant::MxDense, cu::device(stream.device))) {
    throw std::runtime_error(std::string(kOp) + "no compatible compiled kernel for GPU stream");
  }
  return array(
      {shape.pairs, shape.output},
      x.dtype(),
      std::make_shared<MlxcelGroupedMxfp4Qmm>(stream),
      {x, sorted_ids, weight, scales});
}

} // namespace mlx::core
