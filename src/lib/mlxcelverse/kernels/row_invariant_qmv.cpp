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

// Row-invariant affine quantized product (issue #4185). See
// `row_invariant_qmv.h` for the contract.
//
// The primitive owns no kernel: its Metal eval is
// `mlx::core::mlxcel_row_invariant_qmv` in the quantized.cpp overlay,
// which runs `qmv_mma` (else `qmv_wide`), chosen from the weight alone, for
// every row count. Routing through a
// primitive of its own, instead of a process-wide kernel switch, is what
// keeps the rest of the process (other models, batched decode rows) on
// MLX's fastest kernels while the marked products stay row-invariant.

#include "row_invariant_qmv.h"

#include <mlx/primitives.h>
#include <mlx/utils.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef MLXCEL_BRIDGE_METAL_BACKEND
// Defined by the mlx/backend/metal/quantized.cpp overlay. Declared here
// rather than in a header because upstream owns every header in that tree.
namespace mlx::core {
bool mlxcel_row_invariant_qmv_available(void);
void mlxcel_row_invariant_qmv(
    const std::vector<array>& inputs,
    array& out,
    int group_size,
    int bits,
    const Stream& s);
} // namespace mlx::core
#endif

namespace mlxcel::turbo {

namespace mx = mlx::core;

namespace {

class RowInvariantQmv : public mx::UnaryPrimitive {
 public:
  RowInvariantQmv(mx::Stream stream, int group_size, int bits)
      : mx::UnaryPrimitive(stream), group_size_(group_size), bits_(bits) {}

  void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::runtime_error("[row_invariant_qmv] Metal only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
#ifdef MLXCEL_BRIDGE_METAL_BACKEND
    mx::mlxcel_row_invariant_qmv(inputs, out, group_size_, bits_, stream());
#else
    (void)inputs;
    (void)out;
    throw std::runtime_error("[row_invariant_qmv] this build has no Metal backend");
#endif
  }

  const char* name() const override {
    return "RowInvariantQmv";
  }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto& o = static_cast<const RowInvariantQmv&>(other);
    return group_size_ == o.group_size_ && bits_ == o.bits_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {shape};
  }

 private:
  int group_size_;
  int bits_;
};

[[noreturn]] void fail(const std::string& what) {
  throw std::invalid_argument("[row_invariant_qmv] " + what);
}

bool float_dtype(mx::Dtype dt) {
  return dt == mx::bfloat16 || dt == mx::float16 || dt == mx::float32;
}

} // namespace

bool row_invariant_qmv_available() {
#ifdef MLXCEL_BRIDGE_METAL_BACKEND
  return mx::default_device() == mx::Device::gpu && mx::mlxcel_row_invariant_qmv_available();
#else
  return false;
#endif
}

mx::array row_invariant_qmv(
    const mx::array& x,
    const mx::array& w,
    const mx::array& scales,
    const mx::array& biases,
    int group_size,
    int bits) {
  if (!row_invariant_qmv_available()) fail("unavailable on this device");
  if (group_size != 32 && group_size != 64 && group_size != 128) {
    fail("group size must be 32, 64 or 128");
  }
  if (bits < 2 || bits > 8 || bits == 7) fail("bits must be 2 to 6 or 8");
  if (x.ndim() < 1 || !float_dtype(x.dtype())) fail("x must be a float array");
  if (w.ndim() != 2 || w.dtype() != mx::uint32) fail("w must be a [N, K'] uint32 array");
  const int K = x.shape(-1);
  const int N = w.shape(0);
  if (K <= 0) fail("x must have a non-empty last axis");
  if (x.size() / std::max(K, 1) > kRowInvariantQmvMaxRows) {
    fail("at most 16 rows per product");
  }
  if (K % group_size != 0 || int64_t(w.shape(1)) * 32 != int64_t(K) * bits) {
    fail("w does not pack x's K at these bits");
  }
  const mx::Shape groups{N, K / group_size};
  if (scales.shape() != groups || biases.shape() != groups) {
    fail("scales and biases must be [N, K / group_size]");
  }
  if (scales.dtype() != x.dtype() || biases.dtype() != x.dtype()) {
    fail("scales and biases must share x's dtype");
  }
  auto shape = x.shape();
  shape.back() = N;
  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array(
      std::move(shape),
      x.dtype(),
      std::make_shared<RowInvariantQmv>(stream, group_size, bits),
      {x, w, scales, biases});
}

} // namespace mlxcel::turbo
