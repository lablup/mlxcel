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

// New file for mlxcel (no upstream MLX counterpart), lablup/mlxcel#4390.
//
// Entry points declared in fused_moe_sm120.h. The kernels are not in yet:
// every device entry point refuses (returns false), so callers keep their
// existing path. The host-only size functions are final.

#include "mlx/backend/cuda/quantized/fused_moe_sm120.h"

#include <algorithm>
#include <stdexcept>

namespace mlx::core {

bool mlxcel_moe_sm12x_compiled() {
  return false;
}

int64_t mlxcel_moe_padded_rows_bound(int64_t P, int E) {
  if (P <= 0 || E <= 0) {
    return 0;
  }
  const int64_t pad = kMoeRowPad - 1;
  const int64_t rows = P + pad * std::min<int64_t>(P, E);
  return (rows + pad) / kMoeRowPad * kMoeRowPad;
}

int64_t mlxcel_moe_sm12x_sf_bytes(int64_t rows, int Kdim) {
  if (rows <= 0 || Kdim <= 0) {
    return 0;
  }
  const int64_t tiles = (rows + kMoeRowPad - 1) / kMoeRowPad;
  const int64_t k_groups4 = (int64_t(Kdim) / 16 + 3) / 4 * 4;
  return tiles * kMoeRowPad * k_groups4;
}

int64_t mlxcel_moe_sm12x_gemm_workspace_bytes(int) {
  return 0;
}

int mlxcel_moe_sm12x_num_tactics() {
  return 0;
}

array mlxcel_moe_sm12x_tile_weight_sf(
    const array&,
    cu::CommandEncoder&,
    const Stream&) {
  throw std::runtime_error(
      "[mlxcel_moe_sm12x_tile_weight_sf] not built for compute capability 12.x");
}

bool mlxcel_moe_sm12x_expand_quant(
    const array&,
    const array&,
    const array&,
    const array&,
    array&,
    array&,
    int,
    int,
    int64_t,
    int,
    cu::CommandEncoder&) {
  return false;
}

bool mlxcel_moe_sm12x_grouped_gemm(
    const array&,
    const array&,
    const array&,
    const array&,
    const array&,
    const MoeWeightSet*,
    int,
    int,
    int,
    int,
    Dtype,
    int,
    array&,
    cu::CommandEncoder&) {
  return false;
}

bool mlxcel_moe_sm12x_act_quant(
    const array&,
    const array&,
    const array&,
    const array&,
    int,
    array&,
    array&,
    int,
    int64_t,
    int,
    cu::CommandEncoder&) {
  return false;
}

} // namespace mlx::core
