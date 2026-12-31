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

#pragma once

#include "mlx/array.h"
#include "mlx/backend/cuda/device.h"

namespace mlx::core {

enum class Nvfp4W4a4Backend {
  Unavailable,
  Cutlass,
  CublasLt,
};

void mlxcel_nvfp4_tensor_amax(
    const array& x,
    array& amax,
    array& unit,
    cu::CommandEncoder& encoder);

void mlxcel_nvfp4_quant_dynamic(
    const array& x,
    const array& amax,
    array& xq,
    array& scales_tiled,
    cu::CommandEncoder& encoder);

void mlxcel_nvfp4_act_prep(
    const array& x,
    array& xq,
    array& scales_tiled,
    array& alpha,
    array& beta,
    int group_size,
    cu::CommandEncoder& encoder);

Nvfp4W4a4Backend mlxcel_nvfp4_w4a4_gemm(
    const array& xq,
    const array& scales_x_tiled,
    const array& w,
    const array& scales_w_tiled,
    const array& alpha,
    const array& beta,
    array& out,
    int rows,
    int output_features,
    int reduction_features,
    cu::CommandEncoder& encoder,
    bool scales_x_pad32 = false);

bool mlxcel_nvfp4_w4a4_wants_pad32(
    int rows,
    int output_features,
    int reduction_features,
    Dtype out_dtype,
    const array& w,
    const array& scales_w_tiled,
    const array& alpha,
    cu::CommandEncoder& encoder);

void mlxcel_nvfp4_quant_static(
    const array& a,
    bool gelu_mul,
    const array& input_scale,
    array& xq,
    array& scales_tiled,
    cu::CommandEncoder& encoder,
    bool pad32 = false);

} // namespace mlx::core
