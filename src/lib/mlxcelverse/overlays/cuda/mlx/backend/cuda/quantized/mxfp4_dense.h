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

#include <cstdint>

namespace mlx::core {

// Exact architecture images emitted by mxfp4_dense.cu.
uint64_t mlxcel_mxfp4_dense_compiled_target_mask();

// Dynamic rowwise activation packing. Each CUDA thread owns one complete
// group of 32 values and writes 16 low-nibble-first E2M1 bytes plus one UE8M0
// scale byte. Non-finite groups use scale byte 0xff and zero codes.
void mlxcel_mxfp4_quantize(
    const array& input,
    array& packed,
    array& scales,
    cu::CommandEncoder& encoder);

// out[rows, output_features] = xq[rows, K] * w[output_features, K]^T.
// Both operands contain low-nibble-first E2M1 codes with one UE8M0 scale per
// 32 values. Scale planes use CUTLASS's 128 x 4 block-scaled layout.
bool mlxcel_mxfp4_dense_gemm(
    const array& xq,
    const array& scales_x_tiled,
    const array& w,
    const array& scales_w_tiled,
    array& out,
    int rows,
    int output_features,
    int reduction_features,
    cu::CommandEncoder& encoder);

} // namespace mlx::core
