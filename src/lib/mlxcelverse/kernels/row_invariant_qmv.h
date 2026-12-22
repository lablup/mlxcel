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

// Row-invariant affine quantized product (issue #4185).
//
// `row_invariant_qmv(x, w, scales, biases)` is `quantized_matmul` with
// transposed affine weights, except that row r of the result equals the
// one-row product of row r of x bit for bit, whatever the row count. The
// kernel (`qmv_mma`, else `qmv_wide`) is picked from the weight alone. A
// speculative verify block built from it matches the single-token decode
// steps that also use it, while every weight is read once for the whole
// block. Only the products a caller routes here change kernel; every other
// quantized matmul keeps MLX's dispatch.

#pragma once

#include <mlx/array.h>

namespace mlxcel::turbo {

// Rows one product takes; a taller block is split by the caller, which
// changes no result bit.
constexpr int kRowInvariantQmvMaxRows = 16;

// Whether the product can run here: a Metal build on GPU generation 15 or
// later (where MLX's own multi-row route is the same kernel).
bool row_invariant_qmv_available();

// x [.., K] with at most kRowInvariantQmvMaxRows rows (float16, bfloat16
// or float32), w [N, K * bits / 32] uint32,
// scales and biases [N, K / group_size] in x's dtype. Returns [.., N] in
// x's dtype. Throws std::invalid_argument outside that contract or when
// `row_invariant_qmv_available()` is false.
mlx::core::array row_invariant_qmv(
    const mlx::core::array& x,
    const mlx::core::array& w,
    const mlx::core::array& scales,
    const mlx::core::array& biases,
    int group_size,
    int bits);

} // namespace mlxcel::turbo
