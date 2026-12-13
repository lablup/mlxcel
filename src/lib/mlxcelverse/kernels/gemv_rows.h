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

#pragma once

// Multi-row dense product with the bytes of MLX's one-row CUDA gemv
// (lablup/mlxcel#3912).
//
// On CUDA `matmul(x [1, K], w^T)` takes MLX's own `gemv_single` kernel and
// `matmul(x [M, K], w^T)` with `M > 1` goes to cuBLASLt, which sums in another
// order: a row of the block differs from the one-row product in a few bytes
// per ten thousand. A speculative verify block must reproduce single-token
// decode steps bit for bit, so it could not batch its dense projections and
// read every weight once per row instead.
//
// `gemv_rows` reads each weight row once for up to 16 input rows and gives
// every input row the arithmetic `gemv_single` gives it. The decode step is
// untouched: it keeps calling `matmul`. Where the one-row product is not
// `gemv_single` but one of mlxcel's direct bf16/f16 layouts (CUDA overlay
// `gemms/gemv.cu`: `gemv_direct`, its one-row-per-CTA sm_100 form, or
// `gemv_direct32`, each summing in its own order), a second kernel gives every
// input row that layout's arithmetic instead, with several weight rows per
// CTA so that each loaded input slice serves all of them.

#include <mlx/array.h>

namespace mlxcel::turbo {

// Most input rows `gemv_rows` takes.
constexpr int kGemvRowsMaxRows = 16;

// Whether the kernel can run here: CUDA default device, and MLX's gemv
// dispatch not turned off with `MLXCEL_CUDA_DISABLE_GEMV=1`.
bool gemv_rows_available();

// `x [M, K] @ w [N, K]^T` as `[M, N]`, `1 <= M <= 16`; x and w share one of
// bf16, f16 and f32, which is also the output dtype. Row m equals
// `matmul(x[m:m+1], transpose(w))` bit for bit as long as that product's
// input row is aligned as `x` is, which holds for a buffer of its own.
// Throws `std::invalid_argument` outside the contract.
mlx::core::array gemv_rows(const mlx::core::array& x, const mlx::core::array& w);

} // namespace mlxcel::turbo
