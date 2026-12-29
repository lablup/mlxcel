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

// Fused DeepSeek-V4 HyperConnection kernels (Metal).
//
// Every V4 sublayer collapses a `[B, L, 4, D]` state into its `[B, L, D]`
// input and folds its output back. As graph ops the gate alone is about 85
// nodes, because its 4x4 Sinkhorn normalisation alternates 20 row and column
// rounds, and a model runs it twice per layer per token.
//
//   - `hc_collapse` runs the gate and the collapse in one dispatch.
//   - `hc_expand` runs `post * x + comb^T @ residual` in one dispatch.
//
// Both compute in f32 and round once to the state's dtype, as the graph ops
// in `src/models/deepseek_v4_hyper.rs` do. That path stays the fallback on
// every other backend and for a width other than 4.
//
// Used by: `cpp/mlx_cxx_ext.cpp` (`hc_collapse`, `hc_expand_fused`).

#include <mlx/array.h>

#include <vector>

namespace mlxcel::turbo {

// Whether the kernels run here: a port for this backend, and a GPU default
// device.
bool hc_kernels_available();

// Both throw when `B * L * max(D, 256)` exceeds `INT_MAX`.
//
// Inputs: `x` `[B, L, 4, D]` floating with `D` divisible by 4, `mixes`
// `[B, L, 24]` f32, `scale` `[3]` f32 and `base` `[24]` f32.
// Outputs: `collapsed` `[B, L, D]` in `x`'s dtype, `post` `[B, L, 4]` f32 and
// `comb` `[B, L, 4, 4]` f32.
std::vector<mlx::core::array> hc_collapse(
    const mlx::core::array& x,
    const mlx::core::array& mixes,
    const mlx::core::array& scale,
    const mlx::core::array& base,
    int sinkhorn_iters,
    float eps);

// Inputs: `x` `[B, L, D]`, `residual` `[B, L, 4, D]` of the same dtype, and
// `post` / `comb` of `hc_collapse`. Output: `[B, L, 4, D]` in `x`'s dtype.
// `D` is at least 8: MLX passes an array of fewer than 8 elements in the
// `constant` address space, and the kernel reads `x` as `device` vectors.
mlx::core::array hc_expand(
    const mlx::core::array& x,
    const mlx::core::array& residual,
    const mlx::core::array& post,
    const mlx::core::array& comb);

} // namespace mlxcel::turbo
