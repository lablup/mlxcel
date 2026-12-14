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

// Fused Gemma sandwich-norm kernels (CUDA and opt-in wave32 HIP). See gemma_norm.cpp.

#pragma once

#include <mlx/array.h>

#include <vector>

namespace mlxcel::turbo {

// Whether the kernels below can run: a supported GPU and an enabled port.
bool gemma_norm_fused_available();

// new_residual = residual + rms_norm(h, w1, eps1)
// normed       = rms_norm(new_residual, w2, eps2)
// Returns {new_residual, normed}, or an empty vector when the inputs are not
// eligible (dtypes differ, width not a multiple of 8, wider than 8192).
std::vector<mlx::core::array> gemma_norm_add_norm(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    const mlx::core::array& w1,
    float eps1,
    const mlx::core::array& w2,
    float eps2);

// out = (residual + rms_norm(h, w, eps)) * scale, with `scale` a one-element
// array. Returns {out}, or an empty vector when the inputs are not eligible.
std::vector<mlx::core::array> gemma_norm_add_scale(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    const mlx::core::array& w,
    float eps,
    const mlx::core::array& scale);

// out    = (residual + rms_norm(h, w, eps)) * scale
// normed = rms_norm(out, w2, eps2), the next layer's input norm.
// Returns {out, normed}, or an empty vector when the inputs are not eligible.
std::vector<mlx::core::array> gemma_norm_add_scale_norm(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    const mlx::core::array& w,
    float eps,
    const mlx::core::array& scale,
    const mlx::core::array& w2,
    float eps2);

} // namespace mlxcel::turbo
