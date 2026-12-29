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

// The collapse kernel is adapted from `_hc_sinkhorn_collapse_kernel` in
// mlx-vlm's mlx_vlm/models/deepseek_v4/hyper_connection.py
// (https://github.com/Neywa-Labs/mlx-vlm), Copyright (c) 2025 Prince Canuma
// and Copyright (c) 2026 Apple Inc., MIT License. See the top-level NOTICE.

#include "hyper_connection.h"

#include <mlx/fast.h>
#include <mlx/ops.h>

#include "kernel_port.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace mlxcel::turbo {

namespace {

constexpr int HC = 4;
constexpr int MIX = (2 + HC) * HC;
constexpr int COLLAPSE_THREADS = 256;
constexpr const char* TOO_LARGE =
    "[hyper_connection] the state has too many tokens for one launch";

// One threadgroup per token. SIMD group 0 computes the gate: lane `i` holds
// row `i` of the 4x4 matrix, so a row sum is a horizontal add and a column sum
// a `simd_sum`. Lanes past 4 run the same instructions on zeros. All threads
// then share the collapse over `D`.
constexpr const char* HC_COLLAPSE_SOURCE = R"(
    uint tid = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;

    const float e_ps = eps;
    threadgroup float pre_shared[4];

    if (simdgroup_index_in_threadgroup == 0) {
        const device float* mix = (const device float*)mixes + row * 24;
        const float on = lane < 4 ? 1.0f : 0.0f;
        // Added to the row sum, which is 0 past lane 4: without it an `eps` of
        // 0 divides 0 by 0 there, and `simd_sum` spreads the NaN.
        const float idle = 1.0f - on;
        const uint i = metal::min(lane, 3u);

        float pre_z = mix[i] * scale[0] + base[i];
        float post_z = mix[4 + i] * scale[1] + base[4 + i];
        if (lane < 4) {
            pre_shared[lane] = 1.0f / (1.0f + metal::precise::exp(-pre_z)) + e_ps;
            post[row * 4 + lane] = 2.0f / (1.0f + metal::precise::exp(-post_z));
        }

        float4 v = 0.0f;
        for (uint c = 0; c < 4; c++) {
            v[c] = mix[8 + i * 4 + c] * scale[2] + base[8 + i * 4 + c];
        }
        float top = metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w));
        float4 r = metal::precise::exp(v - top);
        r = (r / (r.x + r.y + r.z + r.w) + e_ps) * on;
        r /= float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)) + e_ps;
        for (int iter = 1; iter < ITERS; ++iter) {
            r /= r.x + r.y + r.z + r.w + e_ps + idle;
            r /= float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)) + e_ps;
        }
        if (lane < 4) {
            for (uint c = 0; c < 4; c++) {
                comb[row * 16 + lane * 4 + c] = r[c];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 p(pre_shared[0], pre_shared[1], pre_shared[2], pre_shared[3]);
    using T4 = metal::vec<T, 4>;
    const device T4* in = (const device T4*)x + row * D;
    device T4* out = (device T4*)collapsed + row * (D / 4);
    for (uint d = tid; d < D / 4; d += threads_per_threadgroup.x) {
        out[d] = T4(
            p.x * float4(in[d]) + p.y * float4(in[d + D / 4]) +
            p.z * float4(in[d + 2 * (D / 4)]) + p.w * float4(in[d + 3 * (D / 4)]));
    }
)";

// One thread per token and four channels.
constexpr const char* HC_EXPAND_SOURCE = R"(
    uint d = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    using T4 = metal::vec<T, 4>;
    const uint stride = D / 4;
    const device T4* res = (const device T4*)residual + row * D + d;
    device T4* y = (device T4*)out + row * D + d;
    const device float* c = (const device float*)comb + row * 16;
    const float4 xv = float4(((const device T4*)x)[row * stride + d]);
    const float4 r0 = float4(res[0]);
    const float4 r1 = float4(res[stride]);
    const float4 r2 = float4(res[2 * stride]);
    const float4 r3 = float4(res[3 * stride]);
    for (uint h = 0; h < 4; h++) {
        y[h * stride] = T4(
            post[row * 4 + h] * xv +
            (c[h] * r0 + c[4 + h] * r1 + c[8 + h] * r2 + c[12 + h] * r3));
    }
)";

struct HcKernels {
    std::optional<mlx::core::fast::CustomKernelFunction> collapse;
    std::optional<mlx::core::fast::CustomKernelFunction> expand;
    std::once_flag collapse_flag;
    std::once_flag expand_flag;
};

HcKernels& hc_kernels() {
    static HcKernels kernels;
    return kernels;
}

const mlxcel::KernelPorts& hc_collapse_ports() {
    static const mlxcel::KernelPorts ports{
        .metal = +[]() -> mlx::core::fast::CustomKernelFunction& {
            auto& k = hc_kernels();
            std::call_once(k.collapse_flag, [&k] {
                k.collapse = mlx::core::fast::metal_kernel(
                    "mlxcel_hc_collapse",
                    {"x", "mixes", "scale", "base", "eps"},
                    {"collapsed", "post", "comb"},
                    std::string(HC_COLLAPSE_SOURCE));
            });
            return *k.collapse;
        },
        .cuda = nullptr,
        .rocm = nullptr,
    };
    return ports;
}

const mlxcel::KernelPorts& hc_expand_ports() {
    static const mlxcel::KernelPorts ports{
        .metal = +[]() -> mlx::core::fast::CustomKernelFunction& {
            auto& k = hc_kernels();
            std::call_once(k.expand_flag, [&k] {
                k.expand = mlx::core::fast::metal_kernel(
                    "mlxcel_hc_expand",
                    {"x", "residual", "post", "comb"},
                    {"out"},
                    std::string(HC_EXPAND_SOURCE));
            });
            return *k.expand;
        },
        .cuda = nullptr,
        .rocm = nullptr,
    };
    return ports;
}

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::invalid_argument(message);
    }
}

// The grid is an `int` count of threads, and the kernels index a state's
// `[B, L, 4, D]` as `B * L * D` vectors in 32 bits.
bool fits_launch(int b, int l, int d) {
    return static_cast<int64_t>(b) * l <=
        std::numeric_limits<int>::max() / std::max(d, COLLAPSE_THREADS);
}

} // namespace

bool hc_kernels_available() {
    return mlx::core::default_device() == mlx::core::Device::gpu &&
        mlxcel::has_kernel_port(hc_collapse_ports()) &&
        mlxcel::has_kernel_port(hc_expand_ports());
}

std::vector<mlx::core::array> hc_collapse(
    const mlx::core::array& x,
    const mlx::core::array& mixes,
    const mlx::core::array& scale,
    const mlx::core::array& base,
    int sinkhorn_iters,
    float eps) {
    using namespace mlx::core;
    auto& kernel = mlxcel::select_kernel_port(
        "hc_collapse", "the graph ops in deepseek_v4_hyper.rs", hc_collapse_ports());
    require(
        x.ndim() == 4 && x.shape(2) == HC && x.shape(3) > 0 && x.shape(3) % 4 == 0 &&
            issubdtype(x.dtype(), floating) && x.size() > 0,
        "[hc_collapse] x must be a non-empty floating [B, L, 4, D] with D divisible by 4");
    const int B = x.shape(0), L = x.shape(1), D = x.shape(3);
    require(fits_launch(B, L, D), TOO_LARGE);
    require(
        mixes.shape() == Shape{B, L, MIX} && mixes.dtype() == float32 &&
            scale.shape() == Shape{3} && scale.dtype() == float32 &&
            base.shape() == Shape{MIX} && base.dtype() == float32,
        "[hc_collapse] mixes [B, L, 24], scale [3] and base [24] must be f32");
    std::vector<std::pair<std::string, fast::TemplateArg>> template_args = {
        {"T", x.dtype()},
        {"D", D},
        {"ITERS", sinkhorn_iters},
    };
    return kernel(
        {x, mixes, scale, base, array(eps)},
        {Shape{B, L, D}, Shape{B, L, HC}, Shape{B, L, HC, HC}},
        {x.dtype(), float32, float32},
        std::make_tuple(B * L * COLLAPSE_THREADS, 1, 1),
        std::make_tuple(COLLAPSE_THREADS, 1, 1),
        template_args,
        std::nullopt,
        false,
        StreamOrDevice{});
}

mlx::core::array hc_expand(
    const mlx::core::array& x,
    const mlx::core::array& residual,
    const mlx::core::array& post,
    const mlx::core::array& comb) {
    using namespace mlx::core;
    auto& kernel = mlxcel::select_kernel_port(
        "hc_expand", "the graph ops in deepseek_v4_hyper.rs", hc_expand_ports());
    require(
        x.ndim() == 3 && x.shape(2) >= 8 && x.shape(2) % 4 == 0 &&
            issubdtype(x.dtype(), floating) && x.size() > 0,
        "[hc_expand] x must be a non-empty floating [B, L, D] with D divisible by 4 and "
        "at least 8");
    const int B = x.shape(0), L = x.shape(1), D = x.shape(2);
    require(fits_launch(B, L, D), TOO_LARGE);
    require(
        residual.shape() == Shape{B, L, HC, D} && residual.dtype() == x.dtype() &&
            post.shape() == Shape{B, L, HC} && post.dtype() == float32 &&
            comb.shape() == Shape{B, L, HC, HC} && comb.dtype() == float32,
        "[hc_expand] residual [B, L, 4, D] must match x, and post [B, L, 4] and comb "
        "[B, L, 4, 4] must be f32");
    std::vector<std::pair<std::string, fast::TemplateArg>> template_args = {
        {"T", x.dtype()},
        {"D", D},
    };
    return kernel(
        {x, residual, post, comb},
        {Shape{B, L, HC, D}},
        {x.dtype()},
        std::make_tuple(D / 4, B * L, 1),
        std::make_tuple(256, 1, 1),
        template_args,
        std::nullopt,
        false,
        StreamOrDevice{})[0];
}

} // namespace mlxcel::turbo
