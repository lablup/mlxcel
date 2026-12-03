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

// Fused Gemma sandwich-norm kernels for CUDA.
//
// A Gemma 4 decoder layer normalizes on both sides of each sublayer:
//
//   after_attn = x + post_attention_layernorm(attn)
//   mlp_in     = pre_feedforward_layernorm(after_attn)
//   out        = (after_attn + post_feedforward_layernorm(mlp)) * layer_scalar
//
// Unfused, that is three RMSNorm kernels, two adds and a multiply per layer.
// At decode each of them works on one 5376-wide row (Gemma 4 31B) and is all
// latency: the row and the norm weight are read cold after a 65 MB GEMV has
// passed through L2, and `rms_norm_small` then pays two dependent load rounds
// (6.6 us measured in the model against 1.75 us warm). The two kernels here
// cover the five ops after attention in two launches, each issuing every load
// it needs before its first reduction.
//
// Rounding follows the unfused ops so the results agree with them: MLX's
// `rms_norm_small` scales in fp32, rounds to the activation dtype, and
// multiplies by the weight in that dtype; the add and the multiply round their
// fp32 result to the activation dtype. Only the order of the fp32 sum of
// squares differs (a block reduction of different shape), which can move the
// last bit of a normalizer.
//
// One block per row (grid-stride over rows), `Threads` lanes of 16-byte
// vectors, `Chunks` vectors per lane.

#include "gemma_norm.h"

#include <mlx/fast.h>
#include <mlx/ops.h>

#include <mlx/backend/cuda/cuda.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mlxcel::turbo {

namespace {

// Shared prologue: block reduction helper over `float`.
constexpr const char* GEMMA_NORM_REDUCE = R"(
    const uint32_t lid = threadIdx.x;
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t sg = threadIdx.x / 32u;
    constexpr uint32_t dim = (uint32_t)Dim;
    constexpr uint32_t block = (uint32_t)Threads;
    constexpr int NR = 16 / (int)sizeof(T);
    constexpr uint32_t nvec = dim / (uint32_t)NR;
    __shared__ float red[32];
    __shared__ float bcast[1];
    auto block_sum = [&](float a) -> float {
        #pragma unroll
        for (int o = 16; o > 0; o /= 2) {
            a += __shfl_xor_sync(0xffffffffu, a, o);
        }
        if (lane == 0) {
            red[sg] = a;
        }
        __syncthreads();
        if (sg == 0) {
            float t = lane < block / 32u ? red[lane] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o /= 2) {
                t += __shfl_xor_sync(0xffffffffu, t, o);
            }
            if (lane == 0) {
                bcast[0] = t;
            }
        }
        __syncthreads();
        const float r = bcast[0];
        __syncthreads();
        return r;
    };
    // Rows from the shape, eps from the template: scalar arrays built per
    // call live in the CUDA scalar pool (managed memory), and on a discrete
    // GPU each read of one was a PCIe round trip in the decode chain.
    uint64_t rows = 1;
    for (int i = 0; i < h_ndim - 1; ++i) {
        rows *= (uint64_t)h_shape[i];
    }
)";

constexpr const char* GEMMA_NORM_ADD_NORM_BODY = R"(
    const float e1 = __int_as_float(Eps1Bits);
    const float e2 = __int_as_float(Eps2Bits);
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t base = row * (uint64_t)dim;
        AlignedVector<T, NR> hv[Chunks], rv[Chunks], av[Chunks];
        AlignedVector<T, NR> g1[Chunks], g2[Chunks];
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < Chunks; i++) {
            const uint32_t v = block * (uint32_t)i + lid;
            hv[i] = load_vector<NR>(h + base, v, dim, T(0));
            rv[i] = load_vector<NR>(residual + base, v, dim, T(0));
            g1[i] = load_vector<NR>(w1, v, dim, T(0));
            g2[i] = load_vector<NR>(w2, v, dim, T(0));
            #pragma unroll
            for (int j = 0; j < NR; j++) {
                const float t = (float)hv[i][j];
                acc += t * t;
            }
        }
        const float n1 = rsqrtf(block_sum(acc) / (float)dim + e1);
        acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < Chunks; i++) {
            #pragma unroll
            for (int j = 0; j < NR; j++) {
                const T y = (T)((float)hv[i][j] * n1);
                const T nn = (T)((float)g1[i][j] * (float)y);
                const T a = (T)((float)rv[i][j] + (float)nn);
                av[i][j] = a;
                const float t = (float)a;
                acc += t * t;
            }
            const uint32_t v = block * (uint32_t)i + lid;
            if (v < nvec) {
                store_vector<NR>(new_residual + base, v, av[i], dim);
            }
        }
        const float n2 = rsqrtf(block_sum(acc) / (float)dim + e2);
        #pragma unroll
        for (int i = 0; i < Chunks; i++) {
            AlignedVector<T, NR> o;
            #pragma unroll
            for (int j = 0; j < NR; j++) {
                const T y = (T)((float)av[i][j] * n2);
                o[j] = (T)((float)g2[i][j] * (float)y);
            }
            const uint32_t v = block * (uint32_t)i + lid;
            if (v < nvec) {
                store_vector<NR>(normed + base, v, o, dim);
            }
        }
    }
)";

constexpr const char* GEMMA_NORM_ADD_SCALE_BODY = R"(
    const float e = __int_as_float(EpsBits);
    const float sc = (float)scale[0];
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t base = row * (uint64_t)dim;
        AlignedVector<T, NR> hv[Chunks], rv[Chunks], g[Chunks];
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < Chunks; i++) {
            const uint32_t v = block * (uint32_t)i + lid;
            hv[i] = load_vector<NR>(h + base, v, dim, T(0));
            rv[i] = load_vector<NR>(residual + base, v, dim, T(0));
            g[i] = load_vector<NR>(w, v, dim, T(0));
            #pragma unroll
            for (int j = 0; j < NR; j++) {
                const float t = (float)hv[i][j];
                acc += t * t;
            }
        }
        const float n = rsqrtf(block_sum(acc) / (float)dim + e);
        #pragma unroll
        for (int i = 0; i < Chunks; i++) {
            AlignedVector<T, NR> o;
            #pragma unroll
            for (int j = 0; j < NR; j++) {
                const T y = (T)((float)hv[i][j] * n);
                const T nn = (T)((float)g[i][j] * (float)y);
                const T a = (T)((float)rv[i][j] + (float)nn);
                o[j] = (T)((float)a * sc);
            }
            const uint32_t v = block * (uint32_t)i + lid;
            if (v < nvec) {
                store_vector<NR>(out + base, v, o, dim);
            }
        }
    }
)";

constexpr std::int64_t GEMMA_NORM_MAX_BLOCKS = 1024;

int float_bits(float f) {
    int i;
    std::memcpy(&i, &f, sizeof(i));
    return i;
}

struct KernelHolder {
    std::optional<mlx::core::fast::CustomKernelFunction> kernel;
    std::once_flag flag;
};

mlx::core::fast::CustomKernelFunction& add_norm_kernel() {
    static KernelHolder holder;
    std::call_once(holder.flag, [] {
        holder.kernel = mlx::core::fast::cuda_kernel(
            "mlxcel_gemma_norm_add_norm",
            {"h", "residual", "w1", "w2"},
            {"new_residual", "normed"},
            std::string(GEMMA_NORM_REDUCE) + GEMMA_NORM_ADD_NORM_BODY);
    });
    return *holder.kernel;
}

mlx::core::fast::CustomKernelFunction& add_scale_kernel() {
    static KernelHolder holder;
    std::call_once(holder.flag, [] {
        holder.kernel = mlx::core::fast::cuda_kernel(
            "mlxcel_gemma_norm_add_scale",
            {"h", "residual", "w", "scale"},
            {"out"},
            std::string(GEMMA_NORM_REDUCE) + GEMMA_NORM_ADD_SCALE_BODY);
    });
    return *holder.kernel;
}

// Lanes and vectors per lane for a row of `dim` elements in 16-byte vectors:
// one vector per lane up to 1024 lanes, then more vectors per lane.
std::pair<int, int> launch_shape(int dim, int n_reads) {
    const int nvec = dim / n_reads;
    const int chunks = (nvec + 1023) / 1024;
    int threads = (nvec + chunks - 1) / chunks;
    threads = ((threads + 31) / 32) * 32;
    return {threads, chunks};
}

bool eligible(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    std::initializer_list<const mlx::core::array*> same_dtype) {
    using mlx::core::Dtype;
    if (!gemma_norm_fused_available()) {
        return false;
    }
    const Dtype t = h.dtype();
    if (t != mlx::core::bfloat16 && t != mlx::core::float16) {
        return false;
    }
    if (residual.dtype() != t || residual.shape() != h.shape() || h.ndim() < 1) {
        return false;
    }
    const int dim = h.shape().back();
    // At most 8192 wide: one 16-byte vector per lane at up to 1024 lanes. Two
    // vectors per lane at 1024 lanes needs more than the 64 registers a lane
    // can have in a full block, and the launch fails.
    if (dim <= 0 || dim % 8 != 0 || dim > 8192 || h.size() == 0) {
        return false;
    }
    for (const auto* a : same_dtype) {
        if (a->dtype() != t) {
            return false;
        }
    }
    return true;
}

} // namespace

bool gemma_norm_fused_available() {
    return mlx::core::default_device() == mlx::core::Device::gpu &&
        mlx::core::cu::is_available();
}

std::vector<mlx::core::array> gemma_norm_add_norm(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    const mlx::core::array& w1,
    float eps1,
    const mlx::core::array& w2,
    float eps2) {
    using mlx::core::fast::TemplateArg;
    if (!eligible(h, residual, {&w1, &w2})) {
        return {};
    }
    const int dim = h.shape().back();
    if (w1.ndim() != 1 || w2.ndim() != 1 || w1.shape(0) != dim ||
        w2.shape(0) != dim) {
        return {};
    }
    const auto rows = static_cast<std::int64_t>(h.size() / dim);
    auto [threads, chunks] = launch_shape(dim, 8);
    const std::int64_t blocks = std::min(rows, GEMMA_NORM_MAX_BLOCKS);
    std::vector<std::pair<std::string, TemplateArg>> template_args = {
        // Every input whose dtype can vary names it (`make
        // verify-kernel-dtype-keys`): h, residual, w1 and w2 share `T`.
        {"T", h.dtype()},
        {"Dim", dim},
        {"Threads", threads},
        {"Chunks", chunks},
        {"Eps1Bits", float_bits(eps1)},
        {"Eps2Bits", float_bits(eps2)},
    };
    return add_norm_kernel()(
        {h, residual, w1, w2},
        {h.shape(), h.shape()},
        {h.dtype(), h.dtype()},
        std::make_tuple(threads * static_cast<int>(blocks), 1, 1),
        std::make_tuple(threads, 1, 1),
        template_args,
        std::nullopt,
        false,
        {});
}

std::vector<mlx::core::array> gemma_norm_add_scale(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    const mlx::core::array& w,
    float eps,
    const mlx::core::array& scale) {
    using mlx::core::fast::TemplateArg;
    if (!eligible(h, residual, {&w, &scale})) {
        return {};
    }
    const int dim = h.shape().back();
    if (w.ndim() != 1 || w.shape(0) != dim || scale.size() != 1) {
        return {};
    }
    const auto rows = static_cast<std::int64_t>(h.size() / dim);
    auto [threads, chunks] = launch_shape(dim, 8);
    const std::int64_t blocks = std::min(rows, GEMMA_NORM_MAX_BLOCKS);
    std::vector<std::pair<std::string, TemplateArg>> template_args = {
        // h, residual, w and scale share `T` (checked by `eligible`).
        {"T", h.dtype()},
        {"Dim", dim},
        {"Threads", threads},
        {"Chunks", chunks},
        {"EpsBits", float_bits(eps)},
    };
    return add_scale_kernel()(
        {h, residual, w, mlx::core::reshape(scale, {1})},
        {h.shape()},
        {h.dtype()},
        std::make_tuple(threads * static_cast<int>(blocks), 1, 1),
        std::make_tuple(threads, 1, 1),
        template_args,
        std::nullopt,
        false,
        {});
}

} // namespace mlxcel::turbo
