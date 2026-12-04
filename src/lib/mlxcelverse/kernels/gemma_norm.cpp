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
// fp32 result to the activation dtype. The sum of squares uses MLX's launch
// shape and block reduction too, so each output is bit-identical to the
// separate ops, and a norm taken here equals the one the next op would take.
//
// One block per row (grid-stride over rows) of `Lanes * Chunks` threads, one
// 16-byte vector each.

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

// Shared prologue. A block has `Lanes * Chunks` threads and thread `v` owns
// 16-byte vector `v` of the row. MLX's `rms_norm_small` instead runs `Lanes`
// threads that each load `Chunks` vectors (`Lanes * i + lane`) and add their
// squares in sequence; `sumsq` reproduces exactly that order, and then MLX's
// BlockBroadcastReduce over those `Lanes` threads, so the normalizer is
// bit-identical to `fast::rms_norm`'s, while every vector still has its own
// thread for the loads (128 threads of six vectors measured 7% slower decode
// on Gemma 4 31B).
constexpr const char* GEMMA_NORM_REDUCE = R"(
    const uint32_t lid = threadIdx.x;
    constexpr uint32_t dim = (uint32_t)Dim;
    constexpr uint32_t lanes = (uint32_t)Lanes;
    constexpr uint32_t chunks = (uint32_t)Chunks;
    constexpr int NR = 16 / (int)sizeof(T);
    constexpr uint32_t nvec = dim / (uint32_t)NR;
    __shared__ float red[32];
    __shared__ AlignedVector<T, NR> xs[lanes * chunks];
    auto cta = cooperative_groups::this_thread_block();
    auto warp = cooperative_groups::tiled_partition<32>(cta);
    auto sumsq = [&](const AlignedVector<T, NR>& x) -> float {
        xs[lid] = x;
        cta.sync();
        float acc = 0.0f;
        if (lid < lanes) {
            #pragma unroll
            for (uint32_t i = 0; i < chunks; i++) {
                const uint32_t v = lanes * i + lid;
                if (v < nvec) {
                    #pragma unroll
                    for (int j = 0; j < NR; j++) {
                        const float t = (float)xs[v][j];
                        acc += t * t;
                    }
                }
            }
        }
        float r = cooperative_groups::reduce(
            warp, acc, cooperative_groups::plus<float>());
        if constexpr (lanes > 32u) {
            if (warp.thread_rank() == 0 && warp.meta_group_rank() < lanes / 32u) {
                red[warp.meta_group_rank()] = r;
            }
            cta.sync();
            r = warp.thread_rank() < lanes / 32u ? red[warp.thread_rank()] : 0.0f;
            r = cooperative_groups::reduce(
                warp, r, cooperative_groups::plus<float>());
        }
        cta.sync();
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
        const AlignedVector<T, NR> hv = load_vector<NR>(h + base, lid, dim, T(0));
        const AlignedVector<T, NR> rv = load_vector<NR>(residual + base, lid, dim, T(0));
        const AlignedVector<T, NR> g1 = load_vector<NR>(w1, lid, dim, T(0));
        const AlignedVector<T, NR> g2 = load_vector<NR>(w2, lid, dim, T(0));
        const float n1 = rsqrtf(sumsq(hv) / (float)dim + e1);
        AlignedVector<T, NR> av;
        #pragma unroll
        for (int j = 0; j < NR; j++) {
            const T y = (T)((float)hv[j] * n1);
            const T nn = (T)((float)g1[j] * (float)y);
            av[j] = (T)((float)rv[j] + (float)nn);
        }
        if (lid < nvec) {
            store_vector<NR>(new_residual + base, lid, av, dim);
        }
        const float n2 = rsqrtf(sumsq(av) / (float)dim + e2);
        AlignedVector<T, NR> o;
        #pragma unroll
        for (int j = 0; j < NR; j++) {
            const T y = (T)((float)av[j] * n2);
            o[j] = (T)((float)g2[j] * (float)y);
        }
        if (lid < nvec) {
            store_vector<NR>(normed + base, lid, o, dim);
        }
    }
)";

constexpr const char* GEMMA_NORM_ADD_SCALE_BODY = R"(
    const float e = __int_as_float(EpsBits);
    const float sc = (float)scale[0];
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t base = row * (uint64_t)dim;
        const AlignedVector<T, NR> hv = load_vector<NR>(h + base, lid, dim, T(0));
        const AlignedVector<T, NR> rv = load_vector<NR>(residual + base, lid, dim, T(0));
        const AlignedVector<T, NR> g = load_vector<NR>(w, lid, dim, T(0));
        const float n = rsqrtf(sumsq(hv) / (float)dim + e);
        AlignedVector<T, NR> o;
        #pragma unroll
        for (int j = 0; j < NR; j++) {
            const T y = (T)((float)hv[j] * n);
            const T nn = (T)((float)g[j] * (float)y);
            const T a = (T)((float)rv[j] + (float)nn);
            o[j] = (T)((float)a * sc);
        }
        if (lid < nvec) {
            store_vector<NR>(out + base, lid, o, dim);
        }
    }
)";

// The add_scale body followed by the next decoder layer's input RMSNorm of its
// output, so the next layer does not start with a separate `rms_norm_small`
// launch that reads the row back.
constexpr const char* GEMMA_NORM_ADD_SCALE_NORM_BODY = R"(
    const float e = __int_as_float(EpsBits);
    const float e2 = __int_as_float(Eps2Bits);
    const float sc = (float)scale[0];
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t base = row * (uint64_t)dim;
        const AlignedVector<T, NR> hv = load_vector<NR>(h + base, lid, dim, T(0));
        const AlignedVector<T, NR> rv = load_vector<NR>(residual + base, lid, dim, T(0));
        const AlignedVector<T, NR> g = load_vector<NR>(w, lid, dim, T(0));
        const AlignedVector<T, NR> g2 = load_vector<NR>(w2, lid, dim, T(0));
        const float n = rsqrtf(sumsq(hv) / (float)dim + e);
        AlignedVector<T, NR> o;
        #pragma unroll
        for (int j = 0; j < NR; j++) {
            const T y = (T)((float)hv[j] * n);
            const T nn = (T)((float)g[j] * (float)y);
            const T a = (T)((float)rv[j] + (float)nn);
            o[j] = (T)((float)a * sc);
        }
        if (lid < nvec) {
            store_vector<NR>(out + base, lid, o, dim);
        }
        const float n2 = rsqrtf(sumsq(o) / (float)dim + e2);
        AlignedVector<T, NR> q;
        #pragma unroll
        for (int j = 0; j < NR; j++) {
            const T y = (T)((float)o[j] * n2);
            q[j] = (T)((float)g2[j] * (float)y);
        }
        if (lid < nvec) {
            store_vector<NR>(normed + base, lid, q, dim);
        }
    }
)";

constexpr const char* GEMMA_NORM_HEADER = R"(
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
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
            std::string(GEMMA_NORM_REDUCE) + GEMMA_NORM_ADD_NORM_BODY,
            GEMMA_NORM_HEADER);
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
            std::string(GEMMA_NORM_REDUCE) + GEMMA_NORM_ADD_SCALE_BODY,
            GEMMA_NORM_HEADER);
    });
    return *holder.kernel;
}

mlx::core::fast::CustomKernelFunction& add_scale_norm_kernel() {
    static KernelHolder holder;
    std::call_once(holder.flag, [] {
        holder.kernel = mlx::core::fast::cuda_kernel(
            "mlxcel_gemma_norm_add_scale_norm",
            {"h", "residual", "w", "scale", "w2"},
            {"out", "normed"},
            std::string(GEMMA_NORM_REDUCE) + GEMMA_NORM_ADD_SCALE_NORM_BODY,
            GEMMA_NORM_HEADER);
    });
    return *holder.kernel;
}

// Lanes and vectors per lane for a row of `dim` elements in 16-byte vectors,
// chosen exactly as MLX's `dispatch_num_chunks` chooses them for
// `rms_norm_small` (mlx/backend/cuda/rms_norm.cu), so that `sumsq` adds the
// same elements in the same order. 5376 wide in bf16 is 128 lanes of six
// vectors. An earlier version summed over 672 one-vector lanes, which moved
// the last bit of a normalizer at some rows.
std::pair<int, int> launch_shape(int dim, int n_reads) {
    const int nvec = (dim + n_reads - 1) / n_reads;
    if (dim <= n_reads * 64) {
        return {64, 1};
    }
    if (nvec % 128 == 0 && nvec / 128 <= 8) {
        return {128, nvec / 128};
    }
    if (nvec % 64 == 0 && nvec / 64 <= 8) {
        return {64, nvec / 64};
    }
    return {128, (nvec + 127) / 128};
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
    // At most 8192 wide, the widths MLX itself serves with `rms_norm_small`
    // (at most eight vectors per lane at 128 lanes), so the launch shape and
    // the reduction order can be MLX's.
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
    auto [lanes, chunks] = launch_shape(dim, 8);
    const int threads = lanes * chunks;
    const std::int64_t blocks = std::min(rows, GEMMA_NORM_MAX_BLOCKS);
    std::vector<std::pair<std::string, TemplateArg>> template_args = {
        // Every input whose dtype can vary names it (`make
        // verify-kernel-dtype-keys`): h, residual, w1 and w2 share `T`.
        {"T", h.dtype()},
        {"Dim", dim},
        {"Lanes", lanes},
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
    auto [lanes, chunks] = launch_shape(dim, 8);
    const int threads = lanes * chunks;
    const std::int64_t blocks = std::min(rows, GEMMA_NORM_MAX_BLOCKS);
    std::vector<std::pair<std::string, TemplateArg>> template_args = {
        // h, residual, w and scale share `T` (checked by `eligible`).
        {"T", h.dtype()},
        {"Dim", dim},
        {"Lanes", lanes},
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

std::vector<mlx::core::array> gemma_norm_add_scale_norm(
    const mlx::core::array& h,
    const mlx::core::array& residual,
    const mlx::core::array& w,
    float eps,
    const mlx::core::array& scale,
    const mlx::core::array& w2,
    float eps2) {
    using mlx::core::fast::TemplateArg;
    if (!eligible(h, residual, {&w, &scale, &w2})) {
        return {};
    }
    const int dim = h.shape().back();
    if (w.ndim() != 1 || w.shape(0) != dim || w2.ndim() != 1 ||
        w2.shape(0) != dim || scale.size() != 1) {
        return {};
    }
    const auto rows = static_cast<std::int64_t>(h.size() / dim);
    auto [lanes, chunks] = launch_shape(dim, 8);
    const int threads = lanes * chunks;
    const std::int64_t blocks = std::min(rows, GEMMA_NORM_MAX_BLOCKS);
    std::vector<std::pair<std::string, TemplateArg>> template_args = {
        // h, residual, w, scale and w2 share `T` (checked by `eligible`).
        {"T", h.dtype()},
        {"Dim", dim},
        {"Lanes", lanes},
        {"Chunks", chunks},
        {"EpsBits", float_bits(eps)},
        {"Eps2Bits", float_bits(eps2)},
    };
    return add_scale_norm_kernel()(
        {h, residual, w, mlx::core::reshape(scale, {1}), w2},
        {h.shape(), h.shape()},
        {h.dtype(), h.dtype()},
        std::make_tuple(threads * static_cast<int>(blocks), 1, 1),
        std::make_tuple(threads, 1, 1),
        template_args,
        std::nullopt,
        false,
        {});
}

} // namespace mlxcel::turbo
