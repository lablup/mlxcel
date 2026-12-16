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

// Native sliding-window SDPA bridge for Metal prefill (issue #2621).
//
// Upstream MLX's `fast::scaled_dot_product_attention` takes a `window_size`
// argument (ml-explore/mlx#4734). With `mask_mode = "causal"` and a positive
// window, query row `r` (counted from the end of the key axis, so the queries
// are the suffix of the keys) sees key `c` iff `c <= r` and `r - c < W`: the
// current position plus up to `W - 1` earlier ones. That is exactly the band
// `create_causal_mask_with_window_full(q_len, k_len - q_len, Some(W))` builds
// on the Rust side, so the two entries are interchangeable for a causal
// multi-query prefill whose only mask semantics are "causal plus window".
//
// Every other bridge SDPA entry keeps passing `window_size = -1`; the route
// selection (backend, softcap, sinks, extra masks, query length) lives in
// `src/window_sdpa.rs` and, for the sink entry, `src/prefill_sdpa.rs`.

#include "mlx_cxx_internal.h"
#include "mlx/fast.h"
#include "mlx/fast_primitives.h"

#include <algorithm>
#include <exception>

#ifdef MLXCEL_BRIDGE_METAL_BACKEND
// Defined in mlx/backend/metal/device.cpp and declared only in an internal
// upstream header, so it is declared here at global scope (declaring it
// inside `namespace mlx_cxx` would create `mlx_cxx::mlx::core::metal`).
namespace mlx::core::metal {
bool is_nax_available();
}  // namespace mlx::core::metal
#endif

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
namespace mlx::core::fast {
std::optional<array> try_causal_row_products(
    const array& q, const array& k, const array& v, float scale);
}
#endif

namespace mlx_cxx {

std::unique_ptr<MlxArray> fast_scaled_dot_product_attention_causal_window(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    int32_t window_size) {
    if (window_size <= 0) {
        throw std::invalid_argument(
            "[fast_scaled_dot_product_attention_causal_window] window_size must be "
            "positive; the unwindowed causal entry is "
            "fast_scaled_dot_product_attention_causal");
    }
    return std::make_unique<MlxArray>(mlx::core::fast::scaled_dot_product_attention(
        q.inner, k.inner, v.inner, scale, window_size, "causal", std::nullopt));
}

// Causal SDPA with attention sinks and no mask array (issue #3098): MLX's
// `mask_mode = "causal"` over queries aligned to the suffix of the keys, plus
// `window_size` when it is positive (`-1` is no window). It masks the same
// keys as `create_causal_mask_with_window_full(q_len, k_len - q_len, window)`
// passed to `fast_scaled_dot_product_attention_with_sinks`, without the
// `[q_len, k_len]` f32 array. Sinks take the attention dtype, as on the array
// entry. Any other `window_size` and every MLX validation error throw, which
// the bridge turns into an `Err` on the Rust side.
std::unique_ptr<MlxArray> fast_scaled_dot_product_attention_with_sinks_causal(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    int32_t window_size,
    const MlxArray& sinks) {
    if (window_size == 0 || window_size < -1) {
        throw std::invalid_argument(
            "[fast_scaled_dot_product_attention_with_sinks_causal] window_size must "
            "be positive or -1 for no window, got " +
            std::to_string(window_size));
    }
    auto sinks_cast = sdpa_mask_for_inputs(sinks.inner, q.inner, k.inner, v.inner);
    return std::make_unique<MlxArray>(mlx::core::fast::scaled_dot_product_attention(
        q.inner, k.inner, v.inner, scale, window_size, "causal", std::nullopt, sinks_cast));
}

std::unique_ptr<MlxArray> try_cuda_causal_row_products(
    const MlxArray& q, const MlxArray& k, const MlxArray& v, float scale) {
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    auto out = mlx::core::fast::try_causal_row_products(q.inner, k.inner, v.inner, scale);
    if (out) {
        return std::make_unique<MlxArray>(std::move(*out));
    }
#else
    (void)q;
    (void)k;
    (void)v;
    (void)scale;
#endif
    return nullptr;
}

// Whether upstream MLX would run a fused attention kernel (rather than its
// graph fallback) for an SDPA over these shapes. This is MLX's own verdict,
// `ScaledDotProductAttention::use_fallback`, asked over lazily built zero
// arrays of the given shapes, so nothing is evaluated and no tensor-sized
// buffer exists. It is not free: each call builds a handful of graph nodes and
// three scalar fill buffers through the allocator, which is why
// `window_sdpa.rs` memoizes the verdict per shape. The three inputs are cast
// to `result_type(q, k, v)` first, because the frontend does that before it
// consults `use_fallback`.
//
// A probe's safe answer is "no" (the caller then keeps the legacy mask
// route), so it never lets an exception reach the cxx boundary, where it would
// terminate the process: any MLX throw, and any shape MLX would reject or
// divide by (a non-positive dimension, zero KV heads), answers false.
//
// `has_arr_mask` with `do_causal` is the legacy explicit-mask arm; `do_causal`
// with a positive `window_size` is the native window arm. `has_sinks` asks
// about the same call with attention sinks (issue #3098). The answer depends
// on the device generation and NAX availability, which is why it is probed
// rather than tabulated in Rust.
bool sdpa_uses_fused_kernel(
    rust::Slice<const int32_t> q_shape,
    rust::Slice<const int32_t> k_shape,
    rust::Slice<const int32_t> v_shape,
    int32_t q_dtype,
    int32_t k_dtype,
    int32_t v_dtype,
    bool has_arr_mask,
    bool do_causal,
    int32_t window_size,
    bool has_sinks) {
#ifdef MLXCEL_BRIDGE_METAL_BACKEND
    if (!mlx::core::metal::is_available()) {
        return false;
    }
    if (q_shape.size() != 4 || k_shape.size() != 4 || v_shape.size() != 4) {
        return false;
    }
    auto all_positive = [](rust::Slice<const int32_t> s) {
        return std::all_of(s.begin(), s.end(), [](int32_t d) { return d > 0; });
    };
    if (!all_positive(q_shape) || !all_positive(k_shape) || !all_positive(v_shape)) {
        return false;
    }
    try {
        auto shape_of = [](rust::Slice<const int32_t> s) {
            return mlx::core::Shape(s.begin(), s.end());
        };
        auto q = mlx::core::zeros(shape_of(q_shape), to_dtype(q_dtype));
        auto k = mlx::core::zeros(shape_of(k_shape), to_dtype(k_dtype));
        auto v = mlx::core::zeros(shape_of(v_shape), to_dtype(v_dtype));
        auto final_type = mlx::core::result_type(q, k, v);
        if (!mlx::core::issubdtype(final_type, mlx::core::floating)) {
            return false;
        }
        q = mlx::core::astype(q, final_type);
        k = mlx::core::astype(k, final_type);
        v = mlx::core::astype(v, final_type);
        const bool has_mask = has_arr_mask || do_causal;
        auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
        return !mlx::core::fast::ScaledDotProductAttention::use_fallback(
            q,
            k,
            v,
            has_mask,
            has_arr_mask,
            do_causal,
            has_sinks,
            window_size,
            /* is_training = */ false,
            /* output_logsumexp = */ false,
            /* force_fused = */ false,
            stream);
    } catch (const std::exception&) {
        return false;
    }
#else
    (void)q_shape;
    (void)k_shape;
    (void)v_shape;
    (void)q_dtype;
    (void)k_dtype;
    (void)v_dtype;
    (void)has_arr_mask;
    (void)do_causal;
    (void)window_size;
    (void)has_sinks;
    return false;
#endif
}

bool metal_nax_available() {
#ifdef MLXCEL_BRIDGE_METAL_BACKEND
    if (!mlx::core::metal::is_available()) {
        return false;
    }
    try {
        return mlx::core::metal::is_nax_available();
    } catch (const std::exception&) {
        return false;
    }
#else
    return false;
#endif
}

}  // namespace mlx_cxx
