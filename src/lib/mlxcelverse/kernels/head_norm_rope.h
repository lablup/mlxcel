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

// Per-head RMSNorm plus RoPE for batched single-token decode (CUDA and wave32 HIP). See
// head_norm_rope.cpp.

#pragma once

#include <mlx/array.h>

#include <vector>

namespace mlxcel::turbo {

bool head_norm_rope_available();

// q: [B, 1, Hq * D], k and v: [B, 1, Hk * D] (column slices of one fused
// projection are fine; only the last axis has to be dense). Returns
// {q_out [B, Hq, 1, D], k_out [B, Hk, 1, D], v_out [B, Hk, 1, D]} with
//   q_out = rope(rms_norm(q, q_w, eps))
//   k_out = rope(rms_norm(k, k_w, eps))
//   v_out = rms_norm(v, eps_v)               (no weight, no rotation)
// RoPE is the non-traditional `fast::rope` at position `offsets[b]` (int32
// [B]) times `scale`, over the first `rope_dims` channels, with base `base`,
// or with `freqs` (float32 [D / 2]) when `use_freqs` is set, in which case
// `rope_dims` must be D. Returns an empty vector when not eligible.
//
// `padded` (a prefill chunk, L > 1, on CUDA): every output is written into a
// buffer of the rows a prefill attention call pads L to
// (`mlxcel_sdpa_prefill_rows`), keys and values zero past L, and the result
// is {q, k, v, q_buf, k_buf, v_buf}: the leading-L slices, then the three
// whole buffers. A causal attention call over the buffers gives the first L
// output rows exactly (no real query reaches a padding key) and needs no
// padding copies. Empty when L is already a whole bucket or not eligible.
std::vector<mlx::core::array> head_norm_rope_batched(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    const mlx::core::array& q_w,
    const mlx::core::array& k_w,
    float eps,
    float eps_v,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dims,
    float base,
    float scale,
    const mlx::core::array& offsets,
    const mlx::core::array& freqs,
    bool use_freqs,
    bool v_norm,
    bool padded = false);

// The pool write of a decode step's keys and values with the key/value
// launch above folded in (Gemma 4 sm_100 report, Step 97). `k_rows` and
// `v_rows` must be `[B, 1, Hk, D]` transposes of that launch's two outputs at
// L = 1, and `dst_k` / `dst_v` FP8 E4M3 byte slabs: the launch's arithmetic
// then runs in one kernel that writes source row pairs[j][0] at slab token
// row pairs[j][1], as `inplace_scatter_rows` would, the same bytes, sharing
// the slabs' buffers. Returns {new dst_k, new dst_v}, or an empty vector when
// the sources are anything else (the caller then scatters them).
// `MLXCEL_KV_NORM_SCATTER=0` always returns empty.
std::vector<mlx::core::array> kv_norm_rope_scatter(
    const mlx::core::array& dst_k,
    const mlx::core::array& dst_v,
    const mlx::core::array& k_rows,
    const mlx::core::array& v_rows,
    const mlx::core::array& pairs);

} // namespace mlxcel::turbo
