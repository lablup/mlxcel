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

// Small-top-k filtered sampling (CUDA and wave32 HIP).
//
// A draw with `2 <= top_k <= 64` needs the row's k largest logits and the
// row's softmax normalizer, nothing else: top-p and min-p are then decided
// among those k candidates against the full distribution. Two launches:
//
// 1. One CTA per 2048- or 4096-entry slice of each row scales its slice by
//    `1 / temperature`, sorts it in shared memory and writes its 64 largest
//    entries plus the slice's max and `sum(exp(x - max))`.
// 2. One CTA per row sorts the slices' candidates, combines the slice
//    normalizers into the row's, keeps the first `top_k` candidates, then
//    those whose preceding cumulative probability is below `top_p` and whose
//    probability is at least `min_p` times the largest, and draws one of them
//    in proportion to its probability with one Philox uniform.
//
// The support is the joint one: top-k, top-p and min-p are each tested on the
// untruncated distribution and a token must pass all three, which is
// FlashInfer's `top_k_top_p_sampling_from_probs(filter_apply_order="joint")`
// that SGLang serves with, and the rejection kernel's (`sampling_rejection.h`).
// The stock chain renormalises over the top-k set before applying top-p, so
// with both active its support can be smaller. Ties at the k-th place go to
// the lower token id.
//
// The key is drawn like the other samplers': `sample_key_override()` when a
// decode-graph step staged one, else MLX's default key sequence.
//
// Used by: `cpp/mlx_cxx_bridge.cpp` (`fused_sample`).

#include <mlx/array.h>

namespace mlxcel::turbo {

// Largest `top_k` the kernel serves.
constexpr int TOPK_SAMPLE_MAX_K = 64;

// True when the kernel can run: a GPU default device on a backend with a port
// (CUDA or wave32 HIP with sufficient LDS and workgroup capacity).
bool topk_sample_supported();

// True when `logits` is 2-D `[B, V]` with `B > 0`, `0 < V <= 262144`, in
// float32 / float16 / bfloat16.
bool topk_sample_accepts(const mlx::core::array& logits);

// One token id per row from the joint top-k / top-p / min-p support of
// `softmax(logits / temperature)`. Requires `temperature > 0` and
// `2 <= top_k <= TOPK_SAMPLE_MAX_K`. Returns `[B]` uint32.
mlx::core::array topk_sample(
    const mlx::core::array& logits,
    float temperature,
    int top_k,
    float top_p,
    float min_p);

} // namespace mlxcel::turbo
