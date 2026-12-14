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

#include <mlx/array.h>

namespace mlxcel::turbo {

// Whether `paged_decode_split` takes this geometry on this build: CUDA only,
// head dim 256 or 512, a whole number of query heads per KV head, a bf16,
// f16 or f32 query and a 16-bit pool (of the query's dtype unless the query
// is f32) or FP8 E4M3 bytes (`uint8`).
// SM count the split launch sizes its grid by (132 when unknown).
int paged_split_sm_count();

// The FP8 ring launch a call would take for `b` rows (after env overrides and
// the kernel tactic table): heads per CTA, splits, narrow, three warps, quad.
void paged_ring_plan(int n_rep, int hq, int d, int b, int out[5]);

bool paged_decode_split_eligible(
    const mlx::core::array& q,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool);

// Single-query paged decode attention as a split-KV pass and a combine pass,
// the paged counterpart of the dense `mlxcel_sdpa_decode_split` and
// `mlxcel_sdpa_decode_combine` in the CUDA SDPA overlay. `q` is
// `[B, Hq, 1, D]`, the pools `[blocks, page_size, Hkv, D]`, and the CSR page
// table (`indices`, `indptr`, `last_page_len`, `first_page_offset`) is the
// one the v2 kernels read. Returns `[B, Hq, 1, D]` in `q`'s dtype. `scale`
// is the softmax scale (with an FP8 pool's K scale folded in, as for v2); an
// FP8 pool's V scale stays with the caller.
mlx::core::array paged_decode_split(
    const mlx::core::array& q,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array& indices,
    const mlx::core::array& indptr,
    const mlx::core::array& last_page_len,
    const mlx::core::array& first_page_offset,
    float scale);

} // namespace mlxcel::turbo
