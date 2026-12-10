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

// In-place indexed KV row write for a batched decode step (issue #3665).
//
// The per-row paged write takes one `inplace_slice_write` (#1959) per sequence,
// side and layer, so a decode step at batch B issues 2 * B copy launches per
// pooled layer. `inplace_scatter_rows` writes all of them in one launch:
// `dst`, addressed as a flat run of rows the size of one leading-axis row of
// `src`, receives `src` row `pairs[j, 0]` at row `pairs[j, 1]` for every `j`,
// sharing `dst`'s buffer instead of copying it. The destination rows are not
// bounds-checked on the device; the caller computes them from the pool's own
// row map.
//
// The soundness argument is `inplace_slice_write`'s, row by row: every written
// row must belong to a block the caller holds exclusively and already owned
// before the step, so no other reader depends on its old contents. The caller
// (`PagedBlockPool::write_decode_rows`) applies that test per row and sends
// the rows that fail it through the per-row write instead.
//
// A `uint8` `dst` (an FP8 E4M3 slab) also takes a bf16, f16 or f32 `src`,
// encoded element by element exactly as MLX's `to_fp8` encodes it.
//
// `dst` must be row-contiguous; `src` is copied to a row-contiguous layout
// first when it is not. `pairs` is an int32 `[n, 2]` array of (source row,
// destination row). CUDA only: there is no Metal or ROCm port, and the caller
// gates on `mlxcel_core::memory::batched_decode_launches`.

#include <mlx/array.h>

namespace mlxcel::turbo {

// Whether this build has the CUDA port.
bool inplace_scatter_rows_available();

mlx::core::array inplace_scatter_rows(
    const mlx::core::array& dst,
    const mlx::core::array& src,
    const mlx::core::array& pairs);

// `inplace_scatter_rows` as a functional op: the output shares dst's buffer
// only when MLX may donate it (no other array holds dst), as `slice_update`
// does, and is a copy of dst with the rows written otherwise. Rows that are
// fresh or recycled can take it, unlike the in-place form (Gemma 4 sm_100
// report, Step 82).
mlx::core::array scatter_rows(
    const mlx::core::array& dst,
    const mlx::core::array& src,
    const mlx::core::array& pairs);

} // namespace mlxcel::turbo
