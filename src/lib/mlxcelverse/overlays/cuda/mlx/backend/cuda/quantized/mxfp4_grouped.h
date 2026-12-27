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

// Device entry points for sorted MXFP4 expert projections. The caller owns
// every allocation; no function reads routing metadata back to the host.

#pragma once

#include "mlx/array.h"
#include "mlx/stream.h"

#include <cstdint>

namespace mlx::core {

namespace cu {
class CommandEncoder;
}

// Upper bound for the sum of per-expert row counts rounded to 128.
int64_t mlxcel_mxfp4_grouped_padded_rows(int64_t pairs, int experts);

// Whether this translation unit contains an MX block-scaled grouped GEMM for
// at least one exact Blackwell target.
bool mlxcel_mxfp4_grouped_compiled();

// Build rows[e], padded_row_offsets[e] and compact_output_offsets[e] from a
// sorted expert-id vector. Empty experts retain zero rows.
void mlxcel_mxfp4_grouped_layout(
    const array& sorted_ids,
    array& rows,
    array& padded_row_offsets,
    array& compact_output_offsets,
    int pairs,
    int experts,
    cu::CommandEncoder& encoder);

// Quantize sorted activation rows into the padded per-expert layout. Packed
// values are E2M1 and scales are group-32 UE8M0 in CUTLASS's tiled layout.
bool mlxcel_mxfp4_grouped_quantize(
    const array& x,
    const array& sorted_ids,
    const array& padded_row_offsets,
    const array& compact_output_offsets,
    array& packed,
    array& tiled_scales,
    int pairs,
    int64_t padded_rows,
    int reduction_features,
    cu::CommandEncoder& encoder);

// Convert [E, N, K/32] linear scales to one independently padded/tiled scale
// plane per expert. The result is cached by the caller.
array mlxcel_mxfp4_grouped_tile_weight_scales(
    const array& scales,
    cu::CommandEncoder& encoder,
    const Stream& stream);

// Run one device-described group per expert. The compact output preserves the
// sorted row order, including repeated ids and empty expert groups.
bool mlxcel_mxfp4_grouped_gemm(
    const array& packed_x,
    const array& tiled_x_scales,
    const array& weight,
    const array& tiled_weight_scales,
    const array& rows,
    const array& padded_row_offsets,
    const array& compact_output_offsets,
    array& out,
    int experts,
    int output_features,
    int reduction_features,
    array& workspace,
    cu::CommandEncoder& encoder);

int64_t mlxcel_mxfp4_grouped_workspace_bytes(int experts, int device);

} // namespace mlx::core
