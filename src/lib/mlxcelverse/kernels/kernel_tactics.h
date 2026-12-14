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

// Per-row-bucket launch tactics for the in-tree CUDA kernels.
//
// A launcher asks `kernel_tactic(op, geometry, rows)` for its launch
// parameter before falling back to its built-in rule. The table is filled
// from Rust (`kernel_tactic_set`): at startup from a tuning profile, and by
// `mlxcel tune --kernels` while it measures candidates. An explicitly set
// environment variable for the same knob still wins, because each launcher
// reads its env override first.
//
// `geometry` is whatever the launcher's choice depends on besides the row
// count (a head dim, a head count), so one process can hold a value for each
// attention layer type of a model. `rows` buckets up to the next power of
// two, the rounding of the Rust autotuner's `ShapeBucket`, so a value tuned
// at 64 rows serves 33 to 64.
//
// Reads are a relaxed atomic flag test when the table is empty, and a scan
// of at most `kTacticGeometries` atomics otherwise; writes happen at startup
// or from the single-threaded tuner.

#pragma once

#include <cstdint>

namespace mlxcel::tactics {

enum class Op : int {
    // Heads per block of the fused per-head norm + RoPE (1, 2, 4, 8).
    // geometry = (heads << 16) | head_dim.
    HeadNormRopeHpb = 0,
    // FP8 paged decode tensor-core ring: query heads per CTA (a divisor of
    // the GQA group, at most 8). geometry = (n_rep << 16) | head_dim.
    PagedRingGroup = 1,
    // FP8 paged decode ring: KV splits per (row, head group), 1 to 256.
    PagedRingSplits = 2,
    // FP8 paged decode ring: narrow ring (0 or 1).
    PagedRingNarrow = 3,
    // FP8 paged decode ring at head dim 256: three-warp narrow ring (0 or 1).
    PagedRingW3 = 4,
    // Fused Gemma norms: lane layout (1) or a thread per vector (0).
    // geometry = hidden width.
    GemmaNormLane = 5,
    // Affine 4-bit tensor-core matrix-vector kernel (`affine_qmv_tc` in the
    // CUDA overlay's qmm/qmv.cu): block layout as 10 * warps + steps per
    // load. geometry = ((N / 16) << 10) | (K / 128). Read at one row for
    // every row count, so the layout, and with it a row's sum, does not
    // depend on the batch. The overlay names this value (6) directly.
    AffineQmvLayout = 6,
    Count = 7,
};

constexpr int kTacticGeometries = 8;
constexpr int kTacticRowBuckets = 24;

// Bucket index of `rows`: 0 for 1 row, ceil(log2(rows)) otherwise, clamped.
int tactic_row_bucket(std::int64_t rows);

// The tuned value for (op, geometry, bucket of rows), or -1 when none is set.
int kernel_tactic(Op op, int geometry, std::int64_t rows);

// Set the value for (op, geometry, bucket of rows). Returns false when the op
// is out of range or every geometry slot of the op holds another geometry.
bool kernel_tactic_set(int op, int geometry, std::int64_t rows, int value);

// Clear every entry.
void kernel_tactic_clear();

}  // namespace mlxcel::tactics
