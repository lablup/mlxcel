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

// New file for mlxcel (no upstream MLX counterpart), lablup/mlxcel#4390.
//
// [mlxcel] Shared kernel entry points for routed NVFP4 MoE experts on exact
// SM100a, SM103a, SM110a, SM120a and SM121a images: FP4 activation
// quantization into an expert-ordered padded layout, an NVFP4 x NVFP4
// grouped GEMM with one alpha per group, and the activation + FP4
// quantization between the two GEMMs. The MLX op that chains them lives in
// fused_moe.cpp.
//
// Conventions, as the other kernel entry points of this directory
// (mlxcel_nvfp4_w4a4_gemm): the caller allocates every array, the stream is
// the encoder's, nothing is read back to the host, and a shape a function
// cannot take returns false without writing anything.
//
// Layouts:
// - Weights: uint32 [E, N, Kdim/8] (eight e2m1 values per word) and uint8
//   e4m3 block scales [E, N, Kdim/16], one per 16 values.
// - Activations (GEMM operand A): expert e's rows start at grp_row_off[e], a
//   multiple of kMoeRowPad, so every expert begins on a 128-row block-scale
//   tile. Rows of a range past the expert's count are never read.
// - GEMM output: compact, in sorted pair order, expert e's rows at
//   grp_out_off[e], no padding.
// - Activation buffers are sized with mlxcel_moe_padded_rows_bound(P, E), so
//   their size depends only on (T, K, E), never on the routing.

#pragma once

#include "mlx/array.h"
#include "mlx/stream.h"

#include <cstdint>

namespace mlx::core {

namespace cu {
class CommandEncoder;
}

// Alignment of each expert's activation row range.
constexpr int kMoeRowPad = 128;

enum MoeActivation : int { kMoeGeGluTanh = 0, kMoeSwiGlu = 1 };

// Host-only pure functions (no device needed), all sizes in int64.

// Whether this build carries at least one supported SM1xx grouped kernel.
bool mlxcel_moe_sm1xx_compiled();

// Upper bound of the padded activation rows for P routed pairs over E
// experts: 128 * ceil((P + 127 * min(P, E)) / 128).
int64_t mlxcel_moe_padded_rows_bound(int64_t P, int E);

// Bytes of an activation block-scale buffer of `rows` rows and inner
// dimension `Kdim` in the 128 x 4 tiled layout.
int64_t mlxcel_moe_sm1xx_sf_bytes(int64_t rows, int Kdim);

// Bytes of the `workspace` array mlxcel_moe_sm1xx_grouped_gemm needs for
// `groups` groups: the device group table and the matching device GEMM's own
// workspace.
int64_t mlxcel_moe_sm1xx_gemm_workspace_bytes(
    int groups,
    cu::CommandEncoder& encoder);

// Number of grouped-GEMM tactics for a compute-capability major; tactic 0 is
// the default. SM100/103/110 share one CUTLASS configuration, while
// SM120/121 retain cooperative and ping-pong variants.
int mlxcel_moe_sm1xx_num_tactics(int cc_major);

// Weight block scales [E, N, Kdim/16] uint8 into the SM1xx tiled layout, one
// tile set per expert (rows padded to 128, k groups to 4, padding zero).
// The caller caches the result.
array mlxcel_moe_sm1xx_tile_weight_sf(
    const array& scales,
    cu::CommandEncoder& encoder,
    const Stream& s);

// Gather + FP4 quantization with the static input scale. Pair p of the
// sorted order reads token row pair_token[p] and lands on padded row
// pair_slot[p]; every other padded row is left unwritten.
bool mlxcel_moe_sm1xx_expand_quant(
    const array& x, // [T, H] bf16 | f16
    const array& pair_token, // [P] int32
    const array& pair_slot, // [P] int32
    const array& input_scale, // [1] f32, > 0, finite
    array& aq, // [P_pad, H/8] uint32
    array& aq_sf, // sf_bytes(P_pad, H)
    int T,
    int P,
    int64_t P_pad,
    int H,
    cu::CommandEncoder& encoder);

// One weight set of a grouped GEMM: group e multiplies expert e's
// activation rows by w[e] and scales the product by alpha[e].
struct MoeWeightSet {
  const array* w; // [E, N, Kdim/8] uint32
  const array* w_sf_tiled; // mlxcel_moe_sm1xx_tile_weight_sf of the scales
  const array* alpha; // [E] f32, on the device
  array* out; // [P, N] compact, dtype out_dtype
};

// Grouped GEMM over n_sets * E groups (n_sets = 2: gate and up in one
// launch; 1: down). bf16 or f32 output.
bool mlxcel_moe_sm1xx_grouped_gemm(
    const array& aq, // padded activations
    const array& aq_sf,
    const array& grp_rows, // [E] int32: n_e
    const array& grp_row_off, // [E] int32: first row in aq, multiple of 128
    const array& grp_out_off, // [E] int32: first row in out (prefix sum of n_e)
    const MoeWeightSet* sets,
    int n_sets,
    int E,
    int N,
    int Kdim,
    Dtype out_dtype, // bfloat16 or float32
    int tactic,
    array& workspace, // mlxcel_moe_sm1xx_gemm_workspace_bytes(n_sets * E)
    cu::CommandEncoder& encoder);

// activation(gate) * up rounded to the input dtype, then FP4 quantization
// with the static input scale: reads the compact batch, writes the padded
// one (pair p to row pair_slot[p]); padding rows are left unwritten.
bool mlxcel_moe_sm1xx_act_quant(
    const array& gate, // [P, I] bf16, compact
    const array& up, // [P, I] bf16, compact
    const array& pair_slot, // [P] int32
    const array& input_scale, // [1] f32
    int activation, // MoeActivation
    array& hq, // [P_pad, I/8] uint32
    array& hq_sf, // sf_bytes(P_pad, I)
    int P,
    int64_t P_pad,
    int I,
    cu::CommandEncoder& encoder);

} // namespace mlx::core
