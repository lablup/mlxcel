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

// Fused NVFP4 MoE experts for CUDA compute capability 12.x (lablup/mlxcel#4390).
//
// One MLX op runs a whole routed-experts block: route map, static-scale FP4
// activation quantization, the gate and up grouped GEMMs (2E groups, each
// with its own alpha), GeGLU or SwiGLU fused into the down projection's
// quantization, the down grouped GEMM, and the unsort + top-k weighted sum in
// f32. The kernels live in fused_moe_sm120.cu (entry points in
// fused_moe_sm120.h) and fused_moe_route.cu.
//
// The op reads no environment variable; the opt-in flag is read in Rust.

#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

#include <stdexcept>

namespace mlx::core {

// True when this build carries the SM12x kernels and the default GPU is a
// compute capability 12.x device.
MLX_API bool mlxcel_fused_moe_nvfp4_available() {
  return false;
}

// Inputs (T token rows, K top-k, E experts, H hidden, I expert width):
//   x [T, H] bf16|f16; topk_ids [T, K] uint32|int32; topk_weights [T, K]
//   with x's dtype or f32; w_gate, w_up [E, I, H/8] uint32 with e4m3 block
//   scales [E, I, H/16] uint8; w_down [E, H, I/8] uint32 with scales
//   [E, H, I/16] uint8; gs_gate, gs_up, gs_down [E] f32 (weight_scale_2);
//   in13, in2 [1] f32 (per-layer static input scales, finite and > 0);
//   activation is a MoeActivation (0 GeGLU-tanh, 1 SwiGLU).
// Output [T, H] with x's dtype. Throws std::invalid_argument on a shape,
// dtype or range mismatch and std::runtime_error when the build or the
// device cannot run it.
MLX_API array mlxcel_fused_moe_nvfp4(
    const array& x,
    const array& topk_ids,
    const array& topk_weights,
    const array& w_gate,
    const array& w_gate_scales,
    const array& w_up,
    const array& w_up_scales,
    const array& w_down,
    const array& w_down_scales,
    const array& gs_gate,
    const array& gs_up,
    const array& gs_down,
    const array& in13,
    const array& in2,
    int activation,
    StreamOrDevice s) {
  (void)x; (void)topk_ids; (void)topk_weights; (void)w_gate; (void)w_gate_scales;
  (void)w_up; (void)w_up_scales; (void)w_down; (void)w_down_scales; (void)gs_gate;
  (void)gs_up; (void)gs_down; (void)in13; (void)in2; (void)activation; (void)s;
  throw std::runtime_error("[mlxcel_fused_moe_nvfp4] not implemented yet");
}

} // namespace mlx::core
