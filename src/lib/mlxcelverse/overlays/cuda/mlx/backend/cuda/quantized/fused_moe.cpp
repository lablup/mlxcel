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

// Fused NVFP4 MoE experts for exact CUDA SM100/103/110/120/121 targets
// (lablup/mlxcel#4390, lablup/mlxcel#4542).
//
// One MLX op runs a whole routed-experts block:
//   1. route map: per-expert counts and offsets, sorted pair -> token row and
//      padded activation row, original pair -> sorted index (fused_moe_route.cu)
//   2. expand + static-scale FP4 quantization of x with in13
//   3. gate and up grouped GEMM, 2E groups, alpha = in13 * gs_{gate,up}[e]
//   4. GeGLU-tanh or SwiGLU + FP4 quantization with in2
//   5. down grouped GEMM, E groups, alpha = in2 * gs_down[e], f32 out
//   6. unsort + top-k weighted sum, added in f32 and rounded once
// Steps 2 to 5 are the kernels of fused_moe_sm120.cu. Nothing is read back to
// the host and every buffer size depends only on (T, K, E, H, I), so the op
// runs inside a captured CUDA graph.
//
// The op reads no environment variable; the opt-in flag is read in Rust.

#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/quantized/fp4_capability.h"
#include "mlx/backend/cuda/quantized/fp4_trace.h"
#include "mlx/backend/cuda/quantized/fused_moe_sm120.h"
#include "mlx/backend/cuda/quantized/quantized_utils.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

#include <nvtx3/nvtx3.hpp>

#include <climits>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace mlx::core {

// Defined in fused_moe_route.cu.
int mlxcel_moe_route_blocks(int P);
void mlxcel_moe_route_map(
    const array& ids,
    int P,
    int K,
    int E,
    int64_t padded_rows,
    array& blk,
    array& grp_rows,
    array& grp_row_off,
    array& grp_out_off,
    array& pair_token,
    array& pair_slot,
    array& pair_pos,
    array& err,
    cu::CommandEncoder& encoder);
void mlxcel_moe_unsort_sum(
    const array& y,
    const array& weights,
    const array& pair_pos,
    array& out,
    int T,
    int K,
    int H,
    cu::CommandEncoder& encoder);

namespace {

constexpr const char* kOp = "[mlxcel_fused_moe_nvfp4] ";
constexpr int kMaxExperts = 1024;

[[noreturn]] void reject(const std::string& what) {
  throw std::invalid_argument(std::string(kOp) + "invalid input: " + what);
}

// Every buffer the op allocates is sized from these; all of them, and every
// index the kernels form in int, must fit in int32.
struct MoeSizes {
  int64_t T, K, E, H, I, P, P_pad;
};

MoeSizes check_sizes(int64_t T, int64_t K, int64_t E, int64_t H, int64_t I) {
  if (T < 1 || K < 1) {
    reject("T and K must be at least 1");
  }
  if (E < 1 || E > kMaxExperts) {
    reject("expert count must be in [1, 1024]");
  }
  // The quantize and GEMM entry points take multiples of 64 only. Refusing
  // here lets the caller fall back; a refusal in eval_gpu would throw instead.
  if (H < 64 || H % 64 != 0 || I < 64 || I % 64 != 0) {
    reject("hidden and expert widths must be positive multiples of 64");
  }
  MoeSizes z{T, K, E, H, I, 0, 0};
  z.P = T * K;
  if (T > INT32_MAX || K > INT32_MAX || z.P > INT32_MAX) {
    reject("T * K overflows int32");
  }
  z.P_pad = mlxcel_moe_padded_rows_bound(z.P, static_cast<int>(E));
  const int64_t route_blocks = mlxcel_moe_route_blocks(static_cast<int>(z.P));
  if (route_blocks * E > INT32_MAX || z.P_pad > INT32_MAX || z.P_pad * (H / 8) > INT32_MAX ||
      z.P * H > INT32_MAX || T * H > INT32_MAX) {
    reject("buffer sizes overflow int32");
  }
  return z;
}

void check_weight(const array& w, const array& sc, int64_t E, int64_t N, int64_t Kd, const char* name) {
  if (w.dtype() != uint32 || w.ndim() != 3 || w.shape(0) != E || w.shape(1) != N ||
      int64_t(w.shape(2)) * 8 != Kd) {
    reject(std::string(name) + " must be uint32 [E, N, K/8]");
  }
  if (sc.dtype() != uint8 || sc.ndim() != 3 || sc.shape(0) != E || sc.shape(1) != N ||
      int64_t(sc.shape(2)) * 16 != Kd) {
    reject(std::string(name) + " scales must be uint8 [E, N, K/16]");
  }
}

void check_vector(const array& a, int64_t n, const char* name) {
  if (a.dtype() != float32 || a.size() != static_cast<size_t>(n) || a.ndim() > 1) {
    reject(std::string(name) + " must be float32 with " + std::to_string(n) + " elements");
  }
}

// A weight's block scales in the SM120 tile layout, built on first use and
// kept for the life of the process. The entry holds the source scales array,
// so its buffer (the key) cannot be freed and reused while the entry exists.
array cached_tile_weight_sf(const array& scales, cu::CommandEncoder& encoder, const Stream& s) {
  struct Key {
    int device;
    const void* buffer;
    cu::Fp4KernelVariant variant;

    bool operator==(const Key& other) const {
      return device == other.device && buffer == other.buffer &&
          variant == other.variant;
    }
  };
  struct KeyHash {
    size_t operator()(const Key& key) const noexcept {
      size_t hash = std::hash<int>{}(key.device);
      hash ^= std::hash<const void*>{}(key.buffer) + 0x9e3779b9 +
          (hash << 6) + (hash >> 2);
      hash ^= std::hash<uint8_t>{}(static_cast<uint8_t>(key.variant)) +
          0x9e3779b9 + (hash << 6) + (hash >> 2);
      return hash;
    }
  };
  static std::mutex mu;
  static std::unordered_map<Key, std::pair<array, array>, KeyHash> cache;
  const Key key{
      encoder.device().cuda_device(),
      scales.buffer().ptr(),
      cu::Fp4KernelVariant::NvGroupedMoe};
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end() && it->second.first.shape() == scales.shape()) {
      return it->second.second;
    }
  }
  array tiled = mlxcel_moe_sm1xx_tile_weight_sf(scales, encoder, s);
  std::lock_guard<std::mutex> lock(mu);
  cache.insert_or_assign(key, std::make_pair(scales, tiled));
  return tiled;
}

// Input order: x, topk_ids, topk_weights, w_gate, s_gate, w_up, s_up, w_down,
// s_down, alpha_gate, alpha_up, alpha_down, in13, in2.
class MlxcelFusedMoe : public UnaryPrimitive {
 public:
  MlxcelFusedMoe(Stream stream, int activation) : UnaryPrimitive(stream), activation_(activation) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error(std::string(kOp) + "CUDA only");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    nvtx3::scoped_range r("MlxcelFusedMoe::eval_gpu");
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);
    if (!cu::fp4_kernel_available(
            cu::Fp4KernelVariant::NvGroupedMoe, encoder.device())) {
      throw std::runtime_error(
          std::string(kOp) + "no compatible compiled kernel for device");
    }
    array x = ensure_row_contiguous(inputs[0], encoder, s);
    array ids = ensure_row_contiguous(inputs[1], encoder, s);
    array weights = ensure_row_contiguous(inputs[2], encoder, s);
    const array& w_gate = inputs[3];
    const array& w_up = inputs[5];
    const array& w_down = inputs[7];
    const int T = x.shape(0);
    const int H = x.shape(1);
    const int K = ids.shape(1);
    const int E = w_gate.shape(0);
    const int I = w_gate.shape(1);
    const MoeSizes z = check_sizes(T, K, E, H, I);
    const int P = static_cast<int>(z.P);

    auto alloc = [&](Shape shape, Dtype dt) {
      int64_t n = 1;
      for (auto d : shape) {
        n *= d;
      }
      array a(cu::malloc_async(n * size_of(dt), encoder), std::move(shape), dt);
      encoder.add_temporary(a);
      return a;
    };
    auto alloc_bytes = [&](int64_t bytes) {
      return alloc({static_cast<int>(bytes)}, uint8);
    };

    // 1. Route map.
    array blk = alloc({mlxcel_moe_route_blocks(P), E}, int32);
    array grp_rows = alloc({E}, int32);
    array grp_row_off = alloc({E}, int32);
    array grp_out_off = alloc({E}, int32);
    array pair_token = alloc({P}, int32);
    array pair_slot = alloc({P}, int32);
    array pair_pos = alloc({P}, int32);
    array err = alloc({1}, int32);
    mlxcel_moe_route_map(
        ids, P, K, E, z.P_pad, blk, grp_rows, grp_row_off, grp_out_off, pair_token, pair_slot,
        pair_pos, err, encoder);

    // 2. Expand + quantize x.
    array aq = alloc({static_cast<int>(z.P_pad), H / 8}, uint32);
    array aq_sf = alloc_bytes(mlxcel_moe_sm1xx_sf_bytes(z.P_pad, H));
    if (!mlxcel_moe_sm1xx_expand_quant(
            x, pair_token, pair_slot, inputs[12], aq, aq_sf, T, P, z.P_pad, H, encoder)) {
      throw std::runtime_error(std::string(kOp) + "expand + quantize rejected the shape");
    }

    // 3. Gate and up, 2E groups over the same activation rows.
    array gate = alloc({P, I}, bfloat16);
    array up = alloc({P, I}, bfloat16);
    array sf_gate = cached_tile_weight_sf(inputs[4], encoder, s);
    array sf_up = cached_tile_weight_sf(inputs[6], encoder, s);
    array sf_down = cached_tile_weight_sf(inputs[8], encoder, s);
    const int tactic = 0;
    {
      array ws = alloc_bytes(
          std::max<int64_t>(1, mlxcel_moe_sm1xx_gemm_workspace_bytes(2 * E, encoder)));
      MoeWeightSet sets[2] = {
          {&w_gate, &sf_gate, &inputs[9], &gate},
          {&w_up, &sf_up, &inputs[10], &up},
      };
      if (!mlxcel_moe_sm1xx_grouped_gemm(
              aq, aq_sf, grp_rows, grp_row_off, grp_out_off, sets, 2, E, I, H, bfloat16, tactic,
              ws, encoder)) {
        throw std::runtime_error(std::string(kOp) + "gate/up grouped GEMM rejected the shape");
      }
    }

    // 4. Activation + quantize.
    array hq = alloc({static_cast<int>(z.P_pad), I / 8}, uint32);
    array hq_sf = alloc_bytes(mlxcel_moe_sm1xx_sf_bytes(z.P_pad, I));
    if (!mlxcel_moe_sm1xx_act_quant(
            gate, up, pair_slot, inputs[13], activation_, hq, hq_sf, P, z.P_pad, I, encoder)) {
      throw std::runtime_error(std::string(kOp) + "activation + quantize rejected the shape");
    }

    // 5. Down, f32 out.
    array y = alloc({P, H}, float32);
    {
      array ws = alloc_bytes(
          std::max<int64_t>(1, mlxcel_moe_sm1xx_gemm_workspace_bytes(E, encoder)));
      MoeWeightSet set{&w_down, &sf_down, &inputs[11], &y};
      if (!mlxcel_moe_sm1xx_grouped_gemm(
              hq, hq_sf, grp_rows, grp_row_off, grp_out_off, &set, 1, E, H, I, float32, tactic, ws,
              encoder)) {
        throw std::runtime_error(std::string(kOp) + "down grouped GEMM rejected the shape");
      }
    }

    // 6. Unsort + weighted sum.
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    mlxcel_moe_unsort_sum(y, weights, pair_pos, out, T, K, H, encoder);
    if (fp4_trace::enabled()) {
      fp4_trace::execution_once(
          fp4_trace::kFusedMoeNvfp4,
          "nvfp4",
          "routed_moe",
          E,
          T,
          H,
          I,
          encoder.device().compute_capability_major(),
          encoder.device().compute_capability_minor(),
          encoder.device().compute_capability_major() <= 11
              ? "fused_moe_sm100_kernel"
              : "fused_moe_sm12x",
          "w4a4",
          nullptr);
    }
  }

  const char* name() const override {
    return "MlxcelFusedMoe";
  }

  bool is_equivalent(const Primitive& other) const override {
    return activation_ == static_cast<const MlxcelFusedMoe&>(other).activation_;
  }

 private:
  int activation_;
};

} // namespace

// True when this build carries a routed NVFP4 kernel matching the current
// exact SM100a/SM103a/SM110a/SM120a/SM121a device image.
MLX_API bool mlxcel_fused_moe_nvfp4_available() {
  auto s = to_stream({});
  return s.device.type == Device::gpu && mlxcel_moe_sm1xx_compiled() &&
      cu::fp4_kernel_available(
          cu::Fp4KernelVariant::NvGroupedMoe, cu::device(s.device));
}

// Inputs (T token rows, K top-k, E experts, H hidden, I expert width):
//   x [T, H] bf16|f16; topk_ids [T, K] uint32|int32; topk_weights [T, K]
//   with x's dtype or f32; w_gate, w_up [E, I, H/8] uint32 with e4m3 block
//   scales [E, I, H/16] uint8; w_down [E, H, I/8] uint32 with scales
//   [E, H, I/16] uint8; gs_gate, gs_up, gs_down [E] f32 (weight_scale_2);
//   in13, in2 [1] f32 (per-layer static input scales); activation is a
//   MoeActivation (0 GeGLU-tanh, 1 SwiGLU).
// Output [T, H] with x's dtype. Throws std::invalid_argument on a shape,
// dtype or range mismatch, checked first, and std::runtime_error when the
// build or the device cannot run it. in13 and in2 must be finite and > 0;
// reading them here would sync the stream, so the caller checks them at load.
// A top-k id outside [0, E) drops that pair from the sum.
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
    StreamOrDevice s_) {
  if (x.ndim() != 2 || (x.dtype() != bfloat16 && x.dtype() != float16)) {
    reject("x must be bf16 or f16 [T, H]");
  }
  if (w_gate.ndim() != 3) {
    reject("w_gate must be [E, I, H/8]");
  }
  const int64_t T = x.shape(0);
  const int64_t H = x.shape(1);
  const int64_t E = w_gate.shape(0);
  const int64_t I = w_gate.shape(1);
  if (topk_ids.ndim() != 2 || topk_ids.shape(0) != T ||
      (topk_ids.dtype() != uint32 && topk_ids.dtype() != int32)) {
    reject("topk_ids must be uint32 or int32 [T, K]");
  }
  const int64_t K = topk_ids.shape(1);
  check_sizes(T, K, E, H, I);
  if (topk_weights.shape() != topk_ids.shape() ||
      (topk_weights.dtype() != x.dtype() && topk_weights.dtype() != float32)) {
    reject("topk_weights must be [T, K] with x's dtype or float32");
  }
  check_weight(w_gate, w_gate_scales, E, I, H, "w_gate");
  check_weight(w_up, w_up_scales, E, I, H, "w_up");
  check_weight(w_down, w_down_scales, E, H, I, "w_down");
  check_vector(gs_gate, E, "gs_gate");
  check_vector(gs_up, E, "gs_up");
  check_vector(gs_down, E, "gs_down");
  check_vector(in13, 1, "in13");
  check_vector(in2, 1, "in2");
  if (activation != kMoeGeGluTanh && activation != kMoeSwiGlu) {
    reject("activation must be 0 (GeGLU-tanh) or 1 (SwiGLU)");
  }
  if (!mlxcel_moe_sm1xx_compiled()) {
    throw std::runtime_error(
        std::string(kOp) + "this build has no compatible SM1xx grouped kernels");
  }
  auto s = to_stream(s_);
  if (s.device.type != Device::gpu ||
      !cu::fp4_kernel_available(
          cu::Fp4KernelVariant::NvGroupedMoe, cu::device(s.device))) {
    throw std::runtime_error(
        std::string(kOp) + "no compatible compiled kernel for GPU stream");
  }
  auto v1 = [&](const array& a) { return reshape(a, {1}, s); };
  auto vE = [&](const array& a) { return reshape(a, {static_cast<int>(E)}, s); };
  array a13 = v1(in13);
  array a2 = v1(in2);
  return array(
      x.shape(),
      x.dtype(),
      std::make_shared<MlxcelFusedMoe>(s, activation),
      {x, topk_ids, topk_weights, w_gate, w_gate_scales, w_up, w_up_scales, w_down, w_down_scales,
       multiply(vE(gs_gate), a13, s), multiply(vE(gs_up), a13, s), multiply(vE(gs_down), a2, s),
       a13, a2});
}

} // namespace mlx::core
