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

// Route map and unsort + weighted sum for the fused NVFP4 MoE op
// (fused_moe.cpp, lablup/mlxcel#4390). Neither kernel reads anything back to
// the host and both launch with dimensions fixed by (T, K, E, H), so a
// captured CUDA graph replays them unchanged.

#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/device/utils.cuh"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/dtype_utils.h"

#include <cstdint>

namespace mlx::core {

namespace cu {

constexpr int kMoeRouteThreads = 1024;
constexpr int kMoeRouteChunk = 4096;
constexpr int kMoeRoutePad = 128;

template <typename Id>
__device__ __forceinline__ int moe_route_expert(Id raw, int E) {
  // Read as signed 64-bit so a uint32 id past INT32_MAX and a negative int32
  // id both land outside [0, E).
  const int64_t v = static_cast<int64_t>(raw);
  return (v >= 0 && v < E) ? static_cast<int>(v) : -1;
}

// One block. Thread e owns expert e: it counts its pairs in a first pass,
// then, after a block-wide prefix sum, writes them in pair order in a second
// pass. Pair order within an expert is therefore stable and the map is the
// same on every run. A pair whose id is outside [0, E) joins no group: it
// gets pos -1, its weight is dropped in the sum, and err[0] is set to 1.
//
// Outputs, with q the sorted (compact) pair index:
//   grp_rows[e]      pairs routed to e
//   grp_row_off[e]   first padded activation row of e (multiple of 128)
//   grp_out_off[e]   first compact output row of e
//   pair_token[q]    token row of sorted pair q
//   pair_slot[q]     padded activation row of sorted pair q
//   pair_pos[p]      sorted index of original pair p = t * K + k, or -1
// Sorted slots past the number of valid pairs point at token 0 and at the
// last padded row, which no group reads; their outputs are never summed.
template <typename Id>
__global__ void mlxcel_moe_route_map(
    const Id* __restrict__ ids,
    int P,
    int K,
    int E,
    int64_t padded_rows,
    int32_t* __restrict__ grp_rows,
    int32_t* __restrict__ grp_row_off,
    int32_t* __restrict__ grp_out_off,
    int32_t* __restrict__ pair_token,
    int32_t* __restrict__ pair_slot,
    int32_t* __restrict__ pair_pos,
    int32_t* __restrict__ err) {
  __shared__ int16_t chunk[kMoeRouteChunk];
  __shared__ int32_t count[kMoeRouteThreads];
  __shared__ int32_t out_off[kMoeRouteThreads];
  __shared__ int32_t row_off[kMoeRouteThreads];
  __shared__ int32_t valid;
  const int e = threadIdx.x;

  int n = 0;
  int bad = 0;
  for (int base = 0; base < P; base += kMoeRouteChunk) {
    const int len = min(kMoeRouteChunk, P - base);
    for (int j = threadIdx.x; j < len; j += blockDim.x) {
      const int x = moe_route_expert(ids[base + j], E);
      chunk[j] = static_cast<int16_t>(x);
      bad |= (x < 0);
    }
    __syncthreads();
    if (e < E) {
      for (int j = 0; j < len; ++j) {
        n += (chunk[j] == e);
      }
    }
    __syncthreads();
  }
  const int any_bad = __syncthreads_or(bad);
  if (threadIdx.x == 0) {
    err[0] = any_bad ? 1 : 0;
  }
  count[e] = n;
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t o = 0;
    int32_t r = 0;
    for (int i = 0; i < E; ++i) {
      out_off[i] = o;
      row_off[i] = r;
      o += count[i];
      r += (count[i] + kMoeRoutePad - 1) / kMoeRoutePad * kMoeRoutePad;
    }
    valid = o;
  }
  __syncthreads();
  if (e < E) {
    grp_rows[e] = n;
    grp_row_off[e] = row_off[e];
    grp_out_off[e] = out_off[e];
  }
  // Unused sorted slots first, so the second pass can overwrite nothing.
  for (int q = valid + threadIdx.x; q < P; q += blockDim.x) {
    pair_token[q] = 0;
    pair_slot[q] = static_cast<int32_t>(padded_rows - 1);
  }
  int c = 0;
  for (int base = 0; base < P; base += kMoeRouteChunk) {
    const int len = min(kMoeRouteChunk, P - base);
    for (int j = threadIdx.x; j < len; j += blockDim.x) {
      const int x = moe_route_expert(ids[base + j], E);
      chunk[j] = static_cast<int16_t>(x);
      if (x < 0) {
        pair_pos[base + j] = -1;
      }
    }
    __syncthreads();
    if (e < E) {
      for (int j = 0; j < len; ++j) {
        if (chunk[j] == e) {
          const int p = base + j;
          const int q = out_off[e] + c;
          pair_token[q] = p / K;
          pair_slot[q] = row_off[e] + c;
          pair_pos[p] = q;
          ++c;
        }
      }
    }
    __syncthreads();
  }
}

// out[t, h] = sum over k of w[t, k] * y[pos[t * K + k], h], added in k order
// in f32 and rounded once. A pair with pos -1 contributes nothing (not even a
// NaN times zero).
template <typename T, typename W>
__global__ void mlxcel_moe_unsort_sum(
    const float* __restrict__ y,
    const W* __restrict__ w,
    const int32_t* __restrict__ pair_pos,
    T* __restrict__ out,
    int T_rows,
    int K,
    int H) {
  const int t = blockIdx.y;
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T_rows || h >= H) {
    return;
  }
  float acc = 0.f;
  for (int k = 0; k < K; ++k) {
    const int p = t * K + k;
    const int q = pair_pos[p];
    if (q >= 0) {
      acc += static_cast<float>(w[p]) * y[static_cast<int64_t>(q) * H + h];
    }
  }
  out[static_cast<int64_t>(t) * H + h] = static_cast<T>(acc);
}

} // namespace cu

void mlxcel_moe_route_map(
    const array& ids,
    int P,
    int K,
    int E,
    int64_t padded_rows,
    array& grp_rows,
    array& grp_row_off,
    array& grp_out_off,
    array& pair_token,
    array& pair_slot,
    array& pair_pos,
    array& err,
    cu::CommandEncoder& encoder) {
  encoder.set_input_array(ids);
  for (array* a : {&grp_rows, &grp_row_off, &grp_out_off, &pair_token, &pair_slot, &pair_pos, &err}) {
    encoder.set_output_array(*a);
  }
  auto launch = [&](auto kernel, auto* ids_ptr) {
    encoder.add_kernel_node(
        kernel,
        dim3{1},
        dim3{cu::kMoeRouteThreads},
        ids_ptr,
        P,
        K,
        E,
        padded_rows,
        gpu_ptr<int32_t>(grp_rows),
        gpu_ptr<int32_t>(grp_row_off),
        gpu_ptr<int32_t>(grp_out_off),
        gpu_ptr<int32_t>(pair_token),
        gpu_ptr<int32_t>(pair_slot),
        gpu_ptr<int32_t>(pair_pos),
        gpu_ptr<int32_t>(err));
  };
  if (ids.dtype() == uint32) {
    launch(cu::mlxcel_moe_route_map<uint32_t>, gpu_ptr<uint32_t>(ids));
  } else {
    launch(cu::mlxcel_moe_route_map<int32_t>, gpu_ptr<int32_t>(ids));
  }
}

void mlxcel_moe_unsort_sum(
    const array& y,
    const array& weights,
    const array& pair_pos,
    array& out,
    int T,
    int K,
    int H,
    cu::CommandEncoder& encoder) {
  encoder.set_input_array(y);
  encoder.set_input_array(weights);
  encoder.set_input_array(pair_pos);
  encoder.set_output_array(out);
  constexpr int threads = 256;
  const dim3 grid{uint32_t((H + threads - 1) / threads), uint32_t(T)};
  dispatch_float_types(out.dtype(), "mlxcel_moe_unsort_sum", [&](auto out_tag) {
    using O = cuda_type_t<MLX_GET_TYPE(out_tag)>;
    if constexpr (std::is_same_v<O, __nv_bfloat16> || std::is_same_v<O, __half>) {
      auto launch = [&](auto* w_ptr) {
        using W = std::remove_cv_t<std::remove_pointer_t<decltype(w_ptr)>>;
        encoder.add_kernel_node(
            cu::mlxcel_moe_unsort_sum<O, W>,
            grid,
            dim3{threads},
            gpu_ptr<float>(y),
            w_ptr,
            gpu_ptr<int32_t>(pair_pos),
            gpu_ptr<O>(out),
            T,
            K,
            H);
      };
      if (weights.dtype() == float32) {
        launch(gpu_ptr<float>(weights));
      } else {
        launch(gpu_ptr<O>(weights));
      }
    }
  });
}

} // namespace mlx::core
