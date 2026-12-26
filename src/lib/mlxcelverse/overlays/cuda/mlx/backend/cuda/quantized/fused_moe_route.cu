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
// (fused_moe.cpp, lablup/mlxcel#4390). No kernel reads anything back to
// the host and all launch with dimensions fixed by (T, K, E, H), so a
// captured CUDA graph replays them unchanged.

#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/device/utils.cuh"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/dtype_utils.h"

#include <cstdint>
#include <type_traits>

namespace mlx::core {

namespace cu {

// Pairs one block of the count and scatter passes owns, one thread per pair.
constexpr int kMoeRouteChunk = 256;
constexpr int kMoeRouteOffsetThreads = 1024;
constexpr int kMoeRoutePad = 128;

template <typename Id>
__device__ __forceinline__ int moe_route_expert(Id raw, int E) {
  // Read as signed 64-bit so a uint32 id past INT32_MAX and a negative int32
  // id both land outside [0, E).
  const int64_t v = static_cast<int64_t>(raw);
  return (v >= 0 && v < E) ? static_cast<int>(v) : -1;
}

// The map is a stable counting sort of the pairs by expert, in three passes:
// count (one block per kMoeRouteChunk pairs), offsets (one block) and scatter
// (the same blocks as count). Pair order within an expert is the original
// order, so the map is the same on every run. A pair whose id is outside
// [0, E) joins no group: it gets pos -1, its weight is dropped in the sum,
// and err[0] is set to 1.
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

// blk[b * E + e] = pairs of block b routed to expert e.
template <typename Id>
__global__ void mlxcel_moe_route_count(
    const Id* __restrict__ ids,
    int P,
    int E,
    int32_t* __restrict__ blk) {
  __shared__ int32_t hist[kMoeRouteOffsetThreads];
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    hist[e] = 0;
  }
  __syncthreads();
  const int p = blockIdx.x * kMoeRouteChunk + threadIdx.x;
  if (p < P) {
    const int x = moe_route_expert(ids[p], E);
    if (x >= 0) {
      atomicAdd(&hist[x], 1);
    }
  }
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    blk[static_cast<int64_t>(blockIdx.x) * E + e] = hist[e];
  }
}

// Turns the counts into the group table, and blk[b * E + e] into the number
// of pairs of expert e in the blocks before b.
__global__ void mlxcel_moe_route_offsets(
    int P,
    int E,
    int blocks,
    int64_t padded_rows,
    int32_t* __restrict__ blk,
    int32_t* __restrict__ grp_rows,
    int32_t* __restrict__ grp_row_off,
    int32_t* __restrict__ grp_out_off,
    int32_t* __restrict__ pair_token,
    int32_t* __restrict__ pair_slot,
    int32_t* __restrict__ err) {
  __shared__ int32_t count[kMoeRouteOffsetThreads];
  __shared__ int32_t out_off[kMoeRouteOffsetThreads];
  __shared__ int32_t row_off[kMoeRouteOffsetThreads];
  __shared__ int32_t valid;
  const int e = threadIdx.x;
  if (e < E) {
    constexpr int kStep = 8;
    int32_t n = 0;
    for (int b = 0; b < blocks; b += kStep) {
      // Loads first, so they are in flight together.
      int32_t c[kStep];
#pragma unroll
      for (int i = 0; i < kStep; ++i) {
        c[i] = b + i < blocks ? blk[static_cast<int64_t>(b + i) * E + e] : 0;
      }
#pragma unroll
      for (int i = 0; i < kStep; ++i) {
        if (b + i < blocks) {
          blk[static_cast<int64_t>(b + i) * E + e] = n;
        }
        n += c[i];
      }
    }
    count[e] = n;
  }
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
    err[0] = o != P ? 1 : 0;
  }
  __syncthreads();
  if (e < E) {
    grp_rows[e] = count[e];
    grp_row_off[e] = row_off[e];
    grp_out_off[e] = out_off[e];
  }
  for (int q = valid + threadIdx.x; q < P; q += blockDim.x) {
    pair_token[q] = 0;
    pair_slot[q] = static_cast<int32_t>(padded_rows - 1);
  }
}

template <typename Id>
__global__ void mlxcel_moe_route_scatter(
    const Id* __restrict__ ids,
    int P,
    int K,
    int E,
    const int32_t* __restrict__ blk,
    const int32_t* __restrict__ grp_row_off,
    const int32_t* __restrict__ grp_out_off,
    int32_t* __restrict__ pair_token,
    int32_t* __restrict__ pair_slot,
    int32_t* __restrict__ pair_pos) {
  __shared__ int16_t chunk[kMoeRouteChunk];
  const int j = threadIdx.x;
  const int p = blockIdx.x * kMoeRouteChunk + j;
  const int x = p < P ? moe_route_expert(ids[p], E) : -1;
  chunk[j] = static_cast<int16_t>(x);
  __syncthreads();
  if (p >= P) {
    return;
  }
  if (x < 0) {
    pair_pos[p] = -1;
    return;
  }
  int c = blk[static_cast<int64_t>(blockIdx.x) * E + x];
  for (int i = 0; i < j; ++i) {
    c += (chunk[i] == x);
  }
  const int q = grp_out_off[x] + c;
  pair_token[q] = p / K;
  pair_slot[q] = grp_row_off[x] + c;
  pair_pos[p] = q;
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

// Rows of the `blk` scratch, which is [blocks, E].
int mlxcel_moe_route_blocks(int P) {
  return static_cast<int>((int64_t(P) + cu::kMoeRouteChunk - 1) / cu::kMoeRouteChunk);
}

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
    cu::CommandEncoder& encoder) {
  // Not const: add_kernel_node takes the address of each argument as void*.
  int blocks = mlxcel_moe_route_blocks(P);
  const dim3 grid{static_cast<uint32_t>(blocks)};
  const dim3 chunk{cu::kMoeRouteChunk};
  auto by_id_type = [&](auto&& launch) {
    if (ids.dtype() == uint32) {
      launch(gpu_ptr<uint32_t>(ids));
    } else {
      launch(gpu_ptr<int32_t>(ids));
    }
  };

  encoder.set_input_array(ids);
  encoder.set_output_array(blk);
  by_id_type([&](auto* ids_ptr) {
    using Id = std::remove_cv_t<std::remove_pointer_t<decltype(ids_ptr)>>;
    encoder.add_kernel_node(
        cu::mlxcel_moe_route_count<Id>, grid, chunk, ids_ptr, P, E, gpu_ptr<int32_t>(blk));
  });

  encoder.set_input_array(blk);
  for (array* a : {&blk, &grp_rows, &grp_row_off, &grp_out_off, &pair_token, &pair_slot, &err}) {
    encoder.set_output_array(*a);
  }
  encoder.add_kernel_node(
      cu::mlxcel_moe_route_offsets,
      dim3{1},
      dim3{cu::kMoeRouteOffsetThreads},
      P,
      E,
      blocks,
      padded_rows,
      gpu_ptr<int32_t>(blk),
      gpu_ptr<int32_t>(grp_rows),
      gpu_ptr<int32_t>(grp_row_off),
      gpu_ptr<int32_t>(grp_out_off),
      gpu_ptr<int32_t>(pair_token),
      gpu_ptr<int32_t>(pair_slot),
      gpu_ptr<int32_t>(err));

  // pair_token and pair_slot already hold the unused tail, so they are read
  // and written here.
  for (array* a : {&blk, &grp_row_off, &grp_out_off, &pair_token, &pair_slot}) {
    encoder.set_input_array(*a);
  }
  encoder.set_input_array(ids);
  for (array* a : {&pair_token, &pair_slot, &pair_pos}) {
    encoder.set_output_array(*a);
  }
  by_id_type([&](auto* ids_ptr) {
    using Id = std::remove_cv_t<std::remove_pointer_t<decltype(ids_ptr)>>;
    encoder.add_kernel_node(
        cu::mlxcel_moe_route_scatter<Id>,
        grid,
        chunk,
        ids_ptr,
        P,
        K,
        E,
        gpu_ptr<int32_t>(blk),
        gpu_ptr<int32_t>(grp_row_off),
        gpu_ptr<int32_t>(grp_out_off),
        gpu_ptr<int32_t>(pair_token),
        gpu_ptr<int32_t>(pair_slot),
        gpu_ptr<int32_t>(pair_pos));
  });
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
