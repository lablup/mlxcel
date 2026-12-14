// Copyright © 2025 Apple Inc.
//
// Patched by mlxcel: extend the sdpa_vector decode kernels and the
// supports_sdpa_vector gate to head_dim 256 and 288, so head_dim > 128 models
// (gemma family 256, qwen3.5/3.6 256, baichuan-m1 256, paligemma2 288) take the
// fused vector path at decode instead of the unfused materializing SDPA
// fallback (see lablup/mlxcel#675). Three changes: (A) dispatch_headdim gains
// case 256/288 plus a default that throws on a gate/dispatch desync (turns a
// silent no-launch with garbage output into a loud error); (B)
// supports_sdpa_vector accepts head_dim 256/288 behind the
// MLXCEL_SDPA_VECTOR_LARGE_D env kill switch (default on) so A/B and rollback
// need no rebuild; (C) __launch_bounds__ caps the larger per-thread register
// footprint of the D=256/288 instantiations to the 1024/256/1024 thread
// launches (a no-op for D <= 128 which already fit). The .cpp is unchanged:
// cudnn rejects head_dim > 128, so widening this gate alone routes 256/288
// decode to the vector kernels. Upstream bff10220 carries head_dim 256
// natively (#4698), so the remaining local delta is 288, the kill switch and
// the loud default.
//
// Also patched by mlxcel (lablup/mlxcel#3928): a grouped-query pass 1 for the
// two-pass kernel, `kernel_sdpav_2pass_1_gqa`, which reads each key and value
// row once per KV head instead of once per query head and keeps several reads
// in flight per warp. It gives the same bits as `kernel_sdpav_2pass_1` and is
// taken for head_dim 64/96/128 with a group size of 2, 4 or 8 behind the
// MLXCEL_SDPA_VECTOR_GQA kill switch (default on). The .cpp routes one-row
// decode past 256 keys here when MLXCEL_SDPA_DETERMINISTIC=1.
//
// Modified from upstream MLX bff10220 mlx/backend/cuda/scaled_dot_product_attention.cu

// Required for using M_LOG2E in MSVC.
#define _USE_MATH_DEFINES

#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/device/config.h"
#include "mlx/backend/cuda/device/utils.cuh"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/gpu/copy.h"
#include "mlx/dtype_utils.h"
#include "mlx/utils.h" // mlxcel: config::get for the MLXCEL_SDPA_VECTOR_LARGE_D kill switch

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <stdexcept> // mlxcel: std::runtime_error in the dispatch_headdim default
#include <string> // mlxcel: std::to_string in the dispatch_headdim default

namespace mlx::core {

namespace cu {

namespace cg = cooperative_groups;

#define PRAGMA_LOOP_UNROLL #pragma unroll

struct AttnParams {
  int B;
  int H;
  int D;

  int qL;
  int kL;

  int gqa_factor;
  float scale;

  int64_t Q_strides[3];
  int64_t K_strides[3];
  int64_t V_strides[3];
  int64_t O_strides[3];
};

template <typename T, bool do_causal, int D>
__global__ __launch_bounds__(1024) void kernel_sdpav_1pass(
    const T* Q,
    const T* K,
    const T* V,
    T* O,
    const T* sinks,
    __grid_constant__ const AttnParams params) {
  constexpr int BN = 32;
  constexpr int BD = 32;

  constexpr int v_per_thread = D / BD;

  const int inner_k_stride = BN * int(params.K_strides[2]);
  const int inner_v_stride = BN * int(params.V_strides[2]);

  typedef float U;

  U q[v_per_thread];
  U k[v_per_thread];
  U o[v_per_thread];

  __shared__ U outputs[BN][BD + 1];
  __shared__ U max_scores[BN];
  __shared__ U sum_exp_scores[BN];

  const U scale_log2 = params.scale * M_LOG2E;

  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<32>(block);

  const int lane_idx = warp.thread_rank();
  const int warp_idx = warp.meta_group_rank();

  // Adjust to thread block and thread
  const int batch_idx = blockIdx.z;
  const int head_idx = blockIdx.x;
  const int kv_head_idx = head_idx / params.gqa_factor;

  const int q_seq_idx = blockIdx.y;
  const int kv_seq_idx = warp_idx;

  Q += batch_idx * params.Q_strides[0] + // Batch
      head_idx * params.Q_strides[1] + // Head
      q_seq_idx * params.Q_strides[2]; // Sequence

  K += batch_idx * params.K_strides[0] + // Batch
      kv_head_idx * params.K_strides[1] + // Head
      kv_seq_idx * params.K_strides[2]; // Sequence

  V += batch_idx * params.V_strides[0] + // Batch
      kv_head_idx * params.V_strides[1] + // Head
      kv_seq_idx * params.V_strides[2]; // Sequence

  O += batch_idx * params.O_strides[0] + // Batch
      head_idx * params.O_strides[1] + // Head
      q_seq_idx * params.O_strides[2]; // Sequence

  // Read the query and 0 the output accumulator
  PRAGMA_LOOP_UNROLL
  for (int i = 0; i < v_per_thread; i++) {
    q[i] = scale_log2 * static_cast<U>(Q[v_per_thread * lane_idx + i]);
  }

  PRAGMA_LOOP_UNROLL
  for (int i = 0; i < v_per_thread; i++) {
    o[i] = 0.f;
  }

  U max_score = Limits<U>::finite_min();
  U sum_exp_score = 0.f;
  if (sinks && warp_idx == 0) {
    max_score = M_LOG2E * static_cast<U>(sinks[head_idx]);
    sum_exp_score = 1.f;
  }

  // For each key
  for (int i = kv_seq_idx; i < params.kL; i += BN) {
    bool use_key = true;
    if constexpr (do_causal) {
      use_key = i <= (params.kL - params.qL + q_seq_idx);
    }

    if (use_key) {
      // Read the key
      PRAGMA_LOOP_UNROLL
      for (int j = 0; j < v_per_thread; j++) {
        k[j] = K[v_per_thread * lane_idx + j];
      }

      // Compute the i-th score
      U score = 0.f;
      PRAGMA_LOOP_UNROLL
      for (int j = 0; j < v_per_thread; j++) {
        score += q[j] * k[j];
      }

      // Warp sum
      score = cg::reduce(warp, score, cg::plus<U>());

      // Update the accumulators
      U new_max = max(max_score, score);
      U factor = exp2f(max_score - new_max);
      U exp_score = exp2f(score - new_max);

      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;

      // Update the output accumulator
      PRAGMA_LOOP_UNROLL
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor +
            exp_score * static_cast<U>(V[v_per_thread * lane_idx + j]);
      }
    }

    // Move the pointers to the next kv
    K += inner_k_stride;
    V += inner_v_stride;
  }

  if (lane_idx == 0) {
    max_scores[warp_idx] = max_score;
    sum_exp_scores[warp_idx] = sum_exp_score;
  }
  block.sync();

  max_score = max_scores[lane_idx];
  U new_max = cg::reduce(warp, max_score, cg::greater<U>());
  U factor = exp2f(max_score - new_max);
  sum_exp_score =
      cg::reduce(warp, sum_exp_scores[lane_idx] * factor, cg::plus<U>());
  sum_exp_score = sum_exp_score == 0 ? 0 : __frcp_rn(sum_exp_score);

  // Now we need to aggregate all the outputs
  PRAGMA_LOOP_UNROLL
  for (int i = 0; i < v_per_thread; i++) {
    outputs[lane_idx][warp_idx] = o[i];
    block.sync();
    U ot = outputs[warp_idx][lane_idx] * factor;
    o[i] = cg::reduce(warp, ot, cg::plus<U>()) * sum_exp_score;
    block.sync();
  }

  // And write the output
  if (lane_idx == 0) {
    PRAGMA_LOOP_UNROLL
    for (int i = 0; i < v_per_thread; i++) {
      O[v_per_thread * warp_idx + i] = static_cast<T>(o[i]);
    }
  }
}

template <typename T, bool do_causal, int D>
__global__ __launch_bounds__(256) void kernel_sdpav_2pass_1(
    const T* Q,
    const T* K,
    const T* V,
    const T* sinks,
    float* partials,
    float* sums,
    float* maxs,
    __grid_constant__ const AttnParams params) {
  constexpr int BN = 8;
  constexpr int BD = 32;
  constexpr int blocks = 32;

  constexpr int v_per_thread = D / BD;

  const int inner_k_stride = blocks * BN * int(params.K_strides[2]);
  const int inner_v_stride = blocks * BN * int(params.V_strides[2]);

  typedef float U;

  U q[v_per_thread];
  U k[v_per_thread];
  U o[v_per_thread];

  __shared__ U outputs[BN][BD + 1];
  __shared__ U max_scores[BN];
  __shared__ U sum_exp_scores[BN];

  const U scale_log2 = params.scale * 1.44269504089f;

  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<32>(block);

  const int lane_idx = warp.thread_rank();
  const int warp_idx = warp.meta_group_rank();

  // Adjust to thread block and thread
  const int batch_idx = blockIdx.z / blocks;
  const int block_idx = blockIdx.z % blocks;
  const int head_idx = blockIdx.x;
  const int kv_head_idx = head_idx / params.gqa_factor;

  const int q_seq_idx = blockIdx.y;
  const int kv_seq_idx = block_idx * BN + warp_idx;

  Q += batch_idx * params.Q_strides[0] + // Batch
      head_idx * params.Q_strides[1] + // Head
      q_seq_idx * params.Q_strides[2]; // Sequence

  K += batch_idx * params.K_strides[0] + // Batch
      kv_head_idx * params.K_strides[1] + // Head
      kv_seq_idx * params.K_strides[2]; // Sequence

  V += batch_idx * params.V_strides[0] + // Batch
      kv_head_idx * params.V_strides[1] + // Head
      kv_seq_idx * params.V_strides[2]; // Sequence

  const int p_stride_s = blocks;
  const int p_stride_h = params.qL * p_stride_s;
  const int p_stride_b = params.H * p_stride_h;
  const int p_offset = batch_idx * p_stride_b + // Batch
      head_idx * p_stride_h + // Head
      q_seq_idx * p_stride_s + // Sequence
      block_idx; // Block

  partials += p_offset * D;
  sums += p_offset;
  maxs += p_offset;

  // Read the query and 0 the output accumulator
  PRAGMA_LOOP_UNROLL
  for (int i = 0; i < v_per_thread; i++) {
    q[i] = scale_log2 * static_cast<U>(Q[v_per_thread * lane_idx + i]);
  }

  PRAGMA_LOOP_UNROLL
  for (int i = 0; i < v_per_thread; i++) {
    o[i] = 0.f;
  }

  U max_score = Limits<U>::finite_min();
  U sum_exp_score = 0.f;
  if (sinks && warp_idx == 0 && block_idx == 0) {
    max_score = M_LOG2E * static_cast<U>(sinks[head_idx]);
    sum_exp_score = 1.f;
  }

  // For each key
  for (int i = kv_seq_idx; i < params.kL; i += blocks * BN) {
    bool use_key = true;
    if constexpr (do_causal) {
      use_key = i <= (params.kL - params.qL + q_seq_idx);
    }

    if (use_key) {
      // Read the key
      PRAGMA_LOOP_UNROLL
      for (int j = 0; j < v_per_thread; j++) {
        k[j] = K[v_per_thread * lane_idx + j];
      }

      // Compute the i-th score
      U score = 0.f;
      PRAGMA_LOOP_UNROLL
      for (int j = 0; j < v_per_thread; j++) {
        score += q[j] * k[j];
      }

      // Warp sum
      score = cg::reduce(warp, score, cg::plus<U>());

      // Update the accumulators
      U new_max = max(max_score, score);
      U factor = exp2f(max_score - new_max);
      U exp_score = exp2f(score - new_max);

      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;

      // Update the output accumulator
      PRAGMA_LOOP_UNROLL
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor +
            exp_score * static_cast<U>(V[v_per_thread * lane_idx + j]);
      }
    }

    // Move the pointers to the next kv
    K += inner_k_stride;
    V += inner_v_stride;
  }

  if (lane_idx == 0) {
    max_scores[warp_idx] = max_score;
    sum_exp_scores[warp_idx] = sum_exp_score;
  }

  block.sync();

  max_score = (lane_idx < BN) ? max_scores[lane_idx] : -1e9;
  U new_max = cg::reduce(warp, max_score, cg::greater<U>());
  U factor = exp2f(max_score - new_max);
  sum_exp_score = (lane_idx < BN) ? sum_exp_scores[lane_idx] : 0.f;
  sum_exp_score = cg::reduce(warp, sum_exp_score * factor, cg::plus<U>());

  // Write the sum and new max
  if (warp_idx == 0) {
    sums[0] = sum_exp_score;
    maxs[0] = new_max;
  }

  // Now we need to aggregate all the outputs
  auto ff = exp2f(max_scores[warp_idx] - new_max);
  PRAGMA_LOOP_UNROLL
  for (int i = 0; i < v_per_thread; i++) {
    outputs[warp_idx][lane_idx] = o[i] * ff;
    block.sync();

    if (warp_idx == 0) {
      U ot = outputs[0][lane_idx];
      PRAGMA_LOOP_UNROLL
      for (int j = 1; j < BN; j++) {
        ot += outputs[j][lane_idx];
        warp.sync();
      }
      o[i] = ot;
    }
    block.sync();
  }

  if (warp_idx == 0) {
    PRAGMA_LOOP_UNROLL
    for (int i = 0; i < v_per_thread; i++) {
      partials[v_per_thread * lane_idx + i] = o[i];
    }
  }
}

// Keys whose rows a warp requests before it uses the first of them. With one
// read in flight per warp the head_dim 64 pass moved 188 GB/s at 15.5K keys
// (its rows are 128 bytes, so a warp spends more of its time between reads);
// with 4 it took 155 us per call instead of 173 on Llama-3.2-1B. head_dim 128
// was already at about 220 GB/s and did not change (301 against 297 us on
// Qwen3-4B).

// mlxcel (#3928): pass 1 of the two-pass kernel for grouped-query attention.
// `kernel_sdpav_2pass_1` launches one block set per QUERY head and reads K and
// V at `head_idx / gqa_factor`, so every KV head is read gqa_factor times. On
// a one-row decode the key axis is all the work there is, and at long context
// that read is the cost: the vector path lost nothing against cuDNN's decode
// engine with 2 query heads per KV head and 3 to 9 percent of decode
// throughput at 7K to 16K keys with 4. This variant launches one block set per
// KV head, serves its G query heads from one read of each key and value row,
// and requests multiple rows at a time.
//
// It is taken for one query row only (the decode step), where the causal mode
// masks nothing, so it has no causal variant; two and three query rows keep
// the per-query-head pass.
//
// Per query head the arithmetic and its order are those of
// `kernel_sdpav_2pass_1`: the same key partition (32 blocks of BN warps, a
// warp per key, every 256th key to the same warp), the same running max and
// rescale, the same fixed-order reduction of the BN warp partials for each
// component, so the output has the same bits. The intermediates have the same
// layout, so `kernel_sdpav_2pass_2` is shared.
template <typename T, int D, int G>
__global__ __launch_bounds__(256) void kernel_sdpav_2pass_1_gqa(
    const T* Q,
    const T* K,
    const T* V,
    const T* sinks,
    float* partials,
    float* sums,
    float* maxs,
    __grid_constant__ const AttnParams params) {
  constexpr int BN = 8;
  constexpr int BD = 32;
  constexpr int blocks = 32;

  constexpr int v_per_thread = D / BD;

  const int inner_k_stride = blocks * BN * int(params.K_strides[2]);
  const int inner_v_stride = blocks * BN * int(params.V_strides[2]);

  typedef float U;

  U q[G][v_per_thread];
  U o[G][v_per_thread];

  __shared__ U outputs[BN][BD + 1];
  __shared__ U max_scores[BN];
  __shared__ U sum_exp_scores[BN];

  const U scale_log2 = params.scale * 1.44269504089f;

  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<32>(block);

  const int lane_idx = warp.thread_rank();
  const int warp_idx = warp.meta_group_rank();

  // Adjust to thread block and thread
  const int batch_idx = blockIdx.z / blocks;
  const int block_idx = blockIdx.z % blocks;
  const int kv_head_idx = blockIdx.x;
  const int head_base = kv_head_idx * G;

  const int q_seq_idx = blockIdx.y;
  const int kv_seq_idx = block_idx * BN + warp_idx;

  Q += batch_idx * params.Q_strides[0] + // Batch
      head_base * params.Q_strides[1] + // Head
      q_seq_idx * params.Q_strides[2]; // Sequence

  K += batch_idx * params.K_strides[0] + // Batch
      kv_head_idx * params.K_strides[1] + // Head
      kv_seq_idx * params.K_strides[2]; // Sequence

  V += batch_idx * params.V_strides[0] + // Batch
      kv_head_idx * params.V_strides[1] + // Head
      kv_seq_idx * params.V_strides[2]; // Sequence

  const int p_stride_s = blocks;
  const int p_stride_h = params.qL * p_stride_s;
  const int p_stride_b = params.H * p_stride_h;
  const int p_offset = batch_idx * p_stride_b + // Batch
      head_base * p_stride_h + // Head
      q_seq_idx * p_stride_s + // Sequence
      block_idx; // Block

  partials += p_offset * D;
  sums += p_offset;
  maxs += p_offset;

  U max_score[G];
  U sum_exp_score[G];

  // Read the queries and 0 the output accumulators
  PRAGMA_LOOP_UNROLL
  for (int g = 0; g < G; g++) {
    const T* Qg = Q + g * params.Q_strides[1];
    PRAGMA_LOOP_UNROLL
    for (int i = 0; i < v_per_thread; i++) {
      q[g][i] = scale_log2 * static_cast<U>(Qg[v_per_thread * lane_idx + i]);
      o[g][i] = 0.f;
    }
    max_score[g] = Limits<U>::finite_min();
    sum_exp_score[g] = 0.f;
    if (sinks && warp_idx == 0 && block_idx == 0) {
      max_score[g] = M_LOG2E * static_cast<U>(sinks[head_base + g]);
      sum_exp_score[g] = 1.f;
    }
  }

  // One key against the whole group, in the order kernel_sdpav_2pass_1 uses
  // for each of its query heads.
  auto add_key = [&](const U* kk, const U* vk) {
    PRAGMA_LOOP_UNROLL
    for (int g = 0; g < G; g++) {
      // Compute the i-th score
      U score = 0.f;
      PRAGMA_LOOP_UNROLL
      for (int j = 0; j < v_per_thread; j++) {
        score += q[g][j] * kk[j];
      }

      // Warp sum
      score = cg::reduce(warp, score, cg::plus<U>());

      // Update the accumulators
      U new_max = max(max_score[g], score);
      U factor = exp2f(max_score[g] - new_max);
      U exp_score = exp2f(score - new_max);

      max_score[g] = new_max;
      sum_exp_score[g] = sum_exp_score[g] * factor + exp_score;

      // Update the output accumulator
      PRAGMA_LOOP_UNROLL
      for (int j = 0; j < v_per_thread; j++) {
        o[g][j] = o[g][j] * factor + exp_score * vk[j];
      }
    }
  };

  // For each key. The rows of RA keys are requested before the first of them
  // is used, so a warp has RA reads in flight instead of one; the keys are
  // still added one at a time in the same order.
#ifdef SDPAV_GQA_READ_AHEAD
  constexpr int RA = SDPAV_GQA_READ_AHEAD;
#else
  // Four 128-wide heads share each KV row on Qwen3-4B. Keep two rows
  // in flight to reduce register pressure without changing key order.
  constexpr int RA = (D == 128 && G == 4) ? 2 : 4;
#endif
  static_assert(RA > 0, "read-ahead must advance the key loop");
  const int key_step = blocks * BN;
  int i = kv_seq_idx;
  for (; i + (RA - 1) * key_step < params.kL; i += RA * key_step) {
    U k[RA][v_per_thread];
    U vv[RA][v_per_thread];
    PRAGMA_LOOP_UNROLL
    for (int u = 0; u < RA; u++) {
      PRAGMA_LOOP_UNROLL
      for (int j = 0; j < v_per_thread; j++) {
        k[u][j] = K[u * inner_k_stride + v_per_thread * lane_idx + j];
        vv[u][j] =
            static_cast<U>(V[u * inner_v_stride + v_per_thread * lane_idx + j]);
      }
    }
    PRAGMA_LOOP_UNROLL
    for (int u = 0; u < RA; u++) {
      add_key(k[u], vv[u]);
    }
    K += RA * inner_k_stride;
    V += RA * inner_v_stride;
  }
  for (; i < params.kL; i += key_step) {
    U k[v_per_thread];
    U vv[v_per_thread];
    PRAGMA_LOOP_UNROLL
    for (int j = 0; j < v_per_thread; j++) {
      k[j] = K[v_per_thread * lane_idx + j];
      vv[j] = static_cast<U>(V[v_per_thread * lane_idx + j]);
    }
    add_key(k, vv);
    K += inner_k_stride;
    V += inner_v_stride;
  }

  if constexpr (D == 128 && G == 4) {
    // Keep all four heads in shared memory so that just two block
    // barriers suffice. Each component still sums warps in order.
    __shared__ U tile[G][BN][D];
    __shared__ U head_max[G][BN];
    __shared__ U head_sum[G][BN];
    if (lane_idx == 0) {
      PRAGMA_LOOP_UNROLL
      for (int g = 0; g < G; ++g) {
        head_max[g][warp_idx] = max_score[g];
        head_sum[g][warp_idx] = sum_exp_score[g];
      }
    }
    block.sync();
    PRAGMA_LOOP_UNROLL
    for (int g = 0; g < G; ++g) {
      U ms = lane_idx < BN ? head_max[g][lane_idx] : -1e9;
      U new_max = cg::reduce(warp, ms, cg::greater<U>());
      if (warp_idx == g) {
        U ses = lane_idx < BN ? head_sum[g][lane_idx] : 0.f;
        ses = cg::reduce(warp, ses * exp2f(ms - new_max), cg::plus<U>());
        if (lane_idx == 0) {
          sums[g * p_stride_h] = ses;
          maxs[g * p_stride_h] = new_max;
        }
      }
      const U ff = exp2f(max_score[g] - new_max);
      PRAGMA_LOOP_UNROLL
      for (int i = 0; i < v_per_thread; i++) {
        tile[g][warp_idx][i * BD + lane_idx] = o[g][i] * ff;
      }
    }
    block.sync();
    PRAGMA_LOOP_UNROLL
    for (int t = warp_idx; t < G * v_per_thread; t += BN) {
      int g = t / v_per_thread;
      int i = t % v_per_thread;
      int c = i * BD + lane_idx;
      U total = tile[g][0][c];
      PRAGMA_LOOP_UNROLL
      for (int j = 1; j < BN; j++) total += tile[g][j][c];
      partials[g * p_stride_h * D + lane_idx * v_per_thread + i] = total;
    }
  } else {
    // Reduce each head of the group in turn through the same shared tiles.
    for (int g = 0; g < G; g++) {
      if (lane_idx == 0) {
        max_scores[warp_idx] = max_score[g];
        sum_exp_scores[warp_idx] = sum_exp_score[g];
      }

      block.sync();

      U ms = (lane_idx < BN) ? max_scores[lane_idx] : -1e9;
      U new_max = cg::reduce(warp, ms, cg::greater<U>());
      U factor = exp2f(ms - new_max);
      U ses = (lane_idx < BN) ? sum_exp_scores[lane_idx] : 0.f;
      ses = cg::reduce(warp, ses * factor, cg::plus<U>());

      // Write the sum and new max
      if (warp_idx == 0) {
        sums[g * p_stride_h] = ses;
        maxs[g * p_stride_h] = new_max;
      }

      // Now we need to aggregate all the outputs
      auto ff = exp2f(max_scores[warp_idx] - new_max);
      PRAGMA_LOOP_UNROLL
      for (int i = 0; i < v_per_thread; i++) {
        outputs[warp_idx][lane_idx] = o[g][i] * ff;
        block.sync();

        if (warp_idx == 0) {
          U ot = outputs[0][lane_idx];
          PRAGMA_LOOP_UNROLL
          for (int j = 1; j < BN; j++) {
            ot += outputs[j][lane_idx];
            warp.sync();
          }
          o[g][i] = ot;
        }
        block.sync();
      }

      if (warp_idx == 0) {
        float* pg = partials + g * p_stride_h * D;
        PRAGMA_LOOP_UNROLL
        for (int i = 0; i < v_per_thread; i++) {
          pg[v_per_thread * lane_idx + i] = o[g][i];
        }
      }
    }
  }
}

template <typename T, bool do_causal, int D>
__global__ __launch_bounds__(1024) void kernel_sdpav_2pass_2(
    const float* partials,
    const float* sums,
    const float* maxs,
    T* O,
    __grid_constant__ const AttnParams params) {
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int blocks = 32;

  constexpr int v_per_thread = D / BD;

  typedef float U;

  U o[v_per_thread];
  __shared__ U outputs[BN][BD + 1];

  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<32>(block);

  const int lane_idx = warp.thread_rank();
  const int warp_idx = warp.meta_group_rank();

  // Adjust to thread block and thread
  const int batch_idx = blockIdx.z;
  const int head_idx = blockIdx.x;
  const int q_seq_idx = blockIdx.y;

  const int p_stride_s = blocks;
  const int p_stride_h = params.qL * p_stride_s;
  const int p_stride_b = params.H * p_stride_h;
  const int p_offset = batch_idx * p_stride_b + // Batch
      head_idx * p_stride_h + // Head
      q_seq_idx * p_stride_s; // Sequence

  partials += p_offset * D + warp_idx * D;
  sums += p_offset;
  maxs += p_offset;

  O += batch_idx * params.O_strides[0] + // Batch
      head_idx * params.O_strides[1] + // Head
      q_seq_idx * params.O_strides[2]; // Sequence

  U max_score = maxs[lane_idx];
  U new_max = cg::reduce(warp, max_score, cg::greater<U>());
  U factor = exp2f(max_score - new_max);
  U sum_exp_score = cg::reduce(warp, sums[lane_idx] * factor, cg::plus<U>());
  sum_exp_score = sum_exp_score == 0 ? 0 : __frcp_rn(sum_exp_score);

  PRAGMA_LOOP_UNROLL
  for (int i = 0; i < v_per_thread; i++) {
    o[i] = partials[v_per_thread * lane_idx + i];
  }

  // Now we need to aggregate all the outputs
  PRAGMA_LOOP_UNROLL
  for (int i = 0; i < v_per_thread; i++) {
    outputs[lane_idx][warp_idx] = o[i];
    block.sync();
    U ot = outputs[warp_idx][lane_idx] * factor;
    o[i] = cg::reduce(warp, ot, cg::plus<U>()) * sum_exp_score;
    block.sync();
  }

  // And write the output
  if (lane_idx == 0) {
    PRAGMA_LOOP_UNROLL
    for (int i = 0; i < v_per_thread; i++) {
      O[v_per_thread * warp_idx + i] = static_cast<T>(o[i]);
    }
  }
}

} // namespace cu

namespace {

template <typename F>
void dispatch_headdim(int n, F&& f) {
  switch (n) {
    case 64:
      f(std::integral_constant<int, 64>{});
      break;
    case 96:
      f(std::integral_constant<int, 96>{});
      break;
    case 128:
      f(std::integral_constant<int, 128>{});
      break;
    // mlxcel: head_dim 288 (paligemma2) beyond upstream's native 256. Both
    // are divisible by BD=32, so v_per_thread and the fixed shared-memory
    // tiles are the only D-dependent quantities and the existing kernels
    // handle them unchanged.
    case 256:
      f(std::integral_constant<int, 256>{});
      break;
    case 288:
      f(std::integral_constant<int, 288>{});
      break;
    // mlxcel: reachable only if supports_sdpa_vector and this dispatch ever
    // desync. Upstream had no default, so an unhandled head_dim launched no
    // kernel and left the output buffer as uninitialized garbage. Fail loudly.
    default:
      throw std::runtime_error(
          "sdpa_vector: unsupported head_dim " + std::to_string(n));
  }
}

// mlxcel (#3928): the grouped-query pass 1 is instantiated for head_dim up to
// 128 and group sizes 2, 4 and 8. Larger head dims keep the per-query-head
// kernel (their per-thread state times the group size does not fit well in
// registers), as does any other group size.
inline bool sdpa_vector_gqa_supported(int head_dim, int gqa_factor) {
  // Kill switch, default on. `0` restores the per-query-head pass 1 without a
  // rebuild; the two give the same bits, so it only changes throughput.
  static bool enabled = config::get("MLXCEL_SDPA_VECTOR_GQA", 1) != 0;
  return enabled &&
      (head_dim == 64 || head_dim == 96 || head_dim == 128) &&
      (gqa_factor == 2 || gqa_factor == 4 || gqa_factor == 8);
}

template <typename F>
void dispatch_gqa_headdim(int n, F&& f) {
  switch (n) {
    case 64:
      f(std::integral_constant<int, 64>{});
      break;
    case 96:
      f(std::integral_constant<int, 96>{});
      break;
    case 128:
      f(std::integral_constant<int, 128>{});
      break;
    default:
      throw std::runtime_error(
          "sdpa_vector gqa: unsupported head_dim " + std::to_string(n));
  }
}

template <typename F>
void dispatch_gqa_factor(int n, F&& f) {
  switch (n) {
    case 2:
      f(std::integral_constant<int, 2>{});
      break;
    case 4:
      f(std::integral_constant<int, 4>{});
      break;
    case 8:
      f(std::integral_constant<int, 8>{});
      break;
    default:
      throw std::runtime_error(
          "sdpa_vector gqa: unsupported group size " + std::to_string(n));
  }
}

void sdpa_vector_1pass_fallback(
    const Stream& s,
    cu::CommandEncoder& encoder,
    const array& q,
    const array& k,
    const array& v,
    const float scale,
    array& o,
    bool do_causal,
    const std::optional<array>& sinks) {
  encoder.set_input_array(q);
  encoder.set_input_array(k);
  encoder.set_input_array(v);
  if (sinks) {
    encoder.set_input_array(*sinks);
  }
  encoder.set_output_array(o);

  cu::AttnParams params{
      /* int B = */ q.shape(0),
      /* int H = */ q.shape(1),
      /* int D = */ q.shape(3),

      /* int qL = */ q.shape(2),
      /* int kL = */ k.shape(2),

      /* int gqa_factor = */ q.shape(1) / k.shape(1),
      /* float scale = */ scale,

      /* int64_t Q_strides[3] = */ {q.strides(0), q.strides(1), q.strides(2)},
      /* int64_t K_strides[3] = */ {k.strides(0), k.strides(1), k.strides(2)},
      /* int64_t V_strides[3] = */ {v.strides(0), v.strides(1), v.strides(2)},
      /* int64_t O_strides[3] = */ {o.strides(0), o.strides(1), o.strides(2)}};

  dim3 grid_dim(params.H, params.qL, params.B);
  dim3 block_dim(1024, 1, 1);

  dispatch_float_types(o.dtype(), "kernel_sdpav_1pass", [&](auto type_tag) {
    dispatch_bool(do_causal, [&](auto do_causal) {
      dispatch_headdim(params.D, [&](auto headdim) {
        using DataType = cuda_type_t<MLX_GET_TYPE(type_tag)>;

        auto kernel =
            cu::kernel_sdpav_1pass<DataType, do_causal.value, headdim.value>;
        encoder.add_kernel_node(
            kernel,
            grid_dim,
            block_dim,
            gpu_ptr<DataType>(q),
            gpu_ptr<DataType>(k),
            gpu_ptr<DataType>(v),
            gpu_ptr<DataType>(o),
            sinks ? gpu_ptr<DataType>(*sinks) : nullptr,
            params);
      });
    });
  });
}

void sdpa_vector_2pass_fallback(
    const Stream& s,
    cu::CommandEncoder& encoder,
    const array& q,
    const array& k,
    const array& v,
    const float scale,
    array& o,
    bool do_causal,
    const std::optional<array>& sinks) {
  cu::AttnParams params{
      /* int B = */ q.shape(0),
      /* int H = */ q.shape(1),
      /* int D = */ q.shape(3),

      /* int qL = */ q.shape(2),
      /* int kL = */ k.shape(2),

      /* int gqa_factor = */ q.shape(1) / k.shape(1),
      /* float scale = */ scale,

      /* int64_t Q_strides[3] = */ {q.strides(0), q.strides(1), q.strides(2)},
      /* int64_t K_strides[3] = */ {k.strides(0), k.strides(1), k.strides(2)},
      /* int64_t V_strides[3] = */ {v.strides(0), v.strides(1), v.strides(2)},
      /* int64_t O_strides[3] = */ {o.strides(0), o.strides(1), o.strides(2)}};

  // mlxcel (#3928): grouped-query pass 1 when every KV head serves a whole
  // group of query heads.
  const bool use_gqa = params.qL == 1 &&
      q.shape(1) == k.shape(1) * params.gqa_factor &&
      sdpa_vector_gqa_supported(params.D, params.gqa_factor);

  // Allocate the intermediates
  int blocks = 32;

  Shape intermediate_shape;
  intermediate_shape.reserve(o.ndim() + 1);
  intermediate_shape.insert(
      intermediate_shape.end(), o.shape().begin(), o.shape().end() - 1);
  intermediate_shape.push_back(blocks);
  intermediate_shape.push_back(o.shape().back());

  array intermediate(intermediate_shape, float32, nullptr, {});
  intermediate_shape.pop_back();
  array sums(intermediate_shape, float32, nullptr, {});
  array maxs(std::move(intermediate_shape), float32, nullptr, {});

  intermediate.set_data(cu::malloc_async(intermediate.nbytes(), encoder));
  sums.set_data(cu::malloc_async(sums.nbytes(), encoder));
  maxs.set_data(cu::malloc_async(maxs.nbytes(), encoder));

  encoder.add_temporary(intermediate);
  encoder.add_temporary(sums);
  encoder.add_temporary(maxs);

  dispatch_float_types(o.dtype(), "kernel_sdpav_2pass", [&](auto type_tag) {
    dispatch_bool(do_causal, [&](auto do_causal) {
      dispatch_headdim(params.D, [&](auto headdim) {
        using DataType = cuda_type_t<MLX_GET_TYPE(type_tag)>;

        if (use_gqa) {
          // mlxcel (#3928): one block set per KV head, see
          // kernel_sdpav_2pass_1_gqa. The enclosing dispatch_headdim only
          // names the head dim; the group kernel has its own narrower
          // dispatch so that head_dim 256/288 instantiate no group variant.
          encoder.set_input_array(q);
          encoder.set_input_array(k);
          encoder.set_input_array(v);
          if (sinks) {
            encoder.set_input_array(*sinks);
          }

          encoder.set_output_array(intermediate);
          encoder.set_output_array(sums);
          encoder.set_output_array(maxs);

          dim3 grid_dim(k.shape(1), 1, params.B * 32);
          dim3 block_dim(8 * 32, 1, 1);

          dispatch_gqa_headdim(params.D, [&](auto gqa_headdim) {
            dispatch_gqa_factor(params.gqa_factor, [&](auto group) {
              auto kernel = cu::kernel_sdpav_2pass_1_gqa<
                  DataType,
                  gqa_headdim.value,
                  group.value>;
              encoder.add_kernel_node(
                  kernel,
                  grid_dim,
                  block_dim,
                  gpu_ptr<DataType>(q),
                  gpu_ptr<DataType>(k),
                  gpu_ptr<DataType>(v),
                  sinks ? gpu_ptr<DataType>(*sinks) : nullptr,
                  gpu_ptr<float>(intermediate),
                  gpu_ptr<float>(sums),
                  gpu_ptr<float>(maxs),
                  params);
            });
          });
        } else {
          auto kernel = cu::
              kernel_sdpav_2pass_1<DataType, do_causal.value, headdim.value>;

          encoder.set_input_array(q);
          encoder.set_input_array(k);
          encoder.set_input_array(v);
          if (sinks) {
            encoder.set_input_array(*sinks);
          }

          encoder.set_output_array(intermediate);
          encoder.set_output_array(sums);
          encoder.set_output_array(maxs);

          dim3 grid_dim(params.H, params.qL, params.B * 32);
          dim3 block_dim(8 * 32, 1, 1);

          encoder.add_kernel_node(
              kernel,
              grid_dim,
              block_dim,
              gpu_ptr<DataType>(q),
              gpu_ptr<DataType>(k),
              gpu_ptr<DataType>(v),
              sinks ? gpu_ptr<DataType>(*sinks) : nullptr,
              gpu_ptr<float>(intermediate),
              gpu_ptr<float>(sums),
              gpu_ptr<float>(maxs),
              params);
        }

        {
          auto kernel = cu::
              kernel_sdpav_2pass_2<DataType, do_causal.value, headdim.value>;

          encoder.set_input_array(intermediate);
          encoder.set_input_array(sums);
          encoder.set_input_array(maxs);
          encoder.set_output_array(o);

          dim3 grid_dim(params.H, params.qL, params.B);
          dim3 block_dim(1024, 1, 1);

          encoder.add_kernel_node(
              kernel,
              grid_dim,
              block_dim,
              gpu_ptr<float>(intermediate),
              gpu_ptr<float>(sums),
              gpu_ptr<float>(maxs),
              gpu_ptr<DataType>(o),
              params);
        }
      });
    });
  });
}

void sdpa_vector_fallback(
    const Stream& s,
    cu::CommandEncoder& encoder,
    const array& q,
    const array& k,
    const array& v,
    const float scale,
    array& o,
    bool do_causal,
    const std::optional<array>& sinks) {
  int kL = k.shape(2);

  if (kL > 1024) {
    return sdpa_vector_2pass_fallback(
        s, encoder, q, k, v, scale, o, do_causal, sinks);
  } else {
    return sdpa_vector_1pass_fallback(
        s, encoder, q, k, v, scale, o, do_causal, sinks);
  }
}

} // namespace

bool supports_sdpa_vector(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool output_logsumexp) {
  if (output_logsumexp) {
    return false;
  }

  const int value_head_dim = v.shape(-1);
  const int query_head_dim = q.shape(-1);
  const int query_sequence_length = q.shape(2);
  const int key_sequence_length = k.shape(2);

  // mlxcel: head_dim 256/288 (the head_dim > 128 models) are gated behind a
  // static env kill switch, default on. It lets token-identity and perf A/B
  // against the old materializing fallback, and a rollback, run without a
  // rebuild. cudnn rejects head_dim > 128, so this widened gate alone routes
  // their decode to the vector kernels; the .cpp needs no change.
  static bool large_d_enabled = config::get("MLXCEL_SDPA_VECTOR_LARGE_D", 1);
  const bool sdpa_supported_head_dim = query_head_dim == value_head_dim &&
      (query_head_dim == 64 || query_head_dim == 96 || query_head_dim == 128 ||
       (large_d_enabled &&
        (query_head_dim == 256 || query_head_dim == 288)));

  const bool supported_vector_config =
      sdpa_supported_head_dim && query_sequence_length < 4;

  return supported_vector_config && !has_arr_mask;
}

void sdpa_vector(
    const array& q_pre,
    const array& k_pre,
    const array& v_pre,
    float scale,
    array& o,
    bool do_causal,
    const std::optional<array>& sinks_pre,
    Stream s) {
  auto& encoder = cu::get_command_encoder(s);
  std::vector<array> copies;

  // Define some copy functions to ensure the layout of the inputs is as
  // expected.
  copies.reserve(4);
  auto copy_unless = [&copies, &s](
                         auto predicate, const array& arr) -> const array& {
    if (!predicate(arr)) {
      array arr_copy = contiguous_copy_gpu(arr, s);
      copies.push_back(std::move(arr_copy));
      return copies.back();
    } else {
      return arr;
    }
  };

  // Checks that the headdim dimension has stride 1.
  auto is_matrix_contiguous = [](const array& arr) {
    return arr.strides(-1) == 1;
  };

  std::optional<array> sinks = std::nullopt;
  if (sinks_pre) {
    sinks = copy_unless(is_matrix_contiguous, sinks_pre.value());
  }

  // We are in vector mode ie single query
  if (q_pre.shape(2) < 4) {
    auto q_copy_unless = [](const array& arr) {
      if (arr.flags().row_contiguous) {
        return true;
      }
      auto& strides = arr.strides();
      auto& shape = arr.shape();
      if (shape[0] == 1 || shape[1] == 1) {
        // If either the batch or head dimension is a singleton, the other can
        // be transposed with the sequence dimension
        auto bidx = shape[0] == 1 ? 1 : 0;
        return (strides[3] == 1) && (strides[2] == shape[3] * shape[bidx]) &&
            (strides[bidx] == shape[3]);
      }
      return false;
    };

    auto kv_copy_unless = [](const array& arr) {
      // keys and values should be copied if:
      // - the last dimension is not contiguous
      // - the batch and head dim are not contiguous
      auto& strides = arr.strides();
      auto& shape = arr.shape();
      if (strides.back() != 1) {
        return false;
      }
      if (shape[0] == 1 || shape[1] == 1) {
        return true;
      }
      return (strides[0] == strides[1] * shape[1]);
    };

    const auto& q = copy_unless(q_copy_unless, q_pre);
    const auto& k = copy_unless(kv_copy_unless, k_pre);
    const auto& v = copy_unless(kv_copy_unless, v_pre);

    // Donate the query if possible
    if (q.is_donatable() && q.flags().row_contiguous && q.size() == o.size()) {
      o.copy_shared_buffer(q);
    } else {
      int64_t str_oD = 1;
      int64_t str_oH = o.shape(3);
      int64_t str_oL = o.shape(1) * str_oH;
      int64_t str_oB = o.shape(2) * str_oL;

      array::Flags flags{
          /* bool contiguous = */ 1,
          /* bool row_contiguous = */ o.shape(2) == 1,
          /* bool col_contiguous = */ o.size() == o.shape(3),
      };

      o.set_data(
          cu::malloc_async(o.nbytes(), encoder),
          o.size(),
          {str_oB, str_oH, str_oL, str_oD},
          flags);
    }

    for (const auto& cp : copies) {
      encoder.add_temporary(cp);
    }

    sdpa_vector_fallback(s, encoder, q, k, v, scale, o, do_causal, sinks);
  }

  // Full attention mode should never reach here
  else {
    throw std::runtime_error("Doesn't support matrix yet.");
  }
}

} // namespace mlx::core
