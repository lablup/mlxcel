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
//
// Third mlxcel change: single-query decode at head dim 256 and 512 runs
// mlxcel_sdpa_decode_split/combine, which share a KV read across up to four
// query heads per block (see sdpa_decode_gqa).
//
// Second mlxcel change: sdpa_vector_split_short_kv sends short-KV decode with
// a small 1-pass grid to the 2-pass kernel on compute capability 10.x (see the
// comment above it).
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

#include <cstdlib>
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


// mlxcel: single-query decode attention with grouped query heads. One block
// scores G query heads against one slice of a single KV head. Each key and
// value row is read once per block of G heads, so at 16:1 with G = 4 it is
// read four times per KV head. Each warp takes every
// kDecodeWarps-th key of the slice with 16-byte loads (D / 32 values a lane),
// two keys in flight, and keeps an online softmax per query head; the warps
// are merged through shared memory into one partial per (query head, slice),
// and mlxcel_sdpa_decode_combine folds the slices. Used for qL == 1 at head
// dim 256 and 512 (see sdpa_decode_gqa_eligible).
constexpr int kDecodeWarps = 4;

template <int N, typename T>
__device__ __forceinline__ void load_row(T (&dst)[N], const T* src) {
  static_assert((N * sizeof(T)) % 16 == 0);
  PRAGMA_LOOP_UNROLL
  for (int i = 0; i < int(N * sizeof(T) / 16); i++) {
    *reinterpret_cast<uint4*>(&dst[i * (16 / sizeof(T))]) =
        __ldg(reinterpret_cast<const uint4*>(src) + i);
  }
}

// With HasMask, M is an additive mask of the query dtype read at
// M[b * mask_strides.x + h * mask_strides.y + key * mask_strides.z]; a zero
// entry leaves the score bit-identical to the unmasked kernel, so speculative
// verify rows (which carry a mask) match plain decode byte for byte.
template <typename T, int D, int G, bool HasMask>
__global__ __launch_bounds__(kDecodeWarps * 32) void mlxcel_sdpa_decode_split(
    const T* Q,
    const T* K,
    const T* V,
    const T* M,
    longlong3 mask_strides,
    float* part_o,
    float2* part_ml,
    int chunk,
    __grid_constant__ const AttnParams params) {
  constexpr int VPT = D / 32;
  // Block x covers query heads [x * G, x * G + G), all of one KV head (G is
  // the number of query heads per block, at most the GQA factor).
  const int h0 = blockIdx.x * G;
  const int kvh = h0 / params.gqa_factor;
  const int split = blockIdx.y;
  const int splits = gridDim.y;
  const int b = blockIdx.z;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;

  const float scale_log2 = params.scale * 1.44269504089f;
  float q[G][VPT];
  PRAGMA_LOOP_UNROLL
  for (int g = 0; g < G; g++) {
    T qr[VPT];
    load_row(
        qr,
        Q + b * params.Q_strides[0] + (h0 + g) * params.Q_strides[1] +
            lane * VPT);
    PRAGMA_LOOP_UNROLL
    for (int j = 0; j < VPT; j++) {
      q[g][j] = scale_log2 * static_cast<float>(qr[j]);
    }
  }

  float m[G], l[G], o[G][VPT];
  PRAGMA_LOOP_UNROLL
  for (int g = 0; g < G; g++) {
    m[g] = -1e30f;
    l[g] = 0.f;
    PRAGMA_LOOP_UNROLL
    for (int j = 0; j < VPT; j++) {
      o[g][j] = 0.f;
    }
  }

  const T* Kb = K + b * params.K_strides[0] + kvh * params.K_strides[1] +
      lane * VPT;
  const T* Vb = V + b * params.V_strides[0] + kvh * params.V_strides[1] +
      lane * VPT;
  const int t0 = split * chunk;
  const int t1 = min(params.kL, t0 + chunk);
  constexpr int U = 2;
  for (int t = t0 + warp; t < t1; t += U * kDecodeWarps) {
    T kr[U][VPT], vr[U][VPT];
    PRAGMA_LOOP_UNROLL
    for (int u = 0; u < U; u++) {
      const int tt = t + u * kDecodeWarps;
      if (tt < t1) {
        load_row(kr[u], Kb + tt * params.K_strides[2]);
        load_row(vr[u], Vb + tt * params.V_strides[2]);
      }
    }
    PRAGMA_LOOP_UNROLL
    for (int u = 0; u < U; u++) {
      if (t + u * kDecodeWarps < t1) {
        float sc[G];
        PRAGMA_LOOP_UNROLL
        for (int g = 0; g < G; g++) {
          float a = 0.f;
          PRAGMA_LOOP_UNROLL
          for (int j = 0; j < VPT; j++) {
            a += q[g][j] * static_cast<float>(kr[u][j]);
          }
          sc[g] = a;
        }
        PRAGMA_LOOP_UNROLL
        for (int off = 16; off > 0; off /= 2) {
          PRAGMA_LOOP_UNROLL
          for (int g = 0; g < G; g++) {
            sc[g] += __shfl_xor_sync(0xffffffffu, sc[g], off);
          }
        }
        if constexpr (HasMask) {
          const int tt = t + u * kDecodeWarps;
          PRAGMA_LOOP_UNROLL
          for (int g = 0; g < G; g++) {
            sc[g] += 1.44269504089f *
                static_cast<float>(
                         M[b * mask_strides.x + (h0 + g) * mask_strides.y +
                           tt * mask_strides.z]);
          }
        }
        PRAGMA_LOOP_UNROLL
        for (int g = 0; g < G; g++) {
          const float nm = fmaxf(m[g], sc[g]);
          const float f = exp2f(m[g] - nm);
          const float p = exp2f(sc[g] - nm);
          m[g] = nm;
          l[g] = l[g] * f + p;
          PRAGMA_LOOP_UNROLL
          for (int j = 0; j < VPT; j++) {
            o[g][j] = o[g][j] * f + p * static_cast<float>(vr[u][j]);
          }
        }
      }
    }
  }

  __shared__ float s_m[kDecodeWarps][G];
  __shared__ float s_l[kDecodeWarps][G];
  __shared__ float s_o[kDecodeWarps][D];
  if (lane == 0) {
    PRAGMA_LOOP_UNROLL
    for (int g = 0; g < G; g++) {
      s_m[warp][g] = m[g];
      s_l[warp][g] = l[g];
    }
  }
  __syncthreads();
  PRAGMA_LOOP_UNROLL
  for (int g = 0; g < G; g++) {
    float bm = s_m[0][g];
    PRAGMA_LOOP_UNROLL
    for (int w = 1; w < kDecodeWarps; w++) {
      bm = fmaxf(bm, s_m[w][g]);
    }
    const float f = exp2f(m[g] - bm);
    PRAGMA_LOOP_UNROLL
    for (int j = 0; j < VPT; j++) {
      s_o[warp][lane * VPT + j] = o[g][j] * f;
    }
    __syncthreads();
    const int h = h0 + g;
    const size_t p = (size_t(b) * params.H + h) * splits + split;
    for (int d = threadIdx.x; d < D; d += kDecodeWarps * 32) {
      float acc = 0.f;
      PRAGMA_LOOP_UNROLL
      for (int w = 0; w < kDecodeWarps; w++) {
        acc += s_o[w][d];
      }
      part_o[p * D + d] = acc;
    }
    if (threadIdx.x == 0) {
      float bl = 0.f;
      PRAGMA_LOOP_UNROLL
      for (int w = 0; w < kDecodeWarps; w++) {
        bl += s_l[w][g] * exp2f(s_m[w][g] - bm);
      }
      part_ml[p] = make_float2(bm, bl);
    }
    __syncthreads();
  }
}

// Folds the per-slice partials of one query head. Block of D threads: the
// slice weights come from one block-wide max and sum over the first
// `splits` threads; then the D / 4 float4 columns of the partials are summed
// by four thread groups that each take every fourth slice, so a thread loads
// about splits / 4 vectors, and the groups meet in shared memory.
template <typename T, int D>
__global__ __launch_bounds__(D) void mlxcel_sdpa_decode_combine(
    const float* part_o,
    const float2* part_ml,
    const T* sinks,
    T* O,
    int splits,
    __grid_constant__ const AttnParams params) {
  constexpr int NW = D / 32;
  constexpr int COLS = D / 4;
  constexpr int GROUPS = D / COLS;
  __shared__ float s_w[256];
  __shared__ float s_red[NW];
  __shared__ float s_bc[2];
  __shared__ float4 s_acc[GROUPS][COLS];
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  const int t = threadIdx.x;
  const int lane = t % 32;
  const int warp = t / 32;
  const size_t p0 = (size_t(b) * params.H + h) * splits;
  const float sink_l =
      sinks ? 1.44269504089f * static_cast<float>(sinks[h]) : -1e30f;
  const float2 ml = t < splits ? part_ml[p0 + t] : make_float2(-1e30f, 0.f);

  float x = ml.x;
  PRAGMA_LOOP_UNROLL
  for (int off = 16; off > 0; off /= 2) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
  }
  if (lane == 0) {
    s_red[warp] = x;
  }
  __syncthreads();
  if (t == 0) {
    float bm = sink_l;
    PRAGMA_LOOP_UNROLL
    for (int w = 0; w < NW; w++) {
      bm = fmaxf(bm, s_red[w]);
    }
    s_bc[0] = bm;
  }
  __syncthreads();
  const float bm = s_bc[0];
  const float w = exp2f(ml.x - bm);
  if (t < 256) {
    s_w[t] = w;
  }
  float den = w * ml.y;
  PRAGMA_LOOP_UNROLL
  for (int off = 16; off > 0; off /= 2) {
    den += __shfl_xor_sync(0xffffffffu, den, off);
  }
  __syncthreads();
  if (lane == 0) {
    s_red[warp] = den;
  }
  __syncthreads();
  if (t == 0) {
    float total = sinks ? exp2f(sink_l - bm) : 0.f;
    PRAGMA_LOOP_UNROLL
    for (int i = 0; i < NW; i++) {
      total += s_red[i];
    }
    s_bc[1] = total == 0.f ? 0.f : 1.f / total;
  }

  const int col = t % COLS;
  const int grp = t / COLS;
  const float4* po = reinterpret_cast<const float4*>(part_o + p0 * D) + col;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
  for (int sp = grp; sp < splits; sp += GROUPS) {
    const float ws = s_w[sp];
    const float4 v = po[size_t(sp) * COLS];
    acc.x += ws * v.x;
    acc.y += ws * v.y;
    acc.z += ws * v.z;
    acc.w += ws * v.w;
  }
  s_acc[grp][col] = acc;
  __syncthreads();
  if (grp == 0) {
    const float inv = s_bc[1];
    PRAGMA_LOOP_UNROLL
    for (int g = 1; g < GROUPS; g++) {
      const float4 v = s_acc[g][col];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    T* op = O + b * params.O_strides[0] + h * params.O_strides[1] + col * 4;
    op[0] = static_cast<T>(acc.x * inv);
    op[1] = static_cast<T>(acc.y * inv);
    op[2] = static_cast<T>(acc.z * inv);
    op[3] = static_cast<T>(acc.w * inv);
  }
}
} // namespace cu

namespace {

bool sdpa_decode_gqa_enabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("MLXCEL_SDPA_DECODE_GQA");
    return !(e && std::string(e) == "0");
  }();
  return enabled;
}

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

// mlxcel: route short-KV decode to the 2-pass kernel when the 1-pass grid
// (one 1024-thread block per query head and row) would leave most of the GPU
// idle. Upstream splits the sequence only above 1024 keys, so every sliding
// window layer of a 1024-window model runs the 1-pass kernel on B * H * qL
// blocks: 32 blocks on a 148-SM B200 for Gemma 4 31B, about 27 us per layer at
// a 640-token context. The 2-pass kernel splits the keys over 32 more blocks.
// Applied on compute capability 10.x only, where it was measured;
// MLXCEL_SDPA_VECTOR_SPLIT_MIN_KL sets the shortest KV length that splits
// (default 256, 0 disables).
bool sdpa_vector_split_short_kv(
    cu::CommandEncoder& encoder,
    const array& q,
    int kL) {
  static const int min_kl = [] {
    const char* e = std::getenv("MLXCEL_SDPA_VECTOR_SPLIT_MIN_KL");
    if (!e || !*e) {
      return 256;
    }
    return std::atoi(e);
  }();
  if (min_kl <= 0 || kL < min_kl) {
    return false;
  }
  if (encoder.device().compute_capability_major() != 10) {
    return false;
  }
  int64_t grid = int64_t(q.shape(0)) * q.shape(1) * q.shape(2);
  return grid < 64;
}

// mlxcel: query heads one mlxcel_sdpa_decode_split block scores at this GQA
// factor, or 0 when the kernel does not take the factor. A block scores at
// most four (at head dim 512 the per-head accumulators of eight would not fit
// in registers); a larger group splits over several blocks that read the same
// KV head. A block reads a single KV head, so its heads must not straddle two:
// at a factor of 10 (Baichuan-M1 14B) every other KV head boundary falls
// inside a block of four. Both gates and the dispatch read this one table.
int sdpa_decode_heads_per_block(int gqa_factor) {
  switch (gqa_factor) {
    case 1:
    case 2:
    case 4:
      return gqa_factor;
    case 8:
    case 16:
      return 4;
    default:
      return 0;
  }
}

// Rows are read as 16-byte vectors. A size-1 axis is only ever indexed at 0,
// so its stride does not matter (in particular for a lone KV head).
bool sdpa_decode_aligned(const array& a) {
  auto axis_ok = [&a](int d) {
    return a.shape(d) == 1 || a.strides(d) % 8 == 0;
  };
  return a.strides(3) == 1 && axis_ok(2) && axis_ok(1) && axis_ok(0) &&
      (reinterpret_cast<uintptr_t>(gpu_ptr<uint8_t>(a)) % 16) == 0;
}

// mlxcel: single-query decode through the grouped-query kernels above.
// MLXCEL_SDPA_DECODE_GQA=0 turns it off (head dim 512 then goes back to the
// unfused fallback, since supports_sdpa_vector checks the same switch).
bool sdpa_decode_gqa_eligible(const array& q, const array& k, const array& v) {
  if (!sdpa_decode_gqa_enabled() || q.shape(2) != 1 || k.shape(1) == 0) {
    return false;
  }
  const int D = q.shape(3);
  if ((D != 256 && D != 512) || v.shape(3) != D || k.shape(3) != D) {
    return false;
  }
  if (q.shape(1) % k.shape(1) != 0 ||
      sdpa_decode_heads_per_block(q.shape(1) / k.shape(1)) == 0) {
    return false;
  }
  if (q.dtype() != bfloat16 && q.dtype() != float16) {
    return false;
  }
  return sdpa_decode_aligned(q) && sdpa_decode_aligned(k) &&
      sdpa_decode_aligned(v);
}

void sdpa_decode_gqa(
    cu::CommandEncoder& encoder,
    const array& q,
    const array& k,
    const array& v,
    const float scale,
    array& o,
    const std::optional<array>& sinks,
    const std::optional<array>& mask) {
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
  // Aim for about four blocks per SM, with at least 16 keys per block
  // (MLXCEL_SDPA_DECODE_MIN_CHUNK); at 513 keys on a B200, 8 left the
  // partials (4 MB at head dim 512) costing more than the extra blocks gave.
  static const int sm_count = [&] {
    int n = 0;
    CHECK_CUDA_ERROR(cudaDeviceGetAttribute(
        &n, cudaDevAttrMultiProcessorCount, encoder.device().cuda_device()));
    return n;
  }();
  // Never 0 here: sdpa_decode_gqa_eligible admitted the factor.
  const int heads_per_block = sdpa_decode_heads_per_block(params.gqa_factor);
  const int head_blocks = params.H / heads_per_block;
  int splits = std::max(1, (4 * sm_count) / (head_blocks * params.B));
  static const int min_chunk = [] {
    const char* e = std::getenv("MLXCEL_SDPA_DECODE_MIN_CHUNK");
    return e ? std::max(1, std::atoi(e)) : 16;
  }();
  splits = std::min(
      splits, std::max(1, (params.kL + min_chunk - 1) / min_chunk));
  splits = std::min(splits, 256);
  const int chunk = (params.kL + splits - 1) / splits;
  splits = (params.kL + chunk - 1) / chunk;

  array part_o({params.B, params.H, splits, params.D}, float32, nullptr, {});
  array part_ml({params.B, params.H, splits, 2}, float32, nullptr, {});
  part_o.set_data(cu::malloc_async(part_o.nbytes(), encoder));
  part_ml.set_data(cu::malloc_async(part_ml.nbytes(), encoder));
  encoder.add_temporary(part_o);
  encoder.add_temporary(part_ml);

  // A broadcast (size 1) mask dimension reads with stride 0.
  longlong3 mask_strides{0, 0, 0};
  if (mask) {
    const auto& m = *mask;
    auto st = [&](int d) { return m.shape(d) == 1 ? 0LL : m.strides(d); };
    mask_strides = make_longlong3(st(0), st(1), st(3));
  }

  dispatch_float_types(o.dtype(), "mlxcel_sdpa_decode", [&](auto type_tag) {
    using DataType = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (
        std::is_same_v<DataType, __nv_bfloat16> ||
        std::is_same_v<DataType, __half>) {
      auto launch = [&](auto d_tag, auto g_tag) {
        constexpr int D = decltype(d_tag)::value;
        constexpr int G = decltype(g_tag)::value;
        // Kernel arguments are passed by address, so they must not be const.
        int chunk_arg = chunk;
        int splits_arg = splits;
        longlong3 mask_strides_arg = mask_strides;
        encoder.set_input_array(q);
        encoder.set_input_array(k);
        encoder.set_input_array(v);
        if (mask) {
          encoder.set_input_array(*mask);
        }
        encoder.set_output_array(part_o);
        encoder.set_output_array(part_ml);
        auto split_kernel = mask
            ? cu::mlxcel_sdpa_decode_split<DataType, D, G, true>
            : cu::mlxcel_sdpa_decode_split<DataType, D, G, false>;
        encoder.add_kernel_node(
            split_kernel,
            dim3(params.H / G, splits, params.B),
            dim3(cu::kDecodeWarps * 32, 1, 1),
            gpu_ptr<DataType>(q),
            gpu_ptr<DataType>(k),
            gpu_ptr<DataType>(v),
            mask ? gpu_ptr<DataType>(*mask) : nullptr,
            mask_strides_arg,
            gpu_ptr<float>(part_o),
            reinterpret_cast<float2*>(gpu_ptr<float>(part_ml)),
            chunk_arg,
            params);
        encoder.set_input_array(part_o);
        encoder.set_input_array(part_ml);
        if (sinks) {
          encoder.set_input_array(*sinks);
        }
        encoder.set_output_array(o);
        encoder.add_kernel_node(
            cu::mlxcel_sdpa_decode_combine<DataType, D>,
            dim3(params.H, params.B, 1),
            dim3(D, 1, 1),
            gpu_ptr<float>(part_o),
            reinterpret_cast<const float2*>(gpu_ptr<float>(part_ml)),
            sinks ? gpu_ptr<DataType>(*sinks) : nullptr,
            gpu_ptr<DataType>(o),
            splits_arg,
            params);
      };
      auto by_g = [&](auto d_tag) {
        switch (heads_per_block) {
          case 1:
            launch(d_tag, std::integral_constant<int, 1>{});
            break;
          case 2:
            launch(d_tag, std::integral_constant<int, 2>{});
            break;
          case 4:
            launch(d_tag, std::integral_constant<int, 4>{});
            break;
          default:
            throw std::runtime_error(
                "sdpa_decode_gqa: no kernel for " +
                std::to_string(heads_per_block) + " query heads per block");
        }
      };
      if (params.D == 256) {
        by_g(std::integral_constant<int, 256>{});
      } else {
        by_g(std::integral_constant<int, 512>{});
      }
    } else {
      throw std::runtime_error("sdpa_decode_gqa: unsupported dtype");
    }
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
    const std::optional<array>& sinks,
    const std::optional<array>& mask) {
  int kL = k.shape(2);

  if (sdpa_decode_gqa_eligible(q, k, v)) {
    return sdpa_decode_gqa(encoder, q, k, v, scale, o, sinks, mask);
  }
  if (mask) {
    throw std::runtime_error(
        "sdpa_vector: an array mask needs the single-query decode kernel, "
        "whose layout checks failed");
  }
  if (q.shape(3) == 512) {
    throw std::runtime_error(
        "sdpa_vector: head_dim 512 needs the single-query decode kernel, "
        "whose layout checks failed");
  }

  if (kL > 1024 || sdpa_vector_split_short_kv(encoder, q, kL)) {
    return sdpa_vector_2pass_fallback(
        s, encoder, q, k, v, scale, o, do_causal, sinks);
  } else {
    return sdpa_vector_1pass_fallback(
        s, encoder, q, k, v, scale, o, do_causal, sinks);
  }
}

// The split kernel divides by its chunk size and indexes both K and V
// up to the key length. Leave empty products and shape errors to matmul.
constexpr bool sdpa_vector_kv_lengths_ok(int keys, int values) {
  return keys > 0 && keys == values;
}

static_assert(sdpa_vector_kv_lengths_ok(1, 1));
static_assert(!sdpa_vector_kv_lengths_ok(0, 0));
static_assert(!sdpa_vector_kv_lengths_ok(17, 16));
static_assert(!sdpa_vector_kv_lengths_ok(16, 17));

} // namespace

bool supports_sdpa_vector(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool output_logsumexp) {
  if (output_logsumexp || !sdpa_vector_kv_lengths_ok(k.shape(2), v.shape(2))) {
    return false;
  }

  const int value_head_dim = v.shape(-1);
  const int query_head_dim = q.shape(-1);
  const int query_sequence_length = q.shape(2);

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

  // mlxcel: head_dim 512 (Gemma 4 full-attention layers) only for
  // single-query decode, which sdpa_decode_gqa serves; the vector kernels
  // are not instantiated at 512. That kernel also takes an additive array
  // mask, so a masked single query (a speculative verify row) runs the same
  // arithmetic as plain decode.
  if (large_d_enabled && sdpa_decode_gqa_enabled() && query_head_dim == 512 &&
      value_head_dim == 512 &&
      query_sequence_length == 1 &&
      (q.dtype() == bfloat16 || q.dtype() == float16) &&
      q.shape(1) % k.shape(1) == 0) {
    return sdpa_decode_heads_per_block(q.shape(1) / k.shape(1)) != 0;
  }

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
    const std::optional<array>& mask_pre,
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

    // prepare_sdpa_input aligns the base pointer, but a padded KV row
    // can still have an unaligned pitch. The newly routed 16:1 calls at
    // head dim 512 have no vector fallback for such a view.
    const bool align_decode =
        q_pre.shape(3) == 512 && q_pre.shape(1) == 16LL * k_pre.shape(1);
    auto kv_copy_unless = [align_decode](const array& arr) {
      if (align_decode && !sdpa_decode_aligned(arr)) {
        return false;
      }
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

    // mlxcel: the decode kernel reads the mask in the query dtype with a unit
    // stride or a broadcast along keys.
    std::optional<array> mask;
    if (mask_pre) {
      const array& m = *mask_pre;
      if (m.dtype() != q.dtype() || (m.shape(3) > 1 && m.strides(3) != 1)) {
        array conv(m.shape(), q.dtype(), nullptr, {});
        copy_gpu(m, conv, CopyType::General, s);
        // Not pushed to `copies`: q, k and v may refer into it.
        encoder.add_temporary(conv);
        mask = conv;
      } else {
        mask = m;
      }
    }

    sdpa_vector_fallback(
        s, encoder, q, k, v, scale, o, do_causal, sinks, mask);
  }

  // Full attention mode should never reach here
  else {
    throw std::runtime_error("Doesn't support matrix yet.");
  }
}

} // namespace mlx::core
