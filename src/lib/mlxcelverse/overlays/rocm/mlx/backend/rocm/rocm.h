// Copyright © 2025 Apple Inc.

#pragma once

#include "mlx/api.h"
#include "mlx/array.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace mlx::core::rocm {

MLX_API uint64_t qmm_tactic_caps();
MLX_API bool qmm_tactic_set(int m, int n, int k, int group, int route);

/* Check if the ROCm backend is available. */
MLX_API bool is_available();

// The wavefront width of the current HIP device as the hardware reports it
// (`hipDeviceAttributeWarpSize`): 32 on RDNA, 64 on CDNA. Unlike
// `Device::warp_size()`, it never follows `MLX_ROCM_FORCE_WARP_SIZE`, so a
// caller deciding whether a kernel written for one width may run reads the
// device, not a launch-width experiment. Returns 0 when the query fails
// (lablup/mlxcel#2147).
MLX_API int device_warp_size();

// Check cached device limits without querying free memory on a decode step.
MLX_API bool supports_kernel_block(int threads, int shared_bytes);

// Deterministic bump arena (shared decode/train region). Opt-in for future
// HIP-graph train capture — does NOT enable graphs by itself.
// capacity_bytes: backing HBM region; returns false on alloc failure.
MLX_API bool train_arena_begin(size_t capacity_bytes);
MLX_API void train_arena_reset();
MLX_API void train_arena_end();
MLX_API bool train_arena_active();
MLX_API size_t train_arena_high_water();
MLX_API bool train_arena_overflowed();

// Fused sorted-MoE SwiGLU (one D2H sync for the whole gate/up/silu/down).
// x: [T,D] bf16
// w_gate, w_up: [E,D,I] bf16  (lemonseed gather_mm layout after swapaxes)
// w_down: [E,I,D] bf16
// expert_ids: [T] uint32 sorted by expert id
// returns y: [T,D] bf16
MLX_API array moe_swiglu_sorted(
    const array& x,
    const array& w_gate,
    const array& w_up,
    const array& w_down,
    const array& expert_ids,
    StreamOrDevice s = {});

// Fused sorted-MoE SwiGLU VJP (one D2H sync for recompute + all grads).
// x: [T,D]  w_gate/up: [E,D,I]  w_down: [E,I,D]  ids: [T]  dy: [T,D]  (bf16)
// returns {dx[T,D], dw_gate[E,D,I], dw_up[E,D,I], dw_down[E,I,D]}
MLX_API std::vector<array> moe_swiglu_sorted_vjp(
    const array& x,
    const array& w_gate,
    const array& w_up,
    const array& w_down,
    const array& expert_ids,
    const array& dy,
    StreamOrDevice s = {});

// True when QuantizedMatmul on GPU `device_index`, for a transposed affine
// weight and one [M, K] input with no batch dimensions (M >= 2), dequantizes
// the weight in the input dtype and runs the GEMM through hipBLASLt. That is
// the path `matmul` takes for a dense f16 or bf16 weight, so on this route
// `dequantize` + `matmul` returns the same bytes as `quantized_matmul`; on the
// others (the fused WMMA kernel, the fp8 path, qmv) it does not. Reads the same
// route selection QuantizedMatmul uses, including its environment overrides
// (lablup/mlxcel#2081).
MLX_API bool quantized_matmul_runs_dequant_gemm(
    int device_index,
    int M,
    int N,
    int K,
    Dtype x_dtype,
    Dtype scales_dtype,
    std::optional<Dtype> biases_dtype,
    int group_size,
    int bits);

// Counters of QuantizedMatmul's dequantized-weight cache, process-wide since
// start (lablup/mlxcel#2151). `hits` and `misses` count lookups on the cached
// dequantize + GEMM route, `inserts` the entries stored (a refresh of an entry
// under the same key counts), `evictions` the entries dropped for the
// MLX_ROCM_QMM_DEQUANT_CACHE_SIZE or MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES
// limit, and `bypasses` the bf16 GEMMs above the fused kernel's row ceiling,
// which dequantize into a temporary without touching the cache. `entries` and
// `bytes` are what the cache holds now. All zero without ROCm.
// MLX_ROCM_QMM_DEQUANT_CACHE_STATS=1 prints the same numbers on stderr at
// process exit.
struct DequantCacheStats {
  uint64_t hits;
  uint64_t misses;
  uint64_t inserts;
  uint64_t evictions;
  uint64_t bypasses;
  size_t entries;
  size_t bytes;
};

MLX_API DequantCacheStats dequant_cache_stats();

// Host-shadow accounting (lablup/mlxcel#2643). On Windows every host access
// to a GPU buffer goes through a pinned host copy of the buffer, its shadow
// (`hipHostMalloc`, bounded by the RAM Windows sees, not by the device
// limit). `bytes` is what the live shadows hold now, summed over the shadowed
// buffers' allocator sizes; `downloads` counts device-to-host copies into a
// shadow (a host access to a buffer whose shadow is stale) and `uploads` the
// host-to-device flushes of a shadow the CPU wrote, both since process start.
// Near zero on Linux, where the CPU dereferences most device memory directly
// (only stream-ordered pool buffers, with the async pool enabled, get a
// shadow), and zero without ROCm. MLX_ROCM_HOST_SHADOW_STATS=1 prints the same numbers on
// stderr at process exit.
struct HostShadowStats {
  size_t bytes;
  uint64_t downloads;
  uint64_t uploads;
};

MLX_API HostShadowStats host_shadow_stats();

// Matmul handles of the hipBLASLt GEMM route (lablup/mlxcel#4117), counted
// since process start over every device. Each handle is shared by up to 64
// streams, the Stream-K flag regions a hipBLASLt handle has, and costs about
// 34 MiB of device memory. `created` and `destroyed` count hipblasLtCreate and
// hipblasLtDestroy calls on these handles (live = created - destroyed; the
// device handle used for heuristic probes is not counted), `streams_assigned`
// the seats handed out (one per stream, never reused), and `create_failures`
// the GEMMs that fell back to the device handle because a create failed, and
// `matmul_failures` the GEMMs whose hipblasLtMatmul failed even after its
// retry (the dense matmul callers then rerun them on rocBLAS, so this is the
// only trace of, for example, a handle out of flag regions). All zero without
// ROCm.
struct HipblasltHandleStats {
  uint64_t created;
  uint64_t destroyed;
  uint64_t streams_assigned;
  uint64_t create_failures;
  uint64_t matmul_failures;
  uint64_t streams_per_handle; // seats per handle in effect (64 unless overridden)
};

MLX_API HipblasltHandleStats hipblaslt_handle_stats();

// The two caches of the bf16 and f16 hipBLASLt GEMM route (lablup/mlxcel#4481),
// both with a fixed limit. The algorithm cache is shared by the process and counts
// `algo_selections`, the hipblasLtMatmulAlgoGetHeuristic calls for a size it
// did not hold. The pipeline cache is per thread: `pipe_entries` is the calling
// thread's, `pipe_evictions` the total. All zero without ROCm.
struct HipblasltCacheStats {
  uint64_t algo_selections;
  uint64_t algo_entries;
  uint64_t algo_evictions;
  uint64_t algo_limit;
  uint64_t pipe_entries;
  uint64_t pipe_evictions;
  uint64_t pipe_limit;
};

MLX_API HipblasltCacheStats hipblaslt_cache_stats();

// What hipblaslt_guarded_gemm_for_test() fills C with before the product.
constexpr uint16_t kGemmOutputGuard = 0x7a7a;

// Test-only (lablup/mlxcel#4481): the column-major product C[M, N] = A[M, K] *
// B[K, N] of raw bf16 or f16 values through the production hipBLASLt route.
// Each buffer starts (`at_start`) or ends where mapped memory does, so an
// access beyond that side is a GPU memory fault, and has `guard` fill
// values on the other side. Returns C with its fill values, which hold
// kGemmOutputGuard unless the kernel wrote there. Throws without ROCm
// and on Windows.
MLX_API std::vector<uint16_t> hipblaslt_guarded_gemm_for_test(
    int M,
    int N,
    int K,
    bool bf16,
    const std::vector<uint16_t>& a,
    const std::vector<uint16_t>& b,
    size_t guard,
    bool at_start);

// Command encoders over every device (lablup/mlxcel#4256). Each owns one HIP
// stream and one worker thread. `created - destroyed` are alive; `idle` of
// those served a thread that has exited and are free for the next stream,
// which `reused` counts. All zero without ROCm.
struct EncoderStats {
  uint64_t created;
  uint64_t destroyed;
  uint64_t reused;
  uint64_t idle;
};

MLX_API EncoderStats encoder_stats();

// Makes the calling thread the owner of a GPU stream MLX created for it
// implicitly, so the stream's encoder is freed for reuse when the thread
// exits. A no-op for a CPU stream and without ROCm.
void adopt_thread_stream(Stream s);

// Read-only host pointer to an evaluated array's bytes, the counterpart of
// `array::data<T>()` for a caller that will not write. `data<T>()` cannot tell
// a reader from a writer (its const overload casts to the non-const one), so
// on Windows it marks the shadow dirty and the next kernel reading the buffer
// pays a full host-to-device copy. This accessor refreshes the shadow when it
// is stale and leaves the buffer clean, so nothing is flushed. Same wait as
// `data<T>()`: the device is synchronized before the pointer is returned. For
// host-visible device memory (most buffers on Linux) it is the device pointer
// `data<T>()` returns. The caller evaluates the
// array first and must not write through the pointer (lablup/mlxcel#2643).
MLX_API const void* host_read_ptr(const array& a);

} // namespace mlx::core::rocm
