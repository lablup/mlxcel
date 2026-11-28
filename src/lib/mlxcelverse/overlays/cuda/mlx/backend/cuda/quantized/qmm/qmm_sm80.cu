// Copyright © 2026 Apple Inc.
// Patched by mlxcel.
// Modified from upstream MLX 5a48f9cc2631804ea985c4289e34f0b1e4f66c60 mlx/backend/cuda/quantized/qmm/qmm_sm80.cu
// Changes:
// (1) #637: raise the CTA tile_m cap to 128 on consumer Blackwell
//     (sm_120/121) for large-M prefill shapes (mlxcel_tile_m_cap), alongside
//     upstream's own 128-row choice (use_128_row_tiles, ml-explore/mlx#4851),
//     with MLXCEL_QMM_TILE_{M,N,K} env overrides applied to the launched tile
//     only (apply_tile_override), under a module name of their own;
// (2) #910: bump the JIT module name to "qmm_sm80_r2" so PTX caches compiled
//     from the pre-fix device/qmm_sm80.cuh (shared-memory epilogue race) are
//     never reused (the cache is keyed by module name only, not source hash).
//     The gather module carries the same marker for #4851's 128-row kernel.

#include "mlx/backend/cuda/device/qmm_sm80.cuh"

#include "mlx/backend/cuda/cutlass_utils.cuh"
#include "mlx/backend/cuda/jit_module.h"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/cuda/quantized/qmm/qmm.h"
#include "mlx/backend/cuda/quantized/qmm/qmm_utils.h"

#include "cuda_jit_sources.h"

#include <cstdlib>

namespace mlx::core {

namespace {

inline auto make_cta_tiler(int m, int group_size, int tile_m_max) {
  int tile_m = std::max(16, std::min(tile_m_max, next_power_of_2(m)));
  int tile_n = 128;
  int tile_k = std::max(64, group_size);
  return cute::make_shape(tile_m, tile_n, tile_k);
}

// #637 (mlxcel overlay): on consumer Blackwell (sm_120/121, cc major >= 12)
// a 128-row CTA tile fills the SMs far better for large-M (prefill / batched)
// shapes; the upstream Ampere cap of 64 leaves them underutilized there (ncu:
// ~35-47% SM throughput). Measured on GB10 before ml-explore/mlx#4851: +38%
// prefill @8192 on llama-3.1-8b-4bit and +31% on qwen2.5-7b-4bit,
// greedy-parity identical, no decode regression (decode m=1 takes the qmv path
// and never reaches here). Other architectures keep upstream's choice: 64, or
// 128 where `use_128_row_tiles` (#4851) picks it.
inline int mlxcel_tile_m_cap(cu::Device& device) {
  return device.compute_capability_major() >= 12 ? 128 : 64;
}

// Optional env overrides retained as a tuning / escape hatch (#637 spike;
// `mlxcel tune` also writes MLXCEL_QMM_TILE_M at process start). Applied only
// to the tile that is launched, never to the stock kernel names below.
struct QmmTileOverride {
  int m;
  int n;
  int k;
  bool any() const {
    return m > 0 || n > 0 || k > 0;
  }
};

inline int qmm_tile_env(const char* name) {
  if (const char* e = std::getenv(name)) {
    int v = std::atoi(e);
    if (v > 0) {
      return v;
    }
  }
  return 0;
}

inline QmmTileOverride qmm_tile_override() {
  return {
      qmm_tile_env("MLXCEL_QMM_TILE_M"),
      qmm_tile_env("MLXCEL_QMM_TILE_N"),
      qmm_tile_env("MLXCEL_QMM_TILE_K")};
}

template <typename CtaTiler>
inline auto apply_tile_override(CtaTiler cta_tiler, const QmmTileOverride& o) {
  int tile_m = o.m > 0 ? o.m : int(cute::size<0>(cta_tiler));
  int tile_n = o.n > 0 ? o.n : int(cute::size<1>(cta_tiler));
  int tile_k = o.k > 0 ? o.k : int(cute::size<2>(cta_tiler));
  return cute::make_shape(tile_m, tile_n, tile_k);
}

// Module-name tag of an overridden tile. The full tile is in it because the
// JIT cache is keyed by module name only, and the 'o' keeps it apart from
// every stock module name.
template <typename CtaTiler>
inline std::string override_tile_tag(CtaTiler cta_tiler) {
  return fmt::format(
      "o{}x{}x{}",
      int(cute::size<0>(cta_tiler)),
      int(cute::size<1>(cta_tiler)),
      int(cute::size<2>(cta_tiler)));
}

inline int get_quantized_batch_count(const array& w) {
  return w.ndim() > 2 ? w.size() / (w.shape(-1) * w.shape(-2)) : 1;
}

bool use_128_row_tiles(int m, int n, int k, int l, cu::Device& device) {
  if (m < 512 || k < 1024) {
    return false;
  }
  int sm_count = 0;
  CHECK_CUDA_ERROR(cudaDeviceGetAttribute(
      &sm_count, cudaDevAttrMultiProcessorCount, device.cuda_device()));
  auto waves = [&](int tile_m) {
    int64_t ctas =
        int64_t(cute::ceil_div(m, tile_m)) * cute::ceil_div(n, 128) * l;
    return cute::ceil_div(ctas, int64_t(sm_count));
  };
  int64_t waves_64 = waves(64);
  return waves_64 >= 4 && 9 * waves(128) < 5 * waves_64;
}

} // namespace

void qmm_sm80(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& lhs_indices,
    const std::optional<array>& rhs_indices,
    array& out,
    int bits,
    int group_size,
    QuantizationMode mode,
    cu::CommandEncoder& encoder) {
  auto [m, n, k, l, broadcast_b] = make_problem_shape(x, w, out);
  auto tile_override = qmm_tile_override();
  bool large_tiles = !lhs_indices && !rhs_indices &&
      use_128_row_tiles(m, n, k, l, encoder.device());
  int tile_m_max = large_tiles ? 128 : mlxcel_tile_m_cap(encoder.device());
  auto cta_tiler = apply_tile_override(
      make_cta_tiler(m, group_size, tile_m_max), tile_override);
  int tile_m = cute::size<0>(cta_tiler);
  // An overridden tile can have any shape, so its module carries that one
  // kernel only.
  bool grouped_tiles =
      !tile_override.any() && !lhs_indices && !rhs_indices && tile_m >= 64;
  // Upstream builds a 128-row kernel only in the grouped module. The #637 cap
  // also builds one alone, for a gathered call on sm_120/121, and before
  // #4851 changed that kernel this module was named "m128"; "128p2" (pipeline
  // depth 2) keeps a PTX cached under the old name from being reused.
  std::string tile_tag = grouped_tiles ? std::string("64_128")
      : tile_override.any()            ? override_tile_tag(cta_tiler)
      : tile_m == 128                  ? std::string("128p2")
                                       : std::to_string(tile_m);

  // [mlxcel #910] The "r2" revision marker invalidates PTX caches compiled
  // from the pre-fix kernel source: the on-disk JIT cache is keyed by module
  // name only (no source hash), so without the marker a stale cached PTX
  // would keep serving the epilogue-race kernel after an upgrade.
  std::string module_name = fmt::format(
      "qmm_sm80_r2_tn_{}_m{}_b{}_g{}_{}",
      dtype_to_string(x.dtype()),
      tile_tag,
      bits,
      group_size,
      quantization_mode_to_string(mode));

  auto [ctype_x, ctype_q, ctype_s] = get_qmm_cutlass_types(x, bits, mode);
  auto make_kernel_name = [&](auto tiler) {
    return fmt::format(
        "mlx::core::cu::qmm_sm80_kernel<{}, {}, {}, {}, {}>",
        group_size,
        ctype_x,
        ctype_q,
        ctype_s,
        cta_tiler_to_string(tiler));
  };
  std::string kernel_name = make_kernel_name(cta_tiler);

  cu::JitModule& mod = cu::get_jit_module(encoder.device(), module_name, [&]() {
    auto kernel_names = grouped_tiles
        ? std::vector{
              make_kernel_name(make_cta_tiler(64, group_size, 64)),
              make_kernel_name(make_cta_tiler(128, group_size, 128))}
        : std::vector{kernel_name};
    return std::make_tuple(
        false, jit_source_qmm_sm80, std::move(kernel_names));
  });

  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  if (biases) {
    encoder.set_input_array(*biases);
  }
  if (lhs_indices) {
    encoder.set_input_array(*lhs_indices);
  }
  if (rhs_indices) {
    encoder.set_input_array(*rhs_indices);
  }
  encoder.set_output_array(out);

  dim3 num_blocks{
      uint32_t(cute::ceil_div(m, cute::size<0>(cta_tiler))),
      uint32_t(cute::ceil_div(n, cute::size<1>(cta_tiler))),
      uint32_t(l)};
  dim3 block_dims{uint32_t(cute::size(cu::make_tiled_mma()))};

  auto [sA_layout, sB_layout, sC_layout] = cu::make_smem_layouts(cta_tiler);
  size_t smem_bytes = std::max(
      cute::cosize(sA_layout) * x.itemsize() +
          cute::cosize(sB_layout) * bits / 8,
      cute::cosize(sC_layout) * x.itemsize());

  auto kernel = mod.get_kernel(kernel_name, [&](CUfunction kernel) {
    if (smem_bytes > 48000) {
      cuFuncSetAttribute(
          kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
    }
  });

  encoder.add_kernel_node_ex(
      kernel,
      num_blocks,
      block_dims,
      {},
      smem_bytes,
      gpu_ptr<void>(x),
      gpu_ptr<void>(w),
      gpu_ptr<void>(scales),
      biases ? gpu_ptr<void>(*biases) : nullptr,
      lhs_indices ? gpu_ptr<void>(*lhs_indices) : nullptr,
      rhs_indices ? gpu_ptr<void>(*rhs_indices) : nullptr,
      gpu_ptr<void>(out),
      m,
      n,
      k,
      l,
      broadcast_b);
}

bool supports_gather_qmm_rhs_sm80(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const array& out,
    bool transpose,
    int bits,
    int group_size,
    QuantizationMode mode,
    cu::Device& device) {
  int out_m = out.ndim() > 1 ? out.shape(-2) : 1;
  if (out_m != 1) {
    return false;
  }
  if (!supports_qmm_sm80(
          x,
          w,
          scales,
          biases,
          out,
          transpose,
          bits,
          group_size,
          mode,
          device)) {
    return false;
  }

  int rows = out.size() / out.shape(-1);
  int input_rows = x.size() / x.shape(-1);
  int group_count = get_quantized_batch_count(w);
  return input_rows == rows && rows >= 16 && group_count > 0 &&
      rows / group_count >= 4;
}

void gather_qmm_rhs_sm80(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const array& rhs_indices,
    array& out,
    int bits,
    int group_size,
    QuantizationMode mode,
    cu::CommandEncoder& encoder) {
  int m = x.size() / x.shape(-1);
  int n = out.shape(-1);
  int k = x.shape(-1);
  int group_count = get_quantized_batch_count(w);
  auto tile_override = qmm_tile_override();
  auto cta_tiler = apply_tile_override(
      make_cta_tiler(m, group_size, mlxcel_tile_m_cap(encoder.device())),
      tile_override);
  std::string tile_tag = tile_override.any()
      ? override_tile_tag(cta_tiler)
      : std::to_string(cute::size<0>(cta_tiler));

  // [mlxcel] The "r2" revision marker invalidates PTX caches compiled before
  // ml-explore/mlx#4851 changed the 128-row kernel (pipeline depth 2 and a
  // 1x4 MMA layout). The launcher below sizes shared memory from the current
  // header, so a cached pre-#4851 m128 module, which sm_120/121 builds by the
  // #637 cap above, would run with the wrong shared-memory size.

  std::string module_name = fmt::format(
      "gather_qmm_rhs_sm80_r2_tn_{}_m{}_b{}_g{}_{}",
      dtype_to_string(x.dtype()),
      tile_tag,
      bits,
      group_size,
      quantization_mode_to_string(mode));

  auto [ctype_x, ctype_q, ctype_s] = get_qmm_cutlass_types(x, bits, mode);
  std::string kernel_name = fmt::format(
      "mlx::core::cu::qmm_sm80_rhs_kernel<{}, {}, {}, {}, {}>",
      group_size,
      ctype_x,
      ctype_q,
      ctype_s,
      cta_tiler_to_string(cta_tiler));

  cu::JitModule& mod = cu::get_jit_module(encoder.device(), module_name, [&]() {
    return std::make_tuple(
        false, jit_source_qmm_sm80, std::vector{kernel_name});
  });

  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  if (biases) {
    encoder.set_input_array(*biases);
  }
  encoder.set_input_array(rhs_indices);
  encoder.set_output_array(out);

  dim3 num_blocks{
      uint32_t(cute::ceil_div(m, cute::size<0>(cta_tiler))),
      uint32_t(cute::ceil_div(n, cute::size<1>(cta_tiler))),
      1};
  dim3 block_dims{uint32_t(cute::size(cu::make_tiled_mma()))};

  auto [sA_layout, sB_layout, sC_layout] = cu::make_smem_layouts(cta_tiler);
  size_t smem_bytes = std::max(
      cute::cosize(sA_layout) * x.itemsize() +
          cute::cosize(sB_layout) * bits / 8,
      cute::cosize(sC_layout) * x.itemsize());

  auto kernel = mod.get_kernel(kernel_name, [&](CUfunction kernel) {
    if (smem_bytes > 48000) {
      cuFuncSetAttribute(
          kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
    }
  });

  encoder.add_kernel_node_ex(
      kernel,
      num_blocks,
      block_dims,
      {},
      smem_bytes,
      gpu_ptr<void>(x),
      gpu_ptr<void>(w),
      gpu_ptr<void>(scales),
      biases ? gpu_ptr<void>(*biases) : nullptr,
      gpu_ptr<void>(rhs_indices),
      gpu_ptr<void>(out),
      m,
      n,
      k,
      group_count);
}

} // namespace mlx::core
