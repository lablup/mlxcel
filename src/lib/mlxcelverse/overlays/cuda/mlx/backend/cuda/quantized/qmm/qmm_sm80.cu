// Copyright © 2026 Apple Inc.
// Patched by mlxcel.
// Modified from upstream MLX de54280a69d82dbdb0e7394b696773e7961317cc mlx/backend/cuda/quantized/qmm/qmm_sm80.cu
// Changes:
// (1) MLXCEL_QMM_TILE_{M,N,K} env overrides (the #637 spike's escape hatch,
//     also written by `mlxcel tune`) applied to the launched tile only
//     (apply_tile_override), under a module name of their own. An N or K tile
//     that does not divide its dimension is ignored (lablup/mlxcel#4373). The
//     CTA tile_m cap itself is upstream's (`large_tiles ? 128 : 64`): #637's
//     128 cap on sm_120/121 was dropped at this pin, because after
//     ml-explore/mlx#4851 it no longer sped up 2048- or 8192-token prefill on
//     GB10 (lablup/mlxcel#3517);
// (2) a revision in the JIT module names, "qmm_sm80_r4" and
//     "gather_qmm_rhs_sm80_r3", because the PTX cache is keyed by module name
//     only, not by a source hash. Raise it with every change of
//     device/qmm_sm80.cuh: #910 (shared-memory epilogue race) and #4369 (loads
//     past the last K tile) must not be served from an older cache. r4/r3 is
//     the source with ml-explore/mlx#4853's expert-tile kernel.

#include "mlx/backend/cuda/device/qmm_sm80.cuh"

#include "mlx/backend/cuda/cutlass_utils.cuh"
#include "mlx/backend/cuda/jit_module.h"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/cuda/quantized/qmm/qmm.h"
#include "mlx/backend/cuda/quantized/qmm/qmm_utils.h"

#include "cuda_jit_sources.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>

#include <cub/block/block_scan.cuh>

namespace mlx::core {

namespace cu {

__device__ int first_row_of(const uint32_t* indices, int rows, uint32_t expert) {
  int lo = 0;
  int hi = rows;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (indices[mid] < expert) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

constexpr int expert_tiles_block_dim = 256;

__global__ void gather_expert_tiles(
    const uint32_t* indices,
    uint32_t* starts,
    uint32_t* prefix,
    int rows,
    int experts,
    int tile_m) {
  using BlockScan = cub::BlockScan<uint32_t, expert_tiles_block_dim>;
  __shared__ typename BlockScan::TempStorage temp;
  uint32_t total = 0;
  for (int first = 0; first <= experts; first += expert_tiles_block_dim) {
    int expert = first + threadIdx.x;
    int start = rows;
    uint32_t tiles = 0;
    if (expert < experts) {
      start = first_row_of(indices, rows, expert);
      int end = first_row_of(indices, rows, expert + 1);
      tiles = (end - start + tile_m - 1) / tile_m;
    }
    uint32_t offset;
    uint32_t block_tiles;
    BlockScan(temp).ExclusiveSum(tiles, offset, block_tiles);
    if (expert <= experts) {
      starts[expert] = start;
      prefix[expert] = total + offset;
    }
    total += block_tiles;
    __syncthreads();
  }
}

} // namespace cu

namespace {

inline auto make_cta_tiler(
    int m,
    int group_size,
    int tile_m_max,
    int tile_n = 128) {
  int tile_m = std::max(16, std::min(tile_m_max, next_power_of_2(m)));
  int tile_k = std::max(64, group_size);
  return cute::make_shape(tile_m, tile_n, tile_k);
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

// [mlxcel #4373] The kernel checks its row index only. A K tile that does not
// divide K reads past each row, and an N tile that does not divide N also
// writes past each output row. Such an override counts as unset.
inline int
qmm_dividing_tile_env(const char* name, int dim, std::once_flag& warned) {
  int tile = qmm_tile_env(name);
  if (tile > 0 && dim % tile != 0) {
    std::call_once(warned, [&] {
      std::fprintf(
          stderr,
          "[mlxcel] %s=%d ignored: it does not divide the dimension %d. The "
          "stock tile is used here and for every other such product.\n",
          name,
          tile,
          dim);
    });
    return 0;
  }
  return tile;
}

inline QmmTileOverride qmm_tile_override(int n, int k) {
  static std::once_flag warned_n;
  static std::once_flag warned_k;
  return {
      qmm_tile_env("MLXCEL_QMM_TILE_M"),
      qmm_dividing_tile_env("MLXCEL_QMM_TILE_N", n, warned_n),
      qmm_dividing_tile_env("MLXCEL_QMM_TILE_K", k, warned_k)};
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

inline int64_t get_quantized_batch_count(const array& w) {
  return w.ndim() > 2
      ? w.size() / (int64_t(w.shape(-1)) * w.shape(-2))
      : 1;
}

bool supports_expert_tiles(
    const array& x,
    const array& w,
    const array& scales,
    const array& out,
    bool transpose,
    QuantizationMode mode,
    cu::Device& device) {
  if (device.compute_capability_major() < 8 ||
      mode != QuantizationMode::Nvfp4) {
    return false;
  }
  if (x.dtype() != float16 && x.dtype() != bfloat16) {
    return false;
  }
  if (!transpose || !w.flags().row_contiguous ||
      !scales.flags().row_contiguous) {
    return false;
  }
  int n = out.shape(-1);
  int k = x.shape(-1);
  constexpr int tile_k = 64;
  constexpr int min_k_tiles = 3;
  constexpr int max_grid_yz_dim = 65535;
  // CuTe scale products and sliced offsets must fit signed int.
  if (n % 64 != 0 || k % tile_k != 0 || k / tile_k < min_k_tiles ||
      n / 64 > max_grid_yz_dim || int64_t(n) * k > INT32_MAX) {
    return false;
  }
  if (x.size() > INT32_MAX || out.size() > INT32_MAX ||
      scales.size() > INT32_MAX) {
    return false;
  }
  constexpr int min_output_elements = 65536;
  return out.size() >= min_output_elements;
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
  auto tile_override = qmm_tile_override(n, k);
  bool large_tiles = !lhs_indices && !rhs_indices &&
      use_128_row_tiles(m, n, k, l, encoder.device());
  auto cta_tiler = apply_tile_override(
      make_cta_tiler(m, group_size, large_tiles ? 128 : 64), tile_override);
  int tile_m = cute::size<0>(cta_tiler);
  // An overridden tile can have any shape, so its module carries that one
  // kernel only.
  bool grouped_tiles =
      !tile_override.any() && !lhs_indices && !rhs_indices && tile_m >= 64;
  std::string tile_tag = grouped_tiles ? std::string("64_128")
      : tile_override.any()            ? override_tile_tag(cta_tiler)
                                       : std::to_string(tile_m);

  // [mlxcel #910, #4369] The revision marker invalidates PTX caches compiled
  // from an earlier kernel source; see change (2) in the file header.
  std::string module_name = fmt::format(
      "qmm_sm80_r4_tn_{}_m{}_b{}_g{}_{}",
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
  if (out.shape(-1) % 128 != 0) {
    if (!supports_expert_tiles(x, w, scales, out, transpose, mode, device)) {
      return false;
    }
  } else if (!supports_qmm_sm80(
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

  int64_t rows = out.size() / out.shape(-1);
  int64_t input_rows = x.size() / x.shape(-1);
  int64_t group_count = get_quantized_batch_count(w);
  if (rows > INT32_MAX || group_count >= INT32_MAX) {
    return false;
  }
  int min_rows_per_expert = out.shape(-1) % 128 == 0 ? 4 : 16;
  return input_rows == rows && rows >= 16 && group_count > 0 &&
      rows / group_count >= min_rows_per_expert;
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
  bool expert_tiles = n % 128 != 0;
  // The expert-tile kernel picks its own row tiles per expert, so the tile
  // overrides do not apply to it.
  auto tile_override = expert_tiles ? QmmTileOverride{} : qmm_tile_override(n, k);
  auto cta_tiler = apply_tile_override(
      expert_tiles ? make_cta_tiler(m / group_count, group_size, 64, 64)
                   : make_cta_tiler(m, group_size, 64),
      tile_override);
  std::string tile_tag = tile_override.any()
      ? override_tile_tag(cta_tiler)
      : std::to_string(cute::size<0>(cta_tiler));

  std::string module_name = fmt::format(
      "gather_qmm_rhs_sm80_r3_tn_{}_m{}_b{}_g{}_{}",
      dtype_to_string(x.dtype()),
      tile_tag,
      bits,
      group_size,
      quantization_mode_to_string(mode));
  if (expert_tiles) {
    module_name += "_n64";
  }

  auto [ctype_x, ctype_q, ctype_s] = get_qmm_cutlass_types(x, bits, mode);
  std::string kernel_name = fmt::format(
      "mlx::core::cu::{}<{}, {}, {}, {}, {}>",
      expert_tiles ? "qmm_sm80_rhs_expert_kernel" : "qmm_sm80_rhs_kernel",
      group_size,
      ctype_x,
      ctype_q,
      ctype_s,
      cta_tiler_to_string(cta_tiler));

  cu::JitModule& mod = cu::get_jit_module(encoder.device(), module_name, [&]() {
    return std::make_tuple(
        false, jit_source_qmm_sm80, std::vector{kernel_name});
  });

  std::optional<array> starts;
  std::optional<array> prefix;
  int64_t tile_m = cute::size<0>(cta_tiler);
  int64_t row_blocks = (int64_t(m) + tile_m - 1) / tile_m;
  if (expert_tiles) {
    starts = array({group_count + 1}, uint32, nullptr, {});
    prefix = array({group_count + 1}, uint32, nullptr, {});
    starts->set_data(cu::malloc_async(starts->nbytes(), encoder));
    prefix->set_data(cu::malloc_async(prefix->nbytes(), encoder));
    encoder.set_input_array(rhs_indices);
    encoder.set_output_array(*starts);
    encoder.set_output_array(*prefix);
    encoder.add_kernel_node(
        &cu::gather_expert_tiles,
        1,
        cu::expert_tiles_block_dim,
        gpu_ptr<uint32_t>(rhs_indices),
        gpu_ptr<uint32_t>(*starts),
        gpu_ptr<uint32_t>(*prefix),
        m,
        group_count,
        int(cute::size<0>(cta_tiler)));

    encoder.set_input_array(*starts);
    encoder.set_input_array(*prefix);
    encoder.add_temporary(*starts);
    encoder.add_temporary(*prefix);
    // Each expert ends in at most one partial tile.
    row_blocks = std::min<int64_t>(m, row_blocks + std::min(m, group_count) - 1);
  }

  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  if (biases) {
    encoder.set_input_array(*biases);
  }
  encoder.set_input_array(rhs_indices);
  encoder.set_output_array(out);

  dim3 num_blocks{
      uint32_t(row_blocks),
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

  if (expert_tiles) {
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
        gpu_ptr<uint32_t>(*starts),
        gpu_ptr<uint32_t>(*prefix),
        gpu_ptr<void>(out),
        m,
        n,
        k,
        group_count);
  } else {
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
}

} // namespace mlx::core
