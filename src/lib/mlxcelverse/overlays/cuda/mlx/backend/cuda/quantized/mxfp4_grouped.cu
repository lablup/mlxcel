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
//
// The grouped CUTLASS construction is adapted from NVIDIA CUTLASS example
// 79d, Copyright NVIDIA Corporation and affiliates, BSD-3-Clause. See the
// top-level NOTICE. It uses MXFP4 (group-32 UE8M0 scales) on both operands.

#include "mlx/backend/cuda/quantized/mxfp4_grouped.h"

#include "mlx/backend/cuda/device/utils.cuh"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/cuda/quantized/fp4_capability.h"
#include "mlx/dtype_utils.h"

#include <cooperative_groups.h>
#include <cute/tensor.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/operations.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/kernel_hardware_info.h>

#include <algorithm>
#include <climits>
#include <type_traits>

namespace mlx::core {

namespace cu::mxfp4_grouped {

namespace cg = cooperative_groups;

constexpr int kRowPad = 128;
constexpr int kThreads = 128;
constexpr int kMaxGridY = 65535;

__global__ void zero_bytes(uint8_t* data, int64_t size) {
  for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       index < size;
       index += int64_t(gridDim.x) * blockDim.x) {
    data[index] = 0;
  }
}

template <typename Id>
__global__ void sorted_layout(
    const Id* ids,
    int pairs,
    int experts,
    int32_t* rows,
    int32_t* padded_offsets,
    int32_t* compact_offsets) {
  auto block = cg::this_thread_block();
  extern __shared__ int32_t shared[];
  int32_t* ends = shared;
  int32_t* valid = shared + experts;
  const int lane = block.thread_rank();
  if (lane < experts) {
    ends[lane] = 0;
  }
  if (lane == 0) {
    *valid = 1;
  }
  block.sync();

  // The ids are sorted by the Rust gather_sort path. Fill the cumulative end
  // of every observed expert and every empty gap in one device pass.
  for (int p = lane; p < pairs; p += block.num_threads()) {
    int current = static_cast<int>(ids[p]);
    int next = p + 1 < pairs ? static_cast<int>(ids[p + 1]) : experts;
    if (current < 0 || current >= experts || next < current) {
      atomicExch(valid, 0);
      continue;
    }
    next = min(next, experts);
    while (current < next) {
      ends[current++] = p + 1;
    }
  }
  block.sync();

  if (lane == 0) {
    if (!*valid) {
      for (int e = 0; e < experts; ++e) {
        rows[e] = 0;
        compact_offsets[e] = 0;
        padded_offsets[e] = 0;
      }
      return;
    }
    int32_t compact = 0;
    int32_t padded = 0;
    for (int e = 0; e < experts; ++e) {
      const int32_t end = ends[e];
      const int32_t count = end > compact ? end - compact : 0;
      rows[e] = count;
      compact_offsets[e] = compact;
      padded_offsets[e] = padded;
      compact = end;
      padded += ((count + kRowPad - 1) / kRowPad) * kRowPad;
    }
  }
}

__device__ __forceinline__ int64_t tiled_scale_offset(int64_t row, int col, int cols4) {
  const int64_t word =
      ((row / 128) * (cols4 / 4) + col / 4) * 128 +
      (row % 32) * 4 + ((row / 32) % 4);
  return word * 4 + (col % 4);
}

__device__ __forceinline__ uint8_t encode_e2m1(float value) {
  const uint8_t sign = signbit(value) ? 8 : 0;
  const float magnitude = fabsf(value);
  uint8_t code;
  if (magnitude <= 0.25f) {
    code = 0;
  } else if (magnitude < 0.75f) {
    code = 1;
  } else if (magnitude <= 1.25f) {
    code = 2;
  } else if (magnitude < 1.75f) {
    code = 3;
  } else if (magnitude <= 2.5f) {
    code = 4;
  } else if (magnitude < 3.5f) {
    code = 5;
  } else if (magnitude <= 5.0f) {
    code = 6;
  } else {
    code = 7;
  }
  return sign | code;
}

template <typename T, typename Id>
__global__ void quantize_sorted(
    const T* x,
    const Id* ids,
    const int32_t* padded_offsets,
    const int32_t* compact_offsets,
    int pairs,
    int experts,
    int reduction_features,
    int64_t padded_rows,
    uint8_t* packed,
    uint8_t* scales,
    int groups4) {
  const int group = blockIdx.x * blockDim.x + threadIdx.x;
  const int groups = reduction_features / 32;
  if (group >= groups) {
    return;
  }
  for (int64_t pair = blockIdx.y; pair < pairs; pair += gridDim.y) {
    const int expert = static_cast<int>(ids[pair]);
    if (expert < 0 || expert >= experts) {
      continue;
    }
    const int64_t slot = int64_t(padded_offsets[expert]) +
        pair - compact_offsets[expert];
    if (slot < 0 || slot >= padded_rows) {
      continue;
    }
    float values[32];
    float amax = 0.0f;
    bool finite = true;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      values[j] = static_cast<float>(x[pair * reduction_features + group * 32 + j]);
      finite &= isfinite(values[j]);
      amax = fmaxf(amax, fabsf(values[j]));
    }
    uint8_t scale_code = 0;
    float inverse_scale = 0.0f;
    if (!finite) {
      scale_code = 0xff;
    } else if (amax != 0.0f) {
      int exponent = 0;
      const float mantissa = frexpf(amax, &exponent);
      int scale_exponent = mantissa <= 0.75f ? exponent - 3 : exponent - 2;
      scale_exponent = max(-127, min(127, scale_exponent));
      scale_code = static_cast<uint8_t>(scale_exponent + 127);
      inverse_scale = ldexpf(1.0f, -scale_exponent);
    }
    scales[tiled_scale_offset(slot, group, groups4)] = scale_code;
    uint8_t* dst = packed + slot * (reduction_features / 2) + group * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint8_t lo = finite ? encode_e2m1(values[2 * j] * inverse_scale) : 0;
      const uint8_t hi = finite ? encode_e2m1(values[2 * j + 1] * inverse_scale) : 0;
      dst[j] = lo | (hi << 4);
    }
  }
}

__global__ void tile_weight_scales(
    const uint8_t* src,
    int output_features,
    int groups,
    int output_padded,
    int groups4,
    uint8_t* dst) {
  const int group = blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t expert = blockIdx.z;
  if (group >= groups4) {
    return;
  }
  for (int row = blockIdx.y; row < output_padded; row += gridDim.y) {
    const uint8_t value = row < output_features && group < groups
        ? src[(expert * output_features + row) * groups + group]
        : 0;
    dst[expert * int64_t(output_padded) * groups4 +
        tiled_scale_offset(row, group, groups4)] = value;
  }
}

using namespace cute;
using ProblemShape = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;
using ElementInput = cutlass::float_e2m1_t;
using ElementA = cutlass::mx_float4_t<ElementInput>;
using ElementB = cutlass::mx_float4_t<ElementInput>;
using ElementAccumulator = float;
using ElementCompute = float;
using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
using ClusterShape = cute::Shape<_1, _1, _1>;

template <typename Arch, typename ElementD>
struct GroupedGemm {
  using Tile = std::conditional_t<
      std::is_same_v<Arch, cutlass::arch::Sm120>,
      cute::Shape<_128, _128, _128>,
      cute::Shape<_128, _64, _256>>;
  // CUTLASS 4.4.2's SM100 auto schedules build a dense GEMM even with
  // pointer layouts. Both sides of this one-SM tile need the per-expert
  // pointer arrays in GroupTable. SM120 infers them from the layouts.
  using EpilogueSchedule = std::conditional_t<
      std::is_same_v<Arch, cutlass::arch::Sm100>,
      cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm,
      cutlass::epilogue::collective::EpilogueScheduleAuto>;
  using MainloopSchedule = std::conditional_t<
      std::is_same_v<Arch, cutlass::arch::Sm100>,
      cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmMxf4Sm100,
      cutlass::gemm::collective::KernelScheduleAuto>;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
  using Fusion = cutlass::epilogue::fusion::
      LinearCombination<ElementD, ElementCompute, ElementD, ElementCompute>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      Arch,
      OperatorClass,
      Tile,
      ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator,
      ElementAccumulator,
      ElementD,
      cutlass::layout::RowMajor*,
      AlignmentD,
      ElementD,
      cutlass::layout::RowMajor*,
      AlignmentD,
      EpilogueSchedule,
      Fusion>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      Arch,
      OperatorClass,
      ElementA,
      cutlass::layout::RowMajor*,
      32,
      ElementB,
      cutlass::layout::ColumnMajor*,
      32,
      ElementAccumulator,
      Tile,
      ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
      MainloopSchedule>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, Mainloop, Epilogue>;
  using StrideA = typename Kernel::InternalStrideA;
  using StrideB = typename Kernel::InternalStrideB;
  using StrideD = typename Kernel::InternalStrideD;
  using LayoutSFA = typename Kernel::CollectiveMainloop::InternalLayoutSFA;
  using LayoutSFB = typename Kernel::CollectiveMainloop::InternalLayoutSFB;
  using ScaleConfig = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using UnderlyingShape = typename ProblemShape::UnderlyingProblemShape;
};

template <class Stride>
__device__ __forceinline__ Stride packed_stride(Stride stride, int rows, int cols) {
  // Pointer-array grouped kernels expose CUTLASS's normalized internal
  // strides: A, the transposed logical B, and D are all packed as
  // Stride<int64_t, _1, _0>. This mirrors make_cute_packed_stride(...,
  // {rows, cols, 1}) without pulling host-only helpers into device setup.
  using Leading = std::remove_reference_t<decltype(cute::get<0>(stride))>;
  cute::get<0>(stride) = static_cast<Leading>(cols);
  (void)rows;
  return stride;
}

template <class G>
struct GroupTable {
  typename G::UnderlyingShape* shapes;
  const typename G::Kernel::ElementA** a;
  const typename G::Kernel::ElementB** b;
  const cutlass::float_ue8m0_t** sfa;
  const cutlass::float_ue8m0_t** sfb;
  typename G::Kernel::ElementD** d;
  typename G::StrideA* stride_a;
  typename G::StrideB* stride_b;
  typename G::StrideD* stride_d;
  typename G::LayoutSFA* layout_sfa;
  typename G::LayoutSFB* layout_sfb;
};

struct GroupInputs {
  const uint8_t* packed_x;
  const uint8_t* scales_x;
  const uint8_t* weight;
  const uint8_t* scales_w;
  const int32_t* rows;
  const int32_t* padded_offsets;
  const int32_t* compact_offsets;
  void* out;
  int experts;
  int n;
  int k;
  int output_padded;
  int groups4;
  int output_itemsize;
  int64_t output_bytes;
  uint4* gemm_workspace;
  int64_t gemm_workspace_words;
};

template <class G>
struct TableLayout {
  int64_t shape, a, b, sfa, sfb, d, sa, sb, sd, lsfa, lsfb, bytes;
  explicit TableLayout(int groups) {
    int64_t cursor = 0;
    auto take = [&](int64_t each) {
      const int64_t offset = cursor;
      cursor += (each * groups + 255) / 256 * 256;
      return offset;
    };
    shape = take(sizeof(typename G::UnderlyingShape));
    a = take(sizeof(void*));
    b = take(sizeof(void*));
    sfa = take(sizeof(void*));
    sfb = take(sizeof(void*));
    d = take(sizeof(void*));
    sa = take(sizeof(typename G::StrideA));
    sb = take(sizeof(typename G::StrideB));
    sd = take(sizeof(typename G::StrideD));
    lsfa = take(sizeof(typename G::LayoutSFA));
    lsfb = take(sizeof(typename G::LayoutSFB));
    bytes = cursor;
  }
  GroupTable<G> at(uint8_t* base) const {
    using K = typename G::Kernel;
    return {
        reinterpret_cast<typename G::UnderlyingShape*>(base + shape),
        reinterpret_cast<const typename K::ElementA**>(base + a),
        reinterpret_cast<const typename K::ElementB**>(base + b),
        reinterpret_cast<const cutlass::float_ue8m0_t**>(base + sfa),
        reinterpret_cast<const cutlass::float_ue8m0_t**>(base + sfb),
        reinterpret_cast<typename K::ElementD**>(base + d),
        reinterpret_cast<typename G::StrideA*>(base + sa),
        reinterpret_cast<typename G::StrideB*>(base + sb),
        reinterpret_cast<typename G::StrideD*>(base + sd),
        reinterpret_cast<typename G::LayoutSFA*>(base + lsfa),
        reinterpret_cast<typename G::LayoutSFB*>(base + lsfb)};
  }
};

template <class G>
__global__ void setup_groups(GroupTable<G> table, GroupInputs in) {
  for (int64_t word = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       word < in.gemm_workspace_words;
       word += int64_t(gridDim.x) * blockDim.x) {
    in.gemm_workspace[word] = make_uint4(0, 0, 0, 0);
  }
  // Invalid or descending route vectors fail closed to an all-zero result.
  // The layout kernel writes zero rows for every group, so CUTLASS cannot
  // dereference a missing activation slot; clearing output here also prevents
  // unwritten rows from exposing stale cudaMallocAsync contents.
  for (int64_t byte = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       byte < in.output_bytes;
       byte += int64_t(gridDim.x) * blockDim.x) {
    static_cast<uint8_t*>(in.out)[byte] = 0;
  }
  const int expert = blockIdx.x * blockDim.x + threadIdx.x;
  if (expert >= in.experts) {
    return;
  }
  const int rows = in.rows[expert];
  const int64_t padded = in.padded_offsets[expert];
  const int64_t compact = in.compact_offsets[expert];
  table.shapes[expert] = typename G::UnderlyingShape{rows, in.n, in.k};
  table.a[expert] = reinterpret_cast<const typename G::Kernel::ElementA*>(
      in.packed_x + padded * (in.k / 2));
  table.b[expert] = reinterpret_cast<const typename G::Kernel::ElementB*>(
      in.weight + int64_t(expert) * in.n * (in.k / 2));
  table.sfa[expert] = reinterpret_cast<const cutlass::float_ue8m0_t*>(
      in.scales_x + (padded / 128) * int64_t(in.groups4) * 128);
  table.sfb[expert] = reinterpret_cast<const cutlass::float_ue8m0_t*>(
      in.scales_w + int64_t(expert) * in.output_padded * in.groups4);
  table.d[expert] = reinterpret_cast<typename G::Kernel::ElementD*>(
      static_cast<uint8_t*>(in.out) + compact * in.n * in.output_itemsize);
  table.stride_a[expert] = packed_stride(typename G::StrideA{}, rows, in.k);
  table.stride_b[expert] = packed_stride(typename G::StrideB{}, in.n, in.k);
  table.stride_d[expert] = packed_stride(typename G::StrideD{}, rows, in.n);
  table.layout_sfa[expert] = G::ScaleConfig::tile_atom_to_shape_SFA(
      cute::make_shape(rows, in.n, in.k, 1));
  table.layout_sfb[expert] = G::ScaleConfig::tile_atom_to_shape_SFB(
      cute::make_shape(rows, in.n, in.k, 1));
}

inline int sm_count(int device) {
  return cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device);
}

template <class G>
typename G::Kernel::Arguments make_args(const GroupTable<G>& table, int groups, int device) {
  typename G::Kernel::Arguments args;
  decltype(args.epilogue.thread) fusion{};
  fusion.alpha = 1.0f;
  fusion.beta = 0.0f;
  cutlass::KernelHardwareInfo hardware;
  hardware.device_id = device;
  hardware.sm_count = sm_count(device);
  typename G::Kernel::TileSchedulerArguments scheduler;
  args = {
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {groups, table.shapes, nullptr},
      {table.a, table.stride_a, table.b, table.stride_b,
       table.sfa, table.layout_sfa, table.sfb, table.layout_sfb},
      {fusion, nullptr, table.stride_d, table.d, table.stride_d},
      hardware,
      scheduler};
  return args;
}

template <class G>
int64_t workspace_bytes_for(int groups, int device) {
  const TableLayout<G> layout(groups);
  auto args = make_args<G>(layout.at(nullptr), groups, device);
  const int64_t kernel = int64_t(G::Kernel::get_workspace_size(args));
  return layout.bytes + (kernel + 255) / 256 * 256;
}

template <typename Arch, typename Output, class Declare>
bool launch_grouped(
    GroupInputs in,
    array& workspace,
    CommandEncoder& encoder,
    const Declare& declare) {
  using G = GroupedGemm<Arch, Output>;
  using Kernel = typename G::Kernel;
  const int device = encoder.device().cuda_device();
  const TableLayout<G> layout(in.experts);
  if (int64_t(workspace.nbytes()) < workspace_bytes_for<G>(in.experts, device)) {
    return false;
  }
  uint8_t* base = gpu_ptr<uint8_t>(workspace);
  auto table = layout.at(base);
  auto args = make_args<G>(table, in.experts, device);
  if (!Kernel::can_implement(args)) {
    return false;
  }
  const int64_t kernel_workspace = int64_t(Kernel::get_workspace_size(args));
  in.gemm_workspace = reinterpret_cast<uint4*>(base + layout.bytes);
  in.gemm_workspace_words = (kernel_workspace + 15) / 16;
  const int setup_blocks = int(std::max<int64_t>(
      (in.experts + kThreads - 1) / kThreads,
      std::min<int64_t>(
          (std::max(in.gemm_workspace_words, in.output_bytes) + kThreads - 1) /
              kThreads,
          1024)));
  // CommandEncoder consumes the declared buffers when each node is added.
  // Both declarations are required: the GEMM reads the device table written
  // by setup_groups, so workspace is the graph edge that orders the nodes.
  declare();
  encoder.add_kernel_node(setup_groups<G>, dim3(setup_blocks), dim3(kThreads), table, in);

  auto params = Kernel::to_underlying_arguments(args, base + layout.bytes);
  const dim3 grid = Kernel::get_grid_shape(params);
  const dim3 block = Kernel::get_block_shape();
  constexpr int shared = Kernel::SharedStorageSize;
  auto kernel = cutlass::device_kernel<Kernel>;
  static const bool attribute_set = [&] {
    CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    return true;
  }();
  (void)attribute_set;
  declare();
  encoder.add_kernel_node_ex(
      kernel, grid, block, dim3{1, 1, 1}, uint32_t(shared), params);
  return true;
}

} // namespace cu::mxfp4_grouped

int64_t mlxcel_mxfp4_grouped_padded_rows(int64_t pairs, int experts) {
  if (pairs < 1 || experts < 1) {
    return 0;
  }
  const int64_t nonempty = std::min<int64_t>(pairs, experts);
  const int64_t upper = pairs + int64_t(cu::mxfp4_grouped::kRowPad - 1) * nonempty;
  return ((upper + cu::mxfp4_grouped::kRowPad - 1) /
          cu::mxfp4_grouped::kRowPad) * cu::mxfp4_grouped::kRowPad;
}

bool mlxcel_mxfp4_grouped_compiled() {
#if (defined(MLXCEL_FP4_MX_DENSE_SM100_TARGET) && defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)) || \
    (defined(MLXCEL_FP4_MX_DENSE_SM103_TARGET) && defined(CUTLASS_ARCH_MMA_SM103_SUPPORTED)) || \
    (defined(MLXCEL_FP4_MX_DENSE_SM110_TARGET) && defined(CUTLASS_ARCH_MMA_SM110_SUPPORTED)) || \
    (defined(MLXCEL_FP4_MX_DENSE_SM120_TARGET) && defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)) || \
    (defined(MLXCEL_FP4_MX_DENSE_SM121_TARGET) && defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED))
  return true;
#else
  return false;
#endif
}

void mlxcel_mxfp4_grouped_layout(
    const array& sorted_ids,
    array& rows,
    array& padded_row_offsets,
    array& compact_output_offsets,
    int pairs,
    int experts,
    cu::CommandEncoder& encoder) {
  encoder.set_input_array(sorted_ids);
  encoder.set_output_array(rows);
  encoder.set_output_array(padded_row_offsets);
  encoder.set_output_array(compact_output_offsets);
  const dim3 block(experts);
  if (sorted_ids.dtype() == uint32) {
    encoder.add_kernel_node_ex(
        cu::mxfp4_grouped::sorted_layout<uint32_t>,
        dim3(1), block, {}, (experts + 1) * sizeof(int32_t),
        gpu_ptr<uint32_t>(sorted_ids), pairs, experts,
        gpu_ptr<int32_t>(rows), gpu_ptr<int32_t>(padded_row_offsets),
        gpu_ptr<int32_t>(compact_output_offsets));
  } else {
    encoder.add_kernel_node_ex(
        cu::mxfp4_grouped::sorted_layout<int32_t>,
        dim3(1), block, {}, (experts + 1) * sizeof(int32_t),
        gpu_ptr<int32_t>(sorted_ids), pairs, experts,
        gpu_ptr<int32_t>(rows), gpu_ptr<int32_t>(padded_row_offsets),
        gpu_ptr<int32_t>(compact_output_offsets));
  }
}

bool mlxcel_mxfp4_grouped_quantize(
    const array& x,
    const array& sorted_ids,
    const array& padded_row_offsets,
    const array& compact_output_offsets,
    array& packed,
    array& tiled_scales,
    int pairs,
    int64_t padded_rows,
    int reduction_features,
    cu::CommandEncoder& encoder) {
  if (reduction_features % 32 != 0 ||
      (x.dtype() != bfloat16 && x.dtype() != float16)) {
    return false;
  }
  // CUTLASS's tiled scale layout owns physical padding in both dimensions.
  // Quantization below writes only routed rows and logical K/32 groups; clear
  // the whole plane first so K tails (90 -> 92 for GPT-OSS 2880) and padded
  // expert rows cannot retain 0xff or another stale UE8M0 code across launches.
  int64_t scale_bytes = tiled_scales.size();
  const int clear_blocks = int(std::min<int64_t>(
      (scale_bytes + cu::mxfp4_grouped::kThreads - 1) /
          cu::mxfp4_grouped::kThreads,
      cu::mxfp4_grouped::kMaxGridY));
  encoder.set_output_array(tiled_scales);
  encoder.add_kernel_node(
      cu::mxfp4_grouped::zero_bytes,
      dim3(clear_blocks), dim3(cu::mxfp4_grouped::kThreads),
      gpu_ptr<uint8_t>(tiled_scales), scale_bytes);

  encoder.set_input_array(x);
  encoder.set_input_array(sorted_ids);
  encoder.set_input_array(padded_row_offsets);
  encoder.set_input_array(compact_output_offsets);
  // The clear and pack are separate command-graph nodes. Declaring the scale
  // plane as both input and output makes its initialization the dependency.
  encoder.set_input_array(tiled_scales);
  encoder.set_output_array(packed);
  encoder.set_output_array(tiled_scales);
  const int groups = reduction_features / 32;
  const int groups4 = ((groups + 3) / 4) * 4;
  const dim3 grid((groups + cu::mxfp4_grouped::kThreads - 1) /
                      cu::mxfp4_grouped::kThreads,
                  std::min(pairs, cu::mxfp4_grouped::kMaxGridY));
  const dim3 block(cu::mxfp4_grouped::kThreads);
  int experts = padded_row_offsets.shape(0);
  int mutable_groups4 = groups4;
  dispatch_float_types(x.dtype(), "mlxcel_mxfp4_grouped_quantize", [&](auto type_tag) {
    using T = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
      if (sorted_ids.dtype() == uint32) {
        encoder.add_kernel_node(
            cu::mxfp4_grouped::quantize_sorted<T, uint32_t>, grid, block,
            gpu_ptr<T>(x), gpu_ptr<uint32_t>(sorted_ids),
            gpu_ptr<int32_t>(padded_row_offsets),
            gpu_ptr<int32_t>(compact_output_offsets), pairs, experts,
            reduction_features, padded_rows, gpu_ptr<uint8_t>(packed),
            gpu_ptr<uint8_t>(tiled_scales), mutable_groups4);
      } else {
        encoder.add_kernel_node(
            cu::mxfp4_grouped::quantize_sorted<T, int32_t>, grid, block,
            gpu_ptr<T>(x), gpu_ptr<int32_t>(sorted_ids),
            gpu_ptr<int32_t>(padded_row_offsets),
            gpu_ptr<int32_t>(compact_output_offsets), pairs, experts,
            reduction_features, padded_rows, gpu_ptr<uint8_t>(packed),
            gpu_ptr<uint8_t>(tiled_scales), mutable_groups4);
      }
    }
  });
  return true;
}

array mlxcel_mxfp4_grouped_tile_weight_scales(
    const array& scales,
    cu::CommandEncoder& encoder,
    const Stream& stream) {
  int experts = scales.shape(0);
  int output_features = scales.shape(1);
  int groups = scales.shape(2);
  int output_padded = ((output_features + 127) / 128) * 128;
  int groups4 = ((groups + 3) / 4) * 4;
  array tiled(
      cu::malloc_async(int64_t(experts) * output_padded * groups4, encoder),
      {experts, output_padded, groups4}, uint8);
  encoder.set_input_array(scales);
  encoder.set_output_array(tiled);
  encoder.add_kernel_node(
      cu::mxfp4_grouped::tile_weight_scales,
      dim3((groups4 + cu::mxfp4_grouped::kThreads - 1) /
               cu::mxfp4_grouped::kThreads,
           std::min(output_padded, cu::mxfp4_grouped::kMaxGridY),
           experts),
      dim3(cu::mxfp4_grouped::kThreads),
      gpu_ptr<uint8_t>(scales), output_features, groups, output_padded,
      groups4, gpu_ptr<uint8_t>(tiled));
  encoder.add_temporary(tiled);
  (void)stream;
  return tiled;
}

int64_t mlxcel_mxfp4_grouped_workspace_bytes(int experts, int device) {
#if (defined(MLXCEL_FP4_MX_DENSE_SM120_TARGET) || defined(MLXCEL_FP4_MX_DENSE_SM121_TARGET)) && \
    (defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED))
  return std::max(
      cu::mxfp4_grouped::workspace_bytes_for<
          cu::mxfp4_grouped::GroupedGemm<cutlass::arch::Sm120, cutlass::bfloat16_t>>(
          experts, device),
      cu::mxfp4_grouped::workspace_bytes_for<
          cu::mxfp4_grouped::GroupedGemm<cutlass::arch::Sm120, cutlass::half_t>>(
          experts, device));
#elif (defined(MLXCEL_FP4_MX_DENSE_SM100_TARGET) || defined(MLXCEL_FP4_MX_DENSE_SM103_TARGET) || \
       defined(MLXCEL_FP4_MX_DENSE_SM110_TARGET)) && defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  return std::max(
      cu::mxfp4_grouped::workspace_bytes_for<
          cu::mxfp4_grouped::GroupedGemm<cutlass::arch::Sm100, cutlass::bfloat16_t>>(
          experts, device),
      cu::mxfp4_grouped::workspace_bytes_for<
          cu::mxfp4_grouped::GroupedGemm<cutlass::arch::Sm100, cutlass::half_t>>(
          experts, device));
#else
  (void)experts;
  (void)device;
  return 0;
#endif
}

bool mlxcel_mxfp4_grouped_gemm(
    const array& packed_x,
    const array& tiled_x_scales,
    const array& weight,
    const array& tiled_weight_scales,
    const array& rows,
    const array& padded_row_offsets,
    const array& compact_output_offsets,
    array& out,
    int experts,
    int output_features,
    int reduction_features,
    array& workspace,
    cu::CommandEncoder& encoder) {
  if (experts < 1 || output_features % 8 != 0 ||
      reduction_features % 32 != 0 ||
      (out.dtype() != bfloat16 && out.dtype() != float16)) {
    return false;
  }
  auto declare = [&] {
    encoder.set_input_array(packed_x);
    encoder.set_input_array(tiled_x_scales);
    encoder.set_input_array(weight);
    encoder.set_input_array(tiled_weight_scales);
    encoder.set_input_array(rows);
    encoder.set_input_array(padded_row_offsets);
    encoder.set_input_array(compact_output_offsets);
    encoder.set_input_array(workspace);
    encoder.set_output_array(workspace);
    encoder.set_output_array(out);
  };
  const int groups = reduction_features / 32;
  cu::mxfp4_grouped::GroupInputs inputs{
      gpu_ptr<uint8_t>(packed_x), gpu_ptr<uint8_t>(tiled_x_scales),
      gpu_ptr<uint8_t>(weight), gpu_ptr<uint8_t>(tiled_weight_scales),
      gpu_ptr<int32_t>(rows), gpu_ptr<int32_t>(padded_row_offsets),
      gpu_ptr<int32_t>(compact_output_offsets), gpu_ptr<void>(out), experts,
      output_features, reduction_features,
      ((output_features + 127) / 128) * 128,
      ((groups + 3) / 4) * 4, static_cast<int>(out.itemsize()),
      int64_t(out.size()) * out.itemsize(), nullptr, 0};
  const int major = encoder.device().compute_capability_major();
  const int minor = encoder.device().compute_capability_minor();
#if (defined(MLXCEL_FP4_MX_DENSE_SM120_TARGET) || defined(MLXCEL_FP4_MX_DENSE_SM121_TARGET)) && \
    (defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED))
  if (major == 12 && (minor == 0 || minor == 1)) {
    return out.dtype() == bfloat16
        ? cu::mxfp4_grouped::launch_grouped<cutlass::arch::Sm120, cutlass::bfloat16_t>(
              inputs, workspace, encoder, declare)
        : cu::mxfp4_grouped::launch_grouped<cutlass::arch::Sm120, cutlass::half_t>(
              inputs, workspace, encoder, declare);
  }
#endif
#if (defined(MLXCEL_FP4_MX_DENSE_SM100_TARGET) || defined(MLXCEL_FP4_MX_DENSE_SM103_TARGET) || \
     defined(MLXCEL_FP4_MX_DENSE_SM110_TARGET)) && defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  if (major == 10 || major == 11) {
    return out.dtype() == bfloat16
        ? cu::mxfp4_grouped::launch_grouped<cutlass::arch::Sm100, cutlass::bfloat16_t>(
              inputs, workspace, encoder, declare)
        : cu::mxfp4_grouped::launch_grouped<cutlass::arch::Sm100, cutlass::half_t>(
              inputs, workspace, encoder, declare);
  }
#endif
  return false;
}

} // namespace mlx::core
