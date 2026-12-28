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
// The CUTLASS kernel construction is adapted from NVIDIA CUTLASS example 79a
// (https://github.com/NVIDIA/cutlass/tree/main/examples/79_blackwell_geforce_gemm),
// Copyright NVIDIA Corporation and affiliates, BSD-3-Clause. See the top-level
// NOTICE. The operand type is MXFP4 rather than NVFP4: both scale operands are
// UE8M0 and CUTLASS selects the native MX block-scaled MMA instruction.

#include "mlx/backend/cuda/quantized/mxfp4_dense.h"

#include "mlx/backend/cuda/device/utils.cuh"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/cuda/quantized/fp4_capability.h"
#include "mlx/dtype_utils.h"

#include <cute/tensor.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/kernel_hardware_info.h>

#include <type_traits>

namespace mlx::core {

namespace cu {

__device__ __forceinline__ uint8_t encode_e2m1_rn(float value) {
  const uint8_t sign = signbit(value) ? 8 : 0;
  const float magnitude = fabsf(value);
  uint8_t code = 0;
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

template <typename T>
__global__ void mxfp4_quantize_group32(
    const T* input,
    uint8_t* packed,
    uint8_t* scales,
    int64_t groups) {
  const int64_t group = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (group >= groups) {
    return;
  }
  float values[32];
  float amax = 0.0f;
  bool finite = true;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    values[i] = static_cast<float>(input[group * 32 + i]);
    finite &= isfinite(values[i]);
    amax = fmaxf(amax, fabsf(values[i]));
  }
  if (!finite) {
    scales[group] = 0xff;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      packed[group * 16 + i] = 0;
    }
    return;
  }
  if (amax == 0.0f) {
    scales[group] = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      packed[group * 16 + i] = 0;
    }
    return;
  }
  int binary_exponent = 0;
  const float mantissa = frexpf(amax, &binary_exponent);
  int scale_exponent =
      mantissa <= 0.75f ? binary_exponent - 3 : binary_exponent - 2;
  scale_exponent = max(-127, min(127, scale_exponent));
  scales[group] = static_cast<uint8_t>(scale_exponent + 127);
  const float inverse_scale = ldexpf(1.0f, -scale_exponent);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint8_t lo = encode_e2m1_rn(values[2 * i] * inverse_scale);
    const uint8_t hi = encode_e2m1_rn(values[2 * i + 1] * inverse_scale);
    packed[group * 16 + i] = lo | (hi << 4);
  }
}

} // namespace cu

void mlxcel_mxfp4_quantize(
    const array& input,
    array& packed,
    array& scales,
    cu::CommandEncoder& encoder) {
  constexpr int threads = 128;
  int64_t groups = input.size() / 32;
  encoder.set_input_array(input);
  encoder.set_output_array(packed);
  encoder.set_output_array(scales);
  dispatch_float_types(input.dtype(), "mlxcel_mxfp4_quantize", [&](auto type_tag) {
    using T = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
      encoder.add_kernel_node(
          cu::mxfp4_quantize_group32<T>,
          dim3{static_cast<uint32_t>((groups + threads - 1) / threads)},
          dim3{threads},
          gpu_ptr<T>(input),
          gpu_ptr<uint8_t>(packed),
          gpu_ptr<uint8_t>(scales),
          groups);
    }
  });
}

uint64_t mlxcel_mxfp4_dense_compiled_target_mask() {
  uint64_t mask = 0;
#if defined(MLXCEL_FP4_MX_DENSE_SM100_TARGET) && \
    defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  mask |= cu::kFp4MxDenseSm100;
#endif
#if defined(MLXCEL_FP4_MX_DENSE_SM103_TARGET) && \
    defined(CUTLASS_ARCH_MMA_SM103_SUPPORTED)
  mask |= cu::kFp4MxDenseSm103;
#endif
#if defined(MLXCEL_FP4_MX_DENSE_SM110_TARGET) && \
    defined(CUTLASS_ARCH_MMA_SM110_SUPPORTED)
  mask |= cu::kFp4MxDenseSm110;
#endif
#if defined(MLXCEL_FP4_MX_DENSE_SM120_TARGET) && \
    defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)
  mask |= cu::kFp4MxDenseSm120;
#endif
#if defined(MLXCEL_FP4_MX_DENSE_SM121_TARGET) && \
    defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)
  mask |= cu::kFp4MxDenseSm121;
#endif
  return mask;
}

namespace cu {

template <class IntT>
cute::Stride<IntT, cute::Int<1>, int64_t> mx_packed_stride(
    cute::Stride<IntT, cute::Int<1>, int64_t> stride,
    int rows,
    int cols) {
  cute::get<0>(stride) = static_cast<IntT>(cols);
  cute::get<2>(stride) = int64_t(rows) * cols;
  return stride;
}

template <class IntT>
cute::Stride<cute::Int<1>, IntT, int64_t> mx_packed_stride(
    cute::Stride<cute::Int<1>, IntT, int64_t> stride,
    int rows,
    int cols) {
  cute::get<1>(stride) = static_cast<IntT>(rows);
  cute::get<2>(stride) = int64_t(rows) * cols;
  return stride;
}

template <typename Arch, typename TD>
struct MxFp4DenseGemm {
  using Element = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
  using Tile = std::conditional_t<
      std::is_same_v<Arch, cutlass::arch::Sm120>,
      cute::Shape<cute::_128, cute::_128, cute::_128>,
      cute::Shape<cute::_128, cute::_64, cute::_256>>;
  using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      Arch,
      cutlass::arch::OpClassBlockScaledTensorOp,
      Tile,
      Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto,
      float,
      float,
      void,
      cutlass::layout::ColumnMajor,
      8,
      TD,
      cutlass::layout::ColumnMajor,
      8,
      cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      Arch,
      cutlass::arch::OpClassBlockScaledTensorOp,
      Element,
      cutlass::layout::RowMajor,
      32,
      Element,
      cutlass::layout::ColumnMajor,
      32,
      float,
      Tile,
      Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>,
      Mainloop,
      Epilogue,
      void>;
};

template <typename Arch, typename TD>
bool launch_mxfp4_dense(
    const array& xq,
    const array& scales_x,
    const array& w,
    const array& scales_w,
    array& out,
    int rows,
    int output_features,
    int reduction_features,
    CommandEncoder& encoder) {
  using Kernel = typename MxFp4DenseGemm<Arch, TD>::Kernel;
  using Mainloop = typename Kernel::CollectiveMainloop;
  using ScaleConfig = typename Mainloop::Sm1xxBlkScaledConfig;
  using E2M1 = cutlass::float_e2m1_t;
  using UE8M0 = cutlass::float_ue8m0_t;

  auto stride_a = mx_packed_stride(
      typename Kernel::StrideA{}, output_features, reduction_features);
  auto stride_b =
      mx_packed_stride(typename Kernel::StrideB{}, rows, reduction_features);
  auto stride_d =
      mx_packed_stride(typename Kernel::StrideD{}, output_features, rows);
  auto shape = cute::make_shape(output_features, rows, reduction_features, 1);
  auto layout_sfa = ScaleConfig::tile_atom_to_shape_SFA(shape);
  auto layout_sfb = ScaleConfig::tile_atom_to_shape_SFB(shape);
  typename Kernel::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {output_features, rows, reduction_features, 1},
      {reinterpret_cast<const E2M1*>(gpu_ptr<uint8_t>(w)),
       stride_a,
       reinterpret_cast<const E2M1*>(gpu_ptr<uint8_t>(xq)),
       stride_b,
       reinterpret_cast<const UE8M0*>(gpu_ptr<uint8_t>(scales_w)),
       layout_sfa,
       reinterpret_cast<const UE8M0*>(gpu_ptr<uint8_t>(scales_x)),
       layout_sfb},
      {{}, nullptr, stride_d, reinterpret_cast<TD*>(gpu_ptr<uint8_t>(out)), stride_d}};
  args.epilogue.thread.alpha = 1.0f;
  args.epilogue.thread.beta = 0.0f;
  args.hw_info.device_id = encoder.device().cuda_device();
  args.hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
      args.hw_info.device_id);
  if (!Kernel::can_implement(args)) {
    return false;
  }

  const size_t workspace_size = Kernel::get_workspace_size(args);
  void* workspace_ptr = nullptr;
  if (workspace_size != 0) {
    array workspace(
        malloc_async(workspace_size, encoder),
        mlx::core::Shape{static_cast<int>(workspace_size)},
        uint8);
    workspace_ptr = gpu_ptr<uint8_t>(workspace);
    encoder.add_temporary(workspace);
  }
  auto params = Kernel::to_underlying_arguments(args, workspace_ptr);
  const dim3 grid = Kernel::get_grid_shape(params);
  const dim3 block = Kernel::get_block_shape();
  constexpr int smem = Kernel::SharedStorageSize;
  auto kernel = cutlass::device_kernel<Kernel>;
  static const bool attr_set = [&] {
    CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)attr_set;
  encoder.add_kernel_node_ex(
      kernel, grid, block, dim3{1, 1, 1}, uint32_t(smem), params);
  return true;
}

template <typename Arch>
bool dispatch_mxfp4_dense(
    const array& xq,
    const array& scales_x,
    const array& w,
    const array& scales_w,
    array& out,
    int rows,
    int output_features,
    int reduction_features,
    CommandEncoder& encoder) {
  if (out.dtype() == bfloat16) {
    return launch_mxfp4_dense<Arch, cutlass::bfloat16_t>(
        xq,
        scales_x,
        w,
        scales_w,
        out,
        rows,
        output_features,
        reduction_features,
        encoder);
  }
  return launch_mxfp4_dense<Arch, cutlass::half_t>(
      xq,
      scales_x,
      w,
      scales_w,
      out,
      rows,
      output_features,
      reduction_features,
      encoder);
}

} // namespace cu

bool mlxcel_mxfp4_dense_gemm(
    const array& xq,
    const array& scales_x_tiled,
    const array& w,
    const array& scales_w_tiled,
    array& out,
    int rows,
    int output_features,
    int reduction_features,
    cu::CommandEncoder& encoder) {
  if (rows < 1 || output_features % 128 != 0 || reduction_features % 128 != 0 ||
      (out.dtype() != bfloat16 && out.dtype() != float16)) {
    return false;
  }
  encoder.set_input_array(xq);
  encoder.set_input_array(scales_x_tiled);
  encoder.set_input_array(w);
  encoder.set_input_array(scales_w_tiled);
  encoder.set_output_array(out);
  const int major = encoder.device().compute_capability_major();
  const int minor = encoder.device().compute_capability_minor();
#if (defined(MLXCEL_FP4_MX_DENSE_SM120_TARGET) || \
     defined(MLXCEL_FP4_MX_DENSE_SM121_TARGET)) && \
    (defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || \
     defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED))
  if (major == 12 && (minor == 0 || minor == 1)) {
    return cu::dispatch_mxfp4_dense<cutlass::arch::Sm120>(
        xq,
        scales_x_tiled,
        w,
        scales_w_tiled,
        out,
        rows,
        output_features,
        reduction_features,
        encoder);
  }
#endif
#if (defined(MLXCEL_FP4_MX_DENSE_SM100_TARGET) || \
     defined(MLXCEL_FP4_MX_DENSE_SM103_TARGET) || \
     defined(MLXCEL_FP4_MX_DENSE_SM110_TARGET)) && \
    defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  if (major == 10 || major == 11) {
    return cu::dispatch_mxfp4_dense<cutlass::arch::Sm100>(
        xq,
        scales_x_tiled,
        w,
        scales_w_tiled,
        out,
        rows,
        output_features,
        reduction_features,
        encoder);
  }
#endif
  return false;
}

} // namespace mlx::core
