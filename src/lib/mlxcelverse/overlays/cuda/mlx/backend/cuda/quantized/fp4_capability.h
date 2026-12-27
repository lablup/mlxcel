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

#pragma once

#include "mlx/backend/cuda/device.h"

#include <cstdint>

namespace mlx::core {
// Defined by qmm/fp_qmv.cu after its CUTLASS compile gates are known.
uint64_t mlxcel_nvfp4_dense_compiled_target_mask();
uint64_t mlxcel_mxfp4_dense_compiled_target_mask();
}

namespace mlx::core::cu {

// These bits are an ABI shared with mlxcel-core/src/fp4_capability.rs. Each
// names an exact architecture-specific image, not CUDA's generic cubin/PTX
// coverage. FP4 MMA code compiled for one target must never be inferred to be
// present for a later target merely because a generic CUDA image could JIT.
constexpr uint64_t kFp4NvDenseSm100a = uint64_t{1} << 0;
constexpr uint64_t kFp4NvDenseSm100f = uint64_t{1} << 1;
constexpr uint64_t kFp4NvGatedSm100a = uint64_t{1} << 2;
constexpr uint64_t kFp4NvGatedSm100f = uint64_t{1} << 3;
constexpr uint64_t kFp4NvGroupedSm120 = uint64_t{1} << 4;
constexpr uint64_t kFp4NvGroupedSm121 = uint64_t{1} << 5;
constexpr uint64_t kFp4NvDenseSm103a = uint64_t{1} << 6;
constexpr uint64_t kFp4NvGatedSm103a = uint64_t{1} << 7;
constexpr uint64_t kFp4NvDenseSm110Cublas = uint64_t{1} << 8;
constexpr uint64_t kFp4NvGatedSm110Cublas = uint64_t{1} << 9;
constexpr uint64_t kFp4NvDenseSm120Cublas = uint64_t{1} << 10;
constexpr uint64_t kFp4NvGatedSm120Cublas = uint64_t{1} << 11;
constexpr uint64_t kFp4NvDenseSm121Cublas = uint64_t{1} << 12;
constexpr uint64_t kFp4NvGatedSm121Cublas = uint64_t{1} << 13;
constexpr uint64_t kFp4MxDenseSm100 = uint64_t{1} << 14;
constexpr uint64_t kFp4MxDenseSm103 = uint64_t{1} << 15;
constexpr uint64_t kFp4MxDenseSm110 = uint64_t{1} << 16;
constexpr uint64_t kFp4MxDenseSm120 = uint64_t{1} << 17;
constexpr uint64_t kFp4MxDenseSm121 = uint64_t{1} << 18;
constexpr uint64_t kFp4NvGroupedSm100a = uint64_t{1} << 19;
constexpr uint64_t kFp4NvGroupedSm103a = uint64_t{1} << 20;
constexpr uint64_t kFp4NvGroupedSm110a = uint64_t{1} << 21;

constexpr uint64_t kFp4NvDenseSymbol = uint64_t{1} << 0;
constexpr uint64_t kFp4NvGatedSymbol = uint64_t{1} << 1;
constexpr uint64_t kFp4NvGroupedSymbol = uint64_t{1} << 2;
constexpr uint64_t kFp4MxDenseSymbol = uint64_t{1} << 3;

enum class Fp4KernelVariant : uint8_t {
  NvDense = 0,
  NvGatedMlp = 1,
  NvGroupedMoe = 2,
  MxDense = 3,
};

inline constexpr uint64_t fp4_compiled_target_mask() {
  uint64_t mask = 0;
#if defined(MLXCEL_FP4_NV_DENSE_SM100A_TARGET)
  mask |= kFp4NvDenseSm100a | kFp4NvGatedSm100a;
#endif
#if defined(MLXCEL_FP4_NV_DENSE_SM100F_TARGET)
  mask |= kFp4NvDenseSm100f | kFp4NvGatedSm100f;
#endif
#if defined(MLXCEL_FP4_NV_DENSE_SM103A_TARGET)
  mask |= kFp4NvDenseSm103a | kFp4NvGatedSm103a;
#endif
#if defined(MLXCEL_FP4_NV_DENSE_SM110_CUBLAS_TARGET)
  mask |= kFp4NvDenseSm110Cublas | kFp4NvGatedSm110Cublas;
#endif
#if defined(MLXCEL_FP4_NV_DENSE_SM120_CUBLAS_TARGET)
  mask |= kFp4NvDenseSm120Cublas | kFp4NvGatedSm120Cublas;
#endif
#if defined(MLXCEL_FP4_NV_DENSE_SM121_CUBLAS_TARGET)
  mask |= kFp4NvDenseSm121Cublas | kFp4NvGatedSm121Cublas;
#endif
#if defined(MLXCEL_FP4_NV_GROUPED_SM120_TARGET)
  mask |= kFp4NvGroupedSm120;
#endif
#if defined(MLXCEL_FP4_NV_GROUPED_SM121_TARGET)
  mask |= kFp4NvGroupedSm121;
#endif
#if defined(MLXCEL_FP4_NV_GROUPED_SM100A_TARGET)
  mask |= kFp4NvGroupedSm100a;
#endif
#if defined(MLXCEL_FP4_NV_GROUPED_SM103A_TARGET)
  mask |= kFp4NvGroupedSm103a;
#endif
#if defined(MLXCEL_FP4_NV_GROUPED_SM110A_TARGET)
  mask |= kFp4NvGroupedSm110a;
#endif
  return mask;
}

// The entry points are linked whenever the CUDA overlay is built. Their
// target-specific device images are represented separately by the mask above.
inline constexpr uint64_t fp4_kernel_symbol_mask() {
  return kFp4NvDenseSymbol | kFp4NvGatedSymbol | kFp4NvGroupedSymbol |
      kFp4MxDenseSymbol;
}

inline bool fp4_kernel_target_matches(
    Fp4KernelVariant variant,
    int major,
    int minor) {
  const uint64_t targets = variant == Fp4KernelVariant::NvGroupedMoe
      ? fp4_compiled_target_mask()
      : variant == Fp4KernelVariant::MxDense
      ? mlxcel_mxfp4_dense_compiled_target_mask()
      : mlxcel_nvfp4_dense_compiled_target_mask();
  switch (variant) {
    case Fp4KernelVariant::NvDense:
      return (major == 10 &&
              ((minor == 0 && (targets & kFp4NvDenseSm100a)) ||
               (minor == 3 && (targets & kFp4NvDenseSm103a)) ||
               (targets & kFp4NvDenseSm100f))) ||
          (major == 11 && minor == 0 &&
           (targets & kFp4NvDenseSm110Cublas)) ||
          (major == 12 && minor == 0 &&
           (targets & kFp4NvDenseSm120Cublas)) ||
          (major == 12 && minor == 1 &&
           (targets & kFp4NvDenseSm121Cublas));
    case Fp4KernelVariant::NvGatedMlp:
      return (major == 10 &&
              ((minor == 0 && (targets & kFp4NvGatedSm100a)) ||
               (minor == 3 && (targets & kFp4NvGatedSm103a)) ||
               (targets & kFp4NvGatedSm100f))) ||
          (major == 11 && minor == 0 &&
           (targets & kFp4NvGatedSm110Cublas)) ||
          (major == 12 && minor == 0 &&
           (targets & kFp4NvGatedSm120Cublas)) ||
          (major == 12 && minor == 1 &&
           (targets & kFp4NvGatedSm121Cublas));
    case Fp4KernelVariant::NvGroupedMoe:
      return (major == 10 && minor == 0 && (targets & kFp4NvGroupedSm100a)) ||
          (major == 10 && minor == 3 && (targets & kFp4NvGroupedSm103a)) ||
          (major == 11 && minor == 0 && (targets & kFp4NvGroupedSm110a)) ||
          (major == 12 && minor == 0 && (targets & kFp4NvGroupedSm120)) ||
          (major == 12 && minor == 1 && (targets & kFp4NvGroupedSm121));
    case Fp4KernelVariant::MxDense:
      return (major == 10 && minor == 0 && (targets & kFp4MxDenseSm100)) ||
          (major == 10 && minor == 3 && (targets & kFp4MxDenseSm103)) ||
          (major == 11 && minor == 0 && (targets & kFp4MxDenseSm110)) ||
          (major == 12 && minor == 0 && (targets & kFp4MxDenseSm120)) ||
          (major == 12 && minor == 1 && (targets & kFp4MxDenseSm121));
  }
  return false;
}

// `cu::Device` reads CUDA attributes once when MLX constructs that physical
// device and stores both values in fields. These accessors therefore perform
// no CUDA API call, allocation or lock on projection dispatch; only the exact
// variant/target comparison below remains on the hot path.
inline bool fp4_kernel_available(
    Fp4KernelVariant variant,
    const Device& device) {
  return fp4_kernel_target_matches(
      variant,
      device.compute_capability_major(),
      device.compute_capability_minor());
}

} // namespace mlx::core::cu
