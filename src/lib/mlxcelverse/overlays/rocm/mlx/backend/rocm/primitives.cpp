// Copyright © 2025 Apple Inc.

#include "mlx/distributed/primitives.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"

namespace mlx::core {

#define NO_GPU_MULTI(func)                                             \
  void func::eval_gpu(                                                 \
      const std::vector<array>& inputs, std::vector<array>& outputs) { \
    throw std::runtime_error(#func " has no ROCm implementation.");    \
  }

#define NO_GPU_USE_FALLBACK(func)     \
  bool func::use_fallback(Stream s) { \
    return true;                      \
  }                                   \
  NO_GPU_MULTI(func)

#define NO_GPU(func)                                                  \
  void func::eval_gpu(const std::vector<array>& inputs, array& out) { \
    throw std::runtime_error(#func " has no ROCm implementation.");   \
  }

// Note: Convolution is now implemented in conv/conv.cpp
// Note: GatherMM is now implemented in matmul.cpp
// Note: QuantizedMatmul is now implemented in quantized/qmm.hip
// Note: GatherQMM is now implemented in quantized/qmm.hip

NO_GPU(BlockMaskedMM)
// FFT is implemented in fft.hip (mlxcelverse, lablup/mlxcel#1825).
// Hadamard is implemented in hadamard.hip (mlxcelverse, lablup/mlxcel#1825).
NO_GPU_MULTI(LUF)
NO_GPU_MULTI(QRF)
NO_GPU(QQMatmul)
// SegmentedMM implemented in matmul.cpp
NO_GPU_MULTI(SVD)
NO_GPU(Inverse)
NO_GPU(Cholesky)
NO_GPU_MULTI(Eig)
NO_GPU_MULTI(Eigh)
// Added upstream after the fork's merge base; no ROCm kernels yet.
NO_GPU(GatherQQMM)
// Added upstream at pin 5a48f9cc (LOCAL_FIXES.md item 79); no ROCm kernels yet.
NO_GPU(GroupedMM)
NO_GPU(SignBit)
// Added upstream at pin de54280a (LOCAL_FIXES.md item 93); no ROCm kernel yet.
NO_GPU(Hypot)
// SearchSorted is implemented in sort.hip (mlxcelverse, lablup/mlxcel#1825).

namespace fast {
NO_GPU_USE_FALLBACK(CrossEntropy)
NO_GPU_MULTI(CrossEntropyVJP)
bool GatedDeltaUpdate::use_fallback(
    const int Hk,
    const int Dk,
    const int Hv,
    const int Dv,
    const bool has_mask,
    Stream s) {
  return true;
}
NO_GPU_MULTI(GatedDeltaUpdate)
// The forward primitive is always expanded into its graph on ROCm. Its VJP
// likewise uses upstream's differentiable graph, never an unsupported kernel.
bool GatedDeltaUpdateVJP::use_fallback(
    const int Hk,
    const int Dk,
    const int Hv,
    const int Dv,
    Stream s) {
  return true;
}
NO_GPU_MULTI(GatedDeltaUpdateVJP)
} // namespace fast

// Note: The following are now implemented in their respective files:
// - Load: load.cpp
// - CustomKernel: custom_kernel.cpp
// - ScaledDotProductAttention: scaled_dot_product_attention.cpp
// - ScaledDotProductAttentionVJP: scaled_dot_product_attention.cpp
// - Quantize: quantized/quantized.cpp
// - AffineQuantize: quantized/quantized.cpp
// - ConvertFP8: quantized/quantized.cpp
// - AllGather, AllReduce, ReduceScatter, Send, Recv: distributed.hip
// - Convolution: conv/conv.cpp

} // namespace mlx::core
