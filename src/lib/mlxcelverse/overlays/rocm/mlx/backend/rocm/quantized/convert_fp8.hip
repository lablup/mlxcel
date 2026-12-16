// Copyright © 2025 Apple Inc.

#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/rocm/copy/copy.hpp"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/kernel_utils.hpp"
#include "mlx/fast_primitives.h"

#include <hip/hip_runtime.h>

namespace mlx::core {

namespace rocm {

// FP8 E4M3 format: 1 sign bit, 4 exponent bits, 3 mantissa bits
// Range: [-448, 448], no inf, has NaN

// Round to nearest even, saturating finite overflow and infinity to the
// largest normal (448) and mapping NaN to 0x7F. This is the Metal backend's
// conversion (mlx/backend/metal/kernels/fp8.h, itself PyTorch's
// Float8_e4m3fn), so every backend rounds the same values the same way. The
// previous port truncated subnormals (0.003 became 2^-9 instead of 2^-8) and
// rounded ties away from zero.
template <typename T>
__device__ uint8_t float_to_fp8_e4m3(T val) {
  constexpr uint32_t fp8_max = 543u << 21; // 480.0f: first value past 448
  constexpr uint32_t denorm_mask = 141u << 23; // 2^14 as a float
  uint32_t f_bits = __float_as_uint(static_cast<float>(val));
  const uint32_t sign = f_bits & 0x80000000u;
  f_bits ^= sign;
  uint8_t bits;
  if (f_bits >= fp8_max) {
    bits = (f_bits > 0x7F800000u) ? 0x7F : 0x7E;
  } else if (f_bits < (121u << 23)) {
    // Below the smallest normal (2^-6): adding 2^14 lines the subnormal
    // steps up with the float's low mantissa bits, and the FPU's own
    // round-to-nearest-even does the rounding.
    f_bits = __float_as_uint(
        __uint_as_float(f_bits) + __uint_as_float(denorm_mask));
    bits = static_cast<uint8_t>(f_bits - denorm_mask);
  } else {
    const uint32_t mant_odd = (f_bits >> 20) & 1u;
    f_bits += (static_cast<uint32_t>(7 - 127) << 23) + 0x7FFFFu;
    f_bits += mant_odd;
    bits = static_cast<uint8_t>(f_bits >> 20);
  }
  return bits | static_cast<uint8_t>(sign >> 24);
}

template <typename T>
__device__ T fp8_e4m3_to_float(uint8_t val) {
  uint32_t sign = (val >> 7) & 0x1;
  uint32_t exp = (val >> 3) & 0xF;
  uint32_t mant = val & 0x7;
  
  float result;
  if (exp == 0) {
    if (mant == 0) {
      result = 0.0f;
    } else {
      // Denormal: value = mant * 2^(-9)
      result = ldexpf(static_cast<float>(mant), -9);
    }
  } else if (exp == 15 && mant == 7) {
    // NaN
    result = __uint_as_float(0x7FC00000);
  } else {
    // Normal: value = (1 + mant/8) * 2^(exp-7)
    uint32_t float_exp = exp - 7 + 127;
    uint32_t float_mant = mant << 20;
    uint32_t bits = (sign << 31) | (float_exp << 23) | float_mant;
    result = __uint_as_float(bits);
  }
  
  return static_cast<T>(sign ? -fabsf(result) : result);
}

template <typename InT, typename OutT>
__global__ void to_fp8_kernel(const InT* in, OutT* out, int64_t size) {
  // Grid capped by copy_grid_blocks (LOCAL_FIXES.md 46); the threads stride
  // the elements on a 64-bit counter.
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size;
       idx += stride) {
    out[idx] = float_to_fp8_e4m3(in[idx]);
  }
}

template <typename InT, typename OutT>
__global__ void from_fp8_kernel(const InT* in, OutT* out, int64_t size) {
  // Grid capped by copy_grid_blocks (LOCAL_FIXES.md 46); the threads stride
  // the elements on a 64-bit counter.
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size;
       idx += stride) {
    out[idx] = fp8_e4m3_to_float<OutT>(in[idx]);
  }
}

} // namespace rocm

void fast::ConvertFP8::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& s = stream();
  auto& d = rocm::device(s.device);
  auto& enc = d.get_command_encoder(s);
  
  // The kernels walk the input as one flat buffer, so a strided view (a
  // transposed or sliced K/V block, say) is copied to row-major order first;
  // reading it flat would scramble the elements.
  array in = inputs[0];
  if (!in.flags().row_contiguous) {
    in = contiguous_copy_gpu(in, s);
    enc.add_temporary(in);
  }
  auto& out = outputs[0];

  out.set_data(mlx::core::rocm::malloc_async(out.nbytes(), enc));

  size_t size = in.size();
  int block_size = 256;
  uint32_t num_blocks = rocm::copy_grid_blocks(size, block_size);

  enc.set_input_array(in);
  enc.set_output_array(out);

  if (to_fp8_) {
    // Convert to FP8
    switch (in.dtype()) {
      case float32:
        enc.add_kernel_node(
            &rocm::to_fp8_kernel<float, uint8_t>,
            dim3(num_blocks), dim3(block_size), 0u,
            gpu_ptr<float>(in), gpu_ptr<uint8_t>(out), size);
        break;
      case float16:
        enc.add_kernel_node(
            &rocm::to_fp8_kernel<__half, uint8_t>,
            dim3(num_blocks), dim3(block_size), 0u,
            gpu_ptr<__half>(in), gpu_ptr<uint8_t>(out), size);
        break;
      case bfloat16:
        enc.add_kernel_node(
            &rocm::to_fp8_kernel<hip_bfloat16, uint8_t>,
            dim3(num_blocks), dim3(block_size), 0u,
            gpu_ptr<hip_bfloat16>(in), gpu_ptr<uint8_t>(out), size);
        break;
      default:
        throw std::runtime_error("Unsupported input type for ConvertFP8 (to_fp8)");
    }
  } else {
    // Convert from FP8
    switch (out.dtype()) {
      case float32:
        enc.add_kernel_node(
            &rocm::from_fp8_kernel<uint8_t, float>,
            dim3(num_blocks), dim3(block_size), 0u,
            gpu_ptr<uint8_t>(in), gpu_ptr<float>(out), size);
        break;
      case float16:
        enc.add_kernel_node(
            &rocm::from_fp8_kernel<uint8_t, __half>,
            dim3(num_blocks), dim3(block_size), 0u,
            gpu_ptr<uint8_t>(in), gpu_ptr<__half>(out), size);
        break;
      case bfloat16:
        enc.add_kernel_node(
            &rocm::from_fp8_kernel<uint8_t, hip_bfloat16>,
            dim3(num_blocks), dim3(block_size), 0u,
            gpu_ptr<uint8_t>(in), gpu_ptr<hip_bfloat16>(out), size);
        break;
      default:
        throw std::runtime_error("Unsupported output type for ConvertFP8 (from_fp8)");
    }
  }
}

} // namespace mlx::core
