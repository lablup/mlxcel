// Copyright © 2025 Apple Inc.
// Modified from upstream MLX 5a48f9cc2631804ea985c4289e34f0b1e4f66c60 mlx/backend/cuda/rope.cu
// Modified by mlxcel: the general kernel rotates one head per thread at a
// single position (it rotated four in turn). A broadcast input (a zero stride on an axis longer than
// one, as `tile` and `broadcast_to` produce) is copied into a dense output and
// rotated there. Upstream rotates a donatable input in place and otherwise
// gives the output the input's strides and data size, so every index along
// the broadcast axis shared one output element: eight rows broadcast along
// the sequence axis and rotated at positions 16..23 all came back as the
// rotation at position 16.
// Modified by mlxcel (lablup/mlxcel#3724, #3825): every kernel computes the
// angle and the rotation through `rope_angle` and `rope_rotate`, which spell
// out each product, sum and FMA with an explicit rounding intrinsic, so the
// compiler cannot contract them differently per kernel. Upstream wrote the
// same expressions in `rope_single_impl` and `rope_impl`, but nvcc contracted
// the forward `rx2` as fma(x2, cos, x1 * sin) in the single-row kernel and as
// fma(x1, sin, x2 * cos) in the batched one: a row rotated alone
// (`rope_single*`, B == 1) and the same row in an array-offset batch (`rope*`)
// differed by one ulp in about 1 in 100k elements, enough to change greedy
// decode tokens on an FP8 KV pool depending on how many requests shared the
// step. The helpers reproduce the batched kernel's upstream FMA sequence (read
// from its sm_121 SASS), so prefill numerics match upstream and the
// single-row kernel now matches the batched one. #3813 first used unfused
// products here, which also removed the dependence but moved every batched
// result away from upstream and broke two parity oracles (#3825).

#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/gpu/copy.h"
#include "mlx/dtype_utils.h"
#include "mlx/fast_primitives.h"

#include <nvtx3/nvtx3.hpp>

namespace mlx::core {

namespace cu {

// mlxcel (#3724): the cos and sin of position `L` at `inv_freq`, the same
// operations in every kernel.
__device__ __forceinline__ void
rope_angle(float L, float inv_freq, float& costheta, float& sintheta) {
  float theta = __fmul_rn(L, inv_freq);
  costheta = cos(theta);
  sintheta = sin(theta);
}

// mlxcel (#3724, #3825): rotate one pair with the FMA sequence upstream's
// batched kernel compiled to, spelled out with rounding intrinsics so the
// result does not depend on which kernel the rotation was inlined into.
template <bool forward>
__device__ __forceinline__ void rope_rotate(
    float x1,
    float x2,
    float costheta,
    float sintheta,
    float& rx1,
    float& rx2) {
  if (forward) {
    // x1 * cos - x2 * sin, x1 * sin + x2 * cos
    rx1 = __fmaf_rn(x1, costheta, -__fmul_rn(x2, sintheta));
    rx2 = __fmaf_rn(x1, sintheta, __fmul_rn(x2, costheta));
  } else {
    // x2 * sin + x1 * cos, x2 * cos - x1 * sin
    rx1 = __fmaf_rn(x1, costheta, __fmul_rn(x2, sintheta));
    rx2 = __fmaf_rn(x2, costheta, -__fmul_rn(x1, sintheta));
  }
}

template <typename T, bool traditional, bool forward>
__device__ void rope_single_impl(
    const T* in,
    T* out,
    int32_t offset,
    float inv_freq,
    float scale,
    int64_t stride,
    uint2 pos,
    uint2 dims) {
  float L = __fmul_rn(scale, static_cast<float>(offset));

  // Compute costheta, sintheta
  float costheta;
  float sintheta;
  rope_angle(L, inv_freq, costheta, sintheta);

  // Compute the input and output indices
  uint32_t index_1, index_2;
  if (traditional) {
    index_1 = 2 * pos.x + pos.y * stride;
    index_2 = index_1 + 1;
  } else {
    index_1 = pos.x + pos.y * stride;
    index_2 = index_1 + dims.x;
  }

  // Read and write the output
  float x1 = static_cast<float>(in[index_1]);
  float x2 = static_cast<float>(in[index_2]);
  float rx1;
  float rx2;
  rope_rotate<forward>(x1, x2, costheta, sintheta, rx1, rx2);
  out[index_1] = static_cast<T>(rx1);
  out[index_2] = static_cast<T>(rx2);
}

template <typename T, bool traditional, bool forward>
__global__ void rope_single(
    const T* in,
    T* out,
    const int32_t* offset,
    float scale,
    float base,
    int64_t stride,
    uint2 dims) {
  uint2 pos = make_uint2(
      blockIdx.x * blockDim.x + threadIdx.x,
      blockIdx.y * blockDim.y + threadIdx.y);
  if (pos.x >= dims.x || pos.y >= dims.y) {
    return;
  }

  float d = static_cast<float>(pos.x) / static_cast<float>(dims.x);
  float inv_freq = exp2(-d * base);
  rope_single_impl<T, traditional, forward>(
      in, out, *offset, inv_freq, scale, stride, pos, dims);
}

template <typename T, bool traditional, bool forward>
__global__ void rope_single_freqs(
    const T* in,
    T* out,
    const int32_t* offset,
    const float* freqs,
    float scale,
    int64_t stride,
    uint2 dims,
    int64_t freq_stride) {
  uint2 pos = make_uint2(
      blockIdx.x * blockDim.x + threadIdx.x,
      blockIdx.y * blockDim.y + threadIdx.y);
  if (pos.x >= dims.x || pos.y >= dims.y) {
    return;
  }

  float inv_freq = 1.0 / freqs[freq_stride * pos.x];
  rope_single_impl<T, traditional, forward>(
      in, out, *offset, inv_freq, scale, stride, pos, dims);
}

template <typename T, bool traditional, bool forward, int N = 4>
__device__ void rope_impl(
    const T* in,
    T* out,
    const int* offset,
    float inv_freq,
    float scale,
    const cuda::std::array<int64_t, 4> strides,
    const cuda::std::array<int64_t, 4> out_strides,
    int64_t offset_stride,
    int n_head,
    uint3 pos,
    uint3 dims) {
  auto n_head_up = N * ((n_head + N - 1) / N);
  auto head_idx = static_cast<int>((pos.z * N) % n_head_up);
  auto batch_idx = (pos.z * N) / n_head_up;
  auto batch_offset = offset[batch_idx * offset_stride];
  float L = __fmul_rn(scale, static_cast<float>(pos.y + batch_offset));

  // Compute costheta, sintheta
  float costheta;
  float sintheta;
  rope_angle(L, inv_freq, costheta, sintheta);

  size_t in_batch_head = batch_idx * strides[0] + head_idx * strides[1];
  size_t out_batch_head =
      batch_idx * out_strides[0] + head_idx * out_strides[1];

  // Compute the input and output indices
  size_t in_index_1, in_index_2;
  size_t out_index_1, out_index_2;
  if (traditional) {
    out_index_1 =
        2 * pos.x * out_strides[3] + pos.y * out_strides[2] + out_batch_head;
    out_index_2 = out_index_1 + out_strides[3];
    in_index_1 = 2 * pos.x * strides[3] + pos.y * strides[2] + in_batch_head;
    in_index_2 = in_index_1 + strides[3];
  } else {
    out_index_1 =
        pos.x * out_strides[3] + pos.y * out_strides[2] + out_batch_head;
    out_index_2 = out_index_1 + dims.x * out_strides[3];
    in_index_1 = pos.x * strides[3] + pos.y * strides[2] + in_batch_head;
    in_index_2 = in_index_1 + dims.x * strides[3];
  }
  for (int i = 0; i < N && head_idx + i < n_head; ++i) {
    // Read and write the output
    float x1 = static_cast<float>(in[in_index_1]);
    float x2 = static_cast<float>(in[in_index_2]);
    float rx1;
    float rx2;
    rope_rotate<forward>(x1, x2, costheta, sintheta, rx1, rx2);
    out[out_index_1] = static_cast<T>(rx1);
    out[out_index_2] = static_cast<T>(rx2);
    in_index_1 += strides[1];
    in_index_2 += strides[1];
    out_index_1 += out_strides[1];
    out_index_2 += out_strides[1];
  }
}

template <typename T, bool traditional, bool forward, int NH = 4>
__global__ void rope(
    const T* in,
    T* out,
    const int32_t* offset,
    float scale,
    float base,
    const __grid_constant__ cuda::std::array<int64_t, 4> strides,
    const __grid_constant__ cuda::std::array<int64_t, 4> out_strides,
    int64_t offset_stride,
    int n_head,
    uint3 dims) {
  uint3 pos = make_uint3(
      blockIdx.x * blockDim.x + threadIdx.x,
      blockIdx.y * blockDim.y + threadIdx.y,
      blockIdx.z * blockDim.z + threadIdx.z);
  if (pos.x >= dims.x || pos.y >= dims.y || pos.z >= dims.z) {
    return;
  }

  float d = static_cast<float>(pos.x) / static_cast<float>(dims.x);
  float inv_freq = exp2(-d * base);
  rope_impl<T, traditional, forward, NH>(
      in,
      out,
      offset,
      inv_freq,
      scale,
      strides,
      out_strides,
      offset_stride,
      n_head,
      pos,
      dims);
}

template <typename T, bool traditional, bool forward>
__global__ void rope_freqs(
    const T* in,
    T* out,
    const int32_t* offset,
    const float* freqs,
    float scale,
    float base,
    const __grid_constant__ cuda::std::array<int64_t, 4> strides,
    const __grid_constant__ cuda::std::array<int64_t, 4> out_strides,
    int64_t offset_stride,
    int n_head,
    uint3 dims,
    int64_t freq_stride) {
  uint3 pos = make_uint3(
      blockIdx.x * blockDim.x + threadIdx.x,
      blockIdx.y * blockDim.y + threadIdx.y,
      blockIdx.z * blockDim.z + threadIdx.z);
  if (pos.x >= dims.x || pos.y >= dims.y || pos.z >= dims.z) {
    return;
  }

  float inv_freq = 1.0 / freqs[freq_stride * pos.x];
  rope_impl<T, traditional, forward>(
      in,
      out,
      offset,
      inv_freq,
      scale,
      strides,
      out_strides,
      offset_stride,
      n_head,
      pos,
      dims);
}

} // namespace cu

namespace fast {

bool RoPE::use_fallback(Stream s) {
  return s.device == Device::cpu;
}

void RoPE::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  nvtx3::scoped_range r("RoPE::eval_gpu");

  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);
  auto& in = inputs[0];
  auto& offset = inputs[1];
  auto& out = outputs[0];

  if (in.size() == 0) {
    out.set_data(cu::malloc_async(0, encoder));
    return;
  }

  cuda::std::array<int64_t, 4> strides;
  cuda::std::array<int64_t, 4> out_strides;
  bool donated = false;
  int ndim = in.ndim();

  int B = in.shape(0);
  int T = in.shape(-2);
  int D = in.shape(-1);
  size_t mat_size = T * D;

  int N = 1;
  for (int i = 1; i < (ndim - 2); ++i) {
    N *= in.shape(i);
  }

  // if input has < 4 dims or row_contiguous: if we can donate the input, reuse
  // the buffer if in is not donatable, we allocate a new buffer for the output
  // with the same strides as input if input has > 4 dims and is not
  // row_contigous, we copy the input to a new buffer (we should not be here
  // often) in case it is partial rotation: we reuse if input is donatable and
  // copy if it is not donatable
  bool partial = dims_ < D;
  // mlxcel: a broadcast input holds one element for every index along the
  // broadcast axis. Each of those indices needs its own element in the output
  // (the rotation depends on the position), so neither the in-place path nor
  // the input's strides can be used for it; it takes the copy below.
  bool broadcast = false;
  for (int i = 0; i < ndim; ++i) {
    broadcast = broadcast || (in.shape(i) > 1 && in.strides()[i] == 0);
  }
  bool layout_ok = !broadcast && (ndim <= 4 || in.flags().row_contiguous);

  if (layout_ok) {
    if (in.is_donatable()) {
      donated = true;
      out.copy_shared_buffer(in);
    } else if (!partial) {
      out.set_data(
          cu::malloc_async(in.data_size() * in.itemsize(), encoder),
          in.data_size(),
          in.strides(),
          in.flags());
    } else {
      donated = true;
      auto ctype =
          in.flags().row_contiguous ? CopyType::Vector : CopyType::General;
      copy_gpu(in, out, ctype, s);
    }
  } else {
    donated = true;
    copy_gpu(in, out, CopyType::General, s);
  }
  const auto& src_strides = donated ? out.strides() : in.strides();
  strides[0] = src_strides[0];
  strides[1] = src_strides[ndim - 3];
  strides[2] = src_strides[ndim - 2];
  strides[3] = src_strides[ndim - 1];

  const auto& dst_strides = out.strides();
  out_strides[0] = dst_strides[0];
  out_strides[1] = dst_strides[ndim - 3];
  out_strides[2] = dst_strides[ndim - 2];
  out_strides[3] = dst_strides[ndim - 1];

  // Some flags to help us dispatch below
  bool single = in.flags().row_contiguous && B == 1 && T == 1;
  bool with_freqs = inputs.size() == 3;

  encoder.set_input_array(donated ? out : in);
  encoder.set_input_array(offset);
  if (with_freqs) {
    encoder.set_input_array(inputs[2]);
  }
  encoder.set_output_array(out);
  dispatch_float_types(out.dtype(), "rope", [&](auto type_tag) {
    using DataType = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    dispatch_bool(traditional_, [&](auto traditional) {
      dispatch_bool(forward_, [&](auto forward) {
        if (single && !with_freqs) {
          auto kernel =
              cu::rope_single<DataType, traditional.value, forward.value>;
          uint2 dims = make_uint2(dims_ / 2, N);
          auto [grid, block] = get_grid_and_block(dims.x, dims.y, 1);
          encoder.add_kernel_node(
              kernel,
              grid,
              block,
              gpu_ptr<DataType>(donated ? out : in),
              gpu_ptr<DataType>(out),
              gpu_ptr<int32_t>(offset),
              scale_,
              std::log2(base_),
              mat_size,
              dims);
        } else if (single) {
          auto kernel =
              cu::rope_single_freqs<DataType, traditional.value, forward.value>;
          uint2 dims = make_uint2(dims_ / 2, N);
          auto [grid, block] = get_grid_and_block(dims.x, dims.y, 1);
          encoder.add_kernel_node(
              kernel,
              grid,
              block,
              gpu_ptr<DataType>(donated ? out : in),
              gpu_ptr<DataType>(out),
              gpu_ptr<int32_t>(offset),
              gpu_ptr<float>(inputs[2]),
              scale_,
              mat_size,
              dims,
              inputs[2].strides(0));
        } else if (with_freqs) {
          auto kernel =
              cu::rope_freqs<DataType, traditional.value, forward.value>;
          int n_per_thread = 4;
          uint32_t dimz = B * ((N + n_per_thread - 1) / n_per_thread);
          uint3 dims = make_uint3(dims_ / 2, T, dimz);
          auto [grid, block] = get_grid_and_block(dims.x, dims.y, dims.z);
          int64_t offset_stride = 0;
          if (inputs[1].ndim() > 0) {
            offset_stride = inputs[1].strides()[0];
          }
          encoder.add_kernel_node(
              kernel,
              grid,
              block,
              gpu_ptr<DataType>(donated ? out : in),
              gpu_ptr<DataType>(out),
              gpu_ptr<int32_t>(offset),
              gpu_ptr<float>(inputs[2]),
              scale_,
              std::log2(base_),
              strides,
              out_strides,
              offset_stride,
              N,
              dims,
              inputs[2].strides(0));
        } else {
          // [mlxcel] One head per thread for a single position (batched
          // decode): with four, eight rows of 32 heads ran 8192 threads, each
          // rotating four heads in turn (Report Step 51).
          const bool one_head = T == 1;
          auto kernel = one_head
              ? cu::rope<DataType, traditional.value, forward.value, 1>
              : cu::rope<DataType, traditional.value, forward.value, 4>;
          int n_per_thread = one_head ? 1 : 4;
          uint32_t dimz = B * ((N + n_per_thread - 1) / n_per_thread);
          uint3 dims = make_uint3(dims_ / 2, T, dimz);
          auto [grid, block] = get_grid_and_block(dims.x, dims.y, dims.z);
          int64_t offset_stride = 0;
          if (inputs[1].ndim() > 0) {
            offset_stride = inputs[1].strides()[0];
          }
          encoder.add_kernel_node(
              kernel,
              grid,
              block,
              gpu_ptr<DataType>(donated ? out : in),
              gpu_ptr<DataType>(out),
              gpu_ptr<int32_t>(offset),
              scale_,
              std::log2(base_),
              strides,
              out_strides,
              offset_stride,
              N,
              dims);
        }
      });
    });
  });
}

} // namespace fast

} // namespace mlx::core
