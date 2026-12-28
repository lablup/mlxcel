// Copyright © 2025-2026 Apple Inc.
// Modified from upstream MLX de54280a69d82dbdb0e7394b696773e7961317cc mlx/backend/cuda/quantized/qmm/fp_qmv.cu
// Patched by mlxcel: a tensor-core NVFP4 matrix-vector kernel
// (`fp_qmv_tc_single`) for single-vector decode on compute capability 10.x
// (B200, B300). The stock `fp_qmv_single` dequantizes every weight on CUDA
// cores and multiplies in fp32; on a B200 that is instruction-issue bound and
// streams the weights at about 1.5 TB/s. The tensor-core kernel converts each
// e2m1 pair with the hardware `cvt.rn.f16x2.e2m1x2` (architecture-specific
// targets only; a CUTLASS software conversion otherwise), multiplies by the
// e4m3 block scale in f16, and runs `mma.sync m16n8k16` with fp32
// accumulation. Every weight times its block scale is exact in f16 (at most six
// significant bits), and the activation vector is staged in shared memory as
// f16 times a power of two chosen from its largest magnitude, which keeps the
// bf16 inputs exact; only the fp32 accumulation order differs from the stock
// kernel. Selection: compute capability 10.x, nvfp4 (group 16), one input row,
// K % 128 == 0 and N % 16 == 0, f16 or bf16 activations.
//
// A second kernel, `fp_qmv_tc_multi`, takes 2 to 32 bf16 input rows (a
// speculative verify block, a decode batch) in up to four groups of eight mma
// B columns that share each dequantized A fragment, so the weights are read
// and unpacked once rather than once per row. Its A
// is the same exact product in bf16, and its k order, warp split and
// accumulation match `fp_qmv_tc_single`, so a row's result is bit-identical
// whether it runs alone or among up to eight rows; that keeps an MTP verify
// block byte-identical to the decode steps it replaces. Kill switch for both:
// MLXCEL_FP_QMV_TC=0. Everything else is upstream.

#include "mlx/backend/common/quantized.h"
#include "mlx/backend/cuda/device/utils.cuh"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/cuda/quantized/qmm/qmm.h"
#include "mlx/backend/cuda/quantized/fp4_capability.h"
#include "mlx/backend/cuda/quantized/nvfp4_quantize.cuh"
#include "mlx/backend/cuda/quantized/nvfp4_dense.h"
#include "mlx/backend/cuda/quantized/qqmm_impl.h"
#include "mlx/backend/cuda/quantized/qqmm_utils.h"
#include "mlx/backend/cuda/quantized/quantized_utils.h"
#include "mlx/dtype_utils.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_fp8.h>
#include <cutlass/float8.h>
#include <cutlass/numeric_conversion.h>
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// [mlxcel] CUTLASS block-scaled NVFP4 GEMM for the W4A4 decode path.
#include <cute/tensor.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/kernel_hardware_info.h>

#include <algorithm>
#include <cstdlib>

namespace mlx::core {

uint64_t mlxcel_nvfp4_dense_compiled_target_mask() {
  uint64_t mask = 0;
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED) && \
    defined(MLXCEL_FP4_NV_DENSE_SM100A_TARGET)
  mask |= cu::kFp4NvDenseSm100a | cu::kFp4NvGatedSm100a;
#endif
#if defined(MLXCEL_FP4_NV_DENSE_SM100F_TARGET)
  mask |= cu::kFp4NvDenseSm100f | cu::kFp4NvGatedSm100f;
#endif
#if defined(CUTLASS_ARCH_MMA_SM103_SUPPORTED) && \
    defined(MLXCEL_FP4_NV_DENSE_SM103A_TARGET)
  mask |= cu::kFp4NvDenseSm103a | cu::kFp4NvGatedSm103a;
#endif
#if defined(MLXCEL_FP4_NV_DENSE_SM110_CUBLAS_TARGET)
  mask |= cu::kFp4NvDenseSm110Cublas | cu::kFp4NvGatedSm110Cublas;
#endif
#if defined(MLXCEL_FP4_NV_DENSE_SM120_CUBLAS_TARGET)
  mask |= cu::kFp4NvDenseSm120Cublas | cu::kFp4NvGatedSm120Cublas;
#endif
#if defined(MLXCEL_FP4_NV_DENSE_SM121_CUBLAS_TARGET)
  mask |= cu::kFp4NvDenseSm121Cublas | cu::kFp4NvGatedSm121Cublas;
#endif
  return mask;
}

constexpr int rows_per_block = 8;

namespace cu {

namespace cg = cooperative_groups;

template <typename T>
__device__ void adjust_matrix_offsets(
    const T*& x,
    const uint32_t*& w,
    const uint8_t*& scales,
    T*& y,
    int output_stride,
    const int& x_batch_ndims,
    const Shape x_shape,
    const Strides x_strides,
    const int& w_batch_ndims,
    const Shape w_shape,
    const Strides w_strides,
    const Strides s_strides) {
  uint32_t idx = cg::this_grid().block_index().z;
  if (x_batch_ndims == 1) {
    x += idx * x_strides[0];
  } else {
    x += elem_to_loc<int64_t>(
        idx, x_shape.data(), x_strides.data(), x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += idx * w_strides[0];
    scales += idx * s_strides[0];
  } else {
    auto [w_idx, s_idx] = elem_to_loc<int64_t>(
        idx, w_shape.data(), w_strides.data(), s_strides.data(), w_batch_ndims);
    w += w_idx;
    scales += s_idx;
  }
  y += idx * output_stride;
}

template <
    typename T,
    int rows_per_block,
    int n_per_thread,
    int bits,
    int group_size,
    bool use_mx_scale>
__device__ void fp_qmv_impl(
    const uint32_t* mat,
    const uint8_t* scales_,
    const T* vec,
    T* out,
    float scale,
    int rows,
    int cols) {
  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<WARP_SIZE>(block);

  constexpr int vals_per_item = bits == 8 ? 4 : 8;
  constexpr int nv_per_thread = vals_per_item * n_per_thread;
  auto g_idx = block.group_index();
  auto t_idx = block.thread_index();
  int row = g_idx.y * rows_per_block + t_idx.y;

  vec += g_idx.x * cols;
  out += g_idx.x * rows;

  using ScaleType = std::conditional_t<
      use_mx_scale,
      cutlass::float_ue8m0_t,
      cutlass::float_e4m3_t>;
  auto scales = (ScaleType*)(scales_);
  auto packed_cols = cols / vals_per_item;

  if (row < rows) {
    constexpr int scales_per_step = std::max(nv_per_thread / group_size, 1);
    constexpr int scale_step = (WARP_SIZE * nv_per_thread) / group_size;
    constexpr int n_per_step = n_per_thread / scales_per_step;
    // Offset scales to correct row
    scales += row * (cols / group_size) +
        (warp.thread_rank() * nv_per_thread) / group_size;
    float sum = 0.0f;
    for (int col = n_per_thread * warp.thread_rank(); col < packed_cols;
         col += (WARP_SIZE * n_per_thread)) {
      auto local_vec =
          unsafe_load_vector<nv_per_thread>(vec + vals_per_item * col, 0);
      auto local_mat =
          unsafe_load_vector<n_per_thread>(mat + row * packed_cols + col, 0);
#pragma unroll
      for (int i = 0; i < scales_per_step; ++i) {
        float2 local_sum = {0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < n_per_step; ++j) {
          int k = n_per_step * i + j;
          if constexpr (bits == 8) {
            cutlass::NumericArrayConverter<float, cutlass::float_e4m3_t, 4>
                converter;
            auto v = converter(
                *reinterpret_cast<cutlass::Array<cutlass::float_e4m3_t, 4>*>(
                    &local_mat[k]));
            local_sum.x +=
                v[0] * static_cast<float>(local_vec[vals_per_item * k]);
            local_sum.x +=
                v[1] * static_cast<float>(local_vec[vals_per_item * k + 1]);
            local_sum.y +=
                v[2] * static_cast<float>(local_vec[vals_per_item * k + 2]);
            local_sum.y +=
                v[3] * static_cast<float>(local_vec[vals_per_item * k + 3]);
          } else {
            cutlass::NumericArrayConverter<float, cutlass::float_e2m1_t, 8>
                converter;
            auto v = converter(
                *reinterpret_cast<cutlass::Array<cutlass::float_e2m1_t, 8>*>(
                    &local_mat[k]));
            local_sum.x +=
                v[0] * static_cast<float>(local_vec[vals_per_item * k]);
            local_sum.y +=
                v[1] * static_cast<float>(local_vec[vals_per_item * k + 1]);
            local_sum.x +=
                v[2] * static_cast<float>(local_vec[vals_per_item * k + 2]);
            local_sum.y +=
                v[3] * static_cast<float>(local_vec[vals_per_item * k + 3]);
            local_sum.x +=
                v[4] * static_cast<float>(local_vec[vals_per_item * k + 4]);
            local_sum.y +=
                v[5] * static_cast<float>(local_vec[vals_per_item * k + 5]);
            local_sum.x +=
                v[6] * static_cast<float>(local_vec[vals_per_item * k + 6]);
            local_sum.y +=
                v[7] * static_cast<float>(local_vec[vals_per_item * k + 7]);
          }
        }
        sum += (local_sum.x + local_sum.y) * float(scales[i]);
      }
      scales += scale_step;
    }

    sum = cg::reduce(warp, sum, cg::plus<float>{});
    if (warp.thread_rank() == 0) {
      out[row] = static_cast<T>(sum * scale);
    }
  }
}

template <
    typename T,
    int rows_per_block,
    int n_per_thread,
    int bits,
    int group_size,
    bool use_mx_scale>
__global__ void fp_qmv_single(
    const uint32_t* mat,
    const uint8_t* scales,
    const T* vec,
    T* out,
    int rows,
    int cols) {
  fp_qmv_impl<T, rows_per_block, n_per_thread, bits, group_size, use_mx_scale>(
      mat, scales, vec, out, 1.0f, rows, cols);
}

template <
    typename T,
    int rows_per_block,
    int n_per_thread,
    int bits,
    int group_size,
    bool use_mx_scale>
__global__ void fp_qmv_batched(
    const uint32_t* mat,
    const uint8_t* scales,
    const T* vec,
    T* out,
    int rows,
    int cols,
    int vec_batch_ndims,
    const __grid_constant__ Shape vec_shape,
    const __grid_constant__ Strides vec_strides,
    int mat_batch_ndims,
    const __grid_constant__ Shape mat_shape,
    const __grid_constant__ Strides mat_strides,
    const __grid_constant__ Strides scales_strides) {
  adjust_matrix_offsets<T>(
      vec,
      mat,
      scales,
      out,
      rows * vec_shape[vec_batch_ndims],
      vec_batch_ndims,
      vec_shape,
      vec_strides,
      mat_batch_ndims,
      mat_shape,
      mat_strides,
      scales_strides);
  fp_qmv_impl<T, rows_per_block, n_per_thread, bits, group_size, use_mx_scale>(
      mat, scales, vec, out, 1.0f, rows, cols);
}

template <
    typename T,
    int rows_per_block,
    int n_per_thread,
    int bits,
    int group_size,
    bool use_mx_scale>
__global__ void fp_gather_qmv(
    const uint32_t* mat,
    const uint8_t* scales,
    const float* global_scale,
    const T* vec,
    T* out,
    const uint32_t* lhs_indices,
    const uint32_t* rhs_indices,
    int rows,
    int cols) {
  constexpr int vals_per_item = bits == 8 ? 4 : 8;
  uint32_t idx = cg::this_grid().block_index().z;
  int64_t mat_size = static_cast<int64_t>(rows) * (cols / vals_per_item);
  int64_t scales_size = static_cast<int64_t>(rows) * (cols / group_size);
  mat += rhs_indices[idx] * mat_size;
  scales += rhs_indices[idx] * scales_size;
  vec += static_cast<int64_t>(lhs_indices[idx]) * cols;
  out += static_cast<int64_t>(idx) * rows;
  float scale = global_scale
      ? global_scale[rhs_indices[idx]] / (F8E4M3_MAX * F4E2M1_MAX)
      : 1.0f;
  fp_qmv_impl<T, rows_per_block, n_per_thread, bits, group_size, use_mx_scale>(
      mat, scales, vec, out, scale, rows, cols);
}

// [mlxcel] Tensor-core NVFP4 matrix-vector product, see the file header.
//
// A block owns 16 output rows and `warps` warps that split K between them. In
// the m16n8k16 fragment layout lane (g, t) = (lane / 4, lane % 4) holds A rows
// g and g + 8; each lane streams 16 contiguous bytes (32 e2m1 values) of both
// rows per step, so a quad covers 128 contiguous values of a row and a warp
// step covers 16 rows x 128 values. Because every weight is pre-multiplied by
// its own block scale, the k slots of one mma may come from different scale
// groups, and each lane feeds its own 32 values as 8 k slots of 4 mmas.
// B column 0 carries the activations (lanes with g == 0); the other seven
// columns are zero.
constexpr int fp_qmv_tc_rows = 16;
constexpr int fp_qmv_tc_k_step = 128;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t fp_qmv_tc_e2m1x2_to_f16x2(uint32_t b) {
#if (CUDART_VERSION >= 12080) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || \
     defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
  uint32_t d;
  asm("{\n .reg .b8 b8;\n cvt.u8.u32 b8, %1;\n cvt.rn.f16x2.e2m1x2 %0, b8;\n}"
      : "=r"(d)
      : "r"(b));
  return d;
#else
  // e2m1 magnitude -> f16 high byte (the low byte is always zero):
  // 0, 0.5, 1, 1.5, 2, 3, 4, 6 -> 0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46.
  uint32_t sel = ((b & 0x7u) << 4) | ((b & 0x70u) << 8);
  uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
  return mag | ((b & 0x8u) << 12) | ((b & 0x80u) << 24);
#endif
}

__device__ __forceinline__ uint32_t fp_qmv_tc_e4m3_to_f16x2(uint32_t b) {
  __half_raw h = __nv_cvt_fp8_to_halfraw(
      static_cast<__nv_fp8_storage_t>(b & 0xFFu), __NV_E4M3);
  uint32_t u = h.x;
  return u | (u << 16);
}

__device__ __forceinline__ uint32_t fp_qmv_tc_hmul2(uint32_t a, uint32_t b) {
  __half2 r = __hmul2(
      *reinterpret_cast<const __half2*>(&a),
      *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void fp_qmv_tc_mma(
    float c[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 fp_qmv_tc_load_stream(const void* p) {
  uint4 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(p));
  return r;
}
#endif

// `nv` consecutive k steps go to one warp per iteration and their weights are
// loaded before any is used, so each lane has `2 * nv` 16-byte loads in flight
// (the CUTLASS block-scaled GEMV gets its depth the same way). Every warp still
// accumulates its steps in ascending order, and fp_qmv_tc_multi uses the same
// assignment, so the two kernels sum each row identically.
template <typename T, int warps, int nv>
__global__ __launch_bounds__(WARP_SIZE* warps) void fp_qmv_tc_single(
    const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales,
    const T* __restrict__ vec,
    T* __restrict__ out,
    int rows,
    int cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t fp_qmv_tc_smem[];
  __shared__ float partial[warps][fp_qmv_tc_rows];
  __shared__ float warp_max[warps];
  const int packed_cols = cols / 8;
  const int scale_cols = cols / 16;
  // Shared memory: the block's 16 rows of e4m3 scales, then x as f16.
  uint8_t* s_scales = fp_qmv_tc_smem;
  uint32_t* s_x =
      reinterpret_cast<uint32_t*>(fp_qmv_tc_smem + fp_qmv_tc_rows * scale_cols);
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int g = lane / 4;
  const int t = lane % 4;
  const int row0 = blockIdx.x * fp_qmv_tc_rows;

  // Stage x and the scales, and find max |x|.
  float m = 0.0f;
  for (int i = threadIdx.x; i < cols / 2; i += WARP_SIZE * warps) {
    float2 f;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(vec)[i]);
    } else {
      f = __half22float2(reinterpret_cast<const __half2*>(vec)[i]);
    }
    m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
    s_x[i] = *reinterpret_cast<const uint32_t*>(&reinterpret_cast<const T*>(vec)[2 * i]);
  }
  {
    const uint4* src =
        reinterpret_cast<const uint4*>(scales + size_t(row0) * scale_cols);
    uint4* dst = reinterpret_cast<uint4*>(s_scales);
    for (int i = threadIdx.x; i < scale_cols; i += WARP_SIZE * warps) {
      dst[i] = src[i];
    }
  }
#pragma unroll
  for (int o = WARP_SIZE / 2; o > 0; o /= 2) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  }
  if (lane == 0) {
    warp_max[warp] = m;
  }
  __syncthreads();
  m = 0.0f;
#pragma unroll
  for (int w = 0; w < warps; ++w) {
    m = fmaxf(m, warp_max[w]);
  }
  // x * 2^e keeps the largest magnitude in [2^14, 2^15), inside f16's range
  // with every bf16 input exact; a non-finite max leaves x unscaled so it
  // propagates as it would in the stock kernel.
  const int e = (m > 0.0f && isfinite(m)) ? (14 - ilogbf(m)) : 0;
  const float x_scale = ldexpf(1.0f, e);
  const float inv_scale = ldexpf(1.0f, -e);
  // f16 input with e == 0 is already in place.
  if (!(std::is_same_v<T, __half> && e == 0)) {
    for (int i = threadIdx.x; i < cols / 2; i += WARP_SIZE * warps) {
      uint32_t u = s_x[i];
      float2 f;
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u));
      } else {
        f = __half22float2(*reinterpret_cast<__half2*>(&u));
      }
      __half2 h = __floats2half2_rn(f.x * x_scale, f.y * x_scale);
      s_x[i] = *reinterpret_cast<uint32_t*>(&h);
    }
  }
  __syncthreads();

  const uint32_t* w_g = mat + size_t(row0 + g) * packed_cols;
  const uint32_t* w_h = mat + size_t(row0 + g + 8) * packed_cols;
  const uint8_t* s_g = s_scales + g * scale_cols;
  const uint8_t* s_h = s_scales + (g + 8) * scale_cols;
  const __half* x_h = reinterpret_cast<const __half*>(s_x);
  float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int iters = cols / (fp_qmv_tc_k_step * nv);
  for (int it = warp; it < iters; it += warps) {
    uint4 wa_v[nv], wb_v[nv];
#pragma unroll
    for (int v = 0; v < nv; ++v) {
      const int k = (it * nv + v) * fp_qmv_tc_k_step + 32 * t;
      wa_v[v] = fp_qmv_tc_load_stream(w_g + k / 8);
      wb_v[v] = fp_qmv_tc_load_stream(w_h + k / 8);
    }
#pragma unroll
    for (int v = 0; v < nv; ++v) {
    const int k = (it * nv + v) * fp_qmv_tc_k_step + 32 * t;
    const uint4& wa = wa_v[v];
    const uint4& wb = wb_v[v];
    uint32_t sa = *reinterpret_cast<const uint16_t*>(s_g + k / 16);
    uint32_t sb = *reinterpret_cast<const uint16_t*>(s_h + k / 16);
    uint4 xv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      xv[i] = (g == 0) ? *reinterpret_cast<const uint4*>(x_h + k + 8 * i)
                       : make_uint4(0, 0, 0, 0);
    }
    const uint32_t* qa = reinterpret_cast<const uint32_t*>(&wa);
    const uint32_t* qb = reinterpret_cast<const uint32_t*>(&wb);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      // Word w holds values 8w..8w+7 of this lane's 32, in scale group w / 2.
      uint32_t scale_a = fp_qmv_tc_e4m3_to_f16x2(sa >> (8 * (w / 2)));
      uint32_t scale_b = fp_qmv_tc_e4m3_to_f16x2(sb >> (8 * (w / 2)));
      uint32_t ra[4], rb[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        ra[p] = fp_qmv_tc_hmul2(
            fp_qmv_tc_e2m1x2_to_f16x2(qa[w] >> (8 * p)), scale_a);
        rb[p] = fp_qmv_tc_hmul2(
            fp_qmv_tc_e2m1x2_to_f16x2(qb[w] >> (8 * p)), scale_b);
      }
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[w]);
      fp_qmv_tc_mma(c, ra[0], rb[0], ra[1], rb[1], xw[0], xw[1]);
      fp_qmv_tc_mma(c, ra[2], rb[2], ra[3], rb[3], xw[2], xw[3]);
    }
    }
  }
  if (t == 0) {
    partial[warp][g] = c[0];
    partial[warp][g + 8] = c[2];
  }
  __syncthreads();
  if (threadIdx.x < fp_qmv_tc_rows) {
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
      v += partial[w][threadIdx.x];
    }
    out[row0 + threadIdx.x] = static_cast<T>(v * inv_scale);
  }
#endif
}

// [mlxcel] Multi-row variant for 2 to 8 bf16 input rows (a speculative verify
// block, a small decode batch). The m16n8k16 B operand has 8 columns, so row j
// of x rides in column j and the weights are read once for all rows; the stock
// kernel reads them once per row. A is bf16(e2m1 x e4m3), exact (at most six
// significant bits), built with a byte-permute table, so x enters the mma as
// bf16 with no conversion and no shared-memory stage. Lane (g, t) loads x row g
// when g < rows_x.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void fp_qmv_tc_e2m1x8_to_bf16(
    uint32_t q,
    uint32_t r[4]) {
  // bf16 bytes of the e2m1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6:
  // high 0x00 3F 3F 3F 40 40 40 40, low 0x00 00 80 C0 00 40 80 C0.
  const uint32_t hi0 = 0x3F3F3F00u, hi1 = 0x40404040u;
  const uint32_t lo0 = 0xC0800000u, lo1 = 0xC0804000u;
  uint32_t q7 = q & 0x77777777u;
  uint32_t h_lo = __byte_perm(hi0, hi1, q7);
  uint32_t l_lo = __byte_perm(lo0, lo1, q7);
  uint32_t h_hi = __byte_perm(hi0, hi1, q7 >> 16);
  uint32_t l_hi = __byte_perm(lo0, lo1, q7 >> 16);
  // r[p] holds values 2p and 2p + 1, each with its sign bit.
  r[0] = __byte_perm(l_lo, h_lo, 0x5140) | ((q << 12) & 0x00008000u) |
      ((q << 24) & 0x80000000u);
  r[1] = __byte_perm(l_lo, h_lo, 0x7362) | ((q << 4) & 0x00008000u) |
      ((q << 16) & 0x80000000u);
  r[2] = __byte_perm(l_hi, h_hi, 0x5140) | ((q >> 4) & 0x00008000u) |
      ((q << 8) & 0x80000000u);
  r[3] = __byte_perm(l_hi, h_hi, 0x7362) | ((q >> 12) & 0x00008000u) |
      (q & 0x80000000u);
}

__device__ __forceinline__ uint32_t fp_qmv_tc_e4m3_to_bf16x2(uint32_t b) {
  __half_raw h = __nv_cvt_fp8_to_halfraw(
      static_cast<__nv_fp8_storage_t>(b & 0xFFu), __NV_E4M3);
  __nv_bfloat16 v = __float2bfloat16(__half2float(__half(h)));
  uint32_t u = *reinterpret_cast<uint16_t*>(&v);
  return u | (u << 16);
}

__device__ __forceinline__ uint32_t fp_qmv_tc_bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(
      *reinterpret_cast<const __nv_bfloat162*>(&a),
      *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void fp_qmv_tc_mma_bf16(
    float c[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// NG groups of eight columns: up to 8 * NG input rows share each dequantized
// A fragment, so the weights are read and unpacked once for all of them.
// Column j of group G is input row 8 * G + j; every column accumulates in the
// same k order as `fp_qmv_tc_single`, which keeps each row bit-identical to
// a single-row launch whatever NG is.
template <int warps, int nv, int NG>
__global__ __launch_bounds__(WARP_SIZE* warps) void fp_qmv_tc_multi(
    const uint32_t* __restrict__ mat,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int cols,
    int rows_x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float partial[warps][fp_qmv_tc_rows][8 * NG];
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int g = lane / 4;
  const int t = lane % 4;
  const int row0 = blockIdx.x * fp_qmv_tc_rows;
  const int packed_cols = cols / 8;
  const int scale_cols = cols / 16;
  const uint32_t* w_g = mat + size_t(row0 + g) * packed_cols;
  const uint32_t* w_h = mat + size_t(row0 + g + 8) * packed_cols;
  const uint8_t* s_g = scales + size_t(row0 + g) * scale_cols;
  const uint8_t* s_h = scales + size_t(row0 + g + 8) * scale_cols;
  bool has_x[NG];
  const __nv_bfloat16* x_row[NG];
#pragma unroll
  for (int j = 0; j < NG; ++j) {
    has_x[j] = 8 * j + g < rows_x;
    x_row[j] = vec + size_t(has_x[j] ? 8 * j + g : 0) * cols;
  }
  float c[NG][4] = {};
  const int iters = cols / (fp_qmv_tc_k_step * nv);
  for (int it = warp; it < iters; it += warps) {
    uint4 wa_v[nv], wb_v[nv];
#pragma unroll
    for (int v = 0; v < nv; ++v) {
      const int k = (it * nv + v) * fp_qmv_tc_k_step + 32 * t;
      wa_v[v] = fp_qmv_tc_load_stream(w_g + k / 8);
      wb_v[v] = fp_qmv_tc_load_stream(w_h + k / 8);
    }
#pragma unroll
    for (int v = 0; v < nv; ++v) {
    const int k = (it * nv + v) * fp_qmv_tc_k_step + 32 * t;
    const uint4& wa = wa_v[v];
    const uint4& wb = wb_v[v];
    uint32_t sa = *reinterpret_cast<const uint16_t*>(s_g + k / 16);
    uint32_t sb = *reinterpret_cast<const uint16_t*>(s_h + k / 16);
    const uint32_t* qa = reinterpret_cast<const uint32_t*>(&wa);
    const uint32_t* qb = reinterpret_cast<const uint32_t*>(&wb);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      uint32_t scale_a = fp_qmv_tc_e4m3_to_bf16x2(sa >> (8 * (w / 2)));
      uint32_t scale_b = fp_qmv_tc_e4m3_to_bf16x2(sb >> (8 * (w / 2)));
      uint32_t ra[4], rb[4];
      fp_qmv_tc_e2m1x8_to_bf16(qa[w], ra);
      fp_qmv_tc_e2m1x8_to_bf16(qb[w], rb);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        ra[p] = fp_qmv_tc_bmul2(ra[p], scale_a);
        rb[p] = fp_qmv_tc_bmul2(rb[p], scale_b);
      }
#pragma unroll
      for (int j = 0; j < NG; ++j) {
        uint4 xv = has_x[j]
            ? __ldg(reinterpret_cast<const uint4*>(x_row[j] + k + 8 * w))
            : make_uint4(0, 0, 0, 0);
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
        fp_qmv_tc_mma_bf16(c[j], ra[0], rb[0], ra[1], rb[1], xw[0], xw[1]);
        fp_qmv_tc_mma_bf16(c[j], ra[2], rb[2], ra[3], rb[3], xw[2], xw[3]);
      }
    }
    }
  }
#pragma unroll
  for (int j = 0; j < NG; ++j) {
    partial[warp][g][8 * j + 2 * t] = c[j][0];
    partial[warp][g][8 * j + 2 * t + 1] = c[j][1];
    partial[warp][g + 8][8 * j + 2 * t] = c[j][2];
    partial[warp][g + 8][8 * j + 2 * t + 1] = c[j][3];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < fp_qmv_tc_rows * rows_x;
       i += WARP_SIZE * warps) {
    const int r = i % fp_qmv_tc_rows;
    const int col = i / fp_qmv_tc_rows;
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
      v += partial[w][r][col];
    }
    out[size_t(col) * rows + row0 + r] = __float2bfloat16(v);
  }
#endif
}

} // namespace cu

template <typename F>
void dispatch_1_2_4(int n, F&& f) {
  switch (n) {
    case 1:
      f(std::integral_constant<int, 1>{});
      break;
    case 2:
      f(std::integral_constant<int, 2>{});
      break;
    case 4:
      f(std::integral_constant<int, 4>{});
      break;
  }
}

// Packed words loaded per thread, limited by the alignment of the inputs.
template <typename T>
int fp_qmv_n_per_thread(
    const uint32_t* mat,
    const T* vec,
    uint32_t K,
    int bits) {
  if (K % 32 == 0 && cu::is_aligned<4>(mat) &&
      ((bits == 4 && cu::is_aligned<8>(vec)) || cu::is_aligned<4>(vec))) {
    return 4;
  }
  if (cu::is_aligned<2>(mat) &&
      ((bits == 4 && cu::is_aligned<4>(vec)) || cu::is_aligned<2>(vec))) {
    return 2;
  }
  return 1;
}

// [mlxcel] Device-side tensor amax for the opt-in W4A4 NVFP4 prefill in the
// quantized overlay: amax[0] = max |x| (as the dynamic packer expects), and
// unit[0] = 448 * 6, the global scale that makes a weight's own
// e4m3 block scales absolute in compute_qqmm_pointers.
namespace cu {

__global__ void mlxcel_amax_init(float* amax, float* unit) {
  amax[0] = 0.0f;
  unit[0] = F8E4M3_MAX * F4E2M1_MAX;
}

template <typename T>
__global__ void mlxcel_amax(const T* __restrict__ x, int64_t n, float* amax) {
  float m = 0.0f;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(gridDim.x) * blockDim.x) {
    m = fmaxf(m, fabsf(static_cast<float>(x[i])));
  }
  for (int o = WARP_SIZE / 2; o > 0; o /= 2) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  }
  if (threadIdx.x % WARP_SIZE == 0) {
    // Non-negative floats order like their bit patterns.
    atomicMax(reinterpret_cast<unsigned int*>(amax), __float_as_uint(m));
  }
}

__global__ void mlxcel_zero_u8(uint8_t* dst, int64_t n) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += int64_t(gridDim.x) * blockDim.x) {
    dst[i] = 0;
  }
}

template <typename T>
__global__ void mlxcel_nvfp4_quant_dynamic_rows(
    const T* __restrict__ x,
    int rows,
    int k_groups,
    const float* __restrict__ tensor_amax,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ scales_tiled,
    int tiled_cols) {
  const int col = int(blockIdx.x) * blockDim.x + threadIdx.x;
  const int row = int(blockIdx.y);
  if (col >= k_groups || row >= rows) {
    return;
  }
  const int64_t gi = int64_t(row) * k_groups + col;
  const T* src = x + gi * 16;
  alignas(16) T values[16];
  reinterpret_cast<uint4*>(values)[0] = reinterpret_cast<const uint4*>(src)[0];
  reinterpret_cast<uint4*>(values)[1] = reinterpret_cast<const uint4*>(src)[1];
  float block_amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    block_amax = fmaxf(block_amax, fabsf(static_cast<float>(values[j])));
  }
  constexpr float scale_max = F8E4M3_MAX * F4E2M1_MAX;
  const float scale_enc =
      *tensor_amax > 0.0f ? scale_max / *tensor_amax : 1.0f;
  auto scale = cutlass::float_e4m3_t(
      block_amax / F4E2M1_MAX * scale_enc);
  const float scale_f = float(scale);
  const float block_scale_enc = scale_f > 0.0f ? scale_enc / scale_f : 0.0f;
  using Tx4 = Vector4_t<T>;
  alignas(8) uint16_t packed[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    packed[j] = scale_cvt_Tx4_to_fp4x4<T, false>(
        *reinterpret_cast<const Tx4*>(values + 4 * j), block_scale_enc, 0u);
  }
  *reinterpret_cast<uint2*>(xq + gi * 8) =
      *reinterpret_cast<const uint2*>(packed);
  const int64_t word =
      ((int64_t(row) / 128) * (tiled_cols / 4) + col / 4) * 128 +
      (row % 32) * 4 + ((row / 32) % 4);
  scales_tiled[word * 4 + (col % 4)] = scale.storage;
}

} // namespace cu

void mlxcel_nvfp4_tensor_amax(
    const array& x,
    array& amax,
    array& unit,
    cu::CommandEncoder& encoder) {
  // The encoder clears its registered inputs and outputs at every node, so
  // each launch registers its own; that orders the reduction after both the
  // initialisation and the kernel that writes x.
  encoder.set_output_array(amax);
  encoder.set_output_array(unit);
  encoder.add_kernel_node(
      cu::mlxcel_amax_init,
      dim3{1},
      dim3{1},
      gpu_ptr<float>(amax),
      gpu_ptr<float>(unit));
  encoder.set_input_array(x);
  encoder.set_output_array(amax);
  dispatch_float_types(x.dtype(), "mlxcel_amax", [&](auto type_tag) {
    using T = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (!std::is_same_v<T, double>) {
      int64_t n = x.size();
      uint32_t blocks = uint32_t(std::min<int64_t>((n + 1023) / 1024, 1024));
      encoder.add_kernel_node(
          cu::mlxcel_amax<T>,
          dim3{std::max<uint32_t>(blocks, 1)},
          dim3{256},
          gpu_ptr<T>(x),
          n,
          gpu_ptr<float>(amax));
    }
  });
}

void mlxcel_nvfp4_quant_dynamic(
    const array& x,
    const array& amax,
    array& xq,
    array& scales_tiled,
    cu::CommandEncoder& encoder) {
  constexpr int threads = 128;
  encoder.set_output_array(scales_tiled);
  encoder.add_kernel_node(
      cu::mlxcel_zero_u8,
      dim3{static_cast<uint32_t>(
          std::min<int64_t>((scales_tiled.size() + threads - 1) / threads, 65535))},
      dim3{threads},
      gpu_ptr<uint8_t>(scales_tiled),
      scales_tiled.size());
  encoder.set_input_array(x);
  encoder.set_input_array(amax);
  encoder.set_output_array(xq);
  encoder.set_output_array(scales_tiled);
  int K = x.shape(-1);
  int rows = static_cast<int>(x.size() / K);
  int k_groups = K / 16;
  int tiled_cols = static_cast<int>(scales_tiled.shape(-1));
  dispatch_float_types(x.dtype(), "mlxcel_nvfp4_quant_dynamic_rows", [&](auto type_tag) {
    using T = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
      encoder.add_kernel_node(
          cu::mlxcel_nvfp4_quant_dynamic_rows<T>,
          dim3{static_cast<uint32_t>((k_groups + threads - 1) / threads),
               static_cast<uint32_t>(rows)},
          dim3{threads},
          gpu_ptr<T>(x),
          rows,
          k_groups,
          gpu_ptr<float>(amax),
          gpu_ptr<uint8_t>(xq),
          gpu_ptr<uint8_t>(scales_tiled),
          tiled_cols);
    }
  });
}

// [mlxcel] Whether the tensor-core kernel takes this call; see the file header.
bool fp_qmv_tc_enabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("MLXCEL_FP_QMV_TC");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return enabled;
}

// How a block splits K: the warp count and the steps each warp loads at once
// (`nv`, see fp_qmv_tc_single), encoded as 10 * warps + nv. Measured on a B200
// for Gemma 4 31B NVFP4: K = 21504 runs in 23.9 us at 8 warps x 3 against
// 29.6 us at 16 x 1, and K = 5376 in 21.3 us at 4 x 2 against 22.1 us at 4 x 1.
// A K that the wider load does not divide keeps the one-step layout.
int fp_qmv_tc_config(uint32_t K) {
  uint32_t steps = K / cu::fp_qmv_tc_k_step;
  if (steps >= 128) {
    if (steps % 3 == 0) {
      return 83;
    }
    return steps % 2 == 0 ? 82 : 161;
  }
  if (steps >= 64) {
    return 81;
  }
  return steps % 2 == 0 ? 42 : 41;
}

template <typename T, int warps, int nv>
void fp_qmv_tc_launch(
    const uint32_t* mat,
    const uint8_t* scales,
    const T* vec,
    T* out,
    uint32_t N,
    uint32_t K,
    cu::CommandEncoder& encoder) {
  auto kernel = cu::fp_qmv_tc_single<T, warps, nv>;
  uint32_t smem = cu::fp_qmv_tc_rows * (K / 16) + 2 * K;
  // The attribute is per function and per device; it only needs to cover the
  // largest K seen so far on this device.
  static uint32_t smem_set[64] = {};
  int dev = encoder.device().cuda_device();
  if (dev < 0 || dev >= 64 || smem > smem_set[dev]) {
    CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (dev >= 0 && dev < 64) {
      smem_set[dev] = smem;
    }
  }
  encoder.add_kernel_node_ex(
      kernel,
      dim3{N / cu::fp_qmv_tc_rows},
      dim3{uint32_t(WARP_SIZE * warps)},
      dim3{},
      smem,
      mat,
      scales,
      vec,
      out,
      int(N),
      int(K));
}

// [mlxcel] 2 to 32 bf16 rows against one 2D NVFP4 weight on compute capability
// 10.x, weights read once (see fp_qmv_tc_multi). Returns false when the call
// does not qualify, leaving it to the caller's other paths.
template <int warps, int nv>
void fp_qmv_tc_multi_launch(
    int ng,
    const uint32_t* mat,
    const uint8_t* scales,
    const __nv_bfloat16* vec,
    __nv_bfloat16* out,
    uint32_t N,
    uint32_t K,
    uint32_t rows_x,
    cu::CommandEncoder& encoder) {
  dim3 grid{N / cu::fp_qmv_tc_rows};
  dim3 block{uint32_t(WARP_SIZE * warps)};
  auto launch = [&](auto kernel) {
    encoder.add_kernel_node(
        kernel, grid, block, mat, scales, vec, out, int(N), int(K), int(rows_x));
  };
  if (ng == 1) {
    launch(cu::fp_qmv_tc_multi<warps, nv, 1>);
  } else if (ng == 2) {
    launch(cu::fp_qmv_tc_multi<warps, nv, 2>);
  } else {
    launch(cu::fp_qmv_tc_multi<warps, nv, 4>);
  }
}

bool fp_qmv_tc_rows(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int bits,
    int group_size,
    cu::CommandEncoder& encoder) {
  const uint32_t K = x.shape(-1);
  const uint32_t N = out.shape(-1);
  if (K == 0 || N == 0) {
    return false;
  }
  const uint32_t rows_x = x.size() / K;
  if (rows_x < 2 || rows_x > 32 || bits != 4 || group_size != 16 ||
      w.ndim() != 2 || K % cu::fp_qmv_tc_k_step != 0 ||
      N % cu::fp_qmv_tc_rows != 0 || x.dtype() != bfloat16 ||
      out.dtype() != bfloat16 || !x.flags().row_contiguous ||
      !w.flags().row_contiguous || !scales.flags().row_contiguous ||
      encoder.device().compute_capability_major() != 10 ||
      !fp_qmv_tc_enabled()) {
    return false;
  }
  out.set_data(cu::malloc_async(out.nbytes(), encoder));
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  encoder.set_input_array(x);
  encoder.set_output_array(out);
  const int ng = rows_x <= 8 ? 1 : (rows_x <= 16 ? 2 : 4);
  const uint32_t* mat_ptr = gpu_ptr<uint32_t>(w);
  const uint8_t* s_ptr = gpu_ptr<uint8_t>(scales);
  const __nv_bfloat16* vec_ptr = gpu_ptr<__nv_bfloat16>(x);
  __nv_bfloat16* out_ptr = gpu_ptr<__nv_bfloat16>(out);
  auto multi = [&](auto launch) {
    launch(ng, mat_ptr, s_ptr, vec_ptr, out_ptr, N, K, rows_x, encoder);
  };
  switch (fp_qmv_tc_config(K)) {
    case 83:
      multi(fp_qmv_tc_multi_launch<8, 3>);
      break;
    case 82:
      multi(fp_qmv_tc_multi_launch<8, 2>);
      break;
    case 161:
      multi(fp_qmv_tc_multi_launch<16, 1>);
      break;
    case 81:
      multi(fp_qmv_tc_multi_launch<8, 1>);
      break;
    case 42:
      multi(fp_qmv_tc_multi_launch<4, 2>);
      break;
    default:
      multi(fp_qmv_tc_multi_launch<4, 1>);
      break;
  }
  return true;
}

void fp_qmv(
    const array& x,
    const array& w,
    const array& scales_,
    array& out,
    int bits,
    int group_size,
    cu::CommandEncoder& encoder,
    Stream s) {
  uint32_t M = x.shape(-2);
  uint32_t N = out.shape(-1);
  uint32_t K = x.shape(-1);
  uint32_t B = out.size() / (M * N);

  // Make sure the last two dims of x and w, s, b are contiguous. This should
  // be relaxed for x.
  array vec = ensure_row_contiguous_matrix(x, encoder, s);
  array mat = ensure_row_contiguous_matrix(w, encoder, s);
  array scales = ensure_row_contiguous_matrix(scales_, encoder, s);

  encoder.set_input_array(mat);
  encoder.set_input_array(scales);
  encoder.set_input_array(vec);
  encoder.set_output_array(out);

  // [mlxcel] Tensor-core path for one NVFP4 vector on compute capability 10.x.
  // The shared-memory stage holds 3 * K bytes, which bounds K at 64K.
  if (B == 1 && x.size() == K && bits == 4 && group_size == 16 &&
      K % cu::fp_qmv_tc_k_step == 0 && K <= 65536 &&
      N % cu::fp_qmv_tc_rows == 0 &&
      (out.dtype() == bfloat16 || out.dtype() == float16) &&
      encoder.device().compute_capability_major() == 10 &&
      fp_qmv_tc_enabled()) {
    dispatch_float_types(out.dtype(), "fp_qmv_tc", [&](auto type_tag) {
      using T = cuda_type_t<MLX_GET_TYPE(type_tag)>;
      if constexpr (
          std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
        const uint32_t* mat_ptr = gpu_ptr<uint32_t>(mat);
        const uint8_t* s_ptr = gpu_ptr<uint8_t>(scales);
        const T* vec_ptr = gpu_ptr<T>(vec);
        T* out_ptr = gpu_ptr<T>(out);
        auto single = [&](auto launch) {
          launch(mat_ptr, s_ptr, vec_ptr, out_ptr, N, K, encoder);
        };
        switch (fp_qmv_tc_config(K)) {
          case 83:
            single(fp_qmv_tc_launch<T, 8, 3>);
            break;
          case 82:
            single(fp_qmv_tc_launch<T, 8, 2>);
            break;
          case 161:
            single(fp_qmv_tc_launch<T, 16, 1>);
            break;
          case 81:
            single(fp_qmv_tc_launch<T, 8, 1>);
            break;
          case 42:
            single(fp_qmv_tc_launch<T, 4, 2>);
            break;
          default:
            single(fp_qmv_tc_launch<T, 4, 1>);
            break;
        }
      }
    });
    return;
  }

  dispatch_float_types(out.dtype(), "qmv", [&](auto type_tag) {
    using T = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (!std::is_same_v<T, double>) {
      dim3 block_dims{WARP_SIZE, rows_per_block};
      uint32_t blocks_y = (N + rows_per_block - 1) / rows_per_block;
      const uint32_t* mat_ptr = gpu_ptr<uint32_t>(mat);
      const T* vec_ptr = gpu_ptr<T>(vec);
      int n = fp_qmv_n_per_thread(mat_ptr, vec_ptr, K, bits);
      dispatch_1_2_4(n, [&](auto n) {
        if (B == 1) {
          auto kernel =
              cu::fp_qmv_single<T, rows_per_block, n.value, 4, 32, true>;
          if (bits == 8) {
            kernel = cu::fp_qmv_single<T, rows_per_block, n.value, 8, 32, true>;
          } else if (group_size == 16) {
            kernel =
                cu::fp_qmv_single<T, rows_per_block, n.value, 4, 16, false>;
          }
          encoder.add_kernel_node(
              kernel,
              {uint32_t(x.size() / K), blocks_y},
              block_dims,
              mat_ptr,
              gpu_ptr<uint8_t>(scales),
              vec_ptr,
              gpu_ptr<T>(out),
              N,
              K);
        } else {
          auto kernel =
              cu::fp_qmv_batched<T, rows_per_block, n.value, 4, 32, true>;
          if (bits == 8) {
            kernel =
                cu::fp_qmv_batched<T, rows_per_block, n.value, 8, 32, true>;
          } else if (group_size == 16) {
            kernel =
                cu::fp_qmv_batched<T, rows_per_block, n.value, 4, 16, false>;
          }
          encoder.add_kernel_node(
              kernel,
              {M, blocks_y, B},
              block_dims,
              mat_ptr,
              gpu_ptr<uint8_t>(scales),
              vec_ptr,
              gpu_ptr<T>(out),
              N,
              K,
              vec.ndim() - 2,
              const_param(vec.shape()),
              const_param(vec.strides()),
              mat.ndim() - 2,
              const_param(mat.shape()),
              const_param(mat.strides()),
              const_param(scales.strides()));
        }
      });
    }
  });
}

bool supports_fp_gather_qmv(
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
  constexpr uint32_t max_grid_yz_dim = 65535;
  if (mode == QuantizationMode::Affine || !transpose) {
    return false;
  }
  if (out.shape(-2) != 1) {
    return false;
  }
  if (!w.flags().row_contiguous || !scales.flags().row_contiguous) {
    return false;
  }
  int k = x.shape(-1);
  if (k < 512 || k % 32 != 0) {
    return false;
  }
  uint32_t n = out.shape(-1);
  if (n > rows_per_block * max_grid_yz_dim ||
      out.size() / n > max_grid_yz_dim) {
    return false;
  }
  return true;
}

void fp_gather_qmv(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    int bits,
    int group_size,
    cu::CommandEncoder& encoder) {
  uint32_t N = out.shape(-1);
  uint32_t K = x.shape(-1);
  uint32_t B = out.size() / N;

  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  if (global_scale) {
    encoder.set_input_array(*global_scale);
  }
  encoder.set_input_array(x);
  encoder.set_input_array(lhs_indices);
  encoder.set_input_array(rhs_indices);
  encoder.set_output_array(out);
  dispatch_float_types(out.dtype(), "gather_qmv", [&](auto type_tag) {
    using T = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (!std::is_same_v<T, double>) {
      dim3 block_dims{WARP_SIZE, rows_per_block};
      uint32_t blocks_y = (N + rows_per_block - 1) / rows_per_block;
      const uint32_t* mat_ptr = gpu_ptr<uint32_t>(w);
      const T* vec_ptr = gpu_ptr<T>(x);
      int n = fp_qmv_n_per_thread(mat_ptr, vec_ptr, K, bits);
      dispatch_1_2_4(n, [&](auto n) {
        auto kernel =
            cu::fp_gather_qmv<T, rows_per_block, n.value, 4, 32, true>;
        if (bits == 8) {
          kernel = cu::fp_gather_qmv<T, rows_per_block, n.value, 8, 32, true>;
        } else if (group_size == 16) {
          kernel = cu::fp_gather_qmv<T, rows_per_block, n.value, 4, 16, false>;
        }
        encoder.add_kernel_node(
            kernel,
            {1, blocks_y, B},
            block_dims,
            mat_ptr,
            gpu_ptr<uint8_t>(scales),
            global_scale ? gpu_ptr<float>(*global_scale) : nullptr,
            vec_ptr,
            gpu_ptr<T>(out),
            gpu_ptr<uint32_t>(lhs_indices),
            gpu_ptr<uint32_t>(rhs_indices),
            N,
            K);
      });
    }
  });
}

// [mlxcel] Activation side of the opt-in W4A4 NVFP4 decode
// (MLXCEL_NVFP4_W4A4_DECODE=1) in one launch: the tensor amax, the NVFP4
// codes, the block scales written straight into cuBLASLt's tiled layout (with
// the padding rows zeroed) and the GEMM's alpha and beta. It replaces five
// kernels (amax init, amax, rowwise quantize, scale swizzle, alpha) and
// reproduces the numerics of that sequence: the global encode scale
// (448 * 6) / amax, e4m3 block scales from block_amax / 6, and the same fp4
// conversion. Every block reduces the whole input for the amax (a few rows,
// read from L2), so the blocks need no grid-wide synchronisation; each then
// quantizes its share of the 16-value groups and zeroes its share of the
// padding rows, which no group writes.
namespace cu {

constexpr int act_prep_threads = 256;

template <typename T>
__global__ __launch_bounds__(act_prep_threads) void mlxcel_nvfp4_act_prep(
    const T* __restrict__ x,
    int64_t n,
    int rows,
    int k_groups,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ scales_tiled,
    int pad_rows,
    int tiled_cols,
    float* __restrict__ alpha,
    float* __restrict__ beta) {
  __shared__ float red[act_prep_threads / WARP_SIZE];
  float m = 0.0f;
  for (int64_t i = threadIdx.x; i < n / 8; i += act_prep_threads) {
    uint4 u = reinterpret_cast<const uint4*>(x)[i];
    const T* v = reinterpret_cast<const T*>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      m = fmaxf(m, fabsf(static_cast<float>(v[j])));
    }
  }
  for (int o = WARP_SIZE / 2; o > 0; o /= 2) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  }
  if (threadIdx.x % WARP_SIZE == 0) {
    red[threadIdx.x / WARP_SIZE] = m;
  }
  __syncthreads();
  float amax = 0.0f;
#pragma unroll
  for (int w = 0; w < act_prep_threads / WARP_SIZE; ++w) {
    amax = fmaxf(amax, red[w]);
  }
  // An all-zero input keeps a finite encode scale (its codes are zero either
  // way); the unfused sequence would divide by zero here.
  const float scale_enc =
      amax > 0.0f ? (F8E4M3_MAX * F4E2M1_MAX) / amax : 1.0f;
  const int64_t tid = int64_t(blockIdx.x) * act_prep_threads + threadIdx.x;
  const int64_t nthreads = int64_t(gridDim.x) * act_prep_threads;
  if (tid == 0) {
    constexpr float inv_scale_sq =
        1.0f / (F8E4M3_MAX * F4E2M1_MAX * F8E4M3_MAX * F4E2M1_MAX);
    *alpha = amax * (F8E4M3_MAX * F4E2M1_MAX) * inv_scale_sq;
    *beta = 0.0f;
  }
  // Tiled scale layout: 128-row x 4-column tiles, each stored as
  // [row % 32][row / 32 % 4][col % 4], so the four columns of one tile row
  // are one 32-bit word.
  auto tiled_word = [&](int64_t row, int col4) {
    return ((row / 128) * (tiled_cols / 4) + col4) * 128 + (row % 32) * 4 +
        ((row / 32) % 4);
  };
  const int col_words = tiled_cols / 4;
  const int64_t pad_words = int64_t(pad_rows - rows) * col_words;
  for (int64_t i = tid; i < pad_words; i += nthreads) {
    const int64_t row = rows + i / col_words;
    reinterpret_cast<uint32_t*>(scales_tiled)[tiled_word(
        row, static_cast<int>(i % col_words))] = 0u;
  }
  using Tx4 = Vector4_t<T>;
  const int64_t groups = n / 16;
  for (int64_t gi = tid; gi < groups; gi += nthreads) {
    alignas(16) T v[16];
    *reinterpret_cast<uint4*>(&v[0]) =
        reinterpret_cast<const uint4*>(x + gi * 16)[0];
    *reinterpret_cast<uint4*>(&v[8]) =
        reinterpret_cast<const uint4*>(x + gi * 16)[1];
    float bmax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      bmax = fmaxf(bmax, fabsf(static_cast<float>(v[j])));
    }
    float scale_dec_b = bmax / F4E2M1_MAX;
    scale_dec_b *= scale_enc;
    auto sc = cutlass::float_e4m3_t(scale_dec_b);
    const float scale_f = float(sc);
    const float scale_enc_b = scale_f > 0.0f ? scale_enc / scale_f : 0.0f;
    uint16_t q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      q[j] = scale_cvt_Tx4_to_fp4x4<T, false>(
          *reinterpret_cast<const Tx4*>(&v[4 * j]), scale_enc_b, 0u);
    }
    *reinterpret_cast<uint2*>(xq + gi * 8) =
        *reinterpret_cast<const uint2*>(q);
    const int64_t row = gi / k_groups;
    const int col = static_cast<int>(gi % k_groups);
    scales_tiled[tiled_word(row, col / 4) * 4 + (col % 4)] = sc.storage;
  }
}

} // namespace cu

void mlxcel_nvfp4_act_prep(
    const array& x,
    array& xq,
    array& scales_tiled,
    array& alpha,
    array& beta,
    int group_size,
    cu::CommandEncoder& encoder) {
  encoder.set_input_array(x);
  encoder.set_output_array(xq);
  encoder.set_output_array(scales_tiled);
  encoder.set_output_array(alpha);
  encoder.set_output_array(beta);
  const int K = x.shape(-1);
  const int rows = static_cast<int>(x.size() / K);
  const int pad_rows = static_cast<int>(scales_tiled.shape(0));
  const int tiled_cols = static_cast<int>(scales_tiled.shape(-1));
  const int64_t groups = x.size() / group_size;
  const int64_t pad_words = int64_t(pad_rows - rows) * (tiled_cols / 4);
  const int64_t work = std::max<int64_t>(groups, pad_words / 8);
  const uint32_t blocks = static_cast<uint32_t>(std::clamp<int64_t>(
      (work + cu::act_prep_threads - 1) / cu::act_prep_threads, 1, 64));
  dispatch_float_types(x.dtype(), "mlxcel_nvfp4_act_prep", [&](auto type_tag) {
    using T = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
      encoder.add_kernel_node(
          cu::mlxcel_nvfp4_act_prep<T>,
          dim3{blocks},
          dim3{cu::act_prep_threads},
          gpu_ptr<T>(x),
          static_cast<int64_t>(x.size()),
          static_cast<int>(rows),
          static_cast<int>(K / group_size),
          gpu_ptr<uint8_t>(xq),
          gpu_ptr<uint8_t>(scales_tiled),
          static_cast<int>(pad_rows),
          static_cast<int>(tiled_cols),
          gpu_ptr<float>(alpha),
          gpu_ptr<float>(beta));
    }
  });
}

// [mlxcel] W4A4 NVFP4 GEMM for a few activation rows (decode, verify blocks),
// as CUTLASS's sm100 block-scaled kernel with one CTA per 128 x 64 output tile
// (tcgen05 `kind::mxf4nvf4`, FP4 on both operands). The weight is operand A
// (M = output features, K-major) and the quantized activations operand B
// (N = rows, padded to the 64-wide tile by TMA's zero fill), so the output
// tile is column-major [N, M], which is the row-major [rows, out] MLX expects.
// Both scale operands are in the 128 x 4 tiled layout that
// mlxcel_nvfp4_act_prep and pad_and_swizzle_scales write (the same layout
// cuBLASLt reads). The kernel is added as a plain graph node, unlike
// cuBLASLt's call, which CUDA graphs capture as a child graph on every step
// (Step 12 of the Gemma 4 sm_100 report). On a B200 it takes 17.0 us for a
// 21504 x 5376 projection, 25.5 us for 43008 x 5376 and 20.4 us for
// 5376 x 21504, against 21.3, 36.5 and 23.9 us for the W4A16 GEMV.
namespace cu {

// TileN is the width of the activation side of the tile. A decode step has
// one to a few rows, and a 64-wide tile spends most of each pipeline stage's
// shared memory on zero-filled activation rows and their scales; an 8-wide
// tile leaves room for 10 stages of weights instead of 7. CUTLASS v4.4.2 only
// accepts 64 to 256, so the 8- and 16-wide tiles rely on the header overlays
// in overlays/cuda/cutlass/include, which are only correct when the
// activation rows fit in one tile (checked in mlxcel_nvfp4_w4a4_gemm). This
// is FlashInfer's decode tactic for these shapes (CuTe DSL
// Sm100BlockScaledPersistentDenseGemmKernel, mma tile 128 x 8, swap_ab).
// A 32-wide tile reads one 128-row scale block per tile, so past 32 rows its
// activation scales must be written padded (mlxcel_nvfp4_w4a4_wants_pad32).
// ClusterM > 1 puts that many SM pairs (or SMs) in a cluster along the weight
// rows, which share the activation tile through multicast.
template <typename TD, bool TwoSm = false, int TileN = 64, int ClusterM = 1>
struct W4A4Gemm {
  using Elem = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
  using Tile = cute::Shape<cute::Int<TwoSm ? 256 : 128>, cute::Int<TileN>, cute::_256>;
  using Cluster = cute::Shape<cute::Int<(TwoSm ? 2 : 1) * ClusterM>, cute::_1, cute::_1>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100,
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
      std::conditional_t<
          TwoSm,
          cutlass::epilogue::TmaWarpSpecialized2Sm,
          cutlass::epilogue::TmaWarpSpecialized1Sm>>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100,
      cutlass::arch::OpClassBlockScaledTensorOp,
      Elem,
      cutlass::layout::RowMajor,
      32,
      Elem,
      cutlass::layout::ColumnMajor,
      32,
      float,
      Tile,
      Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
      std::conditional_t<
          TwoSm,
          cutlass::gemm::KernelTmaWarpSpecialized2SmNvf4Sm100,
          cutlass::gemm::KernelTmaWarpSpecialized1SmNvf4Sm100>>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::
      GemmUniversal<cute::Shape<int, int, int, int>, Mainloop, Epilogue, void>;
};

// Packed strides for the (rows, cols, batch) operands, as CUTLASS's
// make_cute_packed_stride sets them: a K-major or row-major operand takes
// `cols` as its leading stride, a column-major output its row count.
template <class IntT>
cute::Stride<IntT, cute::Int<1>, int64_t>
w4a4_packed(cute::Stride<IntT, cute::Int<1>, int64_t> s, int rows, int cols) {
  cute::get<0>(s) = static_cast<IntT>(cols);
  cute::get<2>(s) = int64_t(rows) * cols;
  return s;
}
template <class IntT>
cute::Stride<cute::Int<1>, IntT, int64_t>
w4a4_packed(cute::Stride<cute::Int<1>, IntT, int64_t> s, int rows, int cols) {
  cute::get<1>(s) = static_cast<IntT>(rows);
  cute::get<2>(s) = int64_t(rows) * cols;
  return s;
}

inline bool w4a4_env_on(const char* name) {
  const char* e = std::getenv(name);
  return !(e && e[0] == '0' && e[1] == '\0');
}

// A 256-row tile on a pair of SMs (CUTLASS's 2SM kernel) when the weight's
// row count allows it: each SM of the pair holds half of the activation
// tile, which leaves shared memory for more pipeline stages, and at decode
// the down projection streams its weight from 42 SMs. Measured on a B200,
// Gemma 4 31B: gate+up 26.2 to 22.7 us, down 19.1 to 17.6 us; the sums are
// unchanged. MLXCEL_NVFP4_W4A4_2SM=0 keeps the 1SM kernel.
inline bool w4a4_two_sm() {
  static const bool on = w4a4_env_on("MLXCEL_NVFP4_W4A4_2SM");
  return on;
}

// An 8- or 16-wide activation tile when the rows fit in it (W4A4Gemm).
// Measured on a B200, Gemma 4 31B decode: down 17.6 to 15.9 us, gate+up
// 22.7 to 23.2 us against the 2SM kernel, decode 124.0 to 125.5 tok/s, the
// sums unchanged (the K order is the same). MLXCEL_NVFP4_W4A4_NARROW=0
// keeps the 64-wide tiles.
inline bool w4a4_narrow() {
  static const bool on = w4a4_env_on("MLXCEL_NVFP4_W4A4_NARROW");
  return on;
}

// A 128-wide activation tile on the SM pair once a GEMM has 128 rows or
// more (prefill). Measured on a B200, Gemma 4 31B, 1024 rows: gate+up 135.6
// to 96.7 us, down 67.5 to 51.9 us; pp512 16040 to 16870 tok/s; the sums
// are unchanged (one MMA chain along K per output). A 256-wide tile halved
// pp512 (7225 tok/s). MLXCEL_NVFP4_W4A4_WIDE=0 keeps the 64-wide tile.
inline bool w4a4_wide() {
  static const bool on = w4a4_env_on("MLXCEL_NVFP4_W4A4_WIDE");
  return on;
}

// 17 to 64 activation rows (batched decode) on SM pairs (Gemma 4 sm_100
// report, Step 93): a 32-wide tile, and past 32 rows either a 32-wide tile
// over padded scales when the weight has few 256-row tiles (the down
// projection) or the 64-wide tile in a 4x1 cluster when it has many
// (gate+up). MLXCEL_NVFP4_W4A4_MID=0 keeps the 64-wide 2x1 kernel.
inline bool w4a4_mid() {
  static const bool on =
      w4a4_env_on("MLXCEL_NVFP4_W4A4_MID") && w4a4_two_sm();
  return on;
}

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

// Tactics of the W4A4 GEMM, all summing each output along K in the same
// order, so the choice changes the time and never the result:
//   0  64-wide activation tile, one SM      1  64-wide, SM pair (2x1)
//   2  128-wide, SM pair                    3  64-wide, two SM pairs (4x1)
//   16 8-wide, one SM (rows <= 8)           32 16-wide, one SM (rows <= 16)
//   64 32-wide, SM pair (rows <= 32, or padded scales past that)
constexpr int kW4A4Tags[] = {16, 32, 64, 3, 2, 1, 0};

struct W4A4Ptrs {
  const void* w;
  const void* xq;
  const void* sw;
  const void* sx;
  const float* alpha;
  void* out;
};

inline int w4a4_sm_count(int device) {
  static std::mutex mutex;
  static std::unordered_map<int, int> counts;
  std::lock_guard<std::mutex> lock(mutex);
  auto [found, inserted] = counts.try_emplace(device, 0);
  if (inserted) {
    found->second =
        cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device);
  }
  return found->second;
}

// Whether tactic `tag` can run `rows` rows of an M x K weight; `pad32` says
// the activation scales are padded for the 32-wide tile (only that tile
// reads them).
inline bool w4a4_tag_ok(int tag, int rows, int M, bool pad32) {
  const bool two = tag == 1 || tag == 2 || tag == 3 || tag == 64;
  if (two && M % (tag == 3 ? 512 : 256) != 0) {
    return false;
  }
  if (pad32 != (tag == 64 && rows > 32)) {
    return false;
  }
  switch (tag) {
    case 16:
      return rows <= 8;
    case 32:
      return rows <= 16;
    case 64:
      return rows <= 64;
    default:
      return true;
  }
}

// Builds the kernel's parameters for tactic kTag and adds it to the encoder's
// graph, or launches it on `stream` when the encoder is null (autotuning).
template <typename TD, int kTag>
bool w4a4_launch(
    const W4A4Ptrs& p,
    int rows,
    int M,
    int K,
    bool pad32,
    int device,
    CommandEncoder* encoder,
    cudaStream_t stream) {
  constexpr bool kTwo = kTag == 1 || kTag == 2 || kTag == 3 || kTag == 64;
  constexpr int kTileN = kTag >= 16 ? kTag / 2 : (kTag == 2 ? 128 : 64);
  constexpr int kClusterM = kTag == 3 ? 2 : 1;
  using Kernel = typename W4A4Gemm<TD, kTwo, kTileN, kClusterM>::Kernel;
  if (!w4a4_tag_ok(kTag, rows, M, pad32)) {
    return false;
  }
  using Main = typename Kernel::CollectiveMainloop;
  using Sm = typename Main::Sm1xxBlkScaledConfig;
  using EA = typename cutlass::float_e2m1_t;
  using ES = typename cutlass::float_ue4m3_t;
  auto sA = w4a4_packed(typename Kernel::StrideA{}, M, K);
  auto sB = w4a4_packed(typename Kernel::StrideB{}, rows, K);
  auto sD = w4a4_packed(typename Kernel::StrideD{}, M, rows);
  auto shape = cute::make_shape(M, rows, K, 1);
  auto lSFA = Sm::tile_atom_to_shape_SFA(shape);
  auto lSFB = Sm::tile_atom_to_shape_SFB(cute::make_shape(
      M, kTileN == 32 ? (rows + 31) / 32 * 128 : rows, K, 1));
  typename Kernel::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {M, rows, K, 1},
      {reinterpret_cast<const EA*>(p.w),
       sA,
       reinterpret_cast<const EA*>(p.xq),
       sB,
       reinterpret_cast<const ES*>(p.sw),
       lSFA,
       reinterpret_cast<const ES*>(p.sx),
       lSFB},
      {{}, nullptr, sD, reinterpret_cast<TD*>(p.out), sD}};
  args.epilogue.thread.alpha_ptr = p.alpha;
  args.epilogue.thread.beta = 0.0f;
  args.hw_info.device_id = device;
  args.hw_info.sm_count = w4a4_sm_count(device);
  if (!Kernel::can_implement(args)) {
    return false;
  }
  auto params = Kernel::to_underlying_arguments(args, nullptr);
  const dim3 grid = Kernel::get_grid_shape(params);
  const dim3 block = Kernel::get_block_shape();
  constexpr int smem = Kernel::SharedStorageSize;
  auto kernel = cutlass::device_kernel<Kernel>;
  static bool attr_set = [&] {
    CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)attr_set;
  const dim3 cluster{(kTwo ? 2u : 1u) * kClusterM, 1, 1};
  if (encoder != nullptr) {
    encoder->add_kernel_node_ex(
        kernel, grid, block, cluster, uint32_t(smem), params);
    return true;
  }
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cluster.x;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, params) == cudaSuccess;
}

template <typename TD>
bool w4a4_dispatch(
    int tag,
    const W4A4Ptrs& p,
    int rows,
    int M,
    int K,
    bool pad32,
    int device,
    CommandEncoder* encoder,
    cudaStream_t stream) {
  switch (tag) {
#define MLXCEL_W4A4_TAG(t)                \
  case t:                                 \
    return w4a4_launch<TD, t>(            \
        p, rows, M, K, pad32, device, encoder, stream);
    MLXCEL_W4A4_TAG(0)
    MLXCEL_W4A4_TAG(1)
    MLXCEL_W4A4_TAG(2)
    MLXCEL_W4A4_TAG(3)
    MLXCEL_W4A4_TAG(16)
    MLXCEL_W4A4_TAG(32)
    MLXCEL_W4A4_TAG(64)
#undef MLXCEL_W4A4_TAG
    default:
      return false;
  }
}

// The measured rules of Steps 28, 34, 46 and 93 for a bf16 GEMM: the tactic
// when autotuning is off, and the one autotuning must beat.
inline int w4a4_default_tag(int rows, int M, bool can_pad, int device) {
  const int pairs = w4a4_sm_count(device) / 2;
  if (w4a4_narrow() && rows <= 8) {
    return 16;
  }
  if (w4a4_narrow() && rows <= 16) {
    return 32;
  }
  if (w4a4_mid() && rows <= 32 && M % 256 == 0) {
    return 64;
  }
  if (w4a4_mid() && rows <= 64 && can_pad && M % 256 == 0 &&
      (M / 256) * ((rows + 31) / 32) <= pairs) {
    return 64;
  }
  if (w4a4_mid() && rows > 32 && rows <= 64 && M % 512 == 0 &&
      M / 256 > pairs) {
    return 3;
  }
  if (w4a4_two_sm() && w4a4_wide() && rows >= 128 && M % 256 == 0) {
    return 2;
  }
  if (w4a4_two_sm() && M % 256 == 0) {
    return 1;
  }
  return 0;
}

// Autotuning (Report Step 95). A bf16 W4A4 GEMM of a new weight shape and
// row bucket times every tactic once, on its real weight with scratch
// activations and the L2 cleared before each launch (in a decode step the
// weights are not in L2), and keeps the fastest when it beats the measured
// rule above by 2%. Choices persist in MLXCEL_W4A4_AUTOTUNE_CACHE, by default
// ${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/autotune/w4a4-<device>.tsv, and load at
// the next start. MLXCEL_W4A4_AUTOTUNE=0 keeps the rules. The names are not
// MLXCEL_AUTOTUNE*, which belong to the opt-in tactic tuner of issue #906
// (default off), while this one is on by default. Every tactic sums in the same order, so
// tuning changes speed only.
inline bool w4a4_autotune_on() {
  static const bool on = w4a4_env_on("MLXCEL_W4A4_AUTOTUNE");
  return on;
}

inline int w4a4_bucket(int rows) {
  if (rows <= 8) {
    return 8;
  }
  if (rows <= 16) {
    return 16;
  }
  if (rows <= 64) {
    return (rows + 7) / 8 * 8;
  }
  int b = 128;
  while (b < rows) {
    b *= 2;
  }
  return b;
}

struct W4A4TuneCache {
  std::mutex mu;
  bool loaded = false;
  std::string path;
  std::unordered_map<std::string, int> tags;
  void* scratch = nullptr;
  size_t scratch_bytes = 0;
  void* flush = nullptr;
  cudaStream_t stream = nullptr;
};

// A tactic, scratch allocation and stream belong to one physical device and
// this one kernel variant. A process serving mixed devices must never reuse a
// pointer or a timing result produced on another adapter.
inline W4A4TuneCache& w4a4_tune_cache(int device) {
  static std::mutex mutex;
  static std::unordered_map<int, std::unique_ptr<W4A4TuneCache>> caches;
  std::lock_guard<std::mutex> lock(mutex);
  auto [found, _] = caches.try_emplace(device, nullptr);
  if (!found->second) {
    found->second = std::make_unique<W4A4TuneCache>();
  }
  return *found->second;
}

inline std::string w4a4_tune_key(int M, int K, int bucket, bool can_pad) {
  return std::to_string(M) + " " + std::to_string(K) + " " +
      std::to_string(bucket) + " " + (can_pad ? "1" : "0");
}

inline void w4a4_tune_load(W4A4TuneCache& c, int device) {
  if (c.loaded) {
    return;
  }
  c.loaded = true;
  const char* cache_dir = std::getenv("MLXCEL_CACHE_DIR");
  const char* home = std::getenv("HOME");
  if (const char* e = std::getenv("MLXCEL_W4A4_AUTOTUNE_CACHE")) {
    c.path = e;
  } else if ((cache_dir && cache_dir[0]) || home) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);
    std::string name = prop.name;
    for (auto& ch : name) {
      if (!std::isalnum(static_cast<unsigned char>(ch))) {
        ch = '_';
      }
    }
    const std::string root = cache_dir && cache_dir[0]
        ? std::string(cache_dir)
        : std::string(home) + "/.cache/mlxcel";
    c.path = root + "/autotune/w4a4-" + name +
        "-sm" + std::to_string(prop.multiProcessorCount) + ".tsv";
  }
  if (c.path.empty()) {
    return;
  }
  std::ifstream in(c.path);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string version;
    int m, k, b, pad, tag;
    if (ls >> version >> m >> k >> b >> pad >> tag && version == "v1") {
      c.tags[w4a4_tune_key(m, k, b, pad != 0)] = tag;
    }
  }
}

inline void w4a4_tune_store(
    W4A4TuneCache& c,
    int M,
    int K,
    int bucket,
    bool can_pad,
    int tag,
    float best_us,
    float rule_us) {
  if (c.path.empty()) {
    return;
  }
  std::error_code ec;
  std::filesystem::create_directories(
      std::filesystem::path(c.path).parent_path(), ec);
  std::ofstream out(c.path, std::ios::app);
  out << "v1 " << M << " " << K << " " << bucket << " " << (can_pad ? 1 : 0)
      << " " << tag << " " << best_us << " " << rule_us << "\n";
}

// Reads `n` 16-byte words, which evicts the L2 without leaving dirty lines
// whose write-back would slow the next kernel (a memset flush did: the
// tuner then timed the down projection 7 us slower than a decode step runs
// it, and chose the wrong tile).
__global__ void w4a4_l2_flush(const uint4* __restrict__ p, size_t n, uint4* sink) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    const uint4 v = __ldcg(p + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) {
    sink[0] = make_uint4(acc, 0, 0, 0);
  }
}

// Time of tactic `tag` with a cold L2, or a negative number when it cannot
// take the shape. CUDA events resolve about 2 us on this host, too coarse
// for one launch, so a batch of ten L2 flushes (`w4a4_l2_flush`) each followed by the GEMM is
// timed against ten flushes alone; the best of three rounds is kept.
inline float w4a4_time(
    int tag,
    const W4A4Ptrs& p,
    int rows,
    int M,
    int K,
    bool pad32,
    int device,
    cudaStream_t stream,
    void* flush,
    size_t flush_bytes) {
  constexpr int kReps = 10;
  cudaEvent_t e[3];
  for (auto& x : e) {
    cudaEventCreate(&x);
  }
  // A first launch loads the kernel and checks the shape.
  bool ok = w4a4_dispatch<cutlass::bfloat16_t>(
      tag, p, rows, M, K, pad32, device, nullptr, stream);
  float best = -1.0f;
  for (int round = 0; round < 3 && ok; round++) {
    cudaEventRecord(e[0], stream);
    for (int i = 0; i < kReps && ok; i++) {
      w4a4_l2_flush<<<1184, 256, 0, stream>>>(
          static_cast<const uint4*>(flush), flush_bytes / 16,
          static_cast<uint4*>(flush));
      ok = w4a4_dispatch<cutlass::bfloat16_t>(
          tag, p, rows, M, K, pad32, device, nullptr, stream);
    }
    cudaEventRecord(e[1], stream);
    for (int i = 0; i < kReps; i++) {
      w4a4_l2_flush<<<1184, 256, 0, stream>>>(
          static_cast<const uint4*>(flush), flush_bytes / 16,
          static_cast<uint4*>(flush));
    }
    cudaEventRecord(e[2], stream);
    cudaEventSynchronize(e[2]);
    float with_ms = 0.0f;
    float without_ms = 0.0f;
    cudaEventElapsedTime(&with_ms, e[0], e[1]);
    cudaEventElapsedTime(&without_ms, e[1], e[2]);
    const float us = (with_ms - without_ms) * 1000.0f / kReps;
    if (best < 0.0f || us < best) {
      best = us;
    }
  }
  for (auto& x : e) {
    cudaEventDestroy(x);
  }
  if (!ok || cudaGetLastError() != cudaSuccess) {
    return -1.0f;
  }
  return best;
}

// The tactic for a bf16 GEMM of `rows` rows over an M x K weight; `can_pad`
// says the caller can write padded activation scales (tactic 64 past 32
// rows).
inline int w4a4_tactic(
    int rows,
    int M,
    int K,
    bool can_pad,
    const W4A4Ptrs& real,
    int device) {
  const int rule = w4a4_default_tag(rows, M, can_pad, device);
  if (!w4a4_autotune_on() || rows > 512) {
    return rule;
  }
  const int bucket = w4a4_bucket(rows);
  auto& c = w4a4_tune_cache(device);
  std::lock_guard<std::mutex> lock(c.mu);
  w4a4_tune_load(c, device);
  const std::string key = w4a4_tune_key(M, K, bucket, can_pad);
  if (auto it = c.tags.find(key); it != c.tags.end()) {
    const int tag = it->second;
    // A tactic tuned at the bucket's top row count also runs every row count
    // below it, except the padded 32-wide tile at 32 rows or fewer.
    const bool pad = tag == 64 && rows > 32;
    return w4a4_tag_ok(tag, rows, M, pad) && (!pad || can_pad) ? tag : rule;
  }
  // Scratch activations, output and an L2-sized flush buffer, once.
  constexpr size_t flush_bytes = size_t(256) << 20;
  const size_t rows_sf = size_t(bucket + 127) / 128 * 128 * 4;
  const size_t need = size_t(bucket) * K / 2 + rows_sf * (K / 16) +
      size_t(bucket) * M * 2 + (size_t(3) << 8);
  CHECK_CUDA_ERROR(cudaDeviceSynchronize());
  if (c.stream == nullptr) {
    CHECK_CUDA_ERROR(
        cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
    CHECK_CUDA_ERROR(cudaMalloc(&c.flush, flush_bytes));
    CHECK_CUDA_ERROR(cudaMemsetAsync(c.flush, 0, flush_bytes, c.stream));
  }
  if (need > c.scratch_bytes) {
    if (c.scratch != nullptr) {
      CHECK_CUDA_ERROR(cudaFree(c.scratch));
    }
    CHECK_CUDA_ERROR(cudaMalloc(&c.scratch, need));
    c.scratch_bytes = need;
  }
  auto* base = static_cast<uint8_t*>(c.scratch);
  W4A4Ptrs p = real;
  p.xq = base;
  p.sx = base + size_t(bucket) * K / 2;
  p.out = base + size_t(bucket) * K / 2 + rows_sf * (K / 16) + 256;
  // Codes of 0.5 and scales of 1.0 (e4m3 0x38): plain finite values.
  CHECK_CUDA_ERROR(
      cudaMemsetAsync(base, 0x11, size_t(bucket) * K / 2, c.stream));
  CHECK_CUDA_ERROR(cudaMemsetAsync(
      const_cast<void*>(p.sx), 0x38, rows_sf * (K / 16), c.stream));
  int best = rule;
  float rule_us = -1.0f;
  float best_us = -1.0f;
  for (int tag : kW4A4Tags) {
    const bool pad = tag == 64 && bucket > 32;
    if (pad && !can_pad) {
      continue;
    }
    const float us = w4a4_time(
        tag,
        p,
        bucket,
        M,
        K,
        pad,
        device,
        c.stream,
        c.flush,
        flush_bytes);
    if (us < 0.0f) {
      continue;
    }
    if (tag == rule) {
      rule_us = us;
    }
    if (best_us < 0.0f || us < best_us) {
      best_us = us;
      best = tag;
    }
  }
  CHECK_CUDA_ERROR(cudaStreamSynchronize(c.stream));
  if (rule_us > 0.0f && best_us > 0.98f * rule_us) {
    best = rule;
  }
  if (const char* d = std::getenv("MLXCEL_W4A4_AUTOTUNE_DEBUG");
      d && d[0] == '1') {
    fprintf(
        stderr,
        "[mlxcel autotune] w4a4 M=%d K=%d rows<=%d pad=%d: tactic %d "
        "(%.2f us), rule %d (%.2f us)\n",
        M,
        K,
        bucket,
        can_pad ? 1 : 0,
        best,
        best == rule ? rule_us : best_us,
        rule,
        rule_us);
  }
  c.tags[key] = best;
  w4a4_tune_store(c, M, K, bucket, can_pad, best, best_us, rule_us);
  const bool pad = best == 64 && rows > 32;
  return w4a4_tag_ok(best, rows, M, pad) ? best : rule;
}

inline W4A4Ptrs w4a4_ptrs(
    const array& xq,
    const array& sx,
    const array& w,
    const array& sw,
    const array& alpha,
    array* out) {
  return W4A4Ptrs{
      gpu_ptr<uint8_t>(w),
      gpu_ptr<uint8_t>(xq),
      gpu_ptr<uint8_t>(sw),
      gpu_ptr<uint8_t>(sx),
      gpu_ptr<float>(alpha),
      out != nullptr ? static_cast<void*>(gpu_ptr<uint8_t>(*out)) : nullptr};
}

#endif // CUTLASS_ARCH_MMA_SM100_SUPPORTED

} // namespace cu

// Whether the W4A4 GEMM of `rows` rows over the M x K weight `w` will read
// activation scales padded for the 32-wide tile (mlxcel_nvfp4_quant_static
// with pad32), so the caller quantizes them that way. Asks the tactic the
// GEMM will take, autotuning it on first use.
bool mlxcel_nvfp4_w4a4_wants_pad32(
    int rows,
    int M,
    int K,
    Dtype out_dtype,
    const array& w,
    const array& scales_w_tiled,
    const array& alpha,
    cu::CommandEncoder& encoder) {
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  if (encoder.device().compute_capability_major() != 10 || rows <= 32 ||
      rows > 64 || out_dtype != bfloat16 || M % 128 != 0 ||
      K % 256 != 0) {
    return false;
  }
  const int device = encoder.device().cuda_device();
  // Only the weight pointers are read for tuning; the activations are scratch.
  const auto real = cu::W4A4Ptrs{
      gpu_ptr<uint8_t>(w),
      nullptr,
      gpu_ptr<uint8_t>(scales_w_tiled),
      nullptr,
      gpu_ptr<float>(alpha),
      nullptr};
  return cu::w4a4_tactic(rows, M, K, true, real, device) == 64;
#else
  return false;
#endif
}

// out[rows, M] = alpha * (xq[rows, K] . w[M, K]^T), both operands NVFP4 with
// tiled e4m3 block scales; `alpha` and `beta` are device scalars. Returns
// Unavailable when the GEMM cannot safely take the layout or cuBLASLt has no
// usable algorithm, leaving a general matmul caller to its W4A16 path.
// `scales_x_pad32` says the activation scales of row r sit at padded row
// (r / 32) * 128 + r % 32 (mlxcel_nvfp4_quant_static with pad32, as
// mlxcel_nvfp4_w4a4_wants_pad32 asks); only the 32-wide tile reads that.
Nvfp4W4a4Backend mlxcel_nvfp4_w4a4_gemm(
    const array& xq,
    const array& scales_x_tiled,
    const array& w,
    const array& scales_w_tiled,
    const array& alpha,
    const array& beta,
    array& out,
    int rows,
    int M,
    int K,
    cu::CommandEncoder& encoder,
    bool scales_x_pad32) {
  const int tiled_rows =
      scales_x_pad32 ? ((rows + 31) / 32) * 128 : rows;
  const auto [x_scale_rows, x_scale_cols] =
      get_padded_scale_dims(tiled_rows, K / 16);
  const auto [w_scale_rows, w_scale_cols] =
      get_padded_scale_dims(M, K / 16);
  if (rows < 1 || M < 1 || K % 64 != 0 ||
      (out.dtype() != bfloat16 && out.dtype() != float16) ||
      xq.dtype() != uint32 || xq.ndim() != 2 ||
      xq.shape(0) != rows || xq.shape(1) * 8 != K ||
      w.dtype() != uint32 || w.ndim() != 2 || w.shape(0) != M ||
      w.shape(1) * 8 != K || scales_x_tiled.dtype() != uint8 ||
      scales_x_tiled.ndim() != 2 ||
      scales_x_tiled.shape(0) != x_scale_rows ||
      scales_x_tiled.shape(1) != x_scale_cols ||
      scales_w_tiled.dtype() != uint8 || scales_w_tiled.ndim() != 2 ||
      scales_w_tiled.shape(0) != w_scale_rows ||
      scales_w_tiled.shape(1) != w_scale_cols ||
      alpha.dtype() != float32 || alpha.size() < 1 ||
      beta.dtype() != float32 || beta.size() < 1 ||
      out.size() != int64_t(rows) * M) {
    return Nvfp4W4a4Backend::Unavailable;
  }
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  if (encoder.device().compute_capability_major() == 10 && M % 128 == 0 &&
      K % 256 == 0 &&
      (!scales_x_pad32 ||
       (out.dtype() == bfloat16 && M % 256 == 0 && rows <= 64))) {
    const int device = encoder.device().cuda_device();
    encoder.set_input_array(xq);
    encoder.set_input_array(scales_x_tiled);
    encoder.set_input_array(w);
    encoder.set_input_array(scales_w_tiled);
    encoder.set_input_array(alpha);
    encoder.set_output_array(out);
    const auto p =
        cu::w4a4_ptrs(xq, scales_x_tiled, w, scales_w_tiled, alpha, &out);
    if (out.dtype() != bfloat16) {
      if (cu::w4a4_dispatch<cutlass::half_t>(
              0, p, rows, M, K, false, device, &encoder, nullptr)) {
        return Nvfp4W4a4Backend::Cutlass;
      }
    } else if (scales_x_pad32) {
      if (cu::w4a4_dispatch<cutlass::bfloat16_t>(
              64, p, rows, M, K, true, device, &encoder, nullptr)) {
        return Nvfp4W4a4Backend::Cutlass;
      }
    } else {
      const int tag = cu::w4a4_tactic(rows, M, K, false, p, device);
      for (int t : {tag, 1, 0}) {
        if (cu::w4a4_dispatch<cutlass::bfloat16_t>(
                t, p, rows, M, K, false, device, &encoder, nullptr)) {
          return Nvfp4W4a4Backend::Cutlass;
        }
      }
    }
  }
#endif
  // The 32-wide CUTLASS tactic uses a private padded scale layout. Every
  // other activation scale plane is in cuBLASLt's documented tiled layout.
  if (scales_x_pad32) {
    return Nvfp4W4a4Backend::Unavailable;
  }
  GemmScalars scalars{alpha, beta};
  try {
    qqmm_impl(
        encoder,
        rows,
        M,
        K,
        /* a_transposed = */ false,
        /* lda = */ K,
        /* b_transposed = */ true,
        /* ldb = */ K,
        out,
        xq,
        w,
        scales_x_tiled,
        scales_w_tiled,
        QuantizationMode::Nvfp4,
        scalars);
  } catch (const std::runtime_error& error) {
    if (std::string_view(error.what()) == "Can not find algorithm for matmul.") {
      return Nvfp4W4a4Backend::Unavailable;
    }
    throw;
  }
  return Nvfp4W4a4Backend::CublasLt;
}

// [mlxcel] Activation quantization for the opt-in W4A4 Gemma MLP
// (default on sm_100; MLXCEL_NVFP4_W4A4_MLP=0 turns it off) with the checkpoint's static `input_scale`, as
// vLLM and SGLang serve ModelOpt NVFP4: no amax pass, so each thread owns one
// 16-value group and nothing reduces across the tensor. In GeGLU form the
// value quantized is gelu_tanh(gate) * up rounded to T, which fuses the GeGLU
// activation into the down projection's quantization. Block scales go
// straight into the 128 x 4 tiled layout the block-scaled GEMM reads; the
// Padding cells of that layout are cleared before packing. cuBLASLt requires
// out-of-bounds block scales to be zero, and the async allocator may recycle a
// scale plane whose padding still contains a previous projection's values.
namespace cu {

constexpr int quant_static_threads = 128;
// Four lanes share one 16-value group, four values each, so a decode row's
// few hundred groups spread over enough warps to hide the load and tanh
// latency; the group amax is combined with two shuffles.
constexpr int quant_static_lanes = 4;

template <typename T, bool kGeluMul>
__global__ __launch_bounds__(quant_static_threads) void mlxcel_nvfp4_quant_static(
    const T* __restrict__ a,
    int64_t lda,
    int64_t up_offset,
    int64_t groups,
    int k_groups,
    const float* __restrict__ input_scale,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ scales_tiled,
    int tiled_cols,
    bool pad32) {
  const int64_t t = int64_t(blockIdx.x) * quant_static_threads + threadIdx.x;
  const int64_t gi = t / quant_static_lanes;
  const int lane = static_cast<int>(t % quant_static_lanes);
  // Whole groups per warp, so a group's lanes leave together.
  if (gi >= groups) {
    return;
  }
  const int64_t row = gi / k_groups;
  const int col = static_cast<int>(gi % k_groups);
  const T* src = a + row * lda + int64_t(col) * 16 + lane * 4;
  alignas(8) T v[4];
  *reinterpret_cast<uint2*>(v) = *reinterpret_cast<const uint2*>(src);
  if constexpr (kGeluMul) {
    alignas(8) T u[4];
    *reinterpret_cast<uint2*>(u) = *reinterpret_cast<const uint2*>(src + up_offset);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g = static_cast<float>(v[j]);
      const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
      v[j] = static_cast<T>(0.5f * g * (1.0f + tanhf(inner)) * static_cast<float>(u[j]));
    }
  }
  float bmax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    bmax = fmaxf(bmax, fabsf(static_cast<float>(v[j])));
  }
  const unsigned mask = __activemask();
  bmax = fmaxf(bmax, __shfl_xor_sync(mask, bmax, 1));
  bmax = fmaxf(bmax, __shfl_xor_sync(mask, bmax, 2));
  const float scale_enc = 1.0f / *input_scale;
  const float scale_dec_b = fminf(bmax / F4E2M1_MAX * scale_enc, F8E4M3_MAX);
  auto sc = cutlass::float_e4m3_t(scale_dec_b);
  const float scf = float(sc);
  const float scale_enc_b = scf > 0.0f ? scale_enc / scf : 0.0f;
  using Tx4 = Vector4_t<T>;
  const uint16_t q = scale_cvt_Tx4_to_fp4x4<T, false>(
      *reinterpret_cast<const Tx4*>(v), scale_enc_b, 0u);
  *reinterpret_cast<uint16_t*>(xq + gi * 8 + lane * 2) = q;
  if (lane == 0) {
    // Padded for the 32-wide GEMM tile: row r at (r / 32) * 128 + r % 32.
    const int64_t srow = pad32 ? (row / 32) * 128 + row % 32 : row;
    const int64_t word = ((srow / 128) * (tiled_cols / 4) + col / 4) * 128 +
        (srow % 32) * 4 + ((srow / 32) % 4);
    scales_tiled[word * 4 + (col % 4)] = sc.storage;
  }
}

// Many rows (prefill): one thread per 16-value group, two 16-byte loads per
// operand, and the row from blockIdx.y, so no lane shuffles and no 64-bit
// division. Each value, the group amax and every 4-value conversion are
// computed as above, so the bytes are the same.
constexpr int quant_rows_threads = 128;

template <typename T, bool kGeluMul>
__global__ __launch_bounds__(quant_rows_threads) void mlxcel_nvfp4_quant_static_rows(
    const T* __restrict__ a,
    int64_t lda,
    int64_t up_offset,
    int k_groups,
    const float* __restrict__ input_scale,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ scales_tiled,
    int tiled_cols,
    bool pad32) {
  const int col = int(blockIdx.x) * quant_rows_threads + int(threadIdx.x);
  if (col >= k_groups) {
    return;
  }
  const int64_t row = blockIdx.y;
  const T* src = a + row * lda + int64_t(col) * 16;
  alignas(16) T v[16];
  reinterpret_cast<uint4*>(v)[0] = reinterpret_cast<const uint4*>(src)[0];
  reinterpret_cast<uint4*>(v)[1] = reinterpret_cast<const uint4*>(src)[1];
  if constexpr (kGeluMul) {
    alignas(16) T u[16];
    reinterpret_cast<uint4*>(u)[0] = reinterpret_cast<const uint4*>(src + up_offset)[0];
    reinterpret_cast<uint4*>(u)[1] = reinterpret_cast<const uint4*>(src + up_offset)[1];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float g = static_cast<float>(v[j]);
      const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
      v[j] = static_cast<T>(0.5f * g * (1.0f + tanhf(inner)) * static_cast<float>(u[j]));
    }
  }
  float bmax = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    bmax = fmaxf(bmax, fabsf(static_cast<float>(v[j])));
  }
  const float scale_enc = 1.0f / *input_scale;
  const float scale_dec_b = fminf(bmax / F4E2M1_MAX * scale_enc, F8E4M3_MAX);
  auto sc = cutlass::float_e4m3_t(scale_dec_b);
  const float scf = float(sc);
  const float scale_enc_b = scf > 0.0f ? scale_enc / scf : 0.0f;
  using Tx4 = Vector4_t<T>;
  alignas(8) uint16_t q[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q[j] = scale_cvt_Tx4_to_fp4x4<T, false>(
        *reinterpret_cast<const Tx4*>(v + 4 * j), scale_enc_b, 0u);
  }
  const int64_t gi = row * k_groups + col;
  *reinterpret_cast<uint2*>(xq + gi * 8) = *reinterpret_cast<const uint2*>(q);
  const int64_t srow = pad32 ? (row / 32) * 128 + row % 32 : row;
  const int64_t word = ((srow / 128) * (tiled_cols / 4) + col / 4) * 128 +
      (srow % 32) * 4 + ((srow / 32) % 4);
  scales_tiled[word * 4 + (col % 4)] = sc.storage;
}

} // namespace cu

// MLXCEL_QUANT_ROWS_MIN: the row count from which the activation
// quantization takes the one-thread-per-group kernel (default 128, 0 off).
static int64_t quant_rows_min() {
  static const int64_t v = [] {
    const char* e = std::getenv("MLXCEL_QUANT_ROWS_MIN");
    return e ? int64_t(std::strtoll(e, nullptr, 10)) : int64_t(128);
  }();
  return v;
}

void mlxcel_nvfp4_quant_static(
    const array& a,
    bool gelu_mul,
    const array& input_scale,
    array& xq,
    array& scales_tiled,
    cu::CommandEncoder& encoder,
    bool pad32) {
  encoder.set_output_array(scales_tiled);
  encoder.add_kernel_node(
      cu::mlxcel_zero_u8,
      dim3{static_cast<uint32_t>((scales_tiled.size() + 255) / 256)},
      dim3{256},
      gpu_ptr<uint8_t>(scales_tiled),
      scales_tiled.size());
  encoder.set_input_array(a);
  encoder.set_input_array(input_scale);
  encoder.set_output_array(xq);
  encoder.set_output_array(scales_tiled);
  // In GeGLU form `a` is [rows, 2 * width] with gate in the first half of
  // each row and up in the second.
  int64_t lda = a.shape(-1);
  int64_t width = gelu_mul ? lda / 2 : lda;
  int64_t up_offset = width;
  int k_groups = static_cast<int>(width / 16);
  int64_t groups = (a.size() / lda) * k_groups;
  int tiled_cols = static_cast<int>(scales_tiled.shape(-1));
  const int64_t n_rows = a.size() / lda;
  const int64_t rows_min = quant_rows_min();
  // Each row starts 32-byte aligned and so does `up_offset`, so the 16-byte
  // loads stay aligned.
  const bool by_rows = rows_min > 0 && n_rows >= rows_min && n_rows <= 65535 &&
      (lda * int64_t(a.itemsize())) % 32 == 0 && (up_offset * int64_t(a.itemsize())) % 32 == 0 &&
      (reinterpret_cast<uintptr_t>(gpu_ptr<void>(a)) % 32) == 0;
  if (by_rows) {
    dispatch_float_types(a.dtype(), "mlxcel_nvfp4_quant_static_rows", [&](auto type_tag) {
      using T = cuda_type_t<MLX_GET_TYPE(type_tag)>;
      if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
        auto launch = [&](auto kernel) {
          encoder.add_kernel_node(
              kernel,
              dim3{
                  uint32_t((k_groups + cu::quant_rows_threads - 1) / cu::quant_rows_threads),
                  uint32_t(n_rows)},
              dim3{cu::quant_rows_threads},
              gpu_ptr<T>(a),
              lda,
              up_offset,
              k_groups,
              gpu_ptr<float>(input_scale),
              gpu_ptr<uint8_t>(xq),
              gpu_ptr<uint8_t>(scales_tiled),
              tiled_cols,
              pad32);
        };
        if (gelu_mul) {
          launch(cu::mlxcel_nvfp4_quant_static_rows<T, true>);
        } else {
          launch(cu::mlxcel_nvfp4_quant_static_rows<T, false>);
        }
      }
    });
    return;
  }
  const uint32_t blocks = static_cast<uint32_t>(
      (groups * cu::quant_static_lanes + cu::quant_static_threads - 1) /
      cu::quant_static_threads);
  dispatch_float_types(a.dtype(), "mlxcel_nvfp4_quant_static", [&](auto type_tag) {
    using T = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __half>) {
      auto launch = [&](auto kernel) {
        encoder.add_kernel_node(
            kernel,
            dim3{blocks},
            dim3{cu::quant_static_threads},
            gpu_ptr<T>(a),
            lda,
            up_offset,
            groups,
            k_groups,
            gpu_ptr<float>(input_scale),
            gpu_ptr<uint8_t>(xq),
            gpu_ptr<uint8_t>(scales_tiled),
            tiled_cols,
            pad32);
      };
      if (gelu_mul) {
        launch(cu::mlxcel_nvfp4_quant_static<T, true>);
      } else {
        launch(cu::mlxcel_nvfp4_quant_static<T, false>);
      }
    }
  });
}

} // namespace mlx::core
