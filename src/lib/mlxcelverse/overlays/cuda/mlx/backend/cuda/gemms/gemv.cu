// Copyright © 2025 Apple Inc.
// Modified from upstream MLX de54280a69d82dbdb0e7394b696773e7961317cc mlx/backend/cuda/gemms/gemv.cu
// Patched by mlxcel: a direct one-row-per-CTA kernel for 16-bit vectors
// against wide weights (gemv_direct), after FlashInfer's DirectDenseGemmKernel.
// Also tensor-core skinny GEMMs for 2 to 8 rows (gemm_rows_cp, gemv_mma_rows).

#include "mlx/backend/cuda/gemms/gemv.h"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/dtype_utils.h"

#include <cooperative_groups.h>
#include <cstdlib>
#include <cooperative_groups/reduce.h>
#include <mutex>
#include <unordered_map>

namespace mlx::core::cu {

namespace cg = cooperative_groups;

static constexpr int rows_per_block = 8;

// Split batches across grid.y/z because both dimensions are capped at 65,535.
inline dim3 get_gemv_grid_dims(uint32_t num_blocks_x, uint32_t batch_size) {
  constexpr uint32_t max_grid_yz_dim = 65535;
  uint32_t num_blocks_z = cuda::ceil_div(batch_size, max_grid_yz_dim);
  uint32_t num_blocks_y = cuda::ceil_div(batch_size, num_blocks_z);
  return {num_blocks_x, num_blocks_y, num_blocks_z};
}

// Accumulator type selection per input element type T.
template <typename T>
struct GemvAccType {
  using type = T;
};

template <>
struct GemvAccType<__half> {
  using type = float;
};

template <>
struct GemvAccType<__nv_bfloat16> {
  using type = float;
};

template <>
struct GemvAccType<float> {
  using type = float;
};

template <>
struct GemvAccType<double> {
  using type = double;
};

template <>
struct GemvAccType<cu::complex64_t> {
  using type = cu::complex64_t;
};

template <typename T, int rows_per_block, int n_per_thread>
__device__ void
gemv_impl(const T* mat, const T* vec, T* out, int rows, int cols) {
  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<WARP_SIZE>(block);

  auto g_idx = block.group_index();
  auto t_idx = block.thread_index();
  int row = g_idx.x * rows_per_block + t_idx.y;

  if (row < rows) {
    using Acc = typename GemvAccType<T>::type;
    Acc sum = Acc(0);
    for (int col = n_per_thread * warp.thread_rank(); col < cols;
         col += (WARP_SIZE * n_per_thread)) {
      auto local_mat =
          unsafe_load_vector<n_per_thread>(mat + row * cols + col, 0);
      auto local_vec = unsafe_load_vector<n_per_thread>(vec + col, 0);
#pragma unroll
      for (int j = 0; j < n_per_thread; ++j) {
        sum += static_cast<Acc>(local_mat[j]) * static_cast<Acc>(local_vec[j]);
      }
    }

    sum = cg::reduce(warp, sum, cg::plus<Acc>{});
    if (warp.thread_rank() == 0) {
      out[row] = static_cast<T>(sum);
    }
  }
}

template <typename T, int rows_per_block, int n_per_thread>
__global__ void
gemv_single(const T* mat, const T* vec, T* out, int rows, int cols) {
  gemv_impl<T, rows_per_block, n_per_thread>(mat, vec, out, rows, cols);
}

template <typename T, int rows_per_block, int n_per_thread>
__global__ void gemv_batched(
    const T* mat,
    const T* vec,
    T* out,
    int rows,
    int cols,
    uint32_t batch_size,
    const __grid_constant__ Shape batch_shape,
    const __grid_constant__ Strides mat_batch_strides,
    const __grid_constant__ Strides vec_batch_strides,
    int batch_ndim) {
  auto grid = cg::this_grid();
  auto batch_idx =
      grid.block_index().z * grid.dim_blocks().y + grid.block_index().y;
  if (batch_idx >= batch_size) {
    return;
  }
  auto [vec_offset, mat_offset] = elem_to_loc<int64_t>(
      batch_idx,
      batch_shape.data(),
      vec_batch_strides.data(),
      mat_batch_strides.data(),
      batch_ndim);
  gemv_impl<T, rows_per_block, n_per_thread>(
      mat + mat_offset, vec + vec_offset, out + batch_idx * rows, rows, cols);
}

template <typename T, int rows_per_block, int n_per_thread>
__global__ void gemv_gather(
    const T* mat,
    const T* vec,
    T* out,
    uint32_t* mat_indices,
    uint32_t* vec_indices,
    int rows,
    int cols,
    uint32_t batch_size,
    const __grid_constant__ Shape mat_batch_shape,
    const __grid_constant__ Strides mat_batch_strides,
    int mat_batch_ndim,
    const __grid_constant__ Shape vec_batch_shape,
    const __grid_constant__ Strides vec_batch_strides,
    int vec_batch_ndim,
    const __grid_constant__ Shape index_shape,
    const __grid_constant__ Strides mat_index_strides,
    const __grid_constant__ Strides vec_index_strides,
    int index_batch_ndim) {
  auto grid = cg::this_grid();
  auto indices_idx =
      grid.block_index().z * grid.dim_blocks().y + grid.block_index().y;
  if (indices_idx >= batch_size) {
    return;
  }
  uint32_t index_mat, index_vec;
  if (index_batch_ndim > 1) {
    auto [mat_idx_offset, vec_idx_offset] = elem_to_loc<int64_t>(
        indices_idx,
        index_shape.data(),
        mat_index_strides.data(),
        vec_index_strides.data(),
        index_batch_ndim);
    index_mat = mat_indices[mat_idx_offset];
    index_vec = vec_indices[vec_idx_offset];
  } else {
    index_mat = mat_indices[indices_idx * mat_index_strides[0]];
    index_vec = vec_indices[indices_idx * vec_index_strides[0]];
  }

  int64_t mat_offset;
  if (mat_batch_ndim > 1) {
    mat_offset = elem_to_loc<int64_t>(
        index_mat,
        mat_batch_shape.data(),
        mat_batch_strides.data(),
        mat_batch_ndim);
  } else {
    mat_offset = index_mat * mat_batch_strides[0];
  }

  int64_t vec_offset;
  if (vec_batch_ndim > 1) {
    vec_offset = elem_to_loc<int64_t>(
        index_vec,
        vec_batch_shape.data(),
        vec_batch_strides.data(),
        vec_batch_ndim);
  } else {
    vec_offset = index_vec * vec_batch_strides[0];
  }

  gemv_impl<T, rows_per_block, n_per_thread>(
      mat + mat_offset, vec + vec_offset, out + indices_idx * rows, rows, cols);
}

// [mlxcel] Direct GEMV for one 16-bit vector against a row-major weight: a
// CTA owns `opb` output rows, each of its `bs` threads owns `kt` 16-byte
// slices of every row (K = kt * bs * 8), and all of a thread's weight slices
// are requested before any is used, so each thread keeps `kt * opb` loads in
// flight. The design follows FlashInfer's DirectDenseGemmKernel
// (https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/dense_bf16_gemm_direct.py),
// which SGLang uses for Gemma 4 31B's bf16 attention projections at 6.5 to
// 7.1 TB/s on a B200, where gemv_single (eight rows per 256-thread block)
// reaches 3 to 5 TB/s. Accumulation is fp32 as in gemv_single, in a different
// order.
namespace mlxcel_gemv {

__device__ __forceinline__ uint4 load_stream(const void* p) {
  uint4 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(p));
  return r;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
// sm_100's mixed-precision FMA (FHFMA): a 16-bit pair times a 16-bit pair into
// an fp32 accumulator, one instruction per product where converting both
// operands and an FFMA take about three. The product of two 16-bit floats is
// exact in fp32 and the add rounds once, so the result is bit for bit the
// converted FFMA's. FlashInfer's direct GEMM compiles to the same instruction.
template <typename T>
__device__ __forceinline__ float fma_pair(uint32_t a, uint32_t b, float c) {
  float d;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    asm("{ .reg .b16 a0, a1, b0, b1; .reg .f32 t;\n\t"
        "mov.b32 {a0, a1}, %1;\n\t"
        "mov.b32 {b0, b1}, %2;\n\t"
        "fma.rn.f32.bf16 t, a0, b0, %3;\n\t"
        "fma.rn.f32.bf16 %0, a1, b1, t; }"
        : "=f"(d)
        : "r"(a), "r"(b), "f"(c));
  } else {
    asm("{ .reg .b16 a0, a1, b0, b1; .reg .f32 t;\n\t"
        "mov.b32 {a0, a1}, %1;\n\t"
        "mov.b32 {b0, b1}, %2;\n\t"
        "fma.rn.f32.f16 t, a0, b0, %3;\n\t"
        "fma.rn.f32.f16 %0, a1, b1, t; }"
        : "=f"(d)
        : "r"(a), "r"(b), "f"(c));
  }
  return d;
}
#endif

template <typename T>
__device__ __forceinline__ float dot8(const uint4& a, const uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float s = 0.0f;
  s = fma_pair<T>(a.x, b.x, s);
  s = fma_pair<T>(a.y, b.y, s);
  s = fma_pair<T>(a.z, b.z, s);
  s = fma_pair<T>(a.w, b.w, s);
  return s;
#else
  const T* x = reinterpret_cast<const T*>(&a);
  const T* y = reinterpret_cast<const T*>(&b);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    s += static_cast<float>(x[i]) * static_cast<float>(y[i]);
  }
  return s;
#endif
}

template <typename T, int bs, int kt, int opb>
__global__ __launch_bounds__(bs) void gemv_direct(
    const T* __restrict__ mat,
    const T* __restrict__ vec,
    T* __restrict__ out,
    int rows) {
  constexpr int K = bs * kt * 8;
  constexpr int warps = bs / WARP_SIZE;
  __shared__ float partial[opb][warps];
  const int row0 = blockIdx.x * opb;
  const int tid = threadIdx.x;
  uint4 w[opb][kt];
#pragma unroll
  for (int o = 0; o < opb; ++o) {
    const T* r = mat + size_t(row0 + o) * K;
#pragma unroll
    for (int t = 0; t < kt; ++t) {
      w[o][t] = load_stream(r + (t * bs + tid) * 8);
    }
  }
  float acc[opb];
#pragma unroll
  for (int o = 0; o < opb; ++o) {
    acc[o] = 0.0f;
  }
#pragma unroll
  for (int t = 0; t < kt; ++t) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(vec + (t * bs + tid) * 8));
#pragma unroll
    for (int o = 0; o < opb; ++o) {
      acc[o] += dot8<T>(w[o][t], xv);
    }
  }
#pragma unroll
  for (int o = 0; o < opb; ++o) {
#pragma unroll
    for (int m = WARP_SIZE / 2; m > 0; m /= 2) {
      acc[o] += __shfl_xor_sync(0xffffffff, acc[o], m);
    }
    if (tid % WARP_SIZE == 0) {
      partial[o][tid / WARP_SIZE] = acc[o];
    }
  }
  __syncthreads();
  if (tid < opb) {
    float v = 0.0f;
#pragma unroll
    for (int i = 0; i < warps; ++i) {
      v += partial[tid][i];
    }
    out[row0 + tid] = static_cast<T>(v);
  }
}

// 32-byte slices on compute capability 10.x (`ld.global.v8`): a thread owns
// `kt` 32-byte slices of every row (K = kt * bs * 16). Measured on a B200 with
// a cold L2, 5376 rows: K = 8192 runs in 14.4 us against 15.8 us with 16-byte
// slices, K = 16384 in 26.4 against 28.7 us; at K = 5376 the 16-byte layout
// stays faster, so only K with four to eight 32-byte slices per thread at
// 128 threads take this kernel. Summation order differs from gemv_direct's.
__device__ __forceinline__ void load_stream32(const void* p, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "ld.global.nc.L1::no_allocate.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
        "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(p));
#else
  a = load_stream(p);
  b = load_stream(static_cast<const char*>(p) + 16);
#endif
}

template <typename T, int bs, int kt, int opb>
__global__ __launch_bounds__(bs) void gemv_direct32(
    const T* __restrict__ mat,
    const T* __restrict__ vec,
    T* __restrict__ out,
    int rows) {
  constexpr int K = bs * kt * 16;
  constexpr int warps = bs / WARP_SIZE;
  __shared__ float partial[opb][warps];
  const int row0 = blockIdx.x * opb;
  const int tid = threadIdx.x;
  uint4 w[opb][kt][2];
#pragma unroll
  for (int o = 0; o < opb; ++o) {
    const T* r = mat + size_t(row0 + o) * K;
#pragma unroll
    for (int t = 0; t < kt; ++t) {
      load_stream32(r + (t * bs + tid) * 16, w[o][t][0], w[o][t][1]);
    }
  }
  float acc[opb];
#pragma unroll
  for (int o = 0; o < opb; ++o) {
    acc[o] = 0.0f;
  }
#pragma unroll
  for (int t = 0; t < kt; ++t) {
    const uint4* xp = reinterpret_cast<const uint4*>(vec + (t * bs + tid) * 16);
    const uint4 x0 = __ldg(xp);
    const uint4 x1 = __ldg(xp + 1);
#pragma unroll
    for (int o = 0; o < opb; ++o) {
      acc[o] += dot8<T>(w[o][t][0], x0);
      acc[o] += dot8<T>(w[o][t][1], x1);
    }
  }
#pragma unroll
  for (int o = 0; o < opb; ++o) {
#pragma unroll
    for (int m = WARP_SIZE / 2; m > 0; m /= 2) {
      acc[o] += __shfl_xor_sync(0xffffffff, acc[o], m);
    }
    if (tid % WARP_SIZE == 0) {
      partial[o][tid / WARP_SIZE] = acc[o];
    }
  }
  __syncthreads();
  if (tid < opb) {
    float v = 0.0f;
#pragma unroll
    for (int i = 0; i < warps; ++i) {
      v += partial[tid][i];
    }
    out[row0 + tid] = static_cast<T>(v);
  }
}

// Slices per thread for gemv_direct32 at 128 threads, or 0 when K is not
// 128 * 16 * (4 to 8).
inline int pick_kt32(int K) {
  if (K % (128 * 16) != 0) {
    return 0;
  }
  const int kt = K / (128 * 16);
  return (kt >= 4 && kt <= 8) ? kt : 0;
}

inline bool direct32_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("MLXCEL_GEMV_DIRECT32");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

// Threads per CTA: the largest of 256, 128 and 96 whose 16-byte tiling divides
// K with at least two tiles per thread, at most eight (register budget).
// Returns 0 when no layout fits, leaving the call to gemv_single.
inline int pick_threads(int K) {
  for (int bs : {256, 128, 96}) {
    if (K % (bs * 8) == 0 && K / (bs * 8) >= 2 && K / (bs * 8) <= 8) {
      return bs;
    }
  }
  return 0;
}

template <int bs, typename F>
bool dispatch_kt(int kt, F&& f) {
  switch (kt) {
    case 2: f(std::integral_constant<int, 2>{}); return true;
    case 3: f(std::integral_constant<int, 3>{}); return true;
    case 4: f(std::integral_constant<int, 4>{}); return true;
    case 5: f(std::integral_constant<int, 5>{}); return true;
    case 6: f(std::integral_constant<int, 6>{}); return true;
    case 7: f(std::integral_constant<int, 7>{}); return true;
    case 8: f(std::integral_constant<int, 8>{}); return true;
    default: return false;
  }
}

// One row per CTA with three or four 16-byte slices per thread, for sm_100
// where dot8 is one FHFMA per product. Returns {threads, slices} with the
// threads a multiple of 32 from 64 to 512, preferring four slices, or {0, 0}.
// Measured on a B200 with a cold L2 against the two-row layouts below:
// 8192 x 5376 in 13.4 against 14.5 us, 4096 x 5376 in 7.4 against 8.2,
// 2048 x 5376 in 4.5 against 5.8, 16384 x 5376 in 25.1 against 27.2,
// 5376 x 8192 in 13.5 against 14.4 (gemv_direct32), 5376 x 16384 in 25.3
// against 26.4, 4096 x 4096 in 6.0 against 6.8, 4096 x 14336 in 17.7
// against 19.8. Without FHFMA the same layout is slower than the two-row
// ones, so it is not used before sm_100.
struct RowLayout {
  int bs;
  int kt;
};
inline RowLayout pick_row_layout(int K) {
  if (K % 8 != 0) {
    return {0, 0};
  }
  const int slices = K / 8;
  for (int kt : {4, 3}) {
    if (slices % kt == 0) {
      const int bs = slices / kt;
      if (bs % 32 == 0 && bs >= 64 && bs <= 512 &&
          (bs <= 256 || bs % 64 == 0)) {
        return {bs, kt};
      }
    }
  }
  return {0, 0};
}

inline bool row_layout_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("MLXCEL_GEMV_ROW_CTA");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

template <typename F>
bool dispatch_row_layout(RowLayout l, F&& f) {
  auto go = [&](auto bs_c) {
    if (l.kt == 4) {
      f(bs_c, std::integral_constant<int, 4>{});
    } else {
      f(bs_c, std::integral_constant<int, 3>{});
    }
    return true;
  };
  switch (l.bs) {
    case 64: return go(std::integral_constant<int, 64>{});
    case 96: return go(std::integral_constant<int, 96>{});
    case 128: return go(std::integral_constant<int, 128>{});
    case 160: return go(std::integral_constant<int, 160>{});
    case 192: return go(std::integral_constant<int, 192>{});
    case 224: return go(std::integral_constant<int, 224>{});
    case 256: return go(std::integral_constant<int, 256>{});
    case 320: return go(std::integral_constant<int, 320>{});
    case 384: return go(std::integral_constant<int, 384>{});
    case 448: return go(std::integral_constant<int, 448>{});
    case 512: return go(std::integral_constant<int, 512>{});
    default: return false;
  }
}

inline bool enabled() {
  static const bool on = [] {
    const char* e = std::getenv("MLXCEL_GEMV_DIRECT");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

// [mlxcel] 2 to 8 activation rows against a 16-bit weight stored [N, K], on
// the tensor cores (`mma.sync` m16n8k16, fp32 accumulators). The activation
// rows are the mma's n = 8 columns and a warp's 16 weight rows its m, so an
// eight-row step pads nothing. A lane reads 16 contiguous bytes of each of
// its two weight rows and of its activation row per 32-wide k chunk and
// feeds them to two mmas as they are: the fragments' k order is a
// permutation of memory order, the same one for both operands, which leaves
// the dot products unchanged and needs no shared memory or repacked weight.
// A CTA owns 16 output columns, its warps split K and add their partial
// tiles in shared memory. Rows past M read zeros and are not written.
template <typename T>
__device__ __forceinline__ void mma_16816(
    float (&c)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
#endif
}

template <typename T, int WARPS, int U>
__global__ __launch_bounds__(WARPS * WARP_SIZE) void gemv_mma_rows(
    const T* __restrict__ mat,
    const T* __restrict__ x,
    T* __restrict__ out,
    int N,
    int K,
    int M) {
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int g = lane / 4;
  const int q = lane % 4;
  const int col0 = blockIdx.x * 16;
  const T* w0 = mat + size_t(col0 + g) * K + q * 8;
  const T* w1 = w0 + size_t(8) * K;
  const bool has_row = g < M;
  const T* xr = x + size_t(has_row ? g : 0) * K + q * 8;
  const int chunks = K / 32;
  float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int base = warp; base < chunks; base += WARPS * U) {
    uint4 a[U];
    uint4 b[U];
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int ch = base + u * WARPS;
      if (ch < chunks) {
        a[u] = load_stream(w0 + ch * 32);
        b[u] = load_stream(w1 + ch * 32);
        v[u] = has_row ? __ldg(reinterpret_cast<const uint4*>(xr + ch * 32))
                       : make_uint4(0, 0, 0, 0);
      } else {
        a[u] = make_uint4(0, 0, 0, 0);
        b[u] = a[u];
        v[u] = a[u];
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      mma_16816<T>(c, a[u].x, b[u].x, a[u].y, b[u].y, v[u].x, v[u].y);
      mma_16816<T>(c, a[u].z, b[u].z, a[u].w, b[u].w, v[u].z, v[u].w);
    }
  }
  __shared__ float red[WARPS][16][8];
  red[warp][g][2 * q] = c[0];
  red[warp][g][2 * q + 1] = c[1];
  red[warp][g + 8][2 * q] = c[2];
  red[warp][g + 8][2 * q + 1] = c[3];
  __syncthreads();
  for (int i = threadIdx.x; i < 16 * 8; i += WARPS * WARP_SIZE) {
    const int row = i / 16;
    const int col = i % 16;
    if (row < M) {
      float s = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        s += red[w][col][row];
      }
      out[size_t(row) * N + col0 + col] = static_cast<T>(s);
    }
  }
}

// [mlxcel] The same mma tiling fed from a multistage cp.async ring in
// shared memory, after FlashInfer's warp split-K bf16 GEMM
// (https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/dense_bf16_gemm_warp_splitk.py),
// which SGLang runs for Gemma 4 31B's eight-row projections. A CTA of four
// warps owns 32 output columns; every K tile of 256 (32 weight rows and up
// to eight activation rows) is copied into stage `kt % S` while the warps
// compute on older stages, so up to S - 1 tiles (16 KB of weight each) are in
// flight per CTA without holding registers. Each warp takes a quarter of a
// tile's k; the four partial tiles are added in shared memory at the end.
// Shared-memory rows are 32 16-byte units, XOR-swizzled by (row % 8) * 4 so
// the eight lanes of a quarter warp (two rows, four units each) hit distinct
// banks. Weight copies carry an L2 evict_first hint.
// The host dispatch rejects pre-Ampere devices, but nvcc still instantiates
// these kernels for every requested architecture, including sm_70.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16_ef(void* dst, const void* src, uint64_t pol) {
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(
          smem_u32(dst)),
      "l"(src),
      "l"(pol));
}

__device__ __forceinline__ void cp_async_16_zfill(void* dst, const void* src, bool valid) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}
#endif

constexpr int kCpCols = 32;
constexpr int kCpKt = 256;
constexpr int kCpUnits = kCpKt / 8;
constexpr int kCpThreads = 128;

__device__ __forceinline__ int cp_swz(int unit, int row) {
  return unit ^ ((row & 7) << 2);
}

template <typename T, int S>
__global__ __launch_bounds__(kCpThreads) void gemm_rows_cp(
    const T* __restrict__ mat,
    const T* __restrict__ x,
    T* __restrict__ out,
    int N,
    int K,
    int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ uint4 smem[];
  uint4* sa = smem;
  uint4* sb = smem + S * kCpCols * kCpUnits;
  __shared__ float red[4][kCpCols][8];
  const int tid = threadIdx.x;
  const int lane = tid % WARP_SIZE;
  const int warp = tid / WARP_SIZE;
  const int g = lane / 4;
  const int q = lane % 4;
  const int col0 = blockIdx.x * kCpCols;
  const int ktiles = K / kCpKt;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  auto issue = [&](int kt, int stage) {
    uint4* a = sa + stage * kCpCols * kCpUnits;
    uint4* b = sb + stage * 8 * kCpUnits;
#pragma unroll
    for (int i = tid; i < kCpCols * kCpUnits; i += kCpThreads) {
      const int row = i / kCpUnits;
      const int u = i % kCpUnits;
      cp_async_16_ef(
          a + row * kCpUnits + cp_swz(u, row),
          mat + size_t(col0 + row) * K + kt * kCpKt + u * 8,
          pol);
    }
#pragma unroll
    for (int i = tid; i < 8 * kCpUnits; i += kCpThreads) {
      const int row = i / kCpUnits;
      const int u = i % kCpUnits;
      const bool valid = row < M;
      cp_async_16_zfill(
          b + row * kCpUnits + cp_swz(u, row),
          x + size_t(valid ? row : 0) * K + kt * kCpKt + u * 8,
          valid);
    }
  };
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    if (s < ktiles) {
      issue(s, s);
    }
    cp_async_commit();
  }
  float c[2][4] = {};
  for (int kt = 0; kt < ktiles; ++kt) {
    cp_async_wait<S - 2>();
    __syncthreads();
    const int nk = kt + S - 1;
    if (nk < ktiles) {
      issue(nk, nk % S);
    }
    cp_async_commit();
    const int stage = kt % S;
    const uint4* a = sa + stage * kCpCols * kCpUnits;
    const uint4* b = sb + stage * 8 * kCpUnits;
#pragma unroll
    for (int j = 0; j < kCpUnits / 16; ++j) {
      // Chunk of 32 k: units 4 * chunk .. 4 * chunk + 3; warp w takes chunks
      // 2w and 2w + 1 of the tile's eight.
      const int u = (warp * (kCpUnits / 16) + j) * 4 + q;
      const uint4 v = b[g * kCpUnits + cp_swz(u, g)];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        const uint4 w0 = a[r0 * kCpUnits + cp_swz(u, r0)];
        const uint4 w1 = a[r1 * kCpUnits + cp_swz(u, r1)];
        mma_16816<T>(c[mt], w0.x, w1.x, w0.y, w1.y, v.x, v.y);
        mma_16816<T>(c[mt], w0.z, w1.z, w0.w, w1.w, v.z, v.w);
      }
    }
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    red[warp][mt * 16 + g][2 * q] = c[mt][0];
    red[warp][mt * 16 + g][2 * q + 1] = c[mt][1];
    red[warp][mt * 16 + g + 8][2 * q] = c[mt][2];
    red[warp][mt * 16 + g + 8][2 * q + 1] = c[mt][3];
  }
  __syncthreads();
  for (int i = tid; i < kCpCols * 8; i += kCpThreads) {
    const int row = i / kCpCols;
    const int col = i % kCpCols;
    if (row < M) {
      const float s = red[0][col][row] + red[1][col][row] +
          red[2][col][row] + red[3][col][row];
      out[size_t(row) * N + col0 + col] = static_cast<T>(s);
    }
  }
#endif
}

template <int S>
constexpr uint32_t cp_smem_bytes() {
  return S * (kCpCols + 8) * kCpUnits * 16;
}

// `gemm_rows_cp`'s static `red` array, which counts against the same
// per-block limit as the dynamic ring.
constexpr uint32_t kCpStaticSmem = 4 * kCpCols * 8 * sizeof(float);

// [mlxcel] The deepest `gemm_rows_cp` ring that fits one block's opt-in
// shared memory on `cuda_device`, or 0 when not even three stages fit
// (lablup/mlxcel#4036). Five stages take 102400 bytes plus 4096 static, which
// fits sm_80/sm_90/sm_100 but not the 101376 bytes of sm_86/sm_89/sm_120/
// sm_121 (GB10): there the attribute request failed unchecked and every
// launch returned `invalid argument`. The stage count only sets how many K
// tiles are in flight; each tile is still added in K order, so the output is
// the same for every depth. Queried once per device.
inline int cp_stages(int cuda_device) {
  static std::mutex mtx;
  static std::unordered_map<int, int> cache;
  std::lock_guard<std::mutex> lock(mtx);
  auto it = cache.find(cuda_device);
  if (it != cache.end()) {
    return it->second;
  }
  int optin = 0;
  if (cudaDeviceGetAttribute(
          &optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, cuda_device) !=
          cudaSuccess ||
      optin <= 0) {
    // Do not leave the failed query latched on the device error state.
    cudaGetLastError();
    optin = 48 * 1024;
  }
  const auto fits = [&](uint32_t dynamic) {
    return dynamic + kCpStaticSmem <= static_cast<uint32_t>(optin);
  };
  int stages = 0;
  if (fits(cp_smem_bytes<5>())) {
    stages = 5;
  } else if (fits(cp_smem_bytes<4>())) {
    stages = 4;
  } else if (fits(cp_smem_bytes<3>())) {
    stages = 3;
  }
  cache.emplace(cuda_device, stages);
  return stages;
}

// [mlxcel] Raises `gemm_rows_cp<T, S>`'s dynamic shared-memory limit on
// `cuda_device` once. Returns false, clearing the error, when the device
// refuses it, so the caller takes another kernel instead of launching one
// that cannot start.
template <typename T, int S>
bool cp_smem_attribute_set(int cuda_device) {
  static std::mutex mtx;
  static std::unordered_map<int, bool> done;
  std::lock_guard<std::mutex> lock(mtx);
  auto it = done.find(cuda_device);
  if (it != done.end()) {
    return it->second;
  }
  const bool ok = cudaFuncSetAttribute(
                      gemm_rows_cp<T, S>,
                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                      cp_smem_bytes<S>()) == cudaSuccess;
  if (!ok) {
    cudaGetLastError();
  }
  done.emplace(cuda_device, ok);
  return ok;
}

inline bool mma_rows_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("MLXCEL_GEMV_MMA");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

} // namespace mlxcel_gemv

// [mlxcel] The direct layout a one-row bf16/f16 product of an N x K weight
// takes on the default device, given 16-byte aligned operands (as the
// allocator hands out): 0 for `gemv_single`, 1 for `gemv_direct` and 2 for
// `gemv_direct32`, with its threads per CTA in `bs` and slices per thread in
// `kt`. The same choices, in the same order, as `gemv` below. The multi-row
// `gemv_rows` kernel (`mlxcelverse/kernels/gemv_rows.cpp`) runs the same
// per-row arithmetic for every input row from it.
int mlxcel_gemv_direct_plan(int N, int K, Dtype dtype, int* bs, int* kt) {
  if ((dtype != bfloat16 && dtype != float16) || !mlxcel_gemv::enabled()) {
    return 0;
  }
  const bool sm100 =
      device(mlx::core::Device::gpu).compute_capability_major() >= 10;
  const auto row_layout = mlxcel_gemv::pick_row_layout(K);
  if (row_layout.bs != 0 && mlxcel_gemv::row_layout_enabled() && sm100) {
    *bs = row_layout.bs;
    *kt = row_layout.kt;
    return 1;
  }
  const int threads = mlxcel_gemv::pick_threads(K);
  if (threads == 0) {
    return 0;
  }
  const int opb =
      (int64_t(N) * K >= (int64_t(1) << 21) && N % 2 == 0) ? 2 : 1;
  const int kt32 = mlxcel_gemv::pick_kt32(K);
  if (kt32 != 0 && opb == 2 && mlxcel_gemv::direct32_enabled() && sm100) {
    *bs = 128;
    *kt = kt32;
    return 2;
  }
  *bs = threads;
  *kt = K / (threads * 8);
  return 1;
}

bool can_use_gemv(int M, int N, int K, bool a_transposed, bool b_transposed) {
  return (M == 1 && b_transposed) || (N == 1 && !a_transposed);
}

// [mlxcel] `gemv_mma_rows` for 2 to 8 rows of `a` ([M, K], row-major) against
// `b` stored as [N, K] (`b_transposed`). Returns false, encoding nothing,
// when the call does not fit; the caller then takes cuBLAS.
// `MLXCEL_GEMV_MMA=0` turns it off.
bool mlxcel_gemv_mma_rows(
    const array& a,
    const array& b,
    array& out,
    int M,
    int N,
    int K,
    bool a_transposed,
    int64_t lda,
    bool b_transposed,
    int64_t ldb,
    int64_t batch_count,
    CommandEncoder& encoder) {
  if (M < 2 || M > 8 || batch_count != 1 || a_transposed || !b_transposed ||
      lda != K || ldb != K || N % 16 != 0 || K % 32 != 0 ||
      !out.flags().row_contiguous || !mlxcel_gemv::mma_rows_enabled() ||
      encoder.device().compute_capability_major() < 8) {
    return false;
  }
  if (out.dtype() != bfloat16 && out.dtype() != float16) {
    return false;
  }
  if (a.dtype() != out.dtype() || b.dtype() != out.dtype()) {
    return false;
  }
  bool done = false;
  dispatch_inexact_types(out.dtype(), "gemv_mma_rows", [&](auto type_tag) {
    using DataType = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (
        std::is_same_v<DataType, __nv_bfloat16> ||
        std::is_same_v<DataType, __half>) {
      const DataType* mat = gpu_ptr<DataType>(b);
      const DataType* vec = gpu_ptr<DataType>(a);
      if (!is_aligned<16>(mat) || !is_aligned<16>(vec)) {
        return;
      }
      encoder.set_input_array(a);
      encoder.set_input_array(b);
      encoder.set_output_array(out);
      // K a multiple of 256 and N of 32: the cp.async ring, five stages
      // where the device's shared memory takes them (c=8 server step 8.47 ms
      // against 8.56 with four, 9.18 with eight and 8.78 for gemv_mma_rows;
      // Report Step 51), else as many as fit (#4036).
      if (K % mlxcel_gemv::kCpKt == 0 && N % mlxcel_gemv::kCpCols == 0) {
        const int dev = encoder.device().cuda_device();
        auto launch_cp = [&](auto stages) {
          constexpr int S = decltype(stages)::value;
          if (!mlxcel_gemv::cp_smem_attribute_set<DataType, S>(dev)) {
            return false;
          }
          encoder.add_kernel_node_ex(
              mlxcel_gemv::gemm_rows_cp<DataType, S>,
              dim3(N / mlxcel_gemv::kCpCols),
              dim3(mlxcel_gemv::kCpThreads),
              {},
              mlxcel_gemv::cp_smem_bytes<S>(),
              mat,
              vec,
              gpu_ptr<DataType>(out),
              N,
              K,
              M);
          return true;
        };
        bool launched = false;
        switch (mlxcel_gemv::cp_stages(dev)) {
          case 5:
            launched = launch_cp(std::integral_constant<int, 5>{});
            break;
          case 4:
            launched = launch_cp(std::integral_constant<int, 4>{});
            break;
          case 3:
            launched = launch_cp(std::integral_constant<int, 3>{});
            break;
          default:
            break;
        }
        if (launched) {
          done = true;
          return;
        }
      }
      // Other shapes: eight warps, four chunks in flight per warp: c=8 server step 8.78 ms
      // against 9.01 (8 warps, 8 chunks), 9.18 (4, 4), 9.20 (16, 2) and
      // 8.77 (4, 8); 11.2 ms when the next group's loads were issued before
      // the current group's mmas (Report Step 50).
      constexpr int W = 8;
      constexpr int U = 4;
      encoder.add_kernel_node(
          mlxcel_gemv::gemv_mma_rows<DataType, W, U>,
          dim3(N / 16),
          dim3(W * WARP_SIZE),
          mat,
          vec,
          gpu_ptr<DataType>(out),
          N,
          K,
          M);
      done = true;
    }
  });
  return done;
}

template <typename F>
void dispatch_n_per_thread(int n_per_thread, F&& f) {
  switch (n_per_thread) {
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

void gemv(
    const array& a,
    const array& b,
    array& out,
    int M,
    int N,
    int K,
    uint32_t batch_count,
    const mlx::core::Shape& batch_shape,
    const mlx::core::Strides& a_batch_strides,
    const mlx::core::Strides& b_batch_strides,
    CommandEncoder& encoder) {
  encoder.set_input_array(a);
  encoder.set_input_array(b);
  encoder.set_output_array(out);
  dispatch_inexact_types(out.dtype(), "gemv", [&](auto type_tag) {
    using DataType = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    dim3 block_dims{WARP_SIZE, rows_per_block};
    const DataType* mat;
    const DataType* vec;
    int rows;
    int cols = K;
    auto mat_strides = const_param(a_batch_strides);
    auto vec_strides = const_param(b_batch_strides);

    if (M == 1) {
      mat = gpu_ptr<DataType>(b);
      vec = gpu_ptr<DataType>(a);
      rows = N;
      std::swap(mat_strides, vec_strides);
    } else {
      mat = gpu_ptr<DataType>(a);
      vec = gpu_ptr<DataType>(b);
      rows = M;
    }
    // [mlxcel] One vector against a contiguous weight: the direct kernel.
    if constexpr (
        std::is_same_v<DataType, __nv_bfloat16> ||
        std::is_same_v<DataType, __half>) {
      // sm_100: one row per CTA (pick_row_layout).
      const auto row_layout = mlxcel_gemv::pick_row_layout(cols);
      if (batch_count == 1 && row_layout.bs != 0 && mlxcel_gemv::enabled() &&
          mlxcel_gemv::row_layout_enabled() &&
          encoder.device().compute_capability_major() >= 10 &&
          is_aligned<16>(mat) && is_aligned<16>(vec)) {
        if (mlxcel_gemv::dispatch_row_layout(row_layout, [&](auto bs_c, auto kt_c) {
              constexpr int BS = decltype(bs_c)::value;
              constexpr int KT = decltype(kt_c)::value;
              encoder.add_kernel_node(
                  mlxcel_gemv::gemv_direct<DataType, BS, KT, 1>,
                  dim3(rows),
                  dim3(BS),
                  mat,
                  vec,
                  gpu_ptr<DataType>(out),
                  rows);
            })) {
          return;
        }
      }
      const int bs = mlxcel_gemv::pick_threads(cols);
      if (batch_count == 1 && bs != 0 && mlxcel_gemv::enabled() &&
          is_aligned<8>(mat) && is_aligned<8>(vec)) {
        const int kt = cols / (bs * 8);
        // Two rows per CTA once the weight is large enough to fill the GPU
        // with half as many CTAs (FlashInfer's default above 2M values).
        const int opb =
            (int64_t(rows) * cols >= (int64_t(1) << 21) && rows % 2 == 0) ? 2
                                                                           : 1;
        const int kt32 = mlxcel_gemv::pick_kt32(cols);
        if (kt32 != 0 && opb == 2 && mlxcel_gemv::direct32_enabled() &&
            encoder.device().compute_capability_major() >= 10 &&
            is_aligned<16>(mat) && is_aligned<16>(vec)) {
          bool done32 = mlxcel_gemv::dispatch_kt<128>(kt32, [&](auto kt_c) {
            constexpr int KT = decltype(kt_c)::value;
            encoder.add_kernel_node(
                mlxcel_gemv::gemv_direct32<DataType, 128, KT, 2>,
                dim3(rows / 2),
                dim3(128),
                mat,
                vec,
                gpu_ptr<DataType>(out),
                rows);
          });
          if (done32) {
            return;
          }
        }
        bool done = false;
        auto launch = [&](auto bs_c) {
          constexpr int BS = decltype(bs_c)::value;
          done = mlxcel_gemv::dispatch_kt<BS>(kt, [&](auto kt_c) {
            constexpr int KT = decltype(kt_c)::value;
            auto kernel = opb == 2
                ? mlxcel_gemv::gemv_direct<DataType, BS, KT, 2>
                : mlxcel_gemv::gemv_direct<DataType, BS, KT, 1>;
            encoder.add_kernel_node(
                kernel,
                dim3(rows / opb),
                dim3(BS),
                mat,
                vec,
                gpu_ptr<DataType>(out),
                rows);
          });
        };
        if (bs == 256) {
          launch(std::integral_constant<int, 256>{});
        } else if (bs == 128) {
          launch(std::integral_constant<int, 128>{});
        } else {
          launch(std::integral_constant<int, 96>{});
        }
        if (done) {
          return;
        }
      }
    }
    uint32_t num_blocks_x = (rows + rows_per_block - 1) / rows_per_block;
    int n_per_t;
    if (K % 128 == 0 && is_aligned<4>(mat) && is_aligned<4>(vec)) {
      n_per_t = 4;
    } else if (K % 64 == 0 && is_aligned<2>(mat) && is_aligned<2>(vec)) {
      n_per_t = 2;
    } else {
      n_per_t = 1;
    }
    dispatch_n_per_thread(n_per_t, [&](auto n_per_thread) {
      if (batch_count == 1) {
        auto kernel = gemv_single<DataType, rows_per_block, n_per_thread()>;
        encoder.add_kernel_node(
            kernel,
            num_blocks_x,
            block_dims,
            mat,
            vec,
            gpu_ptr<DataType>(out),
            rows,
            cols);
      } else {
        auto kernel = gemv_batched<DataType, rows_per_block, n_per_thread()>;
        encoder.add_kernel_node(
            kernel,
            get_gemv_grid_dims(num_blocks_x, batch_count),
            block_dims,
            mat,
            vec,
            gpu_ptr<DataType>(out),
            rows,
            cols,
            batch_count,
            const_param(batch_shape),
            mat_strides,
            vec_strides,
            batch_shape.size());
      }
    });
  });
}

void gather_mv(
    const array& mat_,
    const array& vec_,
    const array& mat_indices,
    const array& vec_indices,
    array& out,
    int N,
    int K,
    CommandEncoder& encoder) {
  encoder.set_input_array(mat_);
  encoder.set_input_array(vec_);
  encoder.set_input_array(mat_indices);
  encoder.set_input_array(vec_indices);
  encoder.set_output_array(out);
  dispatch_inexact_types(out.dtype(), "gather_mv", [&](auto type_tag) {
    using DataType = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    dim3 block_dims{WARP_SIZE, rows_per_block};
    int rows = N;
    int cols = K;
    uint32_t batch_size = static_cast<uint32_t>(out.size() / N);
    const DataType* mat = gpu_ptr<DataType>(mat_);
    const DataType* vec = gpu_ptr<DataType>(vec_);

    uint32_t num_blocks_x = (rows + rows_per_block - 1) / rows_per_block;
    int n_per_t;
    if (K % 128 == 0 && is_aligned<4>(mat) && is_aligned<4>(vec)) {
      n_per_t = 4;
    } else if (K % 64 == 0 && is_aligned<2>(mat) && is_aligned<2>(vec)) {
      n_per_t = 2;
    } else {
      n_per_t = 1;
    }

    dispatch_n_per_thread(n_per_t, [&](auto n_per_thread) {
      auto kernel = gemv_gather<DataType, rows_per_block, n_per_thread()>;
      encoder.add_kernel_node(
          kernel,
          get_gemv_grid_dims(num_blocks_x, batch_size),
          block_dims,
          mat,
          vec,
          gpu_ptr<DataType>(out),
          gpu_ptr<uint32_t>(mat_indices),
          gpu_ptr<uint32_t>(vec_indices),
          rows,
          cols,
          batch_size,
          const_param(mat_.shape()),
          const_param(mat_.strides()),
          mat_.ndim() - 2,
          const_param(vec_.shape()),
          const_param(vec_.strides()),
          vec_.ndim() - 2,
          const_param(mat_indices.shape()),
          const_param(mat_indices.strides()),
          const_param(vec_indices.strides()),
          mat_indices.ndim());
    });
  });
}

} // namespace mlx::core::cu
