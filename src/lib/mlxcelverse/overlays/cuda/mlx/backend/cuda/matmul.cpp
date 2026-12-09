// Copyright © 2025 Apple Inc.
// Modified by mlxcel: Added general GatherMM case using CUTLASS grouped GEMM
// (copied at b98831ad and merged with upstream 4652b0086 at 9a795735 in #1198).
// Modified from upstream MLX 5a48f9cc2631804ea985c4289e34f0b1e4f66c60 mlx/backend/cuda/matmul.cpp
// BlockMaskedMM::eval_gpu taken verbatim from upstream bff10220 (#58): the
// overlay predated it, so the BlockMaskedMM vtable referenced an undefined
// symbol. GNU ld dropped the unused vtable; MSVC's link refuses it.
// MLXCEL_CUDA_DISABLE_GEMV diagnostic switch on the dense gemv dispatch
// (gemv-vs-cuBLASLt decode A/B).
// Grouped GEMM operands whose batch axes are not packed against the matrix
// (a middle-axis slice of a fused expert stack) are copied first: see
// `batch_packed` (lablup/mlxcel#3760).

#include "mlx/backend/common/matmul.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/gemms/block_mask.h"
#include "mlx/backend/cuda/gemms/cublas_gemm.h"
#include "mlx/backend/cuda/gemms/gemv.h"
#include "mlx/backend/cuda/gemms/grouped_gemm.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/primitives.h"

#include <nvtx3/nvtx3.hpp>
#include <cstdlib>
#include <numeric>

namespace mlx::core::cu {
// [mlxcel] Defined in gemms/gemv.cu.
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
    CommandEncoder& encoder);
} // namespace mlx::core::cu

namespace mlx::core {

namespace {

std::tuple<bool, int64_t, array>
check_transpose(cu::CommandEncoder& enc, const Stream& s, const array& arr) {
  auto stx = arr.strides()[arr.ndim() - 2];
  auto sty = arr.strides()[arr.ndim() - 1];
  if (sty == 1 && stx == arr.shape(-1)) {
    return std::make_tuple(false, stx, arr);
  } else if (stx == 1 && sty == arr.shape(-2)) {
    return std::make_tuple(true, sty, arr);
  } else {
    array arr_copy = contiguous_copy_gpu(arr, s);
    enc.add_temporary(arr_copy);
    return std::make_tuple(false, arr.shape(-1), arr_copy);
  }
}

// [mlxcel #3760] The grouped GEMMs (`cutlass_grouped_gemm_unaligned`,
// `cutlass_gather_mm`, `grouped_mm`) step from one batch matrix to the next by
// rows * cols elements. A view whose last two axes are packed (row or column
// major) but whose batch axis is not, such as the gate or up half of a fused
// `[experts, 2 * ffn, hidden]` expert stack cut along axis 1 (an expert stride
// of 2 * ffn * hidden), would otherwise be read as packed and every expert
// after the first taken from the wrong offset. Size-1 axes carry no stride.
bool batch_packed(const array& x) {
  int64_t expected = static_cast<int64_t>(x.shape(-2)) * x.shape(-1);
  for (int i = static_cast<int>(x.ndim()) - 3; i >= 0; --i) {
    if (x.shape(i) != 1 && x.strides(i) != expected) {
      return false;
    }
    expected *= x.shape(i);
  }
  return true;
}

std::tuple<bool, int64_t, array>
ensure_batch_contiguous(const array& x, cu::CommandEncoder& encoder, Stream s) {
  if (x.flags().row_contiguous) {
    return std::make_tuple(false, x.shape(-1), x);
  }

  // [mlxcel #3760] `batch_packed` checks every batch axis. Upstream's loop
  // here compared `strides(i + 1) * shape(i)` with `strides(i)` (it should
  // be `shape(i + 1)`), so a packed 4-D `[A, B, rows, cols]` operand with
  // A != B was copied for nothing, and the loop never ran for a 3-D expert
  // stack, so it could not see an unpacked expert stride.
  bool rc = batch_packed(x);
  if (rc) {
    return check_transpose(encoder, s, x);
  }

  array x_copy = contiguous_copy_gpu(x, s);
  encoder.add_temporary(x_copy);
  return std::make_tuple(false, x_copy.strides(-2), x_copy);
}

array ensure_row_contiguous(
    const array& x,
    cu::CommandEncoder& encoder,
    Stream s) {
  if (!x.flags().row_contiguous) {
    array x_copy = contiguous_copy_gpu(x, s);
    encoder.add_temporary(x_copy);
    return x_copy;
  } else {
    return x;
  }
}

void gemm_and_bias(
    cu::CommandEncoder& encoder,
    int M,
    int N,
    int K,
    bool a_transposed,
    int64_t lda,
    bool b_transposed,
    int64_t ldb,
    array& out,
    const array& a,
    const array& b,
    const std::optional<array>& bias = std::nullopt,
    float alpha = 1.0f) {
  // Check and collapse batch dimensions
  auto [batch_shape, a_batch_strides, b_batch_strides] = collapse_batches(a, b);

  auto batch_count = out.size() / (int64_t(M) * N);

  // Collapse batches into M if needed
  if (batch_count > 1 && !a_transposed && batch_shape.size() == 1 &&
      a.strides()[a.ndim() - 2] == K && a_batch_strides.back() == M * K &&
      b_batch_strides.back() == 0) {
    M *= batch_shape.back();
    batch_count = 1;

    a_batch_strides = {0};
    b_batch_strides = {0};
    batch_shape = {1};
  }

  // [mlxcel] MLXCEL_CUDA_DISABLE_GEMV=1 sends M=1 (and N=1) dense matmuls to
  // cuBLASLt instead of MLX's gemv kernel. Diagnostic A/B switch for the
  // gemv-vs-cuBLASLt decode measurement; read once so getenv stays off the
  // per-launch path. gather_mm keeps its own gemv path.
  static const bool disable_gemv = []() {
    const char* e = std::getenv("MLXCEL_CUDA_DISABLE_GEMV");
    return e && e[0] == '1' && e[1] == '\0';
  }();

  // Use gemmv when possible
  if (!bias && !disable_gemv &&
      cu::can_use_gemv(M, N, K, a_transposed, b_transposed)) {
    cu::gemv(
        a,
        b,
        out,
        M,
        N,
        K,
        batch_count,
        batch_shape,
        a_batch_strides,
        b_batch_strides,
        encoder);
    return;
  }

  // [mlxcel] 2 to 8 rows against a contiguous 16-bit weight: the tensor-core
  // skinny GEMM (gemms/gemv.cu), which streams the weight once.
  if (!bias && !disable_gemv && alpha == 1.0f &&
      cu::mlxcel_gemv_mma_rows(
          a, b, out, M, N, K, a_transposed, lda, b_transposed, ldb,
          batch_count, encoder)) {
    return;
  }

  // Invoke cublasLt
  CublasGemm gemm(
      encoder.device(),
      a.dtype(),
      a_transposed,
      M,
      K,
      lda,
      b_transposed,
      K,
      N,
      ldb,
      batch_shape.back(),
      a_batch_strides.back(),
      b_batch_strides.back());
  if (bias) {
    if (a.dtype() == complex64) {
      throw std::runtime_error(
          "[gemm_and_bias] complex64 bias epilogue isn't supported in cublasLtMatmul.");
    }
    gemm.set_bias(encoder, *bias);
  }
  gemm.run(
      encoder, out, a, b, batch_shape, a_batch_strides, b_batch_strides, alpha);
}

void gather_mm_rhs(
    const array& a_,
    const array& b_,
    const array& indices_,
    array& out,
    cu::CommandEncoder& encoder,
    Stream s) {
  if (a_.size() / a_.shape(-2) / a_.shape(-1) != indices_.size()) {
    throw std::runtime_error("[gather_mm] Broadcasting lhs is not supported.");
  }

  int group_count = b_.size() / b_.shape(-1) / b_.shape(-2);
  if (group_count > 1024) {
    throw std::runtime_error(
        "[gather_mm] Group count can not be larger than 1024.");
  }

  // [mlxcel #2462] This branch only runs for M == 1, so `a` is `[..., 1, K]`
  // and the grouped GEMM stacks consecutive gathered rows into one problem,
  // walking them with the batch stride. `ensure_batch_contiguous` returned
  // `strides(-2)` as that leading dimension, which is the stride of a size-1
  // axis: MLX ignores it when it flags an array row-contiguous, so it is
  // whatever the producer left there (1 after a transpose of `[..., K, 1]`),
  // and every row after the first of a group then read the wrong memory.
  // Row-contiguous `[..., 1, K]` is K consecutive elements per row by
  // definition; anything else is copied into that layout.
  auto a = ensure_row_contiguous(a_, encoder, s);
  bool a_transposed = false;
  int64_t lda = a.shape(-1);
  auto [b_transposed, ldb, b] = ensure_batch_contiguous(b_, encoder, s);
  auto indices = ensure_row_contiguous(indices_, encoder, s);

  cutlass_grouped_gemm_unaligned(
      a_transposed,
      lda,
      b_transposed,
      ldb,
      group_count,
      a,
      b,
      indices,
      out,
      encoder);
}

} // namespace

void Matmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  nvtx3::scoped_range r("Matmul::eval_gpu");
  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);

  assert(inputs.size() == 2);
  auto& a_pre = inputs[0];
  auto& b_pre = inputs[1];
  // Return 0s if either input is empty.
  if (a_pre.size() == 0 || b_pre.size() == 0) {
    array zero(0, a_pre.dtype());
    encoder.add_temporary(zero);
    fill_gpu(zero, out, s);
    return;
  }

  out.set_data(cu::malloc_async(out.nbytes(), encoder));

  int M = a_pre.shape(-2);
  int N = b_pre.shape(-1);
  int K = a_pre.shape(-1);

  // Keep a vector with copies to be cleared in the completed buffer to release
  // the arrays
  auto [a_transposed, lda, a] = check_transpose(encoder, s, a_pre);
  auto [b_transposed, ldb, b] = check_transpose(encoder, s, b_pre);

  gemm_and_bias(
      encoder, M, N, K, a_transposed, lda, b_transposed, ldb, out, a, b);
}

void BlockMaskedMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  nvtx3::scoped_range r("BlockMaskedMM::eval_gpu");
  if (!issubdtype(out.dtype(), floating)) {
    throw std::runtime_error(
        "[BlockMaskedMM] Does not yet support non-floating point types.");
  }
  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);

  auto& a_pre = inputs[0];
  auto& b_pre = inputs[1];

  // Return 0s if either input is empty.
  if (a_pre.size() == 0 || b_pre.size() == 0) {
    array zero(0, a_pre.dtype());
    encoder.add_temporary(zero);
    fill_gpu(zero, out, s);
    return;
  }

  int M = a_pre.shape(-2);
  int N = b_pre.shape(-1);
  int K = a_pre.shape(-1);

  if (M == 0 || N == 0) {
    return;
  }
  if (K == 0) {
    array zero(0, a_pre.dtype());
    encoder.add_temporary(zero);
    fill_gpu(zero, out, s);
    return;
  }

  out.set_data(cu::malloc_async(out.nbytes(), encoder));

  bool has_op_mask = inputs.size() > 3;
  bool has_out_mask = inputs.size() == 3 || inputs.size() == 5;

  int64_t batch_count = out.size() / (int64_t(M) * N);

  bool a_transposed;
  int64_t lda;
  array a = a_pre;
  bool b_transposed;
  int64_t ldb;
  array b = b_pre;

  if (has_op_mask) {
    // Fused copy + mask in a single pass per matrix.
    auto& lhs_mask = inputs[inputs.size() - 2];
    auto& rhs_mask = inputs[inputs.size() - 1];
    a = copy_with_block_mask(
        encoder, a_pre, lhs_mask, block_size_, M, K, batch_count);
    b = copy_with_block_mask(
        encoder, b_pre, rhs_mask, block_size_, K, N, batch_count);
    a_transposed = false;
    lda = K;
    b_transposed = false;
    ldb = N;
  } else {
    std::tie(a_transposed, lda, a) = check_transpose(encoder, s, a_pre);
    std::tie(b_transposed, ldb, b) = check_transpose(encoder, s, b_pre);
  }

  // Run GEMM.
  gemm_and_bias(
      encoder, M, N, K, a_transposed, lda, b_transposed, ldb, out, a, b);

  // Apply output mask.
  if (has_out_mask) {
    auto& out_mask = inputs[2];
    apply_block_mask(encoder, out, out_mask, block_size_, M, N, batch_count);
  }
}

void AddMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  nvtx3::scoped_range r("AddMM::eval_gpu");
  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);

  assert(inputs.size() == 3);
  auto& a_pre = inputs[0];
  auto& b_pre = inputs[1];
  auto c = inputs[2];

  if (out.size() == 0) {
    out.set_data(cu::malloc_async(0, encoder));
    return;
  }

  /////////////////////////////////////////////////////////////////////////////
  // Init checks and prep

  int M = a_pre.shape(-2);
  int N = b_pre.shape(-1);
  int K = a_pre.shape(-1);

  // Keep a vector with copies to be cleared in the completed buffer to release
  // the arrays
  auto [a_transposed, lda, a] = check_transpose(encoder, s, a_pre);
  auto [b_transposed, ldb, b] = check_transpose(encoder, s, b_pre);

  /////////////////////////////////////////////////////////////////////////////
  // Dispatch to GEMM with epilogue or AddMM

  if (beta_ == 1 && a.dtype() != complex64 && c.strides(-1) == 1 &&
      c.data_size() == out.shape(-1)) {
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    gemm_and_bias(
        encoder,
        M,
        N,
        K,
        a_transposed,
        lda,
        b_transposed,
        ldb,
        out,
        a,
        b,
        c,
        alpha_);
    return;
  }

  int64_t ldc;
  {
    auto stx = c.strides()[c.ndim() - 2];
    auto sty = c.strides()[c.ndim() - 1];
    if (sty == 1 && stx == c.shape(-1)) {
      ldc = stx;
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
    } else if (sty == 1 && stx == 0) {
      ldc = 0;
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
    } else {
      // Copy C into out and set C to out
      ldc = c.shape(-1);
      copy_gpu(c, out, CopyType::General, s);
      c = out;
    }
  }

  /////////////////////////////////////////////////////////////////////////////
  // Check and collapse batch dimensions

  auto [batch_shape, a_batch_strides, b_batch_strides, c_batch_strides] =
      collapse_batches(a, b, c);

  auto batch_count = out.size() / (int64_t(M) * N);

  // Collapse batches into M if needed
  if (batch_count > 1 && !a_transposed && batch_shape.size() == 1 &&
      a.strides()[a.ndim() - 2] == K && a_batch_strides.back() == M * K &&
      c_batch_strides.back() == M * c.strides()[c.ndim() - 2] &&
      b_batch_strides.back() == 0) {
    M *= batch_shape.back();
    batch_count = 1;

    a_batch_strides = {0};
    b_batch_strides = {0};
    c_batch_strides = {0};
    batch_shape = {1};
  }

  /////////////////////////////////////////////////////////////////////////////
  // Invoke cublasLt with AddMM settings

  CublasGemm gemm(
      cu::device(s.device),
      a.dtype(),
      a_transposed,
      M,
      K,
      lda,
      b_transposed,
      K,
      N,
      ldb,
      ldc,
      batch_shape.back(),
      a_batch_strides.back(),
      b_batch_strides.back(),
      c_batch_strides.back());
  gemm.run(
      encoder,
      out,
      a,
      b,
      c,
      batch_shape,
      a_batch_strides,
      b_batch_strides,
      c_batch_strides,
      alpha_,
      beta_);
}

void GatherMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  nvtx3::scoped_range r("GatherMM::eval_gpu");
  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);

  assert(inputs.size() == 4);
  auto& a = inputs[0];
  auto& b = inputs[1];
  auto& lhs_indices = inputs[2];
  auto& rhs_indices = inputs[3];

  // Return 0s if the output or either input is empty.
  if (out.size() == 0 || a.size() == 0 || b.size() == 0) {
    array zero(0, a.dtype());
    encoder.add_temporary(zero);
    fill_gpu(zero, out, s);
    return;
  }

  out.set_data(cu::malloc_async(out.nbytes(), encoder));

  // Extract shapes from inputs.
  int M = a.shape(-2);
  int N = b.shape(-1);
  int K = a.shape(-1);

  // We are walking a in order and b is also in order so we can batch up the
  // matmuls and reuse reading a and b.
  if (M == 1 && right_sorted_ == true) {
    gather_mm_rhs(a, b, rhs_indices, out, encoder, s);
    return;
  }

  auto [transposed_a, lda, a_] = check_transpose(encoder, s, a);
  auto [transposed_b, ldb, b_] = check_transpose(encoder, s, b);
  auto use_gemv = cu::can_use_gemv(M, N, K, transposed_a, transposed_b);
  if (M == 1 && use_gemv) {
    gather_mv(b_, a_, rhs_indices, lhs_indices, out, N, K, encoder);
    return;
  }

  if (N == 1 && use_gemv) {
    gather_mv(a_, b_, lhs_indices, rhs_indices, out, M, K, encoder);
    return;
  }

  // [mlxcel] General case: M>1, N>1
  // Use CUTLASS grouped GEMM with GPU-side pointer preparation.
  // Each output batch element selects A and B matrices via indices.
  // [mlxcel #3760] `check_transpose` only looks at the last two axes, and the
  // pointer preparation assumes packed batches, so repack any operand that is
  // not (`batch_packed`).
  if (!batch_packed(a_)) {
    a_ = contiguous_copy_gpu(a_, s);
    encoder.add_temporary(a_);
    transposed_a = false;
    lda = a_.shape(-1);
  }
  if (!batch_packed(b_)) {
    b_ = contiguous_copy_gpu(b_, s);
    encoder.add_temporary(b_);
    transposed_b = false;
    ldb = b_.shape(-1);
  }
  auto lhs_idx = ensure_row_contiguous(lhs_indices, encoder, s);
  auto rhs_idx = ensure_row_contiguous(rhs_indices, encoder, s);

  cutlass_gather_mm(
      transposed_a,
      lda,
      transposed_b,
      ldb,
      M,
      N,
      K,
      a_,
      b_,
      lhs_idx,
      rhs_idx,
      out,
      encoder);
}

void SegmentedMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  nvtx3::scoped_range r("SegmentedMM::eval_gpu");
  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);

  assert(inputs.size() == 3);
  auto& a_pre = inputs[0];
  auto& b_pre = inputs[1];
  auto& segments_pre = inputs[2];

  // Return zeros if output is empty or either input is empty.
  if (out.size() == 0 || a_pre.size() == 0 || b_pre.size() == 0) {
    array zero(0, a_pre.dtype());
    encoder.add_temporary(zero);
    fill_gpu(zero, out, s);
    return;
  }

  out.set_data(cu::malloc_async(out.nbytes(), encoder));

  int M = a_pre.shape(-2);
  int N = b_pre.shape(-1);
  int num_segments = segments_pre.size() / 2;

  auto [a_transposed, lda, a] = check_transpose(encoder, s, a_pre);
  auto [b_transposed, ldb, b] = check_transpose(encoder, s, b_pre);
  auto segments = [&] {
    if (segments_pre.flags().row_contiguous) {
      return segments_pre;
    }
    array copy = contiguous_copy_gpu(segments_pre, s);
    encoder.add_temporary(copy);
    return copy;
  }();

  cutlass_segmented_mm(
      a_transposed,
      lda,
      b_transposed,
      ldb,
      num_segments,
      M,
      N,
      a,
      b,
      segments,
      out,
      encoder);
}

void GroupedMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  nvtx3::scoped_range r("GroupedMM::eval_gpu");
  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);

  assert(inputs.size() == 3);
  auto& a_pre = inputs[0];
  auto& b_pre = inputs[1];
  auto& offsets_pre = inputs[2];

  if (out.size() == 0 || a_pre.size() == 0 || b_pre.size() == 0) {
    array zero(0, a_pre.dtype());
    encoder.add_temporary(zero);
    fill_gpu(zero, out, s);
    return;
  }
  out.set_data(cu::malloc_async(out.nbytes(), encoder));

  // a must be row contiguous
  auto a = ensure_row_contiguous(a_pre, encoder, s);
  auto b = std::get<2>(ensure_batch_contiguous(b_pre, encoder, s));
  auto offsets = ensure_row_contiguous(offsets_pre, encoder, s);

  grouped_mm(a, b, offsets, out, encoder);
}

} // namespace mlx::core
