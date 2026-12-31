// Copyright © 2025-2026 Apple Inc.
//
// Patched by mlxcel: (1) ensure input contiguity in QuantizedMatmul for
// non-contiguous 3D batched weights (e.g. GLM-4 MLA embed_q with
// transpose=false); (2) split long-prompt quantized matmuls so no CUDA launch
// exceeds the gridDim.y/z limit of 65535 and no `l = out.size()/(m*n)` int32
// multiply overflows (see lablup/mlxcel#648); (3) route sorted M==1 GatherQMM
// (MoE prefill) through dequant + CUTLASS grouped GEMM (lablup/mlxcel#629);
// (4) report the quantized-matmul path chosen on the first call under
// MLXCEL_TRACE_ARCH (lablup/mlxcel#1537). The choice between qmm_sm90,
// qmm_sm80, the naive kernel and qmv is the most architecture-dependent
// dispatch in decode and MLX exposes no hook for it, so the one-shot trace has
// to be emitted from the dispatch site itself; (5) fold a batch that shares
// one 2D weight into rows in QuantizedMatmul so batched decode reads the
// weight once instead of once per batch entry (lablup/mlxcel#2690); (6) send
// affine one-row GatherQMM gathers (MoE decode) that would take qmm_naive to
// the per-pair gather_qmv instead (lablup/mlxcel#2784); (7) give a
// row-contiguous weight, scale or bias plane its dense strides before the
// kernel choice, so a plane with one group per row is not refused
// (lablup/mlxcel#4173); (8) send one-row affine QuantizedMatmul products over a
// batched (non-2D) weight that would take qmm_naive to qmv at every batch
// size, as (6) does for gathers (lablup/mlxcel#4394).
//
// Modified from upstream MLX de54280a69d82dbdb0e7394b696773e7961317cc mlx/backend/cuda/quantized/quantized.cpp
//
// Between 81ba1c6a and 59d600b5e upstream touched this file in
// ml-explore/mlx#4507, plumbing `global_scale` into GatherQMM::eval_gpu for
// nvfp4 and gating qmm_sm80 off when `global_scale` is present. The grouped-GEMM
// fast path already declines nvfp4 above, and `call_qmm_naive` / `call_qmv`
// forward `global_scale` into each batch chunk.
//
// mlxcel also sends NVFP4 QuantizedMatmul calls with at least
// MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS rows on compute capability 10.x to a
// dequantize + cuBLASLt GEMM path (see the block after the M/N/K/B setup).
//
// Re-verify these call sites against qmm.h on the next pin bump; an overlay
// that silently reverts an upstream change is how #830 / #831 happened.

#include "mlx/backend/cuda/quantized/quantized.h"
#include "mlx/backend/cuda/quantized/fp4_capability.h"
#include "mlx/backend/cuda/quantized/fp4_scale_cache.h"
#include "mlx/backend/cuda/quantized/fp4_policy.h"
#include "mlx/backend/cuda/quantized/fused_moe_sm120.h"
#include "mlx/backend/cuda/quantized/fp4_trace.h"
#include "mlx/backend/cuda/quantized/mxfp4_dense.h"
#include "mlx/backend/cuda/quantized/nvfp4_dense.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/gemms/cublas_gemm.h"
#include "mlx/backend/cuda/quantized/qqmm_impl.h"
#include "mlx/backend/cuda/quantized/qqmm_utils.h"
#include "mlx/backend/cuda/gemms/grouped_gemm.h"
#include "mlx/backend/cuda/quantized/qmm/qmm.h"
#include "mlx/backend/cuda/quantized/quantized_utils.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/dtype_utils.h"
#include "mlx/ops.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

#include <nvtx3/nvtx3.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace mlx::core {

// Build-time FP4 facts exposed through the mlxcel-core bridge. Target images
// and linked entry points are separate so a reduced build and a missing
// optional symbol have distinct fallback reasons.
MLX_API uint64_t mlxcel_fp4_compiled_target_mask() {
  uint64_t mask = mlxcel_nvfp4_dense_compiled_target_mask() |
      mlxcel_mxfp4_dense_compiled_target_mask();
  if (mlxcel_moe_sm1xx_compiled()) {
    mask |= cu::fp4_compiled_target_mask() &
        (cu::kFp4NvGroupedSm100a | cu::kFp4NvGroupedSm103a |
         cu::kFp4NvGroupedSm110a |
         cu::kFp4NvGroupedSm120 | cu::kFp4NvGroupedSm121);
  }
  return mask;
}

MLX_API uint64_t mlxcel_fp4_kernel_symbol_mask() {
  return cu::fp4_kernel_symbol_mask();
}

MLX_API uint64_t mlxcel_fp4_trace_execution_mask() {
  return fp4_trace::execution_mask();
}

MLX_API void mlxcel_fp4_trace_reset_execution_mask() {
  fp4_trace::reset_execution_mask();
}

// Defined in the mlxcel overlay of qmm/qmv.cu.
bool affine_qmv_tc(
    const array& x,
    const array& w,
    const array& scales,
    const array& biases,
    array& out,
    int bits,
    int group_size,
    cu::CommandEncoder& encoder);

bool fp_qmv_tc_rows(
    const array& x,
    const array& w,
    const array& scales,
    array& out,
    int bits,
    int group_size,
    cu::CommandEncoder& encoder);

namespace {

array cached_tiled_weight_scales(
    const array& scales,
    cu::CommandEncoder& encoder,
    const Stream& s,
    cu::Fp4KernelVariant variant) {
  return cu::cached_fp4_scales(
      scales, encoder, s, variant, [&] {
        return pad_and_swizzle_scales(scales, encoder, s);
      });
}

// One-shot report of the quantized-matmul path this build actually takes,
// gated on MLXCEL_TRACE_ARCH (lablup/mlxcel#1537). Which of qmm_sm90 /
// qmm_sm80 / qmm_naive is reachable is decided by the compiled architecture
// list and the running device together (MLX_CUDA_SM90A_ENABLED is defined only
// when "90a" is in the list, and each supports_* predicate re-checks the
// device), so this is the observable end of the capability plumbing: the Rust
// side prints what the binary was compiled for and what it is running on, and
// this prints which kernel that combination selected. Printed at most once per
// process, to stderr, and completely inert when the variable is unset.
void trace_quantized_matmul_path(const char* path, int cc_major, int cc_minor) {
  // The environment is read once, not per call: this sits on the decode path,
  // where a quantized matmul runs several times per token, and getenv is a
  // linear scan of environ. Everything after the first call is one relaxed
  // load.
  static const bool enabled = std::getenv("MLXCEL_TRACE_ARCH") != nullptr;
  static std::atomic<bool> emitted{false};
  if (!enabled || emitted.exchange(true)) {
    return;
  }
  std::fprintf(
      stderr,
      "[mlxcel arch] quantized matmul path on first call: %s (device sm_%d%d)\n",
      path,
      cc_major,
      cc_minor);
}

// CUDA gridDim.y and gridDim.z are capped at 65535. The quantized-matmul
// kernels place the row count (m) in grid.y and the batch/gather count (l) in
// grid.z, and qmv/make_problem_shape derive `l = out.size() / (m * n)` with m,n
// as int. Two long-prompt failure modes result (lablup/mlxcel#648): (a) MoE
// GatherQMM makes l = tokens * num_experts_per_tok, which exceeds 65535 once
// tokens*top_k >= 65536; (b) a dense LM-head qmv has m*n = tokens*vocab, which
// overflows int32 once tokens*vocab >= 2^31, so l wraps to 0 and grid.z = 0 is
// rejected as an invalid launch. Both are avoided by splitting the leading
// (row/batch) dimension into slices small enough that every launch keeps its
// grid dims <= 65535 and its m*n < 2^31.
constexpr int64_t kMaxGridDim = 65535;

// [count, inner] row-contiguous view of `src` at leading element offset
// start*inner, sharing src's device buffer (no copy).
array row_view(const array& src, int64_t start, int64_t count, int64_t inner) {
  array v(Shape{static_cast<int>(count), static_cast<int>(inner)}, src.dtype(),
          nullptr, {});
  v.copy_shared_buffer(
      src, Strides{inner, 1}, src.flags(), count * inner, start * inner);
  return v;
}

// [bc, M, N] row-contiguous view selecting flat batch [b0, b0+bc) of `src`.
array batch_view(
    const array& src, int64_t b0, int64_t bc, int64_t M, int64_t N) {
  array v(Shape{static_cast<int>(bc), static_cast<int>(M), static_cast<int>(N)},
          src.dtype(), nullptr, {});
  v.copy_shared_buffer(
      src, Strides{M * N, N, 1}, src.flags(), bc * M * N, b0 * M * N);
  return v;
}

// [bc] flat view selecting elements [b0, b0+bc) of `src`.
array flat_view(const array& src, int64_t b0, int64_t bc) {
  array v(Shape{static_cast<int>(bc)}, src.dtype(), nullptr, {});
  v.copy_shared_buffer(src, Strides{1}, src.flags(), bc, b0);
  return v;
}

// [mlxcel #4173] `x` with the strides a dense array of its shape has, over the
// same buffer. An axis of length 1 can carry any stride in MLX (`broadcast`
// gives it 0, which happens when `x` has more batch axes than the plane) and
// the array still counts as row-contiguous, but the supports_* checks in qmm.cu compare the last two strides literally.
// The scales and biases of a plane with one group per row (K == group_size)
// end in such an axis, so every kernel refused the plane.
array with_dense_strides(const array& x) {
  if (!x.flags().row_contiguous) {
    return x;
  }
  Strides strides(x.ndim(), 1);
  for (int i = static_cast<int>(x.ndim()) - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * x.shape(i + 1);
  }
  if (strides == x.strides()) {
    return x;
  }
  array v(x.shape(), x.dtype(), nullptr, {});
  v.copy_shared_buffer(x, std::move(strides), x.flags(), x.data_size());
  return v;
}

// `MLXCEL_GATHER_QMM_ONE_ROW_QMV=0` keeps one-row affine GatherQMM gathers of
// eight or more pairs on qmm_naive (lablup/mlxcel#2784). Read once: this is on
// the decode path.
bool gather_qmm_one_row_qmv_enabled() {
  static const bool enabled = []() {
    const char* e = std::getenv("MLXCEL_GATHER_QMM_ONE_ROW_QMV");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return enabled;
}

// `MLXCEL_QMM_ONE_ROW_QMV=0` keeps one-row affine QuantizedMatmul products
// over a batched weight on qmm_naive from eight batch entries on
// (lablup/mlxcel#4394). Read once: this is on the decode path.
bool qmm_one_row_qmv_enabled() {
  static const bool enabled = []() {
    const char* e = std::getenv("MLXCEL_QMM_ONE_ROW_QMV");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return enabled;
}

// Invoke call_one(x, out) split into row chunks so grid.y stays <= 65535 and
// each chunk's m*n stays < 2^31. Only the unbatched 2D path (the case that
// overflows) is chunked; batched weights keep M small and pass through.
// `as_rows` hands the kernels [M, K] / [M, N] views even when no chunking is
// needed, for a batch that QuantizedMatmul folded into rows: the kernels take
// their row count from out.shape(-2), so the original [B, 1, N] shape would
// undo the fold.
template <typename F>
void run_row_chunked(
    const array& x,
    array& out,
    int M,
    int N,
    int K,
    F&& call_one,
    bool as_rows = false) {
  int64_t cap = std::min<int64_t>(
      kMaxGridDim, static_cast<int64_t>(INT32_MAX) / std::max(N, 1));
  // Only the single-batch (B == 1) case is split along its M (row) axis: the
  // buffer is then exactly M*N contiguous regardless of any leading size-1 dims
  // (e.g. an LM head with out shape [1, tokens, vocab]). Batched weights (B > 1)
  // keep M small, cannot overflow, and pass through unchanged.
  bool single_batch = static_cast<size_t>(out.size()) ==
      static_cast<size_t>(M) * static_cast<size_t>(N);
  if (!single_batch || static_cast<int64_t>(M) <= cap) {
    if (as_rows && single_batch) {
      array xr = row_view(x, 0, M, K);
      array outr = row_view(out, 0, M, N);
      call_one(xr, outr);
      return;
    }
    call_one(x, out);
    return;
  }
  for (int64_t r0 = 0; r0 < M; r0 += cap) {
    int64_t rc = std::min<int64_t>(cap, static_cast<int64_t>(M) - r0);
    array xc = row_view(x, r0, rc, K);
    array oc = row_view(out, r0, rc, N);
    call_one(xc, oc);
  }
}

// Invoke call_one(lhs, rhs, out) split into batch chunks so grid.z (== l) stays
// <= 65535. lhs/rhs indices are treated as flat [B] arrays.
template <typename F>
void run_batch_chunked(
    array& out, const array& lhs, const array& rhs, int M, int N, F&& call_one) {
  int64_t B = static_cast<int64_t>(out.size()) / M / N;
  if (B <= kMaxGridDim) {
    call_one(lhs, rhs, out);
    return;
  }
  for (int64_t b0 = 0; b0 < B; b0 += kMaxGridDim) {
    int64_t bc = std::min<int64_t>(kMaxGridDim, B - b0);
    array oc = batch_view(out, b0, bc, M, N);
    array lc = flat_view(lhs, b0, bc);
    array rc = flat_view(rhs, b0, bc);
    call_one(lc, rc, oc);
  }
}

} // namespace

// Keep the decision on the lazy node. Evaluation can happen on a different
// worker long after the request has left its Rust precision scope.
namespace {
class PrecisionQmm final : public QuantizedMatmul {
 public:
  PrecisionQmm(Stream stream, int group, QuantizationMode mode, bool enabled,
               std::string phase)
      : QuantizedMatmul(stream, group, 4, mode, true),
        enabled(enabled), phase(std::move(phase)) {}
  // The decision is a parameter of the node: a captured decode graph answers
  // a step only where every node asked for the same mode in the same phase.
  bool is_equivalent(const Primitive& other) const override {
    const auto* o = dynamic_cast<const PrecisionQmm*>(&other);
    return o != nullptr && o->enabled == enabled && o->phase == phase &&
        QuantizedMatmul::is_equivalent(other);
  }
  const bool enabled;
  const std::string phase;
};
} // namespace

MLX_API array mlxcel_precision_qmm(
    const array& x, const array& w, const array& scales, bool mx,
    bool enabled, const std::string& phase) {
  const int group = mx ? 32 : 16;
  // Use MLX for shape, dtype and input validation before specializing.
  auto checked = quantized_matmul(
      x, w, scales, std::nullopt, true, group, 4, mx ? "mxfp4" : "nvfp4");
  return array(
      checked.shape(), checked.dtype(),
      std::make_shared<PrecisionQmm>(
          checked.primitive().stream(), group,
          mx ? QuantizationMode::Mxfp4 : QuantizationMode::Nvfp4,
          enabled, phase),
      checked.inputs());
}

void QuantizedMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  nvtx3::scoped_range r("QuantizedMatmul::eval_gpu");
  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);

  if (out.size() == 0) {
    out.set_data(cu::malloc_async(0, encoder));
    return;
  }

  // Return 0s if x is empty
  if (inputs[0].size() == 0) {
    array zero(0, out.dtype());
    encoder.add_temporary(zero);
    fill_gpu(zero, out, s);
    return;
  }

  if (mode_ == QuantizationMode::Fp8) {
    throw std::runtime_error("[quantized_matmul] fp8 is not supported");
  }

  // Ensure row-contiguous inputs so that all dispatch paths can accept them.
  // Without this, 3D batched weights (e.g. MLA embed_q [heads, latent, packed])
  // may be non-contiguous after reshape/transpose and get rejected by every
  // supports_* check, causing a "No implementation" error.
  array x = ensure_row_contiguous(inputs[0], encoder, s);
  array w = with_dense_strides(ensure_row_contiguous(inputs[1], encoder, s));
  array scales =
      with_dense_strides(ensure_row_contiguous(inputs[2], encoder, s));
  std::optional<array> biases;
  std::optional<array> global_scale;
  if (mode_ == QuantizationMode::Affine) {
    biases = with_dense_strides(ensure_row_contiguous(inputs[3], encoder, s));
  } else if (inputs.size() == 4) {
    global_scale = ensure_row_contiguous(inputs[3], encoder, s);
  }

  int M = out.ndim() > 1 ? out.shape(-2) : 1;
  int N = out.shape(-1);
  int K = x.shape(-1);
  int B = out.size() / M / N;
  const int trace_M = M;
  const int trace_B = B;
  const char* fp4_format = mode_ == QuantizationMode::Nvfp4
      ? "nvfp4"
      : mode_ == QuantizationMode::Mxfp4 ? "mxfp4" : nullptr;
  const auto* trial = fp4_format ? dynamic_cast<const PrecisionQmm*>(this) : nullptr;
  auto trace_fp4 = [&](uint64_t site,
                       const char* kernel,
                       const char* effective,
                       bool fallback) {
    if (!fp4_format || !fp4_trace::enabled()) {
      return;
    }
    fp4_trace::execution_once(
        site,
        fp4_format,
        "dense",
        trace_B,
        trace_M,
        N,
        K,
        encoder.device().compute_capability_major(),
        encoder.device().compute_capability_minor(),
        kernel,
        effective,
        trial ? (fallback && trial->enabled ? "w4a4_path_unavailable" : nullptr)
              : (fallback ? fp4_trace::w4a16_reason() : nullptr),
        trial ? trial->phase.c_str() : nullptr,
        trial ? (trial->enabled ? "w4a4" : "w4a16") : nullptr);
  };

  // MXFP4 owns group-32 UE8M0 scales on both operands. Unlike NVFP4 there is
  // no global multiplier and no ModelOpt input_scale: the MX-specific rowwise
  // packer computes one power-of-two scale per 32 activation values, then
  // this path feeds both untouched checkpoint bytes and dynamic
  // activations to CUTLASS's native MX block-scaled MMA. `auto` deliberately
  // declines this path until the epic's final policy issue changes defaults.
  {
    static const bool process_w4a4 = fp4_policy::dense_w4a4_forced();
    const bool w4a4 = trial ? trial->enabled : process_w4a4;
    const int64_t rows = static_cast<int64_t>(x.size()) / K;
    if (w4a4 && mode_ == QuantizationMode::Mxfp4 && inputs.size() == 3 &&
        transpose_ && w.ndim() == 2 && group_size_ == 32 && bits_ == 4 &&
        rows >= 1 && (x.dtype() == bfloat16 || x.dtype() == float16) &&
        out.dtype() == x.dtype() && x.flags().row_contiguous &&
        K % 128 == 0 && N % 128 == 0 &&
        cu::fp4_kernel_available(
            cu::Fp4KernelVariant::MxDense, encoder.device())) {
      array x_q(
          cu::malloc_async(x.size() * bits_ / 8, encoder),
          {static_cast<int>(rows), K * bits_ / 32},
          uint32);
      array scales_x(
          cu::malloc_async(rows * (K / group_size_), encoder),
          {static_cast<int>(rows), K / group_size_},
          uint8);
      encoder.add_temporary(x_q);
      encoder.add_temporary(scales_x);
      mlxcel_mxfp4_quantize(x, x_q, scales_x, encoder);
      array scales_x_tiled = pad_and_swizzle_scales(scales_x, encoder, s);
      array scales_w_tiled = cached_tiled_weight_scales(
          scales, encoder, s, cu::Fp4KernelVariant::MxDense);
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      if (mlxcel_mxfp4_dense_gemm(
              x_q,
              scales_x_tiled,
              w,
              scales_w_tiled,
              out,
              static_cast<int>(rows),
              N,
              K,
              encoder)) {
        trace_fp4(
            fp4_trace::kDenseMxW4a4Cutlass,
            "mxfp4_cutlass_block_scaled_gemm",
            "w4a4",
            false);
        return;
      }
    }
  }

  // [mlxcel] 2 to 32 NVFP4 rows on a compatible exact Blackwell image (speculative
  // verify blocks, batched decode): the multi-row tensor-core kernel reads the
  // weight once for every row, where qmm_sm80 took about 212 us for an 8-row
  // Gemma 4 31B MLP projection in the server's batched decode.
  // [mlxcel] Opt-in W4A4 NVFP4 decode on a compatible exact Blackwell image
  // (MLXCEL_NVFP4_W4A4_DECODE=1), up to 32 rows: one kernel prepares the
  // activation side (mlxcel_nvfp4_act_prep) and CUTLASS's block-scaled FP4
  // GEMM (mlxcel_nvfp4_w4a4_gemm, cuBLASLt for shapes it does not take) runs
  // against the cached tiled weight scales. This is how
  // vLLM serves ModelOpt NVFP4 checkpoints (CUTLASS block-scaled GEMM on FP4
  // activations); it changes the numerics, so it is off by default.
  {
    static const bool process_w4a4_decode =
        fp4_policy::dense_w4a4("MLXCEL_NVFP4_W4A4_DECODE");
    const int64_t rows = static_cast<int64_t>(x.size()) / K;
    if ((trial ? trial->enabled : process_w4a4_decode) && rows >= 1 && rows <= 32 &&
        mode_ == QuantizationMode::Nvfp4 && inputs.size() == 3 && transpose_ &&
        w.ndim() == 2 && group_size_ == 16 &&
        (x.dtype() == bfloat16 || x.dtype() == float16) &&
        out.dtype() == x.dtype() && K % 64 == 0 && x.flags().row_contiguous &&
        cu::fp4_kernel_available(
            cu::Fp4KernelVariant::NvDense, encoder.device())) {
      auto [pad_outer, pad_inner] =
          get_padded_scale_dims(static_cast<int>(rows), K / group_size_);
      array x_q(
          cu::malloc_async(x.size() * bits_ / 8, encoder),
          {static_cast<int>(rows), K * bits_ / 32},
          uint32);
      array scales_x(
          cu::malloc_async(int64_t(pad_outer) * pad_inner, encoder),
          {pad_outer, pad_inner},
          uint8);
      array alpha(cu::malloc_async(4 * sizeof(float), encoder), {4}, float32);
      array beta(cu::malloc_async(4 * sizeof(float), encoder), {4}, float32);
      encoder.add_temporary(x_q);
      encoder.add_temporary(scales_x);
      encoder.add_temporary(alpha);
      encoder.add_temporary(beta);
      mlxcel_nvfp4_act_prep(
          x, x_q, scales_x, alpha, beta, group_size_, encoder);
      array scales_w_tiled = cached_tiled_weight_scales(
          scales, encoder, s, cu::Fp4KernelVariant::NvDense);
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      const auto backend = mlxcel_nvfp4_w4a4_gemm(
              x_q,
              scales_x,
              w,
              scales_w_tiled,
              alpha,
              beta,
              out,
              static_cast<int>(rows),
              N,
              K,
              encoder);
      if (backend != Nvfp4W4a4Backend::Unavailable) {
        const bool cutlass = backend == Nvfp4W4a4Backend::Cutlass;
        trace_fp4(
            cutlass ? fp4_trace::kDenseW4a4Cutlass
                    : fp4_trace::kDenseW4a4Qqmm,
            cutlass ? "nvfp4_cutlass_block_scaled_gemm"
                    : "nvfp4_cublaslt_block_scaled_gemm",
            "w4a4",
            false);
        return;
      }
    }
  }

  if (mode_ == QuantizationMode::Nvfp4 && inputs.size() == 3 && transpose_ &&
      fp_qmv_tc_rows(x, w, scales, out, bits_, group_size_, encoder)) {
    trace_fp4(
        fp4_trace::kDenseFpQmv,
        "nvfp4_fp_qmv_tc",
        "w4a16",
        true);
    return;
  }

  // [mlxcel] Opt-in W4A4 NVFP4 prefill on a compatible exact Blackwell image
  // (MLXCEL_NVFP4_W4A4_PREFILL=1): quantize the activations to NVFP4 with a
  // per-call tensor amax, swizzle both scale planes into cuBLASLt's tiled
  // layout and run the block-scaled FP4 GEMM, as upstream QQMatmul does. The
  // weight carries no global scale here (a ModelOpt weight_scale_2 is applied
  // by the caller), so its block scales are used as absolute values and
  // alpha = amax(x) / (448 * 6). This changes the numerics (the activations
  // lose precision), so it is off by default. Same row threshold as the
  // dequantize path below.
  {
    static const bool process_w4a4 =
        fp4_policy::dense_w4a4("MLXCEL_NVFP4_W4A4_PREFILL");
    const bool w4a4 = trial ? trial->enabled : process_w4a4;
    static const int w4a4_min_rows = [] {
      const char* e = std::getenv("MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS");
      if (!e || !*e) {
        return 33;
      }
      return std::atoi(e);
    }();
    const int64_t rows = static_cast<int64_t>(x.size()) / K;
    if (w4a4 && w4a4_min_rows > 0 && rows >= w4a4_min_rows &&
        mode_ == QuantizationMode::Nvfp4 && inputs.size() == 3 && transpose_ &&
        rows <= 65535 && w.ndim() == 2 &&
        (x.dtype() == bfloat16 || x.dtype() == float16) &&
        out.dtype() == x.dtype() && K % 64 == 0 &&
        cu::fp4_kernel_available(
            cu::Fp4KernelVariant::NvDense, encoder.device())) {
      // x is row-contiguous, so the rowwise quantizer and the amax kernel take
      // it as is.
      const array& x2 = x;
      // Scalars are 16-byte buffers: the CUDA allocator places 8-byte and
      // smaller requests in its managed-memory small pool, where the amax
      // atomics and cuBLASLt's device-pointer alpha cost milliseconds per call.
      array amax(cu::malloc_async(4 * sizeof(float), encoder), {4}, float32);
      array unit(cu::malloc_async(4 * sizeof(float), encoder), {4}, float32);
      encoder.add_temporary(amax);
      encoder.add_temporary(unit);
      mlxcel_nvfp4_tensor_amax(x2, amax, unit, encoder);

      const int scales_inner = K / group_size_;
      auto [pad_outer, pad_inner] =
          get_padded_scale_dims(static_cast<int>(rows), scales_inner);
      array x_q(
          cu::malloc_async(x2.size() * bits_ / 8, encoder),
          {static_cast<int>(rows), K * bits_ / 32},
          uint32);
      array scales_x_tiled(
          cu::malloc_async(int64_t(pad_outer) * pad_inner, encoder),
          {pad_outer, pad_inner},
          uint8);
      encoder.add_temporary(x_q);
      encoder.add_temporary(scales_x_tiled);
      mlxcel_nvfp4_quant_dynamic(
          x2, amax, x_q, scales_x_tiled, encoder);
      array scales_w_tiled = cached_tiled_weight_scales(
          scales, encoder, s, cu::Fp4KernelVariant::NvDense);

      array alpha(cu::malloc_async(4 * sizeof(float), encoder), {4}, float32);
      array beta(cu::malloc_async(4 * sizeof(float), encoder), {4}, float32);
      compute_qqmm_pointers(alpha, beta, amax, unit, encoder);
      encoder.add_temporary(alpha);
      encoder.add_temporary(beta);
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      const auto backend = mlxcel_nvfp4_w4a4_gemm(
          x_q,
          scales_x_tiled,
          w,
          scales_w_tiled,
          alpha,
          beta,
          out,
          static_cast<int>(rows),
          N,
          K,
          encoder);
      if (backend != Nvfp4W4a4Backend::Unavailable) {
        trace_fp4(
            fp4_trace::kDenseW4a4Prefill,
            backend == Nvfp4W4a4Backend::Cutlass
                ? "nvfp4_cutlass_block_scaled_prefill"
                : "nvfp4_cublaslt_block_scaled_prefill",
            "w4a4",
            false);
        return;
      }
    }
  }

  // A dense FP4 projection whose activation policy forbids dynamic W4A4 is
  // presented by mlxcel as a singleton-batched weight. Every W4A4 admission
  // above therefore sees ndim == 3 and declines before packing activations.
  // For an unbatched matrix input the singleton carries no mathematical batch
  // semantics, so recover zero-copy 2-D views here, after all dynamic
  // admission, and let the ordinary W4A16 selectors retain qmv, qmm and
  // dequant-GEMM performance. A genuinely batched input remains on the
  // supported batched composition. This is CUDA-only and performs no host
  // copy or synchronization.
  const bool guarded_singleton_fp4 =
      (mode_ == QuantizationMode::Nvfp4 ||
       mode_ == QuantizationMode::Mxfp4) &&
      inputs.size() == 3 && transpose_ && x.ndim() == 2 && w.ndim() == 3 &&
      w.shape(0) == 1 && scales.ndim() == 3 && scales.shape(0) == 1;
  if (guarded_singleton_fp4) {
    w = row_view(w, 0, w.shape(1), w.shape(2));
    scales = row_view(scales, 0, scales.shape(1), scales.shape(2));
  }

  // The normal NVFP4 path already tried this before prefill W4A4 admission.
  // Try it once more only for the sentinel that was deliberately kept 3-D at
  // that earlier point and has now been restored to its ordinary 2-D layout.
  if (guarded_singleton_fp4 && mode_ == QuantizationMode::Nvfp4 &&
      fp_qmv_tc_rows(x, w, scales, out, bits_, group_size_, encoder)) {
    trace_fp4(
        fp4_trace::kDenseFpQmv,
        "nvfp4_fp_qmv_tc",
        "w4a16",
        true);
    return;
  }

  // [mlxcel] NVFP4 and MXFP8 prefill on compute capability 10.x: dequantize the weight
  // to the activation dtype once and run a cuBLASLt GEMM. qmm_sm80 is an
  // Ampere-style mma.sync kernel that dequantizes inside its mainloop; on a
  // B200 it ran Gemma 4 31B's 2048 x 21504 x 5376 MLP projection in 1.72 ms
  // (about 275 TFLOPS). e2m1 times an e4m3 block scale is exact in bf16 and
  // f16, so the GEMM sees the same weights qmm_sm80 multiplies. Applied from
  // MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS input rows (default 33, 0 disables; up to 32 rows take the multi-row matrix-vector kernel) to
  // a 2D transposed weight without a global scale; smaller row counts keep the
  // matrix-vector kernels.
  {
    static const int min_rows = [] {
      const char* e = std::getenv("MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS");
      if (!e || !*e) {
        return 33;
      }
      return std::atoi(e);
    }();
    const int64_t rows = static_cast<int64_t>(x.size()) / K;
    if (min_rows > 0 && rows >= min_rows &&
        (mode_ == QuantizationMode::Nvfp4 || mode_ == QuantizationMode::Mxfp8) &&
        inputs.size() == 3 && transpose_ && w.ndim() == 2 &&
        (x.dtype() == bfloat16 || x.dtype() == float16) &&
        out.dtype() == x.dtype() &&
        encoder.device().compute_capability_major() == 10) {
      array w_deq({N, K}, x.dtype(), nullptr, {});
      w_deq.set_data(cu::malloc_async(w_deq.nbytes(), encoder));
      encoder.add_temporary(w_deq);
      fp_dequantize(
          w, scales, w_deq, group_size_, bits_, std::nullopt, encoder, s);
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      CublasGemm gemm(
          encoder.device(),
          x.dtype(),
          /* a_transposed = */ false,
          rows,
          K,
          /* lda = */ K,
          /* b_transposed = */ true,
          K,
          N,
          /* ldb = */ K,
          /* batch_count = */ 1,
          /* a_batch_stride = */ 0,
          /* b_batch_stride = */ 0);
      gemm.run(encoder, out, x, w_deq, {1}, {0}, {0});
      trace_fp4(
          fp4_trace::kDenseDequantGemm,
          "nvfp4_dequant_cublas_gemm",
          "w4a16",
          true);
      return;
    }
  }

  auto supports = [&](auto&& f) {
    return f(
        x,
        w,
        scales,
        biases,
        out,
        transpose_,
        bits_,
        group_size_,
        mode_,
        encoder.device());
  };
  bool can_use_qmm_sm90 =
      !global_scale.has_value() && supports(supports_qmm_sm90);
  bool can_use_qmm_sm80 =
      !global_scale.has_value() && supports(supports_qmm_sm80);
  bool can_use_qmm_naive = supports(supports_qmm_naive);
  bool can_use_fp_qmv = !global_scale.has_value() && supports(supports_fp_qmv);
  bool can_use_qmv = supports(supports_qmv) || can_use_fp_qmv;

  // [mlxcel #2690] Fold a batch that shares one 2D weight into rows.
  // Batched decode hands every projection x = [B, 1, K]; taken as B
  // independent M == 1 problems, every kernel below re-reads the whole weight
  // once per batch entry (qmv over l = B, and from M * B >= 8 qmm_sm80 /
  // qmm_naive with M == 1 per batch), so weight traffic grows with B: an
  // [8, 1, 5120] x [17408, 5120] 4-bit matmul took 8.7 ms against 0.9 ms for
  // the same rows as [8, 5120] on an RTX Spark N1X (sm_121). Folded, B < 8
  // keeps the same qmv kernel over the same rows and B >= 8 becomes one GEMM
  // that reads the weight once. x is row-contiguous here and its size equals
  // B * M * K, so the [B * M, K] view is the same memory; a 3D (per-batch)
  // weight is left alone. Kill switch: MLXCEL_QMM_FOLD_BATCH=0.
  // Read once: this is on the decode path, and getenv is a scan of environ.
  static const bool fold_enabled = [] {
    const char* e = std::getenv("MLXCEL_QMM_FOLD_BATCH");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  // Where a folded decode batch leaves qmv for the GEMM kernels. A verify block
  // or prefill piece (M > 1) keeps 8, since speculative verify relies on
  // multirow qmv staying bit-identical to per-row decode. On compute capability
  // 12.1 a weight of at least 2^24 elements moves at 5 rows and a smaller one
  // stays on qmv through the multirow window (8 rows): the large weights gain
  // 48-104% aggregate at 5 to 7 clients on Qwen 3.8 27B and Llama 3.1 8B, while
  // moving small ones too costs Gemma 4 26B 5-7%. Other compute capabilities
  // are unmeasured and keep 8. MLXCEL_QMM_FOLD_MIN_ROWS (2 to 8) and
  // MLXCEL_QMM_FOLD_MIN_ELEMENTS override the two values.
  static const bool fold_tuned = encoder.device().compute_capability_major() ==
          12 &&
      encoder.device().compute_capability_minor() == 1;
  static const int fold_min_rows = [] {
    const char* e = std::getenv("MLXCEL_QMM_FOLD_MIN_ROWS");
    int v = e ? std::atoi(e) : 0;
    return v >= 2 && v <= 8 ? v : (fold_tuned ? 5 : 8);
  }();
  static const int64_t fold_min_elements = [] {
    const char* e = std::getenv("MLXCEL_QMM_FOLD_MIN_ELEMENTS");
    int64_t v = e ? std::atoll(e) : 0;
    return v > 0 ? v : int64_t{1} << 24;
  }();
  int qmv_below = 8;
  bool fold_batch = fold_enabled && w.ndim() == 2 && B > 1 &&
      static_cast<int64_t>(x.size()) ==
          static_cast<int64_t>(B) * M * K;
  if (fold_batch) {
    if (M == 1) {
      qmv_below = static_cast<int64_t>(N) * K >= fold_min_elements
          ? fold_min_rows
          : (fold_tuned ? 9 : 8);
    }
    M *= B;
    B = 1;
  }

  auto call_qmm_sm90 = [&]() {
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    run_row_chunked(
        x,
        out,
        M,
        N,
        K,
        [&](const array& xc, array& oc) {
          qmm_sm90(xc, w, scales, *biases, oc, bits_, group_size_, encoder, s);
        },
        fold_batch);
  };
  auto call_qmm_sm80 = [&]() {
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    run_row_chunked(
        x,
        out,
        M,
        N,
        K,
        [&](const array& xc, array& oc) {
          qmm_sm80(
              xc,
              w,
              scales,
              biases,
              std::nullopt,
              std::nullopt,
              oc,
              bits_,
              group_size_,
              mode_,
              encoder);
        },
        fold_batch);
  };
  auto call_qmm_naive = [&]() {
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    run_row_chunked(
        x,
        out,
        M,
        N,
        K,
        [&](const array& xc, array& oc) {
          qmm_naive(
              xc,
              w,
              scales,
              biases,
              global_scale,
              std::nullopt,
              std::nullopt,
              oc,
              transpose_,
              bits_,
              group_size_,
              mode_,
              encoder);
        },
        fold_batch);
  };
  auto call_qmv = [&]() {
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    run_row_chunked(
        x,
        out,
        M,
        N,
        K,
        [&](const array& xc, array& oc) {
          if (can_use_fp_qmv) {
            fp_qmv(xc, w, scales, oc, bits_, group_size_, encoder, s);
          } else {
            qmv(xc,
                w,
                scales,
                biases,
                global_scale,
                oc,
                bits_,
                group_size_,
                mode_,
                encoder);
          }
        },
        fold_batch);
  };

  const int cc_major = encoder.device().compute_capability_major();
  const int cc_minor = encoder.device().compute_capability_minor();
  auto trace = [&](const char* path, uint64_t site) {
    trace_quantized_matmul_path(path, cc_major, cc_minor);
    trace_fp4(site, path, "w4a16", true);
  };

  // [mlxcel] 1 to 64 rows of a 4-bit affine product on compute capability
  // 10.x: the tensor-core matrix-vector kernel in qmm/qmv.cu reads the
  // weight once for every row, in place of qmv, multirow qmv and qmm_sm80.
  if (mode_ == QuantizationMode::Affine && biases && transpose_ &&
      affine_qmv_tc(x, w, scales, *biases, out, bits_, group_size_, encoder)) {
    trace("affine_qmv_tc", fp4_trace::kDenseQmv);
    return;
  }

  if (can_use_qmm_sm90) {
    if (can_use_qmv && (M == 1 && B == 1 && N <= 16384 && K <= 16384)) {
      call_qmv();
      trace(
          can_use_fp_qmv ? "fp_qmv" : "qmv",
          can_use_fp_qmv ? fp4_trace::kDenseFpQmvGeneric : fp4_trace::kDenseQmv);
    } else {
      call_qmm_sm90();
      trace("qmm_sm90", fp4_trace::kDenseQmmSm90);
    }
    return;
  }

  if (can_use_qmm_sm80) {
    if (can_use_qmv && (M * B < qmv_below)) {
      call_qmv();
      trace(
          can_use_fp_qmv ? "fp_qmv" : "qmv",
          can_use_fp_qmv ? fp4_trace::kDenseFpQmvGeneric : fp4_trace::kDenseQmv);
    } else {
      call_qmm_sm80();
      trace("qmm_sm80", fp4_trace::kDenseQmmSm80);
    }
    return;
  }

  // [mlxcel #4394] One row per batch entry against a batched weight (the
  // in-place Q4 KV attention's f32 score product: [B, Hkv, rows, 1, D] against
  // [B, Hkv, 1, S, D / 8]) is B independent one-row products, and qmv is what
  // such a product takes below eight entries. Keeping it there at every batch
  // size gives every row the bits it gets alone, so a verify block and the same
  // tokens decoded one at a time agree, whatever the head layout. A 2D weight is
  // folded into rows above and keeps its routing; qmm_sm80 and qmm_sm90 keep
  // theirs; a non-transposed product fails supports_qmv and stays on
  // qmm_naive at every batch size.
  const bool one_row_qmv = mode_ == QuantizationMode::Affine && transpose_ &&
      M == 1 && w.ndim() > 2 && supports(supports_qmv) &&
      qmm_one_row_qmv_enabled();

  if (can_use_qmm_naive) {
    if (can_use_qmv && (M * B < qmv_below || one_row_qmv)) {
      call_qmv();
      trace(
          can_use_fp_qmv ? "fp_qmv" : "qmv",
          can_use_fp_qmv ? fp4_trace::kDenseFpQmvGeneric : fp4_trace::kDenseQmv);
    } else {
      call_qmm_naive();
      trace("qmm_naive", fp4_trace::kDenseQmmNaive);
    }
    return;
  }

  if (can_use_qmv) {
    call_qmv();
    trace(
        can_use_fp_qmv ? "fp_qmv" : "qmv",
        can_use_fp_qmv ? fp4_trace::kDenseFpQmvGeneric : fp4_trace::kDenseQmv);
    return;
  }

  throw std::runtime_error(
      fmt::format(
          "[quantized_matmul] No implementation for "
          "problem shape: {}x{}x{}x{}, transpose: {}, "
          "activation: {}, bits: {}, group size: {}, mode: \"{}\".",
          M,
          N,
          K,
          B,
          transpose_,
          dtype_to_string(x.dtype()),
          bits_,
          group_size_,
          quantization_mode_to_string(mode_)));
}

// A routed fallback is still part of the trial. Preserve MLX's validated
// input order and both sorted flags, including native tensor-scale gathers.
namespace {
class TrialGather final : public GatherQMM {
 public:
  TrialGather(Stream stream, int group, int bits, QuantizationMode mode,
              bool transpose, bool left, bool right, std::string phase)
      : GatherQMM(stream, group, bits, mode, transpose, left, right),
        phase(std::move(phase)) {}
  bool is_equivalent(const Primitive&) const override { return false; }
  const std::string phase;
};
} // namespace

MLX_API array mlxcel_trace_gather(array checked, const std::string& phase) {
  if (phase.empty() || !fp4_trace::enabled()) {
    return checked;
  }
  const auto* op = dynamic_cast<const GatherQMM*>(&checked.primitive());
  if (!op) {
    return checked;
  }
  auto [group, bits, mode, transpose, left, right] = op->state();
  return array(
      checked.shape(), checked.dtype(),
      std::make_shared<TrialGather>(
          checked.primitive().stream(), group, bits, mode, transpose, left, right, phase),
      checked.inputs());
}

void GatherQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  nvtx3::scoped_range r("GatherQMM::eval_gpu");
  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);

  if (out.size() == 0) {
    out.set_data(cu::malloc_async(0, encoder));
    return;
  }

  // Return 0s if x is empty
  if (inputs[0].size() == 0) {
    array zero(0, out.dtype());
    encoder.add_temporary(zero);
    fill_gpu(zero, out, s);
    return;
  }

  if (mode_ == QuantizationMode::Fp8) {
    throw std::runtime_error("[quantized_matmul] fp8 is not supported");
  }

  array x = ensure_row_contiguous(inputs[0], encoder, s);
  const array w = with_dense_strides(inputs[1]);
  const array scales = with_dense_strides(inputs[2]);
  // Affine gets biases at index 3, nvfp4 an optional global scale.
  std::optional<array> biases;
  std::optional<array> global_scale;
  if (mode_ == QuantizationMode::Affine) {
    biases = with_dense_strides(inputs[3]);
  } else if (inputs.size() == 6) {
    global_scale = ensure_row_contiguous(inputs[3], encoder, s);
  }
  array lhs_indices =
      ensure_row_contiguous(inputs[inputs.size() - 2], encoder, s);
  array rhs_indices =
      ensure_row_contiguous(inputs[inputs.size() - 1], encoder, s);

  int M = out.ndim() > 1 ? out.shape(-2) : 1;
  int N = out.shape(-1);
  int K = x.shape(-1);
  int B = out.size() / M / N;
  const char* fp4_format = mode_ == QuantizationMode::Nvfp4
      ? "nvfp4"
      : mode_ == QuantizationMode::Mxfp4 ? "mxfp4" : nullptr;
  auto trace_fp4 = [&](uint64_t site, const char* kernel) {
    if (!fp4_format || !fp4_trace::enabled()) {
      return;
    }
    const auto* trial = dynamic_cast<const TrialGather*>(this);
    fp4_trace::execution_once(
        site,
        fp4_format,
        "routed_moe",
        B,
        M,
        N,
        K,
        encoder.device().compute_capability_major(),
        encoder.device().compute_capability_minor(),
        kernel,
        "w4a16",
        trial ? nullptr : fp4_trace::w4a16_reason(),
        trial ? trial->phase.c_str() : nullptr,
        trial ? "w4a16" : nullptr);
  };

  auto supports = [&](auto&& f) {
    return f(
        x,
        w,
        scales,
        biases,
        out,
        transpose_,
        bits_,
        group_size_,
        mode_,
        encoder.device());
  };
  const bool can_use_gather_qmm_rhs_sm80 = mode_ != QuantizationMode::Affine &&
      right_sorted_ && !global_scale.has_value() &&
      supports(supports_gather_qmm_rhs_sm80);

  // [mlxcel #629] Sorted MoE prefill fast path. With rhs_indices sorted and
  // M == 1 (the SwitchGLU prefill contract: x pre-gathered to one row per
  // (token, expert) pair), a per-pair qmm path degenerates into B
  // independent 1-row GEMMs: every (token, expert) pair re-reads its expert's
  // full quantized weight matrix, ~B * N*K*bits/8 bytes of DRAM traffic per
  // call, which collapses CUDA MoE prefill 5-10x below Metal M1 Ultra on
  // GB10. Instead, dequantize the expert stack once to the activation dtype
  // (E * N*K traffic) and run one CUTLASS grouped GEMM over the
  // expert-contiguous token segments -- the same grouped-GEMM path the float
  // GatherMM M == 1 right-sorted case already uses. Gated on
  // B >= min_rows * E (env MLXCEL_GATHER_QMM_GROUPED_MIN_ROWS)
  // where the dequant traffic amortizes; decode is unaffected (the models
  // only set sorted_indices on the >= 64-row prefill sort, and small sorted
  // batches fail the gate). Kill switch: MLXCEL_GATHER_QMM_GROUPED=0.
  //
  // The dequantization is a fixed cost per call (the whole stack, whatever
  // B is), so the gate has to sit where the per-pair path gets dearer than
  // it, not merely where the traffic model says it might. On GB10 (sm_121)
  // that crossover measured 19-32 pairs per expert for a single call
  // (Gemma 4 26B-A4B and Qwen3-30B-A3B expert shapes at 3, 4 and 8 bits,
  // an E = 8, 4096 x 4096 stack, mxfp4) and 21-23 for the whole prefill of
  // Gemma 4 26B-A4B 4-bit and Qwen3-30B-A3B 3- and 4-bit. The earlier
  // default of 8 put a 128-token prompt on those 128-expert top-8 models on
  // this path at 2.1-2.6x the 127-token prefill time.
  auto use_grouped_gemm = [&]() -> bool {
    if (!(right_sorted_ && transpose_ && M == 1 && w.ndim() == 3)) {
      return false;
    }
    // Nvfp4 carries a tensor-level global scale this path does not plumb.
    if (mode_ == QuantizationMode::Nvfp4) {
      return false;
    }
    if (mode_ == QuantizationMode::Affine && !biases) {
      return false;
    }
    if (x.dtype() != float32 && x.dtype() != float16 &&
        x.dtype() != bfloat16) {
      return false;
    }
    if (rhs_indices.dtype() != uint32 && rhs_indices.dtype() != int32) {
      return false;
    }
    // prepare_grouped_mm_data builds its histogram in one thread block.
    int E = w.shape(0);
    if (E > 1024) {
      return false;
    }
    // x rows must be pre-gathered 1:1 with out rows (identity lhs), which is
    // what every sorted caller produces; anything else keeps the legacy path.
    if (static_cast<int64_t>(x.size()) != static_cast<int64_t>(B) * K ||
        static_cast<int64_t>(rhs_indices.size()) != B) {
      return false;
    }
    if (const char* e = std::getenv("MLXCEL_GATHER_QMM_GROUPED")) {
      if (e[0] == '0' && e[1] == '\0') {
        return false;
      }
    }
    // Sorted block-float gathers supported by the tiled RHS kernel do
    // not pay for unpacking the full expert stack. On GB10, grouped GEMM
    // only approached this kernel at about 512 pairs per expert (#3757).
    const bool tuned_tiled_rhs = can_use_gather_qmm_rhs_sm80 &&
        encoder.device().compute_capability_major() == 12 &&
        encoder.device().compute_capability_minor() == 1;
    int64_t min_rows = tuned_tiled_rhs ? 512 : 22;
    // The documented contract is a positive integer. `atoll` reads an
    // unparsable value as 0 and keeps a sign, and either would put every
    // sorted gather on this path, so anything below 1 keeps the default.
    if (const char* e = std::getenv("MLXCEL_GATHER_QMM_GROUPED_MIN_ROWS")) {
      const long long parsed = std::atoll(e);
      if (parsed > 0) {
        min_rows = parsed;
      }
    }
    return static_cast<int64_t>(B) >= min_rows * E;
  };

  if (use_grouped_gemm()) {
    int E = w.shape(0);
    array wq = ensure_row_contiguous(w, encoder, s);
    array sc = ensure_row_contiguous(scales, encoder, s);
    // Dequantize the full expert stack to the activation dtype: [E, N, K].
    array w_dq(Shape{E, N, K}, x.dtype(), nullptr, {});
    w_dq.set_data(cu::malloc_async(w_dq.nbytes(), encoder));
    encoder.add_temporary(w_dq);
    if (mode_ == QuantizationMode::Affine) {
      array bs = ensure_row_contiguous(*biases, encoder, s);
      affine_dequantize(wq, sc, bs, w_dq, group_size_, bits_, encoder, s);
    } else {
      fp_dequantize(
          wq, sc, w_dq, group_size_, bits_, std::nullopt, encoder, s);
    }
    // Transposed [E, K, N] view of the dequantized stack (out = x @ w^T).
    array w_t(Shape{E, K, N}, w_dq.dtype(), nullptr, {});
    auto flags = w_dq.flags();
    flags.row_contiguous = false;
    flags.col_contiguous = false;
    w_t.copy_shared_buffer(
        w_dq,
        Strides{static_cast<int64_t>(N) * K, 1, static_cast<int64_t>(K)},
        flags,
        w_dq.data_size());
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    cutlass_grouped_gemm_unaligned(
        /* a_transposed */ false,
        /* lda */ K,
        /* b_transposed */ true,
        /* ldb */ K,
        /* b_batch_stride */ static_cast<int64_t>(N) * K,
        /* group_count */ E,
        x,
        w_t,
        rhs_indices,
        out,
        encoder);
    trace_fp4(fp4_trace::kGatherGroupedGemm, "dequant_grouped_gemm");
    return;
  }

  // qmm_sm80 does not apply global scales yet; route such calls to the
  // naive kernel until it does.
  bool can_use_qmm_sm80 =
      !global_scale.has_value() && supports(supports_qmm_sm80);
  bool can_use_qmm_naive = supports(supports_qmm_naive);
  bool can_use_fp_gather_qmv = supports(supports_fp_gather_qmv);
  bool can_use_qmv = supports(supports_qmv) || can_use_fp_gather_qmv;
  bool prefer_qmv = can_use_fp_gather_qmv || (can_use_qmv && M * B < 8);

  auto call_qmm_sm80 = [&]() {
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    run_batch_chunked(
        out, lhs_indices, rhs_indices, M, N,
        [&](const array& lc, const array& rc, array& oc) {
          qmm_sm80(
              x,
              w,
              scales,
              biases,
              lc,
              rc,
              oc,
              bits_,
              group_size_,
              mode_,
              encoder);
        });
  };
  auto call_qmm_naive = [&]() {
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    run_batch_chunked(
        out, lhs_indices, rhs_indices, M, N,
        [&](const array& lc, const array& rc, array& oc) {
          qmm_naive(
              x,
              w,
              scales,
              biases,
              global_scale,
              lc,
              rc,
              oc,
              transpose_,
              bits_,
              group_size_,
              mode_,
              encoder);
        });
  };
  auto call_qmv = [&]() {
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    run_batch_chunked(
        out, lhs_indices, rhs_indices, M, N,
        [&](const array& lc, const array& rc, array& oc) {
          if (can_use_fp_gather_qmv) {
            fp_gather_qmv(
                x, w, scales, global_scale, lc, rc, oc, bits_, group_size_, encoder);
            return;
          }
          gather_qmv(
              x,
              w,
              scales,
              biases,
              global_scale,
              lc,
              rc,
              oc,
              bits_,
              group_size_,
              mode_,
              encoder);
        });
  };

  if (can_use_gather_qmm_rhs_sm80) {
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    gather_qmm_rhs_sm80(
        x,
        w,
        scales,
        biases,
        rhs_indices,
        out,
        bits_,
        group_size_,
        mode_,
        encoder);
    trace_fp4(fp4_trace::kGatherQmmRhsSm80, "gather_qmm_rhs_sm80");
    return;
  }

  if (can_use_qmm_sm80) {
    if (prefer_qmv) {
      call_qmv();
      trace_fp4(
          can_use_fp_gather_qmv ? fp4_trace::kGatherFpQmv : fp4_trace::kGatherQmv,
          can_use_fp_gather_qmv ? "fp_gather_qmv" : "gather_qmv");
    } else {
      call_qmm_sm80();
      trace_fp4(fp4_trace::kGatherQmmSm80, "gather_qmm_sm80");
    }
    return;
  }

  // [mlxcel #2784] A gather whose pairs each have one row (MoE decode:
  // [T, 1, 1, K] against [T, top_k] experts, or the same pairs flattened and
  // sorted) is B one-row GEMMs, and qmm_naive spends a whole tile on each.
  // `gather_qmv` reads the same expert weights, once per pair as qmm_naive
  // does, and is the kernel a gather below eight pairs already takes, so every
  // pair gets the bits it gets when gathered alone. On GB10 this raised
  // Gemma 4 26B A4B 4-client decode by about a quarter (gate/up, N = 704).
  // qmm_sm80 (N a multiple of 128) keeps its gathers. A kernel that grouped
  // the pairs by expert to read each selected expert once was slower than
  // this per-pair launch at 4 and 8 clients. See
  // docs/benchmark_results/moe-gather-one-row-qmv-gb10-2026-12-03.md.
  const bool one_row_qmv = mode_ == QuantizationMode::Affine && M == 1 &&
      supports(supports_qmv) && gather_qmm_one_row_qmv_enabled();

  if (can_use_qmm_naive) {
    if (prefer_qmv || one_row_qmv) {
      call_qmv();
      trace_fp4(
          can_use_fp_gather_qmv ? fp4_trace::kGatherFpQmv : fp4_trace::kGatherQmv,
          can_use_fp_gather_qmv ? "fp_gather_qmv" : "gather_qmv");
    } else {
      call_qmm_naive();
      trace_fp4(fp4_trace::kGatherQmmNaive, "gather_qmm_naive");
    }
    return;
  }

  if (can_use_qmv) {
    call_qmv();
    trace_fp4(
        can_use_fp_gather_qmv ? fp4_trace::kGatherFpQmv : fp4_trace::kGatherQmv,
        can_use_fp_gather_qmv ? "fp_gather_qmv" : "gather_qmv");
    return;
  }

  throw std::runtime_error(
      fmt::format(
          "[gather_qmm] No implementation for "
          "problem shape: {}x{}x{}x{}, transpose: {}, "
          "activation: {}, bits: {}, group size: {}, mode: \"{}\".",
          M,
          N,
          K,
          B,
          transpose_,
          dtype_to_string(x.dtype()),
          bits_,
          group_size_,
          quantization_mode_to_string(mode_)));
}

void fast::Quantize::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  nvtx3::scoped_range r("Quantize::eval_gpu");
  auto& s = stream();
  auto& enc = cu::get_command_encoder(s);
  if (inputs[0].size() == 0) {
    for (auto& out : outputs) {
      out.set_data(cu::malloc_async(out.nbytes(), enc));
    }
    return;
  }

  if (mode_ == QuantizationMode::Fp8) {
    throw std::runtime_error("[quantized_matmul] fp8 is not supported");
  }

  if (dequantize_) {
    auto wq = ensure_row_contiguous(inputs[0], enc, s);
    auto scales = ensure_row_contiguous(inputs[1], enc, s);
    auto& w = outputs[0];

    w.set_data(cu::malloc_async(w.nbytes(), enc));

    if (mode_ == QuantizationMode::Affine) {
      auto biases = ensure_row_contiguous(inputs[2], enc, s);
      affine_dequantize(wq, scales, biases, w, group_size_, bits_, enc, s);
    } else {
      // 0 -- xq, 1 -- scales, 2 -- could be global scale for nvfp4
      bool use_global_scale =
          mode_ == QuantizationMode::Nvfp4 && inputs.size() > 2;
      std::optional<array> global_scale =
          use_global_scale ? std::make_optional(inputs[2]) : std::nullopt;
      fp_dequantize(wq, scales, w, group_size_, bits_, global_scale, enc, s);
    }
  } else {
    auto w = ensure_contiguous(inputs[0], enc, s);
    auto& wq = outputs[0];
    auto& scales = outputs[1];

    wq.set_data(cu::malloc_async(wq.nbytes(), enc));
    scales.set_data(cu::malloc_async(scales.nbytes(), enc));

    if (mode_ == QuantizationMode::Affine) {
      auto& biases = outputs[2];
      biases.set_data(cu::malloc_async(biases.nbytes(), enc));
      affine_quantize(w, wq, scales, biases, group_size_, bits_, enc, s);
    } else {
      bool use_global_scale =
          mode_ == QuantizationMode::Nvfp4 && inputs.size() > 1;
      std::optional<array> global_scale =
          use_global_scale ? std::make_optional(inputs[1]) : std::nullopt;
      fp_quantize(w, wq, scales, group_size_, bits_, global_scale, enc, s);
    }
  }
}

// [mlxcel] W4A4 GeGLU MLP for decode (default on sm_100, MLXCEL_NVFP4_W4A4_MLP=0 off; set on
// the Rust side), the way vLLM and SGLang run a ModelOpt NVFP4 MLP at batch
// 1: the input is quantized once with the checkpoint's static gate/up
// `input_scale`, gate and up (stacked into one plane, gate rows first) run as
// one block-scaled FP4 GEMM, gelu_tanh(gate) * up is quantized with the down projection's
// static `input_scale` in the same kernel, and the down GEMM finishes the
// MLP. The two `alpha` inputs are input_scale * weight_scale_2 for gate/up
// (ModelOpt gives gate and up the same pair) and for down, applied in each
// GEMM's epilogue, so no separate global-scale multiply or activation kernel
// remains. It changes the numerics (FP4 activations), hence opt-in.
namespace {

class MlxcelNvfp4GeluMlp : public UnaryPrimitive {
 public:
  explicit MlxcelNvfp4GeluMlp(Stream stream) : UnaryPrimitive(stream) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("[mlxcel_nvfp4_w4a4_gelu_mlp] CUDA only");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    nvtx3::scoped_range r("MlxcelNvfp4GeluMlp::eval_gpu");
    auto& s = stream();
    auto& encoder = cu::get_command_encoder(s);
    array x = ensure_row_contiguous(inputs[0], encoder, s);
    const array& wgu = inputs[1];
    const array& wd = inputs[3];
    const int K = x.shape(-1);
    const int rows = static_cast<int>(x.size() / K);
    const int N2 = wgu.shape(0);
    const int N = N2 / 2;
    const int M = wd.shape(0);
    auto alloc = [&](Shape shape, Dtype dt) {
      int64_t n = 1;
      for (auto d : shape) {
        n *= d;
      }
      array a(cu::malloc_async(n * size_of(dt), encoder), std::move(shape), dt);
      encoder.add_temporary(a);
      return a;
    };
    // `pad32` scales put row r at (r / 32) * 128 + r % 32 for the 32-wide
    // GEMM tile (mlxcel_nvfp4_w4a4_wants_pad32).
    auto quantized = [&](int k, bool pad32) {
      auto [po, pi] =
          get_padded_scale_dims(pad32 ? (rows + 31) / 32 * 128 : rows, k / 16);
      return std::make_pair(alloc({rows, k / 8}, uint32), alloc({po, pi}, uint8));
    };
    auto [xq, sx] = quantized(K, false);
    mlxcel_nvfp4_quant_static(x, false, inputs[5], xq, sx, encoder);
    array gu = alloc({rows, N2}, x.dtype());
    array sgu = cached_tiled_weight_scales(
        inputs[2], encoder, s, cu::Fp4KernelVariant::NvGatedMlp);
    array sd = cached_tiled_weight_scales(
        inputs[4], encoder, s, cu::Fp4KernelVariant::NvGatedMlp);
    const bool pad_down = mlxcel_nvfp4_w4a4_wants_pad32(
        rows, M, N, out.dtype(), wd, sd, inputs[8], encoder);
    auto [hq, sh] = quantized(N, pad_down);
    array beta = alloc({4}, float32);
    array zero(0.0f);
    fill_gpu(zero, beta, s);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const auto gate_backend = mlxcel_nvfp4_w4a4_gemm(
        xq, sx, wgu, sgu, inputs[7], beta, gu, rows, N2, K, encoder);
    if (gate_backend == Nvfp4W4a4Backend::Unavailable) {
      throw std::runtime_error("[mlxcel_nvfp4_w4a4_gelu_mlp] gate/up GEMM rejected the shape");
    }
    mlxcel_nvfp4_quant_static(gu, true, inputs[6], hq, sh, encoder, pad_down);
    const auto down_backend = mlxcel_nvfp4_w4a4_gemm(
        hq, sh, wd, sd, inputs[8], beta, out, rows, M, N, encoder, pad_down);
    if (down_backend == Nvfp4W4a4Backend::Unavailable) {
      throw std::runtime_error("[mlxcel_nvfp4_w4a4_gelu_mlp] down GEMM rejected the shape");
    }
    if (fp4_trace::enabled()) {
      fp4_trace::execution_once(
          fp4_trace::kStaticGatedMlp,
          "nvfp4",
          "gated_mlp",
          1,
          rows,
          M,
          K,
          encoder.device().compute_capability_major(),
          encoder.device().compute_capability_minor(),
          gate_backend == Nvfp4W4a4Backend::Cutlass &&
                  down_backend == Nvfp4W4a4Backend::Cutlass
              ? "nvfp4_static_cutlass_gelu_mlp"
              : "nvfp4_static_cublaslt_gelu_mlp",
          "w4a4",
          nullptr);
    }
  }

  const char* name() const override {
    return "MlxcelNvfp4GeluMlp";
  }

  // The primitive carries no parameters: every shape comes from its inputs,
  // which a captured decode step (#3668) already keys by shape and address.
  // Without this the default `false` made every replay of a W4A4 step fall
  // back to evaluation.
  bool is_equivalent(const Primitive&) const override {
    return true;
  }
};

} // namespace

// Inputs: x [..., K] (bf16 or f16); gate and up stacked [2N, K/8] (gate rows
// first) and down [M, N/8] NVFP4 weights (uint32) with their e4m3 block scales; the static input scales of
// gate/up and of down; alpha (input_scale * weight_scale_2) for gate/up and
// for down, all f32 scalars. Requires a compatible exact Blackwell image, N
// and M multiples of 128 and K and N multiples of 256.
MLX_API array mlxcel_nvfp4_w4a4_gelu_mlp(
    const array& x,
    const array& gate_up_w,
    const array& gate_up_scales,
    const array& down_w,
    const array& down_scales,
    const array& input_scale_gate_up,
    const array& input_scale_down,
    const array& alpha_gate_up,
    const array& alpha_down,
    StreamOrDevice s_) {
  auto s = to_stream(s_);
  if (s.device.type != Device::gpu ||
      !cu::fp4_kernel_available(
          cu::Fp4KernelVariant::NvGatedMlp, cu::device(s.device))) {
    throw std::runtime_error(
        "[mlxcel_nvfp4_w4a4_gelu_mlp] no compatible compiled kernel for device");
  }
  const int K = x.shape(-1);
  const int N = gate_up_w.shape(0) / 2;
  const int M = down_w.shape(0);
  const int64_t rows = x.size() / K;
  if ((x.dtype() != bfloat16 && x.dtype() != float16) || rows < 1 || rows > INT32_MAX ||
      N % 128 != 0 || M % 128 != 0 || K % 256 != 0 || N % 256 != 0 ||
      gate_up_w.shape(0) != 2 * N || gate_up_w.shape(-1) * 8 != K ||
      down_w.shape(-1) * 8 != N) {
    throw std::invalid_argument("[mlxcel_nvfp4_w4a4_gelu_mlp] unsupported shape or dtype");
  }
  auto shape = x.shape();
  shape.back() = M;
  auto f32 = [&](const array& a) { return astype(reshape(a, {1}, s), float32, s); };
  return array(
      std::move(shape),
      x.dtype(),
      std::make_shared<MlxcelNvfp4GeluMlp>(s),
      {x, gate_up_w, gate_up_scales, down_w, down_scales,
       f32(input_scale_gate_up), f32(input_scale_down), f32(alpha_gate_up), f32(alpha_down)});
}

} // namespace mlx::core
