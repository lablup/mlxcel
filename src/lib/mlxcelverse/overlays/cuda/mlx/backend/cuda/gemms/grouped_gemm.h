// Copyright © 2025 Apple Inc.
// Modified by mlxcel: Added cutlass_gather_mm for general GatherMM support,
// which needs <cstdint> for its int64_t strides.
// Modified from upstream MLX de54280a69d82dbdb0e7394b696773e7961317cc mlx/backend/cuda/gemms/grouped_gemm.h

#pragma once

#include <cstdint>

namespace mlx::core {

namespace cu {
class CommandEncoder;
}

class array;

void cutlass_grouped_gemm_unaligned(
    bool a_transposed,
    int lda,
    bool b_transposed,
    int ldb,
    int64_t b_batch_stride,
    int group_count,
    const array& a,
    const array& b,
    const array& indices,
    array& out,
    cu::CommandEncoder& encoder);

void cutlass_segmented_mm(
    bool a_transposed,
    int lda,
    bool b_transposed,
    int ldb,
    int num_segments,
    int M,
    int N,
    const array& a,
    const array& b,
    const array& segments,
    array& out,
    cu::CommandEncoder& encoder);

void cudnn_grouped_mm(
    const array& x,
    const array& w,
    const array& token_offsets,
    array& out,
    cu::CommandEncoder& encoder);

void grouped_mm(
    const array& a,
    const array& b,
    const array& offsets,
    array& out,
    cu::CommandEncoder& encoder);

// General gather matmul: each output batch element selects A via lhs_indices
// and B via rhs_indices, then computes A[lhs_idx] @ B[rhs_idx].
// Uses CUTLASS grouped GEMM with GPU-side pointer preparation. The batch
// strides are the distances in elements between consecutive batch matrices.
void cutlass_gather_mm(
    bool a_transposed,
    int64_t lda,
    bool b_transposed,
    int64_t ldb,
    int M,
    int N,
    int K,
    const array& a,
    const array& b,
    int64_t a_batch_stride,
    int64_t b_batch_stride,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    cu::CommandEncoder& encoder);

} // namespace mlx::core
