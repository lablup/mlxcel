// Copyright 2025-2026 Lablup Inc.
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

//! Inkling 2 dense and quantized products that keep a verify block's rows on
//! the bytes of its single-token decode steps.
//!
//! Everywhere but a CUDA verify block these are the
//! `mlxcel_core::row_invariant` helpers the model has used since issue
//! #3280, call for call: the Metal row kernel in decode steps and verify
//! blocks alike, and one row at a time where that kernel is off.
//!
//! On CUDA there is no row kernel, so a verify block has to reproduce the
//! decode step's own kernels (issue #4419). One row at a time does that but
//! reads every weight once per row, which made an 8-row block cost about
//! eight classic steps of weight traffic. Inside a CUDA verify block
//! ([`decode_step_block`]) the products go through
//! `mlxcel_core::row_invariant::decode_step_linear` and `decode_step_dense`
//! instead: `gemv_rows` for a dense weight (one read for 2 to 16 rows) and
//! groups of at most 7 rows of the multirow `qmv` for a quantized one.

use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::{MlxArray, UniquePtr, row_invariant};

/// Whether the products built now belong to a verify block on CUDA, which
/// has to reproduce the decode step's kernels row by row.
///
/// Used by: this module, the per-row attention in `attention.rs` and the
/// per-position mix in `residual.rs`.
pub(super) fn decode_step_block() -> bool {
    row_invariant::in_verify_block() && row_invariant::on_cuda()
}

/// `row_invariant::linear`, or the CUDA decode-step form inside a CUDA verify
/// block.
///
/// Used by: the attention projections (`attention.rs`).
pub(super) fn linear(layer: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    if decode_step_block() {
        row_invariant::decode_step_linear(layer, x)
    } else {
        row_invariant::linear(layer, x)
    }
}

/// `layer.forward` one row at a time inside a verify block (the layer's own
/// forward elsewhere), or the CUDA decode-step form inside a CUDA verify
/// block. For the projections that never take the Metal row kernel.
///
/// Used by: the attention output gate, the dynamic convolution's weight
/// projection and a quantized LM head.
pub(super) fn forward_rows(layer: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    if decode_step_block() {
        row_invariant::decode_step_linear(layer, x)
    } else {
        row_invariant::per_row(x, |x| layer.forward(x))
    }
}

/// `row_invariant::dense`, or the CUDA decode-step form inside a CUDA verify
/// block.
///
/// Used by: the MoE router, the dense LM head and the message controllers.
pub(super) fn dense(x: &MlxArray, w: &MlxArray) -> UniquePtr<MlxArray> {
    if decode_step_block() {
        row_invariant::decode_step_dense(x, w)
    } else {
        row_invariant::dense(x, w)
    }
}
