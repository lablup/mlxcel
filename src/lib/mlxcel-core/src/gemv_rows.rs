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

//! Multi-row dense products with the bytes of single-row `matmul` on CUDA
//! (issue #3912).
//!
//! A K-row speculative verify block must produce the logits of K
//! single-token decode steps bit for bit. On CUDA `matmul` cannot give that
//! for a dense projection: MLX multiplies one row with its own gemv kernel
//! and several with cuBLASLt, and the two sum in different orders. The verify
//! forwards therefore multiplied dense projections one row at a time, reading
//! each weight once per row.
//!
//! [`product`] runs a kernel that reads each weight row once for up to
//! [`MAX_ROWS`] input rows and gives every row the arithmetic the one-row
//! gemv gives it, so the decode step keeps calling `matmul` and is not
//! touched. [`linear`] and [`tied_head`] are the same for a dense layer and
//! for a dense embedding table used as the LM head.
//!
//! This is the CUDA counterpart of [`crate::row_invariant`], with the
//! opposite contract: there the decode step and the block both move to a new
//! kernel (Metal's gemv is not reproducible from a block kernel); here the
//! block reproduces the decode step's existing kernel.
//!
//! `MLXCEL_GEMV_ROWS=0` turns the kernel off: [`product`] returns `None` and
//! [`linear`] is the layer's own forward.

use std::sync::OnceLock;

use crate::layers::{UnifiedEmbedding, UnifiedLinear};
use crate::{MlxArray, UniquePtr, dtype, ffi};

/// The widest block [`product`] takes.
pub const MAX_ROWS: i32 = 16;

/// Whether [`product`] can run: a CUDA default device, MLX's one-row gemv
/// dispatch in place (`MLXCEL_CUDA_DISABLE_GEMV` unset) and
/// `MLXCEL_GEMV_ROWS` not `0`/`false`/`no`/`off`. Read once.
pub fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        let enabled = std::env::var("MLXCEL_GEMV_ROWS")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
            .unwrap_or(true);
        enabled && ffi::gemv_rows_available()
    })
}

/// `x [.., K] @ w [N, K]^T` as `[.., N]`, each row with the bytes of
/// `matmul` of that row alone. `None` when the kernel is not [`available`]
/// or the product is outside its contract: 2 to [`MAX_ROWS`] rows over the
/// leading axes, and one dtype of bf16, f16 or f32 for `x` and `w`.
pub fn product(x: &MlxArray, w: &MlxArray) -> Option<UniquePtr<MlxArray>> {
    if !available() {
        return None;
    }
    let x_shape = ffi::array_shape(x);
    let w_shape = ffi::array_shape(w);
    let (&k, lead) = x_shape.split_last()?;
    if w_shape.len() != 2 || w_shape[1] != k || k < 1 {
        return None;
    }
    let rows: i64 = lead.iter().map(|&d| i64::from(d)).product();
    if lead.is_empty() || !(2..=i64::from(MAX_ROWS)).contains(&rows) {
        return None;
    }
    let dt = ffi::array_dtype(x);
    if dt != ffi::array_dtype(w) || ![dtype::BFLOAT16, dtype::FLOAT16, dtype::FLOAT32].contains(&dt)
    {
        return None;
    }
    let flat = ffi::reshape(x, &[rows as i32, k]);
    let y = ffi::gemv_rows(&flat, w).ok()?;
    let mut out_shape = lead.to_vec();
    out_shape.push(w_shape[0]);
    Some(ffi::reshape(&y, &out_shape))
}

/// `layer.forward(x)` with a dense layer's product through [`product`] when
/// it applies: a plain dense layer without an active LoRA term. Its bias, if
/// any, is added as the layer's own forward adds it. Anything else, a
/// quantized layer included, is the layer's own forward.
pub fn linear(layer: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    if let UnifiedLinear::Regular(dense) = layer
        && !dense.has_active_lora()
        && let Some(y) = product(x, &dense.weight)
    {
        return match &dense.bias {
            Some(bias) => ffi::add(&y, bias),
            None => y,
        };
    }
    layer.forward(x)
}

/// `embedding.as_linear(x)` (a tied LM head) with a dense table's product
/// through [`product`] when it applies: a plain dense table without an
/// active LoRA term. Anything else is the table's own `as_linear`.
pub fn tied_head(embedding: &UnifiedEmbedding, x: &MlxArray) -> UniquePtr<MlxArray> {
    if let UnifiedEmbedding::Regular(table) = embedding
        && !embedding.has_active_runtime_lora()
        && let Some(y) = product(x, &table.weight)
    {
        return y;
    }
    embedding.as_linear(x)
}

#[cfg(test)]
#[path = "gemv_rows_tests.rs"]
mod tests;
