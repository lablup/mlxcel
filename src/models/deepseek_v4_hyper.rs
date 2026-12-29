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

//! DeepSeek-V4 HyperConnections (`hyper_connection.py` in the reference).
//!
//! The hidden state carried between V4 blocks is rank-4
//! `[B, L, hc_mult, hidden]`, not the usual `[B, L, hidden]`. Each sublayer
//! runs `x, post, comb = hc(h)` to collapse the widened state into a
//! `[B, L, hidden]` input, and `hc_expand(x, residual, post, comb)` to fold
//! the sublayer output back into the widened residual. `HyperHead` collapses
//! the final widened state before `model.norm` and `lm_head`.
//!
//! Two details are silently wrong if approximated:
//!
//! * **The Sinkhorn loop.** `comb` is softmaxed row-wise, `hc_eps` is added,
//!   an initial COLUMN normalization runs, and then `hc_sinkhorn_iters - 1`
//!   iterations alternate row and column normalization (each with `+ eps` in
//!   the denominator). Both the iteration count (20 on the real checkpoint)
//!   and the row/column ORDER change the output; any deviation yields finite,
//!   plausible, wrong logits.
//! * **float32 throughout.** `fn` / `base` / `scale` ship as float32 and the
//!   whole gate computation runs in float32 over an f32 copy of the widened
//!   state (`y`), with only the collapsed output cast back to the activation
//!   dtype. The reference `cast_predicate` excludes these tensors from
//!   checkpoint-time casting for the same reason.
//!
//! On Metal, [`HyperConnection::forward`] and [`hc_expand`] each run as one
//! fused kernel (`src/lib/mlxcelverse/kernels/hyper_connection.cpp`, after the
//! reference's `_hc_sinkhorn_collapse_kernel`) when the width is 4. The graph
//! ops here are the fallback everywhere else and the baseline the kernels are
//! tested against. [`HyperConnection::coefficients`] always runs the ops.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::get_weight_copy;

/// The most Sinkhorn rounds a config may ask for; released checkpoints use 20.
///
/// The count is the loop bound of a Metal kernel, so an unchecked one from a
/// config would hold the GPU, which every process on the host shares.
///
/// Used by: [`HyperConnection::from_weights`], DeepSeek-V4's config check
pub(crate) const MAX_SINKHORN_ITERS: usize = 10_000;

/// Per-sublayer hyper connection (`attn_hc` / `ffn_hc`).
///
/// Used by: DeepSeekV4, DeepSeekV4.1 (`deepseek_v41_block.rs`,
/// `deepseek_v41_dspark.rs`), Glm5Next (`glm5_next.rs`, which collapses the
/// final streams with a mean instead of [`HyperHead`])
pub(crate) struct HyperConnection {
    /// `[(2 + hc) * hc, hc * hidden]` float32.
    fn_weight: UniquePtr<MlxArray>,
    /// `[(2 + hc) * hc]` float32.
    base: UniquePtr<MlxArray>,
    /// `[3]` float32: pre / post / comb gate scales.
    scale: UniquePtr<MlxArray>,
    hc_mult: i32,
    sinkhorn_iters: i32,
    hc_eps: f32,
    norm_eps: f32,
}

fn expect_shape(
    weights: &WeightMap,
    name: &str,
    expected: &[i32],
) -> Result<UniquePtr<MlxArray>, String> {
    let w = get_weight_copy(weights, name)?;
    let shape = mlxcel_core::array_shape(&w);
    if shape != expected {
        return Err(format!(
            "{name}: expected shape {expected:?}, checkpoint ships {shape:?}"
        ));
    }
    Ok(w)
}

/// `x * s + b` where `s` is a `[1]` slice of the scale vector and `b` a slice
/// of the base vector; all f32.
fn affine_gate(x: &MlxArray, s: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray> {
    let scaled = mlxcel_core::multiply(x, s);
    mlxcel_core::add(&scaled, b)
}

impl HyperConnection {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        hidden_size: i32,
        hc_mult: i32,
        sinkhorn_iters: usize,
        hc_eps: f32,
        norm_eps: f32,
    ) -> Result<Self, String> {
        if sinkhorn_iters > MAX_SINKHORN_ITERS {
            return Err(format!(
                "{prefix}: hc_sinkhorn_iters ({sinkhorn_iters}) exceeds {MAX_SINKHORN_ITERS}"
            ));
        }
        let mix = (2 + hc_mult) * hc_mult;
        Ok(Self {
            fn_weight: expect_shape(
                weights,
                &format!("{prefix}.fn"),
                &[mix, hc_mult * hidden_size],
            )?,
            base: expect_shape(weights, &format!("{prefix}.base"), &[mix])?,
            scale: expect_shape(weights, &format!("{prefix}.scale"), &[3])?,
            hc_mult,
            sinkhorn_iters: sinkhorn_iters as i32,
            hc_eps,
            norm_eps,
        })
    }

    /// The f32 gate input `rms_norm(flatten(x)) @ fn^T`, `[B, L, mix]`.
    fn mixes(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l, h, d) = (shape[0], shape[1], shape[2], shape[3]);
        debug_assert_eq!(h, self.hc_mult);
        let y = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let z = mlxcel_core::reshape(&y, &[b, l, h * d]);
        let z = mlxcel_core::fast_rms_norm_no_weight(&z, self.norm_eps);
        mlxcel_core::matmul(&z, &mlxcel_core::transpose(&self.fn_weight))
    }

    /// The sublayer's `(pre, post, comb)` coefficients, without collapsing.
    ///
    /// V4.1 consumes the previous sublayer's `pre` and this sublayer's
    /// `post` / `comb`, so it needs the coefficients before the collapse.
    pub(crate) fn coefficients(
        &self,
        x: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let hc = self.hc_mult;
        let mixes = self.mixes(x);

        let s0 = mlxcel_core::utils::slice_axis(&self.scale, 0, 0, 1);
        let s1 = mlxcel_core::utils::slice_axis(&self.scale, 0, 1, 2);
        let s2 = mlxcel_core::utils::slice_axis(&self.scale, 0, 2, 3);
        let base_pre = mlxcel_core::utils::slice_axis(&self.base, 0, 0, hc);
        let base_post = mlxcel_core::utils::slice_axis(&self.base, 0, hc, 2 * hc);
        let base_comb = mlxcel_core::utils::slice_axis(&self.base, 0, 2 * hc, -1);
        let base_comb = mlxcel_core::reshape(&base_comb, &[hc, hc]);

        let eps = mlxcel_core::full_f32(&[1], self.hc_eps, mlxcel_core::dtype::FLOAT32);

        // pre = sigmoid(mix[..., :hc] * scale[0] + base[:hc]) + eps
        let pre_in = mlxcel_core::utils::slice_axis(&mixes, -1, 0, hc);
        let pre = mlxcel_core::sigmoid(&affine_gate(&pre_in, &s0, &base_pre));
        let pre = mlxcel_core::add(&pre, &eps);

        // post = 2 * sigmoid(mix[..., hc:2hc] * scale[1] + base[hc:2hc])
        let post_in = mlxcel_core::utils::slice_axis(&mixes, -1, hc, 2 * hc);
        let post = mlxcel_core::sigmoid(&affine_gate(&post_in, &s1, &base_post));
        let post = mlxcel_core::multiply_scalar(&post, 2.0);

        // comb: softmax rows, + eps, then Sinkhorn normalization.
        let comb_in = mlxcel_core::utils::slice_axis(&mixes, -1, 2 * hc, -1);
        let comb_in = mlxcel_core::reshape(&comb_in, &[b, l, hc, hc]);
        let comb = affine_gate(&comb_in, &s2, &base_comb);
        let comb = mlxcel_core::softmax_precise(&comb, -1);
        let mut comb = mlxcel_core::add(&comb, &eps);
        // Initial column normalization, then (iters - 1) row/column rounds.
        let col_sum = mlxcel_core::sum_axis(&comb, -2, true);
        comb = mlxcel_core::divide(&comb, &mlxcel_core::add(&col_sum, &eps));
        for _ in 0..(self.sinkhorn_iters - 1).max(0) {
            let row_sum = mlxcel_core::sum_axis(&comb, -1, true);
            comb = mlxcel_core::divide(&comb, &mlxcel_core::add(&row_sum, &eps));
            let col_sum = mlxcel_core::sum_axis(&comb, -2, true);
            comb = mlxcel_core::divide(&comb, &mlxcel_core::add(&col_sum, &eps));
        }

        (pre, post, comb)
    }

    /// Collapse the widened state with THIS connection's own `pre`.
    ///
    /// `x` is `[B, L, hc, D]`. Returns `(collapsed [B, L, D] in x's dtype,
    /// post [B, L, hc] f32, comb [B, L, hc, hc] f32)`.
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        if self.fused_eligible(x) {
            let mut collapsed = UniquePtr::null();
            let mut post = UniquePtr::null();
            let mut comb = UniquePtr::null();
            mlxcel_core::hc_collapse_fused(
                x,
                &self.mixes(x),
                &self.scale,
                &self.base,
                self.sinkhorn_iters,
                self.hc_eps,
                &mut collapsed,
                &mut post,
                &mut comb,
            )
            .expect("fused_eligible() checked the port, shapes and dtypes");
            return (collapsed, post, comb);
        }
        self.forward_ops(x)
    }

    /// Whether `x` can take the fused collapse kernel here. `fn` may be
    /// narrower, as in GLM5-Next: [`Self::mixes`] multiplies it in f32.
    pub(super) fn fused_eligible(&self, x: &MlxArray) -> bool {
        let f32 = mlxcel_core::dtype::FLOAT32;
        fused_state_eligible(x)
            && [&self.scale, &self.base]
                .iter()
                .all(|w| mlxcel_core::array_dtype(w) == f32)
    }

    /// [`Self::forward`] as graph ops.
    pub(super) fn forward_ops(
        &self,
        x: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let x_dtype = mlxcel_core::array_dtype(x);
        let y = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let (pre, post, comb) = self.coefficients(x);
        // collapsed = (pre[..., None] * y).sum(axis=2), back to x's dtype.
        let pre_exp = mlxcel_core::expand_dims(&pre, -1);
        let weighted = mlxcel_core::multiply(&pre_exp, &y);
        let collapsed = mlxcel_core::sum_axis(&weighted, 2, false);
        let collapsed = mlxcel_core::astype(&collapsed, x_dtype);
        (collapsed, post, comb)
    }
}

/// Whether a widened `[B, L, hc, D]` state fits the fused kernels here: a
/// Metal GPU, a width of 4 and at least two whole float4 columns, the least
/// `hc_expand_fused` takes. The kernels launch up to 256 threads per token and
/// index the state in 32 bits, which bounds the tokens of one pass (524,287 at
/// `D` 4096).
pub(super) fn fused_state_eligible(state: &MlxArray) -> bool {
    use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32};
    let shape = mlxcel_core::array_shape(state);
    let fits = |b: i32, l: i32, d: i32| {
        let tokens = i64::from(b) * i64::from(l);
        tokens.saturating_mul(i64::from(d.max(256))) <= i64::from(i32::MAX)
    };
    shape.len() == 4
        && shape.iter().all(|&n| n > 0)
        && shape[2] == 4
        && shape[3] % 4 == 0
        && shape[3] >= 8
        && fits(shape[0], shape[1], shape[3])
        && [BFLOAT16, FLOAT16, FLOAT32].contains(&mlxcel_core::array_dtype(state))
        && mlxcel_core::hc_kernels_available()
}

/// Fold a sublayer output back into the widened residual:
/// `post[..., None] * x[:, :, None, :] + comb.T @ residual`, computed in f32
/// and cast back to `x`'s dtype.
///
/// Used by: DeepSeekV4, DeepSeekV4.1 (`deepseek_v41_dspark.rs`), Glm5Next
/// (`glm5_next.rs`)
pub(crate) fn hc_expand(
    x: &MlxArray,
    residual: &MlxArray,
    post: &MlxArray,
    comb: &MlxArray,
) -> UniquePtr<MlxArray> {
    if mlxcel_core::array_dtype(x) == mlxcel_core::array_dtype(residual)
        && fused_state_eligible(residual)
    {
        return mlxcel_core::hc_expand_fused(x, residual, post, comb)
            .expect("fused_state_eligible() checked the port, shapes and dtypes");
    }
    hc_expand_ops(x, residual, post, comb)
}

/// [`hc_expand`] as graph ops.
pub(super) fn hc_expand_ops(
    x: &MlxArray,
    residual: &MlxArray,
    post: &MlxArray,
    comb: &MlxArray,
) -> UniquePtr<MlxArray> {
    let x_dtype = mlxcel_core::array_dtype(x);
    let xf = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
    let xf = mlxcel_core::expand_dims(&xf, 2);
    let post_exp = mlxcel_core::expand_dims(post, -1);
    let y = mlxcel_core::multiply(&post_exp, &xf);
    let comb_t = mlxcel_core::transpose_axes(comb, &[0, 1, 3, 2]);
    let res_f = mlxcel_core::astype(residual, mlxcel_core::dtype::FLOAT32);
    let mixed = mlxcel_core::matmul(&comb_t, &res_f);
    let y = mlxcel_core::add(&y, &mixed);
    mlxcel_core::astype(&y, x_dtype)
}

/// Final collapse before `model.norm` / `lm_head` (`model.hc_head`).
pub(crate) struct HyperHead {
    /// `[hc, hc * hidden]` float32.
    fn_weight: UniquePtr<MlxArray>,
    /// `[hc]` float32.
    base: UniquePtr<MlxArray>,
    /// `[1]` float32.
    scale: UniquePtr<MlxArray>,
    hc_eps: f32,
    norm_eps: f32,
}

impl HyperHead {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        hidden_size: i32,
        hc_mult: i32,
        hc_eps: f32,
        norm_eps: f32,
    ) -> Result<Self, String> {
        Ok(Self {
            fn_weight: expect_shape(
                weights,
                &format!("{prefix}.fn"),
                &[hc_mult, hc_mult * hidden_size],
            )?,
            base: expect_shape(weights, &format!("{prefix}.base"), &[hc_mult])?,
            scale: expect_shape(weights, &format!("{prefix}.scale"), &[1])?,
            hc_eps,
            norm_eps,
        })
    }

    /// `x` is `[B, L, hc, D]`; returns `[B, L, D]` in `x`'s dtype.
    pub(crate) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l, h, d) = (shape[0], shape[1], shape[2], shape[3]);
        let x_dtype = mlxcel_core::array_dtype(x);

        let y = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let z = mlxcel_core::reshape(&y, &[b, l, h * d]);
        let z = mlxcel_core::fast_rms_norm_no_weight(&z, self.norm_eps);
        let fn_t = mlxcel_core::transpose(&self.fn_weight);
        let mixes = mlxcel_core::matmul(&z, &fn_t);

        let pre = mlxcel_core::sigmoid(&affine_gate(&mixes, &self.scale, &self.base));
        let eps = mlxcel_core::full_f32(&[1], self.hc_eps, mlxcel_core::dtype::FLOAT32);
        let pre = mlxcel_core::add(&pre, &eps);

        let pre_exp = mlxcel_core::expand_dims(&pre, -1);
        let weighted = mlxcel_core::multiply(&pre_exp, &y);
        let collapsed = mlxcel_core::sum_axis(&weighted, 2, false);
        mlxcel_core::astype(&collapsed, x_dtype)
    }
}
