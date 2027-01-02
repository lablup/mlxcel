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

//! Tanh-clamped squared-ReLU feed-forward and the shortcut latent MoE.
//!
//! ```text
//! ffn(x)    = w2(relu(c * tanh(w1(x) / c))^2)
//! moe(x, r) = up(norm(sum_e weight_e * expert_e(down(r)))) + shared(x)
//! score     = sigmoid(gate(r).f32)
//! experts   = top_k(score + bias), weight = score / sum(score[experts]) * routed_scale
//! ```
//!
//! The router bias moves which experts are chosen, never their weights.

use super::config::TextConfig;
use super::loader::Loader;
use super::residual::Norm;
use crate::models::switch_layers::{SwitchLinear, gather_sort, moe_weighted_sum, scatter_unsort};
use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::utils::slice_axis;
use mlxcel_core::{MlxArray, UniquePtr, array_dtype, array_shape, astype, dtype, reshape};

/// `relu(c * tanh(x / c))^2`. The clamped value rounds to the activation
/// dtype before it is squared, as both references do for the routed experts
/// and oMLX does everywhere.
pub(super) fn clamped_relu2(x: &MlxArray, clamp: f32) -> UniquePtr<MlxArray> {
    let dt = array_dtype(x);
    let wide = mlxcel_core::multiply_scalar(&astype(x, dtype::FLOAT32), 1.0 / clamp);
    let clamped = mlxcel_core::multiply_scalar(&mlxcel_core::tanh(&wide), clamp);
    mlxcel_core::square(&mlxcel_core::relu(&astype(&clamped, dt)))
}

pub(super) struct FeedForward {
    w1: UnifiedLinear,
    w2: UnifiedLinear,
    clamp: f32,
}

impl FeedForward {
    pub(super) fn load(l: &Loader<'_>, prefix: &str, inner: usize) -> Result<Self, String> {
        let hidden = l.text().hidden_size;
        Ok(Self {
            w1: l.linear(&format!("{prefix}.w1"), hidden, inner)?,
            w2: l.linear(&format!("{prefix}.w2"), inner, hidden)?,
            clamp: l.text().activation_tanh_clamp_scale,
        })
    }

    pub(super) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        self.w2
            .forward(&clamped_relu2(&self.w1.forward(x), self.clamp))
    }
}

/// Expert selection from float32 gate logits.
pub(super) struct Router {
    bias: Option<UniquePtr<MlxArray>>,
    bias_on_logits: bool,
    top_k: i32,
    scale: f32,
    normalize: bool,
}

impl Router {
    pub(super) fn new(c: &TextConfig, bias: Option<UniquePtr<MlxArray>>) -> Self {
        Self {
            bias,
            bias_on_logits: c.router_bias_space == "logit",
            top_k: c.num_experts_per_tok as i32,
            scale: c.routed_scaling_factor,
            normalize: c.norm_topk_prob,
        }
    }

    /// `(indices, weights)`, both `[rows, top_k]`, from `[rows, experts]`.
    pub(super) fn select(&self, logits: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let logits = astype(logits, dtype::FLOAT32);
        let scores = mlxcel_core::sigmoid(&logits);
        let base = if self.bias_on_logits {
            &logits
        } else {
            &scores
        };
        let keys = match &self.bias {
            Some(bias) => mlxcel_core::add(base, bias),
            None => mlxcel_core::copy(base),
        };
        let order = mlxcel_core::argpartition(&mlxcel_core::negative(&keys), self.top_k - 1, -1);
        let idx = slice_axis(&order, 1, 0, self.top_k);
        let mut weights = mlxcel_core::take_along_axis(&scores, &idx, -1);
        if self.normalize {
            let floor = mlxcel_core::full_f32(&[1], 1e-20, dtype::FLOAT32);
            let sum = mlxcel_core::maximum(&mlxcel_core::sum_axis(&weights, -1, true), &floor);
            weights = mlxcel_core::divide(&weights, &sum);
        }
        (idx, mlxcel_core::multiply_scalar(&weights, self.scale))
    }
}

pub(super) struct LatentMoe {
    gate: UnifiedLinear,
    router: Router,
    down: UnifiedLinear,
    norm: Norm,
    up: UnifiedLinear,
    w1: SwitchLinear,
    w2: SwitchLinear,
    shared: FeedForward,
    clamp: f32,
}

impl LatentMoe {
    pub(super) fn load(l: &Loader<'_>, prefix: &str) -> Result<Self, String> {
        let c = l.text();
        let (hidden, latent, inner) = (c.hidden_size, c.moe_latent_size, c.moe_intermediate_size);
        let bias = c
            .use_load_balancing_bias
            .then(|| l.vector_f32(&format!("{prefix}.router_biases"), c.n_routed_experts))
            .transpose()?;
        let experts = |leaf: &str, input: usize, out: usize| -> Result<SwitchLinear, String> {
            let p = format!("{prefix}.switch_mlp.{leaf}");
            let key = format!("{p}.weight");
            let shape = l
                .weights
                .get(&key)
                .map(|w| array_shape(w))
                .ok_or_else(|| format!("Missing weight: {key}"))?;
            if shape.get(..2) != Some(&[c.n_routed_experts as i32, out as i32][..]) {
                return Err(format!(
                    "{key}: expected [{} experts, {out} rows, ..], got {shape:?}",
                    c.n_routed_experts
                ));
            }
            let (group, bits, mode) = l.config.quant(&p)?;
            let plane = SwitchLinear::from_weights_with_mode(l.weights, &p, group, bits, &mode)?;
            plane.check_input_width(&p, input)?;
            Ok(plane)
        };
        Ok(Self {
            gate: l.linear(&format!("{prefix}.gate"), hidden, c.n_routed_experts)?,
            router: Router::new(c, bias),
            down: l.linear(&format!("{prefix}.routed_expert_down_proj"), hidden, latent)?,
            norm: Norm::load(l, &format!("{prefix}.routed_expert_norm"), latent)?,
            up: l.linear(&format!("{prefix}.routed_expert_up_proj"), latent, hidden)?,
            w1: experts("w1", latent, inner)?,
            w2: experts("w2", inner, latent)?,
            shared: FeedForward::load(
                l,
                &format!("{prefix}.shared_experts"),
                inner * c.n_shared_experts,
            )?,
            clamp: c.activation_tanh_clamp_scale,
        })
    }

    /// `x` feeds the shared expert, `routed` the router and its experts.
    pub(super) fn forward(&self, x: &MlxArray, routed: &MlxArray) -> UniquePtr<MlxArray> {
        let s = array_shape(routed);
        let rows = s[0] * s[1];
        let flat = reshape(routed, &[rows, s[2]]);
        let (idx, weights) = self.router.select(&self.gate.forward(&flat));
        let latent = self.down.forward(&flat);
        let out = self.experts(&latent, &idx);
        let out = moe_weighted_sum(&out, &weights, array_dtype(&latent));
        let out = self.up.forward(&self.norm.forward(&out));
        mlxcel_core::add(&reshape(&out, &s), &self.shared.forward(x))
    }

    /// `[rows, top_k, latent]` outputs of the chosen experts.
    fn experts(&self, x: &MlxArray, idx: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = array_shape(idx);
        let width = array_shape(x)[1];
        let x = reshape(x, &[shape[0], 1, 1, width]);
        let _rows = mlxcel_core::fp4_runtime::routed_rows(shape[0]);
        // Sorting makes each expert's rows contiguous for the sorted gather
        // kernels, as Nemotron-H's experts do.
        if shape[0] * shape[1] >= 64
            || self.w1.uses_grouped_mxfp4_w4a4()
            || self.w2.uses_grouped_mxfp4_w4a4()
        {
            let (x, sorted, inverse) = gather_sort(&x, idx);
            let sorted = astype(&sorted, dtype::UINT32);
            let h = clamped_relu2(&self.w1.forward(&x, &sorted, true), self.clamp);
            return scatter_unsort(&self.w2.forward(&h, &sorted, true), &inverse, &shape);
        }
        let h = clamped_relu2(&self.w1.forward(&x, idx, false), self.clamp);
        mlxcel_core::squeeze_axis(&self.w2.forward(&h, idx, false), -2)
    }
}
