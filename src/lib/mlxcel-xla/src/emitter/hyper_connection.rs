// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Qwen4 low-rank gated residual streams (#4277). All transforms are local
//! to a token: the same graph works for prefill and a single step, with no
//! carried state other than the caller's residual.

use super::builder::{Builder, Ty, Val};
use super::model::{grouped_rms_norm, render_signature, take_arg};
use super::ssm::{scale, sigmoid, silu};

/// Weights shared by a residual split and the final mixer. The latter has
/// no block injection projection. Matrices are in checkpoint [out, in] order.
pub(super) struct HyperConnection {
    pub streams: usize,
    pub hidden: usize,
    pub epsilon: f32,
    pub norm_scale: Val,
    pub down: Val,
    pub up: Val,
}

impl HyperConnection {
    fn norm(&self, b: &mut Builder, hyper: &Val) -> Val {
        grouped_rms_norm(
            b,
            hyper,
            &self.norm_scale,
            self.streams,
            self.hidden,
            self.epsilon,
        )
    }

    /// Mean over streams, not features. The gate sees the whole n*H row.
    fn mix(&self, b: &mut Builder, normed: &Val) -> Val {
        let inv_n = 1.0 / self.streams as f32;
        let down = b.linear_last(normed, &self.down);
        let y = scale(b, &down, inv_n);
        let act = silu(b, &y);
        let projected = b.linear_last(&act, &self.up);
        let gates = sigmoid(b, &projected);
        let gated = b.multiply(&gates, normed);
        let mut shape = normed.ty.shape.clone();
        shape.pop();
        let stream_axis = shape.len();
        shape.extend([self.streams, self.hidden]);
        let streams = b.reshape(&gated, shape);
        let zero = b.const_f32(0.0);
        let sum = b.reduce_add(&streams, stream_axis, &zero);
        scale(b, &sum, inv_n)
    }

    /// [.., n*H] -> branch input [.., H] and injection weights [.., n].
    pub(super) fn split(&self, b: &mut Builder, hyper: &Val, inject: &Val) -> (Val, Val) {
        let normed = self.norm(b, hyper);
        let mixed = self.mix(b, &normed);
        let logits = b.linear_last(&normed, inject);
        let logits = scale(b, &logits, 1.0 / self.streams as f32);
        let gates = sigmoid(b, &logits);
        (mixed, scale(b, &gates, 2.0))
    }

    /// Add the gated branch to the original (not normalized) residual.
    pub(super) fn inject(&self, b: &mut Builder, hyper: &Val, branch: &Val, weights: &Val) -> Val {
        let mut shape = hyper.ty.shape.clone();
        assert_eq!(shape.pop(), Some(self.streams * self.hidden));
        let axis = shape.len();
        shape.extend([self.streams, self.hidden]);
        let branch_axes: Vec<_> = (0..axis).chain([axis + 1]).collect();
        let weight_axes: Vec<_> = (0..=axis).collect();
        let branch = b.broadcast(branch, &branch_axes, shape.clone());
        let weights = b.broadcast(weights, &weight_axes, shape);
        let update = b.multiply(&branch, &weights);
        let flat = b.reshape(&update, hyper.ty.shape.clone());
        b.add(hyper, &flat)
    }

    pub(super) fn collapse(&self, b: &mut Builder, hyper: &Val) -> Val {
        let normed = self.norm(b, hyper);
        self.mix(b, &normed)
    }
}

#[derive(Debug, serde::Deserialize)]
pub(crate) struct HyperConfig {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub rms_norm_eps: f32,
}

pub(crate) struct HyperProbe {
    pub mlir: String,
    pub weights: Vec<(String, Vec<usize>)>,
    pub inputs: Vec<(String, Vec<usize>)>,
    pub outputs: Vec<(&'static str, Vec<usize>)>,
}

/// One module, with separate inputs for the norm and residual fixtures.
/// Keep the host bindings in the same order as the StableHLO signature.
pub(crate) fn emit_hyper_probe(
    c: &HyperConfig,
    batch: usize,
    len: usize,
    norm_shape: [usize; 3],
    group_width: usize,
) -> HyperProbe {
    let (n, h, rank) = (c.hc_count, c.hidden_size, c.hc_lowrank);
    let width = n * h;
    let mut decls = Vec::new();
    let mut idx = 0;
    let mut args = Vec::new();
    let mut arg = |name: &str, shape: Vec<usize>| {
        args.push((name.to_string(), shape.clone()));
        take_arg(&mut decls, &mut idx, Ty::f32(shape), name.to_string())
    };
    let mut connection = |prefix: &str| HyperConnection {
        streams: n,
        hidden: h,
        epsilon: c.rms_norm_eps,
        norm_scale: arg(&format!("{prefix}.hc_norm.weight"), vec![width]),
        down: arg(
            &format!("{prefix}.input_mix_weight_down.weight"),
            vec![rank, width],
        ),
        up: arg(
            &format!("{prefix}.input_mix_weight_up.weight"),
            vec![width, rank],
        ),
    };
    let residual = connection("residual");
    let mixer = connection("mixer");
    let projection = arg("residual.block_inject_weight.weight", vec![n, width]);
    let d = norm_shape[2];
    let plain_scale = arg("plain.weight", vec![d]);
    let grouped_scale = arg("grouped.weight", vec![d]);
    let hyper = arg("input.hyper", vec![batch, len, width]);
    let branch = arg("input.branch", vec![batch, len, h]);
    let x = arg("input.x", norm_shape.to_vec());
    let inputs = args.split_off(args.len() - 3);

    let mut b = Builder::new();
    let (mixed, gates) = residual.split(&mut b, &hyper, &projection);
    let output = residual.inject(&mut b, &hyper, &branch, &gates);
    let collapsed = mixer.collapse(&mut b, &hyper);
    let plain = grouped_rms_norm(&mut b, &x, &plain_scale, 1, d, c.rms_norm_eps);
    let grouped = grouped_rms_norm(
        &mut b,
        &x,
        &grouped_scale,
        d / group_width,
        group_width,
        c.rms_norm_eps,
    );
    let results = [
        ("mixed", mixed),
        ("inject", gates),
        ("output", output),
        ("mixer", collapsed),
        ("plain", plain),
        ("grouped", grouped),
    ];
    let types = results.each_ref().map(|(_, v)| v.ty.render()).join(", ");
    let values = results.each_ref().map(|(_, v)| v.name.as_str()).join(", ");
    let mlir = format!(
        "module @hyper_probe {{\n  func.func public @main({sig}) -> ({types}) {{\n{body}    return {values} : {types}\n  }}\n}}\n",
        sig = render_signature(&decls),
        body = b.body(),
    );
    HyperProbe {
        mlir,
        weights: args,
        inputs,
        outputs: results
            .into_iter()
            .map(|(name, v)| (name, v.ty.shape))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_uses_configured_width_and_reduces_only_streams_for_mix() {
        let config = HyperConfig {
            hidden_size: 7,
            hc_count: 3,
            hc_lowrank: 5,
            rms_norm_eps: 1e-6,
        };
        let probe = emit_hyper_probe(&config, 2, 1, [2, 1, 14], 7);
        assert_eq!(probe.inputs[0].1, [2, 1, 21]);
        assert_eq!(probe.outputs[0].1, [2, 1, 7]);
        assert_eq!(probe.outputs[1].1, [2, 1, 3]);
        assert_eq!(probe.outputs[2].1, [2, 1, 21]);
        assert_eq!(probe.outputs[3].1, [2, 1, 7]);
        assert_eq!(probe.mlir.matches("stablehlo.dot_general").count(), 5);
        assert_eq!(probe.mlir.matches("across dimensions = [2]").count(), 2);
        assert_eq!(probe.mlir.matches("across dimensions = [3]").count(), 4);
        assert!(probe.mlir.contains("tensor<2x1x3x7xf32>"));
        assert!(probe.mlir.contains("tensor<5x21xf32>"));
    }
}
