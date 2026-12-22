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

//! gpt-oss model facts shared by the MLX model and the OpenXLA emitter
//! (issue #4198).
//!
//! gpt-oss differs from a plain softmax-routed MoE decoder in three places,
//! and both backends read those facts here:
//!
//! - **Clamped SwiGLU experts.** Each expert computes
//!   `down((clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g))` with
//!   `g = min(gate, limit)`, where `limit` is `config.json` `swiglu_limit`
//!   ([`DEFAULT_SWIGLU_LIMIT`] when absent) and `alpha` is the fixed
//!   [`SWIGLU_ALPHA`]. Every expert projection and the router carry a bias.
//! - **Attention sinks.** Each attention layer has a learned per-head logit
//!   (`self_attn.sinks`) that joins the softmax denominator and is dropped
//!   before the value product.
//! - **Alternating attention.** `layer_types` names each layer
//!   `sliding_attention` or `full_attention`; a config without the list
//!   alternates, sliding first ([`layer_types`]).
//!
//! The MLX conversion keeps the experts as stacked `[experts, out, in]`
//! banks under `mlp.experts.{gate,up,down}_proj` (the Hugging Face fused,
//! interleaved `gate_up_proj` is split at conversion), and the router under
//! `mlp.router`.

/// The sigmoid slope of the clamped SwiGLU (`alpha` in the reference
/// implementation). It is not a config field.
pub const SWIGLU_ALPHA: f32 = 1.702;

/// The clamp bound when `config.json` omits `swiglu_limit`.
pub const DEFAULT_SWIGLU_LIMIT: f32 = 7.0;

/// The per-head attention sink logits under a layer's prefix.
pub const SINKS: &str = "self_attn.sinks";

/// The router stem under the layer's `mlp` prefix (`router.weight`,
/// `router.bias`).
pub const ROUTER: &str = "router";

/// The stacked expert bank stem under the layer's `mlp` prefix.
pub const EXPERTS: &str = "experts";

/// The `layer_types` name of a sliding-window attention layer.
pub const SLIDING_ATTENTION: &str = "sliding_attention";

/// The `layer_types` name of a full-attention layer.
pub const FULL_ATTENTION: &str = "full_attention";

/// The attention kind of one gpt-oss layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKind {
    /// Attends to the last `sliding_window` keys only.
    Sliding,
    /// Attends to the whole context.
    Full,
}

/// The default schedule the reference implementation assumes when a config
/// declares no `layer_types`: even layers sliding, odd layers full.
pub fn default_layer_types(n_layers: usize) -> Vec<AttentionKind> {
    (0..n_layers)
        .map(|i| {
            if i % 2 == 0 {
                AttentionKind::Sliding
            } else {
                AttentionKind::Full
            }
        })
        .collect()
}

/// The attention kind of every layer: the declared `layer_types` when
/// present, otherwise the alternating default (even layers sliding, odd
/// layers full), which is what the reference implementation assumes.
///
/// # Errors
/// When the declared list does not have `n_layers` entries, or names a kind
/// other than [`SLIDING_ATTENTION`] or [`FULL_ATTENTION`].
pub fn layer_types<S: AsRef<str>>(
    declared: Option<&[S]>,
    n_layers: usize,
) -> Result<Vec<AttentionKind>, String> {
    let Some(declared) = declared else {
        return Ok(default_layer_types(n_layers));
    };
    if declared.len() != n_layers {
        return Err(format!(
            "gpt-oss layer_types has {} entries for {n_layers} layers",
            declared.len()
        ));
    }
    declared
        .iter()
        .enumerate()
        .map(|(i, kind)| match kind.as_ref() {
            SLIDING_ATTENTION => Ok(AttentionKind::Sliding),
            FULL_ATTENTION => Ok(AttentionKind::Full),
            other => Err(format!(
                "gpt-oss layer_types[{i}] = {other:?} is neither {SLIDING_ATTENTION:?} nor \
                 {FULL_ATTENTION:?}"
            )),
        })
        .collect()
}

/// The `layer_types` names for [`layer_types`]' kinds, in order.
#[must_use]
pub fn layer_type_names(kinds: &[AttentionKind]) -> Vec<String> {
    kinds
        .iter()
        .map(|kind| match kind {
            AttentionKind::Sliding => SLIDING_ATTENTION.to_string(),
            AttentionKind::Full => FULL_ATTENTION.to_string(),
        })
        .collect()
}

/// The clamped SwiGLU on one scalar pair, in the reference operation order:
/// `g = min(gate, limit)`, `u = clamp(up, -limit, limit)`, then
/// `(g * sigmoid(alpha * g)) * (u + 1)`. The backends emit the same sequence
/// on tensors; this is the hand-checkable form their tests compare against.
#[must_use]
pub fn clamped_swiglu(gate: f32, up: f32, limit: f32, alpha: f32) -> f32 {
    let g = gate.min(limit);
    let u = up.max(-limit).min(limit);
    let sig = 1.0 / (1.0 + (-(alpha * g)).exp());
    (g * sig) * (u + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_layer_types_alternate_sliding_first() {
        let kinds = layer_types::<&str>(None, 4).unwrap();
        assert_eq!(
            kinds,
            [
                AttentionKind::Sliding,
                AttentionKind::Full,
                AttentionKind::Sliding,
                AttentionKind::Full
            ]
        );
        assert_eq!(
            layer_type_names(&kinds),
            [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention"
            ]
        );
    }

    #[test]
    fn declared_layer_types_are_read_and_checked() {
        let declared = ["full_attention", "sliding_attention"];
        assert_eq!(
            layer_types(Some(&declared[..]), 2).unwrap(),
            [AttentionKind::Full, AttentionKind::Sliding]
        );
        let err = layer_types(Some(&declared[..]), 3).unwrap_err();
        assert!(err.contains("2 entries for 3 layers"), "{err}");
        let err = layer_types(Some(&["chunked_attention"][..]), 1).unwrap_err();
        assert!(err.contains("chunked_attention"), "{err}");
    }

    /// Hand-computed values: inside the clamp the activation is the plain
    /// `g * sigmoid(1.702 g) * (u + 1)`; past it the gate saturates at the
    /// limit from above only and `up` saturates on both sides.
    #[test]
    fn clamped_swiglu_matches_hand_values() {
        let limit = DEFAULT_SWIGLU_LIMIT;
        let alpha = SWIGLU_ALPHA;
        // gate 1, up 0.5: 1 * sigmoid(1.702) * 1.5.
        let expected = 1.5 / (1.0 + (-1.702f32).exp());
        assert!((clamped_swiglu(1.0, 0.5, limit, alpha) - expected).abs() < 1e-6);
        assert!((expected - 1.268_69).abs() < 1e-4, "{expected}");
        // gate 10 clamps to 7; up 9 clamps to 7: 7 * sigmoid(11.914) * 8.
        let hi = clamped_swiglu(10.0, 9.0, limit, alpha);
        let expected = 56.0 / (1.0 + (-11.914f32).exp());
        assert!((hi - expected).abs() < 1e-4, "{hi}");
        // A very negative gate is not clamped (min only): the output is ~0.
        assert!(clamped_swiglu(-20.0, 1.0, limit, alpha).abs() < 1e-12);
        // up -9 clamps to -7: the (u + 1) factor is -6.
        let neg = clamped_swiglu(1.0, -9.0, limit, alpha);
        let expected = -6.0 / (1.0 + (-1.702f32).exp());
        assert!((neg - expected).abs() < 1e-6, "{neg}");
    }
}
