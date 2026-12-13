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

//! A dense Qwen3.5-style hybrid stack over a complete sequence.
//!
//! Text encoders and diffusion transformers reuse the Qwen3.5 decoder layer
//! (gated attention every few layers, Gated Delta Net in between, SwiGLU MLP)
//! without decoding: there is no cache, no logits and one forward per input.
//! `Qwen35Model` is not that. It keeps the recurrent state in the activation
//! dtype, carries decode policies (caches, compiled decode, speculative
//! verify), and shifts norm weights in `sanitize_weights` under its own key
//! names. This tower keeps the recurrence in float32, takes norm weights as
//! stored offsets (`RMSNorm::from_offset`), and can run
//!
//! - causally ([`Qwen35SequenceTower::forward`] with no mask), or
//! - bidirectionally, with an attention mask and a scan order that reverses
//!   the odd Gated Delta Net layers.
//!
//! Used by: the ACE-Music DiT (its caption and lyrics encoders and its backbone)

use mlxcel_core::layers::RMSNorm;
use mlxcel_core::weights::{WeightMap, quantize_matrices_in_place};
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::gated_delta::sequence::{GatedDeltaSequence, GatedDeltaSequenceConfig};
use super::qwen3_5::Qwen35Config;
use super::qwen3_next::{MLP, Quantization, Qwen3NextAttention};

/// What a mixer (attention or Gated Delta Net) produced, handed to the hook of
/// [`Qwen35SequenceTower::forward`] before the residual add.
pub struct MixerOutput<'a> {
    pub layer: usize,
    /// `[B, T, hidden]`
    pub output: &'a MlxArray,
    /// `[B, T, heads, head_dim]` in input order: the normalized, rotated query
    /// of an attention layer, or the query of a Gated Delta Net layer as it
    /// leaves the convolution, before normalization.
    pub query: &'a MlxArray,
}

/// Replaces a mixer output, or returns `None` to keep it.
pub type MixerHook<'a> = dyn Fn(&MixerOutput<'_>) -> Option<UniquePtr<MlxArray>> + 'a;

enum Mixer {
    Attention(Qwen3NextAttention),
    GatedDelta(GatedDeltaSequence),
}

struct Layer {
    input_norm: RMSNorm,
    mixer: Mixer,
    post_norm: RMSNorm,
    mlp: MLP,
}

/// See the [module documentation](self).
pub struct Qwen35SequenceTower {
    layers: Vec<Layer>,
    final_norm: RMSNorm,
}

impl Qwen35SequenceTower {
    /// Build the stack from `<prefix>layers.<i>.*` and the final norm's weight,
    /// taking those tensors out of `weights`.
    ///
    /// Every norm weight except `linear_attn.norm.weight` is an offset from
    /// one. The set of tensors must be exactly the one `config` describes: a
    /// missing, unknown or misshapen tensor is an error naming it. With
    /// `quantization`, every projection is packed to that affine layout, one
    /// layer at a time, and its dense tensor is released.
    pub fn from_weights(
        weights: &mut WeightMap,
        prefix: &str,
        final_norm: &str,
        config: &Qwen35Config,
        quantization: Option<Quantization>,
    ) -> Result<Self, String> {
        check_supported(config)?;
        let mut config = config.clone();
        config.quantization = quantization;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let layer_prefix = format!("{prefix}layers.{index}.");
            let mut tensors = take_prefixed(weights, &layer_prefix);
            check_tensors(&tensors, &expected_tensors(&config, index), &layer_prefix)?;
            if let Some(q) = &config.quantization {
                quantize_matrices_in_place(&mut tensors, q.group_size, q.bits)
                    .map_err(|e| format!("{layer_prefix}*: {e}"))?;
            }
            layers.push(
                Layer::from_weights(&tensors, &config, index)
                    .map_err(|e| format!("{layer_prefix}*: {e}"))?,
            );
            evaluate(&tensors, &layer_prefix)?;
        }
        let extra = format!("{prefix}layers.");
        if let Some(name) = weights.keys().filter(|k| k.starts_with(&extra)).min() {
            return Err(format!(
                "unexpected tensor {name}: the stack has {} layers",
                config.num_hidden_layers
            ));
        }
        let norm = weights
            .remove(final_norm)
            .ok_or_else(|| format!("missing tensor {final_norm}"))?;
        check_tensor(final_norm, &norm, &[config.hidden_size as i64])?;
        Ok(Self {
            layers,
            final_norm: RMSNorm::from_offset(&norm, config.rms_norm_eps),
        })
    }

    /// Run the stack over embeddings `x`, `[B, T, hidden]`, and apply the final
    /// norm.
    ///
    /// - `attention`: SDPA mask of the attention layers. `None` is causal.
    /// - `odd_scan_order`: index array for the Gated Delta Net layers with an
    ///   odd index ([`super::gated_delta::sequence::prefix_reversal`]). `None`
    ///   runs every layer forwards.
    /// - `hook`: sees every mixer output before the residual add.
    pub fn forward(
        &self,
        x: &MlxArray,
        attention: Option<&MlxArray>,
        odd_scan_order: Option<&MlxArray>,
        hook: Option<&MixerHook<'_>>,
    ) -> UniquePtr<MlxArray> {
        let mut x = mlxcel_core::copy(x);
        for (index, layer) in self.layers.iter().enumerate() {
            let normed = layer.input_norm.forward(&x);
            let (mut output, query) = match &layer.mixer {
                Mixer::Attention(attn) => attn.forward_sequence(&normed, attention),
                Mixer::GatedDelta(gdn) => {
                    let order = odd_scan_order.filter(|_| index % 2 == 1);
                    let out = gdn.forward(&normed, order);
                    (out.output, out.query)
                }
            };
            if let Some(replaced) = hook.and_then(|hook| {
                hook(&MixerOutput {
                    layer: index,
                    output: &output,
                    query: &query,
                })
            }) {
                output = replaced;
            }
            x = mlxcel_core::add(&x, &output);
            x = mlxcel_core::add(&x, &layer.mlp.forward(&layer.post_norm.forward(&x)));
        }
        self.final_norm.forward(&x)
    }
}

impl Layer {
    fn from_weights(
        tensors: &WeightMap,
        config: &Qwen35Config,
        index: usize,
    ) -> Result<Self, String> {
        let next = config.to_qwen3next_config();
        let norm = |name: &str| {
            tensors
                .get(name)
                .map(|w| RMSNorm::from_offset(w, config.rms_norm_eps))
                .ok_or_else(|| format!("missing tensor {name}"))
        };
        let mixer = if config.is_linear_layer(index) {
            let geometry = GatedDeltaSequenceConfig {
                num_key_heads: config.linear_num_key_heads as i32,
                num_value_heads: config.linear_num_value_heads as i32,
                key_head_dim: config.linear_key_head_dim as i32,
                value_head_dim: config.linear_value_head_dim as i32,
                conv_kernel: config.linear_conv_kernel_dim as i32,
                norm_eps: config.rms_norm_eps,
                group_size: next.group_size(),
                bits: next.bits(),
            };
            Mixer::GatedDelta(GatedDeltaSequence::from_weights(
                tensors,
                geometry,
                "linear_attn",
            )?)
        } else {
            let mut attention = Qwen3NextAttention::from_weights(tensors, &next, "self_attn")?;
            attention.use_offset_qk_norms();
            Mixer::Attention(attention)
        };
        Ok(Self {
            input_norm: norm("input_layernorm.weight")?,
            mixer,
            post_norm: norm("post_attention_layernorm.weight")?,
            mlp: MLP::from_weights(tensors, &next, "mlp")?,
        })
    }
}

/// Refuse what this stack has no code for, instead of dropping it, and values
/// that would divide by zero or make MLX throw in the middle of a forward pass.
///
/// [`Qwen35SequenceTower::from_weights`] runs this itself. A caller that
/// derives other shapes from the config runs it first.
pub(crate) fn check_supported(config: &Qwen35Config) -> Result<(), String> {
    config.validate_supported().map_err(|e| e.to_string())?;
    if config.num_experts > 0 {
        return Err(format!(
            "a sequence tower is dense, but the config declares num_experts={}",
            config.num_experts
        ));
    }
    if config.attention_bias {
        return Err("a sequence tower has no attention_bias".to_string());
    }
    // Checked first: the derived head dim divides by it.
    if config.num_attention_heads == 0 {
        return Err("sequence tower config num_attention_heads=0 is out of range".to_string());
    }
    let next = config.to_qwen3next_config();
    let head_dim = next.head_dim;
    for (name, value) in [
        ("num_hidden_layers", config.num_hidden_layers),
        ("hidden_size", config.hidden_size),
        ("intermediate_size", config.intermediate_size),
        ("num_attention_heads", config.num_attention_heads),
        ("num_key_value_heads", config.num_key_value_heads),
        ("head_dim", head_dim),
        ("linear_num_key_heads", config.linear_num_key_heads),
        ("linear_num_value_heads", config.linear_num_value_heads),
        ("linear_key_head_dim", config.linear_key_head_dim),
        ("linear_value_head_dim", config.linear_value_head_dim),
        ("linear_conv_kernel_dim", config.linear_conv_kernel_dim),
        ("full_attention_interval", config.full_attention_interval),
    ] {
        // With the stored shapes, which are i32, the bound keeps every size
        // derived from these in i32.
        if value == 0 || value > 1 << 16 {
            return Err(format!(
                "sequence tower config {name}={value} is out of range"
            ));
        }
    }
    for (heads, kv, what) in [
        (
            config.num_attention_heads,
            config.num_key_value_heads,
            "num_attention_heads must be a multiple of num_key_value_heads",
        ),
        (
            config.linear_num_value_heads,
            config.linear_num_key_heads,
            "linear_num_value_heads must be a multiple of linear_num_key_heads",
        ),
    ] {
        if heads % kv != 0 {
            return Err(format!("{what}: {heads} and {kv}"));
        }
    }
    // `fast::rope` throws on these, through a bridge call that cannot return an
    // error.
    let rope_dims = config.rope_dims();
    if rope_dims < 2 || rope_dims % 2 != 0 || rope_dims as usize > head_dim {
        return Err(format!(
            "sequence tower config rotates {rope_dims} of {head_dim} head dimensions \
             (partial_rotary_factor); it must be a positive even number within the head"
        ));
    }
    let (theta, eps) = (next.rope_theta, config.rms_norm_eps);
    if !theta.is_finite() || theta <= 0.0 {
        return Err(format!(
            "sequence tower config rope_theta must be finite and positive, got {theta}"
        ));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(format!(
            "sequence tower config rms_norm_eps must be finite and not negative, got {eps}"
        ));
    }
    if config.yarn()?.is_some() {
        return Err("a sequence tower supports only the default RoPE, not yarn".to_string());
    }
    Ok(())
}

/// Every tensor of layer `index`, by name, with its stored shape.
fn expected_tensors(config: &Qwen35Config, index: usize) -> Vec<(String, Vec<i64>)> {
    let d = |value: usize| value as i64;
    let hidden = d(config.hidden_size);
    let ff = d(config.intermediate_size);
    let mut out: Vec<(&str, Vec<i64>)> = vec![
        ("input_layernorm.weight", vec![hidden]),
        ("post_attention_layernorm.weight", vec![hidden]),
        ("mlp.gate_proj.weight", vec![ff, hidden]),
        ("mlp.up_proj.weight", vec![ff, hidden]),
        ("mlp.down_proj.weight", vec![hidden, ff]),
    ];
    if config.is_linear_layer(index) {
        let heads = d(config.linear_num_value_heads);
        let keys = d(config.linear_num_key_heads) * d(config.linear_key_head_dim);
        let values = heads * d(config.linear_value_head_dim);
        let conv = 2 * keys + values;
        let kernel = d(config.linear_conv_kernel_dim);
        out.extend([
            ("linear_attn.in_proj_qkv.weight", vec![conv, hidden]),
            ("linear_attn.in_proj_z.weight", vec![values, hidden]),
            ("linear_attn.in_proj_b.weight", vec![heads, hidden]),
            ("linear_attn.in_proj_a.weight", vec![heads, hidden]),
            ("linear_attn.out_proj.weight", vec![hidden, values]),
            ("linear_attn.conv1d.weight", vec![conv, 1, kernel]),
            ("linear_attn.A_log", vec![heads]),
            ("linear_attn.dt_bias", vec![heads]),
            (
                "linear_attn.norm.weight",
                vec![d(config.linear_value_head_dim)],
            ),
        ]);
    } else {
        let head = d(config.to_qwen3next_config().head_dim);
        let heads = d(config.num_attention_heads) * head;
        let kv = d(config.num_key_value_heads) * head;
        out.extend([
            ("self_attn.q_proj.weight", vec![2 * heads, hidden]),
            ("self_attn.k_proj.weight", vec![kv, hidden]),
            ("self_attn.v_proj.weight", vec![kv, hidden]),
            ("self_attn.o_proj.weight", vec![hidden, heads]),
            ("self_attn.q_norm.weight", vec![head]),
            ("self_attn.k_norm.weight", vec![head]),
        ]);
    }
    out.into_iter()
        .map(|(name, shape)| (name.to_string(), shape))
        .collect()
}

fn check_tensors(
    tensors: &WeightMap,
    expected: &[(String, Vec<i64>)],
    prefix: &str,
) -> Result<(), String> {
    for (name, shape) in expected {
        let tensor = tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {prefix}{name}"))?;
        check_tensor(&format!("{prefix}{name}"), tensor, shape)?;
    }
    match tensors
        .keys()
        .filter(|key| !expected.iter().any(|(name, _)| name == *key))
        .min()
    {
        Some(name) => Err(format!("unexpected tensor {prefix}{name}")),
        None => Ok(()),
    }
}

/// Check shape and dtype. An integer or complex weight would reach MLX
/// operations that throw on it.
fn check_tensor(name: &str, tensor: &MlxArray, expected: &[i64]) -> Result<(), String> {
    let found: Vec<i64> = mlxcel_core::array_shape(tensor)
        .into_iter()
        .map(i64::from)
        .collect();
    if found != expected {
        return Err(format!(
            "tensor {name} has shape {found:?}, expected {expected:?}"
        ));
    }
    if !dtype::is_float(mlxcel_core::array_dtype(tensor)) {
        return Err(format!("tensor {name} is not floating point"));
    }
    Ok(())
}

/// Move every `<prefix><name>` out of `weights`, keyed by `<name>`.
fn take_prefixed(weights: &mut WeightMap, prefix: &str) -> WeightMap {
    let keys: Vec<String> = weights
        .keys()
        .filter(|key| key.starts_with(prefix))
        .cloned()
        .collect();
    keys.into_iter()
        .filter_map(|key| {
            let value = weights.remove(&key)?;
            Some((key[prefix.len()..].to_string(), value))
        })
        .collect()
}

/// Read a layer's tensors now, so the file pages and the dense sources of a
/// packed layer are released before the next layer loads. A read failure is an
/// error, where `eval_all` would end the process.
fn evaluate(tensors: &WeightMap, prefix: &str) -> Result<(), String> {
    tensors.iter().try_for_each(|(name, value)| {
        mlxcel_core::try_eval(value).map_err(|e| format!("failed to read {prefix}{name}: {e}"))
    })
}

#[cfg(test)]
#[path = "qwen3_5_sequence_tower_tests.rs"]
pub(crate) mod tests;
