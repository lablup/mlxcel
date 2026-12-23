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

//! RecurrentGemma (Griffin) `config.json` parsing and checkpoint cross-check
//! (epic #564, issue #3356).
//!
//! RecurrentGemma interleaves RG-LRU recurrent blocks with local sliding-window
//! attention (`block_types`, default `recurrent, recurrent, attention`). Every
//! block ends in the same gated GELU MLP, so the layer schedule carries only the
//! token mixer. The RG-LRU mixer is a diagonal recurrence (`N = 1`) over
//! `lru_width` channels; its parameters live here, and the emitter is
//! [`ssm_rglru`](super::ssm_rglru).

use super::config::{Config, NormStyle, QuantConfig, RopeScaling, WeightScheme, check_layer_count};
use super::config_bounds::check_attention_dims;
use super::recurrent_config::MixerKind;

/// The RG-LRU mixer parameters of a RecurrentGemma config.
///
/// The recurrence is diagonal: one f32 state per `lru_width` channel. The input
/// and recurrent gates are block-diagonal, one `block_width x block_width`
/// matrix per LRU head (`block_width = lru_width / n_heads`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RgLruConfig {
    /// Channels of the RG-LRU state and of `linear_x` / `linear_y` / `linear_out`.
    pub lru_width: usize,
    /// LRU heads (`num_attention_heads`); the gate matmuls are per head.
    pub n_heads: usize,
    /// Depthwise causal conv width (`conv1d_width`).
    pub conv_kernel: usize,
    /// Prefill scan chunk length (bounded operand size, like the SSM scan).
    pub chunk_size: usize,
}

impl RgLruConfig {
    /// Channels per LRU head.
    #[must_use]
    pub fn block_width(&self) -> usize {
        self.lru_width / self.n_heads
    }

    /// Reject shapes that would divide by zero or overflow the gate matmul.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.lru_width == 0 || self.n_heads == 0 || self.conv_kernel < 2 {
            return Err(format!(
                "recurrent_gemma requires positive lru_width and num_attention_heads and \
                 conv1d_width >= 2, got lru_width={}, num_attention_heads={}, conv1d_width={}",
                self.lru_width, self.n_heads, self.conv_kernel
            ));
        }
        if !self.lru_width.is_multiple_of(self.n_heads) {
            return Err(format!(
                "recurrent_gemma lru_width {} is not a multiple of num_attention_heads {}",
                self.lru_width, self.n_heads
            ));
        }
        self.block_width()
            .checked_mul(self.block_width())
            .and_then(|w| w.checked_mul(self.n_heads))
            .ok_or_else(|| "recurrent_gemma gate weight size overflows usize".to_string())?;
        Ok(())
    }
}

/// The default `block_types` cycle when the checkpoint omits it.
const DEFAULT_BLOCK_TYPES: [&str; 3] = ["recurrent", "recurrent", "attention"];

/// Map HF's `block_types` names onto the emitter's mixer schedule.
fn mixer_schedule(v: &serde_json::Value, n_layers: usize) -> Result<Vec<MixerKind>, String> {
    // HF writes `block_types`; a few conversions keep the underscore-prefixed
    // `_block_types` the released checkpoint carries. Both are the same cycle.
    let raw = v
        .get("block_types")
        .or_else(|| v.get("_block_types"))
        .and_then(serde_json::Value::as_array);
    let names: Vec<&str> = match raw {
        Some(items) => items
            .iter()
            .map(|item| {
                item.as_str().ok_or_else(|| {
                    "recurrent_gemma block_types must be an array of strings".to_string()
                })
            })
            .collect::<Result<_, _>>()?,
        None => DEFAULT_BLOCK_TYPES.to_vec(),
    };
    if names.is_empty() {
        return Err("recurrent_gemma block_types must not be empty".into());
    }
    let mut schedule = Vec::with_capacity(n_layers);
    for li in 0..n_layers {
        let name = names[li % names.len()];
        schedule.push(match name {
            "recurrent" => MixerKind::RgLru,
            "attention" => MixerKind::Attention,
            other => {
                return Err(format!(
                    "recurrent_gemma block_types entry {other:?} is not supported \
                     (only \"recurrent\" and \"attention\")"
                ));
            }
        });
    }
    Ok(schedule)
}

/// Build the [`Config`] of an HF `RecurrentGemmaForCausalLM`
/// (`model_type = "recurrent_gemma"`).
pub(super) fn recurrent_gemma_from_json(
    v: &serde_json::Value,
    quantization: Option<QuantConfig>,
) -> Result<Config, String> {
    // transformers 5 nests the base under `rope_parameters`, which wins (#4245).
    let mut lifted = v.clone();
    mlxcel_core::rope_parameters::lift_rope_parameters(&mut lifted);
    let v = &lifted;
    let get = |key: &str| v.get(key).filter(|value| !value.is_null());
    let usize_key = |keys: &[&str]| -> Result<usize, String> {
        keys.iter()
            .find_map(|key| get(key))
            .ok_or_else(|| format!("recurrent_gemma config.json missing integer among {keys:?}"))?
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| {
                format!("recurrent_gemma config.json {keys:?} must be a non-negative integer")
            })
    };
    let usize_or = |keys: &[&str], default: usize| -> Result<usize, String> {
        match keys.iter().find_map(|key| get(key)) {
            None => Ok(default),
            Some(_) => usize_key(keys),
        }
    };
    let f32_key = |keys: &[&str]| -> Result<f32, String> {
        keys.iter()
            .find_map(|key| get(key))
            .ok_or_else(|| format!("recurrent_gemma config.json missing number among {keys:?}"))?
            .as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| format!("recurrent_gemma config.json {keys:?} must be a number"))
    };
    let f32_or = |keys: &[&str], default: f32| -> Result<f32, String> {
        match keys.iter().find_map(|key| get(key)) {
            None => Ok(default),
            Some(_) => f32_key(keys),
        }
    };
    let bool_or = |key: &str, default: bool| -> Result<bool, String> {
        match get(key) {
            None => Ok(default),
            Some(value) => value
                .as_bool()
                .ok_or_else(|| format!("recurrent_gemma config.json `{key}` must be a boolean")),
        }
    };
    let f64_or = |keys: &[&str], default: f64| -> Result<f64, String> {
        match keys.iter().find_map(|key| get(key)) {
            None => Ok(default),
            Some(value) => value
                .as_f64()
                .ok_or_else(|| format!("recurrent_gemma config.json {keys:?} must be a number")),
        }
    };

    if quantization.is_some() {
        return Err(
            "recurrent_gemma is not supported on the OpenXLA backend with quantization yet".into(),
        );
    }
    // HF (transformers 5.x) always applies the sqrt(hidden) embedding scale, even
    // though the released checkpoint keeps `embeddings_scale_by_sqrt_dim`. The
    // model's forward pass does not branch on the flag.
    if let Some(flag) = get("embeddings_scale_by_sqrt_dim") {
        flag.as_bool().ok_or_else(|| {
            "recurrent_gemma config.json `embeddings_scale_by_sqrt_dim` must be a boolean"
                .to_string()
        })?;
    }
    if let Some(act) = get("hidden_activation")
        && act.as_str() != Some("gelu_pytorch_tanh")
    {
        return Err(format!(
            "recurrent_gemma hidden_activation {act} is not supported \
             (the MLP and the RG-LRU y-branch are gelu_pytorch_tanh)"
        ));
    }
    let hidden = usize_key(&["hidden_size"])?;
    let n_layers = check_layer_count(usize_key(&["num_hidden_layers"])?)?;
    let vocab = usize_key(&["vocab_size"])?;
    let n_q = usize_key(&["num_attention_heads"])?;
    let n_kv = usize_or(&["num_key_value_heads"], n_q)?;
    let lru_width = usize_or(&["lru_width"], hidden)?;
    let conv_kernel = usize_or(&["conv1d_width"], 4)?;
    let window = usize_or(&["attention_window_size"], 2048)?;
    let intermediate_full = usize_key(&["intermediate_size"])?;
    // HF builds `RecurrentGemmaMlp` with `intermediate_size = config.intermediate_size // 2`;
    // fold that halving into the emitter's `inter` so the shared MLP path sizes
    // the gate/up/down projections correctly.
    let inter = intermediate_full / 2;
    for (name, value) in [
        ("hidden_size", hidden),
        ("num_hidden_layers", n_layers),
        ("vocab_size", vocab),
        ("num_attention_heads", n_q),
        ("lru_width", lru_width),
        ("intermediate_size", intermediate_full),
    ] {
        if value == 0 {
            return Err(format!(
                "recurrent_gemma config.json `{name}` must be positive"
            ));
        }
    }
    if n_q == 0 || !hidden.is_multiple_of(n_q) {
        return Err(format!(
            "recurrent_gemma hidden_size {hidden} is not a multiple of \
             num_attention_heads {n_q} (head_dim defaults to hidden_size / heads)"
        ));
    }
    // HF overrides any stored `head_dim` with `hidden_size // num_attention_heads`.
    let head_dim = hidden / n_q;
    check_attention_dims("recurrent_gemma", n_q, n_kv, head_dim)?;
    let norm_eps = f32_or(&["rms_norm_eps"], 1e-6)?;
    if !norm_eps.is_finite() || norm_eps <= 0.0 {
        return Err(format!(
            "recurrent_gemma rms_norm_eps {norm_eps} must be finite and positive"
        ));
    }
    let rope_theta = f64_or(&["rope_theta"], 10000.0)?;
    let logits_soft_cap = f32_or(&["logits_soft_cap"], 30.0)?;
    if !logits_soft_cap.is_finite() || logits_soft_cap <= 0.0 {
        return Err(format!(
            "recurrent_gemma logits_soft_cap {logits_soft_cap} must be finite and positive"
        ));
    }
    // Partial RoPE: HF rotates the first `int(head_dim * partial_rotary_factor)`
    // of each head and passes the rest through.
    let partial = f32_or(&["partial_rotary_factor"], 0.5)?;
    if !(0.0..=1.0).contains(&partial) {
        return Err(format!(
            "recurrent_gemma partial_rotary_factor {partial} must be within [0, 1]"
        ));
    }
    let rotary_dim = (head_dim as f64 * partial as f64) as usize;
    if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) || rotary_dim < 2 {
        return Err(format!(
            "recurrent_gemma partial rotary width {rotary_dim} (head_dim {head_dim}, factor \
             {partial}) must be a positive even number no larger than head_dim"
        ));
    }
    if window == 0 {
        return Err("recurrent_gemma attention_window_size must be positive".into());
    }
    mlxcel_core::cache::cache_window("RecurrentGemma", window, n_layers > 0)?;
    let rglru = RgLruConfig {
        lru_width,
        n_heads: n_q,
        conv_kernel,
        chunk_size: super::config::SSM_DEFAULT_CHUNK_SIZE,
    };
    rglru.validate()?;

    let layer_mixers = mixer_schedule(v, n_layers)?;

    Ok(Config {
        context_capacity: crate::DEFAULT_CONTEXT_CAPACITY,
        hidden,
        inter,
        n_layers,
        n_q,
        n_kv,
        head_dim,
        eps: norm_eps,
        rope_theta,
        vocab,
        rope: RopeScaling::Plain,
        // HF RecurrentGemmaConfig defaults to a tied head and the released
        // checkpoint ships no `lm_head.weight`.
        tie_word_embeddings: bool_or("tie_word_embeddings", true)?,
        quantization,
        // Gemma-family norm: `(1 + weight)` over the RMS, and the sqrt(hidden)
        // embedding scale. The block is a plain sequential pre-norm pair.
        embed_scale: true,
        norm_one_plus: true,
        mlp_geglu: true,
        norm_style: NormStyle::Plain,
        qkv_bias: bool_or("attention_bias", false)?,
        attn_o_bias: true,
        mlp_bias: true,
        rotary_dim: Some(rotary_dim),
        final_logit_softcap: Some(logits_soft_cap),
        // Every attention block uses the same local window; the emitter asks
        // `Config::is_sliding_layer`, which marks every attention layer local.
        sliding_window: Some(window),
        weight_scheme: WeightScheme::RecurrentGemma,
        rglru: Some(rglru),
        layer_attn_table: None,
        value_norm: false,
        layer_scalar: false,
        per_layer_input: None,
        layer_mlp_widths: None,
        layer_mixers,
        ..Config::llama_3_2_1b()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY: &str = include_str!("../../assets/recurrent_gemma/config.json");

    fn tiny() -> Config {
        Config::from_json_str(TINY).expect("tiny recurrent_gemma parses")
    }

    #[test]
    fn schedule_and_state_abi() {
        let c = tiny();
        use MixerKind::{Attention, RgLru};
        assert_eq!(c.layer_mixers, [RgLru, Attention, RgLru, Attention]);
        assert_eq!(c.attn_layer_count(), 2);
        assert_eq!(c.attn_layer_index(1), Some(0));
        assert_eq!(c.attn_layer_index(3), Some(1));
        assert_eq!(c.attn_layer_index(0), None);
        assert_eq!(c.state_layer_index(0), Some(0));
        assert_eq!(c.state_layer_index(2), Some(1));
        assert!(c.has_kv_cache() && c.has_recurrent_state() && c.pins_f32_precision());
        assert!(
            (0..4).all(|li| c.layer_has_ffn(li)),
            "every block has an MLP"
        );
        let rg = c.rglru.as_ref().unwrap();
        assert_eq!((rg.lru_width, rg.n_heads, rg.conv_kernel), (16, 2, 4));
        assert_eq!(rg.block_width(), 8);
        assert_eq!(
            c.state_tensors()[0].dims,
            [2, 16, 1],
            "rglru_h [L, lru_width, 1]"
        );
        assert_eq!(
            c.state_tensors()[1].dims,
            [2, 3, 16],
            "rglru_conv [L, K-1, lru_width]"
        );
        assert_eq!(c.sliding_window, Some(4));
        assert!(c.is_sliding_layer(1) && c.is_sliding_layer(3));
        assert!(!c.is_sliding_layer(0) && !c.is_sliding_layer(2));
        assert_eq!(c.rotary_width(), 4, "head_dim / 2");
        assert_eq!(c.inter, 8, "intermediate_size // 2");
    }

    #[test]
    fn recurrent_gemma_weight_order_is_lock_step() {
        let c = tiny();
        let names = crate::weight_names::weight_names(&c);
        let mut want = vec![
            "model.embed_tokens.weight".to_string(),
            "model.final_norm.weight".to_string(),
        ];
        let p = |li: usize, s: &str| format!("model.layers.{li}.{s}");
        for li in 0..4 {
            want.extend([
                p(li, "mlp_block.down_proj.weight"),
                p(li, "mlp_block.gate_proj.weight"),
                p(li, "temporal_pre_norm.weight"),
                p(li, "channel_pre_norm.weight"),
                p(li, "mlp_block.up_proj.weight"),
            ]);
            if li % 2 == 1 {
                for s in [
                    "temporal_block.k_proj.weight",
                    "temporal_block.o_proj.weight",
                    "temporal_block.q_proj.weight",
                    "temporal_block.v_proj.weight",
                ] {
                    want.push(p(li, s));
                }
                want.push(p(li, "temporal_block.o_proj.bias"));
            }
            want.extend([
                p(li, "mlp_block.down_proj.bias"),
                p(li, "mlp_block.gate_proj.bias"),
                p(li, "mlp_block.up_proj.bias"),
            ]);
            if li % 2 == 1 {
                continue;
            }
            for s in [
                "temporal_block.linear_y.weight",
                "temporal_block.linear_y.bias",
                "temporal_block.linear_x.weight",
                "temporal_block.linear_x.bias",
                "temporal_block.conv_1d.weight",
                "temporal_block.conv_1d.bias",
                "temporal_block.linear_out.weight",
                "temporal_block.linear_out.bias",
                "temporal_block.rg_lru.input_gate_weight",
                "temporal_block.rg_lru.input_gate_bias",
                "temporal_block.rg_lru.recurrent_gate_weight",
                "temporal_block.rg_lru.recurrent_gate_bias",
                "temporal_block.rg_lru.recurrent_param",
            ] {
                want.push(p(li, s));
            }
        }
        assert_eq!(names, want);
    }

    #[test]
    fn rejects_unsupported_variants() {
        let with = |key: &str, value: serde_json::Value| {
            let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
            v[key] = value;
            Config::from_json_str(&v.to_string())
        };
        assert!(with("hidden_activation", serde_json::json!("silu")).is_err());
        assert!(with("conv1d_width", serde_json::json!(1)).is_err());
        assert!(with("num_attention_heads", serde_json::json!(0)).is_err());
        assert!(
            with("lru_width", serde_json::json!(15)).is_err(),
            "not divisible"
        );
        assert!(with("attention_window_size", serde_json::json!(0)).is_err());
        assert!(with("block_types", serde_json::json!(["mamba2"])).is_err());
        assert!(with("partial_rotary_factor", serde_json::json!(2.0)).is_err());
        assert!(
            with(
                "quantization",
                serde_json::json!({"bits": 4, "group_size": 64})
            )
            .is_err()
        );
    }

    #[test]
    fn accepts_the_underscore_block_types_spelling() {
        let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
        let blocks = v.get("block_types").cloned();
        v.as_object_mut().unwrap().remove("block_types");
        if let Some(blocks) = blocks {
            v["_block_types"] = blocks;
        }
        let c = Config::from_json_str(&v.to_string()).expect("underscore spelling parses");
        assert_eq!(c.layer_mixers[1], MixerKind::Attention);
    }
}
