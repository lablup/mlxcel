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

//! RWKV7 `config.json` parsing and checkpoint cross-check (issue #3355).
//!
//! The reference is `src/models/rwkv7.rs`, which loads the fla-hub HF layout
//! (`model.layers.N.attn.x_r`): attention-free, with a WKV7 matrix state and a
//! token-shift state for both the time-mix and channel-mix blocks. The WKV head
//! count is `hidden_size / head_dim`; HF's `num_heads` field is a different
//! quantity (32 for the 0.1B checkpoint, whose head count is 12) and the
//! reference ignores it, so this reader does too.
//!
//! The checkpoint's norm tensors carry biases (`norm_bias: true`) that the MLX
//! eager reference never reads: every norm is the bias-free RMSNorm and the
//! per-head group norm is a LayerNorm with its own weight and bias. The emitter
//! follows the reference, so the `*.bias` norm tensors are unused.

use std::collections::HashMap;

use super::config::{Config, NormStyle, QuantConfig, RopeScaling, WeightScheme, check_layer_count};

/// The default prefill chunk of the chunked WKV7 scan. The scan composes matrix
/// transitions, so a large chunk trades compile size for `log2(chunk)` batched
/// [hd, hd] products; 32 keeps both bounded. Issue #3355 records the fallback
/// plan if the 5e-5 numeric target needs a smaller one.
pub(crate) const RWKV7_DEFAULT_CHUNK: usize = 32;

/// The fixed decay scale of the RWKV7 time-mix: `w = exp(-0.606531 * sigmoid(.)`
/// exactly as `src/models/rwkv7.rs` computes it (not a trainable parameter).
pub(crate) const RWKV7_DECAY_COEF: f32 = 0.606531;

/// The epsilon of the L2 normalization that produces the normalized key.
pub(crate) const RWKV7_L2_EPS: f32 = 1e-7;

/// The epsilon of the per-head group LayerNorm (`64e-5` in the reference).
pub(crate) const RWKV7_GROUP_NORM_EPS: f32 = 6.4e-4;

/// One RWKV7 model's mixer dimensions and scan chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rwkv7Config {
    /// WKV heads per layer: `hidden_size / head_dim`.
    pub n_heads: usize,
    pub head_dim: usize,
    /// Low-rank widths of the `w` / `a` / `v` / `g` LoRA-style projections.
    pub w_rank: usize,
    pub a_rank: usize,
    pub v_rank: usize,
    pub g_rank: usize,
    pub norm_eps: f32,
    /// Rows per prefill scan chunk (static, part of the artifact identity).
    pub chunk_size: usize,
}

/// Build the [`Config`] of an HF-format RWKV7 checkpoint (`model_type = "rwkv7"`).
///
/// Every layer is `MixerKind::Rwkv7`, so the config has no KV cache and threads
/// the three WKV7 state tensors instead (`Config::state_tensors`).
pub(super) fn from_json(
    v: &serde_json::Value,
    quantization: Option<QuantConfig>,
) -> Result<Config, String> {
    if let Some(quantization) = quantization {
        return Err(format!(
            "the OpenXLA RWKV7 emitter has no validated packed-weight path; this \
             checkpoint is affine-quantized ({}-bit, group {}). Use an unquantized \
             (bf16 / f16 / f32) export",
            quantization.bits, quantization.group_size
        ));
    }
    let usize_key = |key: &str| -> Result<usize, String> {
        v.get(key)
            .filter(|value| !value.is_null())
            .and_then(serde_json::Value::as_u64)
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| format!("rwkv7 config.json `{key}` must be a non-negative integer"))
    };
    let usize_or = |key: &str, default: usize| -> Result<usize, String> {
        match v.get(key).filter(|value| !value.is_null()) {
            None => Ok(default),
            Some(_) => usize_key(key),
        }
    };
    let f32_or = |key: &str, default: f32| -> Result<f32, String> {
        match v.get(key).filter(|value| !value.is_null()) {
            None => Ok(default),
            Some(value) => value
                .as_f64()
                .map(|x| x as f32)
                .ok_or_else(|| format!("rwkv7 config.json `{key}` must be a number")),
        }
    };
    let bool_or = |key: &str, default: bool| -> Result<bool, String> {
        match v.get(key).filter(|value| !value.is_null()) {
            None => Ok(default),
            Some(value) => value
                .as_bool()
                .ok_or_else(|| format!("rwkv7 config.json `{key}` must be a boolean")),
        }
    };

    // `sqrelu` is the reference's `relu(x)^2` channel-mix activation. Any other
    // activation would silently emit the wrong FFN.
    if let Some(act) = v.get("hidden_act").filter(|value| !value.is_null()) {
        let act = act
            .as_str()
            .ok_or_else(|| "rwkv7 config.json `hidden_act` must be a string".to_string())?;
        if !matches!(act, "sqrelu" | "relu2") {
            return Err(format!(
                "rwkv7 hidden_act {act} is not supported (the channel mix is relu^2)"
            ));
        }
    }

    let hidden = usize_key("hidden_size")?;
    let inter = usize_key("intermediate_size")?;
    let n_layers = check_layer_count(usize_key("num_hidden_layers")?)?;
    let vocab = usize_key("vocab_size")?;
    let head_dim = usize_key("head_dim")?;
    for (name, value) in [
        ("hidden_size", hidden),
        ("intermediate_size", inter),
        ("vocab_size", vocab),
        ("head_dim", head_dim),
    ] {
        if value == 0 {
            return Err(format!("rwkv7 config.json `{name}` must be positive"));
        }
    }
    if !hidden.is_multiple_of(head_dim) {
        return Err(format!(
            "rwkv7 hidden_size {hidden} is not a multiple of head_dim {head_dim}"
        ));
    }
    let n_heads = hidden / head_dim;

    // HF spells the decay projection's rank `decay_low_rank_dim`; the reference
    // reads the same key.
    let w_rank = usize_key("decay_low_rank_dim")?;
    let a_rank = usize_key("a_low_rank_dim")?;
    let v_rank = usize_key("v_low_rank_dim")?;
    let g_rank = usize_key("gate_low_rank_dim")?;
    for (name, value) in [
        ("decay_low_rank_dim", w_rank),
        ("a_low_rank_dim", a_rank),
        ("v_low_rank_dim", v_rank),
        ("gate_low_rank_dim", g_rank),
    ] {
        if value == 0 {
            return Err(format!("rwkv7 config.json `{name}` must be positive"));
        }
    }
    let norm_eps = f32_or("norm_eps", 1e-5)?;
    if !norm_eps.is_finite() || norm_eps <= 0.0 {
        return Err(format!(
            "rwkv7 norm_eps {norm_eps} must be finite and positive"
        ));
    }
    let chunk_size = usize_or("xla_chunk_size", RWKV7_DEFAULT_CHUNK)?;
    if chunk_size == 0 || !chunk_size.is_power_of_two() {
        return Err(format!(
            "rwkv7 xla_chunk_size {chunk_size} must be a positive power of two \
             (the chunked scan shifts by powers of two)"
        ));
    }

    Ok(Config {
        hidden,
        inter,
        n_layers,
        n_q: 0,
        n_kv: 0,
        head_dim,
        eps: norm_eps,
        rope_theta: 0.0,
        vocab,
        rope: RopeScaling::Plain,
        tie_word_embeddings: bool_or("tie_word_embeddings", true)?,
        quantization: None,
        norm_style: NormStyle::Plain,
        weight_scheme: WeightScheme::Rwkv7,
        rwkv7: Some(Rwkv7Config {
            n_heads,
            head_dim,
            w_rank,
            a_rank,
            v_rank,
            g_rank,
            norm_eps,
            chunk_size,
        }),
        layer_mixers: vec![super::recurrent_config::MixerKind::Rwkv7; n_layers],
        ..Config::llama_3_2_1b()
    })
}

/// Check every RWKV7 dim against the checkpoint's safetensors headers.
pub(super) fn validate_checkpoint(
    c: &Config,
    shapes: &HashMap<String, Vec<usize>>,
) -> Result<(), String> {
    let r = c
        .rwkv7
        .as_ref()
        .expect("an rwkv7 weight scheme implies a Rwkv7Config");
    let h = c.hidden;
    let (nh, hd) = (r.n_heads, r.head_dim);
    let shape = |name: &str| -> Result<&Vec<usize>, String> {
        shapes
            .get(name)
            .ok_or_else(|| format!("checkpoint has no tensor {name}"))
    };
    let vector = |name: &str, len: usize| -> Result<(), String> {
        let got = shape(name)?;
        if got.as_slice() == [len] {
            Ok(())
        } else {
            Err(format!(
                "checkpoint tensor {name} has shape {got:?}, config.json implies [{len}]"
            ))
        }
    };
    let exact = |name: &str, want: &[usize]| -> Result<(), String> {
        let got = shape(name)?;
        if got.as_slice() == want {
            Ok(())
        } else {
            Err(format!(
                "checkpoint tensor {name} has shape {got:?}, config.json implies {want:?}"
            ))
        }
    };
    let matrix = |name: &str, out: usize, in_: usize| -> Result<(), String> {
        let got = shape(name)?;
        if got.as_slice() == [out, in_] {
            Ok(())
        } else {
            Err(format!(
                "checkpoint tensor {name} has shape {got:?}, config.json implies [{out}, {in_}]"
            ))
        }
    };
    // The shift vectors are `[1, 1, hidden]` in the fla-hub export and
    // `[hidden]` in some conversions; both are the same row-major bytes and the
    // loader squeezes the rank-3 form (see `weights::weight_specs`).
    let shift_vector = |name: &str| -> Result<(), String> {
        match shape(name)?.as_slice() {
            [len] if *len == h => Ok(()),
            [1, 1, len] if *len == h => Ok(()),
            other => Err(format!(
                "checkpoint tensor {name} has shape {other:?}, config.json implies [1, 1, {h}]"
            )),
        }
    };

    matrix("model.embeddings.weight", c.vocab, h)?;
    vector("model.norm.weight", h)?;
    if !c.tie_word_embeddings {
        matrix("lm_head.weight", c.vocab, h)?;
    }
    for li in 0..c.n_layers {
        let p = format!("model.layers.{li}.");
        vector(&format!("{p}attn_norm.weight"), h)?;
        vector(&format!("{p}ffn_norm.weight"), h)?;
        if li == 0 {
            vector(&format!("{p}pre_norm.weight"), h)?;
        }
        let a = format!("{p}attn.");
        for name in ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"] {
            shift_vector(&format!("{a}{name}"))?;
        }
        vector(&format!("{a}k_k"), h)?;
        vector(&format!("{a}k_a"), h)?;
        exact(&format!("{a}r_k"), &[nh, hd])?;
        for name in ["r_proj", "k_proj", "v_proj", "o_proj"] {
            matrix(&format!("{a}{name}.weight"), h, h)?;
        }
        for name in ["g_norm.weight", "g_norm.bias"] {
            vector(&format!("{a}{name}"), h)?;
        }
        for (lora, rank, bias) in [
            ("w_lora", r.w_rank, true),
            ("a_lora", r.a_rank, true),
            ("g_lora", r.g_rank, false),
        ] {
            matrix(&format!("{a}{lora}.lora.0.weight"), rank, h)?;
            matrix(&format!("{a}{lora}.lora.2.weight"), h, rank)?;
            if bias {
                vector(&format!("{a}{lora}.lora.2.bias"), h)?;
            }
        }
        if li > 0 {
            matrix(&format!("{a}v_lora.lora.0.weight"), r.v_rank, h)?;
            matrix(&format!("{a}v_lora.lora.2.weight"), h, r.v_rank)?;
            vector(&format!("{a}v_lora.lora.2.bias"), h)?;
        }
        let f = format!("{p}ffn.");
        matrix(&format!("{f}key.weight"), c.inter, h)?;
        matrix(&format!("{f}value.weight"), h, c.inter)?;
        vector(&format!("{f}x_k"), h)?;
    }
    Ok(())
}
