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

//! KRAFTON Raon-1 nano (`model_type: "raon1_nano"`, `Raon1NanoForCausalLM`,
//! issue #3438).
//!
//! A 3.1B, 24-layer dense sibling of Raon-1 mini. Its residual (4-stream
//! Raon_mHC), its 18 RDA and 6 NoPE gated MLA layers, its hybrid cache and its
//! serving paths are mini's, so it runs on [`super::Raon1MiniModel`] with the
//! parts below switched on by the config ([`super::raon1_mini_config::RaonFamily`]):
//!
//! - a dense SiLU MLP in every layer, [`RaonSiluMlp`], instead of mini's SiTU
//!   MLP and MoE;
//! - per-layer embeddings (PLE, layout version 2): [`RaonPerLayerInputs`] once
//!   per forward and [`RaonPerLayerInputGate`] after each layer's MLP site;
//! - a head tied to `embed_tokens` (`raon1_nano_sanitize.rs` drops the
//!   checkpoint's materialized copy).
//!
//! ```text
//! p      = (norm_p((e @ W_p^T).reshape(.., L, d)) + sqrt(d) * T[ids].reshape(.., L, d)) / sqrt(2)
//! layer i, after the MLP-site mix:
//! h      = mean(streams.f32, stream).astype(dt)
//! delta  = norm_o((gelu_tanh(h @ gate^T) * p[:, :, i]) @ projection^T)
//! streams = streams + delta                                   every stream
//! mlp(x) = down((silu(gate(x).f32) * up(x).f32).astype(dt))
//! ```
//!
//! Both PLE norms round once (`x.f32 * rsqrt(mean(x.f32^2) + eps) * w.f32`,
//! then the activation dtype), as `Raon1NanoRMSNorm` does. This is not the
//! Gemma 3n / Gemma 4 per-layer input: the gate reads the stream mean, uses
//! tanh GELU, normalizes its output and adds it to every stream.
//!
//! The 4-bit MLX export (`KRAFTON/Raon-1-nano-mlx`) is a standard MLX affine
//! checkpoint already in the runtime layout; it loads as a quantized
//! checkpoint without its bundled `raon_mlx_model.py`. The MTP head
//! (`mtp/`), GGUF and LiteRT exports are not loaded.
//!
//! Reference: https://huggingface.co/KRAFTON/Raon-1-nano/blob/0c735595/modeling_raon1_nano.py

use super::raon1_mini_config::Raon1MiniConfig;
use mlxcel_core::layers::{UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::row_invariant::linear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::{Value, json};

/// `configuration_raon1_nano.py` (revision `0c735595`) defaults for the keys a
/// `raon1_nano` config may omit, filled in before the shared
/// [`Raon1MiniConfig`] parses it, so an omitted key means what it
/// means to the reference rather than mini's default (`head_dim`,
/// `rms_norm_eps`, `hidden_act`, `tie_word_embeddings` and the per-layer
/// embedding width differ). A `null` takes the default where the reference
/// maps `None` to it; `head_dim: null` stays `null` (`hidden_size /
/// num_attention_heads`, as there). `moe_intermediate_size` is mini's
/// required field and is unused here.
pub(super) fn apply_config_defaults(config: &mut Value) -> Result<(), String> {
    let map = config
        .as_object_mut()
        .ok_or("config.json must be a JSON object")?;
    let absent = [
        ("vocab_size", json!(259_840)),
        ("hidden_size", json!(1536)),
        ("intermediate_size", json!(6144)),
        ("num_hidden_layers", json!(24)),
        ("num_attention_heads", json!(32)),
        ("head_dim", json!(128)),
        ("hidden_act", json!("silu")),
        ("rms_norm_eps", json!(1e-6)),
        ("mla_latent_norm_eps", json!(1e-6)),
        ("tie_word_embeddings", json!(true)),
        ("q_lora_rank", json!(512)),
        ("kv_lora_rank", json!(512)),
        ("qk_nope_head_dim", json!(128)),
        ("qk_rope_head_dim", json!(64)),
        ("v_head_dim", json!(128)),
        ("mla_use_nope", json!(true)),
        ("mla_use_output_gate", json!(true)),
        ("per_layer_embedding_dim", json!(256)),
        ("per_layer_embedding_layout_version", json!(2)),
        ("rda_decay_rank", json!(128)),
        ("moe_intermediate_size", json!(0)),
    ];
    for (key, value) in absent {
        map.entry(key).or_insert(value);
    }
    let null_means_default = [
        ("raon_mhc_streams", json!(4)),
        ("raon_mhc_post_factor", json!(2.0)),
        ("raon_mhc_selector_eps", json!(1e-5)),
        (
            "eos_token_id",
            json!(super::raon1_mini_config::DEFAULT_EOS_TOKEN_IDS),
        ),
    ];
    for (key, value) in null_means_default {
        if map.get(key).is_none_or(Value::is_null) {
            map.insert(key.to_string(), value);
        }
    }
    if map.get("rda_config").is_none_or(Value::is_null) {
        // The reference builds this block with `head_dim` as resolved above.
        let head_dim = match map.get("head_dim") {
            Some(Value::Null) | None => {
                let hidden = map.get("hidden_size").and_then(Value::as_u64).unwrap_or(0);
                let heads = map.get("num_attention_heads").and_then(Value::as_u64);
                json!(heads.and_then(|h| hidden.checked_div(h)).unwrap_or(0))
            }
            Some(v) => v.clone(),
        };
        map.insert(
            "rda_config".to_string(),
            json!({
                "num_heads": 16,
                "head_dim": head_dim,
                "conv_kernel_size": 4,
                "full_rank_gate": true,
                "gate_lower_bound": -5.0,
                "rda_layers": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23],
                "mla_layers": [4, 8, 12, 16, 20, 24],
            }),
        );
    }
    Ok(())
}

/// Affine `bits` MLX's quantized matmul and gather run.
const AFFINE_BITS: [i64; 6] = [2, 3, 4, 5, 6, 8];
/// Affine `group_size` MLX supports.
const AFFINE_GROUP_SIZES: [i64; 3] = [32, 64, 128];

/// Refuse a quantization this loader would run wrong. The bf16 release has
/// none; `KRAFTON/Raon-1-nano-mlx` and mlx-lm conversions carry an MLX affine
/// `quantization` block (`bits`, `group_size`, an optional `embedding_bits`
/// for `embed_tokens` and the per-layer table), mirrored by mlx-lm as an
/// identical `quantization_config`. Per-module entries may repeat the default
/// or disable a module (`false`); a per-module layout that differs from the
/// default, a non-affine mode and any other `quantization_config` fail by
/// name.
pub(super) fn check_export(config: &Value) -> Result<(), String> {
    let fail = |msg: String| Err(format!("raon1_nano: {msg}"));
    let mlx = config.get("quantization");
    if let Some(q) = mlx {
        check_mlx_affine(q).or_else(fail)?;
    }
    match config.get("quantization_config") {
        None => Ok(()),
        Some(qc) if mlx == Some(qc) => Ok(()),
        Some(qc) => fail(format!(
            "quantization_config {qc} is not supported; the bf16 release \
             (KRAFTON/Raon-1-nano) and MLX affine exports (KRAFTON/Raon-1-nano-mlx) load"
        )),
    }
}

fn check_mlx_affine(q: &Value) -> Result<(), String> {
    let Some(entries) = q.as_object() else {
        return Err("`quantization` must be an object".into());
    };
    let layout = |v: &Value| {
        (
            v.get("mode")
                .and_then(Value::as_str)
                .unwrap_or("affine")
                .to_string(),
            v.get("group_size").and_then(Value::as_i64),
            v.get("bits").and_then(Value::as_i64),
        )
    };
    let default = layout(q);
    let (mode, group_size, bits) = &default;
    let valid = |g: &Option<i64>, b: &Option<i64>| {
        g.is_some_and(|g| AFFINE_GROUP_SIZES.contains(&g))
            && b.is_some_and(|b| AFFINE_BITS.contains(&b))
    };
    if mode != "affine" || !valid(group_size, bits) {
        return Err(format!(
            "MLX quantization (mode {mode:?}, group_size {group_size:?}, bits {bits:?}) is not \
             supported; Raon-1 nano loads affine exports with group_size in \
             {AFFINE_GROUP_SIZES:?} and bits in {AFFINE_BITS:?}"
        ));
    }
    if let Some(eb) = q.get("embedding_bits")
        && !eb.as_i64().is_some_and(|b| AFFINE_BITS.contains(&b))
    {
        return Err(format!(
            "MLX quantization embedding_bits {eb} is not supported; it must be one of \
             {AFFINE_BITS:?}"
        ));
    }
    for (path, entry) in entries {
        match entry {
            Value::Object(_) if layout(entry) == default => {}
            Value::Object(_) => {
                return Err(format!(
                    "MLX quantization entry {path} is {:?}; per-module layouts other than the \
                     default {default:?} are not supported",
                    layout(entry)
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

/// One RMS norm rounded once, `(x.f32 * rsqrt(mean(x.f32^2) + eps) *
/// w.f32).astype(x.dtype)`, as `Raon1NanoRMSNorm` computes both PLE norms.
/// [`mlxcel_core::layers::RMSNorm`] rounds `x * inv` to the input dtype
/// before the gamma multiply; running the fused kernel on float32 operands
/// keeps the one rounding in three kernels, where
/// [`mlxcel_core::layers::rms_norm_round_once`] (the same arithmetic) takes
/// eight, which a 24-layer decode step pays twice per layer.
struct RoundOnceRmsNorm {
    /// `[width]` float32.
    weight: UniquePtr<MlxArray>,
    eps: f32,
}

impl RoundOnceRmsNorm {
    fn from_weights(
        weights: &WeightMap,
        key: &str,
        width: usize,
        eps: f32,
    ) -> Result<Self, String> {
        let w = weights
            .get(key)
            .ok_or_else(|| format!("Missing weight: {key}"))?;
        let shape = mlxcel_core::array_shape(w);
        if shape != [width as i32] {
            return Err(format!("{key}: expected [{width}], got {shape:?}"));
        }
        Ok(Self {
            weight: mlxcel_core::astype(w, dtype::FLOAT32),
            eps,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let dt = mlxcel_core::array_dtype(x);
        let xf = mlxcel_core::astype(x, dtype::FLOAT32);
        let normed = mlxcel_core::fast_rms_norm(&xf, &self.weight, self.eps);
        mlxcel_core::astype(&normed, dt)
    }
}

/// A dense or affine-quantized linear, declared with the export's
/// `(group_size, bits)`, whose `[out, in]` logical shape must be
/// `out x in`. A quantized plane's logical input width comes from its
/// layout ([`UnifiedLinear::check_input_width`]) and its scales must match
/// its rows; the output rows are the plane's first axis either way. A wrong
/// width would otherwise reach a reshape or a norm and throw across the cxx
/// bridge.
pub(super) fn checked_linear(
    weights: &WeightMap,
    prefix: &str,
    out: usize,
    input: usize,
    (group_size, bits): (i32, i32),
) -> Result<UnifiedLinear, String> {
    super::raon1_mini_quant::check_scales_match_weight(weights, prefix)?;
    let layer = UnifiedLinear::from_weights(weights, prefix, group_size, bits)?;
    layer.check_input_width(prefix, input)?;
    let key = format!("{prefix}.weight");
    let rows = weights
        .get(&key)
        .map(|w| mlxcel_core::array_shape(w).first().copied().unwrap_or(0))
        .unwrap_or(0);
    if rows != out as i32 {
        return Err(format!("{key}: {rows} output rows, expected {out}"));
    }
    Ok(layer)
}

/// SwiGLU MLP of every Raon-1 nano layer: `down((silu(gate(x).f32) *
/// up(x).f32).astype(dt))`, the activation in float32 and rounded once
/// (`Raon1NanoMLP`).
///
/// Used by: Raon1Nano (`raon1_mini.rs`, the decoder layer's `Ffn::Silu`)
pub(crate) struct RaonSiluMlp {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl RaonSiluMlp {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        hidden: usize,
        intermediate: usize,
        quant: (i32, i32),
    ) -> Result<Self, String> {
        let proj = |leaf: &str, out, input| {
            checked_linear(weights, &format!("{prefix}.{leaf}"), out, input, quant)
        };
        Ok(Self {
            gate_proj: proj("gate_proj", intermediate, hidden)?,
            up_proj: proj("up_proj", intermediate, hidden)?,
            down_proj: proj("down_proj", hidden, intermediate)?,
        })
    }

    pub(crate) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let dt = mlxcel_core::array_dtype(x);
        let gate = mlxcel_core::astype(&linear(&self.gate_proj, x), dtype::FLOAT32);
        let up = mlxcel_core::astype(&linear(&self.up_proj, x), dtype::FLOAT32);
        let act = mlxcel_core::multiply(&mlxcel_core::silu(&gate), &up);
        linear(&self.down_proj, &mlxcel_core::astype(&act, dt))
    }
}

/// Model-level PLE (`Raon1NanoPerLayerInputs`): the `[B, L, layers, d]`
/// per-layer inputs of one forward, from the token ids and their embeddings.
///
/// ```text
/// projected = norm_p((e @ embedding_projection^T).reshape(B, L, layers, d))
/// rows      = (table[ids].f32 * sqrt(d)).astype(dt).reshape(B, L, layers, d)
/// p         = ((projected + rows).f32 * (1 / sqrt(2))).astype(dt)
/// ```
///
/// Each scale is a Python float in the reference, applied at float32 opmath
/// and rounded once, where MLX's `bf16 * scalar` would round the scalar to
/// bf16 first (`1 / sqrt(2)` becomes 0.70703125); the add rounds once in the
/// model dtype.
///
/// Used by: Raon1Nano (`Raon1MiniModel::embed`)
pub(crate) struct RaonPerLayerInputs {
    /// `[vocab, layers * d]`, dense or quantized.
    table: UnifiedEmbedding,
    /// `[layers * d, hidden]`.
    embedding_projection: UnifiedLinear,
    projection_norm: RoundOnceRmsNorm,
    layers: i32,
    width: i32,
}

impl RaonPerLayerInputs {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &Raon1MiniConfig,
    ) -> Result<Self, String> {
        let layers = config.num_hidden_layers;
        let width = config.per_layer_embedding_dim;
        let prefix = "model.per_layer_inputs";
        let (group_size, bits) = config.embedding_quant();
        let table_prefix = format!("{prefix}.table");
        let table = UnifiedEmbedding::from_weights(weights, &table_prefix, group_size, bits)?;
        super::raon1_mini::check_embedding_table(
            &table,
            &table_prefix,
            config.vocab_size,
            layers * width,
            "num_hidden_layers * per_layer_embedding_dim",
        )?;
        Ok(Self {
            table,
            embedding_projection: checked_linear(
                weights,
                &format!("{prefix}.embedding_projection"),
                layers * width,
                config.hidden_size,
                config.dense_quant(),
            )?,
            projection_norm: RoundOnceRmsNorm::from_weights(
                weights,
                &format!("{prefix}.projection_norm.weight"),
                width,
                config.rms_norm_eps,
            )?,
            layers: layers as i32,
            width: width as i32,
        })
    }

    /// `input_ids [B, L]`, `embeddings [B, L, hidden]` to `[B, L, layers, d]`.
    pub(crate) fn forward(
        &self,
        input_ids: &MlxArray,
        embeddings: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let ids = mlxcel_core::array_shape(input_ids);
        let shape = [ids[0], ids[1], self.layers, self.width];
        let projected =
            mlxcel_core::reshape(&linear(&self.embedding_projection, embeddings), &shape);
        let projected = self.projection_norm.forward(&projected);
        let dt = mlxcel_core::array_dtype(&projected);
        let rows = mlxcel_core::astype(&self.table.forward(input_ids), dtype::FLOAT32);
        let rows = mlxcel_core::multiply_scalar(&rows, (self.width as f32).sqrt());
        let rows = mlxcel_core::reshape(&mlxcel_core::astype(&rows, dt), &shape);
        let sum = mlxcel_core::astype(&mlxcel_core::add(&projected, &rows), dtype::FLOAT32);
        let scaled = mlxcel_core::multiply_scalar(&sum, std::f32::consts::FRAC_1_SQRT_2);
        mlxcel_core::astype(&scaled, dt)
    }
}

/// Layer-level PLE (`Raon1NanoPerLayerInputGate`): after the MLP-site mix of
/// layer `i`, one delta computed from the stream mean and `p[:, :, i]` is
/// added to every stream.
///
/// Used by: Raon1Nano (`raon1_mini.rs`, the decoder layer after its MLP site)
pub(crate) struct RaonPerLayerInputGate {
    layer_idx: i32,
    /// `[d, hidden]`.
    gate: UnifiedLinear,
    /// `[hidden, d]`.
    projection: UnifiedLinear,
    output_norm: RoundOnceRmsNorm,
}

impl RaonPerLayerInputGate {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &Raon1MiniConfig,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}.per_layer_input_gate");
        let (hidden, width) = (config.hidden_size, config.per_layer_embedding_dim);
        let quant = config.dense_quant();
        Ok(Self {
            layer_idx: layer_idx as i32,
            gate: checked_linear(weights, &format!("{prefix}.gate"), width, hidden, quant)?,
            projection: checked_linear(
                weights,
                &format!("{prefix}.projection"),
                hidden,
                width,
                quant,
            )?,
            output_norm: RoundOnceRmsNorm::from_weights(
                weights,
                &format!("{prefix}.output_norm.weight"),
                hidden,
                config.rms_norm_eps,
            )?,
        })
    }

    /// `streams [B, L, n, hidden]` plus this layer's delta, where
    /// `per_layer` is the model-level `[B, L, layers, d]`.
    pub(crate) fn forward(&self, streams: &MlxArray, per_layer: &MlxArray) -> UniquePtr<MlxArray> {
        let dt = mlxcel_core::array_dtype(streams);
        let p = mlxcel_core::array_shape(per_layer);
        let i = self.layer_idx;
        let layer_input = mlxcel_core::reshape(
            &mlxcel_core::slice(per_layer, &[0, 0, i, 0], &[p[0], p[1], i + 1, p[3]]),
            &[p[0], p[1], p[3]],
        );
        let hidden = super::raon_mhc::reduce_streams(streams, dt);
        let activated = mlxcel_core::gelu_tanh_f32(&linear(&self.gate, &hidden));
        let gated = mlxcel_core::multiply(&activated, &layer_input);
        let delta = self.output_norm.forward(&linear(&self.projection, &gated));
        mlxcel_core::add(streams, &mlxcel_core::expand_dims(&delta, 2))
    }
}
