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

//! Architecture facts of the dense decoder families (#4194).
//!
//! A dense family differs from Llama in a handful of facts that hold on every
//! backend: which normalization its blocks use and where the norms sit, whether
//! it normalizes the query and key, which RoPE pair layout it rotates, how it
//! derives the RoPE base, and whether its head is tied when `config.json` does
//! not say. The MLX models encode them in their forward code; the OpenXLA
//! emitter reads them from a descriptor table. Both read this module, so a
//! fact is written once.
//!
//! The OpenXLA table (`mlxcel-xla`, `emitter/dense_family.rs`) references one
//! row here per family and adds only what belongs to the emitter (the weight
//! argument naming scheme, the graph variant, which config key carries a
//! bias). The MLX models read the rows where they used a literal before:
//! `olmo` its norm kind, epsilon and defaults, `ernie4_5` and `glm4` their RoPE
//! layout, `hunyuan_v1_dense` its NTK-alpha base.

use serde_json::{Map, Value, json};

/// The normalization a family's block and final norms apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NormKind {
    /// RMSNorm with a learned weight (Llama).
    Rms,
    /// Mean-subtracting LayerNorm with a learned weight, and a learned bias
    /// when `bias` is set.
    LayerNorm { bias: bool },
    /// LayerNorm without learned parameters: the checkpoint has no norm
    /// tensors (OLMo, `layer_norm_with_affine = false`).
    NonParametricLayerNorm,
}

/// Where a block's norms sit relative to its two sublayers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlockLayout {
    /// `x + attn(norm(x))`, then `h + mlp(norm(h))` (Llama).
    PreNorm,
    /// `x + attn(norm(x)) + mlp(norm(x))` with one shared norm (Cohere).
    Parallel,
    /// `x + norm(attn(x))`, then `h + norm(mlp(h))` (OLMo 2, EXAONE 4).
    PostNorm,
    /// A norm on both sides of each sublayer:
    /// `x + norm(attn(norm(x)))`, then `h + norm(mlp(norm(h)))` (GLM-4).
    Sandwich,
}

/// Which dimensions of a head one RoPE frequency rotates together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RopeLayout {
    /// Dimensions `i` and `i + d/2` (GPT-NeoX, Llama).
    HalfSplit,
    /// Adjacent dimensions `2i` and `2i + 1` (GPT-J; MLX `traditional`).
    Interleaved,
}

impl RopeLayout {
    /// The `traditional` flag MLX's RoPE takes for this layout.
    #[must_use]
    pub const fn mlx_traditional(self) -> bool {
        matches!(self, Self::Interleaved)
    }
}

/// How a family derives the RoPE base from its config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RopeBase {
    /// `rope_theta` as written.
    Theta,
    /// `rope_theta` stretched by a fixed `rope_scaling.alpha` when the block's
    /// type is `dynamic` ([`ntk_alpha_rope_base`]).
    NtkAlpha,
}

/// A family's query/key normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QkNormFacts {
    /// Each head is normalized over `head_dim` with a `[head_dim]` weight;
    /// otherwise the whole projection is normalized at once.
    pub per_head: bool,
    /// The norm follows the RoPE rotation instead of preceding it.
    pub after_rope: bool,
}

/// The backend-neutral facts of one dense family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseFamilyFacts {
    pub norm: NormKind,
    pub block: BlockLayout,
    pub qk_norm: Option<QkNormFacts>,
    pub rope_layout: RopeLayout,
    pub rope_base: RopeBase,
    /// `tie_word_embeddings` when `config.json` does not declare it.
    pub tie_default: bool,
    /// The norm epsilon of a family whose config does not carry one.
    pub norm_eps: Option<f32>,
}

/// Llama: the baseline every other row is written against.
pub const LLAMA: DenseFamilyFacts = DenseFamilyFacts {
    norm: NormKind::Rms,
    block: BlockLayout::PreNorm,
    qk_norm: None,
    rope_layout: RopeLayout::HalfSplit,
    rope_base: RopeBase::Theta,
    tie_default: true,
    norm_eps: None,
};

/// Llama-shaped families whose head is untied unless the config says
/// otherwise (Mistral, MiniCPM).
pub const LLAMA_UNTIED: DenseFamilyFacts = DenseFamilyFacts {
    tie_default: false,
    ..LLAMA
};

/// Ministral 3 (and Devstral Small 2): the Llama block with YaRN RoPE and the
/// per-position query scale [`crate::llama4::query_scale`]. The wrapper
/// config, not the decoder's, declares the untied head of the 8B and 24B
/// checkpoints.
pub const MINISTRAL3: DenseFamilyFacts = LLAMA;

/// Cohere Command R and Command R7B.
pub const COHERE: DenseFamilyFacts = DenseFamilyFacts {
    norm: NormKind::LayerNorm { bias: false },
    block: BlockLayout::Parallel,
    rope_layout: RopeLayout::Interleaved,
    ..LLAMA
};

/// StableLM.
pub const STABLELM: DenseFamilyFacts = DenseFamilyFacts {
    norm: NormKind::LayerNorm { bias: true },
    tie_default: false,
    ..LLAMA
};

/// StarCoder2.
pub const STARCODER2: DenseFamilyFacts = DenseFamilyFacts {
    norm: NormKind::LayerNorm { bias: true },
    ..LLAMA
};

/// ERNIE 4.5: Llama with the interleaved RoPE layout.
pub const ERNIE4_5: DenseFamilyFacts = DenseFamilyFacts {
    rope_layout: RopeLayout::Interleaved,
    ..LLAMA
};

/// EXAONE 4: post-norm blocks and a per-head query/key RMSNorm before RoPE.
pub const EXAONE4: DenseFamilyFacts = DenseFamilyFacts {
    block: BlockLayout::PostNorm,
    qk_norm: Some(QkNormFacts {
        per_head: true,
        after_rope: false,
    }),
    ..LLAMA
};

/// HunYuan dense v1: a per-head query/key RMSNorm after RoPE and the
/// NTK-alpha base.
pub const HUNYUAN_V1_DENSE: DenseFamilyFacts = DenseFamilyFacts {
    qk_norm: Some(QkNormFacts {
        per_head: true,
        after_rope: true,
    }),
    rope_base: RopeBase::NtkAlpha,
    tie_default: false,
    ..LLAMA
};

/// Llama 4 text decoder (#4201): interleaved RoPE (Hugging Face rotates
/// complex pairs), a per-head query/key norm after the rotation (weightless,
/// on RoPE layers only; see [`crate::llama4`]), untied.
pub const LLAMA4: DenseFamilyFacts = DenseFamilyFacts {
    qk_norm: Some(QkNormFacts {
        per_head: true,
        after_rope: true,
    }),
    rope_layout: RopeLayout::Interleaved,
    tie_default: false,
    ..LLAMA
};

/// OLMo (the original `hf_olmo` layout): LayerNorm without parameters.
pub const OLMO: DenseFamilyFacts = DenseFamilyFacts {
    norm: NormKind::NonParametricLayerNorm,
    tie_default: false,
    norm_eps: Some(OLMO_NORM_EPS),
    ..LLAMA
};

/// GLM-4: sandwich norms and interleaved RoPE.
pub const GLM4: DenseFamilyFacts = DenseFamilyFacts {
    block: BlockLayout::Sandwich,
    rope_layout: RopeLayout::Interleaved,
    tie_default: false,
    ..LLAMA
};

/// GLM-4.5 (`glm4_moe`) rotates the half-split pairs of the first
/// `partial_rotary_factor` of each head, unlike [`GLM4`], which interleaves.
///
/// The GLM-4.5 repositories ship no modeling code, so transformers'
/// `Glm4MoeAttention` is the reference: its `rotate_half` splits at `d / 2`,
/// where `Glm4Attention`'s takes `x[..., 0::2]` and `x[..., 1::2]`. mlx-lm
/// `glm4_moe.py` (`traditional=False`), vLLM and SGLang agree with it.
pub const GLM4_MOE_ROPE_LAYOUT: RopeLayout = RopeLayout::HalfSplit;

/// Gemma 4 text decoder: sandwich blocks (a norm on each sublayer's input and
/// output), plain-weight RMSNorm and a per-head query/key RMSNorm before
/// RoPE. Its per-layer attention shapes are [`crate::gemma4_layout`].
pub const GEMMA4: DenseFamilyFacts = DenseFamilyFacts {
    block: BlockLayout::Sandwich,
    qk_norm: Some(QkNormFacts {
        per_head: true,
        after_rope: false,
    }),
    ..LLAMA
};

/// Gemma 4 scales the input embeddings by `sqrt(hidden_size)`.
pub const GEMMA4_EMBED_SCALE: bool = true;
/// Gemma 4 attention scores take no `head_dim^-0.5` factor: the query and
/// key are RMS-normalized per head instead.
pub const GEMMA4_ATTENTION_SCALE: f64 = 1.0;

/// The facts of a `config.json` `model_type`, for the families in the table.
#[must_use]
pub fn dense_family_facts(model_type: &str) -> Option<&'static DenseFamilyFacts> {
    Some(match model_type {
        "llama" | "seed_oss" | "mimo" | "internlm3" | "exaone" | "granite" => &LLAMA,
        "mistral" | "minicpm" => &LLAMA_UNTIED,
        "ministral3" => &MINISTRAL3,
        "cohere" | "cohere2" => &COHERE,
        "stablelm" => &STABLELM,
        "starcoder2" => &STARCODER2,
        "ernie4_5" => &ERNIE4_5,
        "exaone4" => &EXAONE4,
        "hunyuan_v1_dense" => &HUNYUAN_V1_DENSE,
        "olmo" => &OLMO,
        "glm4" => &GLM4,
        "gemma4_text" | "gemma4_unified_text" => &GEMMA4,
        _ => return None,
    })
}

/// The NTK-alpha RoPE base: `theta * alpha^(dims / (dims - 2))`.
///
/// HunYuan checkpoints label the block `dynamic`, but a fixed `alpha` only
/// stretches the base once, at load. `dims` is the rotated width (the head
/// dimension). Computed in f32, the precision the MLX model has always used,
/// so both backends rotate with the same base.
#[must_use]
pub fn ntk_alpha_rope_base(theta: f32, alpha: f32, dims: usize) -> f32 {
    let dims = dims as f32;
    theta * alpha.powf(dims / (dims - 2.0))
}

/// [`ntk_alpha_rope_base`], or `None` when the rotated width is 2 or less
/// (the exponent's denominator vanishes or turns negative) or the stretched
/// base is not a finite positive number.
#[must_use]
pub fn checked_ntk_alpha_rope_base(theta: f32, alpha: f32, dims: usize) -> Option<f32> {
    if dims <= 2 {
        return None;
    }
    let base = ntk_alpha_rope_base(theta, alpha, dims);
    (base.is_finite() && base > 0.0).then_some(base)
}

/// The `rope_scaling` type under which a HunYuan `alpha` stretches the base.
pub const NTK_ALPHA_SCALING_TYPE: &str = "dynamic";

/// Whether a `rope_scaling` block stretches the base by [`ntk_alpha_rope_base`]:
/// its type is [`NTK_ALPHA_SCALING_TYPE`] and it carries a non-zero `alpha`.
/// Any other block leaves `rope_theta` as written, on every backend.
#[must_use]
pub fn ntk_alpha_applies(scaling_type: Option<&str>, alpha: Option<f32>) -> bool {
    scaling_type == Some(NTK_ALPHA_SCALING_TYPE) && alpha.is_some_and(|alpha| alpha != 0.0)
}

/// GLM-4's `attention_bias` when `config.json` does not declare it: the
/// q/k/v projections carry a bias.
pub const GLM4_ATTENTION_BIAS_DEFAULT: bool = true;

/// HunYuan dense v1's `use_qk_norm` when `config.json` does not declare it.
pub const HUNYUAN_USE_QK_NORM_DEFAULT: bool = true;

/// OLMo's LayerNorm epsilon (`hf_olmo` builds `nn.LayerNorm` with `eps=1e-5`
/// and no config field for it).
pub const OLMO_NORM_EPS: f32 = 1e-5;
/// OLMo's `mlp_ratio` when the config omits it.
pub const OLMO_DEFAULT_MLP_RATIO: usize = 4;
/// OLMo's RoPE base; the `hf_olmo` config has no field for it.
pub const OLMO_DEFAULT_ROPE_THETA: f32 = 10_000.0;

/// The width of OLMo's fused feed-forward projection `ff_proj`:
/// `mlp_hidden_size`, or `d_model * mlp_ratio`. SwiGLU halves it, so the
/// hidden width of the activation is half this value. `None` when the
/// product overflows.
#[must_use]
pub fn olmo_mlp_hidden_size(
    d_model: usize,
    mlp_hidden_size: Option<usize>,
    mlp_ratio: usize,
) -> Option<usize> {
    match mlp_hidden_size {
        Some(width) => Some(width),
        None => d_model.checked_mul(mlp_ratio),
    }
}

/// Rewrite an `hf_olmo` config (`d_model`, `n_heads`, `n_layers`, ...) into
/// the Hugging Face Llama field names the dense readers use.
///
/// `intermediate_size` is the SwiGLU hidden width (half of `ff_proj`), and
/// `vocab_size` is `embedding_size`, the row count of the embedding table,
/// which is padded past the tokenizer's vocabulary. Fields the readers do not
/// need are dropped; `quantization` is carried over.
pub fn olmo_canonical_config(config: &Value) -> Result<Value, String> {
    let integer = |key: &str| -> Option<usize> {
        config
            .get(key)
            .and_then(Value::as_u64)
            .map(|value| value as usize)
    };
    let required = |key: &str| -> Result<usize, String> {
        integer(key).ok_or_else(|| format!("OLMo config.json missing integer `{key}`"))
    };
    let d_model = required("d_model")?;
    let n_heads = required("n_heads")?;
    let n_layers = required("n_layers")?;
    if n_heads == 0 || !d_model.is_multiple_of(n_heads) {
        return Err(format!(
            "OLMo `d_model = {d_model}` must be a positive multiple of `n_heads = {n_heads}`"
        ));
    }
    let fused = olmo_mlp_hidden_size(
        d_model,
        integer("mlp_hidden_size"),
        integer("mlp_ratio").unwrap_or(OLMO_DEFAULT_MLP_RATIO),
    )
    .ok_or_else(|| "OLMo `d_model * mlp_ratio` overflows".to_string())?;
    if !fused.is_multiple_of(2) {
        return Err(format!(
            "OLMo fused feed-forward width {fused} must be even (SwiGLU splits it in half)"
        ));
    }
    let rows = match integer("embedding_size") {
        Some(rows) => rows,
        None => required("vocab_size")?,
    };
    let rope_theta = config
        .get("rope_theta")
        .and_then(Value::as_f64)
        .unwrap_or(f64::from(OLMO_DEFAULT_ROPE_THETA));
    let tied = config
        .get("weight_tying")
        .and_then(Value::as_bool)
        .unwrap_or(OLMO.tie_default);
    let mut out = Map::new();
    out.insert("model_type".into(), json!("olmo"));
    out.insert("hidden_size".into(), json!(d_model));
    out.insert("num_attention_heads".into(), json!(n_heads));
    out.insert("num_key_value_heads".into(), json!(n_heads));
    out.insert("num_hidden_layers".into(), json!(n_layers));
    out.insert("intermediate_size".into(), json!(fused / 2));
    out.insert("vocab_size".into(), json!(rows));
    out.insert("rope_theta".into(), json!(rope_theta));
    out.insert("layer_norm_eps".into(), json!(OLMO_NORM_EPS));
    out.insert("tie_word_embeddings".into(), json!(tied));
    for key in ["quantization", "max_sequence_length"] {
        if let Some(value) = config.get(key) {
            out.insert(key.into(), value.clone());
        }
    }
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_cover_the_table_families() {
        for model_type in [
            "llama",
            "mistral",
            "ministral3",
            "minicpm",
            "seed_oss",
            "mimo",
            "internlm3",
            "exaone",
            "granite",
            "cohere",
            "cohere2",
            "stablelm",
            "starcoder2",
            "ernie4_5",
            "exaone4",
            "hunyuan_v1_dense",
            "olmo",
            "glm4",
        ] {
            assert!(dense_family_facts(model_type).is_some(), "{model_type}");
        }
        assert!(dense_family_facts("qwen3_moe").is_none());
    }

    #[test]
    fn new_family_rows_state_their_deltas() {
        assert_eq!(ERNIE4_5.rope_layout, RopeLayout::Interleaved);
        assert!(dense_family_facts("ernie4_5").is_some_and(|facts| facts.tie_default));
        assert_eq!(EXAONE4.block, BlockLayout::PostNorm);
        assert_eq!(
            EXAONE4.qk_norm,
            Some(QkNormFacts {
                per_head: true,
                after_rope: false
            })
        );
        assert_eq!(
            HUNYUAN_V1_DENSE.qk_norm,
            Some(QkNormFacts {
                per_head: true,
                after_rope: true
            })
        );
        assert_eq!(HUNYUAN_V1_DENSE.rope_base, RopeBase::NtkAlpha);
        assert_eq!(OLMO.norm, NormKind::NonParametricLayerNorm);
        assert_eq!(OLMO.norm_eps, Some(1e-5));
        assert_eq!(GLM4.block, BlockLayout::Sandwich);
        assert!(GLM4.rope_layout.mlx_traditional());
        assert!(!LLAMA.rope_layout.mlx_traditional());
        assert!(!dense_family_facts("mistral").unwrap().tie_default);
        assert!(dense_family_facts("ministral3").unwrap().tie_default);
    }

    /// The value `src/models/hunyuan_v1_dense.rs` computed inline before it
    /// read this function: `theta * alpha.powf(dims / (dims - 2.0))` in f32.
    #[test]
    fn ntk_alpha_base_matches_the_former_mlx_arithmetic() {
        let (theta, alpha, dims) = (10_000.0f32, 1000.0f32, 128.0f32);
        let expected = theta * alpha.powf(dims / (dims - 2.0));
        assert_eq!(ntk_alpha_rope_base(10_000.0, 1000.0, 128), expected);
        assert_eq!(ntk_alpha_rope_base(10_000.0, 1.0, 128), 10_000.0);
    }

    #[test]
    fn ntk_alpha_applies_only_to_dynamic_blocks_with_an_alpha() {
        assert!(ntk_alpha_applies(Some("dynamic"), Some(1000.0)));
        assert!(!ntk_alpha_applies(Some("dynamic"), Some(0.0)));
        assert!(!ntk_alpha_applies(Some("dynamic"), None));
        assert!(!ntk_alpha_applies(Some("linear"), Some(1000.0)));
        assert!(!ntk_alpha_applies(None, Some(1000.0)));
        assert_eq!(checked_ntk_alpha_rope_base(10_000.0, 1.0, 2), None);
        assert_eq!(checked_ntk_alpha_rope_base(10_000.0, f32::MAX, 4), None);
        assert_eq!(
            checked_ntk_alpha_rope_base(10_000.0, 1000.0, 128),
            Some(ntk_alpha_rope_base(10_000.0, 1000.0, 128))
        );
    }

    #[test]
    fn olmo_config_maps_to_llama_field_names() {
        let config = json!({
            "model_type": "olmo", "d_model": 2048, "n_heads": 16, "n_layers": 16,
            "mlp_ratio": 8, "mlp_hidden_size": null, "vocab_size": 50280,
            "embedding_size": 50304, "weight_tying": true,
            "quantization": {"group_size": 64, "bits": 4}
        });
        let out = olmo_canonical_config(&config).unwrap();
        assert_eq!(out["hidden_size"], json!(2048));
        assert_eq!(out["num_attention_heads"], json!(16));
        assert_eq!(out["num_key_value_heads"], json!(16));
        assert_eq!(out["num_hidden_layers"], json!(16));
        assert_eq!(out["intermediate_size"], json!(8192));
        assert_eq!(out["vocab_size"], json!(50304));
        assert_eq!(out["rope_theta"], json!(10_000.0));
        assert_eq!(out["tie_word_embeddings"], json!(true));
        assert_eq!(out["quantization"]["bits"], json!(4));
    }

    #[test]
    fn olmo_config_defaults_and_errors() {
        let config = json!({"d_model": 8, "n_heads": 2, "n_layers": 1, "vocab_size": 10});
        let out = olmo_canonical_config(&config).unwrap();
        assert_eq!(out["intermediate_size"], json!(16));
        assert_eq!(out["vocab_size"], json!(10));
        assert_eq!(out["tie_word_embeddings"], json!(false));
        assert_eq!(olmo_mlp_hidden_size(8, Some(24), 4), Some(24));
        assert_eq!(olmo_mlp_hidden_size(usize::MAX, None, 2), None);
        let overflow = olmo_canonical_config(&json!({
            "d_model": usize::MAX - 1, "n_heads": 1, "n_layers": 1, "vocab_size": 10
        }))
        .unwrap_err();
        assert!(overflow.contains("overflows"), "{overflow}");
        let heads = olmo_canonical_config(&json!({
            "d_model": 8, "n_heads": 3, "n_layers": 1, "vocab_size": 10
        }))
        .unwrap_err();
        assert!(heads.contains("n_heads"), "{heads}");

        let missing = olmo_canonical_config(&json!({"n_heads": 2})).unwrap_err();
        assert!(missing.contains("d_model"), "{missing}");
        let odd = olmo_canonical_config(&json!({
            "d_model": 8, "n_heads": 2, "n_layers": 1, "vocab_size": 10, "mlp_hidden_size": 7
        }))
        .unwrap_err();
        assert!(odd.contains("even"), "{odd}");
    }
}
