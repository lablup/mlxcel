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

//! Declarative descriptors of the dense decoder families (#4194).
//!
//! A dense family that differs from Llama only in configuration is one row of
//! [`FAMILIES`], keyed by `config.json` `model_type`.
//! [`Config::from_json_str`](super::config::Config::from_json_str) looks the
//! row up and applies it through [`DenseFamily::settings`]; a family needs
//! code of its own only for a config field no other family has, which is a
//! reader in [`dense_family_readers`](super::dense_family_readers).
//!
//! A row holds two kinds of information. The architecture facts (norm kind,
//! block layout, query/key norm, RoPE layout, RoPE base rule, tie default)
//! are the row's [`DenseFamilyFacts`](spec::DenseFamilyFacts), which lives in
//! `mlxcel_model_spec::dense_family` and is the copy the MLX models read too.
//! The rest is the emitter's own: the weight argument naming scheme, which
//! config key switches a bias on, the MLP graph variant and the fused
//! projection layout.

use super::config::{AttnTemperature, NormStyle, QkNorm, WeightScheme};
use super::dense_family_readers as readers;
use super::layer_attn::LayerAttn;
use super::ple::PerLayerInput;
use mlxcel_model_spec::dense_family as spec;
use serde_json::Value;

/// How a row decides a boolean switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Switch {
    Off,
    On,
    /// On when any listed config key is `true`; `default` when none of the
    /// keys is a boolean.
    Keys {
        keys: &'static [&'static str],
        default: bool,
    },
}

impl Switch {
    fn resolve(self, config: &Value) -> bool {
        match self {
            Switch::Off => false,
            Switch::On => true,
            Switch::Keys { keys, default } => {
                let mut declared = keys
                    .iter()
                    .filter_map(|key| config.get(*key).and_then(Value::as_bool))
                    .peekable();
                if declared.peek().is_none() {
                    default
                } else {
                    declared.any(|value| value)
                }
            }
        }
    }
}

/// The feed-forward graph variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mlp {
    /// `down(silu(gate(x)) * up(x))`.
    SwiGlu,
    /// `c_proj(gelu(c_fc(x)))`, no gate projection (StarCoder2).
    DenseGelu,
}

/// The config and the dimensions a row's reader sees.
pub(super) struct FamilyInput<'a> {
    pub config: &'a Value,
    pub hidden: usize,
    pub head_dim: usize,
    pub n_layers: usize,
}

impl FamilyInput<'_> {
    pub(super) fn bool(&self, key: &str) -> Option<bool> {
        self.config.get(key).and_then(Value::as_bool)
    }

    pub(super) fn number(&self, key: &str) -> Option<f64> {
        self.config.get(key).and_then(Value::as_f64)
    }

    pub(super) fn integer(&self, key: &str) -> Option<usize> {
        self.config
            .get(key)
            .and_then(Value::as_u64)
            .map(|value| value as usize)
    }

    /// Whether `key` is present with a value other than `null`.
    pub(super) fn is_set(&self, key: &str) -> bool {
        self.config.get(key).is_some_and(|value| !value.is_null())
    }
}

/// Rewrites a family's own config field names into the Hugging Face Llama ones,
/// refusing the variants the emitter does not reproduce.
pub(super) type Canonicalize = fn(&Value) -> Result<Value, String>;

/// A family-specific config reader: it validates what the family cannot
/// serve and fills the settings no shared switch covers.
pub(super) type Reader = fn(&FamilyInput<'_>, &mut DenseSettings) -> Result<(), String>;

/// One dense family.
pub(super) struct DenseFamily {
    /// The `config.json` `model_type` values this row serves.
    pub model_types: &'static [&'static str],
    /// The name the unsupported-family message lists.
    pub label: &'static str,
    /// The backend-neutral architecture facts.
    pub facts: &'static spec::DenseFamilyFacts,
    /// Checkpoint tensor naming for the emitter's weight argument order.
    pub weight_scheme: WeightScheme,
    pub qkv_bias: Switch,
    pub o_bias: Switch,
    pub mlp_bias: Switch,
    pub mlp: Mlp,
    /// The checkpoint fuses q/k/v into one tensor the loader row-slices.
    pub fused_qkv: bool,
    /// The checkpoint fuses gate/up into one tensor the loader row-slices.
    pub fused_gate_up: bool,
    /// `Some(default)` reads `partial_rotary_factor` and rotates only that
    /// fraction of each head.
    pub partial_rotary: Option<f64>,
    /// Whether the family's query/key norm is on (`Off` for a family whose
    /// facts carry none).
    pub qk_norm: Switch,
    /// A config key that overrides the facts' RoPE layout (`true` selects the
    /// interleaved layout).
    pub rope_interleaved_key: Option<&'static str>,
    /// Rewrites a config with family-specific field names into the Hugging
    /// Face Llama names before any field is read.
    pub canonicalize: Option<Canonicalize>,
    pub reader: Option<Reader>,
}

/// What a row resolves to for one config: the per-family values of
/// [`Config`](super::config::Config).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct DenseSettings {
    pub weight_scheme: WeightScheme,
    pub qkv_bias: bool,
    pub attn_o_bias: bool,
    pub mlp_bias: bool,
    pub tie_default: bool,
    pub norm_style: NormStyle,
    pub layernorm: bool,
    pub norm_bias: bool,
    pub norm_weightless: bool,
    pub parallel_block: bool,
    pub qk_norm: Option<QkNorm>,
    pub qk_norm_after_rope: bool,
    pub rope_interleaved: bool,
    pub rotary_dim: Option<usize>,
    pub rope_on_sliding_only: bool,
    pub rope_base: spec::RopeBase,
    pub dense_mlp: bool,
    pub fused_qkv: bool,
    pub fused_gate_up: bool,
    pub sliding_window: Option<usize>,
    pub sliding_pattern: usize,
    pub attention_multiplier: Option<f64>,
    pub embedding_multiplier: Option<f32>,
    pub residual_multiplier: Option<f32>,
    pub logit_mul: Option<f32>,
    pub logit_div: Option<f32>,
    /// Scale the input embeddings by `sqrt(hidden)`.
    pub embed_scale: bool,
    /// GeGLU (`gelu_pytorch_tanh`) gated MLP instead of SwiGLU.
    pub mlp_geglu: bool,
    pub final_logit_softcap: Option<f32>,
    /// The plain RoPE base of the layers on the local table.
    pub rope_local_base: Option<f64>,
    /// The per-layer attention table of a heterogeneous family (#4199).
    pub layer_attn_table: Option<Vec<LayerAttn>>,
    pub value_norm: bool,
    pub layer_scalar: bool,
    /// Per-layer input embeddings (#4234).
    pub per_layer_input: Option<PerLayerInput>,
    /// Each layer's MLP width, when the layers differ (#4234).
    pub layer_mlp_widths: Option<Vec<usize>>,
    /// The position-dependent query scale (Llama 4, Ministral 3).
    pub attn_temperature: Option<AttnTemperature>,
    /// A table family's MoE FFN (Gemma 4 26B-A4B, #4233).
    pub moe: Option<super::config::MoeConfig>,
}

const ATTENTION_BIAS: Switch = Switch::Keys {
    keys: &["attention_bias"],
    default: false,
};

/// The Llama row. Every other row is written as its difference from this one.
const LLAMA: DenseFamily = DenseFamily {
    model_types: &["llama"],
    label: "Llama",
    facts: &spec::LLAMA,
    weight_scheme: WeightScheme::Llama,
    qkv_bias: Switch::Off,
    o_bias: Switch::Off,
    mlp_bias: Switch::Off,
    mlp: Mlp::SwiGlu,
    fused_qkv: false,
    fused_gate_up: false,
    partial_rotary: None,
    qk_norm: Switch::Off,
    rope_interleaved_key: None,
    canonicalize: None,
    reader: Some(readers::llama),
};

/// The dense family table.
pub(super) static FAMILIES: &[DenseFamily] = &[
    LLAMA,
    // Mistral is the Llama forward with an untied head. v0.1 declares an
    // all-layer sliding window, which the reader refuses.
    DenseFamily {
        model_types: &["mistral"],
        label: "Mistral",
        facts: &spec::LLAMA_UNTIED,
        reader: Some(readers::mistral),
        ..LLAMA
    },
    // Ministral 3 and Devstral Small 2 (#4282): the Llama forward with YaRN
    // and a position-dependent query scale on every layer, which the reader
    // sets.
    DenseFamily {
        model_types: &["ministral3"],
        label: "Ministral 3",
        facts: &spec::MINISTRAL3,
        reader: Some(readers::ministral3),
        ..LLAMA
    },
    DenseFamily {
        model_types: &["minicpm"],
        label: "MiniCPM",
        facts: &spec::LLAMA_UNTIED,
        reader: Some(readers::minicpm),
        ..LLAMA
    },
    // Seed-OSS / MiMo expose the q/k/v bias as `attention_bias`, InternLM3 as
    // `qkv_bias`. MiMo's `sliding_window` is not read (served globally).
    DenseFamily {
        model_types: &["seed_oss", "mimo", "internlm3"],
        label: "Seed-OSS, MiMo, InternLM3",
        qkv_bias: Switch::Keys {
            keys: &["attention_bias", "qkv_bias"],
            default: false,
        },
        reader: None,
        ..LLAMA
    },
    // ExaOne 3.x: llama3-RoPE Llama under GPT-2-style tensor names.
    DenseFamily {
        model_types: &["exaone"],
        label: "ExaOne",
        weight_scheme: WeightScheme::Exaone,
        reader: None,
        ..LLAMA
    },
    DenseFamily {
        model_types: &["granite"],
        label: "Granite",
        qkv_bias: ATTENTION_BIAS,
        o_bias: ATTENTION_BIAS,
        mlp_bias: Switch::Keys {
            keys: &["mlp_bias"],
            default: false,
        },
        reader: Some(readers::granite),
        ..LLAMA
    },
    // Cohere: bias-free LayerNorm, a parallel block, interleaved RoPE and a
    // final logit multiply. `attention_bias` covers q/k/v and o_proj alike.
    DenseFamily {
        model_types: &["cohere"],
        label: "Cohere",
        facts: &spec::COHERE,
        qkv_bias: ATTENTION_BIAS,
        o_bias: ATTENTION_BIAS,
        reader: Some(readers::cohere),
        ..LLAMA
    },
    // Cohere2 adds a sliding-window schedule whose full layers skip RoPE.
    DenseFamily {
        model_types: &["cohere2"],
        label: "Cohere2",
        facts: &spec::COHERE,
        qkv_bias: ATTENTION_BIAS,
        o_bias: ATTENTION_BIAS,
        reader: Some(readers::cohere2),
        ..LLAMA
    },
    DenseFamily {
        model_types: &["stablelm"],
        label: "StableLM",
        facts: &spec::STABLELM,
        qkv_bias: Switch::Keys {
            keys: &["use_qkv_bias"],
            default: false,
        },
        partial_rotary: Some(0.25),
        reader: Some(readers::stablelm),
        ..LLAMA
    },
    DenseFamily {
        model_types: &["starcoder2"],
        label: "StarCoder2",
        facts: &spec::STARCODER2,
        qkv_bias: USE_BIAS,
        o_bias: USE_BIAS,
        mlp_bias: USE_BIAS,
        mlp: Mlp::DenseGelu,
        reader: None,
        ..LLAMA
    },
    DenseFamily {
        model_types: &["ernie4_5"],
        label: "ERNIE-4.5",
        facts: &spec::ERNIE4_5,
        reader: Some(readers::ernie4_5),
        ..LLAMA
    },
    // EXAONE 4 names its two post-norms as OLMo 2 does, so the Llama scheme
    // already has them.
    DenseFamily {
        model_types: &["exaone4"],
        label: "EXAONE-4",
        facts: &spec::EXAONE4,
        qk_norm: Switch::On,
        reader: Some(readers::exaone4),
        ..LLAMA
    },
    DenseFamily {
        model_types: &["hunyuan_v1_dense"],
        label: "HunYuan-Dense",
        facts: &spec::HUNYUAN_V1_DENSE,
        weight_scheme: WeightScheme::Hunyuan,
        qkv_bias: ATTENTION_BIAS,
        o_bias: ATTENTION_BIAS,
        mlp_bias: Switch::Keys {
            keys: &["mlp_bias"],
            default: false,
        },
        qk_norm: Switch::Keys {
            keys: &["use_qk_norm"],
            default: spec::HUNYUAN_USE_QK_NORM_DEFAULT,
        },
        reader: None,
        ..LLAMA
    },
    // OLMo (`hf_olmo`): its own config field names, fused projections and no
    // norm tensors.
    DenseFamily {
        model_types: &["olmo"],
        label: "OLMo",
        facts: &spec::OLMO,
        weight_scheme: WeightScheme::Olmo,
        fused_qkv: true,
        fused_gate_up: true,
        canonicalize: Some(readers::olmo_canonicalize),
        reader: None,
        ..LLAMA
    },
    // GLM-4: q/k/v bias without an o_proj bias, a fused gate/up projection and
    // RoPE on the first `partial_rotary_factor` of each head.
    DenseFamily {
        model_types: &["glm4"],
        label: "GLM-4",
        facts: &spec::GLM4,
        weight_scheme: WeightScheme::Glm4,
        qkv_bias: Switch::Keys {
            keys: &["attention_bias"],
            default: spec::GLM4_ATTENTION_BIAS_DEFAULT,
        },
        fused_gate_up: true,
        partial_rotary: Some(0.5),
        rope_interleaved_key: Some("rope_traditional"),
        reader: None,
        ..LLAMA
    },
    // Gemma 4 text decoder (#4199): sandwich blocks whose attention shape
    // differs per layer; the reader builds the per-layer table.
    DenseFamily {
        model_types: &["gemma4_text", "gemma4_unified_text"],
        label: "Gemma 4",
        facts: &spec::GEMMA4,
        qk_norm: Switch::On,
        reader: Some(super::gemma4_config::gemma4),
        ..LLAMA
    },
];

const USE_BIAS: Switch = Switch::Keys {
    keys: &["use_bias"],
    default: true,
};

/// The row serving `model_type`.
pub(super) fn lookup(model_type: Option<&str>) -> Option<&'static DenseFamily> {
    let model_type = model_type?;
    FAMILIES
        .iter()
        .find(|family| family.model_types.contains(&model_type))
}

/// The Llama 4 text decoder's attention block (#4201): the Llama block with
/// interleaved RoPE, the per-layer chunked / NoPE table, the weightless q/k
/// norm and the temperature tuning, read by
/// [`super::llama4_config::llama4`]. Its MoE FFN is built by
/// [`super::moe_families::llama4`], so the row is not in [`FAMILIES`].
static LLAMA4: DenseFamily = DenseFamily {
    model_types: &["llama4_text"],
    label: "Llama 4",
    facts: &spec::LLAMA4,
    weight_scheme: WeightScheme::Llama4,
    qkv_bias: ATTENTION_BIAS,
    o_bias: ATTENTION_BIAS,
    qk_norm: Switch::Keys {
        keys: &["use_qk_norm"],
        default: true,
    },
    reader: Some(super::llama4_config::llama4),
    ..LLAMA
};

/// The row whose attention block `model_type` uses. A table family is its own
/// row; GraniteMoE (#4196) is the Granite block (biases and the four scalar
/// multipliers) with the MoE FFN that [`super::moe_families`] builds in place
/// of the dense MLP, so it resolves through the Granite row without being a
/// dense family itself. Llama 4 (#4201) resolves to its own block row the
/// same way.
pub(super) fn block_lookup(model_type: Option<&str>) -> Option<&'static DenseFamily> {
    match model_type {
        Some("granitemoe") => lookup(Some("granite")),
        Some("llama4_text") => Some(&LLAMA4),
        other => lookup(other),
    }
}

/// The table's family names, for the unsupported-family message.
pub(super) fn supported_labels() -> String {
    FAMILIES
        .iter()
        .map(|family| family.label)
        .collect::<Vec<_>>()
        .join(", ")
}

impl DenseFamily {
    /// Resolve the row against one config.
    pub(super) fn settings(&self, input: &FamilyInput<'_>) -> Result<DenseSettings, String> {
        let facts = self.facts;
        let (norm_style, parallel_block) = match facts.block {
            spec::BlockLayout::PreNorm => (NormStyle::Plain, false),
            spec::BlockLayout::Parallel => (NormStyle::Plain, true),
            spec::BlockLayout::PostNorm => (NormStyle::OlmoPost, false),
            spec::BlockLayout::Sandwich => (NormStyle::GemmaFf, false),
            other => {
                return Err(format!(
                    "no OpenXLA graph variant for block layout {other:?}"
                ));
            }
        };
        let (layernorm, norm_bias, norm_weightless) = match facts.norm {
            spec::NormKind::Rms => (false, false, false),
            spec::NormKind::LayerNorm { bias } => (true, bias, false),
            spec::NormKind::NonParametricLayerNorm => (true, false, true),
            other => return Err(format!("no OpenXLA graph variant for norm kind {other:?}")),
        };
        let qk = facts.qk_norm.filter(|_| self.qk_norm.resolve(input.config));
        let rope_interleaved = self
            .rope_interleaved_key
            .and_then(|key| input.bool(key))
            .unwrap_or(facts.rope_layout == spec::RopeLayout::Interleaved);
        let rotary_dim = match self.partial_rotary {
            None => None,
            Some(default) => {
                let factor = input.number("partial_rotary_factor").unwrap_or(default);
                if !(factor.is_finite() && factor > 0.0) {
                    return Err(format!(
                        "{} `partial_rotary_factor = {factor}` must be a positive number",
                        self.label
                    ));
                }
                if factor < 1.0 {
                    let width = (input.head_dim as f64 * factor) as usize;
                    if width == 0 || !width.is_multiple_of(2) {
                        return Err(format!(
                            "{} `partial_rotary_factor = {factor}` rotates {width} of \
                             {} head dimensions; the rotated width must be even and positive",
                            self.label, input.head_dim
                        ));
                    }
                    Some(width)
                } else {
                    None
                }
            }
        };
        let mut settings = DenseSettings {
            weight_scheme: self.weight_scheme,
            qkv_bias: self.qkv_bias.resolve(input.config),
            attn_o_bias: self.o_bias.resolve(input.config),
            mlp_bias: self.mlp_bias.resolve(input.config),
            tie_default: facts.tie_default,
            norm_style,
            layernorm,
            norm_bias,
            norm_weightless,
            parallel_block,
            qk_norm: qk.map(|qk| QkNorm {
                per_head: qk.per_head,
                one_plus: false,
                weightless: false,
                rope_layers_only: false,
            }),
            qk_norm_after_rope: qk.is_some_and(|qk| qk.after_rope),
            rope_interleaved,
            rotary_dim,
            rope_on_sliding_only: false,
            rope_base: facts.rope_base,
            dense_mlp: self.mlp == Mlp::DenseGelu,
            fused_qkv: self.fused_qkv,
            fused_gate_up: self.fused_gate_up,
            sliding_window: None,
            sliding_pattern: 2,
            attention_multiplier: None,
            embedding_multiplier: None,
            residual_multiplier: None,
            logit_mul: None,
            logit_div: None,
            embed_scale: false,
            mlp_geglu: false,
            final_logit_softcap: None,
            rope_local_base: None,
            layer_attn_table: None,
            value_norm: false,
            layer_scalar: false,
            per_layer_input: None,
            layer_mlp_widths: None,
            attn_temperature: None,
            moe: None,
        };
        if let Some(reader) = self.reader {
            reader(input, &mut settings)?;
        }
        Ok(settings)
    }
}

#[cfg(test)]
#[path = "dense_family_tests.rs"]
mod tests;
