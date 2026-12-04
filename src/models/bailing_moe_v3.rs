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

//! Ling-3.0 / Bailing V3 (`BailingMoeV3ForCausalLM`): Kimi delta attention
//! (KDA) interleaved with head-gated absorbed MLA, feeding the Bailing
//! group-limited sigmoid MoE.
//!
//! Ported from mlx-lm's
//! [`bailing_moe_v3`](https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/bailing_moe_v3)
//! (ml-explore/mlx-lm#1711). The checkpoints declare `model_type:
//! "bailing_hybrid"`, the same string as Ling-2.6-flash
//! ([`crate::models::bailing_hybrid`]), so detection dispatches on
//! `architectures[0]` (`BailingMoeV3ForCausalLM`); see
//! [`crate::models::detection::bailing_hybrid_model_type`].
//!
//! # Layer kinds
//!
//! - Every `layer_group_size`-th layer, and every layer of a trailing partial
//!   group, is **absorbed MLA** with a per-head sigmoid output gate
//!   (`g_proj: hidden -> num_heads`). The MLA math is `bailing_hybrid`'s: RoPE
//!   with `traditional = true` (`rope_interleave`), the `kv_b_proj` pre-split
//!   into `embed_q` / `unembed_out`, the latent pair in a [`KVCache`].
//! - Every other layer is **KDA**: `q/k/v_proj`, each followed by a depthwise
//!   causal short conv and SiLU, L2-normalized q/k, a per-dimension decay gate
//!   from a direct `f_proj` (no LoRA) with the lower-bounded form
//!   `exp(kda_lower_bound * sigmoid(exp(A_log) * (a + dt_bias)))`, `beta =
//!   sigmoid(b_proj(x))` in float32, the gated delta recurrence, then
//!   `o_proj(o_norm(y) * sigmoid(g_proj(x)))`. The recurrent state is the
//!   four-slot Kimi Linear layout (three conv tails plus the delta state).
//! - Layers below `first_k_dense_replace` use a dense SwiGLU MLP; the rest the
//!   Bailing sparse block with a `-inf` group mask (see
//!   [`crate::models::switch_layers::GroupMaskFill::NegInf`]), the router run
//!   in float32 on a float32 input, top-k weights always normalized, and one
//!   shared expert.
//!
//! # State
//!
//! The KDA layers hold [`LayerState::Recurrent`] and the MLA layers
//! [`LayerState::Kv`], on the scheduler-owned layer-state contract (ADR 0010)
//! that Kimi Linear uses; the id-less single-sequence run keeps its own
//! fallback rows. Padded prefill is declined (the recurrent state would absorb
//! the pad tokens) and multi-row decode runs each row against its own state.
//!
//! # Checkpoint layouts
//!
//! [`sanitize_weights`] accepts the HF layout (`inclusionAI/Ling-3.0-tiny`:
//! per-expert `mlp.experts.{e}.*`, dense `kv_b_proj`, raw `[C, 1, K]` conv
//! weights, a KDA `attention.dense` from transformers 5), the mlx-lm conversion
//! layout (`switch_mlp.*`, split `embed_q` / `unembed_out`, `[C, K, 1]` conv
//! weights) and the `rapid-mlx/Ling-3.0-tiny-MLX-4bit` layout (pre-stacked
//! `mlp.experts.{proj}`, `*_conv1d.conv.weight`, an affine-quantized
//! `kv_b_proj`). A quantized `kv_b_proj` is dequantized and split into dense
//! planes, as the Kimi Linear sanitizer does; mlx-lm refuses it.
//!
//! # Not supported yet
//!
//! Ling-3.1-flash runs on this stack but needs per-layer clipped SwiGLU
//! (`expert_swiglu_limit_list`), an element-wise MLA gate and the oQ key
//! layout; [`ModelArgs::validate`] refuses those configs by name, along with
//! the reference's optional variants mlx-lm silently ignores.

use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, RecurrentState, SequenceId,
};
use mlxcel_core::dtype;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{KVCache, MultiLinear, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::slice_axis;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

use crate::models::bailing_hybrid::{
    Quantization, TokenIdField, is_mtp_layer_key, mla_attention_scale, validate_mlp,
    validate_multi_linear, validate_norm, validate_projection, validate_quantized_packing,
};
use crate::models::bailing_moe::{
    BailingMoeGate, BailingMoeMLP, ScoreFunction, router_prefix, validate_routed_experts,
};
use crate::models::gated_delta::{
    QK_L2NORM_EPS, gated_delta_update_with_lower_bound, normalize_qk,
};
use crate::models::gpt2::{dim_eq, validate_embedding_table};
use crate::models::kimi_linear::{KimiDeltaCache, ShortConv1d, decompose_kv_b_proj};
use crate::models::mla_rope::MlaRope;
use crate::models::model_owned::KvCacheLayerModes;
use crate::models::switch_layers::{GroupMaskFill, SwitchGLU, fused_moe_enabled};

/// The KDA tensor slots of a recurrent layer, in snapshot order. The same four
/// slots, in the same order, as Kimi Linear's.
const BAILING_V3_SLOTS: [&str; 4] = ["q_conv_state", "k_conv_state", "v_conv_state", "ssm_state"];

/// The `architectures[0]` this module implements.
pub const BAILING_MOE_V3_ARCHITECTURE: &str = "BailingMoeV3ForCausalLM";

/// The only MLA output-gate granularity this port implements. Ling-3.1 also
/// declares `element_wise` and `null`, which are refused by name until they
/// are ported.
const HEAD_WISE_GATE: &str = "head_wise";

// Configuration.

/// `bailing_hybrid` + `BailingMoeV3ForCausalLM` `config.json`.
///
/// Field-for-field mlx-lm's `bailing_moe_v3.ModelArgs`, plus the reference
/// flags that select variants mlx-lm does not implement. Those are parsed so
/// [`ModelArgs::validate`] can refuse them by name; mlx-lm ignores them.
///
/// Every optional field takes mlx-lm's default (`head_dim` 128,
/// `moe_shared_expert_intermediate_size` 512, `q_lora_rank` 256, ...). The
/// layer counts and widths mlx-lm also defaults, to Ling-3.0-tiny's values, are
/// required here instead: a config that omits one is refused at parse time
/// rather than sized as Ling-3.0-tiny.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    /// Width of one shared expert. The shared MLP is `num_shared_experts`
    /// times this wide (upstream multiplies, unlike `bailing_hybrid`'s `or`).
    /// Absent means upstream's 512.
    #[serde(default = "default_shared_expert_width")]
    pub moe_shared_expert_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_one")]
    pub num_shared_experts: usize,
    #[serde(default = "default_one")]
    pub first_k_dense_replace: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub layer_group_size: usize,
    /// KDA head width. Absent means upstream's 128, not `hidden_size /
    /// num_attention_heads`.
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// `null` selects a direct `q_proj` on the MLA layers. Absent means
    /// upstream's 256 (the `q_a_proj` / `q_b_proj` pair).
    #[serde(default = "default_q_lora_rank")]
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "default_conv_kernel")]
    pub short_conv_kernel_size: usize,
    #[serde(default = "default_kda_lower_bound")]
    pub kda_lower_bound: f32,
    #[serde(default = "default_true")]
    pub kda_safe_gate: bool,
    #[serde(default = "default_true")]
    pub no_kda_lora: bool,
    #[serde(default)]
    pub use_kda_lora: bool,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<HashMap<String, serde_json::Value>>,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_true")]
    pub rope_interleave: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_score_function")]
    pub score_function: String,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_true")]
    pub moe_router_enable_expert_bias: bool,
    /// MLA output-gate granularity. Absent and `"head_wise"` are this port.
    #[serde(default)]
    pub gated_attention_proj_granularity_type: Option<String>,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,

    // Reference variants that are refused rather than silently ignored.
    #[serde(default)]
    pub expert_swiglu_limit_list: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub share_expert_swiglu_limit_list: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub scale_router_input: bool,
    #[serde(default)]
    pub up_proj_norm: bool,
    #[serde(default)]
    pub value_norm: bool,
    #[serde(default, rename = "use_nGPT")]
    pub use_ngpt: bool,
    #[serde(default)]
    pub use_mla_nope: bool,

    #[serde(default)]
    pub eos_token_id: Option<TokenIdField>,
    #[serde(default)]
    pub quantization: Option<Quantization>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

fn default_model_type() -> String {
    "bailing_hybrid".to_string()
}
fn default_one() -> usize {
    1
}
fn default_true() -> bool {
    true
}
fn default_conv_kernel() -> usize {
    4
}
fn default_head_dim() -> usize {
    128
}
fn default_shared_expert_width() -> usize {
    512
}
fn default_q_lora_rank() -> Option<usize> {
    Some(256)
}
fn default_kda_lower_bound() -> f32 {
    -5.0
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    6_000_000.0
}
fn default_max_position_embeddings() -> usize {
    131_072
}
fn default_score_function() -> String {
    "sigmoid".to_string()
}

/// Upper bounds on the architecture scalars a config may declare. The same
/// ceilings `bailing_hybrid` uses: `config.json` is untrusted input, and each
/// sits orders of magnitude above Ling-3.0-tiny (24 layers, `hidden_size`
/// 1536, 128 experts) and Ling-3.1-flash (72 layers, 4096, 512 experts).
const MAX_NUM_HIDDEN_LAYERS: usize = 1024;
const MAX_HIDDEN_SIZE: usize = 65_536;
const MAX_NUM_ATTENTION_HEADS: usize = 4096;
const MAX_HEAD_DIM: usize = 8192;
const MAX_INTERMEDIATE_SIZE: usize = 1 << 22;
const MAX_MAX_POSITION_EMBEDDINGS: usize = 1 << 22;
const MAX_VOCAB_SIZE: usize = 1 << 24;
const MAX_NUM_EXPERTS: usize = 4096;
const MAX_NUM_SHARED_EXPERTS: usize = 1024;
/// The short conv keeps `kernel - 1` rows per projection per sequence.
const MAX_CONV_KERNEL: usize = 64;

impl ModelArgs {
    /// KDA head width.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// `num_attention_heads * head_dim`, the width of every KDA projection.
    pub fn kda_projection_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim()
    }

    /// `qk_nope_head_dim + qk_rope_head_dim`, the MLA query/key row width.
    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Whether layer `layer_idx` is KDA, upstream's `_is_kda_layer`:
    ///
    /// ```text
    /// not ((layer_idx + 1) % layer_group_size == 0
    ///      or layer_idx >= num_hidden_layers // layer_group_size * layer_group_size)
    /// ```
    ///
    /// The second clause makes every layer of a trailing partial group MLA.
    pub fn is_kda_layer(&self, layer_idx: usize) -> bool {
        if self.layer_group_size == 0 {
            return false;
        }
        !((layer_idx + 1).is_multiple_of(self.layer_group_size)
            || layer_idx >= self.num_hidden_layers / self.layer_group_size * self.layer_group_size)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        layer_idx >= self.first_k_dense_replace
    }

    /// The shared MLP's width: upstream's
    /// `moe_shared_expert_intermediate_size * num_shared_experts`.
    pub fn shared_expert_intermediate_size(&self) -> usize {
        self.moe_shared_expert_intermediate_size
            .saturating_mul(self.num_shared_experts)
    }

    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_id
            .as_ref()
            .map(TokenIdField::ids)
            .unwrap_or_default()
    }

    /// The MLA attention scale, `qk_head_dim ** -0.5` with the YaRN magnitude
    /// folded in as upstream's `apply_yarn_mscale` does.
    pub fn attention_scale(&self) -> f32 {
        mla_attention_scale(self.q_head_dim(), self.rope_scaling.as_ref())
    }

    /// Reject a `config.json` that cannot describe this stack, or that selects
    /// a variant this port does not implement, before any field sizes an
    /// allocation, divides, or reaches an MLX kernel.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_unsupported()?;
        if self.num_attention_heads == 0 || self.num_attention_heads > MAX_NUM_ATTENTION_HEADS {
            return Err(format!(
                "Bailing V3 num_attention_heads ({}) must be between 1 and \
                 {MAX_NUM_ATTENTION_HEADS}",
                self.num_attention_heads
            ));
        }
        if self.hidden_size == 0 || self.hidden_size > MAX_HIDDEN_SIZE {
            return Err(format!(
                "Bailing V3 hidden_size ({}) must be between 1 and {MAX_HIDDEN_SIZE}",
                self.hidden_size
            ));
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || head_dim > MAX_HEAD_DIM {
            return Err(format!(
                "Bailing V3 head_dim ({head_dim}) must be between 1 and {MAX_HEAD_DIM}"
            ));
        }
        if self.num_hidden_layers == 0 || self.num_hidden_layers > MAX_NUM_HIDDEN_LAYERS {
            return Err(format!(
                "Bailing V3 num_hidden_layers ({}) must be between 1 and {MAX_NUM_HIDDEN_LAYERS}",
                self.num_hidden_layers
            ));
        }
        if self.layer_group_size == 0 {
            return Err(
                "Bailing V3 layer_group_size must be at least 1; it is the modulus that selects \
                 the MLA layers, and 0 would divide by zero"
                    .to_string(),
            );
        }
        if self.short_conv_kernel_size == 0 || self.short_conv_kernel_size > MAX_CONV_KERNEL {
            return Err(format!(
                "Bailing V3 short_conv_kernel_size ({}) must be between 1 and {MAX_CONV_KERNEL}",
                self.short_conv_kernel_size
            ));
        }
        if !self.kda_lower_bound.is_finite() || self.kda_lower_bound > 0.0 {
            return Err(format!(
                "Bailing V3 kda_lower_bound ({}) must be a finite number at most 0; the decay \
                 gate is exp(kda_lower_bound * sigmoid(..)), which a positive bound turns into \
                 a growth factor",
                self.kda_lower_bound
            ));
        }
        for (label, value, max) in [
            (
                "intermediate_size",
                self.intermediate_size,
                MAX_INTERMEDIATE_SIZE,
            ),
            (
                "moe_intermediate_size",
                self.moe_intermediate_size,
                MAX_INTERMEDIATE_SIZE,
            ),
            (
                "moe_shared_expert_intermediate_size",
                self.moe_shared_expert_intermediate_size,
                MAX_INTERMEDIATE_SIZE,
            ),
            ("vocab_size", self.vocab_size, MAX_VOCAB_SIZE),
            (
                "max_position_embeddings",
                self.max_position_embeddings,
                MAX_MAX_POSITION_EMBEDDINGS,
            ),
        ] {
            if value == 0 || value > max {
                return Err(format!(
                    "Bailing V3 {label} ({value}) must be between 1 and {max}"
                ));
            }
        }
        if self.first_k_dense_replace > self.num_hidden_layers {
            return Err(format!(
                "Bailing V3 first_k_dense_replace ({}) must not exceed num_hidden_layers ({})",
                self.first_k_dense_replace, self.num_hidden_layers
            ));
        }
        for (label, value) in [
            ("kv_lora_rank", self.kv_lora_rank),
            ("qk_rope_head_dim", self.qk_rope_head_dim),
            ("qk_nope_head_dim", self.qk_nope_head_dim),
            ("v_head_dim", self.v_head_dim),
        ] {
            if value == 0 || value > MAX_HEAD_DIM {
                return Err(format!(
                    "Bailing V3 {label} ({value}) must be between 1 and {MAX_HEAD_DIM}"
                ));
            }
        }
        if !self.qk_rope_head_dim.is_multiple_of(2) {
            return Err(format!(
                "Bailing V3 qk_rope_head_dim ({}) must be even; the MLA layers rotate channel \
                 pairs, and MLX throws on an odd rope `dims`",
                self.qk_rope_head_dim
            ));
        }
        if let Some(rank) = self.q_lora_rank
            && (rank == 0 || rank > MAX_HIDDEN_SIZE)
        {
            return Err(format!(
                "Bailing V3 q_lora_rank ({rank}) must be between 1 and {MAX_HIDDEN_SIZE}, or null \
                 for a direct q_proj"
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!(
                "Bailing V3 rope_theta ({}) must be a finite positive number",
                self.rope_theta
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!(
                "Bailing V3 rms_norm_eps ({}) must be a finite positive number",
                self.rms_norm_eps
            ));
        }
        self.validate_routing()?;
        if let Some(quantization) = self.quantization.as_ref() {
            mlxcel_core::layers::validate_quantization_params(
                quantization.group_size,
                quantization.bits,
            )
            .map_err(|e| format!("Bailing V3 config.json: {e}"))?;
        }
        Ok(())
    }

    fn validate_routing(&self) -> Result<(), String> {
        if self.num_experts == 0 || self.num_experts > MAX_NUM_EXPERTS {
            return Err(format!(
                "Bailing V3 num_experts ({}) must be between 1 and {MAX_NUM_EXPERTS}",
                self.num_experts
            ));
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts {
            return Err(format!(
                "Bailing V3 num_experts_per_tok ({}) must be between 1 and num_experts ({})",
                self.num_experts_per_tok, self.num_experts
            ));
        }
        if self.n_group == 0 || !self.num_experts.is_multiple_of(self.n_group) {
            return Err(format!(
                "Bailing V3 n_group ({}) must be at least 1 and divide num_experts ({}); grouped \
                 routing reshapes the score row into n_group equal groups",
                self.n_group, self.num_experts
            ));
        }
        if self.topk_group == 0 || self.topk_group > self.n_group {
            return Err(format!(
                "Bailing V3 topk_group ({}) must be between 1 and n_group ({})",
                self.topk_group, self.n_group
            ));
        }
        // The kept groups must hold at least `top_k` experts, or the top-k
        // selection would have to pick a `-inf` (dropped) expert.
        let kept = self.topk_group * (self.num_experts / self.n_group);
        if self.num_experts_per_tok > kept {
            return Err(format!(
                "Bailing V3 num_experts_per_tok ({}) exceeds the {kept} experts that topk_group \
                 ({}) of n_group ({}) groups keep",
                self.num_experts_per_tok, self.topk_group, self.n_group
            ));
        }
        if !self.routed_scaling_factor.is_finite() {
            return Err(format!(
                "Bailing V3 routed_scaling_factor ({}) must be finite",
                self.routed_scaling_factor
            ));
        }
        if self.num_shared_experts > MAX_NUM_SHARED_EXPERTS {
            return Err(format!(
                "Bailing V3 num_shared_experts ({}) must not exceed {MAX_NUM_SHARED_EXPERTS}",
                self.num_shared_experts
            ));
        }
        Ok(())
    }

    /// Refuse, by name, every config switch that selects a reference variant
    /// this port (and mlx-lm, which ignores them) does not implement. Loading
    /// any of them on this decoder still produces fluent text, which is why
    /// they are errors rather than warnings.
    fn validate_unsupported(&self) -> Result<(), String> {
        let refuse = |what: &str| {
            Err(format!(
                "Bailing V3 (Ling-3.0) config sets {what}, which this port does not implement; \
                 loading it would run a different computation than the checkpoint was trained \
                 with"
            ))
        };
        if self.use_kda_lora || !self.no_kda_lora {
            return refuse("use_kda_lora = true / no_kda_lora = false (LoRA KDA gates)");
        }
        if !self.kda_safe_gate {
            return refuse("kda_safe_gate = false (the softplus KDA gate)");
        }
        if !self.rope_interleave {
            return refuse("rope_interleave = false (non-interleaved MLA RoPE)");
        }
        if self.scale_router_input {
            return refuse("scale_router_input = true");
        }
        if self.up_proj_norm {
            return refuse("up_proj_norm = true");
        }
        if self.value_norm {
            return refuse("value_norm = true");
        }
        if self.use_ngpt {
            return refuse("use_nGPT = true");
        }
        if self.use_mla_nope {
            return refuse("use_mla_nope = true");
        }
        if !self.norm_topk_prob {
            return refuse("norm_topk_prob = false (unnormalized top-k router weights)");
        }
        if self.score_function != "sigmoid" {
            return refuse(&format!(
                "score_function = {:?} (only the sigmoid router)",
                self.score_function
            ));
        }
        if let Some(kind) = self.gated_attention_proj_granularity_type.as_deref()
            && kind != HEAD_WISE_GATE
        {
            return refuse(&format!(
                "gated_attention_proj_granularity_type = {kind:?} (only the head_wise MLA gate; \
                 the Ling-3.1 element_wise gate is not ported)"
            ));
        }
        for (label, list) in [
            ("expert_swiglu_limit_list", &self.expert_swiglu_limit_list),
            (
                "share_expert_swiglu_limit_list",
                &self.share_expert_swiglu_limit_list,
            ),
        ] {
            if let Some(entries) = list
                && let Some(entry) = entries
                    .iter()
                    .find(|entry| entry.as_f64().is_none_or(|limit| limit != 0.0))
            {
                return refuse(&format!(
                    "{label} with a non-zero entry ({entry}) (Ling-3.1 clipped SwiGLU)"
                ));
            }
        }
        Ok(())
    }
}

// Weights.

/// Upstream's `sanitize`, extended to the three checkpoint layouts in the
/// module docs. Applied before the layers are built; idempotent.
///
/// - `lm_head` is dropped when tied, and every `model.layers.N.*` with `N >=
///   num_hidden_layers` (the MTP trailer) and every top-level `mtp.*` key is
///   dropped.
/// - A pre-stacked `mlp.experts.{proj}` becomes `mlp.switch_mlp.{proj}`; the
///   HF per-expert `mlp.experts.{e}.{proj}` is left for the shared
///   [`SwitchGLU`] loader, which stacks it.
/// - An unquantized router `mlp.gate.weight` is cast to float32, upstream's
///   `x.astype(float32) @ weight.astype(float32).T`.
/// - On KDA layers `attention.dense` (transformers 5) becomes `o_proj`, and
///   each short conv becomes `attention.{q,k,v}_conv1d.weight` in MLX's
///   `[C, K, 1]` depthwise layout whichever of the raw `[C, 1, K]`, the
///   converted `[C, K, 1]` or the `.conv.weight` spelling the checkpoint ships.
/// - On MLA layers `kv_b_proj` is split by [`decompose_kv_b_proj`].
pub fn sanitize_weights(mut weights: WeightMap, args: &ModelArgs) -> Result<WeightMap, String> {
    let n_layers = args.num_hidden_layers;
    if args.tie_word_embeddings {
        for suffix in ["weight", "scales", "biases"] {
            weights.remove(&format!("lm_head.{suffix}"));
        }
    }
    let dropped: Vec<String> = weights
        .keys()
        .filter(|key| is_mtp_layer_key(key, n_layers) || key.starts_with("mtp."))
        .cloned()
        .collect();
    for key in dropped {
        weights.remove(&key);
    }

    for layer in 0..n_layers {
        let prefix = format!("model.layers.{layer}");
        let mlp = format!("{prefix}.mlp");
        if args.is_moe_layer(layer) {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                for suffix in ["weight", "scales", "biases"] {
                    if let Some(value) = weights.remove(&format!("{mlp}.experts.{proj}.{suffix}")) {
                        weights.insert(format!("{mlp}.switch_mlp.{proj}.{suffix}"), value);
                    }
                }
            }
            let router = format!("{mlp}.gate.weight");
            if !weights.contains_key(&format!("{mlp}.gate.scales"))
                && let Some(weight) = weights.get(&router)
                && mlxcel_core::array_dtype(weight) != dtype::FLOAT32
            {
                let weight = mlxcel_core::astype(weight, dtype::FLOAT32);
                weights.insert(router, weight);
            }
        }

        let attention = format!("{prefix}.attention");
        if args.is_kda_layer(layer) {
            if !weights.contains_key(&format!("{attention}.o_proj.weight")) {
                for suffix in ["weight", "scales", "biases"] {
                    if let Some(value) = weights.remove(&format!("{attention}.dense.{suffix}")) {
                        weights.insert(format!("{attention}.o_proj.{suffix}"), value);
                    }
                }
            }
            for name in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                let key = format!("{attention}.{name}.weight");
                let value = weights
                    .remove(&format!("{attention}.{name}.conv.weight"))
                    .or_else(|| weights.remove(&key));
                if let Some(value) = value {
                    let shape = mlxcel_core::array_shape(&value);
                    let value = if shape.len() == 3 && shape[2] != 1 {
                        mlxcel_core::swap_axes(&value, 1, 2)
                    } else {
                        value
                    };
                    weights.insert(key, value);
                }
            }
        } else {
            decompose_kv_b_proj(
                &mut weights,
                &attention,
                layer,
                args.num_attention_heads as i32,
                args.qk_nope_head_dim as i32,
                args.v_head_dim as i32,
                args.kv_lora_rank as i32,
            )?;
        }
    }
    Ok(weights)
}

/// The shape check on a per-head vector (`A_log`, `dt_bias`) or conv weight,
/// by element count: the checkpoints store `A_log` as `[H]` or `[1, 1, H, 1]`.
fn validate_numel(weights: &WeightMap, key: &str, expected: usize) -> Result<(), String> {
    let value = weights
        .get(key)
        .ok_or_else(|| format!("Weight not found: {key}"))?;
    let shape = mlxcel_core::array_shape(value);
    let numel: i64 = shape.iter().map(|&d| i64::from(d)).product();
    if numel != expected as i64 {
        return Err(format!(
            "unexpected {key} shape {shape:?}: expected {expected} entries"
        ));
    }
    Ok(())
}

/// Reject a sanitized checkpoint whose tensor shapes disagree with
/// `config.json` before any of them reaches MLX. A wrong axis would otherwise
/// abort inside an MLX reshape or matmul at the first forward pass.
pub fn validate_weights(weights: &WeightMap, args: &ModelArgs) -> Result<(), String> {
    let hidden = args.hidden_size;
    let group_size = args.group_size();
    let bits = args.bits();
    let heads = args.num_attention_heads;
    let head_dim = args.head_dim();
    let width = args.kda_projection_dim();
    let kernel = args.short_conv_kernel_size;

    validate_norm(weights, "model.norm.weight", hidden)?;
    validate_quantized_packing(weights, "model.word_embeddings", hidden, group_size, bits)?;
    if !args.tie_word_embeddings {
        validate_projection(
            weights,
            "lm_head",
            args.vocab_size,
            hidden,
            group_size,
            bits,
        )?;
    }

    for layer in 0..args.num_hidden_layers {
        let prefix = format!("model.layers.{layer}");
        let attention = format!("{prefix}.attention");
        if args.is_kda_layer(layer) {
            for (name, out, inp) in [
                ("q_proj", width, hidden),
                ("k_proj", width, hidden),
                ("v_proj", width, hidden),
                ("f_proj", width, hidden),
                ("g_proj", width, hidden),
                ("b_proj", heads, hidden),
                ("o_proj", hidden, width),
            ] {
                validate_projection(
                    weights,
                    &format!("{attention}.{name}"),
                    out,
                    inp,
                    group_size,
                    bits,
                )?;
            }
            for name in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                let key = format!("{attention}.{name}.weight");
                let conv = weights
                    .get(&key)
                    .ok_or_else(|| format!("Weight not found: {key}"))?;
                let shape = mlxcel_core::array_shape(conv);
                if shape.len() != 3
                    || !dim_eq(shape[0], width)
                    || !dim_eq(shape[1], kernel)
                    || shape[2] != 1
                {
                    return Err(format!(
                        "unexpected {key} shape {shape:?}: expected [{width}, {kernel}, 1] \
                         (depthwise conv over num_attention_heads * head_dim channels, kernel \
                         short_conv_kernel_size)"
                    ));
                }
            }
            validate_numel(weights, &format!("{attention}.A_log"), heads)?;
            validate_numel(weights, &format!("{attention}.dt_bias"), width)?;
            validate_norm(weights, &format!("{attention}.o_norm.weight"), head_dim)?;
        } else {
            if let Some(rank) = args.q_lora_rank {
                validate_projection(
                    weights,
                    &format!("{attention}.q_a_proj"),
                    rank,
                    hidden,
                    group_size,
                    bits,
                )?;
                validate_norm(weights, &format!("{attention}.q_a_layernorm.weight"), rank)?;
                validate_projection(
                    weights,
                    &format!("{attention}.q_b_proj"),
                    heads * args.q_head_dim(),
                    rank,
                    group_size,
                    bits,
                )?;
            } else {
                validate_projection(
                    weights,
                    &format!("{attention}.q_proj"),
                    heads * args.q_head_dim(),
                    hidden,
                    group_size,
                    bits,
                )?;
            }
            validate_projection(
                weights,
                &format!("{attention}.kv_a_proj_with_mqa"),
                args.kv_lora_rank + args.qk_rope_head_dim,
                hidden,
                group_size,
                bits,
            )?;
            validate_norm(
                weights,
                &format!("{attention}.kv_a_layernorm.weight"),
                args.kv_lora_rank,
            )?;
            validate_multi_linear(
                weights,
                &format!("{attention}.embed_q"),
                heads,
                args.kv_lora_rank,
                args.qk_nope_head_dim,
                group_size,
                bits,
            )?;
            validate_multi_linear(
                weights,
                &format!("{attention}.unembed_out"),
                heads,
                args.v_head_dim,
                args.kv_lora_rank,
                group_size,
                bits,
            )?;
            validate_projection(
                weights,
                &format!("{attention}.g_proj"),
                heads,
                hidden,
                group_size,
                bits,
            )?;
            validate_projection(
                weights,
                &format!("{attention}.dense"),
                hidden,
                heads * args.v_head_dim,
                group_size,
                bits,
            )?;
        }
        validate_norm(weights, &format!("{prefix}.input_layernorm.weight"), hidden)?;
        validate_norm(
            weights,
            &format!("{prefix}.post_attention_layernorm.weight"),
            hidden,
        )?;

        let mlp = format!("{prefix}.mlp");
        if args.is_moe_layer(layer) {
            let router = router_prefix(weights, &mlp)?;
            validate_projection(weights, &router, args.num_experts, hidden, group_size, bits)?;
            let key = format!("{mlp}.gate.expert_bias");
            if weights.contains_key(&key) {
                validate_numel(weights, &key, args.num_experts)?;
            }
            // The routed stack (`switch_mlp.*` after sanitize, or the HF
            // per-expert `experts.{e}.*`) against `num_experts` and the widths.
            // `SwitchGLU::from_weights` stacks per-expert tensors without a
            // declared count, so a short stack would otherwise load and the
            // router could index past it.
            validate_routed_experts(
                weights,
                &mlp,
                args.num_experts,
                hidden,
                args.moe_intermediate_size,
                group_size,
                bits,
            )?;
            if args.num_shared_experts > 0 {
                validate_mlp(
                    weights,
                    &format!("{mlp}.shared_experts"),
                    hidden,
                    args.shared_expert_intermediate_size(),
                    group_size,
                    bits,
                )?;
            }
        } else {
            validate_mlp(
                weights,
                &mlp,
                hidden,
                args.intermediate_size,
                group_size,
                bits,
            )?;
        }
    }
    Ok(())
}

fn rms_norm_from_weights(weights: &WeightMap, key: &str, eps: f32) -> Result<RMSNorm, String> {
    let weight = weights
        .get(key)
        .ok_or_else(|| format!("Weight not found: {key}"))?;
    Ok(RMSNorm::new(mlxcel_core::copy(weight), eps))
}

fn linear(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<UnifiedLinear, String> {
    UnifiedLinear::from_weights(weights, prefix, args.group_size(), args.bits())
}

/// `x` in `target` dtype, without a copy when it already is.
fn cast_to(x: &MlxArray, target: i32) -> UniquePtr<MlxArray> {
    if mlxcel_core::array_dtype(x) == target {
        mlxcel_core::copy(x)
    } else {
        mlxcel_core::astype(x, target)
    }
}

/// `sigmoid(gate)` computed in float32 and returned in `dtype`, upstream's
/// `mx.sigmoid(gate.astype(mx.float32)).astype(dtype)`. The cast is explicit
/// because mlxcel's CUDA build types bf16 with f32 as bf16.
fn sigmoid_f32_as(gate: &MlxArray, dtype: i32) -> UniquePtr<MlxArray> {
    let gate = mlxcel_core::sigmoid(&mlxcel_core::astype(gate, dtype::FLOAT32));
    cast_to(&gate, dtype)
}

// KDA.

/// Kimi delta attention with direct (no LoRA) `f_proj` / `g_proj`, upstream's
/// `BailingKDA`.
///
/// ```text
/// q, k, v = silu(conv(q_proj(x))), silu(conv(k_proj(x))), silu(conv(v_proj(x)))  [B, T, H, D]
/// q = D^-1 * l2norm(q);  k = D^-1/2 * l2norm(k)        (normalize_qk, eps 1e-6)
/// g = exp(lb * sigmoid(exp(A_log[h]) * (f_proj(x) + dt_bias[h, :])))
/// beta = sigmoid(b_proj(x).astype(f32))
/// y, S = gated_delta(q, k, v, g, beta, S)
/// out = o_proj(o_norm(y) * sigmoid(g_proj(x).astype(f32)).astype(dtype))
/// ```
struct KdaAttention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    q_conv: ShortConv1d,
    k_conv: ShortConv1d,
    v_conv: ShortConv1d,
    f_proj: UnifiedLinear,
    b_proj: UnifiedLinear,
    g_proj: UnifiedLinear,
    /// `[H, 1]` float32.
    a_log: UniquePtr<MlxArray>,
    /// `[H, D]` float32.
    dt_bias: UniquePtr<MlxArray>,
    o_norm: RMSNorm,
    o_proj: UnifiedLinear,
    num_heads: i32,
    head_dim: i32,
    lower_bound: f32,
}

impl KdaAttention {
    fn forward(&self, x: &MlxArray, cache: &mut KimiDeltaCache) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let t = shape[1];
        let per_head = [b, t, self.num_heads, self.head_dim];

        let (q, q_state) =
            self.q_conv
                .forward(&self.q_proj.forward(x), cache.q_conv_state.as_deref(), None);
        let (k, k_state) =
            self.k_conv
                .forward(&self.k_proj.forward(x), cache.k_conv_state.as_deref(), None);
        let (v, v_state) =
            self.v_conv
                .forward(&self.v_proj.forward(x), cache.v_conv_state.as_deref(), None);
        cache.q_conv_state = Some(q_state);
        cache.k_conv_state = Some(k_state);
        cache.v_conv_state = Some(v_state);

        let q = mlxcel_core::reshape(&q, &per_head);
        let k = mlxcel_core::reshape(&k, &per_head);
        let v = mlxcel_core::reshape(&v, &per_head);
        let inv_scale = (self.head_dim as f32).powf(-0.5);
        let (q, k) = normalize_qk(&q, &k, inv_scale, QK_L2NORM_EPS);

        let a = mlxcel_core::reshape(&self.f_proj.forward(x), &per_head);
        let beta_logits = mlxcel_core::reshape(&self.b_proj.forward(x), &[b, t, self.num_heads]);
        let beta_logits = cast_to(&beta_logits, dtype::FLOAT32);
        let (out, ssm) = gated_delta_update_with_lower_bound(
            &q,
            &k,
            &v,
            &a,
            &beta_logits,
            &self.a_log,
            &self.dt_bias,
            cache.ssm_state.as_deref(),
            None,
            Some(self.lower_bound),
        );
        cache.ssm_state = Some(ssm);
        cache.advance(t);

        let out = mlxcel_core::reshape(&out, &per_head);
        let normed = self.o_norm.forward(&out);
        let gate = mlxcel_core::reshape(&self.g_proj.forward(x), &per_head);
        let gate = sigmoid_f32_as(&gate, mlxcel_core::array_dtype(&normed));
        let gated = mlxcel_core::multiply(&normed, &gate);
        let gated = mlxcel_core::reshape(&gated, &[b, t, self.num_heads * self.head_dim]);
        self.o_proj.forward(&gated)
    }

    fn from_weights(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<Self, String> {
        let heads = args.num_attention_heads;
        let head_dim = args.head_dim();
        let width = args.kda_projection_dim();
        let kernel = args.short_conv_kernel_size;
        let conv = |name: &str| -> Result<ShortConv1d, String> {
            let key = format!("{prefix}.{name}.weight");
            let weight = weights
                .get(&key)
                .ok_or_else(|| format!("Weight not found: {key}"))?;
            Ok(ShortConv1d::new(mlxcel_core::copy(weight), kernel, width))
        };
        let a_log = weights
            .get(&format!("{prefix}.A_log"))
            .ok_or_else(|| format!("Weight not found: {prefix}.A_log"))?;
        let a_log = mlxcel_core::reshape(
            &mlxcel_core::astype(a_log, dtype::FLOAT32),
            &[heads as i32, 1],
        );
        let dt_bias = weights
            .get(&format!("{prefix}.dt_bias"))
            .ok_or_else(|| format!("Weight not found: {prefix}.dt_bias"))?;
        let dt_bias = mlxcel_core::reshape(
            &mlxcel_core::astype(dt_bias, dtype::FLOAT32),
            &[heads as i32, head_dim as i32],
        );
        Ok(Self {
            q_proj: linear(weights, args, &format!("{prefix}.q_proj"))?,
            k_proj: linear(weights, args, &format!("{prefix}.k_proj"))?,
            v_proj: linear(weights, args, &format!("{prefix}.v_proj"))?,
            q_conv: conv("q_conv1d")?,
            k_conv: conv("k_conv1d")?,
            v_conv: conv("v_conv1d")?,
            f_proj: linear(weights, args, &format!("{prefix}.f_proj"))?,
            b_proj: linear(weights, args, &format!("{prefix}.b_proj"))?,
            g_proj: linear(weights, args, &format!("{prefix}.g_proj"))?,
            a_log,
            dt_bias,
            o_norm: rms_norm_from_weights(
                weights,
                &format!("{prefix}.o_norm.weight"),
                args.rms_norm_eps,
            )?,
            o_proj: linear(weights, args, &format!("{prefix}.o_proj"))?,
            num_heads: heads as i32,
            head_dim: head_dim as i32,
            lower_bound: args.kda_lower_bound,
        })
    }
}

// MLA.

/// Head-gated absorbed MLA, upstream's `BailingMLA`.
///
/// `bailing_hybrid`'s `MultiLatentAttention` (a single query absorbed into
/// latent space, a multi-token step materializing per-head K and V) followed by
/// `out *= sigmoid(g_proj(x).astype(f32)).astype(dtype)[..., None]`, one gate
/// per head, before `dense`.
struct GatedMlaAttention {
    q_proj: Option<UnifiedLinear>,
    q_a_proj: Option<UnifiedLinear>,
    q_a_layernorm: Option<RMSNorm>,
    q_b_proj: Option<UnifiedLinear>,
    kv_a_proj_with_mqa: UnifiedLinear,
    kv_a_layernorm: RMSNorm,
    embed_q: MultiLinear,
    unembed_out: MultiLinear,
    g_proj: UnifiedLinear,
    dense: UnifiedLinear,
    num_heads: i32,
    q_head_dim: i32,
    qk_rope_head_dim: i32,
    qk_nope_head_dim: i32,
    v_head_dim: i32,
    kv_lora_rank: i32,
    scale: f32,
    rope: MlaRope,
}

impl GatedMlaAttention {
    fn query(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match (
            &self.q_proj,
            &self.q_a_proj,
            &self.q_a_layernorm,
            &self.q_b_proj,
        ) {
            (Some(q_proj), _, _, _) => q_proj.forward(x),
            (None, Some(q_a), Some(norm), Some(q_b)) => q_b.forward(&norm.forward(&q_a.forward(x))),
            _ => unreachable!("from_weights builds exactly one query projection form"),
        }
    }

    /// The per-head `[B, L, H, v_head_dim]` attention output, before the gate.
    fn attend(&self, x: &MlxArray, cache: &mut KVCache) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let q = mlxcel_core::reshape(&self.query(x), &[b, l, self.num_heads, self.q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim, -1);

        let compressed = self.kv_a_proj_with_mqa.forward(x);
        let latent = slice_axis(&compressed, -1, 0, self.kv_lora_rank);
        let k_pe = slice_axis(&compressed, -1, self.kv_lora_rank, -1);
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);
        let kv_latent = self.kv_a_layernorm.forward(&latent);

        // `rope_interleave` rotates consecutive pairs: `traditional = true`.
        let offset = cache.offset;
        let q_pe = self.rope.apply(&q_pe, true, offset);
        let k_pe = self.rope.apply(&k_pe, true, offset);

        let kv_latent = mlxcel_core::expand_dims(&kv_latent, 1);
        let (kv_latent, k_pe) = cache.update_and_fetch(kv_latent, k_pe);

        // A multi-token step is causal over the live window `update_and_fetch`
        // returned (MLX's bottom-right aligned causal mode), which is what
        // upstream's boolean mask on `pe_scores` selects for an unpadded row.
        let mask = mlxcel_core::mla::FoldedMask::Causal;
        let output = if l == 1 {
            let q_latent = self.embed_q.forward(&q_nope);
            let folded = mlxcel_core::mla::rope_folded_attention(
                &q_latent, &q_pe, &kv_latent, &k_pe, &kv_latent, self.scale, mask,
            );
            self.unembed_out.forward(&folded)
        } else {
            let k = self.embed_q.forward_no_transpose(&kv_latent);
            let v = self.unembed_out.forward(&kv_latent);
            mlxcel_core::mla::rope_folded_attention(&q_nope, &q_pe, &k, &k_pe, &v, self.scale, mask)
        };
        mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3])
    }

    fn forward(&self, x: &MlxArray, cache: &mut KVCache) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let output = self.attend(x, cache);
        let gate = sigmoid_f32_as(&self.g_proj.forward(x), mlxcel_core::array_dtype(&output));
        let output = mlxcel_core::multiply(&output, &mlxcel_core::expand_dims(&gate, -1));
        let output = mlxcel_core::reshape(
            &output,
            &[shape[0], shape[1], self.num_heads * self.v_head_dim],
        );
        self.dense.forward(&output)
    }

    fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        rope: MlaRope,
    ) -> Result<Self, String> {
        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) = match args.q_lora_rank {
            None => (
                Some(linear(weights, args, &format!("{prefix}.q_proj"))?),
                None,
                None,
                None,
            ),
            Some(_) => (
                None,
                Some(linear(weights, args, &format!("{prefix}.q_a_proj"))?),
                Some(rms_norm_from_weights(
                    weights,
                    &format!("{prefix}.q_a_layernorm.weight"),
                    args.rms_norm_eps,
                )?),
                Some(linear(weights, args, &format!("{prefix}.q_b_proj"))?),
            ),
        };
        let multi = |name: &str| {
            MultiLinear::from_weights(
                weights,
                &format!("{prefix}.{name}"),
                args.group_size(),
                args.bits(),
            )
        };
        Ok(Self {
            q_proj,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa: linear(weights, args, &format!("{prefix}.kv_a_proj_with_mqa"))?,
            kv_a_layernorm: rms_norm_from_weights(
                weights,
                &format!("{prefix}.kv_a_layernorm.weight"),
                args.rms_norm_eps,
            )?,
            embed_q: multi("embed_q")?,
            unembed_out: multi("unembed_out")?,
            g_proj: linear(weights, args, &format!("{prefix}.g_proj"))?,
            dense: linear(weights, args, &format!("{prefix}.dense"))?,
            num_heads: args.num_attention_heads as i32,
            q_head_dim: args.q_head_dim() as i32,
            qk_rope_head_dim: args.qk_rope_head_dim as i32,
            qk_nope_head_dim: args.qk_nope_head_dim as i32,
            v_head_dim: args.v_head_dim as i32,
            kv_lora_rank: args.kv_lora_rank as i32,
            scale: args.attention_scale(),
            rope,
        })
    }
}

// Feed-forward.

/// Upstream's `BailingSparseMoE`: the shared [`BailingMoeGate`] fed a float32
/// input, the routed experts combined in float32, and the shared expert added
/// at weight 1.
///
/// Two differences from `BailingMoeSparseBlock`, both upstream's: the router
/// matmul is `x.astype(f32) @ weight.astype(f32).T` (the weight is cast at
/// sanitize, the input here), and the routed combine is `(routed *
/// scores[..., None]).sum(-2).astype(x.dtype)` with float32 scores rather than
/// scores cast down to the expert dtype.
struct SparseMoe {
    gate: BailingMoeGate,
    switch_mlp: SwitchGLU,
    shared_experts: Option<BailingMoeMLP>,
}

impl SparseMoe {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let hidden = *shape.last().unwrap_or(&0);
        let tokens: i32 = shape[..shape.len() - 1].iter().product();
        let x_flat = mlxcel_core::reshape(x, &[tokens, hidden]);
        let x_dtype = mlxcel_core::array_dtype(x);

        let (indices, scores) = self
            .gate
            .forward(&mlxcel_core::astype(&x_flat, dtype::FLOAT32));

        // The fused single-token decode kernel (#268) takes the scores in the
        // activation dtype and declines any layout it does not support.
        let fused = if tokens == 1 && fused_moe_enabled() {
            self.switch_mlp
                .forward_fused_kernel(&x_flat, &indices, &cast_to(&scores, x_dtype))
                .map(|out| mlxcel_core::reshape(&out, &[1, hidden]))
        } else {
            None
        };
        let routed = match fused {
            Some(out) => out,
            None => {
                let expert_out = self.switch_mlp.forward(&x_flat, &indices);
                let expert_out = mlxcel_core::astype(&expert_out, dtype::FLOAT32);
                let weighted =
                    mlxcel_core::multiply(&expert_out, &mlxcel_core::expand_dims(&scores, -1));
                cast_to(&mlxcel_core::sum_axis(&weighted, -2, false), x_dtype)
            }
        };
        let routed = mlxcel_core::reshape(&routed, &shape);
        match &self.shared_experts {
            Some(shared) => mlxcel_core::add(&routed, &shared.forward(x)),
            None => routed,
        }
    }

    fn from_weights(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<Self, String> {
        let router = router_prefix(weights, prefix)?;
        // Upstream initializes `expert_bias` to zeros, so a checkpoint without
        // the tensor routes with a zero bias.
        let expert_bias = match weights.get(&format!("{prefix}.gate.expert_bias")) {
            Some(bias) => mlxcel_core::astype(bias, dtype::FLOAT32),
            None => mlxcel_core::full_f32(&[args.num_experts as i32], 0.0, dtype::FLOAT32),
        };
        let gate = BailingMoeGate {
            gate_proj: linear(weights, args, &router)?,
            expert_bias: Some(expert_bias),
            top_k: args.num_experts_per_tok as i32,
            n_group: args.n_group as i32,
            topk_group: args.topk_group as i32,
            routed_scaling_factor: args.routed_scaling_factor,
            // Always normalized (`+ 1e-20`), as upstream's
            // `_group_expert_select`; a top-1 config is not divided by its own
            // weight.
            norm_topk_prob: true,
            normalize_top1: false,
            score_function: ScoreFunction::Sigmoid,
            // `expert_bias` can make a kept score negative; dropped groups are
            // `-inf`, as upstream's `put_along_axis(.., -inf)`.
            group_mask_fill: GroupMaskFill::NegInf,
        };
        Ok(Self {
            gate,
            switch_mlp: SwitchGLU::from_weights(
                weights,
                &format!("{prefix}.switch_mlp"),
                args.group_size(),
                args.bits(),
            )?,
            shared_experts: if args.num_shared_experts > 0 {
                Some(load_mlp(
                    weights,
                    args,
                    &format!("{prefix}.shared_experts"),
                )?)
            } else {
                None
            },
        })
    }
}

fn load_mlp(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<BailingMoeMLP, String> {
    Ok(BailingMoeMLP {
        gate_proj: linear(weights, args, &format!("{prefix}.gate_proj"))?,
        up_proj: linear(weights, args, &format!("{prefix}.up_proj"))?,
        down_proj: linear(weights, args, &format!("{prefix}.down_proj"))?,
    })
}

enum FeedForward {
    Dense(BailingMoeMLP),
    Sparse(Box<SparseMoe>),
}

impl FeedForward {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::Sparse(moe) => moe.forward(x),
        }
    }
}

enum Attention {
    Kda(Box<KdaAttention>),
    Mla(Box<GatedMlaAttention>),
}

// Decoder layer and model.

struct DecoderLayer {
    attention: Attention,
    mlp: FeedForward,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
}

impl DecoderLayer {
    fn is_kda(&self) -> bool {
        matches!(self.attention, Attention::Kda(_))
    }

    fn forward(&self, x: &MlxArray, state: &mut LayerState) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn_out = match (&self.attention, state) {
            (Attention::Kda(attn), LayerState::Recurrent(rec)) => {
                let mut cache = KimiDeltaCache {
                    q_conv_state: rec.take(BAILING_V3_SLOTS[0]),
                    k_conv_state: rec.take(BAILING_V3_SLOTS[1]),
                    v_conv_state: rec.take(BAILING_V3_SLOTS[2]),
                    ssm_state: rec.take(BAILING_V3_SLOTS[3]),
                    offset: rec.offset,
                };
                let out = attn.forward(&normed, &mut cache);
                rec.put(BAILING_V3_SLOTS[0], cache.q_conv_state);
                rec.put(BAILING_V3_SLOTS[1], cache.k_conv_state);
                rec.put(BAILING_V3_SLOTS[2], cache.v_conv_state);
                rec.put(BAILING_V3_SLOTS[3], cache.ssm_state);
                rec.offset = cache.offset;
                out
            }
            (Attention::Mla(attn), LayerState::Kv(cache)) => attn.forward(&normed, cache),
            (_, other) => panic!(
                "Bailing V3 layer state mismatch: got {} storage",
                other.storage_name()
            ),
        };
        let h = mlxcel_core::add(x, &attn_out);
        let mlp_out = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&h, &mlp_out)
    }

    fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        rope: &MlaRope,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let attention_prefix = format!("{prefix}.attention");
        let attention = if args.is_kda_layer(layer_idx) {
            Attention::Kda(Box::new(KdaAttention::from_weights(
                weights,
                args,
                &attention_prefix,
            )?))
        } else {
            Attention::Mla(Box::new(GatedMlaAttention::from_weights(
                weights,
                args,
                &attention_prefix,
                rope.duplicate(),
            )?))
        };
        let mlp_prefix = format!("{prefix}.mlp");
        let mlp = if args.is_moe_layer(layer_idx) {
            FeedForward::Sparse(Box::new(SparseMoe::from_weights(
                weights,
                args,
                &mlp_prefix,
            )?))
        } else {
            FeedForward::Dense(load_mlp(weights, args, &mlp_prefix)?)
        };
        Ok(Self {
            attention,
            mlp,
            input_layernorm: rms_norm_from_weights(
                weights,
                &format!("{prefix}.input_layernorm.weight"),
                args.rms_norm_eps,
            )?,
            post_attention_layernorm: rms_norm_from_weights(
                weights,
                &format!("{prefix}.post_attention_layernorm.weight"),
                args.rms_norm_eps,
            )?,
        })
    }
}

/// Ling-3.0 / `BailingMoeV3ForCausalLM`.
pub struct BailingMoeV3Model {
    /// Token table. Bailing names it `word_embeddings`, not `embed_tokens`.
    pub word_embeddings: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    /// Layer state of the id-less single-sequence run. Scheduler sequences
    /// keep theirs in the cache pool.
    fallback: RefCell<Vec<LayerState>>,
    /// Resolved per-layer KV cache modes; only the MLA layers read it.
    kv_cache_layer_modes: KvCacheLayerModes,
    eos_token_ids: Vec<i32>,
}

/// The family tag and hybrid snapshot encoding of the scheduler-owned state.
pub(crate) const BAILING_MOE_V3_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec =
    LayerStateSnapshotSpec {
        family: "bailing_moe_v3",
        label: "Ling-3.0 (Bailing V3)",
        encoding: LayerStateEncoding::Hybrid,
    };

impl BailingMoeV3Model {
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        args.validate()?;
        let weights = crate::models::load_text_weights(model_dir, None)?;
        let weights = sanitize_weights(weights, &args)?;
        let mut model = Self::build(&weights, &args)?;
        let eos = crate::loading::read_eos_token_ids(model_dir);
        if !eos.is_empty() {
            model.eos_token_ids = eos;
        }
        Ok((model, args))
    }

    /// Build from an unsanitized checkpoint map (the registry's weight route).
    /// Sanitizing is idempotent, so an already sanitized map is accepted too.
    pub fn from_weights(weights: &mut WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let sanitized = sanitize_weights(std::mem::take(weights), args)?;
        *weights = sanitized;
        Self::build(weights, args)
    }

    fn build(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        // Reached from the registry as well as `load`: revalidate.
        args.validate()?;
        validate_weights(weights, args)?;

        let word_embeddings = UnifiedEmbedding::from_weights(
            weights,
            "model.word_embeddings",
            args.group_size(),
            args.bits(),
        )?;
        validate_embedding_table(
            &word_embeddings,
            "model.word_embeddings",
            args.vocab_size,
            "vocab_size",
            args.hidden_size,
            "hidden_size",
        )?;
        let rope = MlaRope::from_block(
            args.rope_scaling.as_ref(),
            args.qk_rope_head_dim,
            args.rope_theta,
            None,
            "bailing_moe_v3",
        );
        let layers = (0..args.num_hidden_layers)
            .map(|i| DecoderLayer::from_weights(weights, args, i, &rope))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = rms_norm_from_weights(weights, "model.norm.weight", args.rms_norm_eps)?;
        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(linear(weights, args, "lm_head")?)
        };
        let model = Self {
            word_embeddings,
            layers,
            norm,
            lm_head,
            fallback: RefCell::new(Vec::new()),
            kv_cache_layer_modes: KvCacheLayerModes::new(),
            eos_token_ids: args.eos_token_ids(),
        };
        *model.fallback.borrow_mut() = model.make_layer_states();
        Ok(model)
    }

    fn layer_kind(is_kda: bool) -> LayerStateKind {
        if is_kda {
            LayerStateKind::Recurrent
        } else {
            LayerStateKind::Full
        }
    }

    fn make_layer_states(&self) -> Vec<LayerState> {
        self.layers
            .iter()
            .enumerate()
            .map(|(idx, layer)| {
                if layer.is_kda() {
                    LayerState::Recurrent(RecurrentState::with_slots(&BAILING_V3_SLOTS))
                } else {
                    LayerState::Kv(KVCache::new_with_mode(
                        super::mla_batched::latent_pair_cache_mode(
                            self.kv_cache_layer_modes.mode_for_layer(idx),
                        ),
                    ))
                }
            })
            .collect()
    }

    fn check_state_row(&self, row_idx: usize, row: &[LayerState]) -> Result<(), String> {
        if row.len() != self.layers.len() {
            return Err(format!(
                "Bailing V3 forward: row {row_idx} holds {} layers, model has {}",
                row.len(),
                self.layers.len()
            ));
        }
        for (layer_idx, (state, layer)) in row.iter().zip(&self.layers).enumerate() {
            let expected = Self::layer_kind(layer.is_kda());
            if !state.matches_kind(&expected) {
                return Err(format!(
                    "Bailing V3 forward: row {row_idx}, layer {layer_idx} holds {} storage, \
                     expected {expected:?}",
                    state.storage_name()
                ));
            }
        }
        Ok(())
    }

    /// Every position (`row == None`) or only position `row` through the head.
    fn forward_layer_states(
        &self,
        input_ids: &MlxArray,
        states: &mut [LayerState],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        assert_eq!(
            states.len(),
            self.layers.len(),
            "Bailing V3 state cardinality must match the layer count"
        );
        let mut h = self.word_embeddings.forward(input_ids);
        for (layer, state) in self.layers.iter().zip(states.iter_mut()) {
            h = layer.forward(&h, state);
        }
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.word_embeddings.as_linear(&h),
        }
    }

    /// Multi-row forward, each row against its own state.
    fn forward_rows_with_states(
        &self,
        input_ids: &MlxArray,
        rows: &mut [&mut [LayerState]],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let outputs: Vec<_> = rows
            .iter_mut()
            .enumerate()
            .map(|(row, state)| {
                let input =
                    mlxcel_core::slice(input_ids, &[row as i32, 0], &[row as i32 + 1, shape[1]]);
                self.forward_layer_states(&input, state, None)
            })
            .collect();
        mlxcel_core::concatenate_many(
            &outputs.iter().map(|output| &**output).collect::<Vec<_>>(),
            0,
        )
    }

    fn refuse_sequence_id(seq_id: SequenceId) -> ! {
        panic!(
            "Bailing V3 state is scheduler-owned: sequence {seq_id} must be forwarded through \
             forward_layer_state with its pool layer state"
        )
    }

    /// The id-less single-sequence run: a multi-token forward starts a new
    /// prompt and resets the fallback state.
    fn forward_fallback(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        let mut states = self.fallback.borrow_mut();
        if mlxcel_core::array_shape(input_ids)[1] > 1 {
            *states = self.make_layer_states();
        }
        self.forward_layer_states(input_ids, &mut states, row)
    }
}

impl LanguageModel for BailingMoeV3Model {
    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.layers
                .iter()
                .map(|layer| Self::layer_kind(layer.is_kda()))
                .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.make_layer_states())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(BAILING_MOE_V3_LAYER_STATE_SNAPSHOT)
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    /// An MLA layer stores its table mode for the latent pair, a KDA layer no
    /// KV (issue #2790).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        Some(
            (0..self.layers.len())
                .map(|idx| {
                    Self::layer_kind(self.layers[idx].is_kda()).stored_mode(
                        super::mla_batched::latent_pair_cache_mode(
                            self.kv_cache_layer_modes.mode_for_layer(idx),
                        ),
                    )
                })
                .collect(),
        )
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        *self.fallback.borrow_mut() = self.make_layer_states();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// The KDA recurrent state would absorb every pad token.
    fn supports_padded_prefill(&self) -> bool {
        false
    }

    /// A no-id multi-token forward resets the fallback state, so a prompt
    /// split across cache-less forwards would lose its earlier chunks.
    fn supports_chunked_prefill(&self) -> bool {
        false
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    fn make_caches(&self) -> Vec<KVCache> {
        *self.fallback.borrow_mut() = self.make_layer_states();
        Vec::new()
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = self.make_layer_states();
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(input_ids, None, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(input_ids, seq_id, None)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        // Text-only family: decline an embeddings prefill.
        if input_embeddings.is_some() {
            return None;
        }
        Some(self.forward_fallback(input_ids, seq_id, Some(last_pos)))
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        if shape.len() != 2 || shape[0] as usize != rows.len() {
            return Err(format!(
                "Bailing V3 forward: input shape {shape:?} does not match {} state rows",
                rows.len()
            ));
        }
        if request.input_embeddings.is_some() {
            return Err("Bailing V3 is text-only: an embeddings prefill is not supported".into());
        }
        for (row_idx, row) in rows.iter().enumerate() {
            self.check_state_row(row_idx, row)?;
        }
        if let [state] = rows {
            return Ok(self.forward_layer_states(request.input_ids, state, request.last_pos));
        }
        if request.last_pos.is_some() {
            return Err("Bailing V3 forward: a multi-row batch returns every position".to_string());
        }
        Ok(self.forward_rows_with_states(request.input_ids, rows))
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input_ids, None, batch_caches, mask)
    }

    /// The legacy `KVCache` batch route carries no state for this family:
    /// scheduler rows go through [`Self::forward_layer_state`], and a sequence
    /// id here is refused. The id-less rows run one after another on the
    /// fallback state, as Kimi Linear's do.
    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        assert_eq!(shape.len(), 2, "Bailing V3 batched input must be rank 2");
        assert_eq!(
            shape[0] as usize,
            batch_caches.len(),
            "Bailing V3 input/cache row mismatch"
        );
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            Self::refuse_sequence_id(seq_id);
        }
        if batch_caches.is_empty() {
            return mlxcel_core::zeros(&[0, 1, 1], dtype::FLOAT32);
        }
        let outputs: Vec<_> = (0..shape[0])
            .map(|row| {
                let input = mlxcel_core::slice(input_ids, &[row, 0], &[row + 1, shape[1]]);
                self.forward_fallback(&input, None, None)
            })
            .collect();
        mlxcel_core::concatenate_many(
            &outputs.iter().map(|output| &**output).collect::<Vec<_>>(),
            0,
        )
    }
}

#[cfg(test)]
#[path = "bailing_moe_v3_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "bailing_moe_v3_mla_parity_tests.rs"]
mod mla_parity_tests;
