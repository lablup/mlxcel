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

// Portions of this file are derived from mlx-vlm
// (https://github.com/Blaizzy/mlx-vlm), Copyright 2025 Prince Canuma,
// licensed under the MIT License. See the top-level NOTICE.

//! GLM-5 Next (`glm5_next`, released as GLM-5.3-Flash) text backbone
//! (issue #2403).
//!
//! A hybrid stack over a hyper-connection residual (`hc_mult` parallel
//! streams):
//!
//! - **KDA linear layers** (`linear_attention`): Kimi Delta Attention with a
//!   lower-bounded gate, borrowed from Kimi K3 ([`KimiK3DeltaAttention`]).
//! - **Sparse NoPE MLA layers** (`deepseek_sparse_attention`): absorbed
//!   latent attention over the token set a pooled indexer selects. A `full`
//!   layer runs its own indexer; a `shared` layer reuses the previous sparse
//!   layer's selection (`glm5_next_attention.rs`). No RoPE anywhere.
//! - **MoE**: sigmoid router with a selection-only correction bias, limited
//!   SwiGLU routed experts plus one shared expert. The first
//!   `first_k_dense_replace` layers use a dense limited-SwiGLU MLP.
//!
//! Every sublayer collapses the streams with its [`HyperConnection`], runs
//! the branch on the normalized collapse, and expands back with
//! [`hc_expand`]. The final collapse is a plain mean over the stream axis
//! before `model.norm` (upstream `h.mean(axis=2)`), not DeepSeek V4's
//! `HyperHead`.
//!
//! State is scheduler-owned (ADR 0010): every layer keeps a
//! [`RecurrentState`] (conv and SSM state for KDA, the latent history and
//! the indexer pools for sparse layers), so a sequence's state lives in the
//! cache pool and the model never keys anything by sequence id.

use std::cell::RefCell;

use mlxcel_core::cache::{
    LayerState, LayerStateForward, LayerStateKind, RecurrentState, SequenceId,
};
use mlxcel_core::dtype;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use serde_json::Value;

use super::deepseek_v4::hyper::{HyperConnection, hc_expand};
use super::deepseek_v4::moe::{LimitedSwitchGlu, limited_swiglu};
use super::kimi_k3::{KdaSpec, KimiK3DeltaAttention, KimiK3DeltaCache};
use super::switch_layers::{SwitchLinear, moe_weighted_sum, validate_expert_quantization_params};

#[path = "glm5_next_attention.rs"]
pub(crate) mod attention;

#[path = "glm5_next_sanitize.rs"]
pub(crate) mod sanitize;

use attention::{Glm5NextSparseAttention, LATENT_STEP, SparseCache, TopkSelection, pool_step};
use mlxcel_core::cache::step_rows::{StepRows, rows_along};

/// Default EOS ids (`<|endoftext|>`, `<|user|>`, `<|observation|>`).
const DEFAULT_EOS_TOKEN_IDS: [i32; 3] = [154820, 154827, 154829];

/// Recurrent slots of a KDA layer.
pub(crate) const LINEAR_SLOTS: [&str; 2] = ["conv", "ssm"];
/// Recurrent slots of a sparse layer that runs its own indexer.
pub(crate) const SPARSE_FULL_SLOTS: [&str; 4] = ["latent", "pool_key", "pool_gate", "pooled"];
/// Recurrent slots of a `shared` sparse layer (no indexer of its own).
pub(crate) const SPARSE_SHARED_SLOTS: [&str; 1] = ["latent"];

// Configuration.

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Glm5NextTokenIds {
    Single(i32),
    Multiple(Vec<i32>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum IndexTopkPattern {
    Letters(String),
    Names(Vec<String>),
}

fn default_vocab_size() -> usize {
    154880
}
fn default_hidden_size() -> usize {
    4096
}
fn default_intermediate_size() -> usize {
    12288
}
fn default_moe_intermediate_size() -> usize {
    2048
}
fn default_num_hidden_layers() -> usize {
    45
}
fn default_num_attention_heads() -> usize {
    64
}
fn default_one() -> usize {
    1
}
fn default_n_routed_experts() -> usize {
    288
}
fn default_routed_scaling_factor() -> f32 {
    2.5
}
fn default_kv_lora_rank() -> usize {
    512
}
fn default_q_lora_rank() -> usize {
    1536
}
fn default_head_dim_256() -> usize {
    256
}
fn default_num_experts_per_tok() -> usize {
    8
}
fn default_true() -> bool {
    true
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_index_topk() -> usize {
    2048
}
fn default_index_head_dim() -> usize {
    128
}
fn default_index_n_heads() -> usize {
    32
}
fn default_index_skip_topk_offset() -> usize {
    2
}
fn default_swiglu_limit() -> f32 {
    10.0
}
fn default_linear_head_dim() -> usize {
    128
}
fn default_linear_num_heads() -> usize {
    64
}
fn default_linear_conv_kernel_dim() -> usize {
    4
}
fn default_linear_lower_bound() -> Option<f32> {
    Some(-5.0)
}
fn default_hc_mult() -> usize {
    4
}
fn default_hc_eps() -> f32 {
    1e-6
}
fn default_hc_sinkhorn_iters() -> usize {
    20
}
fn default_index_kpool() -> usize {
    16
}
fn default_first_k_dense_replace() -> usize {
    3
}

/// `text_config` of a `glm5_next` checkpoint (`TextConfig` upstream).
///
/// Call [`Self::resolve`] after deserializing: it fills the per-layer lists
/// the way upstream's `__post_init__` does and runs the same validation.
#[derive(Debug, Clone, Deserialize)]
pub struct Glm5NextTextConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_one")]
    pub n_shared_experts: usize,
    #[serde(default = "default_n_routed_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_kv_lora_rank")]
    pub kv_lora_rank: usize,
    #[serde(default = "default_q_lora_rank")]
    pub q_lora_rank: usize,
    #[serde(default)]
    pub qk_rope_head_dim: usize,
    #[serde(default = "default_head_dim_256")]
    pub v_head_dim: usize,
    #[serde(default = "default_head_dim_256")]
    pub qk_nope_head_dim: usize,
    #[serde(default = "default_one")]
    pub n_group: usize,
    #[serde(default = "default_one")]
    pub topk_group: usize,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub eos_token_id: Option<Glm5NextTokenIds>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub mlp_layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_index_topk")]
    pub index_topk: usize,
    #[serde(default = "default_index_head_dim")]
    pub index_head_dim: usize,
    #[serde(default = "default_index_n_heads")]
    pub index_n_heads: usize,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub indexer_types: Option<Vec<String>>,
    #[serde(default)]
    pub index_topk_pattern: Option<IndexTopkPattern>,
    #[serde(default = "default_one")]
    pub index_topk_freq: usize,
    #[serde(default = "default_index_skip_topk_offset")]
    pub index_skip_topk_offset: usize,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f32,
    #[serde(default)]
    pub linear_attn_config: Option<Value>,
    #[serde(default = "default_linear_head_dim")]
    pub linear_head_dim: usize,
    #[serde(default = "default_linear_num_heads")]
    pub linear_num_heads: usize,
    #[serde(default = "default_linear_conv_kernel_dim")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "default_linear_lower_bound")]
    pub linear_lower_bound: Option<f32>,
    #[serde(default = "default_hc_mult")]
    pub hc_mult: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f32,
    #[serde(default = "default_hc_sinkhorn_iters")]
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "default_index_kpool")]
    pub index_kpool: usize,
    #[serde(default = "default_true")]
    pub index_kpool_always_select_tail: bool,
    #[serde(default = "default_true")]
    pub mla_use_nope: bool,
    #[serde(default = "default_first_k_dense_replace")]
    pub first_k_dense_replace: usize,
    #[serde(default)]
    pub scoring_func: Option<String>,
    /// The checkpoint's top-level `quantization` block, copied in by the
    /// loader (it is not part of `text_config`).
    #[serde(skip)]
    pub quantization: Option<Value>,
}

/// Kind of one decoder layer's token mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glm5NextMixer {
    Linear,
    /// Sparse attention with its own indexer.
    SparseFull,
    /// Sparse attention reusing the previous sparse layer's selection.
    SparseShared,
}

impl Glm5NextTextConfig {
    /// Parse a `text_config` object and [`Self::resolve`] it.
    pub fn from_value(value: Value) -> Result<Self, String> {
        let mut config: Self =
            serde_json::from_value(value).map_err(|e| format!("glm5_next text_config: {e}"))?;
        config.resolve()?;
        Ok(config)
    }

    /// Upstream `TextConfig.__post_init__`: default the per-layer lists, read
    /// `linear_attn_config`, then validate. Every error names its field.
    pub fn resolve(&mut self) -> Result<(), String> {
        let n = self.num_hidden_layers;
        // The per-layer lists below are sized by `num_hidden_layers` before
        // `validate` runs, and the estimators call this on an unloaded config
        // (#3954). The same maximum as `mlxcel-xla`'s `MAX_CONFIG_LAYERS`.
        if n == 0 || n > 1024 {
            return Err(format!(
                "glm5_next: `num_hidden_layers` ({n}) must be between 1 and 1024"
            ));
        }
        if self.num_key_value_heads.is_none() {
            self.num_key_value_heads = Some(self.num_attention_heads);
        }
        if self.mlp_layer_types.is_none() {
            let dense = self.first_k_dense_replace.min(n);
            self.mlp_layer_types = Some(
                (0..n)
                    .map(|i| if i < dense { "dense" } else { "sparse" }.to_string())
                    .collect(),
            );
        }
        let layer_types = self.layer_types.take().unwrap_or_else(|| {
            (0..n)
                .map(|i| {
                    if i % 4 != 3 {
                        "linear_attention"
                    } else {
                        "deepseek_sparse_attention"
                    }
                    .to_string()
                })
                .collect()
        });
        self.layer_types = Some(
            layer_types
                .into_iter()
                .map(|t| {
                    if t == "full_attention" {
                        "deepseek_sparse_attention".to_string()
                    } else {
                        t
                    }
                })
                .collect(),
        );
        if self.indexer_types.is_none() {
            self.indexer_types = Some(match &self.index_topk_pattern {
                Some(IndexTopkPattern::Letters(letters)) => letters
                    .chars()
                    .map(|c| match c {
                        'F' => Ok("full".to_string()),
                        'S' => Ok("shared".to_string()),
                        other => Err(format!(
                            "`index_topk_pattern` may only contain 'F' and 'S', found {other:?}"
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                Some(IndexTopkPattern::Names(names)) => names.clone(),
                None => {
                    let frequency = self.index_topk_freq.max(1);
                    let offset = self.index_skip_topk_offset as i64;
                    (0..n)
                        .map(|i| {
                            let shifted = (i as i64 - offset + 1).max(0) as usize;
                            if shifted.is_multiple_of(frequency) {
                                "full"
                            } else {
                                "shared"
                            }
                            .to_string()
                        })
                        .collect()
                }
            });
        }
        if let Some(cfg) = &self.linear_attn_config
            && cfg.is_object()
            && !cfg.as_object().is_some_and(|o| o.is_empty())
        {
            let read_usize = |key: &str| cfg.get(key).and_then(Value::as_u64).map(|v| v as usize);
            if let Some(v) = read_usize("head_dim") {
                self.linear_head_dim = v;
            }
            if let Some(v) = read_usize("num_heads") {
                self.linear_num_heads = v;
            }
            if let Some(v) = read_usize("short_conv_kernel_size") {
                self.linear_conv_kernel_dim = v;
            }
            if let Some(v) = cfg.get("gate_lower_bound") {
                self.linear_lower_bound = v.as_f64().map(|f| f as f32);
            }
            let safe_gate = cfg
                .get("safe_gate")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if safe_gate && self.linear_lower_bound.is_none() {
                self.linear_lower_bound = Some(-5.0);
            }
        }
        self.validate()
    }

    fn validate(&self) -> Result<(), String> {
        let n = self.num_hidden_layers;
        let kv_heads = self.num_key_value_heads.unwrap_or(self.num_attention_heads);
        if self.num_attention_heads != kv_heads {
            return Err(format!(
                "glm5_next: `num_attention_heads` ({}) must equal `num_key_value_heads` ({kv_heads})",
                self.num_attention_heads
            ));
        }
        for (field, list) in [
            ("layer_types", self.layer_types.as_ref()),
            ("mlp_layer_types", self.mlp_layer_types.as_ref()),
            ("indexer_types", self.indexer_types.as_ref()),
        ] {
            let len = list.map_or(0, Vec::len);
            if len != n {
                return Err(format!(
                    "glm5_next: `{field}` must have one entry per hidden layer \
                     (num_hidden_layers = {n}), got {len}"
                ));
            }
        }
        if self.qk_rope_head_dim != 0 {
            return Err(format!(
                "glm5_next requires NoPE sparse attention: `qk_rope_head_dim` must be 0, got {}",
                self.qk_rope_head_dim
            ));
        }
        if !self.mla_use_nope {
            return Err(
                "glm5_next requires NoPE sparse attention: `mla_use_nope` must be true".to_string(),
            );
        }
        // `index_topk = 0` would reach `argpartition` with kth = -1 on the
        // first sparse step; both values are used as `i32` at runtime.
        for (field, value) in [
            ("index_topk", self.index_topk),
            ("index_kpool", self.index_kpool),
        ] {
            if value == 0 || i32::try_from(value).is_err() {
                return Err(format!(
                    "glm5_next: `{field}` ({value}) must be between 1 and {}",
                    i32::MAX
                ));
            }
        }
        if self.index_kpool < 1 || !self.index_topk.is_multiple_of(self.index_kpool) {
            return Err(format!(
                "glm5_next: `index_topk` ({}) must be divisible by `index_kpool` ({}), and \
                 `index_kpool` must be at least 1",
                self.index_topk, self.index_kpool
            ));
        }
        for (i, t) in self.layer_types.iter().flatten().enumerate() {
            if t != "linear_attention" && t != "deepseek_sparse_attention" {
                return Err(format!(
                    "glm5_next: `layer_types[{i}]` is {t:?}; expected \"linear_attention\", \
                     \"deepseek_sparse_attention\" or \"full_attention\""
                ));
            }
        }
        for (i, t) in self.mlp_layer_types.iter().flatten().enumerate() {
            if t != "dense" && t != "sparse" {
                return Err(format!(
                    "glm5_next: `mlp_layer_types[{i}]` is {t:?}; expected \"dense\" or \"sparse\""
                ));
            }
        }
        // The first sparse layer has no previous selection to share; upstream
        // raises on its first forward, this refuses it at load.
        let mut seen_full = false;
        for (i, (layer, indexer)) in self
            .layer_types
            .iter()
            .flatten()
            .zip(self.indexer_types.iter().flatten())
            .enumerate()
        {
            if layer != "deepseek_sparse_attention" {
                continue;
            }
            match indexer.as_str() {
                "full" => seen_full = true,
                "shared" if seen_full => {}
                "shared" => {
                    return Err(format!(
                        "glm5_next: `indexer_types[{i}]` is \"shared\" but no earlier sparse \
                         layer runs a full indexer to share"
                    ));
                }
                other => {
                    return Err(format!(
                        "glm5_next: `indexer_types[{i}]` is {other:?}; expected \"full\" or \
                         \"shared\""
                    ));
                }
            }
        }
        if self.n_group > 1 && self.topk_group != self.n_group {
            return Err(format!(
                "glm5_next: grouped routing (`n_group` = {}, `topk_group` = {}) is not \
                 supported; GLM-5 Next ships `n_group` = 1",
                self.n_group, self.topk_group
            ));
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.n_routed_experts {
            return Err(format!(
                "glm5_next: `num_experts_per_tok` ({}) must be between 1 and `n_routed_experts` \
                 ({})",
                self.num_experts_per_tok, self.n_routed_experts
            ));
        }
        if let Some(func) = &self.scoring_func
            && func != "sigmoid"
        {
            return Err(format!(
                "glm5_next: `scoring_func` {func:?} is not supported; expected \"sigmoid\""
            ));
        }
        if self.hc_mult < 1 {
            return Err("glm5_next: `hc_mult` must be at least 1".to_string());
        }
        for (field, value) in [
            ("index_n_heads", self.index_n_heads),
            ("index_head_dim", self.index_head_dim),
            ("linear_num_heads", self.linear_num_heads),
            ("linear_head_dim", self.linear_head_dim),
            ("linear_conv_kernel_dim", self.linear_conv_kernel_dim),
            ("kv_lora_rank", self.kv_lora_rank),
            ("q_lora_rank", self.q_lora_rank),
            ("qk_nope_head_dim", self.qk_nope_head_dim),
            ("v_head_dim", self.v_head_dim),
        ] {
            if value == 0 {
                return Err(format!("glm5_next: `{field}` must be positive"));
            }
        }
        Ok(())
    }

    /// The mixer of layer `i` (after [`Self::resolve`]).
    pub fn mixer(&self, i: usize) -> Glm5NextMixer {
        let layer = self.layer_types.as_ref().map(|l| l[i].as_str());
        if layer == Some("linear_attention") {
            return Glm5NextMixer::Linear;
        }
        match self.indexer_types.as_ref().map(|l| l[i].as_str()) {
            Some("shared") => Glm5NextMixer::SparseShared,
            _ => Glm5NextMixer::SparseFull,
        }
    }

    /// `true` when layer `i` uses the MoE (after [`Self::resolve`]).
    pub fn is_moe(&self, i: usize) -> bool {
        self.mlp_layer_types
            .as_ref()
            .is_some_and(|l| l[i] == "sparse")
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        match &self.eos_token_id {
            Some(Glm5NextTokenIds::Single(id)) => vec![*id],
            Some(Glm5NextTokenIds::Multiple(ids)) if !ids.is_empty() => ids.clone(),
            _ => DEFAULT_EOS_TOKEN_IDS.to_vec(),
        }
    }

    fn quantization_object(&self) -> Option<&serde_json::Map<String, Value>> {
        self.quantization.as_ref().and_then(Value::as_object)
    }

    /// Default `(group_size, bits)` of the checkpoint's quantization block.
    pub fn group_size_and_bits(&self) -> (i32, i32) {
        let q = self.quantization_object();
        let gs = q
            .and_then(|q| q.get("group_size"))
            .and_then(Value::as_i64)
            .unwrap_or(64) as i32;
        let bits = q
            .and_then(|q| q.get("bits"))
            .and_then(Value::as_i64)
            .unwrap_or(4) as i32;
        (gs, bits)
    }

    /// `(group_size, bits)` of the first of `paths` the quantization block
    /// declares, falling back to the block's default pair. Lets a split
    /// projection pick up the entry of the fused tensor it came from.
    pub fn quantization_for_first(&self, paths: &[&str]) -> (i32, i32) {
        let declared = |path: &str| {
            self.quantization_object()
                .and_then(|q| q.get(path))
                .is_some_and(Value::is_object)
        };
        match paths.iter().find(|p| declared(p)) {
            Some(path) => self.quantization_for(path),
            None => self.group_size_and_bits(),
        }
    }

    /// `(group_size, bits)` declared for one module path, falling back to
    /// the block's default pair.
    pub fn quantization_for(&self, path: &str) -> (i32, i32) {
        let (gs, bits) = self.group_size_and_bits();
        let Some(entry) = self
            .quantization_object()
            .and_then(|q| q.get(path))
            .and_then(Value::as_object)
        else {
            return (gs, bits);
        };
        (
            entry
                .get("group_size")
                .and_then(Value::as_i64)
                .map_or(gs, |v| v as i32),
            entry
                .get("bits")
                .and_then(Value::as_i64)
                .map_or(bits, |v| v as i32),
        )
    }
}

// Shared helpers.

pub(crate) fn take_weight(weights: &WeightMap, key: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(key)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Missing weight: {key}"))
}

pub(crate) fn rms_norm(weights: &WeightMap, prefix: &str, eps: f32) -> Result<RMSNorm, String> {
    Ok(RMSNorm::new(
        take_weight(weights, &format!("{prefix}.weight"))?,
        eps,
    ))
}

pub(crate) fn cast_to(x: &MlxArray, target: i32) -> UniquePtr<MlxArray> {
    if mlxcel_core::array_dtype(x) == target {
        mlxcel_core::copy(x)
    } else {
        mlxcel_core::astype(x, target)
    }
}

// Dense MLP (also the shared expert).

/// `down(silu(min(gate, limit)) * clip(up, -limit, limit))`.
pub(crate) struct Glm5NextMlp {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
    limit: f32,
}

impl Glm5NextMlp {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        config: &Glm5NextTextConfig,
    ) -> Result<Self, String> {
        // Each projection reads its own declared width: the published
        // conversion stores the dense and shared-expert projections at 5
        // and 6 bits under per-path entries.
        // A checkpoint that stores the fused `gate_up_proj` declares its
        // width under that path; sanitize splits it into the two halves.
        let fused = format!("{prefix}.gate_up_proj");
        let proj = |name: &str| {
            let path = format!("{prefix}.{name}");
            let (gs, bits) = if name == "down_proj" {
                config.quantization_for(&path)
            } else {
                config.quantization_for_first(&[&path, &fused])
            };
            UnifiedLinear::from_weights(weights, &path, gs, bits)
        };
        Ok(Self {
            gate_proj: proj("gate_proj")?,
            up_proj: proj("up_proj")?,
            down_proj: proj("down_proj")?,
            limit: config.swiglu_limit,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        self.down_proj
            .forward(&limited_swiglu(&gate, &up, self.limit))
    }
}

// MoE.

/// Sigmoid-routed MoE (`Glm5NextMoE` upstream):
///
/// ```text
/// scores = sigmoid(x.f32 @ gate.T);  idx = top-k(scores + e_score_correction_bias)
/// w = take(scores, idx);  w /= sum(w) + 1e-20 (norm_topk_prob);  w *= routed_scaling_factor
/// out = sum_k w_k * expert_k(x) + shared_experts(x)
/// ```
pub(crate) struct Glm5NextMoe {
    /// `[E, hidden]` float32.
    gate_weight: UniquePtr<MlxArray>,
    /// `[E]` float32.
    correction_bias: UniquePtr<MlxArray>,
    experts: LimitedSwitchGlu,
    shared_experts: Glm5NextMlp,
    top_k: i32,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
}

impl Glm5NextMoe {
    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        config: &Glm5NextTextConfig,
    ) -> Result<Self, String> {
        let gate_key = format!("{prefix}.gate.weight");
        let gate_weight = mlxcel_core::astype(&*take_weight(weights, &gate_key)?, dtype::FLOAT32);
        let shape = mlxcel_core::array_shape(&gate_weight);
        if shape != [config.n_routed_experts as i32, config.hidden_size as i32] {
            return Err(format!(
                "{gate_key}: shape {shape:?}, expected [n_routed_experts, hidden_size] = [{}, {}]",
                config.n_routed_experts, config.hidden_size
            ));
        }
        let bias_key = format!("{prefix}.gate.e_score_correction_bias");
        let correction_bias = match weights.get(&bias_key) {
            Some(b) => mlxcel_core::astype(b, dtype::FLOAT32),
            None => mlxcel_core::zeros(&[config.n_routed_experts as i32], dtype::FLOAT32),
        };

        let mut projs = Vec::with_capacity(3);
        for name in ["gate_proj", "up_proj", "down_proj"] {
            let proj_prefix = format!("{prefix}.switch_mlp.{name}");
            let (group_size, bits) = config.quantization_for(&proj_prefix);
            validate_expert_quantization_params(&proj_prefix, group_size, bits)?;
            let quantized_from_experts =
                weights.contains_key(&format!("{prefix}.experts.0.{name}.scales"));
            let has_scales =
                weights.contains_key(&format!("{proj_prefix}.scales")) || quantized_from_experts;
            let has_biases = weights.contains_key(&format!("{proj_prefix}.biases"))
                || weights.contains_key(&format!("{prefix}.experts.0.{name}.biases"));
            let mode = if has_scales {
                mlxcel_core::layers::infer_quantization_mode(has_biases, group_size, bits)
            } else {
                "affine"
            };
            projs.push(SwitchLinear::from_weights_with_mode(
                weights,
                &proj_prefix,
                group_size,
                bits,
                mode,
            )?);
        }
        let down_proj = projs.pop().expect("three projections");
        let up_proj = projs.pop().expect("three projections");
        let gate_proj = projs.pop().expect("three projections");

        Ok(Self {
            gate_weight,
            correction_bias,
            experts: LimitedSwitchGlu {
                gate_proj,
                up_proj,
                down_proj,
                limit: config.swiglu_limit,
            },
            shared_experts: Glm5NextMlp::from_weights(
                weights,
                &format!("{prefix}.shared_experts"),
                config,
            )?,
            top_k: config.num_experts_per_tok as i32,
            routed_scaling_factor: config.routed_scaling_factor,
            norm_topk_prob: config.norm_topk_prob,
        })
    }

    /// `(indices [.., k] int32, weights [.., k] float32)`.
    pub(crate) fn route(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let xf = mlxcel_core::astype(x, dtype::FLOAT32);
        let logits = mlxcel_core::matmul(&xf, &mlxcel_core::transpose(&self.gate_weight));
        let scores = mlxcel_core::sigmoid(&logits);
        let choice = mlxcel_core::add(&scores, &self.correction_bias);
        let neg = mlxcel_core::negative(&choice);
        let part = mlxcel_core::argpartition(&neg, self.top_k - 1, -1);
        let indices = mlxcel_core::utils::slice_axis(&part, -1, 0, self.top_k);
        let indices = mlxcel_core::astype(&indices, dtype::INT32);
        let mut weights = mlxcel_core::take_along_axis(&scores, &indices, -1);
        if self.top_k > 1 && self.norm_topk_prob {
            let sum = mlxcel_core::sum_axis(&weights, -1, true);
            let eps = mlxcel_core::full_f32(&[1], 1e-20, dtype::FLOAT32);
            weights = mlxcel_core::divide(&weights, &mlxcel_core::add(&sum, &eps));
        }
        let weights = mlxcel_core::multiply_scalar(&weights, self.routed_scaling_factor);
        (indices, weights)
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let (indices, weights) = self.route(x);
        let y = self.experts.forward(x, &indices);
        let routed = moe_weighted_sum(&y, &weights, mlxcel_core::array_dtype(x));
        mlxcel_core::add(&routed, &self.shared_experts.forward(x))
    }
}

// Decoder layer.

enum Mixer {
    Linear(KimiK3DeltaAttention),
    Sparse(Glm5NextSparseAttention),
}

enum Ffn {
    Dense(Glm5NextMlp),
    Moe(Glm5NextMoe),
}

impl Ffn {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::Moe(moe) => moe.forward(x),
        }
    }
}

/// One layer's live state during a forward.
pub(crate) enum LayerCache {
    Linear(KimiK3DeltaCache),
    Sparse(SparseCache),
}

impl LayerCache {
    #[cfg(test)]
    fn fresh(mixer: Glm5NextMixer, pool_step: i32) -> Self {
        match mixer {
            Glm5NextMixer::Linear => Self::Linear(KimiK3DeltaCache::new()),
            Glm5NextMixer::SparseFull => Self::Sparse(SparseCache::new(true, pool_step)),
            Glm5NextMixer::SparseShared => Self::Sparse(SparseCache::new(false, pool_step)),
        }
    }

    /// Move one layer's tensors (and the in-place write proofs of its
    /// step-grown buffers) out of its pool state.
    fn take(
        state: &mut LayerState,
        mixer: Glm5NextMixer,
        layer_idx: usize,
        pool_step: i32,
        kpool: i32,
    ) -> Result<Self, String> {
        let Some(rec) = state.as_recurrent_mut() else {
            return Err(format!(
                "glm5_next forward: layer {layer_idx} holds {} storage, expected recurrent",
                state.storage_name()
            ));
        };
        // A step-grown buffer must hold every row its offset claims, or the
        // next append would run past it; refuse the state instead (a restored
        // snapshot that does not match its token count, say).
        match mixer {
            Glm5NextMixer::Linear => {}
            Glm5NextMixer::SparseFull => {
                require_rows(rec, SPARSE_FULL_SLOTS[0], rec.offset, layer_idx)?;
                require_rows(
                    rec,
                    SPARSE_FULL_SLOTS[3],
                    rec.offset / kpool.max(1),
                    layer_idx,
                )?;
            }
            Glm5NextMixer::SparseShared => {
                require_rows(rec, SPARSE_SHARED_SLOTS[0], rec.offset, layer_idx)?;
            }
        }
        Ok(match mixer {
            Glm5NextMixer::Linear => Self::Linear(KimiK3DeltaCache {
                conv: rec.take(LINEAR_SLOTS[0]),
                ssm: rec.take(LINEAR_SLOTS[1]),
                offset: rec.offset,
            }),
            Glm5NextMixer::SparseFull => Self::Sparse(SparseCache {
                latent: take_step_rows(rec, SPARSE_FULL_SLOTS[0], LATENT_STEP),
                pool_key: rec.take(SPARSE_FULL_SLOTS[1]),
                pool_gate: rec.take(SPARSE_FULL_SLOTS[2]),
                pooled: take_step_rows(rec, SPARSE_FULL_SLOTS[3], pool_step),
                has_pool: true,
                offset: rec.offset,
            }),
            Glm5NextMixer::SparseShared => Self::Sparse(SparseCache {
                latent: take_step_rows(rec, SPARSE_SHARED_SLOTS[0], LATENT_STEP),
                pool_key: None,
                pool_gate: None,
                pooled: StepRows::new(1, pool_step),
                has_pool: false,
                offset: rec.offset,
            }),
        })
    }

    /// Return the tensors to the pool state.
    fn put(self, state: &mut LayerState) {
        let Some(rec) = state.as_recurrent_mut() else {
            return;
        };
        match self {
            Self::Linear(cache) => {
                rec.put(LINEAR_SLOTS[0], cache.conv);
                rec.put(LINEAR_SLOTS[1], cache.ssm);
                rec.offset = cache.offset;
            }
            Self::Sparse(cache) => {
                if cache.has_pool {
                    put_step_rows(rec, SPARSE_FULL_SLOTS[0], cache.latent);
                    rec.put(SPARSE_FULL_SLOTS[1], cache.pool_key);
                    rec.put(SPARSE_FULL_SLOTS[2], cache.pool_gate);
                    put_step_rows(rec, SPARSE_FULL_SLOTS[3], cache.pooled);
                } else {
                    put_step_rows(rec, SPARSE_SHARED_SLOTS[0], cache.latent);
                }
                rec.offset = cache.offset;
            }
        }
    }

    /// Push this layer's state tensors onto `out`.
    fn state_arrays<'a>(&'a self, out: &mut Vec<*const MlxArray>) {
        let parts: [Option<&'a MlxArray>; 4] = match self {
            Self::Linear(cache) => [cache.conv.as_deref(), cache.ssm.as_deref(), None, None],
            Self::Sparse(cache) => [
                cache.latent.buffer.as_deref(),
                cache.pool_key.as_deref(),
                cache.pool_gate.as_deref(),
                cache.pooled.buffer.as_deref(),
            ],
        };
        out.extend(parts.into_iter().flatten().map(|a| a as *const MlxArray));
    }
}

/// `Err` unless slot `name` of `rec` holds at least `need` rows.
fn require_rows(
    rec: &RecurrentState,
    name: &str,
    need: i32,
    layer_idx: usize,
) -> Result<(), String> {
    if need < 0 {
        return Err(format!(
            "glm5_next forward: layer {layer_idx} has a negative offset ({need} {name} rows)"
        ));
    }
    let have = rec.get(name).map_or(0, |a| rows_along(a, 1));
    if have < need {
        return Err(format!(
            "glm5_next forward: layer {layer_idx} {name} holds {have} rows, its offset needs {need}"
        ));
    }
    Ok(())
}

/// A step-grown slot and its in-place write proof, moved out of `rec`.
fn take_step_rows(rec: &mut RecurrentState, name: &'static str, step: i32) -> StepRows {
    StepRows::from_parts(rec.take(name), rec.take_marker(name), 1, step)
}

/// Return a step-grown slot and its in-place write proof to `rec`.
fn put_step_rows(rec: &mut RecurrentState, name: &'static str, rows: StepRows) {
    let (buffer, marker) = rows.into_parts();
    rec.put(name, buffer);
    rec.put_marker(name, marker);
}

struct DecoderLayer {
    mixer: Mixer,
    ffn: Ffn,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    attn_hc: HyperConnection,
    ffn_hc: HyperConnection,
}

impl DecoderLayer {
    fn from_weights(
        weights: &WeightMap,
        config: &Glm5NextTextConfig,
        layer_idx: usize,
        act_dtype: i32,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let (gs, bits) = config.group_size_and_bits();
        let mixer = match config.mixer(layer_idx) {
            Glm5NextMixer::Linear => {
                let spec = KdaSpec {
                    hidden_size: config.hidden_size,
                    num_heads: config.linear_num_heads,
                    head_dim: config.linear_head_dim,
                    kernel_size: config.linear_conv_kernel_dim,
                    gate_lower_bound: config.linear_lower_bound,
                    use_full_rank_gate: false,
                    rms_norm_eps: config.rms_norm_eps,
                    group_size: gs,
                    bits,
                };
                Mixer::Linear(KimiK3DeltaAttention::from_spec(
                    weights,
                    &spec,
                    &format!("{prefix}.self_attn"),
                    act_dtype,
                )?)
            }
            kind => Mixer::Sparse(Glm5NextSparseAttention::from_weights(
                weights,
                config,
                &format!("{prefix}.self_attn"),
                kind == Glm5NextMixer::SparseFull,
            )?),
        };
        let ffn = if config.is_moe(layer_idx) {
            Ffn::Moe(Glm5NextMoe::from_weights(
                weights,
                &format!("{prefix}.mlp"),
                config,
            )?)
        } else {
            Ffn::Dense(Glm5NextMlp::from_weights(
                weights,
                &format!("{prefix}.mlp"),
                config,
            )?)
        };
        let hc = |site: &str| {
            HyperConnection::from_weights(
                weights,
                &format!("{prefix}.{site}"),
                config.hidden_size as i32,
                config.hc_mult as i32,
                config.hc_sinkhorn_iters as i32,
                config.hc_eps,
                config.rms_norm_eps,
            )
        };
        Ok(Self {
            mixer,
            ffn,
            input_layernorm: rms_norm(
                weights,
                &format!("{prefix}.input_layernorm"),
                config.rms_norm_eps,
            )?,
            post_attention_layernorm: rms_norm(
                weights,
                &format!("{prefix}.post_attention_layernorm"),
                config.rms_norm_eps,
            )?,
            attn_hc: hc("attn_hc")?,
            ffn_hc: hc("ffn_hc")?,
        })
    }

    /// `h` is the widened residual `[1, L, hc, D]`.
    fn forward(
        &self,
        h: &MlxArray,
        cache: &mut LayerCache,
        topk: &mut Option<TopkSelection>,
    ) -> UniquePtr<MlxArray> {
        let (x, post, comb) = self.attn_hc.forward(h);
        let x = self.input_layernorm.forward(&x);
        let out = match (&self.mixer, cache) {
            (Mixer::Linear(kda), LayerCache::Linear(cache)) => kda.forward(&x, cache),
            (Mixer::Sparse(attn), LayerCache::Sparse(cache)) => attn.forward(&x, cache, topk),
            _ => unreachable!("layer caches are built from the same mixer table"),
        };
        let h = hc_expand(&out, h, &post, &comb);
        let (x, post, comb) = self.ffn_hc.forward(&h);
        let x = self.post_attention_layernorm.forward(&x);
        let out = self.ffn.forward(&x);
        hc_expand(&out, &h, &post, &comb)
    }
}

// Model.

/// GLM-5 Next text model.
pub struct Glm5NextModel {
    pub embed_tokens: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    mixers: Vec<Glm5NextMixer>,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
    hc_mult: i32,
    act_dtype: i32,
    eos_token_ids: Vec<i32>,
    /// Rows a sparse layer's pooled-key buffer grows by ([`pool_step`]).
    pool_rows_step: i32,
    /// Tokens per indexer pool (`index_kpool`).
    index_kpool: i32,
    /// Layer state of the id-less single-sequence run (the CLI generator).
    fallback: RefCell<Vec<LayerState>>,
}

impl Glm5NextModel {
    /// Build from sanitized weights ([`sanitize::sanitize_weights`]).
    pub fn from_weights(weights: &WeightMap, config: &Glm5NextTextConfig) -> Result<Self, String> {
        let (gs, bits) = config.group_size_and_bits();
        let embed_tokens = UnifiedEmbedding::from_weights(weights, "model.embed_tokens", gs, bits)?;
        let norm_weight = take_weight(weights, "model.norm.weight")?;
        let act_dtype = mlxcel_core::array_dtype(&norm_weight);
        let norm = RMSNorm::new(norm_weight, config.rms_norm_eps);
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(weights, "lm_head", gs, bits)?)
        };
        let mixers: Vec<_> = (0..config.num_hidden_layers)
            .map(|i| config.mixer(i))
            .collect();
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(
                DecoderLayer::from_weights(weights, config, i, act_dtype)
                    .map_err(|e| format!("glm5_next layer {i}: {e}"))?,
            );
        }
        let fallback = RefCell::new(make_layer_state(&mixers));
        Ok(Self {
            embed_tokens,
            layers,
            mixers,
            norm,
            lm_head,
            hc_mult: config.hc_mult as i32,
            act_dtype,
            eos_token_ids: config.eos_token_ids(),
            pool_rows_step: pool_step(config.index_kpool as i32),
            index_kpool: config.index_kpool as i32,
            fallback,
        })
    }

    pub fn activation_dtype(&self) -> i32 {
        self.act_dtype
    }

    pub(crate) fn set_eos_token_ids(&mut self, ids: Vec<i32>) {
        if !ids.is_empty() {
            self.eos_token_ids = ids;
        }
    }

    /// Fresh live caches for a direct (test) forward.
    #[cfg(test)]
    pub(crate) fn fresh_caches(&self) -> Vec<LayerCache> {
        self.mixers
            .iter()
            .map(|&m| LayerCache::fresh(m, self.pool_rows_step))
            .collect()
    }

    /// One sequence (`input_ids` `[1, L]`) through the stack. Returns logits
    /// for every position, or only `row` when given.
    pub(crate) fn forward_row(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [LayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let h = match input_embeddings {
            Some(e) => cast_to(e, self.act_dtype),
            None => self.embed_tokens.forward(input_ids),
        };
        let shape = mlxcel_core::array_shape(&h);
        let (b, l, d) = (shape[0], shape[1], shape[2]);
        let h = mlxcel_core::expand_dims(&h, 2);
        let h = mlxcel_core::broadcast_to(&h, &[b, l, self.hc_mult, d]);
        let mut h = mlxcel_core::contiguous(&h, false);
        let mut topk: Option<TopkSelection> = None;
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, cache, &mut topk);
        }
        // Cache-state barrier (the `[c.state for c in cache]` eval upstream
        // runs after each step): the pool buffers are only read once the
        // context outgrows the dense regime, so without it their update chain
        // would pin every step's hidden state. Asynchronous, so the LM head
        // below is not serialized behind it.
        let mut state = Vec::new();
        for cache in caches.iter() {
            cache.state_arrays(&mut state);
        }
        if !state.is_empty() {
            // SAFETY: every pointer borrows a live array owned by `caches`.
            unsafe { mlxcel_core::async_eval_all(&state) };
        }
        // Upstream `norm(h.mean(axis=2))`: a plain mean over the streams.
        let h = mlxcel_core::mean_axis_native_dtype(&h, 2, false);
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    fn forward_state_row(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        state: &mut [LayerState],
        row: Option<usize>,
    ) -> Result<UniquePtr<MlxArray>, String> {
        if state.len() != self.layers.len() {
            return Err(format!(
                "glm5_next forward: {} layers of state, the model has {}",
                state.len(),
                self.layers.len()
            ));
        }
        let mut caches = Vec::with_capacity(state.len());
        for (i, (layer, &mixer)) in state.iter_mut().zip(&self.mixers).enumerate() {
            match LayerCache::take(layer, mixer, i, self.pool_rows_step, self.index_kpool) {
                Ok(cache) => caches.push(cache),
                Err(e) => {
                    for (layer, cache) in state.iter_mut().zip(caches) {
                        cache.put(layer);
                    }
                    return Err(e);
                }
            }
        }
        let logits = self.forward_row(input_ids, input_embeddings, &mut caches, row);
        for (layer, cache) in state.iter_mut().zip(caches) {
            cache.put(layer);
        }
        Ok(logits)
    }

    /// Forward `rows` sequences, one at a time, concatenating their logits.
    fn forward_rows(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        if shape.len() != 2 {
            return Err(format!(
                "glm5_next forward: input_ids must be rank 2, got {shape:?}"
            ));
        }
        if shape[0] as usize != rows.len() {
            return Err(format!(
                "glm5_next forward: input batch {} does not match {} state rows",
                shape[0],
                rows.len()
            ));
        }
        if let [row] = rows {
            return self.forward_state_row(
                request.input_ids,
                request.input_embeddings,
                row,
                request.last_pos,
            );
        }
        let mut outputs = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter_mut().enumerate() {
            let ids = mlxcel_core::utils::slice_axis(request.input_ids, 0, i as i32, i as i32 + 1);
            let embeds = request
                .input_embeddings
                .map(|e| mlxcel_core::utils::slice_axis(e, 0, i as i32, i as i32 + 1));
            outputs.push(self.forward_state_row(&ids, embeds.as_deref(), row, request.last_pos)?);
        }
        let refs: Vec<&MlxArray> = outputs.iter().map(|o| &**o).collect();
        Ok(mlxcel_core::concatenate_many(&refs, 0))
    }

    /// The id-less single-sequence run over the fallback state.
    pub fn forward_fallback(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        let request = LayerStateForward::tokens(input_ids)
            .with_embeddings(input_embeddings)
            .with_last_pos(last_pos);
        self.forward_rows(&request, &mut [&mut state])
            .expect("glm5_next fallback forward")
    }

    fn refuse_sequence_id(seq_id: SequenceId) -> ! {
        panic!(
            "GLM-5 Next state is scheduler-owned: sequence {seq_id} must be forwarded through \
             forward_layer_state with its pool layer state"
        )
    }
}

fn layer_kind(_mixer: Glm5NextMixer) -> LayerStateKind {
    LayerStateKind::Recurrent
}

fn make_layer_state(mixers: &[Glm5NextMixer]) -> Vec<LayerState> {
    mixers
        .iter()
        .map(|mixer| {
            LayerState::Recurrent(match mixer {
                Glm5NextMixer::Linear => RecurrentState::with_slots(&LINEAR_SLOTS),
                Glm5NextMixer::SparseFull => RecurrentState::with_slots(&SPARSE_FULL_SLOTS),
                Glm5NextMixer::SparseShared => RecurrentState::with_slots(&SPARSE_SHARED_SLOTS),
            })
        })
        .collect()
}

impl LanguageModel for Glm5NextModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(input_ids, None, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(input_ids, input_embeddings, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        self.forward_fallback(input_ids, None, None)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        self.forward_fallback(input_ids, input_embeddings, None)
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
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        Some(self.forward_fallback(input_ids, input_embeddings, Some(last_pos)))
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.embed_tokens.forward(input_ids))
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = make_layer_state(&self.mixers);
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(self.mixers.iter().map(|&m| layer_kind(m)).collect())
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(make_layer_state(&self.mixers))
    }

    /// KDA state is constant-size, but a sparse layer's latent history and
    /// indexer pools grow with every token. Report the consumed token count
    /// for those so long contexts stay under paged admission accounting.
    fn layer_state_paged_lengths(&self, layers: &[LayerState]) -> Vec<usize> {
        layers
            .iter()
            .zip(&self.mixers)
            .map(|(layer, mixer)| match mixer {
                Glm5NextMixer::Linear => 0,
                _ => layer.offset().max(0) as usize,
            })
            .collect()
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        self.forward_rows(request, rows)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// No layer stores attention KV in a `KVCache`: report that instead of
    /// letting the server fall back to its configured table (issue #2790).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        super::model_owned::table_less_storage_modes(self.layers.len(), |idx| {
            layer_kind(self.mixers[idx])
        })
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input_ids, None, caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(ids) = seq_ids
            && let Some(&first) = ids.first()
        {
            Self::refuse_sequence_id(first);
        }
        mlxcel_core::generate::route_batched_decode_with_ids(
            self,
            input_ids,
            seq_ids,
            batch_caches,
            |_| {
                panic!(
                    "glm5_next multi-sequence batched decode requires forward_layer_state with \
                     pool layer state"
                )
            },
        )
    }

    /// The indexer pools fold every `index_kpool` positions into one entry,
    /// so pad tokens cannot be cut back out of the state (issue #1755).
    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

#[cfg(test)]
#[path = "glm5_next_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "glm5_next_cache_tests.rs"]
mod cache_tests;
