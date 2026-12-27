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

//! MiniCPM5 MoE (`minicpm5_moe`) model implementation.
//!
//! Ported from mlx-vlm's
//! [`mlx_vlm/models/minicpm5_moe`](https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/minicpm5_moe)
//! (`config.py`, `language.py`), cross-checked against the published
//! `openbmb/MiniCPM5-15B-A2.5B-MLX` config and checkpoint tensor layout.
//!
//! # Gated attention
//!
//! When `use_gated_attention` is true, `self_attn.q_proj` projects to
//! `num_attention_heads * 2 * head_dim`. The output is reshaped to
//! `[B, L, H, 2 * head_dim]` and split along the last axis into the query and
//! its gate, each `[B, L, H, head_dim]`. Plain full-head RoPE (no QK-norm, no
//! scaling) rotates Q and K, attention runs, and the attention output is
//! multiplied by `sigmoid(gate)` **before** `o_proj`.
//!
//! # Dense prefix and sigmoid MoE
//!
//! Layers below `first_k_dense_replace` use a plain SwiGLU MLP; the rest use
//! a sparse MoE block. The router is `noaux_tc` without grouping: logits are
//! computed in float32 from the raw `mlp.gate.weight`, sigmoid scores are
//! ranked after adding the float32 `e_score_correction_bias` (selection only),
//! the top `num_experts_per_tok` weights are gathered from the **unbiased**
//! scores, normalized when `norm_topk_prob`, and the expert sum is scaled by
//! `routed_scaling_factor`. The optional shared expert is an ordinary SwiGLU
//! MLP whose width is `moe_intermediate_size * n_shared_experts`.
//!
//! # Float32 affine sidecars
//!
//! The published 4-bit checkpoint stores its affine `scales` and `biases` in
//! float32, so `mlx_core::quantized_matmul` promotes every linear output to
//! float32. The reference wraps its quantized linear in an
//! `ActivationDtypeLinear` that casts the output back to the activation dtype;
//! [`forward_cast`] does the same here for every linear in the family.

use crate::models::switch_layers::{SwitchGLU, build_with_stacked_experts, group_mask_scores};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::slice_axis;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

fn default_one() -> usize {
    1
}

fn default_true() -> bool {
    true
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

fn default_rope_theta() -> f32 {
    10000.0
}

fn default_routed_scaling_factor() -> f32 {
    1.0
}

fn default_hidden_act() -> String {
    "silu".to_string()
}

/// `eos_token_id` is a single id or a list of ids across configs.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    One(i32),
    Many(Vec<i32>),
}

impl EosTokenId {
    fn ids(&self) -> Vec<i32> {
        match self {
            Self::One(id) => vec![*id],
            Self::Many(ids) => ids.clone(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

/// `config.json` for `minicpm5_moe`.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub n_routed_experts: usize,
    #[serde(default = "default_one")]
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    #[serde(default = "default_one")]
    pub n_group: usize,
    #[serde(default = "default_one")]
    pub topk_group: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default)]
    pub use_gated_attention: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    pub quantization: Option<Quantization>,
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

impl ModelArgs {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .or_else(|| {
                self.quantization_config
                    .as_ref()
                    .and_then(|c| c.get("group_size"))
                    .and_then(serde_json::Value::as_i64)
                    .map(|v| v as i32)
            })
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.bits)
            .or_else(|| {
                self.quantization_config
                    .as_ref()
                    .and_then(|c| c.get("bits"))
                    .and_then(serde_json::Value::as_i64)
                    .map(|v| v as i32)
            })
            .unwrap_or(4)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        layer_idx >= self.first_k_dense_replace
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_id
            .as_ref()
            .map(EosTokenId::ids)
            .unwrap_or_default()
    }

    /// Resolve the RoPE base and refuse any scaling scheme: MiniCPM5 MoE is
    /// full-head RoPE without scaling (`make_rope` in the reference raises on
    /// anything else).
    pub fn rope_base(&self) -> Result<f32, String> {
        let parameters = self
            .rope_parameters
            .as_ref()
            .filter(|v| !v.is_null())
            .or_else(|| self.rope_scaling.as_ref().filter(|v| !v.is_null()));
        let Some(parameters) = parameters else {
            return Ok(self.rope_theta);
        };
        let Some(object) = parameters.as_object() else {
            return Err("minicpm5_moe: rope parameters must be an object".to_string());
        };
        let kind = object
            .get("rope_type")
            .or_else(|| object.get("type"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("default");
        if kind != "default" {
            return Err(format!(
                "MiniCPM5 MoE requires full-head RoPE without scaling (got rope type {kind:?})"
            ));
        }
        Ok(object
            .get("rope_theta")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(self.rope_theta))
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Run a linear and cast its output back to the activation dtype.
///
/// The published checkpoint keeps its affine scales and biases in float32, so
/// the projection promotes the output to float32. The reference's
/// `ActivationDtypeLinear` casts it back to the input dtype; without this the
/// hidden stream widens to float32 after the first projection.
fn forward_cast(layer: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    let y = layer.forward(x);
    let dtype = mlxcel_core::array_dtype(x);
    if mlxcel_core::array_dtype(&y) == dtype {
        y
    } else {
        mlxcel_core::astype(&y, dtype)
    }
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

/// `model.layers.N.mlp` for dense layers and the shared expert.
pub struct Mlp {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl Mlp {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = forward_cast(&self.gate_proj, x);
        let up = forward_cast(&self.up_proj, x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        forward_cast(&self.down_proj, &activated)
    }

    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let load = |leaf: &str| {
            UnifiedLinear::from_weights(weights, &format!("{prefix}.{leaf}"), group_size, bits)
        };
        Ok(Self {
            gate_proj: load("gate_proj")?,
            up_proj: load("up_proj")?,
            down_proj: load("down_proj")?,
        })
    }
}

// ---------------------------------------------------------------------------
// Router and MoE
// ---------------------------------------------------------------------------

/// `noaux_tc` router: float32 matmul against the raw gate weight, sigmoid
/// scores, a float32 selection-only correction bias, top-k weights from the
/// unbiased scores, optional normalization, and the routed scaling factor.
pub struct Router {
    /// `[n_routed_experts, hidden_size]` dense weight (`mlp.gate.weight`).
    pub weight: UniquePtr<MlxArray>,
    /// `[n_routed_experts]` float32, selection only (`e_score_correction_bias`).
    pub e_score_correction_bias: UniquePtr<MlxArray>,
    pub n_group: i32,
    pub topk_group: i32,
    pub top_k: i32,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
}

impl Router {
    /// Returns `(expert_indices, expert_weights)` for a `[tokens, hidden]`
    /// input. Weights are float32.
    pub fn route(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let x32 = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let weight32 = mlxcel_core::astype(&self.weight, mlxcel_core::dtype::FLOAT32);
        let weight_t = mlxcel_core::transpose_axes(&weight32, &[1, 0]);
        let logits = mlxcel_core::matmul(&x32, &weight_t);
        let scores = mlxcel_core::sigmoid(&logits);
        self.route_scores(&scores)
    }

    /// Selection and weighting from already-computed sigmoid scores, split out
    /// so it is unit-testable without a weight map.
    pub fn route_scores(&self, scores: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let bias = mlxcel_core::astype(&self.e_score_correction_bias, mlxcel_core::dtype::FLOAT32);
        let selection = mlxcel_core::add(scores, &bias);
        let selection = if self.n_group > 1 && self.topk_group < self.n_group {
            group_mask_scores(&selection, self.n_group, self.topk_group)
        } else {
            selection
        };

        // `argpartition(-selection, kth = k - 1)` then the first k, matching
        // the reference's orientation (it decides ties differently from the
        // mirrored form).
        let shape = mlxcel_core::array_shape(&selection);
        let n_experts = *shape.last().unwrap_or(&0);
        let kth = (self.top_k - 1).clamp(0, (n_experts - 1).max(0));
        let order = mlxcel_core::argpartition(&mlxcel_core::negative(&selection), kth, -1);
        let indices = slice_axis(&order, -1, 0, self.top_k);

        // Weights come from the unbiased sigmoid scores.
        let selected = mlxcel_core::take_along_axis(scores, &indices, -1);
        let selected = if self.norm_topk_prob {
            let denominator = mlxcel_core::add(
                &mlxcel_core::sum_axis(&selected, -1, true),
                &mlxcel_core::full_f32(&[1], 1e-20, mlxcel_core::dtype::FLOAT32),
            );
            mlxcel_core::divide(&selected, &denominator)
        } else {
            selected
        };

        (indices, selected)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let n_experts = i32::try_from(args.n_routed_experts)
            .map_err(|_| "minicpm5_moe: n_routed_experts does not fit in i32".to_string())?;
        let weight = get_weight_copy(weights, &format!("{prefix}.gate.weight"))?;
        let bias_key = format!("{prefix}.gate.e_score_correction_bias");
        let e_score_correction_bias = match weights.get(&bias_key) {
            Some(bias) => mlxcel_core::copy(bias),
            // The reference initializes the parameter to zeros, so a checkpoint
            // that omits it still routes with a zero correction.
            None => mlxcel_core::zeros(&[n_experts], mlxcel_core::dtype::FLOAT32),
        };
        Ok(Self {
            weight,
            e_score_correction_bias,
            n_group: i32::try_from(args.n_group)
                .map_err(|_| "minicpm5_moe: n_group does not fit in i32".to_string())?,
            topk_group: i32::try_from(args.topk_group)
                .map_err(|_| "minicpm5_moe: topk_group does not fit in i32".to_string())?,
            top_k: i32::try_from(args.num_experts_per_tok)
                .map_err(|_| "minicpm5_moe: num_experts_per_tok does not fit in i32".to_string())?,
            norm_topk_prob: args.norm_topk_prob,
            routed_scaling_factor: args.routed_scaling_factor,
        })
    }
}

pub struct Moe {
    pub gate: Router,
    pub switch_mlp: SwitchGLU,
    pub shared_experts: Option<Mlp>,
    pub routed_scaling_factor: f32,
}

impl Moe {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden = *orig_shape.last().unwrap_or(&0);
        let x_flat = if orig_shape.len() > 2 {
            let tokens: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[tokens, hidden])
        } else {
            mlxcel_core::copy(x)
        };

        let (indices, scores) = self.gate.route(&x_flat);
        let expert_out = self.switch_mlp.forward(&x_flat, &indices);
        // The reference's expert projections cast their output to the
        // activation dtype; mirror that before the float32 combine.
        let expert_out = mlxcel_core::astype(&expert_out, mlxcel_core::array_dtype(x));
        let expert_out32 = mlxcel_core::astype(&expert_out, mlxcel_core::dtype::FLOAT32);
        let weighted = mlxcel_core::multiply(&expert_out32, &mlxcel_core::expand_dims(&scores, -1));
        let summed = mlxcel_core::sum_axis(&weighted, -2, false);
        let summed = if self.routed_scaling_factor == 1.0 {
            summed
        } else {
            let scale = mlxcel_core::full_f32(
                &[1],
                self.routed_scaling_factor,
                mlxcel_core::dtype::FLOAT32,
            );
            mlxcel_core::multiply(&summed, &scale)
        };
        let mut routed = mlxcel_core::astype(&summed, mlxcel_core::array_dtype(x));
        if let Some(shared) = &self.shared_experts {
            routed = mlxcel_core::add(&routed, &shared.forward(x));
        }
        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&routed, &orig_shape)
        } else {
            routed
        }
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let gate = Router::from_weights(weights, args, prefix)?;
        let bank = format!("{prefix}.switch_mlp");
        let switch_mlp = SwitchGLU::from_weights(weights, &bank, args.group_size(), args.bits())?;
        switch_mlp.check_expert_count(&bank, args.n_routed_experts)?;
        let shared_experts = if args.n_shared_experts > 0 {
            Some(Mlp::from_weights(
                weights,
                &format!("{prefix}.shared_experts"),
                args.group_size(),
                args.bits(),
            )?)
        } else {
            None
        };
        Ok(Self {
            gate,
            switch_mlp,
            shared_experts,
            routed_scaling_factor: args.routed_scaling_factor,
        })
    }
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

pub struct Attention {
    pub q_proj: UnifiedLinear,
    pub k_proj: UnifiedLinear,
    pub v_proj: UnifiedLinear,
    pub o_proj: UnifiedLinear,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub rope_base: f32,
    pub gated: bool,
}

impl Attention {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];
        let offset = cache.offset;

        let q_dim_per_head = if self.gated {
            2 * self.head_dim
        } else {
            self.head_dim
        };
        let q = forward_cast(&self.q_proj, x);
        let k = forward_cast(&self.k_proj, x);
        let v = forward_cast(&self.v_proj, x);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, q_dim_per_head]);
        let (q, gate) = if self.gated {
            let query = slice_axis(&q, -1, 0, self.head_dim);
            let gate = slice_axis(&q, -1, self.head_dim, 2 * self.head_dim);
            (query, Some(gate))
        } else {
            (q, None)
        };
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let q = mlxcel_core::fast_rope(&q, self.head_dim, false, self.rope_base, 1.0, offset);
        let k = mlxcel_core::fast_rope(&k, self.head_dim, false, self.rope_base, 1.0, offset);

        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        let attn_out = if l > 1 && mask.is_none() {
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, self.scale, 0.0, 0)
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q, &cache_k, &cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let gated_out = match gate {
            Some(gate) => {
                let gated = mlxcel_core::multiply(&attn_out, &mlxcel_core::sigmoid(&gate));
                mlxcel_core::reshape(&gated, &[b, l, self.num_heads * self.head_dim])
            }
            None => mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]),
        };
        forward_cast(&self.o_proj, &gated_out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        rope_base: f32,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();
        let load = |leaf: &str| {
            UnifiedLinear::from_weights(weights, &format!("{prefix}.{leaf}"), group_size, bits)
        };
        let num_heads = i32::try_from(args.num_attention_heads)
            .map_err(|_| "minicpm5_moe: num_attention_heads does not fit in i32".to_string())?;
        let num_kv_heads = i32::try_from(args.num_key_value_heads)
            .map_err(|_| "minicpm5_moe: num_key_value_heads does not fit in i32".to_string())?;
        let head_dim = i32::try_from(args.head_dim)
            .map_err(|_| "minicpm5_moe: head_dim does not fit in i32".to_string())?;
        Ok(Self {
            q_proj: load("q_proj")?,
            k_proj: load("k_proj")?,
            v_proj: load("v_proj")?,
            o_proj: load("o_proj")?,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_base,
            gated: args.use_gated_attention,
        })
    }
}

// ---------------------------------------------------------------------------
// Decoder layer and model
// ---------------------------------------------------------------------------

pub enum MlpLayer {
    Dense(Mlp),
    Moe(Moe),
}

impl MlpLayer {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::Moe(moe) => moe.forward(x),
        }
    }
}

pub struct DecoderLayer {
    pub self_attn: Attention,
    pub mlp: MlpLayer,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
}

impl DecoderLayer {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, cache, mask);
        let h = mlxcel_core::add(x, &attn_out);
        let normed = self.post_attention_layernorm.forward(&h);
        let mlp_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &mlp_out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        rope_base: f32,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let self_attn =
            Attention::from_weights(weights, args, &format!("{prefix}.self_attn"), rope_base)?;
        let mlp_prefix = format!("{prefix}.mlp");
        let mlp = if args.is_moe_layer(layer_idx) {
            MlpLayer::Moe(Moe::from_weights(weights, args, &mlp_prefix)?)
        } else {
            MlpLayer::Dense(Mlp::from_weights(
                weights,
                &mlp_prefix,
                args.group_size(),
                args.bits(),
            )?)
        };
        let input_norm_weight =
            get_weight_copy(weights, &format!("{prefix}.input_layernorm.weight"))?;
        let post_norm_weight = get_weight_copy(
            weights,
            &format!("{prefix}.post_attention_layernorm.weight"),
        )?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm: RMSNorm::new(input_norm_weight, args.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(post_norm_weight, args.rms_norm_eps),
        })
    }
}

pub struct MiniCPM5MoeModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<DecoderLayer>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub eos_token_ids: Vec<i32>,
}

impl MiniCPM5MoeModel {
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_states(input_ids, caches, mask);
        self.logits_from_hidden(&h)
    }

    fn logits_from_hidden(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(ref lm_head) = self.lm_head {
            let logits = lm_head.forward(h);
            // The reference returns `logits.astype(mx.float32)`; the sampling
            // layer already converts, but match it for parity.
            mlxcel_core::astype(&logits, mlxcel_core::dtype::FLOAT32)
        } else {
            let logits = self.embed_tokens.as_linear(h);
            mlxcel_core::astype(&logits, mlxcel_core::dtype::FLOAT32)
        }
    }

    fn hidden_states(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], mask);
        }
        self.norm.forward(&h)
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;
        let mut weights = crate::models::load_text_weights(model_dir, None)?;
        // The build borrows the map, so stack per-expert planes while it is ours.
        let model = build_with_stacked_experts(
            &mut weights,
            args.num_hidden_layers,
            Some(args.n_routed_experts),
            |map| Self::from_weights(map, &args),
        )?;
        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        if args.hidden_act != "silu" {
            return Err(format!(
                "MiniCPM5 MoE requires hidden_act \"silu\", got {:?}",
                args.hidden_act
            ));
        }
        if args.num_key_value_heads == 0
            || args.num_attention_heads == 0
            || !args
                .num_attention_heads
                .is_multiple_of(args.num_key_value_heads)
            || args.num_attention_heads.saturating_mul(args.head_dim)
                > i32::MAX as usize / if args.use_gated_attention { 2 } else { 1 }
            || args.head_dim == 0
            || !args.head_dim.is_multiple_of(2)
        {
            return Err("minicpm5_moe: invalid attention head geometry".into());
        }
        // Reject invalid groups before the shared mask helper can fall back
        // to ungrouped selection or top-k can exceed the retained experts.
        if args.first_k_dense_replace < args.num_hidden_layers
            && (args.n_group == 0
                || !(1..=args.n_group).contains(&args.topk_group)
                || !args.n_routed_experts.is_multiple_of(args.n_group)
                || !(1..=args.n_routed_experts / args.n_group * args.topk_group)
                    .contains(&args.num_experts_per_tok))
        {
            return Err("minicpm5_moe: invalid expert routing geometry".into());
        }
        let rope_base = args.rope_base()?;
        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        // Grow only as layer weights are found, never from an untrusted count.
        let mut layers = Vec::new();
        for i in 0..args.num_hidden_layers {
            layers.push(DecoderLayer::from_weights(weights, args, i, rope_base)?);
        }

        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            eos_token_ids: args.eos_token_ids(),
        })
    }
}

impl LanguageModel for MiniCPM5MoeModel {
    fn supports_maskless_padded_prefill(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        // The gated attention output multiplies the attention result by a
        // projection of the block input before `o_proj`; the shared split
        // attention batched-decode path has no slot for that gate, so rows
        // decode independently until a gated shared path exists.
        BatchedDecodeKind::PerRowFallback
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        MiniCPM5MoeModel::forward(self, input_ids, caches, mask)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        if input_embeddings.is_some() {
            return None;
        }
        let h = self.hidden_states(input_ids, caches, mask);
        let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
        Some(self.logits_from_hidden(&row))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        MiniCPM5MoeModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

#[cfg(test)]
#[path = "minicpm5_moe_tests.rs"]
mod tests;
