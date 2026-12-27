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

//! IBM GraniteMoE (`granitemoe`, `GraniteMoeForCausalLM`): the Granite 3.0 /
//! 3.1 sparse-MoE decoders (`granite-3.0-1b-a400m`, `granite-3.1-3b-a800m`,
//! and their base variants).
//!
//! The block is the dense Granite block ([`super::granite`]) with the SwiGLU MLP
//! replaced by a sparse MoE, so attention, RMSNorm and the four Granite scalar
//! multipliers are reused from there unchanged:
//!
//! ```text
//! h = embed_tokens(x) * embedding_multiplier
//! h = h + self_attn(input_layernorm(h)) * residual_multiplier      // scale = attention_multiplier
//! h = h + block_sparse_moe(post_attention_layernorm(h)) * residual_multiplier
//! logits = (tied embed / lm_head)(norm(h)) / logits_scaling
//! ```
//!
//! Mirrored from the mlx-lm reference:
//! - https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/granitemoe.py
//!
//! ## Router
//!
//! `block_sparse_moe.router.layer` produces one logit per expert. The top
//! `num_experts_per_tok` are selected, and the softmax runs over ONLY those
//! logits, in float32. The expert outputs are combined in float32 and cast
//! back to the expert dtype, as the reference's
//! `(y * gates[..., None]).sum(axis=-2).astype(y.dtype)` does with its float32
//! gates. (GraniteMoeHybrid's reference keeps its gates in the activation
//! dtype, which is why this family does not share that combine.)
//!
//! ## Checkpoint layout
//!
//! The original IBM release stores each layer's experts fused:
//! `block_sparse_moe.input_linear.weight` is `[E, 2 * intermediate, hidden]`
//! with the gate rows first, and `output_linear.weight` is
//! `[E, hidden, intermediate]`. Sanitize splits `input_linear` along axis 1
//! into `switch_mlp.gate_proj` / `up_proj` and renames `output_linear` to
//! `switch_mlp.down_proj`, exactly as the reference does, so the raw bf16
//! release and an `mlx_lm.convert` export (which runs the same sanitize before
//! quantizing) both load. Unlike the reference, which keeps the two halves as
//! views of the fused tensor, each half is packed into its own buffer at load
//! (see `sanitize_weights`). A quantized fused `input_linear` cannot be sliced, so
//! it is a load error rather than a silent mis-split.

use super::granite::{self, Attention};
use super::switch_layers::{SwitchGLU, SwitchLinear};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::slice_axis;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use mlxcel_model_spec::fused_gate_up::{
    GRANITEMOE_DOWN, GRANITEMOE_GATE_UP, GraniteMoeBank, granitemoe_bank, split_fused_gate_up,
};
use serde::Deserialize;
use std::path::Path;

// Configuration.

/// `config.json` of a `granitemoe` checkpoint: the dense Granite fields plus
/// the expert count and the per-token expert fan-out.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelArgs {
    /// Every dense-Granite field (multipliers, attention shape, RoPE, tied
    /// head, quantization). `intermediate_size` is the per-expert width.
    #[serde(flatten)]
    pub base: granite::ModelArgs,

    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,

    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
}

impl ModelArgs {
    /// Reject configs the forward pass cannot run. Each of these would
    /// otherwise reach MLX as an out-of-range `argpartition` kth or a shape
    /// mismatch, which aborts the process instead of failing the load.
    pub fn validate(&self) -> Result<(), String> {
        let b = &self.base;
        if self.num_local_experts == 0 {
            return Err("granitemoe: num_local_experts must be at least 1".to_string());
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_local_experts {
            return Err(format!(
                "granitemoe: num_experts_per_tok ({}) must be between 1 and num_local_experts ({})",
                self.num_experts_per_tok, self.num_local_experts
            ));
        }
        if b.num_attention_heads == 0 || b.num_key_value_heads == 0 {
            return Err(format!(
                "granitemoe: num_attention_heads ({}) and num_key_value_heads ({}) must be at least 1",
                b.num_attention_heads, b.num_key_value_heads
            ));
        }
        if !b.num_attention_heads.is_multiple_of(b.num_key_value_heads) {
            return Err(format!(
                "granitemoe: num_attention_heads ({}) is not a multiple of num_key_value_heads ({})",
                b.num_attention_heads, b.num_key_value_heads
            ));
        }
        if b.head_dim.is_none() && !b.hidden_size.is_multiple_of(b.num_attention_heads) {
            return Err(format!(
                "granitemoe: hidden_size ({}) is not divisible by num_attention_heads ({})",
                b.hidden_size, b.num_attention_heads
            ));
        }
        // The attention here applies plain RoPE at `rope_theta`; a scaled
        // schedule would load and silently rotate wrong. Every published
        // GraniteMoE config ships `rope_scaling: null`.
        if let Some(scaling) = b.rope_scaling.as_ref().filter(|v| !v.is_null()) {
            let rope_type = scaling
                .get("rope_type")
                .or_else(|| scaling.get("type"))
                .and_then(serde_json::Value::as_str);
            if rope_type != Some("default") {
                return Err(format!(
                    "granitemoe: rope_scaling {scaling} is not supported (only plain RoPE)"
                ));
            }
        }
        Ok(())
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        // Granite 3.x checkpoints end turns with `<|end_of_text|>` (id 0).
        super::mamba::parse_eos_token_ids(&self.eos_token_id, 0)
    }
}

// Sparse MoE block (`block_sparse_moe`).

pub(crate) struct GraniteMoeMoE {
    router: UnifiedLinear,
    switch_mlp: SwitchGLU,
    top_k: i32,
    num_experts: i32,
}

impl GraniteMoeMoE {
    fn from_weights(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<Self, String> {
        let router = args.base.load_linear_with_shape(
            weights,
            &format!("{prefix}.router.layer"),
            args.base.hidden_size,
            args.num_local_experts,
        )?;
        let switch_prefix = format!("{prefix}.switch_mlp");
        let switch_mlp = SwitchGLU::from_projections(|leaf| {
            let key = format!("{switch_prefix}.{leaf}");
            let (group, bits) = args.base.quant_for(&key)?;
            SwitchLinear::from_weights(weights, &key, group, bits)
        })?;
        // check_shapes uses the gate's expert count to check the other stacks.
        if usize::try_from(switch_mlp.num_experts()) != Ok(args.num_local_experts) {
            return Err(format!(
                "{switch_prefix}.gate_proj.weight: the checkpoint stacks {} experts, but \
                 config.json declares num_local_experts {}",
                switch_mlp.num_experts(),
                args.num_local_experts
            ));
        }
        switch_mlp.check_shapes(
            &switch_prefix,
            ["gate_proj", "up_proj", "down_proj"],
            args.base.hidden_size,
            args.base.intermediate_size,
        )?;
        Ok(Self {
            router,
            switch_mlp,
            top_k: args.num_experts_per_tok as i32,
            num_experts: args.num_local_experts as i32,
        })
    }

    pub(crate) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];
        let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
        let x_flat = mlxcel_core::reshape(x, &[n, hidden_dim]);

        // Top-k by argpartition (the reference's `kth=-top_k` slice).
        let logits = self.router.forward(&x_flat);
        let kth = self.num_experts - self.top_k;
        let indices = mlxcel_core::argpartition(&logits, kth, -1);
        let topk_indices = mlxcel_core::slice(&indices, &[0, kth], &[n, self.num_experts]);

        // Softmax over only the selected logits, in float32.
        let topk_logits = mlxcel_core::take_along_axis(&logits, &topk_indices, -1);
        let topk_logits = mlxcel_core::astype(&topk_logits, mlxcel_core::dtype::FLOAT32);
        let gates = mlxcel_core::softmax(&topk_logits, -1);

        // `(y * gates[..., None]).sum(axis=-2).astype(y.dtype)`: the float32
        // gates promote the product, so the sum over experts is float32 too.
        let expert_out = self.switch_mlp.forward(&x_flat, &topk_indices);
        let expert_dtype = mlxcel_core::array_dtype(&expert_out);
        let weighted = mlxcel_core::multiply(&expert_out, &mlxcel_core::expand_dims(&gates, -1));
        let summed = mlxcel_core::sum_axis(&weighted, -2, false);
        let combined = mlxcel_core::astype(&summed, expert_dtype);

        mlxcel_core::reshape(&combined, &orig_shape)
    }
}

// Decoder layer.

struct DecoderLayer {
    self_attn: Attention,
    block_sparse_moe: GraniteMoeMoE,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    residual_multiplier: f32,
}

impl DecoderLayer {
    fn from_weights(weights: &WeightMap, args: &ModelArgs, i: usize) -> Result<Self, String> {
        let prefix = format!("model.layers.{i}");
        let self_attn =
            Attention::from_weights(weights, &args.base, &format!("{prefix}.self_attn"))?;
        let block_sparse_moe =
            GraniteMoeMoE::from_weights(weights, args, &format!("{prefix}.block_sparse_moe"))?;
        let eps = args.base.rms_norm_eps;
        let input_layernorm = RMSNorm::new(
            get_weight_copy(weights, &format!("{prefix}.input_layernorm.weight"))?,
            eps,
        );
        let post_attention_layernorm = RMSNorm::new(
            get_weight_copy(
                weights,
                &format!("{prefix}.post_attention_layernorm.weight"),
            )?,
            eps,
        );
        Ok(Self {
            self_attn,
            block_sparse_moe,
            input_layernorm,
            post_attention_layernorm,
            residual_multiplier: args.base.residual_multiplier,
        })
    }

    fn feed_forward(&self, x: &MlxArray, h: &MlxArray) -> UniquePtr<MlxArray> {
        let attn = mlxcel_core::multiply_scalar(h, self.residual_multiplier);
        let h = mlxcel_core::add(x, &attn);
        let normed = self.post_attention_layernorm.forward(&h);
        let ff = self.block_sparse_moe.forward(&normed);
        let ff = mlxcel_core::multiply_scalar(&ff, self.residual_multiplier);
        mlxcel_core::add(&h, &ff)
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn = self.self_attn.forward(&normed, cache, mask);
        self.feed_forward(x, &attn)
    }

    fn forward_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        layer_idx: usize,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let q = self.self_attn.q_proj.forward(&normed);
        let k = self.self_attn.k_proj.forward(&normed);
        let v = self.self_attn.v_proj.forward(&normed);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
            caches,
            seq_len,
            0,
            "granitemoe",
            layer_idx,
        );
        let attn = mlxcel_core::batched_decode::forward_split_attention(
            &self.self_attn,
            &q,
            &k,
            &v,
            caches,
            &metadata,
            mask,
        );
        let attn = self.self_attn.o_proj.forward(&attn);
        self.feed_forward(x, &attn)
    }
}

// Model.

pub struct GraniteMoeModel {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
    embedding_multiplier: f32,
    logits_scaling: f32,
    eos_token_ids: Vec<i32>,
}

impl GraniteMoeModel {
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        let mut weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(&mut weights, &args)?;
        Ok((model, args))
    }

    /// Build from loaded weights, applying the reference sanitize in place.
    pub fn from_weights(weights: &mut WeightMap, args: &ModelArgs) -> Result<Self, String> {
        args.validate()?;
        sanitize_weights(weights, args)?;

        let (gs, bits) = args.base.quant_for("model.embed_tokens")?;
        let embed_tokens = UnifiedEmbedding::from_weights_with_shape(
            weights,
            "model.embed_tokens",
            gs,
            bits,
            args.base.vocab_size,
            args.base.hidden_size,
        )?;
        let layers = (0..args.base.num_hidden_layers)
            .map(|i| DecoderLayer::from_weights(weights, args, i))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = RMSNorm::new(
            get_weight_copy(weights, "model.norm.weight")?,
            args.base.rms_norm_eps,
        );
        let lm_head = if args.base.tie_word_embeddings {
            None
        } else {
            let (gs, bits) = args.base.quant_for("lm_head")?;
            Some(UnifiedLinear::from_weights_with_input_width(
                weights,
                "lm_head",
                gs,
                bits,
                args.base.hidden_size,
            )?)
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            embedding_multiplier: args.base.embedding_multiplier,
            logits_scaling: args.base.logits_scaling,
            eos_token_ids: args.eos_token_ids(),
        })
    }

    /// Raw token-embedding lookup, without `embedding_multiplier`.
    pub fn input_embeddings(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
    }

    fn head(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        let h = self.norm.forward(h);
        let logits = match self.lm_head {
            Some(ref lm_head) => lm_head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        };
        mlxcel_core::divide_scalar(&logits, self.logits_scaling)
    }

    /// Forward from un-scaled embeddings, projecting every position
    /// (`row == None`) or only position `row`.
    fn forward_embeds_rows(
        &self,
        inputs_embeds: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = mlxcel_core::multiply_scalar(inputs_embeds, self.embedding_multiplier);
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, cache, mask);
        }
        let h = mlxcel_core::generate::select_row(h, row);
        self.head(&h)
    }

    fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = self.embed_tokens.forward(input_ids);
        let mut h = mlxcel_core::multiply_scalar(&h, self.embedding_multiplier);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let mut layer_caches = crate::models::batched_decode_cache::collect_layer_caches(
                batch_caches,
                "GraniteMoe",
                layer_idx,
            );
            h = layer.forward_batched(&h, &mut layer_caches, layer_idx, mask);
        }
        self.head(&h)
    }
}

// Weight sanitize (mirrors the reference `sanitize`).

/// Split each layer's fused `block_sparse_moe.input_linear` `[E, 2F, H]` into
/// `switch_mlp.gate_proj` (first `F` rows) and `switch_mlp.up_proj`, and rename
/// `output_linear` to `switch_mlp.down_proj`. The two halves are stored packed
/// (expert stride `F * H`), not as views of the fused tensor. A checkpoint that
/// already ships `switch_mlp.*` (an `mlx_lm.convert` export) passes through
/// unchanged.
pub(crate) fn sanitize_weights(weights: &mut WeightMap, args: &ModelArgs) -> Result<(), String> {
    for l in 0..args.base.num_hidden_layers {
        let prefix = format!("model.layers.{l}.block_sparse_moe");
        let input_key = format!("{prefix}.{GRANITEMOE_GATE_UP}.weight");
        // Which layout the layer ships is shared with the OpenXLA loader (#4252).
        if granitemoe_bank(&prefix, |name| weights.contains_key(name))
            != Some(GraniteMoeBank::FusedGateUp)
        {
            continue;
        }
        if weights.contains_key(&format!("{prefix}.{GRANITEMOE_GATE_UP}.scales")) {
            return Err(format!(
                "granitemoe: {prefix}.{GRANITEMOE_GATE_UP} is quantized and fused; it cannot be split \
                 into gate/up. Convert from the unquantized checkpoint (mlx_lm.convert splits it \
                 before quantizing)"
            ));
        }
        let fused = weights.remove(&input_key).expect("checked above");
        let shape: Vec<usize> = mlxcel_core::array_shape(&fused)
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0))
            .collect();
        // The gate/up row split is shared with the OpenXLA loader (#4196).
        let split =
            split_fused_gate_up(&shape).map_err(|e| format!("granitemoe: {input_key}: {e}"))?;
        let rows = |r: std::ops::Range<usize>| (r.start as i32, r.end as i32);
        let (gate_start, gate_end) = rows(split.gate);
        let (up_start, up_end) = rows(split.up);
        // Each half is packed into its own buffer here, once. As a slice it
        // would be a view whose expert stride is `2F * H` rather than
        // `F * H`, and the sorted CUDA `gather_mm` addresses expert `g` at
        // `g * F * H` (#3760), so every prefill would read the wrong experts.
        // Materialized per layer so the fused buffer is released as we go.
        let gate = mlxcel_core::contiguous(&slice_axis(&fused, 1, gate_start, gate_end), false);
        let up = mlxcel_core::contiguous(&slice_axis(&fused, 1, up_start, up_end), false);
        let ptrs: Vec<*const MlxArray> = [&gate, &up]
            .into_iter()
            .map(|a| a.as_ref().unwrap() as *const MlxArray)
            .collect();
        // SAFETY: both pointers borrow arrays that live until the inserts below.
        unsafe { mlxcel_core::eval_all(&ptrs) };
        weights.insert(format!("{prefix}.switch_mlp.gate_proj.weight"), gate);
        weights.insert(format!("{prefix}.switch_mlp.up_proj.weight"), up);
        for suffix in ["weight", "scales", "biases"] {
            if let Some(v) = weights.remove(&format!("{prefix}.{GRANITEMOE_DOWN}.{suffix}")) {
                weights.insert(format!("{prefix}.switch_mlp.down_proj.{suffix}"), v);
            }
        }
    }
    Ok(())
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

// LanguageModel trait implementation.

impl LanguageModel for GraniteMoeModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let embeds = self.input_embeddings(input_ids);
        self.forward_embeds_rows(&embeds, caches, mask, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        match input_embeddings {
            Some(embeds) => self.forward_embeds_rows(embeds, caches, mask, None),
            None => LanguageModel::forward(self, input_ids, caches, mask),
        }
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
        let row = Some(last_pos);
        Some(match input_embeddings {
            Some(embeds) => self.forward_embeds_rows(embeds, caches, mask, row),
            None => {
                let embeds = self.input_embeddings(input_ids);
                self.forward_embeds_rows(&embeds, caches, mask, row)
            }
        })
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.input_embeddings(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        route_batched_decode(self, input_ids, batch_caches, |caches| {
            self.forward_batched_impl(input_ids, caches, mask)
        })
    }
}

#[cfg(test)]
#[path = "granitemoe_tests.rs"]
mod tests;
