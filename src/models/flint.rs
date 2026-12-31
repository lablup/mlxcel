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

//! RecursiveSI Flint text decoder. Its pre-norm SwiGLU blocks and mixed
//! per-sequence KV caches share the Laguna execution path. The checkpoint
//! loader selects Flint's RoPE schedule, learned sinks and FP32 reductions.
//!
//! Reference: mlx-vlm's `mlx_vlm/models/flint/{config,language}.py`
//! (MIT, see NOTICE). For configs without `no_rope_layer_indices`, the
//! sliding-only RoPE fallback follows mlx-lm's Flint model.

pub use super::flint_config::ModelArgs;
use super::flint_sanitize::prepare_checkpoint;
use super::laguna::{DecoderFamily, LagunaModel, RouterScoreFunc};
use super::laguna_layers::{
    Attention, DecoderLayer, GateMode, MLP, MLPType, SparseMoeBlock, get_weight_copy,
    validate_router_geometry,
};
use super::llama3::EosTokenId;
use super::switch_layers::{SwitchGLU, SwitchLinear};
use mlxcel_core::layers::{RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::{MlxArray, UniquePtr, array_shape, dtype, weights::WeightMap};
use std::path::Path;

pub fn load<P: AsRef<Path>>(dir: P) -> Result<(LagunaModel, ModelArgs), String> {
    let dir = dir.as_ref();
    let args: ModelArgs = serde_json::from_slice(&crate::models::sanitize_config_json_bytes(
        &std::fs::read(dir.join("config.json")).map_err(|e| e.to_string())?,
    ))
    .map_err(|e| e.to_string())?;
    args.validate()?;
    let mut weights = super::load_text_weights(dir, None)?;
    let model = from_weights(&mut weights, &args)?;
    Ok((model, args))
}

/// Both the ordinary directory loader and the in-memory loader run sanitize.
pub fn from_weights(weights: &mut WeightMap, args: &ModelArgs) -> Result<LagunaModel, String> {
    let window = args.validate()?;
    super::switch_layers::with_stack_cache(weights, |weights, materialized| {
        prepare_checkpoint(weights, args, materialized)?;
        build(weights, args, window)
    })
}

fn build(weights: &WeightMap, args: &ModelArgs, window: i32) -> Result<LagunaModel, String> {
    let b = Builder { weights, args };
    let (group, bits) = args.quant("model.embed_tokens")?;
    b.matrix_rows("model.embed_tokens", args.vocab_size)?;
    let embed_tokens = UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group, bits)?;
    super::gpt2::validate_embedding_table(
        &embed_tokens,
        "model.embed_tokens",
        args.vocab_size,
        "vocab_size",
        args.hidden_size,
        "hidden_size",
    )?;
    let rope_base = args.rope_base()?;
    let layers = (0..args.num_hidden_layers)
        .map(|i| b.layer(i, window, rope_base))
        .collect::<Result<_, _>>()?;
    let lm_head = Some(output_head(weights, args)?);
    Ok(LagunaModel {
        family: DecoderFamily::Flint,
        embed_tokens,
        layers,
        norm: b.norm("model.norm", args.hidden_size)?,
        lm_head,
        sliding_window: window,
        eos_token_ids: match &args.eos_token_id {
            None => vec![],
            Some(EosTokenId::Single(v)) => vec![*v],
            Some(EosTokenId::Multiple(v)) => v.clone(),
        },
    })
}

/// The output head with its operands held in FP32, so the FP32 final hidden
/// state is projected in FP32 as mlx-vlm's `lm_head(h.astype(float32))` is.
/// Casting the activation alone is not enough on CUDA, where mlxcel's
/// promotion table resolves bf16 with float32 to bf16 inside the matmul (or
/// `quantized_matmul`, whose output follows the activation and the scales).
/// [`crate::audio::f32_weights::promoted_subset`] therefore casts the dense
/// weight, or the affine scales and biases, once at load; the packed planes
/// stay as stored. A tied head reads the embedding planes this way.
pub(super) fn output_head(weights: &WeightMap, args: &ModelArgs) -> Result<UnifiedLinear, String> {
    let head = if args.tie_word_embeddings {
        "model.embed_tokens"
    } else {
        "lm_head"
    };
    let promoted =
        crate::audio::f32_weights::promoted_subset(weights, &format!("{head}."), |_| true);
    Builder {
        weights: &promoted,
        args,
    }
    .linear(head, args.hidden_size, args.vocab_size)
}

struct Builder<'a> {
    weights: &'a WeightMap,
    args: &'a ModelArgs,
}

impl Builder<'_> {
    fn matrix_rows(&self, p: &str, rows: usize) -> Result<(), String> {
        let key = format!("{p}.weight");
        let shape = self
            .weights
            .get(&key)
            .map(|w| array_shape(w))
            .ok_or_else(|| format!("missing {key}"))?;
        if shape.len() != 2 || shape[0] != rows as i32 {
            return Err(format!("{key}: expected {rows} rows, got {shape:?}"));
        }
        Ok(())
    }
    fn vector(&self, key: &str, width: usize) -> Result<UniquePtr<MlxArray>, String> {
        let w = get_weight_copy(self.weights, key)?;
        if array_shape(&w) != [width as i32] {
            return Err(format!("{key}: expected [{width}]"));
        }
        Ok(w)
    }
    fn norm(&self, p: &str, width: usize) -> Result<RMSNorm, String> {
        Ok(RMSNorm::new(
            self.vector(&format!("{p}.weight"), width)?,
            self.args.rms_norm_eps,
        ))
    }
    fn linear(&self, p: &str, input: usize, out: usize) -> Result<UnifiedLinear, String> {
        self.matrix_rows(p, out)?;
        let (g, b) = self.args.quant(p)?;
        let proj = UnifiedLinear::from_weights_with_mode(self.weights, p, g, b, "affine")?;
        proj.check_input_width(p, input)?;
        Ok(proj)
    }
    fn mlp(&self, p: &str, width: usize) -> Result<MLP, String> {
        let hidden = self.args.hidden_size;
        Ok(MLP {
            gate_proj: self.linear(&format!("{p}.gate_proj"), hidden, width)?,
            up_proj: self.linear(&format!("{p}.up_proj"), hidden, width)?,
            down_proj: self.linear(&format!("{p}.down_proj"), width, hidden)?,
        })
    }
    fn moe(&self, p: &str) -> Result<SparseMoeBlock, String> {
        let a = self.args;
        validate_router_geometry(
            self.weights,
            p,
            a.num_experts_per_tok,
            "gate",
            "expert_bias",
        )?;
        let stack = format!("{p}.switch_mlp");
        let switch_mlp = SwitchGLU::from_projections(|leaf| {
            let key = format!("{stack}.{leaf}");
            let shape = self
                .weights
                .get(&format!("{key}.weight"))
                .map(|w| array_shape(w))
                .ok_or_else(|| format!("missing {key}.weight"))?;
            let out = if leaf == "down_proj" {
                a.hidden_size
            } else {
                a.moe_intermediate_size
            };
            if shape.get(..2) != Some(&[a.num_experts as i32, out as i32][..]) {
                return Err(format!(
                    "{key}: expected {} experts and {out} rows, got {shape:?}",
                    a.num_experts
                ));
            }
            let (g, b) = a.quant(&key)?;
            SwitchLinear::from_weights_with_mode(self.weights, &key, g, b, "affine")
        })?;
        switch_mlp.check_input_widths(&stack, a.hidden_size, a.moe_intermediate_size)?;
        let shared_expert = (a.shared_expert_intermediate_size > 0)
            .then(|| {
                self.mlp(
                    &format!("{p}.shared_expert"),
                    a.shared_expert_intermediate_size,
                )
            })
            .transpose()?;
        Ok(SparseMoeBlock {
            fp32_routing: true,
            gate: self.linear(&format!("{p}.gate"), a.hidden_size, a.num_experts)?,
            e_score_correction_bias: self
                .weights
                .get(&format!("{p}.expert_bias"))
                .map(|w| mlxcel_core::astype(w, dtype::FLOAT32)),
            switch_mlp,
            shared_expert,
            num_experts_per_tok: a.num_experts_per_tok,
            norm_topk_prob: a.norm_topk_prob,
            routed_scaling_factor: 1.0,
            softcap: 0.0,
            score_func: RouterScoreFunc::Sigmoid,
        })
    }

    fn layer(&self, i: usize, window: i32, base: f32) -> Result<DecoderLayer, String> {
        let a = self.args;
        let p = format!("model.layers.{i}");
        let attn = format!("{p}.self_attn");
        let h = a.hidden_size;
        let q = a.num_attention_heads * a.head_dim;
        let kv = a.num_key_value_heads * a.head_dim;
        let proj = |leaf: &str, input: usize, out: usize| {
            let key = format!("{attn}.{leaf}");
            let bias = format!("{key}.bias");
            if a.attention_bias {
                self.vector(&bias, out)?;
            } else if self.weights.contains_key(&bias) {
                return Err(format!("unexpected {bias} with attention_bias=false"));
            }
            self.linear(&key, input, out)
        };
        let is_sliding = window > 0 && a.layer_types[i] == "sliding_attention";
        let self_attn = Attention {
            q_proj: proj("q_proj", h, q)?,
            k_proj: proj("k_proj", h, kv)?,
            v_proj: proj("v_proj", h, kv)?,
            o_proj: proj("o_proj", q, h)?,
            q_norm: self.norm(&format!("{attn}.q_norm"), a.head_dim)?,
            k_norm: self.norm(&format!("{attn}.k_norm"), a.head_dim)?,
            g_proj: None,
            gate_mode: GateMode::None,
            num_heads: a.num_attention_heads as i32,
            num_kv_heads: a.num_key_value_heads as i32,
            head_dim: a.head_dim as i32,
            scale: 1.0 / (a.head_dim as f32).sqrt(),
            is_sliding,
            window_size: if is_sliding { window } else { 0 },
            rope_base: base,
            rope_dims: if a.uses_rope(i) { a.head_dim as i32 } else { 0 },
            rope_freqs: None,
            rope_mscale: 1.0,
            mscale_vec: None,
            sinks: Some(self.vector(&format!("{attn}.softmax_offset"), a.num_attention_heads)?),
        };
        let mlp = format!("{p}.mlp");
        let mlp = if a.mlp_only_layers.contains(&i) {
            MLPType::Dense(self.mlp(&mlp, a.intermediate_size)?)
        } else {
            MLPType::MoE(self.moe(&mlp)?)
        };
        Ok(DecoderLayer {
            self_attn,
            mlp,
            input_layernorm: self.norm(&format!("{p}.input_layernorm"), h)?,
            post_attention_layernorm: self.norm(&format!("{p}.post_attention_layernorm"), h)?,
        })
    }
}
