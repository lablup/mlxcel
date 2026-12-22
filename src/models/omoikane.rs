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

//! Omoikane hybrid Gated DeltaNet / latent-attention text decoder.

#[path = "omoikane_config.rs"]
mod config;
#[path = "omoikane_weights.rs"]
mod weights;
pub use config::ModelArgs;
pub use weights::sanitize_weights;

#[path = "omoikane_attention.rs"]
mod attention;
use attention::Attention;
use std::cell::RefCell;
use std::path::Path;

use mlxcel_core::cache::{KVCacheMode, LayerState, LayerStateForward, LayerStateKind, SequenceId};
use mlxcel_core::generate::{LanguageModel, select_row};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::slice_axis;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::bailing_moe::{
    BailingMoeGate, BailingMoeMLP, BailingMoeSparseBlock, FeedForward, ScoreFunction,
};
use super::gpt2::validate_embedding_table;
use super::model_owned::{
    forward_scheduler_owned_anonymous_batch, refuse_scheduler_owned_sequence_id,
    table_less_storage_modes, validate_layer_state_forward,
};
use super::raon1_nano::checked_linear;
use super::switch_layers::{GroupMaskFill, SwitchGLU};

fn vector<'a>(weights: &'a WeightMap, key: &str, width: usize) -> Result<&'a MlxArray, String> {
    let weight = weights.get(key).ok_or_else(|| format!("Missing {key}"))?;
    if mlxcel_core::array_shape(weight) != [width as i32] {
        return Err(format!("{key}: expected a vector of length {width}"));
    }
    Ok(weight)
}

fn load_norm(weights: &WeightMap, prefix: &str, args: &ModelArgs) -> Result<RMSNorm, String> {
    let weight = vector(weights, &format!("{prefix}.weight"), args.hidden_size)?;
    Ok(RMSNorm::new(mlxcel_core::copy(weight), args.rms_norm_eps))
}

fn load_mlp(
    weights: &WeightMap,
    prefix: &str,
    intermediate: usize,
    args: &ModelArgs,
) -> Result<BailingMoeMLP, String> {
    let hidden = args.hidden_size;
    let quant = (args.group_size(), args.bits());
    Ok(BailingMoeMLP {
        gate_proj: checked_linear(
            weights,
            &format!("{prefix}.gate_proj"),
            intermediate,
            hidden,
            quant,
        )?,
        up_proj: checked_linear(
            weights,
            &format!("{prefix}.up_proj"),
            intermediate,
            hidden,
            quant,
        )?,
        down_proj: checked_linear(
            weights,
            &format!("{prefix}.down_proj"),
            hidden,
            intermediate,
            quant,
        )?,
    })
}

fn load_ffn(
    weights: &WeightMap,
    args: &ModelArgs,
    layer: usize,
    prefix: &str,
) -> Result<FeedForward, String> {
    let Some(moe) = args
        .moe_config
        .as_ref()
        .filter(|_| !args.dense_layer_indices.contains(&layer))
    else {
        return Ok(FeedForward::Dense(load_mlp(
            weights,
            prefix,
            args.intermediate_size,
            args,
        )?));
    };
    let quant = (args.group_size(), args.bits());
    let bias = vector(
        weights,
        &format!("{prefix}.gate.e_score_correction_bias"),
        moe.n_routed_experts,
    )?;
    let gate = BailingMoeGate {
        gate_proj: checked_linear(
            weights,
            &format!("{prefix}.gate"),
            moe.n_routed_experts,
            args.hidden_size,
            quant,
        )?,
        expert_bias: Some(mlxcel_core::astype(bias, mlxcel_core::dtype::FLOAT32)),
        top_k: moe.num_experts_per_tok as i32,
        n_group: moe.group_limited_routing.n_group as i32,
        topk_group: moe.group_limited_routing.topk_group as i32,
        routed_scaling_factor: moe.routed_scaling_factor,
        norm_topk_prob: moe.norm_topk_prob,
        normalize_top1: true,
        score_function: ScoreFunction::Sigmoid,
        group_mask_fill: GroupMaskFill::NegInf,
    };
    let stacked = format!("{prefix}.switch_mlp");
    let switch_mlp = SwitchGLU::from_weights(weights, &stacked, quant.0, quant.1)?;
    switch_mlp.check_input_widths(&stacked, args.hidden_size, moe.moe_intermediate_size)?;
    for (name, out) in [
        ("gate_proj", moe.moe_intermediate_size),
        ("up_proj", moe.moe_intermediate_size),
        ("down_proj", args.hidden_size),
    ] {
        let key = format!("{stacked}.{name}.weight");
        let plane = weights.get(&key).ok_or_else(|| format!("Missing {key}"))?;
        let shape = mlxcel_core::array_shape(plane);
        if shape.len() != 3 || shape[0] != moe.n_routed_experts as i32 || shape[1] != out as i32 {
            return Err(format!(
                "{key}: expected {} experts with {out} output rows, got {shape:?}",
                moe.n_routed_experts
            ));
        }
    }
    let shared_experts = (moe.n_shared_experts != 0)
        .then(|| {
            load_mlp(
                weights,
                &format!("{prefix}.shared_experts"),
                moe.n_shared_experts * moe.moe_intermediate_size,
                args,
            )
        })
        .transpose()?;
    Ok(FeedForward::Sparse(Box::new(BailingMoeSparseBlock {
        gate,
        switch_mlp,
        shared_experts,
    })))
}

struct DecoderLayer {
    input_norm: RMSNorm,
    attention: Attention,
    is_mla: bool,
    post_attention_norm: RMSNorm,
    ffn: FeedForward,
}

impl DecoderLayer {
    fn forward(&self, x: &MlxArray, cache: &mut LayerState) -> UniquePtr<MlxArray> {
        let attention = self.attention.forward(&self.input_norm.forward(x), cache);
        let h = mlxcel_core::add(x, &attention);
        let ffn = self.ffn.forward(&self.post_attention_norm.forward(&h));
        mlxcel_core::add(&h, &ffn)
    }
}

pub struct OmoikaneModel {
    embeddings: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    norm: RMSNorm,
    head: Option<UnifiedLinear>,
    eos_ids: Vec<i32>,
    fallback: RefCell<Vec<LayerState>>,
}

impl OmoikaneModel {
    pub fn load<P: AsRef<Path>>(dir: P) -> Result<(Self, ModelArgs), String> {
        let dir = dir.as_ref();
        let json = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("Cannot read Omoikane config.json: {e}"))?;
        let json = crate::models::sanitize_config_json(&json);
        let args: ModelArgs = serde_json::from_str(&json)
            .map_err(|e| format!("Invalid Omoikane config.json: {e}"))?;
        args.validate()?;
        let weights = crate::models::load_text_weights(dir, None)?;
        Ok((Self::build(weights, &args)?, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        args.validate()?;
        // The config-backed weight route borrows raw or converted weights. Copy the
        // MLX handles (not the buffers) so both entry points share the same sanitizer.
        let owned = weights
            .iter()
            .map(|(k, v)| (k.clone(), mlxcel_core::copy(v)))
            .collect();
        Self::build(owned, args)
    }

    fn build(weights: WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let weights = sanitize_weights(weights, args)?;
        let embeddings = UnifiedEmbedding::from_weights(
            &weights,
            "model.embed_tokens",
            args.group_size(),
            args.bits(),
        )?;
        validate_embedding_table(
            &embeddings,
            "model.embed_tokens",
            args.vocab_size,
            "vocab_size",
            args.hidden_size,
            "hidden_size",
        )?;
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            let is_mla = args.mla_layer_indices.contains(&i);
            layers.push(DecoderLayer {
                is_mla,
                attention: Attention::load(&weights, &format!("{prefix}.self_attn"), args, is_mla)?,
                input_norm: load_norm(&weights, &format!("{prefix}.input_layernorm"), args)?,
                post_attention_norm: load_norm(
                    &weights,
                    &format!("{prefix}.post_attention_layernorm"),
                    args,
                )?,
                ffn: load_ffn(&weights, args, i, &format!("{prefix}.mlp"))?,
            });
        }
        let head = (!args.tie_word_embeddings)
            .then(|| {
                checked_linear(
                    &weights,
                    "lm_head",
                    args.vocab_size,
                    args.hidden_size,
                    (args.group_size(), args.bits()),
                )
            })
            .transpose()?;
        let norm = load_norm(&weights, "model.norm", args)?;
        let internal = Self::fresh_state(&layers);
        Ok(Self {
            layers,
            embeddings,
            head,
            norm,
            eos_ids: args.eos_token_ids(),
            fallback: RefCell::new(internal),
        })
    }

    fn fresh_state(layers: &[DecoderLayer]) -> Vec<LayerState> {
        layers
            .iter()
            .map(|layer| {
                if layer.is_mla {
                    LayerState::Kv(KVCache::new())
                } else {
                    super::gated_delta::fresh_gated_delta_layer_state()
                }
            })
            .collect()
    }

    fn run(
        &self,
        input: &MlxArray,
        id: Option<SequenceId>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = id {
            refuse_scheduler_owned_sequence_id("Omoikane", id)
        }
        if mlxcel_core::array_shape(input)[1] > 1 {
            self.reset_runtime_state();
        }
        self.forward_row(input, &mut self.fallback.borrow_mut(), row)
    }

    fn forward_row(
        &self,
        input: &MlxArray,
        caches: &mut [LayerState],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embeddings.forward(input);
        for (layer, cache) in self.layers.iter().zip(caches) {
            h = layer.forward(&h, cache);
        }
        let h = self.norm.forward(&select_row(h, row));
        match &self.head {
            Some(head) => head.forward(&h),
            None => self.embeddings.as_linear(&h),
        }
    }
}

impl LanguageModel for OmoikaneModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.run(input_ids, None, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.run(input_ids, id, None)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        _embeddings: Option<&MlxArray>,
        id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.run(input_ids, id, None)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        _embeddings: Option<&MlxArray>,
        id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        Some(self.run(input_ids, id, Some(last_pos)))
    }

    fn forward_batched(
        &self,
        input: &MlxArray,
        caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        forward_scheduler_owned_anonymous_batch(self, "Omoikane", input, caches, mask)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = validate_layer_state_forward("Omoikane", self.layers.len(), request, rows)?;
        if request.mask.is_some() {
            return Err("Omoikane does not support padded prefill masks".into());
        }
        for state in rows.iter() {
            for (index, (layer, cache)) in self.layers.iter().zip(state.iter()).enumerate() {
                if !matches!(
                    (layer.is_mla, cache),
                    (true, LayerState::Kv(_)) | (false, LayerState::Recurrent(_))
                ) {
                    return Err(format!("Omoikane layer {index} has the wrong state type"));
                }
            }
        }
        if let [state] = rows {
            return Ok(self.forward_row(request.input_ids, state, request.last_pos));
        }
        if rows.is_empty() || shape[1] != 1 || request.last_pos.is_some() {
            return Err("Omoikane multi-row forward supports non-empty decode batches only".into());
        }
        let logits: Vec<_> = rows
            .iter_mut()
            .enumerate()
            .map(|(i, state)| {
                self.forward_row(
                    &slice_axis(request.input_ids, 0, i as i32, i as i32 + 1),
                    state,
                    None,
                )
            })
            .collect();
        let refs: Vec<_> = logits.iter().map(|x| &**x).collect();
        Ok(mlxcel_core::concatenate_many(&refs, 0))
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = Self::fresh_state(&self.layers);
    }
    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.layers
                .iter()
                .map(|layer| {
                    if layer.is_mla {
                        LayerStateKind::Full
                    } else {
                        LayerStateKind::Recurrent
                    }
                })
                .collect(),
        )
    }
    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(Self::fresh_state(&self.layers))
    }
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        table_less_storage_modes(self.layers.len(), |i| {
            if self.layers[i].is_mla {
                LayerStateKind::Full
            } else {
                LayerStateKind::None
            }
        })
    }

    /// The generator calls this once per sequence. The state lives in the
    /// fallback slot, so starting a sequence resets it; otherwise a one-token
    /// prompt would continue the previous sequence's recurrent and MLA state.
    fn make_caches(&self) -> Vec<KVCache> {
        self.reset_runtime_state();
        Vec::new()
    }
    fn num_layers(&self) -> usize {
        self.layers.len()
    }
    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_ids.clone()
    }
    fn supports_batched_prefill(&self) -> bool {
        false
    }
    fn supports_padded_prefill(&self) -> bool {
        false
    }
    fn supports_chunked_prefill(&self) -> bool {
        false
    }
}

#[cfg(test)]
#[path = "omoikane_model_tests.rs"]
mod model_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routed_and_shared_experts_survive_raw_checkpoint_conversion() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let args: ModelArgs = serde_json::from_value(serde_json::json!({
            "hidden_size": 1, "dense_layer_indices": [],
            "moe_config": {"n_routed_experts":2, "num_experts_per_tok":1,
                           "moe_intermediate_size":1, "routed_scaling_factor":2.0}
        }))
        .unwrap();
        let prefix = "model.layers.0.mlp";
        let mut weights = WeightMap::new();
        let mut put = |name: &str, data: &[f32], shape: &[i32]| {
            weights.insert(
                format!("{prefix}.{name}"),
                mlxcel_core::from_slice_f32(data, shape),
            );
        };
        // Uncorrected scores favor expert 0. The bias selects 1, whose
        // normalized top-1 weight must be 1 before routed scaling.
        put("gate.weight", &[2., -2.], &[2, 1]);
        put("gate.e_score_correction_bias", &[0., 2.], &[2]);
        put("experts.gate_up_proj", &[1., 4., 1., 3.], &[2, 2, 1]);
        put("experts.down_proj", &[5., 2.], &[2, 1, 1]);
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            put(&format!("shared_experts.{proj}.weight"), &[1.], &[1, 1]);
        }
        let weights = sanitize_weights(weights, &args).unwrap();
        let ffn = load_ffn(&weights, &args, 0, prefix).unwrap();
        let value = ffn.forward(&mlxcel_core::from_slice_f32(&[1.], &[1, 1, 1]));
        let expected = 13. / (1. + (-1f32).exp());
        assert!((mlxcel_core::item_f32(&value) - expected).abs() < 1e-4);
    }
}
