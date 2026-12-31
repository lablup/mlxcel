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

//! KRAFTON Raon-1 mini (`model_type: "raon1_mini"`, `Raon1MiniForCausalLM`).
//!
//! A 25-layer text MoE on a 4-stream Raon_mHC residual (`raon_mhc.rs`): 18
//! Raon Delta Attention layers (`raon_rda.rs`) and 7 NoPE gated MLA layers
//! (the q-LoRA NoPE MLA of Kimi K3, `KimiK3MLAAttention`), a dense SiTU MLP
//! in layer 0 and a 128-expert top-6 sigmoid-routed MXFP8 MoE with one shared
//! expert elsewhere (`raon1_mini_moe.rs`), and an untied head.
//!
//! ```text
//! streams = broadcast(embed(ids), [B, L, n, D])
//! per layer, for (site, branch) in [(self_attn_raon_mhc, attn), (mlp_raon_mhc, mlp/moe)]:
//!     route   = site.route(streams)
//!     streams = mix(streams, branch(norm(aggregate(streams, route.h_pre))), route)
//! logits = lm_head(norm(mean(streams.f32, stream).astype(dt)))
//! ```
//!
//! Reasoning-effort steering (#3435): each layer that
//! `reasoning_effort_steering.layers` lists adds `alpha * c` to its MoE
//! output in float32 before the mHC mix, with one alpha per batch row
//! (`raon1_mini_effort.rs`). Alpha 0 (`max`, or a config without the block)
//! skips the add, which is the steering-free model bit for bit.
//!
//! Raon-1 nano (#3438) runs on this model too: a `raon1_nano` config
//! ([`RaonFamily::Nano`]) builds a dense SiLU MLP in every layer, the
//! per-layer embeddings of `raon1_nano.rs` (computed once per forward by
//! [`Raon1MiniModel::embed`], added after each layer's MLP site) and a head
//! tied to `embed_tokens`; the residual, mixers, caches and serving paths are
//! shared.
//!
//! Reference: https://huggingface.co/KRAFTON/Raon-1-mini/blob/6691a076/modeling_raon1_mini.py

use super::kimi_k3::{KimiK3MLAAttention, NopeMlaSpec};
use super::model_owned::{KvCacheLayerModes, ModelOwnedSequenceState};
use super::raon_mhc::{self, RaonMhc};
use super::raon_rda::{RaonDeltaAttention, RaonDeltaCache, RdaSpec};
use super::raon1_mini_moe::{MoeSpec, RaonMoe, RaonSituMlp};
use super::raon1_nano::{RaonPerLayerInputGate, RaonPerLayerInputs, RaonSiluMlp};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use std::path::Path;

pub use super::raon1_mini_config::{Raon1MiniConfig, RaonFamily};

#[path = "raon1_mini_lm.rs"]
mod lm;

#[path = "raon1_mini_effort.rs"]
mod effort;
use effort::EffortState;

#[path = "raon1_mini_speculative.rs"]
pub mod speculative;

#[path = "raon1_mini_snapshot.rs"]
mod snapshot;

/// Per-layer state: RDA conv window plus recurrent state, or the MLA latent
/// pair (`kv_latent`, `k_pe`) in a `KVCache`.
pub enum Raon1MiniLayerCache {
    Delta(RaonDeltaCache),
    Attn(KVCache),
}

impl Raon1MiniLayerCache {
    pub fn offset(&self) -> i32 {
        match self {
            Raon1MiniLayerCache::Delta(d) => d.offset,
            Raon1MiniLayerCache::Attn(kv) => kv.offset,
        }
    }
}

/// The masks one forward step applies under left padding.
#[derive(Default)]
pub(crate) struct StepMasks {
    /// `[B, L]` in the activation dtype: 1 for real tokens, 0 for padding.
    token_mask: Option<UniquePtr<MlxArray>>,
    /// `[B, 1, L, S]` additive (0 / -inf) mask over the MLA window.
    mla_mask: Option<UniquePtr<MlxArray>>,
}

/// Masks for a step of `l` tokens at cache offset `offset`, where row `b`
/// carries `left_pad[b]` padding tokens at absolute positions `0..pad`.
///
/// A query attends to the keys at or before it that are real, plus itself,
/// so a padded query's row never softmaxes over an empty set.
pub(crate) fn padding_masks(left_pad: &[i32], offset: i32, l: i32, act_dtype: i32) -> StepMasks {
    let b = left_pad.len() as i32;
    let s = offset + l;
    let pad = mlxcel_core::from_slice_i32(left_pad, &[b, 1, 1, 1]);
    let q_pos = mlxcel_core::reshape(&mlxcel_core::arange_i32(offset, s, 1), &[1, 1, l, 1]);
    let k_pos = mlxcel_core::reshape(&mlxcel_core::arange_i32(0, s, 1), &[1, 1, 1, s]);
    let causal = mlxcel_core::less_equal(&k_pos, &q_pos);
    let real_key = mlxcel_core::greater_equal(&k_pos, &pad);
    let own = mlxcel_core::equal(&k_pos, &q_pos);
    let allowed = mlxcel_core::logical_and(&causal, &mlxcel_core::logical_or(&real_key, &own));
    let zero = mlxcel_core::full_f32(&[1], 0.0, act_dtype);
    let neg_inf = mlxcel_core::full_f32(&[1], f32::NEG_INFINITY, act_dtype);
    let mla_mask = mlxcel_core::where_cond(&allowed, &zero, &neg_inf);
    let real_query = mlxcel_core::greater_equal(&q_pos, &pad); // [B, 1, L, 1]
    let token_mask = mlxcel_core::astype(&mlxcel_core::reshape(&real_query, &[b, l]), act_dtype);
    StepMasks {
        token_mask: Some(token_mask),
        mla_mask: Some(mla_mask),
    }
}

enum Mixer {
    Rda(RaonDeltaAttention),
    Mla(KimiK3MLAAttention),
}

enum Ffn {
    Dense(RaonSituMlp),
    Moe(RaonMoe),
    /// Raon-1 nano's SiLU MLP (every layer).
    Silu(RaonSiluMlp),
}

impl Ffn {
    /// The branch output, steered by `steer` (`[B, 1, 1]` float32 alphas)
    /// on a steered MoE layer.
    fn forward(&self, x: &MlxArray, steer: Option<&MlxArray>) -> UniquePtr<MlxArray> {
        match (self, steer) {
            (Ffn::Dense(mlp), _) => mlp.forward(x),
            (Ffn::Silu(mlp), _) => mlp.forward(x),
            (Ffn::Moe(moe), Some(alpha)) => moe.steer(moe.forward(x), alpha),
            (Ffn::Moe(moe), None) => moe.forward(x),
        }
    }
}

pub(crate) struct Raon1MiniDecoderLayer {
    layer_idx: usize,
    is_rda: bool,
    mixer: Mixer,
    ffn: Ffn,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    attn_mhc: RaonMhc,
    mlp_mhc: RaonMhc,
    /// Raon-1 nano's layer-level per-layer input, after the MLP site.
    ple_gate: Option<RaonPerLayerInputGate>,
    /// Whether single-position steps take the compiled mHC site graphs
    /// (`MLXCEL_RAON_DECODE_FUSION`, issue #3458).
    compiled_mhc: bool,
    family: RaonFamily,
}

impl Raon1MiniDecoderLayer {
    fn forward(
        &self,
        streams: &MlxArray,
        cache: &mut Raon1MiniLayerCache,
        masks: &StepMasks,
        steer: Option<&MlxArray>,
        per_layer: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_mixer(streams, steer, per_layer, |mixer, x| match (mixer, cache) {
            (Mixer::Rda(attn), Raon1MiniLayerCache::Delta(c)) => {
                attn.forward(x, c, masks.token_mask.as_deref())
            }
            (Mixer::Mla(attn), Raon1MiniLayerCache::Attn(c)) => {
                attn.forward(x, masks.mla_mask.as_deref(), c)
            }
            _ => panic!(
                "{}: cache kind mismatch at layer {}",
                self.family.model_type(),
                self.layer_idx
            ),
        })
    }

    /// Both mHC sites and the FFN around `mixer`, which runs the token
    /// mixer (RDA or MLA) on the normalized branch input `x`, then nano's
    /// per-layer input. The single sequence forward and the native batched
    /// decode differ only in the mixer. `steer` is the per-row alpha (`None`:
    /// every row at 0); `per_layer` the model-level `[B, L, layers, d]` PLE
    /// of [`Raon1MiniModel::embed`] (`None` on mini).
    fn forward_with_mixer(
        &self,
        streams: &MlxArray,
        steer: Option<&MlxArray>,
        per_layer: Option<&MlxArray>,
        mixer: impl FnOnce(&Mixer, &MlxArray) -> UniquePtr<MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let compiled = self.compiled_mhc;
        let (x, site) = self.attn_mhc.enter(streams, compiled);
        let y = mixer(&self.mixer, &self.input_layernorm.forward(&x));
        let streams = self.attn_mhc.leave(streams, &y, &site);

        let (x, site) = self.mlp_mhc.enter(&streams, compiled);
        let y = self
            .ffn
            .forward(&self.post_attention_layernorm.forward(&x), steer);
        let streams = self.mlp_mhc.leave(&streams, &y, &site);
        match (&self.ple_gate, per_layer) {
            (Some(gate), Some(per_layer)) => gate.forward(&streams, per_layer),
            (None, _) => streams,
            (Some(_), None) => panic!(
                "{}: layer {} needs the per-layer inputs of its forward",
                self.family.model_type(),
                self.layer_idx
            ),
        }
    }

    fn from_weights(
        weights: &WeightMap,
        config: &Raon1MiniConfig,
        layer_idx: usize,
        act_dtype: i32,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let family = config.family();
        let is_rda = config.is_rda_layer(layer_idx);
        let attn_prefix = format!("{prefix}.self_attn");
        let (group_size, bits) = config.dense_quant();
        let mixer = if is_rda {
            let spec = RdaSpec {
                hidden_size: config.hidden_size,
                num_heads: config.rda_num_heads(),
                head_dim: config.rda_head_dim(),
                kernel_size: config.rda_config.conv_kernel_size,
                gate_lower_bound: config.rda_config.gate_lower_bound,
                norm_eps: config.rms_norm_eps,
                group_size,
                bits,
            };
            Mixer::Rda(RaonDeltaAttention::from_weights(
                weights,
                &attn_prefix,
                spec,
            )?)
        } else {
            let spec = NopeMlaSpec {
                hidden_size: config.hidden_size,
                num_heads: config.num_attention_heads,
                q_lora_rank: (config.q_lora_rank > 0).then_some(config.q_lora_rank),
                kv_lora_rank: config.kv_lora_rank,
                qk_nope_head_dim: config.qk_nope_head_dim,
                qk_rope_head_dim: config.qk_rope_head_dim,
                v_head_dim: config.v_head_dim,
                use_output_gate: config.mla_use_output_gate,
                latent_norm_eps: config.mla_latent_norm_eps,
                group_size,
                bits,
                family: family.model_type(),
            };
            let mla = KimiK3MLAAttention::from_spec(weights, &spec, &attn_prefix)?;
            mla.check_input_widths(&spec, &attn_prefix)?;
            Mixer::Mla(mla)
        };

        let ffn = if config.is_moe_layer(layer_idx) {
            let spec = MoeSpec {
                hidden_size: config.hidden_size,
                num_experts: config.num_experts,
                top_k: config.num_experts_per_token,
                renormalize: config.moe_renormalize,
                routed_scaling_factor: config.routed_scaling_factor,
                situ_beta: config.activation_situ_beta,
                situ_linear_beta: config.activation_situ_linear_beta,
                has_shared_expert: config.num_shared_experts > 0,
            };
            let steered = config
                .reasoning_effort_steering
                .as_ref()
                .is_some_and(|s| s.steers_layer(layer_idx));
            let moe_prefix = format!("{prefix}.moe");
            let moe = RaonMoe::from_weights(weights, &moe_prefix, spec, steered)?;
            moe.check_input_widths(
                &moe_prefix,
                config.moe_intermediate_size,
                config.moe_intermediate_size * config.num_shared_experts,
            )?;
            Ffn::Moe(moe)
        } else if family == RaonFamily::Nano {
            Ffn::Silu(RaonSiluMlp::from_weights(
                weights,
                &format!("{prefix}.mlp"),
                config.hidden_size,
                config.intermediate_size,
                config.dense_quant(),
            )?)
        } else {
            let mlp_prefix = format!("{prefix}.mlp");
            let mlp = RaonSituMlp::from_weights(
                weights,
                &mlp_prefix,
                config.activation_situ_beta,
                config.activation_situ_linear_beta,
            )?;
            mlp.check_input_widths(&mlp_prefix, config.hidden_size, config.intermediate_size)?;
            Ffn::Dense(mlp)
        };

        let norm = |leaf: &str| -> Result<RMSNorm, String> {
            let key = format!("{prefix}.{leaf}.weight");
            let w = weights
                .get(&key)
                .ok_or_else(|| format!("Missing weight: {key}"))?;
            Ok(RMSNorm::new(mlxcel_core::copy(w), config.rms_norm_eps))
        };
        let site = |leaf: &str| {
            RaonMhc::from_weights(
                weights,
                &format!("{prefix}.{leaf}"),
                config.raon_mhc_streams,
                config.hidden_size,
                config.raon_mhc_selector_eps,
                config.raon_mhc_post_factor,
                act_dtype,
            )
        };
        Ok(Self {
            layer_idx,
            is_rda,
            mixer,
            ffn,
            input_layernorm: norm("input_layernorm")?,
            post_attention_layernorm: norm("post_attention_layernorm")?,
            attn_mhc: site("self_attn_raon_mhc")?,
            mlp_mhc: site("mlp_raon_mhc")?,
            ple_gate: (config.per_layer_embedding_dim > 0)
                .then(|| RaonPerLayerInputGate::from_weights(weights, config, layer_idx))
                .transpose()?,
            compiled_mhc: raon_mhc::DecodeFusion::from_env().mhc,
            family,
        })
    }
}

/// The token table (or nano's per-layer table) as the config shapes it:
/// `rows` rows of `width` (a quantized table's width is its dequantized
/// one), so a lookup bounded by `vocab_size` stays inside the table and a
/// wrong width fails by name instead of in the first reshape or norm.
///
/// Used by: Raon1Mini (a quantized `embed_tokens`), Raon1Nano
/// (`per_layer_inputs.table`, `raon1_nano.rs`)
pub(crate) fn check_embedding_table(
    table: &UnifiedEmbedding,
    key: &str,
    rows: usize,
    width: usize,
    width_field: &str,
) -> Result<(), String> {
    let got =
        super::gpt2::validate_embedding_table(table, key, rows, "vocab_size", width, width_field)?;
    if got != rows {
        return Err(format!(
            "{key}.weight has {got} rows, expected vocab_size {rows}"
        ));
    }
    Ok(())
}

pub struct Raon1MiniModel {
    pub embed_tokens: UnifiedEmbedding,
    /// Raon-1 nano's model-level per-layer inputs.
    per_layer_inputs: Option<RaonPerLayerInputs>,
    family: RaonFamily,
    layers: Vec<Raon1MiniDecoderLayer>,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
    streams: usize,
    act_dtype: i32,
    sequence_state: ModelOwnedSequenceState<Raon1MiniLayerCache>,
    kv_cache_layer_modes: KvCacheLayerModes,
    eos_token_ids: Vec<i32>,
    effort: EffortState,
}

impl Raon1MiniModel {
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, Raon1MiniConfig), String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config = Raon1MiniConfig::from_json_str(&config_str)?;
        match config.family() {
            RaonFamily::Mini => tracing::info!(
                "[Raon1Mini] {} layers ({} RDA, {} MLA), {} experts top-{}, {} mHC streams",
                config.num_hidden_layers,
                config.num_hidden_layers - config.mla_layer_indices().len(),
                config.mla_layer_indices().len(),
                config.num_experts,
                config.num_experts_per_token,
                config.raon_mhc_streams
            ),
            RaonFamily::Nano => tracing::info!(
                "[Raon1Nano] {} layers ({} RDA, {} MLA), dense SiLU MLP {}, per-layer \
                 embeddings {}, {} mHC streams",
                config.num_hidden_layers,
                config.num_hidden_layers - config.mla_layer_indices().len(),
                config.mla_layer_indices().len(),
                config.intermediate_size,
                config.per_layer_embedding_dim,
                config.raon_mhc_streams
            ),
        }
        let mut weights = crate::models::load_text_weights(model_dir, None)?;
        let mut model = Self::from_checkpoint_weights(&mut weights, &config)?;
        let from_dir = crate::loading::read_eos_token_ids(model_dir);
        if !from_dir.is_empty() {
            model.eos_token_ids = from_dir;
        }
        Ok((model, config))
    }

    /// See `raon1_mini_sanitize.rs` (and `raon1_nano_sanitize.rs` first for
    /// a nano checkpoint). Idempotent.
    pub fn sanitize_weights(
        mut weights: WeightMap,
        config: &Raon1MiniConfig,
    ) -> Result<WeightMap, String> {
        super::switch_layers::with_stack_cache(&mut weights, |weights, materialized| {
            Self::prepare_checkpoint(weights, config, materialized)
        })?;
        Ok(weights)
    }

    fn prepare_checkpoint(
        weights: &mut WeightMap,
        config: &Raon1MiniConfig,
        materialized: &mut bool,
    ) -> Result<(), String> {
        if config.family() == RaonFamily::Nano {
            super::raon1_nano_sanitize::sanitize_nano(weights, config);
        }
        super::raon1_mini_sanitize::prepare_checkpoint(weights, config, materialized)
    }

    /// [`Self::sanitize_weights`] then [`Self::from_weights`] over an
    /// in-memory checkpoint (the config-backed weight route). The map is
    /// left holding the sanitized tensors.
    pub fn from_checkpoint_weights(
        weights: &mut WeightMap,
        config: &Raon1MiniConfig,
    ) -> Result<Self, String> {
        super::switch_layers::with_stack_cache(weights, |weights, materialized| {
            Self::prepare_checkpoint(weights, config, materialized)?;
            Self::from_weights(weights, config)
        })
    }

    pub fn from_weights(weights: &WeightMap, config: &Raon1MiniConfig) -> Result<Self, String> {
        config.validate()?;
        let family = config.family();
        let embed_key = "model.embed_tokens.weight";
        let embed = weights
            .get(embed_key)
            .ok_or_else(|| format!("Missing weight: {embed_key}"))?;
        let (group_size, bits) = config.embedding_quant();
        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;
        // A quantized table (the nano MLX export's) is checked at its
        // dequantized width and computes in the dtype of its scales.
        let act_dtype = match embed_tokens.quantized() {
            Some(q) => {
                check_embedding_table(
                    &embed_tokens,
                    "model.embed_tokens",
                    config.vocab_size,
                    config.hidden_size,
                    "hidden_size",
                )?;
                mlxcel_core::array_dtype(&q.scales)
            }
            None => {
                let shape = mlxcel_core::array_shape(embed);
                if shape != [config.vocab_size as i32, config.hidden_size as i32] {
                    return Err(format!(
                        "{embed_key}: expected [vocab_size {}, hidden_size {}], got {shape:?}",
                        config.vocab_size, config.hidden_size
                    ));
                }
                mlxcel_core::array_dtype(embed)
            }
        };
        let per_layer_inputs = (config.per_layer_embedding_dim > 0)
            .then(|| RaonPerLayerInputs::from_weights(weights, config))
            .transpose()?;
        let layers = (0..config.num_hidden_layers)
            .map(|i| Raon1MiniDecoderLayer::from_weights(weights, config, i, act_dtype))
            .collect::<Result<Vec<_>, _>>()?;
        let norm = weights
            .get("model.norm.weight")
            .ok_or_else(|| "Missing weight: model.norm.weight".to_string())?;
        let lm_head = if weights.contains_key("lm_head.weight") {
            let head = match family {
                RaonFamily::Mini => {
                    let head = super::raon1_mini_quant::linear(weights, "lm_head")?;
                    head.check_input_width("lm_head", config.hidden_size)?;
                    head
                }
                RaonFamily::Nano => super::raon1_nano::checked_linear(
                    weights,
                    "lm_head",
                    config.vocab_size,
                    config.hidden_size,
                    config.dense_quant(),
                )?,
            };
            Some(head)
        } else if config.tie_word_embeddings {
            None
        } else {
            return Err("Missing weight: lm_head.weight (tie_word_embeddings is false)".into());
        };
        let kv_cache_layer_modes = KvCacheLayerModes::new();
        let internal = make_layer_caches(&layers, &kv_cache_layer_modes);
        Ok(Self {
            embed_tokens,
            per_layer_inputs,
            family,
            layers,
            norm: RMSNorm::new(mlxcel_core::copy(norm), config.rms_norm_eps),
            lm_head,
            streams: config.raon_mhc_streams,
            act_dtype,
            sequence_state: ModelOwnedSequenceState::new(internal),
            kv_cache_layer_modes,
            eos_token_ids: config.eos_token_ids(),
            effort: EffortState::new(config.reasoning_effort_steering.clone())?,
        })
    }

    pub fn activation_dtype(&self) -> i32 {
        self.act_dtype
    }

    /// Raon-1 mini or nano.
    pub fn family(&self) -> RaonFamily {
        self.family
    }

    /// Token embeddings `[B, L, hidden]` and, on Raon-1 nano, the model-level
    /// per-layer inputs `[B, L, layers, d]` every layer reads its slice of.
    /// Every forward path embeds through here, as the per-layer inputs need
    /// the token ids.
    pub(crate) fn embed(
        &self,
        input_ids: &MlxArray,
    ) -> (UniquePtr<MlxArray>, Option<UniquePtr<MlxArray>>) {
        let h = self.embed_tokens.forward(input_ids);
        let per_layer = self
            .per_layer_inputs
            .as_ref()
            .map(|p| p.forward(input_ids, &h));
        (h, per_layer)
    }

    pub fn make_layer_caches(&self) -> Vec<Raon1MiniLayerCache> {
        make_layer_caches(&self.layers, &self.kv_cache_layer_modes)
    }

    /// Logits for every position of `input_ids` against explicit `caches`,
    /// every row at the model-default effort. `left_pad` (one count per
    /// row) masks left padding out of the RDA state and the MLA window; the
    /// caller passes the same counts for every step of those rows.
    pub fn forward_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Raon1MiniLayerCache],
        left_pad: Option<&[i32]>,
    ) -> UniquePtr<MlxArray> {
        let masks = match left_pad {
            Some(pad) => {
                let l = mlxcel_core::array_shape(input_ids)[1];
                let offset = caches.first().map_or(0, Raon1MiniLayerCache::offset);
                padding_masks(pad, offset, l, self.act_dtype)
            }
            None => StepMasks::default(),
        };
        let rows = mlxcel_core::array_shape(input_ids)[0] as usize;
        let steer = self.steer_rows(&vec![self.effort.alpha(None); rows]);
        self.forward_hidden(input_ids, caches, &masks, None, steer.as_deref())
    }

    /// Embeddings ([`Self::embed`]), decoder stack, stream reduction, final
    /// norm and head over `input_ids`, for every position (`row == None`) or
    /// only `row`.
    pub(crate) fn forward_hidden(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Raon1MiniLayerCache],
        masks: &StepMasks,
        row: Option<usize>,
        steer: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        assert_eq!(
            caches.len(),
            self.layers.len(),
            "{}: one cache per layer",
            self.family.model_type()
        );
        let _rows = speculative::row_scope(false);
        let (h, per_layer) = self.embed(input_ids);
        let mut streams = raon_mhc::expand_streams(&h, self.streams);
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            streams = layer.forward(&streams, cache, masks, steer, per_layer.as_deref());
        }
        self.head(&streams, row)
    }

    /// Stream reduction, final norm and LM head, for every position
    /// (`row == None`) or only `row`.
    pub(crate) fn head(&self, streams: &MlxArray, row: Option<usize>) -> UniquePtr<MlxArray> {
        let h = raon_mhc::reduce_streams(streams, self.act_dtype);
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);
        // Row-invariant inside a speculative verify block (#3436).
        match &self.lm_head {
            Some(head) => mlxcel_core::row_invariant::linear(head, &h),
            None => mlxcel_core::row_invariant::per_row(&h, |h| self.embed_tokens.as_linear(h)),
        }
    }
}

fn make_layer_caches(
    layers: &[Raon1MiniDecoderLayer],
    modes: &KvCacheLayerModes,
) -> Vec<Raon1MiniLayerCache> {
    layers
        .iter()
        .enumerate()
        .map(|(idx, layer)| {
            if layer.is_rda {
                Raon1MiniLayerCache::Delta(RaonDeltaCache::new())
            } else {
                Raon1MiniLayerCache::Attn(KVCache::new_with_mode(
                    super::mla_batched::latent_pair_cache_mode(modes.mode_for_layer(idx)),
                ))
            }
        })
        .collect()
}

#[cfg(test)]
#[path = "raon1_mini_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "raon1_mini_block_tests.rs"]
mod block_tests;

#[cfg(test)]
#[path = "raon1_mini_steering_tests.rs"]
pub(crate) mod steering_tests;

#[cfg(test)]
#[path = "raon1_mini_export_tests.rs"]
mod export_tests;

#[cfg(test)]
#[path = "raon1_nano_tests.rs"]
mod nano_tests;
