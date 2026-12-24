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

//! Qwen4-Exp (`qwen4_exp`, Qwen3.8-Flash-Next) text backbone.
//!
//! Ported from mlx-vlm's `mlx_vlm/models/qwen4_exp/language.py`. The layer
//! stack is Qwen3.5's (GatedDeltaNet layers with every
//! `full_attention_interval`-th layer attention, interleaved MRoPE, a
//! shared-expert MoE) with four additions, each in its own file:
//!
//! * gated hyper-connection residual streams ([`hyper`]),
//! * Qwen Sparse Attention on the attention layers ([`qsa`]),
//! * a hashed n-gram embedding injected at `ple_layer_ids` ([`ple`]),
//! * zero-centered RMSNorm weights throughout ([`norm`]).
//!
//! Each attention layer carries an index cache besides its KV cache, and each
//! PLE layer a convolution window and token context besides its
//! GatedDeltaNet state, so the model owns its per-sequence state.
//!
//! ## Speculative decoding (issue #2880)
//!
//! A speculative verify block appends `K` positions that may be partly
//! rejected. [`Qwen4ExpModel::forward_speculative`] captures what a rollback
//! needs ([`rollback`]), and [`Qwen4ExpModel::rollback_speculative`] rewinds
//! every state to the accepted prefix: KV and QSA index by trimming,
//! GatedDeltaNet and the PLE convolution window by replay, the PLE n-gram
//! context by recomputation. The same hooks serve the native MTP head
//! (`qwen4_exp_mtp_target`, drafter `qwen4_exp_mtp_drafter`) and the
//! engine's prompt-lookup verify rounds (`rewind_decode_appends`). The MTP
//! drafter consumes the pre-mixer `[B, L, hc_count * hidden]` state, which
//! [`Qwen4ExpModel::forward_hidden_streams`] exposes; the `mtp.*` tensors of
//! a full checkpoint are still dropped by the target's sanitize, because the
//! drafter is loaded from its own directory.
//!
//! Rollback restores per-sequence state and never touches the n-gram table,
//! so it holds for resident and external (`ple_storage`) row stores alike.
//!
//! ## Prompt-cache snapshots (issue #2885)
//!
//! [`snapshot`] captures a sequence's whole per-sequence state for the
//! exact-prefix snapshot store, and restores it into a fresh sequence. Reuse
//! is exact-prefix only and is declined for image and video requests.
//!
//! Out of scope: the fused QSA Metal kernel, batched prefill, and MTP
//! windows with `B > 1` or with image and video requests.

#[path = "qwen4_exp_config.rs"]
pub mod config;
#[path = "qwen4_exp_dflash.rs"]
pub mod dflash;
#[path = "qwen4_exp_fp8.rs"]
pub mod fp8;
#[path = "qwen4_exp_gated_delta.rs"]
mod gated_delta;
#[path = "qwen4_exp_hyper.rs"]
mod hyper;
#[path = "qwen4_exp_layout.rs"]
pub mod layout;
#[path = "qwen4_exp_linear.rs"]
mod linear;
#[path = "qwen4_exp_modelopt.rs"]
pub mod modelopt;
#[path = "qwen4_exp_moe.rs"]
mod moe;
#[path = "qwen4_exp_norm.rs"]
pub(crate) mod norm;
#[path = "qwen4_exp_ple.rs"]
mod ple;
#[path = "qwen4_exp_ple_cache.rs"]
pub mod ple_cache;
#[path = "qwen4_exp_ple_direct.rs"]
mod ple_direct;
#[path = "qwen4_exp_ple_footprint.rs"]
pub mod ple_footprint;
#[path = "qwen4_exp_ple_io.rs"]
pub mod ple_io;
#[path = "qwen4_exp_ple_manifest.rs"]
pub mod ple_manifest;
#[path = "qwen4_exp_ple_prepare.rs"]
pub mod ple_prepare;
#[path = "qwen4_exp_ple_stats.rs"]
pub mod ple_stats;
#[path = "qwen4_exp_ple_storage.rs"]
pub mod ple_storage;
#[path = "qwen4_exp_qsa.rs"]
mod qsa;
#[path = "qwen4_exp_quant_advice.rs"]
pub(crate) mod quant_advice;
#[path = "qwen4_exp_rollback.rs"]
pub(crate) mod rollback;
#[path = "qwen4_exp_sanitize.rs"]
pub mod sanitize;
#[path = "qwen4_exp_shapes.rs"]
pub(crate) mod shapes;
#[path = "qwen4_exp_snapshot.rs"]
pub(crate) mod snapshot;
#[path = "qwen4_exp_stream.rs"]
pub mod stream;

pub use config::{
    Qwen4ExpConfig, Qwen4ExpConfigError, ResolvedQwen4ExpConfig, text_config_from_full,
};
pub use layout::{NormStorage, Qwen4ExpLayoutError};
pub use sanitize::{SanitizeOptions, SanitizedWeights, sanitize_weights, sanitize_weights_with};

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, Qwen4ExpSnapshotConfig, RecurrentState, SequenceId,
};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{KVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::gated_delta::{GATED_DELTA_SLOTS, GatedDeltaCache};
use crate::models::model_owned::KvCacheLayerModes;
use crate::models::qwen_mrope_state::{MRopeEntry, MRopeState};
use crate::models::qwen3_5::{MRopePositionSource, mrope_position_source};
use crate::models::qwen3_vl::InterleavedMRoPE;
use crate::models::speculative_exactness::{
    BlockChainExactness, ProbeKey, compare_block_against_chain, mtp_exactness_gate,
};
use crate::models::speculative_exactness_draws as draws;

use gated_delta::Qwen4ExpGatedDeltaNet;
pub(crate) use hyper::GatedResidual;
use moe::Qwen4ExpMoeBlock;
use ple::{PleCache, PleLayer};
pub(crate) use qsa::RopeContext;
use qsa::{QsaAttention, QsaIndexCache};
use rollback::{LayerCapture, RollbackLog, RollbackParts, SpeculativeCapture};

/// Test-only recorder of intermediate activations, so the rollback tests can
/// bisect a block-versus-chain difference to the stage that introduced it.
/// Compiles to nothing outside tests.
#[cfg(test)]
pub(crate) mod trace {
    use std::cell::RefCell;

    use mlxcel_core::{MlxArray, UniquePtr};

    thread_local! {
        static TRACE: RefCell<Option<Vec<(String, UniquePtr<MlxArray>)>>> =
            const { RefCell::new(None) };
    }

    pub(crate) fn start() {
        TRACE.with(|trace| *trace.borrow_mut() = Some(Vec::new()));
    }

    pub(crate) fn take() -> Vec<(String, UniquePtr<MlxArray>)> {
        TRACE.with(|trace| trace.borrow_mut().take().unwrap_or_default())
    }

    pub(crate) fn record(label: &str, array: &MlxArray) {
        TRACE.with(|trace| {
            if let Some(records) = trace.borrow_mut().as_mut() {
                records.push((label.to_string(), mlxcel_core::copy(array)));
            }
        });
    }
}

#[cfg(not(test))]
pub(crate) mod trace {
    #[inline(always)]
    pub(crate) fn record(_label: &str, _array: &mlxcel_core::MlxArray) {}
}

pub(crate) const PLE_CONV_SLOT: &str = "ple.conv_state";
pub(crate) const LINEAR_PLE_SLOTS: [&str; 3] = ["conv_state", "state_cache", PLE_CONV_SLOT];
pub(crate) const QSA_SLOTS: [&str; 3] = ["raw_keys", "positions", "block_keys"];

pub(crate) enum Qwen4ExpCache {
    Linear {
        delta: GatedDeltaCache,
        ple: Option<PleCache>,
    },
    Attention {
        kv: KVCache,
        index: QsaIndexCache,
    },
}

#[cfg(test)]
impl Qwen4ExpCache {
    /// Positions the attention layers hold, the sequence position every
    /// caller reads as the cache offset.
    pub(crate) fn offset(caches: &[Self]) -> i32 {
        caches
            .iter()
            .find_map(|cache| match cache {
                Qwen4ExpCache::Attention { kv, .. } => Some(kv.offset),
                Qwen4ExpCache::Linear { .. } => None,
            })
            .unwrap_or(0)
    }
}

/// Uniform layer-cache interface over [`Qwen4ExpCache`] (unit tests and the
/// standalone MTP drafter) and [`LayerState`] (scheduler-owned pool entries).
pub(crate) trait Qwen4ExpLayerCache {
    fn attention_offset(&self) -> Option<i32>;
    fn with_qwen4_cache<R>(&mut self, f: impl FnOnce(&mut Qwen4ExpCache) -> R) -> R;
}

impl Qwen4ExpLayerCache for Qwen4ExpCache {
    fn attention_offset(&self) -> Option<i32> {
        match self {
            Qwen4ExpCache::Attention { kv, .. } => Some(kv.offset),
            Qwen4ExpCache::Linear { .. } => None,
        }
    }

    fn with_qwen4_cache<R>(&mut self, f: impl FnOnce(&mut Qwen4ExpCache) -> R) -> R {
        f(self)
    }
}

struct Qwen4ExpLayerGuard<'a> {
    state: &'a mut LayerState,
    cache: Option<Qwen4ExpCache>,
}

impl<'a> Qwen4ExpLayerGuard<'a> {
    fn new(state: &'a mut LayerState) -> Self {
        let cache = match state {
            LayerState::Recurrent(rec) => {
                let delta = GatedDeltaCache {
                    conv_state: rec.take(GATED_DELTA_SLOTS[0]),
                    state_cache: rec.take(GATED_DELTA_SLOTS[1]),
                    offset: rec.offset,
                };
                let ple = rec.token_contexts.take().map(|contexts| PleCache {
                    conv_state: rec.take(PLE_CONV_SLOT),
                    contexts,
                });
                Qwen4ExpCache::Linear { delta, ple }
            }
            LayerState::KvWithAux { kv, aux } => {
                let kv = std::mem::replace(kv, KVCache::new());
                let index = QsaIndexCache {
                    raw_keys: aux.take(QSA_SLOTS[0]),
                    positions: aux.take(QSA_SLOTS[1]),
                    block_keys: aux.take(QSA_SLOTS[2]),
                };
                Qwen4ExpCache::Attention { kv, index }
            }
            other => panic!(
                "Qwen4-Exp forward over unexpected {} layer state",
                other.storage_name()
            ),
        };
        Self {
            state,
            cache: Some(cache),
        }
    }
}

impl Drop for Qwen4ExpLayerGuard<'_> {
    fn drop(&mut self) {
        let Some(cache) = self.cache.take() else {
            return;
        };
        match (&mut *self.state, cache) {
            (LayerState::Recurrent(rec), Qwen4ExpCache::Linear { delta, ple }) => {
                rec.put(GATED_DELTA_SLOTS[0], delta.conv_state);
                rec.put(GATED_DELTA_SLOTS[1], delta.state_cache);
                rec.offset = delta.offset;
                if let Some(ple) = ple {
                    rec.put(PLE_CONV_SLOT, ple.conv_state);
                    rec.token_contexts = Some(ple.contexts);
                }
            }
            (LayerState::KvWithAux { kv, aux }, Qwen4ExpCache::Attention { kv: new_kv, index }) => {
                *kv = new_kv;
                let index_len = index.len();
                aux.put(QSA_SLOTS[0], index.raw_keys);
                aux.put(QSA_SLOTS[1], index.positions);
                aux.put(QSA_SLOTS[2], index.block_keys);
                aux.offset = index_len;
            }
            _ => unreachable!("Qwen4ExpLayerGuard variant changed while borrowed"),
        }
    }
}

impl Qwen4ExpLayerCache for LayerState {
    fn attention_offset(&self) -> Option<i32> {
        self.as_kv().map(|kv| kv.offset)
    }

    fn with_qwen4_cache<R>(&mut self, f: impl FnOnce(&mut Qwen4ExpCache) -> R) -> R {
        let mut guard = Qwen4ExpLayerGuard::new(self);
        f(guard.cache.as_mut().expect("guard holds cache"))
    }
}

fn attention_offset_of<C: Qwen4ExpLayerCache>(caches: &[C]) -> i32 {
    caches
        .iter()
        .find_map(Qwen4ExpLayerCache::attention_offset)
        .unwrap_or(0)
}

enum Mixer {
    Linear(Qwen4ExpGatedDeltaNet),
    Attention(QsaAttention),
}

/// One decoder layer: a GatedDeltaNet or QSA mixer and the shared-expert MoE,
/// each behind a gated hyper-connection, with an optional PLE embedding.
///
/// Used by: [`Qwen4ExpModel`], the `qwen4_exp_mtp` drafter (one QSA layer
/// loaded under the `layers.0` prefix).
pub(crate) struct DecoderLayer {
    mixer: Mixer,
    ple: Option<PleLayer>,
    mlp: Qwen4ExpMoeBlock,
    attn_hyper_connection: GatedResidual,
    mlp_hyper_connection: GatedResidual,
}

impl DecoderLayer {
    /// Load decoder layer `layer_idx` of `config` from the tensors under
    /// `prefix` (`model.layers.{i}` in a target checkpoint, `layers.0` in a
    /// split-out MTP head).
    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &ResolvedQwen4ExpConfig,
        prefix: &str,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let mixer = if config.is_linear_layer(layer_idx) {
            Mixer::Linear(Qwen4ExpGatedDeltaNet::from_weights(
                weights,
                config,
                &format!("{prefix}.linear_attn"),
            )?)
        } else {
            Mixer::Attention(QsaAttention::from_weights(
                weights,
                config,
                &format!("{prefix}.self_attn"),
            )?)
        };
        let ple = match config.ple_index(layer_idx) {
            Some(index) => Some(PleLayer::from_weights(
                weights,
                config,
                &format!("{prefix}.ple"),
                index,
            )?),
            None => None,
        };
        Ok(Self {
            mixer,
            ple,
            mlp: Qwen4ExpMoeBlock::from_weights(weights, config, &format!("{prefix}.mlp"))?,
            attn_hyper_connection: GatedResidual::from_weights(
                weights,
                config,
                &format!("{prefix}.attn_hyper_connection"),
                true,
            )?,
            mlp_hyper_connection: GatedResidual::from_weights(
                weights,
                config,
                &format!("{prefix}.mlp_hyper_connection"),
                true,
            )?,
        })
    }

    pub(crate) fn is_linear(&self) -> bool {
        matches!(self.mixer, Mixer::Linear(_))
    }

    /// Whether the mixer's input projection is a dense (unquantized) matrix,
    /// as in the ModelOpt NVFP4 pack, which quantizes only the routed experts.
    ///
    /// Used by: [`Qwen4ExpModel::non_expert_projections_dense`].
    fn mixer_projection_is_dense(&self) -> bool {
        let projection = match &self.mixer {
            Mixer::Linear(delta_net) => delta_net.input_projection(),
            Mixer::Attention(attention) => attention.query_projection(),
        };
        matches!(projection, UnifiedLinear::Regular(_))
    }

    /// An empty per-sequence cache for this layer.
    pub(crate) fn make_cache(&self, kv_mode: KVCacheMode) -> Qwen4ExpCache {
        match self.mixer {
            Mixer::Linear(_) => Qwen4ExpCache::Linear {
                delta: GatedDeltaCache::new(),
                ple: self.ple.as_ref().map(|_| PleCache::default()),
            },
            Mixer::Attention(_) => Qwen4ExpCache::Attention {
                kv: KVCache::new_with_mode(kv_mode),
                index: QsaIndexCache::default(),
            },
        }
    }

    pub(crate) fn forward(
        &self,
        hidden: UniquePtr<MlxArray>,
        tokens: Option<&[Vec<i64>]>,
        cache: &mut Qwen4ExpCache,
        rope: &RopeContext<'_>,
    ) -> UniquePtr<MlxArray> {
        self.forward_captured(hidden, tokens, cache, rope, None)
    }

    /// [`Self::forward`] that also records what [`Self::rollback`] needs to
    /// unwind part of this call, when `capture` is given.
    ///
    /// A captured call is a speculative verify block, and its rows have to
    /// be the bytes single-row decode produces at each position or a
    /// temperature-0 verify would silently differ from classic decode. Every
    /// component therefore runs in its decode-equivalent form here: the QSA
    /// layer attends one query at a time, the convolutions are evaluated one
    /// output row at a time, the GatedDeltaNet projections take the fused
    /// decode matrix, the gate projections take the plain kernel rather than
    /// the prefill-only gathered form, and the MoE gathers row by row.
    pub(crate) fn forward_captured(
        &self,
        hidden: UniquePtr<MlxArray>,
        tokens: Option<&[Vec<i64>]>,
        cache: &mut Qwen4ExpCache,
        rope: &RopeContext<'_>,
        capture: Option<&mut Vec<LayerCapture>>,
    ) -> UniquePtr<MlxArray> {
        let exact = capture.is_some();
        let mut ple_capture = None;
        let hidden = match (&self.ple, &mut *cache) {
            (
                Some(ple),
                Qwen4ExpCache::Linear {
                    ple: Some(ple_cache),
                    ..
                },
            ) => {
                let tokens = tokens.expect("PLE layers need the input token ids");
                let update = ple.forward_captured(
                    &hidden,
                    tokens,
                    ple_cache,
                    exact.then_some(&mut ple_capture),
                    exact,
                );
                trace::record("ple update", &update);
                mlxcel_core::add(&hidden, &update)
            }
            (None, _) => hidden,
            (Some(_), _) => unreachable!("a PLE layer always gets a PLE cache"),
        };

        let (mixed, inject) = self.attn_hyper_connection.split(&hidden, exact);
        trace::record("attn mixed", &mixed);
        trace::record("attn inject weights", &inject);
        let mut delta_capture = None;
        let branch = match (&self.mixer, cache) {
            (Mixer::Linear(delta_net), Qwen4ExpCache::Linear { delta, .. }) => delta_net
                .forward_captured(
                    &mixed,
                    Some(delta),
                    exact.then_some(&mut delta_capture),
                    exact,
                ),
            (Mixer::Attention(attention), Qwen4ExpCache::Attention { kv, index }) => {
                if exact {
                    attention.forward_per_position(&mixed, rope, kv, index)
                } else {
                    attention.forward(&mixed, rope, kv, index)
                }
            }
            _ => unreachable!("layer caches are built from the same layer list"),
        };
        if let Some(capture) = capture {
            capture.push(match delta_capture {
                Some(delta) => LayerCapture::Linear {
                    delta,
                    ple: ple_capture,
                },
                None => LayerCapture::Attention,
            });
        }
        trace::record("mixer branch", &branch);
        let hidden = self.attn_hyper_connection.inject(&branch, &hidden, &inject);
        trace::record("after mixer", &hidden);

        let (mixed, inject) = self.mlp_hyper_connection.split(&hidden, exact);
        trace::record("mlp mixed", &mixed);
        let branch = self.mlp.forward(&mixed, exact);
        trace::record("mlp branch", &branch);
        let out = self.mlp_hyper_connection.inject(&branch, &hidden, &inject);
        trace::record("after mlp", &out);
        out
    }

    /// Drop the last `n` positions of an attention layer's cache without a
    /// capture (the `qwen4_exp_mtp` drafter's in-round trim); a linear
    /// layer cannot be trimmed.
    pub(crate) fn trim_cache(&self, cache: &mut Qwen4ExpCache, n: i32) -> Result<(), String> {
        match (&self.mixer, cache) {
            (Mixer::Attention(attention), Qwen4ExpCache::Attention { kv, index }) => {
                attention.rollback(kv, index, n, true);
                Ok(())
            }
            _ => Err(
                "Qwen4-Exp: a GatedDeltaNet layer cannot be trimmed without a capture".to_string(),
            ),
        }
    }

    /// Cut an attention layer's cache back by `n` positions to the state a
    /// direct prefill of the shorter prefix writes, for turn-boundary state
    /// checkpoints (issue #3047).
    #[cfg(test)]
    pub(crate) fn trim_cache_to_prefill_state(
        &self,
        cache: &mut Qwen4ExpCache,
        n: i32,
    ) -> Result<(), String> {
        self.trim_cache(cache, n)?;
        if let (Mixer::Attention(attention), Qwen4ExpCache::Attention { index, .. }) =
            (&self.mixer, cache)
        {
            attention.forget_unpooled_blocks(index);
        }
        Ok(())
    }

    /// Rewind `cache` to the first `keep` positions of the block `capture`
    /// describes, dropping `trim` positions.
    pub(crate) fn rollback(
        &self,
        cache: &mut Qwen4ExpCache,
        capture: &LayerCapture,
        keep: i32,
        trim: i32,
        parts: RollbackParts,
    ) -> Result<(), String> {
        match (&self.mixer, cache, capture) {
            (
                Mixer::Linear(delta_net),
                Qwen4ExpCache::Linear { delta, ple },
                LayerCapture::Linear {
                    delta: delta_capture,
                    ple: ple_capture,
                },
            ) => {
                if parts.gdn {
                    delta_net.rollback(delta, delta_capture, keep, trim);
                } else {
                    delta.offset -= trim;
                }
                match (&self.ple, ple, ple_capture) {
                    (Some(layer), Some(cache), Some(capture)) => {
                        layer.rollback(cache, capture, keep as usize, parts);
                    }
                    (None, None, None) => {}
                    _ => {
                        return Err(
                            "Qwen4-Exp rollback: the PLE capture does not match the layer"
                                .to_string(),
                        );
                    }
                }
                Ok(())
            }
            (
                Mixer::Attention(attention),
                Qwen4ExpCache::Attention { kv, index },
                LayerCapture::Attention,
            ) => {
                attention.rollback(kv, index, trim, parts.qsa_blocks);
                Ok(())
            }
            _ => Err("Qwen4-Exp rollback: the capture does not match the layer kind".to_string()),
        }
    }
}

/// Logits and the pre-mixer residual streams of one speculative forward,
/// after its rollback state has been recorded.
pub(crate) struct SpeculativeForward {
    pub(crate) logits: UniquePtr<MlxArray>,
    /// `[B, L, hc_count * hidden]`, the state the native MTP head consumes.
    pub(crate) streams: UniquePtr<MlxArray>,
    pub(crate) capture: SpeculativeCapture,
}

/// Positions the exactness probe prefills before comparing a verify block
/// against the single-token chain. Short on purpose: the probe runs once per
/// process on the real checkpoint and compares the block against the chain,
/// not the prefill against anything.
const PROBE_PROMPT_LEN: usize = 48;
/// Prompt and block draws per probe, varied so a last-ulp difference that
/// happens to land on equal bytes once does not read as exact.
const PROBE_DRAWS: usize = 2;

pub struct Qwen4ExpModel {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    hyper_connection_mixer: GatedResidual,
    lm_head: Option<UnifiedLinear>,
    config: ResolvedQwen4ExpConfig,
    mrope: InterleavedMRoPE,
    /// Mixed layer state of the id-less single-sequence run (bare `forward`,
    /// CLI and benchmarks). A scheduler sequence's state is the layer state its
    /// pool entry holds (issue #3327).
    fallback: RefCell<Vec<LayerState>>,
    /// The most recent speculative forward of the id-less fallback slot and of
    /// each active scheduler sequence, for `rewind_layer_state` and the MTP
    /// adapter's finalize.
    fallback_rollback_log: RefCell<RollbackLog>,
    sequence_rollback_logs: RefCell<HashMap<SequenceId, RollbackLog>>,
    kv_cache_layer_modes: KvCacheLayerModes,
    mrope_state: MRopeState,
}

impl Qwen4ExpModel {
    /// Build from sanitized text weights (see [`sanitize_weights`]).
    pub fn from_weights(
        weights: &WeightMap,
        config: &ResolvedQwen4ExpConfig,
    ) -> Result<Self, String> {
        let raw = &config.raw;
        let vocabulary = [raw.vocab_size, raw.hidden_size];
        let (group_size, bits) = config.quantization.for_module("model.embed_tokens");
        shapes::expect_matrix(
            weights,
            "model.embed_tokens",
            (group_size, bits),
            &vocabulary,
        )?;
        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;
        let layers = (0..raw.num_hidden_layers)
            .map(|layer_idx| {
                DecoderLayer::from_weights(
                    weights,
                    config,
                    &format!("model.layers.{layer_idx}"),
                    layer_idx,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let hyper_connection_mixer =
            GatedResidual::from_weights(weights, config, "model.hyper_connection_mixer", false)?;
        let lm_head = if raw.tie_word_embeddings {
            None
        } else {
            let (group_size, bits) = config.quantization.for_module("lm_head");
            shapes::expect_matrix(weights, "lm_head", (group_size, bits), &vocabulary)?;
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        };
        let mrope = Self::mrope_for(config);
        let model = Self {
            embed_tokens,
            layers,
            hyper_connection_mixer,
            lm_head,
            config: config.clone(),
            mrope,
            fallback: RefCell::new(Vec::new()),
            fallback_rollback_log: RefCell::new(RollbackLog::default()),
            sequence_rollback_logs: RefCell::new(HashMap::new()),
            kv_cache_layer_modes: KvCacheLayerModes::new(),
            mrope_state: MRopeState::new(),
        };
        *model.fallback.borrow_mut() = model.make_layer_states();
        Ok(model)
    }

    pub(crate) fn snapshot_config(&self) -> Qwen4ExpSnapshotConfig {
        let raw = &self.config.raw;
        Qwen4ExpSnapshotConfig {
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw
                .head_dim
                .unwrap_or(raw.hidden_size / raw.num_attention_heads),
            indexer_head_dim: raw.indexer_head_dim,
            indexer_compress_ratio: raw.indexer_compress_ratio,
            indexer_block_topk: raw.indexer_budget / raw.indexer_compress_ratio,
            linear_num_value_heads: raw.linear_num_value_heads,
            linear_value_head_dim: raw.linear_value_head_dim,
            linear_key_head_dim: raw.linear_key_head_dim,
            linear_num_key_heads: raw.linear_num_key_heads,
            linear_conv_kernel_dim: raw.linear_conv_kernel_dim,
            ple_conv_kernel_size: raw.ple_conv_kernel_size,
            ngram_size: raw.ngram_size,
        }
    }

    fn layer_kind(is_linear: bool) -> LayerStateKind {
        if is_linear {
            LayerStateKind::Recurrent
        } else {
            LayerStateKind::Full
        }
    }

    fn make_layer_states(&self) -> Vec<LayerState> {
        self.layers
            .iter()
            .enumerate()
            .map(|(layer_idx, layer)| {
                if layer.is_linear() {
                    if layer.ple.is_some() {
                        LayerState::Recurrent(RecurrentState::with_slots_and_contexts(
                            &LINEAR_PLE_SLOTS,
                        ))
                    } else {
                        LayerState::Recurrent(RecurrentState::with_slots(&GATED_DELTA_SLOTS))
                    }
                } else {
                    LayerState::KvWithAux {
                        kv: KVCache::new_with_mode(
                            self.kv_cache_layer_modes.mode_for_layer(layer_idx),
                        ),
                        aux: RecurrentState::with_slots(&QSA_SLOTS),
                    }
                }
            })
            .collect()
    }

    fn check_state_row(&self, row_idx: usize, row: &[LayerState]) -> Result<(), String> {
        if row.len() != self.layers.len() {
            return Err(format!(
                "Qwen4-Exp forward: row {row_idx} holds {} layers, model has {}",
                row.len(),
                self.layers.len()
            ));
        }
        for (layer_idx, (state, layer)) in row.iter().zip(&self.layers).enumerate() {
            let valid = if layer.is_linear() {
                matches!(state, LayerState::Recurrent(_))
            } else {
                matches!(state, LayerState::KvWithAux { .. })
            };
            if !valid {
                return Err(format!(
                    "Qwen4-Exp forward: row {row_idx}, layer {layer_idx} holds {} storage, expected {}",
                    state.storage_name(),
                    if layer.is_linear() {
                        "recurrent"
                    } else {
                        "full+aux"
                    }
                ));
            }
        }
        Ok(())
    }

    /// The interleaved MRoPE tables `config` describes.
    ///
    /// Used by: [`Self::from_weights`], the `qwen4_exp_mtp` drafter.
    pub(crate) fn mrope_for(config: &ResolvedQwen4ExpConfig) -> InterleavedMRoPE {
        InterleavedMRoPE::new_with_backend_frequencies(
            config.rope_dims(),
            config.rope.rope_theta,
            config.rope.mrope_section.clone(),
        )
    }

    pub fn config(&self) -> &ResolvedQwen4ExpConfig {
        &self.config
    }

    pub(crate) fn make_internal_caches(&self) -> Vec<Qwen4ExpCache> {
        self.layers
            .iter()
            .enumerate()
            .map(|(layer_idx, layer)| {
                layer.make_cache(self.kv_cache_layer_modes.mode_for_layer(layer_idx))
            })
            .collect()
    }

    pub fn get_embed_tokens(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
    }

    /// `[3, B, L]` text positions continuing from `offset`.
    ///
    /// Used by: [`Self::forward_hidden_streams_tapped`], the `qwen4_exp_mtp` drafter.
    pub(crate) fn text_positions(batch: i32, seq_len: i32, offset: i32) -> UniquePtr<MlxArray> {
        let positions = mlxcel_core::arange_i32(offset, offset + seq_len, 1);
        let positions = mlxcel_core::reshape(&positions, &[1, 1, seq_len]);
        mlxcel_core::broadcast_to(&positions, &[3, batch, seq_len])
    }

    fn host_tokens(input_ids: &MlxArray) -> Vec<Vec<i64>> {
        let shape = mlxcel_core::array_shape(input_ids);
        let ids = mlxcel_core::astype(input_ids, mlxcel_core::dtype::INT32);
        mlxcel_core::eval(&ids);
        let flat: Vec<i64> = mlxcel_core::array_to_raw_bytes(&ids)
            .chunks_exact(4)
            .map(|chunk| i64::from(i32::from_le_bytes(chunk.try_into().expect("4-byte chunk"))))
            .collect();
        flat.chunks(shape[1].max(1) as usize)
            .map(<[i64]>::to_vec)
            .collect()
    }

    /// Run the layer stack: the `[B, L, hc_count * hidden]` residual streams
    /// before the final mixer, which is what the native MTP head consumes
    /// (upstream captures it as the `capture_layer_ids == []` hidden).
    ///
    /// With `capture`, every layer records what a rollback of this call needs.
    pub(crate) fn forward_hidden_streams<C: Qwen4ExpLayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        position_ids: Option<UniquePtr<MlxArray>>,
        capture: Option<&mut Vec<LayerCapture>>,
    ) -> UniquePtr<MlxArray> {
        self.forward_hidden_streams_tapped(
            input_ids,
            input_embeddings,
            caches,
            position_ids,
            capture,
            None,
        )
    }

    /// [`Self::forward_hidden_streams`] that also collects, after every layer
    /// `taps` names, that layer's output collapsed by the final mixer
    /// (`[B, L, hidden]`, upstream `Qwen4ExpModel.__call__`'s
    /// `capture_layer_ids` hidden). The collapse is a side branch: the
    /// streams the next layer reads are untouched.
    ///
    /// Used by: [`Self::forward_hidden_streams`] (MTP, prompt lookup, classic
    /// decode), the DFlash target (`Qwen4ExpModel::dflash_prefill`,
    /// `Qwen4ExpModel::dflash_verify`).
    pub(crate) fn forward_hidden_streams_tapped<C: Qwen4ExpLayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        position_ids: Option<UniquePtr<MlxArray>>,
        mut capture: Option<&mut Vec<LayerCapture>>,
        mut taps: Option<&mut dflash::LayerTaps<'_>>,
    ) -> UniquePtr<MlxArray> {
        let embeddings = match input_embeddings {
            Some(embeddings) => mlxcel_core::copy(embeddings),
            None => self.embed_tokens.forward(input_ids),
        };
        let shape = mlxcel_core::array_shape(&embeddings);
        let (batch, seq_len) = (shape[0], shape[1]);
        let mut hidden = mlxcel_core::tile(&embeddings, &[1, 1, self.config.raw.hc_count as i32]);

        let positions = match position_ids {
            Some(positions) => mlxcel_core::astype(&positions, mlxcel_core::dtype::INT32),
            None => Self::text_positions(batch, seq_len, attention_offset_of(caches)),
        };
        let rope = RopeContext::new(&self.mrope, positions);
        let tokens = self
            .layers
            .iter()
            .any(|layer| layer.ple.is_some())
            .then(|| Self::host_tokens(input_ids));

        for (layer_idx, (layer, cache)) in self.layers.iter().zip(caches.iter_mut()).enumerate() {
            hidden = cache.with_qwen4_cache(|typed_cache| {
                layer.forward_captured(
                    hidden,
                    tokens.as_deref(),
                    typed_cache,
                    &rope,
                    capture.as_deref_mut(),
                )
            });
            if let Some(taps) = taps.as_deref_mut() {
                taps.record(self, layer_idx, &hidden);
            }
            if seq_len == 1 {
                // Match mlx-vlm's decode scheduling: submit each layer while
                // the CPU builds the next one instead of queuing the whole graph.
                mlxcel_core::async_eval(&hidden);
            }
        }
        hidden
    }

    /// Run the layer stack and collapse the hyper-connection streams:
    /// `[B, L, hidden]` before the LM head.
    pub(crate) fn forward_hidden<C: Qwen4ExpLayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        position_ids: Option<UniquePtr<MlxArray>>,
    ) -> UniquePtr<MlxArray> {
        let streams =
            self.forward_hidden_streams(input_ids, input_embeddings, caches, position_ids, None);
        self.collapse_streams(&streams, false)
    }

    /// The final mixer: `[.., hc_count * hidden]` streams to the `[.., hidden]`
    /// state the LM head reads (upstream `_mtp_logits_hidden`).
    /// `decode_equivalent` is the speculative verify block's contract
    /// (`DecoderLayer::forward_captured`).
    pub(crate) fn collapse_streams(
        &self,
        streams: &MlxArray,
        decode_equivalent: bool,
    ) -> UniquePtr<MlxArray> {
        self.hyper_connection_mixer
            .collapse(streams, decode_equivalent)
    }

    pub(crate) fn logits(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        match &self.lm_head {
            Some(lm_head) => lm_head.forward(hidden),
            None => self.embed_tokens.as_linear(hidden),
        }
    }

    /// [`Self::logits`] for a speculative verify block: the LM head is
    /// applied in the row groups whose kernel matches single-row decode (see
    /// `linear::decode_equivalent_projection`). Off Metal a tied head takes
    /// the row groups of a verify projection too, a packed table those of a
    /// quantized one (issue #4228), and a dense table one weight read for the
    /// block through `mlxcel_core::gemv_rows` on CUDA (issue #4336), one row
    /// at a time where that kernel does not apply; on Metal it keeps its
    /// single call.
    fn logits_decode_equivalent(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        match &self.lm_head {
            Some(lm_head) => linear::decode_equivalent_projection(lm_head, hidden),
            None => linear::verify_rows(
                hidden,
                !matches!(self.embed_tokens, UnifiedEmbedding::Regular(_)),
                |rows| self.embed_tokens.as_linear(rows),
                |block| match &self.embed_tokens {
                    UnifiedEmbedding::Regular(table)
                        if !self.embed_tokens.has_active_runtime_lora() =>
                    {
                        mlxcel_core::gemv_rows::product(block, &table.weight)
                    }
                    _ => None,
                },
            ),
        }
    }

    /// A speculative verify forward over `input_ids`: the logits, the
    /// pre-mixer streams and the rollback capture of the appended block.
    pub(crate) fn forward_speculative<C: Qwen4ExpLayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
        position_ids: Option<UniquePtr<MlxArray>>,
    ) -> SpeculativeForward {
        let appended = mlxcel_core::array_shape(input_ids)[1];
        let mut layers = Vec::with_capacity(self.layers.len());
        let streams =
            self.forward_hidden_streams(input_ids, None, caches, position_ids, Some(&mut layers));
        let collapsed = self.collapse_streams(&streams, true);
        trace::record("collapse", &collapsed);
        let logits = self.logits_decode_equivalent(&collapsed);
        trace::record("logits", &logits);
        SpeculativeForward {
            logits,
            streams,
            capture: SpeculativeCapture { appended, layers },
        }
    }

    /// Rewind `caches` to the first `keep` positions of the block `capture`
    /// describes; `keep == capture.appended` is a no-op.
    pub(crate) fn rollback_speculative<C: Qwen4ExpLayerCache>(
        &self,
        caches: &mut [C],
        capture: &SpeculativeCapture,
        keep: i32,
    ) -> Result<(), String> {
        self.rollback_speculative_parts(caches, capture, keep, RollbackParts::ALL)
    }

    /// [`Self::rollback_speculative`] restoring only `parts`; the rollback
    /// tests use it to show what each part is for.
    pub(crate) fn rollback_speculative_parts<C: Qwen4ExpLayerCache>(
        &self,
        caches: &mut [C],
        capture: &SpeculativeCapture,
        keep: i32,
        parts: RollbackParts,
    ) -> Result<(), String> {
        if keep < 0 || keep > capture.appended {
            return Err(format!(
                "Qwen4-Exp rollback: cannot keep {keep} of a {}-position block",
                capture.appended
            ));
        }
        if capture.layers.len() != self.layers.len() || caches.len() != self.layers.len() {
            return Err(format!(
                "Qwen4-Exp rollback: {} captured layers and {} caches for {} layers",
                capture.layers.len(),
                caches.len(),
                self.layers.len()
            ));
        }
        let trim = capture.appended - keep;
        if trim == 0 {
            return Ok(());
        }
        for ((layer, cache), layer_capture) in self
            .layers
            .iter()
            .zip(caches.iter_mut())
            .zip(&capture.layers)
        {
            cache.with_qwen4_cache(|typed_cache| {
                layer.rollback(typed_cache, layer_capture, keep, trim, parts)
            })?;
        }
        Ok(())
    }

    /// Unwind the last `n` positions appended by the speculative forwards in
    /// `log`, newest first. A block that is only partly unwound stays in the
    /// log, truncated, so a later rewind can reach into it again.
    fn rewind_appends<C: Qwen4ExpLayerCache>(
        &self,
        caches: &mut [C],
        log: &mut RollbackLog,
        mut n: i32,
    ) -> Result<(), String> {
        if n > log.appended() {
            return Err(format!(
                "Qwen4-Exp rewind: {n} positions requested but the {} logged speculative \
                 forward(s) appended {}",
                log.len(),
                log.appended()
            ));
        }
        while n > 0 {
            let capture = log
                .pop()
                .ok_or_else(|| "Qwen4-Exp rewind: no speculative forward left".to_string())?;
            if n >= capture.appended {
                self.rollback_speculative(caches, &capture, 0)?;
                n -= capture.appended;
            } else {
                let keep = capture.appended - n;
                self.rollback_speculative(caches, &capture, keep)?;
                log.push(capture.truncated(keep));
                n = 0;
            }
        }
        Ok(())
    }

    /// MRoPE positions for this call: the window of a stored multimodal
    /// prefill, the stored delta continued past it, or `None` for plain text
    /// positions.
    fn resolve_positions(
        &self,
        seq_id: Option<SequenceId>,
        batch: i32,
        seq_len: i32,
        cache_offset: i32,
    ) -> Option<UniquePtr<MlxArray>> {
        self.mrope_state.with_entry(seq_id, |entry| {
            let stored_shape = entry
                .position_ids
                .as_ref()
                .map(|stored| mlxcel_core::array_shape(stored));
            match mrope_position_source(stored_shape.as_deref(), batch, seq_len, cache_offset) {
                MRopePositionSource::SliceStored { start, end } => {
                    let stored = entry.position_ids.as_ref()?;
                    let shape = stored_shape.as_ref()?;
                    Some(mlxcel_core::slice(
                        stored,
                        &[0, 0, start],
                        &[shape[0], shape[1], end],
                    ))
                }
                MRopePositionSource::Recompute => entry
                    .rope_deltas
                    .map(|delta| Self::text_positions(batch, seq_len, cache_offset + delta)),
            }
        })
    }

    fn with_rollback_log<R>(
        &self,
        seq_id: Option<SequenceId>,
        f: impl FnOnce(&mut RollbackLog) -> R,
    ) -> R {
        match seq_id {
            Some(id) => {
                let mut logs = self.sequence_rollback_logs.borrow_mut();
                f(logs.entry(id).or_default())
            }
            None => f(&mut self.fallback_rollback_log.borrow_mut()),
        }
    }

    fn with_layer_state<R>(
        &self,
        state: Option<&mut [LayerState]>,
        f: impl FnOnce(&mut [LayerState]) -> R,
    ) -> R {
        match state {
            Some(state) => f(state),
            None => f(&mut self.fallback.borrow_mut()),
        }
    }

    fn refuse_sequence_id(seq_id: SequenceId) -> ! {
        panic!(
            "Qwen4-Exp state is scheduler-owned: sequence {seq_id} must be forwarded through \
             forward_layer_state with its pool layer state"
        )
    }

    /// The classic and engine forward over scheduler-owned or fallback layer
    /// state: inside an engine speculative scope the appended block is captured
    /// for `rewind_layer_state`; any other forward commits what came before it
    /// and drops the captures.
    fn forward_layer_state_hidden(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [LayerState],
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        let ids_shape = mlxcel_core::array_shape(input_ids);
        let speculative = mlxcel_core::cache::speculative_append_active();
        let positions = self.resolve_positions(
            seq_id,
            ids_shape[0],
            ids_shape[1],
            attention_offset_of(caches),
        );
        if speculative {
            let mut layers = Vec::with_capacity(self.layers.len());
            let streams = self.forward_hidden_streams(
                input_ids,
                input_embeddings,
                caches,
                positions,
                Some(&mut layers),
            );
            self.with_rollback_log(seq_id, |log| {
                log.push(SpeculativeCapture {
                    appended: ids_shape[1],
                    layers,
                });
            });
            self.collapse_streams(&streams, true)
        } else {
            self.with_rollback_log(seq_id, RollbackLog::clear);
            self.forward_hidden(input_ids, input_embeddings, caches, positions)
        }
    }

    fn forward_layer_state_single(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [LayerState],
        seq_id: Option<SequenceId>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let hidden = self.forward_layer_state_hidden(input_ids, input_embeddings, caches, seq_id);
        let hidden = match last_pos {
            Some(pos) => {
                let shape = mlxcel_core::array_shape(&hidden);
                let last = pos as i32;
                mlxcel_core::slice(&hidden, &[0, last, 0], &[shape[0], last + 1, shape[2]])
            }
            None => hidden,
        };
        if mlxcel_core::cache::speculative_append_active() && last_pos.is_none() {
            self.logits_decode_equivalent(&hidden)
        } else {
            self.logits(&hidden)
        }
    }

    fn forward_sequence(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        let mut caches = self.fallback.borrow_mut();
        self.forward_layer_state_single(input_ids, input_embeddings, &mut caches, None, None)
    }

    fn forward_sequence_last(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        let mut caches = self.fallback.borrow_mut();
        self.forward_layer_state_single(
            input_ids,
            input_embeddings,
            &mut caches,
            None,
            Some(last_pos),
        )
    }

    fn forward_rows_sequential(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            Self::refuse_sequence_id(seq_id);
        }
        self.forward_sequence(input_ids, None, None)
    }

    // === Sequence-routed speculative hooks (MTP target adapter) ============
    //
    // `MtpTarget` is `&self`-only with no cache parameter, so the adapter
    // (`qwen4_exp_mtp_target`) carries the pool's layer state for the tick
    // (or `None` for the offline CLI fallback slot), as the Qwen 3.5 adapter
    // does. The verify capture goes through the same per-sequence log the
    // engine's prompt-lookup rewind uses, so the two paths share one
    // rollback.

    /// Prefill `input_ids` on the sequence's layer state under `chunk`: the
    /// last position's logits (`[B, 1, vocab]`) and the pre-mixer streams of
    /// every position. Not speculative; clears the log.
    ///
    /// Used by: the prefill parity and snapshot tests.
    #[cfg(test)]
    pub(crate) fn forward_prefill_with_streams_for_sequence(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        state: Option<&mut [LayerState]>,
        chunk: impl Into<mlxcel_core::prefill_plan::PrefillChunk>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.forward_prefill_split_with_streams_for_sequence(
            input_ids,
            seq_id,
            state,
            0,
            mlxcel_core::prefill_plan::PrefillSplits::NONE,
            chunk,
            None,
            &AtomicBool::new(false),
        )
        .expect("the prefill is not cancelled")
    }

    /// [`Self::forward_prefill_with_streams_for_sequence`] for the prompt
    /// suffix `input_ids` that starts at prompt position `adopted`, also cut
    /// at `splits` (absolute prompt positions): the classic scheduler's
    /// snapshot boundaries, so an MTP prefill runs the pieces classic serving
    /// runs. Off Metal each piece is its own GatedDeltaNet chunked scan, so a
    /// different cut changes the state and, at temperature 0, can change the
    /// tokens (#4228).
    ///
    /// `capture` copies the state right after a piece that ends on one of its
    /// positions (the scheduler's history boundary or prompt end, issue
    /// #3922), so the prompt cache holds the state classic serving stores.
    /// Each capture point ends a piece of the same plan, and the copy only
    /// reads the state, so the forwarded arithmetic is the same with or
    /// without it.
    ///
    /// `None` when `cancel` was set before one of the pieces: it is read
    /// before each (issue #4377).
    ///
    /// Used by: `Qwen4ExpMtpTargetAdapter::prefill_and_seed`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prefill_split_with_streams_for_sequence(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        state: Option<&mut [LayerState]>,
        adopted: usize,
        splits: impl Into<mlxcel_core::prefill_plan::PrefillSplits>,
        chunk: impl Into<mlxcel_core::prefill_plan::PrefillChunk>,
        capture: Option<&crate::models::mtp_prefill_capture::PrefillCapture<'_>>,
        cancel: &AtomicBool,
    ) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
        let ids_shape = mlxcel_core::array_shape(input_ids);
        self.with_rollback_log(seq_id, RollbackLog::clear);
        let caps = mlxcel_core::prefill_plan::PrefillCaps::for_model(self, false);
        let plan = mlxcel_core::prefill_plan::PrefillPlan::with_prefix(
            adopted + ids_shape[1] as usize,
            adopted,
            splits,
            chunk,
            caps,
        );
        let pieces = plan.pieces();
        self.with_layer_state(state, |caches| {
            let mut logits = None;
            // Joined once after the loop: a prefill cut at the snapshot
            // boundaries has several pieces.
            let mut piece_streams: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(pieces.len());
            for (index, piece) in pieces.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                #[cfg(test)]
                crate::models::prefill_test_support::record_prefill_forward(piece.len());
                let (start, stop) = (
                    (piece.range.start - adopted) as i32,
                    (piece.range.end - adopted) as i32,
                );
                let ids = mlxcel_core::slice(input_ids, &[0, start], &[ids_shape[0], stop]);
                trace::record("prefill piece", &ids);
                let positions = self.resolve_positions(
                    seq_id,
                    ids_shape[0],
                    stop - start,
                    attention_offset_of(caches),
                );
                let streams = self.forward_hidden_streams(&ids, None, caches, positions, None);
                if let Some(capture) = capture.filter(|c| c.captures_at(piece.range.end)) {
                    // Materialize the piece before the copy, as classic
                    // prefill evaluates the piece that ends on a snapshot
                    // boundary.
                    mlxcel_core::eval(&streams);
                    capture.take(piece.range.end, caches);
                }
                if index + 1 == pieces.len() {
                    let hidden = self.collapse_streams(&streams, false);
                    let shape = mlxcel_core::array_shape(&hidden);
                    let last = shape[1] - 1;
                    let last_hidden =
                        mlxcel_core::slice(&hidden, &[0, last, 0], &[shape[0], last + 1, shape[2]]);
                    logits = Some(self.logits(&last_hidden));
                } else {
                    mlxcel_core::eval(&streams);
                    mlxcel_core::clear_memory_cache();
                }
                piece_streams.push(streams);
            }
            let logits = logits.expect("a prefill has at least one piece");
            let all_streams = if piece_streams.len() <= 1 {
                piece_streams
                    .pop()
                    .expect("a prefill has at least one piece")
            } else {
                let parts: Vec<&MlxArray> = piece_streams
                    .iter()
                    .map(|streams| streams.as_ref().expect("a prefill piece's streams"))
                    .collect();
                mlxcel_core::concatenate_many(&parts, 1)
            };
            Some((logits, all_streams))
        })
    }

    /// Verify forward on the sequence's layer state: `(logits, pre-mixer streams)`;
    /// the block's rollback capture is pushed onto the sequence's log for
    /// [`Self::rollback_last_speculative_for_sequence`].
    ///
    /// Used by: `Qwen4ExpMtpTargetAdapter::verify_forward`.
    pub(crate) fn forward_speculative_for_sequence(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        state: Option<&mut [LayerState]>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let ids_shape = mlxcel_core::array_shape(input_ids);
        let out = self.with_layer_state(state, |caches| {
            let positions = self.resolve_positions(
                seq_id,
                ids_shape[0],
                ids_shape[1],
                attention_offset_of(caches),
            );
            self.forward_speculative(input_ids, caches, positions)
        });
        self.with_rollback_log(seq_id, |log| log.push(out.capture));
        (out.logits, out.streams)
    }

    /// Rewind the sequence's layer state to the first `keep` positions of its
    /// most recent speculative forward, which is then committed (removed from
    /// the log).
    ///
    /// Used by: `Qwen4ExpMtpTargetAdapter::verify_finalize`.
    pub(crate) fn rollback_last_speculative_for_sequence(
        &self,
        seq_id: Option<SequenceId>,
        state: Option<&mut [LayerState]>,
        keep: i32,
    ) -> Result<(), String> {
        let capture = self
            .with_rollback_log(seq_id, RollbackLog::pop)
            .ok_or_else(|| "Qwen4-Exp rollback: no speculative forward to roll back".to_string())?;
        self.with_layer_state(state, |caches| {
            self.rollback_speculative(caches, &capture, keep)
        })
    }

    /// Keep every position of the sequence's most recent speculative forward
    /// (a fully accepted block), dropping its capture.
    ///
    /// Used by: `Qwen4ExpMtpTargetAdapter::verify_finalize`.
    pub(crate) fn commit_last_speculative_for_sequence(&self, seq_id: Option<SequenceId>) {
        let _ = self.with_rollback_log(seq_id, RollbackLog::pop);
    }

    /// Absolute offset of the sequence's attention caches (the value the
    /// adapter rebinds the drafter with after a rollback).
    ///
    /// Used by: `Qwen4ExpMtpTargetAdapter`.
    pub(crate) fn speculative_cache_offset_for_sequence(
        &self,
        state: Option<&mut [LayerState]>,
    ) -> i32 {
        self.with_layer_state(state, |caches| attention_offset_of(caches))
    }

    /// Whether every layer's mixer reads its input through a dense matrix:
    /// the layout of the ModelOpt NVFP4 pack (`nvidia/Qwen4-35B-A3B-NVFP4`,
    /// routed experts NVFP4 and every other projection bf16) and of an
    /// unquantized checkpoint.
    pub fn non_expert_projections_dense(&self) -> bool {
        !self.layers.is_empty()
            && self
                .layers
                .iter()
                .all(DecoderLayer::mixer_projection_is_dense)
    }

    /// Why an MTP verify block on this target is known to cost more than the
    /// tokens it yields over classic decode, or `None` when it is not known
    /// to (issue #4336).
    ///
    /// Off Metal, with dense non-expert projections, the verify forward keeps
    /// decode's bytes by running the QSA attention one query at a time, the
    /// GatedDeltaNet recurrence as single steps and the routed experts row by
    /// row, and reads the dense projections and the LM head once per block
    /// through `mlxcel_core::gemv_rows` on CUDA. Measured on GB10 (sm_121)
    /// with `nvidia/Qwen4-35B-A3B-NVFP4`, a 4-row verify still costs about 2.1
    /// classic steps, and MTP at block 4 decodes below classic decode at an
    /// acceptance of 0.62 (see `docs/supported-models.md`). The server's
    /// adaptive MTP policy declines such a pairing without profiling it and
    /// the offline CLI warns; `MLXCEL_ENABLE_MTP_B1=1` still forces the burst.
    ///
    /// Used by: `mtp_policy::mtp_verify_slower_than_decode` (the server's
    /// B = 1 gate), the offline `run_offline_mtp` warning.
    pub fn mtp_verify_slower_than_decode(&self) -> Option<&'static str> {
        (!mlxcel_core::metal_is_available() && self.non_expert_projections_dense()).then_some(
            "off Apple Silicon a Qwen4-Exp verify block with dense non-expert projections (the \
             ModelOpt NVFP4 pack) costs more than the tokens it adds over classic decode \
             (measured on GB10, issue #4336)",
        )
    }

    /// Whether MTP may engage on this checkpoint at `block_size`.
    ///
    /// The GatedDeltaNet state is float32 end to end. On Metal the precise
    /// kernel gives a `T = K` block the same per-step rounding as `K` single
    /// steps; on the ops fallback (CUDA, CPU) the verify block and the
    /// rollback replay take the chain-parity route, which runs a block of at
    /// most `CHAIN_PARITY_SEQUENTIAL_MAX_T` rows as those same precise single
    /// steps (a wider block takes the chunked scan, and the probe declines
    /// that width without measuring). [`Self::probe_block_chain_exactness`]
    /// measures the whole forward on every backend (the `M = 1` versus
    /// `M = K` kernel dispatch of every projection included), memoized per
    /// (model, width) through [`mtp_exactness_gate`], which also owns the
    /// decline log and the `MLXCEL_MTP_ALLOW_INEXACT` override.
    ///
    /// Used by: `speculative_burst::mtp_capable_target`, the offline
    /// `run_offline_mtp` gate, the CLI and server prompt-lookup gates, the
    /// `speculative_bench` MTP arm, and the server DFlash target
    /// (`DFlashTargetModel::exactness_allows` for `Qwen4ExpVLModel`, behind a
    /// Metal precondition until #4291), whose verify block is this forward
    /// plus side-branch tap captures.
    pub fn mtp_exactness_allows(&self, block_size: usize) -> bool {
        let key = ProbeKey {
            block_size: block_size as u32,
            hidden_size: self.config.raw.hidden_size as u32,
            num_hidden_layers: self.config.raw.num_hidden_layers as u32,
        };
        mtp_exactness_gate(key, || self.probe_block_chain_exactness(block_size))
    }

    /// Measure whether a `block_size`-wide verify forward is byte-identical
    /// to `block_size` single-token forwards after the same prefill, on
    /// synthetic tokens and fresh caches.
    pub fn probe_block_chain_exactness(&self, block_size: usize) -> BlockChainExactness {
        let lengths = draws::prompt_lengths(PROBE_PROMPT_LEN, PROBE_DRAWS, None);
        self.probe_block_chain_exactness_at(block_size, &lengths)
    }

    /// [`Self::probe_block_chain_exactness`] over draws of the given prompt
    /// lengths, one draw per entry.
    ///
    /// Used by: [`Self::probe_block_chain_exactness`] and the exactness survey test.
    pub fn probe_block_chain_exactness_at(
        &self,
        block_size: usize,
        prompt_lengths: &[usize],
    ) -> BlockChainExactness {
        if block_size < 2 {
            return BlockChainExactness::NotRun("block width below 2 drafts nothing");
        }
        if !mlxcel_core::gated_delta_kernel_available()
            && block_size > crate::models::gated_delta::CHAIN_PARITY_SEQUENTIAL_MAX_T
        {
            // Off Metal a block this wide runs the GatedDeltaNet chunked scan,
            // which is not bit-identical to the single-step chain (#4228).
            // Decline by dispatch rather than hope the synthetic draws expose
            // a float32-ulp state difference through the bf16 logits.
            return BlockChainExactness::NotRun(
                "a verify block wider than the GatedDeltaNet chain-parity limit runs the \
                 chunked scan off Metal",
            );
        }
        let vocab = self.config.raw.vocab_size;
        if vocab < 3 {
            return BlockChainExactness::NotRun("degenerate vocabulary");
        }
        draws::run_draws(prompt_lengths, |draw, prompt_len| {
            self.probe_one_draw(block_size, vocab, draw, prompt_len)
        })
    }

    fn probe_one_draw(
        &self,
        block_size: usize,
        vocab: usize,
        draw: usize,
        prompt_len: usize,
    ) -> BlockChainExactness {
        // Synthetic ids, varied per draw and kept off the PLE EOS so the
        // n-gram context does not reset mid-probe.
        let eos = self.config.eos_token_id.unwrap_or(-1);
        let salt = draw * 977 + 1;
        let wrap = |i: usize, stride: usize, offset: usize| {
            let mut id = ((i * stride + offset + salt) % vocab) as i64;
            if id == eos {
                id = (id + 1) % vocab as i64;
            }
            id as i32
        };
        let prompt: Vec<i32> = (0..prompt_len).map(|i| wrap(i, 7, 1)).collect();
        let block: Vec<i32> = (0..block_size).map(|i| wrap(i, 13, 3)).collect();
        let as_input =
            |tokens: &[i32]| mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let position_bytes = |logits: &MlxArray, index: i32| -> Vec<u8> {
            let shape = mlxcel_core::array_shape(logits);
            let row = mlxcel_core::slice(logits, &[0, index, 0], &[shape[0], index + 1, shape[2]]);
            mlxcel_core::array_to_raw_bytes(&row)
        };

        let mut chain_caches = self.make_internal_caches();
        let _ = self.forward_hidden(&as_input(&prompt), None, &mut chain_caches, None);
        let chain_positions: Vec<Vec<u8>> = block
            .iter()
            .map(|token| {
                let logits = self.logits(&self.forward_hidden(
                    &as_input(&[*token]),
                    None,
                    &mut chain_caches,
                    None,
                ));
                position_bytes(&logits, 0)
            })
            .collect();

        let mut block_caches = self.make_internal_caches();
        let _ = self.forward_hidden(&as_input(&prompt), None, &mut block_caches, None);
        let out = self.forward_speculative(&as_input(&block), &mut block_caches, None);
        let block_positions: Vec<Vec<u8>> = (0..block_size)
            .map(|i| position_bytes(&out.logits, i as i32))
            .collect();
        compare_block_against_chain(&block_positions, &chain_positions)
    }

    /// Store the MRoPE positions of a multimodal prefill for the next call
    /// without a sequence id (the CLI path and the VLM wrapper).
    pub fn set_mrope_state(&self, position_ids: UniquePtr<MlxArray>, rope_deltas: i32) {
        self.mrope_state.set_fallback(position_ids, rope_deltas);
    }

    pub fn bind_mrope_state_to_sequence(&self, seq_id: SequenceId) {
        self.mrope_state.bind_fallback_to_sequence(seq_id);
    }

    /// Clear the fallback MRoPE state without binding it (admission abort
    /// after media preparation, issue #2625).
    pub fn clear_mrope_state(&self) {
        self.mrope_state.clear_fallback();
    }

    pub(crate) fn take_mrope_entry(&self, seq_id: SequenceId) -> Option<MRopeEntry> {
        self.mrope_state.take_for_sequence(seq_id)
    }

    pub(crate) fn install_mrope_entry(&self, seq_id: SequenceId, entry: MRopeEntry) {
        self.mrope_state.bind_for_sequence(seq_id, entry);
    }

    fn eos_ids(&self) -> Vec<i32> {
        let mut ids = vec![248046];
        if let Some(eos) = self
            .config
            .eos_token_id
            .and_then(|id| i32::try_from(id).ok())
            && !ids.contains(&eos)
        {
            ids.push(eos);
        }
        ids
    }

    /// Run `input_ids` through a fresh cache set, as one call or as
    /// consecutive chunks, returning the logits of every position.
    #[cfg(test)]
    pub(crate) fn forward_fresh(
        &self,
        input_ids: &MlxArray,
        chunks: &[i32],
    ) -> UniquePtr<MlxArray> {
        let mut caches = self.make_internal_caches();
        let shape = mlxcel_core::array_shape(input_ids);
        let mut start = 0;
        let mut out: Option<UniquePtr<MlxArray>> = None;
        for &len in chunks
            .iter()
            .chain(std::iter::once(&(shape[1] - chunks.iter().sum::<i32>())))
        {
            if len == 0 {
                continue;
            }
            let ids = mlxcel_core::slice(input_ids, &[0, start], &[shape[0], start + len]);
            let logits = self.logits(&self.forward_hidden(&ids, None, &mut caches, None));
            out = Some(match out {
                None => logits,
                Some(previous) => mlxcel_core::concatenate(&previous, &logits, 1),
            });
            start += len;
        }
        out.expect("non-empty input")
    }
}

impl LanguageModel for Qwen4ExpModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_sequence(input_ids, None, None)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_sequence_last(input_ids, None, None, last_pos)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_sequence(input_ids, input_embeddings, None)
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.embed_tokens.forward(input_ids))
    }

    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.embed_tokens.clone_shared())
    }

    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        self.lm_head.as_ref().map(UnifiedLinear::clone_shared)
    }

    fn residual_stream_count(&self) -> Option<usize> {
        Some(self.config.raw.hc_count)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_ids()
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.layers
                .iter()
                .map(|layer| Self::layer_kind(layer.is_linear()))
                .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.make_layer_states())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(LayerStateSnapshotSpec {
            family: snapshot::SNAPSHOT_FAMILY,
            label: "Qwen4-Exp",
            encoding: LayerStateEncoding::Qwen4Exp(self.snapshot_config()),
        })
    }

    fn can_snapshot_sequence(&self, seq_id: SequenceId) -> bool {
        let has_media_positions = self.mrope_state.with_entry(Some(seq_id), |entry| {
            entry.position_ids.is_some() || entry.rope_deltas.is_some_and(|delta| delta != 0)
        });
        if has_media_positions {
            tracing::debug!(
                seq_id = %seq_id,
                "Qwen4-Exp prompt-cache snapshot declined: the sequence carries image or video MRoPE state"
            );
            return false;
        }
        true
    }

    fn on_layer_state_restored(&self, seq_id: SequenceId) {
        self.with_rollback_log(Some(seq_id), RollbackLog::clear);
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        if shape.len() != 2 || shape[0] as usize != rows.len() {
            return Err(format!(
                "Qwen4-Exp forward: input shape {shape:?} does not match {} state rows",
                rows.len()
            ));
        }
        for (row_idx, row) in rows.iter().enumerate() {
            self.check_state_row(row_idx, row)?;
        }
        if let [state] = rows {
            return Ok(self.forward_layer_state_single(
                request.input_ids,
                request.input_embeddings,
                state,
                request.seq_id(0),
                request.last_pos,
            ));
        }
        if request.input_embeddings.is_some() || request.last_pos.is_some() {
            return Err(
                "Qwen4-Exp forward: a multi-row batch takes token ids and returns every position"
                    .to_string(),
            );
        }
        let mut result: Option<UniquePtr<MlxArray>> = None;
        for (row_idx, state) in rows.iter_mut().enumerate() {
            let ids = mlxcel_core::slice(
                request.input_ids,
                &[row_idx as i32, 0],
                &[row_idx as i32 + 1, shape[1]],
            );
            let logits =
                self.forward_layer_state_single(&ids, None, state, request.seq_id(row_idx), None);
            result = Some(match result {
                None => logits,
                Some(previous) => mlxcel_core::concatenate(&previous, &logits, 0),
            });
        }
        result.ok_or_else(|| "Qwen4-Exp forward: empty batch".to_string())
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_batched_prefill(&self) -> bool {
        false
    }

    /// Pad positions would be folded into the GatedDeltaNet state, the PLE
    /// n-gram context and the QSA index, none of which can be trimmed.
    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn supports_paged_decode_backend(&self) -> bool {
        false
    }

    /// A verify block's rejected tail is unwound by [`Self::rewind_layer_state`]
    /// from the capture the speculative forward recorded (issue #2880, #3327).
    /// Decode lookahead stays off: a pipelined step's misprediction would pay
    /// the same GatedDeltaNet and PLE replay for one token.
    fn supports_speculative_verify_rewind(&self) -> bool {
        true
    }

    fn rewind_layer_state(
        &self,
        seq_id: SequenceId,
        layers: &mut [LayerState],
        n: i32,
    ) -> Result<(), String> {
        self.with_rollback_log(Some(seq_id), |log| self.rewind_appends(layers, log, n))
            .map_err(|err| format!("Qwen4-Exp rewind, sequence {seq_id}: {err}"))
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        *self.fallback.borrow_mut() = self.make_layer_states();
        self.fallback_rollback_log.borrow_mut().clear();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Gated-delta linear layers hold no KV (issue #2790).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.kv_cache_layer_modes
            .storage_modes(|layer_idx| match self.layers.get(layer_idx) {
                Some(layer) => Self::layer_kind(layer.is_linear()),
                None => LayerStateKind::None,
            })
    }

    fn reset_runtime_state(&self) {
        // Keep the MRoPE fallback: the VLM wrapper fills it while preparing
        // embeddings, right before the generation it belongs to.
        *self.fallback.borrow_mut() = self.make_layer_states();
        self.fallback_rollback_log.borrow_mut().clear();
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.sequence_rollback_logs.borrow_mut().remove(&seq_id);
        self.mrope_state.release_sequence(seq_id);
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_sequence(input_ids, None, seq_id)
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_sequence_last(input_ids, None, seq_id, last_pos)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_sequence(input_ids, input_embeddings, seq_id)
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_sequence_last(input_ids, input_embeddings, seq_id, last_pos)
    }

    /// Identified rows run one at a time against their own model-owned state.
    /// Anonymous rows stay together in the batched fallback state.
    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        _batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_sequential(input_ids, seq_ids)
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input_ids, None, batch_caches, mask)
    }
}

/// The warning offline `mlxcel generate --draft-model` prints for a target
/// whose MTP verify block is known to cost more than the tokens it adds
/// (issue #4336, [`Qwen4ExpModel::mtp_verify_slower_than_decode`]), or `None`.
/// Drafting still runs and stays byte-identical to classic decode at
/// temperature 0; the warning only says that it is slower here.
///
/// Used by: `run_offline_mtp` (`src/commands/generate.rs`).
pub fn mtp_slower_than_decode_warning(model: &Qwen4ExpModel) -> Option<String> {
    model.mtp_verify_slower_than_decode().map(|reason| {
        format!(
            "Warning: MTP speculative decoding on this Qwen4-Exp target is expected to be \
             slower than classic decode: {reason}. Output stays byte-identical to classic \
             decode at temperature 0. Drop --draft-model for faster decoding; mlxcel-server \
             declines this pairing unless MLXCEL_ENABLE_MTP_B1=1."
        )
    })
}

#[cfg(test)]
#[path = "qwen4_exp_parity_tests.rs"]
pub(crate) mod parity_tests;

#[cfg(test)]
#[path = "qwen4_exp_layout_parity_tests.rs"]
mod layout_parity_tests;

#[cfg(test)]
#[path = "qwen4_exp_load_tests.rs"]
mod load_tests;

#[cfg(test)]
#[path = "qwen4_exp_rollback_tests.rs"]
mod rollback_tests;

#[cfg(test)]
#[path = "qwen4_exp_snapshot_tests.rs"]
mod snapshot_tests;

#[cfg(test)]
#[path = "qwen4_exp_decode_tail_tests.rs"]
mod decode_tail_tests;

#[cfg(test)]
#[path = "qwen4_exp_checkpoint_tests.rs"]
mod checkpoint_tests;

#[cfg(test)]
#[path = "qwen4_exp_verify_profile_tests.rs"]
mod verify_profile_tests;
