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

//! The Nemotron-H native MTP drafter (`model_type: "nemotron_h_mtp"`,
//! issue #3260): the head Nemotron 3.5 Super VL checkpoints bundle.
//!
//! Rust port of mlx-vlm's `NemotronHMTPDraftModel`
//! (`mlx_vlm/speculative/drafters/nemotron_h_mtp/nemotron_h_mtp.py` over
//! `mtp_base.py`). It lives in this crate rather than in `mlxcel-core`
//! because its layers are the target's own Nemotron-H attention and LatentMoE
//! blocks ([`crate::models::nemotron_h`]), the arrangement the GLM-4.7-Flash
//! and Qwen3.8-Flash-Next drafters use: core resolves the kind and refuses
//! the build by name, [`crate::models::drafter_loader`] builds it.
//!
//! ## Forward
//!
//! `h = eh_proj(concat(enorm(embed(token)), hnorm(hidden)))`, then every
//! block of the head's pattern (the attention block appends to its own KV
//! cache), then `final_layernorm`. `hidden` is the target's post `norm_f`
//! state, one per token; the head's output is both what the target's LM head
//! projects and the recurrent input of the next draft step. Token embeddings
//! and the LM head are the target's, borrowed at `bind`.
//!
//! ## Lifecycle
//!
//! Stateful like the Qwen 3.5 and Qwen3.8-Flash-Next drafters: one cache
//! entry per emitted target position, position `i` pairing `(token_{i+1},
//! target hidden at i)`. `prefill_from_target_hidden` runs the shifted
//! prompt, `draft_block` extends autoregressively from the seed,
//! `accept_verified_tokens` trims the rejected in-round tail and appends the
//! accepted tokens paired with the target's verify hidden. A cleared cache
//! re-anchors on the next `set_shared_kv`, costing draft context and never
//! correctness.
//!
//! ## Sources
//!
//! A split `nemotron_h_mtp` directory ([`NemotronHMtpDraftModel::from_path`])
//! or a `nemotron_h_omni` / `nemotron_h_nano_omni` / `nemotron_h` target
//! checkpoint that keeps its `mtp.*` tensors
//! ([`NemotronHMtpDraftModel::from_target_checkpoint`]), which the user
//! passes again as `--draft-model` / `--model-draft`. Either way only the
//! head's tensors are read: the index-filtered loader opens the shards that
//! hold one and keeps nothing else.

use std::path::Path;

use mlxcel_core::drafter::{
    Drafter, DrafterError, DrafterKind, SharedKv, strip_nemotron_h_mtp_prefix,
};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::nemotron_h::{BlockType, NemotronHBlock, NemotronHModel};
use crate::models::nemotron_h_mtp_config::NemotronHMtpConfig;

/// Attention scale sidecars the native NVIDIA layout keeps and MLX does not
/// read (upstream `sanitize` drops them).
const DROPPED_SUFFIXES: [&str; 2] = [".k_scale", ".v_scale"];

pub struct NemotronHMtpDraftModel {
    config: NemotronHMtpConfig,
    enorm: RMSNorm,
    hnorm: RMSNorm,
    eh_proj: UnifiedLinear,
    blocks: Vec<NemotronHBlock>,
    final_layernorm: RMSNorm,
    /// One KV cache per attention block, in block order.
    caches: Vec<KVCache>,

    target_embed: Option<UnifiedEmbedding>,
    lm_head: Option<UnifiedLinear>,

    /// Next round's first proposal and the hidden it was predicted from,
    /// computed by the prefill and accept hooks from target hidden states.
    seed_token: Option<i32>,
    seed_hidden: Option<UniquePtr<MlxArray>>,
    /// Absolute target position of the next cache append.
    next_position: i32,
    /// In-round appends since the last accept.
    round_appended: i32,
}

impl std::fmt::Debug for NemotronHMtpDraftModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NemotronHMtpDraftModel")
            .field("block_size", &self.config.block_size)
            .field("pattern", &self.config.block_types)
            .field("bound", &self.lm_head.is_some())
            .field("cache_offset", &self.cache_offset())
            .field("next_position", &self.next_position)
            .field("round_appended", &self.round_appended)
            .field("has_seed", &self.seed_token.is_some())
            .finish()
    }
}

impl NemotronHMtpDraftModel {
    /// Load from a split drafter directory (`config.json` plus safetensors).
    pub fn from_path(path: &Path) -> Result<Self, DrafterError> {
        let config = NemotronHMtpConfig::from_dir(path)?;
        // A split directory stores the head's tensors bare; one that kept
        // the checkpoint prefix is read the same way.
        let weights = crate::loading::load_vlm_weights_common_index_filtered(path, |_| true)
            .map_err(|e| DrafterError::WeightLoad {
                reason: e.to_string(),
            })?;
        Self::from_raw_weights(weights, config)
    }

    /// Load the head a Nemotron-H **target** checkpoint keeps under `mtp.*`
    /// or `language_model.mtp.*`, the directory passed again as the drafter.
    ///
    /// Only shards the index maps a head tensor to are opened and only head
    /// tensors are kept, so the target's shards are never read a second time
    /// and the drafter's resident size is the head's.
    pub fn from_target_checkpoint(path: &Path) -> Result<Self, DrafterError> {
        let config = NemotronHMtpConfig::from_target_dir(path)?;
        let weights = crate::loading::load_vlm_weights_common_index_filtered(path, |name| {
            strip_nemotron_h_mtp_prefix(name).is_some()
        })
        .map_err(|e| DrafterError::WeightLoad {
            reason: e.to_string(),
        })?;
        if weights.is_empty() {
            return Err(DrafterError::WeightLoad {
                reason: format!(
                    "{} is a Nemotron-H checkpoint without an embedded MTP head (no mtp.* \
                     tensors); pass a split nemotron_h_mtp drafter directory, or a conversion \
                     that keeps the mtp.* tensors",
                    path.display()
                ),
            });
        }
        let resident_bytes: usize = weights.values().map(|w| mlxcel_core::array_nbytes(w)).sum();
        let tensors = weights.len();
        let model = Self::from_raw_weights(weights, config)?;
        tracing::info!(
            drafter = %path.display(),
            tensors,
            resident_bytes,
            resident_gib = format!("{:.2}", resident_bytes as f64 / f64::from(1u32 << 30)),
            "nemotron_h_mtp drafter: loaded the target checkpoint's embedded mtp.* head"
        );
        Ok(model)
    }

    fn from_raw_weights(
        weights: WeightMap,
        config: NemotronHMtpConfig,
    ) -> Result<Self, DrafterError> {
        // Keep the trim pending until a rejected head drops its stacked weights.
        crate::models::switch_layers::with_model_stack_cache(
            || {
                let weights = Self::sanitize_weights(weights, &config)
                    .map_err(|reason| DrafterError::WeightLoad { reason })?;
                Self::from_weights(weights, config)
            },
            |reason| DrafterError::WeightLoad { reason },
        )
    }

    /// Upstream `NemotronHMTPDraftModel.sanitize` over the splitter's
    /// `rename`: strip the `language_model.` / `mtp.` prefix, drop the
    /// `.k_scale` / `.v_scale` sidecars, then run the target's own
    /// [`NemotronHModel::sanitize_weights`] on the head's pattern, which
    /// stacks the native layout's per-expert `experts.N.*` planes into
    /// `switch_mlp.{fc1,fc2}` and adopts the NVFP4 tensor scales. Keys come
    /// back under `backbone.layers.{i}.*`, the names the target's block
    /// builder reads.
    pub fn sanitize_weights(
        weights: WeightMap,
        config: &NemotronHMtpConfig,
    ) -> Result<WeightMap, String> {
        let mut renamed = WeightMap::new();
        for (key, value) in weights {
            let bare = strip_nemotron_h_mtp_prefix(&key).unwrap_or(&key);
            if DROPPED_SUFFIXES.iter().any(|suffix| bare.ends_with(suffix)) {
                continue;
            }
            renamed.insert(format!("backbone.{bare}"), value);
        }
        NemotronHModel::sanitize_weights(renamed, &config.text)
    }

    /// Build from sanitized weights.
    pub fn from_weights(
        mut weights: WeightMap,
        config: NemotronHMtpConfig,
    ) -> Result<Self, DrafterError> {
        let load = |reason: String| DrafterError::WeightLoad { reason };
        let text = &config.text;
        let (group_size, bits) = (text.group_size(), text.bits());
        let last = config.block_types.len() - 1;
        let norm = |weights: &mut WeightMap, name: String| -> Result<RMSNorm, DrafterError> {
            let weight = weights
                .remove(&name)
                .ok_or_else(|| load(format!("nemotron_h_mtp drafter: missing {name}")))?;
            let width = mlxcel_core::array_shape(&weight);
            if width != [text.hidden_size as i32] {
                return Err(load(format!(
                    "nemotron_h_mtp drafter: {name} has shape {width:?}, expected [{}] \
                     (text_config.hidden_size)",
                    text.hidden_size
                )));
            }
            Ok(RMSNorm::new(weight, text.layer_norm_epsilon))
        };
        let enorm = norm(&mut weights, "backbone.layers.0.enorm.weight".to_string())?;
        let hnorm = norm(&mut weights, "backbone.layers.0.hnorm.weight".to_string())?;
        let final_layernorm = norm(
            &mut weights,
            format!("backbone.layers.{last}.final_layernorm.weight"),
        )?;
        // `eh_proj` fuses `concat(enorm(embed), hnorm(hidden))`, so it maps
        // 2 * hidden_size to hidden_size. A quantized plane packs the input
        // dim, so only the output dim is comparable there.
        let eh_key = "backbone.layers.0.eh_proj";
        let eh_weight = weights
            .get(&format!("{eh_key}.weight"))
            .ok_or_else(|| load(format!("nemotron_h_mtp drafter: missing {eh_key}.weight")))?;
        let eh_shape = mlxcel_core::array_shape(eh_weight);
        let eh_quantized = weights.contains_key(&format!("{eh_key}.scales"));
        let hidden = text.hidden_size as i32;
        let eh_ok = if eh_quantized {
            eh_shape.len() == 2 && eh_shape[0] == hidden
        } else {
            eh_shape == [hidden, 2 * hidden]
        };
        if !eh_ok {
            let expected = if eh_quantized {
                format!("[{hidden}, packed 2 * {hidden}]")
            } else {
                format!("[{hidden}, {}]", 2 * hidden)
            };
            return Err(load(format!(
                "nemotron_h_mtp drafter: {eh_key}.weight has shape {eh_shape:?}, expected \
                 {expected} (text_config.hidden_size)"
            )));
        }
        let eh_proj =
            UnifiedLinear::from_weights(&weights, eh_key, group_size, bits).map_err(load)?;
        let mut blocks = Vec::with_capacity(config.block_types.len());
        for (index, block_type) in config.block_types.iter().enumerate() {
            let prefix = format!("backbone.layers.{index}");
            blocks.push(
                NemotronHBlock::from_weights(
                    text,
                    &mut weights,
                    &prefix,
                    index,
                    *block_type,
                    group_size,
                    bits,
                )
                .map_err(|e| load(format!("nemotron_h_mtp drafter: {e}")))?,
            );
        }
        let caches = Self::fresh_caches(&config);
        Ok(Self {
            config,
            enorm,
            hnorm,
            eh_proj,
            blocks,
            final_layernorm,
            caches,
            target_embed: None,
            lm_head: None,
            seed_token: None,
            seed_hidden: None,
            next_position: 0,
            round_appended: 0,
        })
    }

    fn fresh_caches(config: &NemotronHMtpConfig) -> Vec<KVCache> {
        config
            .block_types
            .iter()
            .filter(|block| **block == BlockType::Attention)
            .map(|_| KVCache::new())
            .collect()
    }

    fn cache_offset(&self) -> i32 {
        self.caches.first().map_or(0, |kv| kv.offset)
    }

    fn clear_runtime_state(&mut self) {
        self.caches = Self::fresh_caches(&self.config);
        self.seed_token = None;
        self.seed_hidden = None;
        self.next_position = 0;
        self.round_appended = 0;
    }

    fn require_bound(&self) -> Result<(), DrafterError> {
        if self.target_embed.is_none() || self.lm_head.is_none() {
            return Err(DrafterError::BindNotCalled);
        }
        Ok(())
    }

    /// One head forward over `token_ids` paired with the target hidden
    /// `hidden` `[1, S, H]`: appends `S` entries to every attention cache,
    /// advances the position, and returns the head's `[1, S, H]` output.
    fn forward_hidden_stack(
        &mut self,
        token_ids: &[i32],
        hidden: &MlxArray,
    ) -> Result<UniquePtr<MlxArray>, DrafterError> {
        let target_embed = self
            .target_embed
            .as_ref()
            .ok_or(DrafterError::BindNotCalled)?;
        let s = token_ids.len() as i32;
        let shape = mlxcel_core::array_shape(hidden);
        let width = self.config.hidden_size() as i32;
        if shape.len() != 3 || shape[1] != s || shape[2] != width {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "nemotron_h_mtp drafter needs one target hidden state per token: {s} tokens, \
                     hidden shape {shape:?} (expected [1, {s}, {width}])"
                ),
            });
        }
        let ids = mlxcel_core::from_slice_i32(token_ids, &[1, s]);
        let token_embed = target_embed.forward(&ids);
        let fused = mlxcel_core::concatenate(
            &self.enorm.forward(&token_embed),
            &self.hnorm.forward(hidden),
            -1,
        );
        let mut h = self.eh_proj.forward(&fused);
        let mut caches = self.caches.iter_mut();
        for block in &self.blocks {
            let kv = match block.block_type() {
                BlockType::Attention => caches.next(),
                _ => None,
            };
            h = block.forward(&h, None, None, kv);
        }
        self.next_position += s;
        Ok(self.final_layernorm.forward(&h))
    }

    fn project_logits(&self, hidden: &MlxArray) -> Result<UniquePtr<MlxArray>, DrafterError> {
        Ok(self
            .lm_head
            .as_ref()
            .ok_or(DrafterError::BindNotCalled)?
            .forward(hidden))
    }

    /// Temperature 0 is argmax; other configs sample through the fused kernel.
    fn sample_one(logits: &MlxArray, sampler: &SamplingConfig) -> i32 {
        let last = mlxcel_core::slice_last_logits(logits);
        let tok = mlxcel_core::fused_sample(
            &last,
            sampler.temperature,
            sampler.top_k,
            sampler.top_p,
            sampler.min_p,
        );
        mlxcel_core::eval(&tok);
        mlxcel_core::item_i32(&tok)
    }

    fn last_position(x: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let last = shape[1] - 1;
        mlxcel_core::slice(x, &[0, last, 0], &[shape[0], last + 1, shape[2]])
    }

    /// Next round's seed: the head's prediction at the last position, and
    /// its output there as the recurrent input.
    fn set_seed(&mut self, out: &MlxArray, sampler: &SamplingConfig) -> Result<(), DrafterError> {
        let last = Self::last_position(out);
        let logits = self.project_logits(&last)?;
        self.seed_token = Some(Self::sample_one(&logits, sampler));
        self.seed_hidden = Some(last);
        Ok(())
    }

    /// Drafter prefill over `chunk`-sized ranges (issue #3900): the targets
    /// chunk their own prompt forward, so the head does too instead of one
    /// whole-prompt `forward_hidden_stack`. The cache offset carries RoPE and
    /// the mask across ranges; only the last range's output seeds the draft.
    /// A single range (short prompt, chunk 0) is the unsplit forward.
    pub(crate) fn prefill_chunked(
        &mut self,
        prompt_tokens: &[i32],
        hidden: &MlxArray,
        first_bonus: i32,
        sampler: &SamplingConfig,
        chunk: mlxcel_core::prefill_plan::PrefillChunk,
    ) -> Result<(), DrafterError> {
        self.require_bound()?;
        let p = prompt_tokens.len();
        if p == 0 {
            return Ok(());
        }
        let shape = mlxcel_core::array_shape(hidden);
        if shape.len() != 3 || shape[1] != p as i32 {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "nemotron_h_mtp drafter prefill needs one hidden state per prompt token: \
                     hidden shape {shape:?} for a {p}-token prompt"
                ),
            });
        }
        self.clear_runtime_state();
        let mut shifted: Vec<i32> = prompt_tokens[1..].to_vec();
        shifted.push(first_bonus);
        let ranges = crate::models::gemma4_mtp_target::mtp_prefill_ranges(0, p, chunk, None);
        let mut last = None;
        for range in ranges {
            let (start, end) = (range.start as i32, range.end as i32);
            let piece = if range.len() == p {
                None
            } else {
                Some(mlxcel_core::slice(
                    hidden,
                    &[0, start, 0],
                    &[shape[0], end, shape[2]],
                ))
            };
            let hidden_piece = piece.as_deref().unwrap_or(hidden);
            last = Some(self.forward_hidden_stack(&shifted[range], hidden_piece)?);
        }
        let out = last.ok_or_else(|| DrafterError::DraftFailed {
            reason: "nemotron_mtp drafter prefill: empty prefill plan".into(),
        })?;
        self.set_seed(&out, sampler)
    }

    fn trim_caches(&mut self, n: i32) -> Result<(), DrafterError> {
        for kv in &mut self.caches {
            let trimmed = kv.trim(n);
            if trimmed != n {
                return Err(DrafterError::DraftFailed {
                    reason: format!(
                        "nemotron_h_mtp drafter: an attention cache dropped {trimmed} of {n} \
                         rejected positions"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Test and diagnostic accessor: `(cache_offset, next_position,
    /// round_appended, has_seed)`.
    pub fn state_probe(&self) -> (i32, i32, i32, bool) {
        (
            self.cache_offset(),
            self.next_position,
            self.round_appended,
            self.seed_token.is_some(),
        )
    }

    pub fn config(&self) -> &NemotronHMtpConfig {
        &self.config
    }
}

impl Drafter for NemotronHMtpDraftModel {
    fn bind(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        let embed = target
            .embed_tokens_module()
            .ok_or(DrafterError::TargetMissingFeature {
                feature: "embed_tokens_module",
            })?;
        let lm_head = target
            .lm_head_module()
            .ok_or(DrafterError::TargetMissingFeature {
                feature: "lm_head_module",
            })?;
        self.target_embed = Some(embed);
        self.lm_head = Some(lm_head);
        Ok(())
    }

    /// Upstream `validate_target_compatibility`: the target's `hidden_size`
    /// and `vocab_size` must be the head's. Checked here because past the
    /// bind a wrong width is a draft error, which the MTP loop treats as the
    /// end of the generation.
    fn validate_target_compat(&self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        let embed = target
            .embed_tokens_module()
            .ok_or(DrafterError::TargetMissingFeature {
                feature: "embed_tokens_module",
            })?;
        let lm_head = target
            .lm_head_module()
            .ok_or(DrafterError::TargetMissingFeature {
                feature: "lm_head_module",
            })?;
        let last_dim =
            |array: &MlxArray| mlxcel_core::array_shape(array).last().copied().unwrap_or(0);
        let sentinel = mlxcel_core::from_slice_i32(&[0_i32], &[1, 1]);
        let embedded = embed.forward(&sentinel);
        let target_hidden = last_dim(&embedded);
        let expected_hidden = self.config.hidden_size() as i32;
        if target_hidden != expected_hidden {
            return Err(DrafterError::BindFailed {
                reason: format!(
                    "nemotron_h_mtp drafter is incompatible with this target: drafter \
                     text_config.hidden_size = {expected_hidden} but the target's hidden_size = \
                     {target_hidden}; pair the head with the checkpoint it came from"
                ),
            });
        }
        let target_vocab = last_dim(&lm_head.forward(&embedded));
        let expected_vocab = self.config.vocab_size() as i32;
        if target_vocab != expected_vocab {
            return Err(DrafterError::BindFailed {
                reason: format!(
                    "nemotron_h_mtp drafter is incompatible with this target: drafter \
                     text_config.vocab_size = {expected_vocab} but the target's vocab_size = \
                     {target_vocab}"
                ),
            });
        }
        Ok(())
    }

    /// No shared K/V (the head owns its cache); only the position is
    /// consumed. An empty cache re-anchors at the target's offset; a cache
    /// whose position disagrees is stale and is cleared.
    fn set_shared_kv(
        &mut self,
        _shared_kv: SharedKv<'_>,
        kv_offset: usize,
        _position: usize,
        _left_padding: usize,
    ) -> Result<(), DrafterError> {
        if self.cache_offset() == 0 {
            self.next_position = kv_offset as i32;
        } else if self.next_position != kv_offset as i32 {
            tracing::debug!(
                next_position = self.next_position,
                kv_offset,
                "nemotron_h_mtp drafter position drifted from the target cache; clearing drafter \
                 state and re-anchoring (draft context lost, correctness unaffected)"
            );
            self.clear_runtime_state();
            self.next_position = kv_offset as i32;
        }
        Ok(())
    }

    fn reset(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        self.clear_runtime_state();
        self.bind(target)
    }

    fn configured_block_size(&self) -> Option<usize> {
        Some(self.config.block_size)
    }

    /// Upstream leaves `prefer_requested_block_size = True` on this head: a
    /// requested `--draft-block-size` runs the one module recursively.
    fn prefer_requested_block_size(&self) -> bool {
        true
    }

    fn prefill_from_target_hidden(
        &mut self,
        prompt_tokens: &[i32],
        hidden: &MlxArray,
        first_bonus: i32,
        sampler: &SamplingConfig,
    ) -> Result<(), DrafterError> {
        self.prefill_chunked(
            prompt_tokens,
            hidden,
            first_bonus,
            sampler,
            mlxcel_core::prefill_plan::PrefillChunk::process_default(),
        )
    }

    fn accept_verified_tokens(
        &mut self,
        verify_hidden: &MlxArray,
        draft_tokens: &[i32],
        accepted: usize,
        new_tokens: &[i32],
        sampler: &SamplingConfig,
    ) -> Result<(), DrafterError> {
        self.require_bound()?;
        let shape = mlxcel_core::array_shape(verify_hidden);
        let block = draft_tokens.len() + 1;
        if shape.len() != 3 || (shape[1] as usize) < block || accepted > draft_tokens.len() {
            self.clear_runtime_state();
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "nemotron_h_mtp drafter accept: verify_hidden shape {shape:?} does not cover \
                     block={block} / accepted={accepted}"
                ),
            });
        }
        let keep = accepted.min(self.round_appended.max(0) as usize);
        let trim = self.round_appended - keep as i32;
        if trim > 0 {
            self.trim_caches(trim)?;
            self.next_position -= trim;
        }
        let mut tokens: Vec<i32> = draft_tokens[keep..accepted].to_vec();
        if let Some(&last) = new_tokens.last() {
            tokens.push(last);
        }
        if !tokens.is_empty() {
            let start = keep as i32;
            let end = start + tokens.len() as i32;
            let hiddens =
                mlxcel_core::slice(verify_hidden, &[0, start, 0], &[shape[0], end, shape[2]]);
            let out = self.forward_hidden_stack(&tokens, &hiddens)?;
            self.set_seed(&out, sampler)?;
        }
        self.round_appended = 0;
        Ok(())
    }

    fn draft_block(
        &mut self,
        last_bonus: i32,
        hidden: Option<&MlxArray>,
        block_size: usize,
        sampler: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        self.require_bound()?;
        if block_size <= 1 {
            return Ok(Vec::new());
        }
        let mut tokens: Vec<i32> = Vec::with_capacity(block_size - 1);
        self.round_appended = 0;
        let (mut tok, mut h_prev): (i32, UniquePtr<MlxArray>) =
            match (self.seed_token.take(), self.seed_hidden.take()) {
                (Some(seed_tok), Some(seed_hidden)) => {
                    tokens.push(seed_tok);
                    (seed_tok, seed_hidden)
                }
                _ => {
                    let hidden = hidden.ok_or(DrafterError::DraftBlockMissingHidden)?;
                    (last_bonus, Self::last_position(hidden))
                }
            };
        while tokens.len() < block_size - 1 {
            let out = self.forward_hidden_stack(&[tok], &h_prev)?;
            self.round_appended += 1;
            let logits = self.project_logits(&out)?;
            tok = Self::sample_one(&logits, sampler);
            tokens.push(tok);
            h_prev = out;
        }
        tokens.truncate(block_size - 1);
        Ok(tokens)
    }

    fn sanitize(&mut self, weights: &mut WeightMap) -> Result<(), DrafterError> {
        *weights = Self::sanitize_weights(std::mem::take(weights), &self.config)
            .map_err(|reason| DrafterError::WeightLoad { reason })?;
        Ok(())
    }

    fn kind(&self) -> DrafterKind {
        DrafterKind::Mtp
    }
}

#[cfg(test)]
#[path = "nemotron_h_mtp_drafter_tests.rs"]
mod tests;
