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

//! `MellumMtpDraftModel`: the next-token-prediction head bundled with
//! `JetBrains/Mellum2.1-12B-A2.5B-Thinking-MTP`, as a stateful MTP drafter
//! (issue #3263). Upstream: `MellumMTPDraftModel` in
//! `mlx_vlm/speculative/drafters/mellum_mtp/mellum_mtp.py`.
//!
//! With `e = embed_tokens(token_{t+1})` from the target's table and `h_t` the
//! target's post-final-norm hidden at position `t`:
//!
//! ```text
//! x      = fc(concat(pre_fc_norm_embedding(e), pre_fc_norm_hidden(h_t)))
//! x      = norm(layer(x, cache))      # one decoder layer, typed layer_types[0]
//! logits = target.lm_head(x)
//! ```
//!
//! `x` is also the hidden fed back on the next draft step (upstream returns
//! `(h, h)`). The norms carry no `+1` shift. The layer is Mellum's own
//! [`DecoderLayer`]; the released `layer_types[0]` is `sliding_attention`, a
//! 1024-token window enforced by the mask over a plain, trimmable
//! [`KVCache`], so a rejected draft is trimmed and never evicts an accepted
//! row. Sources: the `mtp.*` tensors of a `mellum` target checkpoint
//! ([`MellumMtpDraftModel::from_target_checkpoint`]) or a split `mellum_mtp`
//! directory ([`MellumMtpDraftModel::from_path`]).

use std::path::Path;

use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::drafter::{Drafter, DrafterError, DrafterKind, SharedKv};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{
    PrefillAttention, SlidingPrefillKeys, prefill_causal_mask, prefill_sliding_window_mask,
};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::mellum::{DecoderLayer, compute_yarn_rope, get_weight_copy};
use crate::models::mellum_mtp_config::{self, LAYER_PREFIX, MellumMtpConfig};

/// The one decline message the CLI (`generate.rs`) and the offline bench
/// (`speculative_bench`) print when [`MellumWrapper::mtp_exactness_allows`]
/// refuses a pairing; the server logs the same call's reason instead.
/// `Ok(())` when production would engage MTP at `block_size`.
pub fn check_mellum_mtp_allowed(
    target: &crate::models::mellum::MellumWrapper,
    block_size: usize,
) -> Result<(), String> {
    if target.mtp_exactness_allows(block_size) {
        return Ok(());
    }
    Err(format!(
        "Mellum MTP speculative decoding declined at --draft-block-size {block_size}: \
         the verify rollback needs FP16 sliding-window caches and at least two rows. \
         Use the default --kv-cache-mode and a block size from 2 to 16, or omit \
         --draft-model."
    ))
}

/// LM head borrowed from the target at `bind()` time.
enum MtpLmHead {
    Linear(UnifiedLinear),
    /// Tied checkpoints project through the target embedding table.
    TiedEmbed(UnifiedEmbedding),
}

pub struct MellumMtpDraftModel {
    config: MellumMtpConfig,
    fc: UnifiedLinear,
    pre_fc_norm_embedding: RMSNorm,
    pre_fc_norm_hidden: RMSNorm,
    layer: DecoderLayer,
    norm: RMSNorm,
    /// The layer's own cache: one entry per target position consumed.
    cache: KVCache,

    target_embed: Option<UnifiedEmbedding>,
    lm_head: Option<MtpLmHead>,

    /// Next round's first proposal and the hidden it was predicted from,
    /// computed by the prefill and accept hooks from target hidden.
    seed_token: Option<i32>,
    seed_hidden: Option<UniquePtr<MlxArray>>,
    /// Absolute target position of the next cache append (the RoPE offset).
    next_position: i32,
    /// In-round appends since the last accept.
    round_appended: i32,
}

impl std::fmt::Debug for MellumMtpDraftModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MellumMtpDraftModel")
            .field("block_size", &self.config.block_size)
            .field("bound", &self.lm_head.is_some())
            .field("cache_offset", &self.cache.offset)
            .field("next_position", &self.next_position)
            .field("round_appended", &self.round_appended)
            .field("has_seed", &self.seed_token.is_some())
            .finish()
    }
}

impl MellumMtpDraftModel {
    /// Load a split `mellum_mtp` drafter directory.
    pub fn from_path(path: &Path) -> Result<Self, DrafterError> {
        Self::load_head(|| mellum_mtp_config::load_split_dir(path))
    }

    /// Load the head a `mellum` **target** checkpoint keeps under `mtp.*`.
    ///
    /// Only the shards the index maps a head tensor to are opened, so the
    /// target's shards are not read a second time and the drafter's resident
    /// size is the head's. A checkpoint without the head is
    /// [`DrafterError::NoEmbeddedMtpHead`].
    pub fn from_target_checkpoint(path: &Path) -> Result<Self, DrafterError> {
        Self::load_head(|| mellum_mtp_config::load_target_dir(path))
    }

    // Drop the owned map before trimming, even if head shape checks fail.
    fn load_head(
        load: impl FnOnce() -> Result<(MellumMtpConfig, WeightMap), DrafterError>,
    ) -> Result<Self, DrafterError> {
        crate::models::switch_layers::with_model_stack_cache(
            || {
                let (config, weights) = load()?;
                Self::from_weights(&weights, config)
            },
            |reason| DrafterError::WeightLoad { reason },
        )
    }

    /// Construct from a sanitized weight map (`mtp.` stripped, experts
    /// stacked).
    pub fn from_weights(
        weights: &WeightMap,
        config: MellumMtpConfig,
    ) -> Result<Self, DrafterError> {
        let load = |reason: String| DrafterError::WeightLoad { reason };
        if let Some(extra) = weights.keys().find(|k| k.starts_with("layers.1.")) {
            return Err(load(format!(
                "mellum_mtp drafter: found {extra}, but the head runs exactly one prediction \
                 layer (num_nextn_predict_layers = 1)"
            )));
        }
        let args = config.layer_args();
        check_head_shapes(weights, args.hidden_size).map_err(load)?;
        let (group_size, bits) = (args.group_size(), args.bits());
        let fc_rows = weights
            .get("fc.weight")
            .and_then(|w| mlxcel_core::array_shape(w).first().copied());
        let fc = UnifiedLinear::from_weights(weights, "fc", group_size, bits).map_err(load)?;
        let norm = |key: &str| {
            get_weight_copy(weights, key)
                .map(|w| RMSNorm::new(w, args.rms_norm_eps))
                .map_err(load)
        };
        let pre_fc_norm_embedding = norm("pre_fc_norm_embedding.weight")?;
        let pre_fc_norm_hidden = norm("pre_fc_norm_hidden.weight")?;
        let final_norm = norm("norm.weight")?;
        if fc_rows.is_some_and(|rows| rows as usize != args.hidden_size) {
            return Err(load(format!(
                "mellum_mtp drafter: fc.weight projects to {} rows but hidden_size is {}",
                fc_rows.unwrap_or(0),
                args.hidden_size
            )));
        }
        // `layer_types[0]` types the layer: a sliding layer takes the plain
        // RoPE, a full one the target's YaRN table.
        let (rope_freqs, rope_mscale) = if args.is_sliding(0) {
            (None, 1.0)
        } else {
            match args
                .rope_parameters
                .get("full_attention")
                .and_then(|p| compute_yarn_rope(args.head_dim, p))
            {
                Some(yarn) => (Some(yarn.freqs), yarn.mscale),
                None => (None, 1.0),
            }
        };
        let layer = DecoderLayer::from_weights_with_prefix(
            weights,
            &args,
            LAYER_PREFIX,
            0,
            rope_freqs,
            rope_mscale,
        )
        .map_err(load)?;
        mellum_mtp_config::warn_unknown_keys(weights);
        Ok(Self {
            config,
            fc,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            layer,
            norm: final_norm,
            cache: KVCache::new(),
            target_embed: None,
            lm_head: None,
            seed_token: None,
            seed_hidden: None,
            next_position: 0,
            round_appended: 0,
        })
    }

    fn clear_runtime_state(&mut self) {
        self.cache = KVCache::new_with_mode(KVCacheMode::Fp16);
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

    /// Upstream `_forward_hidden` before the layer: the fused, projected input.
    pub(crate) fn fuse_inputs(
        &self,
        token_embed: &MlxArray,
        hidden: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let e = self.pre_fc_norm_embedding.forward(token_embed);
        let h = self.pre_fc_norm_hidden.forward(hidden);
        self.fc.forward(&mlxcel_core::concatenate(&e, &h, -1))
    }

    /// The mask a multi-token forward over the layer's dense cache needs:
    /// windowed for a sliding layer, causal for a full one. `None` lets MLX
    /// mask natively where it fuses that shape.
    fn prefill_mask(&self, s: i32, x: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        let attn = &self.layer.self_attn;
        let attention = PrefillAttention::new(
            attn.num_heads as usize,
            attn.num_kv_heads as usize,
            attn.head_dim as usize,
        );
        let dtype = mlxcel_core::array_dtype(x);
        if attn.is_sliding {
            prefill_sliding_window_mask(
                s,
                self.cache.offset,
                attn.window_size,
                1,
                attention,
                dtype,
                SlidingPrefillKeys::Dense,
            )
        } else {
            prefill_causal_mask(s, self.cache.offset, 1, attention, dtype)
        }
    }

    /// One head forward over `token_ids` paired with the target hidden
    /// `[1, S, H]`: appends `S` cache entries, advances the position, and
    /// returns the normalized layer output `[1, S, H]` (both the logits input
    /// and the next step's hidden).
    pub(crate) fn forward_hidden_stack(
        &mut self,
        token_ids: &[i32],
        hidden: &MlxArray,
    ) -> Result<UniquePtr<MlxArray>, DrafterError> {
        let target_embed = self
            .target_embed
            .as_ref()
            .ok_or(DrafterError::BindNotCalled)?;
        let s = token_ids.len() as i32;
        let hshape = mlxcel_core::array_shape(hidden);
        if s < 1 || hshape.len() != 3 || hshape[1] != s {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "mellum_mtp drafter: hidden shape {hshape:?} does not pair with {s} token(s)"
                ),
            });
        }
        let ids = mlxcel_core::from_slice_i32(token_ids, &[1, s]);
        let token_embed = target_embed.forward(&ids);
        let x = self.fuse_inputs(&token_embed, hidden);
        let mask = (s > 1).then(|| self.prefill_mask(s, &x)).flatten();
        let x = self.layer.forward(&x, &mut self.cache, mask.as_deref());
        self.next_position += s;
        Ok(self.norm.forward(&x))
    }

    fn project_logits(&self, x: &MlxArray) -> Result<UniquePtr<MlxArray>, DrafterError> {
        match self.lm_head.as_ref().ok_or(DrafterError::BindNotCalled)? {
            MtpLmHead::Linear(lm) => Ok(lm.forward(x)),
            MtpLmHead::TiedEmbed(embed) => Ok(embed.as_linear(x)),
        }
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

    /// Next round's seed: the head's prediction at the last position, and the
    /// head output there as its recurrent input.
    fn set_seed(&mut self, x: &MlxArray, sampler: &SamplingConfig) -> Result<(), DrafterError> {
        let last = Self::last_position(x);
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
        self.clear_runtime_state();
        let p = prompt_tokens.len();
        if p == 0 {
            return Ok(());
        }
        let shape = mlxcel_core::array_shape(hidden);
        if shape.len() != 3 || shape[1] != p as i32 {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "mellum_mtp drafter prefill: hidden shape {shape:?} does not cover the \
                     {p}-token prompt"
                ),
            });
        }
        // Position i pairs token_{i+1} with hidden_i.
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
        let x = last.ok_or_else(|| DrafterError::DraftFailed {
            reason: "mellum_mtp drafter prefill: empty prefill plan".into(),
        })?;
        self.set_seed(&x, sampler)
    }

    /// Test and diagnostic accessor: `(cache_offset, next_position,
    /// round_appended, has_seed)`.
    pub fn state_probe(&self) -> (i32, i32, i32, bool) {
        (
            self.cache.offset,
            self.next_position,
            self.round_appended,
            self.seed_token.is_some(),
        )
    }

    pub fn config(&self) -> &MellumMtpConfig {
        &self.config
    }
}

impl Drafter for MellumMtpDraftModel {
    fn bind(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        let embed = target
            .embed_tokens_module()
            .ok_or(DrafterError::TargetMissingFeature {
                feature: "embed_tokens_module",
            })?;
        self.lm_head = Some(match target.lm_head_module() {
            Some(lm) => MtpLmHead::Linear(lm),
            None => MtpLmHead::TiedEmbed(embed.clone_shared()),
        });
        self.target_embed = Some(embed);
        Ok(())
    }

    /// The target's hidden size and vocabulary must match the head's
    /// (upstream `validate_target_compatibility`).
    fn validate_target_compat(&self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        mellum_mtp_config::validate_target(self.config.text(), target)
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
        if self.cache.offset == 0 {
            self.next_position = kv_offset as i32;
        } else if self.next_position != kv_offset as i32 {
            tracing::debug!(
                next_position = self.next_position,
                kv_offset,
                "mellum_mtp drafter position drifted from the target cache; clearing drafter \
                 state and re-anchoring (draft context lost, correctness unaffected)"
            );
            self.clear_runtime_state();
            self.next_position = kv_offset as i32;
        }
        Ok(())
    }

    fn make_cache(&self) -> Vec<KVCache> {
        Vec::new()
    }

    fn reset(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        self.clear_runtime_state();
        self.bind(target)
    }

    fn configured_block_size(&self) -> Option<usize> {
        Some(self.config.block_size)
    }

    /// Upstream `prefer_requested_block_size = True`.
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
                    "mellum_mtp drafter accept: verify_hidden shape {shape:?} does not cover \
                     block={block} / accepted={accepted}"
                ),
            });
        }
        let keep = accepted.min(self.round_appended.max(0) as usize);
        let trim = self.round_appended - keep as i32;
        if trim > 0 {
            self.cache.trim(trim);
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
            let x = self.forward_hidden_stack(&tokens, &hiddens)?;
            self.set_seed(&x, sampler)?;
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
        mellum_mtp_config::check_block_size(block_size, "draft block size")
            .map_err(DrafterError::Config)?;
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
                    (last_bonus, mlxcel_core::copy(hidden))
                }
            };
        while tokens.len() < block_size - 1 {
            let x = self.forward_hidden_stack(&[tok], &h_prev)?;
            self.round_appended += 1;
            let logits = self.project_logits(&x)?;
            tok = Self::sample_one(&logits, sampler);
            tokens.push(tok);
            h_prev = x;
        }
        tokens.truncate(block_size - 1);
        Ok(tokens)
    }

    fn sanitize(&mut self, weights: &mut WeightMap) -> Result<(), DrafterError> {
        mellum_mtp_config::sanitize_weights(weights, self.config.text())
            .map_err(|reason| DrafterError::WeightLoad { reason })
    }

    fn kind(&self) -> DrafterKind {
        DrafterKind::Mtp
    }
}

/// Refuse head tensors whose shapes cannot run, naming the tensor, so a
/// malformed checkpoint fails at load rather than at the first MTP request.
///
/// `fc.weight` must be `[hidden, 2 * hidden]` (the width check is skipped for
/// a quantized `fc`, whose packed columns differ) and the three norms must
/// hold `hidden` values.
fn check_head_shapes(weights: &WeightMap, hidden: usize) -> Result<(), String> {
    let shape_of = |key: &str| weights.get(key).map(|w| mlxcel_core::array_shape(w));
    if let Some(shape) = shape_of("fc.weight") {
        let quantized = weights.contains_key("fc.scales");
        let wanted = [hidden as i32, 2 * hidden as i32];
        let ok = shape.len() == 2 && shape[0] == wanted[0] && (quantized || shape[1] == wanted[1]);
        if !ok {
            return Err(format!(
                "mellum_mtp drafter: fc.weight has shape {shape:?}, expected {wanted:?} \
                 (hidden_size = {hidden})"
            ));
        }
    }
    for key in [
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "norm.weight",
    ] {
        if let Some(shape) = shape_of(key)
            && shape.as_slice() != [hidden as i32]
        {
            return Err(format!(
                "mellum_mtp drafter: {key} has shape {shape:?}, expected [{hidden}] \
                 (hidden_size = {hidden})"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "mellum_mtp_drafter_tests.rs"]
pub(crate) mod tests;
