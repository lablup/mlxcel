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

//! The bidirectional LFM2 stack over input embeddings that start with a
//! media prefix (mlx-vlm's `mlx_vlm/models/d1_omni/encoder.py` `Trunk`).
//!
//! It is the [`Lfm2Model::forward_hidden_bidirectional`] stack with two
//! additions, both supplied by the caller so the existing paths stay
//! untouched:
//!
//! - the attention mask is the caller's (padding plus the prefix block that
//!   keeps media-prefix queries off the text keys), not the padding mask
//!   alone;
//! - the centred short convolution takes a per-position multiplier on its
//!   right taps (`keep_right`), zero at the last media position so it never
//!   reads the first text position.
//!
//! [`Lfm2Model::media_prefix_state`] and
//! [`Lfm2Model::forward_embeds_after_media_prefix`] are upstream's
//! `prefix_state` / `after`: the prefix runs once and rows that follow it
//! continue its per-layer state (attention keys and values, the conv tap
//! input at its last position), so the questions of one media request do
//! not each run the prefix again.
//!
//! The convolution here is the reference's explicit tap sum
//! (`xp[t] * w0 + xp[t + 1] * w1`, then `+ xp[t + 2] * keep * w2`) rather
//! than `conv1d`, so the gated right tap and the rounding both match it.
//! Generation, the LFM2.5 embedders and every other caller keep their own
//! forwards; only `crate::decision::d1_omni` reaches this one.

use mlxcel_core::utils::slice_axis;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{Lfm2DecoderLayer, Lfm2LayerCache, Lfm2Model, Mixer, ShortConv};

impl ShortConv {
    /// The non-causal mixer with each right tap (`k > L_cache / 2`) scaled by
    /// `keep_right` (`[B, L, 1]` in `x`'s dtype) at the output position
    /// (`None` keeps every right tap). `pad_multiplier` zeroes the input at
    /// padding, as in [`Self::forward_with_capture`].
    ///
    /// The left taps of the first positions read `left_state` (`[1 or B,
    /// L_cache / 2, hidden]`, the tap input `B * x` of a media prefix in
    /// front of `x`) instead of zeros, and `keep` receives the tap input at
    /// the last `L_cache / 2` positions of `x` (a contiguous copy, so it
    /// does not hold all of `B * x`).
    fn forward_gated(
        &self,
        x: &MlxArray,
        pad_multiplier: &MlxArray,
        keep_right: Option<&MlxArray>,
        left_state: Option<&MlxArray>,
        keep: Option<&mut Option<UniquePtr<MlxArray>>>,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_size;
        let x = mlxcel_core::multiply(x, pad_multiplier);
        let bcx = self.in_proj.forward(&x);
        let b_part = slice_axis(&bcx, -1, 0, h);
        let c_part = slice_axis(&bcx, -1, h, 2 * h);
        let x_part = slice_axis(&bcx, -1, 2 * h, 3 * h);
        let bx = mlxcel_core::multiply(&b_part, &x_part);

        let shape = mlxcel_core::array_shape(&bx);
        let dtype = mlxcel_core::array_dtype(&bx);
        let (left, right) = self.conv_padding();
        if let Some(keep) = keep {
            let tail = slice_axis(&bx, 1, (shape[1] - left).max(0), shape[1]);
            *keep = Some(mlxcel_core::contiguous(&tail, false));
        }
        let zeros = |steps: i32| mlxcel_core::zeros(&[shape[0], steps, shape[2]], dtype);
        let mut padded = mlxcel_core::copy(&bx);
        if left > 0 {
            let head = match left_state {
                Some(state) => mlxcel_core::broadcast_to(
                    &mlxcel_core::astype(state, dtype),
                    &[shape[0], left, shape[2]],
                ),
                None => zeros(left),
            };
            padded = mlxcel_core::concatenate(&head, &padded, 1);
        }
        if right > 0 {
            padded = mlxcel_core::concatenate(&padded, &zeros(right), 1);
        }
        // `[hidden, L_cache, 1]` (MLX layout) to one `[hidden]` row per tap.
        let weight = mlxcel_core::astype(&self.conv_weight, dtype);
        let length = shape[1];
        let mut out: Option<UniquePtr<MlxArray>> = None;
        for tap in 0..self.l_cache {
            let column = mlxcel_core::slice(&weight, &[0, tap, 0], &[h, tap + 1, 1]);
            let column = mlxcel_core::reshape(&column, &[h]);
            let mut window = slice_axis(&padded, 1, tap, tap + length);
            if let Some(keep_right) = keep_right.filter(|_| tap > left) {
                window = mlxcel_core::multiply(&window, keep_right);
            }
            let term = mlxcel_core::multiply(&window, &column);
            out = Some(match out {
                Some(sum) => mlxcel_core::add(&sum, &term),
                None => term,
            });
        }
        let mut conv_out = out.unwrap_or_else(|| mlxcel_core::zeros(&shape, dtype));
        if let Some(bias) = &self.conv_bias {
            let bias = mlxcel_core::astype(&mlxcel_core::reshape(bias, &[1, 1, -1]), dtype);
            conv_out = mlxcel_core::add(&conv_out, &bias);
        }
        self.out_proj
            .forward(&mlxcel_core::multiply(&c_part, &conv_out))
    }
}

/// What a conv layer does with its cache slot in
/// [`Lfm2DecoderLayer::forward_media_prefixed`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum ConvSlot {
    /// Leave it alone (zero left padding).
    Ignore,
    /// Store the tap input at the last positions of `x` (a prefix run).
    Keep,
    /// Read it as the tap input of the media prefix in front of `x`.
    Continue,
}

impl Lfm2DecoderLayer {
    /// One layer over `x`. `keep_right = None` keeps every right conv tap;
    /// `conv_slot` says how a conv layer uses its cache slot. The attention
    /// cache holds the rotated keys and values in front of `x` (empty for a
    /// fresh one) and receives those of `x`.
    fn forward_media_prefixed(
        &self,
        x: &MlxArray,
        cache: &mut Lfm2LayerCache,
        mask: &MlxArray,
        pad_multiplier: &MlxArray,
        keep_right: Option<&MlxArray>,
        conv_slot: ConvSlot,
    ) -> UniquePtr<MlxArray> {
        let normed = self.operator_norm.forward(x);
        let mixed = match (&self.mixer, cache) {
            (Mixer::Attention(attention), Lfm2LayerCache::Attention(kv)) => {
                attention.forward(&normed, kv, Some(mask))
            }
            (Mixer::Conv(conv), Lfm2LayerCache::Conv(state)) => match conv_slot {
                ConvSlot::Ignore => {
                    conv.forward_gated(&normed, pad_multiplier, keep_right, None, None)
                }
                ConvSlot::Keep => {
                    conv.forward_gated(&normed, pad_multiplier, keep_right, None, Some(state))
                }
                ConvSlot::Continue => {
                    conv.forward_gated(&normed, pad_multiplier, keep_right, state.as_deref(), None)
                }
            },
            _ => unreachable!("LFM2 layer cache kind does not match its mixer"),
        };
        let h = mlxcel_core::add(x, &mixed);
        let ff = self.feed_forward.forward(&self.ffn_norm.forward(&h));
        mlxcel_core::add(&h, &ff)
    }
}

impl Lfm2Model {
    /// The dtype the trunk runs in: `embedding_norm`'s weight dtype, which
    /// upstream casts the embeddings and the media prefix to.
    ///
    /// Used by: `crate::decision::d1_omni::trunk`.
    pub(crate) fn activation_dtype(&self) -> i32 {
        mlxcel_core::array_dtype(&self.embedding_norm.weight)
    }

    /// One bidirectional prefill over `embeds` (`[B, L, hidden]`), returning
    /// the `[B, L, hidden]` hidden states after `embedding_norm`.
    ///
    /// `mask` goes to every attention layer as is (boolean or additive,
    /// broadcastable to `[B, heads, L, L]`); `pad_multiplier` (`[B, L, 1]`,
    /// 1 at a real position) zeroes the conv input at padding; `keep_right`
    /// (`[B, L, 1]`) scales the conv's right taps per output position.
    /// Needs a non-causal (`conv_causal = false`) model; returns `None` for a
    /// causal one, whose conv has no right tap to gate.
    ///
    /// Used by: `crate::decision::d1_omni::trunk`.
    pub(crate) fn forward_embeds_media_prefixed(
        &self,
        embeds: &MlxArray,
        mask: &MlxArray,
        pad_multiplier: &MlxArray,
        keep_right: &MlxArray,
    ) -> Option<UniquePtr<MlxArray>> {
        if self.config.conv_causal {
            return None;
        }
        let mut h = mlxcel_core::copy(embeds);
        for layer in &self.layers {
            // Fresh caches every call: offset 0 for RoPE, nothing shared
            // with generation's `sequence_state`.
            let mut cache = layer.make_cache();
            h = layer.forward_media_prefixed(
                &h,
                &mut cache,
                mask,
                pad_multiplier,
                Some(keep_right),
                ConvSlot::Ignore,
            );
        }
        Some(self.embedding_norm.forward(&h))
    }

    /// Upstream `Trunk.prefix_state`: run a lone media prefix (`[1, P,
    /// hidden]`) and keep, per layer, what text after it reads: the rotated
    /// keys and values (attention) or the conv tap input at its last
    /// positions. The prefix never reads the text (prefix block, gated
    /// tap), so every row that follows it can continue this state instead
    /// of running the prefix again. `None` for a causal model.
    ///
    /// Used by: `crate::decision::d1_omni::trunk`.
    pub(crate) fn media_prefix_state(&self, media: &MlxArray) -> Option<MediaPrefixState> {
        if self.config.conv_causal {
            return None;
        }
        let shape = mlxcel_core::array_shape(media);
        let (rows, length) = (shape[0], shape[1]);
        let dtype = mlxcel_core::array_dtype(media);
        let mask = mlxcel_core::ones(&[rows, 1, 1, length], mlxcel_core::dtype::BOOL);
        let pad_multiplier = mlxcel_core::ones(&[rows, length, 1], dtype);
        let positions = mlxcel_core::arange_i32(0, length, 1);
        let last = mlxcel_core::from_slice_i32(&[length - 1], &[]);
        let keep_right = mlxcel_core::reshape(
            &mlxcel_core::astype(&mlxcel_core::not_equal(&positions, &last), dtype),
            &[1, length, 1],
        );
        let mut h = mlxcel_core::copy(media);
        let mut caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let mut cache = layer.make_cache();
            h = layer.forward_media_prefixed(
                &h,
                &mut cache,
                &mask,
                &pad_multiplier,
                Some(&keep_right),
                ConvSlot::Keep,
            );
            caches.push(cache);
        }
        Some(MediaPrefixState { caches, length })
    }

    /// Upstream `Trunk.after`: the hidden states (after `embedding_norm`)
    /// of text rows `embeds` (`[B, T, hidden]`) that all follow the media
    /// prefix of `state`. `mask` (`[B, 1, 1, P + T]`) is true on every
    /// prefix key and on the real text keys; `pad_multiplier` (`[B, T, 1]`)
    /// zeroes the conv input at text padding. No text position is the last
    /// media one, so every right tap is kept.
    ///
    /// Used by: `crate::decision::d1_omni::trunk`.
    pub(crate) fn forward_embeds_after_media_prefix(
        &self,
        embeds: &MlxArray,
        state: &MediaPrefixState,
        mask: &MlxArray,
        pad_multiplier: &MlxArray,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let rows = mlxcel_core::array_shape(embeds)[0];
        let mut h = mlxcel_core::copy(embeds);
        for (layer, cache) in self.layers.iter().zip(&state.caches) {
            // A fresh copy per batch: the attention arm appends this batch's
            // keys and values to it.
            let mut cache = cache.tile(rows)?;
            h = layer.forward_media_prefixed(
                &h,
                &mut cache,
                mask,
                pad_multiplier,
                None,
                ConvSlot::Continue,
            );
        }
        Ok(self.embedding_norm.forward(&h))
    }
}

/// What text after a media prefix reads from each trunk layer (see
/// [`Lfm2Model::media_prefix_state`]).
///
/// Used by: `crate::decision::d1_omni::trunk`.
pub(crate) struct MediaPrefixState {
    caches: Vec<Lfm2LayerCache>,
    length: i32,
}

impl MediaPrefixState {
    /// The prefix length `P`.
    pub(crate) fn length(&self) -> i32 {
        self.length
    }

    /// Evaluate the kept state, so the prefix's activations are freed
    /// before the text batches take memory (upstream's `mx.eval`).
    pub(crate) fn eval(&self) {
        for cache in &self.caches {
            match cache {
                Lfm2LayerCache::Attention(kv) => kv.eval_state(),
                Lfm2LayerCache::Conv(Some(state)) => mlxcel_core::eval(state),
                Lfm2LayerCache::Conv(None) => {}
            }
        }
    }
}
