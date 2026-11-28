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
    /// `keep_right` (`[B, L, 1]` in `x`'s dtype) at the output position.
    /// `pad_multiplier` zeroes the input at padding, as in
    /// [`Self::forward_with_capture`].
    pub(crate) fn forward_right_gated(
        &self,
        x: &MlxArray,
        pad_multiplier: &MlxArray,
        keep_right: &MlxArray,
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
        let zeros = |steps: i32| mlxcel_core::zeros(&[shape[0], steps, shape[2]], dtype);
        let mut padded = mlxcel_core::copy(&bx);
        if left > 0 {
            padded = mlxcel_core::concatenate(&zeros(left), &padded, 1);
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
            if tap > left {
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

impl Lfm2DecoderLayer {
    fn forward_media_prefixed(
        &self,
        x: &MlxArray,
        cache: &mut Lfm2LayerCache,
        mask: &MlxArray,
        pad_multiplier: &MlxArray,
        keep_right: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let normed = self.operator_norm.forward(x);
        let mixed = match (&self.mixer, cache) {
            (Mixer::Attention(attention), Lfm2LayerCache::Attention(kv)) => {
                attention.forward(&normed, kv, Some(mask))
            }
            (Mixer::Conv(conv), _) => conv.forward_right_gated(&normed, pad_multiplier, keep_right),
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
            h = layer.forward_media_prefixed(&h, &mut cache, mask, pad_multiplier, keep_right);
        }
        Some(self.embedding_norm.forward(&h))
    }
}
