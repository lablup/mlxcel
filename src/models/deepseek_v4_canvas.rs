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

//! Read-only passes over a DeepSeek-V4 sequence, for the MIR decode modes
//! ([`crate::models::mir`]).
//!
//! Block diffusion and self-speculation score rows that may never become part
//! of the sequence. The pooling caches cannot be rewound (a pooled row folds
//! `ratio` tokens into one), so nothing is written until it is accepted: a
//! read takes the sequence by shared reference, and a causal read hands back
//! the rows it would have written ([`StagedRows`]) so [`DeepSeekV4Model::commit`]
//! can append the accepted prefix.
//!
//! The visibility of a non-causal block follows the MIR reference decoder
//! (`inference/serving_ext` in
//! <https://huggingface.co/lablup/MIR-11B-preview>, by Lablup Inc.,
//! Apache License 2.0). See the top-level NOTICE.

use std::cell::OnceCell;

use mlxcel_core::layers::{RotatingKVCache, UnifiedLinear};
use mlxcel_core::utils::create_sliding_window_prefill_mask;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::attention::{ReadPass, StagedLayer};
use super::compress::PoolingCache;
use super::{DeepSeekV4Model, OVERLAP_COMPRESS_RATIO, V4LayerCache, eval_cache_state};
use crate::models::mir;

/// Token ids a head must never predict, as a `[vocab]` additive bias.
pub(crate) struct BannedIds(UniquePtr<MlxArray>);

impl BannedIds {
    /// Ids outside the vocabulary are ignored.
    pub(crate) fn new(vocab: usize, banned: impl IntoIterator<Item = usize>) -> Self {
        let mut bias = vec![0.0; vocab];
        for id in banned {
            if let Some(slot) = bias.get_mut(id) {
                *slot = f32::NEG_INFINITY;
            }
        }
        Self(mlxcel_core::from_slice_f32(&bias, &[vocab as i32]))
    }

    pub(crate) fn suppress(&self, logits: &MlxArray) -> UniquePtr<MlxArray> {
        mlxcel_core::add(logits, &self.0)
    }
}

/// What a MIR checkpoint adds to the DeepSeek-V4 head.
pub(crate) struct MirHead {
    /// `[MASK]`. The per-offset mask of block slot `k` is this id plus
    /// `1 + k`, and neither it nor anything above it is ever predicted.
    mask_token_id: i32,
    vocab: usize,
    banned: BannedIds,
    /// The head's weight in f32, made by the first pass that needs it.
    widened: OnceCell<UniquePtr<MlxArray>>,
}

/// Rows up to which the head is scored from its own half-precision weight on
/// Metal. Beyond that `matmul` with an f32 copy is faster: a block of 32
/// decoded 4% slower without one on an M3 Ultra.
const UNWIDENED_ROWS: i32 = 16;

impl MirHead {
    fn new(mask_token_id: i32, vocab: usize) -> Self {
        Self {
            mask_token_id,
            vocab,
            banned: BannedIds::new(vocab, mask_token_id as usize..vocab),
            widened: OnceCell::new(),
        }
    }

    pub(super) fn suppress(&self, logits: &MlxArray) -> UniquePtr<MlxArray> {
        self.banned.suppress(logits)
    }

    /// Logits in f32 of the f32 hidden rows `h`. The f32 copy of a plain dense
    /// head is made only for a pass that needs it, and is evaluated here so
    /// that no pass leaves the work behind.
    pub(super) fn score(&self, head: &UnifiedLinear, h: &MlxArray) -> UniquePtr<MlxArray> {
        let linear = match head {
            UnifiedLinear::Regular(linear)
                if linear.bias.is_none() && !head.has_active_runtime_lora() =>
            {
                linear
            }
            _ => return head.forward(h),
        };
        let shape = mlxcel_core::array_shape(h);
        if shape[..shape.len() - 1].iter().product::<i32>() <= UNWIDENED_ROWS
            && let Some(logits) = mlxcel_core::row_invariant::score_f32(h, &linear.weight)
        {
            return logits;
        }
        let widened = self.widened.get_or_init(|| {
            let widened =
                mlxcel_core::transpose(&mlxcel_core::astype(&linear.weight, dtype::FLOAT32));
            mlxcel_core::eval(&widened);
            widened
        });
        mlxcel_core::matmul(h, widened)
    }
}

/// A sequence owned by a model-owned decode loop.
pub(crate) struct CanvasSequence {
    pub(super) caches: Vec<V4LayerCache>,
}

#[cfg(test)]
impl CanvasSequence {
    /// Every component of every layer's cache, for tests that compare states:
    /// the window with its offset and write position, then each pool.
    pub(crate) fn tensors(&self) -> Vec<(i32, Vec<Vec<f32>>)> {
        let mut out = Vec::new();
        for cache in &self.caches {
            let window = cache.local.peek_window(i32::MAX);
            let window = window.map_or_else(Vec::new, |(keys, values)| {
                vec![
                    mlxcel_core::utils::array_to_vec_f32(&keys),
                    mlxcel_core::utils::array_to_vec_f32(&values),
                ]
            });
            out.push((cache.local.offset, window));
            out.push((cache.local.buffer_write_idx(), Vec::new()));
            out.extend(
                [&cache.pool, &cache.idx_pool]
                    .into_iter()
                    .flatten()
                    .map(PoolingCache::tensors),
            );
        }
        out
    }
}

/// The cache rows of a causal read, not yet written.
pub(crate) struct StagedRows(Vec<StagedLayer>);

impl DeepSeekV4Model {
    /// Decode as the MIR checkpoint this is: exact indexer selection, logits
    /// scored in f32 (half-precision ties move the argmax), and no mask id
    /// ever predicted. Applies to autoregressive decoding too, so the three
    /// modes score alike.
    pub(crate) fn enable_mir(&mut self) -> Result<(), String> {
        self.enable_mir_with(mir::MASK_TOKEN_ID, mir::VOCAB_SIZE)
    }

    pub(crate) fn enable_mir_with(
        &mut self,
        mask_token_id: i32,
        vocab: usize,
    ) -> Result<(), String> {
        if self.sliding_window as usize <= mir::MAX_BLOCK_LENGTH {
            return Err(format!(
                "MIR: sliding window {} leaves no committed row beside a block of {}",
                self.sliding_window,
                mir::MAX_BLOCK_LENGTH
            ));
        }
        // The mask ids are looked up in the embedding table, and gathers do
        // not check their range; the ban has to line up with the logits. The
        // probe is only shaped, not computed.
        let embedded = mlxcel_core::array_shape(self.embed_tokens.weight())[0] as usize;
        let probe = self.embed_widened(&mlxcel_core::from_slice_i32(&[0], &[1, 1]));
        let scored = mlxcel_core::array_shape(&self.project_logits(&probe, None))[2] as usize;
        if embedded < vocab || scored != vocab {
            return Err(format!(
                "MIR: config.json declares {vocab} tokens, but the checkpoint embeds {embedded} \
                 and scores {scored}"
            ));
        }
        for layer in &mut self.layers {
            if let Some(indexer) = &mut layer.attn.indexer {
                indexer.exact = true;
            }
        }
        // Without the kernel every pass needs the f32 weight ([`MirHead::score`]),
        // so it replaces the original instead of being held beside it.
        if let Some(UnifiedLinear::Regular(head)) = &mut self.lm_head
            && !mlxcel_core::row_invariant::available()
        {
            head.weight = mlxcel_core::astype(&head.weight, dtype::FLOAT32);
            mlxcel_core::eval(&head.weight);
        }
        self.mir = Some(MirHead::new(mask_token_id, vocab));
        Ok(())
    }

    /// Whether this is a MIR checkpoint, which the `diffusion` and
    /// `linear_speculative` modes need.
    pub fn is_mir(&self) -> bool {
        self.mir.is_some()
    }

    /// `(mask token id, vocabulary size)` of a MIR checkpoint.
    pub(crate) fn mir_vocabulary(&self) -> Option<(i32, usize)> {
        self.mir.as_ref().map(|m| (m.mask_token_id, m.vocab))
    }

    pub(crate) fn new_canvas_sequence(&self) -> CanvasSequence {
        let caches = self
            .compress_ratios
            .iter()
            .map(|&ratio| V4LayerCache {
                local: RotatingKVCache::new(self.sliding_window),
                pool: (ratio > 0).then(|| PoolingCache::new(ratio)),
                idx_pool: (ratio == OVERLAP_COMPRESS_RATIO).then(|| PoolingCache::new(ratio)),
            })
            .collect();
        CanvasSequence { caches }
    }

    /// Run `ids` causally, write them to `sequence`, and return the logits
    /// after the last one, `[1, 1, vocab]`.
    pub(crate) fn append(&self, ids: &[i32], sequence: &mut CanvasSequence) -> UniquePtr<MlxArray> {
        let input = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
        self.forward_rows_with_caches(&input, &mut sequence.caches, Some(ids.len() - 1))
    }

    /// Logits `[1, L, vocab]` of `ids` as one block after `sequence`: every
    /// slot sees every other slot, the committed rows still inside the
    /// sliding window, and the pooled rows closed before the block starts.
    pub(crate) fn read_block(&self, ids: &[i32], sequence: &CanvasSequence) -> UniquePtr<MlxArray> {
        let ids = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
        self.read(&ids, sequence, ReadPass::Block).0
    }

    /// Logits `[1, L, vocab]` of `ids` as an ordinary continuation of
    /// `sequence`, with the rows [`Self::commit`] can append. `ids` is
    /// `[1, L]` int32 and may still be unevaluated.
    pub(crate) fn read_causal(
        &self,
        ids: &MlxArray,
        sequence: &CanvasSequence,
    ) -> (UniquePtr<MlxArray>, StagedRows) {
        self.read(ids, sequence, ReadPass::Causal)
    }

    fn read(
        &self,
        ids: &MlxArray,
        sequence: &CanvasSequence,
        pass: ReadPass,
    ) -> (UniquePtr<MlxArray>, StagedRows) {
        let l = mlxcel_core::array_shape(ids)[1];
        let mask = (pass == ReadPass::Causal && l > 1).then(|| {
            let offset = sequence.caches.first().map_or(0, |c| c.local.offset);
            create_sliding_window_prefill_mask(l, offset, self.sliding_window)
        });
        let mut h = self.embed_widened(ids);
        let mut staged = Vec::with_capacity(self.layers.len());
        for (layer, cache) in self.layers.iter().zip(&sequence.caches) {
            h = layer.forward_attn_with(&h, ids, |x| {
                let (out, rows) = layer
                    .attn
                    .forward_read_only(x, mask.as_deref(), cache, pass);
                staged.push(rows);
                out
            });
        }
        (self.project_logits(&h, None), StagedRows(staged))
    }

    /// Append the first `n` rows of a causal read to the sequence it read,
    /// without waiting for the writes.
    pub(crate) fn commit(&self, rows: StagedRows, n: usize, sequence: &mut CanvasSequence) {
        for ((layer, staged), cache) in self
            .layers
            .iter()
            .zip(&rows.0)
            .zip(sequence.caches.iter_mut())
        {
            layer.attn.commit(staged, n as i32, cache);
        }
        eval_cache_state(&sequence.caches, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::embedding_test_support::mlx_test_guard;
    use mlxcel_core::layers::Linear;
    use mlxcel_core::utils::{array_to_vec_f32, slice_axis};

    /// Only a pass of more than [`UNWIDENED_ROWS`] rows makes the f32 copy on
    /// Metal, and its scores are those of narrow passes.
    #[test]
    fn a_wide_pass_scores_like_narrow_ones() {
        let _guard = mlx_test_guard();
        let wave = |rows: i32, step: f32| {
            let data: Vec<f32> = (0..rows * 64).map(|i| (i as f32 * step).sin()).collect();
            mlxcel_core::from_slice_f32(&data, &[rows, 64])
        };
        let weight = mlxcel_core::astype(&wave(600, 0.37), dtype::FLOAT16);
        let head = UnifiedLinear::Regular(Linear::new(weight, None));
        let rows = UNWIDENED_ROWS + 1;
        let h = mlxcel_core::reshape(&wave(rows, 0.11), &[1, rows, 64]);
        let mir = MirHead::new(599, 600);

        let narrow = mir.score(&head, &slice_axis(&h, 1, 0, UNWIDENED_ROWS));
        if mlxcel_core::row_invariant::available() {
            assert!(mir.widened.get().is_none());
        }
        let wide = mir.score(&head, &h);
        assert!(mir.widened.get().is_some());
        for logits in [&narrow, &wide] {
            assert_eq!(mlxcel_core::array_dtype(logits), dtype::FLOAT32);
        }
        let wide = array_to_vec_f32(&slice_axis(&wide, 1, 0, UNWIDENED_ROWS));
        for (a, b) in array_to_vec_f32(&narrow).iter().zip(&wide) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }
}
