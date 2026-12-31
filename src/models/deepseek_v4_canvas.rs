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

use mlxcel_core::layers::{Linear, RotatingKVCache, UnifiedLinear};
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
    /// The head's weight in f32, transposed for `matmul`. Made by the first
    /// pass that needs it and held beside the original from then on.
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

    /// Logits in f32 of the f32 hidden rows `h`. A dense head's LoRA terms and
    /// bias are added to the same base product, so switching an adapter does
    /// not change how the weight is read.
    pub(super) fn score(&self, head: &UnifiedLinear, h: &MlxArray) -> UniquePtr<MlxArray> {
        match head {
            UnifiedLinear::Regular(linear) => linear.add_terms(h, self.product(&linear.weight, h)),
            _ => head.forward(h),
        }
    }

    /// `h @ weight^T` in f32. The f32 copy of the weight is made only for a
    /// pass that needs it, and is evaluated here so that no pass leaves the
    /// work behind.
    ///
    /// A copy that failed is not kept: every later request would read whatever
    /// its buffer holds. The failure ends a request at the next `try_eval`, but
    /// a batch may go on with its other rows, so this pass is scored without
    /// the copy. The next wide pass makes it again.
    fn product(&self, weight: &MlxArray, h: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(h);
        if shape[..shape.len() - 1].iter().product::<i32>() <= UNWIDENED_ROWS
            && let Some(logits) = mlxcel_core::row_invariant::score_f32(h, weight)
        {
            return logits;
        }
        if let Some(widened) = self.widened.get() {
            return mlxcel_core::matmul(h, widened);
        }
        let widened = mlxcel_core::transpose(&mlxcel_core::astype(weight, dtype::FLOAT32));
        if mlxcel_core::eval_all_or_defer(&[&widened]) {
            return mlxcel_core::matmul(h, self.widened.get_or_init(|| widened));
        }
        // Without the kernel the weight is f32 already, and its transpose is
        // only a view that holds no buffer of its own.
        mlxcel_core::row_invariant::score_f32(h, weight)
            .unwrap_or_else(|| mlxcel_core::matmul(h, &mlxcel_core::transpose(weight)))
    }
}

/// Replace the head's weight with its f32 copy where [`MirHead::score`] cannot
/// read the original: off Metal, or for a shape the kernel does not take.
/// Every pass needs the copy there, and holding both would cost half as much
/// again. The probe is only shaped, not computed.
fn widen_unless_scored_as_is(head: &mut Linear) {
    let k = mlxcel_core::array_shape(&head.weight)[1];
    let probe = mlxcel_core::zeros(&[1, k], dtype::FLOAT32);
    if mlxcel_core::row_invariant::score_f32(&probe, &head.weight).is_none() {
        head.weight = mlxcel_core::astype(&head.weight, dtype::FLOAT32);
        mlxcel_core::eval(&head.weight);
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
        if let Some(UnifiedLinear::Regular(head)) = &mut self.lm_head {
            widen_unless_scored_as_is(head);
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
    use std::collections::HashMap;

    use super::*;
    use crate::models::deepseek_v4::deepseek_v4_tests::{TINY_MASK, tiny_mir_base};
    use crate::models::embedding_test_support::mlx_test_guard;
    use mlxcel_core::memory::{active_memory, peak_memory, reset_peak_memory};
    use mlxcel_core::runtime_lora::{PendingLoraTerm, SharedLoraScale, stage};
    use mlxcel_core::streams::DefaultDeviceGuard;
    use mlxcel_core::utils::{array_to_vec_f32, slice_axis};
    use mlxcel_core::weights::WeightMap;

    fn wave(rows: i32, cols: i32, step: f32) -> UniquePtr<MlxArray> {
        let data: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * step).sin()).collect();
        mlxcel_core::from_slice_f32(&data, &[rows, cols])
    }

    fn assert_close(got: &MlxArray, want: &MlxArray) {
        assert_eq!(mlxcel_core::array_dtype(got), dtype::FLOAT32);
        assert_eq!(
            mlxcel_core::array_shape(got),
            mlxcel_core::array_shape(want)
        );
        for (a, b) in array_to_vec_f32(got).iter().zip(array_to_vec_f32(want)) {
            assert!((a - b).abs() < 1e-5 * (10.0 + b.abs()), "{a} vs {b}");
        }
    }

    /// Only a pass of more than [`UNWIDENED_ROWS`] rows makes the f32 copy on
    /// Metal, and its scores are those of narrow passes.
    #[test]
    fn a_wide_pass_scores_like_narrow_ones() {
        let _guard = mlx_test_guard();
        let weight = mlxcel_core::astype(&wave(600, 64, 0.37), dtype::FLOAT16);
        let head = UnifiedLinear::Regular(Linear::new(weight, None));
        let rows = UNWIDENED_ROWS + 1;
        let h = mlxcel_core::reshape(&wave(rows, 64, 0.11), &[1, rows, 64]);
        let mir = MirHead::new(599, 600);

        let narrow = mir.score(&head, &slice_axis(&h, 1, 0, UNWIDENED_ROWS));
        if mlxcel_core::row_invariant::available() {
            assert!(mir.widened.get().is_none());
        }
        let wide = mir.score(&head, &h);
        assert!(mir.widened.get().is_some());
        assert_close(&narrow, &slice_axis(&wide, 1, 0, UNWIDENED_ROWS));
    }

    /// A failed copy is neither kept nor used: its pass is scored without it,
    /// the failure reaches the next evaluation, and a later pass makes a new
    /// copy.
    #[test]
    fn a_failed_copy_is_not_kept() {
        let _guard = mlx_test_guard();
        let _ = mlxcel_core::take_deferred_eval_error();
        let (n, k) = (1 << 21, 1 << 20);
        let one = mlxcel_core::full_f32(&[1], 1.0, dtype::FLOAT16);
        // 4 TiB, and 8 TiB in f32: no backend can allocate it.
        let huge = mlxcel_core::contiguous(&mlxcel_core::broadcast_to(&one, &[n, k]), false);
        let rows = UNWIDENED_ROWS + 1;
        let mir = MirHead::new(599, 600);

        let h = mlxcel_core::zeros(&[1, rows, k], dtype::FLOAT32);
        let logits = mir.product(&huge, &h);
        assert_eq!(mlxcel_core::array_shape(&logits), [1, rows, n]);
        assert!(mir.widened.get().is_none());
        assert!(mlxcel_core::take_deferred_eval_error().is_some());

        let weight = mlxcel_core::astype(&wave(600, 64, 0.37), dtype::FLOAT16);
        let h = mlxcel_core::reshape(&wave(rows, 64, 0.11), &[1, rows, 64]);
        let wide = mlxcel_core::transpose(&mlxcel_core::astype(&weight, dtype::FLOAT32));
        assert_close(&mir.product(&weight, &h), &mlxcel_core::matmul(&h, &wide));
        assert!(mir.widened.get().is_some());
        assert!(mlxcel_core::take_deferred_eval_error().is_none());
    }

    /// An adapter can be switched between any two passes. The scores are those
    /// of a head widened at load, and a narrow pass with the adapter on does
    /// not widen the weight for itself either.
    #[test]
    fn a_lora_switched_after_load_applies_to_every_pass() {
        let _guard = mlx_test_guard();
        let (n, k) = (2048, 1024);
        let weight = mlxcel_core::astype(&wave(n, k, 0.37), dtype::FLOAT16);
        mlxcel_core::eval(&weight);
        let scale = SharedLoraScale::new(0.0);
        let load = |dtype| {
            stage(HashMap::from([(
                "lm_head".to_string(),
                vec![PendingLoraTerm {
                    handle: scale.clone(),
                    base_scale: 0.5,
                    a_t: wave(k, 1, 0.21),
                    b_t: wave(1, n, 0.13),
                }],
            )]));
            let mut weights = WeightMap::new();
            weights.insert("lm_head.weight".into(), mlxcel_core::astype(&weight, dtype));
            UnifiedLinear::from_weights(&weights, "lm_head", 64, 4).expect("head")
        };
        let (head, reference) = (load(dtype::FLOAT16), load(dtype::FLOAT32));
        let mir = MirHead::new(n - 1, n as usize);
        let kernel = mlxcel_core::row_invariant::available();
        let mut base = None;
        for (rows, user) in [(8, 0.0), (8, 1.0), (17, 1.0), (17, 0.0), (8, 1.0), (8, 0.0)] {
            scale.set(user);
            let h = mlxcel_core::reshape(&wave(rows, k, 0.11), &[1, rows, k]);
            mlxcel_core::eval(&h);
            reset_peak_memory();
            let before = active_memory();
            let got = mir.score(&head, &h);
            mlxcel_core::eval(&got);
            let extra = peak_memory().saturating_sub(before);
            if kernel && rows <= UNWIDENED_ROWS {
                assert!(
                    extra < (n * k * 2) as u64,
                    "{extra} bytes, LoRA scale {user}"
                );
            }
            assert_close(&got, &reference.forward(&h));
            if rows == 8 {
                let off = base.get_or_insert_with(|| array_to_vec_f32(&got));
                assert_eq!(*off == array_to_vec_f32(&got), user == 0.0);
            }
        }
    }

    /// The loaded model holds one head weight: the checkpoint's own where the
    /// kernel reads it, else the f32 copy every pass needs.
    #[test]
    fn a_head_the_kernel_cannot_read_is_widened_in_place() {
        let _guard = mlx_test_guard();
        let half = |rows, cols| mlxcel_core::astype(&wave(rows, cols, 0.37), dtype::FLOAT16);
        let loaded = || {
            let mut model = tiny_mir_base(&[0], |weights| {
                let head = weights.get_mut("lm_head.weight").expect("an untied head");
                *head = mlxcel_core::astype(head, dtype::FLOAT16);
            });
            model.enable_mir_with(TINY_MASK, 80).expect("MIR decoding");
            let Some(UnifiedLinear::Regular(head)) = &model.lm_head else {
                panic!("a dense head");
            };
            mlxcel_core::array_dtype(&head.weight)
        };
        let widened = |k| {
            let mut head = Linear::new(half(600, k), None);
            widen_unless_scored_as_is(&mut head);
            mlxcel_core::array_dtype(&head.weight) == dtype::FLOAT32
        };
        let kernel = mlxcel_core::row_invariant::available();
        assert_eq!(loaded() == dtype::FLOAT16, kernel);
        assert_eq!(widened(64), !kernel);
        assert!(widened(62), "the kernel takes a multiple of 4 columns");
        let _cpu = DefaultDeviceGuard::cpu();
        assert_eq!(loaded(), dtype::FLOAT32);
        assert!(widened(64));
    }
}
