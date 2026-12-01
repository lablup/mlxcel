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
// Adapted from mlx-vlm's LFM3-Audio (`lfm3_audio/depth.py`), MIT project;
// see NOTICE.

//! The one sampler the LFM3-Audio slot loop uses for text tokens and speech
//! codebook codes: a repetition penalty applied even when greedy, `-inf`
//! suppression, greedy when temperature is zero (or unset without top-k), else
//! temperature/log-softmax, top-k, top-p, min-p and a categorical draw.

use super::depth::DepthDecoder;
use mlxcel_core::{MlxArray, UniquePtr};

/// Text sampling: greedy unless temperature or top-k is set.
#[derive(Debug, Clone, Default)]
pub struct TextSampling {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

/// The speech sampling the checkpoint's model card recommends.
#[derive(Debug, Clone, Copy)]
pub struct AudioSampling {
    pub temperature: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
}

impl Default for AudioSampling {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 128,
            repetition_penalty: 1.1,
            repetition_window: 4096,
        }
    }
}

fn full_like(x: &MlxArray, value: f32) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    mlxcel_core::full_f32(&shape, value, mlxcel_core::dtype::FLOAT32)
}

fn penalize(scores: UniquePtr<MlxArray>, history: &MlxArray, penalty: f32) -> UniquePtr<MlxArray> {
    let picked = mlxcel_core::take_along_axis(&scores, history, -1);
    let negative = mlxcel_core::less(&picked, &full_like(&picked, 0.0));
    let divided = mlxcel_core::divide(&picked, &full_like(&picked, penalty));
    let multiplied = mlxcel_core::multiply(&picked, &full_like(&picked, penalty));
    let penalized = mlxcel_core::where_cond(&negative, &multiplied, &divided);
    mlxcel_core::put_along_axis(&scores, history, &penalized, -1)
}

fn suppress(scores: UniquePtr<MlxArray>, ids: &[i32]) -> UniquePtr<MlxArray> {
    if ids.is_empty() {
        return scores;
    }
    let shape = mlxcel_core::array_shape(&scores);
    let mut index_shape = shape[..shape.len() - 1].to_vec();
    index_shape.push(ids.len() as i32);
    let index = mlxcel_core::from_slice_i32(ids, &[ids.len() as i32]);
    let index = mlxcel_core::broadcast_to(&index, &index_shape);
    let values =
        mlxcel_core::full_f32(&index_shape, f32::NEG_INFINITY, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::put_along_axis(&scores, &index, &values, -1)
}

fn apply_top_k(scores: UniquePtr<MlxArray>, top_k: usize, vocab: i32) -> UniquePtr<MlxArray> {
    if top_k == 0 || top_k as i32 >= vocab {
        return scores;
    }
    let k = top_k as i32;
    // `partition` places the `vocab - k`-th smallest value at that index; it is
    // the k-th largest score (ties included).
    let partitioned = mlxcel_core::partition(&scores, vocab - k, -1);
    let threshold = mlxcel_core::slice_last_dim(&partitioned, vocab - k, vocab - k + 1);
    let keep = mlxcel_core::greater_equal(&scores, &threshold);
    let neg_inf = full_like(&scores, f32::NEG_INFINITY);
    mlxcel_core::where_cond(&keep, &scores, &neg_inf)
}

fn apply_top_p(scores: UniquePtr<MlxArray>, top_p: f32, vocab: i32) -> UniquePtr<MlxArray> {
    if top_p >= 1.0 || top_p <= 0.0 {
        return scores;
    }
    let probs = mlxcel_core::softmax(&scores, -1);
    // Descending probabilities through a full-width top-k.
    let sorted = mlxcel_core::topk(&probs, vocab, -1);
    let cumulative = mlxcel_core::cumsum(&sorted, -1, false, true);
    // Number of entries strictly inside the nucleus, clamped to `[0, vocab-1]`.
    let below = mlxcel_core::less(&cumulative, &full_like(&cumulative, top_p));
    let count = mlxcel_core::sum_axis(
        &mlxcel_core::astype(&below, mlxcel_core::dtype::INT32),
        -1,
        true,
    );
    let limit = mlxcel_core::from_slice_i32(&[vocab - 1], &[1, 1]);
    let count = mlxcel_core::minimum(&count, &limit);
    let cutoff = mlxcel_core::take_along_axis(&sorted, &count, -1);
    let keep = mlxcel_core::greater_equal(&probs, &cutoff);
    let neg_inf = full_like(&scores, f32::NEG_INFINITY);
    mlxcel_core::where_cond(&keep, &scores, &neg_inf)
}

fn apply_min_p(scores: UniquePtr<MlxArray>, min_p: f32) -> UniquePtr<MlxArray> {
    if min_p <= 0.0 {
        return scores;
    }
    let probs = mlxcel_core::softmax(&scores, -1);
    let max = mlxcel_core::max_axis(&probs, -1, true);
    let threshold = mlxcel_core::multiply(&max, &full_like(&max, min_p));
    let keep = mlxcel_core::greater_equal(&probs, &threshold);
    let neg_inf = full_like(&scores, f32::NEG_INFINITY);
    mlxcel_core::where_cond(&keep, &scores, &neg_inf)
}

/// Sample ids from `logits [..., V]`. `history` is `[..., n]` and holds the ids
/// to penalize per row (the penalty applies even when greedy). `suppress` ids
/// are forced to `-inf`.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    logits: &MlxArray,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    history: Option<&MlxArray>,
    suppress_ids: &[i32],
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(logits);
    let vocab = *shape.last().expect("logits has at least one axis");
    let mut scores = mlxcel_core::astype(logits, mlxcel_core::dtype::FLOAT32);
    if let (Some(penalty), Some(history)) = (repetition_penalty, history)
        && (penalty - 1.0).abs() > f32::EPSILON
    {
        // `history` arrives as `[K, frames]` (speech) or `[n]` (text); broadcast
        // its last axis over the score prefix, matching the reference.
        let mut ids_shape = shape[..shape.len() - 1].to_vec();
        ids_shape.push(
            mlxcel_core::array_shape(history)
                .last()
                .copied()
                .unwrap_or(0),
        );
        let ids = mlxcel_core::broadcast_to(history, &ids_shape);
        scores = penalize(scores, &ids, penalty);
    }
    scores = suppress(scores, suppress_ids);

    let greedy = matches!(temperature, Some(t) if t == 0.0)
        || (temperature.is_none() && top_k.unwrap_or(0) == 0);
    if greedy {
        return mlxcel_core::argmax_last_axis(&scores);
    }
    if let Some(temperature) = temperature
        && temperature > 0.0
    {
        scores = mlxcel_core::divide(&scores, &full_like(&scores, temperature));
    }
    scores = mlxcel_core::log_softmax(&scores, -1);
    if let Some(k) = top_k {
        scores = apply_top_k(scores, k, vocab);
    }
    if let Some(p) = top_p {
        scores = apply_top_p(scores, p, vocab);
    }
    if let Some(p) = min_p {
        scores = apply_min_p(scores, p);
    }
    mlxcel_core::random_categorical(&scores, -1)
}

/// Read an int32 tensor into a host vector.
pub fn read_i32(array: &MlxArray) -> Vec<i32> {
    let array = mlxcel_core::astype(array, mlxcel_core::dtype::INT32);
    match mlxcel_core::try_array_to_raw_bytes(&array) {
        Ok(bytes) => bytes
            .chunks_exact(4)
            .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Err(_) => Vec::new(),
    }
}

/// A splitmix64-seeded Fisher-Yates order of `0..k`, derived per frame so the
/// default MaskGIT order differs frame to frame even without an explicit
/// schedule. The reference uses MLX's RNG; any order is valid when none is
/// supplied.
pub fn frame_order_for(seed: u64, frame: usize) -> [usize; 12] {
    let mut state = seed ^ (frame as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut order: [usize; 12] = std::array::from_fn(|i| i);
    for i in (1..12).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}

/// MaskGIT one frame: reveal `schedule[p]` codebooks per pass in `order`,
/// sampling all 12 each pass and keeping only the revealed window.
///
/// `logits_fn` receives the current codes and the revealed mask and returns
/// `[1, K, V]` logits; it is a separate closure so tests can script the reveal
/// order and logits without a depth decoder.
#[allow(clippy::too_many_arguments)]
pub fn sample_frame_with<F>(
    num_codebooks: usize,
    schedule: &[usize],
    audio: &AudioSampling,
    order: &[usize],
    history: Option<&MlxArray>,
    mut logits_fn: F,
) -> [i32; 12]
where
    F: FnMut(&[i32; 12], &[bool; 12]) -> UniquePtr<MlxArray>,
{
    assert_eq!(num_codebooks, 12, "LFM3-Audio frames hold 12 codebooks");
    assert_eq!(
        order.len(),
        num_codebooks,
        "MaskGIT order covers every codebook"
    );
    let mut codes = [0i32; 12];
    let mut revealed = [false; 12];
    let mut start = 0usize;
    for &size in schedule {
        let logits = logits_fn(&codes, &revealed);
        let sampled = sample(
            &logits,
            Some(audio.temperature),
            Some(audio.top_k),
            None,
            None,
            Some(audio.repetition_penalty),
            history,
            &[],
        );
        let sampled = read_i32(&sampled);
        let end = (start + size).min(num_codebooks);
        for &codebook in &order[start..end] {
            codes[codebook] = sampled.get(codebook).copied().unwrap_or(0);
            revealed[codebook] = true;
        }
        start += size;
    }
    codes
}

/// Build the `[1, 12]` revealed mask tensor (true = still hidden).
fn hidden_mask(revealed: &[bool; 12]) -> UniquePtr<MlxArray> {
    let values: Vec<i32> = revealed.iter().map(|&r| i32::from(!r)).collect();
    mlxcel_core::from_slice_i32(&values, &[1, 12])
}

fn codes_tensor(codes: &[i32; 12]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(codes, &[1, 12])
}

/// MaskGIT one frame through a depth decoder: `hidden [1, D]` -> codes.
#[allow(clippy::too_many_arguments)]
pub fn sample_frame(
    depth: &DepthDecoder,
    hidden: &MlxArray,
    schedule: &[usize],
    audio: &AudioSampling,
    order: &[usize],
    history: Option<&MlxArray>,
) -> [i32; 12] {
    sample_frame_with(12, schedule, audio, order, history, |codes, revealed| {
        let codes = codes_tensor(codes);
        let masked = hidden_mask(revealed);
        depth.forward(hidden, &codes, &masked)
    })
}

#[cfg(test)]
#[path = "sampler_tests.rs"]
mod sampler_tests;
