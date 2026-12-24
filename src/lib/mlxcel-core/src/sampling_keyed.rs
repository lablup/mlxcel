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

//! Seed-and-position keyed Gumbel noise (issue #4135).
//!
//! An unkeyed stochastic draw takes its randomness from MLX's process-global
//! key sequence: the scheduler reseeds it before a seeded row's first token
//! (#347), and the batch-wide Gumbel-max kernel (#900) consumes one key per
//! step for the whole batch. A seeded row's continuation then depends on
//! which rows share its steps and on how many draft tokens a speculative
//! round proposed, even when its logits are identical.
//!
//! A keyed draw instead adds Gumbel noise that is a pure function of
//! `(request seed, absolute token position, token id)`:
//!
//! - [`KeyedDraw::key_words`] mixes the seed and the position on the host into
//!   one 64-bit Threefry key. For a fixed seed the mix is a bijection of the
//!   position, so two positions of one request never share noise.
//! - [`keyed_gumbel_tokens`] draws the row's uint32 words from that key with
//!   the token id as the counter ([`ffi::random_bits_row_keys`], one key per
//!   row, so a row's words do not depend on the other rows of the call), maps
//!   them to the open interval `(0, 1)`, and takes
//!   `argmax(logits / T - log(-log(u)))`: an exact Gumbel-max sample of
//!   `softmax(logits / T)`.
//!
//! Every step of that is elementwise per row or a per-row reduction, so a row
//! draws the same token alone, inside any batch, at any prefill chunking and
//! in a speculative verify block, as long as its logits are the same. Batched
//! logits still differ from B = 1 without batch-invariant kernels
//! (`docs/CONTINUOUS_BATCHING.md`), so the guarantee holds up to logit
//! numerics.
//!
//! The draw is built from MLX ops only (the Threefry primitive every backend
//! implements plus elementwise math), so it needs no per-backend kernel. It
//! applies only to rows that carry a seed and no truncation filter
//! ([`keyed_draw_eligible`]); every other row keeps the RNG path it had.

use crate::dtype;
use crate::ffi::{self, MlxArray};
use crate::generate::SamplingConfig;
use crate::sampling::FusedSampleParams;
use cxx::UniquePtr;

/// The key of one keyed draw: the request seed and the absolute position of
/// the token being drawn (prompt length plus generated index).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyedDraw {
    /// The request's sampling seed.
    pub seed: u64,
    /// The absolute position of the drawn token in its sequence.
    pub position: u64,
}

impl KeyedDraw {
    /// The keyed draw for a row sampled under `config` at `position`, or
    /// `None` when the row keeps the unkeyed RNG path (no seed, greedy, a
    /// truncation filter, or a sampler that replaces the draw).
    #[must_use]
    pub fn for_row(config: &SamplingConfig, position: usize) -> Option<Self> {
        let seed = config.seed?;
        keyed_draw_eligible(config).then_some(Self {
            seed,
            position: position as u64,
        })
    }

    /// The two uint32 words of this draw's Threefry key.
    ///
    /// `splitmix64(splitmix64(seed) ^ position)`: the outer finalizer is a
    /// bijection, so for one seed every position gets its own key, and the
    /// inner one keeps adjacent seeds from sharing keys at shifted positions.
    #[must_use]
    pub fn key_words(self) -> [u32; 2] {
        let mixed = splitmix64(splitmix64(self.seed) ^ self.position);
        [(mixed >> 32) as u32, mixed as u32]
    }
}

/// The splitmix64 finalizer (a bijection on `u64`).
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Whether a row sampled under `config` draws keyed noise once it carries a
/// seed: a stochastic draw with no truncation filter and no sampler that
/// replaces or gates the draw.
///
/// "No filter" mirrors the fused sampler's own test for its Gumbel-max path
/// (`top_k <= 0`, `top_p` and `min_p` outside `(0, 1)`), and the history-free
/// row filters (top-n-sigma, p-less, typical-p), XTC, mirostat and the
/// extended chain (dynamic temperature, `min_keep`, adaptive-p) are all out.
/// A `top_k` at or above the vocabulary also samples the full row, but the
/// config does not know the vocabulary, so such a row stays unkeyed.
/// Token bias, the history penalties and a grammar mask are deterministic
/// logit edits made before the draw, so they stay in.
///
/// Used by: [`KeyedDraw::for_row`]
#[must_use]
pub fn keyed_draw_eligible(config: &SamplingConfig) -> bool {
    config.xtc_probability <= 0.0
        && config.effective_mirostat() == 0
        && !config.needs_extended_chain()
        && params_unfiltered(&FusedSampleParams::from_config(config))
}

/// Whether a row sampled under `config` draws from MLX's global key sequence:
/// a stochastic sampler outside the keyed scope ([`keyed_draw_eligible`]) or
/// without a seed. A greedy sampler (temperature 0 or `top_k` 1) draws nothing,
/// except the random number that gates XTC. Mirostat replaces the whole chain,
/// XTC and `top_k` included, so only its temperature counts.
///
/// A seeded row for which this holds repeats only when the sequence is
/// restarted from its seed before the draw (issue #4356).
///
/// Used by: `sampled_verify::sample_window_token`,
/// [`crate::sampling::sample_seed_rows_alone`], the B = 1 MTP session start and
/// the row-by-row Gemma 4 MTP prefill (#4377)
#[must_use]
pub fn draws_from_key_sequence(config: &SamplingConfig) -> bool {
    KeyedDraw::for_row(config, 0).is_none()
        && if config.effective_mirostat() != 0 {
            config.temperature > 0.0
        } else {
            !config.is_greedy_path() || config.xtc_probability > 0.0
        }
}

/// Whether `params` describe a stochastic draw with no truncation filter.
///
/// Used by: [`keyed_draw_eligible`], [`keyed_batch_tokens`]
#[must_use]
pub fn params_unfiltered(params: &FusedSampleParams) -> bool {
    params.temperature.is_finite()
        && params.temperature > 0.0
        && params.top_k <= 0
        && !(params.top_p > 0.0 && params.top_p < 1.0)
        && !(params.min_p > 0.0 && params.min_p < 1.0)
        && params.top_n_sigma <= 0.0
        && !params.p_less
        && params.typical_p >= 1.0
}

/// Keyed Gumbel-max tokens `[B]` (uint32) for `logits` `[B, vocab]` at
/// `temperature`, row `r` drawn with key `keys[r]` (`[B, 2]` uint32).
///
/// The uniform is the top 23 bits of the row's word plus a half step, the
/// open-interval mapping the fused kernels use, so `log(-log(u))` is finite.
pub fn keyed_gumbel_tokens(
    logits: &MlxArray,
    temperature: f32,
    keys: &MlxArray,
) -> UniquePtr<MlxArray> {
    let vocab = ffi::array_shape(logits).last().copied().unwrap_or(0);
    let bits = ffi::random_bits_row_keys(keys, vocab);
    let shift = ffi::from_slice_u32(&[9], &[1]);
    let mantissa = ffi::astype(&ffi::right_shift(&bits, &shift), dtype::FLOAT32);
    let half = ffi::from_slice_f32(&[0.5], &[1]);
    let step = ffi::from_slice_f32(&[1.0 / 8_388_608.0], &[1]);
    let uniform = ffi::multiply(&ffi::add(&mantissa, &half), &step);
    // -log(-log(u)) is the Gumbel noise; adding it is subtracting log(-log(u)).
    let log_neg_log = ffi::log(&ffi::negative(&ffi::log(&uniform)));
    let temp = ffi::from_slice_f32(&[temperature], &[1]);
    let scaled = ffi::divide(&ffi::astype(logits, dtype::FLOAT32), &temp);
    ffi::argmax(&ffi::subtract(&scaled, &log_neg_log), -1, false)
}

/// The `[1, 2]` key array of one keyed draw, built on the host.
///
/// Used by: the per-row chain (`sampling::sample_token_optimized_core_full`)
pub(crate) fn single_key(draw: KeyedDraw) -> UniquePtr<MlxArray> {
    ffi::from_slice_u32(&draw.key_words(), &[1, 2])
}

/// Keyed target tokens of a speculative verify block (#4154).
///
/// `logits` is `[B, K, vocab]`, the verify logits after any token bias. Row
/// `r`, position `k` is the keyed draw at absolute position
/// `base_positions[r] + k`, the position plain decode samples that token at,
/// so a walk that accepts while the draft equals the draw emits exactly the
/// tokens plain keyed decode emits after the same prefix, for any draft
/// count and batch. Every draw is one row of one [`keyed_gumbel_tokens`]
/// call, built from host keys and read back with one evaluation.
///
/// Returns `None` when `sampler` is outside the keyed scope (no seed, greedy,
/// a truncation filter, or a sampler that replaces the draw), and the caller
/// keeps its argmax; such a block consumes nothing from the global key
/// sequence either way.
///
/// Used by: the MTP verify forwards in the root crate
/// (`Gemma4MtpTargetAdapter::verify_tokens`, which every `*_mtp_target`
/// linear verify calls, and the batched Gemma 4 MTP verify)
#[must_use]
pub fn keyed_block_tokens(
    logits: &MlxArray,
    sampler: &SamplingConfig,
    base_positions: &[usize],
) -> Option<Vec<Vec<i32>>> {
    KeyedDraw::for_row(sampler, 0)?;
    let shape = ffi::array_shape(logits);
    let (rows, width, vocab) = match shape.as_slice() {
        &[rows, width, vocab] => (rows.max(0) as usize, width.max(0) as usize, vocab),
        _ => panic!("keyed_block_tokens expects [B, K, vocab] logits, got {shape:?}"),
    };
    assert_eq!(
        base_positions.len(),
        rows,
        "keyed_block_tokens needs one base position per row"
    );
    if width == 0 {
        return Some(vec![Vec::new(); rows]);
    }
    let mut words = Vec::with_capacity(rows * width * 2);
    for &base in base_positions {
        for k in 0..width {
            let draw = KeyedDraw::for_row(sampler, base + k)?;
            words.extend_from_slice(&draw.key_words());
        }
    }
    let flat_rows = (rows * width) as i32;
    let keys = ffi::from_slice_u32(&words, &[flat_rows, 2]);
    let flat = ffi::reshape(logits, &[flat_rows, vocab]);
    let tokens = ffi::astype(
        &keyed_gumbel_tokens(&flat, sampler.temperature, &keys),
        dtype::INT32,
    );
    ffi::eval(&tokens);
    let flat = crate::drafter::dflash::materialize_argmax_i32_vec(&tokens, rows * width);
    Some(flat.chunks(width).map(<[i32]>::to_vec).collect())
}

/// Whether every row of a fused step draws keyed noise, so
/// [`keyed_batch_tokens`] never builds the unkeyed draw and the step needs no
/// key from the global sequence.
///
/// Used by: [`keyed_batch_tokens`], `SampleKeyScope::enter` (decode graphs)
pub(crate) fn every_row_keyed(params: &FusedSampleParams, keyed: &[Option<KeyedDraw>]) -> bool {
    params_unfiltered(params) && !keyed.is_empty() && keyed.iter().all(Option::is_some)
}

/// Tokens `[B]` for a fused batch in which some rows draw keyed noise.
///
/// `keyed[r]` is row `r`'s keyed draw, `None` for a row that keeps the
/// unkeyed draw `unkeyed` builds. Rows past `keyed.len()` are pad rows whose
/// tokens the caller drops. With no keyed row this is `unkeyed()` and adds no
/// graph node; with every row keyed `unkeyed` is never built, so the batch
/// consumes no key from the global sequence; a mixed batch selects per row
/// between the two. The keys and the mask go through the step-input buffer,
/// so a decode-graph step replays with the next position's keys.
///
/// Used by: [`crate::sampling::batched_fused_sample_tokens`]
pub(crate) fn keyed_batch_tokens(
    logits: &MlxArray,
    params: &FusedSampleParams,
    keyed: &[Option<KeyedDraw>],
    unkeyed: impl FnOnce() -> UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    if !params_unfiltered(params) || keyed.iter().all(Option::is_none) {
        return unkeyed();
    }
    let rows = ffi::array_shape(logits)
        .first()
        .copied()
        .unwrap_or(0)
        .max(0) as usize;
    let mut words = vec![0i32; rows * 2];
    for (r, draw) in keyed.iter().take(rows).enumerate() {
        if let Some(draw) = draw {
            let [hi, lo] = draw.key_words();
            words[2 * r] = hi as i32;
            words[2 * r + 1] = lo as i32;
        }
    }
    let staged = crate::step_inputs::stage_i32(&words, &[rows as i32, 2]);
    let keys = ffi::view(&staged, dtype::UINT32);
    let drawn = keyed_gumbel_tokens(logits, params.temperature, &keys);
    if every_row_keyed(params, keyed) {
        return drawn;
    }
    let mask: Vec<i32> = (0..rows)
        .map(|r| i32::from(keyed.get(r).is_some_and(Option::is_some)))
        .collect();
    let mask = crate::step_inputs::stage_i32(&mask, &[rows as i32]);
    let zero = ffi::from_slice_i32(&[0], &[1]);
    let use_keyed = ffi::not_equal(&mask, &zero);
    ffi::where_cond(&use_keyed, &drawn, &unkeyed())
}

#[cfg(test)]
#[path = "sampling_keyed_tests.rs"]
mod tests;
