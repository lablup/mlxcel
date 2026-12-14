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

//! Memory of a song, whole or streamed, before anything is loaded.
//!
//! All three models stay loaded. They run one after another and each gives its
//! buffers back, so the peak is the weights plus the largest of the three
//! stages. A streamed song renders windows between tokens: the language model's
//! cache stays, as the sum assumes, and a window takes less than a long song.

use std::path::Path;

use anyhow::{Context, Result, bail};
use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::weights::{safetensors_bytes_where, weight_footprint_bytes};

use super::checkpoint::Checkpoint;
use super::dit::TextEncoderPrecision;
use super::stages::MAX_DURATION_SECONDS;
use crate::execution::config_fields::read_config;
use crate::execution::kv_arch::estimate_kv_arch_from_config;
use crate::execution::memory_estimate::{MemoryEstimate, PipelineParts, estimate_pipeline};
use crate::models::ace_music_loop;
use crate::musicgen::registry::MusicLoadOptions;

/// Measured on the 8-bit checkpoint: what decoding a song of any length takes
/// above the weights, and what the DiT takes for the shortest songs and for
/// each music token.
const DECODER_BYTES: u64 = 2_128 << 20;
const DIT_BYTES: u64 = 736 << 20;
const DIT_CODE_BYTES: u64 = 180 << 10;
/// Tokens ahead of the music at most: 4,096 characters of text with the
/// prompt around them, the plan and the score.
const TEXT_TOKENS: u64 = 4_200 + 1_024 + 8_192;
const CODES_PER_SECOND: f64 = 25.0;

pub(super) fn estimate(
    root: &Path,
    options: &MusicLoadOptions,
    seconds: Option<f64>,
) -> Result<MemoryEstimate> {
    let checkpoint = Checkpoint::open(root, options)?;
    let weights_bytes = weights(&checkpoint)?;
    let codes = (seconds.unwrap_or(MAX_DURATION_SECONDS) * CODES_PER_SECOND).ceil() as u64;
    let cache_tokens = (TEXT_TOKENS + codes).min(ace_music_loop::CONTEXT_POSITIONS as u64);
    let cache_bytes = caches(&checkpoint.lm, options.loop_depth, cache_tokens)?;
    Ok(estimate_pipeline(PipelineParts {
        weights_bytes,
        cache_bytes,
        cache_detail: format!("{cache_tokens} tokens"),
        cache_tokens,
        working_bytes: DECODER_BYTES.max(DIT_BYTES + codes * DIT_CODE_BYTES),
    }))
}

/// Bytes of the three models in memory, which differ from those on disk: the
/// text encoders take the language model's precision and the decoder is
/// halved.
fn weights(checkpoint: &Checkpoint) -> Result<u64> {
    let lm = weight_footprint_bytes(&checkpoint.lm)
        .context("cannot read the size of the language model")?
        .saturating_add(ace_music_loop::resident_bytes(&checkpoint.lm));
    let file = checkpoint.dit.join("weights.safetensors");
    let is_encoder =
        |name: &str| name.starts_with("prompt_encoder.") || name.starts_with("lyrics_encoder.");
    let part = |encoders: bool| {
        safetensors_bytes_where(&file, |name| is_encoder(name) == encoders)
            .context("cannot read the size of the DiT")
    };
    // Affine in groups of 64: the bits and a 16-bit scale and bias per group.
    let bits = match checkpoint.precision()? {
        TextEncoderPrecision::Bf16 => 32,
        TextEncoderPrecision::Bits8 => 17,
        TextEncoderPrecision::Bits4 => 9,
    };
    let decoder =
        safetensors_bytes_where(&checkpoint.decoder.join("weights.safetensors"), |_| true)
            .context("cannot read the size of the decoder")?;
    // A header can declare any shape, and a wrapped sum would seem to fit.
    Ok(lm
        .saturating_add(part(false)?)
        .saturating_add(part(true)?.saturating_mul(bits) / 32)
        .saturating_add(decoder / 2))
}

/// The language model's state after `tokens`, one cache per layer visit.
fn caches(lm: &Path, depth: Option<usize>, tokens: u64) -> Result<u64> {
    let Some(config) = read_config(lm) else {
        bail!("cannot read the language model's config.json");
    };
    let config = ace_music_loop::sizing_config_at_depth(lm, config, depth);
    estimate_kv_arch_from_config(&config, tokens, KVCacheMode::Fp16, 1)
        .map(|estimate| estimate.total_bytes)
        .context("cannot size the language model's caches")
}

#[cfg(test)]
#[path = "memory_tests.rs"]
mod tests;
