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
// Adapted from mlx-vlm's LFM3-Audio (`lfm3_audio/processing_lfm3_audio.py`),
// MIT project; see NOTICE.

//! Speech placeholder expansion and embedding merge.
//!
//! Each `<|audio|>` in the rendered prompt becomes `ceil(frames / 8)` copies
//! and is filled with that clip's projected encoder rows; each `<|audio_out|>`
//! (prior speech given as codes) gets an end-of-speech frame appended and
//! expands to `frames + 1` copies filled with the codebook embeddings.

use mlxcel_core::layers::Embedding;
use mlxcel_core::{MlxArray, UniquePtr};

use super::config::Lfm3AudioConfig;
use super::depth::embed_frames;

/// Replace every `audio_token_id` with `counts[clip]` copies. The number of
/// placeholders and clips must match, and the error names both counts.
pub fn expand_audio(
    ids: &[i32],
    audio_token_id: i32,
    counts: &[usize],
) -> Result<Vec<i32>, String> {
    let placeholders = ids.iter().filter(|&&id| id == audio_token_id).count();
    if placeholders != counts.len() {
        return Err(format!(
            "LFM3-Audio speech placeholders `{audio_token_id}` ({placeholders}) and audio clips ({}) do not match",
            counts.len()
        ));
    }
    let mut next = counts.iter();
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        if id == audio_token_id {
            let count = *next.next().expect("placeholder count was validated");
            out.extend(std::iter::repeat_n(audio_token_id, count));
        } else {
            out.push(id);
        }
    }
    Ok(out)
}

/// Replace every `audio_out_token_id` with `counts[clip]` copies (prior speech
/// frames plus the appended end-of-speech frame).
pub fn expand_audio_out(
    ids: &[i32],
    audio_out_token_id: i32,
    counts: &[usize],
) -> Result<Vec<i32>, String> {
    expand_audio(ids, audio_out_token_id, counts)
}

/// Scatter `features` `[n, hidden]` onto the `token_id` rows of `embeddings`
/// `[1, L, hidden]`. A row-count mismatch names both counts.
pub fn merge_speech(
    embeddings: &MlxArray,
    input_ids: &MlxArray,
    features: Option<&MlxArray>,
    token_id: i32,
) -> Result<UniquePtr<MlxArray>, String> {
    let shape = mlxcel_core::array_shape(embeddings);
    let ids_shape = mlxcel_core::array_shape(input_ids);
    if ids_shape.len() != 2 || ids_shape[0] != 1 || shape[0] != 1 || shape[1] != ids_shape[1] {
        return Err(format!(
            "LFM3-Audio merge expects embeddings [1, L, H] over ids [1, L], got {shape:?} and {ids_shape:?}"
        ));
    }
    let ids = super::sampler::read_i32(input_ids);
    let positions: Vec<i32> = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == token_id)
        .map(|(i, _)| i as i32)
        .collect();
    let rows = features.map_or(0, |f| mlxcel_core::array_shape(f)[0]);
    if positions.len() != rows as usize {
        return Err(format!(
            "Speech placeholders {token_id} ({}) and features ({rows}) do not match",
            positions.len()
        ));
    }
    if positions.is_empty() {
        return Ok(mlxcel_core::copy(embeddings));
    }
    let features = features.expect("row count checked");
    let hidden = shape[2];
    let flat = mlxcel_core::reshape(embeddings, &[shape[1], hidden]);
    let index = mlxcel_core::from_slice_i32(&positions, &[positions.len() as i32, 1]);
    let index = mlxcel_core::broadcast_to(&index, &[positions.len() as i32, hidden]);
    let merged = mlxcel_core::put_along_axis(&flat, &index, features, 0);
    Ok(mlxcel_core::reshape(&merged, &shape))
}

/// Append an end-of-speech frame to a `[frames, 12]` prior-speech code array.
pub fn append_eos_frame(
    codes: &MlxArray,
    eos_code: i32,
    codebooks: usize,
) -> Result<UniquePtr<MlxArray>, String> {
    let shape = mlxcel_core::array_shape(codes);
    if shape.len() != 2 || shape[1] as usize != codebooks {
        return Err(format!(
            "LFM3-Audio prior speech codes must be [frames, {codebooks}], got {shape:?}"
        ));
    }
    let eos = mlxcel_core::from_slice_i32(&vec![eos_code; codebooks], &[1, codebooks as i32]);
    Ok(mlxcel_core::concatenate(codes, &eos, 0))
}

/// Embeddings for a run of speech frames, `[frames, hidden]`.
pub fn code_embeddings(
    table: &Embedding,
    _config: &Lfm3AudioConfig,
    codes: &MlxArray,
) -> UniquePtr<MlxArray> {
    embed_frames(table, codes)
}

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod prompt_tests;
