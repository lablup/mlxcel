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
// Adapted from the System One code shipped with the LiquidAI d1 checkpoints
// (LFM Open License v1.0) and mlx-vlm's d1_lfm3_vl/d1.py. See NOTICE.

//! Set packing and the set-attention mask.
//!
//! Ported from the `pack_set`, `state_length` and `set_masks` functions
//! shipped with the d1 checkpoints (also in mlx-vlm's `d1_lfm3_vl/d1.py`).
//! Questions are packed `set_size` at a time after their state, one unpadded
//! row per group: the prefix and the first suffix are tokenized as one
//! string, each further question appends `header + suffix`.
//!
//! Every token carries a group id: `-1` on the state and its markup, `1..N`
//! on question `k`. On full-attention layers a token sees the state and its
//! own question both ways, `(q < s) | (k < s) | (g[q] == g[k])`. Sliding and
//! convolution layers stay causal, as the checkpoint was trained.

use mlxcel_core::{MlxArray, UniquePtr};

use super::super::DecisionError;
use super::prompt::TokenEncoder;
use crate::models::lfm3::Lfm3LayerMasks;

/// One packed row: ids, the state length, each token's group and each
/// question's answer slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PackedRow {
    /// The row's token ids.
    pub(crate) ids: Vec<i32>,
    /// Tokens before the first question (`-1` group).
    pub(crate) state_len: usize,
    /// Group id per token: `-1` on the state, `1..N` on question `k`.
    pub(crate) groups: Vec<i32>,
    /// Answer slot of each question, as an absolute position in `ids`.
    pub(crate) slots: Vec<usize>,
}

impl PackedRow {
    /// The mask set for [`Lfm3Model::forward_hidden_with_layer_masks`]: the
    /// set mask on full-attention layers, and the layers' own causal
    /// behaviour on sliding and convolution layers.
    ///
    /// The published checkpoints are trained and served with set attention
    /// (the config refuses anything but `d1_attention: set`), so every packed
    /// row carries the set mask, as upstream's `set_masks` does. A row that
    /// holds a single question has one group, and the mask then lets every
    /// token see every other, which is upstream's "under `set` a row of one
    /// question is one segment" case.
    ///
    /// [`Lfm3Model::forward_hidden_with_layer_masks`]: crate::models::lfm3::Lfm3Model::forward_hidden_with_layer_masks
    pub(crate) fn layer_masks(&self) -> Lfm3LayerMasks {
        Lfm3LayerMasks {
            full: full_set_mask(self.state_len, &self.groups),
            sliding: None,
            conv: None,
        }
    }
}

fn encode(encoder: &dyn TokenEncoder, text: &str) -> Result<Vec<i32>, DecisionError> {
    Ok(encoder
        .encode_text(text)?
        .into_iter()
        .map(|id| id as i32)
        .collect())
}

/// Pack one state's questions. The first suffix is tokenized with the prefix
/// as one string, so one question is exactly its own prompt row; each further
/// suffix is appended after `header`, its own group.
pub(crate) fn pack_set(
    encoder: &dyn TokenEncoder,
    prefix: &str,
    suffixes: &[String],
    header: &str,
) -> Result<PackedRow, DecisionError> {
    let Some(first) = suffixes.first() else {
        return Err(DecisionError::Internal(
            "a question set cannot be empty".to_string(),
        ));
    };
    let mut ids = encode(encoder, &format!("{prefix}{first}"))?;
    let suffix_len = encoder.encode_text(first)?.len();
    if suffix_len == 0 || suffix_len > ids.len() {
        return Err(DecisionError::Internal(
            "the first question does not end the packed prefix on a token boundary".to_string(),
        ));
    }
    let state_len = ids.len() - suffix_len;
    if state_len == 0 {
        return Err(DecisionError::Internal(
            "the packed row has no state tokens".to_string(),
        ));
    }
    let mut groups = vec![-1; state_len];
    groups.extend(std::iter::repeat_n(1, ids.len() - state_len));
    let mut slots = vec![ids.len() - 1];
    for (index, suffix) in suffixes.iter().enumerate().skip(1) {
        let own = encode(encoder, &format!("{header}{suffix}"))?;
        ids.extend_from_slice(&own);
        groups.extend(std::iter::repeat_n((index + 1) as i32, own.len()));
        slots.push(ids.len() - 1);
    }
    Ok(PackedRow {
        ids,
        state_len,
        groups,
        slots,
    })
}

/// The additive set mask `(q < s) | (k < s) | (g[q] == g[k])`, `[1, 1, L, L]`
/// with `-inf` on disallowed positions.
///
/// The published checkpoints read set attention only, so this is always the
/// full-attention mask. With one group every pair is allowed; a question
/// still never reads another question.
pub(crate) fn full_set_mask(state_len: usize, groups: &[i32]) -> Option<UniquePtr<MlxArray>> {
    let length = groups.len();
    if length == 0 || state_len > length {
        return None;
    }
    let length = length as i32;
    let positions = mlxcel_core::arange_i32(0, length, 1);
    let query = mlxcel_core::reshape(&positions, &[length, 1]);
    let key = mlxcel_core::reshape(&positions, &[1, length]);
    let state = mlxcel_core::from_slice_i32(&[state_len as i32], &[1]);
    let state_query = mlxcel_core::less(&query, &state);
    let state_key = mlxcel_core::less(&key, &state);
    let group_query = mlxcel_core::from_slice_i32(groups, &[length, 1]);
    let group_key = mlxcel_core::from_slice_i32(groups, &[1, length]);
    let same_group = mlxcel_core::equal(&group_query, &group_key);
    let allowed = mlxcel_core::logical_or(
        &mlxcel_core::logical_or(&state_query, &state_key),
        &same_group,
    );
    let zero = mlxcel_core::zeros(&[length, length], mlxcel_core::dtype::FLOAT32);
    let blocked = mlxcel_core::full_f32(
        &[length, length],
        f32::NEG_INFINITY,
        mlxcel_core::dtype::FLOAT32,
    );
    let mask = mlxcel_core::where_cond(&allowed, &zero, &blocked);
    Some(mlxcel_core::reshape(&mask, &[1, 1, length, length]))
}

#[cfg(test)]
#[path = "pack_tests.rs"]
mod tests;
