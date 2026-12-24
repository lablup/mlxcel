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

//! The exactness gate of the token-only speculative rounds (prompt lookup and
//! the full-model drafter).
//!
//! Those rounds normally run without a block-versus-chain probe. Qwen4-Exp is
//! the exception (#2880, #4426): it rewinds its own state, so a verify block
//! has to be byte-identical to the single-token chain for the same reason an
//! MTP block does, and the same gate decides it. On GPU generation 15+ the
//! probe fails under `qmv_wide` and passes once the gate switches it off for
//! the process. On CUDA the verify block and the rollback replay take the
//! chain-parity gated-delta route (#4228), so the probe decides there too.
//!
//! The CLI and the server ask through this module for both drafter kinds.

use std::path::Path;

use crate::LoadedModel;
use crate::server::SpeculativeDispatch;

/// What the token-only rounds ask a target before they draft for it.
pub trait TokenOnlyExactness {
    /// Whether a verify block of `width` rows may run on this target. `true`
    /// for every target the gate does not cover.
    fn token_only_block_allowed(&self, width: usize) -> bool;
}

impl TokenOnlyExactness for LoadedModel {
    fn token_only_block_allowed(&self, width: usize) -> bool {
        match self {
            LoadedModel::Qwen4ExpVLM(vlm) => vlm.text_model.mtp_exactness_allows(width),
            _ => true,
        }
    }
}

/// The verify-block width at which the gate declines token-only rounds of
/// `max_draft` proposals on `target`, or `None` when they may run.
///
/// The width asked is the widest a round can run: the current token plus
/// `max_draft` proposals. `max_draft` is `--prompt-lookup-max-draft` (the
/// server's `--draft-block-size`) for prompt lookup and `--draft-block-size`
/// for the full-model drafter, which proposes that many tokens (unlike MTP,
/// whose block size already counts the current token).
///
/// Used by: the CLI prompt-lookup and full-model gates, the server's
/// `with_speculative_dispatch` and [`full_model_drafter_to_load`].
pub fn token_only_declined_width<T: TokenOnlyExactness + ?Sized>(
    target: &T,
    max_draft: usize,
) -> Option<usize> {
    let width = max_draft.saturating_add(1);
    (!target.token_only_block_allowed(width)).then_some(width)
}

/// The CLI's refusal for a declined pairing: `drafter_flag` turned the
/// drafting on, `width_flag` sets the block width.
///
/// Used by: `mlxcel generate`, for `--prompt-lookup` and the full-model drafter.
pub fn token_only_refusal(drafter_flag: &str, width_flag: &str, width: usize) -> String {
    format!(
        "{drafter_flag} declined on Qwen4-Exp: a {width}-wide verify block is not \
         byte-identical to the single-token decode chain on this GPU, so temperature-0 \
         output would silently differ from classic decode. Lower {width_flag}, or set \
         MLXCEL_MTP_ALLOW_INEXACT=1 to run anyway and forfeit the byte-identity contract."
    )
}

/// The draft checkpoint the server worker has to load for `dispatch`: `None`
/// for every other dispatch, and for a full-model dispatch the gate declines
/// on `target`, which the scheduler then turns off.
///
/// Used by: the model worker's full-model drafter load.
pub(crate) fn full_model_drafter_to_load<'a, T: TokenOnlyExactness + ?Sized>(
    dispatch: &'a SpeculativeDispatch,
    target: &T,
) -> Option<&'a Path> {
    let path = dispatch.full_model_draft_path()?;
    let rounds = dispatch.token_only_rounds()?;
    token_only_declined_width(target, rounds.max_draft)
        .is_none()
        .then_some(path)
}
