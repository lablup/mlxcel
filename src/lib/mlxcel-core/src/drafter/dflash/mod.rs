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

//! Qwen 3.5 DFlash drafter.
//!
//! ## What this module ports
//!
//! Rust port of upstream
//! https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/speculative/drafters/qwen3_dflash:
//!
//! - [`config::DFlashConfig`] — the dataclass + JSON loader (config.py).
//! - [`cache::DFlashKVCache`] — type alias for [`crate::layers::KVCache`]
//!   (the upstream `DFlashKVCache = KVCache` line at the bottom of
//!   dflash.py).
//! - [`attention::DFlashAttention`] — split-projection attention.
//! - [`layer::DFlashDecoderLayer`] — one drafter transformer block.
//! - [`mlp::DFlashMlp`] — SwiGLU MLP used by every decoder layer.
//! - [`model::DFlashDraftModel`] — assembled 5-layer drafter.
//! - [`drafter::DFlashDrafter`] — adapter implementing
//!   [`crate::drafter::Drafter`] for the boxed factory return.
//!
//! ## What is novel vs. the rest of mlxcel
//!
//! - **Split-projection attention.** `k_proj` and `v_proj` are applied
//!   separately to two inputs: the proposal sequence `x` and the context
//!   buffer `x_ctx`. The cache receives only the context K/V; the
//!   proposal K/V is concatenated onto the fetched tensors post-hoc and
//!   is NOT cached. This is what lets the drafter run a single masked
//!   forward over `block_size` proposal positions while still attending
//!   to the full context history.
//! - **Multi-layer hidden state input.** The drafter's per-step input is
//!   the concatenation of the target's hidden states at
//!   `target_layer_ids = [1, 8, 15, 22, 29]`, projected through `fc`
//!   from `5 * hidden_size` down to `hidden_size`. This pipeline is fed
//!   by the Qwen 3.5 target hooks that landed.
//! - **Mask-token block.** `block = [bonus, mask_id, mask_id, ...,
//!   mask_id]` of shape `[B, block_size]`. The drafter runs ONE forward
//!   and samples per position from `logits[:, 1 - block_size:]` —
//!   contrast with the MTP family which runs `K` small autoregressive
//!   forwards.
//!
//! ## Drafter trait wiring
//!
//! The boxed [`Drafter`](crate::drafter::Drafter) implementation is
//! constructed by the `Dflash` arm of
//! [`load_drafter`](crate::drafter::load_drafter). See the module
//! docstring on `crate::drafter` for the trait surface and method matrix.

pub mod attention;
pub mod cache;
/// Pipelined classic decode steps inside the B = 1 round loop (issue #3410).
mod classic_steps;
pub mod config;
pub mod drafter;
pub mod layer;
/// DSpark low-rank Markov token-transition head (issue #1339).
pub mod markov;
pub mod mlp;
pub mod model;
/// Muse Glimmer assistant drafter (issue #1343): five sliding-attention
/// layers under a bidirectional sliding mask, on the same round loop.
pub mod muse;
mod pairing;
/// A DSpark head over part of the vocabulary (issue #3944).
pub mod restricted;
/// DFlash speculative-decoding round-loop driver (sub-12). B=1 only; batched DFlash lives in [`round_loop_batched`].
pub mod round_loop;
/// DFlash speculative-decoding round-loop driver, B > 1 with continuous
/// batching and per-row GDN-aware rollback (sub-13).
pub mod round_loop_batched;
/// DFlash round loop over a window of rows with separate caches (issue #4260).
pub mod round_loop_rows;
/// Sampled acceptance for a deterministic draft (issue #3436).
pub mod sampled_verify;
/// The tensors of a DFlash drafter against its config (issues #3944 and #4048).
pub mod tensors;
/// Acceptance-aware verify width for the B = 1 round loop (issue #3410).
pub mod width_policy;

pub use attention::DFlashAttention;
pub use cache::DFlashKVCache;
pub use config::{
    DFLASH_DRAFT_ARCHITECTURE, DFlashConfig, DSPARK_DEFAULT_VERIFY_WIDTH,
    DSPARK_DRAFT_ARCHITECTURE, DSPARK_MAX_VERIFY_WIDTH, is_dflash_drafter_config,
    is_dflash_drafter_dir,
};
pub use drafter::DFlashDrafter;
pub use layer::DFlashDecoderLayer;
pub use markov::VanillaMarkovHead;
pub use mlp::DFlashMlp;
pub use model::DFlashDraftModel;
pub use muse::{
    MUSE_ASSISTANT_ARCHITECTURE, MUSE_ASSISTANT_MODEL_TYPE, MuseAssistantDrafter,
    is_muse_assistant_config, is_muse_assistant_dir, peek_muse_assistant_configured_block_size,
};
pub use round_loop::{
    DEFAULT_BLOCK_SIZE, DEFAULT_MASK_TOKEN_ID, DFlashGenerator, DFlashRunOutput, SpeculativeTarget,
};
pub use round_loop_batched::{DFlashBatchedGenerator, DFlashBatchedRunOutput};
pub use round_loop_rows::{
    DFlashRow, DFlashRowOutput, DFlashRowsGenerator, DFlashRowsSummary, RowSpeculativeTarget,
};

use crate::ffi::{self, MlxArray};

/// Materialize an integer argmax tensor into host token ids.
///
/// The read waits on `argmax`'s own completion event and enqueues no op
/// ([`ffi::array_evaluated_bytes`]), so a forward already queued behind it
/// on the same stream keeps running. A `contiguous()` copy (what
/// [`ffi::array_to_raw_bytes`] adds) would be ordered after that forward and
/// make the read wait for it, which turned the pipelined classic steps of
/// the MTP and DFlash round loops into synchronous decode (issue #3430). A
/// non-row-contiguous `argmax` still takes the copy.
///
/// Used by: `DFlashDrafter::draft_block`, `DFlashDrafter::draft_block_batched`,
/// `DFlashDraftModel::draft_block`, `DFlashGenerator::run`,
/// `MuseAssistantModel::draft_block`, `MuseAssistantDrafter::draft_block`,
/// the pipelined classic steps (`dflash::classic_steps`,
/// `speculative::mtp::classic_fallback`) and the engine verify round.
pub(crate) fn materialize_argmax_i32_vec(argmax: &MlxArray, expected_len: usize) -> Vec<i32> {
    let itemsize = ffi::array_itemsize(argmax);
    let bytes = ffi::array_evaluated_bytes(argmax)
        .unwrap_or_else(|err| panic!("reading an argmax back failed: {err}"));
    match itemsize {
        4 => bytes
            .chunks_exact(4)
            .take(expected_len)
            .map(|chunk| i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect(),
        8 => bytes
            .chunks_exact(8)
            .take(expected_len)
            .map(|chunk| {
                i64::from_ne_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]) as i32
            })
            .collect(),
        _ => {
            let flat = ffi::reshape(argmax, &[expected_len as i32]);
            let mut out = Vec::with_capacity(expected_len);
            for i in 0..expected_len {
                let cell = ffi::slice(&flat, &[i as i32], &[(i + 1) as i32]);
                let scalar = ffi::reshape(&cell, &[]);
                out.push(ffi::item_i32(&scalar));
            }
            out
        }
    }
}

#[cfg(test)]
#[path = "readback_tests.rs"]
mod readback_tests;
