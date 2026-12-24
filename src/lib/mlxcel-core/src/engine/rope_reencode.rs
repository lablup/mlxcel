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

//! Re-encoding a sequence whose decode grows past its model's RoPE table
//! threshold (#4381).
//!
//! LongRoPE rotates a sequence of up to `original_max_position_embeddings`
//! positions with one frequency table and a longer one with another
//! ([`LanguageModel::rope_table_threshold`]). Keys rotated with the first
//! table are not valid input for a query rotated with the second, so a decode
//! that only switched the table for its new tokens broke down within a few
//! words. The sequence is encoded again instead, once, with the second table:
//! right before the forward that would append position `threshold`, the driver
//! empties the KV state and prefills the same tokens under a
//! [`crate::prefill_span`] one longer than the threshold.
//!
//! Every driver keeps one invariant, which needs no per-sequence flag: a
//! sequence holding up to `threshold` positions was encoded with the first
//! table and a longer one entirely with the second. That is also what the
//! prompt cache's regime tag ([`LanguageModel::rope_table_regime`]) says about
//! an entry of that length.
//!
//! A forward that appends several positions (a speculative verify block) must
//! not cross the threshold; [`Engine::tokens_before_rope_reencode`] is the cap.

use std::ops::Range;

use super::{Engine, EngineError};
use crate::cache::SequenceId;
use crate::generate::LanguageModel;

impl<M: LanguageModel> Engine<M> {
    /// The positions `id` must encode again before its next append: its live
    /// window when it holds exactly the model's RoPE threshold, `None`
    /// otherwise. The range starts above zero only after a context shift
    /// dropped the front of the window; positions keep their numbers.
    ///
    /// `uncommitted` appends of pipelined steps count as held, so callers ask
    /// with none in flight.
    pub fn rope_reencode_due(&self, id: SequenceId) -> Option<Range<usize>> {
        let threshold = self.model.rope_table_threshold()?;
        let cache = self.pool.get(id)?.caches.first()?;
        let held = usize::try_from(cache.offset).ok()?;
        (held == threshold && held > 0).then(|| cache.live_start.max(0) as usize..held)
    }

    /// How many tokens one forward may append to `id` before a re-encode is
    /// due. `None` when no threshold lies ahead.
    pub fn tokens_before_rope_reencode(&self, id: SequenceId) -> Option<usize> {
        let threshold = self.model.rope_table_threshold()?;
        let held = usize::try_from(self.pool.get(id)?.caches.first()?.offset).ok()?;
        threshold.checked_sub(held)
    }

    /// Empty `id`'s KV state so the caller can prefill `live` (the range
    /// [`Self::rope_reencode_due`] returned) again. The sequence keeps its id,
    /// its cache modes and its storage backend, and the next append lands at
    /// `live.start`. A pool-backed sequence only drops its references, so
    /// blocks it shares with the prompt cache keep their contents.
    pub fn begin_rope_reencode(
        &mut self,
        id: SequenceId,
        live: &Range<usize>,
    ) -> Result<(), EngineError> {
        let caches = self
            .pool
            .get_caches_mut(id)
            .ok_or(EngineError::MissingSequence(id))?;
        for (layer, cache) in caches.iter_mut().enumerate() {
            cache.trim(cache.offset);
            if cache.offset != live.start as i32 {
                return Err(EngineError::Trim(format!(
                    "RoPE re-encode, sequence {id}, layer {layer}: {} positions left, expected {}",
                    cache.offset, live.start
                )));
            }
        }
        Ok(())
    }
}
