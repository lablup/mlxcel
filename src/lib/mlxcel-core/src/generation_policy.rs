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

//! Shared decode-loop setup policy.
//!
//! These helpers keep pre-generation setup out of the decode loops (the
//! engine's raw-completion client, the speculative generators, the scheduler)
//! so they can focus on token flow rather than seed and EOS details.

use crate::ffi;
use crate::generate::SamplingConfig;
use crate::sampling_keyed::draws_from_key_sequence;

/// Restart MLX's global key sequence from the request's seed, whatever its
/// sampler reads. For a caller that owns the sequence: one generation at a
/// time, no other row drawing from it. Where rows share it, call
/// [`seed_key_sequence_if_read`].
///
/// Used by: the engine's raw-completion client, the CLI loops,
/// [`seed_key_sequence_if_read`]
pub fn seed_rng_if_needed(sampling: &SamplingConfig) {
    if let Some(seed) = sampling.seed {
        ffi::random_seed(seed);
    }
}

/// [`seed_rng_if_needed`] for a request that shares the global key sequence
/// with other rows: restart it only when this request draws from it
/// ([`draws_from_key_sequence`]). A greedy or a keyed request (#4135) reads
/// nothing from the sequence, so restarting it for one would only give the
/// unseeded rows beside it the same draws again (issue #4403).
///
/// Call it right before the request's first draw.
///
/// Used by: BatchScheduler (`begin_prefill`, `finish_prefill`), the B = 1
/// DFlash burst, the DFlash row window, `sampling::sample_seed_rows_alone`, the
/// B = 1 MTP session start, the row-by-row Gemma 4 MTP prefill
pub fn seed_key_sequence_if_read(sampling: &SamplingConfig) {
    if draws_from_key_sequence(sampling) {
        seed_rng_if_needed(sampling);
    }
}

/// Used by: the engine's raw-completion client, BatchScheduler
pub fn merged_eos_token_ids(model_eos: Vec<i32>, stop_token_ids: &[i32]) -> Vec<i32> {
    let mut eos_tokens = model_eos;
    for &id in stop_token_ids {
        if !eos_tokens.contains(&id) {
            eos_tokens.push(id);
        }
    }
    eos_tokens
}

/// Used by: the engine's raw-completion client, BatchScheduler
pub fn initial_token_history(prompt_tokens: &[i32], needs_history: bool) -> Vec<i32> {
    if needs_history {
        prompt_tokens.to_vec()
    } else {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{initial_token_history, merged_eos_token_ids, seed_rng_if_needed};
    use crate::generate::SamplingConfig;

    #[test]
    fn merged_eos_token_ids_appends_only_missing_stop_tokens() {
        let merged = merged_eos_token_ids(vec![1, 2], &[2, 3, 4]);
        assert_eq!(merged, vec![1, 2, 3, 4]);
    }

    #[test]
    fn initial_token_history_only_clones_when_needed() {
        assert_eq!(initial_token_history(&[10, 11], true), vec![10, 11]);
        assert!(initial_token_history(&[10, 11], false).is_empty());
    }

    #[test]
    fn seed_rng_if_needed_accepts_absent_seed() {
        seed_rng_if_needed(&SamplingConfig::default());
    }
}
