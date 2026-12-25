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

//! Whether a prefill entry runs in chunks or in one pass (issue #4417).
//!
//! A one-pass prefill computes the whole context capacity at once, so its
//! attention scores are `[capacity, capacity]` for any prompt length. A chunked
//! prefill runs one graph of `chunk` tokens `ceil(prompt / chunk)` times
//! against the KV cache. [`Config::prefill_plan`] is the single decision: the
//! emitter, the loader and the artifact identity all read it.

use super::Config;

/// Tokens per prefill chunk. The measurements behind the value are in
/// `docs/benchmark_results/xla-chunked-prefill-gb10-2026-12-25.md`.
pub(crate) const DEFAULT_PREFILL_CHUNK: usize = 1024;

/// The prefill entries of a dense runtime bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillEntry {
    /// `prefill`: token ids in.
    Tokens,
    /// `prefill_embeddings`: hidden states and an attention bias in.
    Embeddings,
    /// `prefill_embeddings_deepstack`: the same plus per-layer visual residuals.
    DeepStack,
}

/// Why an entry computes its whole capacity in one pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OnePassReason {
    RecurrentState,
    LatentAttention,
    PackedExperts,
    DeepStack,
    AuthoritativeMask,
    Gemma3n,
    ShortCapacity,
}

impl OnePassReason {
    /// Every reason, in the order the crate README lists them.
    #[cfg(test)]
    pub(crate) const ALL: [Self; 7] = [
        Self::RecurrentState,
        Self::LatentAttention,
        Self::PackedExperts,
        Self::DeepStack,
        Self::AuthoritativeMask,
        Self::Gemma3n,
        Self::ShortCapacity,
    ];

    /// The reason as the crate README words it.
    pub(crate) fn describe(self) -> &'static str {
        match self {
            Self::RecurrentState => "recurrent-state and hybrid models",
            Self::LatentAttention => "multi-head latent attention (MLA)",
            Self::PackedExperts => "packed expert bank",
            Self::DeepStack => "DeepStack embeddings entry",
            Self::AuthoritativeMask => "caller-supplied bidirectional mask",
            Self::Gemma3n => "Gemma 3n",
            Self::ShortCapacity => "capacity within one chunk",
        }
    }
}

/// How a prefill entry processes its prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillPlan {
    /// `chunk` tokens per call against the KV cache.
    Chunked { chunk: usize },
    /// The whole capacity in one call.
    OnePass(OnePassReason),
}

impl PrefillPlan {
    /// The chunk length, `None` for a one-pass entry.
    #[must_use]
    pub(crate) fn chunk(self) -> Option<usize> {
        match self {
            Self::Chunked { chunk } => Some(chunk),
            Self::OnePass(_) => None,
        }
    }

    /// The plan as the artifact identity records it.
    #[must_use]
    pub(crate) fn identity(self) -> String {
        match self {
            Self::Chunked { chunk } => format!("chunked-{chunk}"),
            Self::OnePass(reason) => format!("one-pass: {}", reason.describe()),
        }
    }
}

/// Cache rows a chunk reads as its past: every whole chunk before the last one
/// of the capacity, which is the largest `start` a chunk call can have. The
/// score key axis is these rows followed by the chunk's own.
#[must_use]
pub(crate) fn past_rows(context_capacity: usize, chunk: usize) -> usize {
    (context_capacity.div_ceil(chunk) - 1) * chunk
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CHUNK_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Test support: build prefills with `chunk` tokens per chunk on this thread
/// (`None` restores the default), so a fixture of a few tokens crosses chunk
/// edges. A chunk at or above the capacity selects the one-pass graph.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn set_prefill_chunk_for_thread(chunk: Option<usize>) {
    assert_ne!(chunk, Some(0), "a prefill chunk holds at least one token");
    CHUNK_OVERRIDE.with(|value| value.set(chunk));
}

fn chunk_tokens() -> usize {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(chunk) = CHUNK_OVERRIDE.with(std::cell::Cell::get) {
        return chunk;
    }
    DEFAULT_PREFILL_CHUNK
}

impl Config {
    /// How `entry` runs for this config: the chunk length, or why it stays one
    /// pass.
    #[must_use]
    pub(crate) fn prefill_plan(&self, entry: PrefillEntry) -> PrefillPlan {
        let reason = if self.has_recurrent_state() {
            // The state advances through every row of the padded prompt.
            OnePassReason::RecurrentState
        } else if self.mla.is_some() {
            OnePassReason::LatentAttention
        } else if self.packed_expert_bank() {
            // Each graph call would dequantize the whole bank again.
            OnePassReason::PackedExperts
        } else if entry == PrefillEntry::DeepStack {
            OnePassReason::DeepStack
        } else if entry == PrefillEntry::Embeddings
            && self.embeddings_prefill_uses_authoritative_mask
        {
            // An image block attends forward, past the end of a chunk.
            OnePassReason::AuthoritativeMask
        } else {
            let chunk = chunk_tokens();
            if self.context_capacity > chunk {
                return PrefillPlan::Chunked { chunk };
            }
            OnePassReason::ShortCapacity
        };
        PrefillPlan::OnePass(reason)
    }
}

/// Refuse an embeddings attention bias that lets a prompt row attend a key
/// after its own chunk, whose K/V do not exist yet when the row is computed.
/// `bias` is the padded `[capacity, capacity]` additive bias.
///
/// # Errors
///
/// Names the first such query and key.
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
pub(crate) fn refuse_attention_past_chunk(
    bias: &[f32],
    context_capacity: usize,
    real_len: usize,
    chunk: usize,
) -> Result<(), String> {
    for (query, row) in bias
        .chunks_exact(context_capacity)
        .take(real_len)
        .enumerate()
    {
        let end = ((query / chunk + 1) * chunk).min(context_capacity);
        if let Some(offset) = row[end..].iter().position(|&value| value > -1e29) {
            return Err(format!(
                "the chunked OpenXLA embeddings prefill cannot apply an attention bias that \
                 attends forward past a chunk: position {query} attends position {}, and its \
                 {chunk}-token chunk ends at {end}",
                end + offset
            ));
        }
    }
    Ok(())
}
