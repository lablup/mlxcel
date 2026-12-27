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

//! The snapshot vocabulary and the forward request of a scheduler-owned
//! family (issue #3254, ADR 0010). The storage itself is in
//! [`super::layer_state`].

use super::SequenceId;
use crate::ffi::MlxArray;
use crate::generate::RowSelection;

/// Shape and geometry parameters needed to validate and trim a Qwen4-Exp
/// snapshot or checkpoint on the generic scheduler-owned path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4ExpSnapshotConfig {
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_block_topk: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_conv_kernel_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
}

/// How a family's per-layer state is named inside a
/// [`crate::generate::ModelStateSnapshot`]. The encodings predate scheduler
/// ownership, and stored snapshots must stay readable, so the generic
/// snapshot code writes whichever one the family already used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerStateEncoding {
    /// `layer{i}.{standard}.*` for a full layer and `layer{i}.{rotating}.*`
    /// for a sliding one, each with its own offset and ring scalars.
    Windowed {
        standard: &'static str,
        rotating: &'static str,
    },
    /// `layer{i}.{standard}.*` for a full layer and `layer{i}.{chunked}.*`
    /// for a chunked one, each with its own offset and chunk scalars.
    Chunked {
        standard: &'static str,
        chunked: &'static str,
    },
    /// `layer{i}.attention.{mode,keys,values}` for a full layer and
    /// `layer{i}.linear.{slot}` for a recurrent one; every offset is the
    /// snapshot's token length.
    Hybrid,
    /// `qwen4_exp` snapshot encoding: top-level `layers`, per-layer `kind`,
    /// `conv_state`/`state_cache`/`ple.{conv_state,contexts}` on linear layers,
    /// and `kv.*` + `qsa.{raw_keys,positions,block_keys}` on attention layers.
    Qwen4Exp(Qwen4ExpSnapshotConfig),
    /// Parameterized recurrent / SSM / convolution hybrid encoding:
    /// - `attention`: segment for `Full` KV (`"attention"` or `"attn"`), or
    ///   `None` for pure-recurrent families.
    /// - `attention_modes`: when `true`, attention layers serialize via
    ///   `hybrid_snapshot` (`{prefix}.{attention}.{mode,keys,values}` +
    ///   quantized sidecars); when `false`, plain FP16
    ///   `{prefix}.{attention}.{keys,values}`.
    /// - `rotating`: segment for `Sliding` rotating KV (`kv_snapshot` under
    ///   `{prefix}.{rotating}.*`).
    /// - `recurrent`: optional segment for `Recurrent` slots (`Some("mamba")`,
    ///   `Some("conv")`, `Some("recurrent")`, or `None` for `{prefix}.{slot}`).
    /// - `skip_empty_index`: when `true`, `Empty` layers are skipped when
    ///   numbering `layer{idx}` (Nemotron-H).
    RecurrentHybrid {
        attention: Option<&'static str>,
        attention_modes: bool,
        rotating: Option<&'static str>,
        recurrent: Option<&'static str>,
        skip_empty_index: bool,
    },
    /// Paired live-window FP16 KV and recurrent slots per layer (Inkling):
    /// `layer{i}.{keys,values,offset}` via `visible_state` /
    /// `restore_fp16_live_window`, plus `layer{i}.{slot}`.
    LiveWindowAndRecurrent,
}

/// The snapshot vocabulary of a scheduler-owned family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerStateSnapshotSpec {
    /// The [`crate::generate::ModelStateSnapshot`] family tag, which rejects
    /// a cross-family restore.
    pub family: &'static str,
    /// The family's name in error messages.
    pub label: &'static str,
    pub encoding: LayerStateEncoding,
}

/// One forward over scheduler-owned state.
///
/// `input_ids` is `[B, L]` with one row per entry of the `rows` argument of
/// [`crate::generate::LanguageModel::forward_layer_state`].
#[derive(Clone, Copy)]
pub struct LayerStateForward<'a> {
    pub input_ids: &'a MlxArray,
    /// Input embeddings that replace the token embedding (a multimodal
    /// prefill).
    pub input_embeddings: Option<&'a MlxArray>,
    pub mask: Option<&'a MlxArray>,
    /// Project only this position through the LM head (a prefill piece whose
    /// last real row is the one sampled). `None` returns every position.
    pub last_pos: Option<usize>,
    /// Per-row positions to project through the LM head on a multi-row
    /// prefill (`[B, 1, vocab]`, row `r` at `row_last_pos[r]`), so a padded
    /// cohort samples each row at its own last real token. A family reads it
    /// through [`Self::row_selection`]; from one that still returns every
    /// position, `Engine::prefill_cohort` selects the rows itself.
    pub row_last_pos: Option<&'a [usize]>,
    /// The scheduler's sequence ids of the rows, for per-sequence side state
    /// a model keys by id outside its layers (multimodal position tables).
    /// `None` is the id-less single-sequence run.
    pub seq_ids: Option<&'a [SequenceId]>,
}

impl<'a> LayerStateForward<'a> {
    /// A text forward of `input_ids` returning every position.
    pub const fn tokens(input_ids: &'a MlxArray) -> Self {
        Self {
            input_ids,
            input_embeddings: None,
            mask: None,
            last_pos: None,
            row_last_pos: None,
            seq_ids: None,
        }
    }

    #[must_use]
    pub const fn with_embeddings(mut self, input_embeddings: Option<&'a MlxArray>) -> Self {
        self.input_embeddings = input_embeddings;
        self
    }

    #[must_use]
    pub const fn with_mask(mut self, mask: Option<&'a MlxArray>) -> Self {
        self.mask = mask;
        self
    }

    #[must_use]
    pub const fn with_last_pos(mut self, last_pos: Option<usize>) -> Self {
        self.last_pos = last_pos;
        self
    }

    #[must_use]
    pub const fn with_row_last_pos(mut self, row_last_pos: Option<&'a [usize]>) -> Self {
        self.row_last_pos = row_last_pos;
        self
    }

    #[must_use]
    pub const fn with_seq_ids(mut self, seq_ids: Option<&'a [SequenceId]>) -> Self {
        self.seq_ids = seq_ids;
        self
    }

    /// The positions a forward over `rows` state rows projects:
    /// `row_last_pos` when it is set, else `last_pos`, else all of them. `Err`
    /// when `row_last_pos` does not hold one position per row.
    ///
    /// Used by: the multi-row `forward_layer_state` of Qwen 3.5 and Gemma 4.
    pub fn row_selection(&self, rows: usize) -> Result<RowSelection<'a>, String> {
        match self.row_last_pos {
            Some(positions) if positions.len() != rows => Err(format!(
                "{} last positions for a batch of {rows} rows",
                positions.len()
            )),
            Some(positions) => Ok(RowSelection::PerRow(positions)),
            None => Ok(self.last_pos.into()),
        }
    }

    /// The id of row `row`, when the scheduler named the rows.
    pub fn seq_id(&self, row: usize) -> Option<SequenceId> {
        self.seq_ids.and_then(|ids| ids.get(row).copied())
    }
}
