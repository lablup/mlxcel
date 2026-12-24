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

//! Qwen4-Exp hashed n-gram "PLE" embedding (`Qwen4ExpNGramEmbedding`,
//! `Qwen4ExpPLELayer`).
//!
//! Each token looks up `(ngram_size - 1) * heads_per_ngram` rows of one
//! large table: for every n-gram order `n` ending at the token, the previous
//! tokens are hashed with per-layer odd multipliers and reduced modulo one
//! prime per head. The context never crosses an EOS token. The hash runs on
//! the host, as it does upstream, because the table is kept in
//! checkpoint-sized row shards and each id has to be routed to its shard.

use mlxcel_core::layers::{UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{silu, splitmix64};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};

use super::config::ResolvedQwen4ExpConfig;
use super::norm::ZeroCenteredRmsNorm;
use super::ple_storage::{PleRowStore, open_external_table};
use super::rollback::{PleBlockCapture, RollbackParts};
use super::shapes;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const LAYER_SEED_PRIME: u64 = 10007;

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3;
    while divisor <= value / divisor {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// The first prime strictly greater than `value`, or `None` past `limit`.
fn next_prime_within(value: u64, limit: u64) -> Option<u64> {
    let mut candidate = value.checked_add(1)?;
    while candidate <= limit {
        if is_prime(candidate) {
            return Some(candidate);
        }
        candidate = candidate.checked_add(1)?;
    }
    None
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NgramHasher {
    pub(crate) ngram_size: usize,
    pub(crate) heads_per_ngram: usize,
    pub(crate) eos_token_id: i64,
    pub(crate) multipliers: Vec<i64>,
    pub(crate) head_vocab_sizes: Vec<i64>,
    pub(crate) head_offsets: Vec<i64>,
    /// Table rows: the summed head vocabularies rounded up to
    /// `make_ngram_vocab_size_divisible_by`.
    pub(crate) padded_vocab_size: u64,
}

impl NgramHasher {
    /// `table_rows` is the size of the n-gram table the checkpoint stores.
    /// Every head vocabulary is a row range of it, so the prime search stops
    /// as soon as the heads can no longer fit: the search is otherwise driven
    /// by config values alone.
    pub(crate) fn new(
        config: &ResolvedQwen4ExpConfig,
        ple_layer_index: usize,
        table_rows: u64,
    ) -> Result<Self, String> {
        let raw = &config.raw;
        let eos_token_id = config
            .eos_token_id
            .ok_or_else(|| "Qwen4-Exp PLE needs eos_token_id".to_string())?;
        let ngram_heads = config.ngram_heads();
        let too_large = || {
            format!(
                "Qwen4-Exp PLE layer {ple_layer_index}: ngram_vocab_size_base {} with {ngram_heads} \
                 n-gram heads per layer derives a table larger than the {table_rows} rows the \
                 checkpoint stores",
                raw.ngram_vocab_size_base
            )
        };

        let first_head = ple_layer_index
            .checked_mul(ngram_heads)
            .ok_or_else(too_large)?;
        let mut head_vocab_sizes = Vec::new();
        let mut head_offsets = Vec::new();
        let mut total: u64 = 0;
        let mut prime = raw.ngram_vocab_size_base - 1;
        for global_head in 0..first_head + ngram_heads {
            prime = next_prime_within(prime, table_rows).ok_or_else(too_large)?;
            if global_head < first_head {
                continue;
            }
            head_vocab_sizes.push(prime as i64);
            head_offsets.push(total as i64);
            total = total
                .checked_add(prime)
                .filter(|&total| total <= table_rows)
                .ok_or_else(too_large)?;
        }
        let divisor = raw.make_ngram_vocab_size_divisible_by;
        let padded_vocab_size = total
            .div_ceil(divisor)
            .checked_mul(divisor)
            .ok_or_else(too_large)?;

        let multiplier_max = (i64::MAX as u64) / (raw.vocab_size as u64).max(1);
        let half_bound = (multiplier_max / 2).max(1);
        let base_seed = raw
            .seed
            .wrapping_add(LAYER_SEED_PRIME.wrapping_mul(ple_layer_index as u64));
        let multipliers = (0..raw.ngram_size as u64)
            .map(|index| {
                let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index + 1));
                (2 * (splitmix64(value) % half_bound) + 1) as i64
            })
            .collect();

        Ok(Self {
            ngram_size: raw.ngram_size,
            heads_per_ngram: raw.heads_per_ngram,
            eos_token_id,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            padded_vocab_size,
        })
    }

    pub(crate) fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    pub(crate) fn ngram_heads(&self) -> usize {
        self.context_len() * self.heads_per_ngram
    }

    pub(crate) fn initial_context(&self) -> Vec<i64> {
        vec![self.eos_token_id; self.context_len()]
    }

    /// Table ids `[tokens.len() * ngram_heads]` for `tokens` following
    /// `context`, and the context to carry into the next call.
    ///
    /// A token sees the previous `s` tokens only when no EOS sits between
    /// them; the EOS itself still belongs to the segment it closes.
    pub(crate) fn ids(&self, context: &[i64], tokens: &[i64]) -> (Vec<i64>, Vec<i64>) {
        let history: Vec<i64> = context.iter().chain(tokens).copied().collect();
        let mut previous_eos = Vec::with_capacity(history.len());
        let mut last_eos: i64 = -1;
        for (position, &token) in history.iter().enumerate() {
            previous_eos.push(last_eos);
            if token == self.eos_token_id {
                last_eos = position as i64;
            }
        }

        let mut ids = Vec::with_capacity(tokens.len() * self.ngram_heads());
        for position in context.len()..history.len() {
            let position_in_segment = position as i64 - (previous_eos[position] + 1);
            let shifted = |shift: usize| {
                if position_in_segment >= shift as i64 {
                    history[position - shift]
                } else {
                    self.eos_token_id
                }
            };
            for order in 2..=self.ngram_size {
                let mut mixed = shifted(0).wrapping_mul(self.multipliers[0]);
                for (offset, multiplier) in self.multipliers.iter().enumerate().take(order).skip(1)
                {
                    mixed ^= shifted(offset).wrapping_mul(*multiplier);
                }
                let first_head = (order - 2) * self.heads_per_ngram;
                for head in first_head..first_head + self.heads_per_ngram {
                    ids.push(
                        mixed.rem_euclid(self.head_vocab_sizes[head]) + self.head_offsets[head],
                    );
                }
            }
        }
        let keep = history.len() - self.context_len();
        (ids, history[keep..].to_vec())
    }
}

/// The n-gram table, kept as the checkpoint stores it: equal row shards
/// (`shards.{i}`, Hugging Face and mlx-vlm) or one table per n-gram head
/// (`{h}`, ml-explore/mlx-lm#2140). Both are consecutive row ranges of the
/// same logical table, so one lookup serves them.
pub(crate) struct ShardedEmbedding {
    shards: Vec<UnifiedEmbedding>,
    /// Row offset of each part, plus the total row count.
    offsets: Vec<i64>,
    row_width: i32,
    /// Per-tensor scale multiplied into every looked-up row: the
    /// `weight_scale` of an FP8 table requantized from its unscaled values
    /// (issue #3768, [`super::fp8::ngram_row_scale`]). `None` when the scale
    /// was folded into the stored rows or is 1.
    row_scale: Option<f32>,
}

impl ShardedEmbedding {
    /// Whether the checkpoint stores one table per n-gram head under
    /// `prefix` rather than `shards.{i}` row shards.
    pub(crate) fn is_per_head(weights: &WeightMap, prefix: &str) -> bool {
        weights.contains_key(&format!("{prefix}.0.weight"))
            && !weights.contains_key(&format!("{prefix}.shards.0.weight"))
    }

    fn part_rows(weights: &WeightMap, part: &str) -> Result<u64, String> {
        let key = format!("{part}.weight");
        let weight = weights
            .get(&key)
            .ok_or_else(|| format!("Qwen4-Exp checkpoint is missing {key}"))?;
        let shape = mlxcel_core::array_shape(weight);
        if shape.len() != 2 {
            return Err(format!("{key} has shape {shape:?}, expected a 2-D table"));
        }
        Ok(shape[0] as u64)
    }

    pub(crate) fn stored_rows(
        weights: &WeightMap,
        prefix: &str,
        num_shards: usize,
    ) -> Result<u64, String> {
        let mut rows: u64 = 0;
        for index in 0..num_shards {
            rows += Self::part_rows(weights, &format!("{prefix}.shards.{index}"))?;
        }
        Ok(rows)
    }

    /// Rows stored across the `ngram_heads` per-head tables under `prefix`.
    pub(crate) fn stored_head_rows(
        weights: &WeightMap,
        prefix: &str,
        ngram_heads: usize,
    ) -> Result<u64, String> {
        let mut rows: u64 = 0;
        for head in 0..ngram_heads {
            rows += Self::part_rows(weights, &format!("{prefix}.{head}"))?;
        }
        Ok(rows)
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &ResolvedQwen4ExpConfig,
        prefix: &str,
        rows: u64,
        row_width: usize,
    ) -> Result<Self, String> {
        let num_shards = config.raw.split_ngram_parts as u64;
        if num_shards == 0 || num_shards > rows {
            return Err(format!(
                "Qwen4-Exp split_ngram_parts ({num_shards}) must be in [1, {rows}]"
            ));
        }
        let (base, remainder) = (rows / num_shards, rows % num_shards);
        let parts = (0..num_shards)
            .map(|index| {
                (
                    format!("{prefix}.shards.{index}"),
                    base + u64::from(index < remainder),
                )
            })
            .collect::<Vec<_>>();
        let mut table = Self::from_parts(weights, config, &parts, row_width)?;
        table.row_scale = super::fp8::ngram_row_scale(weights, prefix)?;
        Ok(table)
    }

    /// The per-head layout: table `h` holds exactly the `head_vocab_sizes[h]`
    /// rows head `h` hashes into, so the head offsets are the part offsets
    /// and the padding rows of the sharded layout do not exist.
    pub(crate) fn from_head_tables(
        weights: &WeightMap,
        config: &ResolvedQwen4ExpConfig,
        prefix: &str,
        head_vocab_sizes: &[i64],
        row_width: usize,
    ) -> Result<Self, String> {
        let parts = head_vocab_sizes
            .iter()
            .enumerate()
            .map(|(head, &rows)| (format!("{prefix}.{head}"), rows as u64))
            .collect::<Vec<_>>();
        let mut table = Self::from_parts(weights, config, &parts, row_width)?;
        table.row_scale = super::fp8::ngram_row_scale(weights, prefix)?;
        Ok(table)
    }

    fn from_parts(
        weights: &WeightMap,
        config: &ResolvedQwen4ExpConfig,
        parts: &[(String, u64)],
        row_width: usize,
    ) -> Result<Self, String> {
        let mut shards = Vec::with_capacity(parts.len());
        let mut offsets = vec![0i64];
        for (index, (shard_prefix, expected_rows)) in parts.iter().enumerate() {
            let expected_rows = *expected_rows;
            let weight_key = format!("{shard_prefix}.weight");
            let weight = weights
                .get(&weight_key)
                .ok_or_else(|| format!("Qwen4-Exp checkpoint is missing {weight_key}"))?;
            let shape = mlxcel_core::array_shape(weight);
            if shape.len() != 2 || shape[0] as u64 != expected_rows {
                return Err(format!(
                    "{weight_key} has shape {shape:?}, expected {expected_rows} rows"
                ));
            }
            let (group_size, bits) = config.quantization.for_module(shard_prefix);
            let quantized = weights.contains_key(&format!("{shard_prefix}.scales"));
            let width = if quantized {
                shape[1] as usize * 32 / bits.max(1) as usize
            } else {
                shape[1] as usize
            };
            if width != row_width {
                return Err(format!(
                    "{weight_key} stores rows of width {width}, expected ple_embed_dim / n-gram heads = {row_width}"
                ));
            }
            // The packed width alone does not bound the sidecar gathers.
            // Check scale/bias rows before the first embedding lookup.
            shapes::expect_matrix(
                weights,
                shard_prefix,
                (group_size, bits),
                &[expected_rows as usize, row_width],
            )?;
            shards.push(UnifiedEmbedding::from_weights(
                weights,
                shard_prefix,
                group_size,
                bits,
            )?);
            offsets.push(offsets[index] + expected_rows as i64);
        }
        Ok(Self {
            shards,
            offsets,
            row_width: row_width as i32,
            row_scale: None,
        })
    }

    pub(crate) fn row_count(&self) -> u64 {
        self.offsets.last().copied().unwrap_or(0) as u64
    }

    pub(crate) fn row_width(&self) -> i32 {
        self.row_width
    }

    /// Gather `ids` (all in `[0, rows)`) into `[ids.len(), row_width]`.
    pub(crate) fn lookup(&self, ids: &[i64]) -> UniquePtr<MlxArray> {
        let mut per_shard: Vec<Vec<(usize, i32)>> = vec![Vec::new(); self.shards.len()];
        for (position, &id) in ids.iter().enumerate() {
            let shard = self.offsets.partition_point(|&offset| offset <= id) - 1;
            per_shard[shard].push((position, (id - self.offsets[shard]) as i32));
        }
        let mut parts: Vec<UniquePtr<MlxArray>> = Vec::new();
        let mut source_row = vec![0i32; ids.len()];
        let mut next_row = 0i32;
        for (shard, entries) in self.shards.iter().zip(&per_shard) {
            if entries.is_empty() {
                continue;
            }
            let local: Vec<i32> = entries.iter().map(|&(_, local)| local).collect();
            for &(position, _) in entries {
                source_row[position] = next_row;
                next_row += 1;
            }
            parts.push(shard.forward(&mlxcel_core::from_slice_i32(&local, &[local.len() as i32])));
        }
        let parts: Vec<&MlxArray> = parts.iter().map(|part| &**part).collect();
        let gathered = mlxcel_core::concatenate_many(&parts, 0);
        let order = mlxcel_core::from_slice_i32(&source_row, &[source_row.len() as i32]);
        let rows = mlxcel_core::take(&gathered, &order, 0);
        match self.row_scale {
            None => rows,
            Some(scale) => {
                let scale = mlxcel_core::astype(
                    &mlxcel_core::from_slice_f32(&[scale], &[1]),
                    mlxcel_core::array_dtype(&rows),
                );
                mlxcel_core::multiply(&rows, &scale)
            }
        }
    }
}

/// Per-sequence PLE state: the short-convolution window and, per batch row,
/// the last `ngram_size - 1` tokens.
#[derive(Default)]
pub(crate) struct PleCache {
    pub(crate) conv_state: Option<UniquePtr<MlxArray>>,
    pub(crate) contexts: Vec<Vec<i64>>,
}

/// Placeholder while a test swaps the row table.
#[cfg(test)]
struct NoTable;

#[cfg(test)]
impl PleRowStore for NoTable {
    fn lookup(
        &self,
        _ids: &[i64],
    ) -> Result<UniquePtr<MlxArray>, super::ple_storage::PleStoreError> {
        unreachable!("the table is replaced immediately")
    }
}

pub(crate) struct PleLayer {
    hasher: NgramHasher,
    table: Box<dyn PleRowStore>,
    key_proj: UnifiedLinear,
    value_proj: UnifiedLinear,
    norm_key: ZeroCenteredRmsNorm,
    norm_query: ZeroCenteredRmsNorm,
    norm_conv: ZeroCenteredRmsNorm,
    conv1d_weight: UniquePtr<MlxArray>,
    conv_dilation: i32,
    conv_state_len: i32,
    hc_count: i32,
    hidden_size: i32,
}

/// Test-only view of the key and value projections, for the cost split of
/// issue #4336 (`qwen4_exp_verify_profile_tests`).
#[cfg(test)]
impl PleLayer {
    pub(crate) fn profile_linears(&self) -> [&UnifiedLinear; 2] {
        [&self.key_proj, &self.value_proj]
    }
}

impl PleLayer {
    /// Replace the row table, so the snapshot tests can run the same model
    /// over a different store.
    #[cfg(test)]
    pub(crate) fn wrap_table_for_test(
        &mut self,
        wrap: impl FnOnce(Box<dyn PleRowStore>) -> Box<dyn PleRowStore>,
    ) {
        let table = std::mem::replace(&mut self.table, Box::new(NoTable));
        self.table = wrap(table);
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &ResolvedQwen4ExpConfig,
        prefix: &str,
        ple_layer_index: usize,
    ) -> Result<Self, String> {
        let raw = &config.raw;
        let (hasher, table): (NgramHasher, Box<dyn PleRowStore>) = match &config.ple_storage {
            Some(storage) => {
                let table = open_external_table(storage, config)?;
                let hasher = NgramHasher::new(config, ple_layer_index, table.row_count())?;
                if table.row_count() != hasher.padded_vocab_size {
                    return Err(format!(
                        "external PLE row count does not match model configuration: {} != {}",
                        table.row_count(),
                        hasher.padded_vocab_size
                    ));
                }
                let row_width = config.ple_embed_dim / hasher.ngram_heads();
                if table.row_width() != row_width {
                    return Err(format!(
                        "external PLE row width does not match model configuration: {} != {row_width}",
                        table.row_width()
                    ));
                }
                (hasher, Box::new(table))
            }
            None if ShardedEmbedding::is_per_head(
                weights,
                &format!("{prefix}.ple_embedding.ngram_embedding"),
            ) =>
            {
                // ml-explore/mlx-lm#2140 keeps one table per head and drops
                // the hash-state tensors, so the hash is derived from the
                // config alone and each table must hold exactly its head's
                // vocabulary.
                let table_prefix = format!("{prefix}.ple_embedding.ngram_embedding");
                let table_rows = ShardedEmbedding::stored_head_rows(
                    weights,
                    &table_prefix,
                    config.ngram_heads(),
                )?;
                let hasher = NgramHasher::new(config, ple_layer_index, table_rows)?;
                let row_width = config.ple_embed_dim / hasher.ngram_heads();
                let table = ShardedEmbedding::from_head_tables(
                    weights,
                    config,
                    &table_prefix,
                    &hasher.head_vocab_sizes,
                    row_width,
                )?;
                (hasher, Box::new(table))
            }
            None => {
                let table_prefix = format!("{prefix}.ple_embedding.ngram_embedding");
                let table_rows =
                    ShardedEmbedding::stored_rows(weights, &table_prefix, raw.split_ngram_parts)?;
                let hasher = NgramHasher::new(config, ple_layer_index, table_rows)?;
                let row_width = config.ple_embed_dim / hasher.ngram_heads();
                let table = ShardedEmbedding::from_weights(
                    weights,
                    config,
                    &table_prefix,
                    hasher.padded_vocab_size,
                    row_width,
                )?;
                (hasher, Box::new(table))
            }
        };
        verify_stored_hash_state(weights, prefix, &hasher)?;

        let streams = raw.hc_count * raw.hidden_size;
        let linear = |name: &str, rows: usize| {
            let module = format!("{prefix}.{name}");
            let (group_size, bits) = config.quantization.for_module(&module);
            shapes::expect_matrix(
                weights,
                &module,
                (group_size, bits),
                &[rows, config.ple_embed_dim],
            )?;
            UnifiedLinear::from_weights(weights, &module, group_size, bits)
        };
        let grouped_norm = |name: &str| {
            ZeroCenteredRmsNorm::from_weights(
                weights,
                &format!("{prefix}.{name}"),
                streams,
                Some(raw.hidden_size),
                raw.rms_norm_eps,
            )
        };
        let channels = streams as i32;
        let conv_key = format!("{prefix}.conv1d.weight");
        let conv1d_weight = weights
            .get(&conv_key)
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Qwen4-Exp checkpoint is missing {conv_key}"))?;
        let conv_shape = mlxcel_core::array_shape(&conv1d_weight);
        let expected = [channels, raw.ple_conv_kernel_size as i32, 1];
        if conv_shape != expected {
            return Err(format!(
                "{conv_key} has shape {conv_shape:?}, expected {expected:?}"
            ));
        }
        let conv_dilation = raw.ngram_size as i32;
        Ok(Self {
            conv_state_len: (raw.ple_conv_kernel_size as i32 - 1) * conv_dilation,
            hasher,
            table,
            key_proj: linear("key_proj", streams)?,
            value_proj: linear("value_proj", raw.hidden_size)?,
            norm_key: grouped_norm("norm_key")?,
            norm_query: grouped_norm("norm_query")?,
            norm_conv: grouped_norm("norm_conv")?,
            conv1d_weight,
            conv_dilation,
            hc_count: raw.hc_count as i32,
            hidden_size: raw.hidden_size as i32,
        })
    }

    /// Embeddings `[B, L, ple_embed_dim]` for `tokens` (one row per batch
    /// entry), advancing each row's n-gram context in `cache`.
    fn embed(&self, tokens: &[Vec<i64>], cache: &mut PleCache) -> UniquePtr<MlxArray> {
        if cache.contexts.len() != tokens.len() {
            cache.contexts = vec![self.hasher.initial_context(); tokens.len()];
        }
        let mut ids = Vec::with_capacity(
            tokens.iter().map(Vec::len).sum::<usize>() * self.hasher.ngram_heads(),
        );
        for (row, context) in tokens.iter().zip(cache.contexts.iter_mut()) {
            let (row_ids, next) = self.hasher.ids(context, row);
            ids.extend(row_ids);
            *context = next;
        }
        // A forward has no error channel; a failed disk read is unrecoverable.
        let rows = self
            .table
            .lookup(&ids)
            .unwrap_or_else(|error| panic!("Qwen4-Exp PLE lookup failed: {error}"));
        self.gather_ahead(tokens.len(), cache);
        let batch = tokens.len() as i32;
        let length = tokens.first().map_or(0, Vec::len) as i32;
        mlxcel_core::reshape(&rows, &[batch, length, -1])
    }

    /// Hash the next prefill piece's ids and start reading them while the GPU
    /// runs this one. Single-row prefill only: batched rows have no shared
    /// next piece.
    fn gather_ahead(&self, batch: usize, cache: &PleCache) {
        if batch != 1 || !self.table.wants_prefetch() {
            return;
        }
        let Some(upcoming) = mlxcel_core::prefill_lookahead::take() else {
            return;
        };
        let tokens: Vec<i64> = upcoming.iter().copied().map(i64::from).collect();
        let (ids, _) = self.hasher.ids(&cache.contexts[0], &tokens);
        self.table.prefetch(&ids);
    }

    /// Returns the activation and the convolution input (the carried window
    /// followed by `x`), which a rollback re-slices its window from.
    /// `decode_equivalent` evaluates the convolution one output row at a
    /// time, the bytes a single-row decode step computes.
    fn short_conv(
        &self,
        x: &MlxArray,
        cache: &mut PleCache,
        decode_equivalent: bool,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = mlxcel_core::array_shape(x);
        let state = cache
            .conv_state
            .as_ref()
            .filter(|state| mlxcel_core::array_shape(state)[0] == shape[0])
            .map(|state| mlxcel_core::copy(state))
            .unwrap_or_else(|| {
                mlxcel_core::zeros(
                    &[shape[0], self.conv_state_len, shape[2]],
                    mlxcel_core::array_dtype(x),
                )
            });
        let conv_input = concatenate(&state, x, 1);
        cache.conv_state = Some(mlxcel_core::utils::materialized_state_tail(
            &conv_input,
            self.conv_state_len,
        ));
        let out = if decode_equivalent {
            super::gated_delta::conv1d_per_position(
                &conv_input,
                &self.conv1d_weight,
                self.conv_state_len / self.conv_dilation + 1,
                self.conv_dilation,
                shape[1],
            )
        } else {
            mlxcel_core::conv1d(
                &conv_input,
                &self.conv1d_weight,
                1,
                0,
                self.conv_dilation,
                shape[2],
            )
        };
        (silu(&out), conv_input)
    }

    /// The residual update for the `[B, L, hc_count * hidden]` stream.
    #[cfg(test)]
    pub(crate) fn forward(
        &self,
        hidden: &MlxArray,
        tokens: &[Vec<i64>],
        cache: &mut PleCache,
    ) -> UniquePtr<MlxArray> {
        self.forward_captured(hidden, tokens, cache, None, false)
    }

    /// The residual update for the `[B, L, hc_count * hidden]` stream, also
    /// filling `capture` with what [`Self::rollback`] needs to unwind part of
    /// this call (issue #2880). `decode_equivalent` is the verify-block
    /// contract of `Qwen4ExpGatedDeltaNet::forward_captured`.
    pub(crate) fn forward_captured(
        &self,
        hidden: &MlxArray,
        tokens: &[Vec<i64>],
        cache: &mut PleCache,
        capture: Option<&mut Option<PleBlockCapture>>,
        decode_equivalent: bool,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(hidden);
        let mut streams = shape[..shape.len() - 1].to_vec();
        streams.extend([self.hc_count, self.hidden_size]);

        // `embed` resets a context whose row count disagrees with `tokens`,
        // so the contexts this block starts from are what it sees after that.
        let contexts_before = capture.is_some().then(|| {
            if cache.contexts.len() == tokens.len() {
                cache.contexts.clone()
            } else {
                vec![self.hasher.initial_context(); tokens.len()]
            }
        });
        let embeddings = self.embed(tokens, cache);
        let project = |linear: &UnifiedLinear| {
            if decode_equivalent {
                super::linear::verify_rows_projection(linear, &embeddings)
            } else {
                linear.forward(&embeddings)
            }
        };
        let keys = mlxcel_core::reshape(&self.norm_key.forward(&project(&self.key_proj)), &streams);
        let values = project(&self.value_proj);
        let queries = mlxcel_core::reshape(&self.norm_query.forward(hidden), &streams);

        let gate =
            mlxcel_core::sum_axis_native_dtype(&mlxcel_core::multiply(&keys, &queries), -1, true);
        let gate = mlxcel_core::divide_scalar(&gate, (self.hidden_size as f32).sqrt());
        let floor = mlxcel_core::full_f32(&[1], 1e-6, mlxcel_core::array_dtype(&gate));
        let magnitude = mlxcel_core::sqrt(&mlxcel_core::maximum(&mlxcel_core::abs(&gate), &floor));
        let gate = mlxcel_core::multiply(&mlxcel_core::sign(&gate), &magnitude);
        let gated = mlxcel_core::multiply(
            &mlxcel_core::sigmoid(&gate),
            &mlxcel_core::expand_dims(&values, -2),
        );
        let gated = mlxcel_core::reshape(&gated, &shape);
        let normed = self.norm_conv.forward(&gated);
        let (conv, conv_input) = self.short_conv(&normed, cache, decode_equivalent);
        if let Some(slot) = capture {
            *slot = Some(PleBlockCapture {
                conv_input,
                contexts_before: contexts_before.expect("captured alongside the slot"),
                tokens: tokens.to_vec(),
            });
        }
        mlxcel_core::add(&gated, &conv)
    }

    /// Rewind `cache` to the first `keep` positions of the block `capture`
    /// describes (issue #2880).
    ///
    /// The convolution window is the `(kernel - 1) * dilation` rows of the
    /// captured input that end at the last kept position. The n-gram context
    /// is the last `ngram_size - 1` tokens of the history that ends there,
    /// recomputed from the contexts the block started with and the kept
    /// tokens only, so a drafted and rejected EOS never reaches it.
    pub(crate) fn rollback(
        &self,
        cache: &mut PleCache,
        capture: &PleBlockCapture,
        keep: usize,
        parts: RollbackParts,
    ) {
        if parts.ple_conv {
            let shape = mlxcel_core::array_shape(&capture.conv_input);
            let window = mlxcel_core::slice(
                &capture.conv_input,
                &[0, keep as i32, 0],
                &[shape[0], keep as i32 + self.conv_state_len, shape[2]],
            );
            cache.conv_state = Some(mlxcel_core::contiguous(&window, false));
        }
        if parts.ple_context {
            let context_len = self.hasher.context_len();
            cache.contexts = capture
                .contexts_before
                .iter()
                .zip(&capture.tokens)
                .map(|(context, row)| {
                    let history: Vec<i64> = context
                        .iter()
                        .chain(&row[..keep.min(row.len())])
                        .copied()
                        .collect();
                    history[history.len() - context_len..].to_vec()
                })
                .collect();
        }
    }
}

/// Converted checkpoints store the hash state as tensors. When they do, it
/// has to agree with what the config derives, or the table rows would be read
/// at the wrong ids.
fn verify_stored_hash_state(
    weights: &WeightMap,
    prefix: &str,
    hasher: &NgramHasher,
) -> Result<(), String> {
    let checks: [(&str, &[i64]); 3] = [
        ("layer_multipliers", &hasher.multipliers),
        ("ngram_heads_vocab_sizes", &hasher.head_vocab_sizes),
        ("ngram_heads_offsets", &hasher.head_offsets),
    ];
    for (name, expected) in checks {
        let key = format!("{prefix}.ple_embedding.{name}");
        let Some(stored) = weights.get(&key) else {
            continue;
        };
        let shape = mlxcel_core::array_shape(stored);
        if shape != [expected.len() as i32] {
            return Err(format!(
                "{key} has shape {shape:?}, expected [{}]",
                expected.len()
            ));
        }
        let stored = mlxcel_core::astype(stored, mlxcel_core::dtype::INT64);
        mlxcel_core::eval(&stored);
        let bytes = mlxcel_core::array_to_raw_bytes(&stored);
        let values: Vec<i64> = bytes
            .chunks_exact(8)
            .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("8-byte chunk")))
            .collect();
        if values != expected {
            return Err(format!(
                "{key} = {values:?} disagrees with the value derived from the config ({expected:?})"
            ));
        }
    }
    Ok(())
}
