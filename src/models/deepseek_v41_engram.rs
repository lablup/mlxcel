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

//! DeepSeek-V4.1 engram memory.
//!
//! Layers listed in `engram_layer_ids` (1 and 14 on every published
//! checkpoint) read an n-gram hash table into the residual stream **before**
//! their attention sublayer. The reference's mlx-lm port raises on any
//! non-empty `engram_layer_ids`, so this is ported from mlx-vlm's
//! `deepseek_v41/engram.py`.
//!
//! * A token map (the packs' `engram_token_map.json`, else derived from
//!   `tokenizer.json`) maps every vocabulary id into a compressed id space.
//! * At each position, n-grams of size 2..`engram_max_ngram_size` ending
//!   there are hashed: `XOR` of `token * multiplier` over the look-back, modulo
//!   a distinct prime per `(n-gram, head)`, offset into that layer's table.
//!   Look-back stops at the sequence start and at dead (image) tokens.
//! * The `(max_ngram_size - 1) * n_heads` hashed rows are looked up, FP8
//!   fake-quantized, and passed through `wkv` into `hc_mult` keys plus one
//!   shared value.
//! * `gate = sigmoid(signed_sqrt(rms-dot(stream, key * q_weight * k_weight) *
//!   D**-0.5))`, and `h += gate * value` per residual copy.
//!
//! The per-layer hash multipliers come from a per-layer RNG in the reference
//! (`numpy.random.default_rng(10007 * layer_id)`). [`super::numpy_rng`] ports
//! NumPy's SeedSequence and PCG64 bit-exactly, so the multipliers (and hence
//! the hash ids) match mlx-vlm on a real checkpoint rather than merely being
//! stable across runs.

use std::path::Path;

use mlxcel_core::{MlxArray, UniquePtr};

use super::ModelArgs;
use super::numpy_rng::hash_multipliers;

/// `_is_prime` from the reference.
fn is_prime(n: i64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    let mut i = 3;
    // `i <= n / i` instead of `i * i <= n` so an oversized config cannot
    // overflow the loop bound.
    while i <= n / i {
        if n % i == 0 {
            return false;
        }
        i += 2;
    }
    true
}

fn next_prime(start: i64, seen: &mut std::collections::HashSet<i64>) -> i64 {
    let mut candidate = start + 1;
    while !is_prime(candidate) || seen.contains(&candidate) {
        candidate += 1;
    }
    seen.insert(candidate);
    candidate
}

/// Bucket layout of the n-gram hash tables.
pub(crate) struct EngramLayout {
    pub(crate) layer_ids: Vec<usize>,
    /// `[layer][n_gram - 2][head]`.
    pub(crate) primes: Vec<Vec<Vec<i64>>>,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) max_ngram_size: usize,
}

impl EngramLayout {
    pub(crate) fn from_args(args: &ModelArgs) -> Result<Option<Self>, String> {
        if args.engram_layer_ids.is_empty() {
            return Ok(None);
        }
        if args.engram_num_embeddings.len() != args.engram_layer_ids.len() {
            return Err(format!(
                "engram_num_embeddings has {} entries for {} engram layers",
                args.engram_num_embeddings.len(),
                args.engram_layer_ids.len()
            ));
        }
        if args.engram_max_ngram_size < 2 {
            return Err(format!(
                "engram_max_ngram_size must be at least 2, got {}",
                args.engram_max_ngram_size
            ));
        }
        if args.engram_n_heads == 0 || args.engram_head_dim == 0 {
            return Err("engram heads and head_dim must be positive".into());
        }
        let mut seen = std::collections::HashSet::new();
        let mut primes = Vec::with_capacity(args.engram_layer_ids.len());
        for _ in &args.engram_layer_ids {
            let mut per_ngram = Vec::with_capacity(args.engram_max_ngram_size - 1);
            for _ in 0..args.engram_max_ngram_size - 1 {
                let mut heads = Vec::with_capacity(args.engram_n_heads);
                let mut current = args.engram_vocab_size as i64 - 1;
                for _ in 0..args.engram_n_heads {
                    current = next_prime(current, &mut seen);
                    heads.push(current);
                }
                per_ngram.push(heads);
            }
            primes.push(per_ngram);
        }
        let layout = Self {
            layer_ids: args.engram_layer_ids.clone(),
            primes,
            n_heads: args.engram_n_heads,
            head_dim: args.engram_head_dim,
            max_ngram_size: args.engram_max_ngram_size,
        };
        // Every hashed id is `bucket offset + remainder`, and the last bucket
        // ends at `sum(primes) - 1`, so a layer's table must hold at least
        // `sum(primes)` rows. Validate the declared size here so a config that
        // under-sizes the table fails at load instead of hashing out of range.
        for (layer_pos, &declared) in args.engram_num_embeddings.iter().enumerate() {
            let declared = u64::try_from(declared).map_err(|_| {
                format!("engram_num_embeddings[{layer_pos}] must be non-negative, got {declared}")
            })?;
            let required = layout.table_rows_needed(layer_pos)?;
            if declared < required {
                return Err(format!(
                    "engram_num_embeddings[{layer_pos}] is {declared}, but the hash layout needs {required} rows"
                ));
            }
        }
        Ok(Some(layout))
    }

    /// Rows a layer's hash table must hold: the hash ids run from 0 to
    /// `sum(primes) - 1`, so the table needs `sum(primes)` rows.
    pub(crate) fn table_rows_needed(&self, layer_index: usize) -> Result<u64, String> {
        let layer = self
            .primes
            .get(layer_index)
            .ok_or_else(|| format!("engram layer index {layer_index} is out of range"))?;
        let mut total: u64 = 0;
        for heads in layer {
            for &prime in heads {
                let prime = u64::try_from(prime)
                    .map_err(|_| format!("engram hash prime {prime} must be positive"))?;
                total = total
                    .checked_add(prime)
                    .ok_or_else(|| "engram hash table size overflows u64".to_string())?;
            }
        }
        Ok(total)
    }
}

fn scalar_i64(value: i64) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i64(&[value], &[1])
}

fn i64_array(values: &[i64], shape: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i64(values, shape)
}

/// Token history carried across prefill/decode so a look-back never crosses
/// the boundary incorrectly.
#[derive(Default)]
pub(crate) struct EngramHistory {
    buf: Option<UniquePtr<MlxArray>>,
}

impl EngramHistory {
    /// A point-in-time copy of the token history, for the speculation
    /// transaction's per-token snapshot (issue #3262).
    pub(crate) fn snapshot(&self) -> Option<UniquePtr<MlxArray>> {
        self.buf.as_ref().map(|buf| mlxcel_core::copy(buf))
    }

    /// Restore a snapshot taken by [`Self::snapshot`].
    pub(crate) fn restore(&mut self, snapshot: Option<UniquePtr<MlxArray>>) {
        self.buf = snapshot;
    }

    /// Append one token to the history, for the speculation-transaction test
    /// that needs the engram buffer to advance without a full hash forward.
    #[cfg(test)]
    pub(crate) fn push_tokens(&mut self, tokens: &[i64]) {
        if tokens.is_empty() {
            return;
        }
        let shape = self
            .buf
            .as_ref()
            .map(|buf| mlxcel_core::array_shape(buf))
            .unwrap_or_else(|| vec![1, 0]);
        let added = mlxcel_core::from_slice_i64(tokens, &[shape[0], tokens.len() as i32]);
        let next = match self.buf.take() {
            Some(buf) => mlxcel_core::concatenate(&buf, &added, 1),
            None => added,
        };
        self.buf = Some(next);
    }
}

pub(crate) struct NgramHashState {
    max_ngram_size: usize,
    layer_ids: Vec<usize>,
    primes: UniquePtr<MlxArray>,
    offsets: UniquePtr<MlxArray>,
    multipliers: UniquePtr<MlxArray>,
    token_map: UniquePtr<MlxArray>,
    pad_id: i64,
}

impl NgramHashState {
    pub(crate) fn from_token_map(
        args: &ModelArgs,
        layout: &EngramLayout,
        token_map: Vec<i64>,
    ) -> Result<Self, String> {
        if token_map.is_empty() {
            return Err("engram token map is empty".into());
        }
        let compressed = token_map.iter().copied().max().unwrap_or(0) as usize + 1;
        if compressed != args.engram_compressed_vocab_size {
            tracing::warn!(
                compressed,
                declared = args.engram_compressed_vocab_size,
                "engram token map size differs from engram_compressed_vocab_size; hash ids \
                 will not match the reference"
            );
        }
        let Some(&pad_index) = token_map.get(args.engram_pad_token_id) else {
            return Err(format!(
                "engram_pad_token_id {} is outside the token map ({} entries)",
                args.engram_pad_token_id,
                token_map.len()
            ));
        };
        let layers = layout.layer_ids.len();
        let ngrams = layout.max_ngram_size - 1;
        let heads = layout.n_heads;
        let mut primes = Vec::with_capacity(layers * ngrams * heads);
        let mut offsets = Vec::with_capacity(layers * ngrams * heads);
        for layer in &layout.primes {
            // The offsets are one global prefix sum across every (n-gram, head)
            // bucket of the layer, not a per-n-gram restart. The reference
            // flattens the layer's primes and takes `cumsum([0, *sizes[:-1]])`,
            // so each pair owns a distinct, disjoint range of the table. A
            // restart would fold the 3-gram and 4-gram columns back onto the
            // 2-gram range and read the wrong rows.
            let mut running = 0_i64;
            for heads_for_ngram in layer {
                for &prime in heads_for_ngram {
                    primes.push(prime);
                    offsets.push(running);
                    running += prime;
                }
            }
        }
        // The reference asserts the map size equals
        // `engram_compressed_vocab_size` and derives the multiplier bound from
        // that compressed id space, not from the raw `engram_vocab_size`.
        let multipliers = hash_multipliers(
            &layout.layer_ids,
            layout.max_ngram_size,
            args.engram_compressed_vocab_size,
        );
        let flat_multipliers: Vec<i64> = multipliers.into_iter().flatten().collect();
        Ok(Self {
            max_ngram_size: layout.max_ngram_size,
            layer_ids: layout.layer_ids.clone(),
            primes: i64_array(&primes, &[layers as i32, ngrams as i32, heads as i32]),
            offsets: i64_array(&offsets, &[layers as i32, (ngrams * heads) as i32]),
            multipliers: i64_array(
                &flat_multipliers,
                &[layers as i32, layout.max_ngram_size as i32],
            ),
            token_map: i64_array(&token_map, &[token_map.len() as i32]),
            pad_id: pad_index,
        })
    }

    /// Hash ids for `input_ids` (`[B, L]`), shaped `[B, L, layers, n_cols]`.
    pub(crate) fn forward(
        &self,
        input_ids: &MlxArray,
        start_pos: i32,
        history: &mut EngramHistory,
        token_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let (b, l) = (shape[0], shape[1]);
        let need = start_pos + l;
        let ids = mlxcel_core::astype(input_ids, mlxcel_core::dtype::INT32);
        let mut compressed = mlxcel_core::take(&self.token_map, &ids, 0);
        if let Some(mask) = token_mask {
            let dead = scalar_i64(-1);
            compressed = mlxcel_core::where_cond(mask, &compressed, &dead);
        }

        let mut cache = history
            .buf
            .take()
            .unwrap_or_else(|| mlxcel_core::zeros(&[b, need], mlxcel_core::dtype::INT64));
        let cache_shape = mlxcel_core::array_shape(&cache);
        if cache_shape[0] < b {
            let pad = mlxcel_core::zeros(
                &[b - cache_shape[0], cache_shape[1]],
                mlxcel_core::dtype::INT64,
            );
            cache = mlxcel_core::concatenate(&cache, &pad, 0);
        }
        let cache_shape = mlxcel_core::array_shape(&cache);
        if cache_shape[1] < need {
            let pad = mlxcel_core::zeros(
                &[cache_shape[0], need - cache_shape[1]],
                mlxcel_core::dtype::INT64,
            );
            cache = mlxcel_core::concatenate(&cache, &pad, 1);
        }
        let cache = mlxcel_core::slice_update(&cache, &compressed, &[0, start_pos], &[b, need]);
        history.buf = Some(mlxcel_core::copy(&cache));
        let cur = mlxcel_core::utils::slice_axis(&cache, 1, 0, need);

        let positions = mlxcel_core::arange_i32(start_pos, need, 1);
        let positions =
            mlxcel_core::broadcast_to(&mlxcel_core::reshape(&positions, &[1, l]), &[b, l]);

        let mut blocked = mlxcel_core::zeros(&[b, l], mlxcel_core::dtype::BOOL);
        let mut tokens = Vec::with_capacity(self.max_ngram_size);
        let max_index = need - 1;
        for shift in 0..self.max_ngram_size as i32 {
            let idx = mlxcel_core::clip(
                &mlxcel_core::subtract(&positions, &mlxcel_core::from_slice_i32(&[shift], &[1])),
                &mlxcel_core::from_slice_i32(&[0], &[1]),
                &mlxcel_core::from_slice_i32(&[max_index], &[1]),
            );
            let source = mlxcel_core::take_along_axis(&cur, &idx, 1);
            let early = mlxcel_core::less(&positions, &mlxcel_core::from_slice_i32(&[shift], &[1]));
            let dead = mlxcel_core::equal(&source, &scalar_i64(-1));
            blocked = mlxcel_core::logical_or(&blocked, &mlxcel_core::logical_or(&early, &dead));
            let padded = mlxcel_core::where_cond(&blocked, &scalar_i64(self.pad_id), &source);
            tokens.push(padded);
        }
        let mut stacked = mlxcel_core::expand_dims(&tokens[0], -1);
        for token in &tokens[1..] {
            stacked = mlxcel_core::concatenate(&stacked, &mlxcel_core::expand_dims(token, -1), -1);
        }

        let n_layers = self.layer_ids.len() as i32;
        let ngrams = self.max_ngram_size as i32;
        let mult = mlxcel_core::reshape(&self.multipliers, &[1, 1, n_layers, ngrams]);
        let products = mlxcel_core::multiply(&mlxcel_core::expand_dims(&stacked, 2), &mult);
        let mut rolling = mlxcel_core::utils::slice_axis(&products, -1, 0, 1);
        rolling = mlxcel_core::reshape(&rolling, &[b, l, n_layers]);
        let mut hashes: Option<UniquePtr<MlxArray>> = None;
        for ngram in 1..ngrams {
            let factor = mlxcel_core::reshape(
                &mlxcel_core::utils::slice_axis(&products, -1, ngram, ngram + 1),
                &[b, l, n_layers],
            );
            rolling = mlxcel_core::bitwise_xor(&rolling, &factor);
            let prime = mlxcel_core::utils::slice_axis(&self.primes, 1, ngram - 1, ngram);
            // Broadcast [layers, heads] over the batch and token dimensions.
            let prime = mlxcel_core::squeeze_axis(&prime, 1);
            let remainder = mlxcel_core::remainder(&mlxcel_core::expand_dims(&rolling, -1), &prime);
            hashes = Some(match hashes {
                None => remainder,
                Some(acc) => mlxcel_core::concatenate(&acc, &remainder, -1),
            });
        }
        let hashes = hashes.expect("max_ngram_size >= 2");
        mlxcel_core::add(&hashes, &self.offsets)
    }
}

/// Load `engram_token_map.json`, deriving an approximate map from
/// `tokenizer.json` when the shipped map is absent.
pub(crate) fn load_token_map(model_dir: &Path) -> Result<Option<Vec<i64>>, String> {
    let path = model_dir.join("engram_token_map.json");
    if path.exists() {
        let raw =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let values: Vec<i64> =
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        return Ok(Some(values));
    }
    let tokenizer_path = model_dir.join("tokenizer.json");
    if !tokenizer_path.exists() {
        return Ok(None);
    }
    tracing::warn!(
        "engram_token_map.json is absent; deriving an approximate map from tokenizer.json \
         (the shipped map is required for reference-identical hashes)"
    );
    Ok(Some(derive_token_map(&tokenizer_path)?))
}

fn derive_token_map(tokenizer_path: &Path) -> Result<Vec<i64>, String> {
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path)
        .map_err(|e| format!("load {}: {e}", tokenizer_path.display()))?;
    let vocab = tokenizer.get_vocab_size(true);
    let key_for = |id: usize| -> String {
        let text = tokenizer.decode(&[id as u32], false).unwrap_or_default();
        if text.contains('\u{FFFD}') {
            tokenizer
                .id_to_token(id as u32)
                .unwrap_or_else(|| id.to_string())
        } else {
            // Approximate the reference normalizer: whitespace collapse,
            // lowercase. NFKC/NFD/StripAccents are not applied, so a pack
            // without its shipped token map will not hash identically.
            let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
            if collapsed.is_empty() {
                text
            } else {
                collapsed.to_lowercase()
            }
        }
    };
    let mut key_to_new: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    let mut out = vec![0_i64; vocab];
    for (id, slot) in out.iter_mut().enumerate() {
        let key = key_for(id);
        let next = key_to_new.len() as i64;
        *slot = *key_to_new.entry(key).or_insert(next);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "deepseek_v41_engram_tests.rs"]
mod deepseek_v41_engram_tests;
