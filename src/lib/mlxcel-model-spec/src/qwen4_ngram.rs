// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Qwen4 n-gram table geometry and host hashing shared by MLX and OpenXLA.

/// SplitMix64's output for the state `value`: adjacent inputs give unrelated
/// outputs, which is what deriving one seed from another needs.
///
/// Used by: Qwen4ExpPle (n-gram hash multipliers) and StageDecode (one random
/// key per token of the ACE-Music song stages).
#[must_use]
pub fn splitmix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(SPLITMIX_GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Resolved text configuration fields that determine the hash, independent
/// of the model loader or the table's physical representation.
#[derive(Clone, Copy, Debug)]
pub struct NgramConfig {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    pub vocab_size: usize,
    pub seed: u64,
    pub eos_token_id: Option<i64>,
}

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
pub struct NgramHasher {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub eos_token_id: i64,
    pub multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    /// Table rows: the summed head vocabularies rounded up to
    /// `make_ngram_vocab_size_divisible_by`.
    pub padded_vocab_size: u64,
}

impl NgramHasher {
    /// `table_rows` is the size of the n-gram table the checkpoint stores.
    /// Every head vocabulary is a row range of it, so the prime search stops
    /// as soon as the heads can no longer fit: the search is otherwise driven
    /// by config values alone.
    pub fn new(
        config: impl Into<NgramConfig>,
        ple_layer_index: usize,
        table_rows: u64,
    ) -> Result<Self, String> {
        let raw = config.into();
        let eos_token_id = raw
            .eos_token_id
            .ok_or_else(|| "Qwen4-Exp PLE needs eos_token_id".to_string())?;
        let ngram_heads = raw
            .ngram_size
            .saturating_sub(1)
            .checked_mul(raw.heads_per_ngram)
            .filter(|&n| n != 0)
            .ok_or("Qwen4-Exp PLE needs a nonzero n-gram head count")?;
        if raw.ngram_vocab_size_base == 0 || raw.make_ngram_vocab_size_divisible_by == 0 {
            return Err("Qwen4-Exp PLE needs a positive vocabulary base and divisor".into());
        }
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
        let end = first_head.checked_add(ngram_heads).ok_or_else(too_large)?;
        for global_head in 0..end {
            prime = next_prime_within(prime, table_rows).ok_or_else(too_large)?;
            if global_head < first_head {
                continue;
            }
            head_vocab_sizes.push(prime as i64);
            head_offsets.push(total as i64);
            total = total
                .checked_add(prime)
                .filter(|&total| total <= table_rows && total <= i64::MAX as u64)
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

    pub fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    pub fn ngram_heads(&self) -> usize {
        self.context_len() * self.heads_per_ngram
    }

    pub fn initial_context(&self) -> Vec<i64> {
        vec![self.eos_token_id; self.context_len()]
    }

    /// Table ids `[tokens.len() * ngram_heads]` for `tokens` following
    /// `context`, and the context to carry into the next call.
    ///
    /// A token sees the previous `s` tokens only when no EOS sits between
    /// them; the EOS itself still belongs to the segment it closes.
    pub fn ids(&self, context: &[i64], tokens: &[i64]) -> (Vec<i64>, Vec<i64>) {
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

#[cfg(test)]
mod tests {
    use super::*;

    const TINY: NgramConfig = NgramConfig {
        ngram_size: 3,
        heads_per_ngram: 2,
        ngram_vocab_size_base: 50,
        make_ngram_vocab_size_divisible_by: 8,
        vocab_size: 64,
        seed: 1234,
        eos_token_id: Some(1),
    };

    #[test]
    fn matches_mlx_ids_even_when_split_at_eos() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/qwen4_exp/ple.json"
        ))
        .unwrap();
        let ints = |key: &str| serde_json::from_value::<Vec<i64>>(fixture[key].clone()).unwrap();
        let hash = NgramHasher::new(TINY, 0, 240).unwrap();
        assert_eq!(hash.padded_vocab_size, 240);
        assert_eq!(hash.head_vocab_sizes, ints("vocab_sizes"));
        assert_eq!(hash.multipliers, ints("layer_multipliers"));
        let tokens = ints("tokens");
        let initial = hash.initial_context();
        let (ids, context) = hash.ids(&initial, &tokens);
        assert_eq!(ids, ints("ngram_ids"));
        for split in 0..=tokens.len() {
            let (mut first, state) = hash.ids(&initial, &tokens[..split]);
            let (second, end) = hash.ids(&state, &tokens[split..]);
            first.extend(second);
            assert_eq!(first, ids);
            assert_eq!(end, context);
        }
    }

    #[test]
    fn next_layer_continues_primes_but_restarts_offsets() {
        let first = NgramHasher::new(TINY, 0, 240).unwrap();
        let next = NgramHasher::new(TINY, 1, 312).unwrap();
        assert_eq!(next.head_vocab_sizes, [71, 73, 79, 83]);
        assert_eq!(next.head_offsets, [0, 71, 144, 223]);
        assert_ne!(first.multipliers, next.multipliers);
        assert_eq!(next.padded_vocab_size, 312);
        assert!(NgramHasher::new(TINY, 0, 239).is_err());
    }
}
