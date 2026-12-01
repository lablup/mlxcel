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

//! Bit-exact port of the parts of NumPy's random API the engram reference uses.
//!
//! mlx-vlm derives every engram hash multiplier with
//! `numpy.random.default_rng(10007 * layer_id).integers(...)`. Reproducing the
//! reference's hash ids therefore requires reproducing NumPy's generator
//! exactly, not merely a deterministic stream. This module implements the
//! NumPy 2.0 machinery the reference touches:
//!
//! * `SeedSequence` with a four-word 32-bit pool (`hashmix`/`mix` passes);
//! * `generate_state(4, np.uint64)`;
//! * the PCG64 XSL RR 128/64 engine (`_pcg64.pyx`), and
//! * the Lemire bounded-integer draw used by `Generator.integers`
//!   (`_bounded_integers.pyx.in`).
//!
//! All widening, truncation and wraparound match the C implementation, so a
//! seed produces the same state and the same draws as NumPy 2.0.2.

/// `SeedSequence.pool_size`.
const POOL_SIZE: usize = 4;
/// `INIT_A` from `bit_generator.pyx`.
const INIT_A: u32 = 0x43b0_d7e5;
/// `MULT_A` from `bit_generator.pyx`.
const MULT_A: u32 = 0x931e_8875;
/// `INIT_B` from `bit_generator.pyx`.
const INIT_B: u32 = 0x8b51_f9dd;
/// `MULT_B` from `bit_generator.pyx`.
const MULT_B: u32 = 0x58f3_8ded;
/// `MIX_MULT_L` from `bit_generator.pyx`.
const MIX_MULT_L: u32 = 0xca01_f9dd;
/// `MIX_MULT_R` from `bit_generator.pyx`.
const MIX_MULT_R: u32 = 0x4973_f715;
/// `XSHIFT` from `bit_generator.pyx`.
const XSHIFT: u32 = 16;

/// `hashmix`: one round of the SeedSequence pool mixer.
fn hashmix(value: u32, hash_const: u32) -> (u32, u32) {
    let value = value ^ hash_const;
    let hash_const = hash_const.wrapping_mul(MULT_A);
    let mut value = value.wrapping_mul(hash_const);
    value ^= value >> XSHIFT;
    (value, hash_const)
}

/// `mix`: fold one mixed word into a pool entry.
fn mix(x: u32, y: u32) -> u32 {
    let mut r = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^= r >> XSHIFT;
    r
}

/// Little-endian 32-bit words of the seed, as `SeedSequence` splits the
/// entropy. A zero seed still contributes one (zero) word.
fn entropy_words(seed: u64) -> Vec<u32> {
    let mut words = Vec::new();
    let mut value = seed;
    while value > 0 {
        words.push(value as u32);
        value >>= 32;
    }
    if words.is_empty() {
        words.push(0);
    }
    words
}

/// The mixed `SeedSequence` pool for `seed` with the default pool size.
fn seed_sequence_pool(seed: u64) -> [u32; POOL_SIZE] {
    let entropy = entropy_words(seed);
    let mut hash_const = INIT_A;
    let mut mixer = [0_u32; POOL_SIZE];

    for (i, slot) in mixer.iter_mut().enumerate() {
        let value = entropy.get(i).copied().unwrap_or(0);
        let (hashed, next) = hashmix(value, hash_const);
        *slot = hashed;
        hash_const = next;
    }

    for i_src in 0..POOL_SIZE {
        for i_dst in 0..POOL_SIZE {
            if i_src != i_dst {
                let (hashed, next) = hashmix(mixer[i_src], hash_const);
                hash_const = next;
                mixer[i_dst] = mix(mixer[i_dst], hashed);
            }
        }
    }

    for &value in &entropy[POOL_SIZE.min(entropy.len())..] {
        for slot in &mut mixer {
            let (hashed, next) = hashmix(value, hash_const);
            hash_const = next;
            *slot = mix(*slot, hashed);
        }
    }

    mixer
}

/// `SeedSequence.generate_state(n_words, np.uint64)`: `n_words` 64-bit words,
/// each assembled little-endian from two 32-bit pool draws.
pub(crate) fn generate_state_u64(seed: u64, n_words: usize) -> Vec<u64> {
    let pool = seed_sequence_pool(seed);
    let mut hash_const = INIT_B;
    let mut words = Vec::with_capacity(n_words * 2);
    for i in 0..n_words * 2 {
        let mut draw = pool[i % POOL_SIZE];
        draw ^= hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        draw = draw.wrapping_mul(hash_const);
        draw ^= draw >> XSHIFT;
        words.push(draw);
    }
    (0..n_words)
        .map(|i| u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32))
        .collect()
}

/// PCG64 multiplier: `(2549297995355413924 << 64) | 4865540595714422341`.
const PCG_MULTIPLIER: u128 =
    (2_549_297_995_355_413_924_u128 << 64) | 4_865_540_595_714_422_341_u128;

fn rotr64(value: u64, rotation: u32) -> u64 {
    value.rotate_right(rotation)
}

/// The PCG64 XSL RR 128/64 engine, seeded from NumPy's `SeedSequence`.
pub(crate) struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    /// `PCG64.__init__`: seed a 128-bit state and odd increment from four
    /// `SeedSequence` words, then warm up with two steps.
    pub(crate) fn from_seed(seed: u64) -> Self {
        let state_words = generate_state_u64(seed, 4);
        let initstate = (u128::from(state_words[0]) << 64) | u128::from(state_words[1]);
        let initseq = (u128::from(state_words[2]) << 64) | u128::from(state_words[3]);
        let inc = (initseq << 1) | 1;
        let mut rng = Self { state: 0, inc };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG_MULTIPLIER)
            .wrapping_add(self.inc);
    }

    /// `PCG64.random_raw`: XSL RR output of the next 128-bit state, rotated by
    /// the top six bits of the high half.
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        rotr64(hi ^ lo, (hi >> 58) as u32)
    }

    /// `Generator.integers(0, bound)` for one `uint64` draw using Lemire's
    /// multiply-and-reject method. `bound` must be nonzero.
    fn bounded_u64(&mut self, bound: u64) -> u64 {
        debug_assert!(bound > 0);
        loop {
            let product = u128::from(self.next_u64()) * u128::from(bound);
            let low = product as u64;
            let high = (product >> 64) as u64;
            if low < bound {
                // Reject the skewed tail: values below `2^64 % bound`.
                let threshold = (u64::MAX - bound + 1) % bound;
                if low < threshold {
                    continue;
                }
            }
            return high;
        }
    }
}

/// One odd multiplier per `(layer, look-back)`, matching mlx-vlm's
/// `compute_hash_multipliers`.
///
/// Each layer seeds `default_rng(10007 * layer_id)` and draws `max_ngram_size`
/// values below `max(1, (i64::MAX / compressed_vocab_size) / 2)`; the stored
/// multiplier is `value * 2 + 1`, kept odd so the product stays inside `i64`.
pub(crate) fn hash_multipliers(
    layer_ids: &[usize],
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Vec<Vec<i64>> {
    let vocab = compressed_vocab_size.max(1) as i64;
    let bound = (i64::MAX / vocab / 2).max(1) as u64;
    layer_ids
        .iter()
        .map(|&layer_id| {
            let mut rng = Pcg64::from_seed(10_007_u64.wrapping_mul(layer_id as u64));
            (0..max_ngram_size)
                .map(|_| {
                    let value = rng.bounded_u64(bound) as i64;
                    value * 2 + 1
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
#[path = "deepseek_v41_numpy_rng_tests.rs"]
mod deepseek_v41_numpy_rng_tests;
