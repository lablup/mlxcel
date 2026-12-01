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

use super::{Pcg64, generate_state_u64, hash_multipliers};

/// `numpy.random.SeedSequence(seed).generate_state(4, np.uint64)` from
/// NumPy 2.0.2.
#[test]
fn seed_sequence_state_matches_numpy() {
    let cases: &[(u64, [u64; 4])] = &[
        (
            0,
            [
                15793235383387715774,
                12390638538380655177,
                2361836109651742017,
                3188717715514472916,
            ],
        ),
        (
            1,
            [
                7434755675892716031,
                10007452063617845036,
                5266248848659119178,
                15045448681910192573,
            ],
        ),
        (
            10_007,
            [
                8634291315755388167,
                11042498673593962405,
                15418481100450270793,
                9041516862649747678,
            ],
        ),
        (
            140_098,
            [
                15805499435905774270,
                12485762845600855621,
                5860821814761405108,
                11501711722205355141,
            ],
        ),
    ];
    for &(seed, expected) in cases {
        assert_eq!(generate_state_u64(seed, 4), expected, "seed {seed}");
    }
}

/// The first three `PCG64.random_raw()` draws for each seed.
#[test]
fn pcg64_raw_stream_matches_numpy() {
    let cases: &[(u64, [u64; 3])] = &[
        (
            0,
            [
                11749869230777074271,
                4976686463289251617,
                755828109848996024,
            ],
        ),
        (
            1,
            [
                9441442522235856127,
                17532960557476522086,
                2659275481604167885,
            ],
        ),
        (
            10_007,
            [
                15187255322829266483,
                959186003677246517,
                7126631698937927467,
            ],
        ),
        (
            140_098,
            [
                13420388419549774097,
                10208617735032736636,
                6128116274024149523,
            ],
        ),
        (
            200_140,
            [
                12258304322560410557,
                9604249557197838791,
                17933520556748429968,
            ],
        ),
    ];
    for &(seed, expected) in cases {
        let mut rng = Pcg64::from_seed(seed);
        let got = [rng.next_u64(), rng.next_u64(), rng.next_u64()];
        assert_eq!(got, expected, "seed {seed}");
    }
}

/// `compute_hash_multipliers` output for the published compressed vocab sizes.
#[test]
fn hash_multipliers_match_the_reference() {
    let compressed_vocab = [
        (
            99_092_usize,
            [
                [
                    76_632_096_046_245_i64,
                    4_839_876_093_313,
                    35_959_672_319_349,
                    73_987_337_458_391,
                ],
                [
                    67_716_810_739_261,
                    51_510_806_800_915,
                    30_921_347_202_721,
                    82_619_226_485_591,
                ],
                [
                    61_853_148_198_443,
                    48_461_276_173_645,
                    90_489_245_129_517,
                    74_474_811_284_413,
                ],
            ],
        ),
        (
            16_000_000_usize,
            [
                [
                    474_601_728_837,
                    29_974_562_615,
                    222_707_240_591,
                    458_222_077_713,
                ],
                [
                    419_387_138_109,
                    319_019_304_219,
                    191_503_633_563,
                    511_681_524_431,
                ],
                [
                    383_072_010_079,
                    300_132_798_661,
                    560_422_517_397,
                    461_241_124_987,
                ],
            ],
        ),
    ];
    let layer_ids = [1_usize, 14, 20];
    for (vocab, expected) in compressed_vocab {
        let got = hash_multipliers(&layer_ids, 4, vocab);
        assert_eq!(got, expected.to_vec(), "vocab {vocab}");
    }
}

#[test]
fn multipliers_are_odd_and_below_the_overflow_bound() {
    let vocab = 99_092;
    let bound = (i64::MAX / vocab as i64 / 2).max(1);
    for row in hash_multipliers(&[1, 14, 20], 4, vocab) {
        assert_eq!(row.len(), 4);
        for multiplier in row {
            assert_eq!(multiplier % 2, 1);
            assert!(multiplier > 0);
            // `value * 2 + 1` with `value < bound`.
            assert!(multiplier < bound * 2);
        }
    }
}
