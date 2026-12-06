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

//! Differential tests pinning [`bpe_merge`] to the original linear-scan loop,
//! plus the bound that motivated replacing it.

use super::*;
use crate::tokenizer::tiktoken::TiktokenTokenizer;
use std::time::{Duration, Instant};

/// xorshift64*: deterministic, dependency-free randomness for the fuzz loop.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// A BPE-shaped random vocabulary over `alphabet`: some (not always all)
/// single bytes, merges built from existing tokens, a few unreachable
/// entries, and ranks shuffled with occasional duplicates so rank ties
/// between different byte strings are exercised too.
fn random_vocab(rng: &mut Rng, alphabet: &[u8], merges: usize) -> HashMap<Vec<u8>, u32> {
    let mut tokens: Vec<Vec<u8>> = Vec::new();
    for &b in alphabet {
        if rng.below(8) != 0 {
            tokens.push(vec![b]);
        }
    }
    if tokens.is_empty() {
        tokens.push(vec![alphabet[0]]);
    }
    for _ in 0..merges {
        let a = tokens[rng.below(tokens.len())].clone();
        let b = tokens[rng.below(tokens.len())].clone();
        let mut merged = a;
        merged.extend_from_slice(&b);
        if !tokens.contains(&merged) {
            tokens.push(merged);
        }
    }
    for _ in 0..3 {
        let len = 2 + rng.below(4);
        let token: Vec<u8> = (0..len)
            .map(|_| alphabet[rng.below(alphabet.len())])
            .collect();
        if !tokens.contains(&token) {
            tokens.push(token);
        }
    }
    let mut ranks: Vec<u32> = (0..tokens.len() as u32).collect();
    for i in (1..ranks.len()).rev() {
        ranks.swap(i, rng.below(i + 1));
    }
    let mut vocab = HashMap::new();
    for (token, rank) in tokens.into_iter().zip(ranks) {
        // `u32::MAX` is `bpe_merge`'s "not mergeable" rank, so a multi-byte
        // token carrying it exercises the branch that drops the pair.
        let rank = if token.len() > 1 && rng.below(8) == 0 {
            u32::MAX
        } else if rng.below(10) == 0 {
            rank / 2
        } else {
            rank
        };
        vocab.insert(token, rank);
    }
    vocab
}

fn assert_matches_oracle(vocab: &HashMap<Vec<u8>, u32>, piece: &[u8]) {
    assert_eq!(
        bpe_merge(vocab, piece),
        bpe_merge_oracle(vocab, piece),
        "piece {piece:?}"
    );
}

#[test]
fn random_vocabularies_match_the_linear_scan() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for round in 0..400 {
        let alphabet: &[u8] = if round % 2 == 0 {
            b"abc"
        } else {
            b"ab!\xF0\x9F\x98\x80"
        };
        let merges = 4 + rng.below(30);
        let vocab = random_vocab(&mut rng, alphabet, merges);
        for _ in 0..20 {
            let len = rng.below(48);
            let piece: Vec<u8> = (0..len)
                .map(|_| alphabet[rng.below(alphabet.len())])
                .collect();
            assert_matches_oracle(&vocab, &piece);
        }
    }
}

/// Pieces of 200 to 400 bytes over both alphabets, which is far past the
/// 48-byte pieces `random_vocabularies_match_the_linear_scan` uses: long pieces
/// are where the heap holds thousands of entries and where a stale entry has
/// the most chances to be misread as live.
#[test]
fn long_pieces_with_max_ranks_match_the_linear_scan() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut unmergeable = 0usize;
    for round in 0..200 {
        let alphabet: &[u8] = if round % 2 == 0 {
            b"abc"
        } else {
            b"ab!\xF0\x9F\x98\x80"
        };
        let merges = 8 + rng.below(40);
        let vocab = random_vocab(&mut rng, alphabet, merges);
        unmergeable += vocab
            .iter()
            .filter(|(token, rank)| token.len() > 1 && **rank == u32::MAX)
            .count();
        for _ in 0..3 {
            let len = 200 + rng.below(201);
            let piece: Vec<u8> = (0..len)
                .map(|_| alphabet[rng.below(alphabet.len())])
                .collect();
            assert_matches_oracle(&vocab, &piece);
        }
    }
    assert!(
        unmergeable > 200,
        "random_vocab must keep assigning u32::MAX to multi-byte tokens, saw {unmergeable}"
    );
}

#[test]
fn long_repeats_match_the_linear_scan() {
    let mut rng = Rng(42);
    for _ in 0..50 {
        let vocab = random_vocab(&mut rng, b"ab", 12);
        for len in [0, 1, 2, 3, 7, 64, 257, 1000] {
            assert_matches_oracle(&vocab, &vec![b'a'; len]);
        }
    }
    // A four-byte character repeated: every pair inside one character and
    // across a boundary is a candidate.
    let emoji = "\u{1F600}".as_bytes();
    let mut vocab: HashMap<Vec<u8>, u32> = (0u8..=255).map(|b| (vec![b], b as u32)).collect();
    vocab.insert(emoji[0..2].to_vec(), 300);
    vocab.insert(emoji[2..4].to_vec(), 301);
    vocab.insert(emoji.to_vec(), 302);
    vocab.insert([emoji, emoji].concat(), 303);
    vocab.insert(emoji[2..].iter().chain(&emoji[..2]).copied().collect(), 299);
    for count in [1, 2, 3, 5, 33, 200] {
        assert_matches_oracle(&vocab, &emoji.repeat(count));
    }
}

#[test]
fn equal_rank_pairs_merge_leftmost_first() {
    // "aaa" offers "aa" at offsets 0 and 1; the leftmost wins.
    let vocab: HashMap<Vec<u8>, u32> = [(b"a".to_vec(), 0), (b"aa".to_vec(), 1)].into();
    assert_eq!(bpe_merge(&vocab, b"aaa"), vec![1, 0]);
    assert_matches_oracle(&vocab, b"aaa");
    assert_matches_oracle(&vocab, b"aaaaaaa");
}

/// A 1 MB single piece of `!` against a vocabulary that has the doubling
/// merges `!!`, `!!!!`, ... up to 1024 bytes. The quadratic loop needed
/// about 26 s for 25 000 bytes, so it would not finish this in hours.
#[test]
fn one_megabyte_piece_encodes_quickly() {
    use base64::Engine;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut file = String::new();
    let mut rank = 0u32;
    for b in 0u8..=255 {
        let token = base64::engine::general_purpose::STANDARD.encode([b]);
        file.push_str(&format!("{token} {rank}\n"));
        rank += 1;
    }
    let mut width = 2;
    while width <= 1024 {
        let token = base64::engine::general_purpose::STANDARD.encode(vec![b'!'; width]);
        file.push_str(&format!("{token} {rank}\n"));
        rank += 1;
        width *= 2;
    }
    let vocab_path = dir.path().join("vocab.tiktoken");
    std::fs::write(&vocab_path, file).expect("write vocab");
    std::fs::write(dir.path().join("tokenizer_config.json"), "{}").expect("write config");
    let tokenizer = TiktokenTokenizer::from_file(&vocab_path, dir.path()).expect("load");
    let thousand = tokenizer
        .token_to_id(&"!".repeat(1024))
        .expect("1024-byte token");

    let text = "!".repeat(1 << 20);
    let started = Instant::now();
    let ids = tokenizer.encode_text(&text).expect("encode");
    let elapsed = started.elapsed();
    eprintln!("1 MiB '!' piece: {elapsed:?}");
    assert_eq!(ids.len(), 1024);
    assert!(ids.iter().all(|&id| id == thousand));
    assert!(elapsed < Duration::from_secs(5), "took {elapsed:?}");

    // The same vocabulary on a piece the oracle can still finish.
    let small = "!".repeat(3001);
    assert_eq!(
        tokenizer.encode_text(&small).expect("encode"),
        bpe_merge_oracle(&tokenizer.encoder, small.as_bytes())
    );
}

#[test]
fn heap_entries_are_twelve_bytes() {
    // The heap holds up to about three entries per part, so this width is what
    // keeps peak memory proportional to the piece instead of tripling it.
    assert_eq!(std::mem::size_of::<HeapEntry<u32>>(), 12);
}

#[test]
fn the_u32_and_usize_instances_agree() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    for round in 0..200 {
        let alphabet: &[u8] = if round % 2 == 0 {
            b"abc"
        } else {
            b"ab!\xF0\x9F\x98\x80"
        };
        let merges = 4 + rng.below(30);
        let vocab = random_vocab(&mut rng, alphabet, merges);
        for _ in 0..5 {
            let len = 2 + rng.below(400);
            let piece: Vec<u8> = (0..len)
                .map(|_| alphabet[rng.below(alphabet.len())])
                .collect();
            assert_eq!(
                bpe_merge_with::<u32>(&vocab, &piece),
                bpe_merge_with::<usize>(&vocab, &piece),
                "piece {piece:?}"
            );
        }
    }
}
