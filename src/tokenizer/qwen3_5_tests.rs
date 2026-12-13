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

use serde_json::json;
use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

use super::*;

/// The pieces a text is split into, by character offsets.
fn pieces(tokenizer: &MlxcelTokenizer, text: &str) -> Vec<(usize, usize)> {
    let MlxcelTokenizer::HuggingFace(tokenizer) = tokenizer else {
        panic!("a tokenizer.json");
    };
    let mut split = PreTokenizedString::from(text);
    tokenizer
        .get_pre_tokenizer()
        .expect("a pre-tokenizer")
        .pre_tokenize(&mut split)
        .expect("split");
    split
        .get_splits(OffsetReferential::Original, OffsetType::Char)
        .into_iter()
        .map(|(_, offsets, _)| offsets)
        .collect()
}

/// A file whose own split leaves combining marks outside letter runs, as the
/// published one does.
#[test]
fn combining_marks_stay_with_their_letters() {
    let dir = tempfile::tempdir().expect("temp dir");
    let file = json!({
        "version": "1.0",
        "added_tokens": [],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {
                "type": "Split",
                "pattern": {"Regex": r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s+"},
                "behavior": "Isolated",
                "invert": false
            },
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]},
        "model": {"type": "BPE", "vocab": {}, "merges": []}
    });
    std::fs::write(dir.path().join("tokenizer.json"), file.to_string()).expect("write");
    // Hindi "hindi": consonants with the vowel signs U+093F and U+0940.
    let word = "\u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940}";
    let text = format!("a {word}");
    let published = load_tokenizer(dir.path()).expect("tokenizer");
    assert!(pieces(&published, &text).len() > 2);
    let ours = load_qwen3_5_tokenizer(dir.path()).expect("tokenizer");
    assert_eq!(pieces(&ours, &text), [(0, 1), (1, 8)]);
}

#[test]
fn a_directory_without_a_tokenizer_is_an_error() {
    let dir = tempfile::tempdir().expect("temp dir");
    assert!(load_qwen3_5_tokenizer(dir.path()).is_err());
}
