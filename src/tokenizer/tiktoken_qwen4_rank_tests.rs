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

//! Load-time validation of the Qwen4 rank file (#3785): the 276-slot control
//! block is numbered from the rank count, so the ranks must be exactly `0..n`
//! and `n + 276` must equal a declared `vocab_size`.

use serde_json::{Value, json};

use crate::tokenizer::{TiktokenFamily, TiktokenTokenizer};

/// Write `lines` (`(token byte, rank)`) as `vocab_name` plus a Qwen4
/// `tokenizer_config.json` and, when given, `config.json`, then load it.
fn load(
    vocab_name: &str,
    lines: &[(u8, u32)],
    config: Option<Value>,
) -> anyhow::Result<TiktokenTokenizer> {
    use base64::Engine;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut vocab = String::new();
    for (byte, rank) in lines {
        let token = base64::engine::general_purpose::STANDARD.encode([*byte]);
        vocab.push_str(&format!("{token} {rank}\n"));
    }
    std::fs::write(dir.path().join(vocab_name), vocab).unwrap();
    if let Some(config) = config {
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    }
    let tokenizer_config = if vocab_name == "tiktoken.model" {
        json!({"tokenizer_class": "Qwen4Tokenizer"})
    } else {
        json!({})
    };
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        tokenizer_config.to_string(),
    )
    .unwrap();
    TiktokenTokenizer::from_file(&dir.path().join(vocab_name), dir.path())
}

const GOOD: [(u8, u32); 4] = [(b'a', 0), (b'b', 1), (b'c', 2), (b'd', 3)];

fn qwen4_error(lines: &[(u8, u32)], config: Option<Value>) -> String {
    match load("tiktoken.model", lines, config) {
        Ok(tok) => panic!("loaded as {:?}", tok.family()),
        Err(error) => format!("{error:#}"),
    }
}

#[test]
fn contiguous_unique_ranks_load() {
    let tok = load("tiktoken.model", &GOOD, None).unwrap();
    assert_eq!(tok.family(), TiktokenFamily::Qwen4);
    assert_eq!(tok.vocab_size(), 4 + 276);
}

#[test]
fn a_gap_or_a_duplicate_fails_the_load() {
    let gapped = [(b'a', 0), (b'b', 1), (b'c', 3)];
    assert!(qwen4_error(&gapped, None).contains("not contiguous"));
    let offset = [(b'a', 1), (b'b', 2), (b'c', 3)];
    assert!(qwen4_error(&offset, None).contains("not contiguous"));
    let repeated_token = [(b'a', 0), (b'b', 1), (b'a', 2)];
    assert!(qwen4_error(&repeated_token, None).contains("token appears more than once"));
    let repeated_rank = [(b'a', 0), (b'b', 1), (b'c', 1)];
    assert!(qwen4_error(&repeated_rank, None).contains("rank appears more than once"));
    let repeated_line = [(b'a', 0), (b'b', 1), (b'b', 1)];
    assert!(qwen4_error(&repeated_line, None).contains("more than once"));
    assert!(qwen4_error(&[], None).contains("no ranks"));
}

#[test]
fn the_declared_vocab_size_must_fit_the_control_block() {
    // A truncated rank file: the checkpoint declares one rank more.
    let error = qwen4_error(
        &GOOD,
        Some(json!({"model_type": "qwen4_moe", "vocab_size": 281})),
    );
    assert!(error.contains("declares vocab_size 281"), "{error}");
    // Nested under `text_config`, as the multimodal checkpoints declare it.
    let error = qwen4_error(
        &GOOD,
        Some(json!({"model_type": "qwen4_moe", "text_config": {"vocab_size": 248320}})),
    );
    assert!(error.contains("declares vocab_size 248320"), "{error}");
    for config in [
        json!({"model_type": "qwen4_moe", "vocab_size": 280}),
        json!({"model_type": "qwen4_moe", "text_config": {"vocab_size": 280}}),
        json!({"model_type": "qwen4_moe"}),
    ] {
        let tok = load("tiktoken.model", &GOOD, Some(config.clone())).unwrap();
        assert_eq!(tok.family(), TiktokenFamily::Qwen4, "{config}");
    }
}

/// HunYuan keeps its unchecked load: the same gapped file and mismatching
/// size still load under that family.
#[test]
fn hunyuan_is_not_validated() {
    let gapped = [(b'a', 0), (b'b', 1), (b'c', 3)];
    let tok = load(
        "vocab.tiktoken",
        &gapped,
        Some(json!({"model_type": "hunyuan_v1_dense", "vocab_size": 7})),
    )
    .unwrap();
    assert_eq!(tok.family(), TiktokenFamily::HunYuan);
}
