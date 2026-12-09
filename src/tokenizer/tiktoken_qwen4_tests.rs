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

//! Tests for the Qwen4 tiktoken family (issue #3770).
//!
//! The synthetic tests run everywhere. The checkpoint tests read
//! `models/Qwen4-35B-A3B-oQ4e-mtp/tiktoken.model` (and, for the cross-backend
//! checks, `models/Qwen4-35B-A3B-4bit-text/tokenizer.json`) and skip when it
//! is absent, unless `MLXCEL_REQUIRE_PINNED_CHECKPOINTS=1`.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::tokenizer::{MlxcelTokenizer, TiktokenFamily, TiktokenTokenizer};

/// Write a synthetic vocabulary of `ranks` single-byte tokens as
/// `vocab_name`, plus the given `config.json` and `tokenizer_config.json`.
fn synthetic_dir(
    ranks: usize,
    vocab_name: &str,
    config: Option<Value>,
    tokenizer_config: Option<Value>,
) -> tempfile::TempDir {
    use base64::Engine;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut vocab = String::new();
    for rank in 0..ranks {
        let token = base64::engine::general_purpose::STANDARD.encode([b'a' + rank as u8]);
        vocab.push_str(&format!("{token} {rank}\n"));
    }
    std::fs::write(dir.path().join(vocab_name), vocab).unwrap();
    if let Some(config) = config {
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    }
    if let Some(tokenizer_config) = tokenizer_config {
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            tokenizer_config.to_string(),
        )
        .unwrap();
    }
    dir
}

#[test]
fn qwen4_is_detected_from_model_type_with_tiktoken_model() {
    for model_type in ["qwen4_moe", "qwen4_moe_text"] {
        let dir = synthetic_dir(
            3,
            "tiktoken.model",
            Some(json!({"model_type": model_type})),
            None,
        );
        assert_eq!(
            TiktokenFamily::detect(dir.path()),
            TiktokenFamily::Qwen4,
            "{model_type}"
        );
    }
    // The model type alone is not enough: a differently named rank file with
    // no Qwen4 tokenizer class is not the reference layout.
    let dir = synthetic_dir(
        3,
        "vocab.tiktoken",
        Some(json!({"model_type": "qwen4_moe"})),
        None,
    );
    assert_eq!(TiktokenFamily::detect(dir.path()), TiktokenFamily::HunYuan);
    // `qwen4_exp` (Qwen3.8-Flash-Next) shares the model wrapper, not this
    // vocabulary.
    let dir = synthetic_dir(
        3,
        "tiktoken.model",
        Some(json!({"model_type": "qwen4_exp"})),
        None,
    );
    assert_eq!(TiktokenFamily::detect(dir.path()), TiktokenFamily::HunYuan);
}

#[test]
fn qwen4_is_detected_from_the_tokenizer_class_or_auto_map() {
    let by_class = synthetic_dir(
        3,
        "vocab.tiktoken",
        None,
        Some(json!({"tokenizer_class": "Qwen4Tokenizer"})),
    );
    assert_eq!(
        TiktokenFamily::detect(by_class.path()),
        TiktokenFamily::Qwen4
    );

    let by_auto_map = synthetic_dir(
        3,
        "vocab.tiktoken",
        Some(json!({"model_type": "renamed"})),
        Some(json!({"auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", null]}})),
    );
    assert_eq!(
        TiktokenFamily::detect(by_auto_map.path()),
        TiktokenFamily::Qwen4
    );

    // GOT-OCR's `QWenTokenizer` and a class that merely contains the name
    // stay on the HunYuan family.
    for class in ["QWenTokenizer", "NotQwen4Tokenizer"] {
        let dir = synthetic_dir(
            3,
            "vocab.tiktoken",
            None,
            Some(json!({"tokenizer_class": class})),
        );
        assert_eq!(
            TiktokenFamily::detect(dir.path()),
            TiktokenFamily::HunYuan,
            "{class}"
        );
    }
}

#[test]
fn hunyuan_and_kimi_k3_directories_are_unaffected() {
    let hunyuan = synthetic_dir(
        3,
        "hy.tiktoken",
        Some(json!({"model_type": "hunyuan"})),
        Some(json!({"tokenizer_class": "HYTokenizer"})),
    );
    assert_eq!(
        TiktokenFamily::detect(hunyuan.path()),
        TiktokenFamily::HunYuan
    );
    for model_type in ["kimi_k3", "kimi_linear"] {
        let k3 = synthetic_dir(
            3,
            "tiktoken.model",
            Some(json!({"model_type": model_type})),
            None,
        );
        assert_eq!(
            TiktokenFamily::detect(k3.path()),
            TiktokenFamily::KimiK3,
            "{model_type}"
        );
    }
}

/// A 4-rank vocabulary: slots 4..280, named from `added_tokens_decoder`
/// whatever their `special` flag, `<|reserved_token_N|>` otherwise.
fn synthetic_qwen4() -> (tempfile::TempDir, TiktokenTokenizer) {
    let dir = synthetic_dir(
        4,
        "tiktoken.model",
        Some(json!({"model_type": "qwen4_moe"})),
        Some(json!({
            "tokenizer_class": "Qwen4Tokenizer",
            "added_tokens_decoder": {
                "4": {"content": "<|endoftext|>", "special": true},
                "5": {"content": "<|im_start|>", "special": true},
                "20": {"content": "<|fim_prefix|>", "special": false},
                "28": {"content": "<think>", "special": true},
                "29": {"content": "</think>", "special": true},
                // Outside the block: ignored, as the reference ignores it.
                "400": {"content": "<|stray|>", "special": true},
            },
        })),
    );
    let tokenizer =
        TiktokenTokenizer::from_file(&dir.path().join("tiktoken.model"), dir.path()).unwrap();
    (dir, tokenizer)
}

#[test]
fn the_276_slot_block_is_named_from_the_config_else_reserved() {
    let (_dir, tok) = synthetic_qwen4();
    assert_eq!(tok.family(), TiktokenFamily::Qwen4);
    assert_eq!(tok.vocab_size(), 4 + 276);
    assert_eq!(tok.control_id("<|endoftext|>"), Some(4));
    assert_eq!(tok.control_id("<|im_start|>"), Some(5));
    assert_eq!(tok.control_id("<|fim_prefix|>"), Some(20));
    assert_eq!(tok.control_id("<think>"), Some(28));
    assert_eq!(tok.control_id("<|reserved_token_6|>"), Some(6));
    assert_eq!(tok.control_id("<|reserved_token_279|>"), Some(279));
    assert_eq!(tok.control_id("<|reserved_token_280|>"), None);
    assert_eq!(tok.control_id("<|stray|>"), None);
    assert!(!tok.contains_id(280));
    assert_eq!(tok.control_spellings().count(), 276);
}

#[test]
fn control_spellings_are_tokens_only_with_special_parsing() {
    let (_dir, tok) = synthetic_qwen4();
    assert_eq!(tok.encode("a<think>b", false).unwrap(), vec![0, 28, 1]);
    assert_eq!(
        tok.encode("<|reserved_token_6|>", false).unwrap(),
        vec![6],
        "the flat encode recognizes reserved spellings, as tiktoken's allowed_special=all does"
    );
    let plain = tok.encode_without_special_parsing("a<think>b").unwrap();
    assert!(!plain.contains(&28), "{plain:?}");
}

/// `skip_special_tokens` drops the special control ids and the reserved
/// slots, and keeps the ones the checkpoint marks `special: false`, which is
/// what Hugging Face does with the same flags.
#[test]
fn decode_skip_keeps_the_non_special_control_tokens() {
    let (_dir, tok) = synthetic_qwen4();
    let ids = [0, 5, 20, 28, 6, 1];
    assert_eq!(
        tok.decode(&ids, false).unwrap(),
        "a<|im_start|><|fim_prefix|><think><|reserved_token_6|>b"
    );
    assert_eq!(tok.decode(&ids, true).unwrap(), "a<|fim_prefix|>b");
}

/// A Qwen4 tiktoken load parses `tokenizer_config.json` once after family
/// detection: the control-block names and the `special: false` ids share one
/// read. Detection by `model_type` reads nothing; detection by
/// `tokenizer_class` keeps its own read.
#[test]
fn tokenizer_config_is_parsed_once_per_load_after_detection() {
    use super::TOKENIZER_CONFIG_PARSES;
    let parses = || TOKENIZER_CONFIG_PARSES.with(|count| count.get());

    TOKENIZER_CONFIG_PARSES.with(|count| count.set(0));
    let (_dir, tok) = synthetic_qwen4();
    assert_eq!(tok.family(), TiktokenFamily::Qwen4);
    assert_eq!(parses(), 1, "model_type detection plus one loader read");

    let by_class = synthetic_dir(
        4,
        "tiktoken.model",
        None,
        Some(json!({"tokenizer_class": "Qwen4Tokenizer"})),
    );
    TOKENIZER_CONFIG_PARSES.with(|count| count.set(0));
    let tok =
        TiktokenTokenizer::from_file(&by_class.path().join("tiktoken.model"), by_class.path())
            .unwrap();
    assert_eq!(tok.family(), TiktokenFamily::Qwen4);
    assert_eq!(
        parses(),
        2,
        "tokenizer_class detection read plus one loader read"
    );
}

// ---------------------------------------------------------------------------
// Checkpoint tests
// ---------------------------------------------------------------------------

fn repo_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

const TIKTOKEN_DIR: &str = "models/Qwen4-35B-A3B-oQ4e-mtp";
const TOKENIZER_JSON_DIR: &str = "models/Qwen4-35B-A3B-4bit-text";

fn qwen4_tiktoken(test_name: &str) -> Option<MlxcelTokenizer> {
    let dir = repo_path(TIKTOKEN_DIR);
    if !dir.join("tiktoken.model").is_file() {
        crate::test_support::pinned_checkpoint::skip_or_fail_pinned_checkpoint(
            test_name,
            "models/Qwen4-35B-A3B-oQ4e-mtp/tiktoken.model is absent",
        );
        return None;
    }
    let tokenizer = crate::tokenizer::load_tokenizer(&dir).expect("load the Qwen4 tiktoken");
    assert_eq!(
        tokenizer.tiktoken().map(TiktokenTokenizer::family),
        Some(TiktokenFamily::Qwen4)
    );
    Some(tokenizer)
}

fn qwen4_tokenizer_json(test_name: &str) -> Option<MlxcelTokenizer> {
    let dir = repo_path(TOKENIZER_JSON_DIR);
    if !dir.join("tokenizer.json").is_file() {
        crate::test_support::pinned_checkpoint::skip_or_fail_pinned_checkpoint(
            test_name,
            "models/Qwen4-35B-A3B-4bit-text/tokenizer.json is absent",
        );
        return None;
    }
    let tokenizer = crate::tokenizer::load_tokenizer(&dir).expect("load tokenizer.json");
    assert!(tokenizer.hf_tokenizer().is_some());
    Some(tokenizer)
}

/// `tests/fixtures/qwen4_moe/tiktoken_reference.json`: ids Python `tiktoken`
/// produced from the same `tiktoken.model`, pattern and control block.
fn reference_fixture() -> Value {
    let text = std::fs::read_to_string(repo_path(
        "tests/fixtures/qwen4_moe/tiktoken_reference.json",
    ))
    .expect("read the reference fixture");
    serde_json::from_str(&text).expect("parse the reference fixture")
}

fn fixture_cases<'a>(fixture: &'a Value, key: &str) -> Vec<(&'a str, Vec<u32>)> {
    fixture[key]
        .as_array()
        .unwrap_or_else(|| panic!("fixture has {key}"))
        .iter()
        .map(|case| {
            let ids = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_u64().unwrap() as u32)
                .collect();
            (case["text"].as_str().unwrap(), ids)
        })
        .collect()
}

#[test]
fn the_tiktoken_path_matches_python_tiktoken() {
    let Some(tokenizer) = qwen4_tiktoken("the_tiktoken_path_matches_python_tiktoken") else {
        return;
    };
    let tok = tokenizer.tiktoken().unwrap();
    let fixture = reference_fixture();
    assert_eq!(
        tok.vocab_size() as u64,
        fixture["n_vocab"].as_u64().unwrap()
    );
    let mut checked = 0;
    for key in ["plain", "data_with_control_spellings"] {
        for (text, ids) in fixture_cases(&fixture, key) {
            assert_eq!(
                tok.encode_without_special_parsing(text).unwrap(),
                ids,
                "{key}: {text:?}"
            );
            checked += 1;
        }
    }
    for (text, ids) in fixture_cases(&fixture, "scaffold") {
        assert_eq!(
            tokenizer.encode(text, false).unwrap(),
            ids,
            "scaffold: {text:?}"
        );
        checked += 1;
    }
    assert!(checked >= 30, "{checked}");
}

/// The tiktoken vocabulary and `tokenizer.json` agree on text with no
/// control-token spelling in it.
#[test]
fn the_tiktoken_and_tokenizer_json_paths_agree_on_plain_text() {
    let name = "the_tiktoken_and_tokenizer_json_paths_agree_on_plain_text";
    let (Some(tiktoken), Some(hf)) = (qwen4_tiktoken(name), qwen4_tokenizer_json(name)) else {
        return;
    };
    let fixture = reference_fixture();
    for (text, ids) in fixture_cases(&fixture, "plain") {
        assert_eq!(
            tiktoken.encode(text, false).unwrap(),
            ids,
            "tiktoken: {text:?}"
        );
        assert_eq!(
            hf.encode(text, false).unwrap(),
            ids,
            "tokenizer.json: {text:?}"
        );
    }
}

/// Every rank decodes to its bytes, alone and through `decode`, and every
/// control id decodes to its spelling.
#[test]
fn every_id_decodes_to_its_bytes_or_spelling() {
    let Some(tokenizer) = qwen4_tiktoken("every_id_decodes_to_its_bytes_or_spelling") else {
        return;
    };
    use base64::Engine;
    let tok = tokenizer.tiktoken().unwrap();
    // The expected bytes come from parsing the rank file here, independently
    // of the loader's own tables.
    let rank_file =
        std::fs::read_to_string(repo_path(TIKTOKEN_DIR).join("tiktoken.model")).unwrap();
    let mut ranks = 0u32;
    for line in rank_file.lines().filter(|line| !line.trim().is_empty()) {
        let (token, rank) = line.split_once(' ').expect("`<base64> <rank>` line");
        let id: u32 = rank.trim().parse().unwrap();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(token)
            .unwrap();
        assert_eq!(
            tok.piece_bytes(id).as_deref(),
            Some(&bytes[..]),
            "rank {id}"
        );
        assert_eq!(
            tok.decode(&[id], false).unwrap(),
            String::from_utf8_lossy(&bytes),
            "rank {id}"
        );
        assert_eq!(id, ranks, "ranks are contiguous from 0");
        ranks += 1;
    }
    assert_eq!(ranks, 248_044);
    for id in ranks..ranks + 276 {
        let spelling = String::from_utf8(tok.piece_bytes(id).unwrap()).unwrap();
        assert_eq!(tok.control_id(&spelling), Some(id));
        assert_eq!(tok.decode(&[id], false).unwrap(), spelling);
    }
    assert_eq!(tok.control_id("<|im_end|>"), Some(248_046));
    assert_eq!(tok.control_id("<think>"), Some(248_068));
    assert_eq!(tok.control_id("<|reserved_token_248319|>"), Some(248_319));
    assert!(!tok.contains_id(248_320));
}

/// Decoding the named control ids agrees with `tokenizer.json`, with and
/// without `skip_special_tokens`. The reserved slots (248077..) are left out:
/// `tokenizer.json` does not know them, while the tiktoken vocabulary decodes
/// them to `<|reserved_token_N|>` as the reference does.
#[test]
fn decode_agrees_with_tokenizer_json_on_named_control_ids() {
    let name = "decode_agrees_with_tokenizer_json_on_named_control_ids";
    let (Some(tiktoken), Some(hf)) = (qwen4_tiktoken(name), qwen4_tokenizer_json(name)) else {
        return;
    };
    let mut ids: Vec<u32> = vec![9707, 11];
    ids.extend(248_044..=248_076);
    ids.extend([1879, 13]);
    for skip in [false, true] {
        assert_eq!(
            tiktoken.decode(&ids, skip).unwrap(),
            hf.decode(&ids, skip).unwrap(),
            "skip_special_tokens = {skip}"
        );
    }
    let kept = tiktoken.decode(&ids, true).unwrap();
    for spelling in ["<|fim_prefix|>", "<|file_sep|>"] {
        assert!(kept.contains(spelling), "{kept}");
    }
    for spelling in ["<think>", "<tool_call>", "<|im_end|>"] {
        assert!(!kept.contains(spelling), "{kept}");
    }
}
