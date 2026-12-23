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

use std::fs;

use crate::loading::{merged_eos_token_ids, read_eos_token_ids};

fn checkpoint(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    for (name, contents) in files {
        fs::write(dir.path().join(name), contents).expect("write sidecar");
    }
    dir
}

/// gemma-3-1b-it declares only `<eos>`; `<end_of_turn>` (and the table's
/// `<pad>`) come from the family table through `added_tokens_decoder`.
#[test]
fn gemma3_checkpoint_stops_at_end_of_turn() {
    let dir = checkpoint(&[
        (
            "config.json",
            r#"{"model_type": "gemma3_text", "eos_token_id": 1}"#,
        ),
        (
            "tokenizer_config.json",
            r#"{"eos_token": "<eos>", "added_tokens_decoder": {
                "0": {"content": "<pad>"}, "1": {"content": "<eos>"},
                "106": {"content": "<end_of_turn>"}}}"#,
        ),
    ]);
    assert_eq!(read_eos_token_ids(dir.path()), vec![1, 0, 106]);
}

/// A `config.json` with a non-standard float (`NaN`) still resolves the family
/// turn-end ids: the family lookup parses the sanitized config.
#[test]
fn nan_in_config_json_keeps_the_family_stop_ids() {
    let dir = checkpoint(&[
        (
            "config.json",
            r#"{"model_type": "gemma3_text", "eos_token_id": 1, "logit_scale": NaN, "rope_scale": Infinity}"#,
        ),
        (
            "tokenizer_config.json",
            r#"{"eos_token": "<eos>", "added_tokens_decoder": {
                "1": {"content": "<eos>"}, "106": {"content": "<end_of_turn>"}}}"#,
        ),
    ]);
    assert_eq!(read_eos_token_ids(dir.path()), vec![1, 106]);
}

/// A VLM wrapper whose top-level `model_type` has no table entry falls back
/// to `text_config.model_type`.
#[test]
fn wrapper_checkpoint_uses_the_text_config_family() {
    let dir = checkpoint(&[
        (
            "config.json",
            r#"{"model_type": "some_vlm", "text_config": {"model_type": "gemma3_text"}}"#,
        ),
        (
            "tokenizer_config.json",
            r#"{"eos_token": "<eos>", "added_tokens_decoder": {
                "1": {"content": "<eos>"}, "106": {"content": "<end_of_turn>"}}}"#,
        ),
    ]);
    assert_eq!(read_eos_token_ids(dir.path()), vec![1, 106]);
}

/// stablelm-2-1_6b-chat declares only `<|endoftext|>` while its ChatML
/// template ends turns with `<|im_end|>`, listed only in `tokenizer.json`.
#[test]
fn stablelm_checkpoint_stops_at_im_end() {
    let dir = checkpoint(&[
        (
            "config.json",
            r#"{"model_type": "stablelm", "eos_token_id": 100257}"#,
        ),
        ("tokenizer_config.json", r#"{"eos_token": "<|endoftext|>"}"#),
        (
            "tokenizer.json",
            r#"{"added_tokens": [{"id": 100257, "content": "<|endoftext|>"},
                {"id": 100278, "content": "<|im_end|>"}], "model": {"vocab": {}}}"#,
        ),
    ]);
    assert_eq!(read_eos_token_ids(dir.path()), vec![100257, 100278]);
    // The OpenXLA stop set (`xla_stop_token_ids`) merges over the same read.
    assert_eq!(
        merged_eos_token_ids(vec![100257], dir.path()),
        vec![100257, 100278]
    );
}

/// falcon-mamba-7b-instruct: `<|im_end|>` is id 10 in its vocabulary.
#[test]
fn falcon_mamba_checkpoint_stops_at_im_end() {
    let dir = checkpoint(&[
        (
            "config.json",
            r#"{"model_type": "falcon_mamba", "eos_token_id": 11}"#,
        ),
        (
            "tokenizer_config.json",
            r#"{"eos_token": "<|end_of_text|>", "added_tokens_decoder": {
                "10": {"content": "<|im_end|>"}, "11": {"content": "<|end_of_text|>"}}}"#,
        ),
    ]);
    assert_eq!(read_eos_token_ids(dir.path()), vec![11, 10]);
}

/// A family without table entries, or a tokenizer that lacks the token,
/// adds nothing; legacy ids never come in through the tokenizer.
#[test]
fn families_without_resolvable_tokens_add_nothing() {
    let llama = checkpoint(&[
        (
            "config.json",
            r#"{"model_type": "llama", "eos_token_id": 2}"#,
        ),
        (
            "tokenizer_config.json",
            r#"{"added_tokens_decoder": {"7": {"content": "<|im_end|>"}}}"#,
        ),
    ]);
    assert_eq!(read_eos_token_ids(llama.path()), vec![2]);
    let base = checkpoint(&[(
        "config.json",
        r#"{"model_type": "falcon_mamba", "eos_token_id": 11}"#,
    )]);
    assert_eq!(read_eos_token_ids(base.path()), vec![11]);
    let smollm3 = checkpoint(&[
        (
            "config.json",
            r#"{"model_type": "smollm3", "eos_token_id": 128012}"#,
        ),
        (
            "tokenizer_config.json",
            r#"{"added_tokens_decoder": {"2": {"content": "</s>"}}}"#,
        ),
    ]);
    assert_eq!(read_eos_token_ids(smollm3.path()), vec![128012]);
}

/// The converted InternLM checkpoints ship no `generation_config.json` and
/// declare only `</s>`; the chat turn end `<|im_end|>` comes from the family
/// table through `added_tokens_decoder` (#4293).
#[test]
fn internlm_checkpoints_stop_at_im_end() {
    for (model_type, im_end) in [("internlm3", 128131), ("internlm2", 92542)] {
        let config = format!(r#"{{"model_type": "{model_type}", "eos_token_id": 2}}"#);
        let tokenizer_config = format!(
            r#"{{"eos_token": "</s>", "added_tokens_decoder": {{
                "2": {{"content": "</s>"}}, "{im_end}": {{"content": "<|im_end|>"}}}}}}"#
        );
        let dir = checkpoint(&[
            ("config.json", &config),
            ("tokenizer_config.json", &tokenizer_config),
        ]);
        assert_eq!(read_eos_token_ids(dir.path()), vec![2, im_end]);
        // The OpenXLA stop set (`xla_stop_token_ids`) merges over the same read.
        assert_eq!(merged_eos_token_ids(vec![2], dir.path()), vec![2, im_end]);
    }
}

/// An InternLM tokenizer without `<|im_end|>` keeps `</s>` alone, and a
/// checkpoint that declares the turn end in `generation_config.json` does not
/// get it twice.
#[test]
fn internlm_im_end_is_neither_invented_nor_duplicated() {
    let base = checkpoint(&[
        (
            "config.json",
            r#"{"model_type": "internlm2", "eos_token_id": 2}"#,
        ),
        (
            "tokenizer_config.json",
            r#"{"eos_token": "</s>", "added_tokens_decoder": {"2": {"content": "</s>"}}}"#,
        ),
    ]);
    assert_eq!(read_eos_token_ids(base.path()), vec![2]);
    let declared = checkpoint(&[
        (
            "config.json",
            r#"{"model_type": "internlm3", "eos_token_id": 2}"#,
        ),
        ("generation_config.json", r#"{"eos_token_id": [2, 128131]}"#),
        (
            "tokenizer_config.json",
            r#"{"eos_token": "</s>", "added_tokens_decoder": {
                "2": {"content": "</s>"}, "128131": {"content": "<|im_end|>"}}}"#,
        ),
    ]);
    assert_eq!(read_eos_token_ids(declared.path()), vec![2, 128131]);
}
