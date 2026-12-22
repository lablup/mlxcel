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

use super::*;

fn vocab(entries: &'static [(&'static str, i32)]) -> impl Fn(&str) -> Option<i32> {
    move |text| {
        entries
            .iter()
            .find(|(content, _)| *content == text)
            .map(|(_, id)| *id)
    }
}

/// The ids each migrated MLX `eos_token_ids` override returned before the
/// table existed (#4190). The overrides now return `canonical_stop_ids`, so
/// this pins them unchanged.
#[test]
fn canonical_ids_match_the_former_mlx_overrides() {
    let cases: &[(&str, &[i32])] = &[
        ("gemma", &[1, 107]),
        ("gemma2", &[1, 107]),
        ("gemma3", &[0, 1, 106]),
        ("gemma3_text", &[0, 1, 106]),
        ("qwen2_vl", &[151645, 151643]),
        ("qwen2_5_vl", &[151645, 151643]),
        ("qwen3", &[151643, 151645]),
        ("qwen3_vl", &[151645, 151643]),
        ("qwen3_moe", &[151645]),
        ("qwen3_next", &[151645]),
        ("qwen2_moe", &[151643]),
        ("molmo", &[151643, 151645]),
        ("molmo2", &[151645, 151643]),
        ("minicpm", &[2]),
        ("minicpm3", &[2]),
        ("internlm3", &[2]),
        ("mixtral", &[2]),
        ("seed_oss", &[2]),
        ("smollm3", &[2]),
        ("mimo", &[2]),
        ("exaone", &[0]),
        ("olmo2", &[100257]),
        ("olmo3", &[100257]),
        ("olmoe", &[50279]),
        ("starcoder2", &[0]),
        ("cohere", &[255001]),
        ("phi3", &[32000, 32007]),
        ("jamba", &[519]),
        ("nemotron_h", &[11]),
    ];
    for (model_type, expected) in cases {
        assert_eq!(
            canonical_stop_ids(model_type),
            expected.to_vec(),
            "model_type {model_type}"
        );
    }
}

/// StableLM and Falcon-Mamba have no reference id for `<|im_end|>`, and
/// unknown families have no tokens, so neither gains a canonical id.
#[test]
fn lookup_only_and_unknown_families_have_no_canonical_ids() {
    for model_type in ["stablelm", "falcon_mamba", "llama", "qwen2", ""] {
        assert!(canonical_stop_ids(model_type).is_empty(), "{model_type}");
    }
}

/// A Gemma 3 checkpoint declares only `<eos>`; the turn end `<end_of_turn>`
/// comes from the family table through the tokenizer.
#[test]
fn gemma3_vocabulary_resolves_end_of_turn() {
    let lookup = vocab(&[("<pad>", 0), ("<eos>", 1), ("<end_of_turn>", 106)]);
    assert_eq!(
        resolve_stop_ids(&[1], "gemma3_text", &lookup),
        vec![1, 0, 106]
    );
    assert_eq!(resolve_stop_ids(&[1], "gemma3", &lookup), vec![1, 0, 106]);
}

/// The ids come from the checkpoint's vocabulary, not the reference one.
#[test]
fn resolution_uses_the_checkpoint_vocabulary() {
    let lookup = vocab(&[("<eos>", 7), ("<end_of_turn>", 9)]);
    assert_eq!(resolve_stop_ids(&[], "gemma3", &lookup), vec![7, 9]);
}

/// StableLM 2 and Falcon-Mamba instruct use ChatML but declare only the
/// end-of-text token; `<|im_end|>` is resolved through their tokenizers.
#[test]
fn chatml_vocabularies_resolve_im_end() {
    let stablelm = vocab(&[("<|endoftext|>", 100257), ("<|im_end|>", 100278)]);
    assert_eq!(
        resolve_stop_ids(&[100257], "stablelm", &stablelm),
        vec![100257, 100278]
    );
    let falcon_mamba = vocab(&[("<|end_of_text|>", 11), ("<|im_end|>", 10)]);
    assert_eq!(
        resolve_stop_ids(&[11], "falcon_mamba", &falcon_mamba),
        vec![11, 10]
    );
}

/// A token the tokenizer lacks is skipped, and a legacy id is never applied
/// through a lookup.
#[test]
fn unresolved_tokens_and_legacy_ids_are_skipped() {
    let empty = |_: &str| None;
    assert_eq!(resolve_stop_ids(&[5], "stablelm", &empty), vec![5]);
    assert_eq!(resolve_stop_ids(&[], "gemma3", &empty), Vec::<i32>::new());
    let any = |_: &str| Some(2);
    assert_eq!(resolve_stop_ids(&[128012], "smollm3", &any), vec![128012]);
    assert_eq!(resolve_stop_ids(&[42], "exaone", &any), vec![42]);
}

/// Declared ids keep their order and duplicates are dropped.
#[test]
fn declared_ids_come_first_without_duplicates() {
    let lookup = vocab(&[("<|endoftext|>", 151643), ("<|im_end|>", 151645)]);
    assert_eq!(
        resolve_stop_ids(&[151645, 7, 151645], "qwen3", &lookup),
        vec![151645, 7, 151643]
    );
    assert_eq!(resolve_stop_ids(&[3, 4], "llama", &lookup), vec![3, 4]);
}
