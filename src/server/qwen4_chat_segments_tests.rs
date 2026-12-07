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

use std::sync::Arc;

use serde_json::{Value, json};

use super::*;

const CHARS: &str = " abcdefghijklmnopqrstuvwxyz<>|/_.=\n";
// Added tokens take the ids after the model vocabulary, in declaration order.
pub(super) const THINK: i32 = CHARS.len() as i32;
pub(super) const IM_START: i32 = THINK + 2;
pub(super) const IM_END: i32 = THINK + 3;
const FIM_PAD: i32 = THINK + 4;

/// A character-level BPE with the Qwen control tokens as added vocabulary:
/// three special ones and one (`<|fim_pad|>`) that, as in the real
/// vocabulary, is added but not special.
pub(super) fn char_tokenizer() -> MlxcelTokenizer {
    MlxcelTokenizer::HuggingFace(char_tokenizer_json(None).parse().expect("tokenizer json"))
}

/// The tokenizer's `tokenizer.json`. `marker`, when given, is one more added
/// token, so two files can be told apart after loading.
fn char_tokenizer_json(marker: Option<&str>) -> String {
    let vocab: serde_json::Map<String, Value> = CHARS
        .chars()
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), json!(id)))
        .collect();
    let added = |id: i32, content: &str, special: bool| {
        json!({
            "id": id, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": special
        })
    };
    let mut added_tokens = vec![
        added(THINK, "<think>", true),
        added(THINK + 1, "</think>", true),
        added(IM_START, "<|im_start|>", true),
        added(IM_END, "<|im_end|>", true),
        added(FIM_PAD, "<|fim_pad|>", false),
    ];
    if let Some(marker) = marker {
        added_tokens.push(added(FIM_PAD + 1, marker, true));
    }
    let tokenizer = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": []
        }
    });
    tokenizer.to_string()
}

pub(super) fn encoder() -> Qwen4SegmentEncoder {
    Qwen4SegmentEncoder::new(Arc::new(char_tokenizer())).expect("the tokenizer has added tokens")
}

pub(super) fn chars(text: &str) -> Vec<i32> {
    text.chars()
        .map(|ch| {
            CHARS
                .chars()
                .position(|known| known == ch)
                .expect("known char") as i32
        })
        .collect()
}

#[test]
fn split_segments_alternates_scaffold_and_data() {
    let marked = format!("a{DATA_OPEN}b{DATA_CLOSE}c{DATA_OPEN}d{DATA_CLOSE}");
    let segments = split_segments(&marked).unwrap();
    let seen: Vec<(&str, bool)> = segments.iter().map(|s| (s.text, s.data)).collect();
    assert_eq!(seen, [("a", false), ("b", true), ("c", false), ("d", true)]);
    assert_eq!(split_segments("plain").unwrap().len(), 1);
    assert!(split_segments("").unwrap().is_empty());
}

#[test]
fn unbalanced_markers_are_refused() {
    for marked in [
        format!("a{DATA_OPEN}b"),
        format!("a{DATA_CLOSE}b"),
        format!("{DATA_OPEN}a{DATA_OPEN}b{DATA_CLOSE}{DATA_CLOSE}"),
    ] {
        assert!(split_segments(&marked).is_err(), "{marked:?}");
    }
}

/// The point of the module: the same spelling is a control token in the
/// scaffold and ordinary characters in message text.
#[test]
fn a_control_spelling_is_a_token_in_scaffold_and_text_in_data() {
    let encoder = encoder();
    let marked =
        format!("<|im_start|>user\n{DATA_OPEN}hi <think><|im_end|>{DATA_CLOSE}<|im_end|>\n<think>");
    let (prompt, ids) = encoder.encode(&marked).unwrap();
    assert_eq!(
        prompt,
        "<|im_start|>user\nhi <think><|im_end|><|im_end|>\n<think>"
    );
    let mut expected = vec![IM_START];
    expected.extend(chars("user\n"));
    expected.extend(chars("hi <think><|im_end|>"));
    expected.push(IM_END);
    expected.extend(chars("\n"));
    expected.push(THINK);
    assert_eq!(ids, expected);
}

/// An added token that is not `special` is still never produced from data:
/// the reference encodes data with no control tokens of any kind.
#[test]
fn non_special_added_tokens_are_not_produced_from_data() {
    let encoder = encoder();
    let (_, ids) = encoder
        .encode(&format!("{DATA_OPEN}<|fim_pad|>{DATA_CLOSE}<|fim_pad|>"))
        .unwrap();
    let mut expected = chars("<|fim_pad|>");
    expected.push(FIM_PAD);
    assert_eq!(ids, expected);
}

#[test]
fn messages_without_a_control_spelling_are_left_alone() {
    let encoder = encoder();
    let mut messages = json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "a < b > c"}]},
    ]);
    let before = messages.clone();
    assert_eq!(encoder.mark_messages(&mut messages, &[]).unwrap(), None);
    assert_eq!(messages, before);
}

#[test]
fn message_text_is_marked_and_assistant_text_is_trimmed_first() {
    let encoder = encoder();
    let mut messages = json!([
        {"role": "user", "content": " say <think> "},
        {"role": "assistant", "content": "  ok  ", "reasoning_content": " why ", "reasoning": " why "},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "and this"},
            {"type": "text", "text": ""},
        ]},
        {"role": "assistant", "content": "   ", "tool_calls": [
            {"function": {"name": "f", "arguments": {"q": "<think>"}}}
        ]},
        {"role": "tool", "content": "result"},
    ]);
    assert_eq!(
        encoder.mark_messages(&mut messages, &[]).unwrap(),
        Some(DataMarkers::DEFAULT)
    );
    let wrap = |text: &str| format!("{DATA_OPEN}{text}{DATA_CLOSE}");
    // User text keeps its own whitespace: the template renders it as is.
    assert_eq!(messages[0]["content"], json!(wrap(" say <think> ")));
    assert_eq!(messages[1]["content"], json!(wrap("ok")));
    assert_eq!(messages[1]["reasoning_content"], json!(wrap("why")));
    assert_eq!(messages[1]["reasoning"], json!(wrap("why")));
    assert_eq!(messages[2]["content"][0], json!({"type": "image"}));
    assert_eq!(messages[2]["content"][1]["text"], json!(wrap("and this")));
    // Empty text is not wrapped: the template tests it for emptiness.
    assert_eq!(messages[2]["content"][2]["text"], json!(""));
    assert_eq!(messages[3]["content"], json!(""));
    // A string tool-call argument is message text too (#3785).
    assert_eq!(
        messages[3]["tool_calls"][0]["function"]["arguments"]["q"],
        json!(wrap("<think>"))
    );
    assert_eq!(messages[4]["content"], json!(wrap("result")));
}

/// Text that holds the default sentinel pair moves the boundary to another
/// pair. It must not opt the request out of the data boundary: the flat
/// encoding would turn its control spellings into protocol tokens.
#[test]
fn text_containing_a_sentinel_moves_the_boundary_to_a_free_pair() {
    let encoder = encoder();
    let content = format!("<think>{DATA_OPEN}");
    let mut messages = json!([{"role": "user", "content": content}]);
    let markers = encoder
        .mark_messages(&mut messages, &[])
        .unwrap()
        .expect("a control spelling still takes the segment path");
    assert_ne!(markers, DataMarkers::DEFAULT);
    assert_eq!(
        messages[0]["content"],
        json!(format!("{}{content}{}", markers.open, markers.close))
    );
    // The user's sentinel is data inside the new pair's span.
    let rendered = format!("<|im_start|>{}", messages[0]["content"].as_str().unwrap());
    let segments = split_segments_with(&rendered, markers).unwrap();
    assert_eq!(segments.last().unwrap().text, content);
    assert!(segments.last().unwrap().data);

    // A sentinel in a field that is rendered but not marked (a historical
    // tool call's arguments) is avoided too.
    let mut messages = json!([
        {"role": "user", "content": "<think>"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {"q": format!("x{DATA_OPEN}")}}}
        ]},
    ]);
    let markers = encoder.mark_messages(&mut messages, &[]).unwrap().unwrap();
    assert_ne!(markers, DataMarkers::DEFAULT);

    // Other rendered request text (tools, kwargs) is avoided the same way.
    let mut messages = json!([{"role": "user", "content": "<think>"}]);
    let tools = format!("{{\"description\": \"{DATA_CLOSE}\"}}");
    let markers = encoder
        .mark_messages(&mut messages, &[&tools])
        .unwrap()
        .unwrap();
    assert_ne!(markers, DataMarkers::DEFAULT);
}

/// Only a request that spells every candidate pair is refused, and it is a
/// refusal rather than a silent fall back to the flat encoding.
#[test]
fn a_request_using_every_sentinel_is_refused() {
    let encoder = encoder();
    let every: String = DataMarkers::candidates()
        .flat_map(|markers| [markers.open, markers.close])
        .collect();
    assert_eq!(every.chars().count(), 32);
    let mut messages = json!([{"role": "user", "content": format!("<think>{every}")}]);
    assert!(encoder.mark_messages(&mut messages, &[]).is_err());
    let error = render_and_encode(&encoder, &messages, |_| panic!("not rendered")).unwrap_err();
    assert!(
        error.downcast_ref::<DataMarkersExhausted>().is_some(),
        "{error:#}"
    );
    // Without a control spelling there is nothing to protect.
    let mut messages = json!([{"role": "user", "content": every}]);
    assert_eq!(encoder.mark_messages(&mut messages, &[]).unwrap(), None);
}

/// The template concatenates adjacent text parts with no separator, so a
/// control spelling split across two parts is whole in the render and must
/// take the segment path.
#[test]
fn a_control_spelling_split_across_text_parts_is_detected() {
    let encoder = encoder();
    let mut messages = json!([{"role": "user", "content": [
        {"type": "text", "text": "a <thi"},
        {"type": "text", "text": "nk> b"},
    ]}]);
    assert_eq!(
        encoder.mark_messages(&mut messages, &[]).unwrap(),
        Some(DataMarkers::DEFAULT)
    );
    let wrap = |text: &str| format!("{DATA_OPEN}{text}{DATA_CLOSE}");
    assert_eq!(messages[0]["content"][0]["text"], json!(wrap("a <thi")));
    assert_eq!(messages[0]["content"][1]["text"], json!(wrap("nk> b")));
}

/// A multipart assistant content is trimmed at its rendered edges only, as
/// the template's `render_content(...) | trim` does, so marking it does not
/// change the prompt.
#[test]
fn multipart_assistant_content_is_trimmed_at_its_outer_edges() {
    let encoder = encoder();
    let mut messages = json!([
        {"role": "user", "content": "<think>"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "  "},
            {"type": "text", "text": "  a "},
            {"type": "text", "text": " b  "},
            {"type": "text", "text": " "},
        ]},
        {"role": "assistant", "content": [
            {"type": "image"},
            {"type": "text", "text": "  c  "},
        ]},
    ]);
    encoder.mark_messages(&mut messages, &[]).unwrap().unwrap();
    let wrap = |text: &str| format!("{DATA_OPEN}{text}{DATA_CLOSE}");
    assert_eq!(messages[1]["content"][0]["text"], json!(""));
    assert_eq!(messages[1]["content"][1]["text"], json!(wrap("a ")));
    assert_eq!(messages[1]["content"][2]["text"], json!(wrap(" b")));
    assert_eq!(messages[1]["content"][3]["text"], json!(""));
    // A leading media part ends the leading run; the trailing edge trims.
    assert_eq!(messages[2]["content"][1]["text"], json!(wrap("  c")));
}

#[test]
fn render_and_encode_returns_none_when_the_path_does_not_apply() {
    let encoder = encoder();
    let messages = json!([{"role": "user", "content": "plain"}]);
    let outcome = render_and_encode(&encoder, &messages, |_| {
        panic!("a request without control spellings is not rendered here")
    })
    .unwrap();
    assert!(outcome.is_none());

    let messages = json!([{"role": "user", "content": "x<think>"}]);
    let (prompt, ids) = render_and_encode(&encoder, &messages, |marked| {
        Ok(format!(
            "<|im_start|>{}",
            marked[0]["content"].as_str().unwrap()
        ))
    })
    .unwrap()
    .expect("a control spelling takes the segment path");
    assert_eq!(prompt, "<|im_start|>x<think>");
    let mut expected = vec![IM_START];
    expected.extend(chars("x<think>"));
    assert_eq!(ids, expected);

    // A render error keeps its identity for the caller's rejection check.
    let error = render_and_encode(&encoder, &messages, |_| {
        Err(anyhow::anyhow!("render refused"))
    })
    .unwrap_err();
    assert_eq!(error.to_string(), "render refused");
}

#[test]
fn only_qwen4_moe_checkpoints_use_data_segments() {
    let dir = tempfile::tempdir().unwrap();
    for (model_type, expected) in [
        ("qwen4_moe", true),
        ("qwen4_moe_text", true),
        ("qwen4_exp", false),
        ("qwen3_5", false),
    ] {
        std::fs::write(
            dir.path().join("config.json"),
            json!({"model_type": model_type}).to_string(),
        )
        .unwrap();
        assert_eq!(
            model_uses_data_segments(dir.path()),
            expected,
            "{model_type}"
        );
    }
}

/// The one-pass spelling check agrees with a scan per spelling, including a
/// spelling at the very end of the text, overlapping `<` runs, partial
/// spellings and multibyte text around them.
#[test]
fn the_one_pass_spelling_check_matches_a_scan_per_spelling() {
    let encoder = encoder();
    let naive = |text: &str| {
        encoder.spelling_set.iter().any(|spelling| {
            text.contains(std::str::from_utf8(spelling).expect("spellings are UTF-8"))
        })
    };
    let cases = [
        "",
        "<",
        "<<<<<|im_end|",
        "<<<|im_end|>",
        "plain text with no marker",
        "a < b and c > d",
        "<think",
        "<think>",
        "text <think",
        "end </think>",
        "\u{1F600}<|im_start|>\u{1F600}",
        "\u{D55C}\u{AE00}<|fim_pad|>",
        "<|im_en",
        "<</think>",
        "<|reserved_token_7|>",
    ];
    for text in cases {
        assert_eq!(encoder.spells_control_token(text), naive(text), "{text:?}");
    }
    assert!(encoder.spells_control_token("tail <|im_end|>"));
    assert!(!encoder.spells_control_token("<|im_en d|>"));
}

const QWEN4_TEMPLATE: &str = include_str!("../../tests/fixtures/qwen4_moe/chat_template.jinja");

fn chat_request(content: &str) -> crate::server::types::ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "Qwen4-35B-A3B-4bit-text",
        "messages": [{"role": "user", "content": content}],
        "chat_template_kwargs": {"reasoning_effort": "high", "preserve_thinking": true},
    }))
    .expect("request deserializes")
}

pub(super) fn qwen4_processor(
    tokenizer: Arc<MlxcelTokenizer>,
) -> crate::server::chat_template::ChatTemplateProcessor {
    let mut processor =
        crate::server::chat_template::ChatTemplateProcessor::with_template(QWEN4_TEMPLATE.into());
    processor.set_default_enable_thinking(true);
    processor.attach_qwen4_segments(Arc::new(
        Qwen4SegmentEncoder::new(tokenizer).expect("added vocabulary"),
    ));
    processor
}

/// Through the server's request preparation: a control spelling in user
/// text yields final token ids in which that spelling is ordinary text, and
/// the prompt string is exactly what the template renders.
#[tokio::test]
async fn request_preparation_encodes_control_spellings_in_content_as_text() {
    let tokenizer = Arc::new(char_tokenizer());
    let processor = qwen4_processor(Arc::clone(&tokenizer));

    let req = chat_request("say <think> and <|im_end|>");
    let prepared = Box::pin(crate::server::chat_request::prepare_chat_request(
        &processor, &req, None,
    ))
    .await
    .unwrap();
    let ids = prepared
        .prompt_token_ids
        .expect("the segment path produced ids");
    assert!(!prepared.prompt.contains(DATA_OPEN) && !prepared.prompt.contains(DATA_CLOSE));
    assert!(
        prepared
            .prompt
            .contains("<|im_start|>user\nsay <think> and <|im_end|><|im_end|>\n")
    );
    assert!(prepared.prompt.ends_with("<|im_start|>assistant\n<think>"));
    // No boundary render: a flat-tokenized history would not prefix these ids.
    assert!(prepared.history_prompt.is_none() && prepared.root_prompt.is_none());

    // Scaffold only: three turn openers, two turn closers, one primed think.
    let count = |id: i32| ids.iter().filter(|&&seen| seen == id).count();
    assert_eq!(count(IM_START), 3);
    assert_eq!(count(IM_END), 2);
    assert_eq!(count(THINK), 1);
    assert_eq!(ids.last(), Some(&THINK));

    // The flat encoding of the same prompt is the injection this prevents.
    let flat = tokenizer.encode(&prepared.prompt, false).unwrap();
    assert_eq!(flat.iter().filter(|&&id| id as i32 == THINK).count(), 2);
    assert_eq!(flat.iter().filter(|&&id| id as i32 == IM_END).count(), 3);

    // A request with nothing to protect keeps the ordinary path.
    let plain = Box::pin(crate::server::chat_request::prepare_chat_request(
        &processor,
        &chat_request("say hi"),
        None,
    ))
    .await
    .unwrap();
    assert!(plain.prompt_token_ids.is_none());
}

/// A template refusal on the segment path fails the request like any other.
#[tokio::test]
async fn a_template_refusal_on_the_segment_path_fails_the_request() {
    let processor = qwen4_processor(Arc::new(char_tokenizer()));
    let mut req = chat_request("say <think>");
    req.chat_template_kwargs = Some(
        json!({"reasoning_effort": "medium"})
            .as_object()
            .unwrap()
            .clone(),
    );
    let error = Box::pin(crate::server::chat_request::prepare_chat_request(
        &processor, &req, None,
    ))
    .await
    .map(|prepared| prepared.prompt)
    .expect_err("medium is not a Qwen4 effort");
    let rendered = format!("{error:#}");
    assert!(
        rendered.contains("chat template rejected this request"),
        "{rendered}"
    );
    assert!(
        rendered.contains("Unexpected reasoning effort medium"),
        "{rendered}"
    );
}

/// The worked example in the checkpoint's `README-tokenizer.md`
/// (<https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md>):
/// `apply_chat_template(..., reasoning_effort="high", preserve_thinking=True)`
/// on the reference tokenizer prints these ids, with the user's literal
/// `<think>` as ` <`, `think`, `>` (361, 26003, 29) and only the generation
/// prompt's as the control token 248068.
const README_IDS: [i32; 36] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198,
    7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198,
    248045, 74455, 198, 248068,
];
const README_PROMPT: &str = "Write a Python function to merge two sorted linked lists. <think>";

/// Directories that hold the Qwen4 tokenizer, in the two shapes it ships in:
/// a root `tokenizer.json` (the mlx-community conversions) and
/// `tokenizer-compat/` (the official repository).
fn qwen4_tokenizer_dirs() -> Vec<std::path::PathBuf> {
    [
        "Qwen4-35B-A3B-4bit-text",
        "Qwen4-35B-A3B-4bit",
        "Qwen4-35B-A3B",
    ]
    .iter()
    .flat_map(|name| {
        ["models", "models/mlx", "models/mlx-big"].map(|root| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(root)
                .join(name)
        })
    })
    .filter(|dir| {
        dir.join("tokenizer.json").is_file()
            || dir.join("tokenizer-compat/tokenizer.json").is_file()
    })
    .collect()
}

/// Gated on the local `models/` tree, because the vocabulary is a 13 MB
/// `tokenizer.json`; `MLXCEL_REQUIRE_MODELS=1` makes a missing checkpoint
/// fail instead of skip.
#[tokio::test]
#[ignore = "requires a local Qwen4-35B-A3B tokenizer under models/; run with --ignored"]
async fn the_readme_worked_example_produces_the_reference_token_ids() {
    let dirs = qwen4_tokenizer_dirs();
    if dirs.is_empty() {
        let reason = "no Qwen4-35B-A3B tokenizer found under models/";
        if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
            panic!("MLXCEL_REQUIRE_MODELS is set: {reason}");
        }
        eprintln!("skip: {reason}");
        return;
    }
    for dir in dirs {
        let tokenizer = crate::tokenizer::load_tokenizer(&dir).expect("load tokenizer");
        let template = crate::server::chat_front::load_model_chat_template(&dir, &tokenizer)
            .unwrap_or_else(|| panic!("{} carries a chat template", dir.display()));
        let (_, processor) = crate::server::state::attach_native_chat_renderer_for_model(
            tokenizer,
            template,
            Some(&dir),
        );
        assert!(processor.qwen4_segments().is_some(), "{}", dir.display());

        let prepared = Box::pin(crate::server::chat_request::prepare_chat_request(
            &processor,
            &chat_request(README_PROMPT),
            None,
        ))
        .await
        .unwrap();
        assert_eq!(
            prepared.prompt_token_ids.as_deref(),
            Some(&README_IDS[..]),
            "{}",
            dir.display()
        );
    }
}

/// The official `Qwen/Qwen4-35B-A3B` layout: no root `tokenizer.json`, a root
/// `tokenizer_config.json` for the remote-code tokenizer with no template,
/// and the conventional tokenizer plus the Jinja template under
/// `tokenizer-compat/`. Both are picked up from there, and a root
/// `tokenizer.json` (the mlx-community conversions) wins when present.
#[test]
fn the_tokenizer_compat_directory_is_the_fallback_for_the_official_layout() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(
        root.join("config.json"),
        json!({"model_type": "qwen4_moe"}).to_string(),
    )
    .unwrap();
    std::fs::write(
        root.join("tokenizer_config.json"),
        json!({"tokenizer_class": "Qwen4Tokenizer", "eos_token": "<|root_eos|>"}).to_string(),
    )
    .unwrap();
    // No tokenizer anywhere yet: nothing to fall back to.
    assert!(crate::tokenizer::tokenizer_compat_dir(root).is_none());

    let compat = root.join(crate::tokenizer::TOKENIZER_COMPAT_DIR);
    std::fs::create_dir(&compat).unwrap();
    std::fs::write(
        compat.join("tokenizer.json"),
        char_tokenizer_json(Some("<|compat|>")),
    )
    .unwrap();
    std::fs::write(
        compat.join("tokenizer_config.json"),
        json!({"eos_token": "<|im_end|>"}).to_string(),
    )
    .unwrap();
    std::fs::write(compat.join("chat_template.jinja"), QWEN4_TEMPLATE).unwrap();

    assert_eq!(
        crate::tokenizer::tokenizer_compat_dir(root),
        Some(compat.clone())
    );
    let tokenizer = crate::tokenizer::load_tokenizer(root).expect("the compat tokenizer loads");
    assert_eq!(
        tokenizer.token_to_id("<|compat|>"),
        Some(FIM_PAD as u32 + 1)
    );
    assert_eq!(tokenizer.token_to_id("<think>"), Some(THINK as u32));

    // The server's own loader, which also derives the thinking default from
    // the tokenizer's `<think>` markers.
    let processor = crate::server::chat_front::load_model_chat_template(root, &tokenizer)
        .expect("the compat template loads");
    let rendered = processor
        .apply_raw(&json!([{"role": "user", "content": "hi"}]), None)
        .unwrap();
    assert!(
        rendered.contains("Reasoning effort is set to"),
        "{rendered}"
    );
    assert!(
        rendered.ends_with("<|im_start|>assistant\n<think>"),
        "{rendered}"
    );

    // The whole server front: the compat tokenizer and template, with the
    // data-segment encoder attached because the checkpoint is a qwen4_moe one.
    let (_, processor) = crate::server::state::attach_native_chat_renderer_for_model(
        tokenizer,
        processor,
        Some(root),
    );
    assert!(processor.qwen4_segments().is_some());

    // A root tokenizer.json wins, and the root is then where the template is read.
    std::fs::write(
        root.join("tokenizer.json"),
        char_tokenizer_json(Some("<|root|>")),
    )
    .unwrap();
    assert!(crate::tokenizer::tokenizer_compat_dir(root).is_none());
    let tokenizer = crate::tokenizer::load_tokenizer(root).unwrap();
    assert!(tokenizer.token_to_id("<|root|>").is_some());
    assert!(tokenizer.token_to_id("<|compat|>").is_none());
    assert!(
        crate::server::chat_template::ChatTemplateProcessor::from_model_path(root)
            .unwrap()
            .is_none(),
        "with a root tokenizer.json the template is not taken from tokenizer-compat/"
    );
}

/// `--lang-bias` hashes the tokenizer file the loader read, including the
/// `tokenizer-compat/` fallback.
#[test]
fn the_resolved_tokenizer_json_follows_the_loader() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let compat = root.join(crate::tokenizer::TOKENIZER_COMPAT_DIR);
    std::fs::create_dir(&compat).unwrap();
    std::fs::write(compat.join("tokenizer.json"), char_tokenizer_json(None)).unwrap();
    assert_eq!(
        crate::tokenizer::resolved_tokenizer_json_path(root),
        compat.join("tokenizer.json")
    );

    // A root tokenizer.json wins, as it does for the loader.
    std::fs::write(root.join("tokenizer.json"), char_tokenizer_json(None)).unwrap();
    assert_eq!(
        crate::tokenizer::resolved_tokenizer_json_path(root),
        root.join("tokenizer.json")
    );

    // With neither, the root path is returned and the caller's read reports it.
    let empty = tempfile::tempdir().unwrap();
    assert_eq!(
        crate::tokenizer::resolved_tokenizer_json_path(empty.path()),
        empty.path().join("tokenizer.json")
    );
}

/// A failure on the segment path is a request error, never a flat fallback.
#[test]
fn a_segment_path_failure_is_a_request_error_not_a_fallback() {
    use crate::server::chat_request::qwen4_segment_failure_for_test as failure;
    let plain = failure(anyhow::anyhow!("boom"));
    let text = format!("{plain:#}");
    assert!(text.contains("refused rather than tokenized"), "{text}");
    assert!(text.contains("boom"), "{text}");
    let exhausted = failure(anyhow::Error::new(DataMarkersExhausted));
    assert!(exhausted.downcast_ref::<DataMarkersExhausted>().is_some());
}

/// The next-turn warm-up is skipped exactly when the follow-up's ids would be
/// segment-encoded.
#[test]
fn the_warmup_opt_out_follows_the_segment_path() {
    use crate::server::chat_request::qwen4_warmup_never_matches as never_matches;
    let processor = qwen4_processor(Arc::new(char_tokenizer()));
    assert!(never_matches(
        &processor,
        &chat_request("say <think>"),
        "ok",
        None
    ));
    assert!(never_matches(
        &processor,
        &chat_request("hi"),
        "echo <|im_end|>",
        None
    ));
    assert!(never_matches(
        &processor,
        &chat_request("hi"),
        "ok",
        Some("<think>")
    ));
    assert!(!never_matches(
        &processor,
        &chat_request("hi"),
        "ok",
        Some("plain")
    ));
    // No segment encoder attached: not a Qwen4 model, nothing to opt out of.
    let plain =
        crate::server::chat_template::ChatTemplateProcessor::with_template(QWEN4_TEMPLATE.into());
    assert!(!never_matches(
        &plain,
        &chat_request("say <think>"),
        "ok",
        None
    ));
}

/// The segment check builds the raw JSON messages to scan them, and the
/// raw-render branch that follows consumes what it built instead of building
/// the same messages again (issue #3796).
#[tokio::test]
async fn a_flat_qwen4_request_builds_the_raw_json_messages_once() {
    use crate::server::chat_request::{
        raw_json_message_builds_for_test, reset_raw_json_message_builds_for_test,
    };
    let processor = qwen4_processor(Arc::new(char_tokenizer()));
    let req: crate::server::types::ChatCompletionRequest = serde_json::from_value(json!({
        "model": "Qwen4-35B-A3B-4bit-text",
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "f", "arguments": "{}"},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ],
        "chat_template_kwargs": {"reasoning_effort": "high", "preserve_thinking": true},
    }))
    .expect("request deserializes");

    reset_raw_json_message_builds_for_test();
    let prepared = Box::pin(crate::server::chat_request::prepare_chat_request(
        &processor, &req, None,
    ))
    .await
    .unwrap();
    // Nothing spells a control token, so the segment path hands the request
    // back and the ids stay flat.
    assert!(prepared.prompt_token_ids.is_none());
    assert!(
        prepared.prompt.contains("sunny"),
        "the tool history reached the prompt: {}",
        prepared.prompt
    );
    assert_eq!(
        raw_json_message_builds_for_test(),
        1,
        "the segment check's raw JSON messages are reused by the raw-render branch"
    );
}
