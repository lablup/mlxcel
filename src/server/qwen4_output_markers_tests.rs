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

//! Qwen4 thinking markers on the output side (#3796), on both tokenizer
//! paths: the synthetic `tokenizer.json` (one token per character) and a
//! synthetic Qwen4 tiktoken vocabulary (one rank per printable ASCII byte).
//! A reply's ids are decoded one token at a time for the streamed path, as
//! the detokenizer does, and as a whole for the non-streamed one.

use crate::server::qwen4_output_markers::{
    LiteralThinkMask, ShapingText, ThinkControls, control_marker_ranges, feed_with_provenance,
    free_private_use_char, stream_controls,
};
use crate::server::tool_calls::stream_filter::{FilterOutput, StreamFilter};
use crate::server::tool_calls::types::{ParsedToolCall, ToolCallParseResult};
use crate::tokenizer::{MlxcelTokenizer, ThinkingMarkers};

/// One tokenizer path and its `<think>` / `</think>` control ids.
struct Path {
    name: &'static str,
    tokenizer: MlxcelTokenizer,
    open: i32,
    close: i32,
    _dir: Option<tempfile::TempDir>,
}

impl Path {
    /// Ordinary pieces that spell `text`, never a control token.
    fn text(&self, text: &str) -> Vec<i32> {
        match self.tokenizer.tiktoken() {
            Some(tiktoken) => tiktoken
                .encode_without_special_parsing(text)
                .unwrap()
                .into_iter()
                .map(|id| id as i32)
                .collect(),
            None => chars(text),
        }
    }

    fn controls(&self) -> ThinkControls {
        let markers = ThinkingMarkers {
            think_start: Some("<think>".into()),
            think_end: Some("</think>".into()),
            think_start_tokens: Some(vec![self.open as u32]),
            think_end_tokens: Some(vec![self.close as u32]),
            ..ThinkingMarkers::default()
        };
        ThinkControls::for_model(true, &markers).expect("Qwen4 controls")
    }

    fn decode(&self, ids: &[i32]) -> String {
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.tokenizer.decode(&ids, false).unwrap()
    }
}

/// A Qwen4 tiktoken directory: `\n` and printable ASCII as single-byte
/// ranks (0..96), then the 276-slot control block from 96.
fn tiktoken_path() -> Path {
    use base64::Engine;
    let dir = tempfile::tempdir().unwrap();
    let bytes: Vec<u8> = std::iter::once(b'\n').chain(0x20..=0x7E).collect();
    let mut vocab = String::new();
    for (rank, byte) in bytes.iter().enumerate() {
        let token = base64::engine::general_purpose::STANDARD.encode([*byte]);
        vocab.push_str(&format!("{token} {rank}\n"));
    }
    std::fs::write(dir.path().join("tiktoken.model"), vocab).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({"model_type": "qwen4_moe"}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::json!({
            "eos_token": "<|im_end|>",
            "added_tokens_decoder": {
                "97": {"content": "<|im_start|>", "special": true},
                "98": {"content": "<|im_end|>", "special": true},
                "99": {"content": "<think>", "special": true},
                "100": {"content": "</think>", "special": true},
            },
        })
        .to_string(),
    )
    .unwrap();
    let tokenizer = crate::tokenizer::load_tokenizer(dir.path()).unwrap();
    assert!(tokenizer.tiktoken().is_some());
    Path {
        name: "tiktoken",
        tokenizer,
        open: 99,
        close: 100,
        _dir: Some(dir),
    }
}

/// Characters of the `tokenizer.json` fixture, one token each.
const CHARS: &str = " abcdefghijklmnopqrstuvwxyz<>|/_";

/// A character-level `tokenizer.json` with `<think>` / `</think>` as added
/// special tokens after the characters, and a `Fuse` decoder so a decode
/// concatenates pieces as the byte-level decoder of the real vocabulary does.
fn tokenizer_json_path() -> Path {
    let vocab: serde_json::Map<String, serde_json::Value> = CHARS
        .chars()
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), serde_json::json!(id)))
        .collect();
    let open = CHARS.len() as i32;
    let added = |id: i32, content: &str| {
        serde_json::json!({
            "id": id, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        })
    };
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [added(open, "<think>"), added(open + 1, "</think>")],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": []
        }
    });
    Path {
        name: "tokenizer.json",
        tokenizer: MlxcelTokenizer::HuggingFace(json.to_string().parse().expect("tokenizer json")),
        open,
        close: open + 1,
        _dir: None,
    }
}

fn chars(text: &str) -> Vec<i32> {
    text.chars()
        .map(|ch| {
            CHARS
                .chars()
                .position(|known| known == ch)
                .expect("known char") as i32
        })
        .collect()
}

fn paths() -> Vec<Path> {
    vec![tokenizer_json_path(), tiktoken_path()]
}

/// The streamed `(reasoning, content)` of `ids`, one token per event.
fn stream(
    path: &Path,
    controls: Option<&ThinkControls>,
    ids: &[i32],
    primed: bool,
) -> (String, String) {
    let mut filter = if primed {
        StreamFilter::new_primed_open_thinking()
    } else {
        StreamFilter::new()
    };
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut absorb = |out: FilterOutput| {
        reasoning.push_str(out.reasoning.as_deref().unwrap_or_default());
        content.push_str(out.content.as_deref().unwrap_or_default());
    };
    for &id in ids {
        let piece = path.decode(&[id]);
        absorb(feed_with_provenance(
            controls,
            &mut filter,
            &piece,
            Some(id),
        ));
    }
    absorb(filter.flush());
    (reasoning, content)
}

/// The non-streamed chat reply of `ids`: `(reasoning_content, content)`.
fn chat_reply(
    path: &Path,
    controls: Option<&ThinkControls>,
    ids: &[i32],
    primed: bool,
) -> (String, String) {
    let raw = path.decode(ids);
    let shaping = ShapingText::new(controls, &path.tokenizer, ids, &raw, 0);
    let mut shaped = crate::server::routes::chat::shape_plain_chat_reply(
        &shaping.text,
        primed,
        false,
        crate::server::ReasoningFormat::DeepSeek,
    );
    shaping.unmask_shaped(&mut shaped);
    (shaped.reasoning_content.unwrap_or_default(), shaped.content)
}

/// The non-streamed Responses split of `ids`: `(reasoning, visible)`.
fn responses_reply(
    path: &Path,
    controls: Option<&ThinkControls>,
    ids: &[i32],
    primed: bool,
) -> (String, String) {
    let raw = path.decode(ids);
    let shaping = ShapingText::new(controls, &path.tokenizer, ids, &raw, 0);
    let (mut visible, reasoning) =
        crate::server::routes::responses::split_reasoning(&shaping.text, None, primed);
    shaping.unmask_in_place(&mut visible);
    let mut reasoning = reasoning.unwrap_or_default();
    shaping.unmask_in_place(&mut reasoning);
    (reasoning, visible)
}

/// A primed reply whose reasoning and answer both spell the markers with
/// ordinary pieces, separated by the real `</think>`.
fn spelled_reply(path: &Path) -> Vec<i32> {
    let mut ids = path.text("a <think> b </think> c");
    ids.push(path.close);
    ids.extend(path.text("x <think> y </think> z <|im_end|> w"));
    ids
}

const REASONING: &str = "a <think> b </think> c";
const ANSWER: &str = "x <think> y </think> z <|im_end|> w";

#[test]
fn spelled_markers_stay_text_when_streamed() {
    for path in paths() {
        let controls = path.controls();
        let (reasoning, content) = stream(&path, Some(&controls), &spelled_reply(&path), true);
        assert_eq!(reasoning, REASONING, "{}", path.name);
        assert_eq!(content, ANSWER, "{}", path.name);
    }
}

#[test]
fn spelled_markers_stay_text_when_not_streamed() {
    for path in paths() {
        let controls = path.controls();
        let ids = spelled_reply(&path);
        let (reasoning, content) = chat_reply(&path, Some(&controls), &ids, true);
        assert_eq!(reasoning, REASONING, "{}", path.name);
        assert_eq!(content, ANSWER, "{}", path.name);
        let (reasoning, visible) = responses_reply(&path, Some(&controls), &ids, true);
        assert_eq!(reasoning, REASONING, "{}", path.name);
        assert_eq!(visible, ANSWER, "{}", path.name);
    }
}

/// The marker-text matching every other family keeps is what Qwen4 had
/// before #3796: the spelled markers move or drop text.
#[test]
fn without_controls_the_spelled_markers_are_parsed() {
    for path in paths() {
        let ids = spelled_reply(&path);
        let streamed = stream(&path, None, &ids, true);
        assert_ne!(streamed, (REASONING.into(), ANSWER.into()), "{}", path.name);
        let replied = chat_reply(&path, None, &ids, true);
        assert_ne!(replied, (REASONING.into(), ANSWER.into()), "{}", path.name);
    }
}

/// The real control ids still open and close the reasoning block, streamed
/// and not.
#[test]
fn control_ids_still_switch_channel() {
    for path in paths() {
        let controls = path.controls();
        let mut ids = vec![path.open];
        ids.extend(path.text("plan"));
        ids.push(path.close);
        ids.extend(path.text("answer"));
        let streamed = stream(&path, Some(&controls), &ids, false);
        assert_eq!(streamed, ("plan".into(), "answer".into()), "{}", path.name);
        let replied = chat_reply(&path, Some(&controls), &ids, false);
        assert_eq!(replied, ("plan".into(), "answer".into()), "{}", path.name);
    }
}

/// A control token's piece can carry literal text the detokenizer held
/// back; only the trailing marker is structural.
#[test]
fn a_control_piece_with_held_text_keeps_the_text_literal() {
    for path in paths() {
        let controls = path.controls();
        let mut filter = StreamFilter::new_primed_open_thinking();
        let (mut reasoning, mut content) = (String::new(), String::new());
        for (piece, id) in [
            ("a <th", path.text("a")[0]),
            ("ink></think>", path.close),
            ("b", path.text("b")[0]),
        ] {
            let out = controls.feed(&mut filter, piece, Some(id));
            reasoning.push_str(out.reasoning.as_deref().unwrap_or_default());
            content.push_str(out.content.as_deref().unwrap_or_default());
        }
        content.push_str(filter.flush().content.as_deref().unwrap_or_default());
        assert_eq!(
            (reasoning.as_str(), content.as_str()),
            ("a <think>", "b"),
            "{}",
            path.name
        );
    }
}

#[test]
fn control_ranges_locate_each_control_marker() {
    for path in paths() {
        let controls = path.controls();
        let ids = spelled_reply(&path);
        let raw = path.decode(&ids);
        let ranges = control_marker_ranges(&controls, &path.tokenizer, &ids, &raw).unwrap();
        let close = REASONING.len();
        assert_eq!(
            ranges,
            std::slice::from_ref(&(close..close + "</think>".len())),
            "{}",
            path.name
        );
        // Text the ids do not decode to is refused rather than guessed at.
        assert_eq!(
            control_marker_ranges(
                &controls,
                &path.tokenizer,
                &ids,
                "unrelated text that is long enough to reach it"
            ),
            None,
            "{}",
            path.name
        );
        // A control past a stop-truncated end is dropped.
        assert_eq!(
            control_marker_ranges(&controls, &path.tokenizer, &ids, &raw[..close]),
            Some(Vec::new()),
            "{}",
            path.name
        );
    }
}

#[test]
fn the_mask_is_reversible_and_leaves_no_mark_behind() {
    let raw = "a <think> b</think>c </think>";
    let control = raw.find("</think>c").unwrap();
    let (mask, masked) = LiteralThinkMask::mask(
        raw,
        std::slice::from_ref(&(control..control + "</think>".len())),
    )
    .unwrap();
    assert_eq!(masked.matches("<think>").count(), 0);
    assert_eq!(masked.matches("</think>").count(), 1);
    assert_eq!(mask.unmask(&masked), raw);
    // A reply that spells nothing is shaped unchanged.
    assert!(LiteralThinkMask::mask("plain <tool_call>", &[]).is_none());

    // The mark is a character the reply does not contain.
    let with_e000 = "\u{E000} <think>";
    let (mask, masked) = LiteralThinkMask::mask(with_e000, &[]).unwrap();
    assert_eq!(mask.unmask(&masked), with_e000);
    let mut parsed = ToolCallParseResult {
        format: None,
        tool_calls: vec![ParsedToolCall {
            name: masked.clone(),
            arguments: masked.clone(),
            id: None,
        }],
        errors: vec![masked.clone()],
        content: masked.clone(),
        reasoning_content: Some(masked.clone()),
    };
    mask.unmask_parsed(&mut parsed);
    let serialized = format!("{parsed:?}");
    assert!(!serialized.contains('\u{E001}'), "{serialized}");
    assert_eq!(parsed.tool_calls[0].arguments, with_e000);
    assert_eq!(parsed.content, with_e000);
}

#[test]
fn origins_map_back_to_the_unmasked_reply() {
    let raw = "<think>x</think><tool_call>";
    let controls = paths().remove(0).controls();
    let shaping = ShapingText::from_control_ranges(Some(&controls), raw, &[]);
    assert!(shaping.mask.is_some());
    let masked_origin = shaping.text.find("<tool_call>").unwrap();
    assert_eq!(
        shaping.raw_offset(masked_origin),
        raw.find("<tool_call>").unwrap()
    );
}

/// A stop string that contains `<` can hold a control marker back and
/// release it under another token's id, so such a request keeps marker
/// matching.
#[test]
fn a_stop_string_with_an_angle_bracket_keeps_marker_matching() {
    let controls = paths().remove(0).controls();
    assert!(stream_controls(Some(&controls), None).is_some());
    assert!(stream_controls(Some(&controls), Some(&["END".into()])).is_some());
    assert!(stream_controls(Some(&controls), Some(&["</".into()])).is_none());
    assert!(stream_controls(Some(&controls), Some(&["k>".into()])).is_none());
    assert!(stream_controls(Some(&controls), Some(&[">>>".into()])).is_none());
    assert!(stream_controls(None, None).is_none());
}

/// Only a Qwen4 model with single-token Qwen-style markers gets controls.
#[test]
fn only_qwen4_single_token_markers_get_controls() {
    let markers = ThinkingMarkers {
        think_start: Some("<think>".into()),
        think_end: Some("</think>".into()),
        think_start_tokens: Some(vec![7]),
        think_end_tokens: Some(vec![8]),
        ..ThinkingMarkers::default()
    };
    assert!(ThinkControls::for_model(true, &markers).is_some());
    assert!(ThinkControls::for_model(false, &markers).is_none());
    let multi = ThinkingMarkers {
        think_start_tokens: Some(vec![7, 9]),
        ..markers
    };
    assert!(ThinkControls::for_model(true, &multi).is_none());
}

/// The mask character is free in the reply both as a character and as a
/// `\uXXXX` escape: a tool-call parser re-serializes JSON arguments, turning
/// a spelled `\ue000` into the raw character, which the unmask would delete.
#[test]
fn the_mark_avoids_characters_the_reply_spells_as_escapes() {
    assert_eq!(free_private_use_char("plain"), Some('\u{E000}'));
    assert_eq!(free_private_use_char("\u{E000}"), Some('\u{E001}'));
    assert_eq!(free_private_use_char(r#"{"s":"\ue000"}"#), Some('\u{E001}'));
    assert_eq!(
        free_private_use_char(r#"\uE000 \uE001 \u{E002}"#),
        Some('\u{E002}')
    );
    // A truncated or non-hex escape marks nothing.
    assert_eq!(free_private_use_char(r#"\ue0 \uzzzz"#), Some('\u{E000}'));

    let raw = r#"<think> {"s":"\ue000"}"#;
    let (mask, masked) = LiteralThinkMask::mask(raw, &[]).unwrap();
    // What a JSON round trip of the arguments would produce.
    let reserialized = masked.replace(r"\ue000", "\u{E000}");
    assert_eq!(
        mask.unmask(&reserialized),
        raw.replace(r"\ue000", "\u{E000}")
    );
}

/// Literal feeding only demotes the Qwen `<think>` / `</think>` markers. Every
/// other family's thinking delimiter matches as it does through `feed`, so a
/// streamed reply and the non-streamed mask (which covers only those two)
/// agree on it.
#[test]
fn literal_feeding_leaves_other_thinking_delimiters_alone() {
    let channels = |literal: bool| {
        let mut filter = StreamFilter::new();
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut absorb = |out: FilterOutput| {
            reasoning.push_str(out.reasoning.as_deref().unwrap_or_default());
            content.push_str(out.content.as_deref().unwrap_or_default());
        };
        for piece in [
            "Gemma uses ",
            "<|channel>",
            "thought",
            "<channel|>",
            " done",
        ] {
            absorb(if literal {
                filter.feed_literal(piece)
            } else {
                filter.feed(piece)
            });
        }
        absorb(filter.flush());
        (reasoning, content)
    };
    assert_eq!(channels(true), channels(false));
}
