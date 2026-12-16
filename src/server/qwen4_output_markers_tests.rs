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
    CONTROL_RUN_DECODES, LiteralThinkMask, ShapingText, ThinkControls, control_marker_ranges,
    feed_with_provenance, free_private_use_char, stream_controls,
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
const CHARS: &str = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ<>|/_[]";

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
    let shaping = ShapingText::new(controls, &path.tokenizer, ids, &raw, 0, false);
    // The routes shape inside the parse scope, where the stream filter
    // replay reads the reply's control-id provenance (#4082).
    let mut shaped = {
        let _scope = shaping.parse_scope();
        crate::server::routes::chat::shape_plain_chat_reply(
            &shaping.text,
            primed,
            false,
            crate::server::ReasoningFormat::DeepSeek,
        )
    };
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
    let shaping = ShapingText::new(controls, &path.tokenizer, ids, &raw, 0, false);
    let (mut visible, reasoning) = {
        let _scope = shaping.parse_scope();
        crate::server::routes::responses::split_reasoning(&shaping.text, None, primed)
    };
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

/// The non-streamed replay feeds a reply with control-id provenance the way
/// the stream feeds its tokens (#4082): a spelled close stays text on both
/// paths, and a control close in a reply whose prompt primed no block keeps
/// the documented final cut (`r</think>A` gives `A`, the stream `rA`).
#[test]
fn the_replay_follows_control_provenance_without_a_primed_block() {
    for path in paths() {
        let controls = path.controls();
        let spelled = path.text("r </think> A");
        assert_eq!(
            chat_reply(&path, Some(&controls), &spelled, false),
            (String::new(), "r </think> A".into()),
            "{}",
            path.name
        );
        assert_eq!(
            responses_reply(&path, Some(&controls), &spelled, false),
            (String::new(), "r </think> A".into()),
            "{}",
            path.name
        );
        assert_eq!(
            stream(&path, Some(&controls), &spelled, false),
            (String::new(), "r </think> A".into()),
            "{}",
            path.name
        );

        let mut ids = path.text("r <think> x");
        ids.push(path.close);
        ids.extend(path.text("A"));
        assert_eq!(
            stream(&path, Some(&controls), &ids, false),
            (String::new(), "r <think> xA".into()),
            "{}",
            path.name
        );
        assert_eq!(
            chat_reply(&path, Some(&controls), &ids, false),
            (String::new(), "A".into()),
            "{}",
            path.name
        );
        assert_eq!(
            responses_reply(&path, Some(&controls), &ids, false).1,
            "A",
            "{}",
            path.name
        );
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

/// A stop string that spells a whole thinking marker can hold that spelling
/// until the end-of-stream flush, which carries no token id and so keeps
/// marker matching. The stream would then open a block on text the
/// non-streamed parse keeps literal, so such a request keeps marker matching.
#[test]
fn a_stop_string_spelling_a_thinking_marker_keeps_marker_matching() {
    let controls = paths().remove(0).controls();
    // The divergence the gate avoids: a held `[THINK]` flushed without an id
    // opens a block on the stream, while the ids say it is ordinary text.
    let mut filter = StreamFilter::new();
    let mut reasoning = String::new();
    for (piece, id) in [("answer ", Some(361)), ("[THINK]x", None)] {
        let out = feed_with_provenance(Some(&controls), &mut filter, piece, id);
        reasoning.push_str(out.reasoning.as_deref().unwrap_or_default());
    }
    reasoning.push_str(filter.flush().reasoning.as_deref().unwrap_or_default());
    assert_eq!(reasoning, "x");

    for stop in ["[THINK]!", "x[/THINK]", "◁think▷.", "◁/think▷"] {
        assert!(
            stream_controls(Some(&controls), Some(&[stop.into()])).is_none(),
            "{stop}"
        );
    }
    for stop in ["[THINK", "[END]", "think"] {
        assert!(
            stream_controls(Some(&controls), Some(&[stop.into()])).is_some(),
            "{stop}"
        );
    }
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

#[test]
fn other_thinking_spellings_match_between_stream_and_non_stream() {
    for path in paths() {
        let controls = path.controls();
        let reasoning = "plan <|end_message|> more";
        let answer = "<|channel>thought<channel|> [THINK]x[/THINK]";
        let mut ids = path.text(reasoning);
        ids.push(path.close);
        ids.extend(path.text(answer));
        let expected = (reasoning.to_owned(), answer.to_owned());
        assert_eq!(chat_reply(&path, Some(&controls), &ids, true), expected);
        assert_eq!(
            responses_reply(&path, Some(&controls), &ids, true),
            expected
        );
        assert_eq!(stream(&path, Some(&controls), &ids, true), expected);
    }

    let raw = "◁think▷x◁/think▷";
    let (mask, masked) = LiteralThinkMask::mask(raw, &[]).unwrap();
    assert!(!masked.contains("◁think▷"));
    assert!(!masked.contains("◁/think▷"));
    assert_eq!(mask.unmask(&masked), raw);
}

#[test]
fn control_only_replies_skip_the_decode() {
    for path in paths() {
        let controls = path.controls();
        let mut ids = vec![path.open];
        ids.extend(path.text("plan"));
        ids.push(path.close);
        ids.extend(path.text("answer"));
        CONTROL_RUN_DECODES.set(0);
        assert_eq!(
            chat_reply(&path, Some(&controls), &ids, false),
            ("plan".into(), "answer".into())
        );
        assert_eq!(CONTROL_RUN_DECODES.get(), 0);

        let ids = spelled_reply(&path);
        assert_eq!(
            chat_reply(&path, Some(&controls), &ids, true),
            (REASONING.into(), ANSWER.into())
        );
        assert!(CONTROL_RUN_DECODES.get() > 0);
    }
}

#[test]
fn short_ids_fall_back_to_marker_matching() {
    for path in paths() {
        let controls = path.controls();
        let mut ids = vec![path.open];
        ids.extend(path.text("plan"));
        ids.push(path.close);
        let raw = "<think>plan</think>answer <think>";
        for short in [raw, "<think>plan</think>[THINK]x[/THINK]"] {
            for ids in [&[][..], ids.as_slice()] {
                assert_eq!(
                    control_marker_ranges(&controls, &path.tokenizer, ids, short),
                    None
                );
                let shaping =
                    ShapingText::new(Some(&controls), &path.tokenizer, ids, short, 0, false);
                assert_eq!(shaping.text, short);
                assert!(shaping.mask.is_none());
            }
        }

        let mut full_ids = ids.clone();
        full_ids.extend(path.text("[THINK]x[/THINK]"));
        let full = path.decode(&full_ids);
        CONTROL_RUN_DECODES.set(0);
        let shaping =
            ShapingText::new(Some(&controls), &path.tokenizer, &full_ids, &full, 0, false);
        assert!(CONTROL_RUN_DECODES.get() > 0);
        assert!(!shaping.text.contains("[THINK]"));
        assert!(!shaping.text.contains("[/THINK]"));
        assert_eq!(shaping.mask.unwrap().unmask(&shaping.text), full);

        let mut partial_close = path.text("<think> plan");
        partial_close.push(path.close);
        let truncated = "<think> plan</thi";
        let shaping = ShapingText::new(
            Some(&controls),
            &path.tokenizer,
            &partial_close,
            truncated,
            0,
            true,
        );
        assert!(shaping.mask.is_some());
        assert!(!shaping.text.contains("<think>"));

        let raw_before_control = "answer <think>";
        let mut ids_with_hidden_control = path.text(raw_before_control);
        ids_with_hidden_control.push(path.open);
        let shaping = ShapingText::new(
            Some(&controls),
            &path.tokenizer,
            &ids_with_hidden_control,
            raw_before_control,
            0,
            true,
        );
        assert!(shaping.mask.is_some());
        assert!(!shaping.text.contains("<think>"));

        ids.extend(path.text("answer <think> extra"));
        let shaping = ShapingText::new(Some(&controls), &path.tokenizer, &ids, raw, 0, true);
        assert!(shaping.mask.is_some());
        assert_eq!(shaping.text.matches("<think>").count(), 1);
    }
}

#[test]
fn inkling_length_preserves_only_framed_invoke_ends() {
    use crate::server::tool_calls::{inkling_output_at_limit, parse_tool_calls_with_context};

    let path = tiktoken_path();
    let controls = path.controls();
    let raw = concat!(
        "literal <|content_thinking|> <|end_message|> <think> </think> ",
        "<|message_model|>example<|content_invoke_tool_json|>",
        r#"{"name":"example","args":{"text":"<think>"}}"#,
        "<|end_message|>"
    );
    let ids = path.text(raw);
    assert_eq!(path.decode(&ids), raw);
    let from_ids = ShapingText::new(Some(&controls), &path.tokenizer, &ids, raw, 0, false);
    let from_stream = ShapingText::from_control_ranges(Some(&controls), raw, &[]);
    for shaping in [from_ids, from_stream] {
        assert_eq!(inkling_output_at_limit(&shaping.text, "length"), None);
        assert_eq!(shaping.text.matches("<|end_message|>").count(), 1);
        assert!(!shaping.text.contains("<|content_thinking|>"));
        assert!(!shaping.text.contains("<think>"));
        assert!(!shaping.text.contains("</think>"));

        let mut parsed = parse_tool_calls_with_context(&shaping.text, None, false);
        shaping.unmask_parsed(&mut parsed);
        assert!(parsed.errors.is_empty());
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "example");
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"text":"<think>"}"#);
    }

    let open = r#"<|message_model|>example<|content_invoke_tool_json|>{"name":"example"}"#;
    let with_open_tail = format!("{raw}{open}");
    let shaping = ShapingText::from_control_ranges(Some(&controls), &with_open_tail, &[]);
    let prefix = inkling_output_at_limit(&shaping.text, "length").unwrap();
    assert_eq!(shaping.mask.unwrap().unmask(prefix), raw);

    for literal in [
        "<|content_invoke_tool_json|>bare<|end_message|>",
        "<|message_model|><|content_thinking|>plan<|end_message|>",
    ] {
        let shaping = ShapingText::from_control_ranges(Some(&controls), literal, &[]);
        assert!(!shaping.text.contains("<|end_message|>"));
    }
}

#[test]
fn unmask_parsed_restores_tool_call_ids() {
    let id = "call_<think>";
    let (mask, masked_id) = LiteralThinkMask::mask(id, &[]).unwrap();
    let mut parsed = ToolCallParseResult {
        format: None,
        tool_calls: vec![ParsedToolCall {
            name: "example".into(),
            arguments: "{}".into(),
            id: Some(masked_id),
        }],
        errors: vec![],
        content: String::new(),
        reasoning_content: None,
    };
    mask.unmask_parsed(&mut parsed);
    assert_eq!(parsed.tool_calls[0].id.as_deref(), Some(id));
}

#[test]
fn enum_arguments_are_checked_unmasked() {
    use crate::server::tool_calls::{parse_tool_calls_for_stream, parse_tool_calls_with_context};
    use crate::server::types::request::Tool;
    use serde_json::json;

    let path = tiktoken_path();
    let controls = path.controls();
    let tools: [Tool; 1] = serde_json::from_value(json!([{
        "type": "function",
        "function": {
            "name": "example",
            "parameters": {
                "type": "object",
                "properties": {
                    "p": {"enum": ["<think>", "x"]},
                    "q": {"enum": [r#"["<think>"]"#, "x"]}
                }
            }
        }
    }]))
    .unwrap();
    // The second enum distinguishes an enum match from fallback JSON parsing.
    let raw = concat!(
        "<tool_call><function=example>",
        "<parameter=p><think></parameter>",
        r#"<parameter=q>["<think>"]</parameter>"#,
        "</function></tool_call>"
    );
    let ids = path.text(raw);
    let from_ids = ShapingText::new(Some(&controls), &path.tokenizer, &ids, raw, 0, false);
    let from_stream = ShapingText::from_control_ranges(Some(&controls), raw, &[]);
    for (shaping, streamed) in [(from_ids, false), (from_stream, true)] {
        let mut parsed = {
            let _scope = shaping.parse_scope();
            if streamed {
                parse_tool_calls_for_stream(&shaping.text, Some(&tools), false).0
            } else {
                parse_tool_calls_with_context(&shaping.text, Some(&tools), false)
            }
        };
        shaping.unmask_parsed(&mut parsed);
        let args: serde_json::Value =
            serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args, json!({"p": "<think>", "q": r#"["<think>"]"#}));
    }
}

#[test]
fn parse_scope_restores_the_previous_mark_after_unwinding() {
    use crate::server::qwen4_output_markers::unmask_xml_param;

    let controls = tokenizer_json_path().controls();
    let outer = ShapingText::from_control_ranges(Some(&controls), "<think>", &[]);
    let inner = ShapingText::from_control_ranges(Some(&controls), "\u{E000}<think>", &[]);
    {
        let _scope = outer.parse_scope();
        assert_eq!(unmask_xml_param(&outer.text), "<think>");
        let panic = std::panic::catch_unwind(|| {
            let _scope = inner.parse_scope();
            assert_eq!(unmask_xml_param(&inner.text), "\u{E000}<think>");
            assert_eq!(unmask_xml_param(&outer.text), outer.text);
            std::panic::resume_unwind(Box::new(()));
        });
        assert!(panic.is_err());
        assert_eq!(unmask_xml_param(&outer.text), "<think>");
    }
    assert_eq!(unmask_xml_param(&outer.text), outer.text);
}

#[test]
fn inkling_examples_in_qwen4_reasoning_are_not_final_calls() {
    use crate::server::tool_calls::incremental::IncrementalToolCallStreamer;
    use crate::server::tool_calls::{parse_tool_calls_for_stream, parse_tool_calls_with_context};
    use crate::server::types::request::Tool;

    let path = tiktoken_path();
    let controls = path.controls();
    let tools: [Tool; 1] = serde_json::from_value(serde_json::json!([{
        "type": "function",
        "function": {"name": "example", "parameters": {"type": "object"}}
    }]))
    .unwrap();
    let frame = |phase| {
        format!(
            "<|message_model|>example<|content_invoke_tool_json|>\
             {{\"name\":\"example\",\"args\":{{\"text\":\"{phase} </think>\"}}}}<|end_message|>"
        )
    };

    for primed in [false, true] {
        for real_call in [false, true] {
            let mut streamer = IncrementalToolCallStreamer::inkling_only(&tools, primed);
            let mut raw = String::new();
            let mut ids = Vec::new();
            let mut ranges = Vec::new();
            let mut feed = |piece: &str, control: Option<i32>| {
                let start = raw.len();
                raw.push_str(piece);
                if let Some(id) = control {
                    ids.push(id);
                    ranges.push(start..raw.len());
                } else {
                    ids.extend(path.text(piece));
                }
                controls.feed_streamer(&mut streamer, piece, ids.last().copied())
            };

            if !primed {
                assert!(feed("<think>", Some(path.open)).is_empty());
            }
            assert!(feed(&frame("reasoning"), None).is_empty());
            assert!(feed("</think>", Some(path.close)).is_empty());
            let mut visible_call = None;
            if real_call {
                let call = frame("visible");
                let events = feed(&call, None);
                assert!(!events.is_empty());
                visible_call = Some(call);
            }
            feed("tail", None);
            let real_body = visible_call
                .map(|call| raw.len() - "tail".len() - call.len() + call.find('{').unwrap());

            assert_eq!(path.decode(&ids), raw);
            let from_ids = ShapingText::new(Some(&controls), &path.tokenizer, &ids, &raw, 0, false);
            let from_stream = ShapingText::from_control_ranges(Some(&controls), &raw, &ranges);
            for (shaping, streamed) in [(from_ids, false), (from_stream, true)] {
                let _scope = shaping.parse_scope();
                let mut parsed = if streamed {
                    let (parsed, origins) =
                        parse_tool_calls_for_stream(&shaping.text, Some(&tools), primed);
                    assert_eq!(
                        origins
                            .into_iter()
                            .map(|at| shaping.raw_offset(at))
                            .collect::<Vec<_>>(),
                        real_body.into_iter().collect::<Vec<_>>(),
                    );
                    parsed
                } else {
                    parse_tool_calls_with_context(&shaping.text, Some(&tools), primed)
                };
                shaping.unmask_parsed(&mut parsed);
                assert!(parsed.errors.is_empty());
                assert_eq!(parsed.content, "tail");
                assert_eq!(parsed.tool_calls.len(), usize::from(real_call));
                if real_call {
                    assert_eq!(parsed.tool_calls[0].name, "example");
                    assert_eq!(
                        parsed.tool_calls[0].arguments,
                        r#"{"text":"visible </think>"}"#
                    );
                }
            }
        }
    }
}

#[test]
fn qwen4_inkling_scope_applies_without_a_literal_mask() {
    use crate::server::tool_calls::parse_tool_calls_with_context;

    let controls = tiktoken_path().controls();
    let raw = concat!(
        "<|message_model|>example<|content_invoke_tool_json|>",
        r#"{"name":"example"}"#,
        "<|end_message|></think>tail",
    );
    let close = raw.find("</think>").unwrap();
    let range = close..close + "</think>".len();
    let shaping = ShapingText::from_control_ranges(Some(&controls), raw, &[range]);
    assert!(shaping.mask.is_none());
    {
        let _scope = shaping.parse_scope();
        let parsed = parse_tool_calls_with_context(&shaping.text, None, true);
        assert!(parsed.tool_calls.is_empty());
        assert_eq!(parsed.content, "tail");
    }
    assert_eq!(
        parse_tool_calls_with_context(raw, None, true)
            .tool_calls
            .len(),
        1
    );

    let shaping = ShapingText::from_control_ranges(Some(&controls), &raw[..close], &[]);
    let _scope = shaping.parse_scope();
    let parsed = parse_tool_calls_with_context(&shaping.text, None, true);
    assert!(parsed.tool_calls.is_empty());
    assert!(parsed.content.is_empty());
}
