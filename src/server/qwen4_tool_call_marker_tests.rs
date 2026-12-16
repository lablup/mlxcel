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

//! Qwen4 tool-call controls (#3933): the `<tool_call>` / `</tool_call>` half
//! of [`ThinkControls`], the stream filter's literal tool-call spans and the
//! non-streamed mask.

use super::*;
use crate::server::tool_calls::parser::parse_tool_calls_with_context;

const OPEN_ID: i32 = 248_058;
const CLOSE_ID: i32 = 248_059;
const TEXT_ID: i32 = 42;
const QUOTED: &str =
    r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Seoul"}}</tool_call>"#;

fn controls(tool_calls: bool) -> ThinkControls {
    let markers = ThinkingMarkers {
        think_start: Some(THINK_OPEN.into()),
        think_end: Some(THINK_CLOSE.into()),
        think_start_tokens: Some(vec![248_068]),
        think_end_tokens: Some(vec![248_069]),
        ..ThinkingMarkers::default()
    };
    let controls = ThinkControls::for_model(true, &markers).expect("Qwen4 controls");
    if tool_calls {
        controls.with_tool_call_ids(Some(OPEN_ID as u32), Some(CLOSE_ID as u32))
    } else {
        controls
    }
}

/// Stream `pieces` through a filter and return (content, saw a tool call).
fn stream(controls: &ThinkControls, pieces: &[(&str, i32)]) -> String {
    let mut filter = StreamFilter::new();
    let mut content = String::new();
    for &(piece, id) in pieces {
        let out = controls.feed(&mut filter, piece, Some(id));
        content.push_str(out.content.as_deref().unwrap_or_default());
    }
    content.push_str(filter.flush().content.as_deref().unwrap_or_default());
    content
}

#[test]
fn tool_call_ids_need_both_distinct_single_tokens() {
    assert!(!controls(false).covers_tool_calls());
    assert!(controls(true).covers_tool_calls());
    let base = controls(false);
    assert!(
        !base
            .clone()
            .with_tool_call_ids(Some(1), None)
            .covers_tool_calls()
    );
    assert!(
        !base
            .clone()
            .with_tool_call_ids(Some(1), Some(1))
            .covers_tool_calls()
    );
    // An id shared with a thinking control would make the marker ambiguous.
    assert!(
        !base
            .with_tool_call_ids(Some(248_068), Some(2))
            .covers_tool_calls()
    );
}

#[test]
fn a_spelled_tool_call_streams_as_content() {
    let pieces = [("Quote ", TEXT_ID), ("<tool", TEXT_ID), ("_call>", TEXT_ID)];
    let tail = &QUOTED["<tool_call>".len()..];
    let mut all = pieces.to_vec();
    all.push((tail, TEXT_ID));
    assert_eq!(stream(&controls(true), &all), format!("Quote {QUOTED}"));
    // Without the tool-call half the spelling still opens a call.
    assert_eq!(stream(&controls(false), &all), "Quote");
}

#[test]
fn control_ids_still_open_and_close_a_call() {
    let pieces = [
        ("Before ", TEXT_ID),
        ("<tool_call>", OPEN_ID),
        (
            "{\"name\": \"f\", \"arguments\": {\"a\": \"x</tool_call>y\"}}",
            TEXT_ID,
        ),
        ("</tool_call>", CLOSE_ID),
        (" after", TEXT_ID),
    ];
    // The spelled close inside the arguments does not end the call.
    assert_eq!(stream(&controls(true), &pieces), "Before  after");
}

#[test]
fn the_mask_hides_spelled_delimiters_and_stray_function_headers() {
    let real =
        "<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>";
    let stray = "<function=g>\n<parameter=b>\ny\n</parameter>\n</function>";
    let text = format!("{QUOTED} {stray} {real}");
    let open = text.rfind("<tool_call>").unwrap();
    let close = text.rfind("</tool_call>").unwrap();
    let ranges = [open..open + 11, close..close + 12];
    let (mask, masked) = LiteralThinkMask::mask_with(&text, &ranges, true).unwrap();
    assert_eq!(masked.matches("<tool_call>").count(), 1);
    assert_eq!(masked.matches("<function=").count(), 1, "{masked}");
    assert_eq!(mask.unmask(&masked), text);

    let mut parsed = parse_tool_calls_with_context(&masked, None, false);
    mask.unmask_parsed(&mut parsed);
    let names: Vec<&str> = parsed.tool_calls.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["f"]);
    assert_eq!(parsed.content, format!("{QUOTED} {stray}"));

    // Thinking-only controls leave tool-call spellings to the parsers.
    assert!(LiteralThinkMask::mask_with(QUOTED, &[], false).is_none());
}

/// Other families' header markup carries no call under Qwen4 provenance, so
/// the non-streamed mask hides it from the shared parsers (#3951). Without
/// provenance the parsers still see it.
#[test]
fn the_mask_hides_other_family_headers_only_with_tool_call_provenance() {
    let spelled = [
        "to=functions.f<|message|>{\"a\": 1}",
        "Use <atem:invoke name=\"f\"><atem:parameter name=\"a\">1</atem:parameter></atem:invoke> here.",
        "Say <|message_model|>hi<|end_message|> now.",
    ];
    for text in spelled {
        let (mask, masked) = LiteralThinkMask::mask_with(text, &[], true).expect(text);
        assert_eq!(mask.unmask(&masked), text);
        for marker in ["<|message|>", "<|message_model|>", "<atem:", "</atem:"] {
            assert_eq!(masked.matches(marker).count(), 0, "{marker} in {masked:?}");
        }
        let mut parsed = parse_tool_calls_with_context(&masked, None, false);
        mask.unmask_parsed(&mut parsed);
        assert!(parsed.tool_calls.is_empty(), "{text}");
        assert_eq!(parsed.content, text);
        // Thinking-only controls leave these headers to the parsers.
        let plain = LiteralThinkMask::mask_with(text, &[], false)
            .map_or_else(|| text.to_string(), |(_, masked)| masked);
        let marker = ["<|message|>", "<|message_model|>", "<atem:"]
            .into_iter()
            .find(|m| text.contains(m))
            .unwrap();
        assert!(plain.contains(marker), "{text}");
    }
}

#[test]
fn shaping_masks_a_reply_that_only_spells_a_tool_call() {
    let controls = controls(true);
    let shaping = ShapingText::from_control_ranges(Some(&controls), QUOTED, &[]);
    assert!(shaping.mask.is_some());
    let mut parsed = parse_tool_calls_with_context(&shaping.text, None, false);
    shaping.unmask_parsed(&mut parsed);
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.content, QUOTED);
}

#[test]
fn exact_ranges_cover_tool_call_controls_in_order() {
    let controls = controls(true);
    let text = format!("a{}b{}", TOOL_CALL_OPEN, TOOL_CALL_CLOSE);
    let ranges = exact_control_ranges(&controls, &[TEXT_ID, OPEN_ID, TEXT_ID, CLOSE_ID], &text);
    assert_eq!(ranges, Some(vec![1..12, 13..25]));
    // A spelled delimiter the ids do not produce defeats the shortcut.
    assert_eq!(exact_control_ranges(&controls, &[TEXT_ID], &text), None);
}

#[test]
fn a_stop_string_with_an_angle_bracket_drops_the_tool_call_half_too() {
    let controls = controls(true);
    let stops = ["</tool_call>".to_string()];
    assert!(stream_controls(Some(&controls), Some(&stops)).is_none());
    assert_eq!(
        stream_controls(Some(&controls), None).as_ref(),
        Some(&controls)
    );
}

/// #4072: the routes' raw reasoning fallback replays bare call spans only
/// where the parse does, so under tool-call provenance (where a spelled
/// `<invoke name=` is text) a control close still ends the reasoning, as
/// before #4072, instead of dropping the text before it. The Responses and
/// Anthropic routes run the split in the parse scope for this.
#[test]
fn a_spelled_bare_call_before_a_control_close_keeps_the_qwen4_reasoning() {
    use crate::server::routes::{anthropic, responses};
    use crate::server::types::request::{FunctionDefinition, Tool};
    let tools = [Tool {
        tool_type: "function".to_string(),
        function: FunctionDefinition {
            name: "get_time".to_string(),
            description: None,
            parameters: None,
        },
    }];
    let controls = controls(true);
    let raw = "<invoke name=\"nope\"><parameter name=\"x\">v</think>A";
    let close = raw.find(THINK_CLOSE).unwrap();
    let ranges = [std::ops::Range {
        start: close,
        end: close + THINK_CLOSE.len(),
    }];
    let shaping = ShapingText::from_control_ranges(Some(&controls), raw, &ranges);
    let _scope = shaping.parse_scope();
    let parsed = parse_tool_calls_with_context(&shaping.text, Some(&tools), false);
    assert!(parsed.tool_calls.is_empty());
    let want = (
        "A".to_string(),
        Some("<invoke name=\"nope\"><parameter name=\"x\">v".to_string()),
    );
    let split =
        responses::split_tool_reply_reasoning(&shaping.text, Some(&parsed), false, Some(&tools));
    assert_eq!(split, want);
    let split =
        anthropic::split_tool_visible_reasoning(&shaping.text, Some(&parsed), false, Some(&tools));
    assert_eq!(split, want);
}
