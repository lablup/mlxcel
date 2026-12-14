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

//! Stream / non-stream content gaps left after #3978 (#4019), under every
//! chunking.

use super::*;

const HERMES_TIME: &str = r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;
const GRANITE_WRAPPED: &str =
    r#"<response><tool_call>{"name": "get_time", "arguments": {}}</tool_call></response>"#;
const BARE_FUNCTION: &str = "<function=get_time><parameter=tz>UTC</parameter></function>";
const GRANITE_LIST: &str = r#"<|tool_call|>[{"name": "get_time", "arguments": {}}]"#;
const INVOKE: &str = r#"<invoke name="get_time"><parameter name="tz">UTC</parameter></invoke>"#;

fn two_tools() -> [Tool; 2] {
    [tool("get_weather"), tool("get_time")]
}

/// The content and call names `raw` gives on both paths.
fn parity(raw: &str) -> (String, Vec<String>) {
    let tools = two_tools();
    let (content, _, calls) = assert_parity(raw, Some(&tools));
    let names = calls
        .unwrap_or_default()
        .into_iter()
        .map(|call| call.name)
        .collect();
    (content, names)
}

/// Item 3: a stray `</minimax:tool_call>` before the first call is an exit
/// marker the stream strips, whichever family owns the reply.
#[test]
fn a_stray_minimax_close_before_the_first_call_is_stripped() {
    for owner in [HERMES_TIME, GRANITE_WRAPPED, BARE_FUNCTION, GRANITE_LIST] {
        let (content, names) = parity(&format!("A </minimax:tool_call> B {owner} C"));
        assert_eq!(names, ["get_time"], "{owner}");
        assert!(!content.contains("minimax"), "{owner}: {content:?}");
    }
}

/// Item 4: a Mistral, Pythonic or `<|python_tag|>` call before a Granite or
/// MiniMax M2 call is suppressed markup on both paths.
#[test]
fn an_earlier_family_call_is_not_content_of_a_later_owner() {
    for first in [
        r#"<|python_tag|>{"name": "get_weather", "parameters": {}}<|eom_id|>"#,
        r#"<|tool_call_start|>[get_weather(city="P")]<|tool_call_end|>"#,
    ] {
        for later in [GRANITE_WRAPPED, INVOKE] {
            for raw in [
                format!("{first} X {later} Y"),
                format!("A {first} X {later} Y"),
            ] {
                let (content, _) = parity(&raw);
                assert!(
                    !content.contains("get_weather") && !content.contains('['),
                    "{raw}: {content:?}"
                );
            }
        }
    }
}

/// Item 5a: a `<think>` block inside or across a `<response>` tag.
#[test]
fn a_think_block_around_a_granite_tag_matches_the_stream() {
    for raw in [
        format!("<response><think>r</think>{HERMES_TIME}</response> Z"),
        format!("<resp<think>r</think>onse>{HERMES_TIME}</response> Z"),
    ] {
        let (_, names) = parity(&raw);
        assert_eq!(names, ["get_time"], "{raw}");
    }
    parity("<response><think>r</think></response> Z");
}

/// Item 5b: a DSML block with no DSML call is suppressed whichever family
/// owns the reply.
#[test]
fn an_empty_dsml_block_is_not_content_of_another_owner() {
    for owner in [HERMES_TIME, GRANITE_LIST] {
        let (content, names) = parity(&format!(
            "<｜DSML｜tool_calls>junk</｜DSML｜tool_calls> M {owner} N"
        ));
        assert_eq!(names, ["get_time"]);
        assert!(!content.contains("junk"), "{owner}: {content:?}");
    }
}

/// Item 7: a `<response>` wrapper around a Granite list is stripped.
#[test]
fn a_response_wrapper_around_a_granite_list_is_stripped() {
    let (content, names) = parity(&format!("<response>{GRANITE_LIST}</response> after"));
    assert_eq!(names, ["get_time"]);
    assert_eq!(content, "after");
    let (content, _) = parity(&format!("A <response>\n{GRANITE_LIST}\n</response>"));
    assert_eq!(content, "A");
}

/// Item 9: bracketed prose before a Granite list does not block it.
#[test]
fn bracket_prose_before_a_granite_list_keeps_the_list() {
    for (head, content) in [("[Note]", "[Note]"), ("{note}", "{note}")] {
        let (got, names) = parity(&format!("{head} {GRANITE_LIST}"));
        assert_eq!(names, ["get_time"], "{head}");
        assert_eq!(got, content, "{head}");
    }
}

/// Item 10: a Granite marker inside a later Hermes block is that block's
/// text.
#[test]
fn a_granite_marker_inside_a_later_hermes_block_is_not_a_list() {
    let (content, names) = parity(&format!(
        r#"{GRANITE_LIST} x <tool_call>{{"name": "get_weather", "arguments": {{"city": "<|tool_call|>[1]"}}}}</tool_call> y"#
    ));
    assert_eq!(names, ["get_time"]);
    assert!(!content.contains("[1]"), "{content:?}");
    // A call-shaped list inside the block is the block's text too.
    for block in [
        r#"<tool_call><|tool_call|>[{"name": "get_weather", "arguments": {}}]</tool_call>"#,
        r#"<tool_call>{"name": "get_weather", "arguments": {}} <|tool_call|>[{"name": "get_weather", "arguments": {}}]</tool_call>"#,
    ] {
        let (_, names) = parity(&format!("{GRANITE_LIST} x {block} y"));
        assert_eq!(names, ["get_time"], "{block}");
    }
}

/// Items 1 and 2: the content of a reply a `<|python_tag|>` or Mistral call
/// owns.
#[test]
fn python_tag_and_mistral_replies_match_the_stream() {
    let (content, names) =
        parity(r#"<|python_tag|>{"name": "get_weather", "parameters": {}} trailing"#);
    assert_eq!((content.as_str(), names.len()), ("", 1));
    let (content, names) = parity(&format!(
        r#"[TOOL_CALLS]get_weather[ARGS]{{"city": "P"}}{HERMES_TIME} tail"#
    ));
    assert_eq!(names, ["get_weather"]);
    assert_eq!(content, "tail");
}

/// Item 6: the filter stays linear when a whole reply is fed at once.
#[test]
fn a_whole_reply_fed_at_once_is_filtered_in_linear_time() {
    let raw = "<think>r</think>a".repeat(10_000);
    let started = std::time::Instant::now();
    let mut filter = StreamFilter::new();
    let mut out = filter.feed(&raw);
    let tail = filter.flush();
    let elapsed = started.elapsed();
    out.content
        .get_or_insert_with(String::new)
        .push_str(tail.content.as_deref().unwrap_or(""));
    assert_eq!(out.content.as_deref().map(str::len), Some(10_000));
    assert!(elapsed < std::time::Duration::from_secs(1), "{elapsed:?}");
}

/// Item 5a: the seam character is internal to the parse. A reply that spells
/// it keeps it on both paths, and a reply without it never shows one.
#[test]
fn the_thinking_seam_character_is_never_added_or_dropped() {
    for raw in [
        format!("A\u{FDD0}B {HERMES_TIME}"),
        "A\u{FDD0}B".to_string(),
        format!("x <respo<think>r</think>nse> y {HERMES_TIME}"),
        "<response> <think>r</think> hi</response>".to_string(),
    ] {
        let (content, _) = parity(&raw);
        assert_eq!(
            content.contains('\u{FDD0}'),
            raw.contains('\u{FDD0}'),
            "{raw:?}: {content:?}"
        );
    }
}

/// Item 6: the slices a long fragment is drained in never split a character,
/// whatever the byte offset of a multi-byte one.
#[test]
fn a_long_fragment_of_multibyte_text_is_sliced_on_character_boundaries() {
    for pad in 0..4 {
        let raw = format!(
            "{}{}<think>r</think>{}",
            "a".repeat(pad),
            "\u{1F600}\u{00e9}\u{4e2d}".repeat(300),
            "\u{1F600}".repeat(100)
        );
        let mut filter = StreamFilter::new();
        let mut out = filter.feed(&raw).content.unwrap_or_default();
        out.push_str(&filter.flush().content.unwrap_or_default());
        assert_eq!(out, raw.replace("<think>r</think>", ""), "pad {pad}");
    }
}

/// Mistral calls after prose, with the marker repeated before each call
/// (#4038): both paths return every call and keep the prose before them.
#[test]
fn mistral_calls_after_prose_and_repeated_markers_match_the_stream() {
    let paris = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}"#;
    let tokyo = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo"}"#;
    for (raw, content) in [
        (format!("Checking now.\n\n{paris}{tokyo}"), "Checking now."),
        (format!("{paris}{tokyo}"), ""),
        (format!("{paris}\n{tokyo}"), ""),
        (format!("Checking now. {paris}"), "Checking now."),
    ] {
        let (got, names) = parity(&raw);
        assert_eq!(names.len(), raw.matches("[TOOL_CALLS]").count(), "{raw}");
        assert_eq!(got, content, "{raw}");
    }
    // Prose after the calls is inside the region the stream suppresses.
    for raw in [
        format!("{paris}{tokyo} Both requests are sent."),
        format!("Checking now. {paris}{tokyo} Both requests are sent."),
    ] {
        let (_, names) = parity(&raw);
        assert_eq!(names, ["get_weather", "get_weather"], "{raw}");
    }
}
