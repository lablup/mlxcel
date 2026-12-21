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

//! Replies past a per-reply call cap agree on both paths (#4147): the stream
//! filter's content, the calls the incremental streamer sends, and the
//! final parse stop at the same call. Each reply is fed whole and per
//! character only; it holds over a thousand calls.

use super::*;
use crate::server::tool_calls::formats::{
    LLAMA3_MAX_CALLS, MISTRAL_MAX_CALLS, TAGGED_MAX_CALLS, try_function_gemma, try_functionary_v31,
    try_gemma4, try_granite, try_hermes, try_llama3, try_mistral_nemo,
};
use crate::server::tool_calls::granite_native::GRANITE_NATIVE_MAX_CALLS;
use crate::server::tool_calls::incremental::IncrementalToolCallStreamer;
use crate::server::tool_calls::types::ToolCallParseResult;

const HERMES_G: &str = r#"<tool_call>{"name":"g","arguments":{}}</tool_call>"#;
const FUNCTIONARY_G: &str = "<function=g>{}</function>";
const ELEMENT_G: &str = r#"{"name":"g","arguments":{}}"#;

/// `frame` then `gap`, `count` times, between `Intro.\n` and `tail`.
fn framed(frame: &str, gap: &str, count: usize) -> String {
    format!("Intro.\n{}tail", format!("{frame}{gap}").repeat(count))
}

/// A JSON list of `count` call elements.
fn list(count: usize) -> String {
    format!("[{}]", vec![ELEMENT_G; count].join(", "))
}

/// Feed `raw` whole and per character and require, for both: the streamed
/// content and calls equal the non-streamed ones, the final parse returns
/// exactly `max` calls, and every call the incremental streamer sent is one
/// of them, under its index and with its arguments (no orphan). Returns the
/// content and how many calls the streamer sent.
fn assert_capped(raw: &str, max: usize) -> (String, usize) {
    let tools = [tool("g")];
    let expected = non_streamed(raw, Some(&tools));
    let calls = expected.2.clone().expect("a request with tools");
    assert_eq!(calls.len(), max, "{raw:.60}");
    let chars: Vec<String> = raw.chars().map(String::from).collect();
    let per_char: Vec<&str> = chars.iter().map(String::as_str).collect();
    let mut sent = None;
    for pieces in [vec![raw], per_char] {
        let got = streamed(&pieces, Some(&tools));
        assert_eq!(
            got.0,
            expected.0,
            "content differs ({} pieces): {raw:.60}",
            pieces.len()
        );
        assert_eq!(got.2, expected.2, "{raw:.60}");
        let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
        for piece in &pieces {
            streamer.feed(piece);
        }
        let plan = streamer.plan_quiet(&calls, &[]);
        assert!(
            plan.orphans.is_empty(),
            "{} orphans ({} pieces): {raw:.60}",
            plan.orphans.len(),
            pieces.len()
        );
        for call in streamer.calls() {
            let parsed = calls
                .get(call.index)
                .expect("a streamed index in the parse");
            assert_eq!(call.name, parsed.name, "{raw:.60}");
            assert_eq!(call.sent, parsed.arguments, "{raw:.60}");
        }
        let streamed_calls = streamer.calls().len();
        assert!(streamed_calls <= max, "{raw:.60}");
        assert_eq!(*sent.get_or_insert(streamed_calls), streamed_calls);
    }
    (expected.0, sent.unwrap_or_default())
}

/// The families the shared tagged-region scanner reads stop at the opener
/// past `TAGGED_MAX_CALLS` on both paths, as one frame run and as frames
/// separated by prose: the content ends there, which is also the content
/// the format parser builds, and the streamer sends no call past it.
#[test]
fn tagged_calls_past_the_cap_agree_on_both_paths() {
    type Parser = fn(&str) -> Option<ToolCallParseResult>;
    let over = TAGGED_MAX_CALLS + 6;
    let granite = |gap: &str| {
        format!(
            "Intro.\n<response>{}</response>tail",
            format!("{HERMES_G}{gap}").repeat(over)
        )
    };
    // (family, reply as a frame run, reply with prose between frames, the
    // format parser, whether the incremental streamer streams the family)
    let families: [(&str, String, String, Parser, bool); 5] = [
        (
            "hermes",
            framed(HERMES_G, "", over),
            framed(HERMES_G, "\nmid\n", over),
            try_hermes,
            true,
        ),
        (
            "functionary v3.1",
            framed(FUNCTIONARY_G, "", over),
            framed(FUNCTIONARY_G, "\nmid\n", over),
            try_functionary_v31,
            false,
        ),
        (
            "granite",
            granite(""),
            granite("\nmid\n"),
            try_granite,
            true,
        ),
        (
            "gemma4",
            framed("<|tool_call>call:g{}<tool_call|>", "", over),
            framed("<|tool_call>call:g{}<tool_call|>", "\nmid\n", over),
            try_gemma4,
            false,
        ),
        (
            "function gemma",
            framed("<start_function_call>call:g{}<end_function_call>", "", over),
            framed(
                "<start_function_call>call:g{}<end_function_call>",
                "\nmid\n",
                over,
            ),
            try_function_gemma,
            false,
        ),
    ];
    for (name, run, spaced, parser, streams) in families {
        for (raw, mids) in [(run, 0), (spaced, TAGGED_MAX_CALLS)] {
            let (content, sent) = assert_capped(&raw, TAGGED_MAX_CALLS);
            assert_eq!(content.matches("mid").count(), mids, "{name}");
            assert!(content.starts_with("Intro."), "{name}");
            assert!(!content.contains("tail"), "{name}");
            // The format parser's own content is the stream's.
            let direct = parser(&raw).expect(name);
            assert_eq!(direct.content, content, "{name}");
            assert_eq!(direct.tool_calls.len(), TAGGED_MAX_CALLS, "{name}");
            assert_eq!(sent, if streams { TAGGED_MAX_CALLS } else { 0 }, "{name}");
        }
    }
}

/// A Functionary v3.1 reply whose blocks a `<tool_call>` wraps is capped
/// the same way: each wrapper is one block on the stream and one call in the
/// parse.
#[test]
fn wrapped_functionary_calls_past_the_cap_agree_on_both_paths() {
    let over = TAGGED_MAX_CALLS + 6;
    let frame = format!("<tool_call>{FUNCTIONARY_G}</tool_call>");
    for (gap, mids) in [("", 0), ("\nmid\n", TAGGED_MAX_CALLS)] {
        let (content, _) = assert_capped(&framed(&frame, gap, over), TAGGED_MAX_CALLS);
        assert_eq!(content.matches("mid").count(), mids);
        assert!(!content.contains("tail"));
    }
}

/// Regions that are not calls count toward the cap on both paths, so the
/// streamer stops with the final parse when errors take part of the cap.
#[test]
fn tagged_errors_count_toward_the_cap_on_both_paths() {
    let pair = format!("{HERMES_G}\nmid\n<tool_call>not json</tool_call>\n");
    let raw = format!("Intro.\n{}tail", pair.repeat(TAGGED_MAX_CALLS));
    let (content, sent) = assert_capped(&raw, TAGGED_MAX_CALLS / 2);
    assert_eq!(content.matches("mid").count(), TAGGED_MAX_CALLS / 2);
    assert!(!content.contains("tail"));
    assert_eq!(sent, TAGGED_MAX_CALLS / 2);
}

/// A reply that ends inside the block that reaches the cap keeps that
/// block's call on both paths: the streamer has started it.
#[test]
fn a_cut_off_call_at_the_cap_agrees_on_both_paths() {
    let open = r#"<tool_call>{"name":"g","arguments":{"a":1"#;
    for complete in [TAGGED_MAX_CALLS - 1, TAGGED_MAX_CALLS + 3] {
        let raw = format!("Intro.\n{}{open}", HERMES_G.repeat(complete));
        let (content, sent) = assert_capped(&raw, TAGGED_MAX_CALLS);
        assert_eq!(content, "Intro.");
        assert_eq!(sent, TAGGED_MAX_CALLS);
    }
}

/// The list families the streamer reads stop at the element past their cap
/// on both paths. Their content is the stream filter's either way: a list
/// is suppressed whole, and the prose around Granite's lists stays.
#[test]
fn list_calls_past_the_cap_agree_on_both_paths() {
    let over = LLAMA3_MAX_CALLS + 6;
    let full = list(over);

    let raw = format!("Intro.<|python_tag|>{full}");
    let (content, sent) = assert_capped(&raw, LLAMA3_MAX_CALLS);
    assert_eq!(content, "Intro.");
    assert_eq!(try_llama3(&raw).expect("llama3").content, content);
    assert_eq!(sent, LLAMA3_MAX_CALLS);
    // A list the reply ends inside.
    let raw = format!("Intro.<|python_tag|>{}", &full[..full.len() - 1]);
    let (content, sent) = assert_capped(&raw, LLAMA3_MAX_CALLS);
    assert_eq!(content, "Intro.");
    assert_eq!(sent, LLAMA3_MAX_CALLS);

    let raw = format!("[TOOL_CALLS] {full}");
    let (content, sent) = assert_capped(&raw, MISTRAL_MAX_CALLS);
    assert_eq!(content, "");
    assert_eq!(try_mistral_nemo(&raw).expect("mistral").content, content);
    assert_eq!(sent, MISTRAL_MAX_CALLS);

    // One Granite list, and one list per call with prose between them.
    let (content, sent) = assert_capped(
        &format!("Intro.\n<|tool_call|>{full}\ntail"),
        GRANITE_NATIVE_MAX_CALLS,
    );
    assert_eq!(content, "Intro.\n\ntail");
    assert_eq!(sent, GRANITE_NATIVE_MAX_CALLS);
    let regions = format!("<|tool_call|>[{ELEMENT_G}]\nmid\n").repeat(over);
    let (content, sent) =
        assert_capped(&format!("Intro.\n{regions}tail"), GRANITE_NATIVE_MAX_CALLS);
    assert_eq!(content.matches("mid").count(), over);
    assert!(content.ends_with("tail"));
    assert_eq!(sent, GRANITE_NATIVE_MAX_CALLS);
}

/// The reasoning blocks past the cap go with the rest of the reply on both
/// paths: the stream filter suppresses them at the opener past the cap, and
/// the final reasoning is read from what it kept.
#[test]
fn reasoning_past_the_cap_is_dropped_on_both_paths() {
    let call = r#"<function=g>{"tz": "<think>x</think>UTC"}</function>"#;
    let raw = format!(
        "A {}",
        format!("{call}<think>r</think>").repeat(TAGGED_MAX_CALLS + 6)
    );
    let tools = [tool("g")];
    let expected = non_streamed(&raw, Some(&tools));
    assert_eq!(expected.1, "r".repeat(TAGGED_MAX_CALLS));
    let chars: Vec<String> = raw.chars().map(String::from).collect();
    let per_char: Vec<&str> = chars.iter().map(String::as_str).collect();
    for pieces in [vec![raw.as_str()], per_char] {
        assert_eq!(streamed(&pieces, Some(&tools)), expected);
    }
}

/// Qwen3-Coder and MiniMax M2 replies wrapped in `<tool_call>` are capped by
/// their own call counts, not by the tagged-block count, so the prose after
/// their cap keeps the shape it has without a wrapper.
#[test]
fn wrapped_families_with_their_own_cap_keep_their_prose() {
    let over = TAGGED_MAX_CALLS + 6;
    let qwen = "<tool_call>\n<function=g>\n</function>\n</tool_call>\nmid\n";
    let (content, sent) = assert_capped(&framed(qwen, "", over), TAGGED_MAX_CALLS);
    assert_eq!(content.matches("mid").count(), TAGGED_MAX_CALLS);
    assert_eq!(sent, TAGGED_MAX_CALLS);

    let invoke = "<invoke name=\"g\">\n</invoke>\n";
    for wrapper in ["<tool_call>", "<minimax:tool_call>"] {
        let close = wrapper.replacen('<', "</", 1);
        let block = format!("{wrapper}\n{invoke}{close}\nmid\n");
        for lead in ["", invoke] {
            let raw = format!("Intro.\n{lead}{}tail", block.repeat(over));
            let (content, _) = assert_capped(&raw, TAGGED_MAX_CALLS);
            assert_eq!(content.matches("mid").count(), over, "{wrapper} {lead:?}");
            assert!(content.ends_with("tail"), "{wrapper} {lead:?}");
        }
    }
}
