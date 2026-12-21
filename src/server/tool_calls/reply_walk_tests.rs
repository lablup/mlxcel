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

//! One walk of the reply per request, and a linear Harmony parse (#4085).

use std::time::{Duration, Instant};

use super::formats::try_harmony;
use super::parser::{
    needs_bare_call_spans, parse_tool_calls_only, parse_tool_reply, parse_tool_reply_with_spans,
};
use super::reply_content::{ReplyFilterConfig, ReplyWalk, final_reply, walks_during};
use super::stream_filter::bare_call_spans;
use crate::server::routes::responses::{ReasoningSources, split_reply_reasoning_with};
use crate::server::types::request::{FunctionDefinition, Tool};

fn tools() -> Vec<Tool> {
    ["get_time", "get_weather"]
        .into_iter()
        .map(|name| Tool {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: name.to_string(),
                description: None,
                parameters: None,
            },
        })
        .collect()
}

const HERMES: &str = r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;
const BARE: &str = "<function=get_time><parameter=tz>a<think>b</think>c</parameter></function>";

/// Replies in the shapes the routes see: plain, reasoning, each call family
/// the stream filter and the call streamer treat differently, and the
/// markup that makes the final parse ask the filter for its bare call
/// blocks (a bare opener next to a thinking marker).
fn replies() -> Vec<String> {
    vec![
        "plain answer".to_string(),
        format!("<think>plan</think>Sure.\n{HERMES}"),
        format!("{HERMES}\n{HERMES}"),
        format!("<think>plan</think>{BARE} tail"),
        format!("{BARE}<think>after</think>done"),
        format!("lead {} {BARE}", "x".repeat(300)),
        "<think>never closed <function=get_time></function>".to_string(),
        "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>hi"
            .to_string(),
        concat!(
            "<|channel|>analysis<|message|>think<|end|>",
            "<|start|>assistant to=functions.get_time<|channel|>commentary json",
            "<|message|>{}<|call|>"
        )
        .to_string(),
        r#"{"name": "get_time", "parameters": {}}"#.to_string(),
        r#"[TOOL_CALLS] [{"name": "get_time", "arguments": {}}]"#.to_string(),
        "<minimax:tool_call><invoke name=\"get_time\"></invoke></minimax:tool_call>".to_string(),
        "<think>a</think><invoke name=\"get_time\"></invoke>".to_string(),
        "<tool_call>{\"name\": \"get_time\", \"arguments\": {\"tz\": \"U".to_string(),
    ]
}

/// What the Responses and Anthropic routes do with a non-streamed reply of
/// a request that parses tool calls: the parse, then the split into visible
/// text and reasoning.
fn non_stream_tool_request(raw: &str, config: &ReplyFilterConfig<'_>) -> (String, Option<String>) {
    let (parsed, replayed, spans) = parse_tool_reply_with_spans(raw, config);
    split_reply_reasoning_with(
        raw,
        Some((&parsed, replayed, spans.as_deref())),
        config,
        ReasoningSources::ReplayFirst,
    )
}

#[test]
fn a_non_stream_tool_request_walks_its_reply_once() {
    let tools = tools();
    for raw in replies() {
        for primed in [false, true] {
            for specific in [None, Some("get_time")] {
                let config =
                    ReplyFilterConfig::new(Some(&tools), primed).with_specific_function(specific);
                let ((visible, reasoning), walks) =
                    walks_during(|| non_stream_tool_request(&raw, &config));
                assert_eq!(walks, 1, "{raw:?} primed={primed}");
                // The one walk gives what the separate replays gave.
                let reply = final_reply(&raw, &config);
                assert_eq!(visible, reply.content, "{raw:?} primed={primed}");
                let replayed = reply.reasoning.as_deref().map(str::trim);
                if let Some(replayed) = replayed.filter(|r| !r.is_empty()) {
                    assert_eq!(
                        reasoning.as_deref(),
                        Some(replayed),
                        "{raw:?} primed={primed}"
                    );
                }
            }
        }
    }
}

/// The parse's reasoning is the stream filter's, so a route does not replay
/// for it.
#[test]
fn the_parse_returns_the_filter_reasoning() {
    let tools = tools();
    for raw in replies() {
        for primed in [false, true] {
            let config = ReplyFilterConfig::new(Some(&tools), primed);
            let (parsed, reasoning) = parse_tool_reply(&raw, &config);
            let filtered = ReplyWalk::new(&raw, &config, false).into_filtered();
            assert_eq!(reasoning, filtered.reasoning, "{raw:?} primed={primed}");
            assert_eq!(
                parsed.content,
                final_reply(&raw, &config).content,
                "{raw:?} primed={primed}"
            );
        }
    }
}

/// The lone-close exception is the only reply read twice: its content is
/// the replay of the reply as a primed one (`final_reply`).
#[test]
fn only_the_lone_close_exception_walks_a_reply_twice() {
    let tools = tools();
    let config = ReplyFilterConfig::new(Some(&tools), false);
    let ((visible, _), walks) = walks_during(|| non_stream_tool_request("r</think>A", &config));
    assert_eq!((visible.as_str(), walks), ("A", 2));
    // A call block ends the exception, and the second walk with it.
    let raw = format!("r</think>A{HERMES}");
    let ((visible, _), walks) = walks_during(|| non_stream_tool_request(&raw, &config));
    assert_eq!((visible.as_str(), walks), ("rA", 1));
}

/// A reply with no call and no reasoning from the filter or the parser
/// falls back to the text before a lone close in the raw reply
/// (`responses::extract_reasoning_from_raw`). That fallback reads the bare
/// call blocks the parse's walk recorded when the reply has a bare opener
/// next to a thinking marker, so it does not walk the reply again (#4144).
#[test]
fn the_raw_reasoning_fallback_reads_the_walks_bare_call_blocks() {
    let tools = tools();
    let config = ReplyFilterConfig::new(Some(&tools), false);
    let raw = "<function=nope><think>x</think></function>text";
    let ((_, reasoning), walks) = walks_during(|| non_stream_tool_request(raw, &config));
    assert_eq!((reasoning, walks), (None, 1));
}

/// A request without tools walks its reply once too, with no call streamer.
#[test]
fn a_reply_without_tools_is_walked_once() {
    for raw in replies() {
        for primed in [false, true] {
            let config = ReplyFilterConfig::new(None, primed);
            let (_, walks) = walks_during(|| final_reply(&raw, &config));
            assert_eq!(walks, 1, "{raw:?} primed={primed}");
        }
    }
}

/// The end of a stream, the in-process chat and the MCP loop read the calls
/// only: one walk, the same calls, origins and diagnostics as the parse
/// with content, and no content.
#[test]
fn a_calls_only_parse_walks_once_and_keeps_the_calls() {
    let tools = tools();
    let mut replies = replies();
    replies.push(
        "<|message|><|content_invoke_tool_json|>{\"name\":\"get_time\",\"arguments\":{}}<|end_message|>"
            .to_string(),
    );
    for raw in replies {
        for primed in [false, true] {
            for (specific, answer_wrapper, content_started) in [
                (None, false, false),
                (Some("get_weather"), false, false),
                (None, true, false),
                (None, false, true),
            ] {
                // A route's whole filter configuration: the calls-only walk
                // records the bare call blocks under the span replay's.
                let config = ReplyFilterConfig::new(Some(&tools), primed)
                    .with_specific_function(specific)
                    .with_answer_wrapper(answer_wrapper)
                    .with_content_started(content_started);
                let ((calls_only, origins), walks) =
                    walks_during(|| parse_tool_calls_only(&raw, &config));
                assert_eq!(walks, 1, "{raw:?} primed={primed}");
                assert_eq!(calls_only.content, "", "{raw:?} primed={primed}");
                let (whole, whole_origins) =
                    super::parser::parse_tool_reply_with_origins(&raw, &config);
                let label = format!("{raw:?} primed={primed}");
                assert_eq!(calls_only.format, whole.format, "{label}");
                assert_eq!(calls_only.tool_calls, whole.tool_calls, "{label}");
                assert_eq!(calls_only.errors, whole.errors, "{label}");
                assert_eq!(
                    calls_only.reasoning_content, whole.reasoning_content,
                    "{label}"
                );
                assert_eq!(origins, whole_origins, "{label}");
            }
        }
    }
}

/// The bare call blocks the walk records are the ones the filter's own
/// replay reports, wherever the 128-byte feeds cut the reply.
#[test]
fn the_walk_records_the_bare_call_spans_the_span_replay_reports() {
    let tools = tools();
    let mut checked = 0;
    for raw in replies() {
        for pad in [0, 1, 60, 127, 128, 129, 250] {
            let raw = format!("{}{raw}", "p".repeat(pad));
            for primed in [false, true] {
                let config = ReplyFilterConfig::new(Some(&tools), primed);
                let walk = ReplyWalk::new(&raw, &config, true);
                // Spans nothing reads (no bare opener next to a thinking
                // marker) are not kept.
                let expected = if needs_bare_call_spans(&raw, Some(&tools), false) {
                    bare_call_spans(&raw, &tools, primed)
                } else {
                    Vec::new()
                };
                assert_eq!(
                    walk.bare_spans(),
                    Some(&expected[..]),
                    "{raw:?} primed={primed}"
                );
                checked += usize::from(!expected.is_empty());
            }
        }
    }
    assert!(checked > 20, "only {checked} replies had a bare call block");
}

/// A filter configured beyond what the span replay sets (an `<answer>`
/// wrapper, started content) does not lend its spans: the parse replays
/// for them, as it did, when the reply needs them at all.
#[test]
fn a_walk_that_cannot_share_its_spans_leaves_them_to_their_own_replay() {
    let tools = tools();
    let raw = format!("<think>plan</think>{BARE} tail");
    assert!(needs_bare_call_spans(&raw, Some(&tools), false));
    for (config, expected) in [
        (ReplyFilterConfig::new(Some(&tools), false), 1),
        (
            ReplyFilterConfig::new(Some(&tools), false).with_answer_wrapper(true),
            2,
        ),
        (
            ReplyFilterConfig::new(Some(&tools), false).with_content_started(true),
            2,
        ),
    ] {
        assert_eq!(
            ReplyWalk::new(&raw, &config, true).bare_spans().is_some(),
            expected == 1
        );
        let (_, walks) = walks_during(|| non_stream_tool_request(&raw, &config));
        assert_eq!(walks, expected, "{config:?}");
        // A reply that needs no spans is walked once whatever the filter.
        let (_, walks) = walks_during(|| non_stream_tool_request(HERMES, &config));
        assert_eq!(walks, 1, "{config:?}");
    }
}

fn timed<T>(label: &str, bytes: usize, run: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let out = run();
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(3),
        "{label}: {elapsed:?} for {bytes} bytes"
    );
    out
}

fn repeated(unit: &str, bytes: usize) -> String {
    unit.repeat(bytes / unit.len() + 1)
}

/// A body ends at the earliest of five markers. Searching each of them from
/// every message start reads the rest of the reply once per message for
/// every marker the reply never writes: 1 MiB of bare channel headers took
/// 10.3 s.
#[test]
fn try_harmony_reads_repeated_channel_headers_in_linear_time() {
    const MIB: usize = 1 << 20;
    let headers = repeated("<|channel|>analysis<|message|>", MIB);
    let parsed = timed("headers", headers.len(), || try_harmony(&headers)).expect("harmony");
    assert!(parsed.tool_calls.is_empty() && parsed.reasoning_content.is_none());

    let frames = repeated("<|channel|>analysis<|message|>x<|end|>", MIB);
    let parsed = timed("frames", frames.len(), || try_harmony(&frames)).expect("harmony");
    let reasoning = parsed.reasoning_content.expect("analysis frames");
    assert!(reasoning.starts_with("x\nx\n") && parsed.content.is_empty());

    let calls = repeated(
        "<|start|>assistant to=functions.get_time<|channel|>commentary json<|message|>{}<|call|>",
        MIB / 4,
    );
    let parsed = timed("calls", calls.len(), || try_harmony(&calls)).expect("harmony");
    assert!(
        parsed.tool_calls.len() == crate::server::tool_calls::formats::HARMONY_MAX_CALLS
            && parsed.errors.is_empty()
    );

    // No message marker after the first frame: the scan stops at the first
    // header that has none.
    let unterminated = format!(
        "<|channel|>final<|message|>a<|end|>{}",
        repeated("<|channel|>analysis ", MIB)
    );
    let parsed = timed("unterminated", unterminated.len(), || {
        try_harmony(&unterminated)
    })
    .expect("harmony");
    assert_eq!(parsed.content, "a");
}

/// Harmony frames among other families' markup, through the dispatcher and
/// the whole parse (#4101 review): the Harmony parser runs first and owns
/// such a reply, so its cost is the dispatcher's.
#[test]
fn a_reply_mixing_harmony_frames_with_other_families_parses_in_linear_time() {
    const BYTES: usize = 2 << 20;
    let tools = tools();
    let frame = "<|channel|>analysis<|message|>x<|end|>";
    let units = [
        format!("{frame}{HERMES}\n"),
        format!("{frame}<function=get_time></function><think>r</think>[TOOL_CALLS]"),
        format!("{frame}{BARE}<|python_tag|><invoke name=\"get_time\">"),
        format!("{frame}{frame}<"),
    ];
    for unit in &units {
        let raw = repeated(unit, BYTES);
        for primed in [false, true] {
            let config = ReplyFilterConfig::new(Some(&tools), primed);
            let label = format!("{unit:?} primed={primed}");
            timed(&label, raw.len(), || parse_tool_reply(&raw, &config));
            timed(&label, raw.len(), || parse_tool_calls_only(&raw, &config));
        }
        timed(unit, raw.len(), || {
            parse_tool_reply(&raw, &ReplyFilterConfig::new(None, false))
        });
    }
}

/// Every Pythonic call's `key=value` grammar must not be compiled again
/// (#4141 review): 1 MiB of calls took about 5 s when it was, before the
/// call cap (#4144) bounded the calls a reply returns. The GLM-4.7 and LongCat pair grammars, compiled
/// per call too, are bounded by their call cap but share the fix.
#[test]
fn many_pythonic_and_kv_grammar_calls_parse_in_linear_time() {
    const BYTES: usize = 2 << 20;
    let tools = tools();
    let units = [
        "<|tool_call_start|>[get_time(a=1), get_time(b='x')]<|tool_call_end|>",
        "[get_time(a=1), ",
        "<tool_call>get_time<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>",
        concat!(
            "<longcat_tool_call>get_time<longcat_arg_key>a</longcat_arg_key>",
            "<longcat_arg_value>1</longcat_arg_value></longcat_tool_call>"
        ),
    ];
    for unit in units {
        let raw = repeated(unit, BYTES);
        let config = ReplyFilterConfig::new(Some(&tools), false);
        let (parsed, _) = timed(unit, raw.len(), || parse_tool_reply(&raw, &config));
        // An unclosed bare list in prose is not a call attempt.
        let undelimited = !unit.contains('<');
        assert_eq!(parsed.tool_calls.is_empty(), undelimited, "{unit:?}");
        timed(unit, raw.len(), || parse_tool_calls_only(&raw, &config));
        timed(unit, raw.len(), || {
            parse_tool_reply(&raw, &ReplyFilterConfig::new(None, false))
        });
    }
    let calls = repeated(units[0], BYTES);
    let parsed = timed("try_pythonic", calls.len(), || {
        super::formats::try_pythonic(&calls)
    })
    .expect("pythonic");
    assert_eq!(parsed.tool_calls[1].arguments, r#"{"b":"x"}"#);
}

/// Inside the dispatcher no format parser builds the `content` that the
/// stream filter's replaces. Everything else a parser returns is the same
/// with and without that content, for every family's markup.
#[test]
fn a_parser_whose_content_is_unread_returns_the_same_calls() {
    use super::types::{ToolCallParseResult, UnreadContent};
    use super::{atem, deepseek_v4, formats, function_tags};

    type Parser = Box<dyn Fn(&str) -> Option<ToolCallParseResult>>;
    let tools = tools();
    let with_tools = |parse: fn(&str, Option<&[Tool]>) -> Option<ToolCallParseResult>| -> Parser {
        let tools = tools.clone();
        Box::new(move |text| parse(text, Some(&tools)))
    };
    let parsers: Vec<(&str, Parser)> = vec![
        ("hermes", Box::new(formats::try_hermes)),
        ("granite", Box::new(formats::try_granite)),
        ("gemma4", Box::new(formats::try_gemma4)),
        ("function_gemma", Box::new(formats::try_function_gemma)),
        ("llama3", Box::new(formats::try_llama3)),
        ("generic_json", Box::new(formats::try_generic_json)),
        ("mistral_nemo", Box::new(formats::try_mistral_nemo)),
        ("mistral_bracket", Box::new(formats::try_mistral_bracket)),
        ("functionary_v31", Box::new(formats::try_functionary_v31)),
        ("functionary_v32", Box::new(formats::try_functionary_v32)),
        ("command_r", Box::new(formats::try_command_r)),
        ("pythonic", Box::new(formats::try_pythonic)),
        ("kimi_k2", Box::new(formats::try_kimi_k2)),
        ("kimi_k3", Box::new(formats::try_kimi_k3)),
        ("harmony", Box::new(formats::try_harmony)),
        ("atem", Box::new(atem::try_atem)),
        ("deepseek_v4", Box::new(deepseek_v4::try_deepseek_v4)),
        ("minimax_m2", with_tools(formats::try_minimax_m2)),
        ("minimax_m3", with_tools(formats::try_minimax_m3)),
        ("glm47", with_tools(formats::try_glm47)),
        ("longcat", with_tools(formats::try_longcat)),
        ("minicpm5", with_tools(formats::try_minicpm5)),
        ("qwen3_coder", with_tools(formats::try_qwen3_coder)),
        (
            "functionary_reply",
            with_tools(function_tags::try_functionary_reply),
        ),
        (
            "qwen3_coder_reply",
            with_tools(function_tags::try_qwen3_coder_reply),
        ),
    ];
    let invoke = "<invoke name=\"get_time\"><parameter name=\"tz\">UTC</parameter></invoke>";
    let calls = [
        HERMES.to_string(),
        format!("<response>{HERMES}</response>"),
        "<|tool_call>call:get_time{tz:<|\"|>UTC<|\"|>}<tool_call|>".to_string(),
        "<start_function_call>call:get_time{tz:<escape>UTC<escape>}<end_function_call>".to_string(),
        r#"<|python_tag|>{"name": "get_time", "parameters": {}}<|eom_id|>"#.to_string(),
        r#"{"name": "get_time", "arguments": {"tz": "UTC"}}"#.to_string(),
        r#"[TOOL_CALLS] [{"name": "get_time", "arguments": {}}]"#.to_string(),
        r#"[TOOL_CALLS]get_time[ARGS]{"tz": "UTC"}"#.to_string(),
        r#"<function=get_time>{"tz": "UTC"}</function>"#.to_string(),
        BARE.to_string(),
        format!("<tool_call>{BARE}</tool_call>"),
        ">>>get_time\n{\"tz\": \"UTC\"}".to_string(),
        "Action: get_time\nAction Input: {\"tz\": \"UTC\"}".to_string(),
        "<|tool_call_start|>[get_time(tz='UTC')]<|tool_call_end|>".to_string(),
        "[get_time(tz='UTC')]".to_string(),
        concat!(
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_time:0",
            "<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>"
        )
        .to_string(),
        concat!(
            "<|channel|>analysis<|message|>think<|end|>",
            "<|start|>assistant<|channel|>commentary to=functions.get_time json<|message|>{}",
            "<|call|><|start|>assistant<|channel|>final<|message|>done<|return|>"
        )
        .to_string(),
        "<atem:function_calls><atem:invoke name=\"get_time\"></atem:invoke></atem:function_calls>"
            .to_string(),
        concat!(
            "<｜DSML｜function_calls><｜DSML｜invoke name=\"get_time\">",
            "</｜DSML｜invoke></｜DSML｜function_calls>"
        )
        .to_string(),
        format!("<minimax:tool_call>{invoke}</minimax:tool_call>"),
        invoke.to_string(),
        "<tool_call>get_time<arg_key>tz</arg_key><arg_value>UTC</arg_value></tool_call>"
            .to_string(),
        "<function name=\"get_time\"><param name=\"tz\">UTC</param></function>".to_string(),
        concat!(
            "<longcat_tool_call>get_time<longcat_arg_key>tz</longcat_arg_key>",
            "<longcat_arg_value>UTC</longcat_arg_value></longcat_tool_call>"
        )
        .to_string(),
        concat!(
            "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"get_time\">",
            "]<]minimax[>[<tz>UTC]<]minimax[>[</tz>]<]minimax[>[</invoke>",
            "]<]minimax[>[</tool_call>"
        )
        .to_string(),
        concat!(
            "check<|close|>think<|sep|><|open|>response<|sep|>21C.<|close|>response<|sep|>",
            "<|open|>tools<|sep|><|open|>call tool=\"get_time\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"tz\" type=\"string\"<|sep|>UTC<|close|>argument<|sep|>",
            "<|close|>call<|sep|><|close|>tools<|sep|>"
        )
        .to_string(),
    ];
    // Each call alone, in prose, doubled with markup between, cut off, and
    // next to every other family's call.
    let mut texts = Vec::new();
    for call in &calls {
        texts.push(call.clone());
        texts.push(format!("Before. {call} After </tool_call> text."));
        texts.push(format!(
            "{call}\n<tool_call>between</minimax:tool_call>{call}"
        ));
        let cut = (0..=call.len() * 2 / 3)
            .rev()
            .find(|&at| call.is_char_boundary(at))
            .unwrap_or(0);
        texts.push(format!("lead <think>t</think>{}", &call[..cut]));
        for other in &calls {
            texts.push(format!("{call} mid {other} end"));
        }
    }
    let mut claimed = std::collections::HashMap::new();
    for text in &texts {
        for (name, parse) in &parsers {
            let read = parse(text);
            let unread = {
                let _unread = UnreadContent::enter();
                parse(text)
            };
            assert_eq!(read.is_some(), unread.is_some(), "{name} on {text:?}");
            let (Some(read), Some(unread)) = (read, unread) else {
                continue;
            };
            assert_eq!(read.format, unread.format, "{name} on {text:?}");
            assert_eq!(read.tool_calls, unread.tool_calls, "{name} on {text:?}");
            assert_eq!(read.errors, unread.errors, "{name} on {text:?}");
            assert_eq!(
                read.reasoning_content, unread.reasoning_content,
                "{name} on {text:?}"
            );
            assert_eq!(unread.content, "", "{name} on {text:?}");
            if !read.tool_calls.is_empty() {
                *claimed.entry(*name).or_insert(0usize) += 1;
            }
        }
    }
    // Every parser found calls somewhere, so each one was compared.
    for (name, _) in &parsers {
        assert!(claimed.contains_key(name), "{name} parsed no call");
    }
    // The mark is gone with its scope.
    assert!(super::types::content_is_read());
}
