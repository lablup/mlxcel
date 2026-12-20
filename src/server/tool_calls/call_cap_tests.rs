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

//! Per-reply call caps of the families that had none (#4147): the shared
//! tagged-region scanner (Hermes, Functionary v3.1, the Granite
//! `<tool_call>` form, Gemma 4, function-calling Gemma) and the list, line
//! and channel grammars (Llama 3, Mistral Nemo, generic JSON, Functionary
//! v3.2, Command R, Kimi K2, Granite `<|tool_call|>` lists, Harmony). Each
//! returns at most its cap in calls plus errors. The stream side of the same
//! caps is in `stream_parity_cap_tests.rs`.

use super::formats::{
    COMMAND_R_MAX_CALLS, FUNCTIONARY_V32_MAX_CALLS, GENERIC_JSON_MAX_CALLS, HARMONY_MAX_CALLS,
    KIMI_K2_MAX_CALLS, LLAMA3_MAX_CALLS, MISTRAL_MAX_CALLS, TAGGED_MAX_CALLS, try_command_r,
    try_function_gemma, try_functionary_v31, try_functionary_v32, try_gemma4, try_generic_json,
    try_granite, try_harmony, try_hermes, try_kimi_k2, try_llama3, try_mistral_nemo,
};
use super::granite_native::{GRANITE_NATIVE_MAX_CALLS, try_granite_native};
use super::inkling::INKLING_MAX_CALLS;
use super::parse_tool_calls;
use super::types::ToolCallParseResult;
use crate::server::types::request::{FunctionDefinition, Tool};

const HERMES_G: &str = r#"<tool_call>{"name":"g","arguments":{}}</tool_call>"#;
const FUNCTIONARY_G: &str = "<function=g>{}</function>";
const ELEMENT_G: &str = r#"{"name":"g","arguments":{}}"#;

fn tools() -> [Tool; 1] {
    [Tool {
        tool_type: "function".to_string(),
        function: FunctionDefinition {
            name: "g".to_string(),
            description: None,
            parameters: None,
        },
    }]
}

fn entries(result: &ToolCallParseResult) -> usize {
    result.tool_calls.len() + result.errors.len()
}

/// `frame` then `gap`, `count` times, between `Intro.\n` and `tail`.
fn framed(frame: &str, gap: &str, count: usize) -> String {
    format!("Intro.\n{}tail", format!("{frame}{gap}").repeat(count))
}

/// The content of a `framed` reply cut at the opener past the cap: the
/// prose before every frame that was read, and nothing from that opener on.
fn content_through(gap: &str, frames: usize) -> String {
    format!("Intro.\n{}", gap.repeat(frames)).trim().to_string()
}

/// A JSON list of `count` call elements.
fn list(count: usize) -> String {
    format!("[{}]", vec![ELEMENT_G; count].join(", "))
}

/// Hermes frames separated by prose: the cap's worth of calls, no error for
/// the frames past it, and content that ends at the opener past the cap.
#[test]
fn hermes_frames_are_capped_at_the_opener_past_the_cap() {
    let raw = framed(HERMES_G, "\nmid\n", TAGGED_MAX_CALLS + 6);
    let result = try_hermes(&raw).expect("hermes");
    assert_eq!(result.tool_calls.len(), TAGGED_MAX_CALLS);
    assert!(result.errors.is_empty(), "{:?}", result.errors.first());
    assert_eq!(result.content, content_through("\nmid\n", TAGGED_MAX_CALLS));
}

/// Functionary v3.1 frames, separated by prose and as one run.
#[test]
fn functionary_v31_frames_are_capped_at_the_opener_past_the_cap() {
    for (gap, content) in [
        ("\nmid\n", content_through("\nmid\n", TAGGED_MAX_CALLS)),
        ("", "Intro.".to_string()),
    ] {
        let raw = framed(FUNCTIONARY_G, gap, TAGGED_MAX_CALLS + 6);
        let result = try_functionary_v31(&raw).expect("functionary v3.1");
        assert_eq!(result.tool_calls.len(), TAGGED_MAX_CALLS, "gap {gap:?}");
        assert!(result.errors.is_empty(), "gap {gap:?}");
        assert_eq!(result.content, content, "gap {gap:?}");
    }
}

/// Valid calls interleaved with regions that are not calls share the cap.
#[test]
fn tagged_calls_and_errors_share_the_cap() {
    let pair = format!("{HERMES_G}\n<tool_call>not json</tool_call>\n");
    let raw = format!("Intro.\n{}tail", pair.repeat(TAGGED_MAX_CALLS));
    let result = try_hermes(&raw).expect("hermes");
    assert_eq!(entries(&result), TAGGED_MAX_CALLS);
    assert_eq!(result.tool_calls.len(), TAGGED_MAX_CALLS / 2);
    assert_eq!(result.content, "Intro.");

    let pair = format!("{FUNCTIONARY_G}<function=g>not json</function>");
    let raw = format!("Intro.\n{}tail", pair.repeat(TAGGED_MAX_CALLS));
    let result = try_functionary_v31(&raw).expect("functionary v3.1");
    assert_eq!(entries(&result), TAGGED_MAX_CALLS);
    assert_eq!(result.tool_calls.len(), TAGGED_MAX_CALLS / 2);
}

/// A region that yields several entries (earlier calls that lost their
/// close, then a call) never pushes the total past the cap: its surplus
/// errors are dropped and its call is kept.
#[test]
fn a_multi_entry_region_is_truncated_to_the_cap() {
    let nested = format!("<tool_call>{{bad <tool_call>{{bad {HERMES_G}");
    let raw = format!(
        "Intro.\n{}{nested}\nmid\n{HERMES_G}tail",
        HERMES_G.repeat(TAGGED_MAX_CALLS - 1)
    );
    let result = try_hermes(&raw).expect("hermes");
    assert_eq!(entries(&result), TAGGED_MAX_CALLS);
    assert_eq!(result.tool_calls.len(), TAGGED_MAX_CALLS);
    assert_eq!(result.content, "Intro.\n\nmid");
}

/// A block the reply ends inside keeps its call while there is room (the
/// streamer has started it), ahead of its own error, and adds nothing once
/// the cap stopped the scan before it.
#[test]
fn an_unterminated_block_respects_the_cap() {
    let open = r#"<tool_call>{"name":"g","arguments":{"a":1"#;
    for (complete, calls) in [
        (TAGGED_MAX_CALLS - 2, TAGGED_MAX_CALLS - 1),
        (TAGGED_MAX_CALLS - 1, TAGGED_MAX_CALLS),
        (TAGGED_MAX_CALLS, TAGGED_MAX_CALLS),
        (TAGGED_MAX_CALLS + 3, TAGGED_MAX_CALLS),
    ] {
        let raw = format!("Intro.\n{}{open}", HERMES_G.repeat(complete));
        let result = try_hermes(&raw).expect("hermes");
        assert_eq!(result.tool_calls.len(), calls, "{complete} complete");
        assert!(entries(&result) <= TAGGED_MAX_CALLS, "{complete} complete");
        let cut_off = result.tool_calls.last().expect("a call").arguments == r#"{"a":1"#;
        assert_eq!(cut_off, complete < TAGGED_MAX_CALLS, "{complete} complete");
    }
}

/// The Granite `<tool_call>` form, Gemma 4 and function-calling Gemma use
/// the same scanner, so the same cap and content rule apply.
#[test]
fn granite_gemma4_and_function_gemma_share_the_tagged_cap() {
    let over = TAGGED_MAX_CALLS + 6;
    let granite = format!(
        "Intro.\n<response>{}</response>tail",
        format!("{HERMES_G}\nmid\n").repeat(over)
    );
    let gemma4 = framed("<|tool_call>call:g{}<tool_call|>", "\nmid\n", over);
    let function_gemma = framed(
        "<start_function_call>call:g{}<end_function_call>",
        "\nmid\n",
        over,
    );
    for (name, result) in [
        ("granite", try_granite(&granite)),
        ("gemma4", try_gemma4(&gemma4)),
        ("function gemma", try_function_gemma(&function_gemma)),
    ] {
        let result = result.expect(name);
        assert_eq!(result.tool_calls.len(), TAGGED_MAX_CALLS, "{name}");
        assert!(result.errors.is_empty(), "{name}");
        assert_eq!(
            result.content,
            content_through("\nmid\n", TAGGED_MAX_CALLS),
            "{name}"
        );
    }
}

/// Llama 3 lists read their first elements up to the cap: after
/// `<|python_tag|>`, bare, cut off, and with a malformed element behind them.
#[test]
fn llama3_lists_are_capped() {
    let over = LLAMA3_MAX_CALLS + 6;
    let full = list(over);
    let mixed = format!(
        "[{}]",
        vec![format!("{ELEMENT_G}, {{\"name\":\"g\"}}"); over / 2].join(", ")
    );
    for raw in [
        format!("Intro.<|python_tag|>{full}"),
        full.clone(),
        format!("<|python_tag|>{}", &full[..full.len() - 1]),
        format!("<|python_tag|>{}, {{]", &full[..full.len() - 1]),
        format!("<|python_tag|>{mixed}"),
    ] {
        let result = try_llama3(&raw).expect("llama3");
        assert_eq!(entries(&result), LLAMA3_MAX_CALLS, "{raw:.40}");
        assert!(result.tool_calls.len() >= LLAMA3_MAX_CALLS / 2, "{raw:.40}");
    }
    // A list the reply ends inside an element of: the cut-off element counts.
    let cut = format!("<|python_tag|>[{}", format!("{ELEMENT_G}, ").repeat(over));
    let cut = format!("{cut}{{\"name\":\"g\",\"parameters\":{{\"a\":1");
    let result = try_llama3(&cut).expect("llama3");
    assert_eq!(result.tool_calls.len(), LLAMA3_MAX_CALLS);
    assert!(result.tool_calls.iter().all(|call| call.arguments == "{}"));
}

/// A Mistral Nemo list reads its first elements up to the cap.
#[test]
fn mistral_nemo_lists_are_capped() {
    let over = MISTRAL_MAX_CALLS + 6;
    let full = list(over);
    for raw in [
        format!("[TOOL_CALLS] {full}"),
        format!("[TOOL_CALLS] {}", &full[..full.len() - 1]),
        format!(
            "[TOOL_CALLS] [{}]",
            vec!["{\"name\":\"g\"}"; over].join(",")
        ),
    ] {
        let result = try_mistral_nemo(&raw).expect("mistral nemo");
        assert_eq!(entries(&result), MISTRAL_MAX_CALLS, "{raw:.40}");
    }
    let result = try_mistral_nemo(&format!("[TOOL_CALLS] {full}")).expect("mistral nemo");
    assert_eq!(result.tool_calls.len(), MISTRAL_MAX_CALLS);
}

/// A bare JSON list reads its first entries up to the cap.
#[test]
fn generic_json_lists_are_capped() {
    let over = GENERIC_JSON_MAX_CALLS + 6;
    let result = try_generic_json(&list(over)).expect("generic json");
    assert_eq!(result.tool_calls.len(), GENERIC_JSON_MAX_CALLS);
    let mixed = format!(
        "[{}]",
        vec![format!("{ELEMENT_G}, {{\"name\":\"g\"}}"); over / 2].join(", ")
    );
    let result = try_generic_json(&mixed).expect("generic json");
    assert_eq!(entries(&result), GENERIC_JSON_MAX_CALLS);
}

/// Functionary v3.2 and Command R blocks past the cap are dropped, and the
/// content stays the text outside the blocks.
#[test]
fn functionary_v32_and_command_r_blocks_are_capped() {
    let over = FUNCTIONARY_V32_MAX_CALLS + 6;
    let raw = format!("Intro.\n{}", ">>>g\n{}\n".repeat(over));
    let result = try_functionary_v32(&raw).expect("functionary v3.2");
    assert_eq!(result.tool_calls.len(), FUNCTIONARY_V32_MAX_CALLS);
    assert!(result.errors.is_empty());
    assert_eq!(result.content, "Intro.");
    let raw = format!("Intro.\n{}", ">>>g\n{}\n>>>g\nnot json\n".repeat(over / 2));
    let result = try_functionary_v32(&raw).expect("functionary v3.2");
    assert_eq!(entries(&result), FUNCTIONARY_V32_MAX_CALLS);

    let over = COMMAND_R_MAX_CALLS + 6;
    let raw = format!(
        "Intro.\n{}tail",
        "Action: g\nAction Input: {}\n".repeat(over)
    );
    let result = try_command_r(&raw).expect("command r");
    assert_eq!(result.tool_calls.len(), COMMAND_R_MAX_CALLS);
    assert!(result.errors.is_empty());
    assert_eq!(result.content, "Intro.\ntail");
    // A header with no input is an error, and counts.
    let raw = "Action: g\nAction: g\nAction Input: {}\n".repeat(over);
    let result = try_command_r(&raw).expect("command r");
    assert_eq!(entries(&result), COMMAND_R_MAX_CALLS);
}

/// A Kimi K2 section reads its first call segments up to the cap; the
/// content is the text around the section.
#[test]
fn kimi_k2_sections_are_capped() {
    let over = KIMI_K2_MAX_CALLS + 6;
    let call = "<|tool_call_begin|>functions.g:0<|tool_call_argument_begin|>{}<|tool_call_end|>";
    let bad = "<|tool_call_begin|>nothing<|tool_call_end|>";
    for (body, calls) in [
        (call.repeat(over), KIMI_K2_MAX_CALLS),
        (
            format!("{call}{bad}").repeat(over / 2),
            KIMI_K2_MAX_CALLS / 2,
        ),
    ] {
        let raw =
            format!("Intro.<|tool_calls_section_begin|>{body}<|tool_calls_section_end|> tail");
        let result = try_kimi_k2(&raw).expect("kimi k2");
        assert_eq!(entries(&result), KIMI_K2_MAX_CALLS);
        assert_eq!(result.tool_calls.len(), calls);
        assert_eq!(result.content, "Intro. tail");
    }
}

/// Granite `<|tool_call|>` lists share one cap across a reply's regions.
#[test]
fn granite_native_lists_are_capped_across_regions() {
    let over = GRANITE_NATIVE_MAX_CALLS + 6;
    let full = list(over);
    let regions = format!("<|tool_call|>[{ELEMENT_G}]\nmid\n").repeat(over);
    let mixed = format!("<|tool_call|>[{ELEMENT_G}, 1]\n<|tool_call|>[]\n").repeat(over);
    for (raw, calls) in [
        (
            format!("<|tool_call|>{full} tail"),
            GRANITE_NATIVE_MAX_CALLS,
        ),
        (
            format!("<|tool_call|>{}", &full[..full.len() - 1]),
            GRANITE_NATIVE_MAX_CALLS,
        ),
        (regions, GRANITE_NATIVE_MAX_CALLS),
        (mixed, GRANITE_NATIVE_MAX_CALLS / 2),
    ] {
        let result = try_granite_native(&raw).expect("granite native");
        assert_eq!(result.tool_calls.len(), calls, "{raw:.40}");
        assert_eq!(entries(&result), GRANITE_NATIVE_MAX_CALLS, "{raw:.40}");
    }
}

/// Harmony tool-call messages past the cap are dropped; the messages on the
/// other channels are still routed.
#[test]
fn harmony_tool_messages_are_capped() {
    let over = HARMONY_MAX_CALLS + 6;
    let call = concat!(
        "<|start|>assistant<|channel|>commentary to=functions.g <|constrain|>json",
        "<|message|>{}<|call|>"
    );
    let bad = "<|start|>assistant<|channel|>commentary to=functions.g<|message|>[]<|call|>";
    let last = "<|start|>assistant<|channel|>final<|message|>done<|return|>";
    for (body, calls) in [
        (call.repeat(over), HARMONY_MAX_CALLS),
        (
            format!("{call}{bad}").repeat(over / 2),
            HARMONY_MAX_CALLS / 2,
        ),
    ] {
        let raw = format!("<|channel|>analysis<|message|>plan<|end|>{body}{last}");
        let result = try_harmony(&raw).expect("harmony");
        assert_eq!(entries(&result), HARMONY_MAX_CALLS);
        assert_eq!(result.tool_calls.len(), calls);
        assert_eq!(result.content, "done");
        assert_eq!(result.reasoning_content.as_deref(), Some("plan"));
    }
}

/// The caps hold in the dispatcher the routes call, not only in the format
/// parsers: every family's reply past its cap returns the cap's worth of
/// calls.
#[test]
fn the_dispatcher_returns_capped_calls_for_every_family() {
    let tools = tools();
    let over = TAGGED_MAX_CALLS + 6;
    let kimi = "<|tool_call_begin|>functions.g:0<|tool_call_argument_begin|>{}<|tool_call_end|>";
    let harmony = concat!(
        "<|start|>assistant<|channel|>commentary to=functions.g <|constrain|>json",
        "<|message|>{}<|call|>"
    );
    for (name, raw) in [
        ("hermes", framed(HERMES_G, "\nmid\n", over)),
        ("functionary v3.1", framed(FUNCTIONARY_G, "\nmid\n", over)),
        (
            "granite",
            format!(
                "<response>{}</response>",
                format!("{HERMES_G}\n").repeat(over)
            ),
        ),
        (
            "gemma4",
            framed("<|tool_call>call:g{}<tool_call|>", "\nmid\n", over),
        ),
        (
            "function gemma",
            framed(
                "<start_function_call>call:g{}<end_function_call>",
                "\nmid\n",
                over,
            ),
        ),
        ("llama3", format!("<|python_tag|>{}", list(over))),
        ("bare json", list(over)),
        ("mistral nemo", format!("[TOOL_CALLS] {}", list(over))),
        ("functionary v3.2", ">>>g\n{}\n".repeat(over)),
        ("command r", "Action: g\nAction Input: {}\n".repeat(over)),
        (
            "kimi k2",
            format!(
                "<|tool_calls_section_begin|>{}<|tool_calls_section_end|>",
                kimi.repeat(over)
            ),
        ),
        ("granite native", format!("<|tool_call|>{}", list(over))),
        ("harmony", harmony.repeat(over)),
    ] {
        let parsed = parse_tool_calls(&raw, Some(&tools));
        assert_eq!(parsed.tool_calls.len(), TAGGED_MAX_CALLS, "{name}");
    }
}

const INKLING_G: &str =
    r#"<|message_model|>g<|content_invoke_tool_json|>{"name":"g"}<|end_message|>"#;
const INKLING_BAD: &str = "<|message_model|>g<|content_invoke_tool_json|>{not json<|end_message|>";

/// Inkling frames past the cap add neither a call nor an error.
#[test]
fn inkling_frames_are_capped() {
    let raw = INKLING_G.repeat(INKLING_MAX_CALLS + 6);
    let result = parse_tool_calls(&raw, Some(&tools()));
    assert_eq!(result.tool_calls.len(), INKLING_MAX_CALLS);
    assert!(result.errors.is_empty(), "{:?}", result.errors.first());
}

/// Valid and invalid frames share the cap.
#[test]
fn inkling_calls_and_errors_share_the_cap() {
    let raw = format!("{INKLING_G}{INKLING_BAD}").repeat(INKLING_MAX_CALLS / 2 + 3);
    let result = parse_tool_calls(&raw, Some(&tools()));
    assert_eq!(entries(&result), INKLING_MAX_CALLS);
    assert_eq!(result.tool_calls.len(), INKLING_MAX_CALLS / 2);
}

/// The streamer stops at the same frame as the final parse, so no streamed
/// call is an orphan of the parse.
#[test]
fn inkling_streamer_stops_at_the_cap() {
    use super::incremental::IncrementalToolCallStreamer;
    use super::parser::parse_tool_calls_only;
    use super::reply_content::ReplyFilterConfig;
    let tools = tools();
    let raw = INKLING_G.repeat(INKLING_MAX_CALLS + 6);
    let (parsed, origins) =
        parse_tool_calls_only(&raw, &ReplyFilterConfig::new(Some(&tools), false));
    assert_eq!(parsed.tool_calls.len(), INKLING_MAX_CALLS);
    let per_char: Vec<String> = raw.chars().map(String::from).collect();
    for pieces in [vec![raw.clone()], per_char] {
        let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
        for piece in &pieces {
            streamer.feed(piece);
        }
        assert_eq!(streamer.calls().len(), INKLING_MAX_CALLS);
        let plan = streamer.plan_quiet(&parsed.tool_calls, &origins);
        assert!(plan.orphans.is_empty(), "{} orphans", plan.orphans.len());
    }
}
