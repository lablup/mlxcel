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

//! NVIDIA Nemotron-Labs-Cascade-3-30B-A3B chat template, reasoning split and
//! tool calls (#4161).
//!
//! The template is ChatML with two switches, `enable_thinking` (default true)
//! and `truncate_history_thinking` (default false). Its generation prompt
//! primes a bare `<think>` (no trailing newline, unlike Nano 3's `<think>\n`)
//! in thinking mode and a closed `<think></think>` in instruct mode, so the
//! model's reply is `reasoning</think>answer` or a plain answer. Tool calls use
//! the Qwen3-Coder XML shape and tool results render under a `tool` role.
//! The fixture is the checkpoint's own file (see `SOURCE.md`).

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::chat_template::ChatTemplateProcessor;
use super::chat_template_kwargs::{
    ChatTemplateKwargs, extract_request_kwargs, merge_server_and_request,
};
use super::routes::chat::{self, is_prompt_primed_open_thinking};
use super::tool_calls::{ReplyFilterConfig, parse_tool_calls_with_context};
use super::types::request::{FunctionDefinition, Tool};

const TEMPLATE: &str = include_str!("../../tests/fixtures/nemotron_cascade3/chat_template.jinja");
const TEMPLATE_SHA256: &str = "4b82ee810198cef6707e07968e8c892b6083a65928246d6e8bf7d487134809ba";

/// The processor as the server builds it for this checkpoint: its tokenizer
/// declares `<think>` / `</think>`, so `server::startup` defaults the
/// `enable_thinking` kwarg to true (mlx-lm PR #1114), which is also the
/// template's own default.
fn processor() -> ChatTemplateProcessor {
    let mut processor = ChatTemplateProcessor::with_template(TEMPLATE.to_string());
    processor.set_default_enable_thinking(true);
    processor
}

fn kwargs(pairs: &[(&str, Value)]) -> ChatTemplateKwargs {
    let mut map = Map::new();
    for (key, value) in pairs {
        map.insert((*key).to_string(), value.clone());
    }
    ChatTemplateKwargs::from_json_object(map)
}

fn render(messages: Value, tools: Option<&[Tool]>, kwargs: &ChatTemplateKwargs) -> String {
    processor()
        .apply_raw_with_kwargs(&messages, tools, kwargs)
        .expect("render Cascade-3 chat template")
}

fn tools() -> Vec<Tool> {
    vec![
        Tool {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "get_weather".to_string(),
                description: Some("Get the current weather for a city.".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                })),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "get_time".to_string(),
                description: Some("Get the local time for a city.".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                })),
            },
        },
    ]
}

fn user(content: &str) -> Value {
    json!([{"role": "user", "content": content}])
}

#[test]
fn cascade3_template_fixture_hash_matches_checkpoint() {
    let digest = Sha256::digest(TEMPLATE.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, TEMPLATE_SHA256);
}

/// Thinking is the server's default for this checkpoint: the prompt ends in a
/// bare `<think>`.
/// `enable_thinking: false` ends it in a closed `<think></think>` instead.
#[test]
fn cascade3_generation_prompt_suffix_follows_enable_thinking() {
    let messages = user("What is 17*23?");
    let default = render(messages.clone(), None, &ChatTemplateKwargs::new());
    assert!(
        default.ends_with(
            "<|im_start|>user\nWhat is 17*23?<|im_end|>\n<|im_start|>assistant\n<think>"
        ),
        "{default:?}"
    );

    let thinking = render(
        messages.clone(),
        None,
        &kwargs(&[("enable_thinking", json!(true))]),
    );
    assert_eq!(thinking, default);

    let instruct = render(
        messages,
        None,
        &kwargs(&[("enable_thinking", json!(false))]),
    );
    assert!(
        instruct.ends_with("<|im_start|>assistant\n<think></think>"),
        "{instruct:?}"
    );
    assert_eq!(
        instruct.strip_suffix("<think></think>"),
        default.strip_suffix("<think>")
    );
}

/// The whole single-turn render, which `tests/cascade3_real.rs` spells out
/// by hand for its in-process greedy gate: an empty system block, the user
/// turn, then the generation prompt.
#[test]
fn cascade3_single_turn_render_is_exact() {
    let rendered = render(user("Hi"), None, &ChatTemplateKwargs::new());
    assert_eq!(
        rendered,
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
         <|im_start|>assistant\n<think>"
    );
}

/// The server decides whether a prompt primed an open thinking block from
/// the tokenizer's `<think>` / `</think>` markers, not from a suffix table
/// that expects Nano 3's `<think>\n`. Cascade-3's bare `<think>` reads as
/// primed; the instruct prompt's closed `<think></think>` does not.
#[test]
fn cascade3_bare_think_generation_prompt_reads_as_primed() {
    let markers = crate::tokenizer::ThinkingMarkers {
        think_start: Some("<think>".to_string()),
        think_end: Some("</think>".to_string()),
        ..Default::default()
    };
    let thinking = render(user("Hi"), None, &ChatTemplateKwargs::new());
    let instruct = render(
        user("Hi"),
        None,
        &kwargs(&[("enable_thinking", json!(false))]),
    );
    assert!(is_prompt_primed_open_thinking(&markers, &thinking));
    assert!(!is_prompt_primed_open_thinking(&markers, &instruct));
}

/// A request's `chat_template_kwargs` reach the template through the server's
/// merge, and win over a server-wide default.
#[test]
fn cascade3_request_chat_template_kwargs_reach_the_template() {
    let server = kwargs(&[("enable_thinking", json!(true))]);
    let request = extract_request_kwargs(
        Some(&Map::from_iter([(
            "enable_thinking".to_string(),
            json!(false),
        )])),
        None,
    );
    let merged = merge_server_and_request(Some(&server), &request);
    let rendered = render(user("Hi"), None, &merged);
    assert!(rendered.ends_with("<think></think>"), "{rendered:?}");
}

/// `truncate_history_thinking` defaults to false on Cascade-3 (Nano 3 defaults
/// it to true): earlier assistant reasoning stays in the history unless the
/// request turns truncation on.
#[test]
fn cascade3_truncate_history_thinking_defaults_off() {
    let history = json!([
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "reasoning_content": "Two plus two.", "content": "4"},
        {"role": "user", "content": "And 3+3?"}
    ]);
    let kept = render(history.clone(), None, &ChatTemplateKwargs::new());
    assert!(
        kept.contains("<|im_start|>assistant\n<think>Two plus two.</think>4<|im_end|>\n"),
        "{kept:?}"
    );

    let truncated = render(
        history,
        None,
        &kwargs(&[("truncate_history_thinking", json!(true))]),
    );
    assert!(!truncated.contains("Two plus two."), "{truncated:?}");
    assert!(
        truncated.contains("<|im_start|>assistant\n<think></think>4<|im_end|>\n"),
        "{truncated:?}"
    );
}

/// A full tool turn: the tool list in the system block, the assistant's call
/// in Qwen3-Coder XML (arguments as a mapping, which is what the server's
/// `normalize_tool_call_arguments` hands the template), and the result under
/// a `tool` role rather than Nano 3's `user`.
#[test]
fn cascade3_template_renders_tools_calls_and_results() {
    let tools = tools();
    let rendered = render(
        json!([
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "reasoning_content": "I should call the weather tool.",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Paris", "units": "celsius"}
                    }
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 18}"}
        ]),
        Some(&tools),
        &ChatTemplateKwargs::new(),
    );

    assert!(rendered.starts_with("<|im_start|>system\n"), "{rendered:?}");
    assert!(rendered.contains("<tools>"), "{rendered:?}");
    assert!(
        rendered.contains("<name>get_weather</name>"),
        "{rendered:?}"
    );
    assert!(
        rendered.contains(
            "<|im_start|>assistant\n<think>I should call the weather tool.</think>\n\
             <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
             <parameter=units>\ncelsius\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n"
        ),
        "{rendered:?}"
    );
    assert!(
        rendered.contains(
            "<|im_start|>tool\n<tool_response>\n{\"temp_c\": 18}\n</tool_response>\n<|im_end|>\n"
        ),
        "{rendered:?}"
    );
    assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));
}

/// The template carries no ATEM, DSML or MiniCPM-5 markers, so the server
/// keeps its auto-detecting parser, which reads the Qwen3-Coder XML shape.
#[test]
fn cascade3_tool_call_format_is_auto_detected() {
    let processor = processor();
    assert_eq!(processor.default_tool_call_format(), None);
    assert_eq!(
        processor.tool_call_parser_name(None).as_deref(),
        Some("mlxcel")
    );
    assert_eq!(processor.resolve_tool_call_format(None), None);
    assert_eq!(processor.forced_tool_call_format(), None);
}

#[derive(Debug, PartialEq)]
struct Reply {
    content: String,
    reasoning: String,
    calls: Vec<(String, Value)>,
}

fn calls_of(parsed: &[super::tool_calls::ParsedToolCall]) -> Vec<(String, Value)> {
    parsed
        .iter()
        .map(|call| {
            (
                call.name.clone(),
                serde_json::from_str(&call.arguments).expect("arguments are JSON"),
            )
        })
        .collect()
}

/// The non-streamed chat route: `shape_tool_chat_reply`, the function the
/// route calls for a tools request, with the default `deepseek` reasoning
/// format.
fn non_streamed(raw: &str, primed: bool) -> Reply {
    let tools = tools();
    let (shaped, parsed) = chat::shape_tool_chat_reply(
        raw,
        Some(&tools),
        primed,
        false,
        crate::server::ReasoningFormat::DeepSeek,
    );
    Reply {
        content: shaped.content,
        reasoning: shaped.reasoning_content.unwrap_or_default(),
        calls: calls_of(&parsed.tool_calls),
    }
}

/// The streaming route, fed in `width`-byte pieces: deltas from the filter
/// the route builds (`ReplyFilterConfig::stream_filter`, which also reads bare
/// `<function=` blocks), calls from the end-of-stream parse.
fn streamed(raw: &str, primed: bool, width: usize) -> Reply {
    let tools = tools();
    let mut filter = ReplyFilterConfig::new(Some(&tools), primed).stream_filter();
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut start = 0;
    while start < raw.len() {
        let mut end = (start + width).min(raw.len());
        while !raw.is_char_boundary(end) {
            end += 1;
        }
        let out = filter.feed(&raw[start..end]);
        content.push_str(out.content.as_deref().unwrap_or(""));
        reasoning.push_str(out.reasoning.as_deref().unwrap_or(""));
        start = end;
    }
    let out = filter.flush();
    content.push_str(out.content.as_deref().unwrap_or(""));
    reasoning.push_str(out.reasoning.as_deref().unwrap_or(""));
    let parsed = parse_tool_calls_with_context(raw, Some(&tools), primed);
    Reply {
        content,
        reasoning,
        calls: calls_of(&parsed.tool_calls),
    }
}

/// Both routes under several chunkings must give the client the same
/// content, reasoning and calls, byte for byte.
fn both_paths(raw: &str, primed: bool) -> Reply {
    let reply = non_streamed(raw, primed);
    for width in [1, 5, 17, raw.len().max(1)] {
        let streamed = streamed(raw, primed, width);
        assert_eq!(streamed, reply, "width {width}");
    }
    reply
}

/// A thinking-mode reply: the prompt already holds `<think>`, so the model
/// writes `reasoning</think>answer`.
#[test]
fn cascade3_prompt_primed_reply_splits_reasoning_from_content() {
    let raw = "17*23 = 17*20 + 17*3 = 340 + 51 = 391.\n</think>\n17 * 23 = **391**.";
    let reply = both_paths(raw, true);
    assert_eq!(
        reply.reasoning.trim(),
        "17*23 = 17*20 + 17*3 = 340 + 51 = 391."
    );
    assert_eq!(reply.content.trim(), "17 * 23 = **391**.");
    assert!(reply.calls.is_empty());
}

/// An instruct-mode reply (`<think></think>` already closed in the prompt):
/// no reasoning, and a stray `</think>` the model might still write does not
/// reach the content.
#[test]
fn cascade3_instruct_reply_has_clean_content_and_no_reasoning() {
    for raw in [
        "17 * 23 = 391.",
        "</think>17 * 23 = 391.",
        "\n</think>\n17 * 23 = 391.",
    ] {
        let reply = both_paths(raw, false);
        assert_eq!(reply.reasoning, "", "{raw:?}");
        assert_eq!(reply.content, "17 * 23 = 391.", "{raw:?}");
        assert!(reply.calls.is_empty(), "{raw:?}");
    }
}

/// Two calls, the first with two parameters, emitted after the reasoning
/// closes, as Cascade-3 writes them.
#[test]
fn cascade3_multi_parameter_multi_call_after_reasoning_parses() {
    let raw = "The user wants weather and time in Paris. I will call both tools.\n</think>\n\n\
               <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
               <parameter=units>\ncelsius\n</parameter>\n</function>\n</tool_call>\n\
               <tool_call>\n<function=get_time>\n<parameter=city>\nParis\n</parameter>\n\
               </function>\n</tool_call>\n";
    let reply = both_paths(raw, true);
    assert_eq!(
        reply.reasoning.trim(),
        "The user wants weather and time in Paris. I will call both tools."
    );
    assert_eq!(reply.content.trim(), "");
    assert_eq!(
        reply.calls,
        vec![
            (
                "get_weather".to_string(),
                json!({"city": "Paris", "units": "celsius"})
            ),
            ("get_time".to_string(), json!({"city": "Paris"})),
        ]
    );
}
