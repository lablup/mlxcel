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

//! Tests for the native DeepSeek-V4 prompt encoder (#3205).
//!
//! The `matches_reference_encoder_*` expectations were produced once by the
//! official `encoding_dsv4.encode_messages` (deepseek-ai/DeepSeek-V4-Flash-0731
//! revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062) behind a copy of
//! mlx-vlm's `encode_deepseek_v4_prompt` request normalization (Blaizzy/mlx-vlm
//! 25ead5d2c72f509c03ff570cae2041cbf54fa408), and pasted as literals. The two
//! `official_case_*` requests are the reference's own `test_input_1.json` /
//! `test_input_2.json`; their expectations equal its `test_output_1.txt` /
//! `test_output_2.txt` byte for byte.

use std::time::{Duration, Instant};

use super::*;
use crate::server::types::request::{Message, Tool};

#[derive(serde::Deserialize)]
struct Request {
    messages: Vec<Message>,
    #[serde(default)]
    tools: Option<Vec<Tool>>,
}

fn parse(request: &str) -> Request {
    serde_json::from_str(request).expect("fixture request must deserialize as mlxcel messages")
}

fn options(thinking: bool, effort: Option<&str>, add_generation_prompt: bool) -> DsV4RenderOptions {
    DsV4RenderOptions {
        add_generation_prompt,
        thinking,
        reasoning_effort: effort.map(|e| {
            map_portable_reasoning_effort(e).expect("fixture effort must be a portable level")
        }),
    }
}

fn render_text(request: &str, thinking: bool, effort: Option<&str>, add_gen: bool) -> String {
    let request = parse(request);
    encode_prompt_text(
        &request.messages,
        request.tools.as_deref(),
        &options(thinking, effort, add_gen),
    )
    .expect("render must succeed")
}

#[track_caller]
fn assert_matches_reference(
    request: &str,
    thinking: bool,
    effort: Option<&str>,
    add_generation_prompt: bool,
    expected: &str,
) {
    let rendered = render_text(request, thinking, effort, add_generation_prompt);
    if rendered != expected {
        let at = rendered
            .char_indices()
            .zip(expected.chars())
            .find(|((_, a), b)| a != b)
            .map_or(rendered.len().min(expected.len()), |((i, _), _)| i);
        panic!(
            "rendered prompt differs from the reference encoder at byte {at}\n\
             rendered: {:?}\nexpected: {:?}",
            &rendered[at.saturating_sub(40)..(at + 80).min(rendered.len())],
            &expected[at.saturating_sub(40).min(expected.len())..(at + 80).min(expected.len())],
        );
    }
}

/// The `## Tools` section the reference renders for the `get_weather` tool
/// below, from the leading `\n\n` to the closing sentence.
const WEATHER_TOOLS_SECTION: &str = r####"

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"####;

const WEATHER_TOOL: &str = r#"{"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}}"#;

#[test]
fn renders_tools_into_synthesized_system_message() {
    let request = format!(
        r#"{{"messages": [{{"role": "user", "content": "Hi"}}], "tools": [{WEATHER_TOOL}]}}"#
    );
    let rendered = render_text(&request, false, None, true);
    let expected = format!("{BOS_TOKEN}{WEATHER_TOOLS_SECTION}{USER_SP_TOKEN}Hi");
    assert!(
        rendered.starts_with(&expected),
        "a request with no system message gets an empty one carrying the tools: {rendered:?}"
    );
    assert_eq!(&rendered[expected.len()..], "<｜Assistant｜></think>");
}

#[test]
fn renders_tools_after_existing_system_message() {
    let request = format!(
        r#"{{"messages": [{{"role": "system", "content": "Be brief."}}, {{"role": "user", "content": "Hi"}}], "tools": [{WEATHER_TOOL}]}}"#
    );
    let rendered = render_text(&request, false, None, true);
    let expected = format!("{BOS_TOKEN}Be brief.{WEATHER_TOOLS_SECTION}{USER_SP_TOKEN}Hi");
    assert!(
        rendered.starts_with(&expected),
        "the tools follow the system message's own text: {rendered:?}"
    );
    // Exactly one tools section.
    assert_eq!(rendered.matches("## Tools").count(), 1);
}

#[test]
fn maps_portable_reasoning_effort() {
    for (request, level) in [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
        // mlx-vlm lower-cases the request value.
        ("HIGH", "high"),
        (" Max ", "max"),
    ] {
        assert_eq!(
            map_portable_reasoning_effort(request),
            Some(level),
            "{request}"
        );
    }
    for request in ["", "none", "bogus", "ultra", "mid"] {
        assert_eq!(map_portable_reasoning_effort(request), None, "{request:?}");
    }
}

#[test]
fn effort_paragraph_only_in_thinking_mode_and_only_once() {
    let request = r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}"#;
    let high = render_text(request, true, Some("high"), true);
    assert!(high.starts_with(&format!(
        "{BOS_TOKEN}{REASONING_EFFORT_HIGH}{USER_SP_TOKEN}a"
    )));
    assert_eq!(high.matches("Reasoning Effort:").count(), 1);
    let max = render_text(request, true, Some("max"), true);
    assert!(max.starts_with(&format!("{BOS_TOKEN}{REASONING_EFFORT_MAX}")));
    assert!(
        max.contains("Beyond maximum \u{2014} exhaustive"),
        "the em dash is kept"
    );
    for effort in [Some("high"), Some("max"), Some("low"), None] {
        assert!(!render_text(request, false, effort, true).contains("Reasoning Effort"));
    }
    assert!(!render_text(request, true, Some("low"), true).contains("Reasoning Effort"));
}

#[test]
fn an_unknown_effort_level_is_an_error() {
    let request = parse(r#"{"messages": [{"role": "user", "content": "a"}]}"#);
    let err = encode_prompt_text(
        &request.messages,
        None,
        &DsV4RenderOptions {
            add_generation_prompt: true,
            thinking: true,
            reasoning_effort: Some("medium"),
        },
    )
    .expect_err("medium is a request name, not a DeepSeek-V4 level");
    assert!(
        err.to_string().contains("\"low\", \"high\", \"max\""),
        "{err}"
    );
}

#[test]
fn media_content_parts_are_refused() {
    for (part, kind) in [
        (
            r#"{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}"#,
            "image_url",
        ),
        (
            r#"{"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}"#,
            "input_audio",
        ),
    ] {
        let request = format!(
            r#"{{"messages": [{{"role": "user", "content": [{{"type": "text", "text": "look"}}, {part}]}}]}}"#
        );
        let request = parse(&request);
        let err = encode_prompt_text(&request.messages, None, &options(false, None, true))
            .expect_err("the DeepSeek-V4 port is text-only");
        let message = err.to_string();
        assert!(
            message.contains("text-only") && message.contains(kind),
            "{message}"
        );
        assert!(message.contains("message 0"), "{message}");
    }
}

#[test]
fn text_content_parts_flatten_without_a_separator() {
    let parts = r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]}]}"#;
    let flat = r#"{"messages": [{"role": "user", "content": "onetwo"}]}"#;
    assert_eq!(
        render_text(parts, true, None, true),
        render_text(flat, true, None, true)
    );
}

/// `encode_arguments_to_dsml` raises on arguments that parse as JSON but are
/// not an object; mlxcel renders them the way the reference renders
/// unparseable text, so the request still gets a prompt.
#[test]
fn non_object_arguments_render_as_one_arguments_string() {
    for arguments in ["[1, 2]", "3", "\"text\"", "null", ""] {
        let request = serde_json::json!({
            "messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": arguments}}
                ]}
            ]
        })
        .to_string();
        let rendered = render_text(&request, false, None, true);
        let expected = format!(
            "<｜DSML｜parameter name=\"arguments\" string=\"true\">{arguments}</｜DSML｜parameter>"
        );
        assert!(rendered.contains(&expected), "{arguments:?}: {rendered:?}");
    }
}

#[test]
fn an_invoke_without_parameters_keeps_the_reference_newlines() {
    let request = r#"{"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]}]}"#;
    let rendered = render_text(request, false, None, true);
    assert!(
        rendered.ends_with(
            "</think>\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"ping\">\n\n</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>"
        ),
        "{rendered:?}"
    );
}

#[test]
fn history_render_is_a_prefix_of_the_generation_render() {
    let request = r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "r"}, {"role": "user", "content": "c"}]}"#;
    for thinking in [false, true] {
        let full = render_text(request, thinking, None, true);
        let history = render_text(request, thinking, None, false);
        assert!(full.starts_with(&history) && full.len() > history.len());
        assert!(full.ends_with(if thinking { "<think>" } else { "</think>" }));
    }
}

#[test]
fn renderer_ids_are_the_jinja_path_tokenization_of_the_text() {
    let renderer = DeepSeekV4Renderer::new(Arc::new(MlxcelTokenizer::stub()));
    let request = parse(r#"{"messages": [{"role": "user", "content": "hi"}]}"#);
    let rendered = renderer
        .render(&request.messages, None, &options(true, None, true))
        .expect("render");
    assert_eq!(
        rendered.ids,
        crate::server::model_provider::tokenize_prompt_for_generation(
            renderer.tokenizer(),
            &rendered.text
        )
        .expect("tokenize")
    );
}

/// Lesson 2 (time on large inputs): the tool-result sort looks results up in
/// a map, so thousands of calls and results stay linear-ish rather than
/// quadratic in the request.
#[test]
fn many_tool_calls_and_results_render_quickly() {
    const N: usize = 20_000;
    let calls: Vec<serde_json::Value> = (0..N)
        .map(|i| {
            serde_json::json!({"id": format!("c{i}"), "type": "function",
                "function": {"name": "f", "arguments": format!("{{\"i\": {i}}}")}})
        })
        .collect();
    let mut messages = vec![
        serde_json::json!({"role": "user", "content": "go"}),
        serde_json::json!({"role": "assistant", "content": "", "tool_calls": calls}),
    ];
    // Results in reverse call order, so every one moves.
    for i in (0..N).rev() {
        messages.push(serde_json::json!({"role": "tool", "tool_call_id": format!("c{i}"), "content": format!("r{i}")}));
    }
    let request = serde_json::json!({ "messages": messages }).to_string();
    let start = Instant::now();
    let rendered = render_text(&request, true, None, true);
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "rendering {N} calls and results took {elapsed:?}"
    );
    let first = rendered.find("<tool_result>r0</tool_result>").expect("r0");
    let last = rendered
        .find(&format!("<tool_result>r{}</tool_result>", N - 1))
        .expect("last");
    assert!(first < last, "results follow the call order");
}

/// The reference prompts encoded by the checkpoint's real tokenizer, against
/// transformers' `AutoTokenizer.encode(prompt, add_special_tokens=False)`,
/// which is how mlx-vlm encodes the reference encoder's output.
///
/// The tokenizer files are not vendored (6 to 10 MB). Set
/// `MLXCEL_TEST_DEEPSEEK_V4_TOKENIZER_DIR` to a directory holding a
/// DeepSeek-V4 `tokenizer.json` and `tokenizer_config.json`, and
/// `MLXCEL_TEST_DEEPSEEK_V4_REF_IDS` to the JSON the reference script wrote
/// (each fixture's request, options, expected text and ids).
#[test]
#[ignore = "needs DeepSeek-V4 tokenizer files and reference ids"]
fn real_tokenizer_ids_match_the_reference() {
    let (Ok(dir), Ok(reference)) = (
        std::env::var("MLXCEL_TEST_DEEPSEEK_V4_TOKENIZER_DIR"),
        std::env::var("MLXCEL_TEST_DEEPSEEK_V4_REF_IDS"),
    ) else {
        panic!("set MLXCEL_TEST_DEEPSEEK_V4_TOKENIZER_DIR and MLXCEL_TEST_DEEPSEEK_V4_REF_IDS");
    };
    let tokenizer =
        crate::tokenizer::load_tokenizer(std::path::Path::new(&dir)).expect("load the tokenizer");
    let renderer = DeepSeekV4Renderer::new(Arc::new(tokenizer));
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(reference).expect("reference ids"))
            .expect("reference json");
    assert!(!cases.is_empty());
    let mut tokens = 0usize;
    for case in &cases {
        let name = case["name"].as_str().expect("name");
        let mut request = serde_json::json!({ "messages": case["messages"] });
        if !case["tools"].is_null() {
            request["tools"] = case["tools"].clone();
        }
        let request = parse(&request.to_string());
        let rendered = renderer
            .render(
                &request.messages,
                request.tools.as_deref(),
                &options(
                    case["thinking"].as_bool().expect("thinking"),
                    case["effort"].as_str(),
                    case["add_generation_prompt"]
                        .as_bool()
                        .expect("add_generation_prompt"),
                ),
            )
            .expect("render");
        assert_eq!(
            rendered.text,
            case["expected"].as_str().expect("expected"),
            "{name}"
        );
        let expected: Vec<i32> = serde_json::from_value(case["ids"].clone()).expect("ids");
        assert_eq!(rendered.ids, expected, "{name}: token ids differ");
        tokens += expected.len();
    }
    println!("{} fixtures, {tokens} tokens identical", cases.len());
}

// ============================================================
// Golden equivalence with the reference encoder
// ============================================================
#[test]
fn matches_reference_encoder_chat_single_turn() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the capital of France?"}]}"####,
        false,
        None,
        true,
        r####"<｜begin▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜></think>"####,
    );
}
#[test]
fn matches_reference_encoder_thinking_single_turn() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the capital of France?"}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_thinking_high() {
    assert_matches_reference(
        r####"{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What is the capital of France?"}]}"####,
        true,
        Some("medium"),
        true,
        r####"<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum with no shortcuts permitted.
You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.
Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.

You are a helpful assistant.<｜User｜>What is the capital of France?<｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_thinking_max() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the capital of France?"}]}"####,
        true,
        Some("xhigh"),
        true,
        r####"<｜begin▁of▁sentence｜>Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.
You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.
Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.

<｜User｜>What is the capital of France?<｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_thinking_low_adds_nothing() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the capital of France?"}]}"####,
        true,
        Some("minimal"),
        true,
        r####"<｜begin▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_chat_ignores_effort() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the capital of France?"}]}"####,
        false,
        Some("max"),
        true,
        r####"<｜begin▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜></think>"####,
    );
}
#[test]
fn matches_reference_encoder_tool_round_trip_thinking() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the weather in Paris for 3 days, and what time is it there?"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}}, {"id": "call_2", "type": "function", "function": {"name": "get_time", "arguments": "{\"tz\": \"Europe/Paris\"}"}}]}, {"role": "tool", "tool_call_id": "call_2", "content": "12:00"}, {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22°C"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}}, {"type": "function", "function": {"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}
{"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>What is the weather in Paris for 3 days, and what time is it there?<｜Assistant｜><think></think>

<｜DSML｜tool_calls>
<｜DSML｜invoke name="get_weather">
<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
<｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name="get_time">
<｜DSML｜parameter name="tz" string="true">Europe/Paris</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls><｜end▁of▁sentence｜><｜User｜><tool_result>Sunny, 22°C</tool_result>

<tool_result>12:00</tool_result><｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_tool_round_trip_chat() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the weather in Paris for 3 days, and what time is it there?"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}}, {"id": "call_2", "type": "function", "function": {"name": "get_time", "arguments": "{\"tz\": \"Europe/Paris\"}"}}]}, {"role": "tool", "tool_call_id": "call_2", "content": "12:00"}, {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22°C"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}}, {"type": "function", "function": {"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}}]}"####,
        false,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}
{"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>What is the weather in Paris for 3 days, and what time is it there?<｜Assistant｜></think>

<｜DSML｜tool_calls>
<｜DSML｜invoke name="get_weather">
<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
<｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name="get_time">
<｜DSML｜parameter name="tz" string="true">Europe/Paris</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls><｜end▁of▁sentence｜><｜User｜><tool_result>Sunny, 22°C</tool_result>

<tool_result>12:00</tool_result><｜Assistant｜></think>"####,
    );
}
#[test]
fn matches_reference_encoder_multi_turn_thinking_drops_reasoning() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "reasoning_content": "Greet back.", "content": "Hello! How can I help?"}, {"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "reasoning_content": "Simple arithmetic.", "content": "4"}, {"role": "user", "content": "And 3+3?"}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>Hello! How can I help?<｜end▁of▁sentence｜><｜User｜>What is 2+2?<｜Assistant｜></think>4<｜end▁of▁sentence｜><｜User｜>And 3+3?<｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_tools_synthesized_system() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the capital of France?"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}}]}"####,
        false,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>What is the capital of France?<｜Assistant｜></think>"####,
    );
}
#[test]
fn matches_reference_encoder_tools_after_existing_system() {
    assert_matches_reference(
        r####"{"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is the capital of France?"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}}]}"####,
        false,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>Be brief.

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>What is the capital of France?<｜Assistant｜></think>"####,
    );
}
#[test]
fn matches_reference_encoder_tool_history_keeps_reasoning() {
    assert_matches_reference(
        r####"{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Weather in Paris for 3 days?"}, {"role": "assistant", "reasoning_content": "Call the weather tool.", "content": "", "tool_calls": [{"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"days\":3}"}}]}, {"role": "tool", "tool_call_id": "call_a", "content": "Rain"}, {"role": "assistant", "reasoning_content": "Answer from the result.", "content": "Rain all week."}, {"role": "user", "content": "And in Rome?"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}}]}"####,
        true,
        Some("high"),
        true,
        r####"<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum with no shortcuts permitted.
You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.
Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.

You are a helpful assistant.

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>Weather in Paris for 3 days?<｜Assistant｜><think>Call the weather tool.</think>

<｜DSML｜tool_calls>
<｜DSML｜invoke name="get_weather">
<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
<｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls><｜end▁of▁sentence｜><｜User｜><tool_result>Rain</tool_result><｜Assistant｜><think>Answer from the result.</think>Rain all week.<｜end▁of▁sentence｜><｜User｜>And in Rome?<｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_nested_array_and_non_ascii_arguments() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "東京の天気を検索して 🌧"}, {"role": "assistant", "content": "検索します。", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search", "arguments": "{\"query\": \"東京 天気 \\\"quoted\\\"\\n2行目\", \"filters\": {\"days\": [1, 2, 3], \"unit\": null, \"exact\": true}, \"ratio\": 0.5, \"limit\": 1e+20, \"tiny\": 1e-05, \"count\": 7}"}}]}, {"role": "tool", "tool_call_id": "c1", "content": "晴れ"}], "tools": [{"type": "function", "function": {"name": "search", "description": "検索: search the web (non-ASCII description)", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "filters": {"type": "object", "properties": {"days": {"type": "array", "items": {"type": "integer"}}, "unit": {"type": ["string", "null"]}, "exact": {"type": "boolean"}}}, "ratio": {"type": "number", "minimum": 0.0, "maximum": 1e+20}}, "required": ["query"]}}}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "search", "description": "検索: search the web (non-ASCII description)", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "filters": {"type": "object", "properties": {"days": {"type": "array", "items": {"type": "integer"}}, "unit": {"type": ["string", "null"]}, "exact": {"type": "boolean"}}}, "ratio": {"type": "number", "minimum": 0.0, "maximum": 1e+20}}, "required": ["query"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>東京の天気を検索して 🌧<｜Assistant｜><think></think>検索します。

<｜DSML｜tool_calls>
<｜DSML｜invoke name="search">
<｜DSML｜parameter name="query" string="true">東京 天気 "quoted"
2行目</｜DSML｜parameter>
<｜DSML｜parameter name="filters" string="false">{"days": [1, 2, 3], "unit": null, "exact": true}</｜DSML｜parameter>
<｜DSML｜parameter name="ratio" string="false">0.5</｜DSML｜parameter>
<｜DSML｜parameter name="limit" string="false">1e+20</｜DSML｜parameter>
<｜DSML｜parameter name="tiny" string="false">1e-05</｜DSML｜parameter>
<｜DSML｜parameter name="count" string="false">7</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls><｜end▁of▁sentence｜><｜User｜><tool_result>晴れ</tool_result><｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_unparseable_arguments_render_as_one_string() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_time", "arguments": "not json {"}}]}, {"role": "tool", "tool_call_id": "c1", "content": "ok"}], "tools": [{"type": "function", "function": {"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}}]}"####,
        false,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>go<｜Assistant｜></think>

<｜DSML｜tool_calls>
<｜DSML｜invoke name="get_time">
<｜DSML｜parameter name="arguments" string="true">not json {</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls><｜end▁of▁sentence｜><｜User｜><tool_result>ok</tool_result><｜Assistant｜></think>"####,
    );
}
#[test]
fn matches_reference_encoder_consecutive_user_messages_merge() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "First part."}, {"role": "user", "content": "Second part."}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜><｜User｜>First part.

Second part.<｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_tool_result_then_user_text_merge() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the weather in Paris for 3 days, and what time is it there?"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}}, {"id": "call_2", "type": "function", "function": {"name": "get_time", "arguments": "{\"tz\": \"Europe/Paris\"}"}}]}, {"role": "tool", "tool_call_id": "call_2", "content": "12:00"}, {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22°C"}, {"role": "user", "content": "Summarize."}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}}, {"type": "function", "function": {"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}
{"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>What is the weather in Paris for 3 days, and what time is it there?<｜Assistant｜><think></think>

<｜DSML｜tool_calls>
<｜DSML｜invoke name="get_weather">
<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
<｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name="get_time">
<｜DSML｜parameter name="tz" string="true">Europe/Paris</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls><｜end▁of▁sentence｜><｜User｜><tool_result>Sunny, 22°C</tool_result>

<tool_result>12:00</tool_result>

Summarize.<｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_unknown_tool_ids_keep_order() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "x1", "type": "function", "function": {"name": "get_time", "arguments": "{\"tz\": \"UTC\"}"}}, {"id": "x2", "type": "function", "function": {"name": "get_time", "arguments": "{\"tz\": \"JST\"}"}}]}, {"role": "tool", "tool_call_id": "nope", "content": "A"}, {"role": "tool", "tool_call_id": "x2", "content": "B"}, {"role": "tool", "tool_call_id": "x1", "content": "C"}], "tools": [{"type": "function", "function": {"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}}]}"####,
        false,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>go<｜Assistant｜></think>

<｜DSML｜tool_calls>
<｜DSML｜invoke name="get_time">
<｜DSML｜parameter name="tz" string="true">UTC</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name="get_time">
<｜DSML｜parameter name="tz" string="true">JST</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls><｜end▁of▁sentence｜><｜User｜><tool_result>A</tool_result>

<tool_result>C</tool_result>

<tool_result>B</tool_result><｜Assistant｜></think>"####,
    );
}
#[test]
fn matches_reference_encoder_history_render_thinking() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the capital of France?"}]}"####,
        true,
        None,
        false,
        r####"<｜begin▁of▁sentence｜><｜User｜>What is the capital of France?"####,
    );
}
#[test]
fn matches_reference_encoder_history_render_chat() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the weather in Paris for 3 days, and what time is it there?"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}}, {"id": "call_2", "type": "function", "function": {"name": "get_time", "arguments": "{\"tz\": \"Europe/Paris\"}"}}]}, {"role": "tool", "tool_call_id": "call_2", "content": "12:00"}, {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22°C"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}}, {"type": "function", "function": {"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}}]}"####,
        false,
        None,
        false,
        r####"<｜begin▁of▁sentence｜>

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_weather", "description": "Get the weather forecast for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Number of days"}}, "required": ["city", "days"]}}
{"name": "get_time", "description": "Current local time in a time zone", "parameters": {"type": "object", "properties": {"tz": {"type": "string", "description": "IANA time zone"}}, "required": ["tz"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>What is the weather in Paris for 3 days, and what time is it there?<｜Assistant｜></think>

<｜DSML｜tool_calls>
<｜DSML｜invoke name="get_weather">
<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
<｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name="get_time">
<｜DSML｜parameter name="tz" string="true">Europe/Paris</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls><｜end▁of▁sentence｜><｜User｜><tool_result>Sunny, 22°C</tool_result>

<tool_result>12:00</tool_result>"####,
    );
}
#[test]
fn matches_reference_encoder_assistant_last_message() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": "Paris."}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜><think></think>Paris.<｜end▁of▁sentence｜>"####,
    );
}
#[test]
fn matches_reference_encoder_system_only() {
    assert_matches_reference(
        r####"{"messages": [{"role": "system", "content": "Only a system prompt."}]}"####,
        true,
        Some("max"),
        true,
        r####"<｜begin▁of▁sentence｜>Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.
You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.
Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.

Only a system prompt."####,
    );
}
#[test]
fn matches_reference_encoder_tool_schema_braces_stay_literal() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "{dsml_token} {name}"}], "tools": [{"type": "function", "function": {"name": "braces", "description": "Literal {dsml_token} and {tool_schemas} in a description", "parameters": {"type": "object", "properties": {"x": {"type": "string", "description": "{thinking_end_token}"}}, "required": ["x"]}}}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "braces", "description": "Literal {dsml_token} and {tool_schemas} in a description", "parameters": {"type": "object", "properties": {"x": {"type": "string", "description": "{thinking_end_token}"}}, "required": ["x"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>{dsml_token} {name}<｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_empty_tools_list_renders_no_tools() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the capital of France?"}], "tools": []}"####,
        false,
        None,
        true,
        r####"<｜begin▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜></think>"####,
    );
}
#[test]
fn matches_reference_encoder_many_tools() {
    assert_matches_reference(
        r####"{"messages": [{"role": "user", "content": "What is the capital of France?"}], "tools": [{"type": "function", "function": {"name": "tool_00", "description": "Tool number 0", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_01", "description": "Tool number 1", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_02", "description": "Tool number 2", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_03", "description": "Tool number 3", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_04", "description": "Tool number 4", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_05", "description": "Tool number 5", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_06", "description": "Tool number 6", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_07", "description": "Tool number 7", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_08", "description": "Tool number 8", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_09", "description": "Tool number 9", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_10", "description": "Tool number 10", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_11", "description": "Tool number 11", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_12", "description": "Tool number 12", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_13", "description": "Tool number 13", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_14", "description": "Tool number 14", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_15", "description": "Tool number 15", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_16", "description": "Tool number 16", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_17", "description": "Tool number 17", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_18", "description": "Tool number 18", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_19", "description": "Tool number 19", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_20", "description": "Tool number 20", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_21", "description": "Tool number 21", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_22", "description": "Tool number 22", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_23", "description": "Tool number 23", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_24", "description": "Tool number 24", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_25", "description": "Tool number 25", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_26", "description": "Tool number 26", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_27", "description": "Tool number 27", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_28", "description": "Tool number 28", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_29", "description": "Tool number 29", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_30", "description": "Tool number 30", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_31", "description": "Tool number 31", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_32", "description": "Tool number 32", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_33", "description": "Tool number 33", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_34", "description": "Tool number 34", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_35", "description": "Tool number 35", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_36", "description": "Tool number 36", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_37", "description": "Tool number 37", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_38", "description": "Tool number 38", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}, {"type": "function", "function": {"name": "tool_39", "description": "Tool number 39", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "tool_00", "description": "Tool number 0", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_01", "description": "Tool number 1", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_02", "description": "Tool number 2", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_03", "description": "Tool number 3", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_04", "description": "Tool number 4", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_05", "description": "Tool number 5", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_06", "description": "Tool number 6", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_07", "description": "Tool number 7", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_08", "description": "Tool number 8", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_09", "description": "Tool number 9", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_10", "description": "Tool number 10", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_11", "description": "Tool number 11", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_12", "description": "Tool number 12", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_13", "description": "Tool number 13", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_14", "description": "Tool number 14", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_15", "description": "Tool number 15", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_16", "description": "Tool number 16", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_17", "description": "Tool number 17", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_18", "description": "Tool number 18", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_19", "description": "Tool number 19", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_20", "description": "Tool number 20", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_21", "description": "Tool number 21", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_22", "description": "Tool number 22", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_23", "description": "Tool number 23", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_24", "description": "Tool number 24", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_25", "description": "Tool number 25", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_26", "description": "Tool number 26", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_27", "description": "Tool number 27", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_28", "description": "Tool number 28", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_29", "description": "Tool number 29", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_30", "description": "Tool number 30", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_31", "description": "Tool number 31", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_32", "description": "Tool number 32", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_33", "description": "Tool number 33", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_34", "description": "Tool number 34", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_35", "description": "Tool number 35", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_36", "description": "Tool number 36", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_37", "description": "Tool number 37", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_38", "description": "Tool number 38", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}
{"name": "tool_39", "description": "Tool number 39", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>What is the capital of France?<｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_empty_and_whitespace_content() {
    assert_matches_reference(
        r####"{"messages": [{"role": "system", "content": ""}, {"role": "user", "content": "  "}, {"role": "assistant", "content": null, "reasoning_content": "  "}, {"role": "user", "content": ""}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜><｜User｜>  <｜Assistant｜></think><｜end▁of▁sentence｜><｜User｜><｜Assistant｜><think>"####,
    );
}
#[test]
fn matches_reference_encoder_official_case_1() {
    assert_matches_reference(
        r####"{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What's the weather in Beijing?"}, {"role": "assistant", "reasoning_content": "The user wants to know the weather in Beijing. I should use the get_weather tool.", "tool_calls": [{"id": "call_001", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Beijing\", \"unit\": \"celsius\"}"}}]}, {"role": "tool", "tool_call_id": "call_001", "content": "{\"temperature\": 22, \"condition\": \"sunny\", \"humidity\": 45}"}, {"role": "assistant", "reasoning_content": "Got the weather data. Let me format a nice response.", "content": "The weather in Beijing is currently sunny with a temperature of 22°C and 45% humidity."}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a specific location", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "The city name"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"}}, "required": ["location"]}}}, {"type": "function", "function": {"name": "search", "description": "Search the web for information", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query"}, "num_results": {"type": "integer", "description": "Number of results to return"}}, "required": ["query"]}}}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>You are a helpful assistant.

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "get_weather", "description": "Get the weather for a specific location", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "The city name"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"}}, "required": ["location"]}}
{"name": "search", "description": "Search the web for information", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query"}, "num_results": {"type": "integer", "description": "Number of results to return"}}, "required": ["query"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>What's the weather in Beijing?<｜Assistant｜><think>The user wants to know the weather in Beijing. I should use the get_weather tool.</think>

<｜DSML｜tool_calls>
<｜DSML｜invoke name="get_weather">
<｜DSML｜parameter name="location" string="true">Beijing</｜DSML｜parameter>
<｜DSML｜parameter name="unit" string="true">celsius</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls><｜end▁of▁sentence｜><｜User｜><tool_result>{"temperature": 22, "condition": "sunny", "humidity": 45}</tool_result><｜Assistant｜><think>Got the weather data. Let me format a nice response.</think>The weather in Beijing is currently sunny with a temperature of 22°C and 45% humidity.<｜end▁of▁sentence｜>"####,
    );
}
#[test]
fn matches_reference_encoder_official_case_2() {
    assert_matches_reference(
        r####"{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello"}, {"role": "assistant", "reasoning_content": "The user said hello, I should greet back.", "content": "Hi there! How can I help you?"}, {"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "reasoning_content": "The user asks about the capital of France. It is Paris.", "content": "The capital of France is Paris."}]}"####,
        true,
        None,
        true,
        r####"<｜begin▁of▁sentence｜>You are a helpful assistant.<｜User｜>Hello<｜Assistant｜></think>Hi there! How can I help you?<｜end▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜><think>The user asks about the capital of France. It is Paris.</think>The capital of France is Paris.<｜end▁of▁sentence｜>"####,
    );
}
