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

//! Chat surface of Qwen4-35B-A3B (`qwen4_moe`, issue #3767) through the
//! server's request preparation.
//!
//! The fixture is `tokenizer-compat/chat_template.jinja` from
//! [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
//! (Apache-2.0, revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`), which
//! `mlx-community/Qwen4-35B-A3B-4bit` and `-4bit-text` ship byte for byte as
//! their root `chat_template.jinja`.
//!
//! Its thinking controls differ from Qwen3.8's in two ways these tests pin:
//! the effort vocabulary is `{xhigh, high, low, off}`, and `enable_thinking`
//! is tri-state, so an unset value defers to `reasoning_effort` while an
//! explicit `true` beside `reasoning_effort="off"` is a conflict.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::chat_request::prepare_chat_request;
use super::chat_template::ChatTemplateProcessor;
use super::tool_calls::{ToolCallFormat, parse_tool_calls};
use super::types::ChatCompletionRequest;

const TEMPLATE: &str = include_str!("../../tests/fixtures/qwen4_moe/chat_template.jinja");
const TEMPLATE_SHA256: &str = "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0";

const THINKING_SUFFIX: &str = "<|im_start|>assistant\n<think>";
const OFF_SUFFIX: &str = "<|im_start|>assistant\n<think></think>";

/// The processor as the server builds it for a thinking checkpoint: the
/// tokenizer declares `<think>` / `</think>`, so the thinking default is on.
fn processor() -> ChatTemplateProcessor {
    let mut processor = ChatTemplateProcessor::with_template(TEMPLATE.to_string());
    processor.set_default_enable_thinking(true);
    processor
}

fn request(extra: Value) -> ChatCompletionRequest {
    let mut body = json!({
        "model": "Qwen4-35B-A3B-4bit-text",
        "messages": [{"role": "user", "content": "hi"}],
    });
    for (key, value) in extra.as_object().expect("extra is an object") {
        body[key] = value.clone();
    }
    serde_json::from_value(body).expect("request deserializes")
}

async fn prompt(
    processor: &ChatTemplateProcessor,
    req: &ChatCompletionRequest,
) -> anyhow::Result<String> {
    // The preparation future is large in debug builds; keep it off the test
    // harness's small worker stack.
    Box::pin(prepare_chat_request(processor, req, None))
        .await
        .map(|prepared| prepared.prompt)
}

fn system_line(effort: &str) -> String {
    format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n")
}

#[test]
fn template_fixture_matches_pinned_digest() {
    let digest: String = Sha256::digest(TEMPLATE.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(
        digest, TEMPLATE_SHA256,
        "the Qwen4 template fixture changed: re-pin it and re-check every assertion here"
    );
}

/// No control at all renders the template's own default, `high`, exactly as
/// the reference tokenizer does with `enable_thinking=None`.
#[tokio::test]
async fn no_control_renders_the_high_default() {
    let rendered = prompt(&processor(), &request(json!({}))).await.unwrap();
    assert_eq!(
        rendered,
        format!(
            "{}<|im_start|>user\nhi<|im_end|>\n{THINKING_SUFFIX}",
            system_line("high")
        )
    );
}

/// Each thinking effort renders its system line and leaves `<think>` open,
/// through the portable top-level field and through the template's own kwarg.
#[tokio::test]
async fn each_thinking_effort_renders_its_system_line_and_open_think() {
    for effort in ["xhigh", "high", "low"] {
        for req in [
            request(json!({"reasoning_effort": effort})),
            request(json!({"chat_template_kwargs": {"reasoning_effort": effort}})),
            request(
                json!({"chat_template_kwargs": {"reasoning_effort": effort, "enable_thinking": true}}),
            ),
        ] {
            let rendered = prompt(&processor(), &req).await.unwrap();
            assert!(
                rendered.starts_with(&system_line(effort)),
                "{effort}: {rendered}"
            );
            assert!(rendered.ends_with(THINKING_SUFFIX), "{effort}: {rendered}");
            assert!(!rendered.ends_with(OFF_SUFFIX), "{effort}: {rendered}");
        }
    }
}

/// `off` prefills the empty think block. Every spelling of "no thinking"
/// lands there: the portable field, the template's kwarg on its own, and
/// `enable_thinking=false`.
#[tokio::test]
async fn off_renders_its_system_line_and_a_closed_think() {
    for req in [
        request(json!({"reasoning_effort": "off"})),
        request(json!({"chat_template_kwargs": {"reasoning_effort": "off"}})),
        request(json!({"chat_template_kwargs": {"enable_thinking": false}})),
        request(
            json!({"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "off"}}),
        ),
    ] {
        let rendered = prompt(&processor(), &req).await.unwrap();
        assert!(rendered.starts_with(&system_line("off")), "{rendered}");
        assert!(rendered.ends_with(OFF_SUFFIX), "{rendered}");
    }
}

/// The template kwarg alone must not collide with the server's thinking
/// default: `reasoning_effort="off"` is a documented request, and treating the
/// default `true` as an explicit `enable_thinking` would make it a conflict.
#[test]
fn the_thinking_default_is_not_handed_to_the_template_as_an_explicit_true() {
    let rendered = processor()
        .apply_raw_with_kwargs(
            &json!([{"role": "user", "content": "hi"}]),
            None,
            &super::chat_template_kwargs::ChatTemplateKwargs::from_json_object(
                json!({"reasoning_effort": "off"})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        )
        .expect("an effort of off with no enable_thinking is not a conflict");
    assert!(rendered.ends_with(OFF_SUFFIX), "{rendered}");

    // A `false` default is "no thinking" and still reaches the template.
    let mut no_thinking = ChatTemplateProcessor::with_template(TEMPLATE.to_string());
    no_thinking.set_default_enable_thinking(false);
    let rendered = no_thinking
        .apply_raw(&json!([{"role": "user", "content": "hi"}]), None)
        .unwrap();
    assert!(rendered.starts_with(&system_line("off")), "{rendered}");
}

async fn rejection(req: ChatCompletionRequest) -> String {
    let error = prompt(&processor(), &req)
        .await
        .expect_err("the template refuses this request");
    let rendered = format!("{error:#}");
    assert!(
        rendered.contains("chat template rejected this request"),
        "a template refusal must fail the request, got: {rendered}"
    );
    rendered
}

/// `medium` is valid OpenAI and valid Qwen3.8, and not a Qwen4 effort: the
/// request fails with the template's own message, not a silent remap.
#[tokio::test]
async fn an_unknown_effort_is_a_request_error() {
    for req in [
        request(json!({"reasoning_effort": "medium"})),
        request(json!({"chat_template_kwargs": {"reasoning_effort": "medium"}})),
    ] {
        let rendered = rejection(req).await;
        assert!(
            rendered.contains("Unexpected reasoning effort medium"),
            "{rendered}"
        );
        assert!(
            rendered.contains("Supported efforts are xhigh, high, low and off."),
            "{rendered}"
        );
    }
}

#[tokio::test]
async fn conflicting_thinking_settings_are_a_request_error() {
    let rendered = rejection(request(
        json!({"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "high"}}),
    ))
    .await;
    assert!(
        rendered.contains(
            "Conflicting thinking settings: enable_thinking=false with reasoning_effort=high."
        ),
        "{rendered}"
    );

    let rendered = rejection(request(
        json!({"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "off"}}),
    ))
    .await;
    assert!(
        rendered.contains(
            "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."
        ),
        "{rendered}"
    );
}

fn history() -> Value {
    json!([
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": " one ", "reasoning_content": " because "},
        {"role": "user", "content": "second"},
    ])
}

/// `preserve_thinking` reaches the template unchanged: an earlier turn's
/// reasoning is kept on `true` and dropped on `false`, and either way the
/// turn keeps its tight think block. (With the kwarg absent the server's own
/// default applies, which is `true` whenever the prompt cache is on.)
#[tokio::test]
async fn preserve_thinking_reaches_the_template() {
    let render = |preserve: bool| {
        request(json!({
            "messages": history(),
            "chat_template_kwargs": {"preserve_thinking": preserve},
        }))
    };
    let kept = prompt(&processor(), &render(true)).await.unwrap();
    assert!(
        kept.contains("<|im_start|>assistant\n<think>because</think>one<|im_end|>\n"),
        "{kept}"
    );

    let dropped = prompt(&processor(), &render(false)).await.unwrap();
    assert!(
        dropped.contains("<|im_start|>assistant\n<think></think>one<|im_end|>\n"),
        "{dropped}"
    );
    assert!(!dropped.contains("because"), "{dropped}");

    // A value that is not a boolean is the template's to refuse.
    let rendered = rejection(request(json!({
        "messages": history(),
        "chat_template_kwargs": {"preserve_thinking": "yes"},
    })))
    .await;
    assert!(
        rendered.contains("Unexpected preserve_thinking yes"),
        "{rendered}"
    );
}

/// The generation prompt ends inside an open `<think>`, so the response
/// starts in the reasoning channel and `</think>` closes it. With the effort
/// off the block is already closed and the response is plain content.
#[tokio::test]
async fn the_prefilled_think_routes_the_response_to_the_reasoning_channel() {
    let markers = crate::tokenizer::ThinkingMarkers {
        think_start: Some("<think>".to_string()),
        think_end: Some("</think>".to_string()),
        think_start_tokens: Some(vec![248068]),
        think_end_tokens: Some(vec![248069]),
        ..crate::tokenizer::ThinkingMarkers::default()
    };
    let primed =
        |prompt: &str| super::routes::chat::primed_open_thinking_close_marker(&markers, prompt);

    let thinking = prompt(&processor(), &request(json!({}))).await.unwrap();
    assert_eq!(primed(&thinking).as_deref(), Some("</think>"));

    let off = prompt(&processor(), &request(json!({"reasoning_effort": "off"})))
        .await
        .unwrap();
    assert_eq!(primed(&off), None);
}

fn weather_tool() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "zip": {"type": "string"},
                    "days": {"type": "integer"},
                },
                "required": ["city"],
            },
        },
    }])
}

/// A tool call round-trips: the template renders a historical call in the
/// `<function=...>` XML form, and that text parses back as the same call
/// through the `qwen3_coder` parser, typed against the request's schema.
#[tokio::test]
async fn a_qwen3_coder_tool_call_round_trips() {
    let processor = processor();
    // The XML body leaves the format to the parser chain, as for Qwen3.8.
    assert_eq!(processor.forced_tool_call_format(), None);

    let req = request(json!({
        "tools": weather_tool(),
        "messages": [
            {"role": "user", "content": "Weather in Paris for 3 days?"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": "{\"city\":\"Paris\",\"zip\":\"75001\",\"days\":3}",
                },
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 18}"},
        ],
    }));
    let rendered = prompt(&processor, &req).await.unwrap();

    // The tools block and the call format the template teaches.
    assert!(
        rendered.contains("# Tools\n\nYou may call one or more functions"),
        "{rendered}"
    );
    assert!(
        rendered.contains("\"name\":\"get_weather\"")
            || rendered.contains("\"name\": \"get_weather\""),
        "{rendered}"
    );
    assert!(
        rendered.contains(
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
             {parameter-value}\n</parameter>\n</function>\n</tool_call>"
        ),
        "{rendered}"
    );
    // The tool result follows the call, in the `tool` role.
    assert!(
        rendered.contains("<|im_start|>tool\n{\"temp_c\": 18}\n<|im_end|>\n"),
        "{rendered}"
    );

    // The historical call as rendered is what the model itself emits.
    let start = rendered
        .rfind("<tool_call>\n<function=get_weather>")
        .expect("rendered call");
    let end =
        start + rendered[start..].find("</tool_call>").expect("call closes") + "</tool_call>".len();
    let call = &rendered[start..end];
    assert!(
        call.contains("<parameter=city>\nParis\n</parameter>"),
        "{call}"
    );

    let tools: Vec<super::types::Tool> = serde_json::from_value(weather_tool()).unwrap();
    let parsed = parse_tool_calls(call, Some(&tools));
    assert_eq!(parsed.format, Some(ToolCallFormat::Qwen3Coder));
    assert_eq!(parsed.tool_calls.len(), 1, "{:?}", parsed.errors);
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
    let arguments: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
    // Parameters convert against the schema: a string stays a string even
    // when it looks numeric, an integer becomes one.
    assert_eq!(
        arguments,
        json!({"city": "Paris", "zip": "75001", "days": 3})
    );
}
