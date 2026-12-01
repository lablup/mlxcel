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

//! Request preparation through the native DeepSeek-V4 encoder (#3205).

use std::sync::Arc;

use super::{prepare_chat_request, prepare_chat_request_with_cache, render_next_turn_history};
use crate::server::chat_template::ChatTemplateProcessor;
use crate::server::deepseek_v4_chat::DeepSeekV4Renderer;
use crate::server::types::ChatCompletionRequest;
use crate::tokenizer::{MlxcelTokenizer, ThinkingMarkers};

/// The 883-byte `chat_template.jinja` of `mlx-community/DeepSeek-V4-Flash-4bit`
/// (revision 38c0bd20a6fba70f22c5ee2940ec0092b36ab936), verbatim.
pub(crate) const CHECKPOINT_TEMPLATE: &str = "{%- set mode = thinking_mode|default('chat') -%}
<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>
{%- for message in messages -%}
    {%- if message['role'] == 'system' -%}
        {{- message['content'] -}}
    {%- elif message['role'] == 'user' -%}
        <\u{ff5c}User\u{ff5c}>{{- message['content'] -}}<\u{ff5c}Assistant\u{ff5c}>
        {%- if loop.last and mode == 'thinking' -%}
            <think>
        {%- else -%}
            </think>
        {%- endif -%}
    {%- elif message['role'] == 'assistant' -%}
        {%- if mode == 'thinking' and message.get('reasoning_content') -%}
            {{- message['reasoning_content'] -}}</think>
        {%- else -%}
            </think>
        {%- endif -%}
        {{- message['content'] -}}<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt and messages[-1]['role'] != 'user' -%}
    <\u{ff5c}Assistant\u{ff5c}></think>
{%- endif -%}
";

fn processor(default_thinking: bool) -> ChatTemplateProcessor {
    let mut processor = ChatTemplateProcessor::with_template(CHECKPOINT_TEMPLATE.to_string());
    processor.set_default_enable_thinking(default_thinking);
    processor.attach_deepseek_v4(Arc::new(DeepSeekV4Renderer::new(Arc::new(
        MlxcelTokenizer::stub(),
    ))));
    processor
}

fn request(body: serde_json::Value) -> ChatCompletionRequest {
    let mut body = body;
    body["model"] = serde_json::json!("deepseek-v4");
    serde_json::from_value(body).expect("request deserializes")
}

fn weather_request(extra: serde_json::Value) -> ChatCompletionRequest {
    let mut body = serde_json::json!({
        "messages": [{"role": "user", "content": "Weather in Paris for 3 days?"}],
        "tools": [{"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"}}}}}]
    });
    if let (Some(body), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        for (key, value) in extra {
            body.insert(key.clone(), value.clone());
        }
    }
    request(body)
}

async fn prompt(processor: &ChatTemplateProcessor, request: &ChatCompletionRequest) -> String {
    prepare_chat_request(processor, request, None)
        .await
        .expect("prepare succeeds")
        .prompt
}

const HIGH: &str = "Reasoning Effort: Absolute maximum with no shortcuts permitted.";
const MAX: &str = "Reasoning Effort: Beyond maximum";

#[tokio::test]
async fn deepseek_v4_reasoning_effort_reaches_prompt() {
    // The checkpoint's template would render none of this.
    let processor = processor(false);

    // `medium` with thinking on renders the `high` paragraph at the very start.
    let rendered = prompt(
        &processor,
        &weather_request(serde_json::json!({"reasoning_effort": "medium"})),
    )
    .await;
    assert!(
        rendered.starts_with(&format!(
            "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>{HIGH}"
        )),
        "{rendered:?}"
    );
    assert!(rendered.contains("## Tools"));
    assert!(rendered.ends_with("<\u{ff5c}Assistant\u{ff5c}><think>"));

    // Every portable spelling reaches the encoder.
    for extra in [
        serde_json::json!({"reasoning_effort": "xhigh"}),
        serde_json::json!({"extra_body": {"reasoning_effort": "max"}}),
        serde_json::json!({"reasoning": {"effort": "max"}}),
        serde_json::json!({"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "max"}}),
    ] {
        let rendered = prompt(&processor, &weather_request(extra.clone())).await;
        assert!(rendered.contains(MAX), "{extra}: {rendered:?}");
    }

    // Thinking off: no effort text, a closed think, and no error even for an
    // unknown level, as the reference encoder ignores the effort there.
    for extra in [
        serde_json::json!({"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "high"}}),
        serde_json::json!({"chat_template_kwargs": {"thinking": false, "reasoning_effort": "bogus"}}),
        serde_json::json!({"reasoning_effort": "none"}),
        serde_json::json!({}),
    ] {
        let rendered = prompt(&processor, &weather_request(extra.clone())).await;
        assert!(
            !rendered.contains("Reasoning Effort"),
            "{extra}: {rendered:?}"
        );
        assert!(
            rendered.ends_with("<\u{ff5c}Assistant\u{ff5c}></think>"),
            "{extra}"
        );
    }

    // An unrecognized level with thinking on is a client error naming the
    // accepted values.
    let Err(err) = prepare_chat_request(
        &processor,
        &weather_request(serde_json::json!({"reasoning_effort": "bogus"})),
        None,
    )
    .await
    else {
        panic!("an unknown effort must not be silently ignored");
    };
    let message = err.to_string();
    assert!(
        message.contains("bogus") && message.contains("xhigh"),
        "{message}"
    );
}

#[tokio::test]
async fn thinking_follows_the_kwargs_then_the_processor_default() {
    let plain = request(serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}));
    assert!(prompt(&processor(true), &plain).await.ends_with("<think>"));
    assert!(
        prompt(&processor(false), &plain)
            .await
            .ends_with("</think>")
    );
    let off = request(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"thinking": false}
    }));
    assert!(prompt(&processor(true), &off).await.ends_with("</think>"));
    let on = request(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"enable_thinking": true}
    }));
    assert!(prompt(&processor(false), &on).await.ends_with("<think>"));
    let wrong_type = request(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"thinking": "yes"}
    }));
    assert!(
        prepare_chat_request(&processor(false), &wrong_type, None)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn tool_history_renders_through_the_encoder_and_images_are_refused() {
    let processor = processor(false);
    let history = request(serde_json::json!({
        "messages": [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}
        ],
        "tools": [{"type": "function", "function": {"name": "get_weather"}}]
    }));
    let rendered = prompt(&processor, &history).await;
    assert!(rendered.contains(
        "<\u{ff5c}DSML\u{ff5c}parameter name=\"days\" string=\"false\">3</\u{ff5c}DSML\u{ff5c}parameter>"
    ));
    assert!(rendered.ends_with(
        "<\u{ff5c}User\u{ff5c}><tool_result>Sunny</tool_result><\u{ff5c}Assistant\u{ff5c}></think>"
    ));

    let image = request(serde_json::json!({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]
    }));
    let Err(err) = prepare_chat_request(&processor, &image, None).await else {
        panic!("the DeepSeek-V4 encoder is text-only");
    };
    assert!(err.to_string().contains("text-only"), "{err}");
}

#[tokio::test]
async fn forced_tool_choice_keeps_the_instruction_and_narrows_the_tools() {
    let processor = processor(false);
    assert_eq!(processor.forced_tool_call_format(), None);
    let mut body = serde_json::json!({
        "messages": [{"role": "user", "content": "go"}],
        "tools": [
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "function": {"name": "get_time"}}],
        "tool_choice": {"type": "function", "function": {"name": "get_time"}}
    });
    let rendered = prompt(&processor, &request(body.clone())).await;
    assert!(rendered.contains("\"name\": \"get_time\""));
    assert!(!rendered.contains("\"name\": \"get_weather\""));
    assert!(rendered.contains("You must call the 'get_time' function"));
    body["tool_choice"] = serde_json::json!("none");
    let rendered = prompt(&processor, &request(body)).await;
    assert!(!rendered.contains("## Tools"));
}

#[tokio::test]
async fn history_boundary_render_and_prefill_use_the_encoder() {
    let processor = processor(true);
    let conversation = request(serde_json::json!({
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b", "reasoning_content": "r"},
            {"role": "user", "content": "c"}
        ]
    }));
    let prepared = prepare_chat_request_with_cache(
        &processor,
        &conversation,
        None,
        true,
        true,
        true,
        &ThinkingMarkers::default(),
    )
    .await
    .expect("prepare");
    let history = prepared.history_prompt.expect("a history render");
    assert!(prepared.prompt.starts_with(&history));
    assert_eq!(
        &prepared.prompt[history.len()..],
        "<\u{ff5c}Assistant\u{ff5c}><think>"
    );
    // The earlier turn's reasoning is dropped, as the reference does.
    assert!(!prepared.prompt.contains(">r</think>"));

    // A trailing assistant message is continued after the generation prompt.
    let prefill = request(serde_json::json!({
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "The answer is"}
        ]
    }));
    let prepared = prepare_chat_request_with_cache(
        &processor,
        &prefill,
        None,
        false,
        false,
        true,
        &ThinkingMarkers::default(),
    )
    .await
    .expect("prepare");
    assert!(
        prepared
            .prompt
            .ends_with("<\u{ff5c}User\u{ff5c}>a<\u{ff5c}Assistant\u{ff5c}><think>The answer is"),
        "{:?}",
        prepared.prompt
    );
}

#[test]
fn next_turn_warmup_opts_out_of_the_native_encoder() {
    let processor = processor(false);
    let conversation = request(serde_json::json!({
        "messages": [{"role": "user", "content": "a"}]
    }));
    assert!(render_next_turn_history(&processor, &conversation, None, "reply", None).is_none());
}

#[test]
fn processor_reports_tools_and_the_dsml_format() {
    let mut processor = processor(false);
    assert!(processor.supports_tools_hint());
    assert!(processor.supports_tools());
    assert!(processor.template_mentions("reasoning_effort"));
    assert!(!processor.template_mentions("thinking_effort"));
    assert_eq!(
        processor.default_tool_call_format(),
        Some(crate::server::tool_calls::ToolCallFormat::DeepSeekV4)
    );
    assert_eq!(
        processor.tool_call_parser_name(None).as_deref(),
        Some("deepseek_v4")
    );
    // Without the encoder the checkpoint template says none of this.
    let mut plain = ChatTemplateProcessor::with_template(CHECKPOINT_TEMPLATE.to_string());
    assert!(!plain.supports_tools());
    assert!(!plain.template_mentions("reasoning_effort"));
    assert_eq!(plain.default_tool_call_format(), None);
}

/// `mlxcel generate` renders one user turn through the checkpoint template
/// (it builds no `AppState`, so the encoder is not attached there). For that
/// shape the template and the encoder agree byte for byte in both modes, so
/// only `--reasoning-effort` has no effect on that path.
#[test]
fn single_user_turn_matches_the_checkpoint_template() {
    use crate::server::chat_template::ChatMessage;
    use crate::server::chat_template_kwargs::ChatTemplateKwargs;
    use crate::server::deepseek_v4_chat::{DsV4RenderOptions, encode_prompt_text};
    let template = ChatTemplateProcessor::with_template(CHECKPOINT_TEMPLATE.to_string());
    let message = request(serde_json::json!({
        "messages": [{"role": "user", "content": "What is the capital of France?"}]
    }));
    for thinking in [false, true] {
        let mut kwargs = ChatTemplateKwargs::new();
        kwargs.set("enable_thinking", serde_json::Value::Bool(thinking));
        let jinja = template
            .apply_with_kwargs(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: "What is the capital of France?".to_string(),
                }],
                None,
                &kwargs,
            )
            .expect("render");
        let native = encode_prompt_text(
            &message.messages,
            None,
            &DsV4RenderOptions {
                add_generation_prompt: true,
                thinking,
                reasoning_effort: None,
            },
        )
        .expect("encode");
        assert_eq!(jinja, native, "thinking={thinking}");
    }
}

#[tokio::test]
async fn deepseek_v4_object_and_string_history_render_the_same_sorted_results() {
    let processor = processor(false);
    let arguments = serde_json::json!({"place": "서울", "nested": {"z": 2, "a": [1, 3]}});
    let mut prompts = Vec::new();
    for form in [serde_json::json!(arguments.to_string()), arguments] {
        let request = weather_request(serde_json::json!({"messages": [
            {"role":"user","content":"Weather?"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"c1","type":"function","function":{"name":"get_weather","arguments":form}},
                {"id":"c2","type":"function","function":{"name":"get_weather","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"c2","content":"second"},
            {"role":"tool","tool_call_id":"c1","content":"first"}
        ]}));
        prompts.push(prompt(&processor, &request).await);
    }
    assert_eq!(prompts[0], prompts[1]);
    let rendered = &prompts[0];
    assert!(
        rendered
            .contains(r#"<｜DSML｜parameter name="place" string="true">서울</｜DSML｜parameter>"#)
    );
    assert!(rendered.contains(r#"<｜DSML｜parameter name="nested" string="false">{"z": 2, "a": [1, 3]}</｜DSML｜parameter>"#));
    assert!(
        rendered.contains("<tool_result>first</tool_result>\n\n<tool_result>second</tool_result>")
    );
}
