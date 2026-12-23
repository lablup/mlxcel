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

//! `chat_template_type` precedence and the server path (#4123).

use std::path::Path;

use serde_json::{Value, json};

use super::{NativeChatTemplate, resolve};
use crate::server::chat_template::{ChatMessage, ChatTemplateProcessor};
use crate::server::chat_template_kwargs::ChatTemplateKwargs;
use crate::server::types::ChatCompletionRequest;

/// mlx-lm's render of system `S`, user `U1`, assistant `A1`, user `U2` with
/// a generation prompt, in thinking mode.
const BASIC_THINKING: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>S<\u{ff5c}User\u{ff5c}>U1<\u{ff5c}Assistant\u{ff5c}></think>A1<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}User\u{ff5c}>U2<\u{ff5c}Assistant\u{ff5c}><think>";

fn basic_thinking_with_last_think(last: &str) -> String {
    format!(
        "{}{last}",
        BASIC_THINKING
            .strip_suffix("<think>")
            .expect("ends with <think>")
    )
}

const SHIPPED_TEMPLATE: &str = "{% for m in messages %}JINJA:{{ m.content }};{% endfor %}";

/// A checkpoint directory holding `tokenizer_config.json` and, optionally, a
/// `chat_template.jinja`.
fn checkpoint(config: Value, jinja: Option<&str>) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::to_string(&config).expect("config serializes"),
    )
    .expect("write tokenizer_config.json");
    if let Some(jinja) = jinja {
        std::fs::write(dir.path().join("chat_template.jinja"), jinja).expect("write jinja");
    }
    dir
}

fn v32_config() -> Value {
    json!({
        "add_bos_token": false,
        "bos_token": "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
        "eos_token": "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
        "chat_template_type": "deepseek_v32"
    })
}

fn load(dir: &Path) -> Option<ChatTemplateProcessor> {
    ChatTemplateProcessor::from_model_path(dir).expect("loads")
}

fn basic_messages() -> Vec<ChatMessage> {
    [
        ("system", "S"),
        ("user", "U1"),
        ("assistant", "A1"),
        ("user", "U2"),
    ]
    .into_iter()
    .map(|(role, content)| ChatMessage {
        role: role.to_string(),
        content: content.to_string(),
    })
    .collect()
}

#[test]
fn resolve_follows_mlx_lm_precedence() {
    let config = json!({"chat_template_type": "deepseek_v32"});
    // Set in the tokenizer config: replaces a shipped template too.
    assert_eq!(
        resolve(Some(&config), None, true),
        Some(NativeChatTemplate::DeepSeekV32)
    );
    assert_eq!(
        resolve(Some(&config), None, false),
        Some(NativeChatTemplate::DeepSeekV32)
    );
    // A model default only fills in for a missing template.
    assert_eq!(resolve(None, Some("deepseek_v32"), true), None);
    assert_eq!(
        resolve(None, Some("deepseek_v32"), false),
        Some(NativeChatTemplate::DeepSeekV32)
    );
    // The tokenizer config wins over the model default.
    assert_eq!(
        resolve(
            Some(&json!({"chat_template_type": "other"})),
            Some("deepseek_v32"),
            false
        ),
        None
    );
    // Absent, null or empty: no type.
    assert_eq!(resolve(Some(&json!({})), None, false), None);
    assert_eq!(
        resolve(Some(&json!({"chat_template_type": null})), None, false),
        None
    );
    assert_eq!(
        resolve(Some(&json!({"chat_template_type": ""})), None, false),
        None
    );
    assert_eq!(
        NativeChatTemplate::from_type_name("deepseek_v32").map(NativeChatTemplate::type_name),
        Some("deepseek_v32")
    );
}

#[test]
fn configured_type_renders_without_a_shipped_template() {
    let dir = checkpoint(v32_config(), None);
    let mut processor = load(dir.path()).expect("a native template is a template");
    assert_eq!(
        processor.native_template(),
        Some(NativeChatTemplate::DeepSeekV32)
    );
    // The thinking markers are visible to the tokenizer's template fallback.
    assert!(processor.template_source().contains("<think>"));
    assert!(processor.supports_tools());
    assert!(processor.template_mentions("enable_thinking"));
    assert!(!processor.template_mentions("reasoning_effort"));

    // The processor's thinking default stands in for mlx-lm's
    // `enable_thinking=has_thinking`; a kwarg overrides it either way.
    processor.set_default_enable_thinking(true);
    let messages = basic_messages();
    let render = |kwargs: &ChatTemplateKwargs| {
        processor
            .apply_with_kwargs(&messages, None, kwargs)
            .expect("renders")
    };
    assert_eq!(render(&ChatTemplateKwargs::new()), BASIC_THINKING);
    let mut off = ChatTemplateKwargs::new();
    off.set("enable_thinking", json!(false));
    assert_eq!(render(&off), basic_thinking_with_last_think("</think>"));
    let mut bare_off = ChatTemplateKwargs::new();
    bare_off.set("thinking", json!(false));
    assert_eq!(
        render(&bare_off),
        basic_thinking_with_last_think("</think>")
    );

    // The raw-JSON entry point renders the same prompt.
    let raw = serde_json::to_value(&messages).expect("messages serialize");
    assert_eq!(
        processor
            .apply_raw_with_kwargs(&raw, None, &ChatTemplateKwargs::new())
            .expect("renders"),
        BASIC_THINKING
    );
}

#[test]
fn configured_type_overrides_a_shipped_template() {
    let mut config = v32_config();
    config["chat_template"] = json!(SHIPPED_TEMPLATE);
    for (config, jinja) in [(config, None), (v32_config(), Some(SHIPPED_TEMPLATE))] {
        let mut processor = load(checkpoint(config, jinja).path()).expect("loads");
        processor.set_default_enable_thinking(true);
        let rendered = processor.apply(&basic_messages(), None).expect("renders");
        assert_eq!(rendered, BASIC_THINKING);
    }
}

#[test]
fn unknown_type_falls_back_to_the_checkpoint_template() {
    let mut config = v32_config();
    config["chat_template_type"] = json!("no_such_renderer");
    let shipped = checkpoint(config.clone(), Some(SHIPPED_TEMPLATE));
    let processor = load(shipped.path()).expect("the shipped template loads");
    assert_eq!(processor.native_template(), None);
    assert_eq!(
        processor.apply(&basic_messages(), None).expect("renders"),
        "JINJA:S;JINJA:U1;JINJA:A1;JINJA:U2;"
    );
    // No shipped template either: no checkpoint template, so the server
    // serves the generic default, as before.
    assert!(load(checkpoint(config, None).path()).is_none());
}

#[test]
fn explicit_chat_template_wins_over_the_configured_type() {
    let dir = checkpoint(v32_config(), None);
    let processor =
        crate::server::startup::resolve_chat_template(Some("{{ 'OVERRIDE' }}"), None, dir.path())
            .expect("override resolves");
    assert_eq!(processor.native_template(), None);
    assert_eq!(
        processor.apply(&basic_messages(), None).expect("renders"),
        "OVERRIDE"
    );
    // Without an override the server resolves the native renderer.
    let resolved =
        crate::server::startup::resolve_chat_template(None, None, dir.path()).expect("resolves");
    assert_eq!(
        resolved.native_template(),
        Some(NativeChatTemplate::DeepSeekV32)
    );
}

fn request(body: Value) -> ChatCompletionRequest {
    let mut body = body;
    body["model"] = json!("deepseek-v3.2");
    serde_json::from_value(body).expect("request deserializes")
}

async fn server_prompt(processor: &ChatTemplateProcessor, body: Value) -> String {
    crate::server::chat_request::prepare_chat_request(processor, &request(body), None)
        .await
        .expect("prepare succeeds")
        .prompt
}

#[tokio::test]
async fn chat_completions_request_renders_through_the_native_template() {
    let dir = checkpoint(v32_config(), None);
    let mut processor =
        crate::server::startup::resolve_chat_template(None, None, dir.path()).expect("resolves");
    processor.set_default_enable_thinking(true);
    let messages = json!([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "U2"}
    ]);
    assert_eq!(
        server_prompt(&processor, json!({"messages": messages})).await,
        BASIC_THINKING
    );
    assert_eq!(
        server_prompt(
            &processor,
            json!({"messages": messages, "chat_template_kwargs": {"enable_thinking": false}})
        )
        .await,
        basic_thinking_with_last_think("</think>")
    );

    // A tool request takes the raw-JSON path and renders DSML tool schemas,
    // the call and its result.
    let rendered = server_prompt(
        &processor,
        json!({
            "messages": [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"}
            ],
            "tools": [{"type": "function", "function": {"name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        }),
    )
    .await;
    assert!(
        rendered.contains("<functions>\n{\"name\": \"get_weather\""),
        "{rendered:?}"
    );
    assert!(
        rendered.contains(
            "<\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">Paris</\u{ff5c}DSML\u{ff5c}parameter>"
        ),
        "{rendered:?}"
    );
    assert!(
        rendered.ends_with(
            "\n\n<function_results>\n<result>sunny</result>\n</function_results>\n\n<think>"
        ),
        "{rendered:?}"
    );
}
