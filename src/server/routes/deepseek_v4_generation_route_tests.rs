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

//! Generation through the three HTTP translators with a scripted DeepSeek-V4
//! checkpoint, and through the chat route with a DeepSeek-V3.2 one (#4123).

use super::{post_bytes, post_sse, reconstruct_chat, tools};
use crate::server::chat_request::deepseek_v4_tests::CHECKPOINT_TEMPLATE;
use crate::server::model_provider::ScriptedStreamHandle;
use crate::server::{AppState, ChatTemplateProcessor, ModelProvider, ServerConfig, create_app};
use crate::tokenizer::MlxcelTokenizer;
use axum::Router;
use serde_json::{Value, json};
use std::sync::{Arc, mpsc};

const CHAT: &str = "/v1/chat/completions";
const RESPONSES: &str = "/v1/responses";
const WEATHER: &str = r#"Before.<｜DSML｜tool_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>After."#;

struct Checkpoint {
    /// The native DeepSeek-V4 encoder renders this checkpoint's prompts.
    chat_template_is_v4: bool,
    app: Router,
    handle: ScriptedStreamHandle,
    prompts: mpsc::Receiver<String>,
    _dir: tempfile::TempDir,
}

impl Checkpoint {
    fn new() -> Self {
        let model = Self::with_files(r#"{"model_type":"deepseek_v4"}"#, None, |_| {
            ChatTemplateProcessor::with_template(CHECKPOINT_TEMPLATE.to_string())
        });
        assert!(model.chat_template_is_v4);
        model
    }

    /// A DeepSeek-V3.2 checkpoint: no Jinja template, and
    /// `chat_template_type: deepseek_v32` in its tokenizer config (#4123).
    fn v32() -> Self {
        let tokenizer_config = json!({
            "bos_token": "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
            "eos_token": "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
            "chat_template_type": "deepseek_v32"
        });
        let model = Self::with_files(
            r#"{"model_type":"deepseek_v32"}"#,
            Some(&tokenizer_config),
            |dir| {
                let processor = crate::server::startup::resolve_chat_template(None, None, dir)
                    .expect("V3.2 template resolves");
                // The native template selects the DSML parser, and nothing
                // forces a JSON grammar onto DSML output.
                assert_eq!(
                    processor.default_tool_call_format(),
                    Some(crate::server::tool_calls::ToolCallFormat::DeepSeekV4)
                );
                assert_eq!(
                    processor.tool_call_parser_name(None).as_deref(),
                    Some("deepseek_v4")
                );
                assert_eq!(processor.forced_tool_call_format(), None);
                processor
            },
        );
        assert!(!model.chat_template_is_v4);
        model
    }

    fn with_files(
        config: &str,
        tokenizer_config: Option<&Value>,
        processor: impl FnOnce(&std::path::Path) -> ChatTemplateProcessor,
    ) -> Self {
        let dir = tempfile::tempdir().expect("model directory");
        std::fs::write(dir.path().join("config.json"), config).expect("model config");
        if let Some(tokenizer_config) = tokenizer_config {
            std::fs::write(
                dir.path().join("tokenizer_config.json"),
                tokenizer_config.to_string(),
            )
            .expect("tokenizer config");
        }
        let chat_template = processor(dir.path());
        let (options_tx, _) = mpsc::channel();
        let (prompt_tx, prompts) = mpsc::channel();
        let (provider, handle) =
            ModelProvider::scripted_streaming_for_route_tests_with_prompts(options_tx, prompt_tx);
        let metrics = provider.batch_metrics().clone();
        let state = AppState::new(
            Arc::new(provider),
            ServerConfig::default(),
            chat_template,
            MlxcelTokenizer::stub_with_byte_fallback(),
            dir.path().to_path_buf(),
            metrics,
        );
        let chat_template_is_v4 = state.chat_template.deepseek_v4().is_some();
        Self {
            chat_template_is_v4,
            app: create_app(state),
            handle,
            prompts,
            _dir: dir,
        }
    }

    // Split both opener and invoke, not just the argument value.
    fn script(&self, text: &str) {
        for ch in text.chars() {
            self.handle.token(&ch.to_string());
        }
        self.handle.finish();
    }

    async fn json(&self, path: &str, body: Value, text: &str) -> Value {
        self.script(text);
        serde_json::from_slice(&post_bytes(self.app.clone(), path, body).await).expect("JSON body")
    }

    async fn stream(
        &self,
        path: &str,
        mut body: Value,
        text: &str,
    ) -> Vec<(Option<String>, Value)> {
        body["stream"] = json!(true);
        self.script(text);
        post_sse(self.app.clone(), path, body).await
    }
}

fn chat_body() -> Value {
    json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Weather?"}],
        "tools": tools(),
        "chat_template_kwargs": {"enable_thinking": false}
    })
}

fn responses_body() -> Value {
    json!({
        "model": "test-model", "input": "Weather?", "store": false,
        "reasoning": {"effort": "max"},
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]
    })
}

fn chat_content(frames: &[(Option<String>, Value)]) -> String {
    frames
        .iter()
        .filter_map(|(_, frame)| frame["choices"][0]["delta"]["content"].as_str())
        .collect()
}

#[tokio::test]
async fn chat_dsml_json_stream_and_tool_result_replay() {
    let model = Checkpoint::new();
    let mut body = chat_body();
    let response = model.json(CHAT, body.clone(), WEATHER).await;
    let choice = &response["choices"][0];
    let message = &choice["message"];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(message["content"], "Before.After.");
    let returned = message["tool_calls"].as_array().expect("calls");
    assert_eq!(returned.len(), 1);
    let call = &returned[0];
    assert!(call["id"].as_str().is_some_and(|id| !id.is_empty()));
    assert_eq!(call["function"]["name"], "get_weather");
    assert_eq!(call["function"]["arguments"], r#"{"city":"Paris"}"#);
    let _first_prompt = model.prompts.try_recv().expect("initial prompt");

    let history = body["messages"].as_array_mut().expect("messages");
    history.push(message.clone());
    history.push(json!({"role":"tool", "tool_call_id": call["id"], "content":"Sunny"}));
    model.json(CHAT, body, "Noted.").await;
    let prompt = model.prompts.try_recv().expect("follow-up prompt");
    let (_, replay) = prompt
        .split_once(r#"<｜DSML｜invoke name="get_weather">"#)
        .expect("replayed invoke");
    let (_, result) = replay
        .split_once(r#"<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>"#)
        .expect("replayed arguments");
    assert!(
        result.contains("<tool_result>Sunny</tool_result>"),
        "{result}"
    );

    let frames = model.stream(CHAT, chat_body(), WEATHER).await;
    let (calls, finish_reason) = reconstruct_chat(&frames);
    assert_eq!(finish_reason.as_deref(), choice["finish_reason"].as_str());
    assert_eq!(chat_content(&frames), message["content"].as_str().unwrap());
    assert_eq!(calls.len(), 1);
    let streamed = &calls[&0];
    assert!(streamed.id.as_deref().is_some_and(|id| !id.is_empty()));
    assert_eq!(streamed.name.as_deref(), call["function"]["name"].as_str());
    assert_eq!(
        streamed.arguments,
        call["function"]["arguments"].as_str().unwrap()
    );
    assert!(streamed.argument_chunks > 1);
}

#[tokio::test]
async fn no_tools_hides_dsml_in_both_chat_modes() {
    let model = Checkpoint::new();
    let mut body = chat_body();
    body.as_object_mut().unwrap().remove("tools");
    let response = model.json(CHAT, body.clone(), WEATHER).await;
    let choice = &response["choices"][0];
    assert_eq!(choice["finish_reason"], "stop");
    assert!(choice["message"]["tool_calls"].is_null());
    assert_eq!(choice["message"]["content"], "Before.After.");
    let frames = model.stream(CHAT, body, WEATHER).await;
    let (calls, reason) = reconstruct_chat(&frames);
    assert!(calls.is_empty());
    assert_eq!(reason.as_deref(), Some("stop"));
    assert_eq!(chat_content(&frames), "Before.After.");
}

#[tokio::test]
async fn responses_max_effort_and_messages_translate_dsml() {
    let model = Checkpoint::new();
    let response = model
        .json(
            RESPONSES,
            responses_body(),
            &format!("Think.</think>{WEATHER}"),
        )
        .await;
    let prompt = model.prompts.try_recv().expect("Responses prompt");
    assert!(
        prompt.contains(
            "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising."
        ),
        "{prompt}"
    );
    assert!(prompt.ends_with("<｜Assistant｜><think>"), "{prompt}");
    let item = response["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "function_call")
        .expect("function_call");
    assert_eq!(item["name"], "get_weather");
    assert_eq!(item["arguments"], r#"{"city":"Paris"}"#);

    let messages = json!({
        "model":"test-model", "max_tokens":512,
        "messages":[{"role":"user", "content":"Weather?"}],
        "tools":[{"name":"get_weather","input_schema":{"type":"object"}}]
    });
    let response = model
        .json("/v1/messages", messages, &format!("</think>{WEATHER}"))
        .await;
    assert_eq!(response["stop_reason"], "tool_use");
    let item = response["content"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "tool_use")
        .expect("tool_use");
    assert_eq!(item["name"], "get_weather");
    assert_eq!(item["input"], json!({"city":"Paris"}));
}

/// What a DeepSeek-V3.2 model emits for the native template's tool schemas: two
/// invokes in a `function_calls` block, string and non-string parameters.
const V32_WEATHER: &str = "Checking.\n\n<｜DSML｜function_calls>
<｜DSML｜invoke name=\"get_weather\">
<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>
<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name=\"get_time\">
<｜DSML｜parameter name=\"tz\" string=\"true\">UTC</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜function_calls>";

/// The reference template renders tool schemas into a system (or developer)
/// message only, so the request carries one.
fn v32_chat_body() -> Value {
    let mut body = chat_body();
    body["messages"] = json!([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Weather?"}
    ]);
    body
}

#[tokio::test]
async fn v32_dsml_function_calls_become_tool_calls_in_both_chat_modes() {
    let model = Checkpoint::v32();
    let response = model.json(CHAT, v32_chat_body(), V32_WEATHER).await;
    let prompt = model.prompts.try_recv().expect("V3.2 prompt");
    assert!(
        prompt.contains("<functions>\n{\"name\": \"get_weather\""),
        "the native template renders the tool schemas: {prompt}"
    );
    let choice = &response["choices"][0];
    let message = &choice["message"];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(message["content"], "Checking.");
    let returned = message["tool_calls"].as_array().expect("calls");
    let expected = [
        ("get_weather", r#"{"city":"Paris","days":3}"#),
        ("get_time", r#"{"tz":"UTC"}"#),
    ];
    assert_eq!(returned.len(), expected.len());
    for (call, (name, arguments)) in returned.iter().zip(expected) {
        assert_eq!(call["function"]["name"], name);
        assert_eq!(call["function"]["arguments"], arguments);
    }

    let frames = model.stream(CHAT, v32_chat_body(), V32_WEATHER).await;
    let (calls, finish_reason) = reconstruct_chat(&frames);
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(chat_content(&frames), "Checking.");
    assert_eq!(calls.len(), expected.len());
    for (index, (name, arguments)) in expected.iter().enumerate() {
        let streamed = &calls[&(index as u64)];
        assert_eq!(streamed.name.as_deref(), Some(*name));
        assert_eq!(streamed.arguments, *arguments);
    }
    assert!(calls[&0].argument_chunks > 1);
}
