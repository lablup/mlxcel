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

//! The Muse Glimmer 1.5 chat template (issue #4129) reads `reasoning_effort`
//! directly (`low`, `medium`, `high`, `xhigh`, default `xhigh`), where 1.0 read
//! `reasoning_strength`. The portable request field reaches it through the
//! existing template-kwargs path with no Glimmer-specific mapping.

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::chat_request::resolve_effective_kwargs;
use super::chat_template::{ChatTemplateProcessor, template_rejection_message};
use super::types::{ChatCompletionRequest, Message, MessageContent, Role, SamplingParams};

const TEMPLATE: &str = include_str!("../../tests/fixtures/muse_glimmer_1_5/chat_template.jinja");
const TEMPLATE_SHA256: &str = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3";

fn processor() -> ChatTemplateProcessor {
    ChatTemplateProcessor::with_template(TEMPLATE.to_string())
}

fn request(reasoning_effort: Option<&str>) -> ChatCompletionRequest {
    let mut kwargs = Map::new();
    kwargs.insert("current_date".to_string(), json!("2026-12-21"));
    ChatCompletionRequest {
        model: "muse-glimmer-1.5".to_string(),
        messages: vec![Message {
            role: Role::User,
            content: MessageContent::Text("hi".to_string()),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning: None,
        }],
        stream: false,
        stream_options: None,
        logprobs: None,
        top_logprobs: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        chat_template_kwargs: Some(kwargs),
        extra_body: None,
        prompt_cache_key: None,
        cache_prompt: None,
        cache_salt: None,
        user: None,
        reasoning_effort: reasoning_effort.map(str::to_string),
        extra_body_fields: Map::new(),
        response_format: None,
        params: SamplingParams::default(),
    }
}

fn render(req: &ChatCompletionRequest) -> anyhow::Result<String> {
    let processor = processor();
    let kwargs = resolve_effective_kwargs(&processor, req, None, &req.merged_extra_body());
    let messages = serde_json::to_value(&req.messages).expect("serialize test messages");
    processor.apply_raw_with_kwargs(&messages, None, &kwargs)
}

#[test]
fn fixture_matches_pinned_digest() {
    let digest = Sha256::digest(TEMPLATE.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, TEMPLATE_SHA256);
}

#[test]
fn xhigh_reaches_the_template_as_reasoning_effort() {
    let processor = processor();
    let req = request(Some("xhigh"));
    let kwargs = resolve_effective_kwargs(&processor, &req, None, &req.merged_extra_body());
    assert_eq!(
        kwargs.get("reasoning_effort").and_then(Value::as_str),
        Some("xhigh")
    );
    assert!(kwargs.get("reasoning_strength").is_none());

    let xhigh = render(&req).expect("xhigh renders");
    assert!(xhigh.contains("Reasoning strength: 512."), "{xhigh}");
    let low = render(&request(Some("low"))).expect("low renders");
    assert!(low.contains("Reasoning strength: 8."), "{low}");
    // Unset resolves to the template's own `xhigh` default.
    assert_eq!(render(&request(None)).expect("unset renders"), xhigh);
}

#[test]
fn a_level_outside_the_template_set_is_a_template_rejection() {
    let err = render(&request(Some("max"))).expect_err("max is not a 1.5 level");
    let message = template_rejection_message(&err).expect("a template rejection");
    assert!(
        message.contains("Expected one of: low, medium, high, xhigh"),
        "{message}"
    );
}
