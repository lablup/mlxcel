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

//! A nested `extra_body.cache_salt` stays an untyped JSON value so every
//! endpoint resolves it under one rule, but it must not print through `{:?}`
//! (issue #4155). Every request struct that carries one is formatted here.

use serde_json::{Value, json};

use super::anthropic_translator::anthropic_request_to_chat;
use super::responses_translator::responses_request_to_chat;
use super::types::anthropic_request::AnthropicRequest;
use super::types::request::{ChatCompletionRequest, CompletionRequest, NativeCompletionRequest};
use super::types::responses_request::CreateResponseRequest;

const SALT: &str = "tenant-secret-0b7f";

fn nested() -> Value {
    json!({"extra_body": {"cache_salt": SALT, "other": 1}})
}

fn with(mut body: Value, extra: Value) -> Value {
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

/// The salt is hidden, the marker shows, and the other nested keys still
/// print, so the redaction is not a blanket mask.
fn assert_redacted(what: &str, debug: String) {
    assert_hidden(what, &debug);
    // Other nested keys still print, so the redaction is not a blanket mask.
    assert!(debug.contains("other"), "{what}: {debug}");
}

/// The salt is hidden and the marker shows.
fn assert_hidden(what: &str, debug: &str) {
    assert!(
        !debug.contains(SALT),
        "{what}: Debug leaked the nested salt: {debug}"
    );
    assert!(
        debug.contains("<redacted>"),
        "{what}: Debug lost the redaction marker: {debug}"
    );
}

#[test]
fn chat_request_debug_redacts_a_nested_salt() {
    let request: ChatCompletionRequest = serde_json::from_value(with(
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
        nested(),
    ))
    .unwrap();
    assert_redacted("chat", format!("{request:?}"));
    // The resolved value is unaffected by the redaction.
    assert!(request.resolve_cache_salt().unwrap().is_some());
}

#[test]
fn completion_request_debug_redacts_a_nested_salt() {
    let request: CompletionRequest =
        serde_json::from_value(with(json!({"model": "m", "prompt": "hi"}), nested())).unwrap();
    assert_redacted("completion", format!("{request:?}"));
    assert!(request.resolve_cache_salt().unwrap().is_some());
}

#[test]
fn native_completion_request_debug_redacts_a_nested_salt() {
    let request: NativeCompletionRequest =
        serde_json::from_value(with(json!({"prompt": "hi"}), nested())).unwrap();
    assert_redacted("native completion", format!("{request:?}"));
    assert!(request.resolve_cache_salt().unwrap().is_some());
}

#[test]
fn responses_request_and_its_chat_translation_redact_a_nested_salt() {
    let request: CreateResponseRequest =
        serde_json::from_value(with(json!({"model": "m", "input": "hi"}), nested())).unwrap();
    assert_redacted("responses", format!("{request:?}"));
    let chat = responses_request_to_chat(&request, None, None)
        .unwrap()
        .chat_request;
    // The translator carries only the salt into the chat request.
    assert_hidden("responses->chat", &format!("{chat:?}"));
    assert!(chat.resolve_cache_salt().unwrap().is_some());
}

#[test]
fn anthropic_request_and_its_chat_translation_redact_a_nested_salt() {
    let request: AnthropicRequest = serde_json::from_value(with(
        json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
        nested(),
    ))
    .unwrap();
    assert_redacted("anthropic", format!("{request:?}"));
    let chat = anthropic_request_to_chat(&request).chat_request;
    assert_hidden("anthropic->chat", &format!("{chat:?}"));
    assert!(chat.resolve_cache_salt().unwrap().is_some());
}

#[test]
fn a_malformed_nested_salt_is_redacted_as_well() {
    let request: ChatCompletionRequest = serde_json::from_value(with(
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
        json!({"extra_body": {"cache_salt": [SALT], "other": 1}}),
    ))
    .unwrap();
    assert_hidden("malformed", &format!("{request:?}"));
}
