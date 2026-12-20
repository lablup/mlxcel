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

//! `cache_salt` on every inference request shape (issue #4106): parsed and
//! validated at the boundary, and carried through the Anthropic and
//! Responses translators onto the chat request the prompt-cache context is
//! built from. A dropped salt would put the caller in the shared pool.

use serde_json::{Value, json};

use super::anthropic_translator::anthropic_request_to_chat;
use super::prompt_cache::{CacheSalt, CacheSaltError, MAX_CACHE_SALT_BYTES};
use super::responses_translator::responses_request_to_chat;
use super::types::anthropic_request::AnthropicRequest;
use super::types::request::{ChatCompletionRequest, CompletionRequest};
use super::types::responses_request::CreateResponseRequest;

fn salt(value: &str) -> Option<CacheSalt> {
    CacheSalt::parse(value).unwrap()
}

fn chat(extra: Value) -> serde_json::Result<ChatCompletionRequest> {
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body)
}

#[test]
fn chat_request_reads_the_root_and_nested_salt() {
    assert_eq!(chat(json!({})).unwrap().resolve_cache_salt(), Ok(None));
    assert_eq!(
        chat(json!({"cache_salt": ""}))
            .unwrap()
            .resolve_cache_salt(),
        Ok(None)
    );
    let root = chat(json!({"cache_salt": "org-a"})).unwrap();
    assert_eq!(root.resolve_cache_salt(), Ok(salt("org-a")));
    // The declared field is not swallowed by the flattened extra_body capture.
    assert!(!root.extra_body_fields.contains_key("cache_salt"));
    let nested = chat(json!({"extra_body": {"cache_salt": "org-b"}})).unwrap();
    assert_eq!(nested.resolve_cache_salt(), Ok(salt("org-b")));
    let both = chat(json!({"cache_salt": "org-a", "extra_body": {"cache_salt": "org-b"}})).unwrap();
    assert_eq!(both.resolve_cache_salt(), Ok(salt("org-a")));
}

#[test]
fn chat_request_refuses_a_malformed_salt_at_either_level() {
    assert!(chat(json!({"cache_salt": 42})).is_err());
    assert!(chat(json!({"cache_salt": "s".repeat(MAX_CACHE_SALT_BYTES + 1)})).is_err());
    let nested = chat(json!({"extra_body": {"cache_salt": ["org-a"]}})).unwrap();
    assert_eq!(nested.resolve_cache_salt(), Err(CacheSaltError::NotAString));
    let long =
        chat(json!({"extra_body": {"cache_salt": "s".repeat(MAX_CACHE_SALT_BYTES + 1)}})).unwrap();
    assert_eq!(long.resolve_cache_salt(), Err(CacheSaltError::TooLong));
}

#[test]
fn chat_request_debug_redacts_the_salt() {
    let request = chat(json!({"cache_salt": "tenant-secret-4106"})).unwrap();
    assert!(!format!("{request:?}").contains("tenant-secret-4106"));
}

#[test]
fn completion_request_reads_and_validates_the_salt() {
    let parse = |extra: Value| {
        let mut body = json!({"model": "m", "prompt": "hi"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value::<CompletionRequest>(body)
    };
    assert_eq!(
        parse(json!({"cache_salt": "org-a"})).unwrap().cache_salt,
        salt("org-a")
    );
    assert_eq!(parse(json!({"cache_salt": null})).unwrap().cache_salt, None);
    assert!(parse(json!({"cache_salt": 1})).is_err());
}

#[test]
fn anthropic_translation_keeps_the_salt() {
    let parse = |extra: Value| {
        let mut body = json!({"model": "m", "max_tokens": 8,
                              "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value::<AnthropicRequest>(body)
    };
    let request = parse(json!({"cache_salt": "org-a"})).unwrap();
    assert!(!request.extra.contains_key("cache_salt"));
    let chat = anthropic_request_to_chat(&request).chat_request;
    assert_eq!(chat.resolve_cache_salt(), Ok(salt("org-a")));
    assert!(parse(json!({"cache_salt": false})).is_err());
}

#[test]
fn responses_translation_keeps_the_salt() {
    let parse = |extra: Value| {
        let mut body = json!({"model": "m", "input": "hi"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value::<CreateResponseRequest>(body)
    };
    let request = parse(json!({"cache_salt": "org-a"})).unwrap();
    assert!(!request.extra.contains_key("cache_salt"));
    let chat = responses_request_to_chat(&request, None, None)
        .expect("translation succeeds")
        .chat_request;
    assert_eq!(chat.resolve_cache_salt(), Ok(salt("org-a")));
    assert!(parse(json!({"cache_salt": {"v": 1}})).is_err());
}
