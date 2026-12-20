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

/// One precedence rule on every endpoint (issue #4106): the resolved salt of a
/// nested `extra_body.cache_salt` seeds exactly like the same root salt, a
/// non-empty root wins over a nested value, a root `""` defers to the nested
/// value, and a malformed nested value is an error, never an unsalted request.
fn assert_endpoint_rule(
    endpoint: &str,
    resolve: impl Fn(Value) -> Result<Option<CacheSalt>, CacheSaltError>,
) {
    let seed = |r: Result<Option<CacheSalt>, CacheSaltError>| r.map(|s| s.map(|s| s.seed()));
    let root = seed(resolve(json!({"cache_salt": "org-a"})));
    assert!(matches!(root, Ok(Some(_))), "{endpoint}: root salt");
    assert_eq!(
        seed(resolve(json!({"extra_body": {"cache_salt": "org-a"}}))),
        root,
        "{endpoint}: nested salt must seed like the root one"
    );
    assert_eq!(
        seed(resolve(
            json!({"cache_salt": "org-a", "extra_body": {"cache_salt": "org-b"}})
        )),
        root,
        "{endpoint}: root wins"
    );
    assert_eq!(
        seed(resolve(
            json!({"cache_salt": "", "extra_body": {"cache_salt": "org-a"}})
        )),
        root,
        "{endpoint}: an empty root defers to the nested salt"
    );
    assert_eq!(
        resolve(json!({"extra_body": {"cache_salt": ""}})),
        Ok(None),
        "{endpoint}: an empty nested salt is no salt"
    );
    assert_eq!(
        resolve(json!({"extra_body": {"cache_salt": 7}})),
        Err(CacheSaltError::NotAString),
        "{endpoint}: malformed nested salt"
    );
    assert_eq!(
        resolve(json!({"extra_body": {"cache_salt": "s".repeat(MAX_CACHE_SALT_BYTES + 1)}})),
        Err(CacheSaltError::TooLong),
        "{endpoint}: over-long nested salt"
    );
    assert_eq!(
        resolve(json!({"extra_body": {"other": 1}})),
        Ok(None),
        "{endpoint}: an extra_body without a salt is unsalted"
    );
}

fn with_fields(mut body: Value, extra: Value) -> Value {
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

#[test]
fn chat_nested_salt_follows_the_shared_rule() {
    assert_endpoint_rule("chat", |extra| chat(extra).unwrap().resolve_cache_salt());
}

#[test]
fn completions_nested_salt_follows_the_shared_rule() {
    assert_endpoint_rule("completions", |extra| {
        serde_json::from_value::<CompletionRequest>(with_fields(
            json!({"model": "m", "prompt": "hi"}),
            extra,
        ))
        .unwrap()
        .resolve_cache_salt()
    });
    // A non-object `extra_body` was ignored before the field existed and
    // still is, rather than becoming a new 400.
    let request = serde_json::from_value::<CompletionRequest>(
        json!({"model": "m", "prompt": "hi", "extra_body": "x"}),
    )
    .unwrap();
    assert_eq!(request.resolve_cache_salt(), Ok(None));
}

#[test]
fn responses_nested_salt_follows_the_shared_rule() {
    assert_endpoint_rule("responses", |extra| {
        let request = serde_json::from_value::<CreateResponseRequest>(with_fields(
            json!({"model": "m", "input": "hi"}),
            extra,
        ))
        .unwrap();
        responses_request_to_chat(&request, None, None)
            .expect("translation succeeds")
            .chat_request
            .resolve_cache_salt()
    });
}

#[test]
fn anthropic_nested_salt_follows_the_shared_rule() {
    assert_endpoint_rule("messages", |extra| {
        let request = serde_json::from_value::<AnthropicRequest>(with_fields(
            json!({"model": "m", "max_tokens": 8,
                   "messages": [{"role": "user", "content": "hi"}]}),
            extra,
        ))
        .unwrap();
        anthropic_request_to_chat(&request)
            .chat_request
            .resolve_cache_salt()
    });
}

/// The translators carry only the nested salt into the chat request's
/// `extra_body`, so no other nested key starts to steer the chat request.
#[test]
fn translators_carry_only_the_nested_salt() {
    let extra = json!({"extra_body": {"cache_salt": "org-a", "chat_template_kwargs": {"x": 1}}});
    let responses = serde_json::from_value::<CreateResponseRequest>(with_fields(
        json!({"model": "m", "input": "hi"}),
        extra.clone(),
    ))
    .unwrap();
    let chat_from_responses = responses_request_to_chat(&responses, None, None)
        .unwrap()
        .chat_request;
    let anthropic = serde_json::from_value::<AnthropicRequest>(with_fields(
        json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
        extra,
    ))
    .unwrap();
    let chat_from_anthropic = anthropic_request_to_chat(&anthropic).chat_request;
    for chat in [chat_from_responses, chat_from_anthropic] {
        let body = chat.extra_body.expect("nested salt carried");
        assert_eq!(body.keys().collect::<Vec<_>>(), vec!["cache_salt"]);
    }
    let plain =
        serde_json::from_value::<CreateResponseRequest>(json!({"model": "m", "input": "hi"}))
            .unwrap();
    assert!(
        responses_request_to_chat(&plain, None, None)
            .unwrap()
            .chat_request
            .extra_body
            .is_none()
    );
}

#[test]
fn native_completion_nested_salt_follows_the_shared_rule() {
    use super::types::request::NativeCompletionRequest;
    let parse = |extra: Value| {
        serde_json::from_value::<NativeCompletionRequest>(with_fields(
            json!({"prompt": "hi"}),
            extra,
        ))
    };
    assert_endpoint_rule("native completion", |extra| {
        parse(extra).unwrap().resolve_cache_salt()
    });
    assert_eq!(parse(json!({})).unwrap().resolve_cache_salt(), Ok(None));
    assert_eq!(
        parse(json!({"cache_salt": null}))
            .unwrap()
            .resolve_cache_salt(),
        Ok(None)
    );
    // A malformed root salt still parses, so the route answers its own 400
    // instead of the `Json` extractor's 422, and Debug does not print it.
    let root_bad = parse(json!({"cache_salt": 42})).expect("deferred, not a parse error");
    assert_eq!(
        root_bad.resolve_cache_salt(),
        Err(CacheSaltError::NotAString)
    );
    let long = parse(json!({"cache_salt": "s".repeat(MAX_CACHE_SALT_BYTES + 1)})).unwrap();
    assert_eq!(long.resolve_cache_salt(), Err(CacheSaltError::TooLong));
    let valid = parse(json!({"cache_salt": "tenant-secret-4106"})).unwrap();
    assert!(!format!("{valid:?}").contains("tenant-secret-4106"));
}
