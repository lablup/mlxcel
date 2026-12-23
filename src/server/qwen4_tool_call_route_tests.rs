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

//! Qwen4 tool-call delimiters follow token provenance on every route (#3933).
//!
//! The scripted model writes its answer after a real `</think>`. A
//! `<tool_call>` spelled with ordinary pieces is text; only the control ids
//! (`REAL_OPEN` / `REAL_CLOSE` in the script) open and close a call. Each
//! reply is normalized by the real-checkpoint e2e test's own normalizer, so
//! the streamed variants are assembled from their deltas only.

use serde_json::json;

use super::{REASONING, post, real_call, scripted_state};

#[allow(dead_code)]
#[path = "../../tests/qwen4_reply_provenance/normalize.rs"]
mod normalize;

use normalize::{Effort, Reply, Route, normalize, request_body};

/// A Hermes call quoted in prose, as the real checkpoint writes it.
const QUOTED_JSON: &str = concat!(
    "Example: <tool_call>{\"name\": \"get_weather\", \"arguments\": ",
    "{\"city\": \"Seoul\"}}</tool_call> is how a call looks."
);

/// The Qwen4 template's own XML call body, quoted in prose.
const QUOTED_XML: &str = concat!(
    "Written out: <tool_call>\n<function=get_weather>\n<parameter=city>\nSeoul\n",
    "</parameter>\n</function>\n</tool_call> ends the example."
);

/// A real call whose argument spells `</tool_call>` with ordinary pieces.
const REAL_BODY: &str = concat!(
    "<function=get_weather>\n<parameter=city>\nParis </tool_call> Nord\n",
    "</parameter>\n</function>\n"
);

async fn reply(answer: &str, route: Route, stream: bool, stops: &[&str]) -> (Reply, String) {
    let body = request_body(route, "weather?", Effort::High, stream, 2048);
    let raw = post(scripted_state(answer, true, stops), route.path(), &body).await;
    (normalize(route, stream, &raw), raw)
}

/// No route reports a tool-call finish for the reply in `raw`.
fn assert_no_tool_finish(raw: &str, label: &str) {
    for finish in [
        r#""finish_reason":"tool_calls""#,
        r#""stop_reason":"tool_use""#,
        r#""type":"function_call""#,
    ] {
        assert!(!raw.contains(finish), "{label}: {finish} in {raw}");
    }
}

#[tokio::test]
async fn spelled_tool_calls_stay_text_on_every_route() {
    for answer in [QUOTED_JSON, QUOTED_XML] {
        for route in Route::ALL {
            for stream in [false, true] {
                let label = format!("{route:?} stream={stream} answer={answer:?}");
                let (reply, raw) = reply(answer, route, stream, &[]).await;
                assert_eq!(reply.reasoning, REASONING, "{label}");
                assert_eq!(reply.body, answer, "{label}");
                assert!(reply.calls.is_empty(), "{label}: {:?}", reply.calls);
                assert!(!reply.truncated, "{label}");
                assert_no_tool_finish(&raw, &label);
            }
        }
    }
}

#[tokio::test]
async fn a_real_call_beside_a_quoted_one_is_the_only_call() {
    let answer = format!("{QUOTED_JSON}\n\n{}", real_call(REAL_BODY));
    let expected = vec![(
        "get_weather".to_string(),
        json!({"city": "Paris </tool_call> Nord"}),
    )];
    for route in Route::ALL {
        for stream in [false, true] {
            let label = format!("{route:?} stream={stream}");
            let (reply, _) = reply(&answer, route, stream, &[]).await;
            assert_eq!(reply.calls, expected, "{label}");
            assert_eq!(reply.body.trim(), QUOTED_JSON, "{label}");
            assert_eq!(reply.reasoning, REASONING, "{label}");
        }
    }
}

#[tokio::test]
async fn text_beside_a_real_call_is_kept_on_every_route() {
    let answer = format!("Calling now. {} Waiting for it.", real_call(REAL_BODY));
    for route in Route::ALL {
        for stream in [false, true] {
            let label = format!("{route:?} stream={stream}");
            let (reply, raw) = reply(&answer, route, stream, &[]).await;
            assert_eq!(reply.calls.len(), 1, "{label}: {:?}", reply.calls);
            assert!(reply.body.contains("Calling now."), "{label}: {reply:?}");
            // Every variant keeps the prose after the call too (#3951).
            assert!(reply.body.contains("Waiting for it."), "{label}: {reply:?}");
            if let Some(after) = normalize::text_after_call(route, stream, &raw) {
                assert_eq!(after.trim(), "Waiting for it.", "{label}");
            }
        }
    }
}

/// A stop string with an angle bracket drops the controls for the request
/// (`stream_controls`), so its delimiters keep text matching: the quoted
/// call is parsed, as before #3933. The non-streamed reply follows the same
/// rule, so both paths return the same call and body (#4084); main dropped
/// the controls on the stream only.
#[tokio::test]
async fn an_angle_bracket_stop_string_keeps_text_matching_on_both_paths() {
    let stops = ["</answer>"];
    for route in Route::ALL {
        let mut bodies = Vec::new();
        for stream in [true, false] {
            let label = format!("{route:?} stream={stream}");
            let (reply, _) = reply(QUOTED_JSON, route, stream, &stops).await;
            let names: Vec<&str> = reply.calls.iter().map(|(n, _)| n.as_str()).collect();
            assert_eq!(names, ["get_weather"], "{label}: {reply:?}");
            assert_eq!(reply.calls[0].1, json!({"city": "Seoul"}), "{label}");
            // Responses trims the non-streamed reasoning summary; that is
            // not part of the content and call parity checked here.
            bodies.push((reply.body, reply.reasoning.trim().to_string()));
        }
        assert_eq!(bodies[0], bodies[1], "{route:?}");
    }
}

/// A Qwen4 reply that spells no marker at all still has provenance (#4084):
/// no control token produced a call, so another family's grammar is text on
/// every route, streamed or not. Main shaped such a non-streamed reply
/// without provenance and returned the call.
#[tokio::test]
async fn a_reply_without_any_marker_keeps_other_grammars_as_text() {
    for answer in [
        r#"{"name": "get_weather", "arguments": {"city": "Seoul"}}"#,
        r#"[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Seoul"}}]"#,
        r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Seoul"}"#,
    ] {
        for route in Route::ALL {
            for stream in [false, true] {
                let label = format!("{route:?} stream={stream} answer={answer:?}");
                let body = request_body(route, "weather?", Effort::Off, stream, 2048);
                let state = super::scripted_answer_state(answer, &[]);
                let raw = post(state, route.path(), &body).await;
                let reply = normalize(route, stream, &raw);
                assert!(reply.calls.is_empty(), "{label}: {:?}", reply.calls);
                assert_eq!(reply.body, answer, "{label}");
                assert_no_tool_finish(&raw, &label);
            }
        }
    }
}

/// With real control ids the same reply shape still calls, on both paths.
#[tokio::test]
async fn a_reply_without_reasoning_still_parses_a_real_call() {
    let answer = real_call(REAL_BODY);
    for route in Route::ALL {
        for stream in [false, true] {
            let label = format!("{route:?} stream={stream}");
            let body = request_body(route, "weather?", Effort::Off, stream, 2048);
            let state = super::scripted_answer_state(&answer, &[]);
            let reply = normalize(route, stream, &post(state, route.path(), &body).await);
            let names: Vec<&str> = reply.calls.iter().map(|(n, _)| n.as_str()).collect();
            assert_eq!(names, ["get_weather"], "{label}: {reply:?}");
        }
    }
}

/// Other families' call grammars, spelled in a Qwen4 reply. With tool-call
/// provenance only the `<tool_call>` control id opens a call, so none of
/// these may become one on any route, streamed or not.
const OTHER_FAMILY_CALLS: &[&str] = &[
    r#"{"name": "get_weather", "arguments": {"city": "Seoul"}}"#,
    r#"Try [get_weather(city="Seoul")] now."#,
    r#"[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Seoul"}}]"#,
    r#"<|python_tag|>{"name": "get_weather", "parameters": {"city": "Seoul"}}"#,
    r#"<invoke name="get_weather"><parameter name="city">Seoul</parameter></invoke>"#,
    r#"<|tool_call_start|>[get_weather(city="Seoul")]<|tool_call_end|>"#,
    r#"<|tool_call>call:get_weather{city:<|"|>Seoul<|"|>}<tool_call|>"#,
    // A bare Qwen3-Coder block, which the stream filter otherwise treats as
    // a call (#3959): spelled outside a structural block, it is text.
    "Written out: <function=get_weather>\n<parameter=city>\nSeoul\n</parameter>\n</function> ends it.",
    "<function=get_weather>\n<parameter=city>\nSeoul",
    concat!(
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0",
        r#"<|tool_call_argument_begin|>{"city": "Seoul"}<|tool_call_end|>"#,
        "<|tool_calls_section_end|>"
    ),
];

#[tokio::test]
async fn other_family_call_grammars_stay_text_on_every_route() {
    for &answer in OTHER_FAMILY_CALLS {
        for route in Route::ALL {
            for stream in [false, true] {
                let label = format!("{route:?} stream={stream} answer={answer:?}");
                let (reply, raw) = reply(answer, route, stream, &[]).await;
                assert!(reply.calls.is_empty(), "{label}: {:?}", reply.calls);
                assert_eq!(reply.body, answer, "{label}");
                assert_no_tool_finish(&raw, &label);
            }
        }
    }
}

/// Spelled Harmony and Muse headers. They carry no call under Qwen4
/// provenance, and the stream filter's Harmony header scanner must treat a
/// spelled `<|channel|>` as the literal text it is, so the streamed body
/// equals the non-streamed one on every route (#3933 follow-up). A Muse
/// boundary header, ATEM and Inkling markup, and a Harmony header behind a
/// spelled `<|start|>assistant` are masked in the non-streamed parse and
/// skipped by the stream filter, so they agree too (#3951).
const OTHER_FAMILY_HEADERS: &[&str] = &[
    "Say <|channel|>final<|message|>hello<|end|> to them.",
    "<|channel|>commentary to=functions.get_weather<|constrain|>json<|message|>{\"city\": \"Seoul\"}<|call|>",
    "<|start|>assistant to=functions.get_weather<|message|>{\"city\": \"Seoul\"}<|eom|>",
    "to=functions.get_weather<|message|>{\"city\": \"Seoul\"}",
    "Use <atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Seoul</atem:parameter></atem:invoke> here.",
    "Say <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\": \"get_weather\", \"args\": {\"city\": \"Seoul\"}}<|end_message|> now.",
    "Say <|message_model|>hello<|end_message|> to them.",
    "<|start|>assistant<|channel|>final<|message|>Hello there.<|end|>",
];

#[tokio::test]
async fn other_family_headers_stream_the_same_body_as_the_final_parse() {
    let mut mismatches = Vec::new();
    for &answer in OTHER_FAMILY_HEADERS {
        for route in Route::ALL {
            let mut bodies = Vec::new();
            for stream in [false, true] {
                let label = format!("{route:?} stream={stream} answer={answer:?}");
                let (reply, raw) = reply(answer, route, stream, &[]).await;
                assert!(reply.calls.is_empty(), "{label}: {:?}", reply.calls);
                assert_no_tool_finish(&raw, &label);
                bodies.push(reply.body);
            }
            if bodies[0] != bodies[1] {
                mismatches.push(format!("{route:?} {answer:?}: {bodies:?}"));
            }
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}

/// Control-id `<tool_call>` / `</tool_call>` outside a call block, beside a
/// real call. The stream drops them, and so does the non-streamed body,
/// which keeps the prose around the call (#3951); a call opened after the
/// last one runs to the end of the reply on both paths.
#[tokio::test]
async fn control_wrapper_tags_outside_a_call_never_reach_the_body() {
    use super::{REAL_CLOSE, REAL_OPEN};
    let call = real_call(REAL_BODY);
    let cases = [
        (
            format!("A {call} after {REAL_CLOSE} tail"),
            "A  after  tail",
        ),
        (format!("A {REAL_CLOSE} B {call} C"), "A  B  C"),
        (
            format!("A {call} B {REAL_CLOSE}{REAL_CLOSE} C {REAL_OPEN} D"),
            "A  B  C",
        ),
    ];
    for (answer, want) in &cases {
        for route in Route::ALL {
            for stream in [false, true] {
                let label = format!("{route:?} stream={stream} answer={answer:?}");
                let (reply, _) = reply(answer, route, stream, &[]).await;
                assert_eq!(reply.body, *want, "{label}");
                assert_eq!(reply.calls.len(), 1, "{label}: {:?}", reply.calls);
            }
        }
    }
}
