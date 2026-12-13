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

//! The disaggregated router follows Qwen4 tool-call provenance (#3933): a
//! reply frame's token ids decide whether `<tool_call>` opens a call block,
//! and a frame without ids keeps text matching. The router serves text-only
//! chat, so a call block is removed from `content` rather than reported as a
//! tool call; a quoted call must stay in `content`.

use super::*;

const QUOTE: &str = r#"{"name": "get_weather", "arguments": {"city": "Seoul"}}"#;
const REAL_BODY: &str =
    "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n";

/// The `content` of the non-streamed and the streamed reply.
async fn contents(state: &Arc<RouterState>) -> [String; 2] {
    let reply = response_json(
        post_router_json_with_state(
            Arc::clone(state),
            "/v1/chat/completions",
            routed_chat_body(false),
        )
        .await,
    )
    .await;
    let plain = reply["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let chunks = sse_payloads(
        post_router_json_with_state(
            Arc::clone(state),
            "/v1/chat/completions",
            routed_chat_body(true),
        )
        .await,
    )
    .await;
    let streamed = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    [plain, streamed]
}

#[tokio::test]
async fn router_reply_keeps_spelled_tool_calls_as_text() {
    let auth = test_auth();
    let quoted = || format!("Quote: <tool_call>{QUOTE}</tool_call>");
    for (tokens, ids, expected) in [
        // Every piece is ordinary text: the quote stays content.
        (
            &["Quote: ", "<tool_call>", QUOTE, "</tool_call>"][..],
            [Some(&[42][..]), Some(&[43, 44, 45][..])],
            quoted(),
        ),
        // The control ids open and close a real call beside a quote.
        (
            &[
                "Quote: ",
                "<tool_call>",
                QUOTE,
                "</tool_call>",
                "<tool_call>",
                REAL_BODY,
                "</tool_call>",
            ][..],
            [
                Some(&[42][..]),
                Some(&[43, 44, 45, 248_058, 46, 248_059][..]),
            ],
            quoted(),
        ),
        // A continuation frame without ids keeps text matching.
        (
            &["Quote: ", "<tool_call>", QUOTE, "</tool_call>"][..],
            [Some(&[42][..]), None],
            "Quote:".to_string(),
        ),
    ] {
        let (prefill, prefill_addr) =
            spawn_fake_prefill(Arc::clone(&auth), tokens, None, ids).await;
        let config = ServerConfig {
            prefill_peers: vec![prefill_addr],
            ..ServerConfig::default()
        };
        let mut state =
            build_router_state_with_config(bind_authenticated(Arc::clone(&auth)).await, config)
                .expect("build router state");
        state.think_controls = crate::server::qwen4_output_markers::ThinkControls::for_model(
            true,
            &crate::tokenizer::ThinkingMarkers {
                think_start: Some("<think>".into()),
                think_end: Some("</think>".into()),
                think_start_tokens: Some(vec![248_068]),
                think_end_tokens: Some(vec![248_069]),
                ..Default::default()
            },
        )
        .map(|controls| controls.with_tool_call_ids(Some(248_058), Some(248_059)));
        let state = Arc::new(state);
        spawn_result_demux(Arc::clone(&state));

        for content in contents(&state).await {
            assert_eq!(content.trim(), expected, "{ids:?}");
        }
        prefill.shutdown().await.unwrap();
        state.transport.shutdown().await.unwrap();
    }
}
