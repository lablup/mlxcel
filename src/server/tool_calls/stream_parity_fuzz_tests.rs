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

//! Seeded differential fuzz of streamed against non-streamed replies (#4082).
//!
//! Replies are built from the markup the #4079 security review used: think
//! tags, `<tool_call>` wrappers, Hermes JSON, `<function=...>` blocks,
//! Functionary bodies, bare JSON, stray closers and whitespace. A second
//! corpus mixes in the other families' markup the filter owns (Gemma,
//! Harmony, Mistral, Llama 3, Granite, MiniMax, DSML, `<invoke name=`,
//! ATEM, Kimi K3, Inkling, the answer wrappers). Each reply goes
//! through the stream filter under several chunkings and through the three
//! non-streamed route shapings (chat, Responses, Anthropic), with and without
//! tools and with and without a primed thinking block. The content must be
//! the same everywhere, and the calls the stream route's end-of-stream parse
//! (`parse_tool_calls_for_stream` over the accumulated text) reports must be
//! the calls of the non-streamed parse. The call deltas the incremental
//! streamer sends while the reply streams are not compared here.
//!
//! One case is excluded on purpose (`reply_content::final_reply`): a reply
//! whose prompt primed no thinking block, that holds no call block and has
//! a lone close marker (`r</think>A`, or another family's close such as
//! Gemma's `<channel|>`), keeps the final cut at that close (maintainer
//! decision 2026-12-15). Its content must still be the stream's content of
//! the same reply read as primed.

use super::*;
use crate::server::routes::{anthropic, chat, responses};
use crate::server::tool_calls::thinking::cuts_at_lone_close;
use crate::server::tool_calls::{parse_tool_calls_for_stream, parse_tool_calls_with_context};

/// SplitMix64: a fixed, dependency-free sequence.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const VOCABULARY: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    r#"{"name": "get_time", "arguments": {}}"#,
    r#"{"name": "get_weather", "arguments": {"city": "P"}}"#,
    r#"{"name": "get_time", "arguments": {"tz": "</tool_call>"}}"#,
    r#"{"name": "nope", "arguments": {}}"#,
    r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#,
    "<function=get_time>",
    "<function=get_weather>",
    "<function=nope>",
    "<parameter=tz>",
    "</parameter>",
    "</function>",
    r#"{"tz": "UTC"}"#,
    "<function=get_time><parameter=tz>UTC</parameter></function>",
    r#"<function=get_time>{"tz": "UTC"}</function>"#,
    r#"{"a": 1}"#,
    "{}",
    "[1, 2]",
    "{",
    "}",
    "UTC",
    "a",
    "r",
    "A",
    "text",
    " ",
    "\n",
    "\n\n",
];

/// The other families' markup, mixed with the core of [`VOCABULARY`].
const FAMILY_VOCABULARY: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    r#"{"name": "get_time", "arguments": {}}"#,
    "<|tool_call>call:get_time{}<tool_call|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|channel>thought\n",
    "<channel|>",
    "<|turn>",
    "<turn|>",
    "[TOOL_CALLS]get_time[ARGS]{}",
    "[TOOL_CALLS]",
    r#"<|python_tag|>{"name": "get_time", "parameters": {}}"#,
    "<|python_tag|>",
    "<|eom_id|>",
    r#"<|tool_call|>[{"name": "get_time", "arguments": {}}]"#,
    "<|tool_call|>",
    "<response>",
    "</response>",
    "<answer>",
    "</answer>",
    "<|START_RESPONSE|>",
    "<|END_RESPONSE|>",
    "<|begin_of_box|>",
    "<\u{ff5c}DSML\u{ff5c}tool_calls>",
    "</\u{ff5c}DSML\u{ff5c}tool_calls>",
    "<minimax:tool_call>",
    "</minimax:tool_call>",
    r#"<invoke name="get_time"><parameter name="tz">UTC</parameter></invoke>"#,
    "<atem:function_calls>",
    "</atem:function_calls>",
    r#"<atem:invoke name="get_time">"#,
    "</atem:invoke>",
    "<|open|>tools<|sep|>",
    "<|close|>tools<|sep|>",
    "<|close|>message<|sep|>",
    "<|open|>response<|sep|>",
    "<|message_model|>",
    "<|content_text|>",
    "<|end_message|>",
    "<|content_thinking|>",
    "<|channel|>analysis<|message|>",
    "<|channel|>final<|message|>",
    "<|end|>",
    "<|start|>assistant",
    "<|return|>",
    "<function=get_time>",
    "</function>",
    "{}",
    "a",
    "A",
    " ",
    "\n",
];

const SEED: u64 = 0x4082;
const REPLIES: usize = 1500;
const FAMILY_REPLIES: usize = 1500;
const MAX_PIECES: usize = 8;

fn reply(rng: &mut Rng, vocabulary: &[&str]) -> String {
    let pieces = 1 + rng.below(MAX_PIECES);
    (0..pieces)
        .map(|_| vocabulary[rng.below(vocabulary.len())])
        .collect()
}

/// Whole, per character, two fixed widths, and one seeded two-piece split.
fn fuzz_chunkings<'a>(raw: &'a str, rng: &mut Rng) -> Vec<Vec<&'a str>> {
    let all = chunkings(raw);
    // `chunkings` lists whole, widths 1, 2, 3, 5, 7, then every split.
    let mut picked: Vec<Vec<&str>> = [0usize, 1, 3, 5]
        .iter()
        .filter_map(|&i| all.get(i).cloned())
        .collect();
    if all.len() > 6 {
        picked.push(all[6 + rng.below(all.len() - 6)].clone());
    }
    picked
}

fn streamed_content(pieces: &[&str], tools: Option<&[Tool]>, primed: bool) -> String {
    let mut filter = if primed {
        StreamFilter::new_primed_open_thinking()
    } else {
        StreamFilter::new()
    }
    .with_bare_function_calls(tools);
    let mut content = String::new();
    for piece in pieces {
        content.push_str(filter.feed(piece).content.as_deref().unwrap_or(""));
    }
    content.push_str(filter.flush().content.as_deref().unwrap_or(""));
    content
}

/// The chat, Responses and Anthropic non-streamed content of `raw`.
fn final_contents(raw: &str, tools: Option<&[Tool]>, primed: bool) -> [String; 3] {
    let format = crate::server::ReasoningFormat::DeepSeek;
    match tools {
        Some(tools) => {
            let (shaped, _) = chat::shape_tool_chat_reply(raw, Some(tools), primed, false, format);
            let parsed = parse_tool_calls_with_context(raw, Some(tools), primed);
            let (responses, _) =
                responses::split_tool_reply_reasoning(raw, Some(&parsed), primed, Some(tools));
            let (anthropic, _) =
                anthropic::split_tool_visible_reasoning(raw, Some(&parsed), primed, Some(tools));
            [shaped.content, responses, anthropic]
        }
        None => {
            let shaped = chat::shape_plain_chat_reply(raw, primed, false, format);
            let (responses, _) = responses::split_tool_reply_reasoning(raw, None, primed, None);
            let (anthropic, _) = anthropic::split_tool_visible_reasoning(raw, None, primed, None);
            [shaped.content, responses, anthropic]
        }
    }
}

/// The documented exception: a non-primed reply without a call block that
/// has a lone close of any thinking family, the replies `final_reply` cuts.
fn keeps_the_lone_close_cut(raw: &str, tools: Option<&[Tool]>, primed: bool) -> bool {
    !primed && cuts_at_lone_close(raw, tools)
}

/// Every divergence of the seeded corpus drawn from `vocabulary`, as
/// `(mode, reply, detail)`.
fn divergences(vocabulary: &[&str], replies: usize) -> (usize, Vec<String>) {
    let tools = [tool("get_weather"), tool("get_time")];
    let mut rng = Rng(SEED);
    let mut compared = 0;
    let mut found = Vec::new();
    for _ in 0..replies {
        let raw = reply(&mut rng, vocabulary);
        for (tools, primed) in [
            (Some(&tools[..]), false),
            (None, false),
            (Some(&tools[..]), true),
            (None, true),
        ] {
            if keeps_the_lone_close_cut(&raw, tools, primed) {
                // The exception is itself a stream result: the content of
                // the same reply streamed as a primed one, when it applies.
                let as_stream = streamed_content(&[&raw], tools, false);
                let as_primed = streamed_content(&[&raw], tools, true);
                for content in final_contents(&raw, tools, false) {
                    if content != as_stream && content != as_primed {
                        found.push(format!(
                            "excepted reply {raw:?}: {content:?} is neither the stream's \
                             {as_stream:?} nor the primed stream's {as_primed:?}"
                        ));
                    }
                }
                continue;
            }
            compared += 1;
            let mode = format!("tools={} primed={primed}", tools.is_some());
            let finals = final_contents(&raw, tools, primed);
            let mut diverged = None;
            for pieces in fuzz_chunkings(&raw, &mut rng) {
                let stream = streamed_content(&pieces, tools, primed);
                if let Some(route) = finals.iter().position(|content| *content != stream) {
                    diverged = Some(format!(
                        "{mode} reply {raw:?}: stream {stream:?} != {} {:?} for chunking {pieces:?}",
                        ["chat", "responses", "anthropic"][route],
                        finals[route]
                    ));
                    break;
                }
            }
            // The stream route's end-of-stream parse of the accumulated text.
            if diverged.is_none()
                && let Some(tools) = tools
            {
                let accumulated: String = chunkings(&raw)[1].concat();
                let stream_calls = parse_tool_calls_for_stream(&accumulated, Some(tools), primed)
                    .0
                    .tool_calls;
                let (_, parsed) = chat::shape_tool_chat_reply(
                    &raw,
                    Some(tools),
                    primed,
                    false,
                    crate::server::ReasoningFormat::DeepSeek,
                );
                if stream_calls != parsed.tool_calls {
                    diverged = Some(format!("{mode} reply {raw:?}: calls differ"));
                }
            }
            found.extend(diverged);
        }
    }
    (compared, found)
}

#[test]
fn seeded_replies_give_the_same_content_streamed_and_non_streamed() {
    let started = std::time::Instant::now();
    for (corpus, vocabulary, replies) in [
        ("review", VOCABULARY, REPLIES),
        ("families", FAMILY_VOCABULARY, FAMILY_REPLIES),
    ] {
        let (compared, found) = divergences(vocabulary, replies);
        assert!(
            compared > replies * 3,
            "{corpus}: only {compared} cases compared"
        );
        assert!(
            found.is_empty(),
            "{corpus}: {} of {compared} cases diverge; first: {}",
            found.len(),
            found[0]
        );
    }
    assert!(
        started.elapsed() < std::time::Duration::from_secs(20),
        "{:?}",
        started.elapsed()
    );
}

/// The exception itself: the stream keeps the text around a lone close, the
/// non-streamed routes cut the reply at it.
#[test]
fn the_lone_close_exception_is_the_only_excluded_case() {
    let tools = [tool("get_weather"), tool("get_time")];
    for tools in [Some(&tools[..]), None] {
        let raw = "r</think>A";
        assert!(keeps_the_lone_close_cut(raw, tools, false));
        assert_eq!(streamed_content(&[raw], tools, false), "rA");
        assert_eq!(final_contents(raw, tools, false), ["A", "A", "A"]);
        // Primed, or with a call block, the reply is not the exception.
        assert!(!keeps_the_lone_close_cut(raw, tools, true));
        assert!(!keeps_the_lone_close_cut(
            r#"r</think><tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#,
            tools,
            false
        ));
        // Another family's lone close is the same exception.
        let gemma = "r<channel|>A";
        assert!(keeps_the_lone_close_cut(gemma, tools, false));
        assert_eq!(streamed_content(&[gemma], tools, false), "rA");
        assert_eq!(final_contents(gemma, tools, false), ["A", "A", "A"]);
    }
}
