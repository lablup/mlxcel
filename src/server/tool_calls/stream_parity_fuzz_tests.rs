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
//! streamer sends under each chunking, reconciled as the routes do, must
//! assemble those calls too (#4084).
//!
//! One call case is a known exception, next to the lone-close cut below: a
//! streamed call whose arguments never became one whole JSON value (another
//! family's markup cut it off) is an unfinished fragment. It is no call on
//! either path (`stream_commit`), but a Chat streaming client already holds
//! its partial delta, as before #4084; Responses closes the item
//! `incomplete`. Fragments are counted (`fragments`), not compared.
//!
//! One content case is excluded on purpose (`reply_content::final_reply`): a reply
//! whose prompt primed no thinking block, that holds no call block and has
//! a lone close marker (`r</think>A`, or another family's close such as
//! Gemma's `<channel|>`), keeps the final cut at that close (maintainer
//! decision 2026-12-15). Its content must still be the stream's content of
//! the same reply read as primed.

use super::*;
use crate::server::routes::{anthropic, chat, responses};
use crate::server::tool_calls::incremental::IncrementalToolCallStreamer;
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
const MIXED_REPLIES: usize = 1500;
const MAX_PIECES: usize = 16;

/// Both vocabularies together: the chunking divergences of #4084 need one
/// family's opener beside another's markers (`<function=nope><|eom_id|>`).
fn mixed_vocabulary() -> Vec<&'static str> {
    let mut all = VOCABULARY.to_vec();
    for piece in FAMILY_VOCABULARY {
        if !all.contains(piece) {
            all.push(piece);
        }
    }
    all
}

fn reply(rng: &mut Rng, vocabulary: &[&str], max_pieces: usize) -> String {
    let pieces = 1 + rng.below(max_pieces);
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

/// What a streaming client assembles from the incremental call deltas plus
/// the end-of-stream emission (`ChatToolCallStream::finish`,
/// `ResponsesToolCallStream`), and how many unfinished fragments it holds:
/// `Err` names a call the client holds that the final parse does not return,
/// or one whose streamed arguments are not a prefix of the final ones.
///
/// An unfinished fragment is a streamed call whose arguments never became
/// one whole JSON value (another family's markup cut it off, `{` of a
/// `<function=` block that never closed). It is not a call on either path
/// (`stream_commit`); Responses closes it `incomplete`. It is counted, not a
/// divergence.
fn streamed_calls(
    pieces: &[&str],
    tools: &[Tool],
    primed: bool,
) -> Result<(Vec<(String, String)>, usize), String> {
    let mut streamer = IncrementalToolCallStreamer::new(tools, None, primed);
    let mut accumulated = String::new();
    for piece in pieces {
        accumulated.push_str(piece);
        streamer.feed(piece);
    }
    let (parsed, origins) = parse_tool_calls_for_stream(&accumulated, Some(tools), primed);
    let mut parsed = parsed.tool_calls;
    let plan = streamer.plan_final_with_origins(&mut parsed, &origins, "fuzz");
    let unfinished = |sent: &str| serde_json::from_str::<serde::de::IgnoredAny>(sent).is_err();
    let mut fragments = 0;
    for &pos in &plan.orphans {
        let call = &streamer.calls()[pos];
        if unfinished(&call.sent) {
            fragments += 1;
            continue;
        }
        return Err(format!(
            "orphan: streamed {}({}) at index {} is not a final call",
            call.name, call.sent, call.index
        ));
    }
    let mut calls = Vec::new();
    for entry in &plan.calls {
        let call = &parsed[entry.parsed_index];
        if let Some(pos) = entry.streamed
            && entry.remainder.is_none()
        {
            return Err(format!(
                "arguments: streamed {}({}) but the final call has ({})",
                call.name,
                streamer.calls()[pos].sent,
                call.arguments
            ));
        }
        calls.push((call.name.clone(), call.arguments.clone()));
    }
    Ok((calls, fragments))
}

/// The divergences of one corpus: content (stream filter against the
/// non-streamed routes) and calls (streamed deltas, and the end-of-stream
/// parse, against the non-streamed calls).
#[derive(Default)]
struct Divergences {
    compared: usize,
    content: Vec<String>,
    excepted: Vec<String>,
    orphans: Vec<String>,
    arguments: Vec<String>,
    calls: Vec<String>,
    /// Unfinished streamed fragments, which are no call on either path.
    fragments: usize,
}

impl Divergences {
    fn first(&self) -> Option<&String> {
        [
            &self.content,
            &self.excepted,
            &self.orphans,
            &self.arguments,
            &self.calls,
        ]
        .into_iter()
        .find_map(|list| list.first())
    }

    fn summary(&self) -> String {
        format!(
            "compared={} content={} excepted={} orphans={} arguments={} calls={} fragments={}",
            self.compared,
            self.content.len(),
            self.excepted.len(),
            self.orphans.len(),
            self.arguments.len(),
            self.calls.len(),
            self.fragments
        )
    }
}

/// Every divergence of the corpus of `replies` replies of up to
/// `max_pieces` pieces drawn from `vocabulary` with `seed`.
fn divergences(vocabulary: &[&str], replies: usize, max_pieces: usize, seed: u64) -> Divergences {
    let tools = [tool("get_weather"), tool("get_time")];
    let mut rng = Rng(seed);
    let mut found = Divergences::default();
    for _ in 0..replies {
        let raw = reply(&mut rng, vocabulary, max_pieces);
        for (tools, primed) in [
            (Some(&tools[..]), false),
            (None, false),
            (Some(&tools[..]), true),
            (None, true),
        ] {
            let mode = format!("tools={} primed={primed}", tools.is_some());
            let chunkings = fuzz_chunkings(&raw, &mut rng);
            if let Some(tools) = tools {
                compare_calls(&raw, tools, primed, &chunkings, &mode, &mut found);
            }
            if keeps_the_lone_close_cut(&raw, tools, primed) {
                // The exception is itself a stream result: the content of
                // the same reply streamed as a primed one, when it applies.
                let as_stream = streamed_content(&[&raw], tools, false);
                let as_primed = streamed_content(&[&raw], tools, true);
                for content in final_contents(&raw, tools, false) {
                    if content != as_stream && content != as_primed {
                        found.excepted.push(format!(
                            "excepted reply {raw:?}: {content:?} is neither the stream's \
                             {as_stream:?} nor the primed stream's {as_primed:?}"
                        ));
                        break;
                    }
                }
                continue;
            }
            found.compared += 1;
            let finals = final_contents(&raw, tools, primed);
            for pieces in &chunkings {
                let stream = streamed_content(pieces, tools, primed);
                if let Some(route) = finals.iter().position(|content| *content != stream) {
                    found.content.push(format!(
                        "{mode} reply {raw:?}: stream {stream:?} != {} {:?} for chunking {pieces:?}",
                        ["chat", "responses", "anthropic"][route],
                        finals[route]
                    ));
                    break;
                }
            }
        }
    }
    found
}

/// The calls of `raw`: what each chunking's streamed deltas assemble, and
/// the stream route's end-of-stream parse, against the non-streamed parse.
fn compare_calls(
    raw: &str,
    tools: &[Tool],
    primed: bool,
    chunkings: &[Vec<&str>],
    mode: &str,
    found: &mut Divergences,
) {
    let (_, parsed) = chat::shape_tool_chat_reply(
        raw,
        Some(tools),
        primed,
        false,
        crate::server::ReasoningFormat::DeepSeek,
    );
    let finals: Vec<(String, String)> = parsed
        .tool_calls
        .iter()
        .map(|call| (call.name.clone(), call.arguments.clone()))
        .collect();
    let stream_calls = parse_tool_calls_for_stream(raw, Some(tools), primed)
        .0
        .tool_calls;
    if stream_calls != parsed.tool_calls {
        found
            .calls
            .push(format!("{mode} reply {raw:?}: end-of-stream calls differ"));
        return;
    }
    for pieces in chunkings {
        match streamed_calls(pieces, tools, primed) {
            Ok((calls, fragments)) if calls == finals => found.fragments += fragments,
            Ok((calls, _)) => {
                found.calls.push(format!(
                    "{mode} reply {raw:?}: streamed {calls:?} != final {finals:?} for chunking {pieces:?}"
                ));
                return;
            }
            Err(detail) => {
                let list = if detail.starts_with("orphan") {
                    &mut found.orphans
                } else {
                    &mut found.arguments
                };
                list.push(format!(
                    "{mode} reply {raw:?}: {detail} (final {finals:?}) for chunking {pieces:?}"
                ));
                return;
            }
        }
    }
}

#[test]
fn seeded_replies_give_the_same_content_and_calls_streamed_and_non_streamed() {
    let started = std::time::Instant::now();
    let mixed = mixed_vocabulary();
    for (corpus, vocabulary, replies) in [
        ("review", VOCABULARY, REPLIES),
        ("families", FAMILY_VOCABULARY, FAMILY_REPLIES),
        ("mixed", &mixed[..], MIXED_REPLIES),
    ] {
        let found = divergences(vocabulary, replies, MAX_PIECES, SEED);
        assert!(
            found.compared > replies * 3,
            "{corpus}: only {} cases compared",
            found.compared
        );
        assert!(
            found.first().is_none(),
            "{corpus}: {}; first: {}",
            found.summary(),
            found.first().map_or("", String::as_str)
        );
    }
    assert!(
        started.elapsed() < std::time::Duration::from_secs(60),
        "{:?}",
        started.elapsed()
    );
}

/// The wider probe behind the counts in #4084: more seeds, printed per
/// kind. `MLXCEL_FUZZ_SEEDS` sets the seed count (default 8).
#[test]
#[ignore = "probe: prints divergence counts, run with --ignored --nocapture"]
fn probe_divergence_counts() {
    let seeds: u64 = std::env::var("MLXCEL_FUZZ_SEEDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let mut total = Divergences::default();
    for seed in 0..seeds {
        let mixed = mixed_vocabulary();
        for vocabulary in [VOCABULARY, FAMILY_VOCABULARY, &mixed[..]] {
            let found = divergences(vocabulary, 500, MAX_PIECES, SEED + seed);
            total.compared += found.compared;
            total.content.extend(found.content);
            total.excepted.extend(found.excepted);
            total.orphans.extend(found.orphans);
            total.arguments.extend(found.arguments);
            total.calls.extend(found.calls);
            total.fragments += found.fragments;
        }
    }
    println!("PROBE {}", total.summary());
    for (kind, list) in [
        ("content", &total.content),
        ("excepted", &total.excepted),
        ("orphan", &total.orphans),
        ("arguments", &total.arguments),
        ("calls", &total.calls),
    ] {
        for line in list.iter().take(40) {
            println!("PROBE {kind}: {line}");
        }
    }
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
