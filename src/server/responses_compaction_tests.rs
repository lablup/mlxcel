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

//! Capsule, replay, selection and compaction-core tests (issue #2397),
//! against a model-free backend that counts one token per JSON byte.

use std::sync::Mutex;

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde_json::json;

use crate::server::responses_compaction::{
    CompactionBackend, CompactionError, CompactionLimits, MAX_SUMMARY_PASSES, SummaryPass,
    compact_history, decode_capsule, default_keep_tokens, encode_capsule, input_item_to_json,
    resolve_compaction, safe_boundaries, summary_message,
};
use crate::server::types::responses_request::{
    ResponseInputContent, ResponseInputItem, ResponseInputRole, ResponseToolOutput,
};

const LIMIT: usize = 1 << 20;

fn message(role: ResponseInputRole, text: &str) -> ResponseInputItem {
    ResponseInputItem::Message {
        role,
        content: ResponseInputContent::Text(text.to_string()),
        name: None,
    }
}

fn user(text: &str) -> ResponseInputItem {
    message(ResponseInputRole::User, text)
}

fn assistant(text: &str) -> ResponseInputItem {
    message(ResponseInputRole::Assistant, text)
}

fn system(text: &str) -> ResponseInputItem {
    message(ResponseInputRole::System, text)
}

fn call(id: &str) -> ResponseInputItem {
    ResponseInputItem::FunctionCall {
        namespace: None,
        call_id: id.to_string(),
        name: "lookup".to_string(),
        arguments: "{}".to_string(),
    }
}

fn output(id: &str) -> ResponseInputItem {
    ResponseInputItem::FunctionCallOutput {
        call_id: id.to_string(),
        output: ResponseToolOutput::Text(format!("result {id}")),
    }
}

fn texts(items: &[ResponseInputItem]) -> Vec<String> {
    items
        .iter()
        .map(|item| input_item_to_json(item).to_string())
        .collect()
}

fn capsule_item(summary: &str, retained: &[ResponseInputItem]) -> ResponseInputItem {
    ResponseInputItem::Compaction {
        encrypted_content: encode_capsule(summary, retained),
    }
}

#[test]
fn capsule_round_trips_summary_and_retained_items() {
    let retained = vec![user("latest"), call("c1"), output("c1"), assistant("done")];
    let encoded = encode_capsule("the summary", &retained);
    assert!(
        encoded
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
        "base64url without padding: {encoded}"
    );
    let decoded = decode_capsule(&encoded, LIMIT).expect("capsule decodes");
    assert_eq!(decoded.summary, "the summary");
    assert_eq!(texts(&decoded.retained), texts(&retained));
}

#[test]
fn corrupted_capsule_is_refused() {
    let encoded = encode_capsule("s", &[user("u")]);
    let corrupted = format!("{}!!", &encoded[..encoded.len() / 2]);
    assert!(decode_capsule(&corrupted, LIMIT).is_err());
    let not_json = URL_SAFE_NO_PAD.encode("not json");
    assert!(decode_capsule(&not_json, LIMIT).is_err());
}

#[test]
fn unknown_capsule_version_is_refused() {
    let v2 = URL_SAFE_NO_PAD.encode(json!({"v": 2, "summary": "s", "retained": []}).to_string());
    let err = decode_capsule(&v2, LIMIT).expect_err("v2 is refused");
    assert!(err.contains("version"), "{err}");
}

#[test]
fn capsule_above_the_body_limit_or_nesting_a_capsule_is_refused() {
    let encoded = encode_capsule("s", &[user("u")]);
    assert!(decode_capsule(&encoded, encoded.len() - 1).is_err());
    let nested = encode_capsule("outer", &[capsule_item("inner", &[])]);
    assert!(decode_capsule(&nested, LIMIT).is_err());
}

#[test]
fn replay_drops_history_before_the_newest_capsule_but_keeps_instructions() {
    let items = vec![
        system("sys"),
        user("old question"),
        capsule_item("first summary", &[user("first retained")]),
        assistant("between"),
        message(ResponseInputRole::Developer, "dev"),
        capsule_item("second summary", &[user("kept turn")]),
        user("new question"),
    ];
    let resolved = resolve_compaction(items).expect("capsule resolves");
    let rendered = texts(&resolved);
    assert_eq!(rendered.len(), 5, "{rendered:?}");
    assert!(rendered[0].contains("\"system\"") && rendered[0].contains("sys"));
    assert!(rendered[1].contains("\"developer\""));
    assert!(rendered[2].contains("\"assistant\"") && rendered[2].contains("second summary"));
    assert!(rendered[3].contains("kept turn"));
    assert!(rendered[4].contains("new question"));
    let joined = rendered.join("\n");
    for gone in ["old question", "first summary", "between"] {
        assert!(!joined.contains(gone), "{gone} survived replay");
    }
}

#[test]
fn replay_keeps_one_copy_of_a_resent_instruction() {
    // Chained history already carries the system message; the client resends
    // the compact output (which repeats it) plus a new turn.
    let items = vec![
        system("sys"),
        capsule_item("summary", &[user("kept")]),
        user("turn"),
        system("sys"),
        message(ResponseInputRole::Developer, "sys"),
        user("next"),
    ];
    let rendered = texts(&resolve_compaction(items).expect("capsule resolves"));
    let systems = rendered
        .iter()
        .filter(|item| item.contains("\"system\""))
        .count();
    assert_eq!(systems, 1, "{rendered:?}");
    assert!(rendered[0].contains("\"system\""), "first occurrence kept");
    assert!(
        rendered.iter().any(|item| item.contains("\"developer\"")),
        "a different role is not a duplicate"
    );
}

#[test]
fn replay_refuses_a_corrupted_capsule() {
    let items = vec![ResponseInputItem::Compaction {
        encrypted_content: "%%%".to_string(),
    }];
    assert!(resolve_compaction(items).is_err());
}

#[test]
fn compaction_item_parses_from_the_wire_form() {
    let item: ResponseInputItem = serde_json::from_value(json!({
        "type": "compaction",
        "id": "cmp_1",
        "encrypted_content": "abc",
    }))
    .expect("compaction input item parses");
    assert!(
        matches!(item, ResponseInputItem::Compaction { encrypted_content } if encrypted_content == "abc")
    );
}

#[test]
fn boundaries_never_separate_a_call_from_its_output() {
    // u0 a1 u2 c3(x) c4(y) o5(x) o6(y) a7 u8
    let conversation = vec![
        user("u0"),
        assistant("a1"),
        user("u2"),
        call("x"),
        call("y"),
        output("x"),
        output("y"),
        assistant("a7"),
        user("u8"),
    ];
    // Splits: before u2, after the group closes (7), before u8. Never 4..=6.
    assert_eq!(safe_boundaries(&conversation), vec![2, 7, 8]);
}

#[test]
fn an_unfinished_tool_group_stays_whole() {
    // Two parallel calls, only one output arrived: nothing after the group's
    // start can be split off.
    let conversation = vec![
        user("u0"),
        assistant("a1"),
        user("u2"),
        call("x"),
        call("y"),
        output("x"),
    ];
    assert_eq!(safe_boundaries(&conversation), vec![2]);
}

/// One token per JSON byte; the summary pass returns a scripted text.
struct FakeBackend {
    summary: String,
    /// Append the pass number to `summary`, so each pass's handoff differs.
    numbered: bool,
    /// Largest head, in tokens, one summary pass accepts.
    pass_room: usize,
    heads: Mutex<Vec<Vec<String>>>,
}

impl FakeBackend {
    fn new(summary: &str) -> Self {
        Self {
            summary: summary.to_string(),
            numbered: false,
            pass_room: usize::MAX,
            heads: Mutex::new(Vec::new()),
        }
    }

    /// Passes accept at most `pass_room` tokens; each handoff is numbered.
    fn with_pass_room(summary: &str, pass_room: usize) -> Self {
        Self {
            numbered: true,
            pass_room,
            ..Self::new(summary)
        }
    }

    fn heads(&self) -> Vec<Vec<String>> {
        self.heads.lock().expect("heads lock").clone()
    }
}

fn tokens(items: &[ResponseInputItem]) -> usize {
    texts(items).iter().map(String::len).sum()
}

impl CompactionBackend for FakeBackend {
    async fn count(&self, items: &[ResponseInputItem]) -> Result<usize, CompactionError> {
        Ok(tokens(items))
    }

    async fn summarize(&self, head: &[ResponseInputItem]) -> Result<SummaryPass, CompactionError> {
        let mut heads = self.heads.lock().expect("heads lock");
        heads.push(texts(head));
        let text = if self.numbered {
            format!("{}{}", self.summary, heads.len())
        } else {
            self.summary.clone()
        };
        Ok(SummaryPass {
            text,
            prompt_tokens: 10,
            completion_tokens: 3,
            cached_tokens: 1,
        })
    }

    async fn summary_fits(&self, head: &[ResponseInputItem]) -> Result<bool, CompactionError> {
        Ok(tokens(head) <= self.pass_room)
    }
}

fn long_history() -> Vec<ResponseInputItem> {
    let filler = "x".repeat(400);
    vec![
        system("be brief"),
        user(&format!("first question {filler}")),
        assistant(&format!("first answer {filler}")),
        user(&format!("second question {filler}")),
        call("c1"),
        output("c1"),
        assistant("second answer"),
        user("third question"),
    ]
}

#[tokio::test]
async fn compaction_keeps_instructions_and_the_latest_user_message() {
    let backend = FakeBackend::new("SUMMARY");
    let outcome = compact_history(
        &backend,
        long_history(),
        CompactionLimits {
            context_tokens: 100_000,
            keep_tokens: 64,
            multi_pass: false,
        },
    )
    .await
    .expect("compaction succeeds");
    let instructions = texts(&outcome.instructions);
    assert_eq!(instructions.len(), 1);
    assert!(instructions[0].contains("\"system\""), "{instructions:?}");
    let retained = texts(&outcome.retained);
    assert_eq!(retained.len(), 1, "{retained:?}");
    assert!(retained[0].contains("third question"));
    assert!(outcome.tokens_after < outcome.tokens_before);
    let heads = backend.heads.lock().expect("heads lock");
    assert_eq!(heads.len(), 1, "exactly one summary pass");
    assert!(
        heads[0][0].contains("\"system\""),
        "head keeps instructions"
    );
    assert!(heads[0].iter().any(|item| item.contains("first question")));
}

#[tokio::test]
async fn latest_user_message_is_retained_even_when_it_precedes_the_cut() {
    let filler = "y".repeat(400);
    let items = vec![
        user("old"),
        assistant(&filler),
        user("latest request"),
        call("c1"),
        output("c1"),
        assistant(&filler),
    ];
    let backend = FakeBackend::new("S");
    let outcome = compact_history(
        &backend,
        items,
        CompactionLimits {
            context_tokens: 100_000,
            keep_tokens: 1,
            multi_pass: false,
        },
    )
    .await
    .expect("compaction succeeds");
    // The newest boundary is after the tool group (5); the latest user turn
    // at 2 is carried in front of the retained tail.
    let retained = texts(&outcome.retained);
    assert_eq!(retained.len(), 2, "{retained:?}");
    assert!(retained[0].contains("latest request"));
    assert!(retained[1].contains(&filler));
}

#[tokio::test]
async fn larger_keep_tokens_retains_more_whole_turns() {
    let backend = FakeBackend::new("SUMMARY");
    let outcome = compact_history(
        &backend,
        long_history(),
        CompactionLimits {
            context_tokens: 100_000,
            keep_tokens: 900,
            multi_pass: false,
        },
    )
    .await
    .expect("compaction succeeds");
    let retained = texts(&outcome.retained);
    // From "second question" on: the call stays with its output.
    assert_eq!(retained.len(), 5, "{retained:?}");
    assert!(retained[0].contains("second question"));
}

#[tokio::test]
async fn a_summary_that_does_not_shorten_the_conversation_fails() {
    let backend = FakeBackend::new(&"z".repeat(10_000));
    let err = compact_history(
        &backend,
        long_history(),
        CompactionLimits {
            context_tokens: 100_000,
            keep_tokens: 64,
            multi_pass: false,
        },
    )
    .await
    .expect_err("a longer summary is refused");
    let response = err.into_error_response();
    assert_eq!(
        response.error.code.as_deref(),
        Some("context_length_exceeded")
    );
    assert_eq!(response.status, axum::http::StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn history_over_one_window_fails_before_summarizing_without_multi_pass() {
    let backend = FakeBackend::new("S");
    let err = compact_history(
        &backend,
        long_history(),
        CompactionLimits {
            context_tokens: 100,
            keep_tokens: 64,
            multi_pass: false,
        },
    )
    .await
    .expect_err("oversized history is refused");
    assert!(matches!(err, CompactionError::ContextLengthExceeded(_)));
    assert!(backend.heads.lock().expect("heads lock").is_empty());
}

#[tokio::test]
async fn nothing_to_compact_and_empty_summary_are_refused() {
    let backend = FakeBackend::new("S");
    let err = compact_history(
        &backend,
        vec![system("s"), user("only")],
        CompactionLimits {
            context_tokens: 100_000,
            keep_tokens: 64,
            multi_pass: false,
        },
    )
    .await
    .expect_err("single turn has nothing to compact");
    assert!(matches!(err, CompactionError::NoSplitPoint(_)));

    let empty = FakeBackend::new("   ");
    let err = compact_history(
        &empty,
        long_history(),
        CompactionLimits {
            context_tokens: 100_000,
            keep_tokens: 64,
            multi_pass: false,
        },
    )
    .await
    .expect_err("empty summary is refused");
    assert_eq!(
        err.into_error_response().status,
        axum::http::StatusCode::BAD_GATEWAY
    );
}

#[test]
fn default_keep_tokens_is_a_sixteenth_capped_at_8192() {
    assert_eq!(default_keep_tokens(4096), 256);
    assert_eq!(default_keep_tokens(262_144), 8192);
    assert_eq!(default_keep_tokens(8), 1);
}

#[test]
fn replay_deduplicates_resent_instructions_without_merging_roles() {
    let dev = message(ResponseInputRole::Developer, "policy");
    let input = vec![
        system("policy"),
        dev.clone(),
        user("old"),
        system("policy"),
        dev,
        system("different"),
        capsule_item("summary", &[user("latest")]),
    ];
    let replayed = resolve_compaction(input).unwrap();
    assert_eq!(
        texts(&replayed[..3]),
        texts(&[
            system("policy"),
            message(ResponseInputRole::Developer, "policy"),
            system("different")
        ])
    );
    assert_eq!(replayed.len(), 5);
}

// -- Multi-pass folding (issue #2523) --------------------------------------------

/// `turns` whole user/assistant turns of `size`-byte fillers, then the
/// latest user message.
fn turns_history(turns: usize, size: usize) -> Vec<ResponseInputItem> {
    let filler = "t".repeat(size);
    let mut items = vec![system("be brief")];
    for turn in 0..turns {
        items.push(user(&format!("question {turn} {filler}")));
        items.push(assistant(&format!("answer {turn} {filler}")));
    }
    items.push(user("latest question"));
    items
}

/// Room for exactly one filler turn per pass: the instructions, a carried
/// one-digit-numbered `summary` handoff and one turn fit, two turns do not.
fn one_turn_per_pass_room(size: usize, summary: &str) -> usize {
    let turn = turns_history(1, size);
    let handoff = summary_message(&format!("{summary}9")).expect("handoff");
    let one = tokens(&[turn[0].clone(), handoff, turn[1].clone(), turn[2].clone()]);
    let two = tokens(&turns_history(2, size)[..5]);
    assert!(
        one < two,
        "one turn and a handoff must be smaller than two turns"
    );
    one
}

fn multi_pass_limits(context_tokens: usize) -> CompactionLimits {
    CompactionLimits {
        context_tokens,
        keep_tokens: 1,
        multi_pass: true,
    }
}

#[tokio::test]
async fn history_over_one_window_folds_in_bounded_passes() {
    let size = 600;
    let room = one_turn_per_pass_room(size, "HANDOFF-");
    let items = turns_history(5, size);
    let context = room * 2;
    assert!(tokens(&items) > context, "the history is over one window");
    let backend = FakeBackend::with_pass_room("HANDOFF-", room);
    let outcome = compact_history(&backend, items, multi_pass_limits(context))
        .await
        .expect("multi-pass compaction succeeds");

    let heads = backend.heads();
    assert_eq!(heads.len(), 5, "one turn per pass");
    for (pass, head) in heads.iter().enumerate() {
        let length: usize = head.iter().map(String::len).sum();
        assert!(length <= room, "pass {pass} head is {length} > {room}");
        assert!(
            head[0].contains("\"system\""),
            "instructions lead every pass"
        );
        assert!(
            head.iter()
                .any(|item| item.contains(&format!("question {pass} "))),
            "pass {pass} reads turn {pass}: {head:?}"
        );
        if pass > 0 {
            // The previous handoff is carried, as an assistant message.
            assert!(head[1].contains("\"assistant\""), "{head:?}");
            assert!(head[1].contains(&format!("HANDOFF-{pass}")), "{head:?}");
        }
    }
    // The last handoff is the summary; usage covers every pass.
    assert_eq!(outcome.summary.text, "HANDOFF-5");
    assert_eq!(outcome.summary.prompt_tokens, 50);
    assert_eq!(outcome.summary.completion_tokens, 15);
    assert_eq!(outcome.summary.cached_tokens, 5);
    let retained = texts(&outcome.retained);
    assert_eq!(retained.len(), 1, "{retained:?}");
    assert!(retained[0].contains("latest question"));
    assert!(outcome.tokens_after < context, "the result fits the window");
}

#[tokio::test]
async fn a_head_that_fits_one_pass_is_summarized_once_with_multi_pass_on() {
    // Under the window: the one-pass path, the same as without multi-pass.
    let backend = FakeBackend::with_pass_room("S", usize::MAX);
    let outcome = compact_history(&backend, long_history(), multi_pass_limits(100_000))
        .await
        .expect("compaction succeeds");
    assert_eq!(backend.heads().len(), 1);
    assert_eq!(outcome.summary.text, "S1");
    assert_eq!(outcome.summary.prompt_tokens, 10);
}

#[tokio::test]
async fn exactly_the_pass_limit_succeeds_and_one_more_turn_fails() {
    let size = 300;
    let room = one_turn_per_pass_room(size, "H");
    let context = room * 2;

    let backend = FakeBackend::with_pass_room("H", room);
    let items = turns_history(MAX_SUMMARY_PASSES, size);
    assert!(tokens(&items) > context);
    compact_history(&backend, items, multi_pass_limits(context))
        .await
        .expect("eight passes are allowed");
    assert_eq!(backend.heads().len(), MAX_SUMMARY_PASSES);

    let backend = FakeBackend::with_pass_room("H", room);
    let err = compact_history(
        &backend,
        turns_history(MAX_SUMMARY_PASSES + 1, size),
        multi_pass_limits(context),
    )
    .await
    .expect_err("a ninth pass is refused");
    assert!(
        matches!(&err, CompactionError::ContextLengthExceeded(message) if message.contains("more than 8")),
        "{err:?}"
    );
    assert_eq!(
        backend.heads().len(),
        MAX_SUMMARY_PASSES,
        "stops at the bound"
    );
}

#[tokio::test]
async fn a_turn_too_long_for_any_pass_fails_without_summarizing() {
    let size = 300;
    let room = one_turn_per_pass_room(size, "H");
    let mut items = turns_history(3, size);
    // The oldest question alone is longer than a pass accepts.
    items[1] = user(&"q".repeat(room));
    let backend = FakeBackend::with_pass_room("H", room);
    let err = compact_history(&backend, items, multi_pass_limits(room * 2))
        .await
        .expect_err("an oversized older turn is refused");
    let response = err.into_error_response();
    assert_eq!(
        response.error.code.as_deref(),
        Some("context_length_exceeded")
    );
    assert!(backend.heads().is_empty(), "no pass ran");
}

#[tokio::test]
async fn a_history_beyond_what_the_pass_bound_can_fold_fails_before_any_work() {
    let size = 300;
    let room = one_turn_per_pass_room(size, "H");
    let context = room * 2;
    // Each turn is about half a window, so this is well over nine windows.
    let items = turns_history(4 * (MAX_SUMMARY_PASSES + 1), size);
    assert!(tokens(&items) > context * (MAX_SUMMARY_PASSES + 1));
    let backend = FakeBackend::with_pass_room("H", room);
    let err = compact_history(&backend, items, multi_pass_limits(context))
        .await
        .expect_err("a history no pass budget can fold is refused");
    assert!(
        matches!(&err, CompactionError::ContextLengthExceeded(message) if message.contains("can fold")),
        "{err:?}"
    );
    assert!(backend.heads().is_empty(), "no pass ran");
}

#[tokio::test]
async fn a_newest_turn_that_fills_the_window_fails_before_any_pass() {
    let size = 300;
    let room = one_turn_per_pass_room(size, "H");
    let context = room * 2;
    let mut items = turns_history(4, size);
    let latest = items.len() - 1;
    items[latest] = user(&"n".repeat(context));
    let backend = FakeBackend::with_pass_room("H", room);
    let err = compact_history(&backend, items, multi_pass_limits(context))
        .await
        .expect_err("an oversized newest turn is refused");
    assert!(
        matches!(&err, CompactionError::ContextLengthExceeded(message) if message.contains("newest turn")),
        "{err:?}"
    );
    assert!(backend.heads().is_empty(), "no pass ran");
}

#[tokio::test]
async fn a_pass_that_does_not_shorten_its_input_fails() {
    let size = 300;
    let room = one_turn_per_pass_room(size, "H");
    // A handoff longer than the turn it replaces.
    let backend = FakeBackend::with_pass_room(&"z".repeat(4 * size), room);
    let err = compact_history(
        &backend,
        turns_history(4, size),
        multi_pass_limits(room * 2),
    )
    .await
    .expect_err("a growing pass is refused");
    assert!(
        matches!(&err, CompactionError::ContextLengthExceeded(message) if message.contains("pass 1 did not shorten")),
        "{err:?}"
    );
    assert_eq!(backend.heads().len(), 1);
}

#[tokio::test]
async fn an_empty_pass_summary_is_a_summary_failure() {
    let size = 300;
    let room = one_turn_per_pass_room(size, "H");
    let backend = FakeBackend {
        numbered: false,
        ..FakeBackend::with_pass_room("  ", room)
    };
    let err = compact_history(
        &backend,
        turns_history(3, size),
        multi_pass_limits(room * 2),
    )
    .await
    .expect_err("an empty pass summary is refused");
    assert_eq!(
        err.into_error_response().status,
        axum::http::StatusCode::BAD_GATEWAY
    );
}

#[tokio::test]
async fn tool_groups_are_never_split_across_passes() {
    let size = 300;
    // Two parallel calls whose group fits a pass only whole: a pass either
    // reads the call and both outputs, or none of them.
    let filler = "g".repeat(size / 3);
    let mut items = turns_history(2, size);
    let latest = items.pop().expect("latest");
    items.push(user("run tools"));
    items.push(call("a"));
    items.push(call("b"));
    for id in ["a", "b"] {
        items.push(ResponseInputItem::FunctionCallOutput {
            call_id: id.to_string(),
            output: ResponseToolOutput::Text(format!("{id} {filler}")),
        });
    }
    items.push(latest);
    let room = one_turn_per_pass_room(size, "H");
    let backend = FakeBackend::with_pass_room("H", room);
    compact_history(&backend, items, multi_pass_limits(room * 2))
        .await
        .expect("multi-pass compaction succeeds");
    let heads = backend.heads();
    assert_eq!(heads.len(), 3, "two turns, then the tool group");
    for head in &heads {
        let calls = head
            .iter()
            .filter(|item| item.contains("\"type\":\"function_call\""))
            .count();
        let outputs = head
            .iter()
            .filter(|item| item.contains("\"type\":\"function_call_output\""))
            .count();
        assert_eq!(calls, outputs, "a pass split a tool group: {head:?}");
    }
    let last = &heads[2];
    assert!(
        last.iter().any(|item| item.contains("run tools")),
        "{last:?}"
    );
    assert_eq!(
        last.iter()
            .filter(|item| item.contains("\"type\":\"function_call_output\""))
            .count(),
        2
    );
}

#[tokio::test]
async fn a_history_under_the_window_too_long_for_one_pass_is_folded_too() {
    // Under the window, but the summary pass (prompt plus budget) does not
    // fit: folded in passes rather than refused by the pass's headroom test.
    let size = 300;
    let room = one_turn_per_pass_room(size, "H");
    let items = turns_history(3, size);
    let context = tokens(&items) + 1;
    let backend = FakeBackend::with_pass_room("H", room);
    let outcome = compact_history(&backend, items, multi_pass_limits(context))
        .await
        .expect("an under-window history folds");
    assert_eq!(backend.heads().len(), 3, "one turn per pass");
    assert_eq!(outcome.summary.text, "H3");
}

#[tokio::test]
async fn a_compacted_result_that_still_fills_the_window_fails() {
    // Every pass fits and shortens its input, and the instructions plus the
    // newest turn fit on their own, but adding the summary fills the window.
    let size = 300;
    let room = one_turn_per_pass_room(size, "HANDOFF-");
    let context = room * 2;
    let mut items = turns_history(3, size);
    let latest = items.len() - 1;
    let base = tokens(&[items[0].clone(), user("")]);
    items[latest] = user(&"n".repeat(context - 8 - base));
    let backend = FakeBackend::with_pass_room("HANDOFF-", room);
    let err = compact_history(&backend, items, multi_pass_limits(context))
        .await
        .expect_err("a result with no room for output is refused");
    assert!(
        matches!(&err, CompactionError::ContextLengthExceeded(message)
            if message.contains("compacted conversation")),
        "{err:?}"
    );
    assert_eq!(backend.heads().len(), 3, "every pass ran first");
}

#[tokio::test]
async fn a_later_pass_whose_handoff_and_turn_do_not_fit_names_the_handoff() {
    let size = 300;
    let room = one_turn_per_pass_room(size, "H");
    let mut items = turns_history(3, size);
    // Turn 1 fits a pass on its own, but not beside the first handoff.
    let handoff = tokens(&[summary_message("H1").expect("handoff")]);
    items[3] = user(&format!(
        "question 1 {}{}",
        "t".repeat(size),
        "e".repeat(handoff / 2)
    ));
    let mut alone = vec![items[0].clone()];
    alone.extend_from_slice(&items[3..5]);
    assert!(tokens(&alone) <= room, "turn 1 alone fits a pass");
    let backend = FakeBackend::with_pass_room("H", room);
    let err = compact_history(&backend, items, multi_pass_limits(room * 2))
        .await
        .expect_err("pass 2 cannot fit");
    assert!(
        matches!(&err, CompactionError::ContextLengthExceeded(message)
            if message.contains("previous pass's handoff plus the next turn")),
        "{err:?}"
    );
    assert_eq!(backend.heads().len(), 1, "only the first pass ran");
}
