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

//! Tests for the plumbing shared by the single-stream decode loops, driven by
//! scripted engines over a tokenizer whose ids are bytes.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use super::*;
use crate::server::model_provider::GenerationResult;

struct Outcome {
    previews: Vec<String>,
    committed: String,
    result: GenerationResult,
}

/// Run `engine` as one request and collect what the client is sent.
fn serve(
    stops: &[&str],
    preview_interval: Option<usize>,
    cancelled: &AtomicBool,
    engine: impl FnOnce(&mut dyn FnMut(i32) -> bool, Option<Snapshots<'_>>) -> &'static str,
) -> Outcome {
    let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
    let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
    let (tx, rx) = mpsc::channel();
    serve_streaming_request(
        &StreamRequest {
            tokenizer: &tokenizer,
            engine_prompt: &ids("? "),
            max_new_tokens: 64,
            stop_sequences: &stops,
            preview_interval,
            response_tx: &tx,
            cancelled,
        },
        |on_token, snapshots| Ok(engine(on_token, snapshots)),
    );
    let (mut previews, mut committed, mut result) = (Vec::new(), String::new(), None);
    for event in rx.try_iter() {
        match event {
            GenerateEvent::Token(text, meta) if meta.diffusion_snapshot => previews.push(text),
            GenerateEvent::Token(text, _) => committed.push_str(&text),
            GenerateEvent::Done(done) => result = Some(done),
            _ => panic!("unexpected event"),
        }
    }
    Outcome {
        previews,
        committed,
        result: result.expect("the run is answered"),
    }
}

fn ids(text: &str) -> Vec<i32> {
    text.bytes().map(i32::from).collect()
}

/// Commit `text` token by token; returns how many the receiver took.
fn commit(on_token: &mut dyn FnMut(i32) -> bool, text: &str) -> usize {
    let all = ids(text);
    all.iter()
        .position(|&id| !on_token(id))
        .map_or(all.len(), |at| at + 1)
}

/// Only a run its cancellation flag cut short did not run to its end (#4307).
#[test]
fn a_run_reports_whether_its_cancel_cut_it_short() {
    for leaves_at in [None, Some(1)] {
        let cancelled = AtomicBool::new(false);
        let outcome = serve(&[], None, &cancelled, |on_token, _| {
            for (index, id) in ids("abc").into_iter().enumerate() {
                if leaves_at == Some(index) {
                    cancelled.store(true, Ordering::Relaxed);
                }
                if !on_token(id) {
                    break;
                }
            }
            "stop"
        });
        assert_eq!(outcome.result.ran_to_end, leaves_at.is_none());
        let want = if leaves_at.is_none() { "abc" } else { "ab" };
        assert_eq!(outcome.result.text, want);
        assert_eq!(outcome.committed, want);
        assert_eq!(outcome.result.prompt_tokens, 2);
    }
}

#[test]
fn a_stop_string_ends_the_run_inside_a_block() {
    let live = AtomicBool::new(false);
    let mut taken = 0;
    let outcome = serve(&["END"], None, &live, |on_token, _| {
        taken = commit(on_token, "one END two");
        "stop"
    });
    assert_eq!(taken, "one END".len(), "the engine is told to stop");
    assert_eq!(outcome.committed, "one ");
    assert_eq!(outcome.result.text, "one ");
    assert_eq!(outcome.result.finish_reason, "stop");
    assert!(matches!(&outcome.result.stop_kind, StopKind::Word(word) if word == "END"));

    // Text held as a possible stop string is released when it is not one.
    let outcome = serve(&["END"], None, &live, |on_token, _| {
        commit(on_token, "one EN");
        "length"
    });
    assert_eq!(outcome.committed, "one EN");
    assert_eq!(outcome.result.text, "one EN");
    assert_eq!(outcome.result.finish_reason, "length");
}

#[test]
fn previews_replace_text_skip_repeats_and_end_with_the_committed_text() {
    let live = AtomicBool::new(false);
    let outcome = serve(&["END"], Some(3), &live, |on_token, snapshots| {
        let (interval, show) = snapshots.expect("the request asked for previews");
        assert_eq!(interval.get(), 3);
        for text in ["draft", "draft", "final END x"] {
            assert!(show(&ids(text)));
        }
        // The first byte of a two-byte character is not shown as U+FFFD.
        let hello = 256;
        assert!(show(&[hello, 0xC3]));
        commit(on_token, "final END x");
        "stop"
    });
    assert_eq!(outcome.previews, ["draft", "final ", "Hello"]);
    assert_eq!(
        outcome.committed, "",
        "committed text is not streamed twice"
    );
    assert_eq!(outcome.result.text, "final ");
}

#[test]
fn a_preview_stream_without_a_preview_is_still_marked_as_one() {
    let live = AtomicBool::new(false);
    let outcome = serve(&[], Some(1), &live, |on_token, _| {
        commit(on_token, "ok");
        "stop"
    });
    assert_eq!(outcome.previews, [""]);
    assert_eq!(outcome.result.text, "ok");

    let plain = serve(&[], None, &live, |_, snapshots| {
        assert!(snapshots.is_none());
        "stop"
    });
    assert!(plain.previews.is_empty());
}
