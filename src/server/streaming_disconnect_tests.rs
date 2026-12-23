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

//! When a client leaving sets the cancellation token, for every SSE channel
//! constructor (#4307).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::DisconnectCancel;
use crate::server::stream_session::{StreamSession, StreamSessionManager};
use crate::server::streaming::sse_channel_resumable;
use crate::server::streaming_anthropic::anthropic_sse_channel_resumable;
use crate::server::streaming_responses::responses_sse_channel_resumable;

type Finish = Box<dyn Fn(bool)>;

/// Every constructor's `(name, generation_finished, drop the stream, token)`.
fn channels(
    session: impl Fn() -> Option<Arc<StreamSession>>,
) -> Vec<(&'static str, Finish, Box<dyn FnOnce()>, Arc<AtomicBool>)> {
    let mut channels: Vec<(&'static str, Finish, Box<dyn FnOnce()>, Arc<AtomicBool>)> = Vec::new();
    let (sender, stream, token, _) = sse_channel_resumable(4, None, session());
    channels.push((
        "completions",
        Box::new(move |ran| sender.generation_finished(ran)),
        Box::new(move || drop(stream)),
        token,
    ));
    let (sender, stream, token, _) = responses_sse_channel_resumable(4, None, session());
    channels.push((
        "responses",
        Box::new(move |ran| sender.generation_finished(ran)),
        Box::new(move || drop(stream)),
        token,
    ));
    let (sender, stream, token, _) = anthropic_sse_channel_resumable(4, None, session());
    channels.push((
        "messages",
        Box::new(move |ran| sender.generation_finished(ran)),
        Box::new(move || drop(stream)),
        token,
    ));
    channels
}

#[test]
fn a_dropped_stream_sets_the_token_without_a_send() {
    for (name, _finish, close, token) in channels(|| None) {
        assert!(!token.load(Ordering::Acquire), "{name}");
        close();
        assert!(token.load(Ordering::Acquire), "{name}");
    }
}

#[test]
fn a_stream_dropped_after_the_generation_leaves_the_token_clear() {
    for ran_to_end in [true, false] {
        for (name, finish, close, token) in channels(|| None) {
            finish(ran_to_end);
            close();
            assert!(!token.load(Ordering::Acquire), "{name}");
        }
    }
}

/// The client left while the last tokens were on their way: the set came too
/// late to cancel a generation that ran to its end, and only that one.
#[test]
fn a_disconnect_that_cancelled_nothing_is_undone() {
    for ran_to_end in [true, false] {
        for (name, finish, close, token) in channels(|| None) {
            close();
            finish(ran_to_end);
            assert_eq!(token.load(Ordering::Acquire), !ran_to_end, "{name}");
        }
    }
}

#[test]
fn a_resumable_stream_never_sets_the_token() {
    let sessions = StreamSessionManager::new();
    let count = std::cell::Cell::new(0);
    let session = || {
        count.set(count.get() + 1);
        Some(sessions.create_or_replace(&format!("conversation-{}", count.get()), None))
    };
    for (name, finish, close, token) in channels(session) {
        close();
        assert!(!token.load(Ordering::Acquire), "{name}");
        // The session's own cancel is not the guard's to undo.
        token.store(true, Ordering::Release);
        finish(true);
        assert!(token.load(Ordering::Acquire), "{name}");
    }
}

/// An explicit cancel sharing the token outlives the client that left too.
#[test]
fn an_explicit_cancel_is_never_undone() {
    let token = Arc::new(AtomicBool::new(false));
    let guard = DisconnectCancel::new(token.clone());
    token.store(true, Ordering::Release);
    guard.client_gone();
    guard.generation_finished(true);
    assert!(token.load(Ordering::Acquire));
}
