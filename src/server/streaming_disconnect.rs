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

//! Client-disconnect cancellation shared by every SSE surface (#4307).
//!
//! A failed send reports a disconnect only when there is something to send. A
//! speculative burst hands its tokens over when it ends, so a stream waiting
//! on one has no send to fail. [`DisconnectCancel`] therefore also watches the
//! response body: hyper drops it when the connection closes, and that drop
//! sets the request's cancellation token whether or not a send is in flight.

use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll};

use futures::Stream;

use super::stream_session::{ResumeTee, StreamSession};
use super::streaming::CancellationToken;

/// Sets a request's cancellation token when its client leaves while the
/// generation still runs.
///
/// Once [`generation_finished`](Self::generation_finished) returns, a client
/// that leaves cancels nothing. The state sits behind a lock, so a route that
/// reads the token after that call reads the last word on the disconnect.
///
/// Used by: the chat, completion, native completion, Responses and Messages
/// SSE channel constructors.
#[derive(Clone)]
pub(crate) struct DisconnectCancel {
    token: CancellationToken,
    state: Arc<Mutex<State>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// A client leaving cancels the generation.
    Armed,
    /// The client left, and that is what set the token.
    Fired,
    /// A client leaving cancels nothing.
    Finished,
}

impl DisconnectCancel {
    /// The guard of a stream nobody can resume.
    pub(crate) fn new(token: CancellationToken) -> Self {
        Self {
            token,
            state: Arc::new(Mutex::new(State::Armed)),
        }
    }

    /// The guard and the tee for a stream that may belong to a resumable
    /// session (#1444). With one, the token is the session's own and the guard
    /// never sets it: the generation keeps running into the session buffer,
    /// and only `DELETE /v1/stream` or a session replacement cancels it.
    pub(crate) fn for_session(
        session: Option<Arc<StreamSession>>,
    ) -> (Self, Option<Arc<ResumeTee>>) {
        let Some(session) = session else {
            return (Self::new(Arc::new(AtomicBool::new(false))), None);
        };
        let guard = Self::new(session.cancellation_token());
        *guard.lock() = State::Finished;
        (guard, Some(Arc::new(ResumeTee::new(session))))
    }

    /// The token the scheduler polls.
    pub(crate) fn token(&self) -> CancellationToken {
        self.token.clone()
    }

    /// The client left: a send failed or the response body was dropped.
    pub(crate) fn client_gone(&self) {
        let mut state = self.lock();
        // A token an explicit cancel already set is not the guard's to clear.
        if *state == State::Armed && !self.token.swap(true, Ordering::AcqRel) {
            *state = State::Fired;
        }
    }

    /// The generation call returned: a client leaving from here on has
    /// nothing left to cancel.
    ///
    /// `ran_to_end` is [`GenerationResult::ran_to_end`]. Tokens of a finished
    /// generation can still be on their way to the client, so one that leaves
    /// then sets the token too late to cancel anything. That set is undone:
    /// the request completed. An explicit cancel is left as it is.
    ///
    /// [`GenerationResult::ran_to_end`]: super::model_provider::GenerationResult::ran_to_end
    pub(crate) fn generation_finished(&self, ran_to_end: bool) {
        let mut state = self.lock();
        if *state == State::Fired && ran_to_end {
            self.token.store(false, Ordering::Release);
        }
        *state = State::Finished;
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `stream`, reporting [`client_gone`](Self::client_gone) when dropped.
    pub(crate) fn watch<S: Stream + Unpin>(&self, stream: S) -> WatchedStream<S> {
        WatchedStream {
            stream,
            guard: self.clone(),
        }
    }
}

/// The stream of [`DisconnectCancel::watch`].
pub(crate) struct WatchedStream<S> {
    stream: S,
    guard: DisconnectCancel,
}

impl<S: Stream + Unpin> Stream for WatchedStream<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<S::Item>> {
        Pin::new(&mut self.stream).poll_next(cx)
    }
}

impl<S> Drop for WatchedStream<S> {
    fn drop(&mut self) {
        self.guard.client_gone();
    }
}

#[cfg(test)]
#[path = "streaming_disconnect_tests.rs"]
mod tests;
