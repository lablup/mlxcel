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

//! An audio reply on its way from a worker thread to an HTTP client.
//!
//! [`AudioReply`] is the response body, [`ReplyProducer`] the worker's end.
//! Between them is a queue of small chunks. It holds at most
//! [`ReplyLimits::queue_bytes`]: when the client reads slower than the worker
//! writes, [`ReplyProducer::send`] waits, so a slow client pauses the worker
//! and never grows the queue. [`AudioReply::finished`] serves audio that is
//! complete already through the same queue, and gives its memory back chunk by
//! chunk.
//!
//! **Slow and stalled clients.** Waiting for a client must end at some point,
//! because the worker serves one request at a time and a finished reply takes
//! memory. hyper does not poll a body while the socket is blocked, so a timer
//! in the body would never fire. A task beside it does this: it gives the
//! reply up when data waits and the client takes none of it for
//! [`ReplyLimits::idle`], and when the client is slower than
//! [`ReplyLimits::bytes_per_second`] on average. Only time in which data
//! waited counts, so a slow model is never the client's fault. A reply of `n`
//! bytes is therefore gone after `grace + n / bytes_per_second` of waiting at
//! the latest.
//!
//! A worker that waits for a client also keeps other requests waiting. While
//! there are any, a client that has made audio wait for more than
//! [`ReplyLimits::grace`] longer than the audio it took plays is given up as
//! well, once the queue is full. See [`Pace`]. The client that takes the audio
//! as it plays is never cut off.
//!
//! **Errors.** While there is no audio for the client, the caller of
//! [`AudioReply::started`] gets the worker's error and can answer with a
//! status. After it the body ends with an error: hyper closes an HTTP/1.1
//! connection without the final chunk and resets an HTTP/2 stream. The reason
//! is in the log.
//!
//! hyper drops what it has taken and not yet written when a body fails. A
//! reply that still owes its client audio therefore fails only once hyper has
//! let go of every chunk, see [`Taken`]. The limits above hold for this wait
//! as well.
//!
//! Nothing here knows what the audio is, or what makes it.
//!
//! Used by: `POST /v1/audio/music`, streamed and whole

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use bytes::Bytes;
use http_body::{Body, Frame, SizeHint};
use tokio::time::Instant;

use crate::server::audio_model::AudioModelError;

/// What a raw PCM reply holds: interleaved signed 16-bit little-endian
/// samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcmFormat {
    pub sample_rate: u32,
    pub channels: u16,
}

impl PcmFormat {
    /// The speed of playback.
    fn bytes_per_second(self) -> u64 {
        (u64::from(self.sample_rate) * u64::from(self.channels) * 2).max(1)
    }
}

/// How much a reply may hold and how long it waits for its client.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReplyLimits {
    /// Most bytes in one chunk. Each is its own allocation.
    pub chunk_bytes: usize,
    /// Most bytes a worker may have waiting.
    pub queue_bytes: usize,
    /// Longest time in which a client takes nothing although data waits.
    pub idle: Duration,
    /// Slowest average a client may read at.
    pub bytes_per_second: u64,
    /// Waiting time that does not count towards the average. Also how far a
    /// client may be behind playback while other requests wait.
    pub grace: Duration,
}

/// 8 MiB are 43 s of 48 kHz stereo, and 64 KiB/s is a third of its playback
/// speed.
pub(crate) const REPLY_LIMITS: ReplyLimits = ReplyLimits {
    chunk_bytes: 64 << 10,
    queue_bytes: 8 << 20,
    idle: Duration::from_secs(30),
    bytes_per_second: 64 << 10,
    grace: Duration::from_secs(30),
};

/// How often a waiting worker looks at its flags. Everything else wakes it.
const FLAG_INTERVAL: Duration = Duration::from_millis(50);

/// How often to look at a reply while its worker owes audio. Whether others
/// wait is known only for the time of a look.
const PACE_INTERVAL: Duration = Duration::from_secs(1);

/// The end of a body whose audio is not complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the audio reply ended before it was complete")]
pub struct AudioReplyBroken;

enum End {
    Complete,
    /// The worker's error, until somebody has taken it.
    Broken(Option<AudioModelError>),
}

#[derive(Default)]
struct State {
    format: Option<PcmFormat>,
    chunks: VecDeque<Bytes>,
    queued: usize,
    taken: u64,
    end: Option<End>,
    /// [`AudioReply::started`] has promised the client audio.
    started: bool,
    /// Chunks that the transport has taken and still holds.
    held: usize,
    /// The reply is broken, but the audio before the error is to arrive.
    draining: bool,
    waker: Option<Waker>,
    /// Since when audio waits for the client, and how long it waited before.
    waiting_since: Option<Instant>,
    waited: Duration,
}

impl State {
    fn push(&mut self, chunk: Bytes) {
        self.waiting_since.get_or_insert_with(Instant::now);
        self.queued += chunk.len();
        self.chunks.push_back(chunk);
    }

    /// The next chunk, which the transport holds from now on.
    fn pop(&mut self) -> Option<Bytes> {
        let chunk = self.chunks.pop_front()?;
        self.held += 1;
        self.queued -= chunk.len();
        self.taken += chunk.len() as u64;
        self.settle();
        Some(chunk)
    }

    fn clear(&mut self) {
        self.chunks = VecDeque::new();
        self.queued = 0;
        self.draining = false;
        self.settle();
    }

    /// Whether audio waits for the client. What the transport holds counts
    /// only when the reply waits for it.
    fn waits(&self) -> bool {
        !self.chunks.is_empty() || (self.draining && self.held > 0)
    }

    /// Count the time since the last look, and start again if audio waits.
    fn settle(&mut self) {
        let now = Instant::now();
        if let Some(since) = self.waiting_since.take() {
            self.waited += now - since;
        }
        self.waiting_since = self.waits().then_some(now);
    }

    fn is_complete(&self) -> bool {
        self.chunks.is_empty() && matches!(self.end, Some(End::Complete))
    }

    fn break_off(&mut self, error: AudioModelError, reason: &str, discard: bool) {
        // Without a start the caller gets the error, and reports it.
        let starts = !discard && !self.chunks.is_empty();
        if self.started || starts || self.end.is_some() {
            let (sent, waiting) = (self.taken, self.queued);
            tracing::warn!(
                target: "mlxcel::audio",
                sent, waiting, discard, reason, "audio reply broken off"
            );
        }
        if discard {
            self.clear();
        } else {
            self.draining = true;
            self.settle();
        }
        self.end = Some(End::Broken(Some(error)));
    }
}

/// How far a client is behind somebody who plays the audio as it arrives,
/// summed up from one look at the reply to the next.
#[derive(Default)]
struct Pace {
    /// The totals of the last look.
    waited: Duration,
    taken: u64,
    /// In seconds. Less than zero when the client has read ahead.
    behind: f64,
}

impl Pace {
    /// Count what happened since the last look. While nobody else waits,
    /// falling behind harms nobody and only uses up what was read ahead. What
    /// was run up before stays, so it does not help a client that other
    /// requests come and go.
    fn look(&mut self, waited: Duration, taken: u64, format: PcmFormat, others_wait: bool) {
        let played = (taken - self.taken) as f64 / format.bytes_per_second() as f64;
        let behind = self.behind + waited.saturating_sub(self.waited).as_secs_f64() - played;
        self.behind = if others_wait {
            behind
        } else {
            behind.min(self.behind.max(0.0))
        };
        self.waited = waited;
        self.taken = taken;
    }
}

struct Shared {
    limits: ReplyLimits,
    state: Mutex<State>,
    /// Signalled when chunks leave the queue and when the reply ends.
    room: Condvar,
    /// Set when nobody waits for the audio any more.
    cancelled: Arc<AtomicBool>,
}

impl Shared {
    fn new(limits: ReplyLimits, state: State) -> Arc<Self> {
        Arc::new(Self {
            limits,
            state: Mutex::new(state),
            room: Condvar::new(),
            cancelled: Arc::default(),
        })
    }

    /// No code panics while it holds the lock half way through a change.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The worker is done, one way or the other. Only its first word counts,
    /// and none after the client's side gave up.
    fn end(&self, result: Result<(), AudioModelError>) {
        let mut state = self.lock();
        if state.end.is_some() {
            return;
        }
        match result {
            Ok(()) => state.end = Some(End::Complete),
            Err(error) => {
                // What waits is still good audio, except when the worker
                // exits: the server does not wait for a client then.
                let discard = matches!(error, AudioModelError::Cancelled);
                let reason = error.to_string();
                state.break_off(error, &reason, discard);
            }
        }
        self.wake(state);
    }

    /// Release `state`, then wake both sides. Whatever a waker runs may need the
    /// lock.
    fn wake(&self, mut state: MutexGuard<'_, State>) {
        let waker = state.waker.take();
        drop(state);
        self.room.notify_all();
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    /// Give the reply up if it took too long. Otherwise return when to look
    /// again, or `None` when it has ended and nothing waits. Audio that a
    /// failed worker left is watched like any other, until it is written.
    fn check(
        &self,
        deadline: Option<Instant>,
        others_wait: &impl Fn() -> bool,
        pace: &mut Pace,
    ) -> Option<Instant> {
        let limits = &self.limits;
        let playing = {
            let state = self.lock();
            state.format.is_some() && state.end.is_none()
        };
        // Asked without the lock: whoever drops a request from the queue holds
        // the queue's locks and then takes the one of that request's reply.
        let others_wait = playing && others_wait();
        let mut state = self.lock();
        let now = Instant::now();
        if state.end.is_some() && !state.waits() {
            return None;
        }
        // What the worker still owes; the client has its own limits.
        let deadline = deadline.filter(|_| state.end.is_none());
        let waiting = state.waiting_since.map_or(Duration::ZERO, |at| now - at);
        let allowed = limits.grace
            + Duration::from_secs_f64(state.taken as f64 / limits.bytes_per_second as f64);
        let idle = limits.idle.saturating_sub(waiting);
        let waited = state.waited + waiting;
        let slow = allowed.saturating_sub(waited);
        // A worker that is done waits for nobody.
        let works = state.end.is_none();
        if let Some(format) = state.format.filter(|_| works) {
            pace.look(waited, state.taken, format, others_wait);
        }
        // With room in the queue the worker is not held up.
        let full = state.queued + limits.chunk_bytes > limits.queue_bytes;
        let holds_up = works && others_wait && full && pace.behind > limits.grace.as_secs_f64();
        let (error, reason) = if deadline.is_some_and(|at| at <= now) {
            (AudioModelError::Timeout, "the request took too long")
        } else if idle.is_zero() {
            (AudioModelError::Cancelled, "the client stopped reading")
        } else if slow.is_zero() {
            (AudioModelError::Cancelled, "the client reads too slowly")
        } else if holds_up {
            let reason = "the client is behind playback and other requests wait";
            (AudioModelError::Cancelled, reason)
        } else {
            let wait = idle.min(slow);
            let next = now + if works { wait.min(PACE_INTERVAL) } else { wait };
            return Some(deadline.map_or(next, |at| at.min(next)));
        };
        self.cancelled.store(true, Ordering::Release);
        state.break_off(error, reason, true);
        self.wake(state);
        None
    }
}

/// A chunk that the transport has taken. It is dropped once its last byte is
/// written, because a transport that writes [`Bytes`] without copying them has
/// to keep them until then.
struct Taken {
    chunk: Bytes,
    shared: Arc<Shared>,
}

impl AsRef<[u8]> for Taken {
    fn as_ref(&self) -> &[u8] {
        &self.chunk
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        let mut state = self.shared.lock();
        state.held -= 1;
        if state.draining {
            state.settle();
            self.shared.wake(state);
        }
    }
}

/// The worker's end of an [`AudioReply`]. Dropping it before
/// [`Self::finish`] is a failure, never a clean end.
pub(crate) struct ReplyProducer {
    shared: Arc<Shared>,
    stopping: Arc<AtomicBool>,
}

impl ReplyProducer {
    /// Set when the client has gone, was too slow, or the time is up.
    pub(crate) fn cancelled(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shared.cancelled)
    }

    /// Say what the audio is, ahead of the first [`Self::send`]. The reply
    /// starts with the audio and not with this.
    pub(crate) fn start(&mut self, format: PcmFormat) {
        self.shared.lock().format.get_or_insert(format);
    }

    /// Queue `bytes`, waiting for room as long as it takes.
    ///
    /// # Errors
    ///
    /// [`AudioModelError::Cancelled`] once nobody wants the audio or the
    /// worker is asked to exit.
    pub(crate) fn send(&mut self, bytes: &[u8]) -> Result<(), AudioModelError> {
        let limits = &self.shared.limits;
        for piece in bytes.chunks(limits.chunk_bytes) {
            let chunk = Bytes::copy_from_slice(piece);
            let mut state = self.shared.lock();
            loop {
                if self.shared.cancelled.load(Ordering::Acquire)
                    || self.stopping.load(Ordering::Acquire)
                    || state.end.is_some()
                {
                    return Err(AudioModelError::Cancelled);
                }
                if state.queued == 0 || state.queued + chunk.len() <= limits.queue_bytes {
                    break;
                }
                state = self
                    .shared
                    .room
                    .wait_timeout(state, FLAG_INTERVAL)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
            state.push(chunk);
            self.shared.wake(state);
        }
        Ok(())
    }

    /// The audio is complete.
    pub(crate) fn finish(self) {
        self.shared.end(Ok(()));
    }

    /// There will be no more audio.
    pub(crate) fn fail(self, error: AudioModelError) {
        self.shared.end(Err(error));
    }
}

impl Drop for ReplyProducer {
    fn drop(&mut self) {
        let reason = "the worker stopped before the audio was complete".to_string();
        let error = AudioModelError::Inference(reason);
        self.shared.end(Err(error));
    }
}

/// An audio reply: await [`Self::started`], then use it as the response body.
/// Dropping it cancels the work behind it.
pub struct AudioReply {
    shared: Arc<Shared>,
    watch: tokio::task::AbortHandle,
    /// Every byte is in the queue already, so the length is known.
    whole: bool,
    on_complete: Option<Box<dyn FnOnce() + Send>>,
}

impl AudioReply {
    /// A reply that a worker fills, and the worker's end of it. `deadline`
    /// covers the worker up to [`ReplyProducer::finish`], without end when it
    /// is `None`; `stopping` is set when the worker is asked to exit.
    /// `others_wait` says whether another request waits for the worker. It is
    /// asked about once a second while audio is made, and may take locks.
    ///
    /// Call it within a Tokio runtime.
    pub(crate) fn pipe(
        limits: ReplyLimits,
        deadline: Option<Instant>,
        stopping: Arc<AtomicBool>,
        others_wait: impl Fn() -> bool + Send + Sync + 'static,
    ) -> (ReplyProducer, Self) {
        let shared = Shared::new(limits, State::default());
        let producer = ReplyProducer {
            shared: Arc::clone(&shared),
            stopping,
        };
        (producer, Self::over(shared, deadline, others_wait, false))
    }

    /// A reply whose audio is complete, in any encoding. The response gets a
    /// `content-length`.
    ///
    /// Call it within a Tokio runtime.
    #[must_use]
    pub fn finished(bytes: &[u8]) -> Self {
        Self::finished_within(REPLY_LIMITS, bytes)
    }

    fn finished_within(limits: ReplyLimits, bytes: &[u8]) -> Self {
        let mut state = State {
            end: Some(End::Complete),
            ..State::default()
        };
        for piece in bytes.chunks(limits.chunk_bytes) {
            state.push(Bytes::copy_from_slice(piece));
        }
        // No worker is left to wait for.
        Self::over(Shared::new(limits, state), None, || false, true)
    }

    fn over(
        shared: Arc<Shared>,
        deadline: Option<Instant>,
        others_wait: impl Fn() -> bool + Send + Sync + 'static,
        whole: bool,
    ) -> Self {
        let watched = Arc::clone(&shared);
        let watch = tokio::spawn(async move {
            let mut pace = Pace::default();
            while let Some(next) = watched.check(deadline, &others_wait, &mut pace) {
                tokio::time::sleep_until(next).await;
            }
        });
        Self {
            shared,
            watch: watch.abort_handle(),
            whole,
            on_complete: None,
        }
    }

    /// Wait for the first audio, and say what it is. Call it before the reply
    /// is used as a body.
    ///
    /// # Errors
    ///
    /// The reason when there is no audio for the client: the worker's error,
    /// or [`AudioModelError::Timeout`] when the deadline has passed. Audio
    /// that was discarded again counts as none.
    pub async fn started(&mut self) -> Result<PcmFormat, AudioModelError> {
        std::future::poll_fn(|cx| {
            let mut state = self.shared.lock();
            if let Some(format) = state.format.filter(|_| !state.chunks.is_empty()) {
                state.started = true;
                return Poll::Ready(Ok(format));
            }
            match &mut state.end {
                Some(End::Broken(error)) => {
                    Poll::Ready(Err(error.take().unwrap_or(AudioModelError::Cancelled)))
                }
                Some(End::Complete) => Poll::Ready(Err(AudioModelError::Inference(
                    "the worker made no audio".to_string(),
                ))),
                None => {
                    state.waker = Some(cx.waker().clone());
                    Poll::Pending
                }
            }
        })
        .await
    }

    /// Call `then` once the last byte of a complete reply was taken.
    #[must_use]
    pub fn on_complete(mut self, then: impl FnOnce() + Send + 'static) -> Self {
        self.on_complete = Some(Box::new(then));
        self
    }
}

impl Body for AudioReply {
    type Data = Bytes;
    type Error = AudioReplyBroken;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, AudioReplyBroken>>> {
        let this = self.get_mut();
        let mut state = this.shared.lock();
        let chunk = state.pop();
        let polled = match (&chunk, &state.end) {
            (Some(_), _) => Poll::Ready(chunk.map(|chunk| {
                let shared = Arc::clone(&this.shared);
                Ok(Frame::data(Bytes::from_owner(Taken { chunk, shared })))
            })),
            (None, Some(End::Complete)) => Poll::Ready(None),
            (None, Some(End::Broken(_))) if !state.waits() => {
                Poll::Ready(Some(Err(AudioReplyBroken)))
            }
            (None, _) => {
                state.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        };
        // hyper asks `is_end_stream` after the last chunk and polls no more.
        let complete = state.is_complete();
        drop(state);
        this.shared.room.notify_all();
        if complete && let Some(then) = this.on_complete.take() {
            then();
        }
        polled
    }

    /// False until `on_complete` has run: the worker may finish just after its
    /// last chunk was taken, and then only one more poll runs it.
    fn is_end_stream(&self) -> bool {
        self.on_complete.is_none() && self.shared.lock().is_complete()
    }

    fn size_hint(&self) -> SizeHint {
        let state = self.shared.lock();
        // A reply that was given up has an empty queue, not an empty body.
        if self.whole && matches!(state.end, Some(End::Complete)) {
            SizeHint::with_exact(state.queued as u64)
        } else {
            SizeHint::default()
        }
    }
}

impl Drop for AudioReply {
    fn drop(&mut self) {
        self.watch.abort();
        self.shared.cancelled.store(true, Ordering::Release);
        let mut state = self.shared.lock();
        state.clear();
        // Nobody is left to tell, so the worker's end is no news.
        state.end.get_or_insert(End::Broken(None));
        drop(state);
        self.shared.room.notify_all();
    }
}

#[cfg(test)]
#[path = "audio_reply_tests.rs"]
mod tests;
