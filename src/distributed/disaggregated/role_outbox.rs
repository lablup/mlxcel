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

//! The frames a role loop owes other nodes, sent beside its decode steps (#4385).
//!
//! The decode role never waits for a send: a peer that cannot be reached would
//! hold up every active stream. It queues the frame here, calls
//! [`Outbox::progress`] on each turn, and learns there how the sends ended. A
//! send to a healthy peer usually completes within that call, before the next
//! decode step, and any other goes on as a task. Each peer has one queue and one
//! send in progress, so its frames keep their order and no peer waits for another.
//!
//! Two limits of [`REPLY_LIMIT`] apply. An answer is dropped that long after it
//! was queued, wherever it is in the queue. A peer loses its whole queue when
//! nothing was delivered to it for that long.

use std::collections::{HashMap, VecDeque};
use std::future::poll_fn;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use anyhow::Result;
use mlxcel_core::cache::SequenceId;
use tokio::task::JoinHandle;
use tokio::time::error::Elapsed;
use tokio::time::{Instant, Sleep};

use super::{REPLY_LIMIT, Ticket};
use crate::distributed::handshake_warn::{HandshakeWarnClass, handshake_warn_allowed};
use crate::distributed::transport::{Transport, TransportMessage};

/// Bytes queued for one peer. A frame past that fails like an undeliverable one.
const PEER_BYTES: usize = 4 << 20;
/// Bytes queued for all peers, and the number of peers with a queue. Past
/// either, the peer whose send has been running longest loses its queue. Sends
/// to a healthy peer take milliseconds, so that is one that hangs.
const TOTAL_BYTES: usize = 64 << 20;
const MAX_PEERS: usize = 256;
/// Charged for each frame on top of its payload.
const FRAME_OVERHEAD: usize = 256;
/// Upper bound on delivering what is left when a role loop ends.
const ANSWER_LIMIT: Duration = Duration::from_secs(5);

/// Frames sent to one peer in one poll, so that a long queue for a fast peer
/// does not hold up the role loop.
const FRAMES_PER_POLL: usize = 16;

/// What a frame is, and what depends on its delivery.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum After {
    /// An answer to another node of the cluster. Like the next two it is worth
    /// nothing after [`REPLY_LIMIT`] in the queue.
    Answer,
    /// The grant ends if its peer cannot be told. Only a failure is reported.
    Grant(Ticket),
    /// The acknowledgement of an import, which is also worth nothing after
    /// `until`.
    Import {
        ticket: Ticket,
        until: std::time::Instant,
    },
    /// The end of a request that has no row (any more).
    Result,
    /// A result frame of this row, for the request with this number.
    Stream(SequenceId, u64),
}

impl After {
    /// When a frame queued now has to be delivered. Results have no limit of
    /// their own: a slow router still needs every one.
    fn deadline(self) -> Option<Instant> {
        let limit = Instant::now() + REPLY_LIMIT;
        match self {
            Self::Answer | Self::Grant(_) => Some(limit),
            Self::Import { until, .. } => Some(limit.min(until.into())),
            Self::Result | Self::Stream(..) => None,
        }
    }

    fn is_result(self) -> bool {
        matches!(self, Self::Result | Self::Stream(..))
    }
}

/// How the send of a frame ended.
#[derive(Debug)]
pub(super) struct Sent {
    pub peer: String,
    pub after: After,
    pub error: Option<String>,
}

struct Queued {
    after: After,
    size: usize,
    deadline: Option<Instant>,
    message: TransportMessage,
}

struct Sending {
    after: After,
    size: usize,
    started: Instant,
    send: InFlight,
}

type Delivery = Result<Result<()>, Elapsed>;

/// A send that does not complete at once goes on as a task of its own. It takes
/// several steps to connect to a new peer, and polled from the role loop there
/// would be a decode step between any two of them.
enum InFlight {
    Here(Pin<Box<dyn Future<Output = Delivery> + Send>>),
    Task(JoinHandle<Delivery>),
}

impl InFlight {
    fn start(
        transport: Arc<dyn Transport>,
        peer: &str,
        message: TransportMessage,
        limit: Instant,
    ) -> Self {
        let peer = peer.to_owned();
        Self::Here(Box::pin(async move {
            tokio::time::timeout_at(limit, transport.send(&peer, message)).await
        }))
    }

    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), String>> {
        if let Self::Here(send) = self {
            if let Poll::Ready(sent) = send.as_mut().poll(cx) {
                return Poll::Ready(outcome(sent));
            }
            let send = std::mem::replace(send, Box::pin(std::future::pending()));
            *self = Self::Task(tokio::spawn(send));
        }
        let Self::Task(task) = self else {
            return Poll::Pending;
        };
        let ended = ready!(Pin::new(task).poll(cx));
        Poll::Ready(ended.map_or_else(|error| Err(error.to_string()), outcome))
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Self::Task(task) = self {
            task.abort();
        }
    }
}

fn outcome(sent: Delivery) -> Result<(), String> {
    match sent {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => Err(format!("{error:#}")),
        Err(_) => Err(LATE.to_owned()),
    }
}

const LATE: &str = "reply deadline exceeded";

struct Queue {
    sending: Option<Sending>,
    waiting: VecDeque<Queued>,
    /// The size of `sending` and `waiting`.
    bytes: usize,
    /// The last delivery, or when the queue was started. [`REPLY_LIMIT`] later
    /// the peer counts as lost, however many sends failed in between.
    heard: Instant,
    /// No frame in `waiting` has an earlier deadline.
    next_deadline: Option<Instant>,
}

impl Default for Queue {
    fn default() -> Self {
        Self {
            sending: None,
            waiting: VecDeque::new(),
            bytes: 0,
            heard: Instant::now(),
            next_deadline: None,
        }
    }
}

impl Queue {
    fn push(&mut self, frame: Queued) {
        self.bytes += frame.size;
        self.next_deadline = earliest(self.next_deadline, frame.deadline);
        self.waiting.push_back(frame);
    }

    /// Send what can be sent without waiting. `false` once nothing is left.
    fn poll(
        &mut self,
        cx: &mut Context<'_>,
        transport: &Arc<dyn Transport>,
        peer: &str,
        sent: &mut Vec<Sent>,
    ) -> bool {
        let mut frames = 0;
        loop {
            let Some(current) = &mut self.sending else {
                self.expire(peer, sent);
                if self.waiting.is_empty() {
                    return false;
                }
                if frames == FRAMES_PER_POLL {
                    cx.waker().wake_by_ref();
                    return true;
                }
                frames += 1;
                let Some(next) = self.waiting.pop_front() else {
                    return false;
                };
                let limit = self.heard + REPLY_LIMIT;
                let limit = next.deadline.map_or(limit, |deadline| limit.min(deadline));
                self.sending = Some(Sending {
                    after: next.after,
                    size: next.size,
                    started: Instant::now(),
                    send: InFlight::start(Arc::clone(transport), peer, next.message, limit),
                });
                continue;
            };
            let Poll::Ready(result) = current.send.poll(cx) else {
                self.expire(peer, sent);
                return true;
            };
            let after = current.after;
            self.bytes -= current.size;
            self.sending = None;
            let Err(error) = result else {
                self.heard = Instant::now();
                report(sent, peer, after, None);
                continue;
            };
            warn_undelivered(format_args!(
                "decode role: frame for {peer} not delivered: {error}"
            ));
            report(sent, peer, after, Some(&error));
            if self.heard.elapsed() >= REPLY_LIMIT {
                self.fail(peer, &error, sent);
                return false;
            }
            // The rest of a stream makes no sense with a frame missing.
            if let After::Stream(..) = after {
                self.waiting.retain(|queued| {
                    let other = queued.after != after;
                    if !other {
                        self.bytes -= queued.size;
                    }
                    other
                });
            }
        }
    }

    /// Give up the waiting frames whose deadline has passed.
    fn expire(&mut self, peer: &str, sent: &mut Vec<Sent>) {
        let now = Instant::now();
        if self.next_deadline.is_none_or(|next| now < next) {
            return;
        }
        let mut next = None;
        self.waiting.retain(|queued| {
            let late = queued.deadline.is_some_and(|deadline| deadline <= now);
            if late {
                self.bytes -= queued.size;
                report(sent, peer, queued.after, Some(LATE));
            } else {
                next = earliest(next, queued.deadline);
            }
            !late
        });
        self.next_deadline = next;
        warn_undelivered(format_args!(
            "decode role: answers for {peer} waited too long and were dropped"
        ));
    }

    /// Give up everything that is queued.
    fn fail(&mut self, peer: &str, error: &str, sent: &mut Vec<Sent>) {
        let current = self.sending.take().map(|sending| sending.after);
        let waiting = self.waiting.drain(..).map(|queued| queued.after);
        for after in current.into_iter().chain(waiting) {
            report(sent, peer, after, Some(error));
        }
        self.bytes = 0;
    }
}

fn earliest(a: Option<Instant>, b: Option<Instant>) -> Option<Instant> {
    a.into_iter().chain(b).min()
}

fn report(sent: &mut Vec<Sent>, peer: &str, after: After, error: Option<&str>) {
    let matters = match after {
        After::Answer => false,
        After::Grant(_) => error.is_some(),
        After::Import { .. } | After::Result => true,
        // One failure per stream is enough, whatever was queued of it.
        After::Stream(..) => error.is_none() || !is_lost(sent, after),
    };
    if matters {
        sent.push(Sent {
            peer: peer.to_owned(),
            after,
            error: error.map(str::to_owned),
        });
    }
}

fn is_lost(sent: &[Sent], after: After) -> bool {
    let mut sent = sent.iter();
    sent.any(|sent| sent.after == after && sent.error.is_some())
}

pub(super) struct Outbox {
    transport: Arc<dyn Transport>,
    /// The peers that something is queued for.
    queues: HashMap<String, Queue>,
    /// Not returned by [`Self::progress`] yet.
    sent: Vec<Sent>,
    /// Wakes a loop that waits at the next deadline of a queued frame.
    timer: Option<Pin<Box<Sleep>>>,
}

/// Report a failed delivery. A peer can cause one per frame, so the warnings
/// have a budget and the rest is logged at debug.
pub(super) fn warn_undelivered(what: std::fmt::Arguments<'_>) {
    if handshake_warn_allowed(HandshakeWarnClass::Undelivered) {
        tracing::warn!("{what}");
    } else {
        tracing::debug!("{what}");
    }
}

impl Outbox {
    pub fn new(transport: Arc<dyn Transport>) -> Self {
        Self {
            transport,
            queues: HashMap::new(),
            sent: Vec::new(),
            timer: None,
        }
    }

    /// Queue `message` behind what `peer` is owed already. Nothing is sent
    /// before the next call of a method that waits. `false` if the frame is lost
    /// already, which is reported like every other failure.
    pub fn push(&mut self, peer: &str, after: After, message: Result<TransportMessage>) -> bool {
        let message = match message {
            Ok(message) => message,
            Err(error) => {
                warn_undelivered(format_args!(
                    "decode role: frame for {peer} not encoded: {error:#}"
                ));
                report(&mut self.sent, peer, after, Some(&format!("{error:#}")));
                return false;
            }
        };
        let size = message.payload_size() + FRAME_OVERHEAD;
        let queue = self.queues.entry(peer.to_owned()).or_default();
        if queue.bytes + size > PEER_BYTES {
            warn_undelivered(format_args!("decode role: too much is queued for {peer}"));
            report(&mut self.sent, peer, after, Some("too much is queued"));
            return false;
        }
        queue.push(Queued {
            after,
            size,
            deadline: after.deadline(),
            message,
        });
        while self.queues.len() > MAX_PEERS || self.bytes() > TOTAL_BYTES {
            // Without any, everything was queued in this turn, which is bounded.
            let slowest = self.queues.iter();
            let slowest = slowest.filter_map(|(peer, queue)| {
                let started = queue.sending.as_ref()?.started;
                Some((started, peer.clone()))
            });
            let Some((_, slowest)) = slowest.min() else {
                break;
            };
            if let Some(mut queue) = self.queues.remove(&slowest) {
                warn_undelivered(format_args!(
                    "decode role: too much is queued, giving up {slowest}"
                ));
                queue.fail(&slowest, "too much is queued", &mut self.sent);
            }
        }
        // The one that made way can be this one.
        self.queues.contains_key(peer)
    }

    /// Whether a frame of the stream `after` was lost. The next
    /// [`Self::progress`] tells.
    pub fn is_lost(&self, after: After) -> bool {
        is_lost(&self.sent, after)
    }

    /// Whether a result frame has not been delivered or given up yet.
    pub fn has_results(&self) -> bool {
        self.queues.values().any(|queue| {
            let sending = queue.sending.iter().map(|sending| sending.after);
            let waiting = queue.waiting.iter().map(|queued| queued.after);
            sending.chain(waiting).any(After::is_result)
        })
    }

    fn bytes(&self) -> usize {
        self.queues.values().map(|queue| queue.bytes).sum()
    }

    fn poll(&mut self, cx: &mut Context<'_>) {
        let Self {
            transport,
            queues,
            sent,
            ..
        } = self;
        queues.retain(|peer, queue| queue.poll(cx, transport, peer, sent));
    }

    /// [`Self::poll`] for a caller that waits, and so has to be woken when a
    /// queued frame expires.
    fn poll_waiting(&mut self, cx: &mut Context<'_>) {
        self.poll(cx);
        let deadlines = self.queues.values().filter_map(|queue| queue.next_deadline);
        let Some(next) = deadlines.min() else { return };
        let timer = self
            .timer
            .get_or_insert_with(|| Box::pin(tokio::time::sleep_until(next)));
        if timer.deadline() != next {
            timer.as_mut().reset(next);
        }
        if timer.as_mut().poll(cx).is_ready() {
            cx.waker().wake_by_ref();
        }
    }

    /// Send what can be sent without waiting, and return how sends ended since
    /// the last call.
    pub async fn progress(&mut self) -> Vec<Sent> {
        // Many frames in one turn must not use up what the runtime lets the role
        // loop do before it has to yield: the next receive would look idle.
        tokio::task::unconstrained(poll_fn(|cx| {
            self.poll(cx);
            Poll::Ready(std::mem::take(&mut self.sent))
        }))
        .await
    }

    /// Wait until [`Self::progress`] has something to return.
    pub async fn wait(&mut self) {
        tokio::task::unconstrained(poll_fn(|cx| {
            self.poll_waiting(cx);
            if self.sent.is_empty() {
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        }))
        .await;
    }

    /// Deliver what is queued, for a role loop that ends. Bounded in time, and
    /// what is left then is dropped.
    pub async fn drain(&mut self) {
        let empty = poll_fn(|cx| {
            self.poll_waiting(cx);
            if self.queues.is_empty() {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        });
        if tokio::time::timeout(ANSWER_LIMIT, empty).await.is_err() {
            tracing::warn!("serving role: some answers were not delivered in time");
        }
        self.queues.clear();
        self.sent.clear();
    }
}

#[cfg(test)]
#[path = "role_outbox_tests.rs"]
mod tests;
