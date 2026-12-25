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

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::future::poll_fn;
use std::ops::Bound;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use anyhow::Result;
use futures::FutureExt;
use mlxcel_core::cache::SequenceId;
use tokio::task::JoinHandle;
use tokio::time::error::Elapsed;
use tokio::time::{Instant, Sleep};

use super::role_shutdown::lost_stream;
use super::{REPLY_LIMIT, RequestKey, Ticket};
use crate::distributed::disaggregated::source::Source;
use crate::distributed::handshake_warn::{HandshakeWarnClass, handshake_warn_allowed};
use crate::distributed::pending_handshakes::source_share;
use crate::distributed::transport::{Transport, TransportMessage};

/// Bytes queued for one peer. A frame past that fails like an undeliverable one.
const PEER_BYTES: usize = 4 << 20;
/// Bytes queued for all peers, and the number of peers with a queue. One source
/// may take its [`source_share`] of each, and past that its own peer whose send
/// has been running longest loses its queue. Past a total, that is the peer whose
/// send has been running longest of all, if that is [`HANGING`] or more. If none
/// has, the source that holds the most makes way.
const TOTAL_BYTES: usize = 64 << 20;
const MAX_PEERS: usize = 256;
/// A send to a healthy peer takes milliseconds, so one this old hangs.
const HANGING: Duration = Duration::from_secs(1);
/// Charged for each frame on top of its payload.
const FRAME_OVERHEAD: usize = 256;
/// Upper bound on delivering what is left when a role loop ends.
const ANSWER_LIMIT: Duration = Duration::from_secs(5);

/// Frames sent to one peer in one poll, so that a long queue for a fast peer
/// does not hold up the role loop.
const FRAMES_PER_POLL: usize = 16;
/// Frames sent to all peers in one poll. The next poll starts with the peers
/// that this left out.
const TOTAL_PER_POLL: usize = 256;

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
    /// A result frame of this row, for this request.
    Stream(SequenceId, RequestKey),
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
    /// The send was started, so the peer may have the frame despite an `error`.
    pub begun: bool,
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

    /// The result, if the task has ended. Otherwise whoever polled it last still
    /// gets woken.
    fn result(&mut self) -> Option<Result<(), String>> {
        let Self::Task(task) = self else { return None };
        if !task.is_finished() {
            return None;
        }
        let ended = tokio::task::unconstrained(task).now_or_never()?;
        Some(ended.map_or_else(|error| Err(error.to_string()), outcome))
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
    source: Source,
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

impl Queue {
    fn new(peer: &str) -> Self {
        Self {
            source: Source::of(peer),
            sending: None,
            waiting: VecDeque::new(),
            bytes: 0,
            heard: Instant::now(),
            next_deadline: None,
        }
    }

    fn push(&mut self, frame: Queued) {
        self.bytes += frame.size;
        self.next_deadline = earliest(self.next_deadline, frame.deadline);
        self.waiting.push_back(frame);
    }

    /// Send what can be sent without waiting, and no more than `left` frames.
    /// `false` once nothing is left.
    fn poll(
        &mut self,
        cx: &mut Context<'_>,
        transport: &Arc<dyn Transport>,
        peer: &str,
        ended: &mut Ended,
        left: &mut usize,
    ) -> bool {
        let mut frames = 0;
        loop {
            let Some(current) = &mut self.sending else {
                self.expire(peer, ended);
                if self.waiting.is_empty() {
                    return false;
                }
                if frames == FRAMES_PER_POLL || *left == 0 {
                    cx.waker().wake_by_ref();
                    return true;
                }
                frames += 1;
                *left -= 1;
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
                self.expire(peer, ended);
                return true;
            };
            if !self.end_send(result, peer, ended) {
                return false;
            }
        }
    }

    /// Take the result of a send that has ended since the last poll. `false` if
    /// nothing is left.
    fn collect(&mut self, peer: &str, ended: &mut Ended) -> bool {
        let result = self.sending.as_mut();
        if let Some(result) = result.and_then(|sending| sending.send.result()) {
            self.end_send(result, peer, ended);
        }
        self.sending.is_some() || !self.waiting.is_empty()
    }

    /// The running send has ended. `false` if the queue ended with it.
    fn end_send(&mut self, result: Result<(), String>, peer: &str, ended: &mut Ended) -> bool {
        let Some(Sending { after, size, .. }) = self.sending.take() else {
            return true;
        };
        self.bytes -= size;
        let Err(error) = result else {
            self.heard = Instant::now();
            ended.report(peer, after, None, true);
            return true;
        };
        warn_undelivered(format_args!(
            "decode role: frame for {peer} not delivered: {error}"
        ));
        ended.report(peer, after, Some(&error), true);
        if self.heard.elapsed() >= REPLY_LIMIT {
            self.fail(peer, &error, ended);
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
        true
    }

    /// Give up the waiting frames whose deadline has passed.
    fn expire(&mut self, peer: &str, ended: &mut Ended) {
        let now = Instant::now();
        if self.next_deadline.is_none_or(|next| now < next) {
            return;
        }
        let mut next = None;
        let before = self.waiting.len();
        self.waiting.retain(|queued| {
            let late = queued.deadline.is_some_and(|deadline| deadline <= now);
            if late {
                self.bytes -= queued.size;
                ended.report(peer, queued.after, Some(LATE), false);
            } else {
                next = earliest(next, queued.deadline);
            }
            !late
        });
        self.next_deadline = next;
        // The deadline can be that of a frame that has left.
        if self.waiting.len() < before {
            warn_undelivered(format_args!(
                "decode role: answers for {peer} waited too long and were dropped"
            ));
        }
    }

    /// Give up everything that is queued.
    fn fail(&mut self, peer: &str, error: &str, ended: &mut Ended) {
        if let Some(sending) = self.sending.take() {
            ended.report(peer, sending.after, Some(error), true);
        }
        for queued in self.waiting.drain(..) {
            ended.report(peer, queued.after, Some(error), false);
        }
        self.bytes = 0;
    }
}

fn earliest(a: Option<Instant>, b: Option<Instant>) -> Option<Instant> {
    a.into_iter().chain(b).min()
}

/// How sends ended since the last [`Outbox::progress`].
#[derive(Default)]
struct Ended {
    sent: Vec<Sent>,
    /// The streams that lost a frame.
    lost: HashSet<(SequenceId, RequestKey)>,
}

impl Ended {
    fn report(&mut self, peer: &str, after: After, error: Option<&str>, begun: bool) {
        let matters = match after {
            After::Answer => false,
            After::Grant(_) => error.is_some(),
            After::Import { .. } | After::Result => true,
            // One failure per stream is enough, whatever was queued of it.
            After::Stream(id, request) => error.is_none() || self.lost.insert((id, request)),
        };
        if matters {
            self.sent.push(Sent {
                peer: peer.to_owned(),
                after,
                error: error.map(str::to_owned),
                begun,
            });
        }
    }

    fn take(&mut self) -> Vec<Sent> {
        self.lost.clear();
        std::mem::take(&mut self.sent)
    }
}

pub(super) struct Outbox {
    transport: Arc<dyn Transport>,
    /// The peers that something is queued for.
    queues: BTreeMap<String, Queue>,
    /// The peer that the next poll starts with.
    first: String,
    /// Not returned by [`Self::progress`] yet.
    ended: Ended,
    /// The router and key of each request that [`Self::cut_off`] ended.
    cut_off: HashSet<(String, RequestKey)>,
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
            queues: BTreeMap::new(),
            first: String::new(),
            ended: Ended::default(),
            cut_off: HashSet::new(),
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
                let error = format!("{error:#}");
                self.ended.report(peer, after, Some(&error), false);
                return false;
            }
        };
        let size = message.payload_size() + FRAME_OVERHEAD;
        let queue = self.queues.entry(peer.to_owned());
        let queue = queue.or_insert_with(|| Queue::new(peer));
        if queue.bytes + size > PEER_BYTES {
            warn_undelivered(format_args!("decode role: too much is queued for {peer}"));
            self.ended
                .report(peer, after, Some("too much is queued"), false);
            return false;
        }
        queue.push(Queued {
            after,
            size,
            deadline: after.deadline(),
            message,
        });
        if self.surplus().is_some() {
            // A send that has ended does not hang, and its queue may be empty.
            let ended = &mut self.ended;
            self.queues.retain(|peer, queue| queue.collect(peer, ended));
        }
        while let Some(surplus) = self.surplus() {
            if let Some(mut queue) = self.queues.remove(&surplus) {
                warn_undelivered(format_args!(
                    "decode role: too much is queued, giving up {surplus}"
                ));
                queue.fail(&surplus, "too much is queued", &mut self.ended);
            }
        }
        // The one that made way can be this one.
        self.queues.contains_key(peer)
    }

    /// Queue `end` for the router of a stream that the end of the role loop cuts
    /// off. If an earlier frame is lost, [`Self::drain`] queues no other end.
    pub fn cut_off(&mut self, router: &str, request: RequestKey, end: TransportMessage) {
        self.cut_off.insert((router.to_owned(), request));
        self.push(router, After::Result, Ok(end));
    }

    /// Whether a frame of the stream `after` was lost. The next
    /// [`Self::progress`] tells.
    pub fn is_lost(&self, after: After) -> bool {
        matches!(after, After::Stream(id, request) if self.ended.lost.contains(&(id, request)))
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

    /// The peer that has to make way for the others, if a limit is exceeded.
    /// `None` also if nothing of the source that holds the most hangs: the excess
    /// was then queued in this turn, which is bounded.
    fn surplus(&self) -> Option<String> {
        let (queues, bytes) = (self.queues.len(), self.bytes());
        if queues <= source_share(MAX_PEERS) && bytes <= source_share(TOTAL_BYTES) {
            return None;
        }
        let mut held: HashMap<&Source, [usize; 2]> = HashMap::new();
        for queue in self.queues.values() {
            let held = held.entry(&queue.source).or_default();
            *held = [held[0] + 1, held[1] + queue.bytes];
        }
        let limits = [(queues, MAX_PEERS), (bytes, TOTAL_BYTES)];
        for (i, (all, limit)) in limits.into_iter().enumerate() {
            let most = held.values().map(|held| held[i]).max()?;
            if all <= limit && most <= source_share(limit) {
                continue;
            }
            let sends = || {
                let queues = self.queues.iter();
                queues.filter_map(|(peer, queue)| Some((queue.sending.as_ref()?.started, peer)))
            };
            // Only its own peers can bring a source back to its share.
            let hanging = if most <= source_share(limit) {
                sends()
                    .min()
                    .filter(|(started, _)| started.elapsed() >= HANGING)
            } else {
                None
            };
            let largest = |peer: &String| held[&self.queues[peer].source][i] == most;
            let hanging = hanging.or_else(|| sends().filter(|(_, peer)| largest(peer)).min());
            if let Some((_, peer)) = hanging {
                return Some(peer.clone());
            }
        }
        None
    }

    fn poll(&mut self, cx: &mut Context<'_>) {
        let first = std::mem::take(&mut self.first);
        let mut left = TOTAL_PER_POLL;
        let (mut next, mut empty) = (None, Vec::new());
        let from = (Bound::Included(first.as_str()), Bound::Unbounded);
        let to = (Bound::Unbounded, Bound::Excluded(first.as_str()));
        for range in [from, to] {
            // With nothing left, the sends that run are still looked at.
            for (peer, queue) in self.queues.range_mut::<str, _>(range) {
                if left == 0 && next.is_none() {
                    next = Some(peer.clone());
                }
                if !queue.poll(cx, &self.transport, peer, &mut self.ended, &mut left) {
                    empty.push(peer.clone());
                }
            }
        }
        for peer in empty {
            self.queues.remove(&peer);
        }
        self.first = next.unwrap_or(first);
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
            Poll::Ready(self.ended.take())
        }))
        .await
    }

    /// Wait until [`Self::progress`] has something to return.
    pub async fn wait(&mut self) {
        tokio::task::unconstrained(poll_fn(|cx| {
            self.poll_waiting(cx);
            if self.ended.sent.is_empty() {
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        }))
        .await;
    }

    /// Deliver what is queued, for a role loop that ends. Bounded in time, and
    /// what is left then is dropped. The router of a stream that loses a frame
    /// still gets the end of the request, as in the loop.
    pub async fn drain(&mut self) {
        let empty = poll_fn(|cx| {
            loop {
                self.poll_waiting(cx);
                if self.ended.sent.is_empty() {
                    break;
                }
                for sent in self.ended.take() {
                    let (After::Stream(_, request), Some(_)) = (sent.after, sent.error) else {
                        continue;
                    };
                    let stream = (sent.peer, request);
                    if !self.cut_off.contains(&stream)
                        && let Some((router, end)) = lost_stream(request, stream.0)
                    {
                        self.push(&router, After::Result, Ok(end));
                    }
                }
            }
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
        self.ended.take();
    }
}

#[cfg(test)]
#[path = "role_outbox_tests.rs"]
mod tests;
