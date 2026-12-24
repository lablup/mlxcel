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
//! decode step. Each peer has one queue and one send in progress, so its frames
//! keep their order and no peer waits for another.

use std::collections::{HashMap, VecDeque};
use std::future::poll_fn;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use anyhow::Result;
use mlxcel_core::cache::SequenceId;
use tokio::time::Instant;
use tokio::time::error::Elapsed;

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

/// What depends on the delivery of a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum After {
    Nothing,
    /// The grant ends if its peer cannot be told. Only a failure is reported.
    Grant(Ticket),
    /// The acknowledgement of an import, which is worth nothing after `until`.
    Import {
        ticket: Ticket,
        until: std::time::Instant,
    },
    /// A result frame of this row.
    Stream(SequenceId),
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
    message: TransportMessage,
}

type Send<'a> = Pin<Box<dyn Future<Output = Result<Result<()>, Elapsed>> + std::marker::Send + 'a>>;

struct Sending<'a> {
    after: After,
    size: usize,
    started: Instant,
    send: Send<'a>,
}

#[derive(Default)]
struct Queue<'a> {
    sending: Option<Sending<'a>>,
    waiting: VecDeque<Queued>,
    /// The size of `sending` and `waiting`.
    bytes: usize,
}

impl<'a> Queue<'a> {
    /// Send what can be sent without waiting. `false` once nothing is left.
    fn poll(
        &mut self,
        cx: &mut Context<'_>,
        transport: &'a dyn Transport,
        peer: &str,
        sent: &mut Vec<Sent>,
    ) -> bool {
        loop {
            let Some(current) = &mut self.sending else {
                let Some(next) = self.waiting.pop_front() else {
                    return false;
                };
                let started = Instant::now();
                let mut limit = started + REPLY_LIMIT;
                if let After::Import { until, .. } = next.after {
                    limit = limit.min(until.into());
                }
                let send = tokio::time::timeout_at(limit, transport.send(peer, next.message));
                self.sending = Some(Sending {
                    after: next.after,
                    size: next.size,
                    started,
                    send: Box::pin(send),
                });
                continue;
            };
            let Poll::Ready(result) = current.send.as_mut().poll(cx) else {
                return true;
            };
            let (after, started) = (current.after, current.started);
            self.bytes -= current.size;
            self.sending = None;
            let error = match result {
                Ok(Ok(())) => {
                    report(sent, peer, after, None);
                    continue;
                }
                Ok(Err(error)) => format!("{error:#}"),
                Err(_) => "reply deadline exceeded".to_owned(),
            };
            warn_undelivered(format_args!(
                "decode role: frame for {peer} not delivered: {error}"
            ));
            report(sent, peer, after, Some(&error));
            if started.elapsed() >= REPLY_LIMIT {
                // Do not spend as long on each of the others.
                self.fail(peer, &error, sent);
                return false;
            }
            // The rest of a stream makes no sense with a frame missing.
            if let After::Stream(_) = after {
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

fn report(sent: &mut Vec<Sent>, peer: &str, after: After, error: Option<&str>) {
    let matters = match after {
        After::Nothing => false,
        After::Grant(_) => error.is_some(),
        After::Import { .. } | After::Stream(_) => true,
    };
    if matters {
        sent.push(Sent {
            peer: peer.to_owned(),
            after,
            error: error.map(str::to_owned),
        });
    }
}

pub(super) struct Outbox<'a> {
    transport: &'a dyn Transport,
    /// The peers that something is queued for.
    queues: HashMap<String, Queue<'a>>,
    /// Not returned by [`Self::progress`] yet.
    sent: Vec<Sent>,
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

impl<'a> Outbox<'a> {
    pub fn new(transport: &'a dyn Transport) -> Self {
        Self {
            transport,
            queues: HashMap::new(),
            sent: Vec::new(),
        }
    }

    /// Queue `message` behind what `peer` is owed already. Nothing is sent
    /// before the next call of a method that waits.
    pub fn push(&mut self, peer: &str, after: After, message: Result<TransportMessage>) {
        let message = match message {
            Ok(message) => message,
            Err(error) => {
                warn_undelivered(format_args!(
                    "decode role: frame for {peer} not encoded: {error:#}"
                ));
                report(&mut self.sent, peer, after, Some(&format!("{error:#}")));
                return;
            }
        };
        let size = message.payload_size() + FRAME_OVERHEAD;
        let queue = self.queues.entry(peer.to_owned()).or_default();
        if queue.bytes + size > PEER_BYTES {
            warn_undelivered(format_args!("decode role: too much is queued for {peer}"));
            report(&mut self.sent, peer, after, Some("too much is queued"));
            return;
        }
        queue.bytes += size;
        queue.waiting.push_back(Queued {
            after,
            size,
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
    }

    fn bytes(&self) -> usize {
        self.queues.values().map(|queue| queue.bytes).sum()
    }

    fn poll(&mut self, cx: &mut Context<'_>) {
        let Self {
            transport,
            queues,
            sent,
        } = self;
        queues.retain(|peer, queue| queue.poll(cx, *transport, peer, sent));
    }

    /// Send what can be sent without waiting, and return how sends ended since
    /// the last call.
    pub async fn progress(&mut self) -> Vec<Sent> {
        poll_fn(|cx| {
            self.poll(cx);
            Poll::Ready(std::mem::take(&mut self.sent))
        })
        .await
    }

    /// Wait until [`Self::progress`] has something to return.
    pub async fn wait(&mut self) {
        poll_fn(|cx| {
            self.poll(cx);
            if self.sent.is_empty() {
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        })
        .await;
    }

    /// Deliver what is queued, for a role loop that ends. Bounded in time, and
    /// what is left then is dropped.
    pub async fn drain(&mut self) {
        let empty = poll_fn(|cx| {
            self.poll(cx);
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
