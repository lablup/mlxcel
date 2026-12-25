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

//! The import of handed-off KV beside active streams (#4353).
//!
//! Hashing and parsing the payload needs no MLX state and runs on a blocking
//! thread. The role loop then writes the blocks in bounded steps, with a decode
//! step of the active streams after each. The grant stays reserved until every
//! block is in place, so whatever ends a grant also ends its import: the loop
//! calls [`Imports::settle`] on every turn, and that is the only place where a
//! running import is given up.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc;
use std::time::Instant;

use anyhow::Context;
use bytes::Bytes;
use mlxcel_core::cache::SequenceId;
use tokio::task::JoinHandle;

use super::native_handoff::{Import, Reservations};
use super::{
    After, BatchScheduler, Control, DecodeStream, Outbox, Phase, Sent, Ticket, answer,
    sampling_from_serializable, warn_refused,
};
use crate::distributed::disaggregated::handoff_impl::HandoffShape;
use crate::distributed::disaggregated::handoff_parts::discard;
use crate::distributed::disaggregated::source::Source;
use crate::server::batch::scheduler::handoff_import::{
    HandoffImport, HandoffRequest, ParsedHandoff,
};

/// The rows that produce tokens, with the stream each one feeds.
pub(super) type Streams = Vec<(SequenceId, DecodeStream)>;

/// The payloads that arrived whole and are not active yet. One is imported at a
/// time: see [`Imports::next`] for the order.
#[derive(Default)]
pub(super) struct Imports {
    /// In the order of arrival.
    queue: VecDeque<Waiting>,
    /// When each source had its last turn, if a waiting payload arrived before.
    turns: HashMap<Source, u64>,
    /// Counts the arrivals and the turns.
    events: u64,
    current: Option<Job>,
}

struct Waiting {
    arrival: u64,
    peer: String,
    import: Box<Import>,
}

struct Job {
    peer: String,
    ticket: Ticket,
    stream: DecodeStream,
    /// Keeps the payload until the import is over: see [`discard`].
    payload: Bytes,
    stage: Stage,
    started: Instant,
    steps: u32,
}

enum Stage {
    Parsing(JoinHandle<anyhow::Result<ParsedHandoff>>, HandoffRequest),
    /// The grant ended during the parse, which cannot be interrupted. Its bytes
    /// stay charged, and no other parse starts, until it is over.
    Abandoned(JoinHandle<anyhow::Result<ParsedHandoff>>),
    Writing(HandoffImport),
    /// Every block is in place, and the acknowledgement is on its way, until
    /// this instant at the latest. The row is not in the batch before it was
    /// delivered.
    Acknowledging(HandoffImport, Instant),
}

#[cfg(test)]
thread_local! {
    /// Runs on the parse thread before the next parse that this thread starts.
    pub(super) static BEFORE_PARSE: std::cell::Cell<Option<Box<dyn FnOnce() + Send>>> =
        const { std::cell::Cell::new(None) };
}

/// While a grant waits for its KV and nothing decodes, submits a small piece of
/// GPU work twice a second. macOS drops the GPU mapping of the KV pool after
/// about a second without any, and for a large pool the import would then spend
/// longer on the mapping than on its writes (#4374). This way the mapping comes
/// back during the transfer.
#[derive(Default)]
pub(super) struct Warm(
    /// The next submission.
    Option<tokio::time::Instant>,
);

const WARM_INTERVAL: std::time::Duration = std::time::Duration::from_millis(500);

impl Warm {
    /// Call `submit` if it is time to, and return when that is next. `None` when
    /// it is not `needed` now.
    pub fn next(&mut self, needed: bool, submit: impl FnOnce()) -> Option<tokio::time::Instant> {
        if !needed {
            self.0 = None;
            return None;
        }
        let now = tokio::time::Instant::now();
        match self.0 {
            Some(next) if now < next => {}
            _ => {
                submit();
                self.0 = Some(now + WARM_INTERVAL);
            }
        }
        self.0
    }
}

impl Job {
    fn abort(self, scheduler: &mut BatchScheduler) {
        match self.stage {
            Stage::Parsing(task, _) | Stage::Abandoned(task) => discard(task),
            Stage::Writing(import) | Stage::Acknowledging(import, _) => {
                scheduler.abort_handoff_import(import)
            }
        }
        discard(self.payload);
    }
}

impl Imports {
    pub fn push(&mut self, peer: String, import: Box<Import>) {
        self.events += 1;
        self.queue.push_back(Waiting {
            arrival: self.events,
            peer,
            import,
        });
    }

    /// Give up the imports whose grant has ended, for whatever reason, and start
    /// the next one. The peers of those grants are answered by whoever ended
    /// them.
    pub fn settle(
        &mut self,
        scheduler: &mut BatchScheduler,
        leases: &mut Reservations,
        shape: &HandoffShape,
    ) {
        let now = Instant::now();
        if let Some(mut job) = self.current.take_if(|job| match job.stage {
            Stage::Abandoned(_) => false,
            // After an expiry the router may have to be told, which depends on
            // the acknowledgement. Its send ends then too.
            Stage::Acknowledging(_, until) => {
                now < until && leases.import_deadline(job.ticket, now).is_none()
            }
            _ => !leases.is_reserved(job.ticket, now),
        }) {
            warn_refused(format_args!(
                "native handoff import of request {} given up: its grant ended",
                job.stream.request.request_id
            ));
            if let Stage::Parsing(task, _) = job.stage {
                job.stage = Stage::Abandoned(task);
                self.current = Some(job);
            } else {
                job.abort(scheduler);
            }
        }
        for waiting in std::mem::take(&mut self.queue) {
            if leases.is_reserved(waiting.import.ticket, now) {
                self.queue.push_back(waiting);
            } else {
                discard(waiting.import);
            }
        }
        if self.current.is_some() {
            return;
        }
        let Some(Waiting { peer, import, .. }) = self.next() else {
            return;
        };
        leases.parsing(&import);
        let meta = &import.header.meta;
        let (response_tx, rx) = mpsc::channel();
        let request = HandoffRequest {
            max_tokens: meta.max_tokens as usize,
            sampling: sampling_from_serializable(&meta.sampling),
            reasoning_budget: meta.sampling.reasoning_budget,
            thinking_enter_block_on_start: meta.sampling.thinking_enter_block_on_start,
            response_tx,
            feedback: import.header.feedback,
        };
        let (ticket, payload) = (import.ticket, import.data.clone());
        let grant = Some((peer.clone(), ticket));
        let stream = DecodeStream::new(meta.key(), meta.reply_to.clone(), rx, grant);
        let shape = shape.clone();
        #[cfg(test)]
        let before = BEFORE_PARSE.take();
        let task = tokio::task::spawn_blocking(move || {
            #[cfg(test)]
            before.into_iter().for_each(|before| before());
            import.verify()?;
            ParsedHandoff::parse(&import.data, &shape, Some(import.prompt))
        });
        self.current = Some(Job {
            peer,
            ticket,
            stream,
            payload,
            stage: Stage::Parsing(task, request),
            started: now,
            steps: 0,
        });
    }

    /// Take the payload that has waited longest since it arrived and since the last
    /// turn of its source. A peer that does not take its acknowledgements holds up
    /// each import for [`REPLY_LIMIT`](super::REPLY_LIMIT). A payload waits for at
    /// most two of another source: the one that is being imported when it arrives,
    /// and one that arrived before it. A source without a turn does not come first:
    /// many addresses could then delay a payload that arrived before theirs.
    fn next(&mut self) -> Option<Waiting> {
        let since = |waiting: &Waiting| {
            let turn = self.turns.get(&Source::of(&waiting.peer));
            turn.map_or(waiting.arrival, |turn| waiting.arrival.max(*turn))
        };
        let place = (0..self.queue.len()).min_by_key(|place| since(&self.queue[*place]))?;
        let next = self.queue.remove(place)?;
        self.events += 1;
        self.turns.insert(Source::of(&next.peer), self.events);
        // An earlier turn changes nothing for what is waiting or yet to arrive.
        let oldest = self.queue.front().map_or(u64::MAX, |first| first.arrival);
        self.turns.retain(|_, turn| *turn > oldest);
        Some(next)
    }

    /// End the imports of `peer` that have not begun: it does not listen, and
    /// each would hold up the others until its own acknowledgement fails.
    fn end_queued(&self, leases: &mut Reservations, outbox: &mut Outbox, peer: &str) {
        for waiting in self.queue.iter().filter(|waiting| waiting.peer == peer) {
            let error = anyhow::anyhow!("an earlier acknowledgement was not delivered");
            refuse(leases, outbox, peer, waiting.import.ticket, &error);
        }
    }

    /// The parsed payload of the current import, abandoned or not. Never ready
    /// without one.
    pub async fn parsed(&mut self) -> anyhow::Result<ParsedHandoff> {
        match self.current.as_mut().map(|job| &mut job.stage) {
            Some(Stage::Parsing(task, _) | Stage::Abandoned(task)) => {
                task.await.context("parse the handoff")?
            }
            _ => std::future::pending().await,
        }
    }

    /// Whether a block of the current import can be written now.
    pub fn is_writing(&self) -> bool {
        let stage = self.current.as_ref().map(|job| &job.stage);
        matches!(stage, Some(Stage::Writing(_)))
    }

    /// The grant whose import waits for the delivery of its acknowledgement.
    pub fn acknowledging(&self) -> Option<Ticket> {
        let job = self.current.as_ref()?;
        matches!(job.stage, Stage::Acknowledging(..)).then_some(job.ticket)
    }

    pub fn is_acknowledging(&self, ticket: Ticket) -> bool {
        self.acknowledging() == Some(ticket)
    }

    /// Undo the import that waits for its acknowledgement, and return the stream
    /// that it would have fed.
    pub fn abort_acknowledging(&mut self, scheduler: &mut BatchScheduler) -> Option<DecodeStream> {
        self.acknowledging()?;
        let job = self.current.take()?;
        if let Stage::Acknowledging(import, _) = job.stage {
            scheduler.abort_handoff_import(import);
        }
        Some(job.stream)
    }

    /// Drop everything, for a role loop that ends.
    pub fn clear(&mut self, scheduler: &mut BatchScheduler) {
        discard(std::mem::take(&mut self.queue));
        if let Some(job) = self.current.take() {
            job.abort(scheduler);
        }
    }

    /// Allocate the sequence of the payload [`Self::parsed`] returned.
    pub fn start(
        &mut self,
        scheduler: &mut BatchScheduler,
        leases: &mut Reservations,
        outbox: &mut Outbox,
        parsed: anyhow::Result<ParsedHandoff>,
    ) {
        let Some(mut job) = self.current.take() else {
            return;
        };
        leases.parsed();
        let Stage::Parsing(_, request) = job.stage else {
            // Abandoned: whoever ended the grant has answered.
            discard((parsed, job.payload));
            return;
        };
        match parsed.and_then(|parsed| scheduler.begin_handoff_import(parsed, request)) {
            Ok(import) => {
                job.stage = Stage::Writing(import);
                self.current = Some(job);
            }
            Err(error) => {
                discard(job.payload);
                refuse(leases, outbox, &job.peer, job.ticket, &error);
            }
        }
    }

    /// Write the next blocks of the current import, if one is that far. After
    /// the last one, queue its acknowledgement.
    pub fn advance(
        &mut self,
        scheduler: &mut BatchScheduler,
        leases: &mut Reservations,
        outbox: &mut Outbox,
    ) {
        let Some(Job {
            stage: Stage::Writing(import),
            ticket,
            steps,
            ..
        }) = &mut self.current
        else {
            return;
        };
        // The grant may have ended in this very turn.
        if !leases.is_reserved(*ticket, Instant::now()) {
            return;
        }
        *steps += 1;
        let step = scheduler.step_handoff_import(import);
        if matches!(step, Ok(false)) {
            return;
        }
        let Some(mut job) = self.current.take() else {
            return;
        };
        let Stage::Writing(import) = job.stage else {
            return;
        };
        let (peer, ticket) = (&job.peer, job.ticket);
        tracing::debug!(
            request_id = job.stream.request.request_id,
            steps = job.steps,
            elapsed = ?job.started.elapsed(),
            "native handoff import ended"
        );
        discard(std::mem::take(&mut job.payload));
        let now = Instant::now();
        let imported = step.and_then(|_| leases.imported(peer, ticket, now));
        match imported.map(|status| (status, leases.import_deadline(ticket, now))) {
            Ok((status, Some(until))) => {
                outbox.push(peer, After::Import { ticket, until }, status.encode());
                job.stage = Stage::Acknowledging(import, until);
                self.current = Some(job);
            }
            Ok((_, None)) => {
                scheduler.abort_handoff_import(import);
                leases.expire(now);
                answer(outbox, peer, Control::Reject(ticket.attempt));
            }
            Err(error) => {
                scheduler.abort_handoff_import(import);
                refuse(leases, outbox, peer, ticket, &error);
            }
        }
    }

    /// The send of the acknowledgement of `ticket` ended. If it was delivered,
    /// hand the row to the decode loop. Otherwise undo the import.
    pub fn acknowledged(
        &mut self,
        scheduler: &mut BatchScheduler,
        leases: &mut Reservations,
        streams: &mut Streams,
        outbox: &mut Outbox,
        ticket: Ticket,
        sent: &Sent,
    ) {
        if !self.is_acknowledging(ticket) {
            // Whoever ended the grant meanwhile undid the import.
            return;
        }
        let Some(job) = self.current.take() else {
            return;
        };
        let Stage::Acknowledging(import, _) = job.stage else {
            return;
        };
        let (peer, stream) = (&job.peer, job.stream);
        if sent.error.is_some() {
            self.end_queued(leases, outbox, peer);
        }
        let now = Instant::now();
        let active = sent.error.is_none()
            && matches!(
                leases.transition(peer, ticket, Phase::Active, now),
                Ok(true)
            );
        let row = if active {
            scheduler.finish_handoff_import(import)
        } else {
            scheduler.abort_handoff_import(import);
            Err(anyhow::anyhow!(
                "handoff expired during import acknowledgement"
            ))
        };
        let error = match row {
            Ok(id) => return streams.push((id, stream)),
            Err(error) => error,
        };
        // `Ok(false)`: the router or the prefill node cancelled it before.
        let ended = leases.transition(peer, ticket, Phase::Cancelled, now);
        leases.expire(now);
        if sent.begun && !matches!(ended, Ok(false)) {
            // P may have seen success. D owns the terminal error; never
            // strand the router.
            warn_refused(format_args!("native handoff import failed: {error:#}"));
            let terminal = stream.terminal(Some(format!("{error:#}")), None);
            outbox.push(&stream.reply_to, After::Result, terminal);
        }
    }
}

/// End the grant of `ticket` and tell its peer, unless the grant has ended
/// already: then whoever ended it tells the peer.
fn refuse(
    leases: &mut Reservations,
    outbox: &mut Outbox,
    peer: &str,
    ticket: Ticket,
    error: &anyhow::Error,
) {
    warn_refused(format_args!("native handoff import failed: {error:#}"));
    let ended = leases.transition(peer, ticket, Phase::Cancelled, Instant::now());
    if matches!(ended, Ok(true)) {
        answer(outbox, peer, Control::Reject(ticket.attempt));
    }
}
