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

use std::collections::VecDeque;
use std::sync::mpsc;
use std::time::Instant;

use anyhow::Context;
use bytes::Bytes;
use mlxcel_core::cache::SequenceId;
use tokio::task::JoinHandle;

use super::native_handoff::{Import, Reservations};
use super::{
    BatchScheduler, Control, DecodeStream, Phase, ServingCoordinator, Ticket,
    sampling_from_serializable,
};
use crate::distributed::disaggregated::handoff_impl::HandoffShape;
use crate::distributed::disaggregated::handoff_parts::discard;
use crate::server::batch::scheduler::handoff_import::{
    HandoffImport, HandoffRequest, ParsedHandoff,
};

/// The rows that produce tokens, with the stream each one feeds.
pub(super) type Streams = Vec<(SequenceId, DecodeStream)>;

/// The payloads that arrived whole and are not active yet. One is imported at a
/// time, in arrival order.
#[derive(Default)]
pub(super) struct Imports {
    queue: VecDeque<(String, Box<Import>)>,
    current: Option<Job>,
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
            Stage::Writing(import) => scheduler.abort_handoff_import(import),
        }
        discard(self.payload);
    }
}

impl Imports {
    pub fn push(&mut self, peer: String, import: Box<Import>) {
        self.queue.push_back((peer, import));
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
        if let Some(mut job) = self.current.take_if(|job| {
            !matches!(job.stage, Stage::Abandoned(_)) && !leases.is_reserved(job.ticket, now)
        }) {
            tracing::warn!(
                request_id = job.stream.request_id,
                "native handoff import given up: its grant ended"
            );
            if let Stage::Parsing(task, _) = job.stage {
                job.stage = Stage::Abandoned(task);
                self.current = Some(job);
            } else {
                job.abort(scheduler);
            }
        }
        for (peer, import) in std::mem::take(&mut self.queue) {
            if leases.is_reserved(import.ticket, now) {
                self.queue.push_back((peer, import));
            } else {
                discard(import);
            }
        }
        if self.current.is_some() {
            return;
        }
        let Some((peer, import)) = self.queue.pop_front() else {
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
        let stream = DecodeStream {
            request_id: meta.request_id,
            reply_to: meta.reply_to.clone(),
            rx,
            next_sequence: 1,
            grant: Some((peer.clone(), ticket)),
        };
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

    /// Drop everything, for a role loop that ends.
    pub fn clear(&mut self, scheduler: &mut BatchScheduler) {
        discard(std::mem::take(&mut self.queue));
        if let Some(job) = self.current.take() {
            job.abort(scheduler);
        }
    }
}

impl ServingCoordinator {
    /// Allocate the sequence of the payload [`Imports::parsed`] returned.
    pub(super) async fn start_import(
        &self,
        scheduler: &mut BatchScheduler,
        leases: &mut Reservations,
        imports: &mut Imports,
        parsed: anyhow::Result<ParsedHandoff>,
    ) {
        let Some(mut job) = imports.current.take() else {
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
                imports.current = Some(job);
            }
            Err(error) => {
                discard(job.payload);
                self.refuse_import(leases, &job.peer, job.ticket, &error)
                    .await;
            }
        }
    }

    /// Write the next blocks of the current import, if one is that far. After
    /// the last one, acknowledge the import and activate its row.
    pub(super) async fn advance_import(
        &self,
        scheduler: &mut BatchScheduler,
        leases: &mut Reservations,
        imports: &mut Imports,
        streams: &mut Streams,
    ) {
        let Some(Job {
            stage: Stage::Writing(import),
            ticket,
            steps,
            ..
        }) = &mut imports.current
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
        let Some(job) = imports.current.take() else {
            return;
        };
        let Stage::Writing(import) = job.stage else {
            return;
        };
        let (peer, ticket) = (job.peer, job.ticket);
        tracing::debug!(
            request_id = job.stream.request_id,
            steps = job.steps,
            elapsed = ?job.started.elapsed(),
            "native handoff import ended"
        );
        let row = match step {
            Ok(_) => scheduler.finish_handoff_import(import),
            Err(error) => {
                scheduler.abort_handoff_import(import);
                Err(error)
            }
        };
        discard(job.payload);
        let imported = row.and_then(|id| {
            let answer = leases.imported(&peer, ticket, Instant::now());
            if answer.is_err() {
                scheduler.cancel_handoff(id);
            }
            Ok((id, answer?))
        });
        match imported {
            Ok((id, answer)) => {
                self.activate(scheduler, leases, streams, (id, job.stream), answer)
                    .await;
            }
            Err(error) => self.refuse_import(leases, &peer, ticket, &error).await,
        }
    }

    /// End the grant of `ticket` and tell its peer, unless the grant has ended
    /// already: then whoever ended it tells the peer.
    async fn refuse_import(
        &self,
        leases: &mut Reservations,
        peer: &str,
        ticket: Ticket,
        error: &anyhow::Error,
    ) {
        tracing::warn!("native handoff import failed: {error:#}");
        let ended = leases.transition(peer, ticket, Phase::Cancelled, Instant::now());
        if matches!(ended, Ok(true)) {
            self.native_reply(peer, Control::Reject(ticket.attempt))
                .await;
        }
    }

    /// Send the import acknowledgement `answer` and hand the row to the decode
    /// loop. The row is not stepped before its acknowledgement is committed: no
    /// decode step or other control can run in between.
    async fn activate(
        &self,
        scheduler: &mut BatchScheduler,
        leases: &mut Reservations,
        streams: &mut Streams,
        (id, stream): (SequenceId, DecodeStream),
        answer: Control,
    ) {
        let Some((peer, ticket)) = stream.grant.clone() else {
            return;
        };
        let now = Instant::now();
        let Some(until) = leases.import_deadline(ticket, now) else {
            scheduler.cancel_handoff(id);
            leases.expire(now);
            self.native_reply(&peer, Control::Reject(ticket.attempt))
                .await;
            return;
        };
        let sent = tokio::time::timeout_at(until.into(), self.native_reply(&peer, answer)).await;
        let now = Instant::now();
        let acknowledged = matches!(sent, Ok(true));
        if acknowledged
            && matches!(
                leases.transition(&peer, ticket, Phase::Active, now),
                Ok(true)
            )
        {
            streams.push((id, stream));
            return;
        }
        scheduler.cancel_handoff(id);
        let _ = leases.transition(&peer, ticket, Phase::Cancelled, now);
        leases.expire(now);
        if acknowledged {
            // P has already seen success (or may see it). D owns the terminal
            // error; never strand the router on expiry.
            let error = "handoff expired during import acknowledgement".to_owned();
            if let Err(e) = stream.finish(&*self.transport, Some(error), None).await {
                tracing::warn!("native handoff: status send failed: {e}");
            }
        }
    }
}
