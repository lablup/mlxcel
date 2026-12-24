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

//! How the networked role loops stop (#4263).
//!
//! A role loop used to end only when its transport closed, which nothing does
//! on shutdown. [`RoleShutdown`] tells it when to stop and how long it may keep
//! working on what it has started. This module also answers the work a
//! stopping node will not do, so the peer that sent it fails the request at
//! once instead of waiting for its own timeout.

use std::time::Duration;

use tokio_util::sync::CancellationToken;

use super::{
    After, Control, DecodeMetaFrame, Outbox, PrefillRequestFrame, ResultFrame, ResultPhase,
    ServingCoordinator, TransportMessage, control_parts, native_handoff,
};

/// The transport counts as drained after this long without a frame. A frame
/// already in the socket reaches the inbound queue within it.
const SWEEP_QUIET: Duration = Duration::from_millis(50);
/// Upper bounds on collecting the frames a peer keeps sending after the stop.
const SWEEP_LIMIT: Duration = Duration::from_secs(1);
const SWEEP_FRAMES: usize = 1024;

/// When a networked role loop stops, and how long it may keep working after
/// that: a decode node on its active streams, a prefill node on the prompt it is
/// computing.
#[derive(Debug, Clone, Default)]
pub(crate) struct RoleShutdown {
    pub(crate) stop: CancellationToken,
    /// Zero ends that work at once. It does not cover the handoff of a finished
    /// prompt, which has its own bounds.
    pub(crate) drain: Duration,
}

/// One frame a stopping node owes a peer.
pub(super) type Answer = (String, TransportMessage);

fn error_result(
    request_id: u64,
    reply_to: String,
    phase: ResultPhase,
    error: &str,
) -> Option<Answer> {
    let result = ResultFrame {
        request_id,
        phase,
        tokens: Vec::new(),
        token_ids: Vec::new(),
        start_sequence: 0,
        done: true,
        error: Some(error.to_owned()),
        generated_tokens: None,
        prompt_cache_enabled: None,
    };
    Some((reply_to, result.encode().ok()?))
}

/// The answer to a handoff the decode node had only the metadata of.
pub(super) fn refuse_incomplete_handoff(meta: DecodeMetaFrame) -> Option<Answer> {
    error_result(
        meta.request_id,
        meta.reply_to,
        ResultPhase::Continuation,
        "the decode node is shutting down",
    )
}

/// The end of a stream whose router missed a frame.
pub(super) fn lost_stream(request_id: u64, reply_to: String) -> Option<Answer> {
    error_result(
        request_id,
        reply_to,
        ResultPhase::Continuation,
        "the decode node could not deliver this stream to its router in time",
    )
}

/// The end of a stream that outlived the drain.
pub(super) fn end_stream(request_id: u64, reply_to: String) -> Option<Answer> {
    error_result(
        request_id,
        reply_to,
        ResultPhase::Continuation,
        "the decode node is shutting down and ended this stream at its drain bound",
    )
}

/// The answer to a native handoff frame that would start new work on a stopping
/// decode node, or `None` for any other frame (a cancellation, a payload whose
/// grant was already answered). It goes to the authenticated sender and nowhere
/// else.
pub(super) fn refuse_native_handoff(peer: &str, frame: &TransportMessage) -> Option<Answer> {
    // Do not clone a KV payload only to find out it is not a control frame.
    if !matches!(frame, TransportMessage::Control { .. }) {
        return None;
    }
    let attempt = match Control::decode(frame.clone()).ok()? {
        Control::Probe(attempt) | Control::BulkProbe(attempt, ..) => attempt,
        Control::Reserve(offer, _) => offer.attempt,
        Control::Read(ticket, _) => ticket.attempt,
        _ => return None,
    };
    Some((peer.to_owned(), Control::Reject(attempt).encode().ok()?))
}

/// The answer to a request a stopping prefill node has not started.
pub(super) fn refuse_prefill(router: &str, frame: TransportMessage) -> Option<Answer> {
    let (operation, payload) = control_parts(frame).ok()?;
    if operation != PrefillRequestFrame::OPERATION {
        return None;
    }
    let request = PrefillRequestFrame::decode(&payload).ok()?;
    // The same check the serving path makes before it trusts `reply_to`.
    if request.reply_to != router {
        return None;
    }
    error_result(
        request.request_id,
        request.reply_to,
        ResultPhase::FirstToken,
        "the prefill node is shutting down",
    )
}

impl ServingCoordinator {
    /// The answer to a frame that would start new work on this stopping decode
    /// node.
    ///
    /// Standalone metadata names both the address and the request its answer
    /// ends, so only the standalone path, which serves that frame, answers it.
    /// On a networked node any cluster member could otherwise direct a terminal
    /// result, sent under this node's identity, at a stream it does not own.
    pub(super) fn refuse_handoff(&self, peer: &str, frame: &TransportMessage) -> Option<Answer> {
        if self.native.is_none()
            && let TransportMessage::Control { operation, payload } = frame
            && operation == DecodeMetaFrame::OPERATION
        {
            return refuse_incomplete_handoff(DecodeMetaFrame::decode(payload).ok()?);
        }
        refuse_native_handoff(peer, frame)
    }

    /// Answer the frames that already reached this node, `queued` first, then
    /// what the transport holds, and deliver everything in `outbox`. Bounded in
    /// time and count, so a peer that keeps sending cannot hold the exit.
    pub(super) async fn refuse_received(
        &self,
        outbox: &mut Outbox,
        mut queued: native_handoff::Inbox,
        refuse: impl Fn(&str, TransportMessage) -> Option<Answer>,
    ) {
        let until = tokio::time::Instant::now() + SWEEP_LIMIT;
        for _ in 0..SWEEP_FRAMES {
            // `timeout_at` hands out a ready frame even past its deadline, and
            // decoding a frame of the transport's maximum size takes a while.
            let now = tokio::time::Instant::now();
            if now >= until {
                break;
            }
            let (peer, frame) = if let Some(next) = queued.pop_front() {
                next
            } else {
                let quiet = until.min(now + SWEEP_QUIET);
                // A closed transport has nothing more to deliver either.
                let Ok(Ok(next)) = tokio::time::timeout_at(quiet, self.transport.recv()).await
                else {
                    break;
                };
                next
            };
            if let Some((peer, answer)) = refuse(&peer, frame) {
                outbox.push(&peer, After::Result, Ok(answer));
            }
        }
        outbox.drain().await;
    }
}
