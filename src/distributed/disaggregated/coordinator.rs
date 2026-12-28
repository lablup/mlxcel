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

//! Native prefill and decode workers for disaggregated paged KV handoff.
//!
//! Network role startup binds TCP and configures the coordinator with the
//! local model and cache layout. P owns the first token, then negotiates a
//! ticket with D before sending the existing cache payload. D owns admission,
//! acknowledgement, activation and release on its scheduler thread.
//!
//! The standalone byte bridge and in-process role drivers remain usable
//! without a router, role discovery or an external manager.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use anyhow::{Context, Result};
use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::SamplingConfig;
use tokio_util::sync::CancellationToken;

use super::handoff_impl::{recv_handoff_payload, send_handoff_payload};
use super::handoff_parts::discard;
use super::native_handoff::{self, Arrival, Control, Phase, Progress, Reservations, Ticket};
use super::serving::ServingMode;
use super::serving_protocol::{
    DecodeMetaFrame, PrefillRequestFrame, RequestHead, RequestKey, ResultFrame, ResultPhase,
    control_parts, sampling_from_serializable, warn_prefill_intake, warn_undecodable_request,
};
use crate::distributed::handshake_warn::{HandshakeWarnClass, handshake_warn_allowed};
use crate::distributed::peer_text::loggable_peer_text;
use crate::distributed::tcp_transport::{TcpTransport, TcpTransportConfig};
use crate::distributed::transport::{Transport, TransportMessage};
use crate::server::batch::BatchScheduler;
use crate::server::model_provider::GenerateEvent;

#[path = "role_import.rs"]
mod role_import;
use role_import::{Imports, Streams};
#[path = "role_outbox.rs"]
mod role_outbox;
use role_outbox::{After, Outbox, Sent};
#[path = "role_shutdown.rs"]
mod role_shutdown;
pub(crate) use role_shutdown::RoleShutdown;
use role_shutdown::{
    end_stream, lost_stream, refuse_incomplete_handoff, refuse_native_handoff, refuse_prefill,
};

/// Set to `true` the first time the no-allowlist warning is emitted so
/// subsequent requests in the same process do not flood the log.
static ALLOWLIST_UNCONFIGURED_WARNED: AtomicBool = AtomicBool::new(false);

/// Allowlist of decode node addresses a prefill node will ship a KV cache
/// handoff to (issue #389, defense-in-depth on top of issue #201).
///
/// The router picks the decode node per request and ships it in
/// [`PrefillRequestFrame::decode_target`]; the prefill node then connects to
/// that address to deliver the KV cache (which encodes the prompt). Under the
/// trusted-network-segment model that is safe (the router only emits addresses
/// from its own configured registry), but a forged request frame from a breached
/// segment could redirect the handoff off-cluster. This allowlist lets the
/// prefill node reject a target it was not configured to know.
///
/// CRITICAL design constraint: the set must cover EVERY decode node the router
/// may select, not just this prefill's static handoff peer. Validating against a
/// single node would silently reject router-balanced targets and break the
/// multi-node decode balancing issue #201 added. The allowlist is therefore
/// decoupled from `--decode-peers` (whose first entry is only the static handoff
/// fallback) and comes from the dedicated `MLXCEL_DECODE_ALLOWLIST` env input: a
/// comma-separated `host:port` list an operator sets to the full pool of
/// router-selectable decode nodes (the shared cluster config). See
/// [`decode_allowlist_from_env`]. When that source is unset (an empty set), the
/// prefill node stays permissive-with-warning so router-driven balancing is never
/// silently disabled.
#[derive(Debug, Clone, Default)]
pub(crate) struct DecodeAllowlist {
    peers: HashSet<SocketAddr>,
}

/// The decision a prefill node makes for a router-chosen `decode_target`
/// (issue #389).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecodeTargetDecision {
    /// The target is on the allowlist: forward the KV handoff.
    Allow,
    /// No allowlist is configured: forward but warn, so router-driven balancing
    /// is never silently broken by a missing allowlist source.
    AllowUnchecked,
    /// An allowlist is configured and the target is off-list: reject the handoff.
    Reject,
}

impl DecodeAllowlist {
    /// Build an allowlist from a node's configured decode peers.
    pub(crate) fn from_peers(peers: &[SocketAddr]) -> Self {
        Self {
            peers: peers.iter().copied().collect(),
        }
    }

    /// Decide whether a router-chosen `decode_target` may be connected to.
    ///
    /// The router only ever emits `SocketAddr`-formatted addresses (its registry
    /// is built from a `Vec<SocketAddr>`), so the target is parsed to a
    /// [`SocketAddr`] for a canonical comparison that is robust to textual
    /// differences in how the same address is spelled. A target that does not
    /// parse cannot match any allowlisted peer and is rejected when an allowlist
    /// is configured.
    pub(crate) fn decide(&self, decode_target: &str) -> DecodeTargetDecision {
        if self.peers.is_empty() {
            return DecodeTargetDecision::AllowUnchecked;
        }
        match decode_target.parse::<SocketAddr>() {
            Ok(addr) if self.peers.contains(&addr) => DecodeTargetDecision::Allow,
            _ => DecodeTargetDecision::Reject,
        }
    }
}

/// Build the decode-target allowlist from the dedicated `MLXCEL_DECODE_ALLOWLIST`
/// env input (issue #389).
///
/// `raw` is the comma-separated `host:port` list an operator sets to the FULL set
/// of router-selectable decode nodes (the shared cluster config). It is
/// independent of this node's `--decode-peers`, which stays the static handoff
/// fallback only. Each entry is trimmed; empty entries are skipped; an entry that
/// does not parse to a [`SocketAddr`] is skipped with a one-line warning rather
/// than failing startup. An empty or `None` input yields an empty allowlist,
/// which is the permissive-with-warning ([`DecodeTargetDecision::AllowUnchecked`])
/// path, so router-driven decode balancing is never silently broken when the
/// allowlist is left unconfigured.
pub(crate) fn decode_allowlist_from_env(raw: Option<&str>) -> DecodeAllowlist {
    let Some(raw) = raw else {
        return DecodeAllowlist::default();
    };
    let mut peers = Vec::new();
    for entry in raw.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        match entry.parse::<SocketAddr>() {
            Ok(addr) => peers.push(addr),
            Err(e) => {
                tracing::warn!(
                    "MLXCEL_DECODE_ALLOWLIST entry {entry:?} is not a valid host:port \
                     address ({e}); skipping it"
                );
            }
        }
    }
    DecodeAllowlist::from_peers(&peers)
}

// The legacy TCP sender serializes one metadata/KV pair per peer. Bound
// incomplete pairs independently of the scheduler's active sequence slots.
const MAX_PENDING_HANDOFFS: usize = 512;
const HANDOFF_WAIT: std::time::Duration = std::time::Duration::from_secs(60);

#[derive(Default)]
struct DecodeIntake {
    pending: HashMap<String, (tokio::time::Instant, DecodeMetaFrame)>,
}

impl DecodeIntake {
    /// Only a matching peer can complete a pending handoff. Keep strict
    /// framing on each individual FIFO, including a second control before KV.
    fn accept(
        &mut self,
        from: String,
        message: TransportMessage,
    ) -> Result<Option<(DecodeMetaFrame, Vec<u8>)>> {
        if let Some((_, meta)) = self.pending.remove(&from) {
            let bytes = super::handoff_impl::handoff_payload(message)
                .context("decode role: receive the KV handoff after its metadata")?;
            return Ok(Some((meta, bytes)));
        }
        let (operation, payload) = match control_parts(message) {
            Ok(parts) => parts,
            Err(e) => {
                warn_refused(format_args!(
                    "decode role: ignoring non-control frame before KV: {e}"
                ));
                return Ok(None);
            }
        };
        if operation != DecodeMetaFrame::OPERATION {
            warn_refused(format_args!(
                "decode role: ignoring unexpected control op '{}'",
                loggable_peer_text(&operation)
            ));
            return Ok(None);
        }
        if self.pending.len() >= MAX_PENDING_HANDOFFS {
            warn_refused(format_args!("decode role: too many incomplete handoffs"));
            return Ok(None);
        }
        let meta =
            DecodeMetaFrame::decode(&payload).context("decode role: decode metadata frame")?;
        self.pending
            .insert(from, (tokio::time::Instant::now() + HANDOFF_WAIT, meta));
        Ok(None)
    }
}

/// Binds a serving role to a transport and its handoff peer.
///
/// Constructed by the startup serving-role branch (for a `PrefillOnly` or
/// `DecodeOnly` node) and, in tests, directly over a [`MockTransport`]. See the
/// module docs for the B2a scope boundary.
///
/// [`MockTransport`]: crate::distributed::mock_transport::MockTransport
pub struct ServingCoordinator {
    /// The serving mode this coordinator drives. A coordinator is only
    /// meaningful for a non-hybrid role (`PrefillOnly` / `DecodeOnly`); the
    /// `Hybrid` and `Router` modes never construct one (hybrid serves locally,
    /// router has no local KV to hand off).
    mode: ServingMode,

    /// The transport this node uses to move handoff frames. A
    /// [`MockTransport`] for the in-process B2/B2c path, a real network
    /// transport in B3.
    ///
    /// [`MockTransport`]: crate::distributed::mock_transport::MockTransport
    transport: Arc<dyn Transport>,

    /// Address of the peer this node hands off to or receives from.
    ///
    /// For a prefill node this is the decode peer the extracted frame is sent
    /// to. For a decode node this is the prefill peer it is paired with (the
    /// inbound frame's sender is reported by the transport on receive, so a
    /// decode node does not need the peer address to accept a handoff, but it
    /// is retained for symmetric construction and the B3 control path).
    peer: String,

    /// Allowlist of decode addresses this prefill node will hand a KV cache off
    /// to (issue #389). Empty for the decode role, the legacy in-process role
    /// loops, and the unit-test coordinators; populated for the live prefill role
    /// from the dedicated `MLXCEL_DECODE_ALLOWLIST` full-pool env input so a
    /// router-chosen `decode_target` is validated before the prefill connects to
    /// it. Empty (env unset) means permissive-with-warning, never a hard reject.
    decode_allowlist: DecodeAllowlist,

    // One reader owns the transport until a complete pair is ready.
    intake: tokio::sync::Mutex<DecodeIntake>,
    native: Option<native_handoff::Endpoint>,
    /// What this prefill node takes of requests.
    inbox_limits: native_handoff::InboxLimits,
}

impl std::fmt::Debug for ServingCoordinator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServingCoordinator")
            .field("mode", &self.mode)
            .field("peer", &self.peer)
            .field("decode_allowlist", &self.decode_allowlist)
            .finish()
    }
}

impl ServingCoordinator {
    /// Build a coordinator for `mode` over `transport`, handing off to / pairing
    /// with `peer`.
    pub fn new(mode: ServingMode, transport: Box<dyn Transport>, peer: impl Into<String>) -> Self {
        Self {
            mode,
            transport: transport.into(),
            peer: peer.into(),
            decode_allowlist: DecodeAllowlist::default(),
            inbox_limits: Default::default(),
            intake: Default::default(),
            native: None,
        }
    }

    /// Attach the decode-target allowlist the prefill role validates each
    /// router-chosen handoff target against before connecting (issue #389).
    pub(crate) fn with_decode_allowlist(mut self, allowlist: DecodeAllowlist) -> Self {
        self.decode_allowlist = allowlist;
        self
    }

    /// The serving mode this coordinator drives.
    pub fn mode(&self) -> ServingMode {
        self.mode
    }

    /// The address of the handoff peer.
    pub fn peer(&self) -> &str {
        &self.peer
    }

    /// Borrow the underlying transport (e.g. to inspect counters in a test or
    /// to drive a stream in B3).
    pub fn transport(&self) -> &dyn Transport {
        &*self.transport
    }

    /// Prefill side: send an extracted handoff frame to the decode peer.
    ///
    /// `payload` is a serialized cache state produced by
    /// [`super::handoff_impl::extract_sequence_handoff`] (the scheduler driver,
    /// B2b, produces it). The frame is tagged so the receiver rejects a
    /// mismatched message kind.
    pub async fn send_handoff(&self, payload: &[u8]) -> Result<()> {
        send_handoff_payload(&*self.transport, &self.peer, payload).await
    }

    /// Decode side: receive the next inbound handoff frame, returning the
    /// sender address and the raw serialized cache bytes.
    ///
    /// The bytes are handed to the scheduler driver's `ingest_sequence_handoff`
    /// (B2b), which validates and reconstructs them onto a fresh local pool
    /// slot. A non-handoff transport message is rejected by the underlying
    /// bridge rather than mis-restored.
    pub async fn recv_handoff(&self) -> Result<(String, Vec<u8>)> {
        recv_handoff_payload(&*self.transport).await
    }

    /// Prefill role loop (#126 B3a): drain prefill requests, prefill each on
    /// `scheduler`, and send the extracted handoff frame to the decode peer.
    ///
    /// Each request drives the standard full-prefill + extract entry
    /// ([`BatchScheduler::prefill_text_request_for_handoff`]); the resulting
    /// frame is shipped over the transport seam to the decode peer. A request
    /// that finishes at prefill (immediate EOS) produces no frame: the prefill
    /// node already emitted its terminal event on the request's own channel, so
    /// there is nothing to hand off. The loop returns when the request channel
    /// closes (a graceful drain).
    ///
    /// The scheduler is borrowed, not owned: a worker pairs its one scheduler
    /// with the role loop, and the coordinator stays model-free so the transport
    /// seam keeps its lightweight unit tests. The future is `!Send` (the
    /// scheduler holds the per-process MLX cache pool), so a caller drives it on
    /// a current-thread runtime (the worker thread, or a `LocalSet` in tests).
    ///
    /// `dead_code` is allowed until the worker flip wires the live caller (B3b);
    /// the in-process two-node parity test drives it now.
    #[allow(dead_code)]
    pub(crate) async fn run_prefill_role(
        &self,
        scheduler: &mut BatchScheduler,
        mut requests: tokio::sync::mpsc::Receiver<PrefillRoleRequest>,
    ) -> Result<()> {
        while let Some(req) = requests.recv().await {
            let frame = scheduler.prefill_text_request_for_handoff(
                req.prompt_tokens,
                req.sampling,
                req.max_tokens,
                -1,
                false,
                req.response_tx,
                req.cancelled,
                &mut || false,
            )?;
            if let Some((bytes, _)) = frame {
                self.send_handoff(&bytes)
                    .await
                    .context("prefill role loop: send handoff frame to the decode peer")?;
            }
        }
        Ok(())
    }

    /// Decode role loop (#126 B3a): receive handoff frames from the prefill peer,
    /// reconstruct each onto a fresh pool slot, and decode it to completion.
    ///
    /// Each iteration pairs the next inbound frame with the next coordination
    /// metadata (the per-request budget, sampling policy, and client output
    /// channel, which travel with the node holding the client connection rather
    /// than inside the KV frame) and drives
    /// [`BatchScheduler::ingest_handoff_as_active`] then
    /// [`BatchScheduler::decode_handoff_until_idle`], which streams the decode
    /// tokens out on the request's channel. The loop returns when the metadata
    /// channel closes.
    ///
    /// Metadata is paired with frames in FIFO arrival order in this in-process
    /// step; tagging frames with a request id for out-of-order delivery is a
    /// later step (the router in a real two-process deployment). The future is
    /// `!Send` for the same reason as [`Self::run_prefill_role`].
    ///
    /// `dead_code` is allowed until the worker flip wires the live caller (B3b);
    /// the in-process two-node parity test drives it now.
    #[allow(dead_code)]
    pub(crate) async fn run_decode_role(
        &self,
        scheduler: &mut BatchScheduler,
        mut handoffs: tokio::sync::mpsc::Receiver<DecodeRoleHandoff>,
    ) -> Result<()> {
        while let Some(meta) = handoffs.recv().await {
            let (_from, bytes) = self
                .recv_handoff()
                .await
                .context("decode role loop: receive handoff frame from the prefill peer")?;
            scheduler
                .ingest_handoff_as_active(
                    bytes,
                    meta.max_tokens,
                    meta.sampling,
                    -1,
                    false,
                    meta.response_tx,
                )
                .context("decode role loop: ingest handoff frame as an active sequence")?;
            scheduler.decode_handoff_until_idle();
        }
        Ok(())
    }

    /// Live prefill role loop (#126 B3b2a): drive prefill from networked request
    /// frames and return results over the network.
    ///
    /// Unlike [`Self::run_prefill_role`] (driven by an in-process channel for the
    /// single-process parity test), this is the loop a real prefill worker runs:
    /// requests arrive as [`PrefillRequestFrame`] control frames over the
    /// transport, and the prefill node returns its first token to the request's
    /// `reply_to` and forwards the KV handoff (a [`DecodeMetaFrame`] followed by
    /// the KV frame) to the decode peer ([`Self::peer`]). A request that finishes
    /// at prefill (immediate EOS) produces no handoff: its first-token result is
    /// the whole stream and is marked done.
    ///
    /// The loop returns when the transport's inbound channel closes, or at
    /// `shutdown.stop` (#4263). The prompt being computed then gets up to
    /// `shutdown.drain`: one that finishes in time is handed off as usual, one
    /// that does not ends between two chunks with an error result. Every request
    /// received but not started is answered with an error result too. A
    /// non-request control frame is logged and skipped. The future is `!Send`
    /// (the scheduler holds the per-process MLX pool), so a caller drives it with
    /// `block_on` ([`serve_prefill_role_networked_blocking`]).
    pub(crate) async fn run_prefill_role_networked(
        &self,
        scheduler: &mut BatchScheduler,
        shutdown: &RoleShutdown,
    ) -> Result<()> {
        // The whole node serves one model, so its handoff eligibility is fixed:
        // model-owned paged families (gemma3 / gemma4 / llama4 / qwen3_5 /
        // qwen3_next) cannot be handed off over the pool-block transport (#125),
        // and attempting it used to read unwritten pool tensors and crash this
        // loop, taking the node down for every subsequent request (#708). Check it
        // once here and reject each such request cheaply below with a clean
        // per-request error, rather than doing (and discarding) prefill work.
        let handoff_supported = scheduler.handoff_supported();
        // Whether this node has a prompt-cache store, reported on every
        // successful first-token frame so the router's `usage` follows the
        // worker rather than the router's own flag (#2715). Fixed for the
        // node's lifetime, like `handoff_supported`.
        let prompt_cache_enabled = scheduler.has_prompt_cache_store();
        if !handoff_supported {
            tracing::warn!(
                "prefill role: this model uses a model-owned paged sequence-state backend, \
                 which the disaggregated pool-block KV handoff does not support (#708). Every \
                 prefill request to this node is rejected with a clean per-request error and \
                 the node keeps serving; deploy a pool-backed dense Fp16 family (qwen3 / \
                 llama3) for disaggregated prefill."
            );
        }
        let mut inbox = native_handoff::Inbox::new(self.inbox_limits);
        // Besides the prompt itself, read `stop` only between requests: once P
        // has sent the first token, abandoning the handoff would leave the
        // router waiting for a continuation nobody owns.
        while !shutdown.stop.is_cancelled() {
            let next = match inbox.pop_front() {
                Some(frame) => Ok(frame),
                None => tokio::select! {
                    biased;
                    () = shutdown.stop.cancelled() => break,
                    next = self.transport.recv() => next,
                },
            };
            let (router, message) = match next {
                Ok((from, message)) => {
                    tracing::debug!(%from, "prefill role: received a transport frame");
                    (from, message)
                }
                // Inbound channel closed. A graceful return rather than a hard
                // error, and no peer is left to answer.
                Err(_) => return Ok(()),
            };
            let (operation, payload) = match control_parts(message) {
                Ok(parts) => parts,
                Err(e) => {
                    warn_prefill_intake(format_args!(
                        "prefill role: ignoring non-control frame: {e}"
                    ));
                    continue;
                }
            };
            // Late frames of a handoff that ended, and the results another member
            // directs here through a decode node (#4428).
            if [ResultFrame::OPERATION, native_handoff::OP].contains(&operation.as_str()) {
                tracing::debug!(%router, %operation, "prefill role: ignoring a stray frame");
                continue;
            }
            if operation != PrefillRequestFrame::OPERATION {
                warn_prefill_intake(format_args!(
                    "prefill role: ignoring unexpected control op '{}' (expected '{}')",
                    loggable_peer_text(&operation),
                    PrefillRequestFrame::OPERATION
                ));
                continue;
            }
            // As while a handoff runs: whether a request is too large does not
            // depend on when it arrives.
            if let Some(why) = self.inbox_limits.refuses(payload.len()) {
                let request = TransportMessage::Control { operation, payload };
                native_handoff::refuse_request(self.transport(), &router, request, why).await;
                continue;
            }
            // A malformed-but-well-framed request payload is a per-request
            // condition, not a transport failure: there is no decoded
            // `reply_to` to answer, but the loop must keep serving everyone
            // else (#708). Only the recv() arm above may exit the loop.
            let request = match PrefillRequestFrame::decode(&payload) {
                Ok(request) => request,
                Err(e) => {
                    warn_undecodable_request(&e);
                    continue;
                }
            };

            // Also on a node that only rejects: every answer goes to the peer
            // that asked, never to an address its frame names.
            let Some(request) = request.accepted_from(&router) else {
                continue;
            };

            // Node-level rejection for a model-owned paged family (#708): return a
            // clean per-request error frame and keep serving, rather than driving a
            // prefill whose extracted KV cannot be pool-transferred. The router
            // renders this error as a chat/completions failure to the client.
            if !handoff_supported {
                let err_result = ResultFrame {
                    router_epoch: request.router_epoch,
                    request_id: request.request_id,
                    phase: ResultPhase::FirstToken,
                    tokens: Vec::new(),
                    token_ids: Vec::new(),
                    start_sequence: 0,
                    done: true,
                    error: Some(
                        "the disaggregated handoff does not support this model's model-owned \
                         paged sequence-state backend; only pool-backed dense Fp16 families \
                         (qwen3 / llama3) can be handed off"
                            .to_string(),
                    ),
                    generated_tokens: None,
                    prompt_cache_enabled: None,
                };
                let encoded = match err_result.encode() {
                    Ok(encoded) => encoded,
                    Err(e) => {
                        tracing::warn!(
                            request_id = request.request_id,
                            "prefill role: failed to encode the model-owned rejection: {e}; \
                             dropping request"
                        );
                        continue;
                    }
                };
                if let Err(e) = send_reply(self.transport(), &request.reply_to, encoded).await {
                    warn_request_failed(format_args!(
                        "prefill role: failed to return the model-owned rejection of request {} \
                         to {}: {e}; dropping request",
                        request.request_id, request.reply_to
                    ));
                }
                continue;
            }

            // Drive the standard full-prefill + extract entry, capturing the
            // first token on a local channel so it can be returned over the wire.
            let (token_tx, token_rx) = mpsc::channel();
            let prompt_len = request.prompt_tokens.len();
            let reasoning_budget = request.sampling.reasoning_budget;
            let thinking_enter_block_on_start = request.sampling.thinking_enter_block_on_start;
            let sampling = sampling_from_serializable(&request.sampling);
            // The prefill holds this thread, so the stop is seen between two
            // chunks and the drain starts at most one chunk late.
            let mut drain_until = None;
            let mut give_up = || {
                shutdown.stop.is_cancelled() && {
                    let now = std::time::Instant::now();
                    now >= *drain_until.get_or_insert(now + shutdown.drain)
                }
            };
            let admitted = match self.native {
                // One token ends here: nothing is handed off.
                Some(endpoint) if request.max_tokens > 1 => scheduler
                    .min_handoff_bytes(prompt_len)
                    .and_then(|kv| endpoint.admit(kv, prompt_len)),
                _ => Ok(()),
            };
            let prefilled = admitted.and_then(|()| {
                scheduler.prefill_text_request_for_handoff(
                    request.prompt_tokens,
                    sampling,
                    request.max_tokens as usize,
                    reasoning_budget,
                    thinking_enter_block_on_start,
                    token_tx,
                    Arc::new(AtomicBool::new(false)),
                    &mut give_up,
                )
            });
            let frame = match prefilled {
                Ok(frame) => frame,
                // A per-request prefill/extract failure must not tear down the
                // serving loop that serves everyone (#708). Return a clean error
                // frame for this request and keep serving; loop exit is reserved
                // for the transport-level/fatal condition on the recv() arm above.
                Err(e) => {
                    warn_request_failed(format_args!(
                        "prefill role: prefill/extract failed: {}; failing request {} of {}",
                        loggable_peer_text(&format!("{e:#}")),
                        request.request_id,
                        request.reply_to
                    ));
                    let err_result = ResultFrame {
                        router_epoch: request.router_epoch,
                        request_id: request.request_id,
                        phase: ResultPhase::FirstToken,
                        tokens: Vec::new(),
                        token_ids: Vec::new(),
                        start_sequence: 0,
                        done: true,
                        error: Some(format!("prefill failed: {e}")),
                        generated_tokens: None,
                        prompt_cache_enabled: None,
                    };
                    let encoded = match err_result.encode() {
                        Ok(encoded) => encoded,
                        Err(encode_err) => {
                            tracing::warn!(
                                request_id = request.request_id,
                                "prefill role: failed to encode the prefill error: \
                                 {encode_err}; dropping request"
                            );
                            continue;
                        }
                    };
                    if let Err(send_err) =
                        send_reply(self.transport(), &request.reply_to, encoded).await
                    {
                        warn_request_failed(format_args!(
                            "prefill role: failed to return the prefill error of request {} to \
                             {}: {send_err}; dropping request",
                            request.request_id, request.reply_to
                        ));
                    }
                    continue;
                }
            };
            let drained = drain_generation_events(&token_rx);

            // The prefill node's authoritative count of model tokens it
            // generated for this request (issue #387). When it finished here
            // (immediate EOS or a single-token budget) the terminal `Done`
            // reports the exact count (0 or 1); when it produced a handoff and
            // continues on the decode node, it sampled exactly one first token
            // and emitted no `Done`, so the count is 1. Carrying this lets the
            // router count a byte-fallback first token (which surfaces as no
            // text piece) correctly instead of under-counting it.
            let prefill_generated = drained.completion_tokens.unwrap_or(1);

            // Return the prefill node's first token to the client. When prefill
            // produced no handoff frame (immediate EOS), this first-token result
            // is the entire stream, so mark it done. A send failure here means
            // the router/client went away; log and move to the next request
            // rather than tearing down the worker loop that serves everyone.
            let first_result = ResultFrame {
                router_epoch: request.router_epoch,
                request_id: request.request_id,
                phase: ResultPhase::FirstToken,
                tokens: drained.tokens,
                token_ids: drained.token_ids,
                start_sequence: 0,
                done: drained.done || frame.is_none(),
                // The node's prompt-cache report rides only a successful
                // first-token frame (#2715).
                prompt_cache_enabled: drained.error.is_none().then_some(prompt_cache_enabled),
                error: drained.error,
                generated_tokens: Some(prefill_generated),
            };
            let first_encoded = match first_result.encode() {
                Ok(encoded) => encoded,
                Err(e) => {
                    tracing::warn!(
                        request_id = request.request_id,
                        "prefill role: failed to encode the first token: {e}; dropping request"
                    );
                    continue;
                }
            };
            if let Err(e) = send_reply(self.transport(), &request.reply_to, first_encoded).await {
                warn_request_failed(format_args!(
                    "prefill role: failed to return the first token of request {} to {}: {e}; \
                     dropping request",
                    request.request_id, request.reply_to
                ));
                continue;
            }

            // Native workers reserve with metadata before sending ticketed
            // KV. The standalone path sends a metadata/KV pair directly.
            // The router picks the decode node and ships it in
            // `decode_target` (issue #201); a frame without it
            // falls back to this node's statically configured `--decode-peers`
            // peer. A router-chosen target is validated against this node's
            // decode allowlist before connecting (issue #389): an off-list target
            // is rejected (the KV cache, which encodes the prompt, never leaves
            // for an unknown address) and the request fails cleanly. A handoff
            // failure (e.g. a dead decode node) fails only this one request: the
            // prefill loop logs it, tells the client so it does not wait for a
            // continuation that never comes, and keeps serving the rest. The
            // router's health monitor then marks the dead decode node down so
            // later requests route elsewhere.
            if let Some((bytes, feedback)) = frame {
                // Resolve the decode handoff target. A router-chosen
                // `decode_target` is validated against the allowlist; an absent
                // target falls back to this node's own configured peer, which
                // needs no validation (operator config, not a wire address).
                let decode_peer = match request
                    .decode_target
                    .as_deref()
                    .filter(|addr| !addr.is_empty())
                {
                    Some(target) => match self.decode_allowlist.decide(target) {
                        DecodeTargetDecision::Allow => target.to_string(),
                        DecodeTargetDecision::AllowUnchecked => {
                            // Warn at most once per process: in the default multi-node
                            // config (MLXCEL_DECODE_ALLOWLIST unset, router sends
                            // decode_target) every request would otherwise emit a WARN
                            // and bury real warnings. The security posture is unchanged
                            // (still permissive; still forwards). Set
                            // MLXCEL_DECODE_ALLOWLIST to enforce.
                            if !ALLOWLIST_UNCONFIGURED_WARNED.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "prefill role: MLXCEL_DECODE_ALLOWLIST is not configured; \
                                     decode_target validation is permissive and this node will \
                                     forward KV handoffs to any router-chosen address unchecked. \
                                     Set MLXCEL_DECODE_ALLOWLIST to the full pool of \
                                     router-selectable decode nodes (numeric IP:port, \
                                     comma-separated) to enforce the allowlist. This warning \
                                     appears once per process."
                                );
                            }
                            target.to_string()
                        }
                        DecodeTargetDecision::Reject => {
                            warn_request_failed(format_args!(
                                "prefill role: rejecting KV handoff to a decode_target outside \
                                 the configured decode allowlist, {}; failing request {} of {}",
                                loggable_peer_text(target),
                                request.request_id,
                                request.reply_to
                            ));
                            let err_result = ResultFrame {
                                router_epoch: request.router_epoch,
                                request_id: request.request_id,
                                phase: ResultPhase::Continuation,
                                tokens: Vec::new(),
                                token_ids: Vec::new(),
                                start_sequence: 0,
                                done: true,
                                error: Some(
                                    "the chosen decode node is not in this prefill node's \
                                     decode allowlist; rejecting the KV handoff"
                                        .to_owned(),
                                ),
                                generated_tokens: None,
                                prompt_cache_enabled: None,
                            };
                            if let Ok(encoded) = err_result.encode() {
                                let _ =
                                    send_reply(self.transport(), &request.reply_to, encoded).await;
                            }
                            continue;
                        }
                    },
                    None => self.peer().to_string(),
                };
                let meta = DecodeMetaFrame {
                    router_epoch: request.router_epoch,
                    request_id: request.request_id,
                    max_tokens: request.max_tokens,
                    sampling: request.sampling,
                    reply_to: request.reply_to.clone(),
                };
                let forwarded = async {
                    if let Some(endpoint) = self.native {
                        native_handoff::Transfer {
                            request: native_handoff::Request::of(&meta),
                            layout: endpoint.layout,
                            prompt: prompt_len.try_into()?,
                            metadata: &meta,
                            feedback,
                            bytes: bytes.into(),
                            max_frame: endpoint.max_frame,
                        }
                        .send(self.transport(), &decode_peer, &mut inbox, endpoint.policy)
                        .await
                    } else {
                        self.forward_handoff_to(&decode_peer, &meta, &bytes).await
                    }
                }
                .await;
                if let Err(e) = forwarded {
                    warn_request_failed(format_args!(
                        "prefill role: decode handoff failed: {}; failing request {} for the \
                         decode node {}",
                        loggable_peer_text(&format!("{e:#}")),
                        request.request_id,
                        loggable_peer_text(&decode_peer)
                    ));
                    let err_result = ResultFrame {
                        router_epoch: request.router_epoch,
                        request_id: request.request_id,
                        phase: ResultPhase::Continuation,
                        tokens: Vec::new(),
                        token_ids: Vec::new(),
                        start_sequence: 0,
                        done: true,
                        // This reaches the client: the address and the causes
                        // that name it stay in the log.
                        error: Some(format!("decode handoff failed: {e}")),
                        generated_tokens: None,
                        prompt_cache_enabled: None,
                    };
                    if let Ok(encoded) = err_result.encode() {
                        let _ = send_reply(self.transport(), &request.reply_to, encoded).await;
                    }
                }
            }
        }
        tracing::info!("prefill role: stopping; refusing the requests not started");
        let mut outbox = Outbox::new(Arc::clone(&self.transport));
        self.refuse_received(&mut outbox, inbox, refuse_prefill)
            .await;
        Ok(())
    }

    /// Forward a request's decode handoff to a specific decode node: the
    /// [`DecodeMetaFrame`] first, then the KV frame (the decode loop reads them
    /// in that order). `decode_peer` is the router-chosen target (issue #201) or
    /// this node's configured peer when the router did not specify one.
    async fn forward_handoff_to(
        &self,
        decode_peer: &str,
        meta: &DecodeMetaFrame,
        bytes: &[u8],
    ) -> Result<()> {
        self.transport
            .send(decode_peer, meta.encode()?)
            .await
            .context("prefill role: forward decode metadata to the decode node")?;
        send_handoff_payload(&*self.transport, decode_peer, bytes)
            .await
            .context("prefill role: ship the KV handoff to the decode node")?;
        Ok(())
    }

    /// Receive one frame, expiring incomplete pairs even on an idle connection.
    async fn next_decode_frame(
        &self,
        intake: &mut DecodeIntake,
    ) -> Result<Option<(String, TransportMessage)>> {
        loop {
            let earliest = intake.pending.values().map(|(until, _)| *until).min();
            let received = match earliest {
                None => Some(self.transport.recv().await),
                Some(until) => tokio::time::timeout_at(until, self.transport.recv())
                    .await
                    .ok(),
            };
            // A ready frame can win even at the deadline. Expire its metadata
            // before pairing, not just when the timer wins.
            let now = tokio::time::Instant::now();
            if earliest.is_some_and(|until| until <= now) {
                intake.pending.retain(|_, (deadline, _)| *deadline > now);
            }
            let Some(next) = received else { continue };
            return match next {
                Ok(frame) => Ok(Some(frame)),
                Err(_) if intake.pending.is_empty() => Ok(None),
                Err(e) => Err(e).context("decode role: incomplete KV handoff"),
            };
        }
    }

    /// Stay pinned across decode ticks. Other peers can finish while one is
    /// still sending its payload; never buffer completed KV behind a slow peer.
    async fn next_decode_handoff(&self) -> Result<Option<(DecodeMetaFrame, Vec<u8>)>> {
        let mut intake = self.intake.lock().await;
        while let Some((from, message)) = self.next_decode_frame(&mut intake).await? {
            if let Some(pair) = intake.accept(from, message)? {
                return Ok(Some(pair));
            }
        }
        Ok(None)
    }

    // Do not drop an unsupported D into the standalone metadata/KV path:
    // that path cannot answer probes and would stall P until its timeout.
    async fn reject_unsupported_handoffs(&self, stop: &CancellationToken) -> Result<()> {
        loop {
            let received = tokio::select! {
                biased;
                () = stop.cancelled() => break,
                received = self.transport.recv() => received,
            };
            let Ok((peer, frame)) = received else {
                return Ok(());
            };
            if let Ok(Control::Probe(attempt) | Control::BulkProbe(attempt, ..)) =
                Control::decode(frame)
            {
                // Nothing decodes here, so nothing waits for this send.
                let sent = async {
                    let reply = Control::Reject(attempt).encode()?;
                    send_reply(self.transport(), &peer, reply).await
                };
                if let Err(e) = sent.await {
                    tracing::debug!(%peer, "decode role: rejection not delivered: {e:#}");
                }
            }
        }
        let mut outbox = Outbox::new(Arc::clone(&self.transport));
        self.refuse_received(&mut outbox, Default::default(), |peer, frame| {
            refuse_native_handoff(peer, &frame)
        })
        .await;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_native_frame(
        &self,
        scheduler: &mut BatchScheduler,
        leases: &mut Reservations,
        streams: &mut Streams,
        imports: &mut Imports,
        outbox: &mut Outbox,
        peer: String,
        frame: TransportMessage,
        from_nixl: bool,
    ) {
        if let TransportMessage::Control {
            ref operation,
            ref payload,
        } = frame
            && operation == super::serving_protocol::CANCEL_REQUEST
        {
            if let Ok(Some(ticket)) = leases.cancel_router(&peer, payload)
                && let Some(i) = streams
                    .iter()
                    .position(|(_, s)| s.grant.as_ref().is_some_and(|(_, t)| *t == ticket))
            {
                let (id, _) = streams.swap_remove(i);
                scheduler.cancel_handoff(id);
            }
        } else if let TransportMessage::TensorData { ref tensor_id, .. } = frame {
            let Ok((ticket, metadata)) = leases.metadata(&peer, tensor_id) else {
                discard(frame);
                return;
            };
            if leases.uses_nixl(ticket) != from_nixl {
                discard(frame);
                let _ = leases.transition(
                    &peer,
                    ticket,
                    super::native_handoff::Phase::Cancelled,
                    std::time::Instant::now(),
                );
                answer(outbox, &peer, Control::Reject(ticket.attempt));
                return;
            }
            // A repeat. The running import answers, or has already.
            if leases.is_importing(ticket) || imports.is_acknowledging(ticket) {
                discard(frame);
                return;
            }
            let payload = if leases.takes_parts(ticket) {
                match leases.receive_part(&peer, ticket, &frame, std::time::Instant::now()) {
                    // The sender waits for this before the next part, so the
                    // loop runs a decode tick in between.
                    Ok(Progress::More(received)) => {
                        answer(outbox, &peer, received);
                        return;
                    }
                    Ok(Progress::Complete(payload)) => payload,
                    Err(e) => {
                        warn_refused(format_args!(
                            "native handoff part refused: {}",
                            loggable_peer_text(&format!("{e:#}"))
                        ));
                        answer(outbox, &peer, Control::Reject(ticket.attempt));
                        return;
                    }
                }
            } else {
                frame.into()
            };
            let now = std::time::Instant::now();
            match leases.begin_import(&peer, &metadata, payload, now) {
                Ok(Arrival::Import(import)) => imports.push(peer, import),
                Ok(Arrival::Running) => {}
                Ok(Arrival::Duplicate(status)) => answer(outbox, &peer, status),
                Err(e) => {
                    warn_refused(format_args!(
                        "native handoff import refused: {}",
                        loggable_peer_text(&format!("{e:#}"))
                    ));
                    answer(outbox, &peer, Control::Reject(ticket.attempt));
                }
            }
        } else {
            let control = match Control::decode(frame) {
                Ok(Control::Read(ticket, desc)) => {
                    if let Err(e) = leases.start(&peer, ticket, desc) {
                        warn_refused(format_args!(
                            "NIXL read rejected: {}",
                            loggable_peer_text(&e.to_string())
                        ));
                        answer(outbox, &peer, Control::Reject(ticket.attempt));
                    }
                    return;
                }
                other => other,
            };
            let answered = control.and_then(|c| leases.control(&peer, c));
            leases.note_start(|peer| self.transport.received_from(peer));
            match answered {
                // The reservation waits for a decode row.
                Ok(None) => {}
                Ok(Some(reply)) => {
                    if let Control::Status(ticket, Phase::Cancelled) = &reply
                        && let Some(i) = streams.iter().position(|(_, s)| {
                            s.grant
                                .as_ref()
                                .is_some_and(|(p, t)| p == &peer && t == ticket)
                        })
                    {
                        let (id, _) = streams.swap_remove(i);
                        scheduler.cancel_handoff(id);
                    }
                    answer(outbox, &peer, reply);
                }
                Err(e) => warn_refused(format_args!(
                    "invalid native handoff: {}",
                    loggable_peer_text(&format!("{e:#}"))
                )),
            }
        }
    }

    /// Send what is queued as far as that needs no waiting, and act on how
    /// earlier sends ended.
    async fn settle_sends(
        &self,
        scheduler: &mut BatchScheduler,
        mut leases: Option<&mut Reservations>,
        imports: &mut Imports,
        streams: &mut Streams,
        outbox: &mut Outbox,
    ) {
        for sent in outbox.progress().await {
            let now = std::time::Instant::now();
            match (sent.after, leases.as_deref_mut()) {
                (After::Grant(ticket), Some(leases)) => {
                    // An import that runs proves that the peer knows its grant.
                    if leases.is_reserved(ticket, now) && !leases.is_importing(ticket) {
                        let _ = leases.transition(&sent.peer, ticket, Phase::Cancelled, now);
                    }
                }
                (After::Import { ticket, .. }, Some(leases)) => {
                    imports.acknowledged(scheduler, leases, streams, outbox, ticket, &sent);
                }
                (After::Stream(id, request), leases) => {
                    // It is gone already when its last frame was queued.
                    let row = streams.iter().position(|(row, _)| *row == id);
                    if sent.error.is_none() {
                        if let Some(i) = row {
                            streams[i].1.sending = false;
                        }
                        continue;
                    }
                    if let Some(i) = row {
                        let (_, stream) = streams.swap_remove(i);
                        scheduler.cancel_handoff(id);
                        stream.release(leases);
                    }
                    role_outbox::warn_undelivered(format_args!(
                        "decode role: request {} ended, its reply was not delivered",
                        request.request_id
                    ));
                    // For a router that only paused. It would wait long for the
                    // end of the request otherwise.
                    if let Some((router, end)) = lost_stream(request, sent.peer) {
                        outbox.push(&router, After::Result, Ok(end));
                    }
                }
                (After::Answer | After::Grant(_) | After::Import { .. } | After::Result, _) => {}
            }
        }
    }

    /// Drive the networked decode role on the scheduler's current thread.
    /// Wait for a handoff when idle; otherwise admit ready handoffs up to the
    /// batch limit, yielding to the transport between decode ticks (#3851).
    /// Closing the input stops admissions but does not truncate active streams.
    ///
    /// A native handoff is imported in bounded steps, at most one between two
    /// decode steps (#4353), and its grant holds a row of the batch from the
    /// reservation on.
    ///
    /// No send is awaited between decode steps: everything for other nodes goes
    /// through an [`Outbox`] (#4385).
    ///
    /// `shutdown.stop` (#4263) also stops admissions: every new handoff, and
    /// every grant that is not imported yet, is refused at once. An import in
    /// progress is dropped with the blocks it wrote. Active streams
    /// keep decoding for up to `shutdown.drain`; one still active then ends
    /// with an error result. The loop then returns, so an idle node returns
    /// immediately.
    pub(crate) async fn run_decode_role_networked(
        &self,
        scheduler: &mut BatchScheduler,
        shutdown: &RoleShutdown,
    ) -> Result<()> {
        let mut imports = Imports::default();
        let mut outbox = Outbox::new(Arc::clone(&self.transport));
        let ended = self.decode_role_loop(scheduler, shutdown, &mut imports, &mut outbox);
        let ended = ended.await;
        // However the loop ended, an unfinished import owns pool blocks.
        imports.clear(scheduler);
        outbox.drain().await;
        ended
    }

    async fn decode_role_loop(
        &self,
        scheduler: &mut BatchScheduler,
        shutdown: &RoleShutdown,
        imports: &mut Imports,
        outbox: &mut Outbox,
    ) -> Result<()> {
        let mut streams = Streams::new();
        // Set at the stop: when the streams still active are ended.
        let mut drain_until: Option<tokio::time::Instant> = None;
        let mut leases = self.native.map(Reservations::live);
        let mut last_sweep = tokio::time::Instant::now();
        let shape = leases.is_some().then(|| scheduler.ensure_handoff_shape());
        let shape = shape.transpose()?;
        let mut intake_result = None;
        let mut warm = role_import::Warm::default();
        let incoming = self.next_decode_handoff();
        tokio::pin!(incoming);
        loop {
            self.settle_sends(scheduler, leases.as_mut(), imports, &mut streams, outbox)
                .await;
            if let Some(leases) = &mut leases {
                let now = std::time::Instant::now();
                // Not a branch of the `select!` below: with turns of over a
                // second it would be ready every time, and nothing after it
                // would run.
                if last_sweep.elapsed() >= SWEEP_INTERVAL {
                    last_sweep = tokio::time::Instant::now();
                    leases.sweep(now, |peer| self.transport.received_from(peer));
                }
                leases.expire(now);
                if let Some(shape) = &shape {
                    imports.settle(scheduler, leases, shape);
                }
                // A row whose import is being acknowledged is not in the batch
                // yet, and its grant no longer counts as reserved.
                let held = usize::from(imports.acknowledging().is_some());
                leases.set_free_rows(scheduler.free_handoff_rows().saturating_sub(held));
                let wall = native_handoff::wall_ms().ok();
                let answers = leases.serve_waiting(wall, now);
                leases.note_start(|peer| self.transport.received_from(peer));
                for (peer, reply) in answers {
                    answer(outbox, &peer, reply);
                }
                reject(outbox, leases.take_refused());
            }
            // It becomes a stream, or not, once its acknowledgement was sent.
            let active = !streams.is_empty() || imports.acknowledging().is_some();
            // The last frames of a stream that has ended belong to it.
            if drain_until.is_some_and(|until| {
                !(active || outbox.has_results()) || tokio::time::Instant::now() >= until
            }) {
                if !streams.is_empty() {
                    tracing::warn!(
                        "decode role: ending {} stream(s) still active at the drain bound",
                        streams.len()
                    );
                }
                let unacknowledged = imports.abort_acknowledging(scheduler);
                for (id, _) in &streams {
                    scheduler.cancel_handoff(*id);
                }
                let ended = streams.into_iter().map(|(_, stream)| stream);
                for stream in ended.chain(unacknowledged) {
                    let request = stream.request;
                    if let Some((peer, frame)) = end_stream(request, stream.reply_to) {
                        outbox.cut_off(&peer, request, frame);
                    }
                }
                self.refuse_received(outbox, Default::default(), |peer, frame| {
                    self.refuse_handoff(peer, &frame)
                })
                .await;
                return intake_result.unwrap_or(Ok(()));
            }
            if !active && let Some(result) = intake_result.take() {
                return result;
            }
            let idle = streams.is_empty() && !imports.is_writing();
            let waiting = leases.as_ref().is_some_and(Reservations::has_reserved);
            let next_warm = warm.next(idle && waiting, || scheduler.submit_gpu_work());
            let next_sweep = leases.is_some().then(|| last_sweep + SWEEP_INTERVAL);
            let wake = next_warm.into_iter().chain(next_sweep).chain(drain_until);
            let wake = wake.min();
            tokio::select! {
                biased;
                () = shutdown.stop.cancelled(), if drain_until.is_none() => {
                    drain_until = Some(tokio::time::Instant::now() + shutdown.drain);
                    tracing::info!(
                        "decode role: stopping; draining {} stream(s) for up to {} s",
                        streams.len(),
                        shutdown.drain.as_secs()
                    );
                    if let Some(leases) = &mut leases {
                        // Behind the grants that are still queued.
                        reject(outbox, leases.cancel_reserved());
                    } else {
                        // Dropping the pinned intake releases its lock and the
                        // frame wait; the fresh future is never polled.
                        incoming.set(self.next_decode_handoff());
                        let mut intake = self.intake.lock().await;
                        for (_, (_, meta)) in intake.pending.drain() {
                            if let Some((peer, frame)) = refuse_incomplete_handoff(meta) {
                                outbox.push(&peer, After::Result, Ok(frame));
                            }
                        }
                    }
                    continue;
                }
                parsed = imports.parsed() => {
                    let leases = leases.as_mut().expect("native branch");
                    imports.start(scheduler, leases, outbox, parsed);
                }
                (peer, ticket, result) = async {
                    leases.as_mut().expect("native branch").completion().await
                }, if leases.is_some() && intake_result.is_none() => {
                    let leases = leases.as_mut().expect("native branch");
                    match result {
                        Ok(bytes) => {
                            self.handle_native_frame(
                                scheduler, leases, &mut streams, imports, outbox, peer, ticket.payload(bytes), true,
                            );
                        }
                        Err(e) => {
                            warn_refused(format_args!(
                                "NIXL read failed: {}",
                                loggable_peer_text(&e.to_string())
                            ));
                            let _ = leases.transition(
                                &peer, ticket, Phase::Cancelled, std::time::Instant::now(),
                            );
                            answer(outbox, &peer, Control::Reject(ticket.attempt));
                        }
                    }
                }
                // Keep receiving cancellations even at the batch limit, and
                // during the drain, where both paths refuse new handoffs.
                packet = self.transport.recv(), if (leases.is_some() || drain_until.is_some()) && intake_result.is_none() => {
                    let Ok((peer, frame)) = packet else {
                        intake_result = Some(Ok(()));
                        continue;
                    };
                    let refused = drain_until.and_then(|_| self.refuse_handoff(&peer, &frame));
                    if let Some((peer, refusal)) = refused {
                        outbox.push(&peer, After::Answer, Ok(refusal));
                    } else if let Some(leases) = &mut leases {
                        self.handle_native_frame(scheduler, leases, &mut streams, imports, outbox, peer, frame, false);
                    }
                }
                handoff = &mut incoming, if leases.is_none() && drain_until.is_none() && intake_result.is_none() && scheduler.can_admit_handoff() => {
                    let (meta, bytes) = match handoff {
                        Ok(Some(pair)) => pair,
                        // A broken frame ends intake, but earlier requests still
                        // own live slots. Drain them before returning the error.
                        end => {
                            intake_result = Some(end.map(|_| ()));
                            continue;
                        }
                    };
                    incoming.set(self.next_decode_handoff());
                    let (tx, rx) = mpsc::channel();
                    let stream = DecodeStream::new(meta.key(), meta.reply_to, rx, None);
                    match scheduler.ingest_handoff_as_active(
                        bytes,
                        meta.max_tokens as usize,
                        sampling_from_serializable(&meta.sampling),
                        meta.sampling.reasoning_budget,
                        meta.sampling.thinking_enter_block_on_start,
                        tx,
                    ) {
                        Ok(id) => {
                            streams.push((id, stream));
                            continue;
                        }
                        Err(e) => {
                            // An admission failure must not tear down other live requests.
                            let error = format!("decode role: ingest handoff: {e}");
                            outbox.push(&stream.reply_to, After::Result, stream.terminal(Some(error), None));
                        }
                    }
                    // Rejected pairs consume no slot. A permanently ready
                    // queue of them must not starve existing rows.
                    if streams.is_empty() {
                        continue;
                    }
                }
                // Behind the input: a slow peer whose sends end all the time must
                // not keep the loop from it. Each turn looks at the sends anyway.
                () = outbox.wait() => {}
                () = tokio::task::yield_now(), if !streams.is_empty() || imports.is_writing() => {}
                // The top of the loop does what is due then.
                () = async { tokio::time::sleep_until(wake.expect("a time")).await }, if wake.is_some() => {}
            }

            if let Some(leases) = &mut leases {
                imports.advance(scheduler, leases, outbox);
            }
            // Before the decode step, so that no answer waits for it.
            self.settle_sends(scheduler, leases.as_mut(), imports, &mut streams, outbox)
                .await;

            #[cfg(test)]
            if let Some(time) = TURN_TIME.get() {
                tokio::time::advance(time).await;
            }
            scheduler.decode_handoff_step();
            streams.retain_mut(|(id, stream)| {
                let live = stream.flush(*id, outbox);
                if !live {
                    // Nothing to do unless `flush` gave the stream up.
                    scheduler.cancel_handoff(*id);
                    stream.release(leases.as_mut());
                }
                live
            });
        }
    }
}

#[cfg(test)]
thread_local! {
    /// How long each turn of the decode role loop takes on this thread, by a
    /// paused clock.
    static TURN_TIME: std::cell::Cell<Option<std::time::Duration>> =
        const { std::cell::Cell::new(None) };
}

/// How often the decode role calls [`Reservations::sweep`].
const SWEEP_INTERVAL: std::time::Duration = std::time::Duration::from_secs(1);

/// Report a refused handoff. A peer can cause one per frame, so the warnings
/// have a budget and the rest is logged at debug.
pub(super) fn warn_refused(what: std::fmt::Arguments<'_>) {
    if handshake_warn_allowed(HandshakeWarnClass::HandoffPart) {
        tracing::warn!("{what}");
    } else {
        tracing::debug!("{what}");
    }
}

/// Report a request that this prefill node could not serve or answer. A peer can cause
/// one per request, so the warnings have a budget, like [`warn_refused`].
fn warn_request_failed(what: std::fmt::Arguments<'_>) {
    if handshake_warn_allowed(HandshakeWarnClass::RequestFailed) {
        tracing::warn!("{what}");
    } else {
        tracing::debug!("{what}");
    }
}

/// Queue `reply` for `peer`. If it carries a grant or asks for the next part, the
/// grant ends with a failed delivery.
fn answer(outbox: &mut Outbox, peer: &str, reply: Control) {
    let after = match reply {
        Control::Status(ticket, Phase::Reserved) | Control::Received(ticket, _) => {
            After::Grant(ticket)
        }
        _ => After::Answer,
    };
    outbox.push(peer, after, reply.encode());
}

/// Queue the rejection each `(peer, attempt)` is owed.
fn reject(outbox: &mut Outbox, refused: Vec<(String, u128)>) {
    for (peer, attempt) in refused {
        answer(outbox, &peer, Control::Reject(attempt));
    }
}

/// How long one small result frame or control reply may take. The bulk KV
/// transfer has its own, longer deadline.
const REPLY_LIMIT: std::time::Duration = std::time::Duration::from_secs(3);

// For a loop that has nothing else to do meanwhile, such as the prefill role. A
// peer that stops reading must not hold it for long. The decode role uses an
// `Outbox`, with the same deadline.
async fn send_reply(
    transport: &dyn Transport,
    peer: &str,
    message: TransportMessage,
) -> Result<()> {
    tokio::time::timeout(REPLY_LIMIT, transport.send(peer, message))
        .await
        .context("serving role: reply deadline exceeded")?
}

/// Each request has its own channel and wire sequence, independent of the
/// scheduler's row order and of when other requests finish.
struct DecodeStream {
    grant: Option<(String, Ticket)>,
    request: RequestKey,
    reply_to: String,
    rx: mpsc::Receiver<GenerateEvent>,
    next_sequence: u64,
    /// A token frame is in the outbox. Later tokens wait in `tokens` and share
    /// the next frame, so a slow router gets fewer and larger frames.
    sending: bool,
    tokens: Vec<String>,
    token_ids: Vec<i32>,
    /// The memory of `tokens` and `token_ids`.
    unsent: usize,
}

/// The unsent tokens one stream may hold, in bytes. That is about 30,000 tokens,
/// far more than a row decodes before a send fails.
const MAX_UNSENT: usize = 1 << 20;

impl DecodeStream {
    fn new(
        request: RequestKey,
        reply_to: String,
        rx: mpsc::Receiver<GenerateEvent>,
        grant: Option<(String, Ticket)>,
    ) -> Self {
        Self {
            grant,
            request,
            reply_to,
            rx,
            next_sequence: 1, // prefill owns sequence zero
            sending: false,
            tokens: Vec::new(),
            token_ids: Vec::new(),
            unsent: 0,
        }
    }

    /// Queue this tick's events, as the row `id`. Returns `false` once the last
    /// frame of the stream is queued.
    fn flush(&mut self, id: SequenceId, outbox: &mut Outbox) -> bool {
        let drained = drain_generation_events(&self.rx);
        let text: usize = drained.tokens.iter().map(String::len).sum();
        self.unsent += text + drained.tokens.len() * size_of::<(String, i32)>();
        self.tokens.extend(drained.tokens);
        self.token_ids.extend(drained.token_ids);
        let mut error = drained.error;
        let mut ended = drained.done || error.is_some();
        if !ended && self.sending {
            if self.unsent <= MAX_UNSENT {
                return true;
            }
            tracing::warn!(
                request_id = self.request.request_id,
                "decode role: stream cancelled, its router reads too slowly"
            );
            error = Some("the router reads the tokens too slowly".to_owned());
            ended = true;
        }
        let after = After::Stream(id, self.request);
        if !self.tokens.is_empty() {
            let count = self.tokens.len() as u64;
            let frame = ResultFrame {
                router_epoch: self.request.router_epoch,
                request_id: self.request.request_id,
                phase: ResultPhase::Continuation,
                tokens: std::mem::take(&mut self.tokens),
                token_ids: std::mem::take(&mut self.token_ids),
                start_sequence: self.next_sequence,
                done: false,
                error: None,
                generated_tokens: None,
                prompt_cache_enabled: None,
            };
            outbox.push(&self.reply_to, after, frame.encode());
            self.next_sequence += count;
            self.unsent = 0;
            self.sending = true;
        }
        // With a frame missing the request must not look complete. The router
        // hears of the loss once the outbox reports it.
        if ended && !outbox.is_lost(after) {
            let terminal = self.terminal(error, drained.completion_tokens);
            outbox.push(&self.reply_to, after, terminal);
        }
        !ended
    }

    /// The last frame. Only this one carries the request's decode count; the
    /// router adds the prefill node's first token (#387).
    fn terminal(
        &self,
        error: Option<String>,
        generated_tokens: Option<u64>,
    ) -> Result<TransportMessage> {
        ResultFrame {
            router_epoch: self.request.router_epoch,
            request_id: self.request.request_id,
            phase: ResultPhase::Continuation,
            tokens: Vec::new(),
            token_ids: Vec::new(),
            start_sequence: 0,
            done: true,
            error,
            generated_tokens,
            prompt_cache_enabled: None,
        }
        .encode()
    }

    /// End the grant of a stream that is over.
    fn release(&self, leases: Option<&mut Reservations>) {
        if let (Some(leases), Some((peer, ticket))) = (leases, &self.grant) {
            let now = std::time::Instant::now();
            let _ = leases.transition(peer, *ticket, Phase::Released, now);
        }
    }
}

/// The result of draining a finished generation channel: the text pieces, the
/// terminal flag, any error, and the worker's authoritative generated-token
/// count when a terminal [`GenerateEvent::Done`] was emitted (issue #387).
struct DrainedGeneration {
    /// Detokenized text pieces, in generation order.
    tokens: Vec<String>,
    /// Ids for the emitted pieces, with missing provenance encoded as `-1`.
    token_ids: Vec<i32>,
    /// `true` when a terminal [`GenerateEvent::Done`] was seen.
    done: bool,
    /// A generation error message, if one was emitted.
    error: Option<String>,
    /// The worker's authoritative count of model tokens generated for this half
    /// of the stream, taken from the terminal [`GenerateEvent::Done`]'s
    /// [`GenerationResult::completion_tokens`]. `None` when this half ended
    /// without a `Done` event (a prefill node that handed off mid-stream returns
    /// its single first token without a `Done`).
    ///
    /// [`GenerationResult::completion_tokens`]: crate::server::model_provider::GenerationResult::completion_tokens
    completion_tokens: Option<u64>,
}

/// Drain the events available after a synchronous prefill or decode tick.
/// The terminal `Done` event carries the worker's true model-token
/// count, which the caller forwards on the wire so the router can report exact
/// usage even for byte-fallback tokenizers (issue #387).
fn drain_generation_events(rx: &mpsc::Receiver<GenerateEvent>) -> DrainedGeneration {
    let mut tokens = Vec::new();
    let mut token_ids = Vec::new();
    let mut done = false;
    let mut error = None;
    let mut completion_tokens = None;
    while let Ok(event) = rx.try_recv() {
        match event {
            // b10621 sends a partial frame per decoded token, so a piece held
            // back by the stop matcher arrives as an empty string (#1477); a
            // drain that accumulates text has nothing to add for one.
            GenerateEvent::Token(t, meta) | GenerateEvent::TokenWithLogprobs(t, meta, _) => {
                if !t.is_empty() {
                    tokens.push(t);
                    token_ids.push(meta.token_id.unwrap_or(-1));
                }
            }
            GenerateEvent::Done(result) => {
                done = true;
                completion_tokens = Some(result.completion_tokens as u64);
            }
            // The prefill snapshot is a streaming-only detail of the native
            // completion route; a disaggregated drain has no frame to put it
            // on (#1441). Previews come from single-node decode loops only.
            GenerateEvent::Prefill(_) | GenerateEvent::Admitted | GenerateEvent::Preview(_) => {}
            GenerateEvent::RequestMemoryRejected(e) => error = Some(e.to_string()),
            GenerateEvent::Error(e) => error = Some(e),
        }
    }
    DrainedGeneration {
        tokens,
        token_ids,
        done,
        error,
        completion_tokens,
    }
}

/// A prefill-role work item the serving-role prefill loop turns into a handoff.
///
/// Carries a request's raw parts; the disaggregated path is text-only over the
/// pool-backed Fp16 families, so a request is fully described by its prompt
/// token ids, sampling policy, and per-request token budget. `response_tx` is
/// the channel the prefill node emits its first token on (the decode node emits
/// the continuation); `cancelled` is the client's cancellation flag, polled by
/// the scheduler to abort an orphaned sequence.
pub struct PrefillRoleRequest {
    /// The prompt token ids to prefill.
    pub prompt_tokens: Vec<i32>,
    /// Sampling policy for the request.
    pub sampling: SamplingConfig,
    /// Maximum tokens to generate (counted across the prefill first token and
    /// the decode continuation).
    pub max_tokens: usize,
    /// Output channel for the prefill node's half of the stream (the first
    /// sampled token).
    pub response_tx: std::sync::mpsc::Sender<GenerateEvent>,
    /// Client cancellation flag.
    pub cancelled: Arc<AtomicBool>,
}

/// The per-request coordination metadata a decode node pairs with an inbound
/// handoff frame.
///
/// The handoff frame carries the KV cache, the prompt token history, and the
/// prefill node's generated token(s). The request's budget, sampling policy,
/// and output stream stay with the node holding the client connection (the
/// router in a real deployment, the test harness in this in-process step), so
/// the decode loop supplies them alongside each frame.
pub struct DecodeRoleHandoff {
    /// Maximum tokens to generate (matches the originating request budget).
    pub max_tokens: usize,
    /// Sampling policy for the decode continuation.
    pub sampling: SamplingConfig,
    /// Output channel for the decode node's half of the stream (the
    /// continuation after the prefill node's first token).
    pub response_tx: std::sync::mpsc::Sender<GenerateEvent>,
}

/// Drive the prefill serving role to completion on a fresh current-thread tokio
/// runtime, binding the node's real TCP transport (#126 B3b1).
///
/// The model worker is a plain `std::thread` with no ambient tokio runtime, and
/// the role-loop future is `!Send` (the scheduler owns the per-process MLX
/// pool), so this builds a current-thread runtime and drives the loop on it via
/// `block_on` (a current-thread runtime accepts a `!Send` future; the transport
/// accept loop it spawns is `Send` and runs on the same runtime). `bind` is the
/// node's own listener config, `peer` the decode node it hands off to, and
/// `requests` the intake seam a networked request source feeds. When `ready` is
/// set, the bound local address is reported once the listener is up so a caller
/// that bound an ephemeral port can wire it as a peer (tests use this; the
/// worker passes `None`).
///
/// `dead_code` is allowed until the worker flip wires the live caller (B3b2);
/// the in-process two-node parity test drives it now.
#[allow(dead_code)]
pub(crate) fn serve_prefill_role_blocking(
    bind: TcpTransportConfig,
    peer: String,
    scheduler: &mut BatchScheduler,
    requests: tokio::sync::mpsc::Receiver<PrefillRoleRequest>,
    ready: Option<std::sync::mpsc::Sender<String>>,
) -> Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("serve prefill role: build current-thread runtime")?;
    runtime.block_on(async move {
        let transport = TcpTransport::bind(bind)
            .await
            .context("serve prefill role: bind transport")?;
        if let Some(ready) = ready {
            let _ = ready.send(transport.local_addr()?);
        }
        let coordinator =
            ServingCoordinator::new(ServingMode::PrefillOnly, Box::new(transport), peer);
        coordinator.run_prefill_role(scheduler, requests).await
    })
}

/// Drive the decode serving role to completion on a fresh current-thread tokio
/// runtime, binding the node's real TCP transport (#126 B3b1).
///
/// The decode counterpart of [`serve_prefill_role_blocking`]: `peer` is the
/// prefill node it is paired with and `handoffs` the per-request coordination
/// metadata the decode loop pairs with inbound frames. See that function for the
/// runtime and `ready` rationale.
///
/// `dead_code` is allowed until the worker flip wires the live caller (B3b2);
/// the in-process two-node parity test drives it now.
#[allow(dead_code)]
pub(crate) fn serve_decode_role_blocking(
    bind: TcpTransportConfig,
    peer: String,
    scheduler: &mut BatchScheduler,
    handoffs: tokio::sync::mpsc::Receiver<DecodeRoleHandoff>,
    ready: Option<std::sync::mpsc::Sender<String>>,
) -> Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("serve decode role: build current-thread runtime")?;
    runtime.block_on(async move {
        let transport = TcpTransport::bind(bind)
            .await
            .context("serve decode role: bind transport")?;
        if let Some(ready) = ready {
            let _ = ready.send(transport.local_addr()?);
        }
        let coordinator =
            ServingCoordinator::new(ServingMode::DecodeOnly, Box::new(transport), peer);
        coordinator.run_decode_role(scheduler, handoffs).await
    })
}

/// The transport config a disaggregated role binds for its role transport
/// (#2655): the node's `--serving-bind` address with cluster authentication
/// on, so every inbound connection runs the cluster handshake before a frame
/// reaches the role loop and every outbound connection (the prefill node's
/// handoff, each role's result frames) authenticates itself to its peer.
///
/// Used by: the model worker (`run_disaggregated_serving_role`) and the
/// coordinator tests, which build the config exactly as the worker does.
pub(crate) fn disaggregated_role_transport_config(
    bind: SocketAddr,
    cluster_auth: Arc<crate::distributed::ClusterAuth>,
) -> TcpTransportConfig {
    TcpTransportConfig {
        bind_address: bind.to_string(),
        auth: Some(cluster_auth),
        ..TcpTransportConfig::default()
    }
}

/// Drive a networked role loop on the calling thread, with a runtime of its own.
///
/// The transport's tasks run on that runtime's one worker thread. On the loop's
/// own thread they would only advance between decode steps, by one socket
/// buffer each, so active streams would starve an arriving KV payload: 1 GiB
/// took 12 s instead of 3 s beside a stream with 15 ms steps (#4304).
///
/// Dropping a runtime waits for its blocking pool, where a peer can leave a name
/// lookup that takes longer to fail than the worker has to exit: the
/// `decode_target` of a request may be a host name. The loop is done, so do not
/// wait.
fn block_on_role_loop(role_loop: impl Future<Output = Result<()>>) -> Result<()> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .context("serving role: build the role runtime")?;
    let result = runtime.block_on(role_loop);
    runtime.shutdown_background();
    result
}

/// Drive the prefill serving role over a real network transport on a fresh
/// runtime, returning when the transport closes (#126 B3b2a) or
/// once `shutdown` has run its course (#4263).
///
/// The live counterpart of [`serve_prefill_role_blocking`]: instead of an
/// in-process request channel, prefill requests arrive as
/// [`PrefillRequestFrame`] control frames over the bound transport and results
/// are returned over the network, so a model worker can run this directly. `bind`
/// is the node's own role-transport listener, `decode_peers` the node's
/// configured decode peers, whose first entry is the static handoff fallback used
/// when a request names no decode node. The allowlist a
/// router-chosen `decode_target` is validated against before this node connects to
/// it (issue #389) is read separately from the dedicated `MLXCEL_DECODE_ALLOWLIST`
/// env input (the full pool of router-selectable decode nodes); when that is unset
/// the prefill stays permissive-with-warning so balancing is never broken. When
/// `ready` is set the bound local address is reported once the listener is up
/// (tests learn an ephemeral port this way; the worker passes `None`).
///
/// [`PrefillRequestFrame`]: super::serving_protocol::PrefillRequestFrame
pub(crate) fn serve_prefill_role_networked_blocking(
    bind: TcpTransportConfig,
    decode_peers: Vec<SocketAddr>,
    scheduler: &mut BatchScheduler,
    checkpoint: native_handoff::Checkpoint<'_>,
    shutdown: &RoleShutdown,
    ready: Option<std::sync::mpsc::Sender<String>>,
) -> Result<()> {
    // A signal latched during the model load: do not hash the checkpoint or
    // announce a listener that closes again.
    if shutdown.stop.is_cancelled() {
        return Ok(());
    }
    block_on_role_loop(async move {
        let endpoint = if scheduler.handoff_supported() {
            let layout = native_handoff::layout(checkpoint, scheduler)?;
            Some(native_handoff::Endpoint::new(layout, &bind)?)
        } else {
            None
        };
        let transport = TcpTransport::bind(bind)
            .await
            .context("serve prefill role: bind transport")?;
        if let Some(ready) = ready {
            let _ = ready.send(transport.local_addr()?);
        }
        // The first configured decode peer is the static handoff fallback, used
        // when the router does not pick a decode node (issue #389).
        let static_peer = decode_peers
            .first()
            .map(|addr| addr.to_string())
            .unwrap_or_default();
        // The allowlist for router-chosen targets comes from the dedicated
        // MLXCEL_DECODE_ALLOWLIST full-pool env input, not from --decode-peers, so
        // it never rejects router-balanced targets. Unset stays permissive (issue
        // #389).
        let allowlist =
            decode_allowlist_from_env(std::env::var("MLXCEL_DECODE_ALLOWLIST").ok().as_deref());
        let mut coordinator =
            ServingCoordinator::new(ServingMode::PrefillOnly, Box::new(transport), static_peer)
                .with_decode_allowlist(allowlist);
        coordinator.native = endpoint;
        coordinator
            .run_prefill_role_networked(scheduler, shutdown)
            .await
    })
}

/// Drive the decode serving role over a real network transport on a fresh
/// runtime (#126 B3b2a).
///
/// Bind the native decode listener. Each grant belongs to its sending
/// prefill peer and carries the return listener for the continuation.
/// Unsupported models stay reachable but reject negotiation before KV.
/// Returns when the transport closes or once `shutdown` has run its course.
pub(crate) fn serve_decode_role_networked_blocking(
    bind: TcpTransportConfig,
    scheduler: &mut BatchScheduler,
    checkpoint: native_handoff::Checkpoint<'_>,
    shutdown: &RoleShutdown,
    ready: Option<std::sync::mpsc::Sender<String>>,
) -> Result<()> {
    // See `serve_prefill_role_networked_blocking`.
    if shutdown.stop.is_cancelled() {
        return Ok(());
    }
    block_on_role_loop(async move {
        let endpoint = if scheduler.handoff_supported() {
            let layout = native_handoff::layout(checkpoint, scheduler)?;
            Some(native_handoff::Endpoint::new(layout, &bind)?)
        } else {
            None
        };
        let transport = TcpTransport::bind(bind)
            .await
            .context("serve decode role: bind transport")?;
        if let Some(ready) = ready {
            let _ = ready.send(transport.local_addr()?);
        }
        let mut coordinator =
            ServingCoordinator::new(ServingMode::DecodeOnly, Box::new(transport), String::new());
        if endpoint.is_none() {
            return coordinator
                .reject_unsupported_handoffs(&shutdown.stop)
                .await;
        }
        coordinator.native = endpoint;
        coordinator
            .run_decode_role_networked(scheduler, shutdown)
            .await
    })
}

#[cfg(test)]
#[path = "coordinator_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "role_shutdown_tests.rs"]
mod role_shutdown_tests;

#[cfg(test)]
#[path = "role_parts_tests.rs"]
mod role_parts_tests;

#[cfg(test)]
#[path = "role_import_tests.rs"]
mod role_import_tests;

#[cfg(test)]
#[path = "router_epoch_tests.rs"]
mod router_epoch_tests;

#[cfg(test)]
#[path = "role_sends_tests.rs"]
mod role_sends_tests;
