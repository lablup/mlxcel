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

//! Model-free HTTP router front-end for disaggregated serving (#126 B3b2b).
//!
//! The router loads a tokenizer and chat template but never loads model
//! weights. Incoming `/v1/chat/completions` and `/v1/completions` requests are
//! tokenized, forwarded to a prefill node via [`PrefillRequestFrame`], and the
//! two-part result (prefill first token + decode continuation) is merged and
//! returned to the client as a streaming SSE response or a single JSON object.
//! Both endpoints share the [`start_handoff`] dispatch body (issue #200); they
//! differ only in request parsing (chat template vs raw `prompt`) and the
//! response chunk shape (chat-completion chunk vs text-completion chunk). The
//! text-completion path reuses the single-node [`CompletionResponse`] /
//! [`CompletionChunk`] serializers so its output is byte-identical to
//! single-node `/v1/completions` for the same prompt and sampling.
//!
//! # Architecture
//!
//! ```text
//! Client ---> RouterState ---> prefill node (PrefillRequestFrame)
//!                          <-- ResultFrame{FirstToken}
//!                          <-- ResultFrame{Continuation}
//!   <-- SSE or JSON ------
//! ```
//!
//! The router binds its own [`TcpTransport`] at `--serving-bind` so that both
//! the prefill and decode nodes can return their [`ResultFrame`]s to it. A
//! background demux task (`spawn_result_demux`) routes each incoming frame to
//! the per-request channel keyed by `request_id`.
//!
//! The transport must be bound with the cluster secret ([`RouterState::build`]
//! refuses an unauthenticated one), and the demux delivers a frame only when
//! its authenticated sender identity is one of the configured
//! `--prefill-peers` or `--decode-peers` addresses
//! ([`RouterState::accepts_result_from`], #2692): request ids are sequential,
//! so without the check any other holder of the secret (a pipeline stage that
//! shares it) could inject tokens into a client's response. The sender
//! identity is the peer's `--serving-bind` address as bound by the handshake
//! (an unspecified bind IP is replaced by the connection's source IP), so a
//! peer must be configured under the address it connects from. Only the IP
//! is proven; the port is the sender's claim, and it stays that way (#2714):
//! all members share one secret, so no handshake proof separates two secret
//! holders on one IP (proving a port needs per-process keys, a new identity
//! layer), accepting results only on router-dialed connections would need
//! reads on pooled outbound connections, which `TcpTransport` never does,
//! so the residual is an unconfigured secret holder sharing an IP with a
//! configured peer, already a member under the threat model. A member cannot
//! reach a request through a configured peer either, by handing it a sequence
//! whose metadata names this router: every result must carry the router's random
//! [`RouterEpoch`] (#4428), which only the nodes that serve its requests know.
//!
//! # Output filtering (issue #198)
//!
//! Every decode text piece (and the prefill first token) passes through the
//! same [`StreamFilter`] the single-node chat route uses, so model-specific
//! structural markers (`<think>`, `<|channel>`, tool-call delimiters, stray
//! turn tokens) never leak to the client and thinking content is routed to
//! `delta.reasoning_content` and, by default, an identical `delta.reasoning`
//! alias. Tool-call parsing (accumulate-then-parse into `tool_calls`) is NOT yet
//! supported on the router path: the router emits `content` and the configured
//! reasoning fields, and the filter suppresses tool-call delimiter markers.
//!
//! # Multi-node routing, health, and backpressure (issue #201)
//!
//! The router balances BOTH pools. It selects the prefill node with
//! `route_to_prefill` and the decode node with `route_to_decode`, then ships the
//! chosen decode node in [`PrefillRequestFrame`]'s `decode_target` so the prefill
//! node hands the KV cache to the router-balanced decode node rather than its own
//! static `--decode-peers` config (a frame without the field, from an older
//! router, leaves the prefill node on its config fallback). Both pools use a
//! round-robin strategy because the router has no live per-node load telemetry.
//!
//! Health and failover: a transport error when sending a prefill frame marks the
//! node unreachable, re-routes its in-flight requests via `handle_node_failure`,
//! and retries the request on a healthy node. A background [`spawn_health_monitor`]
//! task probes every peer's liveness (TCP connect), once at startup and then on
//! an interval, so a dead decode node (which the router never sends to directly)
//! is detected and skipped, and a recovered node is restored to online.
//!
//! Backpressure: every request first passes `apply_backpressure` admission
//! control; when the prefill queue is full or no prefill node is available, the
//! router returns HTTP 503 instead of dispatching. Before refusing with no
//! prefill node available while some are marked unreachable, admission re-probes those nodes through the
//! same per-node probe the monitor uses (single-flight, at most once per 250 ms
//! router-wide, 500 ms connect timeout) and admits the request if one accepts,
//! so a peer that came up after the last monitor cycle is not refused for up to
//! one probe interval (issue #2763). A full queue never triggers a probe.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use anyhow::Result;
use axum::body::Body;
use axum::extract::{State, rejection::JsonRejection};
use axum::http::{Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::distributed::backpressure::{BackpressureConfig, BackpressureMonitor};
use crate::distributed::config::{ClusterConfig, ClusterMeta, NodeConfig, NodeResources, NodeRole};
use crate::distributed::disaggregated::serving_protocol::{RequestKey, cancel_request};
use crate::distributed::disaggregated::{
    BackpressureAction, DisaggRoutingStrategy, PrefillRequestFrame, RequestRouter, ResultFrame,
    RouterConfig, RouterEpoch, StreamBridge, TokenEvent, TokenSource, control_parts,
    sampling_to_serializable,
};
use crate::distributed::handshake_warn::{HandshakeWarnClass, handshake_warn_allowed};
use crate::distributed::metrics::ClusterMetrics;
use crate::distributed::registry::{NodeRegistry, NodeStatus};
use crate::distributed::request_tracker::RequestId;
use crate::distributed::tcp_transport::TcpTransport;
use crate::distributed::transport::{Transport, TransportBackend};
use crate::server::ChatTemplateProcessor;
use crate::server::config::{
    LiveSettings, ReasoningBudgetOverride, ServerConfig, ServerGenerateOptions,
};
use crate::server::qwen4_output_markers::{ShapingText, ThinkControls, feed_with_provenance};
use crate::server::routes::parse_json_request;
use crate::server::runtime_settings::{self, KnobSpec, Rejected};
use crate::server::streaming::{SseKeepAlive, sse_response};
use crate::server::tool_calls::stream_filter::FilterOutput;
use crate::server::types::request::ChatCompletionRequest;
use crate::server::types::{CompletionChunk, CompletionRequest, CompletionResponse, ErrorResponse};
use crate::tokenizer::MlxcelTokenizer;

/// Timeout for waiting for the prefill first-token result and the decode
/// continuation from the serving nodes.
const HANDOFF_TIMEOUT_SECS: u64 = 120;

// ── Router state ─────────────────────────────────────────────────────────

/// Shared state for the disaggregated router front-end.
///
/// Injected into axum handlers via `axum::extract::State<Arc<RouterState>>`.
pub struct RouterState {
    /// Transport bound to the router's own `--serving-bind` address; receives
    /// [`ResultFrame`]s from the prefill and decode nodes. Always bound with
    /// the cluster secret ([`Self::build`] refuses anything else).
    pub transport: Arc<TcpTransport>,

    /// Demux map: `request_id -> per-request result channel sender`.
    /// Keyed by the same `u64` that goes into [`PrefillRequestFrame::request_id`].
    pub pending: Mutex<HashMap<u64, UnboundedSender<ResultFrame>>>,

    /// The authenticated sender identities the demux accepts a
    /// [`ResultFrame`] from: every `--prefill-peers` and `--decode-peers`
    /// address with its IP canonicalized. See [`Self::accepts_result_from`].
    pub(crate) result_senders: HashSet<SocketAddr>,

    /// Sent with every request and cancellation, and required in every result:
    /// see [`RouterEpoch`]. Never logged, and not part of `/router/stats`.
    pub(crate) epoch: RouterEpoch,

    /// Monotonically increasing counter used to assign unique request ids.
    pub next_id: AtomicU64,

    /// The router's own serving address (`host:port`), sent to prefill nodes as
    /// the `reply_to` in every [`PrefillRequestFrame`].
    pub reply_to: String,

    /// Request router used to select the prefill node for each request.
    pub router: RequestRouter,

    /// Registry of known prefill and decode nodes.
    pub registry: NodeRegistry,

    /// Prefill node addresses used as a fallback when the router returns an
    /// error (e.g. because all nodes appear loaded).
    pub prefill_fallback: Vec<SocketAddr>,

    /// Per-node count of dispatched requests, keyed by prefill node id
    /// (`prefill-<i>`). Exposed via `GET /router/stats` so an operator (and the
    /// multi-node E2E) can see the load spread across the prefill pool.
    pub prefill_hits: Mutex<HashMap<String, u64>>,

    /// Per-node count of dispatched requests, keyed by decode node id
    /// (`decode-<i>`). Exposed via `GET /router/stats`.
    pub decode_hits: Mutex<HashMap<String, u64>>,

    /// Chat template processor for rendering the prompt.
    pub chat_template: Arc<ChatTemplateProcessor>,

    /// Tokenizer matching the served model.
    pub tokenizer: Arc<MlxcelTokenizer>,

    /// Thinking controls inferred once from the served model.
    think_controls: Option<ThinkControls>,

    /// Model directory used to resolve derived language-bias token maps.
    pub model_path: PathBuf,

    /// Server configuration (used for default sampling params etc.).
    pub config: Arc<ServerConfig>,

    /// Immutable startup defaults used as the base of PATCH `replace`.
    pub startup_live: Arc<LiveSettings>,

    /// Atomically published request-settings snapshot. Writers serialize
    /// through the lock; readers only hold it long enough to clone the Arc.
    pub(crate) current_live: Arc<RwLock<Arc<LiveSettings>>>,

    /// Serializes PATCH transactions while derived settings are recomputed.
    pub(crate) settings_update_lock: Arc<Mutex<()>>,

    /// Maximum time to wait for each half of the disaggregated response.
    pub handoff_timeout: Duration,

    /// Peer-probe state shared by the health monitor and the admission
    /// re-probe: the single-flight gate and the connect-attempt counter.
    pub(crate) peer_probe: health::PeerProbe,
}

impl RouterState {
    /// Build a [`RouterState`] from resolved startup components.
    ///
    /// Registers every address from `config.prefill_peers` and
    /// `config.decode_peers` in the [`NodeRegistry`] as `Online` so
    /// `route_to_prefill` can find them, and as the only senders the result
    /// demux accepts frames from.
    ///
    /// Fails when `transport` was bound without the cluster secret: every
    /// frame the router acts on must come over an authenticated connection,
    /// and the sender check below relies on the handshake-bound identity.
    pub fn build(
        config: Arc<ServerConfig>,
        transport: Arc<TcpTransport>,
        reply_to: String,
        chat_template: Arc<ChatTemplateProcessor>,
        tokenizer: Arc<MlxcelTokenizer>,
        model_path: PathBuf,
    ) -> Result<Self> {
        if !transport.is_authenticated() {
            anyhow::bail!(
                "the disaggregated router requires a role transport bound with the cluster secret"
            );
        }
        let result_senders: HashSet<SocketAddr> = config
            .prefill_peers
            .iter()
            .chain(config.decode_peers.iter())
            .map(|addr| canonical_socket_addr(*addr))
            .collect();
        // Build a registry of ONLY the prefill and decode peers the router can
        // route to. The router itself is deliberately NOT registered: it is a
        // front-end, not an inference worker, so registering it (as Hybrid)
        // would make `route_to_prefill` eligible to select the router's own
        // address and route a request back to itself.
        let mut nodes = Vec::with_capacity(config.prefill_peers.len() + config.decode_peers.len());
        for (i, addr) in config.prefill_peers.iter().enumerate() {
            nodes.push(NodeConfig {
                id: format!("prefill-{i}"),
                address: *addr,
                role: NodeRole::Prefill,
                stage: None,
                rank: None,
                resources: NodeResources::default(),
            });
        }
        for (i, addr) in config.decode_peers.iter().enumerate() {
            nodes.push(NodeConfig {
                id: format!("decode-{i}"),
                address: *addr,
                role: NodeRole::Decode,
                stage: None,
                rank: None,
                resources: NodeResources::default(),
            });
        }
        let cluster = ClusterConfig {
            cluster: ClusterMeta {
                name: "mlxcel-router".to_string(),
                tensor_parallel_size: 1,
                pipeline_parallel_size: 1,
                transport_backend: TransportBackend::default(),
                secret_file: None,
            },
            nodes,
        };
        // `local_node_id` ("router") is intentionally absent from the node list,
        // so `from_config` marks every real peer `Joining`; flip them to `Online`
        // so routing can select them immediately (the router trusts its
        // `--prefill-peers` / `--decode-peers` config rather than probing).
        let registry = NodeRegistry::from_config(&cluster, "router");
        for node in &cluster.nodes {
            registry.set_node_status(&node.id, NodeStatus::Online);
        }

        // The router has no live per-node load or memory telemetry from the
        // worker pools, so the load-aware strategies (least-loaded /
        // memory-aware) would all collapse to "pick the first node" and never
        // balance. Round-robin is the strategy that actually spreads requests
        // across both pools with only the registry's online/offline view, which
        // is exactly what the router has. It picks both the prefill node and the
        // router-chosen decode node (issue #201).
        let router_config = RouterConfig {
            prefill_strategy: DisaggRoutingStrategy::RoundRobin,
            decode_strategy: DisaggRoutingStrategy::RoundRobin,
            ..RouterConfig::default()
        };
        let request_router = RequestRouter::new(
            router_config,
            registry.clone(),
            ClusterMetrics::new(),
            BackpressureMonitor::new(BackpressureConfig::default()),
        );

        let prefill_fallback = config.prefill_peers.clone();
        let mut startup_settings = config.live_settings();
        startup_settings.resolved_token_bias =
            crate::server::model_provider::model_worker::resolve_worker_token_bias(
                startup_settings.lang_bias_config.as_ref(),
                &tokenizer,
                &model_path,
            );
        let startup_live = Arc::new(startup_settings);
        let current_live = Arc::new(RwLock::new(startup_live.clone()));

        let think_controls = ThinkControls::for_tokenizer(
            chat_template.qwen4_segments().is_some(),
            &tokenizer.infer_thinking_markers_with_template(Some(chat_template.template_source())),
            &tokenizer,
        );

        Ok(Self {
            transport,
            pending: Mutex::new(HashMap::new()),
            result_senders,
            epoch: RouterEpoch::random(),
            next_id: AtomicU64::new(uuid::Uuid::new_v4().as_u128() as u64),
            reply_to,
            router: request_router,
            registry,
            prefill_fallback,
            prefill_hits: Mutex::new(HashMap::new()),
            decode_hits: Mutex::new(HashMap::new()),
            chat_template,
            tokenizer,
            think_controls,
            model_path,
            config,
            startup_live,
            current_live,
            settings_update_lock: Arc::new(Mutex::new(())),
            handoff_timeout: Duration::from_secs(HANDOFF_TIMEOUT_SECS),
            peer_probe: health::PeerProbe::default(),
        })
    }

    /// Whether a [`ResultFrame`] from the authenticated sender identity `from`
    /// (what the transport's `recv()` reports) may reach a request channel.
    ///
    /// `from` must parse as a socket address and, with its IP canonicalized,
    /// be one of the configured prefill or decode peer addresses; anything
    /// else (another cluster member that holds the secret, an unparseable
    /// identity) is refused. The identity the handshake binds is the sender's
    /// `--serving-bind` address with an unspecified IP replaced by the
    /// connection's source IP, so a multi-homed peer, or one bound to
    /// `0.0.0.0` that reaches the router over an interface other than the one
    /// in `--prefill-peers` / `--decode-peers`, has to be configured under the
    /// address it connects from.
    pub(crate) fn accepts_result_from(&self, from: &str) -> bool {
        from.parse::<SocketAddr>()
            .map(|addr| self.result_senders.contains(&canonical_socket_addr(addr)))
            .unwrap_or(false)
    }

    /// Clone one immutable settings snapshot without holding the lock across
    /// prompt rendering, network dispatch, or streaming.
    #[must_use]
    pub fn live(&self) -> Arc<LiveSettings> {
        self.current_live
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Select a prefill node for a request, returning both its registry id (when
    /// the router picked one) and the address to send the frame to.
    ///
    /// Tracks the request in the [`RequestRouter`] (so decode routing and
    /// failover can find it) and applies the configured load-balancing strategy.
    /// `allow_fallback` controls the degenerate path: on the first attempt it is
    /// `true`, so a router with no usable registry entry still dispatches to the
    /// first configured `--prefill-peers` address (`node_id` is then `None`,
    /// since no registry node backs it). On a failover retry it is `false`: the
    /// caller wants a real, routed, healthy node and treats "no node" as a clean
    /// failure rather than re-sending to a possibly-dead static address.
    fn select_prefill(
        &self,
        rid: &RequestId,
        prompt_len: usize,
        allow_fallback: bool,
    ) -> Result<PrefillTarget> {
        match self.router.route_to_prefill(rid.clone(), prompt_len) {
            Ok(node_id) => self
                .registry
                .get_node(&node_id)
                .map(|n| PrefillTarget {
                    node_id: Some(node_id.clone()),
                    addr: n.config.address.to_string(),
                })
                .ok_or_else(|| anyhow::anyhow!("routed prefill node {node_id} not in registry")),
            Err(_) if allow_fallback => self
                .prefill_fallback
                .first()
                .map(|a| PrefillTarget {
                    node_id: None,
                    addr: a.to_string(),
                })
                .ok_or_else(|| anyhow::anyhow!("no prefill node available")),
            Err(e) => Err(anyhow::anyhow!("no healthy prefill node: {e}")),
        }
    }

    /// Select a decode node for an already-tracked request (router-driven decode
    /// selection, issue #201). Returns the decode node's registry id and
    /// address, or `None` when no decode node could be routed (no decode peers
    /// registered, all unreachable, or the request is not tracked because the
    /// prefill selection took the static fallback). A `None` here makes the
    /// router omit `decode_target` so the prefill node falls back to its own
    /// `--decode-peers` config.
    fn select_decode(&self, rid: &RequestId) -> Option<DecodeTarget> {
        match self.router.route_to_decode(rid) {
            Ok(node_id) => self.registry.get_node(&node_id).map(|n| DecodeTarget {
                node_id,
                addr: n.config.address.to_string(),
            }),
            Err(_) => None,
        }
    }

    /// Move a tracked request to a terminal phase so the router does not leak it.
    ///
    /// Derives the router's string request id from the response id (the same
    /// derivation [`start_handoff`] uses) and marks the request completed or
    /// failed. Terminal entries are purged by [`spawn_health_monitor`]; without
    /// this the `Prefilling` / `Decoding` entry would live forever. A no-op when
    /// the id cannot be reconstructed or the request was never tracked.
    fn finalize_request(&self, response_id: &str, completed: bool) {
        let Some(rid) = RequestId::from_string(response_id.to_string()) else {
            return;
        };
        if completed {
            let _ = self.router.mark_completed(&rid);
        } else {
            let _ = self.router.mark_failed(&rid, "router request failed");
        }
    }
}

/// A selected prefill node: its registry id (`None` when the static fallback
/// address was used) and the address to send the [`PrefillRequestFrame`] to.
struct PrefillTarget {
    node_id: Option<String>,
    addr: String,
}

/// A selected decode node: its registry id and the address the router puts in
/// [`PrefillRequestFrame::decode_target`] for the prefill node to hand off to.
struct DecodeTarget {
    node_id: String,
    addr: String,
}

// ── Background demux task ────────────────────────────────────────────────

/// `addr` with its IP canonicalized (an IPv4-mapped IPv6 address becomes the
/// IPv4 address), the form both `result_senders` and the sender check use.
fn canonical_socket_addr(addr: SocketAddr) -> SocketAddr {
    SocketAddr::new(addr.ip().to_canonical(), addr.port())
}

/// Spawn a background task that forwards incoming [`ResultFrame`]s to the
/// per-request channels registered in `state.pending`.
///
/// A frame whose authenticated sender is not a configured prefill or decode
/// peer ([`RouterState::accepts_result_from`]) is dropped with a warn through
/// the handshake warning budget's router-drop class (#2692, its own class
/// since #2712 so a stream of such frames cannot push a secret-mismatch
/// warning to debug); the request it named then fails with the usual handoff
/// timeout, and the warn line is the diagnostic for a peer configured under
/// the wrong address.
///
/// A frame without the epoch of this router is dropped in the same way (#4428):
/// a configured peer sent it, but not in answer to a request of this router.
///
/// The task exits when the transport's receive loop returns an error (e.g.
/// on shutdown).
pub fn spawn_result_demux(state: Arc<RouterState>) {
    tokio::spawn(async move {
        while let Ok((from, msg)) = state.transport.recv().await {
            tracing::debug!(%from, "router demux: received a transport frame");
            if !state.accepts_result_from(&from) {
                const HINT: &str = "not a configured prefill or decode peer (check \
                                    --prefill-peers, --decode-peers and the sender's \
                                    --serving-bind)";
                if handshake_warn_allowed(HandshakeWarnClass::RouterDrop) {
                    tracing::warn!(?from, "router: dropping result frame: {HINT}");
                } else {
                    tracing::debug!(?from, "router: dropping result frame: {HINT}");
                }
                continue;
            }
            if let Ok((op, payload)) = control_parts(msg)
                && op == ResultFrame::OPERATION
            {
                // A frame that names no epoch does not decode.
                let frame = ResultFrame::decode(&payload).ok();
                let Some(frame) = frame.filter(|frame| frame.router_epoch == state.epoch) else {
                    const HINT: &str = "it does not name this router process (the sender may run \
                                        another mlxcel version: upgrade routers, prefill and \
                                        decode nodes together; or it answers a request from \
                                        before a restart of this router, or of another router)";
                    if handshake_warn_allowed(HandshakeWarnClass::RouterDrop) {
                        tracing::warn!(?from, "router: dropping result frame: {HINT}");
                    } else {
                        tracing::debug!(?from, "router: dropping result frame: {HINT}");
                    }
                    continue;
                };
                let request_id = frame.request_id;
                let delivered = state
                    .pending
                    .lock()
                    .unwrap()
                    .get(&request_id)
                    .map(|tx| tx.send(frame).is_ok())
                    .unwrap_or(false);
                tracing::debug!(request_id, delivered, "router demux: routed a result frame");
            }
        }
    });
}

// ── Background health monitor ────────────────────────────────────────────

#[path = "router_front_health.rs"]
mod health;

pub use health::spawn_health_monitor;

// ── HTTP handlers ─────────────────────────────────────────────────────────

/// GET /health
async fn router_health() -> &'static str {
    "ok"
}

/// Environment variable that opts the client-facing `GET /router/stats` into the
/// verbose (unredacted) view, including each node's raw `host:port` address
/// (issue #389).
const ROUTER_STATS_VERBOSE_ENV: &str = "MLXCEL_ROUTER_STATS_VERBOSE";

/// A registered node's identity for the `/router/stats` response. Carries the
/// stable router-assigned id and the raw address separately so the response
/// builder can redact the address on the public surface (issue #389).
struct StatsNode {
    id: String,
    role: String,
    status: String,
    address: String,
}

/// Whether the verbose (unredacted) `/router/stats` view is enabled, parsed from
/// the [`ROUTER_STATS_VERBOSE_ENV`] value (pure, for unit testing).
///
/// Truthy values are `1`, `true`, `yes`, `on` (case-insensitive, trimmed); any
/// other value, an empty string, or an unset variable keeps the redacted
/// default.
fn router_stats_verbose_from(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => {
            let v = v.trim();
            v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
                || v.eq_ignore_ascii_case("on")
        }
        None => false,
    }
}

/// Read [`ROUTER_STATS_VERBOSE_ENV`] from the process environment.
fn router_stats_verbose() -> bool {
    router_stats_verbose_from(std::env::var(ROUTER_STATS_VERBOSE_ENV).ok().as_deref())
}

/// Build the `/router/stats` JSON body, redacting raw node addresses unless
/// `verbose` is set (issue #389).
///
/// The redacted default reports each node's stable router-assigned id, role, and
/// health, plus the per-node dispatch counts and the [`RouterMetrics`] snapshot,
/// but never the raw `host:port`. That is enough for an operator (and the
/// multi-node E2E) to confirm the load spread and that a failed node is marked
/// unreachable, without disclosing the internal cluster topology to any client
/// that can reach the inference port. The `verbose` view (opt-in via
/// [`ROUTER_STATS_VERBOSE_ENV`]) adds the raw address back for trusted-segment
/// debugging. `addresses_redacted` tells the caller which view it received.
fn router_stats_body(
    nodes: &[StatsNode],
    prefill_hits: &HashMap<String, u64>,
    decode_hits: &HashMap<String, u64>,
    metrics: &crate::distributed::disaggregated::RouterMetrics,
    verbose: bool,
) -> serde_json::Value {
    let nodes_json: Vec<serde_json::Value> = nodes
        .iter()
        .map(|n| {
            let mut obj = serde_json::json!({
                "id": n.id,
                "role": n.role,
                "status": n.status,
            });
            if verbose {
                obj["address"] = serde_json::Value::String(n.address.clone());
            }
            obj
        })
        .collect();
    serde_json::json!({
        "metrics": metrics,
        "prefill_hits": prefill_hits,
        "decode_hits": decode_hits,
        "nodes": nodes_json,
        "addresses_redacted": !verbose,
    })
}

/// GET /router/stats
///
/// Report the router's load distribution and routing metrics (issue #201): the
/// per-node dispatch counts for the prefill and decode pools, the registered
/// nodes with their current health status, and the [`RouterMetrics`] snapshot.
/// An operator (and the multi-node E2E) uses this to confirm requests spread
/// across the pools and that a failed node is marked unreachable.
///
/// This endpoint is mounted on the same client-facing axum app as
/// `/v1/chat/completions`, so by default it redacts each node's raw `host:port`
/// to avoid disclosing the internal cluster topology to an unauthenticated
/// client that can reach the inference port (issue #389). The node ids
/// (`prefill-<i>` / `decode-<i>`) and the dispatch counts are stable opaque
/// labels, not addresses, so they stay. Set [`ROUTER_STATS_VERBOSE_ENV`] to opt
/// a trusted-segment deployment back into the full address view.
async fn router_stats(State(state): State<Arc<RouterState>>) -> Json<serde_json::Value> {
    let prefill_hits = state.prefill_hits.lock().unwrap().clone();
    let decode_hits = state.decode_hits.lock().unwrap().clone();
    let nodes: Vec<StatsNode> = state
        .registry
        .all_nodes()
        .into_iter()
        .map(|n| StatsNode {
            id: n.config.id,
            role: n.config.role.to_string(),
            status: n.status.to_string(),
            address: n.config.address.to_string(),
        })
        .collect();
    let verbose = router_stats_verbose();
    Json(router_stats_body(
        &nodes,
        &prefill_hits,
        &decode_hits,
        &state.router.metrics(),
        verbose,
    ))
}

#[derive(Serialize)]
struct RouterSettingsResponse {
    schema: Vec<KnobSpec>,
    current: Map<String, Value>,
    fingerprint: String,
}

#[derive(Serialize)]
struct RouterPatchSettingsResponse {
    applied: Map<String, Value>,
    rejected: Vec<Rejected>,
    current: Map<String, Value>,
    fingerprint: String,
}

fn router_settings_response(state: &RouterState) -> RouterSettingsResponse {
    let live = state.live();
    RouterSettingsResponse {
        schema: runtime_settings::schema(&state.config),
        current: runtime_settings::current(&live, &state.config),
        fingerprint: runtime_settings::fingerprint(&live),
    }
}

async fn router_get_settings(
    State(state): State<Arc<RouterState>>,
) -> Json<RouterSettingsResponse> {
    Json(router_settings_response(&state))
}

async fn router_patch_settings(
    State(state): State<Arc<RouterState>>,
    Json(body): Json<Value>,
) -> std::result::Result<Json<RouterPatchSettingsResponse>, (StatusCode, Json<Value>)> {
    let Value::Object(body) = body else {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "settings PATCH body must be a JSON object"})),
        ));
    };
    let (op, values) = runtime_settings::parse_patch_body(body)
        .map_err(|reason| (StatusCode::BAD_REQUEST, Json(json!({"error": reason}))))?;

    let update_state = state.clone();
    let (result, next, old_values) = tokio::task::spawn_blocking(move || {
        let _update_guard = update_state
            .settings_update_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = update_state.live();
        let mut result = runtime_settings::apply(
            &update_state.startup_live,
            &previous,
            op,
            &values,
            &update_state.config,
        );
        result.next.resolved_token_bias =
            crate::server::model_provider::model_worker::resolve_worker_token_bias(
                result.next.lang_bias_config.as_ref(),
                &update_state.tokenizer,
                &update_state.model_path,
            );
        let next = Arc::new(result.next.clone());
        let old_values = runtime_settings::mutable_values(&previous);
        let mut guard = update_state
            .current_live
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = next.clone();
        (result, next, old_values)
    })
    .await
    .map_err(|error| {
        tracing::error!("router settings update task failed: {error}");
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "settings update failed"})),
        )
    })?;
    let new_values = runtime_settings::mutable_values(&next);
    for (name, new_value) in &new_values {
        let old_value = old_values.get(name).cloned().unwrap_or(Value::Null);
        if old_value == *new_value {
            continue;
        }
        tracing::info!(
            setting = name,
            old = %old_value,
            new = %new_value,
            "live server setting updated"
        );
    }
    Ok(Json(RouterPatchSettingsResponse {
        applied: result.applied,
        rejected: result.rejected,
        current: runtime_settings::current(&next, &state.config),
        fingerprint: runtime_settings::fingerprint(&next),
    }))
}

/// API-key middleware for the disaggregated HTTP front. It uses the same
/// credential parsing and public-path set as the single-model application.
async fn router_api_key_auth(
    State(state): State<Arc<RouterState>>,
    request: Request<Body>,
    next: Next,
) -> Response {
    if state.config.api_keys.is_empty() || super::app::is_public_endpoint(request.uri().path()) {
        return next.run(request).await;
    }
    match super::auth::presented_credential(request.headers()) {
        Some(presented) if state.config.api_keys.accepts(presented) => next.run(request).await,
        _ => super::auth::unauthorized_response(),
    }
}

/// POST /v1/chat/completions
async fn router_chat_completions(
    State(state): State<Arc<RouterState>>,
    request: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let request = match parse_json_request(request) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    let live = state.live();
    match route_chat(state, live, request).await {
        Ok(resp) => resp,
        Err(e) => (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

/// Apply router-level admission control before dispatching (issues #201,
/// #2763).
///
/// Consults [`RequestRouter::apply_backpressure`]. When the prefill queue is at
/// capacity (`Reject`) or no prefill node is currently available (`Queue`, e.g.
/// every prefill node is marked unreachable or at critical load), the router has nowhere to send the
/// request and no async queue to park it in, so it returns HTTP 503 instead of
/// attempting a doomed dispatch. `Accept` returns `None` and the caller proceeds
/// exactly as before, so the healthy path is unchanged.
///
/// A `Queue` verdict while some prefill node is marked unreachable may be stale:
/// the node can have come up after the last monitor cycle. In that case the
/// unreachable prefill nodes are re-probed first (bounded and single-flight,
/// see [`health::reprobe_unreachable_prefill`]) and the verdict is taken again,
/// so the request is refused only if no node came back. `Reject` never probes.
async fn admission_reject(state: &Arc<RouterState>) -> Option<Response> {
    let action = match state.router.apply_backpressure() {
        BackpressureAction::Queue if health::has_unreachable_prefill(state) => {
            health::reprobe_unreachable_prefill(state).await;
            state.router.apply_backpressure()
        }
        action => action,
    };
    match action {
        BackpressureAction::Accept => None,
        BackpressureAction::Queue => Some(service_unavailable(
            "all serving nodes are at capacity or unreachable; retry shortly",
        )),
        BackpressureAction::Reject(reason) => Some(service_unavailable(&format!(
            "router rejected request: {reason}"
        ))),
    }
}

/// Build an HTTP 503 JSON error response for a backpressure rejection.
fn service_unavailable(message: &str) -> Response {
    (
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        Json(serde_json::json!({
            "error": {"message": message, "type": "service_unavailable"}
        })),
    )
        .into_response()
}

fn has_declared_media(media: super::media::MediaRequestMetadata) -> bool {
    media.declared_images > 0 || media.declared_audio > 0 || media.declared_videos > 0
}

/// Whether the inbound body names any media part, asked of the request itself
/// rather than of the resolver's output.
///
/// [`has_declared_media`] answers the same question from
/// `MediaRequestMetadata`, which only exists after
/// `prepare_chat_request_with_cache` has already downloaded every `image_url`
/// and `input_audio` payload and opened every `video_url`. The router is
/// text-only for every checkpoint behind it, so that download can never be
/// used for anything; refusing from the request keeps a text-only front from
/// fetching a URL a client named. The single-node routes refuse at the same
/// point for the same reason (`media_capability_rejection`).
fn request_declares_media(request: &ChatCompletionRequest) -> bool {
    !request.image_urls().is_empty()
        || !request.audio_inputs().is_empty()
        || !request.video_urls().is_empty()
}

/// Reject a request that explicitly sets `ignore_eos: true` (#3386).
///
/// The suppression is a token bias synthesized at scheduler admission from the
/// model's end-of-generation ids, and neither the prefill frame nor the decode
/// sampling mirror carries the flag, so the handoff would stop at EOS anyway.
/// Reject instead of silently dropping a field the single-node routes honor,
/// as the `logprobs` and `response_format` guards do. An absent field or an
/// explicit `false` asks for nothing the handoff cannot reproduce.
fn reject_request_ignore_eos(ignore_eos: Option<bool>, route: &str) -> Option<Response> {
    (ignore_eos == Some(true)).then(|| {
        ErrorResponse::new(
            format!("the disaggregated router does not support ignore_eos on {route}"),
            "invalid_request_error",
        )
        .into_response()
    })
}

/// Core chat routing logic: tokenizes, sends to prefill, merges result.
async fn route_chat(
    state: Arc<RouterState>,
    live: Arc<LiveSettings>,
    request: ChatCompletionRequest,
) -> Result<Response> {
    // Admission control first: reject with 503 when the cluster cannot take the
    // request (issue #201), before spending work on template rendering.
    if let Some(resp) = admission_reject(&state).await {
        return Ok(resp);
    }

    // The router and single-node chat fronts share these guards so invalid
    // tool choices and oversized tool arrays cannot reach template rendering.
    if let Err(message) = super::routes::chat::validate_chat_tool_inputs(&request) {
        return Ok(ErrorResponse::new(message, "invalid_request_error").into_response());
    }

    // The same frame limitation means a forced `tool_choice` (#1319) cannot be
    // grammar-forced on this path either. Unlike `response_format`, that form
    // is still meaningfully enforced without a grammar (the narrowed tool list
    // and the injected instruction reach the rendered prompt), and rejecting
    // it would refuse a request the router accepted before, so it proceeds as
    // instruction-only enforcement and says so once per request.
    if request
        .tool_choice
        .as_ref()
        .is_some_and(|choice| choice.is_forced())
    {
        tracing::warn!(
            target: "mlxcel::tool_calls",
            tool_choice = request.tool_choice.as_ref().map(|choice| choice.mode()),
            "forced tool_choice on the disaggregated router is enforced through the prompt \
             only; the grammar constraint cannot travel to the decode node"
        );
    }

    // PrefillRequestFrame cannot carry a compiled structured-output
    // constraint to the decode node. Reject rather than return unconstrained
    // output for a request that explicitly asked for structured output.
    if super::routes::chat::response_format_requests_constraint(request.response_format.as_ref()) {
        return Ok(ErrorResponse::new(
            "the disaggregated router does not support response_format (structured output) on /v1/chat/completions",
            "invalid_request_error",
        )
        .into_response());
    }
    if let Some(resp) = reject_request_ignore_eos(request.params.ignore_eos, "/v1/chat/completions")
    {
        return Ok(resp);
    }

    let effective_max_tokens = crate::server::request_options::resolve_server_max_tokens_with_live(
        &state.config,
        &live,
        request.params.max_tokens,
    );
    let raw_budget = crate::server::thinking_budget::pick_budget_alias(
        request.params.thinking_budget_tokens,
        request.params.thinking_token_budget,
        request.params.thinking_budget,
    );
    let effective_budget = match crate::server::thinking_budget::resolve_request_budget(
        raw_budget,
        live.reasoning_budget,
        effective_max_tokens,
    ) {
        Ok(budget) => budget,
        Err(error) => {
            return Ok(
                ErrorResponse::new(error.to_string(), "invalid_request_error").into_response(),
            );
        }
    };

    // Reject multimodal requests before rendering: the disaggregated path is
    // text-only for pool-backed Fp16 families, and the render below is also
    // what resolves media, so refusing afterwards would mean fetching first.
    if request_declares_media(&request) {
        anyhow::bail!("the disaggregated router supports text-only requests");
    }

    // Refuse the Kimi K3 native chat format before rendering anything (#1338).
    // The check below on `prepared.prompt_token_ids` is the same refusal, but
    // it can only fire when the native renderer was attached to this state; a
    // router built without that attachment would render through the generic
    // template instead and hand `start_handoff` a prompt string, which
    // `MlxcelTokenizer::encode` tokenizes with special parsing on. A `<|open|>`
    // written into a message body would then become the real control id.
    //
    // The gate is the vocabulary family rather than
    // `kimi_k3_control_ids()`, which is all-or-nothing across six spellings
    // and reports `None` for a checkpoint that names only some of them. That
    // is exactly the checkpoint whose control block is still populated (and so
    // still recognized by `encode`) while no renderer exists to keep user text
    // away from it, so keying on the ids would fail open on the one input that
    // needs the refusal most.
    if state
        .tokenizer
        .tiktoken()
        .is_some_and(|t| t.family() == crate::tokenizer::TiktokenFamily::KimiK3)
    {
        anyhow::bail!(
            "the disaggregated router does not support the Kimi K3 native chat format: its \
             pre-rendered prompt token ids cannot be carried to a remote worker"
        );
    }

    // A Qwen4 tiktoken vocabulary with no data-segment encoder (issue #3770)
    // is refused by request preparation below; checked here too so the
    // router never renders such a prompt at all.
    // Keyed on the vocabulary family, like the K3 guard above, so it does
    // not depend on a flag only the startup path sets.
    let has_qwen4_segments = state.chat_template.qwen4_segments().is_some();
    if state
        .tokenizer
        .tiktoken()
        .is_some_and(|t| t.family() == crate::tokenizer::TiktokenFamily::Qwen4)
        && !has_qwen4_segments
    {
        anyhow::bail!(
            "Qwen4 chat: the loaded tokenizer cannot encode message text as data; the \
             disaggregated router refuses rather than forwarding a flat prompt"
        );
    }

    // Render the chat template.
    let thinking_markers = state
        .tokenizer
        .infer_thinking_markers_with_template(Some(state.chat_template.template_source()));
    let prepared = match super::chat_request::prepare_chat_request_with_cache_and_video_allowlist(
        &state.chat_template,
        &request,
        live.chat_template_kwargs.as_ref(),
        false,
        super::chat_request::HistoryBoundaryRender::Off,
        !state.config.no_prefill_assistant,
        &thinking_markers,
        // The disaggregated router rejects every declared media input before
        // preparation, so it has no video allowlist to consult.
        &[],
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(err) => {
            if super::chat_template::template_rejection_message(&err).is_some() {
                return Ok(
                    ErrorResponse::new(err.to_string(), "invalid_request_error").into_response()
                );
            }
            return Err(anyhow::anyhow!("{err}"));
        }
    };

    // Backstop for the check above: the resolver reports declared counts, so a
    // future translation step that synthesized a media part after the request
    // was inspected would still be refused rather than silently dropped.
    if has_declared_media(prepared.media) {
        anyhow::bail!("the disaggregated router supports text-only requests");
    }

    // Only Qwen4 data-segment IDs may bypass flat tokenization. Native
    // renderers take precedence during preparation, so retain their refusal
    // even if a state also has a Qwen4 segment encoder attached.
    if prepared.prompt_token_ids.is_some()
        && (!has_qwen4_segments
            || state.chat_template.kimi_k3().is_some()
            || state.chat_template.deepseek_vl2.is_some())
    {
        anyhow::bail!(
            "the disaggregated router does not support native chat formats (Kimi K3, \
             DeepSeek-VL2): their pre-rendered prompt token ids cannot be carried to a remote worker"
        );
    }

    // A visible assistant prefill has started the content (#4082).
    let content_started = prepared.continues_content();
    let prompt = prepared.prompt;

    // Stream filter (issue #198): mirror the single-node chat route, including
    // the primed-open-thinking start state when the rendered prompt ends
    // inside an open thinking block (enable_thinking=true templates), so the
    // model's first emitted tokens route to `reasoning_content`.
    let primed_open_thinking =
        super::routes::chat::is_prompt_primed_open_thinking(&thinking_markers, &prompt);
    // The family the prompt primed, for the #1470 delimiter echo below.
    let primed_close_marker =
        super::routes::chat::primed_open_thinking_close_marker(&thinking_markers, &prompt);
    // #2394: GLM-4.1V-Thinking's `<answer>` wrapper, as on the single-node
    // route.
    let answer_wrapper = crate::server::tool_calls::answer_wrapper_enabled(&state.tokenizer);
    // The configuration a non-streamed reply is replayed with (#4082):
    // primed state, `<answer>` wrapper (#2394), and a visible assistant
    // prefill's started content. The router parses no tool calls.
    let reply_config =
        crate::server::tool_calls::ReplyFilterConfig::new(None, primed_open_thinking)
            .with_answer_wrapper(answer_wrapper)
            .with_content_started(content_started);
    let stream_filter = reply_config.stream_filter();

    // b10621 chat-parsing and reasoning-placement settings (issue #1447). This
    // route serves the same `/v1/chat/completions` as the single-node one, so
    // it has to honour them too: without this a disaggregated deployment would
    // report thoughts in `reasoning_content` whatever `--reasoning-format`
    // said, and `--skip-chat-parsing` would do nothing at all.
    let skip_chat_parsing = state.config.skip_chat_parsing;
    let reasoning_format = state.config.reasoning_format;
    let reasoning_alias_field = state.config.reasoning_alias_field;

    // Resolve sampling and token budget using the same defaults as the
    // model worker.
    //
    // Loop-detection amplifier signal (issues #967 and #977): the same
    // tool-shaped prompt derivation as the single-node chat route.
    //
    let amplified = crate::server::request_options::chat_carries_loop_amplifier(&request);
    let mut opts = super::routes::chat::build_generate_options_with_live(
        &request.params,
        &state.config,
        &live,
        amplified,
    );
    opts.reasoning_budget = ReasoningBudgetOverride::Explicit(effective_budget);
    opts.thinking_enter_block_on_start = primed_open_thinking;
    // Not yet carried by the prefill frame's sampling payload, so the decode
    // side of a disaggregated handoff still forces the pair's close for a
    // primed variant (out of scope for #3321).
    opts.thinking_primed_close = primed_close_marker.clone();

    // Assign a request id and dispatch the prefill request through the shared
    // tokenize -> select_prefill -> send body (issue #200). The chat id scheme
    // (`chatcmpl-<n>`) is preserved exactly.
    let request_id = state.next_id.fetch_add(1, Ordering::Relaxed);
    let request_id_str = format!("chatcmpl-{request_id}");
    let (prompt_tokens, rx, mut guard) = start_handoff(
        &state,
        &prompt,
        prepared.prompt_token_ids,
        request_id,
        &request_id_str,
        &opts,
    )
    .await?;

    if request.stream {
        // Streaming: spawn a task that drives the handoff and feeds SSE events
        // into an unbounded channel; return the SSE response immediately. The
        // optional trailing usage chunk mirrors the router's own
        // `/v1/completions` streaming path and single-node chat (issue #398).
        let include_usage = wants_stream_usage(&request);
        let router_cache_enabled = state.config.prompt_cache.is_enabled();
        let (chunk_tx, chunk_rx) =
            tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let state2 = state.clone();
        let request_id_str2 = request_id_str.clone();
        let model = request.model.clone();
        let handoff_timeout = Duration::from_secs(live.timeout_seconds);
        let max_tokens = opts.max_tokens;

        let mut filter = stream_filter;
        let primed_close_owned = primed_close_marker.clone();
        tokio::spawn(async move {
            let _ = chunk_tx.send(Ok(sse_event(&chat_chunk_initial(&request_id_str2, &model))));

            // #1470: the same thinking-delimiter echo the single-node route
            // runs, so a disaggregated `--reasoning-format none` stream carries
            // the tags too. A `Mutex` rather than a `RefCell` because the
            // spawned future must stay `Send`.
            let thinking_echo = std::sync::Mutex::new(
                super::routes::chat::ThinkingDelimiterEcho::new(primed_close_owned.as_deref()),
            );
            // What the client received, for `reasoning_only` on the finish
            // chunk (#2729): single node records the same two flags from the
            // chunks it sends. Atomics because the spawned future must stay
            // `Send`.
            let saw_content = AtomicBool::new(false);
            let saw_reasoning_content = AtomicBool::new(false);
            let emit_filtered = |emit: FilterOutput| {
                // The thoughts-in-content form (`none` / `deepseek-legacy`),
                // delimiters and post-close gap included, built by the same
                // helper as the single-node route (#1470, #2464).
                let thoughts = if reasoning_format.keeps_thoughts_in_content() {
                    match thinking_echo.lock() {
                        Ok(mut echo) => echo.thoughts_in_content(&emit),
                        Err(_) => None,
                    }
                } else {
                    None
                };
                // `--reasoning-format` decides where the thoughts go, the
                // same way the single-node route decides it.
                if let Some(reasoning) = emit.reasoning
                    && !reasoning.is_empty()
                    && reasoning_format.emits_reasoning_content()
                {
                    saw_reasoning_content.store(true, Ordering::Relaxed);
                    let _ = chunk_tx.send(Ok(sse_event(&chat_chunk_reasoning(
                        &request_id_str2,
                        &model,
                        &reasoning,
                        reasoning_alias_field,
                    ))));
                }
                if let Some(text) = thoughts {
                    if !text.is_empty() {
                        saw_content.store(true, Ordering::Relaxed);
                    }
                    let _ = chunk_tx.send(Ok(sse_event(&chat_chunk_content(
                        &request_id_str2,
                        &model,
                        &text,
                    ))));
                }
                if let Some(content) = emit.content
                    && !content.is_empty()
                {
                    saw_content.store(true, Ordering::Relaxed);
                    let _ = chunk_tx.send(Ok(sse_event(&chat_chunk_content(
                        &request_id_str2,
                        &model,
                        &content,
                    ))));
                }
            };

            // `frame_counted` is the emitted-piece fallback count; the resolved
            // count below prefers the worker's authoritative model-token count
            // (issue #387) so the finish_reason matches single-node even for
            // byte-fallback tokenizers.
            let mut frame_counted = 0usize;
            // The handoff text verbatim, single node's `result.text`.
            let mut raw = String::new();
            let mut rx = rx;
            let drive = drive_handoff_result(
                &mut rx,
                &request_id_str2,
                handoff_timeout,
                max_tokens,
                |text, token_id| {
                    frame_counted += 1;
                    raw.push_str(text);
                    // `--skip-chat-parsing` forces a pure content parser, so
                    // the filter is bypassed and the piece is emitted verbatim.
                    if skip_chat_parsing {
                        emit_filtered(FilterOutput {
                            content: Some(text.to_owned()),
                            reasoning: None,
                            suppressed_positions: 0,
                            consumed_positions: 1,
                            thinking_open: None,
                            thinking_close: None,
                            post_thinking_gap: None,
                        });
                    } else {
                        let controls = state2.think_controls.as_ref();
                        emit_filtered(feed_with_provenance(controls, &mut filter, text, token_id));
                    }
                },
            );
            let result = tokio::select! {
                _ = chunk_tx.closed() => return,
                outcome = drive => outcome,
            };

            // Flush any text still buffered inside the filter (e.g. an
            // unterminated partial delimiter match at end of stream).
            emit_filtered(filter.flush());

            let completed = result.is_ok();
            // Resolve the authoritative completion-token count on success (issue
            // #387); `None` on a handoff failure, which also means "stop" for
            // `finish_reason` and no usage chunk below (issue #398), matching
            // the router's own `/v1/completions` streaming path.
            let completion_tokens = result
                .as_ref()
                .ok()
                .map(|outcome| resolve_completion_tokens(outcome, frame_counted, max_tokens));
            // Mirror single-node chat: "length" when the whole token budget was
            // generated, else "stop". On a handoff failure finish as "stop"
            // alongside the visible error delta emitted just above.
            let finish_reason = match completion_tokens {
                Some(n) if n >= max_tokens => "length",
                _ => "stop",
            };
            // The worker's prompt-cache report decides `prompt_tokens_details`
            // (#2715); an older prefill node leaves it to the router's flag.
            let cache_enabled = result.as_ref().map_or(router_cache_enabled, |outcome| {
                outcome.reports_prompt_cache(router_cache_enabled)
            });
            // Single node's rule (#2729); a handoff error generated nothing
            // to ask the question about, as on single node.
            let reasoning_only = completed
                && super::routes::chat::stream_reasoning_only(
                    &raw,
                    saw_content.load(Ordering::Relaxed),
                    saw_reasoning_content.load(Ordering::Relaxed),
                    finish_reason,
                );
            if let Err(e) = result {
                let _ = chunk_tx.send(Ok(sse_event(&chat_chunk_error(
                    &request_id_str2,
                    &model,
                    &e.to_string(),
                ))));
            }
            let _ = chunk_tx.send(Ok(sse_event(&chat_chunk_finish(
                &request_id_str2,
                &model,
                finish_reason,
                reasoning_only,
            ))));

            // Emit the usage chunk only on success, matching single-node
            // `stream_chat_completion` (`if include_usage && let Ok(ref r) =
            // result`) and the router's own `/v1/completions` streaming path.
            // On a handoff failure (`completion_tokens` is `None`) no usage
            // chunk is sent.
            if include_usage && let Some(completion_tokens) = completion_tokens {
                let _ = chunk_tx.send(Ok(sse_event(&chat_chunk_usage(
                    &request_id_str2,
                    &model,
                    prompt_tokens,
                    completion_tokens,
                    cache_enabled,
                ))));
            }
            let _ = chunk_tx.send(Ok(Event::default().data("[DONE]")));

            guard.completed = completed;
            drop(guard);
        });

        // Go through the shared constructor rather than assembling
        // `Sse::new(..).keep_alive(..)` here (#1107). These streams do not come
        // from `sse_channel`, so the newtype is built directly, but the attach
        // itself is the one every route uses. The interval is the shared
        // `SSE_KEEPALIVE_INTERVAL_SECS` rather than the `KeepAlive::default()`
        // these sites used to take (#1105); both are 15s under axum 0.7.9, so
        // neither change moves behaviour today.
        Ok(sse_response(
            UnboundedReceiverStream::new(chunk_rx),
            SseKeepAlive::default_for_long_prefill(),
        ))
    } else {
        // Non-streaming: collect the generated text verbatim, then shape it
        // exactly as the single-node no-tools path does (#2715), and return a
        // single JSON object with `content`, `reasoning_content` when present,
        // and a `usage` block matching single-node's `ChatCompletionResponse`
        // shape (issue #398).
        let mut raw = String::new();
        let controls = state.think_controls.as_ref().filter(|_| !skip_chat_parsing);
        let mut control_ranges = Vec::new();
        let mut frame_counted = 0usize;
        let mut rx = rx;
        let r = drive_handoff_result(
            &mut rx,
            &request_id_str,
            Duration::from_secs(live.timeout_seconds),
            opts.max_tokens,
            |text, token_id| {
                frame_counted += 1;
                if let Some(range) =
                    controls.and_then(|c| c.marker_range(text, token_id, raw.len()))
                {
                    crate::server::qwen4_output_markers::append_structural_range(
                        &mut control_ranges,
                        range,
                    );
                }
                raw.push_str(text);
            },
        )
        .await;
        guard.completed = r.is_ok();
        drop(guard);
        let outcome = r?;
        // Mirror single-node chat finish_reason: "length" when the whole
        // token budget was generated, else "stop", using the worker's
        // authoritative count when present (issue #387). The same resolved
        // count feeds `usage.completion_tokens` below (issue #398).
        let completion_tokens = resolve_completion_tokens(&outcome, frame_counted, opts.max_tokens);
        let finish_reason = if completion_tokens >= opts.max_tokens {
            "length"
        } else {
            "stop"
        };
        let shaped = shape_router_chat_reply(
            &raw,
            controls,
            &control_ranges,
            skip_chat_parsing,
            &reply_config,
            reasoning_format,
        );
        // Single node's rule (#2729). `--skip-chat-parsing` shapes no
        // reasoning, so the flag stays false there.
        let reasoning_only = super::routes::chat::log_if_reasoning_only(
            &raw,
            &shaped.content,
            shaped.reasoning_content.as_deref(),
            completion_tokens,
            finish_reason,
        );
        Ok(Json(chat_completion_json(
            &request_id_str,
            &request.model,
            &shaped.content,
            shaped.reasoning_content.as_deref().unwrap_or_default(),
            reasoning_alias_field,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            outcome.reports_prompt_cache(state.config.prompt_cache.is_enabled()),
            reasoning_only,
        ))
        .into_response())
    }
}

/// The router's non-stream chat reply from the handoff's raw generated text
/// (#2715).
///
/// `--skip-chat-parsing` returns the text verbatim, as single node does
/// (`chat.rs` returns `result.text` before any shaping). Otherwise the reply
/// goes through [`super::routes::chat::shape_plain_chat_reply_with`], the
/// single-node no-tools shaping, so the router's `content` and
/// `reasoning_content` are the bytes single node returns for the same
/// generation (a SentencePiece `" Café"` becomes `"Café"` on both). Since
/// #4082 the streamed reply is trimmed the same way, by the same filter.
fn shape_router_chat_reply(
    raw: &str,
    controls: Option<&ThinkControls>,
    control_ranges: &[Range<usize>],
    skip_chat_parsing: bool,
    config: &crate::server::tool_calls::ReplyFilterConfig<'_>,
    reasoning_format: crate::server::ReasoningFormat,
) -> crate::server::ShapedResponse {
    if skip_chat_parsing {
        return crate::server::ShapedResponse {
            content: raw.to_owned(),
            reasoning_content: None,
        };
    }
    let shaping = ShapingText::from_control_ranges(controls, raw, control_ranges);
    let mut shaped = {
        let _scope = shaping.parse_scope();
        super::routes::chat::shape_plain_chat_reply_with(&shaping.text, config, reasoning_format)
    };
    shaping.unmask_shaped(&mut shaped);
    shaped
}

/// POST /v1/completions
async fn router_completions(
    State(state): State<Arc<RouterState>>,
    request: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    let request = match parse_json_request(request) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    let live = state.live();
    match route_completion(state, live, request).await {
        Ok(resp) => resp,
        Err(e) => (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

/// Core text-completion routing logic (issue #200).
///
/// Mirrors the single-node `/v1/completions` semantics: the raw `prompt` is
/// tokenized with the same `add_special` rule the worker uses (handled inside
/// [`start_handoff`]), generation is dispatched through the shared handoff body,
/// and the output is serialized with the SAME [`CompletionResponse`] /
/// [`CompletionChunk`] types the single-node route uses, so the wire shape is
/// byte-identical (modulo the volatile `id` / `created` fields) for the same
/// prompt and sampling.
///
/// # Parity notes
///
/// - `logprobs` and any `response_format` other than `{"type": "text"}` are
///   rejected with a 400 because their worker-side state is not represented by
///   the handoff. Sampling and reasoning-budget defaults are carried per
///   request.
/// - `completion_tokens` uses the worker's authoritative generated-token count
///   carried over the wire ([`ResultFrame::generated_tokens`], issue #387),
///   which is exact even for byte-fallback tokenizers (e.g. Gemma `<0xXX>` byte
///   sequences) where counting emitted detokenized text pieces under-counts.
///   `finish_reason` is derived from that authoritative count with the same
///   `count >= max_tokens` formula the worker uses, so it matches single-node.
///   Against a mixed-version cluster where a node predates the wire field, the
///   router falls back to counting emitted text pieces (the prior behavior).
async fn route_completion(
    state: Arc<RouterState>,
    live: Arc<LiveSettings>,
    request: CompletionRequest,
) -> Result<Response> {
    let prompt = match request.prompt.single_prompt() {
        Ok(prompt) => prompt.to_owned(),
        Err(message) => {
            return Ok(ErrorResponse::new(message, "invalid_request_error").into_response());
        }
    };
    // After input validation, reject with 503 when the cluster cannot take the
    // request (issue #201), before any handoff work.
    if let Some(resp) = admission_reject(&state).await {
        return Ok(resp);
    }

    // The disaggregated result frames carry detokenized text only, with no
    // per-token logprob data, so the router cannot reproduce the single-node
    // `logprobs` object. Reject rather than emit a divergent null-logprobs
    // body (the chat path rejects multimodal requests on the same principle).
    if request.logprobs.is_some() {
        return Ok(ErrorResponse::new(
            "the disaggregated router does not support logprobs on /v1/completions",
            "invalid_request_error",
        )
        .into_response());
    }

    // The PrefillRequestFrame carries only sampling and max_tokens, so the
    // worker's structured-output constraint cannot be reproduced on the router
    // path. Reject rather than emit unconstrained output that silently diverges
    // from single-node (the same reject-what-the-frame-cannot-reproduce
    // principle as the logprobs guard above).
    if super::routes::chat::response_format_requests_constraint(request.response_format.as_ref()) {
        return Ok(ErrorResponse::new(
            "the disaggregated router does not support response_format (structured output) on /v1/completions",
            "invalid_request_error",
        )
        .into_response());
    }
    if let Some(resp) = reject_request_ignore_eos(request.params.ignore_eos, "/v1/completions") {
        return Ok(resp);
    }

    let raw_budget = crate::server::thinking_budget::pick_budget_alias(
        request.params.thinking_budget_tokens,
        request.params.thinking_token_budget,
        request.params.thinking_budget,
    );

    // Same default/override resolution as the single-node completion route.
    //
    // Loop-detection amplifier signal (issue #967): `CompletionRequest` has no
    // `tools` field and the `response_format` guard above already rejected any
    // structured-output request with a 400, so neither amplifier can be present.
    let mut opts = super::routes::chat::build_generate_options_with_live(
        &request.params,
        &state.config,
        &live,
        false,
    );
    let effective_budget = match crate::server::thinking_budget::resolve_request_budget(
        raw_budget,
        live.reasoning_budget,
        opts.max_tokens,
    ) {
        Ok(budget) => budget,
        Err(error) => {
            return Ok(
                ErrorResponse::new(error.to_string(), "invalid_request_error").into_response(),
            );
        }
    };
    opts.reasoning_budget = ReasoningBudgetOverride::Explicit(effective_budget);
    opts.thinking_enter_block_on_start = false;

    // Assign a request id and dispatch the prefill request through the shared
    // tokenize -> select_prefill -> send body. The completion id format
    // (`cmpl-<uuid>`) matches the single-node route's `format!("cmpl-{uuid}")`.
    let request_id = state.next_id.fetch_add(1, Ordering::Relaxed);
    let response_id = format!("cmpl-{}", uuid::Uuid::new_v4());
    let (prompt_tokens, rx, mut guard) =
        start_handoff(&state, &prompt, None, request_id, &response_id, &opts).await?;

    if request.stream {
        // Streaming: spawn a task that drives the handoff and feeds text
        // completion chunks into an SSE channel; return the SSE response
        // immediately. The chunk shape, finish chunk, optional usage chunk, and
        // `[DONE]` sentinel match the single-node `stream_completion` path.
        let include_usage = request
            .stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false);
        let router_cache_enabled = state.config.prompt_cache.is_enabled();
        let (chunk_tx, chunk_rx) =
            tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let model = request.model.clone();
        let response_id2 = response_id.clone();
        let handoff_timeout = Duration::from_secs(live.timeout_seconds);
        let max_tokens = opts.max_tokens;

        tokio::spawn(async move {
            // `frame_counted` is the number of emitted detokenized text pieces
            // (one `on_token` call per `ResultFrame` text entry). It is the
            // fallback usage count when the wire carries no authoritative count
            // (an older worker); the resolved `completion_tokens` below prefers
            // the worker's true model-token count (issue #387).
            let mut frame_counted = 0usize;
            let mut rx = rx;
            let drive = drive_handoff_result(
                &mut rx,
                &response_id2,
                handoff_timeout,
                max_tokens,
                |text, _| {
                    frame_counted += 1;
                    let chunk = CompletionChunk::content(
                        response_id2.clone(),
                        model.clone(),
                        text.to_string(),
                    );
                    let _ = chunk_tx.send(Ok(sse_serialize(&chunk)));
                },
            );
            let result = tokio::select! {
                _ = chunk_tx.closed() => return,
                outcome = drive => outcome,
            };

            // Resolve the request's completion token count: prefer the worker's
            // authoritative count carried over the wire (issue #387), which is
            // exact even for byte-fallback tokenizers (e.g. Gemma `<0xXX>` byte
            // sequences) where counting emitted text pieces under-counts; fall
            // back to the emitted-piece count for an older worker.
            let completion_tokens = match &result {
                Ok(outcome) => resolve_completion_tokens(outcome, frame_counted, max_tokens),
                Err(_) => frame_counted,
            };

            // Mirror the single-node finish_reason exactly: the worker reports
            // "length" when it generated the whole token budget, else "stop"
            // (model_worker.rs). The router applies the same formula to the
            // authoritative count, so it reproduces the single-node value. On a
            // handoff failure it reports "error" (matching single-node's
            // streaming error finish_reason).
            let finish_reason = if result.is_err() {
                "error"
            } else if completion_tokens >= max_tokens {
                "length"
            } else {
                "stop"
            };
            let finish = CompletionChunk::finish(
                response_id2.clone(),
                model.clone(),
                finish_reason.to_string(),
            );
            let _ = chunk_tx.send(Ok(sse_serialize(&finish)));

            // Emit the usage chunk only on success, matching single-node
            // `stream_completion` which guards `if include_usage && let Ok(ref r)
            // = result`. On a handoff failure (finish_reason "error") no usage
            // chunk is sent.
            if include_usage && let Ok(outcome) = &result {
                let usage = completion_usage_chunk(
                    response_id2.clone(),
                    model.clone(),
                    prompt_tokens,
                    completion_tokens,
                    outcome.reports_prompt_cache(router_cache_enabled),
                );
                let _ = chunk_tx.send(Ok(sse_serialize(&usage)));
            }
            let _ = chunk_tx.send(Ok(Event::default().data("[DONE]")));

            guard.completed = result.is_ok();
            drop(guard);
        });

        // Go through the shared constructor rather than assembling
        // `Sse::new(..).keep_alive(..)` here (#1107). These streams do not come
        // from `sse_channel`, so the newtype is built directly, but the attach
        // itself is the one every route uses. The interval is the shared
        // `SSE_KEEPALIVE_INTERVAL_SECS` rather than the `KeepAlive::default()`
        // these sites used to take (#1105); both are 15s under axum 0.7.9, so
        // neither change moves behaviour today.
        Ok(sse_response(
            UnboundedReceiverStream::new(chunk_rx),
            SseKeepAlive::default_for_long_prefill(),
        ))
    } else {
        // Non-streaming: collect all tokens, then return a single
        // `CompletionResponse` JSON object identical in shape to single-node.
        let mut text = String::new();
        let mut frame_counted = 0usize;
        let mut rx = rx;
        let r = drive_handoff_result(
            &mut rx,
            &response_id,
            Duration::from_secs(live.timeout_seconds),
            opts.max_tokens,
            |piece, _| {
                text.push_str(piece);
                frame_counted += 1;
            },
        )
        .await;
        guard.completed = r.is_ok();
        drop(guard);
        let outcome = r?;

        // Prefer the worker's authoritative token count carried over the wire
        // (issue #387), which is exact even for byte-fallback tokenizers where
        // counting emitted text pieces under-counts; fall back to the emitted-
        // piece count for an older worker.
        let completion_tokens = resolve_completion_tokens(&outcome, frame_counted, opts.max_tokens);
        // Mirror the single-node finish_reason exactly (model_worker.rs):
        // "length" when the whole token budget was generated, else "stop".
        // logprobs are rejected up front, so always `None` here.
        let finish_reason = if completion_tokens >= opts.max_tokens {
            "length"
        } else {
            "stop"
        };
        let response = completion_response(
            response_id,
            request.model.clone(),
            text,
            prompt_tokens,
            completion_tokens,
            finish_reason,
            outcome.reports_prompt_cache(state.config.prompt_cache.is_enabled()),
        );
        Ok(Json(response).into_response())
    }
}

// ── Shared handoff dispatch ──────────────────────────────────────────────

/// Shared dispatch body for the router's chat and text-completion handlers
/// (issue #200).
///
/// Uses the validated Qwen4 data-segment IDs when supplied. Otherwise it
/// tokenizes the rendered `prompt` with the worker's `add_special` rule
/// (`!tokenizer.prompt_carries_bos(prompt)`). Routes the tokens to
/// a prefill node, registers a per-request result channel keyed by the numeric
/// `request_id`, and sends the [`PrefillRequestFrame`]. The caller then drives
/// the returned receiver with [`drive_handoff_result`] and shapes the
/// per-endpoint response (chat-completion chunks vs text-completion chunks).
///
/// `response_id` is the request's display id (`chatcmpl-<n>` for chat,
/// `cmpl-<uuid>` for completions); it seeds the routing hash and the
/// [`StreamBridge`] id. Returns the prompt token count (for the completion
/// `usage` block) and the per-request receiver. On any failure before the frame
/// is sent the registered channel is removed so a failed request never leaks an
/// entry in `state.pending`.
async fn start_handoff(
    state: &Arc<RouterState>,
    prompt: &str,
    qwen4_prompt_ids: Option<Vec<i32>>,
    request_id: u64,
    response_id: &str,
    opts: &ServerGenerateOptions,
) -> Result<(usize, UnboundedReceiver<ResultFrame>, HandoffGuard)> {
    let token_ids = match qwen4_prompt_ids {
        Some(ids) => ids,
        None => {
            // Skip adding a BOS when the rendered prompt already carries one.
            let add_special = !state.tokenizer.prompt_carries_bos(prompt);
            state
                .tokenizer
                .encode(prompt, add_special)
                .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?
                .into_iter()
                .map(|t| t as i32)
                .collect()
        }
    };
    let prompt_tokens = token_ids.len();

    // The router tracks the request under the string id derived from
    // `response_id`, so `route_to_prefill` here and `route_to_decode` below
    // operate on the same tracked entry.
    let rid = RequestId::from_string(response_id.to_string()).unwrap_or_default();

    // Pick the prefill node (tracks the request) and, when possible, the decode
    // node too (issue #201). The router-chosen decode target rides the frame so
    // the prefill node hands the KV cache to the router-balanced decode node
    // instead of its own static `--decode-peers` config. A `None` decode target
    // (no decode peer routable) leaves the prefill node on its config fallback.
    let mut prefill = state.select_prefill(&rid, prompt_tokens, true)?;
    let decode = state.select_decode(&rid);

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<ResultFrame>();
    state.pending.lock().unwrap().insert(request_id, tx);

    // Own the pending entry before the first await: the HTTP future can
    // disappear during a blocked send, not just while awaiting the result.
    let guard = HandoffGuard {
        state: state.clone(),
        response_id: response_id.to_owned(),
        request_id,
        decode: decode.as_ref().map(|d| d.addr.clone()),
        completed: false,
    };

    let mut sampling = sampling_to_serializable(&opts.sampling);
    sampling.reasoning_budget = match opts.reasoning_budget {
        ReasoningBudgetOverride::InheritServerDefault | ReasoningBudgetOverride::Explicit(None) => {
            -1
        }
        ReasoningBudgetOverride::Explicit(Some(budget)) => {
            i32::try_from(budget.cap()).unwrap_or(i32::MAX)
        }
    };
    sampling.thinking_enter_block_on_start = opts.thinking_enter_block_on_start;

    // Build the prefill request frame once; re-encode per send attempt so a
    // failover retry can reuse it without requiring the transport message to be
    // cloneable.
    let frame = PrefillRequestFrame {
        router_epoch: state.epoch,
        request_id,
        prompt_tokens: token_ids,
        sampling,
        max_tokens: opts.max_tokens as u64,
        reply_to: state.reply_to.clone(),
        decode_target: decode.as_ref().map(|d| d.addr.clone()),
    };

    // Send to the prefill node, failing over to other healthy prefill nodes on a
    // transport error. A send error means the node is unreachable, so mark it
    // down in the registry (which makes `route_to_prefill` skip it), re-route any
    // other in-flight requests it held via `handle_node_failure`, and re-select a
    // healthy node for this request. Bounded by the prefill-node count so a fully
    // dead pool fails the request cleanly instead of spinning. No registry / map
    // lock is held across the `await`, mirroring the existing discipline.
    let max_attempts = state
        .registry
        .nodes_with_role(NodeRole::Prefill)
        .len()
        .max(1);
    let mut attempt = 0usize;
    loop {
        let encoded = match frame.encode() {
            Ok(encoded) => encoded,
            Err(e) => {
                return Err(anyhow::anyhow!("{e}"));
            }
        };
        match state.transport.send(&prefill.addr, encoded).await {
            Ok(()) => break,
            Err(e) => {
                attempt += 1;
                if let Some(failed_id) = prefill.node_id.clone() {
                    state
                        .registry
                        .set_node_status(&failed_id, NodeStatus::Unreachable);
                    let (rerouted, failed) = state.router.handle_node_failure(&failed_id);
                    tracing::warn!(
                        node = %failed_id, addr = %prefill.addr, rerouted, failed,
                        "router: prefill node send failed; marked unreachable: {e}"
                    );
                }
                if attempt >= max_attempts {
                    return Err(anyhow::anyhow!(
                        "send prefill request: no healthy prefill node after {attempt} attempt(s): {e}"
                    ));
                }
                // Re-select a healthy prefill node (the failed one is now
                // Unreachable, so the router skips it). No static fallback on
                // retry: a doomed re-send to a dead config address is not a fix.
                match state.select_prefill(&rid, prompt_tokens, false) {
                    Ok(next) => prefill = next,
                    Err(re) => {
                        return Err(anyhow::anyhow!(
                            "send prefill request: {e}; no healthy prefill node to retry: {re}"
                        ));
                    }
                }
            }
        }
    }

    // Count the dispatched request against the nodes actually used, for the
    // `GET /router/stats` distribution view. Each lock is taken and released
    // without crossing an await.
    if let Some(id) = &prefill.node_id {
        *state
            .prefill_hits
            .lock()
            .unwrap()
            .entry(id.clone())
            .or_insert(0) += 1;
    }
    if let Some(d) = &decode {
        *state
            .decode_hits
            .lock()
            .unwrap()
            .entry(d.node_id.clone())
            .or_insert(0) += 1;
        // Reflect the in-flight decode phase for the metrics snapshot.
        let _ = state.router.mark_decoding(&rid, &d.node_id);
    }
    tracing::debug!(
        request_id,
        prefill = %prefill.addr,
        decode = decode.as_ref().map(|d| d.addr.as_str()).unwrap_or("<config-fallback>"),
        "router: sent prefill request frame"
    );
    Ok((prompt_tokens, rx, guard))
}

// Dropping an HTTP handler or its SSE receiver must also retire the
// request. No retry after dispatch: even the first piece may be visible.
struct HandoffGuard {
    state: Arc<RouterState>,
    request_id: u64,
    response_id: String,
    decode: Option<String>,
    completed: bool,
}
impl Drop for HandoffGuard {
    fn drop(&mut self) {
        self.state.pending.lock().unwrap().remove(&self.request_id);
        self.state
            .finalize_request(&self.response_id, self.completed);
        if !self.completed
            && let Ok(runtime) = tokio::runtime::Handle::try_current()
        {
            use futures::StreamExt;

            // With static fallback only P knows which configured D it chose.
            // Notify the eligible decode listeners, not arbitrary result senders.
            let peers = match self.decode.take() {
                Some(peer) => vec![peer],
                None => self
                    .state
                    .config
                    .decode_peers
                    .iter()
                    .map(ToString::to_string)
                    .collect(),
            };
            let transport = self.state.transport.clone();
            let request = RequestKey {
                router_epoch: self.state.epoch,
                request_id: self.request_id,
            };
            runtime.spawn(async move {
                futures::stream::iter(peers)
                    .for_each_concurrent(8, |peer| {
                        let transport = transport.clone();
                        async move {
                            let cancel = cancel_request(request);
                            let _ = tokio::time::timeout(
                                Duration::from_secs(2),
                                transport.send(&peer, cancel),
                            )
                            .await;
                        }
                    })
                    .await;
            });
        }
    }
}

// ── Handoff result driver ────────────────────────────────────────────────

/// The authoritative generation outcome the router extracts from the result
/// frames (issue #387), used to report `usage.completion_tokens` and to derive
/// `finish_reason` without under-counting byte-fallback tokenizers.
struct HandoffOutcome {
    /// Sum of the per-node authoritative model-token counts the workers reported
    /// (the prefill node's first token plus the decode node's continuation).
    /// `None` when no frame carried a count, which happens only against a
    /// mixed-version cluster running an older prefill or decode node that
    /// predates the wire field; the caller then falls back to counting emitted
    /// text pieces.
    generated_tokens: Option<u64>,
    /// Whether the prefill node that served the request has a prompt-cache
    /// store, from its first-token frame (#2715). `None` from a prefill node
    /// predating the wire field; see [`Self::reports_prompt_cache`].
    prompt_cache_enabled: Option<bool>,
}

impl HandoffOutcome {
    /// Whether the request's `usage` carries `prompt_tokens_details` (#2715).
    ///
    /// Single node includes the field exactly when its prompt-cache store
    /// exists, and in a disaggregated deployment that store lives on the
    /// worker, so the worker's report decides. `router_cache_enabled` (the
    /// router's own `config.prompt_cache.is_enabled()`) applies only when the
    /// prefill node predates the report, which keeps an older node's
    /// behavior unchanged.
    fn reports_prompt_cache(&self, router_cache_enabled: bool) -> bool {
        self.prompt_cache_enabled.unwrap_or(router_cache_enabled)
    }
}

/// Resolve a request's `completion_tokens` from the disaggregated result.
///
/// Prefers the worker's authoritative generated-token count carried over the
/// wire (issue #387), which is exact even for byte-fallback tokenizers, and
/// falls back to `frame_counted` (the number of emitted detokenized text pieces)
/// when no node reported a count. The authoritative count is clamped to
/// `max_tokens`: the router bounds generation to its own budget regardless of
/// the remote `done` flag, so a larger reported count can only come from a buggy
/// or hostile node and must not inflate the usage figure.
fn resolve_completion_tokens(
    outcome: &HandoffOutcome,
    frame_counted: usize,
    max_tokens: usize,
) -> usize {
    outcome
        .generated_tokens
        .map(|n| (n as usize).min(max_tokens))
        .unwrap_or(frame_counted.min(max_tokens))
}

/// Whether the client requested the trailing streaming usage chunk via
/// `stream_options.include_usage`. Defaults to `false` when the request omits
/// `stream_options` entirely, or when the field is present but `false`,
/// matching single-node chat/completions (`chat.rs`, `completions.rs`) and
/// the router's own `/v1/completions` streaming path (issue #398).
fn wants_stream_usage(request: &ChatCompletionRequest) -> bool {
    request
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false)
}

/// Consume the two-part disaggregated result (prefill first token + decode
/// continuation), call `on_token` for every text piece and its optional token id
/// in order, and return the
/// authoritative generation outcome once the stream is finalized (or an error
/// occurs).
///
/// Uses [`StreamBridge`] to enforce the prefill-decode phase ordering and
/// detect sequence gaps. The returned [`HandoffOutcome`] sums the worker-
/// reported model-token counts so the caller reports exact usage (issue #387).
async fn drive_handoff_result(
    rx: &mut UnboundedReceiver<ResultFrame>,
    request_id_str: &str,
    handoff_timeout: Duration,
    max_tokens: usize,
    mut on_token: impl FnMut(&str, Option<i32>),
) -> Result<HandoffOutcome> {
    let bridge = StreamBridge::new(request_id_str.to_string(), handoff_timeout);
    let token_id = |frame: &ResultFrame, index: usize| {
        (frame.token_ids.len() == frame.tokens.len())
            .then(|| frame.token_ids[index])
            .filter(|&id| id != -1)
    };

    // Accumulate the per-node authoritative model-token counts (issue #387): the
    // prefill first-token frame carries its count, the decode terminal frame
    // carries the continuation count. Summing any frame that carries one is
    // robust to which node ends the stream.
    let mut generated_tokens: Option<u64> = None;
    let mut add_count = |frame_count: Option<u64>| {
        if let Some(n) = frame_count {
            generated_tokens = Some(generated_tokens.unwrap_or(0).saturating_add(n));
        }
    };

    use crate::distributed::disaggregated::ResultPhase;

    // P and D return results on independent connections. Even when P sent
    // first, D may arrive first. Keep the original first-token deadline and
    // bound the backlog by the request budget (including D's terminal frame).
    let mut early = std::collections::VecDeque::new();
    let deadline = tokio::time::Instant::now() + handoff_timeout;
    let first = loop {
        let frame = tokio::time::timeout_at(deadline, rx.recv())
            .await
            .map_err(|_| anyhow::anyhow!("timed out waiting for the prefill first token"))?
            .ok_or_else(|| anyhow::anyhow!("prefill result channel closed before first token"))?;
        if frame.phase == ResultPhase::FirstToken {
            break frame;
        }
        anyhow::ensure!(early.len() < max_tokens, "too many early decode frames");
        early.push_back(frame);
    };

    if let Some(e) = first.error {
        anyhow::bail!("prefill node error: {e}");
    }
    anyhow::ensure!(
        first.start_sequence == 0 && first.tokens.len() <= 1,
        "invalid prefill first-token frame"
    );
    add_count(first.generated_tokens);
    let prompt_cache_enabled = first.prompt_cache_enabled;
    // A byte-fallback token can own sequence zero without producing a
    // complete UTF-8 piece yet. Advance the bridge, not the client stream.
    let piece = first.tokens.first();
    if !first.done || piece.is_some() {
        bridge
            .submit_first_token(&TokenEvent {
                token_id: 0,
                text: piece.cloned().unwrap_or_default(),
                sequence_number: 0,
                source: TokenSource::Prefill,
                is_final: false,
            })
            .map_err(|e| anyhow::anyhow!("stream bridge: {e}"))?;
    }
    if let Some(text) = piece {
        on_token(text, token_id(&first, 0));
    }
    if first.done {
        bridge.finalize();
        return Ok(HandoffOutcome {
            generated_tokens,
            prompt_cache_enabled,
        });
    }

    // Transition to the decode phase and consume the incrementally streamed
    // continuation frames (issue #199) until the terminal `done` frame. The
    // timeout applies per frame, so long generations keep streaming as long
    // as the decode node makes progress.
    bridge
        .start_decode_stream()
        .map_err(|e| anyhow::anyhow!("stream bridge: {e}"))?;

    let mut seq: u64 = 1;
    loop {
        let cont = match early.pop_front() {
            Some(frame) => frame,
            None => tokio::time::timeout(handoff_timeout, rx.recv())
                .await
                .map_err(|_| anyhow::anyhow!("timed out waiting for the decode continuation"))?
                .ok_or_else(|| {
                    anyhow::anyhow!("decode result channel closed before continuation")
                })?,
        };
        anyhow::ensure!(
            cont.phase == ResultPhase::Continuation,
            "duplicate prefill first-token frame"
        );

        if let Some(e) = cont.error {
            anyhow::bail!("decode node error: {e}");
        }
        add_count(cont.generated_tokens);
        // The router set the request's token budget itself; do not trust the
        // remote `done` flag to terminate the stream. A decode node that
        // exceeds the budget (buggy or hostile) is cut off here, which also
        // bounds the total frame count and, with the per-frame timeout, the
        // total wall-clock time per request.
        if seq as usize > max_tokens {
            anyhow::bail!(
                "decode node exceeded the request token budget ({max_tokens}) without \
                 a terminal frame"
            );
        }
        // Wire-level ordering check: a non-zero `start_sequence` must match
        // the next expected position (frames could in principle reorder
        // across pooled transport connections). This is a liveness and
        // debugging aid against benign loss or reordering, NOT a tamper
        // defense. Tamper, replay and reorder rejection on the wire is the
        // role transport's job: it authenticates connections with the
        // cluster secret (#2655) and authenticates and encrypts every frame
        // under per-connection keys (#2656). Frames from authenticated
        // members are trusted, so a member that holds the secret can still
        // send any sequence value here.
        if cont.start_sequence != 0 && cont.start_sequence != seq {
            anyhow::bail!(
                "decode continuation frame out of order: expected sequence {seq}, \
                 got {}",
                cont.start_sequence
            );
        }
        for (index, text) in cont.tokens.iter().enumerate() {
            bridge
                .submit_decode_token(&TokenEvent {
                    token_id: 0,
                    text: text.clone(),
                    sequence_number: seq,
                    source: TokenSource::Decode,
                    is_final: false,
                })
                .map_err(|e| anyhow::anyhow!("stream bridge: {e}"))?;
            on_token(text, token_id(&cont, index));
            seq += 1;
        }
        if cont.done {
            break;
        }
    }
    bridge.finalize();
    Ok(HandoffOutcome {
        generated_tokens,
        prompt_cache_enabled,
    })
}

// ── Small JSON helpers ───────────────────────────────────────────────────

/// Build an SSE event from a JSON value.
fn sse_event(value: &serde_json::Value) -> Event {
    Event::default().data(serde_json::to_string(value).unwrap_or_default())
}

/// Build an SSE event from any serializable value (e.g. a typed
/// [`CompletionChunk`]). The serialized `data:` line matches the single-node
/// streaming path's `Event::default().data(serde_json::to_string(..))` framing.
fn sse_serialize<T: serde::Serialize>(value: &T) -> Event {
    Event::default().data(serde_json::to_string(value).unwrap_or_default())
}

/// Initial streaming chunk: sets `delta.role = "assistant"`.
fn chat_chunk_initial(id: &str, model: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant"},
            "finish_reason": null
        }]
    })
}

/// Streaming chunk carrying a content token.
fn chat_chunk_content(id: &str, model: &str, text: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": text},
            "finish_reason": null
        }]
    })
}

/// Streaming chunk carrying a reasoning (thinking) token.
fn chat_chunk_reasoning(
    id: &str,
    model: &str,
    text: &str,
    alias_field: crate::server::ReasoningAliasField,
) -> serde_json::Value {
    let mut delta = serde_json::Map::new();
    delta.insert(
        "reasoning_content".to_string(),
        serde_json::Value::String(text.to_string()),
    );
    if alias_field.emits_reasoning() {
        delta.insert(
            "reasoning".to_string(),
            serde_json::Value::String(text.to_string()),
        );
    }
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": null
        }]
    })
}

/// Final streaming chunk carrying the request's `finish_reason` ("stop" or
/// "length"); the router derives it from the worker's authoritative token count
/// (issue #387) so it matches the single-node chat route.
///
/// Unlike the single-node finish chunk it carries no `timings` block (#1314):
/// this stream is assembled from the handoff protocol, whose outcome reports a
/// generated-token count and no speculative acceptance counters. Surfacing them
/// here is a handoff-protocol change rather than a response-shaping one.
///
/// `delta.reasoning_only: true` is set only when `reasoning_only` is true and
/// left out otherwise, as single node's `ChatCompletionChunk::with_reasoning_only`
/// does (#2729).
fn chat_chunk_finish(
    id: &str,
    model: &str,
    finish_reason: &str,
    reasoning_only: bool,
) -> serde_json::Value {
    let mut delta = serde_json::json!({});
    if reasoning_only {
        delta["reasoning_only"] = serde_json::Value::Bool(true);
    }
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason
        }]
    })
}

/// Error chunk: injects a visible error message into the content delta.
fn chat_chunk_error(id: &str, model: &str, msg: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": format!("[router error: {msg}]")},
            "finish_reason": "stop"
        }]
    })
}

/// Final usage chunk, sent only when the client requested
/// `stream_options.include_usage` and the handoff succeeded (issue #398).
/// `choices` is empty per the OpenAI streaming-usage-chunk convention.
/// `completion_tokens` is the caller's already-resolved authoritative count
/// (issue #387); mirrors the router's own `/v1/completions` streaming usage
/// chunk ([`completion_usage_chunk`]) and single-node chat's
/// `ChatCompletionChunk::usage_with_cache`, including its
/// `prompt_tokens_details` rule (see [`router_usage_json`]).
fn chat_chunk_usage(
    id: &str,
    model: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cache_enabled: bool,
) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [],
        "usage": router_usage_json(prompt_tokens, completion_tokens, cache_enabled)
    })
}

/// The `usage` object of a router chat response or usage chunk, in the shape
/// single-node chat serializes from `Usage` (#2695).
///
/// `prompt_tokens_details` is present exactly when single node would include
/// it: when the worker that served the request has a prompt-cache store
/// (`cache_enabled`, resolved by [`HandoffOutcome::reports_prompt_cache`] from
/// the prefill node's first-token frame, with the router's own
/// `config.prompt_cache.is_enabled()` as the fallback for a prefill node that
/// predates the report, #2715). Its `cached_tokens` is always 0, and that is
/// exact rather than a placeholder: the handoff prefill never consults a
/// prompt cache (`already_cached_tokens: 0` in the prefill node's handoff
/// path), so no prompt token of a routed request is ever served from one.
fn router_usage_json(
    prompt_tokens: usize,
    completion_tokens: usize,
    cache_enabled: bool,
) -> serde_json::Value {
    let mut usage = serde_json::json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    });
    if cache_enabled {
        usage["prompt_tokens_details"] = serde_json::json!({"cached_tokens": 0});
    }
    usage
}

/// Non-streaming `/v1/completions` body, identical in shape to single node's
/// (`routes/completions.rs`): `logprobs` is rejected up front so it is always
/// `None`, and `usage.prompt_tokens_details` follows the same rule as the chat
/// builders (see [`router_usage_json`]): `cached_tokens: 0` when the serving
/// worker's prompt cache is enabled, absent otherwise (#2695, #2715).
fn completion_response(
    id: String,
    model: String,
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: &str,
    cache_enabled: bool,
) -> CompletionResponse {
    CompletionResponse::new_with_logprobs(
        id,
        model,
        text,
        prompt_tokens,
        completion_tokens,
        Some(finish_reason.to_string()),
        None,
    )
    .with_cached_tokens(0, cache_enabled)
}

/// Streaming `/v1/completions` usage chunk, matching single node's
/// `CompletionChunk::usage_with_cache` call, with `cached_tokens: 0` for the
/// reason given on [`router_usage_json`] (#2695).
fn completion_usage_chunk(
    id: String,
    model: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    cache_enabled: bool,
) -> CompletionChunk {
    CompletionChunk::usage_with_cache(
        id,
        model,
        prompt_tokens,
        completion_tokens,
        0,
        cache_enabled,
    )
}

/// Non-streaming response body. `reasoning_content` is included only when
/// the filter routed any thinking text. `finish_reason` ("stop" or "length")
/// is derived from the worker's authoritative token count (issue #387) so it
/// matches the single-node chat route. `usage` mirrors single-node's
/// `ChatCompletionResponse` shape (`prompt_tokens`, `completion_tokens`,
/// `total_tokens`, and `prompt_tokens_details` per [`router_usage_json`]);
/// `completion_tokens` is the caller's already-resolved authoritative count
/// (issue #398).
///
/// Like the streaming finish chunk it carries no `timings` block (#1314), for
/// the same reason: the handoff outcome reports a generated-token count and no
/// speculative acceptance counters. `message.reasoning_only: true` is set only
/// when `reasoning_only` is true, as single node's
/// `ChatCompletionResponse::with_reasoning_only` does (#2729).
fn chat_completion_json(
    id: &str,
    model: &str,
    content: &str,
    reasoning: &str,
    alias_field: crate::server::ReasoningAliasField,
    finish_reason: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cache_enabled: bool,
    reasoning_only: bool,
) -> serde_json::Value {
    let mut message = serde_json::json!({"role": "assistant", "content": content});
    if !reasoning.is_empty() {
        message["reasoning_content"] = serde_json::Value::String(reasoning.to_string());
        if alias_field.emits_reasoning() {
            message["reasoning"] = serde_json::Value::String(reasoning.to_string());
        }
    }
    if reasoning_only {
        message["reasoning_only"] = serde_json::Value::Bool(true);
    }
    serde_json::json!({
        "id": id,
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason
        }],
        "usage": router_usage_json(prompt_tokens, completion_tokens, cache_enabled)
    })
}

/// `POST /v1/responses` on the disaggregated front (issue #2901).
///
/// The front dispatches chat and text completions to a prefill node and a
/// decode node; it has no response store, so it can neither run a background
/// response nor answer a later retrieve or cancel. It refuses every Responses
/// request, foreground and background alike, with a 400 that says where to
/// send it, instead of the bare 404 an unregistered route gives. The body is
/// not read and no job or affinity state is created.
async fn router_responses_unsupported() -> axum::response::Response {
    ErrorResponse::new(
        "the disaggregated router does not serve /v1/responses; send Responses API requests, \
         including background mode, to a serving node",
        "invalid_request_error",
    )
    .into_response()
}

// ── Router app factory ───────────────────────────────────────────────────

/// Build the axum `Router` for the disaggregated front-end.
///
/// Exposes:
/// - `GET /health` - liveness probe
/// - `GET /router/stats` - per-node dispatch distribution, node health, and
///   routing metrics (issue #201); raw node addresses are redacted on this
///   client-facing surface unless `MLXCEL_ROUTER_STATS_VERBOSE` is set
///   (issue #389)
/// - `POST /v1/chat/completions` - chat completions (streaming and non-streaming)
/// - `POST /v1/completions` - text completions (streaming and non-streaming)
/// - `POST /v1/responses`, `POST /responses` - refused with a 400: the front
///   does not serve the Responses API ([`router_responses_unsupported`])
pub fn create_router_app(state: Arc<RouterState>) -> Router {
    let mut app = Router::new()
        .route("/health", get(router_health))
        .route("/router/stats", get(router_stats))
        .route("/v1/chat/completions", post(router_chat_completions))
        .route("/v1/completions", post(router_completions))
        .route("/v1/responses", post(router_responses_unsupported))
        .route("/responses", post(router_responses_unsupported));
    if state.config.enable_settings_endpoint {
        app = app
            .route(
                "/v1/settings",
                get(router_get_settings).patch(router_patch_settings),
            )
            .route(
                "/settings",
                get(router_get_settings).patch(router_patch_settings),
            );
    }
    app.layer(middleware::from_fn_with_state(
        state.clone(),
        router_api_key_auth,
    ))
    .with_state(state)
}

#[cfg(test)]
#[path = "router_front_tests.rs"]
mod tests;
