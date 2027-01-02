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

//! TCP-backed remote pipeline stage service.
//!
//! Trust model (#2637): the transport only delivers frames from peers that
//! completed the cluster handshake, and on top of that the service accepts
//! commands only from the configured coordinator and forward activations
//! only from the configured upstream stage. Replies go to the authenticated
//! source of the command, never to an address named inside the payload. A
//! malformed frame (bad JSON, bad tensor, an activation the stage cannot
//! correlate) is a per-frame condition: it is logged and the loop keeps
//! serving. Only a closed transport channel, a `Shutdown` from the
//! coordinator, or the local shutdown signal ends the loop.
//!
//! Per-token flow (#2694): the coordinator sends `RunEntry` to the entry
//! stage, which carries the exchange nonce on the forward activation
//! (`ActivationMessage::reply_nonce`); middle stages copy it; the final stage
//! answers with `RunResult` sent straight to the coordinator's authenticated
//! identity. The logits therefore cross the wire once (3 frames per decoded
//! token: `RunEntry`, forward activation, `RunResult`) instead of relaying
//! back through every stage as a reverse activation (4 frames). The service
//! drops a reverse activation; the in-process `stage_worker` keeps its own
//! reverse path. Every failure of a forward activation on a non-entry stage
//! (a tensor outside the stage's bounds, an execution error, hidden states
//! with no downstream to forward to, a failed forward) goes the same way: as
//! the `Error` of that exchange, straight to the coordinator, which fails
//! the request at once instead of waiting out its stage timeout (#2712,
//! #2714). Without a reply nonce the failure is logged and dropped; nothing
//! could correlate it.
//!
//! Reply targets are bound per sequence (#2714): the authenticated source of
//! a sequence's `PrepareSequence` is its owner, and only the owner may run,
//! cancel or release it or prepare it again; another identity that passes
//! the coordinator matcher (a configured coordinator address with an
//! unspecified IP accepts any identity on that port) gets an `Error`. The
//! final stage's `RunResult` and every activation `Error` go to the owner,
//! never to the source of the latest command or to the configured address;
//! without an owner they are logged and dropped. A `RunEntry` or forward
//! activation for an id nobody owns is refused before it decodes or executes
//! anything (#2726), so no state exists for an unowned id, and a stage holds
//! at most [`MAX_STAGE_SEQUENCES`] owned sequences: a `PrepareSequence` for a
//! new id beyond that is refused, after the stage has released every owned
//! sequence whose owner has not acted on it for
//! [`STAGE_SEQUENCE_IDLE_TTL`] (#2762), so a coordinator that crashed does
//! not keep the cap full until a restart. Those rules bound every
//! per-sequence map. The first `PrepareSequence` still discards any cache
//! found under its id, as defense in depth.
//!
//! Used by: server startup (`serve_remote_pipeline_stage`), remote pipeline
//! runtime tests, real-model pipeline harnesses

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, ensure};
use bytes::Bytes;
use mlxcel_core::layers::KVCache;
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

use crate::distributed::cluster_auth::ClusterAuth;
use crate::distributed::handshake_warn::{HandshakeWarnClass, handshake_warn_allowed};
use crate::distributed::peer_identity::PeerMatcher;
use crate::distributed::peer_text::loggable_peer_text;
use crate::distributed::pipeline::activation_transfer::{
    ActivationMessage, PIPELINE_ACTIVATION_OPERATION, StageLifecycleSnapshot, StageLifecycleState,
};
use crate::distributed::request_tracker::RequestId;
use crate::distributed::transport_factory::bind_transport;
use crate::distributed::{TensorDecodeLimits, Transport, TransportBackend, TransportMessage};
use crate::worker_failfast::run_core_thread_or_abort;

use super::stage_executor::{LoadedStageExecutor, StageExecutionInput, StageExecutionOutput};
use super::wire_tensor::{
    StageWireLimits, deserialize_wire_tensor_with_limits, sequence_length, serialize_mlx_array,
};
use super::{StageAssignment, StageExecutor};

pub(crate) const PIPELINE_STAGE_COMMAND_OPERATION: &str = "pipeline_stage_command";
pub(crate) const PIPELINE_STAGE_RESPONSE_OPERATION: &str = "pipeline_stage_response";

/// Most sequences one stage holds prepared at once (#2726). A coordinator's
/// live sequences are bounded by its scheduler cache pool, far below this;
/// the cap only stops a holder of the secret from growing the stage's
/// per-sequence state without bound. Not configurable.
pub(crate) const MAX_STAGE_SEQUENCES: usize = 4096;

/// How long an owned sequence may go without a command or activation from
/// its owner before a `PrepareSequence` that finds the stage at
/// [`MAX_STAGE_SEQUENCES`] may reap it (#2762). A coordinator that crashed
/// leaves its in-flight sequences, with their KV caches, counted against
/// the cap until the stage restarts; reaping only at the cap changes nothing
/// until those leaks actually block admission. Not configurable.
pub(crate) const STAGE_SEQUENCE_IDLE_TTL: Duration = Duration::from_secs(600);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RemoteStageCommand {
    PrepareSequence {
        request_id: String,
    },
    ReleaseSequence {
        request_id: String,
    },
    BeginDrain,
    CancelRequest {
        request_id: String,
    },
    Shutdown,
    RunEntry {
        request_id: String,
        micro_batch_id: u32,
        #[serde(with = "super::wire_bytes::base64_bytes")]
        input_ids: Vec<u8>,
        #[serde(with = "super::wire_bytes::base64_bytes_opt")]
        attention_mask: Option<Vec<u8>>,
        /// Sequence position the request samples (a prefill's last prompt
        /// row); the final stage projects only that row through the LM head
        /// (#3074). Absent from an older coordinator, which gets every
        /// position as before.
        #[serde(default)]
        last_pos: Option<u32>,
    },
    ProbeState,
}

/// Envelope for every coordinator command.
///
/// `nonce` is a fresh random value per exchange; the stage echoes it in the
/// reply so the coordinator can tell this exchange's answer from a stale or
/// forged frame. `reply_addr` is informational: the reply to a command goes
/// to the authenticated source of the command, and the `RunResult` or
/// `Error` of a forward activation goes to the authenticated source of the
/// sequence's `PrepareSequence` (#2714).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteStageRequest {
    pub reply_addr: String,
    #[serde(default)]
    pub nonce: u64,
    pub command: RemoteStageCommand,
}

/// Every variant echoes the request `nonce` so forged `Ack`, `Error`, and
/// `State` frames are rejected by the coordinator, not only `RunResult`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RemoteStageResponse {
    Ack {
        stage_index: u32,
        #[serde(default)]
        nonce: u64,
        state: StageLifecycleSnapshot,
    },
    RunResult {
        stage_index: u32,
        #[serde(default)]
        nonce: u64,
        request_id: String,
        micro_batch_id: u32,
        /// Wire-format tensor bytes, base64 in JSON (#2656): the per-token
        /// logits of a 150k-vocabulary model are the largest frame of a
        /// decode step.
        #[serde(with = "super::wire_bytes::base64_bytes")]
        logits: Vec<u8>,
    },
    State {
        stage_index: u32,
        #[serde(default)]
        nonce: u64,
        state: StageLifecycleSnapshot,
    },
    Error {
        stage_index: u32,
        #[serde(default)]
        nonce: u64,
        request_id: Option<String>,
        message: String,
        state: Option<StageLifecycleSnapshot>,
    },
}

impl RemoteStageResponse {
    /// The echoed exchange nonce.
    pub fn nonce(&self) -> u64 {
        match self {
            Self::Ack { nonce, .. }
            | Self::RunResult { nonce, .. }
            | Self::State { nonce, .. }
            | Self::Error { nonce, .. } => *nonce,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RemoteStageServiceConfig {
    pub model_dir: PathBuf,
    pub bind_address: String,
    pub transport_backend: TransportBackend,
    pub stage_assignment: StageAssignment,
    pub num_stages: u32,
    /// The coordinator's control address. Commands from any other peer are
    /// dropped, authenticated or not.
    pub coordinator_peer: String,
    pub upstream_peer: Option<String>,
    pub downstream_peer: Option<String>,
    /// Cluster authentication; required, there is no unauthenticated mode.
    pub auth: Arc<ClusterAuth>,
}

/// Builds the stage executor inside the service thread, so executors that
/// are not `Send` (MLX-backed) never cross a thread boundary.
type ExecutorFactory = Box<dyn FnOnce() -> Result<Box<dyn StageExecutor>> + Send>;

struct RemoteStageService {
    stage_index: u32,
    num_stages: u32,
    transport: Arc<dyn Transport>,
    executor: Box<dyn StageExecutor>,
    caches_by_request: HashMap<String, Vec<KVCache>>,
    active_requests: HashSet<String>,
    coordinator: PeerMatcher,
    /// Request id to the authenticated identity that sent its
    /// `PrepareSequence` (#2714). Only that identity may run, cancel,
    /// release or re-prepare the sequence, and the final stage sends the
    /// `RunResult` there rather than to the configured coordinator address,
    /// which may name no single host (`0.0.0.0:19000` from a `--pp-auto`
    /// coordinator on every interface). Every `RunEntry` is preceded by a
    /// `PrepareSequence` broadcast that records the owner (#2694); the entry
    /// is removed when the request finishes, or reaped at the cap once the
    /// owner has not acted on it for `idle_ttl` (#2762).
    sequence_owners: HashMap<String, OwnedSequence>,
    /// Most entries `sequence_owners` may hold ([`MAX_STAGE_SEQUENCES`]);
    /// unowned ids create no state, so this bounds every per-sequence map.
    max_sequences: usize,
    /// Idle time after which a `PrepareSequence` at the cap reaps an owned
    /// sequence ([`STAGE_SEQUENCE_IDLE_TTL`]).
    idle_ttl: Duration,
    upstream: Option<PeerMatcher>,
    downstream: Option<PeerMatcher>,
    lifecycle: StageLifecycleState,
    /// Shape bounds for the tensors peers send this stage (#2716).
    wire_limits: PeerDecodeLimits,
}

/// A prepared sequence: the authenticated identity that owns it and when
/// that identity last sent a command or activation for it (#2762).
struct OwnedSequence {
    owner: String,
    last_active: Instant,
}

/// The three peer-facing decode bounds, built once at load so the per-frame
/// decode path does not allocate them again (#2716).
struct PeerDecodeLimits {
    hidden_states: TensorDecodeLimits,
    input_ids: TensorDecodeLimits,
    attention_mask: TensorDecodeLimits,
}

impl RemoteStageService {
    async fn load(
        config: RemoteStageServiceConfig,
        transport: Arc<dyn Transport>,
        executor_factory: ExecutorFactory,
    ) -> Result<Self> {
        ensure!(
            config.stage_assignment.stage_index < config.num_stages as usize,
            "stage assignment index {} exceeds configured stage count {}",
            config.stage_assignment.stage_index,
            config.num_stages
        );
        let peers: Vec<String> = [
            config.upstream_peer.as_ref(),
            config.downstream_peer.as_ref(),
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect();
        transport.connect(&peers).await?;
        let coordinator = PeerMatcher::resolve(&config.coordinator_peer).await;
        let upstream = match &config.upstream_peer {
            Some(peer) => Some(PeerMatcher::resolve(peer).await),
            None => None,
        };
        let downstream = match &config.downstream_peer {
            Some(peer) => Some(PeerMatcher::resolve(peer).await),
            None => None,
        };
        let executor = executor_factory()?;
        let stage_limits = StageWireLimits {
            activation_width: executor.inbound_activation_width(),
            vocab_size: None,
        };
        let wire_limits = PeerDecodeLimits {
            hidden_states: stage_limits.hidden_states(),
            input_ids: stage_limits.input_ids(),
            attention_mask: stage_limits.attention_mask(),
        };
        Ok(Self {
            stage_index: config.stage_assignment.stage_index as u32,
            num_stages: config.num_stages,
            transport,
            executor,
            caches_by_request: HashMap::new(),
            active_requests: HashSet::new(),
            coordinator,
            sequence_owners: HashMap::new(),
            max_sequences: MAX_STAGE_SEQUENCES,
            idle_ttl: STAGE_SEQUENCE_IDLE_TTL,
            upstream,
            downstream,
            lifecycle: StageLifecycleState {
                health: crate::distributed::pipeline::StageHealth::Healthy,
                ..Default::default()
            },
            wire_limits,
        })
    }

    /// Lower the sequence cap; tests use it to reach the cap cheaply.
    #[cfg(test)]
    fn set_max_sequences(&mut self, max_sequences: usize) {
        self.max_sequences = max_sequences;
    }

    /// Lower the idle TTL; tests use it to make a sequence reapable in
    /// milliseconds.
    #[cfg(test)]
    fn set_idle_ttl(&mut self, idle_ttl: Duration) {
        self.idle_ttl = idle_ttl;
    }

    async fn run(mut self, mut shutdown_rx: oneshot::Receiver<()>) -> Result<()> {
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => break,
                recv = self.transport.recv() => {
                    // Only a closed inbound channel is an infrastructure
                    // failure that ends the service.
                    let (from, msg) = recv?;
                    match self.handle_transport_message(&from, msg).await {
                        Ok(true) => break,
                        Ok(false) => {}
                        Err(err) => {
                            // Per-frame condition: a malformed or
                            // unserviceable frame must not take the stage
                            // down. The coordinator times out that exchange
                            // and cleans up; the stage keeps serving.
                            tracing::warn!(
                                "remote stage {}: dropping frame from {from}: {err:#}",
                                self.stage_index
                            );
                        }
                    }
                }
            }
        }
        self.transport.shutdown().await?;
        Ok(())
    }

    async fn handle_transport_message(
        &mut self,
        from: &str,
        msg: TransportMessage,
    ) -> Result<bool> {
        match msg {
            TransportMessage::Control { operation, payload } => {
                if operation == PIPELINE_STAGE_COMMAND_OPERATION {
                    if !self.coordinator.matches(from) {
                        tracing::warn!(
                            "remote stage {}: ignoring command from {from}; only the coordinator \
                             {} may issue commands",
                            self.stage_index,
                            self.coordinator.configured()
                        );
                        return Ok(false);
                    }
                    let request: RemoteStageRequest = serde_json::from_slice(&payload)
                        .context("malformed pipeline_stage_command payload")?;
                    if request.reply_addr != from {
                        tracing::debug!(
                            "remote stage {}: command names reply_addr {} but came from {from}; \
                             replying to the authenticated source",
                            self.stage_index,
                            request.reply_addr
                        );
                    }
                    self.handle_command(from, request.nonce, request.command)
                        .await
                } else if operation == PIPELINE_ACTIVATION_OPERATION {
                    let activation: ActivationMessage = serde_json::from_slice(&payload)
                        .context("malformed pipeline_activation payload")?;
                    if activation.is_reverse_path {
                        // Logits travel straight from the final stage to the
                        // coordinator (#2694); nothing legitimate comes back
                        // along the stages.
                        tracing::warn!(
                            "remote stage {}: dropping reverse activation from {from} for {}:{}; \
                             the final stage sends its result to the coordinator directly",
                            self.stage_index,
                            activation.request_id,
                            activation.micro_batch_id
                        );
                        return Ok(false);
                    }
                    match self.upstream.as_ref() {
                        Some(peer) if peer.matches(from) => {}
                        Some(peer) => {
                            tracing::warn!(
                                "remote stage {}: ignoring forward activation from {from}; expected \
                                 it from {}",
                                self.stage_index,
                                peer.configured()
                            );
                            return Ok(false);
                        }
                        None => {
                            tracing::warn!(
                                "remote stage {}: ignoring forward activation from {from}; this \
                                 stage has no upstream neighbour",
                                self.stage_index
                            );
                            return Ok(false);
                        }
                    }
                    self.handle_activation(activation).await?;
                    Ok(false)
                } else {
                    Ok(false)
                }
            }
            TransportMessage::TensorData { .. } => Ok(false),
        }
    }

    async fn handle_command(
        &mut self,
        reply_addr: &str,
        nonce: u64,
        request: RemoteStageCommand,
    ) -> Result<bool> {
        // Commands that name a sequence are refused when another identity
        // prepared it (#2714); the refusal changes nothing.
        if let Some(request_id) = Self::sequence_of(&request)
            && self.owned_by_other(request_id, reply_addr)
        {
            self.send_request_error(
                reply_addr,
                nonce,
                Some(request_id.to_string()),
                &format!("sequence {request_id} was prepared by another coordinator identity"),
            )
            .await?;
            return Ok(false);
        }
        match request {
            RemoteStageCommand::PrepareSequence { request_id } => {
                // The id is stored in three maps, so an id the coordinator
                // could never have built (empty, over 256 bytes) is refused
                // before anything is stored. The id is not echoed back: it
                // may be as large as a frame.
                if crate::distributed::request_tracker::RequestId::from_string(request_id.clone())
                    .is_none()
                {
                    self.send_request_error(
                        reply_addr,
                        nonce,
                        None,
                        "invalid request id (must be 1 to 256 bytes)",
                    )
                    .await?;
                    return Ok(false);
                }
                if self.lifecycle.draining {
                    self.send_request_error(
                        reply_addr,
                        nonce,
                        Some(request_id),
                        "pipeline stage is draining",
                    )
                    .await?;
                    return Ok(false);
                }
                // A new id beyond the cap is refused and changes nothing; the
                // owner's re-prepare of an id it holds is not a new entry.
                // At the cap, sequences nobody has acted on for the idle TTL
                // are released first (#2762); the refusal stands only if the
                // stage is still full afterwards.
                let is_new = !self.sequence_owners.contains_key(&request_id);
                if is_new && self.sequence_owners.len() >= self.max_sequences {
                    self.reap_idle_sequences();
                }
                if is_new && self.sequence_owners.len() >= self.max_sequences {
                    let message = format!(
                        "pipeline stage already holds {} prepared sequences",
                        self.max_sequences
                    );
                    self.send_request_error(reply_addr, nonce, Some(request_id), &message)
                        .await?;
                    return Ok(false);
                }
                // The first owner starts from fresh state. Unowned commands
                // and activations are refused (#2726), so nothing should be
                // cached under a new id; discarding anything found keeps a
                // second holder of the secret from pre-seeding the KV state
                // of an id the coordinator is about to use even if that
                // refusal regressed. A re-prepare by the owner keeps its own.
                if is_new && let Some(stale) = self.caches_by_request.remove(&request_id) {
                    self.executor.release_caches(&stale);
                }
                self.sequence_owners.insert(
                    request_id.clone(),
                    OwnedSequence {
                        owner: reply_addr.to_string(),
                        last_active: Instant::now(),
                    },
                );
                self.mark_request_started(&request_id);
                self.caches_by_request
                    .entry(request_id)
                    .or_insert_with(|| self.executor.make_caches());
                self.send_response(reply_addr, self.ack_response(nonce))
                    .await?;
                Ok(false)
            }
            RemoteStageCommand::ReleaseSequence { request_id } => {
                self.finish_request(&request_id);
                self.send_response(reply_addr, self.ack_response(nonce))
                    .await?;
                Ok(false)
            }
            RemoteStageCommand::BeginDrain => {
                self.lifecycle.draining = true;
                self.send_response(reply_addr, self.ack_response(nonce))
                    .await?;
                Ok(false)
            }
            RemoteStageCommand::CancelRequest { request_id } => {
                self.finish_request(&request_id);
                self.send_response(reply_addr, self.ack_response(nonce))
                    .await?;
                Ok(false)
            }
            RemoteStageCommand::Shutdown => {
                self.lifecycle.draining = true;
                self.lifecycle.shutdown = true;
                self.lifecycle.health = crate::distributed::pipeline::StageHealth::Failed;
                let active: Vec<String> = self.active_requests.iter().cloned().collect();
                for request_id in active {
                    self.finish_request(&request_id);
                }
                // `finish_request` removed the owners of active sequences;
                // nothing may survive the shutdown, prepared or not.
                self.sequence_owners.clear();
                self.send_response(reply_addr, self.ack_response(nonce))
                    .await?;
                Ok(true)
            }
            RemoteStageCommand::RunEntry {
                request_id,
                micro_batch_id,
                input_ids,
                attention_mask,
                last_pos,
            } => {
                self.handle_run_entry(
                    reply_addr,
                    nonce,
                    request_id,
                    micro_batch_id,
                    &input_ids,
                    attention_mask.as_deref(),
                    last_pos,
                )
                .await
            }
            RemoteStageCommand::ProbeState => {
                self.send_response(
                    reply_addr,
                    RemoteStageResponse::State {
                        stage_index: self.stage_index,
                        nonce,
                        state: self.lifecycle.snapshot(),
                    },
                )
                .await?;
                Ok(false)
            }
        }
    }

    async fn handle_run_entry(
        &mut self,
        reply_addr: &str,
        nonce: u64,
        request_id: String,
        micro_batch_id: u32,
        input_ids: &[u8],
        attention_mask: Option<&[u8]>,
        last_pos: Option<u32>,
    ) -> Result<bool> {
        if self.stage_index != 0 {
            self.send_request_error(
                reply_addr,
                nonce,
                Some(request_id),
                &format!(
                    "stage {} cannot accept entry execution requests",
                    self.stage_index
                ),
            )
            .await?;
            return Ok(false);
        }
        if self.lifecycle.draining && !self.active_requests.contains(&request_id) {
            self.send_request_error(
                reply_addr,
                nonce,
                Some(request_id),
                "pipeline stage is draining",
            )
            .await?;
            return Ok(false);
        }
        // Only a sequence its coordinator prepared on this stage may run
        // (#2726): an unowned id would create caches and a request nobody
        // releases. Refused before the tensors are decoded.
        if !self.touch_sequence(&request_id) {
            let message = format!("sequence {request_id} was not prepared on this stage");
            self.send_request_error(reply_addr, nonce, Some(request_id), &message)
                .await?;
            return Ok(false);
        }
        // A bad wire tensor is the coordinator's (or a forger's) problem,
        // not a reason to stop serving: answer with an error and continue.
        let decoded = deserialize_wire_tensor_with_limits(input_ids, &self.wire_limits.input_ids)
            .and_then(|ids| {
                attention_mask
                    .map(|mask| {
                        deserialize_wire_tensor_with_limits(mask, &self.wire_limits.attention_mask)
                    })
                    .transpose()
                    .map(|mask| (ids, mask))
            });
        let (input_ids, attention_mask) = match decoded {
            Ok(decoded) => decoded,
            Err(err) => {
                self.send_request_error(
                    reply_addr,
                    nonce,
                    Some(request_id),
                    &format!("invalid entry tensors: {err}"),
                )
                .await?;
                return Ok(false);
            }
        };
        self.mark_request_started(&request_id);
        let output = {
            let caches = self
                .caches_by_request
                .entry(request_id.clone())
                .or_insert_with(|| self.executor.make_caches());
            self.executor.execute_last_row(
                StageExecutionInput::TokenIds(input_ids.as_ref().unwrap()),
                caches,
                attention_mask.as_ref().and_then(|mask| mask.as_ref()),
                last_pos.map(|pos| pos as usize),
            )
        };
        match output {
            Err(err) => {
                self.finish_request(&request_id);
                self.send_request_error(reply_addr, nonce, Some(request_id), &err.to_string())
                    .await?;
                Ok(false)
            }
            Ok(StageExecutionOutput::Logits(logits)) => {
                self.send_response(
                    reply_addr,
                    RemoteStageResponse::RunResult {
                        stage_index: self.stage_index,
                        nonce,
                        request_id,
                        micro_batch_id,
                        logits: serialize_mlx_array(logits.as_ref().unwrap())?,
                    },
                )
                .await?;
                Ok(false)
            }
            Ok(StageExecutionOutput::HiddenStates(hidden_states)) => {
                let downstream = self
                    .downstream
                    .as_ref()
                    .map(|peer| peer.configured().to_string())
                    .ok_or_else(|| {
                        anyhow!("entry stage {} has no downstream peer", self.stage_index)
                    })?;
                let seq_len = sequence_length(hidden_states.as_ref().unwrap())?;
                // The exchange nonce rides the forward activation; the final
                // stage echoes it in the RunResult it sends to the
                // coordinator (#2694), so no reply is recorded here.
                if let Err(err) = self
                    .send_activation(
                        &downstream,
                        ActivationMessage::forward(
                            RequestId::from_string(request_id.clone()).ok_or_else(|| {
                                anyhow!("invalid request id for remote entry stage: {request_id}")
                            })?,
                            micro_batch_id,
                            self.stage_index,
                            self.num_stages,
                            serialize_mlx_array(hidden_states.as_ref().unwrap())?,
                            attention_mask
                                .as_ref()
                                .and_then(|mask| mask.as_ref())
                                .map(serialize_mlx_array)
                                .transpose()?,
                            None,
                            seq_len,
                        )
                        .with_reply_nonce(Some(nonce))
                        .with_last_pos(last_pos),
                    )
                    .await
                {
                    self.finish_request(&request_id);
                    self.send_request_error(
                        reply_addr,
                        nonce,
                        Some(request_id.clone()),
                        &err.to_string(),
                    )
                    .await?;
                }
                Ok(false)
            }
        }
    }

    /// Run a forward activation from the upstream stage: hand hidden states
    /// downstream with the same `reply_nonce`, or, on the final stage, send
    /// the logits to the coordinator as the `RunResult` of that nonce.
    ///
    /// Every failure, before or after the executor ran, is routed through
    /// [`Self::report_activation_failure`] (#2714 item b): the request is
    /// finished and the sequence's owner gets the `Error` of the exchange,
    /// so the coordinator does not wait out its stage timeout on a frame
    /// the stage could not serve.
    async fn handle_activation(&mut self, activation: ActivationMessage) -> Result<()> {
        let request_key = activation.request_id.as_str().to_string();
        match self.run_activation(&activation, &request_key).await {
            Ok(()) => Ok(()),
            Err(err) => {
                self.report_activation_failure(&activation, request_key, format!("{err:#}"))
                    .await
            }
        }
    }

    /// The fallible body of [`Self::handle_activation`]; any `Err` is a
    /// failure of this request, not of the stage.
    async fn run_activation(
        &mut self,
        activation: &ActivationMessage,
        request_key: &str,
    ) -> Result<()> {
        ensure!(
            !activation.is_reverse_path,
            "stage {} cannot handle a reverse activation",
            self.stage_index
        );
        ensure!(
            self.stage_index > 0,
            "entry stage {} unexpectedly received forward activation",
            self.stage_index
        );
        // An activation for a sequence no coordinator prepared on this stage
        // never executes (#2726); without an owner the failure is logged and
        // dropped by `report_activation_failure`.
        ensure!(
            self.touch_sequence(request_key),
            "sequence {request_key} was not prepared on this stage"
        );
        let hidden_states = deserialize_wire_tensor_with_limits(
            &activation.tensor_data,
            &self.wire_limits.hidden_states,
        )?;
        let attention_mask = activation
            .attention_mask
            .as_deref()
            .map(|mask| deserialize_wire_tensor_with_limits(mask, &self.wire_limits.attention_mask))
            .transpose()?;
        self.mark_request_started(request_key);
        let output = {
            let caches = self
                .caches_by_request
                .entry(request_key.to_string())
                .or_insert_with(|| self.executor.make_caches());
            self.executor.execute_last_row(
                StageExecutionInput::HiddenStates(hidden_states.as_ref().unwrap()),
                caches,
                attention_mask.as_ref().and_then(|mask| mask.as_ref()),
                activation.last_pos.map(|pos| pos as usize),
            )?
        };
        match output {
            StageExecutionOutput::HiddenStates(hidden_states) => {
                let downstream = self
                    .downstream
                    .as_ref()
                    .map(|peer| peer.configured().to_string())
                    .ok_or_else(|| anyhow!("stage {} has no downstream peer", self.stage_index))?;
                let seq_len = sequence_length(hidden_states.as_ref().unwrap())?;
                let forwarded = ActivationMessage::forward(
                    RequestId::from_string(request_key.to_string()).ok_or_else(|| {
                        anyhow!("invalid request id for remote stage: {request_key}")
                    })?,
                    activation.micro_batch_id,
                    self.stage_index,
                    self.num_stages,
                    serialize_mlx_array(hidden_states.as_ref().unwrap())?,
                    attention_mask
                        .as_ref()
                        .and_then(|mask| mask.as_ref())
                        .map(serialize_mlx_array)
                        .transpose()?,
                    None,
                    seq_len,
                )
                .with_reply_nonce(activation.reply_nonce)
                .with_last_pos(activation.last_pos);
                // A downstream that cannot be reached fails this request,
                // not the stage: tell the coordinator so it does not wait
                // out its timeout (#2712).
                self.send_activation(&downstream, forwarded)
                    .await
                    .map_err(|err| {
                        anyhow!(
                            "stage {} failed to forward the activation to {downstream}: {err:#}",
                            self.stage_index
                        )
                    })
            }
            StageExecutionOutput::Logits(logits) => {
                // Final stage: the logits go once, straight to the
                // coordinator, as the RunResult of the RunEntry exchange whose
                // nonce the activation carried (#2694). Without that nonce
                // the coordinator could not match the frame to an exchange,
                // so there is nothing useful to send.
                let Some(nonce) = activation.reply_nonce else {
                    log_stage_drop(&format!(
                        "remote stage {}: forward activation for {}:{} carries no reply nonce; \
                         dropping its logits (is the entry stage running an older mlxcel version?)",
                        self.stage_index, request_key, activation.micro_batch_id
                    ));
                    return Ok(());
                };
                // The owner check above ran before the executor and the
                // service handles one frame at a time, so the owner is still
                // recorded here; should that ever stop holding, the failure
                // takes the ordinary `report_activation_failure` path.
                let coordinator = self.reply_target(request_key).ok_or_else(|| {
                    anyhow!("sequence {request_key} lost its owner during execution")
                })?;
                let logits = serialize_mlx_array(logits.as_ref().unwrap())?;
                self.send_response(
                    &coordinator,
                    RemoteStageResponse::RunResult {
                        stage_index: self.stage_index,
                        nonce,
                        request_id: request_key.to_string(),
                        micro_batch_id: activation.micro_batch_id,
                        logits,
                    },
                )
                .await
            }
        }
    }

    /// The request id a command names, if any.
    fn sequence_of(request: &RemoteStageCommand) -> Option<&str> {
        match request {
            RemoteStageCommand::PrepareSequence { request_id }
            | RemoteStageCommand::ReleaseSequence { request_id }
            | RemoteStageCommand::CancelRequest { request_id }
            | RemoteStageCommand::RunEntry { request_id, .. } => Some(request_id),
            RemoteStageCommand::BeginDrain
            | RemoteStageCommand::Shutdown
            | RemoteStageCommand::ProbeState => None,
        }
    }

    /// Whether `request_key` was prepared by an identity other than `from`.
    /// An unowned sequence is nobody's to protect here: `PrepareSequence`
    /// claims it, cancel and release are no-ops, and `RunEntry` is refused by
    /// `handle_run_entry` (#2726; every coordinator `RunEntry` follows a
    /// `PrepareSequence`).
    fn owned_by_other(&self, request_key: &str, from: &str) -> bool {
        self.sequence_owners
            .get(request_key)
            .is_some_and(|sequence| sequence.owner != from)
    }

    /// Where the reply for `request_key` goes: the authenticated identity
    /// that prepared the sequence (#2714). `None` when no coordinator
    /// prepared it on this stage; there is no fallback to the configured
    /// coordinator address, which may name no single host, and the caller
    /// logs and drops the frame.
    fn reply_target(&self, request_key: &str) -> Option<String> {
        self.sequence_owners
            .get(request_key)
            .map(|sequence| sequence.owner.clone())
    }

    /// Record that the owner of `request_key` just acted on it, so an
    /// idle-reap at the cap leaves it alone; `false` when nobody owns it.
    fn touch_sequence(&mut self, request_key: &str) -> bool {
        match self.sequence_owners.get_mut(request_key) {
            Some(sequence) => {
                sequence.last_active = Instant::now();
                true
            }
            None => false,
        }
    }

    /// Release every owned sequence whose owner has not acted on it for
    /// `idle_ttl`. Called only when a `PrepareSequence` for a new id finds
    /// the stage at its cap (#2762): the in-flight sequences of a
    /// coordinator that crashed would otherwise count against the cap, with
    /// their KV caches, until the stage restarts. A live request idle that
    /// long fails its next `RunEntry` as not prepared, which fails only that
    /// request.
    fn reap_idle_sequences(&mut self) {
        let now = Instant::now();
        let idle: Vec<String> = self
            .sequence_owners
            .iter()
            .filter(|(_, sequence)| {
                now.saturating_duration_since(sequence.last_active) >= self.idle_ttl
            })
            .map(|(request_id, _)| request_id.clone())
            .collect();
        if idle.is_empty() {
            return;
        }
        tracing::warn!(
            "remote stage {}: releasing {} prepared sequence(s) idle for at least {:?} to admit \
             a new one at the cap of {}",
            self.stage_index,
            idle.len(),
            self.idle_ttl,
            self.max_sequences
        );
        for request_id in &idle {
            self.finish_request(request_id);
        }
    }

    /// Finish a request that failed on this non-entry stage and route the
    /// failure as the `Error` of the `RunEntry` exchange whose `nonce` the
    /// activation carried, so `forward_sequence` fails at once instead of
    /// waiting out its stage timeout (#2712); the coordinator accepts it
    /// from any stage of the pipeline when the nonce and request id match.
    /// It goes to the sequence's owner (#2714); without a reply nonce or an
    /// owner it is logged and dropped, since nothing could correlate it (the
    /// upstream `nonce: 0` Error of earlier builds was never read).
    async fn report_activation_failure(
        &mut self,
        activation: &ActivationMessage,
        request_key: String,
        message: String,
    ) -> Result<()> {
        // Read the owner before finishing: `finish_request` removes it.
        let nonce = activation.reply_nonce;
        let target = self.reply_target(&request_key);
        self.finish_request(&request_key);
        match (nonce, target) {
            (Some(nonce), Some(target)) => {
                self.send_response(
                    &target,
                    RemoteStageResponse::Error {
                        stage_index: self.stage_index,
                        nonce,
                        request_id: Some(request_key),
                        message,
                        state: Some(self.lifecycle.snapshot()),
                    },
                )
                .await
            }
            // The request id came from the upstream frame: escape it before
            // it reaches this stage's log (#2782 item 2).
            (Some(_), None) => {
                log_stage_drop(&format!(
                    "remote stage {}: forward activation for {}:{} failed ({message}) but no \
                     coordinator prepared the sequence on this stage; dropping the error",
                    self.stage_index,
                    loggable_peer_text(&request_key),
                    activation.micro_batch_id
                ));
                Ok(())
            }
            (None, _) => {
                log_stage_drop(&format!(
                    "remote stage {}: forward activation for {}:{} failed and carries no reply \
                     nonce; dropping the error ({message}) (is the entry stage running an older mlxcel version?)",
                    self.stage_index,
                    loggable_peer_text(&request_key),
                    activation.micro_batch_id
                ));
                Ok(())
            }
        }
    }

    async fn send_activation(&self, peer: &str, message: ActivationMessage) -> Result<()> {
        let payload = serde_json::to_vec(&message)?;
        self.transport
            .send(
                peer,
                TransportMessage::Control {
                    operation: PIPELINE_ACTIVATION_OPERATION.to_string(),
                    payload: Bytes::from(payload),
                },
            )
            .await
    }

    async fn send_response(&self, peer: &str, response: RemoteStageResponse) -> Result<()> {
        let payload = serde_json::to_vec(&response)?;
        self.transport
            .send(
                peer,
                TransportMessage::Control {
                    operation: PIPELINE_STAGE_RESPONSE_OPERATION.to_string(),
                    payload: Bytes::from(payload),
                },
            )
            .await
    }

    fn ack_response(&self, nonce: u64) -> RemoteStageResponse {
        RemoteStageResponse::Ack {
            stage_index: self.stage_index,
            nonce,
            state: self.lifecycle.snapshot(),
        }
    }

    fn mark_request_started(&mut self, request_id: &str) {
        if self.active_requests.insert(request_id.to_string()) {
            self.lifecycle.mark_request_started();
        }
    }

    fn finish_request(&mut self, request_id: &str) {
        self.sequence_owners.remove(request_id);
        if self.active_requests.remove(request_id) {
            self.lifecycle.mark_request_finished();
        }
        if let Some(caches) = self.caches_by_request.remove(request_id) {
            self.executor.release_caches(&caches);
        }
    }

    async fn send_request_error(
        &self,
        peer: &str,
        nonce: u64,
        request_id: Option<String>,
        message: &str,
    ) -> Result<()> {
        self.send_response(
            peer,
            RemoteStageResponse::Error {
                stage_index: self.stage_index,
                nonce,
                request_id,
                message: message.to_string(),
                state: Some(self.lifecycle.snapshot()),
            },
        )
        .await
    }
}

/// Log a dropped activation, or activation failure, through the stage-drop
/// warning budget (#2762): at warn while the budget allows, at debug after.
/// Only an authenticated upstream can send such a frame, but one warn per
/// frame would let a misbehaving peer fill the log.
fn log_stage_drop(message: &str) {
    if handshake_warn_allowed(HandshakeWarnClass::StageDrop) {
        tracing::warn!("{message}");
    } else {
        tracing::debug!("{message}");
    }
}

/// Test-only knobs of the stage service. Production always spawns with the
/// default, and outside `cfg(test)` the struct has no fields and `apply`
/// compiles to nothing, so no knob exists in a shipped binary (#2762).
#[derive(Debug, Default, Clone)]
pub(crate) struct StageOverrides {
    /// Lower the prepared-sequence cap below [`MAX_STAGE_SEQUENCES`].
    #[cfg(test)]
    pub(crate) max_sequences: Option<usize>,
    /// Lower the idle TTL below [`STAGE_SEQUENCE_IDLE_TTL`].
    #[cfg(test)]
    pub(crate) idle_ttl: Option<Duration>,
    /// A tracing dispatcher installed as the service thread's default, so a
    /// test can capture what the stage logs.
    #[cfg(test)]
    pub(crate) log_dispatch: Option<tracing::Dispatch>,
}

impl StageOverrides {
    #[cfg(test)]
    fn apply(&self, service: &mut RemoteStageService) {
        if let Some(max_sequences) = self.max_sequences {
            service.set_max_sequences(max_sequences);
        }
        if let Some(idle_ttl) = self.idle_ttl {
            service.set_idle_ttl(idle_ttl);
        }
    }

    #[cfg(not(test))]
    fn apply(&self, _service: &mut RemoteStageService) {}

    #[cfg(test)]
    fn log_guard(&self) -> Option<tracing::subscriber::DefaultGuard> {
        self.log_dispatch
            .as_ref()
            .map(tracing::dispatcher::set_default)
    }

    #[cfg(not(test))]
    fn log_guard(&self) -> Option<tracing::subscriber::DefaultGuard> {
        None
    }
}

pub struct RemoteStageServiceHandle {
    local_addr: String,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<std::thread::JoinHandle<Result<()>>>,
    /// Resolves when the service thread has returned, so a supervisor can
    /// react to a service that died (for example a neighbour that rejected
    /// the cluster handshake) instead of waiting for a shutdown signal.
    exited_rx: Option<oneshot::Receiver<()>>,
}

impl RemoteStageServiceHandle {
    /// Spawn the service, loading the stage executor from `config.model_dir`.
    pub fn spawn(config: RemoteStageServiceConfig) -> Result<Self> {
        let model_dir = config.model_dir.clone();
        let stage_assignment = config.stage_assignment.clone();
        Self::spawn_with_executor(
            config,
            Box::new(move || {
                LoadedStageExecutor::load(&model_dir, &stage_assignment)
                    .with_context(|| {
                        format!(
                            "failed to load remote stage {} from {}",
                            stage_assignment.stage_index,
                            model_dir.display()
                        )
                    })
                    .map(|executor| Box::new(executor) as Box<dyn StageExecutor>)
            }),
        )
    }

    /// Spawn the service around an executor built by `executor_factory` on
    /// the service thread. Tests use this to drive the control plane without
    /// model weights.
    pub(crate) fn spawn_with_executor(
        config: RemoteStageServiceConfig,
        executor_factory: ExecutorFactory,
    ) -> Result<Self> {
        Self::spawn_service(config, executor_factory, StageOverrides::default())
    }

    /// [`Self::spawn_with_executor`] with the test-only knobs of
    /// `overrides` applied (a lower sequence cap, a shorter idle TTL, a log
    /// subscriber for the service thread).
    #[cfg(test)]
    pub(crate) fn spawn_with_overrides(
        config: RemoteStageServiceConfig,
        executor_factory: ExecutorFactory,
        overrides: StageOverrides,
    ) -> Result<Self> {
        Self::spawn_service(config, executor_factory, overrides)
    }

    fn spawn_service(
        config: RemoteStageServiceConfig,
        executor_factory: ExecutorFactory,
        overrides: StageOverrides,
    ) -> Result<Self> {
        let (startup_tx, startup_rx) = std::sync::mpsc::channel::<Result<String>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let (exited_tx, exited_rx) = oneshot::channel();
        let join_handle = std::thread::spawn(move || -> Result<()> {
            // Held for the thread's life so a test's subscriber sees every
            // line the service logs; `None` outside tests.
            let _log_guard = overrides.log_guard();
            // Re-impose fail-fast on this core inference thread under release
            // `panic = "unwind"` (issue #375): `RemoteStageService::run` executes
            // core model forward passes for this pipeline stage, so an uncaught
            // panic must abort the stage process for a supervised restart. Without
            // this, a panic would unwind out of the thread and leave
            // `serve_remote_pipeline_stage` (src/server/startup.rs) parked on
            // `ctrl_c` with a zombie stage that a supervisor will not restart. A
            // normal `Err` return is the contained path: the wrapper forwards it
            // to the join side unchanged, so only a panic aborts. Per-frame
            // errors (malformed or unauthorized frames) never reach here: the
            // run loop logs them and keeps serving (#2637); only a closed
            // transport channel returns `Err` from `run`.
            let result =
                run_core_thread_or_abort("remote-pipeline-stage", move || -> Result<()> {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .context("failed to build remote stage runtime")?;
                    runtime.block_on(async move {
                        let transport = bind_transport(
                            config.transport_backend,
                            &config.bind_address,
                            Some(Arc::clone(&config.auth)),
                        )
                        .await?;
                        let local_addr = transport.local_addr()?;
                        startup_tx
                            .send(Ok(local_addr))
                            .map_err(|_| anyhow!("failed to publish remote stage local address"))?;
                        let mut service =
                            RemoteStageService::load(config, transport, executor_factory).await?;
                        overrides.apply(&mut service);
                        service.run(shutdown_rx).await
                    })
                });
            let _ = exited_tx.send(());
            result
        });
        let local_addr = startup_rx
            .recv()
            .map_err(|_| anyhow!("remote stage startup channel dropped"))??;
        Ok(Self {
            local_addr,
            shutdown_tx: Some(shutdown_tx),
            join_handle: Some(join_handle),
            exited_rx: Some(exited_rx),
        })
    }

    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Wait until the service thread has exited for any reason. Resolves
    /// immediately if it already has; `shutdown` then returns its result.
    pub async fn exited(&mut self) {
        if let Some(rx) = self.exited_rx.take() {
            let _ = rx.await;
        }
    }

    pub fn shutdown(mut self) -> Result<()> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.join_handle.take() {
            handle
                .join()
                .map_err(|_| anyhow!("remote stage thread panicked"))??;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "remote_service_tests.rs"]
mod tests;
