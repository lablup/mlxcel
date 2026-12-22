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

//! The server side of a disaggregated role node (`--node-role prefill` or
//! `decode`, #4263).
//!
//! While a role loop runs, the scheduler thread reads only the role transport.
//! The worker's request channel then has no reader, so a `Shutdown` or an HTTP
//! generation request would sit in it forever. [`RequestPump`] reads the
//! channel instead, and [`ServingRoleError`] is what the generation routes
//! answer with.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use super::model_provider::{GenerateEvent, ModelRequest};
use super::state::BatchMetrics;
use crate::distributed::ClusterAuth;
use crate::distributed::disaggregated::ServingMode;

/// Upper bounds on a role node's drain, whatever `--shutdown-timeout` says.
///
/// The process joins the worker for at most [`super::WORKER_EXIT_TIMEOUT`]
/// (120 s) and exits 1 past it. On a decode node the rest of that budget
/// covers the last decode tick, the error frames and the model teardown.
const MAX_DECODE_DRAIN: Duration = Duration::from_secs(90);
/// A prompt that finishes just inside a prefill node's drain is still handed
/// off, for up to 78 s: the first token (3 s), the decode node's answer (10 s),
/// the transfer (55 s), its cancellation and error result (4 s), and the
/// answers to the queued requests (6 s).
const MAX_PREFILL_DRAIN: Duration = Duration::from_secs(30);
const _: () = {
    let budget = super::WORKER_EXIT_TIMEOUT.as_secs();
    assert!(MAX_DECODE_DRAIN.as_secs() + 20 <= budget);
    assert!(MAX_PREFILL_DRAIN.as_secs() + 78 + 10 <= budget);
};

/// How often an idle pump checks whether its role loop has ended.
const PUMP_POLL: Duration = Duration::from_millis(100);

/// A role whose loop takes over the scheduler thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ServingRole {
    Prefill,
    Decode,
}

impl ServingRole {
    /// The `--node-role` value.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }

    /// How long this role may keep working after the stop, given the process's
    /// `--shutdown-timeout`.
    pub(crate) fn drain(self, shutdown_timeout: Duration) -> Duration {
        shutdown_timeout.min(match self {
            Self::Prefill => MAX_PREFILL_DRAIN,
            Self::Decode => MAX_DECODE_DRAIN,
        })
    }
}

/// A generation request reached the HTTP port of a node that only serves its
/// role transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "This server is a disaggregated {} node (--node-role {}) and does not generate over HTTP; \
     send the request to the cluster's router (--node-role router).",
    .0.name(), .0.name()
)]
pub(crate) struct ServingRoleError(pub(crate) ServingRole);

impl ServingRoleError {
    /// The client message when `err` is this refusal. [`RequestPump`] can only
    /// send text through [`GenerateEvent::Error`], so that exact text counts.
    pub(crate) fn message_of(err: &anyhow::Error) -> Option<String> {
        if let Some(refusal) = err.downcast_ref::<Self>() {
            return Some(refusal.to_string());
        }
        let text = err.to_string();
        [ServingRole::Prefill, ServingRole::Decode]
            .into_iter()
            .any(|role| Self(role).to_string() == text)
            .then_some(text)
    }
}

/// What a role loop needs before it can start.
pub(crate) struct RoleLoop {
    pub(crate) role: ServingRole,
    pub(crate) bind: SocketAddr,
    pub(crate) cluster_auth: Arc<ClusterAuth>,
}

/// Decide whether a node runs a role loop. `Ok(None)` is a node without one
/// (`Hybrid`, `Router`); `Err` says why a prefill or decode node is
/// misconfigured, in which case it serves HTTP like a single node.
///
/// Used by: the model worker, and the provider, which must reach the same
/// answer before the worker has loaded the model.
pub(crate) fn role_loop(
    mode: ServingMode,
    serving_bind: Option<SocketAddr>,
    decode_peers: &[SocketAddr],
    cluster_auth: Option<&Arc<ClusterAuth>>,
) -> Result<Option<RoleLoop>, String> {
    let role = match mode {
        ServingMode::PrefillOnly => ServingRole::Prefill,
        ServingMode::DecodeOnly => ServingRole::Decode,
        ServingMode::Hybrid | ServingMode::Router => return Ok(None),
    };
    let Some(bind) = serving_bind else {
        return Err("Disaggregated serving role requires --serving-bind".to_string());
    };
    // Startup fails closed before the worker exists, so a missing secret is a
    // programming error rather than an operator one; still never bind an
    // unauthenticated role transport.
    let Some(cluster_auth) = cluster_auth else {
        return Err(format!(
            "Disaggregated serving role has no cluster secret ({})",
            crate::distributed::CLUSTER_SECRET_SOURCES_HELP
        ));
    };
    if role == ServingRole::Prefill && decode_peers.is_empty() {
        return Err(
            "--node-role prefill requires --decode-peers (the decode node to hand KV off to)"
                .to_string(),
        );
    }
    Ok(Some(RoleLoop {
        role,
        bind,
        cluster_auth: Arc::clone(cluster_auth),
    }))
}

/// Reads the worker's request channel while a role loop owns the scheduler
/// thread, on a thread of its own that never touches MLX.
///
/// `Shutdown` or a closed channel cancels the loop's stop token, a generation
/// request is refused at once, and a prompt-cache warm-up is dropped. The
/// provider published the role in [`BatchMetrics`] before the worker started,
/// so it refuses a request before it is queued. Dropping the pump withdraws the
/// role, answers the requests sent since, and joins the thread.
pub(crate) struct RequestPump {
    metrics: Arc<BatchMetrics>,
    done: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl RequestPump {
    pub(crate) fn start(
        role: ServingRole,
        requests: mpsc::Receiver<ModelRequest>,
        stop: CancellationToken,
        metrics: Arc<BatchMetrics>,
    ) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let loop_ended = Arc::clone(&done);
        let thread = std::thread::spawn(move || {
            while !loop_ended.load(Ordering::Acquire) {
                match requests.recv_timeout(PUMP_POLL) {
                    Ok(request) => answer(role, request, &stop),
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        stop.cancel();
                        return;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
            // Answer what was sent before the loop ended. Waiting for a quiet
            // interval instead would let clients that keep asking hold the
            // worker, and the model it has to release, for as long as they like.
            for request in requests.try_iter() {
                answer(role, request, &stop);
            }
        });
        Self {
            metrics,
            done,
            thread: Some(thread),
        }
    }
}

fn answer(role: ServingRole, request: ModelRequest, stop: &CancellationToken) {
    match request {
        ModelRequest::Shutdown => stop.cancel(),
        ModelRequest::Generate { response_tx, .. } => {
            let _ = response_tx.send(GenerateEvent::Error(ServingRoleError(role).to_string()));
        }
        ModelRequest::PromptCacheWarmup { .. } => {}
    }
}

impl Drop for RequestPump {
    fn drop(&mut self) {
        self.metrics.publish_serving_role(None);
        self.done.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
#[path = "serving_role_tests.rs"]
mod tests;
