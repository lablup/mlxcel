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

//! Single dedicated-thread worker for the `--decision-model` checkpoint.
//!
//! The same design as [`super::rerank_worker`]: MLX work is thread-affine, so
//! the worker thread installs its own default stream, loads the
//! [`LoadedDecisionModel`] on itself and serves one command at a time from a
//! bounded channel. A full queue is [`DecisionProviderError::QueueFull`]
//! (`503`), a missed reply deadline is [`DecisionProviderError::Timeout`]
//! (`504`), and every prediction runs under `catch_unwind` so one bad request
//! cannot kill the worker.
//!
//! A timed-out request sets its command's cancel flag, so a command still in
//! the queue is skipped rather than run for a caller that already got `504`.
//! The flag is also installed for the running prediction
//! ([`crate::decision::with_cancellation`]), so a scorer whose request is many
//! sequential forwards stops at its next one.
//!
//! After every answered command the worker clears the MLX buffer cache (as the
//! embedding and rerank workers do, #3209): a long prefill would otherwise keep
//! its freed buffers cached next to the chat model.
//! The request's temp files travel with the command and are dropped on this
//! thread once the prediction has finished, never under a running decode
//! (issue #3296).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use mlxcel_core::streams::{
    install_thread_local_default_stream, new_thread_local_generation_stream,
    synchronize_thread_local_stream,
};
use serde_json::Value;

use crate::decision::loader::declarations;
use crate::decision::{
    DecisionKind, LoadedDecisionModel, check_result, load_decision_model, with_cancellation,
};
use crate::multimodal::video::PrivateTempDir;
use crate::server::decision_model::{
    DecisionMedia, DecisionModelProvider, DecisionProviderError, DecisionResult, MediaKind,
    Question, QuestionKind,
};
use crate::server::model_provider::{
    WorkerExitObserver, enqueue_shutdown_command, observe_worker_exit, wait_for_worker_exit,
};
use crate::server::panic_report::panic_text;

/// Reported when a request cannot reach the worker thread.
const WORKER_GONE: &str = "decision worker thread is no longer running";

/// Static facts about the loaded model, sent back once the worker is ready.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecisionWorkerInfo {
    pub kind: DecisionKind,
    pub model_type: String,
    pub decision_types: Vec<QuestionKind>,
    pub decision_media: Vec<MediaKind>,
}

/// What one prediction sends back: its result, or the panic it ended in.
type Outcome = Result<Result<DecisionResult, DecisionProviderError>, RecoveredPanic>;

type Reply = mpsc::Sender<Outcome>;

/// The message of a caught panic on its way to the waiting request.
///
/// `decision_error_response` logs what a request receives. A request that
/// timed out receives nothing, so a panic dropped without being received is
/// logged here (issue #4404). Dropping covers both ways to miss it: the send
/// finds no receiver, or the receiver goes away with the reply still in the
/// channel.
struct RecoveredPanic(Option<String>);

impl RecoveredPanic {
    fn new(message: String) -> Self {
        Self(Some(message))
    }

    /// The error for a request that received the panic and reports it.
    fn into_error(mut self) -> DecisionProviderError {
        DecisionProviderError::Internal(self.0.take().unwrap_or_default())
    }
}

impl Drop for RecoveredPanic {
    fn drop(&mut self) {
        if let Some(message) = self.0.take() {
            tracing::error!(
                target: "mlxcel::decision",
                "decision prediction failed after its request timed out: {message}"
            );
        }
    }
}

enum DecisionCommand {
    Predict {
        state: Option<Value>,
        questions: Vec<(String, Question)>,
        media: Box<DecisionMedia>,
        /// Server-owned temp files behind `media`, dropped by the worker
        /// after the prediction (or the skip) instead of by the caller.
        temp_files: Vec<PrivateTempDir>,
        /// Set by the caller when it stops waiting for the reply.
        cancelled: Arc<AtomicBool>,
        respond: Reply,
    },
    Shutdown,
}

/// Owns the dedicated thread that loads and runs one decision model.
#[derive(Debug)]
struct DecisionWorker {
    sender: Mutex<mpsc::SyncSender<DecisionCommand>>,
    request_timeout: Duration,
    info: DecisionWorkerInfo,
    handle: Option<JoinHandle<()>>,
    worker_exit: Arc<WorkerExitObserver>,
}

impl DecisionWorker {
    /// `after_command` runs on the worker thread after each answered request;
    /// production passes [`mlxcel_core::memory::clear_cache`].
    fn spawn<L>(
        queue_depth: usize,
        request_timeout: Duration,
        loader: L,
        after_command: fn(),
    ) -> anyhow::Result<Self>
    where
        L: FnOnce() -> anyhow::Result<LoadedDecisionModel> + Send + 'static,
    {
        let capacity = queue_depth.max(1);
        let request_timeout = if request_timeout == Duration::ZERO {
            Duration::from_secs(crate::server::config::DEFAULT_EMBEDDING_REQUEST_TIMEOUT_SECS)
        } else {
            request_timeout
        };
        let (command_tx, command_rx) = mpsc::sync_channel::<DecisionCommand>(capacity);
        let (ready_tx, ready_rx) = mpsc::channel::<Result<DecisionWorkerInfo, String>>();
        let handle = thread::Builder::new()
            .name("decision-worker".to_string())
            .spawn(move || worker_loop(loader, command_rx, ready_tx, after_command))
            .map_err(|e| anyhow::anyhow!("failed to spawn decision worker thread: {e}"))?;

        match ready_rx.recv() {
            Ok(Ok(info)) => {
                let (handle, worker_exit) = observe_worker_exit(handle);
                Ok(Self {
                    sender: Mutex::new(command_tx),
                    request_timeout,
                    info,
                    handle: Some(handle),
                    worker_exit,
                })
            }
            Ok(Err(message)) => {
                let _ = handle.join();
                Err(anyhow::anyhow!("{message}"))
            }
            Err(_) => {
                let _ = handle.join();
                Err(anyhow::anyhow!(
                    "decision worker thread exited before reporting readiness"
                ))
            }
        }
    }

    fn shutdown_and_wait(&self, timeout: Duration) -> anyhow::Result<()> {
        let started = std::time::Instant::now();
        let _ = enqueue_shutdown_command(&self.sender, DecisionCommand::Shutdown, timeout);
        let remaining = timeout.saturating_sub(started.elapsed());
        wait_for_worker_exit(&self.worker_exit, remaining, "decision model worker")
    }

    fn predict(
        &self,
        state: Option<Value>,
        questions: Vec<(String, Question)>,
        media: DecisionMedia,
        temp_files: Vec<PrivateTempDir>,
    ) -> Result<DecisionResult, DecisionProviderError> {
        let (respond, reply) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let command = DecisionCommand::Predict {
            state,
            questions,
            media: Box::new(media),
            temp_files,
            cancelled: Arc::clone(&cancelled),
            respond,
        };
        {
            let sender = self.sender.lock().map_err(|_| {
                DecisionProviderError::Internal("decision worker channel poisoned".to_string())
            })?;
            match sender.try_send(command) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(_)) => return Err(DecisionProviderError::QueueFull),
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    return Err(DecisionProviderError::Internal(WORKER_GONE.to_string()));
                }
            }
        }
        match reply.recv_timeout(self.request_timeout) {
            Ok(Ok(result)) => result,
            Ok(Err(panic)) => Err(panic.into_error()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                cancelled.store(true, Ordering::Release);
                Err(DecisionProviderError::Timeout)
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err(DecisionProviderError::Internal(WORKER_GONE.to_string()))
            }
        }
    }
}

impl Drop for DecisionWorker {
    fn drop(&mut self) {
        if let Ok(sender) = self.sender.lock() {
            let _ = sender.send(DecisionCommand::Shutdown);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn worker_loop<L>(
    loader: L,
    commands: mpsc::Receiver<DecisionCommand>,
    ready: mpsc::Sender<Result<DecisionWorkerInfo, String>>,
    after_command: fn(),
) where
    L: FnOnce() -> anyhow::Result<LoadedDecisionModel>,
{
    let stream = new_thread_local_generation_stream();
    install_thread_local_default_stream(stream.as_ref());

    let mut loaded = match loader() {
        Ok(loaded) => loaded,
        Err(err) => {
            let _ = ready.send(Err(format!("{err:#}")));
            return;
        }
    };
    let (decision_types, decision_media) = declarations(loaded.model.as_ref());
    let info = DecisionWorkerInfo {
        kind: loaded.kind,
        model_type: loaded.model_type.clone(),
        decision_types,
        decision_media,
    };
    if ready.send(Ok(info)).is_err() {
        return;
    }
    drop(ready);

    // `AssertUnwindSafe` is sound for the rerank worker's reason: the model is
    // owned and used by this thread alone.
    while let Ok(command) = commands.recv() {
        match command {
            DecisionCommand::Predict {
                state,
                questions,
                media,
                temp_files,
                cancelled,
                respond,
            } => {
                if cancelled.load(Ordering::Acquire) {
                    // The caller already answered 504; dropping the command
                    // here removes its temp files without running the model.
                    tracing::debug!(
                        target: "mlxcel::decision",
                        "skipping a decision request whose caller timed out"
                    );
                    continue;
                }
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let result = with_cancellation(Arc::clone(&cancelled), || {
                        loaded.model.predict(state.as_ref(), &questions, *media)
                    })?;
                    check_result(&questions, &result)?;
                    Ok::<_, crate::decision::DecisionError>(result)
                }));
                synchronize_thread_local_stream(stream.as_ref());
                // The model no longer reads the files.
                drop(temp_files);
                let result = match outcome {
                    Ok(result) => Ok(result.map_err(DecisionProviderError::from)),
                    // `decision_error_response` logs this message and answers
                    // with a fixed one, or the drop logs it when nobody is
                    // waiting.
                    Err(payload) => Err(RecoveredPanic::new(format!(
                        "decision worker recovered from panic: {}",
                        panic_text(payload.as_ref())
                    ))),
                };
                let _ = respond.send(result);
                // A long prefill leaves large freed buffers; release them here,
                // even on errors or a dropped reply channel.
                after_command();
            }
            DecisionCommand::Shutdown => break,
        }
    }
}

/// [`DecisionModelProvider`] backed by a decision worker thread.
pub struct DecisionWorkerProvider {
    worker: DecisionWorker,
    model_id: String,
    created_at: i64,
}

impl std::fmt::Debug for DecisionWorkerProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecisionWorkerProvider")
            .field("model_id", &self.model_id)
            .field("info", &self.worker.info)
            .finish()
    }
}

impl DecisionWorkerProvider {
    /// Spawn the worker and load the checkpoint at `model_path` on it.
    pub fn load(
        model_path: &Path,
        model_id: String,
        queue_depth: usize,
        request_timeout: Duration,
    ) -> anyhow::Result<Self> {
        let model_path = model_path.to_path_buf();
        Self::from_loader(model_id, queue_depth, request_timeout, move || {
            load_decision_model(&model_path)
        })
    }

    /// Spawn the worker around an arbitrary loader (production or test stub).
    pub(crate) fn from_loader<L>(
        model_id: String,
        queue_depth: usize,
        request_timeout: Duration,
        loader: L,
    ) -> anyhow::Result<Self>
    where
        L: FnOnce() -> anyhow::Result<LoadedDecisionModel> + Send + 'static,
    {
        Self::from_loader_with_after_command(
            model_id,
            queue_depth,
            request_timeout,
            loader,
            mlxcel_core::memory::clear_cache,
        )
    }

    /// Tests inject a counter in place of the worker-thread cache clear.
    pub(crate) fn from_loader_with_after_command<L>(
        model_id: String,
        queue_depth: usize,
        request_timeout: Duration,
        loader: L,
        after_command: fn(),
    ) -> anyhow::Result<Self>
    where
        L: FnOnce() -> anyhow::Result<LoadedDecisionModel> + Send + 'static,
    {
        let worker = DecisionWorker::spawn(queue_depth, request_timeout, loader, after_command)?;
        let created_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        Ok(Self {
            worker,
            model_id,
            created_at,
        })
    }

    pub(crate) fn info(&self) -> &DecisionWorkerInfo {
        &self.worker.info
    }
}

impl DecisionModelProvider for DecisionWorkerProvider {
    fn predict(
        &self,
        state: Option<Value>,
        questions: Vec<(String, Question)>,
        media: DecisionMedia,
        temp_files: Vec<PrivateTempDir>,
    ) -> Result<DecisionResult, DecisionProviderError> {
        self.worker.predict(state, questions, media, temp_files)
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn created_at(&self) -> i64 {
        self.created_at
    }

    fn decision_types(&self) -> &[QuestionKind] {
        &self.worker.info.decision_types
    }

    fn decision_media(&self) -> &[MediaKind] {
        &self.worker.info.decision_media
    }

    fn shutdown_and_wait(&self, timeout: Duration) -> anyhow::Result<()> {
        self.worker.shutdown_and_wait(timeout)
    }
}

/// Load `--decision-model` at startup.
///
/// The flag is always explicit (a decision model is never served through
/// `-m`), so any failure is fatal: a command line that asked for
/// `/v1/decisions` never serves `501` for it. The worker reuses the
/// `--embedding-queue-depth` and `--embedding-request-timeout-secs` bounds,
/// as the rerank worker does.
pub(crate) fn resolve_decision_provider(
    path: Option<&Path>,
    model_id: String,
    queue_depth: usize,
    request_timeout_secs: u64,
) -> anyhow::Result<Option<Arc<dyn DecisionModelProvider>>> {
    let Some(path) = path else {
        return Ok(None);
    };
    tracing::info!(
        path = %path.display(),
        model_id = %model_id,
        "Loading decision model for /v1/decisions"
    );
    let provider = DecisionWorkerProvider::load(
        path,
        model_id,
        queue_depth,
        Duration::from_secs(request_timeout_secs),
    )
    .map_err(|err| {
        err.context(format!(
            "failed to load --decision-model {}",
            path.display()
        ))
    })?;
    let info = provider.info();
    tracing::info!(
        kind = info.kind.as_str(),
        model_type = %info.model_type,
        types = ?info.decision_types.iter().map(|k| k.as_str()).collect::<Vec<_>>(),
        media = ?info.decision_media.iter().map(|m| m.field()).collect::<Vec<_>>(),
        "Decision model ready on /v1/decisions"
    );
    Ok(Some(Arc::new(provider)))
}

#[cfg(test)]
#[path = "decision_worker_tests.rs"]
mod tests;
