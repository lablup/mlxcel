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

//! The scheduler's side of the output thread (issue #3669, item 3): starting
//! it, routing a request to it when the request joins the decode batch, and
//! taking a routed request back when it is preempted. The thread itself is
//! `crate::server::batch::output_thread`.

use super::*;
use crate::server::batch::output_thread::{OutputWorker, output_thread_requested};

impl BatchScheduler {
    /// Start the worker's output thread where `MLXCEL_OUTPUT_THREAD` allows
    /// it (CUDA only, on by default) and no speculative dispatch drives the
    /// decode loop. Called by the worker before it serves, not by the
    /// constructor, so schedulers built by tests keep streaming on their own
    /// thread unless a test asks otherwise.
    ///
    /// Used by: `spawn_model_worker_with_batch_config`
    pub(crate) fn enable_output_thread(&mut self) {
        if self.output_worker.is_some()
            || !output_thread_requested()
            || self.should_dispatch_speculative()
        {
            return;
        }
        match OutputWorker::spawn(
            Arc::clone(&self.tokenizer),
            Some(Arc::clone(&self.batch_observability)),
        ) {
            Ok(worker) => {
                tracing::info!(
                    "decode output thread: detokenization and streaming of requests without \
                     stop strings run off the scheduler thread (#3669)"
                );
                self.output_worker = Some(worker);
            }
            Err(err) => {
                tracing::warn!("decode output thread unavailable, streaming stays inline: {err}");
            }
        }
    }

    /// Route `seq`, about to join the decode batch, to the output thread when
    /// there is one and its text cannot decide its next step.
    ///
    /// Used by: `finish_prefill`
    pub(super) fn route_output(&mut self, seq: &mut SequenceInfo) {
        if self.should_dispatch_speculative() {
            return;
        }
        if let Some(worker) = self.output_worker.as_mut() {
            worker.attach(seq, &self.tokenizer);
        }
    }

    /// Take a routed `seq` back from the output thread before it is
    /// re-queued (preemption), so its re-prefill streams on this thread with
    /// its own client sender. A request the output thread already failed, or
    /// that it did not hand back in time, is cancelled: its client has seen
    /// an error or its stream end.
    pub(super) fn unroute_output(seq: &mut SequenceInfo) {
        let Some(routed) = seq.routed.take() else {
            return;
        };
        match routed.detach() {
            Some(client) => seq.response_tx = client,
            None => {
                tracing::warn!(
                    seq_id = %seq.seq_id,
                    "output thread did not hand a preempted request back; cancelling it"
                );
                seq.cancelled.store(true, Ordering::Relaxed);
            }
        }
    }

    /// The output thread's counters, for tests.
    #[cfg(test)]
    pub(super) fn routed_requests(&self) -> Option<u64> {
        self.output_worker.as_ref().map(|worker| {
            worker
                .stats()
                .attached
                .load(std::sync::atomic::Ordering::Relaxed)
        })
    }
}
