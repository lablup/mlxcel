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

//! Pipelined decode graphs (issue #3669).
//!
//! #3668 answers an eligible CUDA decode step by launching a captured graph,
//! but the replay was synchronous: launch, wait for the tokens, then run the
//! step's host bookkeeping while the GPU idles. The lookahead pipeline (#632)
//! overlaps exactly that bookkeeping with the next step, but only for eager
//! steps. This module joins the two. A tick that is both a decode-graph step
//! and a lookahead tick runs the lookahead state machine with the engine
//! armed for graphs, and the two halves of a pipelined step change as
//! follows:
//!
//! - **Submit.** Step n+1 is built in the replayable structure and run
//!   through `DecodeGraphs::submit` (`Engine::submit_graph_padded`). A step
//!   that matches a captured graph is launched with a copy of its tokens
//!   into a pinned slot queued behind it, and returns without waiting.
//! - **Feedback.** Step n+1's input tokens are step n's sampled tokens,
//!   copied on the device into the token slot of the persistent step-input
//!   buffer (`step_inputs::stage_i32_from_device`). The staged layout is the
//!   one a host-staged input has, so the step keys like the synchronous
//!   graph step and replays the same graph.
//! - **Collect.** Step n's tokens come from its pinned copy after its event
//!   ([`LookaheadRead::Graph`]), never through MLX: the arrays of a
//!   pipelined replay are adopted before their kernels run, and the next
//!   launch of the same graph overwrites them.
//!
//! The GPU then runs step n+1 while the host commits step n (stop checks,
//! detokenization, streaming). Everything else is the #632 state machine
//! unchanged: the teardown on a finishing row, an admission, a preemption or
//! a changed id set waits for the in-flight step, unwinds the speculative
//! appends and re-runs the tick synchronously, which for a graph tick is the
//! synchronous replay.
//!
//! Only CUDA reaches this: the decode-graph mode is off on every other
//! backend (`mlxcel_core::step_graph::mode_from`), so no tick is a graph tick
//! and every lookahead stays [`LookaheadRead::Lazy`].

use mlxcel_core::engine::StepTokens;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{
    BatchScheduler, DecodeLookahead, FusedSampleParams, SequenceId, decode_graphs::DecodeGraphTick,
    decode_tick, lookahead_teardown_positions,
};

/// How a [`DecodeLookahead`]'s tokens reach the host.
#[derive(Debug)]
pub(super) enum LookaheadRead {
    /// An eager step scheduled with `async_eval`: read the lazy array.
    Lazy,
    /// A decode-graph step: its tokens are on the host already (it was
    /// evaluated or captured) or on their way to a pinned slot (a pipelined
    /// replay).
    Graph(StepTokens),
}

impl BatchScheduler {
    /// Whether pipelined decode graphs are on: the decode-graph mode
    /// replays without verifying and `MLXCEL_DECODE_GRAPH_PIPELINE` is not
    /// off. False on every backend but CUDA, where the mode is off.
    pub(super) fn pipelined_graphs(&self) -> bool {
        self.decode_graph_pipeline && self.decode_graph_mode.pipelines()
    }

    /// Whether this tick, already a decode-graph tick, runs on the lookahead
    /// pipeline with the engine armed for graphs instead of as a synchronous
    /// replay.
    ///
    /// Used by: `run_decode_tick`
    pub(super) fn graph_pipeline_tick(&self, tick: DecodeGraphTick) -> Option<FusedSampleParams> {
        tick.pipeline_params
    }

    /// Whether the engine is armed for a decode-graph step this tick.
    pub(super) fn decode_graphs_armed(&self) -> bool {
        self.engine
            .decode_graphs()
            .is_some_and(mlxcel_core::engine::DecodeGraphs::armed)
    }

    /// Step n's tokens on the host, one per `la.ids` entry. Blocks on the
    /// step's own completion only: on the lazy array's evaluation, or on the
    /// event behind a pipelined replay's copy, while step n+1 keeps running.
    pub(super) fn read_lookahead(&mut self, la: &mut DecodeLookahead) -> Result<Vec<i32>, String> {
        let rows = la.ids.len();
        match &mut la.read {
            LookaheadRead::Lazy => decode_tick::read_lookahead_tokens(&la.tokens),
            LookaheadRead::Graph(read) => {
                decode_tick::injected_lookahead_read_failure()?;
                let host = match read {
                    StepTokens::Host(host) => host,
                    StepTokens::Pending(pending) => {
                        return match self.engine.decode_graphs_mut() {
                            Some(graphs) => {
                                graphs.wait(pending, rows)?;
                                Ok(graphs.take_read_tokens())
                            }
                            None => pending.wait(rows),
                        };
                    }
                };
                if host.len() < rows {
                    return Err(format!(
                        "decode graph returned {} tokens for {rows} rows",
                        host.len()
                    ));
                }
                host.truncate(rows);
                Ok(std::mem::take(host))
            }
        }
    }

    /// Return a consumed graph read's allocation to the engine.
    pub(super) fn recycle_lookahead_tokens(&mut self, graph_read: bool, tokens: Vec<i32>) {
        if graph_read && let Some(graphs) = self.engine.decode_graphs_mut() {
            graphs.recycle_read_tokens(tokens);
        }
    }

    /// Wait for `la`'s step to finish on the GPU without reading it, before
    /// its speculative appends are unwound. `Err` is the step's failure.
    pub(super) fn quiesce_lookahead(&mut self, la: &DecodeLookahead) -> Result<(), String> {
        match &la.read {
            LookaheadRead::Lazy => mlxcel_core::try_eval(&la.tokens).map_err(|e| e.to_string()),
            LookaheadRead::Graph(StepTokens::Host(_)) => Ok(()),
            LookaheadRead::Graph(StepTokens::Pending(pending)) => {
                decode_tick::injected_lookahead_read_failure()?;
                match self.engine.decode_graphs_mut() {
                    Some(graphs) => graphs.wait(pending, 0).map(|_| ()),
                    None => pending.wait(0).map(drop),
                }
            }
        }
    }

    /// Unwind a stored lookahead that is dropped unread (an admission, a
    /// preemption, a completion, a stale id set): trim its one speculative
    /// append per row and return the rows whose rewind failed, like
    /// [`Self::apply_lookahead_trim`].
    ///
    /// A pipelined replay still in flight is waited for first. Its tokens are
    /// not needed, but its wait is the only place a CUDA failure of that
    /// launch surfaces against the step that caused it: the wait disables
    /// decode graphs and the failure is counted here, instead of the error
    /// surfacing later in an unrelated evaluation (an admitted prompt's
    /// prefill). The wait also completes the step before anything reads the
    /// arrays it adopted, which carry no event. An eager or already-read step
    /// is trimmed as before, without a wait.
    pub(super) fn unwind_stored_lookahead(&mut self, la: DecodeLookahead) -> Vec<SequenceId> {
        if matches!(la.read, LookaheadRead::Graph(StepTokens::Pending(_)))
            && let Err(err) = self.quiesce_lookahead(&la)
        {
            let _ = self.record_eval_failure(&err);
        }
        let failed = self.apply_lookahead_trim(&la.ids, lookahead_teardown_positions(false));
        if let LookaheadRead::Graph(StepTokens::Host(tokens)) = la.read {
            self.recycle_lookahead_tokens(true, tokens);
        }
        failed
    }

    /// The `[B, 1]` input of the step after `la`, fed from `la`'s tokens on
    /// the device. On an armed graph tick the tokens are copied into the
    /// step-input buffer's token slot, so the step keys like a host-staged
    /// one and replays the same graph; otherwise (or when that copy cannot
    /// be staged) it is the lazy cast the eager pipeline has always used.
    /// Call inside the step's step-input scope.
    pub(super) fn lookahead_feed_input(&self, la: &DecodeLookahead) -> UniquePtr<MlxArray> {
        let rows = la.ids.len() as i32;
        if self.decode_graphs_armed()
            && let Some(staged) =
                mlxcel_core::step_inputs::stage_i32_from_device(&la.tokens, &[rows, 1])
        {
            return staged;
        }
        let tokens = if mlxcel_core::array_size(&la.tokens) > la.ids.len() {
            // A decode-graph step sampled the pad rows too.
            mlxcel_core::slice(&la.tokens, &[0], &[rows])
        } else {
            UniquePtr::null()
        };
        let tokens = if tokens.is_null() {
            &la.tokens
        } else {
            &tokens
        };
        mlxcel_core::engine::lookahead_feedback_input(tokens)
    }
}
