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

//! Pipelined decode graphs in the raw-completion client (the
//! [`DirectEngine`] counterpart of the scheduler's `graph_pipeline`, issues
//! #3668 and #3669).
//!
//! The client's fused lookahead pipeline builds every step's lazy MLX graph
//! and has MLX encode it, which on CUDA means rebuilding and updating the
//! step's CUDA graphs on the host each token. Where the engine can answer a
//! step by launching a captured graph ([`super::DecodeGraphs`]: CUDA, a
//! fused draw, every layer in the paged pool), the pipeline submits
//! the step through [`super::Engine::submit_graph_padded`] instead:
//!
//! - **Submit.** Step n+1 is built in the replayable structure. A step that
//!   matches a captured graph is launched with its token readback queued
//!   behind it and returns at once.
//! - **Feedback.** Step n+1's input token is step n's sampled token, copied
//!   on the device into the token slot of the step-input buffer
//!   ([`crate::step_inputs::stage_i32_from_device`]), so the step keys like
//!   a host-staged one and replays the same graph. The first step stages
//!   its token from the host the same way.
//! - **Collect.** A replayed step's token comes from its pinned readback
//!   ([`super::DecodeGraphs::wait`]), never through MLX: the arrays of a
//!   pipelined replay are adopted before their kernels run and carry no
//!   event, so any teardown waits for the step first.
//!
//! Everything else is [`DirectEngine::decode_pipelined`]'s state machine.

use super::decode_graphs::StepTokens;
use super::direct::{DirectEngine, DirectEngineError, delivers_to_callback};
use super::direct_decode::{DecodeState, Decoded, Teardown, single};
use super::lookahead::lookahead_feedback_input;
use super::rows::try_tokens_to_host;
use super::{EngineError, StepBatch};
use crate::cache::SequenceId;
use crate::generate::LanguageModel;
use crate::sampling::FusedSampleParams;
use crate::{MlxArray, UniquePtr};

/// One submitted step of the pipeline.
pub(super) struct Submitted {
    /// The step's `[1]` sampled token: lazy for an eager step, adopted from
    /// a launched graph for a replay (on the stream, never read on the host).
    tokens: UniquePtr<MlxArray>,
    /// How a decode-graph step's token reaches the host; `None` for an
    /// eager step, read through MLX.
    graph: Option<StepTokens>,
}

impl Submitted {
    fn pending_replay(&self) -> bool {
        matches!(self.graph, Some(StepTokens::Pending(_)))
    }
}

/// The input of a submitted step.
enum StepInput<'a> {
    /// The first step: the last committed token, from the host.
    Host(i32),
    /// Every later step: the previous step's token, fed on the device.
    Device(&'a Submitted),
}

impl<M: LanguageModel> DirectEngine<M> {
    /// Whether the fused pipeline submits decode-graph steps: the process's
    /// decode-graph mode keeps the replayable step structure and pipelined
    /// replay is not switched off (`MLXCEL_DECODE_GRAPH_PIPELINE`). False on
    /// every backend but CUDA, where the mode is off. The diagnostic modes
    /// (`eager`, `verify`) run each step synchronously inside
    /// [`super::DecodeGraphs::submit`], which costs the pipeline its overlap
    /// but lets a run compare replay against evaluation. The engine's graphs
    /// are enabled on the first call that says yes.
    fn graph_pipeline_on(&mut self) -> bool {
        let mode = crate::step_graph::mode();
        if !mode.stable_structure() || !crate::step_graph::pipeline_requested() {
            return false;
        }
        if self.engine().decode_graphs().is_none() {
            self.engine_mut().enable_decode_graphs(mode, None);
        }
        true
    }

    fn arm_graphs(&mut self, armed: bool) {
        if let Some(graphs) = self.engine_mut().decode_graphs_mut() {
            graphs.arm(armed);
        }
    }

    /// The fused lookahead pipeline with decode graphs armed when they are
    /// on, otherwise exactly the eager pipeline. See the module docs.
    pub(super) fn decode_pipelined<F: FnMut(i32) -> bool>(
        &mut self,
        state: &mut DecodeState<'_>,
        params: &FusedSampleParams,
        teardown: Teardown,
        on_token: &mut F,
    ) -> Result<Decoded, DirectEngineError> {
        let graphs = self.graph_pipeline_on();
        if graphs {
            self.arm_graphs(true);
        }
        let result = self.decode_pipelined_inner(state, params, teardown, on_token);
        if graphs {
            self.arm_graphs(false);
        }
        match result? {
            Pipeline::Done => Ok(Decoded::Finished),
            Pipeline::AtThreshold => Ok(Decoded::AtThreshold),
            // Disarmed above: the synchronous chain runs eager steps.
            Pipeline::Synchronous => {
                self.decode_sync(state, on_token)?;
                Ok(Decoded::Finished)
            }
        }
    }

    fn decode_pipelined_inner<F: FnMut(i32) -> bool>(
        &mut self,
        state: &mut DecodeState<'_>,
        params: &FusedSampleParams,
        teardown: Teardown,
        on_token: &mut F,
    ) -> Result<Pipeline, DirectEngineError> {
        let id = state.id;
        let first = StepInput::Host(state.last_token()?);
        let mut pending = match self.submit_step(id, state, first, params) {
            Ok(submitted) => submitted,
            Err(err) => {
                self.unwind_failed_submit(id, &err, 0, teardown)?;
                return Ok(Pipeline::Synchronous);
            }
        };
        loop {
            // `pending` holds token number `generated.len()`; when that one
            // spends the budget no forward follows it.
            let spends_budget = state.generated.len() + 1 >= state.max_tokens;
            // Nor does one follow it across a RoPE table threshold.
            let at_threshold = state.reencode_due(1);
            let next = if spends_budget || at_threshold {
                None
            } else {
                match self.submit_step(id, state, StepInput::Device(&pending), params) {
                    Ok(submitted) => Some(submitted),
                    Err(err) => {
                        self.unwind_failed_submit(id, &err, 0, teardown)?;
                        if self.commit_step(state, pending, None, teardown, on_token)? {
                            return Ok(Pipeline::Done);
                        }
                        return Ok(Pipeline::Synchronous);
                    }
                }
            };
            let next_ref = next.as_ref();
            if self.commit_step(state, pending, next_ref, teardown, on_token)? {
                return Ok(Pipeline::Done);
            }
            match next {
                Some(submitted) => pending = submitted,
                None if at_threshold => return Ok(Pipeline::AtThreshold),
                // The budget check above and the finish step's length rule
                // agree, so this is unreachable; the synchronous loop
                // continues from the committed state if it ever is not.
                None => return Ok(Pipeline::Synchronous),
            }
        }
    }

    /// Submit one step for `id`: a decode-graph step when the engine is
    /// armed and the step qualifies, the eager lookahead step otherwise.
    fn submit_step(
        &mut self,
        id: SequenceId,
        state: &DecodeState<'_>,
        input: StepInput<'_>,
        params: &FusedSampleParams,
    ) -> Result<Submitted, EngineError> {
        let _scope = self.begin_step_inputs();
        let armed = self
            .engine()
            .decode_graphs()
            .is_some_and(super::DecodeGraphs::armed);
        let in_flight = matches!(input, StepInput::Device(_));
        let input = match input {
            StepInput::Host(token) if armed => crate::step_inputs::stage_i32(&[token], &[1, 1]),
            StepInput::Host(token) => crate::from_slice_i32(&[token], &[1, 1]),
            StepInput::Device(prev) => armed
                .then(|| crate::step_inputs::stage_i32_from_device(&prev.tokens, &[1, 1]))
                .flatten()
                .unwrap_or_else(|| lookahead_feedback_input(&prev.tokens)),
        };
        let batch = StepBatch {
            seq_ids: std::slice::from_ref(&id),
            input: &input,
        };
        let biases = [&state.sampling.token_bias];
        // A device-fed step samples the token after the uncommitted one.
        let keyed = state.keyed_draws(usize::from(in_flight));
        if armed
            && let Some(graph) =
                self.engine_mut()
                    .submit_graph_padded(&batch, params, &biases, &keyed, &[])?
        {
            return Ok(Submitted {
                tokens: graph.tokens,
                graph: Some(graph.read),
            });
        }
        let tokens = self.engine_mut().submit(&batch, params, &biases, &keyed)?;
        Ok(Submitted {
            tokens,
            graph: None,
        })
    }

    /// The host token of a submitted step: from its readback for a graph
    /// step, through MLX for an eager one.
    fn read_step(&mut self, step: &Submitted) -> Result<Vec<i32>, String> {
        match &step.graph {
            Some(StepTokens::Host(host)) => Ok(host.clone()),
            Some(StepTokens::Pending(read)) => match self.engine_mut().decode_graphs_mut() {
                Some(graphs) => graphs.wait(read, 1).map(<[i32]>::to_vec),
                None => Err("decode graphs were dropped with a step in flight".to_string()),
            },
            None => try_tokens_to_host(&step.tokens),
        }
    }

    /// Complete a pipelined replay before its appends are torn down: its
    /// adopted arrays carry no event, and its wait is where a CUDA failure
    /// of that launch surfaces (and disables graphs for the engine).
    fn quiesce(&mut self, step: Option<&Submitted>) {
        if let Some(step) = step.filter(|s| s.pending_replay())
            && let Err(err) = self.read_step(step)
        {
            tracing::debug!(error = %err, "decode graphs: discarded step failed");
        }
    }

    /// Read and commit `pending`'s token. Returns whether the run finished;
    /// `next` owns only an uncommitted append.
    fn commit_step<F: FnMut(i32) -> bool>(
        &mut self,
        state: &mut DecodeState<'_>,
        pending: Submitted,
        next: Option<&Submitted>,
        teardown: Teardown,
        on_token: &mut F,
    ) -> Result<bool, DirectEngineError> {
        let id = state.id;
        let n_uncommitted = 1 + i32::from(next.is_some());
        // Wait only for pending, preserving overlap with the next forward.
        let host = match self.read_step(&pending) {
            Ok(host) => host,
            Err(msg) => {
                drop(pending);
                self.quiesce(next);
                self.retire(id, next.map(|s| &*s.tokens), n_uncommitted, teardown)?;
                return Err(DirectEngineError::Row(msg));
            }
        };
        drop(pending);
        let before = state.generated.len();
        let outcome = single(self.engine_mut().finish_rows(&host, &mut [state.row()]))?;
        if let Some(error) = outcome.error {
            self.quiesce(next);
            self.retire(id, next.map(|s| &*s.tokens), n_uncommitted, teardown)?;
            return Err(DirectEngineError::Row(error.message().to_string()));
        }
        let stopped =
            delivers_to_callback(&state.generated, before, &outcome) && !on_token(outcome.token);
        if stopped || outcome.finish.is_some() {
            if next.is_some() {
                self.quiesce(next);
                self.retire(id, next.map(|s| &*s.tokens), 1, teardown)?;
            }
            return Ok(true);
        }
        Ok(false)
    }
}

/// How [`DirectEngine::decode_pipelined_inner`] ended.
enum Pipeline {
    /// The run finished (or the callback stopped it).
    Done,
    /// Drained where the sequence must be encoded again.
    AtThreshold,
    /// The pipeline gave up; continue on the synchronous chain from the
    /// committed state.
    Synchronous,
}
