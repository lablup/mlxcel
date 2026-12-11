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

//! Decode graphs in the scheduler (issue #3668).
//!
//! On CUDA an eligible decode step is answered by launching a CUDA graph
//! captured from an earlier step of the same shape, instead of evaluating
//! its lazy MLX graph (see `mlxcel_core::step_graph` and
//! `mlxcel_core::engine::decode_graphs`). The scheduler's part is small: it
//! switches the feature on once the persistent step-input buffers exist,
//! routes a graph-eligible tick either to the lookahead pipeline with the
//! engine armed (pipelined replay, #3669, see `graph_pipeline`) or to the
//! synchronous step, and publishes the counters. Every other backend never
//! enables it.

use mlxcel_core::cache::SequenceId;
#[cfg(test)]
use mlxcel_core::engine::DecodeGraphStats;
use mlxcel_core::engine::decode_graphs::greedy_draw;

use super::{BatchScheduler, FusedSampleParams, step_rows};

pub(super) struct DecodeGraphTick {
    pub(super) pipeline_params: Option<FusedSampleParams>,
}

impl BatchScheduler {
    /// Switch decode graphs on for this scheduler's engine. Called when the
    /// step-input buffers resolve to on, which happens on CUDA only; the
    /// mode is `mlxcel_core::step_graph::mode()` unless a test set another.
    pub(super) fn enable_decode_graphs(&mut self) {
        let mode = self.decode_graph_mode;
        if !mode.stable_structure() {
            return;
        }
        let cap = self.decode_graph_max_bucket;
        self.engine.enable_decode_graphs(mode, cap);
        tracing::info!(
            ?mode,
            max_bucket = ?cap,
            "decode graphs: eligible CUDA decode steps are captured once and replayed (#3668)"
        );
    }

    /// Whether this tick runs as a decode-graph step: decode graphs are on,
    /// every row shares one greedy fused draw with no mask, override or
    /// logprobs payload (a token bias is fine), no speculative dispatch
    /// drives the tick, and every row (pad rows included) keeps its KV in
    /// the paged pool. A `--max-kv-size` trim moves a row's page table,
    /// which is staged data. In the default mode a multi-row tick the
    /// lookahead pipeline can run is left to the pipeline. Such a tick takes the
    /// synchronous step, where `Engine::step_padded` applies the same rule.
    ///
    /// Used by: `run_decode_tick`
    pub(super) fn decode_graph_tick(
        &mut self,
        seq_ids: &[SequenceId],
    ) -> Result<DecodeGraphTick, &'static str> {
        if self.engine.decode_graphs().is_none() {
            return Err("decode graphs are off");
        }
        if self.should_dispatch_speculative() {
            return Err("a speculative dispatch drives the tick");
        }
        let Some(params) = self.batched_decode_fused_params(seq_ids) else {
            return Err("the rows do not share one fused draw");
        };
        if !greedy_draw(&params) {
            return Err("the draw is stochastic");
        }
        let bucket = if self.decode_padding && seq_ids.len() >= 2 {
            step_rows::decode_bucket_for(seq_ids.len(), self.active_batch.max_size())
        } else {
            seq_ids.len()
        };
        if !self.engine.graph_rows(seq_ids, bucket) {
            return Err("a row keeps KV outside the paged pool, or the bucket is over the cap");
        }
        // Without pipelined graphs (#3669) a replayed step is synchronous, so
        // where the lookahead pipeline can run a multi-row tick the default
        // mode leaves the tick to it. Pipelined, the tick replays on the
        // pipeline (`run_decode_tick`).
        if self.decode_graph_mode.yields_to_lookahead()
            && !self.pipelined_graphs()
            && seq_ids.len() > 1
            && self.lookahead_rows_eligible(seq_ids, self.decode_graphs_armed())
            && self.lookahead_safe()
        {
            return Err("the lookahead pipeline runs this multi-row tick");
        }
        let pipeline_params = (self.pipelined_graphs()
            && self.lookahead_rows_eligible(seq_ids, true))
        .then_some(params);
        Ok(DecodeGraphTick { pipeline_params })
    }

    /// Why this tick is not a decode-graph step.
    #[cfg(test)]
    pub(super) fn decode_graph_decline(&mut self, seq_ids: &[SequenceId]) -> Option<&'static str> {
        self.decode_graph_tick(seq_ids).err()
    }

    /// Arm or disarm the engine for a decode-graph step.
    pub(super) fn arm_decode_graphs(&mut self, armed: bool) {
        if let Some(graphs) = self.engine.decode_graphs_mut() {
            graphs.arm(armed);
        }
    }

    /// Publish the engine's decode-graph counters after a step.
    pub(super) fn publish_decode_graph_stats(&mut self) {
        if let Some(graphs) = self.engine.decode_graphs() {
            let stats = graphs.stats();
            self.batch_observability.record_decode_graphs(
                stats.replays,
                stats.captures,
                stats.graphs as u64,
                stats.held_bytes as u64,
            );
            self.batch_observability
                .record_decode_graph_pipelined_replays(stats.pipelined_replays);
        }
    }

    /// The engine's decode-graph counters, when the feature is on.
    #[cfg(test)]
    pub(super) fn decode_graph_stats(&self) -> Option<DecodeGraphStats> {
        self.engine.decode_graphs().map(|graphs| graphs.stats())
    }
}
