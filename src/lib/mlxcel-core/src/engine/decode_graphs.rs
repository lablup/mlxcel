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

//! The engine's captured decode graphs (issue #3668).
//!
//! [`DecodeGraphs`] owns the graphs one engine has captured and decides, per
//! step, whether the step's lazy graph is evaluated, captured, or answered by
//! launching a captured graph ([`DecodeGraphs::run`]). The capture primitive
//! and the signature that makes a replay sound are [`crate::step_graph`].
//!
//! A step reaches [`DecodeGraphs::run`] only through
//! [`Engine::graph_step_params`]: every row pool-backed, one shared fused
//! draw (a stochastic one reads its key from the step-input buffer, see
//! [`SampleKeyScope`]), no mask, override or logprobs payload, and a bucket within
//! the cap. Everything else runs the step the engine ran
//! before this module existed.

use std::time::{Duration, Instant};

use crate::UniquePtr;
use crate::cache::{DecodeLookaheadAppendScope, SequenceId};
use crate::engine::{Engine, EngineError, StepBatch, StepRow, StepRowHooks, fused_params};
use crate::ffi::MlxArray;
use crate::generate::LanguageModel;
use crate::sampling::{FusedSampleParams, TokenBiasMap, batched_fused_sample_tokens};
use crate::sampling_keyed::KeyedDraw;
use crate::step_graph::{
    DecodeGraphMode, PendingTokens, StepGraph, StepWalk, capture_error_is_fatal,
};
use crate::step_inputs;

/// Captured graphs kept per engine; the least recently launched is dropped
/// beyond this. A graph exists per bucket and per paged plan tier, so a
/// server cycling through more shapes than this recaptures some of them.
const MAX_GRAPHS: usize = 24;
/// Keys remembered as seen once. A step is captured the second time its key
/// comes up, so a structure that never repeats costs no capture.
const MAX_SEEN: usize = 64;
/// After this many captures with fewer replays than captures, the step's
/// structure is not stable: capture stops for the process.
const THRASH_CAPTURES: u64 = 48;
/// Bytes of step buffers the graphs of one engine may keep alive. Beyond it
/// the least recently launched graphs are dropped. A graph that alone holds
/// more is not kept at all, and its bucket and larger ones are evaluated from
/// then on.
const MAX_GRAPH_BYTES: usize = 2 << 30;
/// Graphs dropped for room within one [`SUSPENSION`] window before decode
/// graphs are suspended: the steps cycle through more keys than the cap
/// holds, so each capture only displaces another (a request mix that keeps
/// changing the bucket and the page tier can sustain this).
const CHURN_EVICTIONS: u64 = MAX_GRAPHS as u64;
/// Eligible steps in a row that matched no captured graph before decode
/// graphs are suspended: a family whose step changes every time gains
/// nothing here and would only lose the lookahead pipeline.
const MISS_STREAK_LIMIT: u64 = 64;
/// How long a suspension lasts before the engine tries again.
const SUSPENSION: Duration = Duration::from_secs(60);

/// Everything a captured graph is keyed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StepKey {
    /// [`StepWalk::signature`]: primitives, shapes, topology, input
    /// addresses and small constants.
    signature: u64,
    /// The step-input staging layout: every staged array's offset and size.
    layout: u64,
    /// Host values kernels take by value ([`crate::step_graph::note`]).
    notes: u64,
}

struct Entry {
    key: StepKey,
    graph: StepGraph,
    bucket: usize,
    /// Bytes of the buffers the graph keeps alive.
    held_bytes: usize,
    last_used: u64,
}

/// The sampled tokens of a decode-graph step run through
/// [`DecodeGraphs::submit`].
#[derive(Debug)]
pub enum StepTokens {
    /// The step was evaluated or captured, so it has run: its tokens, all
    /// rows of the bucket.
    Host(Vec<i32>),
    /// A replayed step launched without waiting (issue #3669); read with
    /// [`DecodeGraphs::wait`].
    Pending(PendingTokens),
}

/// A pipelined decode-graph step submitted by
/// [`Engine::submit_graph_padded`].
pub struct GraphSubmit {
    /// The step's `[bucket]` sampled tokens, the batch's rows first, then
    /// the pad rows. Evaluated, or adopted from a launched graph: it holds
    /// the values once the step has run, for consumers on the stream (a
    /// device feed into the next step), and is never read on the host.
    pub tokens: UniquePtr<MlxArray>,
    /// How to read the tokens on the host.
    pub read: StepTokens,
}

/// Counters of one engine's decode graphs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeGraphStats {
    /// Steps answered by launching a captured graph.
    pub replays: u64,
    /// Steps captured (and run by launching the new graph).
    pub captures: u64,
    /// Graph-eligible steps evaluated because no graph matched yet.
    pub misses: u64,
    /// Captures that failed; the step was evaluated.
    pub capture_failures: u64,
    /// Steps whose key matched a graph but whose primitives carried other
    /// parameters (a slice bound, an axis); they were evaluated.
    pub parameter_mismatches: u64,
    /// `verify` mode: replays whose tokens differed from the evaluation.
    pub verify_mismatches: u64,
    /// Replays launched before the previous step's tokens were read
    /// (issue #3669); a subset of `replays`.
    pub pipelined_replays: u64,
    /// Graphs dropped as least recently used.
    pub evictions: u64,
    /// Times decode graphs were suspended after a run of steps that matched
    /// no captured graph.
    pub suspensions: u64,
    /// Graphs held now and the bytes of the buffers they keep alive.
    pub graphs: usize,
    pub held_bytes: usize,
}

/// One engine's captured decode graphs.
pub struct DecodeGraphs {
    mode: DecodeGraphMode,
    max_bucket: Option<usize>,
    entries: Vec<Entry>,
    seen: Vec<StepKey>,
    clock: u64,
    stats: DecodeGraphStats,
    /// Set by a CUDA error on a launch or readback, or by capture thrash:
    /// every later step is evaluated.
    disabled: bool,
    /// Eligible steps since the last replay or capture.
    miss_streak: u64,
    /// While set and in the future, no step is a decode-graph step.
    suspended_until: Option<Instant>,
    capture_seconds: f64,
    /// Why the last failed capture failed.
    last_capture_error: Option<String>,
    /// Bytes of step buffers the graphs may hold ([`MAX_GRAPH_BYTES`]).
    max_graph_bytes: usize,
    /// Start of the current eviction window and the evictions in it.
    churn: Option<(Instant, u64)>,
    /// Whether the caller chose this step as a decode-graph step
    /// ([`Self::arm`]). The engine builds the replayable structure only for
    /// an armed step, so a tick the scheduler leaves to the lookahead
    /// pipeline keeps the eager step whole.
    armed: bool,
    read_tokens: Vec<i32>,
    #[cfg(any(test, feature = "test-utils"))]
    fail_adopt: bool,
    #[cfg(any(test, feature = "test-utils"))]
    fail_launch: bool,
}

impl std::fmt::Debug for DecodeGraphs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodeGraphs")
            .field("mode", &self.mode)
            .field("max_bucket", &self.max_bucket)
            .field("stats", &self.stats())
            .field("disabled", &self.disabled)
            .finish()
    }
}

fn evaluate(tokens: &MlxArray) -> Result<Vec<i32>, String> {
    crate::try_eval(tokens).map_err(|e| e.to_string())?;
    super::tokens_to_host(tokens)
}

impl DecodeGraphs {
    #[must_use]
    pub fn new(mode: DecodeGraphMode, max_bucket: Option<usize>) -> Self {
        Self {
            mode,
            max_bucket,
            entries: Vec::new(),
            seen: Vec::new(),
            clock: 0,
            stats: DecodeGraphStats::default(),
            disabled: false,
            miss_streak: 0,
            suspended_until: None,
            capture_seconds: 0.0,
            last_capture_error: None,
            max_graph_bytes: MAX_GRAPH_BYTES,
            churn: None,
            armed: false,
            read_tokens: Vec::new(),
            #[cfg(any(test, feature = "test-utils"))]
            fail_adopt: false,
            #[cfg(any(test, feature = "test-utils"))]
            fail_launch: false,
        }
    }

    /// Fail the readback event record on the next pipelined graph launch.
    /// Capture and eager fallback steps do not consume the injection.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn fail_next_launch_for_test(&mut self) {
        self.fail_launch = true;
    }

    /// A smaller [`MAX_GRAPH_BYTES`], for tests.
    #[cfg(test)]
    pub(crate) fn with_max_graph_bytes(mut self, bytes: usize) -> Self {
        self.max_graph_bytes = bytes;
        self
    }

    #[must_use]
    pub fn mode(&self) -> DecodeGraphMode {
        self.mode
    }

    /// Whether a step of `bucket` rows is built in the replayable structure.
    #[must_use]
    pub fn accepts(&self, bucket: usize) -> bool {
        self.mode.stable_structure()
            && !self.disabled
            && self.max_bucket.is_none_or(|cap| bucket <= cap)
            && self
                .suspended_until
                .is_none_or(|until| Instant::now() >= until)
    }

    /// Choose (or stop choosing) the engine's next steps as decode-graph
    /// steps. The scheduler arms a tick it runs synchronously for this and
    /// disarms after it.
    pub fn arm(&mut self, armed: bool) {
        self.armed = armed;
    }

    /// Whether the caller armed the engine for a decode-graph step.
    #[must_use]
    pub fn armed(&self) -> bool {
        self.armed
    }

    /// Whether matching steps are answered by a captured graph.
    #[must_use]
    pub fn replaying(&self) -> bool {
        crate::fp4_runtime::allows_replay() && self.mode.replays() && !self.disabled
    }

    #[must_use]
    pub fn stats(&self) -> DecodeGraphStats {
        DecodeGraphStats {
            graphs: self.entries.len(),
            held_bytes: self.entries.iter().map(|e| e.held_bytes).sum(),
            ..self.stats
        }
    }

    /// Why the most recent failed capture failed, if any did.
    #[must_use]
    pub fn last_capture_error(&self) -> Option<&str> {
        self.last_capture_error.as_deref()
    }

    /// Buckets with a captured graph, ascending, one entry per graph.
    #[must_use]
    pub fn buckets(&self) -> Vec<usize> {
        let mut buckets: Vec<usize> = self.entries.iter().map(|e| e.bucket).collect();
        buckets.sort_unstable();
        buckets
    }

    /// Drop every captured graph (the buffers they hold go back to the
    /// allocator). Later steps capture again.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.seen.clear();
    }

    /// Run the step whose sampled tokens are the lazy `tokens` (`[bucket]`),
    /// built inside a [`crate::step_graph::StructureScope`] whose notes are
    /// `notes`, and return the tokens on the host.
    ///
    /// A key with a captured graph launches it; a key seen for the second
    /// time is captured and launched; anything else is evaluated. `Err` is
    /// the step's failure (the caller fails every row with it): an eval
    /// error, a CUDA error on a launch or readback or a capture that could
    /// not run what it had evaluated, either of which also disables replay
    /// for this engine, or a `verify` mismatch.
    pub fn run(
        &mut self,
        tokens: &MlxArray,
        bucket: usize,
        notes: u64,
    ) -> Result<Vec<i32>, String> {
        match self.run_step(tokens, bucket, notes, false)? {
            StepTokens::Host(host) => Ok(host),
            StepTokens::Pending(pending) => self.wait(&pending, bucket).map(<[i32]>::to_vec),
        }
    }

    /// [`Self::run`] for a pipelined step (issue #3669): a replay is
    /// launched with its readback queued behind it and returns
    /// [`StepTokens::Pending`] at once, so the caller can read the previous
    /// step's tokens while this one runs. The arrays of the step are adopted
    /// right away; they hold this step's values only once its kernels have
    /// run, which every later consumer on the stream waits for, and must not
    /// be read on the host. A step that is evaluated or captured has run when
    /// this returns. `verify` mode never pipelines.
    pub fn submit(
        &mut self,
        tokens: &MlxArray,
        bucket: usize,
        notes: u64,
    ) -> Result<StepTokens, String> {
        let pipelined = self.mode.pipelines();
        self.run_step(tokens, bucket, notes, pipelined)
    }

    /// The first `rows` tokens of a step [`Self::submit`] left pending. A
    /// CUDA error disables replay for this engine, like a failed
    /// synchronous readback.
    pub fn wait(&mut self, pending: &PendingTokens, rows: usize) -> Result<&[i32], String> {
        if let Err(err) = pending.wait_into(rows, &mut self.read_tokens) {
            self.disable(&format!("a pipelined decode graph failed: {err}"));
            return Err(err);
        }
        Ok(&self.read_tokens)
    }

    /// Lend the read buffer to the scheduler for committing the tokens.
    pub fn take_read_tokens(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.read_tokens)
    }

    /// Keep the allocation for the next read once the tokens are committed.
    pub fn recycle_read_tokens(&mut self, tokens: Vec<i32>) {
        if tokens.capacity() >= self.read_tokens.capacity() {
            self.read_tokens = tokens;
        }
    }

    fn run_step(
        &mut self,
        tokens: &MlxArray,
        bucket: usize,
        notes: u64,
        pipelined: bool,
    ) -> Result<StepTokens, String> {
        if !self.replaying() {
            return evaluate(tokens).map(StepTokens::Host);
        }
        let walk = StepWalk::of(tokens)?;
        let key = StepKey {
            signature: walk.signature(),
            layout: step_inputs::active_layout_hash(),
            notes,
        };
        // One upload for the step whichever way it runs: the upload node of
        // an evaluated or captured step then finds its bytes on the device.
        step_inputs::flush_active()?;
        self.clock += 1;

        if let Some(index) = self.entries.iter().position(|e| e.key == key) {
            if pipelined {
                return self.replay_pipelined(index, tokens, walk, bucket);
            }
            return self.replay(index, tokens, walk).map(StepTokens::Host);
        }
        if self.seen.contains(&key) {
            return self
                .capture(key, tokens, walk, bucket)
                .map(StepTokens::Host);
        }
        if self.seen.len() == MAX_SEEN {
            self.seen.remove(0);
        }
        self.seen.push(key);
        self.stats.misses += 1;
        self.dump_miss(tokens, &key, bucket);
        self.note_unmatched();
        // The walk references the step's inputs; an evaluation must run
        // without it, or MLX could not donate a pool slab to a write.
        drop(walk);
        evaluate(tokens).map(StepTokens::Host)
    }

    /// [`Self::replay`] without the wait: launch, queue the readback, adopt.
    fn replay_pipelined(
        &mut self,
        index: usize,
        tokens: &MlxArray,
        walk: StepWalk,
        rows: usize,
    ) -> Result<StepTokens, String> {
        if let Err(primitive) = self.entries[index].graph.matches(&walk) {
            if self.stats.parameter_mismatches == 0 {
                tracing::info!(
                    primitive,
                    "a decode step matched a captured graph's structure but not its primitive \
                     parameters; such steps are evaluated (logged once)"
                );
            }
            self.stats.parameter_mismatches += 1;
            self.note_unmatched();
            drop(walk);
            return evaluate(tokens).map(StepTokens::Host);
        }
        self.entries[index].last_used = self.clock;
        let graph = &self.entries[index].graph;
        #[cfg(any(test, feature = "test-utils"))]
        let launch = if std::mem::take(&mut self.fail_launch) {
            graph.launch_with_record_failure()
        } else {
            graph.launch_async()
        };
        #[cfg(not(any(test, feature = "test-utils")))]
        let launch = graph.launch_async();
        let pending = match launch {
            Ok(pending) => pending,
            Err(err) => {
                self.disable(&format!("a captured decode graph failed: {err}"));
                return Err(err);
            }
        };
        // Adopting before the kernels ran is sound for every consumer on the
        // stream; the host reads the tokens from `pending` only.
        #[cfg(any(test, feature = "test-utils"))]
        let adoption = if std::mem::take(&mut self.fail_adopt) {
            Err("injected graph adopt failure".to_owned())
        } else {
            graph.adopt(&walk)
        };
        #[cfg(not(any(test, feature = "test-utils")))]
        let adoption = graph.adopt(&walk);
        if let Err(err) = adoption {
            let _ = pending.wait_into(rows, &mut self.read_tokens);
            self.disable(&format!("a captured decode graph failed: {err}"));
            return Err(err);
        }
        step_inputs::mark_active_consumed();
        self.stats.replays += 1;
        self.stats.pipelined_replays += 1;
        self.miss_streak = 0;
        Ok(StepTokens::Pending(pending))
    }

    fn replay(
        &mut self,
        index: usize,
        tokens: &MlxArray,
        walk: StepWalk,
    ) -> Result<Vec<i32>, String> {
        if let Err(primitive) = self.entries[index].graph.matches(&walk) {
            // Same structure, another host parameter inside a primitive: the
            // captured graph would compute something else.
            if self.stats.parameter_mismatches == 0 {
                tracing::info!(
                    primitive,
                    "a decode step matched a captured graph's structure but not its primitive \
                     parameters; such steps are evaluated (logged once)"
                );
            }
            self.stats.parameter_mismatches += 1;
            self.note_unmatched();
            drop(walk);
            return evaluate(tokens);
        }
        self.entries[index].last_used = self.clock;
        let graph = &self.entries[index].graph;
        let host = match graph.launch().and_then(|()| graph.read_tokens()) {
            Ok(host) => host,
            Err(err) => {
                self.disable(&format!("a captured decode graph failed: {err}"));
                return Err(err);
            }
        };
        if self.mode == DecodeGraphMode::Verify {
            // The evaluation repeats the step on the same buffers: the KV
            // write lands in the same slots with the same values, so it
            // leaves the state the replay left.
            drop(walk);
            let evaluated = evaluate(tokens)?;
            if evaluated != host {
                self.stats.verify_mismatches += 1;
                return Err(format!(
                    "decode graph verify: the replayed step sampled {host:?}, its evaluation \
                     {evaluated:?}"
                ));
            }
        } else {
            graph.adopt(&walk)?;
            step_inputs::mark_active_consumed();
        }
        self.stats.replays += 1;
        self.miss_streak = 0;
        Ok(host)
    }

    fn capture(
        &mut self,
        key: StepKey,
        tokens: &MlxArray,
        walk: StepWalk,
        bucket: usize,
    ) -> Result<Vec<i32>, String> {
        let started = Instant::now();
        let graph = match StepGraph::capture(tokens, walk) {
            Ok(graph) => graph,
            Err(err) if capture_error_is_fatal(&err) => {
                // What the capture had evaluated could not be launched, so
                // arrays of the step may be marked evaluated over unwritten
                // buffers: an evaluation would read them as they are.
                self.stats.capture_failures += 1;
                self.last_capture_error = Some(err.clone());
                self.disable(&format!("a decode graph capture failed: {err}"));
                return Err(err);
            }
            Err(err) => {
                // What the capture had evaluated is launched; the rest of
                // the step evaluates the ordinary way.
                self.stats.capture_failures += 1;
                self.seen.retain(|k| *k != key);
                tracing::warn!("decode graph capture failed, the step is evaluated: {err}");
                self.last_capture_error = Some(err);
                if self.stats.capture_failures >= 3 {
                    self.disable("three decode graph captures failed");
                }
                return evaluate(tokens);
            }
        };
        let host = match graph.launch().and_then(|()| graph.read_tokens()) {
            Ok(host) => host,
            Err(err) => {
                self.disable(&format!("a freshly captured decode graph failed: {err}"));
                return Err(err);
            }
        };
        self.seen.retain(|k| *k != key);
        let info = graph.info();
        if info.held_bytes > self.max_graph_bytes {
            // The step ran; keeping its graph alone would break the byte
            // cap, and a larger bucket would hold more. Those steps are
            // evaluated from now on.
            drop(graph);
            self.stats.captures += 1;
            self.miss_streak = 0;
            self.max_bucket = Some(bucket.saturating_sub(1));
            tracing::warn!(
                "a decode graph for bucket {bucket} holds {:.3} GiB of step buffers, over the \
                 {:.3} GiB cap: not kept, and buckets of {bucket} rows or more are evaluated",
                info.held_bytes as f64 / (1u64 << 30) as f64,
                self.max_graph_bytes as f64 / (1u64 << 30) as f64,
            );
            if bucket <= 1 {
                self.disable("a single-row decode graph is over the byte cap");
            }
            return Ok(host);
        }
        if self.entries.len() == MAX_GRAPHS
            && let Some(oldest) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
        {
            self.entries.swap_remove(oldest);
            self.note_eviction();
        }
        self.entries.push(Entry {
            key,
            graph,
            bucket,
            held_bytes: info.held_bytes,
            last_used: self.clock,
        });
        // Keep the buffers the graphs hold within the byte cap, oldest
        // first; the graph just captured stays (it fits on its own).
        while self.entries.len() > 1 && self.stats().held_bytes > self.max_graph_bytes {
            let oldest = self.entries[..self.entries.len() - 1]
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map_or(0, |(i, _)| i);
            self.entries.remove(oldest);
            self.note_eviction();
        }
        self.stats.captures += 1;
        self.miss_streak = 0;
        let seconds = started.elapsed().as_secs_f64();
        self.capture_seconds += seconds;
        let stats = self.stats();
        tracing::info!(
            "Captured {} decode graphs (buckets {:?}) in {:.2} s, arena {:.3} GiB (new: bucket \
             {bucket}, {} CUDA graph nodes, {:.0} ms)",
            stats.graphs,
            self.buckets(),
            self.capture_seconds,
            stats.held_bytes as f64 / (1u64 << 30) as f64,
            info.nodes,
            seconds * 1e3,
        );
        if self.stats.captures >= THRASH_CAPTURES && self.stats.replays < self.stats.captures {
            self.disable("decode steps keep changing structure (more captures than replays)");
        }
        Ok(host)
    }

    /// Write the description of a step that matched no graph to
    /// [`crate::step_graph::DECODE_GRAPH_DUMP_ENV`], for the first few.
    fn dump_miss(&self, tokens: &MlxArray, key: &StepKey, bucket: usize) {
        const MAX_DUMPS: u64 = 12;
        static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        let Some(dir) = DIR.get_or_init(|| {
            std::env::var_os(crate::step_graph::DECODE_GRAPH_DUMP_ENV)
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from)
        }) else {
            return;
        };
        if self.stats.misses > MAX_DUMPS {
            return;
        }
        let body = StepWalk::describe(tokens).unwrap_or_else(|err| err);
        let text = format!("bucket {bucket}\n{key:?}\n{body}");
        let path = dir.join(format!("decode-graph-miss-{:03}.txt", self.stats.misses));
        if let Err(err) = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&path, text)) {
            tracing::warn!("could not write {}: {err}", path.display());
        }
    }

    /// Count an eligible step that no captured graph answered, and suspend
    /// decode graphs after [`MISS_STREAK_LIMIT`] of them in a row.
    fn note_unmatched(&mut self) {
        self.miss_streak += 1;
        if self.miss_streak < MISS_STREAK_LIMIT {
            return;
        }
        self.miss_streak = 0;
        self.seen.clear();
        self.suspended_until = Some(Instant::now() + SUSPENSION);
        if self.stats.suspensions == 0 {
            tracing::info!(
                "decode graphs suspended for {} s: {MISS_STREAK_LIMIT} eligible steps in a row \
                 matched no captured graph, so this model's step changes every time (set {} to \
                 see what changes); such steps run as before (logged once)",
                SUSPENSION.as_secs(),
                crate::step_graph::DECODE_GRAPH_DUMP_ENV,
            );
        }
        self.stats.suspensions += 1;
    }

    /// Count a graph dropped for room, and suspend decode graphs for
    /// [`SUSPENSION`] when [`CHURN_EVICTIONS`] of them fall in one window:
    /// each capture then costs a step's worth of instantiation and fresh
    /// buffers only to displace another graph. The cumulative thrash rule in
    /// [`Self::capture`] cannot see this once replays have built up.
    fn note_eviction(&mut self) {
        self.stats.evictions += 1;
        if !churn_burst(&mut self.churn, Instant::now()) {
            return;
        }
        self.seen.clear();
        self.suspended_until = Some(Instant::now() + SUSPENSION);
        self.stats.suspensions += 1;
        tracing::warn!(
            "decode graphs suspended for {} s: {CHURN_EVICTIONS} graphs were evicted within that \
             time, so the decode steps cycle through more shapes than {MAX_GRAPHS} graphs hold",
            SUSPENSION.as_secs(),
        );
    }

    fn disable(&mut self, reason: &str) {
        if !self.disabled {
            tracing::error!(
                "decode graphs disabled for this engine, steps are evaluated: {reason}"
            );
        }
        self.disabled = true;
        self.entries.clear();
        self.seen.clear();
    }
}

/// Record one eviction at `now` in `window` (its start and count) and return
/// whether it completes a burst of [`CHURN_EVICTIONS`] within [`SUSPENSION`];
/// the window then starts over.
fn churn_burst(window: &mut Option<(Instant, u64)>, now: Instant) -> bool {
    let (start, count) = match *window {
        Some((start, count)) if now.duration_since(start) < SUSPENSION => (start, count + 1),
        _ => (now, 1),
    };
    if count >= CHURN_EVICTIONS {
        *window = None;
        return true;
    }
    *window = Some((start, count));
    false
}

/// Fold the fused sampler's parameters into the step's key: they select
/// kernels and constants the walk does not see.
pub(super) fn note_params(params: &FusedSampleParams) {
    use crate::step_graph::note;
    note(u64::from(params.temperature.to_bits()));
    note(params.top_k as u64);
    note(u64::from(params.top_p.to_bits()));
    note(u64::from(params.min_p.to_bits()));
    note(u64::from(params.top_n_sigma.to_bits()));
    note(u64::from(params.p_less));
    note(u64::from(params.typical_p.to_bits()));
}

/// Whether the fused draw is an argmax: no random key enters the graph.
#[must_use]
pub fn greedy_draw(params: &FusedSampleParams) -> bool {
    params.temperature == 0.0 || params.top_k == 1
}

/// The sampler key of one stochastic decode-graph step, staged while the
/// step's lazy graph is built.
///
/// The samplers otherwise split a key off MLX's default key sequence: a new
/// array on every step, so the step's signature never repeated and a sampled
/// step never replayed. Here the key is the next word of the host key stream
/// ([`crate::ffi::next_sample_key`], reseeded by `random_seed`), staged into
/// the step-input buffer like the token ids, so the graph reads a fresh key
/// at the same address on every replay. Greedy draws stage nothing. A step
/// whose every row draws seed-and-position keyed noise (#4135) still takes
/// its word, so the host key stream advances as it does for any stochastic
/// step, but stages nothing: no sampler would read the key, which would then
/// be left unevaluated.
///
/// Used by: `Engine::graph_step`, `Engine::submit_graph_padded`
pub(crate) struct SampleKeyScope(bool);

impl SampleKeyScope {
    pub(crate) fn enter(params: &FusedSampleParams, keyed: &[Option<KeyedDraw>]) -> Self {
        if greedy_draw(params) {
            return Self(false);
        }
        let word = crate::ffi::next_sample_key();
        if crate::sampling_keyed::every_row_keyed(params, keyed) {
            return Self(false);
        }
        // Two uint32 Philox words, carried as int32 in the staging buffer.
        let words = [word as u32 as i32, (word >> 32) as u32 as i32];
        let key = step_inputs::stage_i32(&words, &[2]);
        crate::ffi::set_sample_key_override(&key);
        Self(true)
    }
}

impl Drop for SampleKeyScope {
    fn drop(&mut self) {
        if self.0 {
            crate::ffi::clear_sample_key_override();
        }
    }
}

impl<M: LanguageModel> Engine<M> {
    /// Use captured decode graphs in `mode` for buckets up to `max_bucket`.
    ///
    /// Used by: `BatchScheduler` construction (CUDA only, see
    /// [`crate::step_graph::mode`])
    pub fn enable_decode_graphs(&mut self, mode: DecodeGraphMode, max_bucket: Option<usize>) {
        self.decode_graphs = mode
            .stable_structure()
            .then(|| DecodeGraphs::new(mode, max_bucket));
    }

    /// The engine's decode graphs, when enabled.
    #[must_use]
    pub fn decode_graphs(&self) -> Option<&DecodeGraphs> {
        self.decode_graphs.as_ref()
    }

    /// Mutable access, for dropping the graphs.
    pub fn decode_graphs_mut(&mut self) -> Option<&mut DecodeGraphs> {
        self.decode_graphs.as_mut()
    }

    /// Whether `ids` padded to `bucket` rows may run as a decode-graph step,
    /// as far as the model and the rows' storage go: decode graphs are on,
    /// the bucket is within the cap, the model batches, and every row keeps
    /// every layer's KV in the paged
    /// pool, as plain per-layer caches or as scheduler-owned layer state (a
    /// dense or model-owned row has per-step shapes or addresses a graph
    /// cannot hold).
    ///
    /// Used by: `BatchScheduler::decode_graph_tick`, [`Self::graph_step_params`]
    pub fn graph_rows(&mut self, ids: &[SequenceId], bucket: usize) -> bool {
        if !self
            .decode_graphs
            .as_ref()
            .is_some_and(|g| g.accepts(bucket))
        {
            return false;
        }
        // A graph step sends even a single row through the batched model
        // entry. A model that does not batch is decoded one sequence at a
        // time through the entry that carries its sequence id, so it keeps
        // the eager step.
        if !self.model.supports_batching() {
            return false;
        }
        ids.iter().all(|&id| match self.pool.layer_state(id) {
            // Scheduler-owned layer state (Gemma 4 with paged sliding state):
            // every layer reads and writes the pool.
            Some(layers) => {
                !layers.is_empty() && layers.iter().all(crate::cache::LayerState::is_pool_backed)
            }
            None => self.pool.get_caches_mut(id).is_some_and(|caches| {
                !caches.is_empty() && caches.iter().all(|cache| cache.is_paged_backed())
            }),
        })
    }

    /// The submit half of a pipelined decode-graph step (issue #3669): what
    /// [`Engine::submit_padded`] does for the lookahead pipeline, built in
    /// the replayable structure and run through [`DecodeGraphs::submit`], so
    /// a step that matches a captured graph is launched without waiting.
    ///
    /// `Ok(None)` when the step is not a decode-graph step (the engine is not
    /// armed, or a row keeps KV outside the pool);
    /// nothing was built and the caller submits it the ordinary way. On
    /// `Ok(Some)` the forward appended one speculative KV position per row,
    /// like [`Engine::submit_padded`], and the caller collects with
    /// [`Engine::finish_rows`] or unwinds with [`Engine::unwind_appends`].
    /// [`EngineError::Eval`] means the step failed after the appends (a
    /// failed evaluation, launch or capture), which the caller unwinds too.
    ///
    /// Used by: `BatchScheduler::prime_lookahead_with_input`
    pub fn submit_graph_padded(
        &mut self,
        batch: &StepBatch<'_>,
        params: &FusedSampleParams,
        biases: &[&TokenBiasMap],
        keyed: &[Option<KeyedDraw>],
        pad_ids: &[SequenceId],
    ) -> Result<Option<GraphSubmit>, EngineError> {
        if !self.decode_graphs.as_ref().is_some_and(|g| g.armed) {
            return Ok(None);
        }
        let mut all = Vec::with_capacity(batch.seq_ids.len() + pad_ids.len());
        all.extend_from_slice(batch.seq_ids);
        all.extend_from_slice(pad_ids);
        if !self.graph_rows(&all, all.len()) {
            return Ok(None);
        }
        let bucket = all.len();
        let scope = crate::step_graph::StructureScope::enter();
        step_inputs::pin_active_layout();
        let logits = {
            let _speculative = DecodeLookaheadAppendScope::enter();
            self.forward_padded_all(batch, pad_ids)?
        };
        note_params(params);
        let unbiased = TokenBiasMap::default();
        let mut biases = biases.to_vec();
        biases.resize(bucket, &unbiased);
        let tokens = {
            let _key = SampleKeyScope::enter(params, keyed);
            batched_fused_sample_tokens(&logits, params, &biases, keyed)
        };
        drop(biases);
        let notes = scope.notes();
        let read = match self.decode_graphs.as_mut() {
            Some(graphs) => graphs.submit(&tokens, bucket, notes),
            None => Err("decode graphs are not enabled".to_string()),
        };
        drop(scope);
        let read = read.map_err(EngineError::Eval)?;
        Ok(Some(GraphSubmit { tokens, read }))
    }

    /// The shared fused parameters when this step runs as a decode-graph
    /// step: [`Self::graph_rows`] and one fused draw for every row
    /// (token bias is staged data, so a biased row stays eligible). `None`
    /// runs the step the ordinary way.
    pub(super) fn graph_step_params<H: StepRowHooks>(
        &mut self,
        ids: &[SequenceId],
        rows: &[StepRow<'_, H>],
        pad_ids: &[SequenceId],
    ) -> Option<FusedSampleParams> {
        if !self.decode_graphs.as_ref()?.armed {
            return None;
        }
        let params = fused_params(rows)?;
        let mut all = Vec::with_capacity(ids.len() + pad_ids.len());
        all.extend_from_slice(ids);
        all.extend_from_slice(pad_ids);
        self.graph_rows(&all, all.len()).then_some(params)
    }
}

#[cfg(test)]
#[path = "decode_graphs_tests.rs"]
mod tests;
