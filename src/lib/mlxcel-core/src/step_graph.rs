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

//! Whole-step CUDA graph capture and replay for the decode step (issue #3668).
//!
//! On CUDA the host cost of a decode step is the evaluation of its lazy MLX
//! graph: one `cudaGraphAddKernelNode` per kernel and a graph update,
//! instantiate or destroy per commit. This module captures one evaluation as a
//! single CUDA graph and launches it again for every later step that would
//! hand the GPU the same kernels on the same buffers.
//!
//! A replayed step still builds its lazy graph. That build is the step's host
//! plan: it advances the pool's block tables and lengths and stages every
//! per-step value into the persistent step-input buffers
//! ([`crate::step_inputs`]), with the same code the eager step runs, so the
//! two cannot diverge. What is skipped is the evaluation. The graph's
//! [`StepWalk::signature`] decides whether a captured graph fits: it hashes
//! the primitive, shapes and dtypes of every lazy node, the topology, the
//! device address of every evaluated input (weights, pool slabs, the
//! step-input buffer) and the contents of small host-built constants. Values
//! a kernel takes by value are not visible to that walk; [`note`] folds the
//! ones the caller knows about into the step's key.
//!
//! CUDA only. [`mode`] is the gate: on every other backend it is
//! [`DecodeGraphMode::Off`] whatever the environment says, nothing here is
//! constructed, and the decode step is the code it was before.

use std::cell::Cell;

use cxx::UniquePtr;

use crate::ffi;
use crate::ffi::MlxArray;
use crate::hardware::GpuBackendKind;

/// Controls decode graphs. `0` switches them off and restores the eager
/// step unchanged; `always` replays every eligible step, including the
/// multi-row ticks the lookahead pipeline could run; `eager` keeps the
/// replayable step structure but evaluates every step (the arm a parity run
/// compares replay against); `verify` replays and then also evaluates each
/// step, failing it on a mismatch. Unset or anything else is the default:
/// replay, except that a multi-row tick the lookahead pipeline can run stays
/// with the pipeline. CUDA only.
pub const DECODE_GRAPHS_ENV: &str = "MLXCEL_DECODE_GRAPHS";

/// Largest decode bucket (rows after padding) that is captured; a larger
/// step is evaluated. Unset or `0` means no cap.
pub const DECODE_GRAPH_MAX_BS_ENV: &str = "MLXCEL_DECODE_GRAPH_MAX_BS";

/// A directory that receives the description of the first few decode-graph
/// steps that matched no captured graph (their key and one line per input
/// and node). A diagnostic for a family whose steps never replay: the lines
/// that differ between two files are what changes from step to step.
pub const DECODE_GRAPH_DUMP_ENV: &str = "MLXCEL_DECODE_GRAPH_DUMP";

/// Controls pipelined decode graphs (issue #3669). Unset or anything but an
/// off spelling (`0`/`false`/`off`/`no`) is on: a tick the lookahead
/// pipeline can run and that is a decode-graph step launches step n+1's
/// graph before it reads step n's tokens, so the host bookkeeping of step n
/// runs while the GPU executes step n+1. Off restores the #3668 routing (a
/// replayed step is synchronous and a multi-row pipeline tick stays eager).
/// Only meaningful where decode graphs replay, so CUDA only.
pub const DECODE_GRAPH_PIPELINE_ENV: &str = "MLXCEL_DECODE_GRAPH_PIPELINE";

/// How the decode step uses captured graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeGraphMode {
    /// No capture and the step structure of a build without this feature.
    Off,
    /// The replayable step structure, evaluated every step.
    Structure,
    /// Capture a step once and launch the captured graph for matching
    /// steps, except on a multi-row tick the lookahead pipeline can run: a
    /// replayed step is synchronous, and on GB10 the pipelined eager step
    /// measured faster than it at four and eight rows of a small model.
    Replay,
    /// [`Self::Replay`] for every eligible step, pipeline or not.
    ReplayAlways,
    /// [`Self::ReplayAlways`], then evaluate the step too and compare the
    /// tokens.
    Verify,
}

impl DecodeGraphMode {
    /// Whether the step is built in its replayable structure.
    #[must_use]
    pub fn stable_structure(self) -> bool {
        self != Self::Off
    }

    /// Whether steps are captured and replayed.
    #[must_use]
    pub fn replays(self) -> bool {
        matches!(self, Self::Replay | Self::ReplayAlways | Self::Verify)
    }

    /// Whether a multi-row tick the lookahead pipeline can run is left to
    /// the pipeline.
    #[must_use]
    pub fn yields_to_lookahead(self) -> bool {
        self == Self::Replay
    }

    /// Whether a replayed step may be launched before the previous step's
    /// tokens are read (issue #3669). Not in `verify` mode, which evaluates
    /// every replayed step again and compares on the host.
    #[must_use]
    pub fn pipelines(self) -> bool {
        matches!(self, Self::Replay | Self::ReplayAlways)
    }
}

/// Pure decision: pipelined replay is on when `mode` replays without
/// verifying and [`DECODE_GRAPH_PIPELINE_ENV`] is not an off spelling. `mode`
/// is [`DecodeGraphMode::Off`] off CUDA ([`mode_from`]), so the result is
/// false on Metal, ROCm and CPU whatever the environment says.
#[must_use]
pub fn pipeline_from(env: Option<&str>, mode: DecodeGraphMode) -> bool {
    mode.pipelines() && !pipeline_env_off(env)
}

fn pipeline_env_off(env: Option<&str>) -> bool {
    matches!(
        env.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Whether [`DECODE_GRAPH_PIPELINE_ENV`] leaves pipelined replay on, read
/// once. The scheduler combines it with its mode, as [`pipeline_from`] does.
///
/// Used by: `BatchScheduler` construction
pub fn pipeline_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !pipeline_env_off(std::env::var(DECODE_GRAPH_PIPELINE_ENV).ok().as_deref()))
}

/// Whether this build can capture a step: the CUDA backend with the GPU as
/// the default device. Capture works whether MLX builds CUDA graphs per
/// commit or launches kernels directly (`MLX_USE_CUDA_GRAPHS=0`, which
/// mlxcel sets for Gemma 4).
#[must_use]
pub fn available() -> bool {
    ffi::step_graph_available()
}

/// Device address of an evaluated array's data, read without moving the
/// buffer (a host read through MLX moves a device buffer to unified memory).
/// `0` for an array with no data and on builds without CUDA.
#[must_use]
pub fn array_address(array: &MlxArray) -> usize {
    ffi::step_graph_array_address(array)
}

/// The process's decode-graph mode, read once.
///
/// Used by: `BatchScheduler` construction
pub fn mode() -> DecodeGraphMode {
    static MODE: std::sync::OnceLock<DecodeGraphMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let env = std::env::var(DECODE_GRAPHS_ENV).ok();
        mode_from(
            env.as_deref(),
            crate::hardware::gpu_backend_kind(),
            crate::step_inputs::enabled(),
            available(),
        )
    })
}

/// Pure decision behind [`mode`]: off unless the backend is CUDA, the
/// persistent step-input buffers are on (a captured graph reads its inputs
/// from them) and this build can capture a graph. On Metal, ROCm and CPU the
/// environment cannot switch it on.
#[must_use]
pub fn mode_from(
    env: Option<&str>,
    backend: GpuBackendKind,
    step_inputs: bool,
    capture_available: bool,
) -> DecodeGraphMode {
    if backend != GpuBackendKind::Cuda || !step_inputs || !capture_available {
        return DecodeGraphMode::Off;
    }
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off" | "no") => DecodeGraphMode::Off,
        Some("eager" | "structure") => DecodeGraphMode::Structure,
        Some("always" | "all") => DecodeGraphMode::ReplayAlways,
        Some("verify") => DecodeGraphMode::Verify,
        _ => DecodeGraphMode::Replay,
    }
}

/// Pure parse of [`DECODE_GRAPH_MAX_BS_ENV`]: `None` (no cap) for an unset,
/// zero or unparsable value.
#[must_use]
pub fn max_bucket_from(env: Option<&str>) -> Option<usize> {
    env.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

/// The process's bucket cap, read once.
pub fn max_bucket() -> Option<usize> {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| max_bucket_from(std::env::var(DECODE_GRAPH_MAX_BS_ENV).ok().as_deref()))
}

thread_local! {
    /// FNV-1a state of the values [`note`] folded into the current step, or
    /// `None` outside a [`StructureScope`].
    static NOTES: Cell<Option<u64>> = const { Cell::new(None) };
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv(mut hash: u64, value: u64) -> u64 {
    for byte in value.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// A decode step built in its replayable structure: while the scope is
/// alive [`structure_active`] is true and [`note`] accumulates.
///
/// Used by: `Engine::step_padded`
#[derive(Debug)]
pub struct StructureScope {
    prev: Option<u64>,
}

impl StructureScope {
    #[must_use]
    pub fn enter() -> Self {
        Self {
            prev: NOTES.with(|notes| notes.replace(Some(FNV_OFFSET))),
        }
    }

    /// The hash of everything [`note`] folded in since the scope opened.
    #[must_use]
    pub fn notes(&self) -> u64 {
        NOTES.with(Cell::get).unwrap_or(FNV_OFFSET)
    }
}

impl Drop for StructureScope {
    fn drop(&mut self) {
        NOTES.with(|notes| notes.set(self.prev));
    }
}

/// Whether the current step is being built in its replayable structure.
///
/// Used by: `PagedBlockPool::paged_decode_batched_with_floor`,
/// `PagedBlockPool::write_decode_rows`, `V2Context::build`
#[must_use]
pub fn structure_active() -> bool {
    NOTES.with(Cell::get).is_some()
}

/// Fold a host value that a kernel of this step takes by value (a chunk
/// size, a sampler parameter) into the step's key. A no-op outside a
/// [`StructureScope`].
pub fn note(value: u64) {
    NOTES.with(|notes| {
        if let Some(hash) = notes.get() {
            notes.set(Some(fnv(hash, value)));
        }
    });
}

/// The walk of one step's lazy graph: its signature and the arrays a
/// capture or an adoption needs.
pub struct StepWalk {
    inner: UniquePtr<ffi::MlxStepWalk>,
}

impl std::fmt::Debug for StepWalk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepWalk")
            .field("signature", &self.signature())
            .field("arrays", &self.arrays())
            .finish()
    }
}

impl StepWalk {
    /// Walk the lazy graph under `output` (the step's sampled tokens).
    pub fn of(output: &MlxArray) -> Result<Self, String> {
        ffi::step_graph_walk(output)
            .map(|inner| Self { inner })
            .map_err(|e| e.to_string())
    }

    /// Overwrite the signature, to show that a replay does not rest on it
    /// alone (see `StepGraph::matches`).
    #[cfg(test)]
    pub(crate) fn set_signature(&mut self, signature: u64) {
        ffi::step_graph_walk_set_signature(&self.inner, signature);
    }

    /// The walk of `output` as text: one line per input and per node with
    /// what each contributes to the signature. Two steps that should share
    /// a graph but do not differ where a diff of their descriptions does.
    pub fn describe(output: &MlxArray) -> Result<String, String> {
        ffi::step_graph_describe(output).map_err(|e| e.to_string())
    }

    /// Hash of the graph's primitives, shapes, topology and inputs.
    #[must_use]
    pub fn signature(&self) -> u64 {
        ffi::step_graph_walk_signature(&self.inner)
    }

    /// Lazy arrays in the graph.
    #[must_use]
    pub fn arrays(&self) -> usize {
        ffi::step_graph_walk_arrays(&self.inner)
    }
}

/// What a captured graph holds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepGraphInfo {
    pub signature: u64,
    /// CUDA graph nodes.
    pub nodes: usize,
    /// Lazy arrays of the captured step.
    pub arrays: usize,
    /// Bytes of the buffers the step allocated, which the graph keeps.
    pub held_bytes: usize,
    /// Device address and size of the output.
    pub output_address: usize,
    pub output_bytes: usize,
}

/// Prefix of a [`StepGraph::capture`] error after which the step cannot be
/// evaluated: arrays of the step may be marked evaluated over buffers no
/// kernel wrote, because what the capture had evaluated could not be
/// launched. Mirrors `kCaptureFatal` in `mlxcelverse/kernels/step_graph.h`.
pub const CAPTURE_FATAL_PREFIX: &str = "[step_graph] fatal:";

/// Whether a [`StepGraph::capture`] error means the step must fail instead
/// of being evaluated the ordinary way.
#[must_use]
pub fn capture_error_is_fatal(err: &str) -> bool {
    err.contains(CAPTURE_FATAL_PREFIX)
}

/// One decode step captured as a CUDA graph.
pub struct StepGraph {
    inner: UniquePtr<ffi::MlxStepGraph>,
    output_bytes: usize,
}

impl std::fmt::Debug for StepGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepGraph")
            .field("info", &self.info())
            .finish()
    }
}

impl StepGraph {
    /// Evaluate `output` as one captured graph. Nothing has run when this
    /// returns: [`Self::launch`] runs the step. `walk` is the walk of
    /// `output` taken before the call. On `Err` the step can still be
    /// evaluated the ordinary way, unless [`capture_error_is_fatal`] holds
    /// for the error: the step must then fail.
    pub fn capture(output: &MlxArray, walk: StepWalk) -> Result<Self, String> {
        let output_bytes = ffi::array_nbytes(output);
        ffi::step_graph_capture(output, &walk.inner)
            .map(|inner| Self {
                inner,
                output_bytes,
            })
            .map_err(|e| e.to_string())
    }

    /// `Ok` when every primitive of `walk` has the parameters of the
    /// captured step's matching primitive (a slice's bounds, an axis), which
    /// the signature does not cover. `Err` names the first that differs: the
    /// step must then be evaluated, not replayed.
    pub fn matches(&self, walk: &StepWalk) -> Result<(), String> {
        match ffi::step_graph_mismatch(&self.inner, &walk.inner) {
            Ok(name) if name.is_empty() => Ok(()),
            Ok(name) => Err(name),
            Err(err) => Err(err.to_string()),
        }
    }

    /// Launch the graph on MLX's stream. `Err` carries the CUDA error string.
    pub fn launch(&self) -> Result<(), String> {
        ffi::step_graph_launch(&self.inner).map_err(|e| e.to_string())
    }

    /// Launch the graph and queue a copy of its output into a pinned slot
    /// behind it, without waiting (issue #3669). The host can then build and
    /// launch the next step while this one runs; [`PendingTokens::wait`]
    /// reads the tokens. `Err` carries the CUDA error string.
    pub fn launch_async(&self) -> Result<PendingTokens, String> {
        let inner = ffi::step_graph_launch_async(&self.inner, false).map_err(|e| e.to_string())?;
        Ok(PendingTokens {
            inner,
            output_bytes: self.output_bytes,
        })
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn launch_with_record_failure(&self) -> Result<PendingTokens, String> {
        let inner = ffi::step_graph_launch_async(&self.inner, true).map_err(|e| e.to_string())?;
        Ok(PendingTokens {
            inner,
            output_bytes: self.output_bytes,
        })
    }

    /// Wait for the last launch and read its output's bytes: one
    /// device-to-host copy and one stream synchronize.
    pub fn read_bytes(&self) -> Result<Vec<u8>, String> {
        let mut bytes = vec![0u8; self.info().output_bytes];
        ffi::step_graph_read(&self.inner, &mut bytes).map_err(|e| e.to_string())?;
        Ok(bytes)
    }

    /// [`Self::read_bytes`] as `[rows]` token ids.
    pub fn read_tokens(&self) -> Result<Vec<i32>, String> {
        Ok(self
            .read_bytes()?
            .chunks_exact(4)
            .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Give the lazy arrays of a replayed step (`walk`, whose signature
    /// equals this graph's) the buffers the captured step wrote, so every
    /// array the model kept from the build is evaluated. Call after
    /// [`Self::read_tokens`].
    pub fn adopt(&self, walk: &StepWalk) -> Result<(), String> {
        ffi::step_graph_adopt(&self.inner, &walk.inner).map_err(|e| e.to_string())
    }

    #[must_use]
    pub fn info(&self) -> StepGraphInfo {
        let mut raw = [0u64; 6];
        ffi::step_graph_info(&self.inner, &mut raw);
        StepGraphInfo {
            signature: raw[0],
            nodes: raw[1] as usize,
            arrays: raw[2] as usize,
            held_bytes: raw[3] as usize,
            output_address: raw[4] as usize,
            output_bytes: raw[5] as usize,
        }
    }
}

/// The tokens of a step launched with [`StepGraph::launch_async`], still on
/// their way to the host. Holds the graph, so an eviction of the graph does
/// not free the pinned slot under the copy.
pub struct PendingTokens {
    inner: UniquePtr<ffi::MlxStepGraphRead>,
    output_bytes: usize,
}

impl std::fmt::Debug for PendingTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingTokens").finish_non_exhaustive()
    }
}

impl PendingTokens {
    /// Wait for the copy and return the first `rows` token ids. `Err`
    /// carries the CUDA error string, or says that two later launches of the
    /// same graph reused the copy's slot before this read.
    pub fn wait(&self, rows: usize) -> Result<Vec<i32>, String> {
        let mut out = Vec::new();
        self.wait_into(rows, &mut out)?;
        Ok(out)
    }

    /// Wait for the copy and overwrite the caller's token buffer.
    pub fn wait_into(&self, rows: usize, out: &mut Vec<i32>) -> Result<(), String> {
        let bytes = rows.checked_mul(4).ok_or("readback row count overflows")?;
        if bytes > self.output_bytes {
            // Let CUDA report the bounds error without allocating a destination.
            out.clear();
            return ffi::step_graph_read_wait(&self.inner, bytes, &mut [])
                .map_err(|err| err.to_string());
        }
        out.try_reserve(rows.saturating_sub(out.len()))
            .map_err(|err| err.to_string())?;
        out.resize(rows, 0);
        ffi::step_graph_read_wait(&self.inner, bytes, out).map_err(|err| {
            out.clear();
            err.to_string()
        })
    }
}

#[cfg(test)]
#[path = "step_graph_tests.rs"]
mod tests;
