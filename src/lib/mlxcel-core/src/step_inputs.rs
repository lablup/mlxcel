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

//! Persistent per-step input buffers for the CUDA decode step (issue #3667).
//!
//! A decode step hands the GPU a handful of small host-built arrays: the
//! step's token ids, the RoPE offsets, and per pooled layer the page table and
//! the KV write slots. Each was a fresh array built from a host slice, which
//! the CUDA allocator places in unified memory. This module owns one
//! device-resident buffer and a pinned host staging area instead: a step
//! writes those values into the staging area and one upload moves them to the
//! device, where the kernels read them as views of the one buffer.
//!
//! CUDA only. [`enabled`] is the gate; on every other backend nothing here is
//! constructed and every call site keeps the host-array code it had.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

use cxx::UniquePtr;

use crate::ffi;
use crate::ffi::MlxArray;
use crate::hardware::GpuBackendKind;

/// Environment switch for the persistent step-input buffers:
/// `1`/`true`/`on`/`yes` or `0`/`false`/`off`/`no`. Unset means on for CUDA
/// and off elsewhere. `0` restores the host-array decode step on CUDA.
pub const STEP_INPUTS_ENV: &str = "MLXCEL_STEP_INPUTS";

/// Whether the decode step reads its per-step inputs from persistent buffers
/// (issue #3667): [`STEP_INPUTS_ENV`] read once, else on CUDA only.
///
/// Metal, ROCm and CPU builds never construct the buffers: the upload is a
/// CUDA stream copy from pinned host memory with no port on those backends,
/// and their allocators do not have CUDA's unified-memory cost to remove.
///
/// Used by: `BatchScheduler` construction
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var(STEP_INPUTS_ENV).ok();
        enabled_from(env.as_deref(), crate::hardware::gpu_backend_kind())
    })
}

/// Pure resolution behind [`enabled`]. The environment can turn the buffers
/// off on CUDA; it cannot turn them on anywhere else.
#[must_use]
pub fn enabled_from(env: Option<&str>, backend: GpuBackendKind) -> bool {
    if backend != GpuBackendKind::Cuda {
        return false;
    }
    !matches!(
        env.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Environment switch for decode batch padding: `0`/`false`/`off`/`no` turns
/// it off. See [`padding_enabled`].
pub const DECODE_PADDING_ENV: &str = "MLXCEL_DECODE_PADDING";

/// Whether a pooled decode step is padded to its bucket size (issue #3667):
/// on wherever the persistent step-input buffers are ([`enabled`], CUDA
/// only), unless [`DECODE_PADDING_ENV`] turns it off. Read once.
///
/// Used by: `BatchScheduler` construction
pub fn padding_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var(DECODE_PADDING_ENV).ok();
        padding_enabled_from(env.as_deref(), enabled())
    })
}

/// Pure resolution behind [`padding_enabled`]. Padding needs the step-input
/// buffers, so it is never on where they are not.
#[must_use]
pub fn padding_enabled_from(env: Option<&str>, step_inputs: bool) -> bool {
    step_inputs
        && !matches!(
            env.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "false" | "off" | "no")
        )
}

/// What the buffers have done since they were created.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepInputStats {
    /// Decode steps started.
    pub steps: u64,
    /// Uploads issued (one per step unless part of a step was evaluated
    /// before the rest of it was staged).
    pub uploads: u64,
    /// Host-to-device copies behind those uploads (at most two per upload).
    pub upload_copies: u64,
    /// Bytes those copies moved.
    pub upload_bytes: u64,
    /// Arrays served from the buffers.
    pub staged_arrays: u64,
    /// Arrays that did not fit and took a host-built array instead.
    pub rejected: u64,
    /// Steps that had to wait for the copy last issued from their staging
    /// slot.
    pub slot_waits: u64,
    /// Staged arrays a step left unevaluated when the next one began.
    pub unevaluated: u64,
}

/// Smallest buffer the scheduler creates.
pub const MIN_CAPACITY_BYTES: usize = 256 * 1024;
/// Largest buffer the scheduler creates. A step whose inputs do not fit
/// builds the rest as host arrays.
pub const MAX_CAPACITY_BYTES: usize = 64 * 1024 * 1024;

/// Bytes of step-input buffer for a scheduler that decodes up to `max_batch`
/// rows over pooled layers holding `layer_slab_blocks` blocks each.
///
/// A layer's page table names at most one pool row per block a row holds, and
/// the rows of a batch together hold at most the layer's slab (twice that is
/// kept for blocks shared between rows). The other per-layer arrays are a few
/// `[max_batch]` vectors. A layer that grows past its slab leaves the fused
/// read (#235), so the slab is the bound that matters.
#[must_use]
pub fn capacity_for(max_batch: usize, layer_slab_blocks: &[usize]) -> usize {
    const I32: usize = std::mem::size_of::<i32>();
    // Per layer: indptr, last_page_len, first_page_offset, two RoPE offset
    // vectors, the write pairs and the plan's request and tile indices, with
    // headroom for a plan that splits rows into several chunks.
    let per_layer_fixed = max_batch.max(1).saturating_mul(64 * I32);
    let layers = layer_slab_blocks.len().max(1);
    let page_tables: usize = layer_slab_blocks
        .iter()
        .map(|blocks| blocks.saturating_mul(2 * I32))
        .fold(0usize, usize::saturating_add);
    page_tables
        .saturating_add(layers.saturating_mul(per_layer_fixed))
        .saturating_add(64 * 1024)
        .clamp(MIN_CAPACITY_BYTES, MAX_CAPACITY_BYTES)
}

thread_local! {
    /// The buffers of the decode step being built on this thread, if any.
    /// Owned, so a scope that restores an outer step's buffers keeps them
    /// alive whatever order scopes are dropped in.
    static ACTIVE: RefCell<Option<SharedInputs>> = const { RefCell::new(None) };
}

static REJECT_LOGGED: AtomicBool = AtomicBool::new(false);
static UNEVALUATED_LOGGED: AtomicBool = AtomicBool::new(false);

/// One device-resident buffer and its pinned staging slots, created once per
/// scheduler and alive for as long as it is. The device address never
/// changes, which is what lets issue #3668 capture a decode step as a
/// replayable graph.
pub struct StepInputBuffers {
    inner: SharedInputs,
}

type SharedInputs = Rc<UniquePtr<ffi::MlxStepInputs>>;

impl std::fmt::Debug for StepInputBuffers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepInputBuffers")
            .field("capacity_bytes", &self.capacity_bytes())
            .field("device_address", &self.device_address())
            .finish()
    }
}

impl StepInputBuffers {
    /// Allocate the buffers. `Err` carries the CUDA error string; the caller
    /// keeps the host-array decode step.
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        if !ffi::step_inputs_available() {
            return Err("step-input buffers need the CUDA backend".to_string());
        }
        let inner = ffi::step_inputs_create(capacity_bytes).map_err(|e| e.to_string())?;
        Ok(Self {
            inner: Rc::new(inner),
        })
    }

    /// Start a decode step: every [`stage_i32`] / [`stage_f32`] call on this
    /// thread reads from these buffers until the returned scope is dropped.
    /// The arrays staged in the step stay valid until the next `begin_step`.
    ///
    /// `Err` carries the CUDA error string of a failed wait on the staging
    /// slot; the caller fails the step's requests with it.
    ///
    /// Used by: `BatchScheduler` decode ticks (synchronous step and lookahead
    /// prime)
    pub fn begin_step(&self) -> Result<StepInputScope, String> {
        ffi::step_inputs_begin_step(&self.inner).map_err(|e| e.to_string())?;
        let unevaluated = self.stats().unevaluated;
        if unevaluated > 0 && !UNEVALUATED_LOGGED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                unevaluated,
                "a decode step left staged step-input arrays unevaluated; a kernel that reads \
                 one later fails its step instead of reading the next step's values"
            );
        }
        let prev = ACTIVE.with(|active| active.replace(Some(Rc::clone(&self.inner))));
        Ok(StepInputScope { prev })
    }

    /// Counters since creation.
    #[must_use]
    pub fn stats(&self) -> StepInputStats {
        let mut raw = [0u64; 8];
        ffi::step_inputs_stats(&self.inner, &mut raw);
        StepInputStats {
            steps: raw[0],
            uploads: raw[1],
            upload_copies: raw[2],
            upload_bytes: raw[3],
            staged_arrays: raw[4],
            rejected: raw[5],
            slot_waits: raw[6],
            unevaluated: raw[7],
        }
    }

    /// Device address of the buffer. Fixed for the life of the buffers.
    #[must_use]
    pub fn device_address(&self) -> usize {
        ffi::step_inputs_device_address(&self.inner)
    }

    /// Size of the device buffer (and of each staging slot) in bytes.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        ffi::step_inputs_capacity(&self.inner)
    }
}

/// The active window of [`StepInputBuffers::begin_step`]. Dropping it returns
/// the thread to host-built arrays; arrays already staged stay valid.
pub struct StepInputScope {
    /// The buffers that were active when the scope began, restored on drop.
    prev: Option<SharedInputs>,
}

impl Drop for StepInputScope {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE.with(|active| *active.borrow_mut() = prev);
    }
}

/// Whether a decode step's buffers are active on this thread.
#[must_use]
pub fn active() -> bool {
    ACTIVE.with(|active| active.borrow().is_some())
}

/// Which end of the buffer an array is staged at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Region {
    /// Fixed-size arrays, in call order from offset 0.
    Head,
    /// Variable-length arrays, from the end down.
    Tail,
}

fn note_rejected(len: usize) {
    if !REJECT_LOGGED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            elements = len,
            "a decode step's inputs did not fit the persistent step-input buffers; the rest of \
             the step builds host arrays (logged once)"
        );
    }
}

fn staged_i32(
    values: &[i32],
    shape: &[i32],
    region: Region,
    reserve: usize,
) -> Option<UniquePtr<MlxArray>> {
    if values.is_empty() {
        return None;
    }
    let buffers = ACTIVE.with(|active| active.borrow().clone())?;
    match ffi::step_inputs_stage_i32(&buffers, values, shape, region == Region::Tail, reserve) {
        Ok(arr) if !arr.is_null() => Some(arr),
        Ok(_) => {
            note_rejected(values.len());
            None
        }
        Err(err) => {
            tracing::error!("step-input staging failed: {err}");
            None
        }
    }
}

/// An int32 array of `shape` holding `values`: a view of the active step's
/// persistent buffer on CUDA, and exactly [`crate::from_slice_i32`] when no
/// step is active on this thread (every other backend, prefill, the CLI) or
/// the buffer has no room.
///
/// For arrays whose size depends on the batch only. The array must be
/// consumed by the step that staged it and never read on the host.
///
/// Used by: `BatchScheduler` decode token ids, `rope_offsets_array`
/// (`fast_rope_batched`, `fast_rope_batched_with_freqs`), `V2Context::build`
/// and `V2Context::launch_with_lse` (paged decode v2),
/// `PagedBlockPool::write_decode_rows`, `PagedBlockPool::paged_decode_fused`,
/// `apply_token_bias_rows`, `keyed_batch_tokens` (keyed draw keys and mask)
pub fn stage_i32(values: &[i32], shape: &[i32]) -> UniquePtr<MlxArray> {
    staged_i32(values, shape, Region::Head, 0).unwrap_or_else(|| ffi::from_slice_i32(values, shape))
}

/// [`stage_i32`] for an array whose length changes from step to step (a
/// page table's block rows), staged at the far end of the buffer so the
/// fixed-size arrays keep their offsets.
///
/// Used by: `V2Context::build` (CSR page indices),
/// `PagedBlockPool::paged_decode_fused` (block rows),
/// `PagedBlockPool::gather_visible` (slab row indices)
pub fn stage_i32_tail(values: &[i32], shape: &[i32]) -> UniquePtr<MlxArray> {
    staged_i32(values, shape, Region::Tail, 0).unwrap_or_else(|| ffi::from_slice_i32(values, shape))
}

/// [`stage_i32`] whose values are the leading elements of the device array
/// `src` (issue #3669): the step's upload copies them on the device, so the
/// tokens one step sampled become the next step's input without a host
/// round trip. The staged view has exactly the layout [`stage_i32`] would
/// give `shape`, so a step fed this way keys like one staged from the host
/// and replays the same captured graph.
///
/// `None` outside a step, when the buffer has no room, or when `src` has no
/// buffer yet, a different item size or is not row-contiguous: the caller
/// then builds the input another way.
///
/// Used by: `BatchScheduler::pipelined_steady_decode` (pipelined decode
/// graphs)
pub fn stage_i32_from_device(src: &MlxArray, shape: &[i32]) -> Option<UniquePtr<MlxArray>> {
    let buffers = ACTIVE.with(|active| active.borrow().clone())?;
    match ffi::step_inputs_stage_i32_from_device(&buffers, src, shape) {
        Ok(arr) if !arr.is_null() => Some(arr),
        Ok(_) => None,
        Err(err) => {
            tracing::error!("device-fed step-input staging failed: {err}");
            None
        }
    }
}

/// [`stage_i32`] for float32 values.
///
/// Used by: `apply_token_bias_rows` (the per-row bias deltas)
pub fn stage_f32(values: &[f32], shape: &[i32]) -> UniquePtr<MlxArray> {
    let buffers = if values.is_empty() {
        None
    } else {
        ACTIVE.with(|active| active.borrow().clone())
    };
    if let Some(buffers) = buffers {
        match ffi::step_inputs_stage_f32(&buffers, values, shape) {
            Ok(arr) if !arr.is_null() => return arr,
            Ok(_) => note_rejected(values.len()),
            Err(err) => tracing::error!("step-input staging failed: {err}"),
        }
    }
    ffi::from_slice_f32(values, shape)
}

fn with_active<R>(f: impl FnOnce(&ffi::MlxStepInputs) -> R) -> Option<R> {
    let buffers = ACTIVE.with(|active| active.borrow().clone())?;
    Some(f(&buffers))
}

/// Upload the active step's staged bytes now instead of when a consumer is
/// evaluated (issue #3668): a captured graph reads the buffer but holds no
/// upload node. `Err` carries the CUDA error string. A no-op outside a step.
///
/// Used by: `crate::engine::decode_graphs`
pub fn flush_active() -> Result<(), String> {
    with_active(|buffers| ffi::step_inputs_flush(buffers).map_err(|e| e.to_string()))
        .unwrap_or(Ok(()))
}

/// Mark the active step's staged views as consumed by a replayed graph, so
/// the next step does not count them as left unevaluated.
pub fn mark_active_consumed() {
    with_active(ffi::step_inputs_mark_consumed);
}

/// Hash of the active step's staging layout: the region, offset, reserved
/// size, dtype and shape of every staged array, in call order. `0` outside a
/// step or before anything is staged.
#[must_use]
pub fn active_layout_hash() -> u64 {
    with_active(ffi::step_inputs_layout_hash).unwrap_or(0)
}

/// Give the active step an address-stable layout: tail requests are placed
/// in the head region, so offsets depend on the call sequence alone.
pub fn pin_active_layout() {
    with_active(ffi::step_inputs_pin_layout);
}

#[cfg(test)]
#[path = "step_inputs_tests.rs"]
mod tests;
