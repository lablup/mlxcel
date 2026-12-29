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

//! Startup memory plan for the CUDA server (issue #3664).
//!
//! vLLM and SGLang plan memory once at startup: measure what a forward needs,
//! then give the KV pool a fixed share of a utilization budget. mlxcel-server
//! used to size the paged pool from an estimate at the default context and
//! let MLX's CUDA buffer cache grow to 95% of the device, so at 32 slots it
//! either ran out of memory or thrashed the allocator.
//!
//! On a CUDA server with `--kv-cache-budget auto` (the default) or an explicit
//! byte count, which then caps the KV budget (issue #4313), and a model that
//! reports [`LanguageModel::paged_layer_geometry`], the worker now:
//!
//! 1. reads the memory the loaded weights hold,
//! 2. runs one profile prefill and records the activation peak above that,
//! 3. reads total and free device memory (free system RAM on a unified-memory
//!    device such as the GB10),
//! 4. computes `kv_budget = utilization * total - (weights + max(activation
//!    peak, cache limit) + v2 workspace)`, further bounded by what is actually
//!    free less a `(1 - utilization)` margin (of the total on a discrete
//!    device, of free plus the weights on a unified-memory device, whose free
//!    figure already excludes other processes),
//! 5. refuses to start when the per-layer slabs for `--parallel` sequences at
//!    the per-slot context do not fit, and
//! 6. bounds MLX's buffer cache (`1.25 * activation peak` within 2 to 8 GiB unless
//!    `MLXCEL_CACHE_LIMIT` says otherwise) and sets the allocator limit to the
//!    planned total.
//!
//! Metal and ROCm never reach any of this: [`startup_memory_plan_applies`]
//! gates on the live GPU backend, so their startup path is unchanged.

use std::sync::OnceLock;

use mlxcel_core::generate::LanguageModel;
use mlxcel_core::hardware::GpuBackendKind;

use crate::memory_estimate::PagedBudgetDirective;

/// Environment spelling of `--gpu-memory-utilization`.
pub const GPU_MEMORY_UTILIZATION_ENV: &str = "MLXCEL_GPU_MEMORY_UTILIZATION";

/// Default share of device memory the CUDA server plans for (vLLM's default).
pub const DEFAULT_GPU_MEMORY_UTILIZATION: f64 = 0.90;

/// Smallest buffer-cache bound the plan derives.
pub const MIN_PLANNED_CACHE_LIMIT_BYTES: u64 = 2 * GIB;

/// Factor on the measured activation peak for the derived cache bound.
pub const PLANNED_CACHE_LIMIT_FACTOR: f64 = 1.25;

/// Largest buffer-cache bound the plan derives.
///
/// Set by the cache-limit sweep of issue #3664 (Gemma 4 31B NVFP4, GB10,
/// `--parallel 32 --ctx-size 32768`, 2 interleaved rounds): a fixed 8 GiB had
/// the best TPOT at both c=8 and c=32 in both rounds, while the uncapped
/// `1.25 * peak` (14 GiB there) came within 3% at c=8 but 6% behind at c=32,
/// so the issue's rule takes the best measured bound. A larger cache holds
/// more freed activations than a decode step reuses and takes the bytes
/// from the KV budget.
pub const MAX_PLANNED_CACHE_LIMIT_BYTES: u64 = 8 * GIB;

const GIB: u64 = 1024 * 1024 * 1024;

static GPU_MEMORY_UTILIZATION: OnceLock<f64> = OnceLock::new();

/// Parse a `--gpu-memory-utilization` value: a fraction in `(0, 1]`.
pub fn parse_gpu_memory_utilization(s: &str) -> Result<f64, String> {
    let value: f64 = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid --gpu-memory-utilization '{s}': expected a number"))?;
    if !value.is_finite() || value <= 0.0 || value > 1.0 {
        return Err(format!(
            "invalid --gpu-memory-utilization '{s}': expected a fraction in (0, 1]"
        ));
    }
    Ok(value)
}

/// Record the operator's `--gpu-memory-utilization` once at server startup.
/// `None` keeps [`DEFAULT_GPU_MEMORY_UTILIZATION`]. Later calls are ignored,
/// so the value a worker plans with cannot change under it.
pub fn install_gpu_memory_utilization(value: Option<f64>) {
    let _ = GPU_MEMORY_UTILIZATION.set(value.unwrap_or(DEFAULT_GPU_MEMORY_UTILIZATION));
}

/// The utilization the startup plan uses.
#[must_use]
pub fn gpu_memory_utilization() -> f64 {
    GPU_MEMORY_UTILIZATION
        .get()
        .copied()
        .unwrap_or(DEFAULT_GPU_MEMORY_UTILIZATION)
}

/// Whether the startup memory plan runs for a server on `backend`.
///
/// CUDA only: Metal keeps its unified-memory behaviour (bounding residency
/// matters there and no measurement says the plan helps), and ROCm keeps the
/// fixed cache bound from issue #2062.
#[must_use]
pub fn startup_memory_plan_applies(backend: GpuBackendKind) -> bool {
    backend == GpuBackendKind::Cuda
}

/// The buffer-cache bound the plan derives from the activation peak:
/// `1.25 * peak`, kept within [2 GiB, 8 GiB].
#[must_use]
pub fn derived_cache_limit_bytes(activation_peak_bytes: u64) -> u64 {
    let scaled = (activation_peak_bytes as f64 * PLANNED_CACHE_LIMIT_FACTOR).ceil();
    let scaled = if scaled.is_finite() && scaled >= 0.0 {
        scaled.min(u64::MAX as f64) as u64
    } else {
        0
    };
    scaled.clamp(MIN_PLANNED_CACHE_LIMIT_BYTES, MAX_PLANNED_CACHE_LIMIT_BYTES)
}

/// Whether a CUDA device with this encoded compute capability
/// (`major * 1000 + minor`) shares memory with the host: Jetson Orin (8.7),
/// Jetson Thor (11.0) and the GB10 (12.1). On those the driver's free figure
/// is free system RAM, which excludes reclaimable page cache.
#[must_use]
pub fn is_unified_memory_cuda_device(compute_capability: i32) -> bool {
    matches!(compute_capability, 8007 | 11000 | 12001)
}

/// Everything the plan is computed from. Plain numbers, so the arithmetic is
/// unit-tested on every backend.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryPlanInputs {
    /// Device memory in bytes (`device_info()["total_memory"]`).
    pub total_bytes: u64,
    /// Free memory after the weights loaded, in bytes, already adjusted for
    /// unified memory; 0 when unknown.
    pub free_bytes: u64,
    /// `--gpu-memory-utilization`.
    pub utilization: f64,
    /// MLX active memory after the weights loaded.
    pub active_after_load_bytes: u64,
    /// Measured activation peak of the profile forward.
    pub activation_peak_bytes: u64,
    /// Fused decode v2 workspace reserve.
    pub workspace_bytes: u64,
    /// Buffer-cache bound the plan accounts for (0 when unbounded).
    pub cache_limit_bytes: u64,
    /// Bytes the per-layer slabs need for `--parallel` sequences at the
    /// per-slot context.
    pub kv_need_bytes: u64,
    /// Cap on the KV budget from an explicit `--kv-cache-budget BYTES`, as
    /// [`explicit_kv_budget_cap_bytes`] converts it; `None` under `auto`
    /// (issue #4313).
    pub kv_budget_cap_bytes: Option<u64>,
    /// The device shares memory with the host ([`is_unified_memory_cuda_device`]),
    /// so `free_bytes` already excludes what the OS and other processes hold.
    pub unified_memory: bool,
}

impl MemoryPlanInputs {
    /// Memory the plan reserves for transient buffers: the larger of the
    /// activation peak and the buffer-cache bound, not their sum. The buffers
    /// the cache keeps are freed activations that the next forward reuses, so
    /// the two occupy the same bytes; an unbounded cache (0) leaves the
    /// activation peak.
    #[must_use]
    pub fn transient_bytes(&self) -> u64 {
        self.activation_peak_bytes.max(self.cache_limit_bytes)
    }
}

/// The resolved plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryPlan {
    /// The inputs the plan was computed from.
    pub inputs: MemoryPlanInputs,
    /// `utilization * total`.
    pub utilization_cap_bytes: u64,
    /// KV bytes left under the utilization cap.
    pub kv_from_utilization_bytes: u64,
    /// KV bytes left in what is actually free, keeping a `(1 - utilization)`
    /// margin: of the device total on a discrete device, of the memory this
    /// server can reach on a unified-memory device; `None` when free memory
    /// is unknown.
    pub kv_from_free_bytes: Option<u64>,
    /// The KV byte budget: the smaller of the two.
    pub kv_budget_bytes: u64,
    /// Allocator limit to install: everything the plan accounts for.
    pub memory_limit_bytes: u64,
    /// Part of the KV need held outside the pool (dense ring caches of
    /// sliding layers kept out of the pool); not part of the block budget.
    pub dense_kv_bytes: u64,
}

impl MemoryPlan {
    /// Byte budget for the paged block pool: the KV budget minus the KV the
    /// dense layers hold outside it.
    #[must_use]
    pub fn pool_budget_bytes(&self) -> u64 {
        self.kv_budget_bytes.saturating_sub(self.dense_kv_bytes)
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

/// Whether the startup plan runs for this `--kv-cache-budget` directive, and
/// the explicit byte cap it then applies: `None` when the plan does not run,
/// `Some(None)` for `auto` (issue #4313).
#[must_use]
pub fn startup_plan_kv_cap(directive: Option<PagedBudgetDirective>) -> Option<Option<u64>> {
    match directive {
        Some(PagedBudgetDirective::Auto) => Some(None),
        Some(PagedBudgetDirective::Bytes(bytes)) => Some(Some(bytes)),
        Some(PagedBudgetDirective::Disabled) | None => None,
    }
}

/// The KV budget cap an explicit `--kv-cache-budget BYTES` sets on the plan.
///
/// Without the plan, `BYTES` less the v2 workspace reserve is the paged pool
/// (`resolve_worker_paged_block_budget`); the plan's KV budget also covers the
/// sliding layers kept outside the pool. Capping it at `BYTES - workspace +
/// dense` therefore gives the pool the size the same flag gave it without the
/// plan, whenever the plan has that much room (issue #4313).
#[must_use]
pub fn explicit_kv_budget_cap_bytes(bytes: u64, workspace_bytes: u64, dense_kv_bytes: u64) -> u64 {
    bytes
        .saturating_sub(workspace_bytes)
        .saturating_add(dense_kv_bytes)
}

/// The allocator limit to install: the planned total, or the operator's
/// `MLXCEL_MEMORY_LIMIT` when that is lower. An explicit `--kv-cache-budget`
/// used to skip the plan and leave that variable in force, so a plan that now
/// runs beside it must not raise the limit the operator set (issue #4313).
fn allocator_limit_bytes(planned: u64, operator: Option<u64>) -> u64 {
    operator.map_or(planned, |limit| limit.min(planned))
}

/// Headroom the free-memory bound keeps beyond the plan.
///
/// On a discrete device this is `(1 - utilization) * total`. On a unified-memory
/// device `free_bytes` already leaves out what the OS and other processes
/// hold, so taking `(1 - utilization) * total` out of it again charged their
/// share twice: lowering `--gpu-memory-utilization` shrank the KV budget
/// until the server refused to start. There the margin is `(1 - utilization)`
/// of the memory this server can reach, `free_bytes + active_after_load_bytes`
/// (capped at the total), which equals the discrete margin when nothing else
/// holds memory.
fn free_memory_margin_bytes(
    inputs: &MemoryPlanInputs,
    utilization: f64,
    utilization_cap_bytes: u64,
) -> u64 {
    if !inputs.unified_memory {
        return inputs.total_bytes.saturating_sub(utilization_cap_bytes);
    }
    let reachable = inputs
        .free_bytes
        .saturating_add(inputs.active_after_load_bytes)
        .min(inputs.total_bytes);
    reachable.saturating_sub((reachable as f64 * utilization).floor() as u64)
}

/// Compute the plan, or the startup error when the KV slabs do not fit.
pub fn compute_memory_plan(inputs: MemoryPlanInputs) -> Result<MemoryPlan, String> {
    let utilization = inputs.utilization.clamp(f64::MIN_POSITIVE, 1.0);
    let utilization_cap_bytes = (inputs.total_bytes as f64 * utilization).floor() as u64;
    let transient = inputs.transient_bytes();
    let committed = inputs
        .active_after_load_bytes
        .saturating_add(transient)
        .saturating_add(inputs.workspace_bytes);
    let kv_from_utilization_bytes = utilization_cap_bytes.saturating_sub(committed);
    let kv_from_free_bytes = (inputs.free_bytes > 0).then(|| {
        let margin = free_memory_margin_bytes(&inputs, utilization, utilization_cap_bytes);
        inputs
            .free_bytes
            .saturating_sub(transient)
            .saturating_sub(inputs.workspace_bytes)
            .saturating_sub(margin)
    });
    let kv_budget_bytes = kv_from_free_bytes.map_or(kv_from_utilization_bytes, |free| {
        free.min(kv_from_utilization_bytes)
    });
    // An explicit --kv-cache-budget caps the budget without turning the plan
    // off: the cache and allocator limits are still installed (issue #4313).
    let kv_budget_bytes = inputs
        .kv_budget_cap_bytes
        .map_or(kv_budget_bytes, |cap| cap.min(kv_budget_bytes));
    if let Some(cap) = inputs.kv_budget_cap_bytes
        && inputs.kv_need_bytes > cap
    {
        return Err(format!(
            "startup memory plan: the paged KV slabs need {:.2} GiB but --kv-cache-budget caps \
             the KV budget at {:.2} GiB. Lower --parallel, --ctx-size or \
             --prompt-cache-capacity-bytes, raise --kv-cache-budget, or pass --kv-cache-budget none to skip the plan",
            gib(inputs.kv_need_bytes),
            gib(cap),
        ));
    }
    if inputs.kv_need_bytes > kv_budget_bytes {
        return Err(format!(
            "startup memory plan: the paged KV slabs need {:.2} GiB but only {:.2} GiB is \
             available (weights {:.2} GiB, activation peak {:.2} GiB, v2 workspace {:.2} GiB, \
             cache limit {:.2} GiB, device total {:.2} GiB at --gpu-memory-utilization {:.2}, \
             free after load {:.2} GiB). Lower --parallel or --ctx-size, raise \
             --gpu-memory-utilization, set MLXCEL_CACHE_LIMIT, or pass --kv-cache-budget none \
             to skip the plan",
            gib(inputs.kv_need_bytes),
            gib(kv_budget_bytes),
            gib(inputs.active_after_load_bytes),
            gib(inputs.activation_peak_bytes),
            gib(inputs.workspace_bytes),
            gib(inputs.cache_limit_bytes),
            gib(inputs.total_bytes),
            utilization,
            gib(inputs.free_bytes),
        ));
    }
    Ok(MemoryPlan {
        inputs,
        utilization_cap_bytes,
        kv_from_utilization_bytes,
        kv_from_free_bytes,
        kv_budget_bytes,
        memory_limit_bytes: committed.saturating_add(kv_budget_bytes),
        dense_kv_bytes: 0,
    })
}

impl MemoryPlan {
    /// One-line summary for the startup log.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "weights {:.2} GiB, activation peak {:.2} GiB, cache limit {:.2} GiB, KV need {:.2} \
             GiB, KV budget {:.2} GiB (utilization cap {:.2} GiB, free-memory cap {}{}), \
             allocator limit {:.2} GiB",
            gib(self.inputs.active_after_load_bytes),
            gib(self.inputs.activation_peak_bytes),
            gib(self.inputs.cache_limit_bytes),
            gib(self.inputs.kv_need_bytes),
            gib(self.kv_budget_bytes),
            gib(self.kv_from_utilization_bytes),
            self.kv_from_free_bytes
                .map_or_else(|| "unknown".to_string(), |b| format!("{:.2} GiB", gib(b))),
            self.inputs
                .kv_budget_cap_bytes
                .map_or_else(String::new, |cap| format!(
                    ", capped by --kv-cache-budget at {:.2} GiB",
                    gib(cap)
                )),
            gib(self.memory_limit_bytes),
        )
    }
}

/// Run one profile prefill of `tokens` tokens and return the peak MLX memory
/// it needed above what was active before it, minus what stays alive after
/// it (the profile's own KV and logits): the transient activation peak.
///
/// Runs on throwaway caches from [`LanguageModel::make_caches`] and a fresh
/// runtime state, both released afterwards, and clears the buffer cache so
/// nothing the profile allocated stays resident. The scheduler's paged pool
/// does not exist yet, so none of its slabs are counted as activation.
///
/// Under a precision selection the workspace depends on the phase, so each
/// phase of another precision is profiled and the largest peak counts.
pub fn profile_activation_peak<M: LanguageModel + ?Sized>(model: &M, tokens: usize) -> u64 {
    mlxcel_core::fp4_runtime::distinct_prefill_phases()
        .iter()
        .map(|&phase| {
            let _phase = mlxcel_core::fp4_runtime::enter(phase);
            profile_prefill(model, tokens)
        })
        .max()
        .unwrap_or(0)
}

fn profile_prefill<M: LanguageModel + ?Sized>(model: &M, tokens: usize) -> u64 {
    let tokens = tokens.max(1);
    let baseline = mlxcel_core::memory::active_memory();
    mlxcel_core::memory::reset_peak_memory();
    model.reset_runtime_state();
    let retained = {
        let ids: Vec<i32> = vec![0; tokens];
        let input = mlxcel_core::from_slice_i32(&ids, &[1, tokens as i32]);
        let mut caches = model.make_caches();
        let logits = model.forward_last_logits(&input, &mut caches, None, tokens - 1);
        mlxcel_core::eval(&logits);
        // What is still alive here is the profile's own KV (the throwaway
        // caches, or the model's fallback state) and the last-row logits:
        // KV the plan already counts per layer, not transient activation.
        mlxcel_core::memory::active_memory().saturating_sub(baseline)
    };
    let peak = mlxcel_core::memory::peak_memory();
    model.reset_runtime_state();
    mlxcel_core::memory::clear_cache();
    peak.saturating_sub(baseline).saturating_sub(retained)
}

#[cfg(test)]
#[path = "memory_plan_tests.rs"]
mod tests;

/// What the worker needs to plan, gathered from its configuration.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WorkerPlanRequest<'a> {
    pub model_path: &'a std::path::Path,
    pub geometry: &'a [mlxcel_core::cache::PagedLayerGeometry],
    pub block_size: usize,
    pub batch: u64,
    pub per_slot_ctx: u64,
    pub retained_rows: usize,
    /// The longest prefill piece one sequence writes in a step.
    pub prefill_piece: usize,
    /// Rows a sliding layer needs beyond each sequence's window and piece:
    /// blocks live sequences pin for prompt-cache donation, and what one
    /// padded-cohort prefill step writes before the window trims it.
    pub sliding_extra_rows: usize,
    pub profile_tokens: usize,
    /// The pool stores FP8 E4M3, one byte per element (issue #3666). Layers
    /// outside the pool keep f16 whatever this says.
    pub pool_one_byte: bool,
    /// An explicit `--kv-cache-budget BYTES`; `None` under `auto` (#4313).
    pub kv_cache_budget_bytes: Option<u64>,
}

/// Run the startup plan on the worker thread: profile, read memory, compute,
/// and install the buffer-cache bound and allocator limit. Returns the plan,
/// or the startup error when the slabs do not fit.
pub(crate) fn plan_worker_memory<M: LanguageModel + ?Sized>(
    model: &M,
    request: WorkerPlanRequest<'_>,
) -> Result<MemoryPlan, String> {
    use crate::memory_estimate as est;
    let num_layers = request.geometry.len();
    let slabs = est::planned_layer_slab_blocks(
        request.geometry,
        request.block_size,
        request.batch,
        request.per_slot_ctx,
        request.retained_rows,
        request.prefill_piece,
        request.sliding_extra_rows,
    );
    let dense_bytes =
        est::dense_layer_kv_bytes(request.geometry, request.batch, request.per_slot_ctx, false);
    let kv_need_bytes = est::paged_slab_bytes(
        request.geometry,
        &slabs,
        request.block_size,
        request.pool_one_byte,
    )
    .saturating_add(dense_bytes);
    let workspace_bytes =
        est::paged_v2_workspace_reserve_bytes(request.model_path, num_layers, request.batch);

    // Weights (and anything else the load left resident) before the profile.
    mlxcel_core::memory::clear_cache();
    let active_after_load_bytes = mlxcel_core::memory::active_memory();
    let activation_peak_bytes = profile_activation_peak(model, request.profile_tokens);

    let cache_override = crate::execution::runtime::cache_limit_env_override();
    let cache_limit_bytes = match cache_override {
        Some(explicit) => explicit.unwrap_or(0),
        None => derived_cache_limit_bytes(activation_peak_bytes),
    };

    let total_bytes = mlxcel_core::memory::device_total_memory();
    let device_free = mlxcel_core::memory::device_free_memory();
    let unified = is_unified_memory_cuda_device(mlxcel_core::gpu_compute_capability(0));
    // On a unified-memory device the driver's free figure is free system RAM,
    // which leaves out reclaimable page cache (a 31 GB checkpoint just read
    // from disk sits there), so take the kernel's MemAvailable when larger.
    let os_available = if unified {
        crate::memory_estimate::linux_mem_available_bytes()
    } else {
        None
    };
    let free_bytes = os_available.map_or(device_free, |avail| avail.max(device_free));
    tracing::info!(
        total_bytes,
        device_free_bytes = device_free,
        os_available_bytes = os_available.unwrap_or(0),
        unified,
        "startup memory plan: device memory read"
    );

    let mut plan = compute_memory_plan(MemoryPlanInputs {
        total_bytes,
        free_bytes,
        utilization: gpu_memory_utilization(),
        active_after_load_bytes,
        activation_peak_bytes,
        workspace_bytes,
        cache_limit_bytes,
        kv_need_bytes,
        kv_budget_cap_bytes: request
            .kv_cache_budget_bytes
            .map(|bytes| explicit_kv_budget_cap_bytes(bytes, workspace_bytes, dense_bytes)),
        unified_memory: unified,
    })?;
    plan.dense_kv_bytes = dense_bytes;
    if cache_override.is_none() {
        mlxcel_core::memory::set_cache_limit(cache_limit_bytes);
    }
    let limit = allocator_limit_bytes(
        plan.memory_limit_bytes,
        crate::execution::runtime::memory_limit_env_override(),
    );
    if limit < plan.memory_limit_bytes {
        tracing::info!(
            memory_limit_bytes = limit,
            planned_bytes = plan.memory_limit_bytes,
            "startup memory plan: keeping the lower MLXCEL_MEMORY_LIMIT as the allocator limit"
        );
    }
    mlxcel_core::memory::set_memory_limit(limit);
    Ok(plan)
}
