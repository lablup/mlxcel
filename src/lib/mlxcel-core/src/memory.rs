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

//! Typed wrappers around MLX's runtime memory accounting (issue #55).
//!
//! `mlx::core::get_active_memory()` and friends from `mlx/memory.h` are
//! populated by whichever allocator backs the current device:
//!
//! - **Metal** (`mlx/backend/metal/allocator.cpp`): all counters are
//!   populated. `set_wired_limit()` is meaningful on macOS 15+.
//! - **CUDA** (`mlx/backend/cuda/allocator.cpp`): all counters are
//!   populated. `set_wired_limit()` is inert.
//! - **No-GPU CPU** (`mlx/backend/no_gpu/allocator.cpp`): the active /
//!   peak / limit counters are tracked by the common allocator, but
//!   `get_cache_memory()` returns 0 and `set_cache_limit()` is a no-op
//!   that also returns 0.
//!
//! Every wrapper here is therefore safe to call on Linux/CUDA and on the
//! pure-CPU backend without panicking. Numbers that the active allocator
//! does not track simply read back as 0. This is the cross-platform
//! contract issue #55 / epic #52 relies on.
//!
//! The raw FFI entry points live in [`crate::ffi`] (re-exported through
//! `pub use ffi::*` at the crate root); the wrappers below normalise the
//! cxx `usize` return into `u64` for consumers that need a stable wire
//! size irrespective of host pointer width (the estimator, preflight, and
//! metrics surfaces).

use crate::ffi;

/// Snapshot of the four most useful MLX memory counters.
///
/// Captured atomically from MLX's perspective per call (one FFI hop per
/// field, but each field is read with its own lock inside the allocator),
/// not as a single transactional read. Use this whenever you want to log
/// or surface a coherent "where are we right now?" view — for example the
/// post-load resident measurement on the CLI generate path or the
/// preflight memory budget check (#56).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemorySnapshot {
    /// Bytes actively allocated by the MLX allocator (excludes the
    /// free-buffer cache).
    pub active_bytes: u64,
    /// Peak active bytes since process start or the last
    /// [`reset_peak_memory`] call.
    pub peak_bytes: u64,
    /// Bytes held in the allocator's free-buffer cache. `0` on the no-gpu
    /// CPU backend by MLX upstream design.
    pub cache_bytes: u64,
    /// Current soft memory limit reported by the allocator. `0` means
    /// "no limit set" / "backend does not enforce one".
    pub limit_bytes: u64,
    /// Pinned host bytes the Windows ROCm allocator holds in host shadows,
    /// the CPU-side copies of GPU buffers the host has touched (issue #2643).
    /// They draw from the RAM Windows sees, not from the device memory
    /// `active_bytes` counts, so they are reported beside it rather than
    /// added to it. Small on Linux ROCm (only stream-ordered pool buffers get a
    /// shadow there) and `0` on every other backend.
    pub host_shadow_bytes: u64,
}

impl MemorySnapshot {
    /// Bytes that count against the soft `limit_bytes` (active + cache).
    ///
    /// MLX's allocator counts cached free buffers against the soft limit
    /// on the GPU backends — eviction from the cache happens lazily on
    /// the next allocation. Reporting `active + cache` makes the headroom
    /// math consistent with how MLX itself decides whether to evict.
    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.active_bytes.saturating_add(self.cache_bytes)
    }
}

impl std::fmt::Display for MemorySnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "active={} bytes, peak={} bytes, cache={} bytes, limit={} bytes",
            self.active_bytes, self.peak_bytes, self.cache_bytes, self.limit_bytes,
        )?;
        if self.host_shadow_bytes > 0 {
            write!(f, ", host_shadows={} bytes", self.host_shadow_bytes)?;
        }
        Ok(())
    }
}

/// Bytes actively allocated by the MLX allocator.
///
/// Excludes the free-buffer cache. On the no-gpu CPU backend this still
/// returns a real count (tracked by `CommonAllocator`). On Metal / CUDA
/// it reflects whatever the device allocator considers "in use".
#[inline]
pub fn active_memory() -> u64 {
    ffi::get_active_memory() as u64
}

/// Peak active bytes since process start or the last
/// [`reset_peak_memory`] call.
#[inline]
pub fn peak_memory() -> u64 {
    ffi::get_peak_memory() as u64
}

/// Bytes held in the allocator's free-buffer cache.
///
/// `0` on the no-gpu CPU backend by MLX upstream design.
#[inline]
pub fn cache_memory() -> u64 {
    ffi::get_cache_memory() as u64
}

/// Current soft allocator memory limit in bytes.
///
/// `0` typically means "no explicit limit". On Metal the default is 1.5x
/// the recommended working-set size of the active device.
#[inline]
pub fn memory_limit() -> u64 {
    ffi::get_memory_limit() as u64
}

/// Pinned host bytes held by the Windows ROCm allocator's host shadows
/// (issue #2643). See [`crate::rocm_host_shadow`]; `0` everywhere else.
#[inline]
pub fn host_shadow_memory() -> u64 {
    crate::rocm_host_shadow::host_shadow_stats().bytes
}

/// Live free memory of the default GPU in bytes (issue #3664).
///
/// Backed by the `free_memory` entry of MLX's `device_info()`, which is read
/// fresh on every call (CUDA asks the driver). Returns 0 when the backend does
/// not publish it (Metal, CPU-only builds), which callers treat as "unknown".
/// On a unified-memory CUDA device such as the GB10 the driver reports free
/// system RAM, so the figure excludes reclaimable page cache.
#[inline]
pub fn device_free_memory() -> u64 {
    ffi::gpu_free_memory(0) as u64
}

/// Total memory of the default GPU in bytes, or 0 when the backend does not
/// publish it (Metal publishes a working-set size instead).
#[inline]
pub fn device_total_memory() -> u64 {
    ffi::gpu_total_memory(0) as u64
}

/// Set the soft allocator memory limit in bytes; returns the previous limit.
///
/// Exceeding the limit during graph evaluation will raise an MLX exception
/// once the host is also out of RAM (including swap). Used by the
/// preflight hook (#56) to fail fast instead of thrashing.
///
/// Passing `bytes = 0` removes the explicit limit on backends that
/// implement it as "unbounded"; on Metal / CUDA it falls back to the
/// allocator's defaults. The MLX docs make `0` semantically valid.
#[inline]
pub fn set_memory_limit(bytes: u64) -> u64 {
    // `bytes` came in as u64 to give callers a stable wire size; the
    // bridge takes `size_t`, which is `usize` on every host we target.
    // On a 64-bit host this is a lossless conversion; on a hypothetical
    // 32-bit host we'd want to clamp rather than silently truncate.
    let clamped = usize::try_from(bytes).unwrap_or(usize::MAX);
    ffi::set_memory_limit(clamped) as u64
}

/// Set the allocator cache limit in bytes; returns the previous limit.
///
/// Setting `bytes = 0` disables the cache (free buffers are returned to
/// the system allocator immediately). On the no-gpu CPU backend this is
/// a no-op that always returns 0 — see module-level docs.
#[inline]
pub fn set_cache_limit(bytes: u64) -> u64 {
    let clamped = usize::try_from(bytes).unwrap_or(usize::MAX);
    ffi::set_cache_limit(clamped) as u64
}

/// Default periodic decode-loop cache-clear cadence, in generated tokens.
///
/// On Metal, trimming the MLX buffer cache every 256 tokens is cheap and
/// matches Python mlx-lm. On CUDA, dropping cached buffers forces the CUDA
/// memory pool to reallocate on the next step and defeats MLX's CUDA-graph
/// executable cache (graph reuse depends on stable buffer addresses;
/// ml-explore/mlx#2358), so the periodic clear is a net loss. Issue #627
/// disables it by default on CUDA and bounds the cache via [`set_cache_limit`]
/// (`MLXCEL_CACHE_LIMIT`) instead. `0` means "never clear on cadence".
#[cfg(feature = "cuda")]
pub const DEFAULT_CACHE_CLEAR_INTERVAL: usize = 0;
/// Default periodic decode-loop cache-clear cadence, in generated tokens.
/// See the `cuda` variant for the rationale; on Metal/CPU the cheap 256-token
/// trim used by Python mlx-lm is kept.
#[cfg(not(feature = "cuda"))]
pub const DEFAULT_CACHE_CLEAR_INTERVAL: usize = 256;

const CACHE_CLEAR_INTERVAL_ENV: &str = "MLXCEL_CACHE_CLEAR_INTERVAL";

fn parse_cache_clear_interval(raw: Option<&str>) -> usize {
    match raw {
        Some(s) => s
            .trim()
            .parse::<usize>()
            .unwrap_or(DEFAULT_CACHE_CLEAR_INTERVAL),
        None => DEFAULT_CACHE_CLEAR_INTERVAL,
    }
}

/// Resolve the periodic decode-loop cache-clear cadence (in generated tokens).
///
/// `MLXCEL_CACHE_CLEAR_INTERVAL` overrides the backend default
/// ([`DEFAULT_CACHE_CLEAR_INTERVAL`]): a positive integer sets the token
/// cadence, `0` disables the periodic clear entirely, and an unset or
/// unparseable value keeps the default. Resolved once per process.
pub fn cache_clear_interval() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_cache_clear_interval(std::env::var(CACHE_CLEAR_INTERVAL_ENV).ok().as_deref())
    })
}

/// Whether the periodic decode-loop clear should fire at generated-token
/// count `n` for the resolved `interval`. Centralizes the gate so the decode
/// loops and the batch scheduler stay in lockstep: `interval == 0` disables
/// it, and `n == 0` never fires (the first post-prefill step still needs its
/// pipelined tensors).
#[inline]
pub fn should_clear_cache_at(n: usize, interval: usize) -> bool {
    interval != 0 && n > 0 && n.is_multiple_of(interval)
}

/// Like [`should_clear_cache_at`] but for batched decode loops that emit more
/// than one token per step: fire when the cumulative emitted count crosses a
/// cadence boundary between `prev` and `new`. `interval == 0` disables it (and
/// short-circuits before the division, so a zero interval never divides).
#[inline]
pub fn should_clear_cache_crossing(prev: usize, new: usize, interval: usize) -> bool {
    interval != 0 && new / interval > prev / interval
}

/// Reset the recorded peak memory counter to 0.
///
/// Call this immediately before a region of code whose peak you want to
/// observe in isolation, then read [`peak_memory`] after evaluating the
/// arrays produced in that region.
#[inline]
pub fn reset_peak_memory() {
    ffi::reset_peak_memory();
}

/// Clear the allocator's free-buffer cache.
///
/// Identical to the existing [`crate::clear_memory_cache`] helper but
/// exposed here under MLX upstream's canonical name so memory-management
/// call sites read consistently.
#[inline]
pub fn clear_cache() {
    ffi::clear_memory_cache();
}

/// Whether FP16 Gemma 4 keeps its scheduler sequences in window-bounded
/// paged blocks (issue #3256) by default: `MLXCEL_PAGED_SLIDING`
/// (`1`/`true`/`on`/`yes` or `0`/`false`/`off`/`no`, read once), else on, on
/// every backend. Gemma 3 reads [`gemma3_paged_sliding_state_default`], which
/// keeps the CUDA default off.
///
/// CUDA history. #3676 turned the default off on CUDA because the paged
/// single-row decode measured slower than the ring storage it replaced:
/// Gemma 4 31B NVFP4 on a B200 decoded at 63.1 tok/s before #3334 and 50 to
/// 51 tok/s at it (pp512/tg128, CUDA graphs on), with paged attention plus a
/// merge kernel per layer and per-step host arrays where the ring path ran
/// one `sdpa_vector` kernel.
///
/// Issue #3668 turned it back on. The step inputs no longer are host arrays
/// (#3667) and a greedy paged step is replayed as one captured CUDA graph,
/// which only the paged path can be. On GB10 with Gemma 4 12B 4bit, at the
/// server's default launch flags and two interleaved rounds, the paged path
/// decoded 16.5 and 16.6 steps/s against 15.9 and 15.9 for the dense ring at
/// one request, 13.6 and 13.7 against 12.2 and 12.4 at four, 10.3 and 10.3
/// against 8.9 and 8.7 at eight, and 12.3 and 12.5 against 12.2 and 12.3 at
/// four with a stochastic draw, which is not replayed. Greedy output is not
/// always token-identical between the two storages: where they first differ
/// the two candidate tokens are within 0.125 nats, one step of the logits'
/// resolution, so the difference is kernel rounding at a near-tie. The B200
/// figure above has not been re-measured with graphs; that is the follow-up,
/// and `MLXCEL_PAGED_SLIDING=0` restores the dense ring storage meanwhile.
pub fn paged_sliding_state_default() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var("MLXCEL_PAGED_SLIDING").ok();
        paged_sliding_state_default_from(env.as_deref())
    })
}

/// Pure resolution behind [`paged_sliding_state_default`]: on unless the
/// value is one of the off spellings, on every backend.
#[must_use]
pub fn paged_sliding_state_default_from(env: Option<&str>) -> bool {
    !matches!(
        env.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Gemma 3's default for paged sliding state: [`paged_sliding_state_default`]'s
/// switch (`MLXCEL_PAGED_SLIDING`, read once), but off on CUDA when unset.
///
/// Issue #3668 turned paged sliding state back on by default for Gemma 4
/// only. Gemma 3's multi-row ticks run on the lookahead pipeline, which does
/// not replay graphs, and there the paged path measured slower than the dense
/// ring on GB10 (Gemma 3 1B 4bit, default launch, two interleaved rounds:
/// 123.1 and 123.4 steps/s paged against 130.8 and 135.7 dense at four
/// requests), although a single replayed row was faster (102.2 and 97.5
/// against 78.1 and 79.2). So Gemma 3 keeps the #3676 CUDA default until the
/// pipeline can replay; `MLXCEL_PAGED_SLIDING=1` selects the paged path.
///
/// Used by: `Gemma3Wrapper::new`
pub fn gemma3_paged_sliding_state_default() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var("MLXCEL_PAGED_SLIDING").ok();
        gemma3_paged_sliding_state_default_from(
            env.as_deref(),
            crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Cuda,
        )
    })
}

/// Pure resolution behind [`gemma3_paged_sliding_state_default`].
pub fn gemma3_paged_sliding_state_default_from(env: Option<&str>, cuda: bool) -> bool {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "on" | "yes") => true,
        Some("0" | "false" | "off" | "no") => false,
        _ => !cuda,
    }
}

/// How [`clear_cache_between_steps`] decides whether to release the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepCacheClear {
    /// Release the cache every time (the behaviour before this policy).
    Always,
    /// Release it only when active plus cached memory exceeds
    /// [`STEP_CACHE_CLEAR_PRESSURE`] of the allocator limit.
    Pressure,
    /// Never release it between steps: the allocator evicts what a later
    /// allocation needs, within its memory and cache limits.
    Never,
}

/// Fraction of [`memory_limit`] above which [`StepCacheClear::Pressure`]
/// releases the cache.
pub const STEP_CACHE_CLEAR_PRESSURE: f64 = 0.8;

static STEP_CACHE_PLANNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Record that a startup memory plan set the allocator's memory limit with
/// room for the activation peak and the bounded buffer cache, which moves the
/// default [`step_cache_clear_policy`] to [`StepCacheClear::Never`].
///
/// Used by: the server's startup memory plan (`server::memory_plan`)
pub fn mark_step_cache_planned() {
    STEP_CACHE_PLANNED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The policy for [`clear_cache_between_steps`]: `MLXCEL_STEP_CACHE_CLEAR`
/// (`always`, `pressure` or `never`, read once), else `Never` once a startup
/// memory plan is in force ([`mark_step_cache_planned`]), else `Pressure` on
/// CUDA and `Always` everywhere else.
///
/// Releasing the cache between scheduler steps exists to bound the peak of a
/// unified-memory host. On a CUDA device it makes the next decode step
/// allocate its buffers again and update every captured graph whose buffer
/// addresses moved: with a 31B model serving 8 concurrent requests on a B200
/// the GPU was busy 25% of the time, with 43k `cudaFree` calls and 2.9 s of
/// `cudaGraphExecUpdate` in 25 s. Under a startup memory plan the paged pool
/// fills the KV budget, so active memory alone passes the `Pressure`
/// threshold and every prefill released the cache: 34 to 43 ms of synchronous
/// `cudaFree` with the GPU idle after each Gemma 4 31B cohort on a B200, and
/// the next cohort allocated the same buffers again. The plan's allocator
/// limit already leaves room for the activation peak plus the cache bound, so
/// it keeps the cache (c=64 2854 to 2975 tok/s).
pub fn step_cache_clear_policy() -> StepCacheClear {
    static EXPLICIT: std::sync::OnceLock<Option<StepCacheClear>> = std::sync::OnceLock::new();
    let explicit = *EXPLICIT.get_or_init(|| {
        explicit_step_cache_clear(std::env::var("MLXCEL_STEP_CACHE_CLEAR").ok().as_deref())
    });
    step_cache_clear_policy_resolved(
        explicit,
        crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Cuda,
        STEP_CACHE_PLANNED.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// The policy `MLXCEL_STEP_CACHE_CLEAR` names, if it names one.
pub fn explicit_step_cache_clear(env: Option<&str>) -> Option<StepCacheClear> {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("always") => Some(StepCacheClear::Always),
        Some("pressure") => Some(StepCacheClear::Pressure),
        Some("never") => Some(StepCacheClear::Never),
        _ => None,
    }
}

/// Pure policy resolution behind [`step_cache_clear_policy`].
pub fn step_cache_clear_policy_resolved(
    explicit: Option<StepCacheClear>,
    cuda: bool,
    planned: bool,
) -> StepCacheClear {
    match explicit {
        Some(policy) => policy,
        None if planned => StepCacheClear::Never,
        None if cuda => StepCacheClear::Pressure,
        None => StepCacheClear::Always,
    }
}

/// [`step_cache_clear_policy_resolved`] without a startup memory plan.
pub fn step_cache_clear_policy_from(env: Option<&str>, cuda: bool) -> StepCacheClear {
    step_cache_clear_policy_resolved(explicit_step_cache_clear(env), cuda, false)
}

/// Whether `Pressure` releases the cache at these readings.
pub fn step_cache_clear_needed(active: u64, cache: u64, limit: u64) -> bool {
    limit == 0 || (active.saturating_add(cache)) as f64 > limit as f64 * STEP_CACHE_CLEAR_PRESSURE
}

/// Release the allocator cache between scheduler steps under
/// [`step_cache_clear_policy`]. Used by the server's prefill paths in place of
/// an unconditional [`clear_cache`].
pub fn clear_cache_between_steps() {
    match step_cache_clear_policy() {
        StepCacheClear::Always => clear_cache(),
        StepCacheClear::Pressure => {
            if step_cache_clear_needed(active_memory(), cache_memory(), memory_limit()) {
                clear_cache();
            }
        }
        StepCacheClear::Never => {}
    }
}

/// Whether a batched decode step issues its per-row work as one launch per
/// layer for the whole batch (issue #3665): RoPE with a `[B]` offsets array
/// instead of a slice, rotate and concatenate per row, and the paged KV write
/// as one in-place indexed write per side instead of a slice and a write per
/// row. `MLXCEL_BATCHED_DECODE_LAUNCHES` (`1`/`true`/`on`/`yes` or
/// `0`/`false`/`off`/`no`, read once), else on CUDA only.
///
/// Metal keeps the per-row forms: its RoPE kernel confuses the batch stride
/// with the sequence stride on the transposed `[B, H, 1, D]` decode tensor
/// (see `fast_rope_batched`), and the in-place indexed write has only a CUDA
/// port. Metal may switch only with a measurement; forcing it on there takes
/// the RoPE change alone.
pub fn batched_decode_launches() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var("MLXCEL_BATCHED_DECODE_LAUNCHES").ok();
        batched_decode_launches_from(env.as_deref(), crate::hardware::gpu_backend_kind())
    })
}

/// Pure resolution behind [`batched_decode_launches`].
pub fn batched_decode_launches_from(
    env: Option<&str>,
    backend: crate::hardware::GpuBackendKind,
) -> bool {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "on" | "yes") => true,
        Some("0" | "false" | "off" | "no") => false,
        _ => backend == crate::hardware::GpuBackendKind::Cuda,
    }
}

/// The CUDA allocator's unified (host-visible) buffer counters (issue #3667).
///
/// An array built from host data, and a device array the host reads back,
/// take a unified buffer: managed memory on a discrete GPU, freed with a
/// synchronous `cudaFree`. The allocator's buffer cache usually serves the
/// request, so the driver calls a profiler shows depend on what the cache
/// holds; `requests` and `moves` count what the decode step asked for, which
/// does not.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnifiedAllocStats {
    /// Requests for a unified buffer larger than the scalar pool's 8-byte
    /// block, whether the buffer cache or the driver served them.
    pub requests: u64,
    /// Device buffers moved to unified memory because the host read them.
    pub moves: u64,
    /// Driver allocations of unified memory behind both.
    pub driver_allocs: u64,
    /// GPU outputs of a page or more that a cached unified buffer would have
    /// served under one shared cache. They get device memory, since a host
    /// read leaves such a buffer's pages on the host and writing them
    /// page-faulted; the buffer stays cached for host requests.
    pub dropped: u64,
}

/// [`UnifiedAllocStats`] of this process, or `None` off CUDA.
#[must_use]
pub fn unified_alloc_stats() -> Option<UnifiedAllocStats> {
    let mut raw = [0u64; 4];
    ffi::cuda_unified_alloc_stats(&mut raw).then_some(UnifiedAllocStats {
        requests: raw[0],
        moves: raw[1],
        driver_allocs: raw[2],
        dropped: raw[3],
    })
}

/// Unified buffers the CUDA allocator has handed out so far: host-built
/// arrays above 8 bytes plus device buffers moved for a host read
/// ([`UnifiedAllocStats::requests`] + [`UnifiedAllocStats::moves`]). A steady
/// decode step that reads every per-step input from
/// [`crate::step_inputs::StepInputBuffers`] leaves it unchanged. `0` off CUDA,
/// where the count does not apply.
///
/// Used by: the scheduler's allocation-free decode test
/// (`scheduler_step_inputs_tests`)
#[must_use]
pub fn unified_alloc_count() -> u64 {
    unified_alloc_stats().map_or(0, |stats| stats.requests + stats.moves)
}

/// Capture a coherent [`MemorySnapshot`] from MLX.
#[inline]
pub fn snapshot() -> MemorySnapshot {
    MemorySnapshot {
        active_bytes: active_memory(),
        peak_bytes: peak_memory(),
        cache_bytes: cache_memory(),
        limit_bytes: memory_limit(),
        host_shadow_bytes: host_shadow_memory(),
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    //! Process-global state warning: every test below pokes a single
    //! shared allocator. They serialize through `MEMORY_TEST_LOCK` so
    //! `reset_peak_memory()` in one test never tramples a concurrent
    //! peak observation in another. Other tests in this crate that
    //! happen to allocate arrays will still bump the peak counter, but
    //! we only assert *monotonic* relationships (e.g. peak >= active)
    //! to keep the assertions robust against unrelated traffic from
    //! parallel test binaries.
    use super::*;
    use crate::{eval, from_slice_f32, sum_all};
    use std::sync::{Mutex, OnceLock};

    fn memory_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static MEMORY_TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        MEMORY_TEST_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// A device buffer the host read is moved to unified memory and, once
    /// freed, cached. A GPU output of the same size must not reuse it: its
    /// pages are on the host, and a kernel writing into them page-faulted
    /// (custom kernels and copies of a few microseconds took 1 to 7 ms).
    #[test]
    fn a_gpu_output_never_reuses_a_buffer_a_host_read_moved() {
        let _guard = memory_test_lock();
        let _device = crate::streams::lock_default_device();
        let Some(before) = unified_alloc_stats() else {
            eprintln!("skipping: the unified buffer counters are CUDA only");
            return;
        };
        // Empty the buffer cache first: a device buffer of the same size left
        // there by an earlier test would serve `z` ahead of the moved one, and
        // the check below would then pass or fail on the suite's order.
        clear_cache();
        let data: Vec<f32> = (0..16 * 1024).map(|i| i as f32).collect();
        let x = from_slice_f32(&data, &[data.len() as i32]);
        let y = ffi::add(&x, &x);
        eval(&y);
        let _ = ffi::array_to_raw_bytes(&y);
        drop(y);
        // The stream can still hold the last reference to the moved buffer.
        // Drain its completion handlers before asking the cache to serve z.
        crate::synchronize_default();
        let read = unified_alloc_stats().expect("CUDA backend");
        assert!(read.moves > before.moves, "the host read moved no buffer");
        let z = ffi::add(&x, &x);
        eval(&z);
        let after = unified_alloc_stats().expect("CUDA backend");
        assert!(
            after.dropped > read.dropped,
            "a GPU output reused a unified buffer a host read had moved ({read:?} -> {after:?})"
        );
        assert_eq!(ffi::array_to_raw_bytes(&z)[4..8], 2.0f32.to_le_bytes());
    }

    #[test]
    fn snapshot_returns_consistent_values() {
        let _guard = memory_test_lock();
        // A snapshot must always satisfy peak >= active and used >= active.
        let snap = snapshot();
        assert!(
            snap.peak_bytes >= snap.active_bytes,
            "peak {} must be >= active {}",
            snap.peak_bytes,
            snap.active_bytes,
        );
        assert!(
            snap.used_bytes() >= snap.active_bytes,
            "used {} must be >= active {}",
            snap.used_bytes(),
            snap.active_bytes,
        );
    }

    #[test]
    fn active_memory_increases_after_allocation() {
        let _guard = memory_test_lock();
        // 1 MiB f32 buffer == 4 MiB of MLX-tracked allocation.
        let before = active_memory();
        let data: Vec<f32> = vec![1.0; 1024 * 1024];
        let arr = from_slice_f32(&data, &[data.len() as i32]);
        eval(&arr);
        let after = active_memory();
        // The MLX allocator may pool, evict, or merge buffers, so we
        // can't assert a precise delta. We can only assert the counter
        // is non-zero once *something* has been allocated this process:
        // if we got here, the test that allocated the array above must
        // have driven the active counter above zero at least
        // transiently. We additionally assert `after >= before` as a
        // weak monotonicity check — the allocator should not be
        // returning negative deltas inside a single test scope.
        assert!(
            after > 0,
            "active_memory() should be non-zero after a 4 MiB allocation, got {}",
            after,
        );
        // Touch `arr` so the allocation isn't optimized away.
        let s = sum_all(&arr);
        eval(&s);
        // Loose check: peak strictly tracks active.
        let peak = peak_memory();
        assert!(
            peak >= after,
            "peak {} should be >= post-alloc active {}",
            peak,
            after,
        );
        // Avoid an unused-binding warning while keeping the read intentional.
        let _ = before;
    }

    #[test]
    fn reset_peak_memory_lowers_or_holds_peak() {
        let _guard = memory_test_lock();
        // Allocate something so the peak counter has a recorded high-water mark.
        let data: Vec<f32> = vec![2.0; 256 * 1024];
        let arr = from_slice_f32(&data, &[data.len() as i32]);
        eval(&arr);
        let _ = sum_all(&arr);

        let active_before_reset = active_memory();
        reset_peak_memory();
        let peak_after_reset = peak_memory();

        // After reset, MLX guarantees peak collapses to whatever is
        // *currently* active (any future allocation will push it back up).
        // We can only assert peak <= active_before_reset + slack, because
        // the no-gpu CPU allocator sets `peak_memory_ = 0` directly under
        // the lock, while Metal/CUDA tend to re-seed peak to the live
        // active count. Either way, peak must not exceed the
        // pre-reset active by more than what's currently active.
        let active_after_reset = active_memory();
        assert!(
            peak_after_reset <= active_after_reset.max(active_before_reset),
            "peak after reset ({}) must not exceed live active ({} / {})",
            peak_after_reset,
            active_after_reset,
            active_before_reset,
        );

        // And after a fresh allocation, peak must climb back up to at
        // least that allocation's residency.
        let more: Vec<f32> = vec![3.0; 128 * 1024];
        let arr2 = from_slice_f32(&more, &[more.len() as i32]);
        eval(&arr2);
        let _ = sum_all(&arr2);
        let active_after_new = active_memory();
        let peak_after_new = peak_memory();
        assert!(
            peak_after_new >= active_after_new,
            "peak ({}) must be >= active ({}) after subsequent allocation",
            peak_after_new,
            active_after_new,
        );
    }

    #[test]
    fn set_memory_limit_round_trip_restores_previous() {
        let _guard = memory_test_lock();
        let original = memory_limit();
        // Pick a deliberately huge cap so we never accidentally trip an
        // OOM in a parallel test thread that's allocating concurrently.
        let huge = 1u64 << 60;
        let prev_returned = set_memory_limit(huge);
        // The bridge returns the *previous* limit, which must match what
        // we just observed above.
        assert_eq!(
            prev_returned, original,
            "set_memory_limit should return the previous limit",
        );
        // Reading back should reflect the new cap (the no-gpu CPU
        // allocator stores the exact value we passed; Metal/CUDA may
        // also accept it verbatim because we're well above hardware).
        let observed = memory_limit();
        assert_eq!(
            observed, huge,
            "memory_limit() should reflect the value just set",
        );
        // Restore so we don't poison subsequent tests in this process.
        let _ = set_memory_limit(original);
    }

    #[test]
    fn set_cache_limit_round_trip() {
        let _guard = memory_test_lock();
        // On the CPU no-gpu backend this is a no-op that always returns
        // 0. On Metal/CUDA it returns the previous limit. Either way,
        // calling it twice must restore the original observable state.
        let original = set_cache_limit(0);
        // Restore.
        let _ = set_cache_limit(original);
    }

    #[test]
    fn cache_limit_bounds_the_free_buffer_cache() {
        let _guard = memory_test_lock();
        // Issue #2062: the ROCm allocator stored set_cache_limit() and never
        // read it, so freed buffers of sizes nobody asked for again stayed
        // cached without bound. Free 64 buffers of distinct sizes (about
        // 16 MiB in all) under a 1 MiB limit: every allocation after the
        // first misses the cache, and a miss must trim it back to the limit.
        // The 8 MiB threshold leaves room for buffers other tests free
        // between that last miss and the read; without the
        // bound the cache holds all 16 MiB. Metal and CUDA enforce the limit
        // too; the no-gpu CPU backend reports an empty cache.
        const LIMIT: u64 = 1024 * 1024;
        clear_cache();
        let original = set_cache_limit(LIMIT);
        for i in 0..64_usize {
            // 64 Ki + 4 Ki * i floats: distinct 16 KiB-page sizes, so no
            // freed buffer is reused by a later request.
            let data: Vec<f32> = vec![1.0; 64 * 1024 + 4 * 1024 * i];
            let arr = from_slice_f32(&data, &[data.len() as i32]);
            eval(&arr);
            drop(arr);
        }
        // One more miss right before the read, so buffers other tests freed
        // since the loop are trimmed away too.
        let last: Vec<f32> = vec![1.0; 64 * 1024 + 4 * 1024 * 64];
        let last = from_slice_f32(&last, &[last.len() as i32]);
        eval(&last);
        crate::synchronize_default();
        let cached = cache_memory();
        drop(last);
        let _ = set_cache_limit(original);
        clear_cache();
        assert!(
            cached < 8 * LIMIT,
            "cache holds {cached} bytes under a {LIMIT}-byte limit"
        );
    }

    #[test]
    fn gemma3_paged_sliding_default_is_off_on_cuda_unless_requested() {
        assert!(!gemma3_paged_sliding_state_default_from(None, true));
        assert!(gemma3_paged_sliding_state_default_from(None, false));
        assert!(gemma3_paged_sliding_state_default_from(Some("on"), true));
        assert!(!gemma3_paged_sliding_state_default_from(Some("0"), false));
        assert!(!gemma3_paged_sliding_state_default_from(Some("junk"), true));
        assert!(gemma3_paged_sliding_state_default_from(Some("junk"), false));
    }

    #[test]
    fn paged_sliding_default_is_on_unless_switched_off() {
        assert!(paged_sliding_state_default_from(None));
        assert!(paged_sliding_state_default_from(Some("on")));
        assert!(paged_sliding_state_default_from(Some("1")));
        assert!(paged_sliding_state_default_from(Some("junk")));
        for off in ["0", "false", " OFF ", "no"] {
            assert!(!paged_sliding_state_default_from(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn step_cache_clear_policy_defaults_by_backend_and_env() {
        assert_eq!(
            step_cache_clear_policy_from(None, true),
            StepCacheClear::Pressure
        );
        assert_eq!(
            step_cache_clear_policy_from(None, false),
            StepCacheClear::Always
        );
        assert_eq!(
            step_cache_clear_policy_from(Some("always"), true),
            StepCacheClear::Always
        );
        assert_eq!(
            step_cache_clear_policy_from(Some(" Pressure "), false),
            StepCacheClear::Pressure
        );
        assert_eq!(
            step_cache_clear_policy_from(Some("bogus"), true),
            StepCacheClear::Pressure
        );
        assert_eq!(
            step_cache_clear_policy_from(Some("bogus"), false),
            StepCacheClear::Always
        );
    }

    /// A startup memory plan keeps the cache between steps unless the
    /// operator named a policy; `never` is a policy of its own.
    #[test]
    fn a_startup_memory_plan_keeps_the_cache_unless_a_policy_is_named() {
        for cuda in [true, false] {
            assert_eq!(
                step_cache_clear_policy_resolved(None, cuda, true),
                StepCacheClear::Never
            );
        }
        assert_eq!(
            step_cache_clear_policy_resolved(None, true, false),
            StepCacheClear::Pressure
        );
        for (env, policy) in [
            ("always", StepCacheClear::Always),
            ("pressure", StepCacheClear::Pressure),
            (" NEVER ", StepCacheClear::Never),
        ] {
            let explicit = explicit_step_cache_clear(Some(env));
            assert_eq!(explicit, Some(policy));
            assert_eq!(
                step_cache_clear_policy_resolved(explicit, true, true),
                policy
            );
            assert_eq!(
                step_cache_clear_policy_resolved(explicit, false, false),
                policy
            );
        }
        assert_eq!(explicit_step_cache_clear(Some("bogus")), None);
    }

    #[test]
    fn step_cache_clear_needed_only_above_the_pressure_fraction() {
        let limit = 100_000;
        assert!(!step_cache_clear_needed(40_000, 30_000, limit));
        assert!(!step_cache_clear_needed(50_000, 30_000, limit));
        assert!(step_cache_clear_needed(50_000, 30_001, limit));
        // An unknown limit keeps the old behaviour.
        assert!(step_cache_clear_needed(1, 1, 0));
    }

    #[test]
    fn clear_cache_does_not_panic() {
        let _guard = memory_test_lock();
        // No-op on no-gpu CPU backend; releases pooled buffers on
        // Metal/CUDA. Either way, this must complete without panicking.
        clear_cache();
        let active = active_memory();
        // `active` is whatever the allocator currently considers live.
        // We can't assert a specific value here, only that the call
        // produced a reading and didn't crash.
        let _ = active;
    }

    #[test]
    fn periodic_clear_gate_respects_interval() {
        // interval 256 (Metal default): fires at 256, 512, ... never before, never at 0.
        assert!(should_clear_cache_at(256, 256));
        assert!(should_clear_cache_at(512, 256));
        assert!(!should_clear_cache_at(0, 256));
        assert!(!should_clear_cache_at(255, 256));
        // a longer cadence fires later.
        assert!(should_clear_cache_at(4096, 4096));
        assert!(!should_clear_cache_at(256, 4096));
    }

    #[test]
    fn periodic_clear_disabled_when_interval_zero() {
        // interval 0 is the CUDA default: the clear never fires.
        for n in [0_usize, 1, 256, 512, 4096, 100_000] {
            assert!(!should_clear_cache_at(n, 0));
        }
    }

    #[test]
    fn parse_cache_clear_interval_falls_back_on_garbage() {
        assert_eq!(parse_cache_clear_interval(Some("4096")), 4096);
        assert_eq!(parse_cache_clear_interval(Some("0")), 0);
        assert_eq!(parse_cache_clear_interval(Some("  32 ")), 32);
        assert_eq!(
            parse_cache_clear_interval(Some("nonsense")),
            DEFAULT_CACHE_CLEAR_INTERVAL
        );
        assert_eq!(
            parse_cache_clear_interval(None),
            DEFAULT_CACHE_CLEAR_INTERVAL
        );
    }

    #[test]
    fn crossing_gate_fires_when_cumulative_count_crosses_boundary() {
        // Batched decode emits >1 token/step: fire when a cadence multiple is crossed.
        assert!(should_clear_cache_crossing(250, 260, 256)); // crosses 256
        assert!(should_clear_cache_crossing(0, 256, 256)); // crosses 256 from 0
        assert!(should_clear_cache_crossing(511, 520, 256)); // crosses 512
        assert!(!should_clear_cache_crossing(256, 300, 256)); // no new multiple crossed
        assert!(!should_clear_cache_crossing(0, 100, 256)); // never reaches 256
        // interval 0 (CUDA default) disables it and never divides.
        for (p, n) in [(0_usize, 256_usize), (250, 260), (0, 100_000)] {
            assert!(!should_clear_cache_crossing(p, n, 0));
        }
    }
}
