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

//! Counters of the ROCm hipBLASLt matmul handles (issue #4117) and of the
//! algorithm and pipeline caches of the same GEMM route (issue #4481).
//!
//! Every `hipblasLtMatmul` claims one of its handle's Stream-K flag regions
//! for the stream it runs on and never returns it, and a handle has 64 of
//! them (`c_syncSkStreamSlots` in the installed hipBLASLt 1.4). The overlay's
//! GEMM route therefore seats up to 64 streams on one handle and opens a new
//! handle when the current one is full, instead of one handle per stream
//! (about 34 MiB of device memory each). These counters say how many handles
//! a process has made and how many it still holds.

/// A snapshot of the handle counters, process-wide since start and summed
/// over devices. All zero on every backend other than ROCm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HandleStats {
    /// `hipblasLtCreate` calls for matmul handles that succeeded.
    pub created: u64,
    /// Matmul handles destroyed: full handles whose last stream was released.
    pub destroyed: u64,
    /// Stream seats handed out, one per stream that ran a hipBLASLt GEMM.
    pub streams_assigned: u64,
    /// Creates that failed, after which the GEMM ran on the device handle.
    pub create_failures: u64,
    /// GEMMs whose `hipblasLtMatmul` failed even after its retry. The dense
    /// matmul route reruns them on rocBLAS, so the result is still right and
    /// this counter is the only trace (a handle out of flag regions, say).
    pub matmul_failures: u64,
    /// Seats per handle in effect: 64 unless
    /// `MLX_ROCM_HIPBLASLT_STREAMS_PER_HANDLE` overrides it.
    pub streams_per_handle: u64,
}

impl HandleStats {
    /// Handles held now.
    pub fn live(&self) -> u64 {
        self.created.saturating_sub(self.destroyed)
    }
}

/// Reads the counters: six relaxed atomic loads.
pub fn handle_stats() -> HandleStats {
    let raw = crate::ffi::rocm_hipblaslt_handle_stats();
    let at = |i: usize| raw.get(i).copied().unwrap_or(0);
    HandleStats {
        created: at(0),
        destroyed: at(1),
        streams_assigned: at(2),
        create_failures: at(3),
        matmul_failures: at(4),
        streams_per_handle: at(5),
    }
}

/// A snapshot of the two caches of the hipBLASLt GEMM route (issue #4481).
/// All zero on every backend other than ROCm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    /// Times hipBLASLt was asked to choose an algorithm, one per size the
    /// process-wide algorithm cache did not hold.
    pub algo_selections: u64,
    /// Sizes the algorithm cache holds.
    pub algo_entries: u64,
    /// Sizes dropped from the algorithm cache to stay within its limit.
    pub algo_evictions: u64,
    /// The algorithm cache's limit.
    pub algo_limit: u64,
    /// Pipelines the calling thread's cache holds.
    pub pipe_entries: u64,
    /// Pipelines dropped to stay within the limit, over every thread.
    pub pipe_evictions: u64,
    /// The pipeline cache's limit per thread.
    pub pipe_limit: u64,
}

/// Reads the cache counters.
pub fn cache_stats() -> CacheStats {
    let raw = crate::ffi::rocm_hipblaslt_cache_stats();
    let at = |i: usize| raw.get(i).copied().unwrap_or(0);
    CacheStats {
        algo_selections: at(0),
        algo_entries: at(1),
        algo_evictions: at(2),
        algo_limit: at(3),
        pipe_entries: at(4),
        pipe_evictions: at(5),
        pipe_limit: at(6),
    }
}

/// What [`guarded_gemm_for_test`] fills the output and the values next to it with.
#[doc(hidden)]
pub const GEMM_OUTPUT_GUARD: u16 = 0x7a7a;

/// Test-only: the column-major product `C[m, n] = A[m, k] * B[k, n]` of raw
/// bf16 or f16 values through the production hipBLASLt route. Each buffer starts
/// (`at_start`) or ends where mapped memory does, so an access beyond that side
/// is a GPU memory fault, and has `guard` fill values on the other side
/// (NaN for the inputs). Returns `C` with its fill values, which hold
/// [`GEMM_OUTPUT_GUARD`] unless the kernel wrote there.
#[doc(hidden)]
pub fn guarded_gemm_for_test(
    (m, n, k): (i32, i32, i32),
    bf16: bool,
    a: &[u16],
    b: &[u16],
    guard: usize,
    at_start: bool,
) -> Result<Vec<u16>, String> {
    crate::ffi::rocm_hipblaslt_guarded_gemm_for_test(m, n, k, bf16, a, b, guard, at_start)
        .map_err(|e| e.to_string())
}

/// Test-only: destroys every MLX stream's command encoder
/// (`mlx::core::clear_streams()`), which on ROCm releases each stream's
/// handle seat, so a full handle with no streams left is destroyed. Later
/// ops on any stream get a new encoder. Only for a test process of its own:
/// it also clears the compile cache and the CPU streams.
///
/// # Safety
///
/// No other thread may be using MLX streams, arrays evaluated on them, or
/// command encoders while this runs: `Device::clear_encoders` destroys the
/// encoders, and another thread may hold a reference to one.
#[doc(hidden)]
pub unsafe fn clear_streams_for_test() {
    crate::ffi::clear_streams_for_test();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{GpuBackendKind, gpu_backend_kind};

    #[test]
    fn stats_are_zero_off_rocm() {
        if gpu_backend_kind() == GpuBackendKind::Rocm {
            eprintln!("skipping: ROCm counts real handles");
            return;
        }
        assert_eq!(handle_stats(), HandleStats::default());
        assert_eq!(cache_stats(), CacheStats::default());
        assert!(guarded_gemm_for_test((1, 1, 1), true, &[0], &[0], 1, true).is_err());
    }

    #[test]
    fn live_is_created_minus_destroyed() {
        let stats = HandleStats {
            created: 3,
            destroyed: 1,
            ..HandleStats::default()
        };
        assert_eq!(stats.live(), 2);
        assert_eq!(HandleStats::default().live(), 0);
    }
}
