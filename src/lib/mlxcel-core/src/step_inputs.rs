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

#[cfg(test)]
#[path = "step_inputs_tests.rs"]
mod tests;
