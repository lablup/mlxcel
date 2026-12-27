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

//! The CUDA target of prefill and encoder compiles (issues #4365 and #4441).
//!
//! Without the flag `iree-compile` targets `sm_60` (Pascal), which has no
//! tensor cores, so every prefill matmul ran as scalar f32 multiply-adds: 99%
//! of the GPU time of a Gemma 4 31B prefill on a GB10. Any target from Volta
//! on makes IREE lower the f16 matmuls to `mma.sync`.

use std::sync::OnceLock;

use super::c_int;
use crate::emitter::Precision;

const FLAG: &str = "--iree-cuda-target=";

/// The compute capabilities IREE 3.14 has a target description for
/// (`getNVIDIAGPUTargetDetails` in its `KnownTargets.cpp`), oldest first. It
/// rejects any other `sm_*`, Hopper's `sm_90` included.
const IREE_TARGETS: [(u32, u32); 8] = [
    (6, 0),
    (7, 0),
    (7, 5),
    (8, 0),
    (8, 6),
    (8, 9),
    (12, 0),
    (12, 1),
];

/// The newest target IREE knows that is not newer than the device: PTX runs on
/// its own compute capability and every later one.
fn target_for(capability: (u32, u32)) -> Option<(u32, u32)> {
    IREE_TARGETS
        .into_iter()
        .rev()
        .find(|&target| target <= capability)
}

/// Compile a CUDA prefill for the GPU that runs it. `flags` stays unchanged for
/// another device, when the capability is unknown, and when it already names a
/// target (a graph that embeds `compute_80` PTX, which has tensor cores too).
pub(super) fn prefill_flags(
    device: &str,
    mut flags: Vec<String>,
    capability: impl FnOnce() -> Option<(u32, u32)>,
) -> Vec<String> {
    if device != "cuda" || flags.iter().any(|flag| flag.starts_with(FLAG)) {
        return flags;
    }
    if let Some((major, minor)) = capability().and_then(target_for) {
        flags.push(format!("{FLAG}sm_{major}{minor}"));
    }
    flags
}

/// Keep the default target for f32 graphs, including explicit f32 overrides.
/// The tensor-core optimization targets f16 and bf16 contractions.
pub(crate) fn encoder_flags(
    device: &str,
    flags: Vec<String>,
    precision: Precision,
    capability: impl FnOnce() -> Option<(u32, u32)>,
) -> Vec<String> {
    if precision == Precision::F32 {
        return flags;
    }
    prefill_flags(device, flags, capability)
}

unsafe extern "C" {
    fn xla_cuda_compute_capability(major: *mut c_int, minor: *mut c_int) -> c_int;
}

/// The compute capability of the GPU that IREE's `cuda` device opens, asked
/// once per process. `None` (with one warning) when it cannot be read.
pub(crate) fn device_capability() -> Option<(u32, u32)> {
    static CAPABILITY: OnceLock<Option<(u32, u32)>> = OnceLock::new();
    *CAPABILITY.get_or_init(|| {
        let (mut major, mut minor) = (0, 0);
        // Safety: both out pointers are valid for the call.
        let rc = unsafe { xla_cuda_compute_capability(&mut major, &mut minor) };
        let capability = (rc == 0)
            .then(|| Some((u32::try_from(major).ok()?, u32::try_from(minor).ok()?)))
            .flatten();
        if capability.is_none() {
            eprintln!(
                "mlxcel: could not read the CUDA compute capability (status {rc}); the OpenXLA \
                 prefill and encoders without an explicit target fall back to sm_60, \
                 without tensor cores"
            );
        }
        capability
    })
}

#[cfg(test)]
#[path = "iree_cuda_target_tests.rs"]
mod tests;
