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

//! Counters of the ROCm command encoders (issue #4256).
//!
//! On ROCm each MLX stream runs on a command encoder, which owns a HIP stream
//! and an OS thread. MLX makes a new stream for every thread that evaluates,
//! so the overlay retires the encoders of a thread that exits and gives them
//! to the next streams. These counters say how many encoders a process has
//! made, how many it holds, and how many of those are free for reuse.

/// A snapshot of the encoder counters, process-wide since start and summed
/// over devices. All zero on every backend other than ROCm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EncoderStats {
    /// Encoders constructed, each with a new HIP stream and worker thread.
    pub created: u64,
    /// Encoders destroyed, which only `clear_streams` does.
    pub destroyed: u64,
    /// Times a retired encoder was given to another stream.
    pub reused: u64,
    /// Encoders whose thread has exited and that no thread is using.
    pub idle: u64,
}

impl EncoderStats {
    /// Encoders, and so HIP streams, held now (idle ones included).
    pub fn live(&self) -> u64 {
        self.created.saturating_sub(self.destroyed)
    }
}

/// Reads the counters. Takes each device's encoder lock briefly to count the
/// idle ones, so it is for tests and diagnostics, not a per-token path.
pub fn encoder_stats() -> EncoderStats {
    let raw = crate::ffi::rocm_encoder_stats();
    let at = |i: usize| raw.get(i).copied().unwrap_or(0);
    EncoderStats {
        created: at(0),
        destroyed: at(1),
        reused: at(2),
        idle: at(3),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{GpuBackendKind, gpu_backend_kind};

    #[test]
    fn stats_are_zero_off_rocm() {
        if gpu_backend_kind() == GpuBackendKind::Rocm {
            eprintln!("skipping: ROCm counts real encoders");
            return;
        }
        assert_eq!(encoder_stats(), EncoderStats::default());
    }

    #[test]
    fn live_is_created_minus_destroyed() {
        let stats = EncoderStats {
            created: 5,
            destroyed: 2,
            ..EncoderStats::default()
        };
        assert_eq!(stats.live(), 3);
    }
}
