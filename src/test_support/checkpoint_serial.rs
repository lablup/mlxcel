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

//! One lock for the decision tests that load a published checkpoint and run
//! it on the GPU.
//!
//! Two such tests on concurrent test threads (the d1-omni parity tests with
//! each other or with Laya's) abort the CUDA test binary with
//! `cudaStreamEndCapture ... failed: operation failed due to a previous
//! error during capture`; `cargo test --lib decision::d1_omni` did so on
//! every run on GB10. The decision worker runs one model on one thread, so
//! only the test harness hits it. Holding this guard for the whole test
//! serializes these tests; other GPU tests can still overlap them, so a
//! wide selection with the checkpoints present is steadiest with
//! `--test-threads=1`.
//!
//! Used by: `crate::decision::laya_parity_tests`,
//! `crate::decision::d1_omni::parity_tests` and
//! `crate::decision::nemotron_decision_parity_tests`.

use std::sync::{Mutex, MutexGuard, PoisonError};

static CHECKPOINT_SERIAL: Mutex<()> = Mutex::new(());

/// Hold for the whole test; a test that panicked while holding it does not
/// poison the others.
pub(crate) fn decision_checkpoint_serial() -> MutexGuard<'static, ()> {
    CHECKPOINT_SERIAL
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}
