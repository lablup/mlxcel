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

//! Crate-wide environment-variable lock for unit tests.
//!
//! `std::env::set_var` and `std::env::remove_var` mutate the process-global
//! environment block. On Rust 2024 they became `unsafe` because libc's
//! `setenv`/`getenv` have no internal synchronization: a concurrent reader
//! on any thread (including async runtimes, file-IO crates, and
//! `mlxcel-core`'s startup paths that read `MLXCEL_*` env vars) is
//! undefined behavior.
//!
//! Cargo's default test runner runs every `#[test]` in the same binary
//! across a thread pool, and `cargo test --workspace` runs multiple test
//! binaries in parallel processes. Per-module `OnceLock<Mutex<()>>` locks
//! only protect tests within the same module — two modules each holding
//! their own lock can still call `set_var`/`remove_var` simultaneously
//! on different keys from different threads of the same test binary.
//!
//! This module exposes a single [`env_lock`] function that returns a guard
//! on a shared `Mutex<()>`. Every test that touches the process environment
//! in this crate must acquire this guard for the full duration of its
//! `set_var`/`remove_var` window. Tests targeting unrelated keys will
//! serialize, but the cost is small (env mutation tests are rare and fast)
//! and the alternative — reasoning about which keys are safe to interleave
//! — is fragile.
//!
//! `mlxcel-core` carries its own copy of this lock under
//! `mlxcel_core::test_support::env_lock` because tests in a separate crate
//! compile to a separate test binary and cannot share a `static`.
//!
//! Used by: every `#[cfg(test)]` module in this crate that calls
//! `std::env::set_var` or `std::env::remove_var`.

use std::sync::{Mutex, MutexGuard, OnceLock};

/// Process-wide singleton serializing every env-var mutation in this
/// crate's test binary. Lazily initialized on first acquire.
static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

/// Acquire the crate-wide env-var lock for the lifetime of the returned
/// guard. Recovers from a poisoned lock by taking the inner guard, since a
/// previous test panicking does not corrupt the env-block guard's logical
/// state — the next test will simply re-overwrite the keys it cares about.
///
/// Hold the guard for the full window in which env mutations are visible.
/// Acquire it BEFORE any RAII guard whose `Drop` calls `remove_var` so the
/// outer env_lock guard outlives the env mutation.
///
/// Lock order: a test that also needs [`mlx_test_guard`] takes
/// `mlx_test_guard()` FIRST and this lock second. Both are process-wide
/// non-reentrant mutexes, so taking them in opposite orders in two tests
/// deadlocks a multithreaded lib test run (issue #4670). Declare `ScopedEnv`
/// after the `env_lock` guard, which is after the `mlx_test_guard` guard:
///
/// ```ignore
/// let _guard = crate::models::embedding_test_support::mlx_test_guard();
/// let _env = crate::test_support::env_lock::env_lock();
/// let _route = ScopedEnv::cleared(&KEYS);
/// ```
///
/// `tests/mlx_test_guard_coverage.rs` fails the build on any function that
/// takes this lock before the guard.
///
/// [`mlx_test_guard`]: crate::models::embedding_test_support::mlx_test_guard
pub(crate) fn env_lock() -> MutexGuard<'static, ()> {
    ENV_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

/// Clears or sets a few env vars for one test and restores them on drop.
///
/// Declare it after the [`env_lock`] guard, so it is dropped first and the
/// restore happens while the lock is still held. Used by tests whose result
/// depends on a route the environment selects, so an operator's exported
/// value (such as `MLXCEL_NVFP4_DENSE_REPACK=1`) cannot change what the test
/// checks.
///
/// Used by: the Qwen4-Exp ModelOpt tests (`qwen4_exp_modelopt_tests.rs`,
/// `qwen4_exp_sanitize_tests.rs`).
pub(crate) struct ScopedEnv {
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl ScopedEnv {
    /// Remove every key in `keys` until the guard drops.
    pub(crate) fn cleared(keys: &[&'static str]) -> Self {
        let saved = keys
            .iter()
            .map(|&key| (key, std::env::var_os(key)))
            .collect();
        for key in keys {
            // SAFETY: the caller holds `env_lock()` for this guard's lifetime.
            unsafe { std::env::remove_var(key) };
        }
        Self { saved }
    }

    /// Remove every key in `keys`, then set `key` to `value`, until the
    /// guard drops. `key` must be one of `keys`.
    pub(crate) fn set(keys: &[&'static str], key: &'static str, value: &str) -> Self {
        assert!(keys.contains(&key), "{key} is restored only when listed");
        let guard = Self::cleared(keys);
        // SAFETY: the caller holds `env_lock()` for this guard's lifetime.
        unsafe { std::env::set_var(key, value) };
        guard
    }
}

impl Drop for ScopedEnv {
    fn drop(&mut self) {
        for (key, value) in &self.saved {
            // SAFETY: the caller still holds `env_lock()`; see the type docs.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}
