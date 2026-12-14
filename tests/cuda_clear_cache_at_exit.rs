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

//! A thread that clears MLX's allocator cache while the process exits must
//! not abort it.
//!
//! The server's worker-exit watcher (`observe_worker_exit`) clears the cache
//! once the worker it watches has been joined. Production joins every watcher
//! before `main` returns, but a test that drops a provider leaves its watcher
//! detached, and in the lib suite such a watcher could still be inside
//! `clear_cache` when the last test finished. The CUDA runtime was then
//! unloading, `cudaMemPoolTrimTo` failed with "driver shutting down", and the
//! exception reached the noexcept `clear_memory_cache` FFI function, so a
//! passing run ended in `std::terminate` (SIGABRT).
//!
//! The case re-runs this binary as a child that keeps clearing the cache from
//! other threads while its main thread exits, which makes that race close to
//! certain, and requires every child to exit cleanly. Before the fix every
//! child aborted with "driver shutting down"; tolerating that error alone was
//! not enough, since a clear that started after the runtime unloaded crashed
//! inside libcudart (SIGSEGV), which is why the allocator closes an exit gate
//! before the runtime tears down.
//!
//! A second case covers a clear that does not finish (#3962): the exit
//! handler waited on the gate mutex without a bound, so a clear stuck in
//! `cudaStreamSynchronize` hung exit with it. The handler now gives up after
//! 5 s and lets exit proceed. The child holds a clear inside the gate through
//! the allocator's test-only `MLXCEL_TEST_CLEAR_CACHE_HOLD_MS` hook and
//! exits; the parent requires a clean exit after the bound and well before
//! the hold ends.
//!
//! ```sh
//! cargo test --profile test-fast --features cuda --test cuda_clear_cache_at_exit -- --test-threads=1
//! ```

#![cfg(feature = "cuda")]

use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const CHILD_ENV: &str = "MLXCEL_CLEAR_CACHE_AT_EXIT_CHILD";
const TEST_NAME: &str = "clearing_the_cache_while_the_process_exits_does_not_abort";
const CHILD_RUNS: usize = 5;
const CLEARING_THREADS: usize = 4;

const HOLD_CHILD_ENV: &str = "MLXCEL_CLEAR_CACHE_HOLD_AT_EXIT_CHILD";
const HOLD_TEST_NAME: &str = "a_clear_that_does_not_finish_does_not_hold_exit";
/// Read by the CUDA allocator overlay: each clear sleeps this long inside the
/// exit gate.
const HOLD_ENV: &str = "MLXCEL_TEST_CLEAR_CACHE_HOLD_MS";
const HOLD: Duration = Duration::from_secs(60);
/// The exit handler's bound on waiting for an in-flight clear.
const EXIT_GATE_BOUND: Duration = Duration::from_secs(5);
/// The parent kills a child still running after this long.
const HOLD_CHILD_DEADLINE: Duration = Duration::from_secs(30);

/// The child: put buffers in the allocator cache, start threads that clear it
/// in a loop, and exit while they run.
fn run_child() -> ! {
    for _ in 0..4 {
        let a = mlxcel_core::ones(&[1024, 1024], mlxcel_core::dtype::FLOAT32);
        let b = mlxcel_core::add(&a, &a);
        mlxcel_core::eval(&b);
    }
    mlxcel_core::synchronize_default();
    let clears = Arc::new(AtomicUsize::new(0));
    for _ in 0..CLEARING_THREADS {
        let clears = clears.clone();
        std::thread::spawn(move || {
            loop {
                mlxcel_core::clear_memory_cache();
                clears.fetch_add(1, Ordering::Relaxed);
            }
        });
    }
    // Let every thread reach its loop before exiting.
    let deadline = Instant::now() + Duration::from_secs(10);
    while clears.load(Ordering::Relaxed) < 4 * CLEARING_THREADS && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    std::process::exit(0);
}

#[test]
fn clearing_the_cache_while_the_process_exits_does_not_abort() {
    if std::env::var_os(CHILD_ENV).is_some() {
        run_child();
    }
    let exe = std::env::current_exe().expect("test binary path");
    for run in 0..CHILD_RUNS {
        let output = Command::new(&exe)
            .args(["--exact", TEST_NAME, "--test-threads=1", "--nocapture"])
            .env(CHILD_ENV, "1")
            .output()
            .expect("child test process starts");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "run {run}: the child exited with {:?}; stderr:\n{stderr}",
            output.status
        );
        assert!(
            !stderr.contains("terminate called"),
            "run {run}: the child reached std::terminate; stderr:\n{stderr}"
        );
    }
}

/// The child of the hold case: start one clear that sleeps inside the exit
/// gate for [`HOLD`], then exit while it does.
fn run_hold_child() -> ! {
    let a = mlxcel_core::ones(&[1024, 1024], mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&a);
    drop(a);
    mlxcel_core::synchronize_default();
    std::thread::spawn(mlxcel_core::clear_memory_cache);
    // Give the clear time to take the gate before exiting.
    std::thread::sleep(Duration::from_millis(500));
    std::process::exit(0);
}

#[test]
fn a_clear_that_does_not_finish_does_not_hold_exit() {
    if std::env::var_os(HOLD_CHILD_ENV).is_some() {
        run_hold_child();
    }
    let exe = std::env::current_exe().expect("test binary path");
    let started = Instant::now();
    let mut child = Command::new(&exe)
        .args(["--exact", HOLD_TEST_NAME, "--test-threads=1", "--nocapture"])
        .env(HOLD_CHILD_ENV, "1")
        .env(HOLD_ENV, HOLD.as_millis().to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("child test process starts");
    let status = loop {
        if let Some(status) = child.try_wait().expect("child status") {
            break status;
        }
        if started.elapsed() > HOLD_CHILD_DEADLINE {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "the child was still running after {HOLD_CHILD_DEADLINE:?}: exit waited for the held clear"
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let elapsed = started.elapsed();
    let mut stderr = String::new();
    if let Some(mut pipe) = child.stderr.take() {
        let _ = std::io::Read::read_to_string(&mut pipe, &mut stderr);
    }
    assert!(
        status.success(),
        "the child exited with {status:?}; stderr:\n{stderr}"
    );
    // A child that exits before the bound never had a clear holding the gate,
    // and the case would prove nothing.
    assert!(
        elapsed >= EXIT_GATE_BOUND,
        "the child exited after {elapsed:?}, before the exit gate's {EXIT_GATE_BOUND:?} bound; the hold did not engage"
    );
}
