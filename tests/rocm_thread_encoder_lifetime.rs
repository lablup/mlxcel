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

//! Command encoders of exited threads are reused on ROCm (issue #4256).
//!
//! MLX makes a stream for every thread that evaluates, and on ROCm each stream
//! gets a command encoder: a HIP stream, an OS thread and event pools. Nothing
//! released them when the thread exited, so a process that keeps starting
//! threads (the lib test binary, a router that loads and unloads models) ran
//! out of HIP streams. The overlay now retires the encoders of an exiting
//! thread and gives them to the next streams, so their number follows the peak
//! number of concurrent threads.
//!
//! The tests share the process-wide counters, so they take one lock. Those that
//! end a process's device or streams, or need its environment set, run in a
//! child process.
//!
//! Skips on any other backend. Run on a ROCm host with:
//!
//! ```sh
//! cargo test --features rocm --test rocm_thread_encoder_lifetime -- --test-threads=1
//! ```

#![cfg(feature = "rocm")]

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::{Barrier, Mutex, MutexGuard, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use mlxcel_core::dtype::FLOAT32;
use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
use mlxcel_core::rocm_encoders::encoder_stats;
use mlxcel_core::rocm_faults::{RocmFaultKind, fault_probe_array};
use mlxcel_core::streams::{
    install_thread_local_default_stream, new_thread_local_generation_stream,
};
use mlxcel_core::{MlxArray, MlxStream, MlxThreadLocalStream, UniquePtr};

const CHILD_ENV: &str = "MLXCEL_ROCM_ENCODER_LIFETIME_CHILD";
const CHILD_TEST: &str = "child_body";
const CHILD_CLEAR: &str = "clear";
const CHILD_FAULT: &str = "fault";
const CHILD_SLOW: &str = "slow";
const CHILD_BUDGET: Duration = Duration::from_secs(120);
const CHILD_DONE: &str = "ENCODER LIFETIME done";

/// Threads the sequential test starts, one after another.
const THREADS: u64 = 200;
/// Side of the matmul operand; a power of two keeps `1 / SIDE` exact.
const SIDE: i32 = 1024;

/// Moves an MLX handle to another thread.
struct Moved<T>(T);
// SAFETY: every test hands the value over completely (join, channel or scoped
// borrow) and never touches it from two threads at once.
unsafe impl<T> Send for Moved<T> {}
// SAFETY: shared only for `MlxThreadLocalStream`, an immutable index that MLX
// documents as usable from every thread.
unsafe impl Sync for Moved<UniquePtr<MlxThreadLocalStream>> {}

static SERIAL: Mutex<()> = Mutex::new(());

/// The lock over the process-wide counters, or `None` off ROCm.
fn rocm_serial() -> Option<MutexGuard<'static, ()>> {
    if gpu_backend_kind() != GpuBackendKind::Rocm {
        eprintln!("skipping: not running on a ROCm device");
        return None;
    }
    Some(SERIAL.lock().unwrap_or_else(|poison| poison.into_inner()))
}

fn os_threads() -> usize {
    std::fs::read_dir("/proc/self/task")
        .map(|dir| dir.count())
        .unwrap_or(0)
}

/// Lazy `[value + 1; 256]` on the calling thread's default stream.
fn plus_one(value: f32) -> UniquePtr<MlxArray> {
    let a = mlxcel_core::full_f32(&[256], value, FLOAT32);
    let one = mlxcel_core::full_f32(&[256], 1.0, FLOAT32);
    mlxcel_core::add(&a, &one)
}

/// Evaluates `array` and requires every element to be `want`.
fn check(array: &MlxArray, want: f32) {
    mlxcel_core::try_eval(array).expect("evaluates");
    let bytes = mlxcel_core::array_to_raw_bytes(array);
    assert!(!bytes.is_empty());
    for c in bytes.chunks_exact(4) {
        assert_eq!(f32::from_le_bytes([c[0], c[1], c[2], c[3]]), want);
    }
}

/// Lazy chain of `steps` matmuls. Every entry of the operand is `1 / SIDE`, so
/// the product equals the operand exactly and the chain only costs GPU time. The
/// result is one row, since copying megabytes to the host dominates the run.
fn heavy(steps: usize) -> UniquePtr<MlxArray> {
    let a = mlxcel_core::full_f32(&[SIDE, SIDE], 1.0 / SIDE as f32, FLOAT32);
    let mut out = mlxcel_core::matmul(&a, &a);
    for _ in 1..steps {
        out = mlxcel_core::matmul(&out, &a);
    }
    mlxcel_core::slice(&out, &[0, 0], &[1, SIDE])
}

fn on_new_thread<T>(body: impl FnOnce() -> T + Send + 'static) -> T
where
    T: 'static,
{
    thread::spawn(move || Moved(body()))
        .join()
        .expect("worker thread")
        .0
}

fn generation_stream() -> Moved<UniquePtr<MlxThreadLocalStream>> {
    Moved(new_thread_local_generation_stream().expect("the default device is a GPU"))
}

#[test]
fn sequential_threads_reuse_encoders() {
    let Some(_serial) = rocm_serial() else { return };
    let shared = generation_stream();
    let shared = &shared;
    let before = encoder_stats();
    let os_before = os_threads();
    let mut peak_live = 0;
    for i in 0..THREADS {
        thread::scope(|scope| {
            // An explicit join waits for the thread's exit hooks; the end of
            // the scope only waits for its closure.
            scope
                .spawn(move || {
                    let value = i as f32;
                    check(&plus_one(value), value + 1.0);
                    install_thread_local_default_stream(Some(&shared.0));
                    check(&plus_one(value + 0.5), value + 1.5);
                })
                .join()
                .expect("worker thread");
        });
        peak_live = peak_live.max(encoder_stats().live());
    }
    let after = encoder_stats();
    eprintln!(
        "{THREADS} threads: before {before:?}, after {after:?}, peak live {peak_live}, \
         OS threads {os_before} -> {}",
        os_threads()
    );
    // Each thread needs two encoders at once: default and thread-local stream.
    assert!(
        after.created - before.created <= 2,
        "{THREADS} sequential threads made {} encoders ({} live)",
        after.created - before.created,
        after.live()
    );
    assert!(after.reused - before.reused >= 2 * (THREADS - 1));
    // The HIP runtime starts a few threads of its own on first use.
    assert!(os_threads() <= os_before + 16);
}

#[test]
fn arrays_outlive_their_thread() {
    let Some(_serial) = rocm_serial() else { return };
    let before = encoder_stats();
    let mut lazy = Vec::new();
    for i in 0..40 {
        let value = i as f32;
        let (done, unevaluated) = on_new_thread(move || {
            let done = plus_one(value);
            check(&done, value + 1.0);
            // Depends on work still queued on this thread's stream.
            let queued = heavy(2);
            mlxcel_core::async_eval(&queued);
            let unevaluated = mlxcel_core::add(&queued, &queued);
            (done, unevaluated)
        });
        // Read, used in a new op and freed by this thread.
        check(&done, value + 1.0);
        check(&mlxcel_core::add(&done, &done), 2.0 * (value + 1.0));
        drop(done);
        lazy.push(unevaluated);
    }
    // By now most of the streams these arrays carry gave their encoder away.
    for array in &lazy {
        check(array, 2.0 / SIDE as f32);
    }
    // And on a thread that is neither the creator nor this one.
    let last = Moved(lazy.pop().expect("arrays"));
    on_new_thread(move || {
        let last = last;
        check(&mlxcel_core::add(&last.0, &last.0), 4.0 / SIDE as f32);
    });
    drop(lazy);
    let after = encoder_stats();
    eprintln!("lazy arrays: before {before:?}, after {after:?}");
    // One for this thread, one for the exiting threads, one borrowed here.
    assert!(after.created - before.created <= 3, "{before:?} {after:?}");
}

#[test]
fn explicit_stream_survives_its_creator() {
    let Some(_serial) = rocm_serial() else { return };
    let stream: UniquePtr<MlxStream> = on_new_thread(|| {
        let stream = mlxcel_core::new_gpu_stream();
        mlxcel_core::set_default_stream(&stream);
        check(&plus_one(1.0), 2.0);
        stream
    });
    let before = encoder_stats();
    // New threads must not be handed the explicit stream's encoder.
    for i in 0..4 {
        on_new_thread(move || check(&plus_one(i as f32), i as f32 + 1.0));
    }
    let ones = mlxcel_core::ones_stream(&[64], FLOAT32, &stream);
    check(&ones, 1.0);
    mlxcel_core::synchronize_stream(&stream);
    let after = encoder_stats();
    let stream = Moved(stream);
    on_new_thread(move || {
        let stream = stream;
        mlxcel_core::set_default_stream(&stream.0);
        check(&plus_one(2.0), 3.0);
    });
    // Using it made and took no encoder: its own was still there.
    let last = encoder_stats();
    assert_eq!(last.created, after.created, "{before:?} {after:?} {last:?}");
    assert_eq!(last.reused, after.reused, "{before:?} {after:?} {last:?}");
}

#[test]
fn exit_with_work_in_flight_keeps_the_result() {
    let Some(_serial) = rocm_serial() else { return };
    let before = encoder_stats();
    let started = Instant::now();
    let mut results = Vec::new();
    for _ in 0..20 {
        results.push(on_new_thread(|| {
            let out = heavy(30);
            mlxcel_core::async_eval(&out);
            out
        }));
    }
    let spawned = started.elapsed();
    for out in &results {
        check(out, 1.0 / SIDE as f32);
    }
    let after = encoder_stats();
    eprintln!("in flight: spawned in {spawned:?}, before {before:?}, after {after:?}");
    assert!(after.created - before.created <= 2, "{before:?} {after:?}");
}

/// Eight workers each start 25 threads. Every one of those hands its worker a
/// lazy array and exits while the worker evaluates it, so a stream is in use by
/// another thread when its owner exits, and other new threads are looking for an
/// encoder to reuse at that moment.
#[test]
fn concurrent_churn_is_bounded_by_concurrency() {
    const WIDTH: usize = 8;
    const ROUNDS: usize = 40;
    const STEPS: usize = 2000;
    let Some(_serial) = rocm_serial() else { return };
    let before = encoder_stats();
    let start = Barrier::new(WIDTH);
    thread::scope(|scope| {
        for worker in 0..WIDTH {
            let start = &start;
            scope.spawn(move || {
                start.wait();
                for round in 0..ROUNDS {
                    let value = (round * WIDTH + worker) as f32;
                    let (sender, receiver) = mpsc::channel();
                    let owner = thread::spawn(move || {
                        check(&plus_one(value), value + 1.0);
                        let one = mlxcel_core::full_f32(&[256], 1.0, FLOAT32);
                        let mut lazy = plus_one(value);
                        for _ in 0..STEPS {
                            lazy = mlxcel_core::add(&lazy, &one);
                        }
                        drop(one);
                        sender.send(Moved(lazy)).expect("the worker waits");
                    });
                    let lazy: Moved<UniquePtr<MlxArray>> = receiver.recv().expect("sent");
                    check(&lazy.0, value + 1.0 + STEPS as f32);
                    owner.join().expect("owner thread");
                }
            });
        }
    });
    let after = encoder_stats();
    eprintln!("churn {WIDTH} x {ROUNDS}: before {before:?}, after {after:?}");
    // At most one encoder per owner thread and one borrowed per worker.
    assert!(after.live() <= before.live() + 2 * WIDTH as u64);
    // One for the owner's stream, and one if its encoder is taken before the
    // worker starts on the lazy array. More means encoders were taken during
    // an eval, which corrupts them (seen as double frees and `bad_alloc`).
    let reused = after.reused - before.reused;
    assert!(
        reused > 0 && reused <= (2 * WIDTH * ROUNDS) as u64,
        "{reused} reuses"
    );
}

/// Evaluating on an exited thread's stream borrows its encoder, and a primitive
/// that throws must give it back.
#[test]
fn a_throwing_eval_returns_the_borrowed_encoder() {
    let Some(_serial) = rocm_serial() else { return };
    let probe = on_new_thread(|| {
        // Opens this thread's stream; the probe is left for the other thread.
        check(&plus_one(1.0), 2.0);
        fault_probe_array(RocmFaultKind::OversizedBlock).expect("probe builds")
    });
    let before = encoder_stats();
    assert!(before.idle >= 1, "{before:?}");
    mlxcel_core::try_eval(&probe).expect_err("the launch is rejected");
    let after = encoder_stats();
    assert_eq!(after.idle, before.idle, "{before:?} {after:?}");
    assert_eq!(after.created, before.created, "{before:?} {after:?}");
}

/// A thread exits with more than a second of work queued. A new GPU stream
/// waits for that encoder only briefly, and a new CPU stream not at all.
fn child_slow() {
    const LONG: i32 = 2048;
    const STEPS: usize = 600;
    // Compile and warm everything the timed part uses.
    check(&heavy(2), 1.0 / SIDE as f32);
    let started = Instant::now();
    let (slow, dependent) = on_new_thread(|| {
        let a = mlxcel_core::full_f32(&[LONG, LONG], 1.0 / LONG as f32, FLOAT32);
        let mut out = mlxcel_core::matmul(&a, &a);
        for _ in 1..STEPS {
            out = mlxcel_core::matmul(&out, &a);
        }
        let out = mlxcel_core::slice(&out, &[0, 0], &[1, LONG]);
        mlxcel_core::async_eval(&out);
        let dependent = mlxcel_core::add(&out, &out);
        (out, dependent)
    });
    let exited = started.elapsed();
    let before = encoder_stats();
    let gpu = thread::spawn(|| {
        let started = Instant::now();
        let stream = Moved(mlxcel_core::new_gpu_stream());
        (stream, started.elapsed())
    });
    // Let that thread start waiting for the encoder.
    thread::sleep(Duration::from_millis(20));
    let cpu = thread::spawn(|| {
        let started = Instant::now();
        drop(mlxcel_core::new_stream_on_device(false));
        started.elapsed()
    });
    let cpu = cpu.join().expect("CPU stream thread");
    let (_stream, gpu) = gpu.join().expect("GPU stream thread");
    let after = encoder_stats();
    let opened = started.elapsed();
    // Reached through the old index: still behind the work it depends on.
    check(&dependent, 2.0 / LONG as f32);
    let finished = started.elapsed();
    check(&slow, 1.0 / LONG as f32);
    eprintln!(
        "slow: exited {exited:?}, CPU stream {cpu:?}, GPU stream {gpu:?}, \
         opened {opened:?}, work done {finished:?}, before {before:?}, after {after:?}"
    );
    assert!(
        finished > opened + Duration::from_millis(300),
        "the queued work was too short to test anything"
    );
    assert!(cpu < Duration::from_millis(40), "CPU stream took {cpu:?}");
    assert!(gpu < Duration::from_millis(400), "GPU stream took {gpu:?}");
    // Slow is not failed: a new encoder now, and the old one is free later.
    assert_eq!(after.created, before.created + 1);
    assert!(encoder_stats().idle >= 1, "{:?}", encoder_stats());
}

fn child_clear() {
    for i in 0..3 {
        on_new_thread(move || check(&plus_one(i as f32), i as f32 + 1.0));
    }
    let stream = generation_stream();
    install_thread_local_default_stream(Some(&stream.0));
    check(&plus_one(1.0), 2.0);
    let threads = os_threads();
    let held = encoder_stats();
    assert!(held.live() >= 1);
    // SAFETY: the other threads this process started have been joined, so
    // nothing else uses MLX streams while they are destroyed.
    unsafe { mlxcel_core::rocm_hipblaslt_handles::clear_streams_for_test() };
    let cleared = encoder_stats();
    assert_eq!(cleared.live(), 0, "{held:?} {cleared:?}");
    assert_eq!(cleared.idle, 0, "{held:?} {cleared:?}");
    assert!(os_threads() + held.live() as usize <= threads);
    // Every stream, this thread's included, gets a new encoder on demand.
    check(&plus_one(2.0), 3.0);
    on_new_thread(|| check(&plus_one(3.0), 4.0));
    check(&plus_one(4.0), 5.0);
    assert!(encoder_stats().live() <= 2, "{:?}", encoder_stats());
}

fn child_fault() {
    let probe = on_new_thread(|| {
        let probe = fault_probe_array(RocmFaultKind::OutOfBoundsWrite).expect("probe builds");
        mlxcel_core::async_eval(&probe);
        probe
    });
    // The thread is gone; its failure is still reported, through its encoder.
    let message = mlxcel_core::try_eval(&probe)
        .expect_err("the fault must reach the reader")
        .to_string();
    assert!(message.contains("hipErrorIllegalAddress"), "{message}");
    let stats = encoder_stats();
    assert!(stats.live() >= 1, "{stats:?}");
    assert_eq!(stats.idle, 0, "a failed encoder is not reusable: {stats:?}");
}

#[test]
#[ignore = "spawned by the tests that need a process of their own"]
fn child_body() {
    match std::env::var(CHILD_ENV).as_deref() {
        Ok(CHILD_CLEAR) => child_clear(),
        Ok(CHILD_FAULT) => child_fault(),
        Ok(CHILD_SLOW) => child_slow(),
        _ => {
            eprintln!("skipping: runs only under its parent test");
            return;
        }
    }
    println!("{CHILD_DONE}");
    let _ = std::io::stdout().flush();
    // SAFETY: `_exit` only ends the process. HIP's teardown can hang after a
    // queue fault (see tests/rocm_gpu_faults.rs), and stdout was flushed.
    unsafe { libc::_exit(0) }
}

/// Runs `child_body` in `mode` in a fresh process and requires it to finish.
fn run_child(mode: &str) {
    let log = std::env::temp_dir().join(format!(
        "mlxcel-encoder-lifetime-{}-{mode}.log",
        std::process::id()
    ));
    let file = std::fs::File::create(&log).expect("child log");
    let mut child = Command::new(std::env::current_exe().expect("this binary"))
        .args([CHILD_TEST, "--exact", "--ignored", "--nocapture"])
        .arg("--test-threads=1")
        .env(CHILD_ENV, mode)
        // Lets `child_slow` queue seconds of work without the host waiting.
        .env("MLX_ROCM_MAX_INFLIGHT_MB", "0")
        .stdout(Stdio::from(file.try_clone().expect("log handle")))
        .stderr(Stdio::from(file))
        .spawn()
        .expect("spawn the child");
    let deadline = Instant::now() + CHILD_BUDGET;
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll the child") {
            break Some(status);
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(50));
    };
    let output = std::fs::read_to_string(&log).unwrap_or_default();
    let _ = std::fs::remove_file(&log);
    eprintln!("{output}");
    assert!(
        status.is_some_and(|s| s.success()) && output.contains(CHILD_DONE),
        "child {mode} ended with {status:?} (None: over {CHILD_BUDGET:?})\n{output}"
    );
}

#[test]
fn clear_streams_destroys_retired_encoders_too() {
    let Some(_serial) = rocm_serial() else { return };
    run_child(CHILD_CLEAR);
}

#[test]
fn slow_work_of_an_exited_thread_does_not_block_new_streams() {
    let Some(_serial) = rocm_serial() else { return };
    run_child(CHILD_SLOW);
}

#[test]
fn a_failed_encoder_outlives_its_thread_and_is_not_reused() {
    let Some(_serial) = rocm_serial() else { return };
    run_child(CHILD_FAULT);
}
