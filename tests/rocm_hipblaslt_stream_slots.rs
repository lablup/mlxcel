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

//! The ROCm overlay's hipBLASLt matmul handles never run out of Stream-K
//! flag regions, and are shared by streams (issues #4089, #4117).
//!
//! Every `hipblasLtMatmul` claims one of its handle's flag regions for the
//! stream it runs on, keyed by the `hipStream_t` value, whatever kernel the
//! heuristic picked, and never gives it back. The installed hipBLASLt 1.4 has
//! 64 per handle (`c_syncSkStreamSlots`); the first GEMM on a 65th distinct
//! stream fails with `HIPBLAS_STATUS_INTERNAL_ERROR` ("no Stream-K flag region
//! left"). One device handle for every stream ran out in long test binaries
//! (#4089); one handle per stream cost 34 MiB of device memory per stream.
//! `gemms/hipblaslt_gemm.cpp` now seats up to 64 streams on a handle and
//! opens a new one when it is full.
//!
//! Slots are spent per process, so the parent runs each case in a fresh child
//! process. The child creates `STREAMS` GPU streams on one thread, keeps every
//! one alive (a destroyed stream's `hipStream_t` value can come back for the
//! next stream and reuse its region, which would hide exhaustion), and runs a
//! bf16 `[64, 64] x transpose([64, 64])` GEMM on each, checking the output
//! against a host reference and that the hipBLASLt matmul did not fail. That
//! second check is the one that sees exhaustion: the dense matmul route
//! catches a failed hipBLASLt GEMM and reruns it on rocBLAS, so the output is
//! right either way, and only the overlay's `matmul_failures` counter shows
//! it. The child then prints the handle counters.
//!
//! - `streams_beyond_two_handles_share_handles_without_running_out`: with the
//!   default seat count every GEMM succeeds and the child holds exactly
//!   `ceil(seats taken / 64)` handles, three for `STREAMS` streams where the
//!   per-stream policy held one per stream.
//! - `seating_more_streams_than_flag_regions_fails`: with
//!   `MLX_ROCM_HIPBLASLT_STREAMS_PER_HANDLE=65` the GEMM on the 65th stream
//!   must fail. This pins the slot count: if it passes, the regions are not
//!   what the overlay assumes (a hipBLASLt with more of them, or a GEMM route
//!   that no longer reaches hipBLASLt), and the seat count needs another look.
//! - `a_full_handle_is_destroyed_when_its_streams_are_released`: 65 streams
//!   (one full handle, one seat on a second), then every command encoder is
//!   destroyed (`clear_streams`), then 64 new streams. The full handle must be
//!   destroyed, the open one kept and filled, and no GEMM may fail.
//!
//! Skips on any other backend. Run on a ROCm host with:
//!
//! ```sh
//! cargo test --features rocm --test rocm_hipblaslt_stream_slots -- --test-threads=1
//! ```

#![cfg(feature = "rocm")]

use std::io::Read;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use mlxcel_core::dtype;
use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
use mlxcel_core::rocm_hipblaslt_handles::handle_stats;
use mlxcel_core::streams::{
    install_thread_local_default_stream, new_thread_local_generation_stream,
};

/// Set by the parent on the children it spawns; the child body runs only
/// when it is present, so `--include-ignored` sweeps skip it.
const CHILD_ENV: &str = "MLXCEL_ROCM_HIPBLASLT_SLOTS_CHILD";
/// Values of `CHILD_ENV`: which sequence the child runs.
const CHILD_MANY: &str = "many";
const CHILD_RELEASE: &str = "release";
const CHILD_TEST: &str = "child_one_gemm_on_each_of_many_streams";
const CHILD_BUDGET: Duration = Duration::from_secs(240);
/// The seat-count override the overlay reads once per process.
const SEATS_ENV: &str = "MLX_ROCM_HIPBLASLT_STREAMS_PER_HANDLE";
/// Variables that would steer the bf16 GEMMs away from hipBLASLt.
const ROUTE_ENV: [&str; 2] = ["MLX_NO_HIPBLASLT", "MLX_HIPBLASLT_NO_PIPE_CACHE"];
/// Printed by the child once every GEMM passed, followed by the counters.
const DONE_MARKER: &str = "HIPBLASLT SLOTS done";
/// `c_syncSkStreamSlots` of the installed hipBLASLt.
const FLAG_REGIONS: u64 = 64;
/// More than two handles' worth, so a third handle is opened and used.
const STREAMS: usize = 2 * FLAG_REGIONS as usize + 8;

const HALF: i32 = 2;
const M: usize = 64;
const K: usize = 64;
const N: usize = 64;

fn on_rocm() -> bool {
    gpu_backend_kind() == GpuBackendKind::Rocm
}

/// Deterministic integers in `-HALF..=HALF`: every output of a `K = 64` dot
/// product is an integer of magnitude at most 256, exact in bf16.
fn integer_values(len: usize, seed: usize) -> Vec<f32> {
    let span = (2 * HALF + 1) as usize;
    (0..len)
        .map(|i| (((i * 31 + seed * 17 + 7) % span) as i32 - HALF) as f32)
        .collect()
}

/// bf16 `a[M, K] x transpose(b[N, K])` on the current default stream,
/// checked against the host result. The tolerance is the f32 accumulation
/// bound `K * 2^-23 * sum |a * b|` (see `tests/rocm_hipblaslt_concurrency.rs`
/// for the gfx11 WMMA residue it covers); any wrong element is off by at
/// least 1.
fn bf16_tn_and_check(seed: usize) -> Result<(), String> {
    let a_host = integer_values(M * K, seed);
    let b_host = integer_values(N * K, seed + 1_000_003);
    let a = mlxcel_core::from_slice_f32(&a_host, &[M as i32, K as i32]);
    let b = mlxcel_core::from_slice_f32(&b_host, &[N as i32, K as i32]);
    let a = mlxcel_core::astype(&a, dtype::BFLOAT16);
    let b = mlxcel_core::astype(&b, dtype::BFLOAT16);
    let out = mlxcel_core::matmul(&a, &mlxcel_core::transpose(&b));
    let out = mlxcel_core::astype(&out, dtype::FLOAT32);
    mlxcel_core::try_eval(&out).map_err(|e| format!("eval failed: {e}"))?;
    let bytes = mlxcel_core::array_to_raw_bytes(&out);
    if bytes.len() != M * N * 4 {
        return Err(format!(
            "expected {} output bytes, got {}",
            M * N * 4,
            bytes.len()
        ));
    }
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        let (row, col) = (i / N, i % N);
        let (mut want, mut abs_sum) = (0i32, 0i32);
        for kk in 0..K {
            let p = a_host[row * K + kk] as i32 * b_host[col * K + kk] as i32;
            want += p;
            abs_sum += p.abs();
        }
        let got = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let allowed = K as f32 * f32::EPSILON * abs_sum as f32;
        let diff = (got - want as f32).abs();
        if diff.is_nan() || diff > allowed {
            return Err(format!(
                "element ({row}, {col}) is {got}, expected {want} (tolerance {allowed})"
            ));
        }
    }
    Ok(())
}

/// Runs one checked GEMM on each of `count` new streams, numbered from
/// `first`, and keeps every stream in `streams` so no stream value is reused.
fn one_gemm_per_new_stream(
    first: usize,
    count: usize,
    streams: &mut Vec<Option<mlxcel_core::UniquePtr<mlxcel_core::MlxThreadLocalStream>>>,
) {
    for i in first..first + count {
        let stream = new_thread_local_generation_stream();
        assert!(
            stream.is_some(),
            "stream {i}: the default device is not a GPU"
        );
        install_thread_local_default_stream(stream.as_ref());
        if let Err(e) = bf16_tn_and_check(i) {
            panic!("stream {i} (0-based): {e}");
        }
        let failures = handle_stats().matmul_failures;
        if failures != 0 {
            panic!("stream {i} (0-based): hipBLASLt GEMM failed ({failures} failed so far)");
        }
        streams.push(stream);
    }
}

/// Child body. In `CHILD_MANY` mode, one GEMM on each of `STREAMS` live
/// streams. In `CHILD_RELEASE` mode, one GEMM on each of `FLAG_REGIONS + 1`
/// streams (a full handle and one seat on a second), then every encoder is
/// destroyed, then one GEMM on each of `FLAG_REGIONS` new streams. Either way
/// the counters follow on one line for the parent to parse.
#[test]
#[ignore]
fn child_one_gemm_on_each_of_many_streams() {
    let Some(mode) = std::env::var_os(CHILD_ENV) else {
        eprintln!("skipping: child body runs only under the parent test");
        return;
    };
    assert!(
        on_rocm(),
        "the parent only spawns this child on a ROCm device"
    );
    let mut streams = Vec::new();
    if mode == CHILD_RELEASE {
        let regions = FLAG_REGIONS as usize;
        one_gemm_per_new_stream(0, regions + 1, &mut streams);
        // SAFETY: this child process runs a single test thread and spawns no
        // other threads, so nothing else uses MLX streams or command
        // encoders while they are destroyed.
        unsafe { mlxcel_core::rocm_hipblaslt_handles::clear_streams_for_test() };
        one_gemm_per_new_stream(regions + 1, regions, &mut streams);
    } else {
        one_gemm_per_new_stream(0, STREAMS, &mut streams);
    }
    let s = handle_stats();
    println!("{DONE_MARKER}");
    println!(
        "handle stats: created={} destroyed={} streams_assigned={} create_failures={} matmul_failures={} streams_per_handle={}",
        s.created,
        s.destroyed,
        s.streams_assigned,
        s.create_failures,
        s.matmul_failures,
        s.streams_per_handle
    );
}

struct ChildRun {
    success: bool,
    status: String,
    stdout: String,
    stderr: String,
}

impl ChildRun {
    fn dump(&self) -> String {
        format!(
            "exit {}\n--- child stdout ---\n{}\n--- child stderr ---\n{}",
            self.status, self.stdout, self.stderr
        )
    }

    /// The value of `name=` on the child's counter line.
    fn stat(&self, name: &str) -> u64 {
        let key = format!("{name}=");
        self.stdout
            .lines()
            .find(|l| l.starts_with("handle stats:"))
            .and_then(|l| l.split_whitespace().find_map(|w| w.strip_prefix(&key)))
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("no {name} on the child's counter line\n{}", self.dump()))
    }
}

/// Runs the child in a fresh process in `mode`, with `seats` as the seat-count override
/// (`None` leaves the default). Panics if the child outlives its budget.
fn run_child(mode: &str, seats: Option<&str>) -> ChildRun {
    let exe = std::env::current_exe().expect("path of this test binary");
    let mut cmd = Command::new(exe);
    cmd.args([
        CHILD_TEST,
        "--exact",
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ])
    .env(CHILD_ENV, mode)
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    for var in ROUTE_ENV {
        cmd.env_remove(var);
    }
    match seats {
        Some(value) => cmd.env(SEATS_ENV, value),
        None => cmd.env_remove(SEATS_ENV),
    };
    let mut child = cmd.spawn().expect("spawn the child test process");

    // Drain both pipes on their own threads so the child never blocks on a
    // full pipe while the parent waits for it.
    let mut stdout_pipe = child.stdout.take().expect("child stdout");
    let mut stderr_pipe = child.stderr.take().expect("child stderr");
    let stdout_reader = thread::spawn(move || {
        let mut text = String::new();
        let _ = stdout_pipe.read_to_string(&mut text);
        text
    });
    let stderr_reader = thread::spawn(move || {
        let mut text = String::new();
        let _ = stderr_pipe.read_to_string(&mut text);
        text
    });

    let deadline = Instant::now() + CHILD_BUDGET;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {}
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("poll the child: {err}");
            }
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(50));
    };
    let stdout = stdout_reader.join().expect("stdout reader thread");
    let stderr = stderr_reader.join().expect("stderr reader thread");
    let status = status.unwrap_or_else(|| {
        panic!(
            "the child did not finish within {CHILD_BUDGET:?}\n--- child stdout ---\n{stdout}\n--- child stderr ---\n{stderr}"
        )
    });
    ChildRun {
        success: status.success(),
        status: status.to_string(),
        stdout,
        stderr,
    }
}

#[test]
fn streams_beyond_two_handles_share_handles_without_running_out() {
    if !on_rocm() {
        eprintln!("skipping: not running on a ROCm device");
        return;
    }
    let run = run_child(CHILD_MANY, None);
    assert!(
        run.success && run.stdout.contains(DONE_MARKER),
        "a GEMM failed or the child died\n{}",
        run.dump()
    );
    let seats = run.stat("streams_per_handle");
    let assigned = run.stat("streams_assigned");
    let created = run.stat("created");
    assert_eq!(seats, FLAG_REGIONS, "{}", run.dump());
    assert_eq!(run.stat("create_failures"), 0, "{}", run.dump());
    assert_eq!(run.stat("matmul_failures"), 0, "{}", run.dump());
    // Every stream ran a hipBLASLt GEMM and took one seat.
    assert!(assigned >= STREAMS as u64, "{}", run.dump());
    // Handles are full before a new one opens; none are released while the
    // streams live.
    assert_eq!(created, assigned.div_ceil(seats), "{}", run.dump());
    assert_eq!(run.stat("destroyed"), 0, "{}", run.dump());
    eprintln!("{assigned} streams on {created} hipBLASLt handles");
}

#[test]
fn seating_more_streams_than_flag_regions_fails() {
    if !on_rocm() {
        eprintln!("skipping: not running on a ROCm device");
        return;
    }
    let run = run_child(CHILD_MANY, Some(&(FLAG_REGIONS + 1).to_string()));
    assert!(
        !run.success && !run.stdout.contains(DONE_MARKER),
        "{} streams on one handle all ran: hipBLASLt has more than {FLAG_REGIONS} \
         Stream-K flag regions per handle, or the GEMM no longer reaches hipBLASLt; \
         revisit kStreamsPerHandle in gemms/hipblaslt_gemm.cpp\n{}",
        FLAG_REGIONS + 1,
        run.dump()
    );
    // The GEMM on the 65th stream is the one that fails.
    let failing = format!("stream {FLAG_REGIONS} (0-based)");
    let output = format!("{}{}", run.stdout, run.stderr);
    assert!(
        output.contains(&failing) && output.contains("hipBLASLt GEMM failed"),
        "expected the hipBLASLt GEMM on {failing} to fail\n{}",
        run.dump()
    );
}

#[test]
fn a_full_handle_is_destroyed_when_its_streams_are_released() {
    if !on_rocm() {
        eprintln!("skipping: not running on a ROCm device");
        return;
    }
    let run = run_child(CHILD_RELEASE, None);
    assert!(
        run.success && run.stdout.contains(DONE_MARKER),
        "a GEMM failed or the child died\n{}",
        run.dump()
    );
    assert_eq!(run.stat("matmul_failures"), 0, "{}", run.dump());
    assert_eq!(run.stat("create_failures"), 0, "{}", run.dump());
    // 65 seats, then 64 more: the first handle filled and was destroyed when
    // its streams were released; the second kept its open seats, which the
    // new streams then filled before a third handle opened.
    assert_eq!(
        run.stat("streams_assigned"),
        2 * FLAG_REGIONS + 1,
        "{}",
        run.dump()
    );
    assert_eq!(run.stat("destroyed"), 1, "{}", run.dump());
    assert_eq!(run.stat("created"), 3, "{}", run.dump());
}
