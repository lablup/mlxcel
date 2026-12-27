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

//! A thread that made a GPU stream must be able to exit before anything in
//! the process has committed GPU work.
//!
//! The thread's command encoder commits once more when it is destroyed, and
//! the first commit in a process reads `MLX_USE_CUDA_GRAPHS` through MLX's
//! `config::get`. Both the encoder map and the list `config::get` searches
//! are thread-locals, destroyed in reverse order of construction. The list
//! used to be the younger one, so the encoder read it after it was freed and
//! the process died of SIGSEGV. A server hit this when a side model failed to
//! load while the chat model was still loading.
//!
//! The case runs in a child process because the value is read once per
//! process: any earlier commit hides the defect.
//!
//! ```sh
//! cargo test --profile test-fast --features cuda --test cuda_encoder_thread_exit -- --test-threads=1
//! ```

#![cfg(feature = "cuda")]

use std::process::Command;

const CHILD_ENV: &str = "MLXCEL_ENCODER_THREAD_EXIT_CHILD";
const TEST_NAME: &str = "a_thread_with_a_gpu_stream_exits_before_any_commit";
const CHILD_DONE: &str = "encoder thread joined";

/// The child: make a GPU stream on a thread, run nothing on it, and join it.
fn run_child() -> ! {
    std::thread::spawn(|| {
        let stream = mlxcel_core::streams::new_thread_local_generation_stream();
        assert!(stream.is_some(), "no GPU stream on this host");
        mlxcel_core::streams::install_thread_local_default_stream(stream.as_ref());
    })
    .join()
    .expect("the stream thread does not panic");
    println!("{CHILD_DONE}");
    std::process::exit(0);
}

#[test]
fn a_thread_with_a_gpu_stream_exits_before_any_commit() {
    if std::env::var_os(CHILD_ENV).is_some() {
        run_child();
    }
    let output = Command::new(std::env::current_exe().expect("test binary path"))
        .args(["--exact", TEST_NAME, "--test-threads=1", "--nocapture"])
        .env(CHILD_ENV, "1")
        // glibc overwrites freed memory, so reading it fails every time.
        .env("MALLOC_PERTURB_", "165")
        .output()
        .expect("child test process starts");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains(CHILD_DONE),
        "the child exited with {:?}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        output.status
    );
}
