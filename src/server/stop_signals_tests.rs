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

//! The receiver itself is exercised by the process-level
//! `tests/server_graceful_shutdown.rs`; a test cannot raise SIGTERM in the
//! shared test process.

use std::os::unix::process::ExitStatusExt;
use std::process::{Command, ExitStatus};

use super::linux::{block_in_this_thread, status_blocks_stop_signals, unblock_before_exec};

/// Run a shell that sends itself `signal` and exits 7 if it survives, from a
/// thread that blocks the stop signals.
fn child_that_signals_itself(signal: &'static str, unblock: bool) -> ExitStatus {
    std::thread::spawn(move || {
        block_in_this_thread();
        let mut command = Command::new("/bin/sh");
        command.args(["-c", &format!("kill -{signal} $$; exit 7")]);
        if unblock {
            unblock_before_exec(&mut command);
        }
        command.status().expect("run sh")
    })
    .join()
    .expect("spawning thread")
}

#[test]
fn a_child_inherits_the_block_without_the_hook() {
    assert_eq!(child_that_signals_itself("TERM", false).code(), Some(7));
}

#[test]
fn a_child_receives_both_signals_with_the_hook() {
    for (name, number) in [("TERM", libc::SIGTERM), ("INT", libc::SIGINT)] {
        assert_eq!(
            child_that_signals_itself(name, true).signal(),
            Some(number),
            "SIG{name}"
        );
    }
}

#[test]
fn a_thread_counts_as_blocking_only_with_both_signals_in_its_mask() {
    let status = |mask: &str| format!("Name:\tx\nSigPnd:\t0\nSigBlk:\t{mask}\nSigIgn:\t4002\n");
    assert!(status_blocks_stop_signals(&status("0000000000004002")));
    assert!(status_blocks_stop_signals(&status("fffffffffffbfeff")));
    assert!(!status_blocks_stop_signals(&status("0000000000004000")));
    assert!(!status_blocks_stop_signals(&status("0000000000000002")));
    assert!(!status_blocks_stop_signals("Name:\tx\n"));
}
