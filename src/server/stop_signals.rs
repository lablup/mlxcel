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

//! SIGTERM and SIGINT received by a dedicated thread instead of a handler
//! (#4551).
//!
//! NVRTC installs its own handlers for both signals during the first part of a
//! kernel compile, and its handler ends the process with exit code 4. A
//! handler of ours is process-wide state it can replace, so the server uses
//! none: both signals are blocked in every thread and one thread takes them
//! with `sigwait`, which no handler takes part in.
//!
//! A thread inherits the mask of the thread that creates it, and `main` is too
//! late to set it: OpenBLAS starts its worker threads from a library
//! constructor. The binaries therefore run [`block_before_main`] from
//! `.preinit_array`, which comes before every constructor. `main` then calls
//! [`settle`], which keeps the block for a server and lifts it for any other
//! command, and [`start_receiver`] follows when the HTTP runtime is built. A
//! single thread that does not block the signals would take the default action
//! and kill the server, so [`settle`] checks them all and otherwise leaves the
//! work to the handlers in [`super::shutdown`].
//!
//! A child process inherits the mask too, so every command the server spawns
//! goes through [`unblock_in_child`].
//!
//! Only Linux does this; elsewhere these functions do nothing.

#[cfg(target_os = "linux")]
pub use linux::{block_before_main, settle, start_receiver};
#[cfg(target_os = "linux")]
pub(crate) use linux::{latch_from_now_on, unblock_in_child};

#[cfg(not(target_os = "linux"))]
pub fn settle(_serving: bool) {}

#[cfg(not(target_os = "linux"))]
pub fn start_receiver() -> std::io::Result<()> {
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn latch_from_now_on() -> bool {
    false
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn unblock_in_child(_command: &mut std::process::Command) {}

#[cfg(target_os = "linux")]
mod linux {
    use std::io;
    use std::os::unix::process::CommandExt;
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::server::shutdown::{ShutdownSignal, on_signal};

    /// Set once every thread is known to block both signals.
    static BLOCKED: AtomicBool = AtomicBool::new(false);
    /// Set once the receiver thread runs.
    static RECEIVING: AtomicBool = AtomicBool::new(false);
    /// Set once startup wants signals latched for the drain. Until then one
    /// ends the process, as it would without this module.
    static LATCHING: AtomicBool = AtomicBool::new(false);

    fn stop_signals() -> libc::sigset_t {
        // SAFETY: `sigemptyset` initializes the set before it is read, and
        // `sigaddset` only gets valid signal numbers.
        unsafe {
            let mut set = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, libc::SIGTERM);
            libc::sigaddset(&mut set, libc::SIGINT);
            set
        }
    }

    /// Apply `how` with SIGTERM and SIGINT to the calling thread's mask.
    fn mask_stop_signals(how: libc::c_int) -> io::Result<()> {
        let set = stop_signals();
        // SAFETY: `set` is initialized and the old mask is not requested.
        match unsafe { libc::pthread_sigmask(how, &set, std::ptr::null_mut()) } {
            0 => Ok(()),
            code => Err(io::Error::from_raw_os_error(code)),
        }
    }

    /// Block SIGTERM and SIGINT before any library constructor runs.
    ///
    /// For `.preinit_array` of the binaries only. The Rust runtime is not set
    /// up at that point; this only changes the signal mask and allocates
    /// nothing. [`settle`] has to follow in `main`.
    pub extern "C" fn block_before_main() {
        let _ = mask_stop_signals(libc::SIG_BLOCK);
    }

    /// Decide in `main`, before it creates a thread, who takes the signals.
    ///
    /// For a server they stay blocked, pending until [`start_receiver`], when
    /// every thread blocks them. In any other case this thread, and so every
    /// thread it creates, receives them as usual.
    pub fn settle(serving: bool) {
        if serving
            && mask_stop_signals(libc::SIG_BLOCK).is_ok()
            && every_thread_blocks_stop_signals()
        {
            BLOCKED.store(true, Ordering::Release);
        } else {
            let _ = mask_stop_signals(libc::SIG_UNBLOCK);
        }
    }

    /// Read every thread's mask from procfs. False when one cannot be read.
    fn every_thread_blocks_stop_signals() -> bool {
        let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
            return false;
        };
        tasks.into_iter().all(|task| {
            task.and_then(|task| std::fs::read_to_string(task.path().join("status")))
                .is_ok_and(|status| status_blocks_stop_signals(&status))
        })
    }

    /// Whether the `SigBlk` line of a `/proc/<pid>/status` text has both.
    pub(super) fn status_blocks_stop_signals(status: &str) -> bool {
        const STOP_SIGNALS: u64 = 1 << (libc::SIGTERM - 1) | 1 << (libc::SIGINT - 1);
        status
            .lines()
            .find_map(|line| line.strip_prefix("SigBlk:"))
            .and_then(|mask| u64::from_str_radix(mask.trim(), 16).ok())
            .is_some_and(|mask| mask & STOP_SIGNALS == STOP_SIGNALS)
    }

    /// Start the thread that takes the blocked signals. Does nothing when
    /// [`settle`] did not keep the block, and only starts one thread.
    pub fn start_receiver() -> io::Result<()> {
        if !BLOCKED.load(Ordering::Acquire) || RECEIVING.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        std::thread::Builder::new()
            .name("mlxcel-signals".to_string())
            .spawn(receive)
            .map(drop)
    }

    /// From now on hand signals to the shutdown latch. Returns false when no
    /// receiver runs, so the caller has to install handlers.
    pub(crate) fn latch_from_now_on() -> bool {
        LATCHING.store(true, Ordering::Release);
        RECEIVING.load(Ordering::Acquire)
    }

    fn receive() {
        let set = stop_signals();
        loop {
            let mut number: libc::c_int = 0;
            // SAFETY: both pointers are valid for the call, and the signals in
            // `set` are blocked in every thread of the process.
            if unsafe { libc::sigwait(&set, &mut number) } != 0 {
                continue;
            }
            if !LATCHING.load(Ordering::Acquire) {
                end_by_default_action(number);
            }
            on_signal(match number {
                libc::SIGTERM => ShutdownSignal::Terminate,
                _ => ShutdownSignal::Interrupt,
            });
        }
    }

    /// End the process the way an unhandled `number` does, so a parent sees a
    /// death by that signal.
    fn end_by_default_action(number: libc::c_int) -> ! {
        // SAFETY: resets one disposition, then delivers the signal to this
        // thread, which is the only one to unblock it.
        unsafe { libc::signal(number, libc::SIG_DFL) };
        let _ = mask_stop_signals(libc::SIG_UNBLOCK);
        // SAFETY: `raise` and `_exit` have no preconditions. The kernel
        // ignores the default action in a container's PID 1, hence `_exit`.
        unsafe {
            libc::raise(number);
            libc::_exit(128 + number)
        }
    }

    /// Let `command`'s child receive SIGTERM and SIGINT again. Does nothing in
    /// a process that did not block them.
    pub(crate) fn unblock_in_child(command: &mut Command) {
        if BLOCKED.load(Ordering::Acquire) {
            unblock_before_exec(command);
        }
    }

    pub(super) fn unblock_before_exec(command: &mut Command) {
        // SAFETY: the hook runs between fork and exec and only calls
        // async-signal-safe functions; its error value does not allocate.
        unsafe {
            command.pre_exec(|| mask_stop_signals(libc::SIG_UNBLOCK));
        }
    }

    #[cfg(test)]
    pub(super) fn block_in_this_thread() {
        mask_stop_signals(libc::SIG_BLOCK).expect("block the stop signals");
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "stop_signals_tests.rs"]
mod stop_signals_tests;
