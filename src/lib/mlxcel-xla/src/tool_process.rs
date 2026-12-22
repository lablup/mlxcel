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

//! How this crate starts IREE command-line tools (issue #4248).
//!
//! `iree-compile` can run for minutes. When the process that started it dies
//! (a killed test run, an OOM kill), the compiler used to live on, and because
//! `gpu-lock run` hands its lock file descriptor to the command it runs, the
//! orphan also kept the host-wide GPU lock held. On Linux every tool started
//! through [`tool_command`] therefore dies with its parent and inherits no
//! descriptor besides stdin, stdout and stderr.

use std::ffi::OsStr;
use std::process::Command;

/// A [`Command`] for an IREE tool that neither outlives this process nor keeps
/// any of its non-stdio file descriptors.
///
/// Linux ties `PR_SET_PDEATHSIG` to the *thread* that spawns the child, so
/// wait for the child on the spawning thread, as `Command::output` and
/// `Command::status` do. Other platforms get a plain `Command`.
pub(crate) fn tool_command(program: impl AsRef<OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut command = Command::new(program);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: the hook runs in the forked child before `exec` and makes
        // only async-signal-safe system calls, without allocating.
        unsafe {
            command.pre_exec(linux::isolate_child(std::process::id()));
        }
    }
    command
}

#[cfg(target_os = "linux")]
mod linux {
    use std::io::{Error, Result};

    /// First descriptor after stdin, stdout and stderr.
    const FIRST_NON_STDIO_FD: libc::c_uint = 3;
    /// Upper bound of the per-descriptor fallback for kernels before 5.11.
    const FALLBACK_FD_LIMIT: libc::c_int = 65_536;

    /// The `pre_exec` hook for a child of process `parent`.
    pub(super) fn isolate_child(parent: u32) -> impl FnMut() -> Result<()> + Send + Sync + 'static {
        move || {
            // SAFETY: a plain prctl(2) with constant arguments.
            if unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong) } != 0 {
                return Err(Error::last_os_error());
            }
            // The parent can die between fork and prctl; the signal would then
            // never arrive.
            // SAFETY: getppid(2) has no preconditions.
            if unsafe { libc::getppid() } as u32 != parent {
                return Err(Error::from_raw_os_error(libc::ESRCH));
            }
            close_on_exec_from(FIRST_NON_STDIO_FD);
            Ok(())
        }
    }

    /// Mark every descriptor from `first` up close-on-exec. They stay open
    /// until `exec`, because std reports a failed `exec` through one of them.
    fn close_on_exec_from(first: libc::c_uint) {
        // SAFETY: close_range(2) with CLOEXEC only sets descriptor flags.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_close_range,
                first,
                libc::c_uint::MAX,
                libc::CLOSE_RANGE_CLOEXEC,
            )
        };
        if rc == 0 {
            return;
        }
        // SAFETY: sysconf(3) and fcntl(2) on possibly closed descriptors only
        // report EBADF.
        unsafe {
            let limit = libc::sysconf(libc::_SC_OPEN_MAX);
            let limit = if limit <= 0 {
                FALLBACK_FD_LIMIT
            } else {
                limit.min(FALLBACK_FD_LIMIT as libc::c_long) as libc::c_int
            };
            for fd in first as libc::c_int..limit {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                if flags >= 0 {
                    libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
                }
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "tool_process_tests.rs"]
mod tests;
