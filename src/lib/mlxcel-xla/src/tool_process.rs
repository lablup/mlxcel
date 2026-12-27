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
//!
//! The `iree-compile` of the Python wheel is a script that runs the real
//! compiler as its own child, and the kernel drops the death signal at that
//! fork. [`tool_command`] starts the wheel's binary directly instead. Where it
//! has to run the script, only the script dies with its parent.

use std::ffi::OsStr;
use std::process::Command;

/// A [`Command`] for an IREE tool that neither outlives this process nor keeps
/// any of its non-stdio file descriptors.
///
/// Linux ties `PR_SET_PDEATHSIG` to the *thread* that spawns the child, so
/// wait for the child on the spawning thread, as `Command::output` and
/// `Command::status` do. Other platforms get a plain `Command`.
pub(crate) fn tool_command(program: impl AsRef<OsStr>) -> Command {
    #[cfg(not(target_os = "linux"))]
    let mut command = Command::new(program);
    #[cfg(target_os = "linux")]
    let mut command = {
        let program = program.as_ref();
        // The wrapper lets `IREE_TOOL_PATH` pick another binary; keep that.
        let binary = if std::env::var_os("IREE_TOOL_PATH").is_none_or(|path| path.is_empty()) {
            linux::wheel_binary(program.as_ref())
        } else {
            None
        };
        binary.map_or_else(|| Command::new(program), Command::new)
    };
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: the hook runs in the forked child before `exec` and makes
        // only async-signal-safe system calls, without allocating.
        unsafe {
            command.pre_exec(linux::isolate_child(std::process::id()));
        }
    }
    unblock_stop_signals(&mut command);
    command
}

/// Let the child receive SIGTERM and SIGINT. The server blocks both in its own
/// threads (#4551), and a child would inherit that.
pub(crate) fn unblock_stop_signals(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: the hook runs between fork and exec, only calls
        // async-signal-safe functions on an initialized set, and its error
        // value does not allocate.
        unsafe {
            command.pre_exec(|| {
                let mut set = std::mem::zeroed();
                libc::sigemptyset(&mut set);
                libc::sigaddset(&mut set, libc::SIGTERM);
                libc::sigaddset(&mut set, libc::SIGINT);
                match libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, std::ptr::null_mut()) {
                    0 => Ok(()),
                    code => Err(std::io::Error::from_raw_os_error(code)),
                }
            });
        }
    }
    #[cfg(not(unix))]
    let _ = command;
}

#[cfg(target_os = "linux")]
mod linux {
    use std::io::{Error, Read, Result};
    use std::path::{Path, PathBuf};

    /// First descriptor after stdin, stdout and stderr.
    const FIRST_NON_STDIO_FD: libc::c_uint = 3;
    /// Upper bound of the per-descriptor fallback for kernels before 5.11.
    const FALLBACK_FD_LIMIT: libc::c_int = 65_536;

    /// The binary that a wheel's console script `<venv>/bin/<tool>` runs, or
    /// `None` when `program` is not such a script or the venv holds the wheel
    /// for more than one Python version, where only the script knows which.
    pub(super) fn wheel_binary(program: &Path) -> Option<PathBuf> {
        let program = &std::fs::canonicalize(program).ok()?;
        let mut magic = [0; 2];
        std::fs::File::open(program)
            .and_then(|mut file| file.read_exact(&mut magic))
            .ok()?;
        if magic != *b"#!" {
            return None;
        }
        let tool = Path::new("site-packages/iree/compiler/_mlir_libs").join(program.file_name()?);
        let mut binaries = std::fs::read_dir(program.parent()?.parent()?.join("lib"))
            .ok()?
            .filter_map(|entry| Some(entry.ok()?.path().join(&tool)))
            .filter(|binary| binary.is_file());
        let only = binaries.next()?;
        binaries.next().is_none().then_some(only)
    }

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
