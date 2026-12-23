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

use std::io::{BufRead, BufReader};
use std::os::fd::AsRawFd;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::tool_command;

/// Set for the re-executed test binary that plays the process that dies.
const HELPER_ENV: &str = "TOOL_PROCESS_TEST_PARENT";
const HELPER_TEST: &str = "tool_process::tests::helper_waits_on_a_long_tool";

fn is_running(pid: u32) -> bool {
    // A killed orphan can stay a zombie until init reaps it; it holds no
    // descriptor then, so it counts as gone.
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|stat| {
            stat.rsplit_once(") ")
                .map(|(_, rest)| !rest.starts_with('Z'))
        })
        .unwrap_or(false)
}

#[test]
fn a_tool_does_not_inherit_an_inheritable_descriptor() {
    let file = tempfile::tempfile().expect("temporary file");
    let fd = file.as_raw_fd();
    // What `gpu-lock run` hands down: a descriptor without FD_CLOEXEC.
    // SAFETY: `fd` is open for the whole test.
    assert_eq!(unsafe { libc::fcntl(fd, libc::F_SETFD, 0) }, 0);
    let probe = format!("[ -e /proc/self/fd/{fd} ] && echo inherited || echo closed");
    let seen = |mut command: Command| {
        let out = command.arg("-c").arg(&probe).output().expect("run sh");
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    assert_eq!(seen(Command::new("sh")), "inherited", "the probe works");
    assert_eq!(seen(tool_command("sh")), "closed");
}

#[test]
fn a_missing_tool_still_reports_not_found() {
    let error = tool_command("/nonexistent/iree-compile")
        .output()
        .expect_err("no such program");
    assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
}

/// The wheel's `iree-compile` script would run the compiler as a grandchild,
/// which the death signal does not reach.
#[test]
fn a_wheel_script_resolves_to_the_binary_it_runs() {
    let venv = tempfile::tempdir().expect("temporary venv");
    let write = |path: &str, text: &str| {
        let path = venv.path().join(path);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("directory");
        std::fs::write(&path, text).expect("file");
        path
    };
    let script = write("bin/iree-compile", "#!/usr/bin/python3\n");
    assert_eq!(super::linux::wheel_binary(&script), None, "no wheel");
    let binary = write(
        "lib/python3.12/site-packages/iree/compiler/_mlir_libs/iree-compile",
        "ELF",
    );
    assert_eq!(super::linux::wheel_binary(&script), Some(binary));
    let link = venv.path().join("linked-compiler");
    std::os::unix::fs::symlink(&script, &link).expect("symlink");
    assert!(
        super::linux::wheel_binary(&link).is_some(),
        "symlinked script"
    );
    // A venv upgraded in place: the old wheel must not win by directory order.
    write(
        "lib/python3.11/site-packages/iree/compiler/_mlir_libs/iree-compile",
        "ELF",
    );
    assert_eq!(super::linux::wheel_binary(&script), None, "ambiguous");
    let native = write("bin/iree-compile", "\x7fELF");
    assert_eq!(super::linux::wheel_binary(&native), None, "not a script");
}

/// Not a check of its own: the process that
/// `a_tool_dies_with_the_process_that_started_it` kills.
#[test]
fn helper_waits_on_a_long_tool() {
    if std::env::var_os(HELPER_ENV).is_none() {
        return;
    }
    let mut child = tool_command("sleep").arg("120").spawn().expect("sleep");
    println!("\ntool-pid={}", child.id());
    let _ = child.wait();
}

#[test]
fn a_tool_dies_with_the_process_that_started_it() {
    let mut parent = Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", HELPER_TEST, "--nocapture", "--test-threads=1"])
        .env(HELPER_ENV, "1")
        .stdout(Stdio::piped())
        .spawn()
        .expect("start the helper process");
    let stdout = BufReader::new(parent.stdout.take().expect("helper stdout"));
    let tool: u32 = stdout
        .lines()
        .map_while(Result::ok)
        .find_map(|line| line.strip_prefix("tool-pid=")?.trim().parse().ok())
        .expect("the helper prints its tool pid");
    assert!(is_running(tool), "the tool runs while its parent lives");
    // `Child::kill` is SIGKILL: no destructor of the helper runs.
    parent.kill().expect("kill the helper");
    parent.wait().expect("reap the helper");
    let deadline = Instant::now() + Duration::from_secs(5);
    while is_running(tool) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    let survived = is_running(tool);
    if survived {
        // SAFETY: `tool` is the child this test started.
        unsafe { libc::kill(tool as libc::pid_t, libc::SIGKILL) };
    }
    assert!(!survived, "the tool outlived its parent");
}
