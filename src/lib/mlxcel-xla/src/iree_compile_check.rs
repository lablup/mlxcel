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

//! Test-only lookup of the `iree-compile` that compile-dependent tests need,
//! with one skip rule for all of them, plus the check that a custom-dispatch
//! module compiles for CUDA (issues #4192 and #4247).
//!
//! A test that finds no compiler skips, and libtest reports a skip as a pass.
//! CI sets `MLXCEL_REQUIRE_IREE=1`, which turns each of those skips into a
//! failure that names what is missing.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Set (to anything but `0`) to fail a compile-dependent test instead of
/// skipping it. The rule matches `MLXCEL_REQUIRE_MODELS`.
const REQUIRE_IREE_ENV: &str = "MLXCEL_REQUIRE_IREE";
const COMPILER_ENV: &str = "MLXCEL_XLA_IREE_COMPILE";
const NVIDIA_DRIVER: &str = "/proc/driver/nvidia/version";

/// The compiler the runtime falls back to when `MLXCEL_XLA_IREE_COMPILE` is
/// unset: the one baked at build time, or the dist's own. A build without the
/// `iree` feature has neither.
fn built_in_compiler() -> Option<PathBuf> {
    #[cfg(feature = "iree")]
    {
        crate::iree::iree_compile_bin().ok()
    }
    #[cfg(not(feature = "iree"))]
    {
        None
    }
}

/// The compiler to use, or why there is none.
fn find_compiler(
    env: impl Fn(&str) -> Option<OsString>,
    built_in: Option<PathBuf>,
) -> Result<PathBuf, String> {
    let compiler = env(COMPILER_ENV)
        .map(|raw| match raw.to_str() {
            // The runtime trims the value too.
            Some(text) => PathBuf::from(text.trim()),
            None => PathBuf::from(raw),
        })
        .filter(|path| !path.as_os_str().is_empty())
        .or(built_in)
        .ok_or_else(|| format!("no iree-compile: set {COMPILER_ENV}"))?;
    if compiler.is_file() {
        Ok(compiler)
    } else {
        Err(format!(
            "no iree-compile at {}: set {COMPILER_ENV}",
            compiler.display()
        ))
    }
}

/// `compiler` when it lists the CUDA backend on a host with an NVIDIA driver.
fn check_cuda(compiler: PathBuf, driver: &Path) -> Result<PathBuf, String> {
    if !driver.exists() {
        return Err(format!("no NVIDIA driver ({} is absent)", driver.display()));
    }
    let out = crate::tool_process::tool_command(&compiler)
        .arg("--iree-hal-list-target-backends")
        .output()
        .map_err(|error| format!("run {}: {error}", compiler.display()))?;
    if !out.status.success() {
        return Err(format!(
            "{} cannot list its backends ({}): {}",
            compiler.display(),
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    if String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .any(|backend| backend == "cuda")
    {
        Ok(compiler)
    } else {
        Err(format!("{} has no cuda backend", compiler.display()))
    }
}

/// `found`, or `None` after printing why `what` is skipped.
///
/// # Panics
/// When `env` sets `MLXCEL_REQUIRE_IREE`, instead of returning `None`.
fn found_or_skip<T>(
    what: &str,
    found: Result<T, String>,
    env: impl Fn(&str) -> Option<OsString>,
) -> Option<T> {
    match found {
        Ok(found) => Some(found),
        Err(reason) => {
            assert!(
                env(REQUIRE_IREE_ENV).is_none_or(|value| value == "0"),
                "{REQUIRE_IREE_ENV} is set, so {what} must not skip: {reason}"
            );
            eprintln!("skipped {what}: {reason}");
            None
        }
    }
}

fn process_env(name: &str) -> Option<OsString> {
    std::env::var_os(name)
}

/// The `iree-compile` the runtime would use. `None` means the caller skips.
pub(crate) fn compiler_or_skip(what: &str) -> Option<PathBuf> {
    found_or_skip(
        what,
        find_compiler(process_env, built_in_compiler()),
        process_env,
    )
}

/// [`compiler_or_skip`] for a compile with the production `cuda` target flags,
/// which also needs an NVIDIA driver and a compiler with the CUDA backend.
pub(crate) fn cuda_compiler_or_skip(what: &str) -> Option<PathBuf> {
    found_or_skip(
        what,
        find_compiler(process_env, built_in_compiler())
            .and_then(|compiler| check_cuda(compiler, Path::new(NVIDIA_DRIVER))),
        process_env,
    )
}

/// Apply the same skip rule to a build capability: `false` means the caller
/// skips because of `reason`.
#[cfg(feature = "iree")]
pub(crate) fn available_or_skip(what: &str, available: bool, reason: &str) -> bool {
    let found = available.then_some(()).ok_or_else(|| reason.to_string());
    found_or_skip(what, found, process_env).is_some()
}

/// Compile `mlir` for the CUDA target. Returns `None` (the caller skips) when
/// no pinned compiler is available, else the compile outcome with stderr on
/// failure. No device is needed: this stops at the vmfb.
///
/// The custom-dispatch emitters write `hal.executable.source` and
/// `hal.executable.export` as text, so a dialect change in IREE (3.14 made the
/// inherent `objects` and `workgroup_size` attributes properties-only) breaks
/// them without any Rust-side signal. Compiling the emitted text is the only
/// check that catches it.
#[cfg(xla_iree_cuda_ptx)]
pub(crate) fn compile_for_cuda(tag: &str, mlir: &str) -> Option<Result<(), String>> {
    let compiler = compiler_or_skip(tag)?;
    let dir = match tempfile::TempDir::new() {
        Ok(dir) => dir,
        Err(error) => return Some(Err(format!("create temp dir: {error}"))),
    };
    let mlir_path = dir.path().join(format!("{tag}.mlir"));
    let vmfb_path = dir.path().join(format!("{tag}.vmfb"));
    let result = (|| {
        std::fs::write(&mlir_path, mlir)
            .map_err(|error| format!("write {}: {error}", mlir_path.display()))?;
        let output = crate::tool_process::tool_command(&compiler)
            .arg("--iree-input-type=stablehlo")
            .arg("--iree-hal-target-device=cuda")
            .arg("--iree-cuda-target=sm_80")
            .arg(&mlir_path)
            .arg("-o")
            .arg(&vmfb_path)
            .output()
            .map_err(|error| format!("run {}: {error}", compiler.display()))?;
        if output.status.success() {
            Ok(())
        } else {
            Err(format!(
                "iree-compile failed for {tag}:\n{}",
                String::from_utf8_lossy(&output.stderr)
            ))
        }
    })();
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An environment holding exactly `vars`.
    fn env<'a>(vars: &'a [(&str, &str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| OsString::from(value))
        }
    }

    fn resolve(vars: &[(&str, &str)], built_in: Option<PathBuf>) -> Option<PathBuf> {
        found_or_skip("probe", find_compiler(env(vars), built_in), env(vars))
    }

    #[test]
    #[should_panic(
        expected = "MLXCEL_REQUIRE_IREE is set, so probe must not skip: no iree-compile"
    )]
    fn a_required_compiler_that_is_not_configured_fails() {
        resolve(&[(REQUIRE_IREE_ENV, "1")], None);
    }

    #[test]
    #[should_panic(expected = "no iree-compile at /nonexistent/iree-compile")]
    fn a_required_compiler_that_is_not_on_disk_fails() {
        resolve(
            &[
                (REQUIRE_IREE_ENV, "1"),
                (COMPILER_ENV, "/nonexistent/iree-compile"),
            ],
            None,
        );
    }

    #[test]
    fn a_missing_compiler_skips_when_not_required() {
        assert_eq!(resolve(&[], None), None);
        assert_eq!(resolve(&[(REQUIRE_IREE_ENV, "0")], None), None);
    }

    #[test]
    fn the_runtime_compiler_wins_over_the_built_in_one() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let path = file.path();
        let vars = [(COMPILER_ENV, path.to_str().unwrap())];
        let other = Some(PathBuf::from("/nonexistent/iree-compile"));
        assert_eq!(resolve(&vars, other).as_deref(), Some(path));
        let padded = format!(" {} ", path.display());
        assert_eq!(
            resolve(&[(COMPILER_ENV, &padded)], None).as_deref(),
            Some(path)
        );
        assert_eq!(
            resolve(&[(COMPILER_ENV, "")], Some(path.to_path_buf())).as_deref(),
            Some(path)
        );
    }
    #[test]
    fn a_cuda_compile_names_a_missing_driver() {
        let reason = check_cuda(PathBuf::from("/bin/true"), Path::new("/nonexistent/driver"));
        let reason = reason.unwrap_err();
        assert!(reason.contains("no NVIDIA driver"), "{reason}");
    }

    /// `/bin/sh` stands in for a compiler: it rejects the listing flag.
    #[cfg(unix)]
    #[test]
    fn a_cuda_compile_names_a_compiler_that_cannot_list_backends() {
        let reason = check_cuda(PathBuf::from("/bin/sh"), Path::new("/")).unwrap_err();
        assert!(reason.contains("cannot list its backends"), "{reason}");
    }
}
