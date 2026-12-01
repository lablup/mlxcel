// Copyright 2026 Lablup Inc.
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

//! ROCm runpath emission, shared by every crate that links a ROCm build
//! (#1802, #3594).
//!
//! `mlxcel-core` links the ROCm shared libraries, but a dependency's
//! `cargo:rustc-link-arg` does not reach the crates that link it, and ROCm
//! installs do not always register their library directory with the dynamic
//! loader. Without a search path of their own, the test and binary targets of
//! `mlxcel`, `mlxcel-surgery` and `mlxcel-xla` build and then fail to start
//! with "libamdhip64.so.7: cannot open shared object file".
//!
//! Every such crate calls [`emit`] from its own build script, and
//! `mlxcel-core/build.rs` passes [`link_arg`] for its own tests. The default
//! must stay in step with `rocm_path` in `src/lib/mlxcel-core/build.rs`.
//!
//! The entry is DT_RUNPATH (`--enable-new-dtags`) holding
//! `$ORIGIN/../lib:<ROCM_PATH>/lib`, so the dynamic loader looks for ROCm in
//! this order (#3594):
//!
//! 1. `LD_LIBRARY_PATH`, which a launcher sets to point the binary at a ROCm
//!    runtime bundle in a directory of its own. glibc searches DT_RPATH before
//!    `LD_LIBRARY_PATH` and DT_RUNPATH after it, which is why this is not
//!    DT_RPATH any more: DT_RPATH made `/opt/rocm/lib` impossible to redirect.
//! 2. `bin/../lib`, a runtime bundle extracted into the binary's own prefix
//!    (`scripts/package_linux_rocm_runtime.py --add-binary`).
//! 3. The system ROCm the binary was built against (`<ROCM_PATH>/lib`,
//!    `/opt/rocm/lib` by default), always the last entry, so a binary with
//!    no bundle anywhere runs against it exactly as before.
//!
//! DT_RPATH was chosen in #1802 for `dlopen("libamdhip64.so")` in IREE's
//! statically linked HIP HAL driver (`IREE_ROCM_HOME`). glibc resolves a
//! `dlopen` with the DT_RUNPATH of the object that calls it, and that code
//! is linked into the executable, so the executable's DT_RUNPATH serves it
//! too (checked with `LD_DEBUG=libs` on an `IREE_ROCM_HOME` build, #3594).
//! What DT_RUNPATH does not do is apply to the dependencies of the ROCm
//! libraries; those carry their own `$ORIGIN` DT_RPATH, so they resolve
//! beside whichever `libamdhip64` was loaded.

use std::env;
use std::path::{Path, PathBuf};

/// The `-Wl` link argument that sets the DT_RUNPATH for a ROCm build whose
/// library directory is `rocm_lib` (`<ROCM_PATH>/lib`).
///
/// `$ORIGIN` reaches the linker verbatim: Cargo passes link arguments to the
/// compiler driver without a shell.
pub fn link_arg(rocm_lib: &Path) -> String {
    format!(
        "-Wl,--enable-new-dtags,-rpath,$ORIGIN/../lib:{}",
        rocm_lib.display()
    )
}

/// Add the ROCm runpath to this crate's link arguments when the `rocm`
/// feature is on. A no-op otherwise, so Apple Silicon, CUDA and CI builds are
/// unaffected.
pub fn emit() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=IREE_ROCM_HOME");
    let has_rocm_feature = env::var_os("CARGO_FEATURE_ROCM").is_some();
    let has_iree_rocm = env::var_os("IREE_ROCM_HOME")
        .filter(|p| !p.is_empty())
        .is_some();
    if !has_rocm_feature && !has_iree_rocm {
        return;
    }
    let rocm = env::var_os("ROCM_PATH")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/opt/rocm"));
    println!("cargo:rustc-link-arg={}", link_arg(&rocm.join("lib")));
}

#[cfg(test)]
mod tests {
    use super::link_arg;
    use std::path::Path;

    #[test]
    fn link_arg_is_a_runpath_with_the_bundle_before_the_system_rocm() {
        assert_eq!(
            link_arg(Path::new("/opt/rocm/lib")),
            "-Wl,--enable-new-dtags,-rpath,$ORIGIN/../lib:/opt/rocm/lib"
        );
    }

    #[test]
    fn runpath_searches_the_bundle_first_and_the_system_rocm_last() {
        // LD_LIBRARY_PATH comes before any DT_RUNPATH entry; within the
        // runpath the bundle in the binary's prefix comes first and the
        // system ROCm stays as the final fallback (#3594).
        let arg = link_arg(Path::new("/opt/rocm/lib"));
        let runpath = arg
            .strip_prefix("-Wl,--enable-new-dtags,-rpath,")
            .expect("one -rpath with new dtags");
        let entries: Vec<&str> = runpath.split(':').collect();
        assert_eq!(entries, ["$ORIGIN/../lib", "/opt/rocm/lib"]);
        assert_eq!(entries.first(), Some(&"$ORIGIN/../lib"));
        assert_eq!(entries.last(), Some(&"/opt/rocm/lib"));
    }

    #[test]
    fn link_arg_follows_rocm_path() {
        assert_eq!(
            link_arg(Path::new("/srv/rocm-10.1/lib")),
            "-Wl,--enable-new-dtags,-rpath,$ORIGIN/../lib:/srv/rocm-10.1/lib"
        );
    }

    #[test]
    fn link_arg_never_asks_for_dt_rpath() {
        // DT_RPATH is searched before LD_LIBRARY_PATH, so a launcher could not
        // point the binary at a runtime bundle (#3594).
        assert!(!link_arg(Path::new("/opt/rocm/lib")).contains("disable-new-dtags"));
    }
}
