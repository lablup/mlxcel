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

//! Test-only check that an emitted MLIR module parses and compiles with the
//! pinned CUDA `iree-compile` (issue #4192).
//!
//! The custom-dispatch emitters write `hal.executable.source` and
//! `hal.executable.export` as text, so a dialect change in IREE (3.14 made the
//! inherent `objects` and `workgroup_size` attributes properties-only) breaks
//! them without any Rust-side signal. Compiling the emitted text is the only
//! check that catches it.

use std::path::PathBuf;
use std::process::Command;

/// The `iree-compile` the runtime would use: `MLXCEL_XLA_IREE_COMPILE` at run
/// time, else the one baked at build time. `None` when neither is set.
fn pinned_compiler() -> Option<PathBuf> {
    crate::iree::iree_compile_bin()
        .ok()
        .filter(|path| path.exists())
}

/// Compile `mlir` for the CUDA target. Returns `None` (the caller skips) when
/// no pinned compiler is available, else the compile outcome with stderr on
/// failure. No device is needed: this stops at the vmfb.
pub(crate) fn compile_for_cuda(tag: &str, mlir: &str) -> Option<Result<(), String>> {
    let Some(compiler) = pinned_compiler() else {
        eprintln!("skipping {tag}: no MLXCEL_XLA_IREE_COMPILE (runtime or baked)");
        return None;
    };
    let dir = match tempfile::TempDir::new() {
        Ok(dir) => dir,
        Err(error) => return Some(Err(format!("create temp dir: {error}"))),
    };
    let mlir_path = dir.path().join(format!("{tag}.mlir"));
    let vmfb_path = dir.path().join(format!("{tag}.vmfb"));
    let result = (|| {
        std::fs::write(&mlir_path, mlir)
            .map_err(|error| format!("write {}: {error}", mlir_path.display()))?;
        let output = Command::new(&compiler)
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
