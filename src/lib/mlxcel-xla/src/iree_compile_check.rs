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
    std::env::var_os("MLXCEL_XLA_IREE_COMPILE")
        .map(PathBuf::from)
        .or_else(|| option_env!("MLXCEL_XLA_IREE_COMPILE").map(PathBuf::from))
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
    let stem = format!("mlxcel-iree-compile-check-{tag}-{}", std::process::id());
    let mlir_path = std::env::temp_dir().join(format!("{stem}.mlir"));
    let vmfb_path = std::env::temp_dir().join(format!("{stem}.vmfb"));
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
    let _ = std::fs::remove_file(&mlir_path);
    let _ = std::fs::remove_file(&vmfb_path);
    Some(result)
}
