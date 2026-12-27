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

// Build script for mlxcel-xla.
//
// Default / `xla-backend`-only builds do NOTHING here: the crate is pure Rust
// stubs and needs no native toolchain, so CI (which has no IREE distribution)
// builds it unchanged. Only when the `iree` feature is on do we compile the C
// shim (`csrc/xla_iree.c`) against the prebuilt IREE runtime headers.
//
// The compiled shim object propagates to a dependent binary the normal way
// (`cc` emits `rustc-link-lib=static=xla_iree` + a search path, which DO carry to
// the final link). The IREE *runtime* archives, however, are linked with
// `--whole-archive` / `--start-group` ordering that can only be expressed with
// `cargo:rustc-link-arg`, and a dependency's link-args do NOT propagate to the
// binary that links it. So that recipe lives in the consuming binary's build
// script (the root `mlxcel` crate's `build.rs`, gated on `xla-iree`), not here.
//
// Set `IREE_DIST` to the extracted `iree-dist-<ver>-linux-<arch>` tree (it has
// `include/`, `lib/`, `bin/`). Use that same dist's `bin/iree-compile` to build
// the vmfbs at runtime so the bytecode and the linked runtime match.
use std::env;
use std::path::PathBuf;
use std::process::Command;

#[path = "../mlxcel-core/build_support/rocm_rpath.rs"]
mod rocm_rpath;

// Used by: Gemma3n QMV and the opt-in dense native 4-bit GEMV.
// A CUDA IREE runtime can still run ordinary f16 graphs without nvcc. An
// explicitly configured compiler takes precedence, including when unavailable.
fn cuda_nvcc() -> Result<PathBuf, String> {
    let candidate = if let Some(path) = env::var_os("NVCC") {
        PathBuf::from(path)
    } else {
        let conventional = PathBuf::from("/usr/local/cuda/bin/nvcc");
        if conventional.is_file() {
            conventional
        } else {
            PathBuf::from("nvcc")
        }
    };
    match Command::new(&candidate).arg("--version").output() {
        Ok(output) if output.status.success() => Ok(candidate),
        Ok(output) => Err(format!(
            "{} --version exited {}",
            candidate.display(),
            output.status
        )),
        Err(error) => Err(format!("{}: {error}", candidate.display())),
    }
}

/// Compile one CUDA kernel source to `compute_80` PTX in `OUT_DIR`.
fn compile_cuda_ptx(nvcc: &std::path::Path, source: &str, output_name: &str, what: &str) {
    let source = PathBuf::from(source);
    let output =
        PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR")).join(output_name);
    let mut command = Command::new(nvcc);
    command
        .arg("-ptx")
        .arg("--std=c++17")
        .arg("-O3")
        .arg("-arch=compute_80");
    let result = command
        .arg("-o")
        .arg(&output)
        .arg(&source)
        .output()
        .unwrap_or_else(|error| panic!("failed to run {}: {error}", nvcc.display()));
    if !result.status.success() {
        panic!(
            "failed to compile {what} PTX with {}:\n{}",
            nvcc.display(),
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

/// Build optional PTX artifacts. An absent compiler disables the artifacts,
/// not the CUDA runtime. A compiler that exists but rejects a source is a real
/// build failure and must not silently hide a broken kernel behind a fallback.
fn compile_cuda_kernels() {
    let nvcc = match cuda_nvcc() {
        Ok(nvcc) => nvcc,
        Err(reason) => {
            println!(
                "cargo:warning=CUDA IREE PTX omitted ({reason}); native 4-bit GEMV will fall back to f16; Gemma3n CUDA Q4 still requires nvcc"
            );
            return;
        }
    };
    compile_cuda_ptx(
        &nvcc,
        "csrc/gemma3n_qmv.cu",
        "gemma3n_qmv_sm80.ptx",
        "Gemma3n QMV",
    );
    compile_cuda_ptx(&nvcc, "csrc/qmv4.cu", "qmv4_sm80.ptx", "native 4-bit GEMV");
    println!("cargo:rustc-cfg=xla_iree_cuda_ptx");
}

fn add_iree_shim_sources(build: &mut cc::Build) {
    build
        .file("csrc/xla_iree.c")
        .file("csrc/xla_aux.c")
        .file("csrc/xla_local_task.c");
    // Test-only shim hooks (issue #2923) are compiled only for the crate's
    // `test-support` feature, which the root `test-utils` feature enables.
    if env::var_os("CARGO_FEATURE_TEST_SUPPORT").is_some() {
        build.define("MLXCEL_XLA_TEST_SUPPORT", None);
    }
    if env::var_os("CARGO_FEATURE_DIAGNOSTICS").is_some() {
        build.file("csrc/xla_diagnostic_flags.c");
    }
}

// Read back by `iree_identity::runtime_archive_identity`, which records the linked
// IREE runtime in every operator numeric contract (issue #3211). Hash the
// archive the consuming binary links so a runtime rebuild changes the identity
// even when the deployed binary no longer sees the build tree.
fn bake_runtime_archive_digest(archive: PathBuf) {
    use sha2::{Digest, Sha256};
    println!("cargo:rerun-if-changed={}", archive.display());
    let Ok(bytes) = std::fs::read(&archive) else {
        println!(
            "cargo:warning=IREE runtime archive {} is unreadable; the runtime identity falls back to the dist layout at run time",
            archive.display()
        );
        return;
    };
    let digest = Sha256::digest(&bytes);
    let hex = digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    println!("cargo:rustc-env=MLXCEL_XLA_IREE_RUNTIME_SHA256={hex}");
}

fn main() {
    // This crate's own test binaries link mlxcel-core, so they need the ROCm
    // rpath that a dependency's link args cannot give them (#1802).
    rocm_rpath::emit();

    println!("cargo:rerun-if-changed=csrc/xla_iree.c");
    println!("cargo:rerun-if-changed=csrc/xla_prefill_chunk.h");
    println!("cargo:rerun-if-changed=csrc/xla_pool_probe.h");
    println!("cargo:rerun-if-changed=csrc/xla_aux.c");
    println!("cargo:rerun-if-changed=csrc/xla_local_task.c");
    println!("cargo:rerun-if-changed=csrc/xla_local_task.h");
    println!("cargo:rerun-if-changed=csrc/xla_diagnostic_flags.c");
    println!("cargo:rerun-if-changed=csrc/gemma3n_qmv.cu");
    println!("cargo:rerun-if-changed=csrc/qmv4.cu");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=IREE_DIST");
    println!("cargo:rerun-if-env-changed=IREE_CUDA_HOME");
    println!("cargo:rerun-if-env-changed=IREE_CUDA_COMPILE");
    println!("cargo:rerun-if-env-changed=IREE_ROCM_HOME");
    println!("cargo:rerun-if-env-changed=IREE_ROCM_COMPILE");
    println!("cargo:rerun-if-env-changed=IREE_MACOS_HOME");
    println!("cargo:rerun-if-env-changed=IREE_MACOS_COMPILE");
    // cfg used by src/iree.rs to select the cuda/rocm iree-compile / device behavior.
    println!("cargo:rustc-check-cfg=cfg(xla_iree_cuda)");
    println!("cargo:rustc-check-cfg=cfg(xla_iree_cuda_ptx)");
    println!("cargo:rustc-check-cfg=cfg(xla_iree_rocm)");

    // Only build the native shim under the `iree` feature.
    if env::var_os("CARGO_FEATURE_IREE").is_none() {
        return;
    }

    // CUDA mode (GB10): build against a source-built cuda-enabled IREE runtime
    // (IREE_CUDA_HOME, the iree-cuda dir with src/ and build/) instead of the
    // prebuilt CPU/vulkan dist. Mutually exclusive with the IREE_DIST path: the
    // runtime version differs and the dist's iree-compile has no cuda codegen, so
    // vmfbs are compiled by a separate cuda-capable iree-compile
    // (IREE_CUDA_COMPILE, baked here / overridable at runtime). The runtime link
    // recipe lives in the root build.rs (link-args don't propagate); it reads
    // IREE_CUDA_HOME the same way. Headers are split across the source tree
    // (src/runtime/src) and the build tree (build/runtime/src, generated).
    if let Ok(home) = env::var("IREE_CUDA_HOME") {
        let home = PathBuf::from(home);
        let src_inc = home.join("src/runtime/src");
        let bld_inc = home.join("build/runtime/src");
        assert!(
            src_inc.join("iree/runtime/api.h").exists(),
            "IREE_CUDA_HOME={} is not an iree source+build tree (missing src/runtime/src/iree/runtime/api.h)",
            home.display()
        );
        let mut build = cc::Build::new();
        add_iree_shim_sources(&mut build);
        build
            .include(&src_inc)
            .include(&bld_inc)
            .define("XLA_GATE_CUDA", None)
            .compile("xla_iree");
        compile_cuda_kernels();
        bake_runtime_archive_digest(
            home.join("build/runtime/src/iree/runtime/libiree_runtime_unified.a"),
        );
        println!("cargo:rustc-cfg=xla_iree_cuda");
        if let Ok(ic) = env::var("IREE_CUDA_COMPILE") {
            println!("cargo:rustc-env=MLXCEL_XLA_IREE_COMPILE={ic}");
        }
        return;
    }

    // ROCm/HIP mode: build against a source-built HIP-enabled IREE runtime
    // (IREE_ROCM_HOME, produced by `scripts/iree/setup-rocm.sh`) paired with
    // the version-matched ROCm-capable `iree-compile` (`IREE_ROCM_COMPILE`,
    // baked here / overridable at runtime via `MLXCEL_XLA_IREE_COMPILE`).
    if let Ok(home) = env::var("IREE_ROCM_HOME") {
        let home = PathBuf::from(home);
        let src_inc = home.join("src/runtime/src");
        let bld_inc = home.join("build/runtime/src");
        assert!(
            src_inc.join("iree/runtime/api.h").exists(),
            "IREE_ROCM_HOME={} is not an iree source+build tree (missing \
             src/runtime/src/iree/runtime/api.h); run `make iree-rocm`",
            home.display()
        );
        let mut build = cc::Build::new();
        add_iree_shim_sources(&mut build);
        build
            .include(&src_inc)
            .include(&bld_inc)
            .define("XLA_GATE_ROCM", None)
            .compile("xla_iree");
        bake_runtime_archive_digest(
            home.join("build/runtime/src/iree/runtime/libiree_runtime_unified.a"),
        );
        println!("cargo:rustc-cfg=xla_iree_rocm");
        if let Ok(ic) = env::var("IREE_ROCM_COMPILE") {
            println!("cargo:rustc-env=MLXCEL_XLA_IREE_COMPILE={ic}");
        }
        return;
    }

    // macOS (Apple Silicon dev path). IREE publishes no macOS iree-dist (only
    // linux dists + python wheels), so the runtime is source-built like the CUDA
    // path and IREE_MACOS_HOME points at that iree source+build tree (src/ and
    // build/). The shim compiles against the in-tree runtime headers. The vmfbs
    // are lowered by the pinned macOS universal2 iree-compile (it has metal-spirv
    // codegen), set via IREE_MACOS_COMPILE (baked here) or MLXCEL_XLA_IREE_COMPILE
    // at runtime. The runtime link recipe (Apple ld -force_load + Metal
    // frameworks) lives in the root build.rs. scripts/iree/setup-macos.sh
    // produces this tree and prints the matching env.
    #[cfg(target_os = "macos")]
    if let Ok(home) = env::var("IREE_MACOS_HOME") {
        let home = PathBuf::from(home);
        let src_inc = home.join("src/runtime/src");
        let bld_inc = home.join("build/runtime/src");
        assert!(
            src_inc.join("iree/runtime/api.h").exists(),
            "IREE_MACOS_HOME={} is not an iree source+build tree (missing \
             src/runtime/src/iree/runtime/api.h); run scripts/iree/setup-macos.sh",
            home.display()
        );
        let mut build = cc::Build::new();
        add_iree_shim_sources(&mut build);
        build
            .include(&src_inc)
            .include(&bld_inc)
            .compile("xla_iree");
        bake_runtime_archive_digest(
            home.join("build/runtime/src/iree/runtime/libiree_runtime_unified.a"),
        );
        if let Ok(ic) = env::var("IREE_MACOS_COMPILE") {
            println!("cargo:rustc-env=MLXCEL_XLA_IREE_COMPILE={ic}");
        }
        return;
    }

    let dist = env::var("IREE_DIST").unwrap_or_else(|_| {
        panic!(
            "the `iree` feature is enabled but IREE_DIST is not set; point it at \
             the extracted iree-dist-<ver>-linux-<arch> tree (include/, lib/, bin/)"
        )
    });
    let dist = PathBuf::from(dist);
    let include = dist.join("include");
    assert!(
        include.join("iree/runtime/api.h").exists(),
        "IREE_DIST={} does not look like an iree-dist tree (missing include/iree/runtime/api.h)",
        dist.display()
    );

    let mut build = cc::Build::new();
    add_iree_shim_sources(&mut build);
    build.include(&include).compile("xla_iree");
    bake_runtime_archive_digest(dist.join("lib/libiree_runtime_unified.a"));

    // Bake the dist path so the session can find `bin/iree-compile` at runtime
    // (a runtime `IREE_DIST` env var still takes precedence). The vmfb must be
    // compiled by the same dist whose runtime is linked into the binary.
    println!("cargo:rustc-env=MLXCEL_XLA_IREE_DIST={}", dist.display());
}
