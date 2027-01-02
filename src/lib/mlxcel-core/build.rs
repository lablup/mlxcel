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

// Build script for mlx-cxx
// This builds the MLX C++ library and the cxx bridge

use cmake::Config;
use std::{
    env,
    path::{Path, PathBuf},
};

// Shared backend selection for CMake and the runtime-control bridge.
#[path = "build_support/metal_backend.rs"]
mod metal_backend;

// Single-source-of-truth resolution and verification of the pinned MLX commit.
// Shared by path (not by dependency) with `mlxcel-mlx-pin`, which unit-tests it
// without dragging in an MLX build; see that crate's manifest for the reason.
#[path = "build_support/mlx_pin.rs"]
mod mlx_pin;

// Whether the CUDA JIT PTX disk cache's test-only hooks are compiled in, from
// the Cargo profile directory (#2765). Unit-tested by `mlxcel-mlx-pin`.
#[path = "build_support/ptx_cache_test_hooks.rs"]
mod ptx_cache_test_hooks;

// Build gate and artifact staging for the experimental cuda-oxide fused
// RMSNorm route (#2833). Unit-tested by `mlxcel-mlx-pin`.
#[path = "build_support/cuda_oxide_fused_norm.rs"]
mod cuda_oxide_fused_norm;

// Native Windows CUDA toolkit layout and delay-load link arguments (#58).
// Shared by path with the root build script, which emits the same link
// arguments for mlxcel's own binaries. A `rocm` build compiles it too, for the
// `cmake_path` helper windows_rocm reuses; the CUDA-only items are unused then.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[path = "build_support/windows_cuda.rs"]
mod windows_cuda;

// Native Windows ROCm SDK layout and `amdgpu-arch` detection (#2601), the
// `rocm` counterpart of windows_cuda.
#[cfg(feature = "rocm")]
#[path = "build_support/windows_rocm.rs"]
mod windows_rocm;

// The ROCm DT_RUNPATH link argument (#1802, #3594), shared by path with the
// root, mlxcel-surgery and mlxcel-xla build scripts; only `link_arg` is used
// here, for this crate's own test and example binaries.
#[cfg(feature = "rocm")]
#[allow(dead_code)]
#[path = "build_support/rocm_rpath.rs"]
mod rocm_rpath;

/// SHA-256 over the native sources this crate builds, by path relative to the
/// checkout. A measured precision selection is bound to it, because two builds
/// of one mlxcel version can hold different kernels (#4588).
///
/// It needs no rerun rule of its own: a source that does not trigger a rerun
/// is not recompiled either, so the value describes what is in the library.
fn kernel_sources_sha256(manifest_dir: &Path) -> String {
    use sha2::{Digest, Sha256};
    let root = manifest_dir.join("..");
    let mut pending: Vec<PathBuf> = [
        "mlxcel-core/cpp",
        "mlxcelverse/CMakeLists.txt",
        "mlxcelverse/kernels",
        "mlxcelverse/overlays",
    ]
    .iter()
    .map(PathBuf::from)
    .collect();
    let mut files = Vec::new();
    while let Some(relative) = pending.pop() {
        let path = root.join(&relative);
        if path.is_dir() {
            let entries = std::fs::read_dir(&path)
                .unwrap_or_else(|e| panic!("mlxcel-core: read {}: {e}", path.display()));
            pending.extend(entries.flatten().map(|e| relative.join(e.file_name())));
        } else {
            files.push(relative);
        }
    }
    let mut files: Vec<(String, PathBuf)> = files
        .into_iter()
        .map(|f| (f.to_string_lossy().replace('\\', "/"), f))
        .collect();
    files.sort();
    let mut hash = Sha256::new();
    for (name, relative) in files {
        let path = root.join(relative);
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("mlxcel-core: read {}: {e}", path.display()));
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");

    // The pinned MLX commit has exactly one home: GIT_TAG in
    // ../mlxcelverse/CMakeLists.txt, which is what CMake actually fetches. Resolve
    // it once, here, before anything compares against it. Everything below
    // (the _deps/ purge decision, the MLXCEL_MLX_COMMIT export, the post-build
    // HEAD verification and the cache marker) consumes this one value, so they
    // cannot disagree with each other or with the tag that was fetched (#1047).
    let mlx_commit = match mlx_pin::read_pinned_commit(&manifest_dir) {
        Ok(commit) => commit,
        Err(err) => panic!("mlxcel-core: {err}"),
    };

    // Expose the pinned MLX commit to the crate so the runtime can scope the
    // persistent CUDA PTX cache directory by it (see ensure_persistent_ptx_cache).
    println!("cargo:rustc-env=MLXCEL_MLX_COMMIT={mlx_commit}");
    println!(
        "cargo:rustc-env=MLXCEL_KERNEL_SOURCES_SHA256={}",
        kernel_sources_sha256(&manifest_dir)
    );

    // Resolve the CUDA architecture list once, before CMake runs, and record it
    // in the crate so the binary knows what it was compiled for and not only
    // what it is running on (#1537). Empty off CUDA. `hardware.rs` compares this
    // against the running device's compute capability at device init, which is
    // what turns "released x86_64 archive silently fails to load on a V100" into
    // a named error naming both the device and this list.
    let cuda_arch = resolve_cuda_architectures();
    println!("cargo:rustc-env=MLXCEL_CUDA_ARCHITECTURES={cuda_arch}");

    // The ROCm counterpart (#1802): the HIP `gfx` targets this build compiles
    // MLX device code for, recorded the same way so the runtime can name both
    // the device and this list when they disagree. Empty off ROCm.
    reject_conflicting_gpu_features();
    let rocm_arch = resolve_rocm_architectures();
    println!("cargo:rustc-env=MLXCEL_ROCM_ARCHITECTURES={rocm_arch}");

    // The PTX disk cache's test-only hook (MLXCEL_PTX_CACHE_TEST_TMP_SUFFIX in
    // the jit_module.cpp overlay) is compiled in for the `debug` and
    // `test-fast` profiles only, never for `release`, so a shipped binary
    // ignores the variable (#2765). The crate learns the decision through a
    // cfg, which `cuda_arch::PTX_CACHE_TEST_HOOKS` exposes to the tests.
    let ptx_cache_test_hooks =
        cfg!(feature = "cuda") && ptx_cache_test_hooks::test_hooks_enabled(&out_dir);
    println!("cargo:rustc-check-cfg=cfg(mlxcel_ptx_cache_test_hooks)");
    if ptx_cache_test_hooks {
        println!("cargo:rustc-cfg=mlxcel_ptx_cache_test_hooks");
    }

    // Experimental cuda-oxide fused RMSNorm route (#2833), off unless the
    // build sets MLXCEL_BUILD_CUDA_OXIDE_FUSED_NORM. When on, the committed
    // PTX is checked against its manifests and staged under OUT_DIR for the
    // crate to embed; a mismatch fails the build here. An environment
    // variable rather than a Cargo feature, so toggling it keeps OUT_DIR and
    // the MLX build in it (see build_support/cuda_oxide_fused_norm.rs).
    let cuda_oxide_fused_norm = stage_cuda_oxide_fused_norm(&manifest_dir, &out_dir);
    println!("cargo:rustc-check-cfg=cfg(mlxcel_cuda_oxide_fused_norm)");
    if cuda_oxide_fused_norm {
        println!("cargo:rustc-cfg=mlxcel_cuda_oxide_fused_norm");
    }

    // Resolve once for both CMake and the bridge. On macOS a plain Cargo
    // build enables Metal even without the optional `metal` feature (#1988).
    let metal_override = env::var("MLXCEL_BUILD_METAL").ok();
    let metal_backend =
        metal_backend::resolve_metal_backend(cfg!(target_os = "macos"), metal_override.as_deref())
            .unwrap_or_else(|error| panic!("{error}"));

    // The Windows MSVC toolkit layout, resolved once for CMake, the bridge and
    // the link step. `None` off Windows, where the Linux paths below apply.
    #[cfg(feature = "cuda")]
    let windows_cuda = windows_cuda::layout_from_env();

    // Build MLX using cmake
    let mlx_dst = build_mlx(
        &mlx_commit,
        &cuda_arch,
        &rocm_arch,
        metal_backend,
        ptx_cache_test_hooks,
        #[cfg(feature = "cuda")]
        windows_cuda.as_ref(),
    );
    // Verify what actually landed on disk before blessing it. CMake reuses an
    // already-populated _deps/mlx-src rather than re-running FetchContent, so a
    // checkout restored from a CI cache or seeded by hand can disagree with the
    // pin without anything upstream of here noticing.
    verify_fetched_mlx_head(&out_dir, &mlx_commit);
    mark_mlx_cache_valid(&out_dir, &mlx_commit);
    let mlx_include = mlx_dst.join("build/include");
    let mlx_lib = mlx_dst.join("build/lib");

    // Build the cxx bridge with optimization flags
    let mut bridge = cxx_build::bridge("src/lib.rs");
    bridge
        .file("cpp/mlx_cxx_bridge.cpp")
        // Bridge implementation split out of mlx_cxx_bridge.cpp by domain
        // (shared helpers in cpp/mlx_cxx_internal.h): fused decode Metal
        // kernels, the NemotronH full-forward path, and safetensors loading +
        // Metal 4 / turbo / paged attention launchers.
        .file("cpp/mlx_cxx_kernels.cpp")
        .file("cpp/mlx_cxx_nemotron.cpp")
        .file("cpp/mlx_cxx_ext.cpp")
        // Native sliding-window causal SDPA entry and the fused-kernel
        // dispatch probe (issue #2621).
        .file("cpp/mlx_cxx_window_sdpa.cpp")
        .file("cpp/mlx_cxx_one_bit.cpp")
        .file("cpp/mlx_cxx_objects.cpp")
        // Test-only compiled-vs-eager probe for fused input casts (#1792).
        .file("cpp/mlx_cxx_compile_probe.cpp")
        // Fused Sparse-V SDPA kernel launcher. Lives under
        // `src/lib/mlxcelverse/kernels/` so the MLX-upstream-commit upgrade
        // checklist ("Bumping the MLX upstream pin" in CONTRIBUTING.md)
        // treats this directory as in-scope.
        // Resolves which GPU backend the custom kernels target (issue
        // #1803). Shared by the bridge and every kernels/ launcher.
        .file("../mlxcelverse/kernels/gpu_backend.cpp")
        // The one place a fused kernel chooses its per-backend port (#1801).
        .file("../mlxcelverse/kernels/kernel_port.cpp")
        .file("../mlxcelverse/kernels/sparse_v_sdpa.cpp")
        // Fused tanh-GELU real Metal port launcher (#2857). Lives under
        // `src/lib/mlxcelverse/kernels/` so the MLX-upstream-commit upgrade
        // checklist ("Bumping the MLX upstream pin" in CONTRIBUTING.md)
        // treats this directory as in-scope. Forwards
        // `mlxcel::turbo::fused_gelu_tanh_f32` into the cxx-bridge ABI.
        .file("../mlxcelverse/kernels/gelu_tanh_f32.cpp")
        // Fused DeepSeek-V4 HyperConnection gate, collapse and expand, Metal
        // only.
        .file("../mlxcelverse/kernels/hyper_connection.cpp")
        // Fused absorbed-MLA single-query decode attention (#3121), Metal
        // only. Forwards `mlxcel::turbo::mla_absorbed_decode` into the
        // cxx-bridge ABI.
        .file("../mlxcelverse/kernels/mla_absorbed_decode.cpp")
        // Inkling 2 Mini short convolution, attention head preparation and
        // grouped expert matvec kernels (#3359), Metal only.
        .file("../mlxcelverse/kernels/inkling2_kernels.cpp")
        .file("../mlxcelverse/kernels/inkling2_grouped_experts.cpp")
        .file("../mlxcelverse/kernels/row_invariant_matvec.cpp")
        // Row-invariant affine quantized product (#4185); its Metal eval
        // lives in the quantized.cpp overlay.
        .file("../mlxcelverse/kernels/row_invariant_qmv.cpp")
        // Multi-row dense product with the bytes of MLX's one-row CUDA gemv
        // (#3912), CUDA only.
        .file("../mlxcelverse/kernels/gemv_rows.cpp")
        // Fused Turbo4Delegated cold-V weighted-sum kernel
        // launcher. Reads the packed cold V directly so the dequantised
        // FP16 cold body never materialises in global memory; the host
        // pairs this with a hot-V matmul to produce the final SDPA output.
        .file("../mlxcelverse/kernels/turbo4_delegated_sdpa.cpp")
        // Fused paged-attention decode kernel launcher (epic #116 Phase 6,
        // #123). Reads scattered KV blocks out of the global pool via a block
        // table with no separate gather copy; the gather-then-SDPA path stays
        // the correctness reference and fallback.
        .file("../mlxcelverse/kernels/turbo_packed_attention.cpp")
        .file("../mlxcelverse/kernels/paged_attention.cpp")
        // Paged-attention decode v2 (#898): CSR page table plus cross-CTA
        // split-KV in `paged_attention_v2.cpp`, and the variable-length
        // attention-state merge kernel in `paged_attention_v2_merge.cpp`. The
        // merge half is split out because the cascade issue #903 reuses it
        // unchanged. v1 above stays intact and remains the default path.
        .file("../mlxcelverse/kernels/paged_attention_v2.cpp")
        .file("../mlxcelverse/kernels/paged_attention_v2_merge.cpp")
        // Single-query paged decode on CUDA: the dense SDPA overlay's
        // split/combine kernels addressed through the page table.
        .file("../mlxcelverse/kernels/paged_decode_split.cpp")
        // Softmax-free Gumbel-max categorical sampling kernel launcher (#900).
        // Replaces the `random::categorical` normalization pass plus the
        // `argpartition` sort on the no-filter sampling path with one
        // index-carrying max reduction over the vocabulary.
        .file("../mlxcelverse/kernels/sampling.cpp")
        // Sorting-free top-k / top-p / min-p sampling by dual-pivot rejection
        // (#901). Replaces the `argpartition` + `argsort` + `cumsum` filter
        // chain with a shrinking probability interval resolved by two pivots
        // per vocabulary sweep.
        .file("../mlxcelverse/kernels/sampling_rejection.cpp")
        .file("../mlxcelverse/kernels/sampling_topk.cpp")
        // Fused residual-add + RMSNorm and fused q/k RoPE + KV-append-layout
        // decode kernel launchers (#905). Both are two/three-output custom
        // kernels: MLX arrays are immutable from the graph's perspective, so
        // the in-place residual update and the append payload are returned as
        // values rather than written through.
        .file("../mlxcelverse/kernels/fused_norm.cpp")
        // Fused Gemma sandwich norms (post-attention norm, residual add and
        // pre-feed-forward norm; post-feed-forward norm, residual add and
        // layer scalar), CUDA only.
        .file("../mlxcelverse/kernels/gemma_norm.cpp")
        .file("../mlxcelverse/kernels/head_norm_rope.cpp")
        // Per-row-bucket launch tactics the launchers above consult.
        .file("../mlxcelverse/kernels/kernel_tactics.cpp")
        .file("../mlxcelverse/kernels/fused_rope_append.cpp")
        // In-place decode KV row write (#1959): a primitive whose output
        // adopts the cache buffer, since slice_update copies it whole while the
        // previous pipelined step still references it.
        .file("../mlxcelverse/kernels/kv_inplace_write.cpp")
        // In-place indexed KV row write for a batched decode step (#3665).
        // Its CUDA port includes MLX's CUDA backend headers, which the include
        // paths added below for a CUDA build make reachable; every other build
        // compiles the refusing stub.
        .file("../mlxcelverse/kernels/kv_inplace_scatter.cpp")
        .file("../mlxcelverse/kernels/step_inputs.cpp")
        // Whole-step CUDA graph capture and replay (#3668); a refusing stub
        // on every build without the CUDA backend.
        .file("../mlxcelverse/kernels/step_graph.cpp")
        // C shim over the `qmm_naive` CTA tile selector (#1541), so
        // `qmm_naive_tile_tests.rs` can sweep the shipped selection function on
        // the host. The selector is pure integer arithmetic with no CUDA in it,
        // and the sm_80+ non-regression claim it carries has to be checkable on
        // a machine with no NVIDIA hardware, so this is not gated on `cuda`.
        .file("cpp/qmm_naive_tile_probe.cpp")
        // C shim over the grouped GEMM CUTLASS architecture tag selection
        // (#1544), so `grouped_gemm_arch_tests.rs` can enumerate the shipped
        // decision on the host. Same reasoning as the selector above: the
        // decision is a pure function of the compute capability major version,
        // and its "sm_80 and later are untouched" claim has to be checkable on
        // a machine with no Ampere-or-later part, so this is not gated on
        // `cuda`.
        .file("cpp/grouped_gemm_arch_probe.cpp")
        .include(&mlx_include)
        .include("cpp")
        .include("../mlxcelverse/kernels");
    if target_msvc {
        // MSVC drops the GCC/Clang spellings below with a D9002 warning, so
        // MLX's required C++20 would never be set (#58). Mirror the options
        // MLX puts on its own target: the PUBLIC define and warning
        // suppressions its headers need, /bigobj for the heavily templated
        // bridge translation units, and the conforming preprocessor.
        bridge
            .flag("/std:c++20")
            .flag("/EHsc")
            .flag("/bigobj")
            .flag("/Zc:preprocessor")
            .flag("/Zc:__cplusplus")
            .flag("/utf-8")
            .flag("/wd4244")
            .flag("/wd4267")
            .flag("/wd4068")
            // MLX is linked as a static library; without this, `MLX_API`
            // expands to `__declspec(dllimport)` on Windows and every MLX
            // symbol the bridge references goes unresolved (LNK2019).
            .define("MLX_STATIC", None)
            .define("NOMINMAX", None)
            .define("WIN32_LEAN_AND_MEAN", None)
            .define(
                "_SILENCE_CXX20_OLD_SHARED_PTR_ATOMIC_SUPPORT_DEPRECATION_WARNING",
                None,
            );
    } else {
        bridge
            .flag_if_supported("-std=c++20")
            .flag_if_supported("-Wno-unused-parameter")
            .flag_if_supported("-Wno-deprecated-declarations")
            // MLX v0.31.0 triggers a Clang deprecated-copy warning from bf16.h when
            // included by the generated cxx bridge, so suppress it for all profiles.
            .flag_if_supported("-Wno-deprecated-copy");
        // GCC on AArch64 emits a historical GCC 10.1 calling-convention
        // note for std::pair in MLX headers in every translation unit.
        if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
            && bridge.get_compiler().is_like_gnu()
        {
            bridge.flag_if_supported("-Wno-psabi");
        }
    }

    // Used by: QMV exactness retry and decode command-buffer budget controls.
    // These symbols exist precisely when CMake builds the Metal backend.
    // Cargo's optional feature is not that condition: macOS defaults to Metal,
    // while MLXCEL_BUILD_METAL=OFF explicitly disables it even with the feature.
    if metal_backend {
        bridge.define("MLXCEL_BRIDGE_METAL_BACKEND", None);
    }

    // Same shape for ROCm: `mlx/backend/rocm/rocm.h` ships in the ROCm overlay
    // and CMake copies it into the MLX source tree only for a ROCm build, so
    // the bridge can only include it when that build is the one running
    // (issue #1803).
    if std::env::var("CARGO_FEATURE_ROCM").is_ok() {
        bridge.define("MLXCEL_BRIDGE_ROCM_BACKEND", None);
    }

    // The CUDA backend's weight-upload counters (#1564) are declared in the
    // `load_staging.h` header the CUDA overlay installs, so the bridge reads
    // them only when CMake built that backend.
    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        bridge.define("MLXCEL_BRIDGE_CUDA_BACKEND", None);
        // `kv_inplace_scatter.cpp` (#3665) launches through MLX's CUDA JIT
        // module, whose header needs the toolkit's `cuda.h` and fmt.
        bridge.include(cuda_toolkit_include_dir_for(
            "the CUDA build (kv_inplace_scatter, #3665)",
        ));
        let fetched_fmt = mlx_dst.join("build/_deps/fmt-src/include");
        if fetched_fmt.is_dir() {
            bridge.include(fetched_fmt);
        }
    }

    // Any GPU backend (#2108). MLX defines its GPU-side helpers, such as
    // `copy_gpu_inplace` in `mlx/backend/gpu/copy.cpp`, only when it builds a
    // GPU backend, so a bridge file that calls them must not reference them in
    // a CPU-only Linux build or the final link fails. Keyed on the resolved
    // `metal_backend` (not the Cargo feature, see above) and on the CUDA and
    // ROCm features, which are exactly the conditions under which `build_mlx`
    // turns a GPU backend on.
    if metal_backend::gpu_backend_enabled(
        metal_backend,
        env::var_os("CARGO_FEATURE_CUDA").is_some(),
        env::var_os("CARGO_FEATURE_ROCM").is_some(),
    ) {
        bridge.define("MLXCEL_BRIDGE_GPU_BACKEND", None);
    }

    // Add optimization flags for release builds
    #[cfg(not(debug_assertions))]
    {
        if target_msvc {
            // cc already passes /O2 for an optimized profile; add the MSVC
            // spellings of NDEBUG and -ffast-math. There is no MSVC equivalent of
            // -march=native, so the default is the target's baseline ISA, and an
            // explicit MLXCEL_CXX_MARCH is passed through as /arch:<value> (for
            // example AVX2 on x64 or armv8.2 on arm64).
            bridge.define("NDEBUG", None).flag("/fp:fast");
            match env::var("MLXCEL_CXX_MARCH").as_deref() {
                Err(_) | Ok("none") | Ok("native") => {}
                Ok(arch) => {
                    bridge.flag(format!("/arch:{arch}"));
                }
            }
        } else {
            bridge
                .flag_if_supported("-O3")
                .flag_if_supported("-DNDEBUG")
                .flag_if_supported("-ffast-math");
            // ISA baseline for the bridge C++. Defaults to the build host's ISA
            // (-march=native), which is correct for builds that run where they
            // are built (developer machines, the per-machine gb10/gh200 release
            // assets). Redistributable release builds must override this with a
            // portable baseline via MLXCEL_CXX_MARCH (e.g. "x86-64-v3" for the
            // generic Linux x86-64 asset), otherwise the binary inherits the
            // build runner's ISA (possibly AVX-512) and SIGILLs on older CPUs.
            // Set MLXCEL_CXX_MARCH=none to omit the flag entirely.
            match env::var("MLXCEL_CXX_MARCH").as_deref() {
                Err(_) => {
                    bridge.flag_if_supported("-march=native");
                }
                Ok("none") => {}
                Ok(march) => {
                    bridge.flag_if_supported(format!("-march={march}"));
                }
            }
            // On macOS, Clang produces LLVM bitcode with -flto, which is compatible
            // with Rust's LLVM LTO. On Linux with GCC, -flto produces GIMPLE IR
            // objects that are incompatible, causing undefined-reference linker errors.
            #[cfg(target_os = "macos")]
            bridge.flag_if_supported("-flto");
        }
    }

    // The cuda-oxide adapter is an MLX primitive, so unlike the launchers
    // above it includes MLX's CUDA backend headers, which need the CUDA
    // toolkit headers and the fmt headers MLX builds against. Added only for
    // an opted-in build, so every other build compiles exactly what it did.
    if cuda_oxide_fused_norm {
        bridge
            .define("MLXCEL_CUDA_OXIDE_FUSED_NORM", None)
            .file("../mlxcelverse/kernels/fused_norm_oxide.cpp")
            .include(cuda_toolkit_include_dir());
        // MLX fetches fmt unless it was configured with USE_SYSTEM_FMT, in
        // which case the system include path already has it.
        let fetched_fmt = mlx_dst.join("build/_deps/fmt-src/include");
        if fetched_fmt.is_dir() {
            bridge.include(fetched_fmt);
        }
    }

    bridge.compile("mlx_cxx_bridge");

    // Link against MLX
    println!("cargo:rustc-link-search=native={}", mlx_lib.display());
    println!("cargo:rustc-link-lib=static=mlx");

    // MLX links its fetched OpenBLAS on Windows (CMake `MLX::OpenBLAS`,
    // PRIVATE), which cargo never sees, and the DLL has to sit next to the
    // binary at run time.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        link_windows_openblas(&out_dir);
    }

    // The loader resolves a binary's static imports (openblas.dll, MSVCP140.dll,
    // VCRUNTIME140.dll) before any code runs, so SetDllDirectoryW in the overlays'
    // delayload.cpp comes too late for them, and the default search reaches the
    // current directory. 0xA00 is LOAD_LIBRARY_SEARCH_APPLICATION_DIR |
    // LOAD_LIBRARY_SEARCH_SYSTEM32 (#2641). OpenBLAS is copied beside every
    // binary (`link_windows_openblas`). A link arg
    // does not cross crates, so this covers this crate's test and example binaries
    // and the root build.rs emits its own.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        println!("cargo:rustc-link-arg=/DEPENDENTLOADFLAG:0xA00");
    }

    // Platform-specific system libraries
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rustc-link-lib=c++");
        println!("cargo:rustc-link-lib=dylib=objc");
        println!("cargo:rustc-link-lib=framework=Foundation");

        // Link clang compiler-rt for ___isPlatformVersionAtLeast
        // (required by MLX C++ @available() runtime checks)
        if let Ok(output) = std::process::Command::new("clang")
            .arg("--print-runtime-dir")
            .output()
        {
            let runtime_dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !runtime_dir.is_empty() {
                println!("cargo:rustc-link-search=native={runtime_dir}");
                println!("cargo:rustc-link-lib=static=clang_rt.osx");
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        println!("cargo:rustc-link-lib=stdc++");
        // CPU backend needs BLAS/LAPACK on Linux
        println!("cargo:rustc-link-lib=dylib=openblas");
        println!("cargo:rustc-link-lib=dylib=lapack");
    }

    // Backend-specific linking
    #[cfg(target_os = "macos")]
    {
        // Metal and Accelerate are always linked on macOS
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        // Upstream MLX's `gpu_core_count()` reads the AGXAccelerator IORegistry
        // entry (ml-explore/mlx#4781), and its CMake links IOKit PRIVATE, so a
        // static `libmlx.a` consumer has to name the framework itself.
        println!("cargo:rustc-link-lib=framework=IOKit");
    }

    #[cfg(feature = "cuda")]
    {
        link_cuda(windows_cuda.as_ref());
    }

    #[cfg(feature = "rocm")]
    {
        link_rocm(&out_dir);
    }

    // Rerun if bridge files change
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=cpp/mlx_cxx_bridge.h");
    println!("cargo:rerun-if-changed=cpp/mlx_cxx_internal.h");
    println!("cargo:rerun-if-changed=cpp/qwen4_qsa_source.h");
    println!("cargo:rerun-if-changed=build_support/metal_backend.rs");
    println!("cargo:rerun-if-changed=build_support/ptx_cache_test_hooks.rs");
    println!("cargo:rerun-if-changed=build_support/cuda_oxide_fused_norm.rs");
    println!("cargo:rerun-if-changed=build_support/windows_cuda.rs");
    println!("cargo:rerun-if-changed=build_support/windows_rocm.rs");
    println!("cargo:rerun-if-changed=cpp/mlx_cxx_bridge.cpp");
    println!("cargo:rerun-if-changed=cpp/mlx_cxx_kernels.cpp");
    println!("cargo:rerun-if-changed=cpp/mlx_cxx_nemotron.cpp");
    println!("cargo:rerun-if-changed=cpp/mlx_cxx_ext.cpp");
    println!("cargo:rerun-if-changed=cpp/mlx_cxx_one_bit.cpp");
    println!("cargo:rerun-if-changed=cpp/mlx_cxx_objects.cpp");
    println!("cargo:rerun-if-changed=cpp/mlx_cxx_compile_probe.cpp");
    println!("cargo:rerun-if-changed=cpp/qmm_naive_tile_probe.cpp");
    println!("cargo:rerun-if-changed=cpp/grouped_gemm_arch_probe.cpp");
    println!("cargo:rerun-if-changed=metal/fused_attention_metal4.metal");
    println!("cargo:rerun-if-changed=../mlxcelverse/CMakeLists.txt");
    println!("cargo:rerun-if-changed=../mlxcelverse/overlays/core");
    println!("cargo:rerun-if-changed=../mlxcelverse/overlays/metal");
    println!("cargo:rerun-if-changed=../mlxcelverse/overlays/cuda");
    println!("cargo:rerun-if-changed=../mlxcelverse/overlays/rocm");
    // Sparse-V fused-skip Metal kernel launchers.
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/CMakeLists.txt");
    // The port-selection helpers every launcher includes (#1803, #2147). Not
    // tracked before, so an edit to the wavefront hold in `port_for` left the
    // bridge library stale until some other tracked file changed.
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/gpu_backend.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/gpu_backend.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/kernel_port.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/kernel_port.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sparse_v_sdpa.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sparse_v_sdpa.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sparse_v_sdpa.metal");
    // Turbo4Delegated cold-V fused weighted-sum kernel launcher.
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/turbo4_delegated_sdpa.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/turbo4_delegated_sdpa.cpp");
    // Fused paged-attention decode kernel launcher (#123).
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/paged_attention.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/turbo_packed_attention.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/turbo_packed_attention.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/paged_attention.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/paged_attention.metal");
    // HIP bodies of the three paged-attention kernels (#2068).
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/paged_attention_hip.h");

    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/paged_attention_v2.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/paged_attention_v2.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/paged_attention_v2_merge.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/paged_decode_split.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/paged_decode_split.cpp");
    // Gumbel-max categorical sampling kernel launcher (#900).
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sampling.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sampling.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sampling_gumbel_hip.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sampling_rejection.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sampling_rejection.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sampling_topk.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sampling_topk.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/sampling_rejection_hip.h");
    // Fused residual-add RMSNorm and fused RoPE + KV-append kernel launchers (#905).
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/fused_norm.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/hyper_connection.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/hyper_connection.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/gemma_norm.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/gemma_norm.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/head_norm_rope.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/head_norm_rope_hip.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/kernel_tactics.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/kernel_tactics.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/fused_norm.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/fused_norm_cuda.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/fused_norm_hip.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/fused_norm_oxide.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/fused_norm_oxide.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/fused_rope_append.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/fused_rope_append.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/fused_rope_append_hip.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/kv_inplace_write.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/kv_inplace_write.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/kv_inplace_scatter.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/kv_inplace_scatter.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/step_inputs.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/step_inputs.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/step_graph.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/step_graph.cpp");
    // Fused tanh-GELU real Metal port (#2857).
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/gelu_tanh_f32.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/gelu_tanh_f32.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/mla_absorbed_decode.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/mla_absorbed_decode.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/inkling2_kernels.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/inkling2_kernels.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/inkling2_grouped_experts.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/row_invariant_matvec.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/row_invariant_matvec.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/row_invariant_qmv.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/row_invariant_qmv.cpp");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/gemv_rows.h");
    println!("cargo:rerun-if-changed=../mlxcelverse/kernels/gemv_rows.cpp");
    println!("cargo:rerun-if-env-changed=MLX_CUDA_ARCHITECTURES");
    println!("cargo:rerun-if-env-changed=MLX_ROCM_ARCHITECTURES");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=MLXCEL_BUILD_METAL");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-env-changed=MLXCEL_BUILD_ACCELERATE");
    println!("cargo:rerun-if-env-changed=MLXCEL_CXX_MARCH");
}

/// Purge stale cached MLX build artifacts before CMake runs.
///
/// CI caches may restore `_deps/` from a previous build. Even when the git
/// source checkout is correct, stale CMake build artifacts (object files in
/// `_deps/mlx-build/`) can cause compilation to succeed using outdated `.o`
/// files because make skips recompilation when timestamps look current.
///
/// Instead of fragile git-based validation, we use a simple marker file:
/// after a successful build, `_deps/.mlx-build-commit` records the commit.
/// If the marker is missing or doesn't match, we purge the entire `_deps/`.
///
/// Decide whether this build carries the cuda-oxide fused RMSNorm adapter
/// (#2833) and, if so, verify and stage its artifact.
///
/// Returns false, and does nothing else, unless the build sets
/// `MLXCEL_BUILD_CUDA_OXIDE_FUSED_NORM`. An invalid value, a build that is not
/// Linux CUDA, or a PTX that does not match its manifests stops the build.
fn stage_cuda_oxide_fused_norm(manifest_dir: &std::path::Path, out_dir: &std::path::Path) -> bool {
    use cuda_oxide_fused_norm as oxide;

    println!("cargo:rerun-if-env-changed={}", oxide::BUILD_ENV);
    let value = env::var(oxide::BUILD_ENV).ok();
    let requested =
        oxide::requested(value.as_deref()).unwrap_or_else(|error| panic!("mlxcel-core: {error}"));
    if !requested {
        return false;
    }
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if let Err(error) = oxide::check_supported(&target_os, cfg!(feature = "cuda")) {
        panic!("mlxcel-core: {error}");
    }
    let spike_dir = manifest_dir.join("../../../spike/cuda-oxide-fused-norm");
    let stage_dir = out_dir.join("cuda_oxide_fused_norm");
    match oxide::verify_and_stage(&spike_dir, &stage_dir) {
        Ok(sources) => {
            for source in sources {
                println!("cargo:rerun-if-changed={}", source.display());
            }
        }
        Err(error) => panic!("mlxcel-core: cuda-oxide fused RMSNorm artifact: {error}"),
    }
    true
}

/// The CUDA toolkit's header directory on Linux, for the one bridge source
/// that includes MLX's CUDA backend headers. Same lookup order as the `nvcc`
/// choice in `build_mlx`: `CUDA_HOME`, then `/usr/local/cuda`.
fn cuda_toolkit_include_dir() -> PathBuf {
    cuda_toolkit_include_dir_for("MLXCEL_BUILD_CUDA_OXIDE_FUSED_NORM")
}

/// The CUDA toolkit include directory, panicking with `who` named when it has
/// no `cuda.h`.
fn cuda_toolkit_include_dir_for(who: &str) -> PathBuf {
    let root = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let include = PathBuf::from(root).join("include");
    if !include.join("cuda.h").is_file() {
        panic!(
            "mlxcel-core: {who} needs the CUDA toolkit headers, but {} has no cuda.h; set CUDA_HOME",
            include.display()
        );
    }
    include
}

/// `expected_commit` is the value resolved from `../mlxcelverse/CMakeLists.txt` in
/// `main`, so this decision is made against the tag CMake would actually fetch.
fn purge_stale_mlx_cache(out_dir: &std::path::Path, expected_commit: &str) {
    let deps_dir = out_dir.join("build/_deps");
    if !deps_dir.exists() {
        return;
    }

    let marker = deps_dir.join(".mlx-build-commit");
    let marker_contents = std::fs::read_to_string(&marker).ok();

    match mlx_pin::cache_state(marker_contents.as_deref(), expected_commit) {
        mlx_pin::CacheState::Valid => {}
        mlx_pin::CacheState::Stale { cached } => {
            eprintln!(
                "mlxcel-core: MLX build cache stale (cached={}, expected={expected_commit}), purging _deps/",
                cached.as_deref().unwrap_or("none")
            );
            let _ = std::fs::remove_dir_all(&deps_dir);
        }
    }
}

/// Start the CMake build over when `MACOSX_DEPLOYMENT_TARGET` changed, so that
/// no kernel compiled for the old version stays in the metallib.
fn purge_on_deployment_target_change(out_dir: &std::path::Path) {
    let build_dir = out_dir.join("build");
    let Ok(cache) = std::fs::read_to_string(build_dir.join("CMakeCache.txt")) else {
        return;
    };
    let requested = env::var("MACOSX_DEPLOYMENT_TARGET").ok();
    if metal_backend::deployment_target_changed(requested.as_deref(), &cache) {
        eprintln!("mlxcel-core: MACOSX_DEPLOYMENT_TARGET changed, purging the CMake build");
        if let Err(error) = std::fs::remove_dir_all(&build_dir) {
            panic!(
                "mlxcel-core: cannot remove {}: {error}",
                build_dir.display()
            );
        }
    }
}

/// Fail the build when the MLX checkout CMake used is not the pinned commit.
///
/// Runs after the CMake build returns and before the cache marker is written,
/// so a tree that fails verification is never blessed as valid. A source tree
/// with no git metadata, or a host without `git`, warns and skips: vendored and
/// offline checkouts are legitimate and prove nothing either way. Only a
/// readable HEAD that disagrees is an error.
fn verify_fetched_mlx_head(out_dir: &std::path::Path, expected_commit: &str) {
    let mlx_src = out_dir.join("build/_deps/mlx-src");
    match mlx_pin::check_fetched_head(&mlx_src, expected_commit) {
        mlx_pin::HeadCheck::Match => {}
        mlx_pin::HeadCheck::Unavailable { reason } => {
            println!(
                "cargo:warning=mlxcel-core: skipped the fetched-MLX-commit check against \
                 {expected_commit} ({reason})"
            );
        }
        mlx_pin::HeadCheck::Mismatch { found } => {
            panic!(
                "mlxcel-core: {}",
                mlx_pin::head_mismatch_message(&mlx_src, expected_commit, &found)
            );
        }
    }
}

/// Write a marker after successful MLX build so future runs can validate the cache.
fn mark_mlx_cache_valid(out_dir: &std::path::Path, expected_commit: &str) {
    let marker = out_dir.join("build/_deps/.mlx-build-commit");
    let _ = std::fs::write(marker, expected_commit);
}

// Each architecture list is consumed only by its own backend's branch below,
// and at most one of the two backends is ever enabled.
#[allow(unused_variables)]
fn build_mlx(
    expected_commit: &str,
    cuda_architectures: &str,
    rocm_architectures: &str,
    metal_backend: bool,
    ptx_cache_test_hooks: bool,
    #[cfg(feature = "cuda")] windows_cuda: Option<&windows_cuda::CudaLayout>,
) -> PathBuf {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    purge_stale_mlx_cache(&out_dir, expected_commit);
    if cfg!(target_os = "macos") {
        purge_on_deployment_target_change(&out_dir);
    }

    let mut config = Config::new("../mlxcelverse");
    config.very_verbose(true);
    config.define("CMAKE_INSTALL_PREFIX", ".");
    // cmake-rs hands CMake the cc crate's MSVC flags as CMAKE_CXX_FLAGS, which
    // replaces CMake's own MSVC defaults, /EHsc among them. Without it MLX's
    // C++ is built with no unwind semantics (C4530) and a thrown exception
    // skips destructors.
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        config.cxxflag("/EHsc");
    }

    // Platform features
    // On macOS: Metal and Accelerate are enabled by default. Environment
    // overrides select CPU-only builds; the resolved Metal choice is shared
    // with the bridge above.
    // On Linux: CPU-only by default, CUDA opt-in via feature flag.
    config.define("MLX_BUILD_CUDA", "OFF");
    config.define("MLX_BUILD_METAL", if metal_backend { "ON" } else { "OFF" });

    #[cfg(target_os = "macos")]
    {
        let build_accelerate = cmake_bool_from_env("MLXCEL_BUILD_ACCELERATE").unwrap_or("ON");

        // Default to Metal + Accelerate on macOS, but allow CPU-only rebuilds
        // for environments where Metal device enumeration is unavailable.
        config.define("MLX_BUILD_ACCELERATE", build_accelerate);
    }

    #[cfg(not(target_os = "macos"))]
    {
        config.define("MLX_BUILD_ACCELERATE", "OFF");
    }

    #[cfg(feature = "cuda")]
    {
        config.define("MLX_BUILD_CUDA", "ON");

        // Help CMake find CUDA toolkit
        if let Some(win) = windows_cuda {
            // Every path goes to CMake with forward slashes: MLX turns the two
            // bin dirs into C++ string-literal defines, where a Windows `\t`,
            // `\b` or `\a` would otherwise become a control character.
            let cmake_path = windows_cuda::cmake_path;
            config.define("CMAKE_CUDA_COMPILER", cmake_path(&win.nvcc));
            // FindCUDAToolkit and MLX's FindCUDNN search only `lib\x64`, so
            // the arm64 toolkit's `lib\arm64` has to be named; harmless on x64.
            config.define("CMAKE_LIBRARY_PATH", cmake_path(&win.lib_dir));
            config.define("CUDNN_INCLUDE_PATH", cmake_path(&win.cudnn_include_dir));
            config.define("CUDNN_LIBRARY_PATH", cmake_path(&win.cudnn_lib_dir));
            // Where MLX's delay-load hook finds the DLLs at run time. MLX's own
            // default is `bin\x64`, which does not exist on arm64.
            config.define("MLX_CUDA_BIN_DIR", cmake_path(&win.dll_dir));
            config.define("MLX_CUDNN_BIN_DIR", cmake_path(&win.cudnn_dll_dir));
            // The Visual Studio generator needs NVIDIA's MSBuild integration
            // installed into Visual Studio to compile .cu files; Ninja, which
            // Visual Studio ships, only needs nvcc and the MSVC environment.
            if env::var_os("CMAKE_GENERATOR").is_none() {
                config.generator("Ninja");
            }
        } else if let Ok(cuda_path) = env::var("CUDA_HOME") {
            config.define("CMAKE_CUDA_COMPILER", format!("{cuda_path}/bin/nvcc"));
        } else if PathBuf::from("/usr/local/cuda/bin/nvcc").exists() {
            config.define("CMAKE_CUDA_COMPILER", "/usr/local/cuda/bin/nvcc");
        }

        // CUDA architecture selection. An explicitly set MLX_CUDA_ARCHITECTURES is
        // honored verbatim (escape hatch); otherwise we auto-detect via nvidia-smi
        // and fall back to Hopper's sm_90a.
        //
        // MLX's own CMake would spell a detected capability itself, appending the
        // architecture-specific `a` suffix for cc >= 90, but only inside its
        // `if(NOT DEFINED MLX_CUDA_ARCHITECTURES)` branch. We always pass the
        // variable explicitly, so that branch never runs and `sm_arch_with_suffix`
        // spells it here instead. It deliberately stops suffixing at
        // `FIRST_PLAIN_SM`, where MLX's rule would not: on Blackwell the suffix
        // belongs on one translation unit rather than on the whole target, which
        // is what `src/lib/mlxcelverse/CMakeLists.txt` arranges and what the release
        // lists carry. See `sm_arch_with_suffix` and docs/installation.md (CUDA
        // architecture selection).
        //
        // The value is resolved in `main` by `resolve_cuda_architectures` and
        // passed in, so the list CMake compiles for and the list recorded in
        // `MLXCEL_CUDA_ARCHITECTURES` are the same string by construction.
        config.define("MLX_CUDA_ARCHITECTURES", cuda_architectures);

        // Compiles the PTX disk cache's test-only hook into jit_module.cpp
        // (#2765); see `ptx_cache_test_hooks`.
        config.define(
            "MLXCEL_PTX_CACHE_TEST_HOOKS",
            if ptx_cache_test_hooks { "ON" } else { "OFF" },
        );
    }

    #[cfg(feature = "rocm")]
    {
        // Turns on the ROCm overlay in ../mlxcelverse/CMakeLists.txt and the
        // backend's own CMake in mlx/backend/rocm/. The backend passes one
        // `--offload-arch` per entry of CMAKE_HIP_ARCHITECTURES to hipcc.
        let rocm = rocm_path();
        config.define("MLX_BUILD_ROCM", "ON");
        config.define("CMAKE_HIP_ARCHITECTURES", rocm_architectures);
        config.define("MLX_ROCM_ARCHITECTURES", rocm_architectures);
        // find_package(hip|rocblas|rocthrust|rocprim|hiprand|rocwmma CONFIG)
        // resolves through the prefix path, and the backend's find_library
        // calls for hiprtc and hipblaslt read ROCM_PATH.
        if let Some(win) = windows_rocm::layout_from_env() {
            // Forward slashes for the same reason as the CUDA branch: the
            // backend forwards ROCM_PATH into C++ string-literal defines.
            let cmake_path = windows_rocm::cmake_path;
            config.define("CMAKE_PREFIX_PATH", cmake_path(&win.root));
            config.define("ROCM_PATH", cmake_path(&win.root));
            config.define("CMAKE_HIP_COMPILER", cmake_path(&win.hipcc));
            // The backend drives hipcc through custom commands; Ninja, which
            // Visual Studio ships, runs them with the MSVC environment the
            // host C++ needs. The Visual Studio generator has no HIP support.
            if env::var_os("CMAKE_GENERATOR").is_none() {
                config.generator("Ninja");
            }
        } else {
            config.define("CMAKE_PREFIX_PATH", rocm.display().to_string());
            config.define("ROCM_PATH", rocm.display().to_string());
            let hipcc = rocm.join("bin/hipcc");
            if hipcc.exists() {
                config.define("CMAKE_HIP_COMPILER", hipcc.display().to_string());
            }
        }
    }

    config.build()
}

/// Refuse feature combinations that cannot produce a working binary.
///
/// The ROCm and CUDA overlays replace the same MLX core files. Explicit
/// backend feature selections remain mutually exclusive, and ROCm builds for
/// Linux, or for Windows x86_64 MSVC (#2601).
/// Failing here names the conflict instead of leaving it to CMake or the linker.
fn reject_conflicting_gpu_features() {
    if env::var_os("CARGO_FEATURE_ROCM").is_none() {
        return;
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        panic!("mlxcel-core: the `rocm` and `cuda` features cannot be enabled together");
    }
    if env::var_os("CARGO_FEATURE_METAL").is_some() {
        panic!("mlxcel-core: the `rocm` and `metal` features cannot be enabled together");
    }
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let windows_x64_msvc =
        target_os == "windows" && target_env == "msvc" && target_arch == "x86_64";
    if target_os != "linux" && !windows_x64_msvc {
        panic!(
            "mlxcel-core: the `rocm` feature is supported on Linux, or Windows x86_64 MSVC, \
             not {target_arch}-{target_os}-{target_env}"
        );
    }
}

/// The ROCm installation root: `ROCM_PATH` if set, else `HIP_PATH` on
/// Windows, else `/opt/rocm`.
#[cfg(feature = "rocm")]
fn rocm_path() -> PathBuf {
    if let Some(win) = windows_rocm::layout_from_env() {
        return win.root;
    }
    env::var_os("ROCM_PATH")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/opt/rocm"))
}

/// The HIP `gfx` target list this build compiles MLX device code for.
///
/// An explicitly set `MLX_ROCM_ARCHITECTURES` wins verbatim (`;`-separated,
/// for example `gfx1151` or `gfx1100;gfx1151`); otherwise the GPU agents that
/// `rocminfo` (on Windows, `amdgpu-arch`) reports decide. Unlike CUDA there is no safe default target, so
/// a host with neither fails the build with a message naming the variable.
///
/// Empty string on a non-ROCm build.
fn resolve_rocm_architectures() -> String {
    #[cfg(feature = "rocm")]
    {
        if let Ok(value) = env::var("MLX_ROCM_ARCHITECTURES") {
            let value = value.trim();
            if !value.is_empty() {
                return value.to_string();
            }
        }
        detect_rocm_arch().unwrap_or_else(|| {
            let detector = if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
                "amdgpu-arch"
            } else {
                "rocminfo"
            };
            panic!(
                "mlxcel-core: the `rocm` feature needs the HIP targets to compile for, and \
                 {detector} reported no GPU agent. Set MLX_ROCM_ARCHITECTURES, for example \
                 MLX_ROCM_ARCHITECTURES=gfx1151."
            )
        })
    }
    #[cfg(not(feature = "rocm"))]
    {
        String::new()
    }
}

#[cfg(feature = "rocm")]
fn detect_rocm_arch() -> Option<String> {
    use std::process::Command;
    // Windows SDKs ship no rocminfo; amdgpu-arch prints one gfx target per
    // GPU, one per line.
    if let Some(win) = windows_rocm::layout_from_env() {
        let output = Command::new(&win.amdgpu_arch).output().ok()?;
        return windows_rocm::parse_amdgpu_arch(&String::from_utf8_lossy(&output.stdout));
    }
    let bundled = rocm_path().join("bin/rocminfo");
    let program = if bundled.exists() {
        bundled
    } else {
        PathBuf::from("rocminfo")
    };
    let output = Command::new(program).output().ok()?;
    // GPU agents print `Name:  gfx1151`; the ISA lines print
    // `Name:  amdgcn-amd-amdhsa--gfx1151` and CPU agents print the CPU model,
    // so only a bare `gfx...` token after `Name:` is a target.
    let text = String::from_utf8_lossy(&output.stdout);
    let mut archs: Vec<String> = text
        .lines()
        .filter_map(|line| {
            let mut tokens = line.split_whitespace();
            match (tokens.next(), tokens.next()) {
                (Some("Name:"), Some(name)) if name.starts_with("gfx") => Some(name.to_string()),
                _ => None,
            }
        })
        .collect();
    archs.sort();
    archs.dedup();
    if archs.is_empty() {
        None
    } else {
        Some(archs.join(";"))
    }
}

#[cfg(feature = "rocm")]
fn link_rocm(out_dir: &std::path::Path) {
    if let Some(win) = windows_rocm::layout_from_env() {
        let kernels_dir = out_dir.join("build/_deps/mlx-build/mlx/backend/rocm");
        println!("cargo:rustc-link-search=native={}", kernels_dir.display());
        println!("cargo:rustc-link-lib=static=mlx_rocm_kernels");
        // hipBLASLt's import library carries a GNU-style name. It is a COFF
        // import library link.exe reads, so copy it under the MSVC name; a
        // rustc-link-lib reaches the final binaries, a rustc-link-arg would not.
        // OUT_DIR is searched before lib\, so the copy wins even if a later
        // SDK ships its own hipblaslt.lib.
        let dll_a = win.lib_dir.join("libhipblaslt.dll.a");
        std::fs::copy(&dll_a, out_dir.join("hipblaslt.lib")).unwrap_or_else(|err| {
            panic!(
                "mlxcel-core: cannot copy {} to OUT_DIR as hipblaslt.lib: {err}",
                dll_a.display()
            )
        });
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-search=native={}", win.lib_dir.display());
        // The import libraries for the DLLs the backend's CMake links. The
        // DLLs are delay-loaded (#2602): the overlay's delayload.cpp loads
        // them from the SDK bin\ recorded at build time, so neither PATH nor
        // the current directory is consulted.
        for lib in [
            "amdhip64",
            "rocblas",
            "hiprand",
            "hiprtc",
            "hipblaslt",
            "hipfft",
        ] {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
        println!("cargo:rustc-link-lib=dylib=delayimp");
        // MLX's CPU `device_info.cpp` reads the processor name from the
        // registry on Windows (`RegOpenKeyExA`), which lives in advapi32. The
        // mlxcel binaries get it from another crate in their graph; this
        // crate's tests and the root crate's integration tests do not, and
        // failed to link without it (lablup/mlxcel#2643).
        println!("cargo:rustc-link-lib=dylib=advapi32");
        // For this crate's own tests and examples; the root build script emits
        // the same for mlxcel's binaries.
        windows_rocm::emit_delayload_link_args(&win);
        return;
    }
    let rocm_lib = rocm_path().join("lib");

    // The backend compiles its .hip sources into a separate static archive
    // that MLX's CMake links PRIVATE into libmlx. Cargo links libmlx.a directly
    // and never sees that edge, so the archive is named here, after `mlx`,
    // the same way link_cuda names cuSOLVER.
    let kernels_dir = out_dir.join("build/_deps/mlx-build/mlx/backend/rocm");
    println!("cargo:rustc-link-search=native={}", kernels_dir.display());
    println!("cargo:rustc-link-lib=static=mlx_rocm_kernels");

    // The shared libraries the backend's CMake links (target_link_libraries
    // in mlx/backend/rocm/CMakeLists.txt).
    println!("cargo:rustc-link-search=native={}", rocm_lib.display());
    for lib in [
        "amdhip64",
        "rocblas",
        "hiprand",
        "hiprtc",
        "hipblaslt",
        "hipfft",
    ] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }

    // ROCm installs do not always register their library directory with the
    // dynamic loader, so embed it, as a DT_RUNPATH that LD_LIBRARY_PATH can
    // override (#3594). This covers this crate's own test and example
    // binaries; the root build script adds the same for mlxcel's, because a
    // dependency's link args do not reach the binary that links it.
    println!("cargo:rustc-link-arg={}", rocm_rpath::link_arg(&rocm_lib));
}

// Used by the macOS configuration block above; dead on non-macOS targets.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn cmake_bool_from_env(name: &str) -> Option<&'static str> {
    let value = env::var(name).ok()?;
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some("ON"),
        "0" | "off" | "false" | "no" => Some("OFF"),
        _ => panic!(
            "Invalid {name} value {:?}. Expected one of: 1/0, on/off, true/false, yes/no.",
            value
        ),
    }
}

/// The CUDA architecture list this build compiles MLX device code for.
///
/// An explicitly set `MLX_CUDA_ARCHITECTURES` wins verbatim (the documented
/// escape hatch); otherwise `nvidia-smi` detection decides, and `90a` is the
/// last resort. It stays spelled `90a` for the same reason `sm_arch_with_suffix`
/// still suffixes Hopper: that is what `release.yml` ships, and a fallback that
/// said `90` would hand a host without `nvidia-smi` a build shape no published
/// archive uses, which is the divergence lablup/mlxcel#1943 closed on Blackwell.
///
/// That fallback is why the runtime mismatch check exists: on a host without
/// `nvidia-smi` it produces a binary that cannot run on its own build machine,
/// and without the check the only symptom is an opaque CUDA load failure at the
/// first kernel launch.
///
/// Empty string on a non-CUDA build, which the runtime reads as "no compiled
/// architecture list" and skips the check entirely.
fn resolve_cuda_architectures() -> String {
    #[cfg(feature = "cuda")]
    {
        env::var("MLX_CUDA_ARCHITECTURES")
            .unwrap_or_else(|_| detect_cuda_arch().unwrap_or_else(|| "90a".to_string()))
    }
    #[cfg(not(feature = "cuda"))]
    {
        String::new()
    }
}

#[cfg(feature = "cuda")]
fn detect_cuda_arch() -> Option<String> {
    use std::process::Command;
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    let caps = String::from_utf8_lossy(&output.stdout);
    // Parse "X.Y" compute capabilities, convert to SM number (e.g. "9.0" -> "90"),
    // and let `sm_arch_with_suffix` spell each one the way the release lists
    // spell it: "90" becomes "90a", Blackwell stays plain.
    let archs: Vec<String> = caps
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            let parts: Vec<&str> = line.split('.').collect();
            if parts.len() == 2 {
                Some(sm_arch_with_suffix(&format!("{}{}", parts[0], parts[1])))
            } else {
                None
            }
        })
        .collect();
    if archs.is_empty() {
        None
    } else {
        // Deduplicate
        let mut unique = archs;
        unique.sort();
        unique.dedup();
        Some(unique.join(";"))
    }
}

/// First SM number this project names plainly even though CUDA offers an
/// architecture-specific spelling for it: Blackwell's `sm_100`.
///
/// Both release lists in `.github/workflows/release.yml` stop suffixing here,
/// and `scripts/ci/check_cuda_arch_lists.py` rejects any workflow list that
/// does not. Auto-detection uses the same boundary so that a local build and a
/// shipped build differ in which architectures they cover and never in what
/// machine code those architectures get (lablup/mlxcel#1943).
#[cfg(feature = "cuda")]
const FIRST_PLAIN_SM: u32 = 100;

/// Spell one detected SM number the way the shipped architecture lists spell
/// it: `a`-suffixed for Hopper, plain from `FIRST_PLAIN_SM` up.
///
/// Suffixing Blackwell is what that boundary exists to prevent. The whole
/// target would compile under `__CUDA_ARCH_SPECIFIC__`, CUTLASS keys
/// `CUTLASS_ARCH_MMA_SM121A_ENABLED` on the same macro, and every decode kernel
/// would get a second, architecture-specific image that the driver prefers on a
/// matching device. `src/lib/mlxcelverse/CMakeLists.txt` injects that image into
/// `fp_quantize.cu` alone instead, the one translation unit that can reach
/// MLX's hardware block-float converters, and that injection only fires for
/// plain entries: an entry already carrying `a` is recorded as
/// architecture-specific and skipped, because a duplicate `--generate-code` is
/// an nvcc error rather than a no-op. A plain `121` is therefore what makes the
/// shipped mechanism work (lablup/mlxcel#1934, PR #1938).
///
/// Hopper keeps `90a` because `release.yml` ships `90a` and this function's job
/// is to agree with it. The suffix no longer gates anything at the current MLX
/// pin: upstream commit `44540d12` moved `qmm_sm80`, `qmm_sm90` and
/// `gather_gemm` to runtime NVRTC compilation and deleted the
/// `MLX_CUDA_SM90A_ENABLED` definition an earlier revision of this comment
/// cited, and `jit_module.cpp` now derives the NVRTC `--gpu-architecture` from
/// the running device, appending `a` itself from compute capability 9 up.
/// Cross-compiling the pinned tree at `90` and at `90a` agrees: `qmm_sm90.cu`,
/// `qmm.cu` and `qmm_sm80.cu` emit no device function at either spelling, and
/// `qmv.cu` and `fp_qmv.cu` emit identical SASS apart from the
/// `EF_CUDA_ACCELERATORS` header flag that marks a cubin architecture-specific.
/// `CUTLASS_ARCH_MMA_SM90A_ENABLED` still keys on
/// `__CUDA_ARCH_FEAT_SM90_ALL`, so a later pin can make the suffix matter
/// again, which is a second reason not to drop what the release list carries.
///
/// SM < 90 (Ampere `sm_80`, `sm_86`) has no `a` variant and is returned
/// unchanged. See `docs/installation.md` (CUDA architecture selection).
#[cfg(feature = "cuda")]
fn sm_arch_with_suffix(sm: &str) -> String {
    match sm.parse::<u32>() {
        Ok(n) if (90..FIRST_PLAIN_SM).contains(&n) => format!("{sm}a"),
        _ => sm.to_string(),
    }
}

/// The CUDA import libraries the final link names, on Linux and Windows alike.
///
/// cuSOLVER is here since MLX 81ba1c6a: ml-explore/mlx#4208 moved Cholesky onto
/// it and `gpu::init()` now creates its handle cache on every CUDA start, so a
/// link without it fails on `cusolverDnCreate`. MLX's own CMake links it
/// PRIVATE, which cargo never sees, so it has to be named here like the rest.
#[cfg(feature = "cuda")]
const CUDA_LINK_LIBS: &[&str] = &[
    "cudart",   // CUDA runtime
    "cublas",   // cuBLAS
    "cublasLt", // cuBLASLt
    "cufft",    // cuFFT
    "cusolver", // cuSOLVER (see above)
    "cuda",     // CUDA driver API (cuLaunchKernel, cuModuleLoad, etc.)
    "cudnn",    // cuDNN
    "nvrtc",    // NVRTC for runtime compilation (JIT kernels)
];

#[cfg(feature = "cuda")]
fn link_cuda(windows_cuda: Option<&windows_cuda::CudaLayout>) {
    if let Some(win) = windows_cuda {
        println!("cargo:rustc-link-search=native={}", win.lib_dir.display());
        if win.cudnn_lib_dir != win.lib_dir {
            println!(
                "cargo:rustc-link-search=native={}",
                win.cudnn_lib_dir.display()
            );
        }
        for lib in CUDA_LINK_LIBS {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
        // MLX's Windows CUDA backend queries WDDM memory through DXGI
        // (`wddm.cpp`), and `delayload.cpp` needs the delay-load helper.
        println!("cargo:rustc-link-lib=dylib=dxgi");
        println!("cargo:rustc-link-lib=dylib=delayimp");
        // The CPU backend's `device_info.cpp` registry read, as on the ROCm
        // path above (lablup/mlxcel#2643).
        println!("cargo:rustc-link-lib=dylib=advapi32");
        // For this crate's own tests and examples; the root build script emits
        // the same for mlxcel's binaries.
        windows_cuda::emit_delayload_link_args(win);
        return;
    }

    // Find CUDA lib directory
    let cuda_lib = if let Ok(cuda_home) = env::var("CUDA_HOME") {
        PathBuf::from(cuda_home).join("lib64")
    } else if PathBuf::from("/usr/local/cuda/lib64").exists() {
        PathBuf::from("/usr/local/cuda/lib64")
    } else {
        panic!("Cannot find CUDA library directory. Set CUDA_HOME environment variable.");
    };

    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    for lib in CUDA_LINK_LIBS {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }

    // CUDA stubs directory (for driver API on systems without GPU driver in lib path)
    let cuda_stubs = cuda_lib.join("stubs");
    if cuda_stubs.exists() {
        println!("cargo:rustc-link-search=native={}", cuda_stubs.display());
    }
}

/// Link the OpenBLAS that MLX's CMake fetched for its Windows CPU backend and
/// copy its DLL next to the binaries.
///
/// MLX downloads a prebuilt OpenBLAS (`openblas` on arm64, `libopenblas` on
/// x64) and links it PRIVATE into `mlx`, so cargo has to name the import
/// library. Windows resolves the DLL from the executable's directory, so it is
/// copied into the profile directory and its `deps\` (test binaries) and
/// `examples\` subdirectories, which `OUT_DIR` (`<profile>\build\<crate>\out`)
/// sits three levels below. Redistributable packaging bundles it separately.
fn link_windows_openblas(out_dir: &std::path::Path) {
    let openblas = out_dir.join("build/_deps/openblas-src");
    let Some(name) = ["openblas", "libopenblas"]
        .into_iter()
        .find(|name| openblas.join("lib").join(format!("{name}.lib")).exists())
    else {
        panic!(
            "mlxcel-core: MLX's CMake did not fetch OpenBLAS into {}",
            openblas.display()
        );
    };
    println!(
        "cargo:rustc-link-search=native={}",
        openblas.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib={name}");

    let dll_name = format!("{name}.dll");
    let dll = openblas.join("bin").join(&dll_name);
    let Some(profile_dir) = out_dir.ancestors().nth(3) else {
        return;
    };
    for dir in [
        profile_dir.to_path_buf(),
        profile_dir.join("deps"),
        profile_dir.join("examples"),
    ] {
        let _ = std::fs::create_dir_all(&dir);
        if let Err(err) = std::fs::copy(&dll, dir.join(&dll_name)) {
            println!(
                "cargo:warning=mlxcel-core: could not copy {} to {}: {err}",
                dll.display(),
                dir.display()
            );
        }
    }
}
