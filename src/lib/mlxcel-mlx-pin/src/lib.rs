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

//! Unit-test host for `mlxcel-core`'s build-script MLX pin resolution (#1047).
//!
//! This crate has no production role and nothing depends on it. It exists so
//! the pure logic behind the single-source-of-truth MLX pin (CMake `GIT_TAG`
//! parsing, the `_deps/` staleness decision, and the fetched-HEAD comparison)
//! can be covered by real unit tests without compiling `mlxcel-core`, whose
//! build script builds MLX C++ from source.
//!
//! The module below is the same file `mlxcel-core/build.rs` includes, reached
//! by path rather than copied, so the tested code and the built code cannot
//! drift apart. See `src/lib/mlxcel-mlx-pin/Cargo.toml` for why this is a
//! path include rather than a `[build-dependencies]` entry.

#[path = "../../mlxcel-core/build_support/mlx_pin.rs"]
pub mod mlx_pin;

// The native Windows CUDA layout and delay-load selection (#58), hosted here
// for the same reason: its unit tests then run in seconds on any platform.
#[path = "../../mlxcel-core/build_support/windows_cuda.rs"]
pub mod windows_cuda;

// The native Windows ROCm SDK layout and `amdgpu-arch` parsing (#2601). It
// reuses `windows_cuda::cmake_path`, which is why both live at the crate root.
#[path = "../../mlxcel-core/build_support/windows_rocm.rs"]
pub mod windows_rocm;

// The Cargo-profile decision that compiles the CUDA JIT PTX disk cache's
// test-only hooks into debug and test-fast builds only (#2765).
#[path = "../../mlxcel-core/build_support/ptx_cache_test_hooks.rs"]
pub mod ptx_cache_test_hooks;

// The build gate, SHA-256 and artifact staging of the experimental cuda-oxide
// fused RMSNorm route (#2833), which must not add a build dependency to
// `mlxcel-core` for the same `OUT_DIR` reason.
#[path = "../../mlxcel-core/build_support/cuda_oxide_fused_norm.rs"]
pub mod cuda_oxide_fused_norm;

// The ROCm DT_RUNPATH link argument every ROCm crate emits (#1802, #3594),
// hosted here so its unit tests run without a ROCm build.
#[path = "../../mlxcel-core/build_support/rocm_rpath.rs"]
pub mod rocm_rpath;
