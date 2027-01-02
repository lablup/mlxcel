# Installation

`mlxcel` builds two native executables from the root Rust package:

- `mlxcel` — command-line generation, model listing, and downloads.
- `mlxcel-server` — HTTP server with OpenAI/llama-server-style endpoints.

The binaries do not require Python or Node.js at runtime. They are not fully
static binaries: platform GPU/runtime libraries are still required.

## Contents

- [Supported platforms](#supported-platforms)
- [Cargo feature flags](#cargo-feature-flags)
- [macOS on Apple Silicon](#macos-on-apple-silicon)
- [Linux with CUDA](#linux-with-cuda)
- [Windows with NVIDIA CUDA (experimental)](#windows-with-nvidia-cuda-experimental)
- [Windows with AMD ROCm](#windows-with-amd-rocm)
- [Linux with AMD ROCm](#linux-with-amd-rocm)
- [Runtime environment variables](#runtime-environment-variables)
- [Video input and ffmpeg](#video-input-and-ffmpeg)
- [Verifying the build](#verifying-the-build)
- [Fast iteration builds](#fast-iteration-builds)
- [Why the gate says `--workspace`](#why-the-gate-says---workspace)
- [Troubleshooting](#troubleshooting)

## Supported platforms

| Platform | Status | Typical feature flags | Notes |
|----------|--------|-----------------------|-------|
| macOS on Apple Silicon | primary | `metal,accelerate` | Main development and validation target. |
| Linux with NVIDIA CUDA | secondary | `cuda` | Release builds currently target CUDA 13-era systems; other versions depend on MLX/CUDA compatibility. |
| Linux with AMD ROCm | supported (since 0.8) | `rocm` | Prebuilt x86_64 archives or source build. Validated on RDNA 3.5 (`gfx1151`, Strix Halo) with ROCm 10.0 / HIP 7.15; tracked in lablup/mlxcel#1801. See [Linux with AMD ROCm](#linux-with-amd-rocm). |
| Linux CPU-only | not a release target | none | May compile in limited configurations, but it is not a useful or validated inference target for this project. |
| Windows with NVIDIA CUDA | experimental | `cuda` | Source build only, single node (no tensor or pipeline parallelism). Validated natively on `aarch64-pc-windows-msvc` (NVIDIA RTX Spark N1X); the build glue also covers `x86_64-pc-windows-msvc`. See [Windows with NVIDIA CUDA](#windows-with-nvidia-cuda-experimental). |
| Windows with AMD ROCm | supported (since 0.8) | `rocm` | Source build only, single node. Validated natively on `x86_64-pc-windows-msvc` with a Radeon 8060S (`gfx1151`) and ROCm 10.1.0; runs without the ROCm `bin` directory on `PATH` or `ROCM_PATH` set. See [Windows with AMD ROCm](#windows-with-amd-rocm). |
| OpenXLA / IREE (CPU, CUDA, ROCm/HIP, Metal) | opt-in alpha | `xla-iree` (`xla-backend` for seam-only) | StableHLO compiler backend with IREE runtime (`MLXCEL_BACKEND=xla`); source build with `IREE_DIST` or `make iree`. See [OpenXLA / IREE backend](openxla-backend.md) and [OpenXLA / StableHLO backend](#openxla--stablehlo-backend-xla-backend-xla-iree). |

## Cargo feature flags

Both binaries (`mlxcel` and `mlxcel-server`) build from the same root package, so
one feature set applies to both. Pass them with `cargo build --features <a,b>`.
Shipping builds enable the defaults plus the platform backend flags; the rest are
opt-in seams, diagnostics harnesses, or test scaffolding.

| Feature | Default | Effect |
|---------|---------|--------|
| `surgery` | **on** | Axis A weight-load surgery. Exposes `--surgery <config.yaml>` and `MLXCEL_SURGERY` for `scale` / `add` / `prune` / `replace` / `interpolate` weight-space edits at load time, and pulls in the `mlxcel-surgery` crate. When no surgery config is supplied the load path is byte-for-byte identical to a build without the feature. |
| `webui` | **on** | Bundled offline browser shell for the administrative WebUI (issue #1836). Embeds the `src/webui/assets/` bundle that `make webui` generates (a placeholder page when it was not built; release binaries always carry the real bundle) through `rust-embed` and `mime_guess`, so the binaries serve it with no Node step at run time; see [WebUI bundling](webui/bundling.md). `--no-default-features` drops the assets and the embedding dependencies. |
| `metal` | off | Apple Silicon Metal GPU backend (delegates to `mlxcel-core/metal`). Standard on macOS. |
| `accelerate` | off | Apple Accelerate CPU BLAS backend (delegates to `mlxcel-core/accelerate`). Standard on macOS. |
| `cuda` | off | NVIDIA CUDA GPU backend (delegates to `mlxcel-core/cuda`). Required on NVIDIA hosts; a plain build is CPU-only (see the footgun note below). |
| `rocm` | off | AMD GPU backend on Linux and on Windows x86_64 MSVC (delegates to `mlxcel-core/rocm`), built from the ROCm overlay in `src/lib/mlxcelverse/overlays/rocm/`. Cannot be combined with `cuda` or `metal`. Supported since 0.8; see [Linux with AMD ROCm](#linux-with-amd-rocm) and [Windows with AMD ROCm](#windows-with-amd-rocm). |
| `experimental-backend` | off | Reserves the non-MLX compute-backend seam slot (issue #338). Ships no kernels and adds no runtime dispatch; it only compiles the plug-in boundary where a future non-MLX engine (e.g. FuriosaAI RNGD) would implement `ComputeBackend`. `select_backend()` still folds to MLX. |
| `xla-backend` | off | OpenXLA / StableHLO backend seam (issue #449, [ADR 0004](adr/0004-compute-backend-session-seam-and-stablehlo-family.md)). Pulls in `mlxcel-xla` and compiles the `Backend::Xla` / `Session::Xla` arms and the `MLXCEL_BACKEND=xla` selector, but no native execution engine: the crate is pure-Rust stubs plus the StableHLO graph emitter, so CI builds it unchanged. |
| `xla-iree` | off | `xla-backend` plus real IREE execution (`mlxcel-xla/iree`). Compiles a C shim against a prebuilt IREE runtime and drives the bundled prefill / decode_step graphs. Needs `IREE_DIST` (or the source-build vars below) at build time, so it is a local / opt-in build, not a CI or release default. |
| `xla-reference-diagnostics` | off | `xla-iree` plus `mlxcel-xla/diagnostics` for device-neutral reference capture in native IREE diagnostics. Keeps the eager MLX side on its default CPU backend and qualifies IREE `local-task` without an IREE CUDA source or build tree. Gates the `xla_gemma3_reference_check` and `xla_molmo_reference_check` examples. |
| `xla-diagnostics` | off | Test-only forwarding for Gemma3n intermediate oracle validation. Its pinned reference is the production CUDA runtime, so it enables `cuda` on top of `xla-diagnostics-cpu`. Gates the `xla_llava_reference_check` and `xla_vision_reference_check` examples. Not part of `xla-iree`; production bundles are unchanged. |
| `xla-diagnostics-cpu` | off | `xla-iree` plus `mlxcel-xla/diagnostics`: the CPU-only companion for bounded host-reference checks on machines without a CUDA driver. Gates the `xla_qwen25_vl_window_check`, `xla_qwen3_vl_deepstack_check`, `xla_youtu_vl_reference_check`, `xla_gemma3n_audio_reference_check`, and `xla_gemma3n_sscp_conv_oracle` examples. Deliberately does not replace the qualified `xla-diagnostics` production-target gate. |
| `xla-diagnostics-rocm` | off | `rocm` plus `xla-diagnostics-cpu`: the ROCm-backed companion for production AMD GPU intermediate oracle validation. |
| `xla-micro-oracle` | off | `xla-iree` plus `mlxcel-xla/micro-oracle`: the CPU-capable bounded MLX/IREE operator-oracle harness. Gates the `xla_numeric_probe` example (canonical Rust references, local CPU). With `cuda` added it also gates `xla_mlx_micro_oracle`, which runs each operator's operands through the production MLX CUDA operation and the emitted IREE operation on the IREE `cuda` target and prints `production-mlx` reports carrying the MLX revision and overlay digest, `MLX_ENABLE_TF32`, the compiled CUDA architectures, the IREE compiler and runtime identity, and the first divergent coordinate (#3212). The shared report and comparison layer does not require `cuda`. |
| `test-utils` | off | Test-only helpers. Required to build the `distributed_integration`, `pipeline_e2e`, and `paged_handoff_parity` integration tests (`cargo test --features test-utils`). Not needed for the binaries. |
| `voicechat-mic` | off | Live microphone and speaker client for the Nemotron VoiceChat `/v1/realtime` endpoint (issue #1376). Compiles the `cpal` audio-device crate for `cargo run --example voicechat_microphone --features voicechat-mic` only, never for the library, the server, or CI; see [Nemotron VoiceChat](nemotron-voicechat.md). |

`default = ["surgery", "webui"]`, so a plain `cargo build` enables surgery and the
bundled WebUI only. A real build always adds a platform backend on top, e.g.
`--features metal,accelerate` on Apple Silicon or `--features cuda` on NVIDIA.
Build with `--no-default-features` to drop the `mlxcel-surgery` crate and the
embedded WebUI assets entirely (CI parity tests against pre-surgery behavior, or
constrained embedded targets):

```bash
# Metal + Accelerate, no surgery crate, no WebUI assets.
cargo build --release --no-default-features --features metal,accelerate
```

### OpenXLA / StableHLO backend (`xla-backend`, `xla-iree`)

The XLA path is a two-tier opt-in and never enters Apple-Silicon or CUDA shipping
builds, so those binaries compile none of it and the seam folds to MLX:

- `xla-backend` compiles only the seam: the `Backend::Xla` / `Session::Xla` arms,
  the `MLXCEL_BACKEND=xla` selection, and the StableHLO graph emitter. It needs no
  native toolchain, so CI builds it unchanged.
- `xla-iree` adds the executing runtime. Its build script compiles a C shim
  against a prebuilt IREE distribution, so one of these must be set at build time:
  - `IREE_DIST`: the extracted `iree-dist-<ver>-linux-<arch>` tree (CPU / Vulkan
    dist). The dist's own `bin/iree-compile` lowers the bundled graphs.
  - `IREE_CUDA_HOME` (+ `IREE_CUDA_COMPILE`): a source-built CUDA-enabled IREE
    runtime and a matching cuda-capable `iree-compile`, for the GB10-class GPU
    path. `scripts/iree/setup-cuda.sh` produces this tree.
  - `IREE_ROCM_HOME` (+ `IREE_ROCM_COMPILE`): a source-built HIP/ROCm-enabled
    IREE runtime (`IREE_HAL_DRIVER_HIP=ON`) and a matching rocm-capable
    `iree-compile`, for the AMD ROCm GPU path (`gfx1151` / `gfx1100` /
    `gfx942`). `scripts/iree/setup-rocm.sh` (or `make iree-rocm`) produces this
    tree and prints the matching environment.
  - `IREE_MACOS_HOME` (+ `IREE_MACOS_COMPILE`): a source-built macOS runtime and
    a Metal-capable `iree-compile`, for the Apple Silicon dev path.
    `scripts/iree/setup-macos.sh` produces this tree and prints the matching
    environment.

At runtime, select the backend with `MLXCEL_BACKEND=xla` and tune it with the
`MLXCEL_XLA_*` variables (device, precision, packed quant). See
[Environment variables](environment-variables.md#openxla--stablehlo-backend-variables)
for the full list and [ADR 0004](adr/0004-compute-backend-session-seam-and-stablehlo-family.md)
for the design.

Compiled artifacts (IREE VMFBs for the text bundles and the vision and audio
towers, the ROCm tuning spec, and the native GEMV code objects) are cached
per user under `${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/xla/<cache>`
(`vmfb`, `vision`, `qwen2-vl`, `qwen3-vl`, `molmo-vision`, `molmo2-vision`,
`youtu-vl`, `gemma3n-audio`, `qmv4`), so a second load of the same graph skips
the compile. Earlier releases kept them under the shared temp directory
(`/tmp/mlxcel-xla-*`), where another local user could plant a VMFB, which is
native code on a CPU target (#3248). A cached artifact is loaded only when the
cache root, `xla`, and the cache directory are real directories owned by the
current user without group or other write access, the artifact is a regular
file with the same properties, and every directory above the cache root up to
`/` is a real directory owned by the current user or root that no other user
can write. A root-owned sticky directory such as `/tmp` passes. A
group-writable directory above the root (for example `~/.cache` created under
a `umask` of `002`) passes only on Linux and only when all of these hold: its
group is the process's effective group and it is not other-writable;
`/etc/nsswitch.conf` lists only `files`, `systemd` or `compat` for `passwd`
and `group`, and for `initgroups` if it is present (a missing or unreadable
file, or any other source such as `sss`, `ldap`, `nis` or `winbind`, fails
the check). The file is read as glibc reads it: the colon after the database
name is optional, and because a later line overrides an earlier one, every
line naming one of these databases must be local, and a line that cannot be
parsed refuses. A `+` or `-` compat line in `/etc/passwd` or `/etc/group`,
with or without leading white space, also refuses. Every `/etc/group`
entry for that gid has no member besides the current user; and no other
`/etc/passwd` account has that gid as its primary group. These files are read
once per process. Otherwise that directory is refused with a message naming
it and the fix: `chmod g-w <path>`, or set `MLXCEL_CACHE_DIR` to a private
directory. mlxcel creates its cache directories with mode `0700` and its files
with mode `0600`, removes group write from the directories it manages (and
from the cache root when `MLXCEL_CACHE_DIR` is unset), and never changes
anything above the root. When a check fails, stderr gets one `[mlxcel-xla]
refusing the compiled-artifact cache at <path>: <reason>` line and the graph
is compiled into a fresh private `mlxcel-xla-XXXXXX` directory under the temp
directory instead, so the load still works but pays the compile (that
directory is not removed at exit). To clear the cache, delete
`${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/xla`; the old `/tmp/mlxcel-xla-*`
directories are no longer read and can be deleted.

## macOS on Apple Silicon

Prerequisites:

- Apple Silicon Mac with macOS 15 (Sequoia) or later, for the prebuilt binaries and for source builds.
- Rust toolchain compatible with the Rust 2024 edition.
- Xcode Command Line Tools (`xcode-select --install`).
- Metal toolchain component.
- CMake available on `PATH`.
- `ffmpeg` 5.0 or newer, only if you need video input (`brew install ffmpeg`).
  It is a runtime dependency, not a build one: the build and every text, image,
  and audio path work without it, and `--video` reports a named error when it
  is absent. See [Video input and ffmpeg](#video-input-and-ffmpeg).

```bash
# One-time: install the Metal shader compiler if it is not already present.
xcodebuild -downloadComponent MetalToolchain

git clone https://github.com/lablup/mlxcel.git
cd mlxcel
cargo build --release --features metal,accelerate
```

On macOS, MLX also enables Metal and Accelerate for a plain `cargo build --release`; the explicit features above document the intended backend. Runtime controls such as the MTP `qmv_wide` retry follow the backend actually built, including plain builds. `MLXCEL_BUILD_METAL=OFF` disables the Metal backend and its controls even if the Cargo `metal` feature is selected.

To verify the runtime controls without loading a checkpoint, run `cargo run -p mlxcel-core --profile test-fast --example metal_runtime_switch_probe`. It checks both QMV selection and the decode command-buffer override, then restores their previous values. It reports a skip when no Metal device is available.

For an older plain macOS build affected by [#1988](https://github.com/lablup/mlxcel/issues/1988), start a fresh process with `MLXCEL_QMV_WIDE=0` before the existing server command. This pins the narrower Metal projection kernel at startup while keeping the exactness gate enabled. It may reduce throughput, applies only to Metal, and still requires the loaded model's probe to pass.

The build outputs:

```text
target/release/mlxcel
target/release/mlxcel-server
```

For a model that takes most of unified memory, see [macOS memory guardrails](macos-memory.md) for the available-now figure, the reserve left for macOS, and `MLXCEL_WIRE_WEIGHTS`.

The macOS release workflow also packages a `mlx.metallib` artifact when needed.
If you distribute binaries manually, verify the runtime package layout against the
release workflow rather than assuming the executable alone is always sufficient.

## One-line installer

On Linux, one command installs the prebuilt CUDA or ROCm archives:

```bash
curl -fsSL https://github.com/lablup/mlxcel/releases/latest/download/install.sh | sh
```

`scripts/install.sh` is attached to each release from v0.10.0 on. It detects the
architecture and the GPU stack, downloads the `mlxcel` and `mlxcel-server`
archives with their `.sha256` files, and installs them once both checksums match:

- `<prefix>/lib/mlxcel/` holds the unpacked archives. The CUDA binaries need the
  bundled `include/` directory beside `bin/`
  (see [Linux with CUDA](#linux-with-cuda)).
- `<prefix>/bin/mlxcel` and `<prefix>/bin/mlxcel-server` link into it.

Run it again to upgrade: it replaces `<prefix>/lib/mlxcel` as a whole. To
uninstall, remove that directory and the two links.

| Variable | Default | Effect |
|---|---|---|
| `MLXCEL_VERSION` | `latest` | Release tag to install (for example `v0.10.0`). |
| `MLXCEL_INSTALL_DIR` | `$HOME/.local` | Install prefix. |
| `MLXCEL_GPU_STACK` | detected | Force `cuda` or `rocm` instead of probing the host. |
| `MLXCEL_SKIP_PREREQS` | `0` | Set to `1` to skip the prerequisite report. |

With a pipe, set the variables on `sh`, not on `curl`:
`curl -fsSL <url> | MLXCEL_VERSION=v0.10.0 sh`.

Detection takes an NVIDIA driver first, then a ROCm runtime. A host with neither
is refused, because there is no CPU-only archive. That includes an AMD GPU whose
`amdgpu` driver is loaded without ROCm. A checksum mismatch installs nothing.

The installer does not install system packages. It ends by listing the shared
libraries the loader cannot find, a C library older than the release needs, and
missing CUDA toolkit or hipRTC headers. ROCm archives exist for `x86_64` only.

## Linux with CUDA

Prerequisites vary by distribution and CUDA version. At minimum you need:

- Rust toolchain compatible with the Rust 2024 edition.
- CMake and a C++20-capable compiler.
- CUDA toolkit with `nvcc`.
- NVIDIA driver compatible with the selected CUDA toolkit.
- cuDNN and CUDA runtime libraries required by the pinned MLX build.
- BLAS and LAPACK development packages, including the C headers. MLX's CMake
  resolves `cblas.h` and `lapacke.h`, so the `lapacke` headers must be present,
  not only the runtime libraries.
- `ffmpeg` 5.0 or newer, only if you need video input
  (`sudo apt-get install -y ffmpeg`). Runtime only, same as on macOS; see
  [Video input and ffmpeg](#video-input-and-ffmpeg).

On Debian/Ubuntu (x86_64 or aarch64) the build packages are:

```bash
sudo apt-get install -y \
    build-essential cmake git \
    libopenblas-dev liblapack-dev liblapacke-dev
# CUDA toolkit (nvcc) and cuDNN come from NVIDIA's apt repository, e.g.
#   cuda-toolkit-13-0  cudnn9-cuda-13
```

`liblapacke-dev` is the package that ships `lapacke.h`; `liblapack-dev` alone
omits it and the MLX CMake configure step fails with `LAPACK_INCLUDE_DIRS` set
to `NOTFOUND`.

Example build shape:

```bash
git clone https://github.com/lablup/mlxcel.git
cd mlxcel
cargo build --release --features cuda
```

> **CPU-only build footgun.** A plain `cargo build --release` on Linux uses the
> default features (no `cuda`) and produces a CPU-only binary. It still loads and
> generates, but silently runs MLX on the host CPU at a fraction of GPU
> throughput (single-digit tok/s on GB10 instead of hundreds), so the mistake is
> easy to miss. Always pass `--features cuda` on an NVIDIA host.

If CUDA is not installed under `/usr/local/cuda`, set `CUDA_HOME`:

```bash
CUDA_HOME=/opt/cuda cargo build --release --features cuda
```

### glibc of the release archives

The Linux release archives (CUDA and ROCm) need glibc 2.39 or newer and the
libstdc++ of Ubuntu 24.04, so they run on Ubuntu 24.04 and later but not on
22.04. On an older system the binary stops with ``version `GLIBC_2.39' not
found``; build from source there. `x86_64` CUDA archives up to v0.10.0-rc.1 can
need glibc 2.43 (Ubuntu 26.04) instead.

A binary needs at least the glibc it was linked against, so a build on a newer
distribution does not run on 24.04. The release workflow compiles the `x86_64`
CUDA binaries in an Ubuntu 24.04 container
([`docker/Dockerfile.cuda-build`](../docker/Dockerfile.cuda-build)) and checks
every Linux archive with `scripts/ci/check_glibc_baseline.sh`. The same build
runs locally with Docker and rustup, without a GPU:

```bash
CARGO_TARGET_DIR="$PWD/target/cuda-container" scripts/build_cuda_release_container.sh
scripts/ci/check_glibc_baseline.sh target/cuda-container/release/mlxcel
```

### CUDA architecture selection

> **Volta (sm_70) requires a CUDA 12.x toolchain.** CUDA 13 removed support for Volta, so its `nvcc` rejects `compute_70` outright with `nvcc fatal : Unsupported gpu architecture 'compute_70'` before compiling anything. The published release archives are built against CUDA 13 and therefore contain no sm_70 code at all, and the project's CUDA CI runners carry CUDA 13, so the repository disables the `cuda-sm70-compile` gate rather than letting it fail on every run. Restoring it needs a CI runner with CUDA 12.x installed. Building for a V100 or any other Volta card means a source build on a host with CUDA 12.x installed. This was verified on CUDA 12.9.41, which compiles sm_70 without complaint.


`src/lib/mlxcel-core/build.rs` reads `MLX_CUDA_ARCHITECTURES`. If it is unset,
the build script detects the compute capability with `nvidia-smi` and spells it
the way the release workflow spells it: Hopper gets CUDA's architecture-specific
`a` suffix (`90` becomes `90a`), and Blackwell (`sm_100`, `sm_120`, `sm_121`)
stays plain. Detection failure falls back to `90a`. An auto-detected build and a
published one therefore differ in which architectures they cover and never in
what machine code those architectures get, which is the point: before issue
#1943 the rule suffixed everything from SM 90 up, so a default build on a GB10
produced `121a` while the release archives for the same card carried `121`.

An explicitly set `MLX_CUDA_ARCHITECTURES` is used verbatim, so spell it the same
way by hand: `90a` for Hopper, plain for Blackwell. The rest of this section is
why Blackwell is plain.

On Blackwell the `a` suffix decides something else. MLX compiles the hardware
block-float converters in `mlx/backend/cuda/quantized/nvfp4_quantize.cuh`, the
ones that issue `cvt.rn.satfinite.e2m1x2.f32`, only when nvcc is compiling for
an architecture-specific target, which it signals with `__CUDA_ARCH_SPECIFIC__`.
A plain `121` build therefore compiles them out, and both NVFP4 and MXFP4
quantization fall back to a scalar CUTLASS conversion sequence with nothing in
the build output saying so.

Putting `121a` in the list would fix that by charging every translation unit
for it. CUTLASS derives `CUTLASS_ARCH_MMA_SM121A_ENABLED` from the same macro,
so the decode kernels compile differently too, and on a device the suffix
matches, the architecture-specific image is the one the driver loads rather
than an alternative it can ignore. On this project's GB10 that is 12.7 MB of
extra archive and a different `qmv` on every Blackwell machine, to fix a
converter no decode kernel calls.

So the list stays plain and `src/lib/mlxcelverse/CMakeLists.txt` adds the
architecture-specific image to `fp_quantize.cu` alone, which is the only
translation unit that can reach those converters. You get the hardware path
without asking for it, and without it reaching anything else. Building with
`121a` is a step backwards, not a step forwards, and it is also self-defeating:
the injection skips a capability the list already names architecture-specific,
because asking nvcc for the same `--generate-code` twice is an error rather than
a no-op. `121f` is worse still, because it satisfies the converters' dispatcher
gate but not their own gate and fails to compile outright.

Hopper's `90a` is a different case: it is what both release lists ship, so the
auto-detected spelling matches it. At the current MLX pin the suffix no longer
gates anything on its own. Upstream commit `44540d12` moved `qmm_sm80`,
`qmm_sm90` and `gather_gemm` to runtime NVRTC compilation and removed the
`MLX_CUDA_SM90A_ENABLED` definition an earlier version of this section cited,
and `jit_module.cpp` now derives the NVRTC `--gpu-architecture` from the running
device, appending `a` itself from compute capability 9 up. Cross-compiling the
pinned tree at `90` and at `90a` agrees: `qmm_sm90.cu`, `qmm.cu` and
`qmm_sm80.cu` emit no device function at either spelling, and `qmv.cu` and
`fp_qmv.cu` emit identical SASS apart from the `EF_CUDA_ACCELERATORS` header
flag that marks a cubin architecture-specific.
`CUTLASS_ARCH_MMA_SM90A_ENABLED` still keys on `__CUDA_ARCH_FEAT_SM90_ALL`, so
a later pin can make it matter again.

```bash
# Hopper / GH200-style target, spelled the way the release workflow spells it.
MLX_CUDA_ARCHITECTURES=90a cargo build --release --features cuda

# GB10 / DGX Spark-style target used by the release workflow. Plain: the
# hardware NVFP4/MXFP4 converter is added to one translation unit by CMake.
MLX_CUDA_ARCHITECTURES=121 cargo build --release --features cuda

# Multiple targets, if your MLX/CUDA toolchain supports them.
MLX_CUDA_ARCHITECTURES="90a;121" cargo build --release --features cuda
```

To confirm what a finished build carries, read the archive rather than the
environment variable. A correct Blackwell build has the fp4 instruction in
`fp_quantize.cu.o`, exactly one architecture-specific image in the whole
archive, and its forward-JIT PTX untouched:

```bash
A=$(ls -d target/release/build/mlxcel-core-*/out/build/lib/libmlx.a | head -1)
mkdir -p /tmp/mlxq && (cd /tmp/mlxq && ar x "$A" fp_quantize.cu.o qmv.cu.o)
cuobjdump --dump-sass /tmp/mlxq/fp_quantize.cu.o | grep -c F2FP.SATFINITE.E2M1  # > 0
cuobjdump --list-elf  /tmp/mlxq/qmv.cu.o | grep -c 'sm_[0-9]*a'                 # 0: decode untouched
cuobjdump --list-elf  "$A" | grep -c 'sm_[0-9]*a'                               # 1
cuobjdump --dump-ptx  "$A" | grep -c '.target sm_121$'                          # > 0
```

One checkout can hold several of those build directories, one per feature set
and architecture list, so confirm the one you are reading is the one you meant:
`grep MLX_CUDA_ARCHITECTURES "$(dirname "$A")/../CMakeCache.txt"` names the list
it was configured with.

Do not look for `cvt.rn.satfinite.e2m1x2` in the PTX. The injection emits a
cubin and no PTX, and the PTX that is emitted comes from the plain `compute_121`
pass, which takes the fallback arm, so that grep returns zero on a correct
build. The SASS count above is the one that distinguishes the two builds.

If the architecture list a binary was built with does not cover the GPU it is
started on, it refuses to start and says so, naming both the list it carries and
the compute capability it found, instead of failing later with an opaque CUDA
load error at the first kernel launch (issue #1537). Two cases produce that: a
published x86_64 archive, whose matrix starts at `80`, on a pre-Ampere card such
as a V100; and a source build made on a host where `nvidia-smi` was unavailable,
which falls back to `90a` and so cannot run on its own build machine. The fix in
both cases is the rebuild above with `MLX_CUDA_ARCHITECTURES` set to the target
device. Set `MLXCEL_TRACE_ARCH` (see
[Environment variables](environment-variables.md)) to print the running
capability, the compiled list, and whether the device is served by a cubin or by
JIT-compiled PTX; the same summary appears next to the `Detected N GPU(s)` line
at startup. `MLXCEL_DEVICE=cpu` bypasses the refusal, so a binary built for the
wrong architecture can still be run on the CPU while a correct one is built.

The repository release workflow builds two Linux CUDA targets on self-hosted
runners, each as one fat binary: aarch64 covering GH200 (`90a`), GB200 (`100`),
and GB10 (`121`) in a single build (`90a;100;121`), and x86_64 covering Ampere
through Blackwell (`80;86;89;90a;100;120`). Blackwell is plain in both for the
reason above, with the hardware converter added to one translation unit by
CMake. For each target the `mlxcel` CLI and the
`mlxcel-server` are published as separate archives (`mlxcel-...` and
`mlxcel-server-...`, each roughly 347 MB) so a consumer downloads only the one
it needs.

The third Linux target, [x86_64 ROCm](#linux-with-amd-rocm), covers seven
[RDNA targets](#gpu-targets-for-distributable-builds). Its archives contain
`bin/` and a `BUILD_INFO.txt` listing the HIP version and ROCm libraries used
at build time.

Every published release also ships a CycloneDX SBOM named
`sbom-<version>.cyclonedx.json.gz` for supply-chain transparency and
vulnerability scanning. Treat other GPU/OS combinations as source builds that
need local validation.

### ROCm architecture selection

`src/lib/mlxcel-core/build.rs` reads `MLX_ROCM_ARCHITECTURES`. If it is unset, the build script asks `rocminfo` for the GPU agent's `gfx` target and fails with a named error when no agent is reported, which is what happens in a container that cannot reach `/dev/kfd`. Setting the variable bypasses detection entirely and is used verbatim, so a build host with no visible GPU can still produce a binary for one.

```bash
# The Radeon 8060S (Ryzen AI MAX+ 395) used for ROCm validation.
MLX_ROCM_ARCHITECTURES=gfx1151 cargo build --release --features rocm

# Multiple targets, semicolon-separated.
MLX_ROCM_ARCHITECTURES="gfx1100;gfx1151" cargo build --release --features rocm
```

Every entry must be a HIP target ID: `gfx` followed by lowercase hex digits (`gfx1151`), a generic target (`gfx11-generic`), or a target with feature suffixes (`gfx90a:xnack+`). Anything else, such as `native`, an uppercase name or an option string, stops the CMake configure step with `Not a HIP target ID`, because each entry becomes an `--offload-arch` compiler argument.

HIP coverage is not the ordering CUDA coverage is. A CUDA cubin runs on a higher minor revision and its PTX JITs forward across majors, so a list can cover a device it does not name. A HIP code object is built for one `gfx` target and runs on that target only, with no JIT fallback, so `gfx1151` and `gfx1150` are unrelated despite the adjacent numbers and a list covers exactly the targets it names. Target-feature suffixes (`gfx90a:xnack+`) select code-object features on one target rather than naming another, so they are ignored when the list is compared against the device.

A binary whose compiled `gfx` list does not contain the device it is started on refuses to start and names both, rather than failing later with an opaque HIP error at the first kernel launch (issue #1805). Set `MLXCEL_TRACE_ARCH` (see [Environment variables](environment-variables.md)) to print the running target, the compiled list and whether it is covered; the same summary appears next to the `Detected N GPU(s)` line at startup, alongside the device name and its memory. `MLXCEL_DEVICE=cpu` bypasses the refusal, so a binary built for the wrong target can still run on the CPU while a correct one is built.

### Prebuilt CUDA artifact: runtime requirements

MLX's CUDA backend compiles some kernels at runtime with NVRTC the first time
they run (gather and other indexing kernels, and since the 2026-07 MLX pin
also the quantized matmul kernels), so a prebuilt binary needs CUDA headers
available on the deployment host, not only the runtime libraries:

- **CCCL (libcu++) headers** are bundled inside the prebuilt Linux CUDA
  archives (both aarch64 and x86_64). Each unpacks to `bin/` + `include/cccl/`,
  the layout MLX's JIT looks for relative to the executable
  (`<exe-dir>/../include/cccl`). Keep `mlxcel`/`mlxcel-server` under `bin/` and
  the `include/cccl/` directory beside it; do not flatten them. The runtime
  resolves the bundled headers from the executable's canonical path
  (`/proc/self/exe`), so any launch style works, including a relative
  `./mlxcel`. Set `MLXCEL_CCCL_DIR` to point the JIT at the CCCL headers
  explicitly, e.g. when embedding mlxcel and keeping a flat binary layout.
- **CUTLASS/CuTe headers** are bundled the same way (`include/cute/` and
  `include/cutlass/` beside `bin/`). The MLX pin from 2026-07 on JIT-compiles
  the quantized matmul kernels (`qmm`, `gather_gemm`) with NVRTC, and those
  kernels include `<cute/...>`/`<cutlass/...>`. The JIT resolves them from
  `<exe-dir>/../include`; set `MLXCEL_CUTLASS_DIR` to a directory containing
  `cute/` and `cutlass/` to override, e.g. for a flat embedded layout. Source
  builds fall back to the build tree automatically. Without these headers the
  first quantized-model run fails with
  `cannot open source file "cute/numeric/numeric_types.hpp"`.
- **CUDA toolkit headers** come from the host. Install the CUDA toolkit and set
  `CUDA_HOME` (or `CUDA_PATH`) if it is not at `/usr/local/cuda`. Without them
  the first NVRTC compile fails with `cannot open source file` errors. The JIT
  reads only a few of them. With CUDA 13.0 on GB10 a cold-cache run opens
  `cuda_fp16.h`, `cuda_bf16.h`, `cuda_fp8.h`, `cuda_fp6.h`, `cuda_fp4.h` (and
  the `.hpp` files of the last three), `cuComplex.h`, `cuda_runtime_api.h` and
  `vector_types.h`, and nothing else from the toolkit. All of these are in the
  CUDA EULA's Attachment A ("CUDA Floating Point Type Headers" and "CUDA
  Headers for Runtime Compilation"), so a host without the toolkit, such as a
  slim container image, should need just the headers in
  [`scripts/ci/nvrtc_header_allowlist.txt`](../scripts/ci/nvrtc_header_allowlist.txt)
  in a directory `$CUDA_HOME/include`. That is compile-checked (below), and the
  [CUDA container image](#cuda-container-image) ships only those headers: a
  cold-cache Qwen3 run in it opened the same 11 and nothing else from the
  toolkit ([record](benchmark_results/docker-cuda-smoke-gb10-2026-11-29.md)). The
  kernels no longer need `cuda_runtime.h`, `cooperative_groups.h`,
  `math_constants.h` or `mma.h`, which are not on that list. `scripts/ci/check_nvrtc_headers.py` compiles
  every JIT kernel source against the listed headers alone and runs in the
  release workflow; the record is
  [`nvrtc-headers-gb10-2026-11-29.md`](benchmark_results/nvrtc-headers-gb10-2026-11-29.md).
  It has run with NVRTC 13.0 on Linux aarch64 only.
- **CUDA shared libraries** come from the host toolkit too. The binary links
  `cudart`, `cublas`, `cublasLt`, `cufft`, `cusolver`, `nvrtc` and cuDNN
  dynamically. cuSOLVER joined that list when the MLX pin moved to `81ba1c6a`
  (MLX's CUDA backend now uses it for Cholesky and initializes it at startup),
  so a runtime-only install that omits it fails at launch with
  `libcusolver.so...: cannot open shared object file`. The full CUDA toolkit
  package ships all of them.
- An NVIDIA driver matching the CUDA toolkit must be present to run on the GPU.

Compiled kernels are cached on disk (`MLX_PTX_CACHE_DIR`; `mlxcel` and
`mlxcel-server` default it to `~/.cache/mlxcel/cuda-ptx/<mlx-commit>`, other
binaries fall back to the per-user `$TMPDIR/mlx-<euid>/<mlx-version>/ptx`, on
Windows `%TEMP%\mlx\<mlx-version>\ptx`), so only the first run of each kernel variant pays the NVRTC cost. This includes
the custom kernels behind mlxcel's fused decode paths (fused MoE, SSM), which
upstream MLX recompiled in every process and which therefore used to add about
a second to each `mlxcel generate` on GB10 (lablup/mlxcel#2492). Entries sit
in a subdirectory named after the GPU's compute capability and the NVRTC
version (for example `sm121-nvrtc13.0`), so a cache shared by several GPUs or
toolkits never hands one of them code built for another.

The cache directory is used only when every component of its path, from the
directory itself up to `/`, is owned by you or by root and is not group- or
other-writable (a root-owned sticky directory such as `/tmp` is fine);
anyone who can write it could plant compiled code that your process loads
(lablup/mlxcel#2539). Otherwise mlxcel prints one line,
`mlxcel: CUDA kernel disk cache disabled: <directory> <reason>` (the reason is
`is not owned by the current user`, `is group- or other-writable`,
`is a symbolic link`, `is not a directory`, or `cannot be resolved`), and
compiles every kernel in every run. Fix it by removing group and other write access
from the named directory (`chmod go-w <directory>`) or by pointing
`MLX_PTX_CACHE_DIR` at a private directory. A `umask` of `002` (the default
for user private groups on Ubuntu) creates group-writable directories, so
`mlxcel` and `mlxcel-server` create their default cache directories with mode
`0700` and remove group write access from the ones they manage when an earlier
release created them that way: `cuda-ptx` and `cuda-ptx/<mlx-commit>`, plus
`~/.cache/mlxcel` itself when `MLXCEL_CACHE_DIR` is unset. Only directories you
own are changed. Other write access is not something a `umask` leaves behind, so
it is not repaired and stays refused with the notice.

A directory mlxcel does not manage that its group can write (an explicit
`MLX_PTX_CACHE_DIR` or `MLXCEL_CACHE_DIR`, `~/.cache`, a volume root with
`fsGroup`) is accepted only when others cannot write it, the group is your
process's own group, and that group is provably yours alone: local accounts
only in `/etc/nsswitch.conf`, no other member in `/etc/group`, no other account
in `/etc/passwd` with it as primary group (lablup/mlxcel#3503). Otherwise it is
refused with the notice.

In a container, the volume root is often root-owned and mode `0777`, or the
image has no passwd entry for the uid, and neither can be fixed from inside a
nonroot pod. Set `MLXCEL_CACHE_TRUSTED_ROOT` to the volume root (it may equal
`MLXCEL_CACHE_DIR`): the root and what is above it are then not checked, and
everything below it must be a real directory you own that no one else can
write. Use it only where no other uid can write that root. Where that is not
certain, put mlxcel one level down (`MLXCEL_CACHE_DIR=/cache/mlxcel` with
`MLXCEL_CACHE_TRUSTED_ROOT=/cache`), so that no other directory of yours, the
model store included, sits beside the cache directly in the root; see the
variable's entry in [environment-variables.md](environment-variables.md) for
what the opt-in gives up. The private-group rule above looks at the image's
account files only, so do not give the pod's `fsGroup` or `runAsGroup` to a
container that runs as another uid.

`MLX_PTX_CACHE_DIR` and `MLXCEL_CACHE_DIR` must be absolute paths for this cache: a relative one would resolve against the current directory, which anyone can pick for you. The notice then reads `MLX_PTX_CACHE_DIR must be an absolute path, got "<value>"`, and nothing is created. On Windows, `\cache` and `C:cache` count as relative. `MLXCEL_CACHE_DIR` is not consulted when `MLX_PTX_CACHE_DIR` is set, and an empty value of either counts as unset.

On Windows the same rule reads owners and ACLs (lablup/mlxcel#2797). A folder such as `D:\mlxcel` usually inherits write access for Authenticated Users from the drive, so every component below the drive root must have an owner that is you, SYSTEM, Administrators or TrustedInstaller (which owns `C:\Windows`, where the profile of a service running as SYSTEM or NetworkService lives), and no entry granting write access to any other account. Otherwise the notice gives the reason `is writable by <SID>`, `is not owned by the current user`, `has no access control list` (a FAT or exFAT volume reports none), `cannot be inspected`, `is a symbolic link` (a symlink or junction at a name only mlxcel creates: `sm<cc>-nvrtc<version>`, and `mlx`, `<mlx-version>` and `ptx` in the temp fallback), `is not a directory`, `cannot be created`, or `cannot be resolved`. Remove the entry with `icacls <directory> /remove <account>`, also from the parent it was inherited from, or point `MLX_PTX_CACHE_DIR` at a private directory such as one under your profile. The drive root is not checked: by default it lets Authenticated Users create subdirectories on every drive, which does not let them delete or rename another account's, and what it grants to inherit shows on a first component that keeps inheritance, which is checked. Nothing is repaired on Windows, since an ACL is yours to change. A cache entry (`.ptx` or `.txt`) is used only if it is a regular file, not a reparse point, that passes the same owner and write rules, so entries left in a directory that was shared before you made it private are not loaded: the kernel is compiled again and the entry replaced.

Since lablup/mlxcel#2797 `mlxcel` and `mlxcel-server` on Windows use `.cache\mlxcel\cuda-ptx\<mlx-commit>` under the profile directory the Known Folder API reports (the `USERPROFILE` variable does not move it), or `MLXCEL_CACHE_DIR`, as documented. Earlier releases created that directory but kept their entries in `%TEMP%\mlx`, because the overlay read the variable through the C runtime's copy of the environment, so the first run after an upgrade compiles once and `%TEMP%\mlx` can be deleted.

A `..` in `MLX_PTX_CACHE_DIR` is resolved before any directory is created. A cache entry (`.ptx` or `.txt`) is used only if it is a regular file, not a symlink, owned by you or by root with no group or other write access; otherwise the kernel is compiled again and the entry is replaced. Entries that an earlier release wrote under a `umask` of `002` are therefore recompiled once.

Entries from the earlier flat layout directly under the cache root are no longer read. Publish temporaries are created with `O_EXCL` and `O_NOFOLLOW`, and ones older than an hour are swept.

### CUDA container image

The release workflow publishes `ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13` (and a `-debug` variant) for `linux/amd64` and `linux/arm64`, built from [`docker/Dockerfile.cuda`](../docker/Dockerfile.cuda), and the Helm chart `oci://ghcr.io/lablup/charts/mlxcel`. [Running mlxcel in Docker](docker.md) covers the tags, GPU host requirements, volumes and the kernel cache trust rules, health, shutdown, API keys and building the image yourself; [Running mlxcel on Kubernetes](kubernetes.md) covers the chart. Both list what has and has not been validated.

### C++ ISA baseline (`MLXCEL_CXX_MARCH`)

In release builds the C++ bridge defaults to `-march=native`, which tunes for
(and only runs on) the build host's CPU. That is correct for builds that run
where they are built (developer machines, the per-machine GB10/GH200 release
assets). For a binary that must run on other machines, set `MLXCEL_CXX_MARCH`
to a portable baseline; the release workflow's x86-64 assets use `x86-64-v3`
(AVX2):

```bash
# Portable x86-64 build (any AVX2-capable CPU, ~2013+).
MLXCEL_CXX_MARCH=x86-64-v3 cargo build --release --features cuda

# Omit -march entirely (compiler default baseline).
MLXCEL_CXX_MARCH=none cargo build --release --features cuda
```

MSVC has no `-march=native`, so a Windows build defaults to the target's
baseline ISA, and an explicit value is passed through as `/arch:<value>` (for
example `MLXCEL_CXX_MARCH=AVX2` on x64 or `armv8.2` on arm64).

## Windows with NVIDIA CUDA (experimental)

A native `mlxcel.exe` / `mlxcel-server.exe` with the `cuda` feature, built with
MSVC (lablup/mlxcel#58). This is a source build for a single machine:
tensor parallelism, pipeline parallelism, disaggregated serving and cluster
bring-up are refused at startup on Windows (see
[Current limits](#current-limits-on-windows)). WSL2 with the Linux CUDA path
above remains the supported alternative.

Validated configuration: `aarch64-pc-windows-msvc` on an NVIDIA RTX Spark N1X
(Blackwell, `sm_121`, driver 616.62), Visual Studio 2026 (MSVC 14.51), CUDA
13.4.3 and cuDNN 9.27. The build glue resolves `x64` and `arm64` toolkit
layouts alike. An `x86_64-pc-windows-msvc` build with CUDA 13.4.3 and cuDNN
9.27 compiles and links (lablup/mlxcel#2640), but no x64 NVIDIA host has run
it yet.

### Prerequisites

- Visual Studio 2022 or newer with the "Desktop development with C++" workload.
  Its bundled CMake and Ninja are enough; nvcc needs MSVC `cl.exe` as its host
  compiler, so the GNU toolchain does not work.
- Rust with the MSVC target of the machine (`x86_64-pc-windows-msvc` or
  `aarch64-pc-windows-msvc`), not a `-gnu` target.
- CUDA Toolkit 13.x and cuDNN 9 built for CUDA 13. CUDA 12.x is not handled
  yet: its Windows layout keeps the DLLs in `bin\` rather than `bin\<arch>\`.
  On x64 the CUDA installer works. cuDNN must use the redistributable archive
  layout (below); the cuDNN installer's `lib\13.x\x64` layout is not searched.
  For Windows on Arm NVIDIA ships only the redistributable archives
  (`windows-arm64` entries under
  `developer.download.nvidia.com/compute/cuda/redist/` and `.../cudnn/redist/`):
  unpack the `cuda_cudart`, `cuda_nvcc`, `cuda_crt`, `cuda_nvrtc`, `cccl`,
  `libcublas`, `libcufft`, `libcusolver`, `libcusparse`, `libnvjitlink` and
  `libnvvm` archives and the cuDNN archive into one directory. No
  administrator rights are needed.
- An NVIDIA display driver that supports the toolkit.

The toolkit layout the build expects is `bin\nvcc.exe`, `include\`,
`lib\<arch>\` and `bin\<arch>\`, where `<arch>` is `x64` or `arm64`. cuDNN may
live in the same directory or in its own root with the same layout.

### Build

Run from a Visual Studio developer prompt for the target architecture
("x64 Native Tools" or "ARM64 Native Tools Command Prompt"), so that `cl.exe`,
CMake and Ninja are on `PATH`:

```bat
set CUDA_PATH=C:\path\to\cuda
rem Only when cuDNN is not unpacked into CUDA_PATH:
set CUDNN_PATH=C:\path\to\cudnn
cargo build --release --features cuda
```

`CUDA_HOME` is honored ahead of `CUDA_PATH`. The build uses the Ninja
generator for MLX unless `CMAKE_GENERATOR` is set: the Visual Studio generator
cannot compile `.cu` files without NVIDIA's MSBuild integration installed into
Visual Studio. The architecture list is detected with `nvidia-smi` as on Linux
(`MLX_CUDA_ARCHITECTURES` overrides it).

What the Windows build does differently from Linux:

- Links the CUDA import libraries from `lib\<arch>` and delay-loads the CUDA and
  cuDNN DLLs through MLX's own hook, which resolves them from one runtime
  directory (see [below](#cuda-runtime-directory-and-bundle)); without a
  bundle that is the toolkit's `bin\<arch>` directory recorded at build time.
  mlxcel's overlay of that hook
  (`overlays/cuda/mlx/backend/cuda/delayload.cpp`) also loads each DLL so that
  its own imports resolve from the same directory, and preloads the DLLs that
  NVRTC (`nvrtc-builtins`) and cuDNN (`cudnn_engines_*`, `cudnn_ops`, ...)
  open by plain name on first use. The
  binary therefore runs, including the first JIT compile, without the toolkit
  on `PATH` and without `CUDA_PATH`. The display driver's `nvcuda.dll` is not
  delay-loaded; it comes from the driver.
- Links the OpenBLAS that MLX's CMake downloads for its CPU backend and copies
  `openblas.dll` next to the built executables.
- Compiles the C++ bridge with MSVC options (`/std:c++20`, `MLX_STATIC`,
  `/fp:fast`) instead of the GCC/Clang spellings.
- Records the toolkit's `include\` directory for NVRTC, so the runtime kernel
  compiler finds the CUDA headers without `CUDA_PATH` being set at run time.

Without a runtime bundle the executables depend on the build machine's
toolkit directory at run time. To run them on another machine, build the
bundle described next.

### CUDA runtime directory and bundle

Every CUDA, cuDNN and NVRTC DLL comes from one runtime directory, chosen once
per process from these candidates (lablup/mlxcel#2640, the same design as the
[ROCm bundle](#runtime-directory-and-bundle)):

1. `MLXCEL_CUDA_RUNTIME_DIR`, which must be an absolute path. When it is set it
   is the only candidate: a relative path, or a directory without the CUDA
   runtime DLL, stops the binary at its first CUDA call with a message naming
   the problem.
2. The directory of `mlxcel.exe` (or `mlxcel-server.exe`), when it holds the
   CUDA runtime DLL the binary imports. nvcc links the CUDA runtime
   statically, so this is the cuBLASLt DLL (`cublasLt64_13.dll` for CUDA 13),
   read from the binary's own delay-import table.
3. The toolkit and cuDNN `bin\<arch>` directories recorded at build time. A
   developer build with the toolkit at its build path needs no bundle and no
   variable, and loads as before.

The binaries print the choice once, for example
`[mlx-cuda] CUDA runtime: C:\mlxcel\bin (executable directory)`. In a bundle
(the first two cases) a DLL missing from the directory stops the binary with
the full path it expected; it is never taken from another CUDA installation,
the current directory or `PATH`. That includes the DLLs the libraries open by
name rather than import (`nvrtc64_*`, `nvrtc-builtins*`, `cublas64_*`,
`cublasLt64_*`, `nvJitLink_*` and the `cudnn_*` sub-libraries): the binary
checks for all of them before it loads any CUDA DLL and preloads them from the
bundle. It checks for `cusparse64_*` too, which only cuSOLVER imports, so a
missing cuSPARSE is named rather than reported as a failed cuSOLVER load. A
bundle that lacks the cuBLASLt DLL itself does not qualify as a
bundle; when the build-time toolkit is then missing too, the binary names
the cuBLASLt path it expected in the executable's directory. The display
driver's `nvcuda.dll` is not part of the bundle.

The CUDA libraries also name DLLs outside the bundle, which they open
themselves: the driver's `nvcuda.dll` and `nvcudart_hybrid64.dll`,
`zlibwapi.dll` (cuDNN), `cask_profile_interface.dll` (a cuDNN profiling
hook) and `nvtileiras64.dll` (nvJitLink). The binary does not load or check
these, so Windows' standard search order applies to them: the executable's
directory, System32, the Windows directory and `PATH`. The same holds for
`cudnn_ext64_9.dll` and `cudnn_engines_tensor_ir64_9.dll` when a bundle lacks
them, because the check does not require them (earlier cuDNN 9 releases do not
ship them; the packaging script does).

The current directory is not in that search (lablup/mlxcel#2641): at startup,
in a bundle and in a developer build alike, the binary calls
`SetDllDirectoryW(L"")`, which removes only the current directory. A same-named
DLL in the working directory is therefore not loaded, unless the working directory
is also the executable's directory (running `.\mlxcel.exe` from `bin`), because the
executable's directory stays in the search. `nvcuda.dll` still resolves from
System32. `SetDefaultDllDirectories` was rejected because it also changes the
search for everything else the process and the display driver load.

This does not close the path entirely. `PATH` stays in the search, so a DLL with
one of these names in a directory on `PATH` still loads (on a machine without the
driver that includes `nvcuda.dll`), and a relative `PATH` entry such as `.` puts
the current directory back. Keep `PATH` to absolute directories other users cannot
write to. `SearchPathW` does not honor the setting, so a library that looks a file
up that way still finds it in the current directory. A child process does not
inherit the setting (measured on Windows 11), so the programs `mlxcel` starts keep
the standard search of their own, current directory included: `ffmpeg` and
`ffprobe` for video input and, in `xla-backend` builds, the IREE compiler.
If you use those, still start `mlxcel` from a directory other users cannot write
to. A DLL you kept only in the working directory no longer loads: put it beside the
executable.

The DLLs the executable imports directly (`openblas.dll` or `libopenblas.dll`,
`MSVCP140.dll` and `VCRUNTIME140.dll`) load before any of this runs, so the binaries
are linked with `/DEPENDENTLOADFLAG:0xA00`: Windows looks for them only in the
executable's directory and System32, not in the current directory or on `PATH`.
Keep OpenBLAS beside the executable, as the build and the bundle do, and install
the Visual C++ runtime so that it is in System32, or keep it beside the executable.
With the DLL missing, the binary stops with a not-found error rather than taking a
copy from the working directory.

On the validated RTX Spark N1X, a generate run that reaches cuDNN loads
`nvcuda.dll` from System32 and the driver's `nvcudart_hybrida64.dll` (the
arm64 name) from its DriverStore folder. `zlibwapi.dll`,
`cask_profile_interface.dll` and `nvtileiras64.dll` do not load, and the two
optional cuDNN sub-libraries load from the bundle.

`scripts/package_windows_cuda_runtime.py` (Python 3, standard library) builds
the bundle from the toolkit, cuDNN and the CUDA build tree:

```bat
python scripts\package_windows_cuda_runtime.py --cuda-path C:\path\to\cuda --out dist
```

This writes `dist\mlxcel-cuda-runtime-<version>-win-<x64|arm64>.zip`:

- `bin\` holds the DLLs `mlxcel` loads: cuBLAS, cuBLASLt, cuFFT, cuSOLVER,
  cuSPARSE, nvJitLink, NVRTC and its builtins, cuDNN and its nine
  sub-libraries (for CUDA 13.4 and cuDNN 9.27), and the build's OpenBLAS DLL.
  `bin\` is the runtime directory.
- `include\` holds the headers the NVRTC kernel compiler needs: the CUDA
  headers the JIT kernels reach (`cuda_fp16.h`, `cuda_bf16.h`, `cuComplex.h`, ...),
  CCCL (`include\cccl`, the release the build fetched) and CUTLASS (`cute\`,
  `cutlass\`). The binaries use it when it sits in or beside the runtime
  directory.
- `licenses\` holds the CUDA EULA, the cuDNN license, and the CCCL and
  CUTLASS licenses.

The DLL list was derived from the import tables and embedded DLL names of the
CUDA 13.4.3 and cuDNN 9.27 `windows-x86_64` DLLs, and checked against the
loaded-module list of generate and server runs on an arm64 RTX Spark N1X. No
listed DLL was missing. cuFFT, cuSOLVER and cuSPARSE did not load in those
runs, and a missing cuFFT does not stop a run that never calls it. cuDNN loads
only when a run reaches its attention path, such as prefill of a long prompt
on Llama 3.1 8B. The script reads
CCCL, CUTLASS and OpenBLAS from the build's `out\build\_deps` directory,
found under `CARGO_TARGET_DIR` (or `target`); `--deps-dir` names it when there
is more than one CUDA build. It fails naming every DLL, header or license file
the inputs lack, so a DLL renamed in a later CUDA or cuDNN release is caught
when packaging. Copy `mlxcel.exe` and `mlxcel-server.exe` into the extracted
`bin\`, or set `MLXCEL_CUDA_RUNTIME_DIR` to it; `--stage-dir <empty dir>`
copies the tree instead of zipping it, and `--add-binary <file>` (repeatable)
copies the binaries in the same step:

```bat
python scripts\package_windows_cuda_runtime.py --cuda-path C:\path\to\cuda --stage-dir dist\mlxcel --add-binary target\release\mlxcel.exe --add-binary target\release\mlxcel-server.exe
```

Notes:

- License files. The script takes the CUDA EULA from `EULA.txt` (installer
  layout) or `LICENSE` in the toolkit root, the cuDNN license from `LICENSE`
  in the cuDNN root, and checks each file's text, because the redistributable
  archives all carry a file named `LICENSE`: unpacked into one directory, the
  last archive's copy replaces the others. In that case extract the `LICENSE`
  of the `cuda_cudart` and `cudnn` archives and pass them with
  `--cuda-license` and `--cudnn-license`. The `LICENSE` in the `windows-arm64`
  `cccl` archive is the CUDA EULA, and the CCCL release the build downloads has
  no license file, so pass `LICENSE` from the matching `NVIDIA/cccl` release
  tag with `--cccl-license`.
- Headers and redistribution. The CUDA EULA (Attachment A) lists the CUDA
  DLLs above and the headers the JIT kernels include (`cuda_fp16.h`,
  `cuda_bf16.h`, `cuda_fp8.h`, `cuComplex.h`, `cuda_runtime_api.h`,
  `vector_types.h`, ...) as redistributable. The kernels no longer include
  `cooperative_groups.h`, `math_constants.h`, `cuda_runtime.h` or `mma.h`, and
  the bundle no longer copies them. It still copies six headers Attachment A
  does not list (`builtin_types.h`, `cuda_device_runtime_api.h`,
  `driver_types.h`, `surface_types.h`, `texture_types.h`,
  `vector_functions.hpp`): NVRTC on Linux compiles every kernel without them,
  and they stay until the same check has run with NVRTC on Windows. The bundle
  is meant for your own machines; confirm the terms with NVIDIA before
  publishing one.
- `CUDA_HOME` outranks the bundle's headers; `CUDA_PATH`, which the CUDA
  installer sets machine-wide, does not.
- The runtime directory, the bundle's `include\` and the folder holding
  `mlxcel.exe` must be writable only by administrators (or only by you): the
  DLLs run in the mlxcel process, and the headers are compiled into GPU
  kernels. `C:\Program Files` has that protection; for a folder created
  directly under `C:\`, remove the inherited access as described for the
  [ROCm SDK](#windows-with-amd-rocm).
- The bundle does not carry the Visual C++ runtime. `MSVCP140.dll` and
  `VCRUNTIME140.dll` loaded from System32 on the validated host, which also has
  Visual Studio, so a machine without them needs the Visual C++ Redistributable.
  A run on a machine with only the display driver has not been tried.
- `openblas.dll` is a normal import, so it comes from the executable's folder,
  not from `MLXCEL_CUDA_RUNTIME_DIR`. Keep a copy beside a binary that runs
  outside the bundle.
- Keep the bundle path short (for example `C:\mlxcel`): DLL paths past 260
  characters need Win32 long paths enabled.
- Do not extract the bundle into a folder that holds another application's
  CUDA DLLs; give each application its own folder and point
  `MLXCEL_CUDA_RUNTIME_DIR` at mlxcel's.

Long paths: the MLX dependency tree under `target\` is deep. If CMake or nvcc
reports a path it cannot open, enable Win32 long paths or set a short
`CARGO_TARGET_DIR`.

### Current limits on Windows

| Area | Status |
|------|--------|
| Single-GPU generation and `mlxcel-server` | Works on the validated configuration. |
| Tensor / pipeline parallelism, disaggregated serving, `--pp-auto` / `--pp-peer` | Refused at startup with an error naming the flag. |
| Unix domain socket listen (`--host *.sock`) | Refused; listen on TCP. |
| Router-mode model downloads and cache removal (WebUI model library) | Refused: they depend on directory-fd-anchored filesystem operations, which have no Windows implementation. |
| CPU device (`MLXCEL_DEVICE=cpu`, or a build without `cuda`) | Builds and loads, but quantized matmul runs MLX's scalar CPU loops: on the validated host a 24-token `generate` with gemma-4-e4b-it-qat-4bit had not finished after 30 minutes. |
| CUDA runtime directory and bundle | Validated on an RTX Spark N1X (`aarch64-pc-windows-msvc`, driver 617.74, CUDA 13.4, cuDNN 9.27) with the toolkit renamed and `CUDA_PATH` unset: `mlxcel generate` from a cold JIT cache and a `mlxcel-server` chat request ran from the bundle folder and through `MLXCEL_CUDA_RUNTIME_DIR`, every CUDA, cuDNN and NVRTC DLL that loaded came from the bundle, and a removed required DLL stopped the run with its expected path. Not run: x64 GPU hosts, a machine with only the display driver, and cuFFT or cuSOLVER calls. |
| Prebuilt release archives | None published yet. `release.yml` builds them on hosted runners when dispatched with `windows: true` (or `targets: windows`): CUDA for x64 (`80;86;89;90a;100;120`) and arm64 (`121`), binaries and OpenBLAS only with no NVIDIA DLLs, and ROCm for x64 (binaries plus the seven-target runtime bundle). A release event does not build them until they are validated on hardware. |
| CI | Compile-only, no GPU. The hosted `Windows build (compile-only)` job in `ci.yml` runs on `windows-latest` when the Windows build scripts, `build_support/`, the overlays' runtime-directory sources, the bundle packagers or the MLX pin change (or the PR carries `ci:full`, a label the repository does not define yet): the `mlxcel-mlx-pin` unit tests, the `tests/` Python suites, and `cargo check -p mlxcel-core --features rocm` against the ROCm 10.1.0 `gfx1151` TheRock SDK, which builds MLX and its HIP kernels. No CI job builds the `cuda` feature on Windows. The host tests of both overlays' runtime-directory choice run on Linux in `overlay-host-tests`. |

## Windows with AMD ROCm

A native `mlxcel.exe` / `mlxcel-server.exe` with the `rocm` feature, built with
MSVC (lablup/mlxcel#2601) and supported since 0.8. It uses the same ROCm overlay
as the [Linux build](#linux-with-amd-rocm) and the same single-node limits as
the [Windows CUDA build](#current-limits-on-windows).

Validated configuration: `x86_64-pc-windows-msvc` on an AMD Ryzen AI MAX+ 395
(Radeon 8060S, `gfx1151`, with a BIOS UMA carve-out), Windows 11, Adrenalin
32.0.31041.1004, ROCm Core SDK 10.1.0 (TheRock tarball), Visual Studio 18
(MSVC 14.51) with its bundled Ninja. `mlx-community/Qwen3-0.6B-4bit` decodes at
about 115 tok/s and `mlx-community/Qwen3-1.7B-bf16` at about 31 tok/s there.
The build accepts only `x86_64-pc-windows-msvc`; any other Windows target
fails the feature check.

### Prerequisites

- A ROCm 10.x SDK for Windows: the TheRock tarball for your GPU family (for
  `gfx1151`, `therock-dist-windows-gfx1151-10.1.0.tar.gz` from
  <https://stable.repo.amd.com/rocm/core/tarball/>), extracted to a directory
  such as `C:\rocm\10.1.0`, or the SDK from AMD's ROCm pip wheels. ROCm 10 has
  no HIP SDK installer. The build needs `bin\hipcc.exe`, `lib\amdhip64.lib` and
  the other import libraries in `lib\`, and `amdgpu-arch.exe` for target
  detection (the ROCm 10.1 tarball keeps it in `lib\llvm\bin\`, other SDKs in
  `bin\`).
- An AMD display driver that supports the GPU.
- Visual Studio 2022 or newer with the "Desktop development with C++" workload,
  for `cl.exe`, `lib.exe`, CMake and Ninja.
- Rust with the `x86_64-pc-windows-msvc` target.

### Build

Run from the "x64 Native Tools Command Prompt" for Visual Studio:

```bat
set ROCM_PATH=C:\rocm\10.1.0
cargo build --release --features rocm
```

`HIP_PATH` is read when `ROCM_PATH` is unset. The value must be an absolute
path: the build panics on a relative one, since CMake would record a relative
`bin` or `include` directory that resolves against the working directory at
run time. The build also panics when the SDK `bin` directory holds no
`amdhip64_*.dll`, because the binary would then import the HIP runtime eagerly
by name instead of delay-loading it from the SDK. The HIP targets are detected with
`amdgpu-arch` (Windows SDKs ship no `rocminfo`); set
`MLX_ROCM_ARCHITECTURES=gfx1151` to skip detection or to build for a GPU that
is not installed. The build uses the Ninja generator for MLX unless
`CMAKE_GENERATOR` is set, because the Visual Studio generator cannot run the
backend's HIP compile commands. If CMake or `hipcc` reports a path it cannot
open, set a short `CARGO_TARGET_DIR` such as `C:\t`.

What the Windows build does differently from Linux:

- The whole stack is MSVC ABI: ROCm's clang targets `x86_64-pc-windows-msvc`
  and the ROCm DLLs link the MSVC runtime. The HIP kernels are compiled to
  `.obj` files with `/MD` runtime semantics and archived by `lib.exe` as
  `mlx_rocm_kernels.lib`.
- Links the import libraries from the SDK's `lib\`. hipBLASLt's import library
  ships as `libhipblaslt.dll.a`; the build copies it to `hipblaslt.lib` under
  its `OUT_DIR`. No rpath is emitted.
- Delay-loads the ROCm DLLs from one runtime directory, by default the SDK
  `bin` directory recorded at build time (lablup/mlxcel#2602; the other
  candidates are in [Runtime directory and bundle](#runtime-directory-and-bundle)).
  The executables import `amdhip64_7.dll`, `rocblas.dll`,
  `libhipblaslt.dll`, `hipfft.dll` and `hiprtc0716.dll` (names from ROCm
  10.1.0) through `/DELAYLOAD`, and a notify hook compiled into MLX loads each
  one by full path from the runtime directory, with its own dependencies
  resolved beside it. `amd_comgr.dll` and `hiprtc-builtins*.dll`, which the HIP runtime
  and hipRTC load by name at run time, are preloaded from the same directory.
  Neither the current directory nor `PATH` is searched for any of them, so a
  same-named DLL in the working directory is never loaded, and the HIP runtime
  is the SDK's, not the `amdhip64_7.dll` the display driver installs in
  `System32`. If a DLL is missing there, the binary prints the expected path
  and stops. The HIP runtime also names `hsa-amd-aqlprofile64.dll`,
  `hsa-ext-finalize64.dll` and `dtif64a.dll`, which neither the SDK nor the
  driver ships. Generation and serving do not load them (checked with decoys
  in the working directory), but an optional path that opens them by name,
  such as profiling, uses the standard Windows search. The current directory
  is not in that search (lablup/mlxcel#2641): before the first ROCm DLL loads,
  the hook calls `SetDllDirectoryW(L"")`, which removes only the current
  directory, so a decoy in the working directory is not loaded, unless the working
  directory is also the executable's directory (running `.\mlxcel.exe` from
  `bin`), because the executable's directory stays in the search.
  `SetDefaultDllDirectories` was rejected because it also changes the search
  for everything else the process and the display driver load. This does not
  close the path entirely: System32, the Windows directory and `PATH` stay in the
  search, so a DLL with one of these names in a directory on `PATH` still loads,
  and a relative `PATH` entry such as `.` puts the current directory back. Keep
  `PATH` to absolute directories other users cannot write to. `SearchPathW` does
  not honor the setting. A child process does not inherit it (measured on Windows
  11), so the programs `mlxcel` starts keep the standard search of their own,
  current directory included: `ffmpeg` and `ffprobe` for video input and, in
  `xla-backend` builds, the IREE compiler. If you use those, still start
  `mlxcel` from a directory other users cannot write to. A DLL you kept only in the
  working directory no longer loads: put it beside the executable.
- The DLLs the executable imports directly (`libopenblas.dll`, `MSVCP140.dll` and
  `VCRUNTIME140.dll`) load before any of this runs, so the binaries are linked with
  `/DEPENDENTLOADFLAG:0xA00`: Windows looks for them only in the executable's
  directory and System32, not in the current directory or on `PATH`. With one
  missing, the binary stops with a not-found error rather than taking a copy from
  the working directory.
- The on-disk cache of JIT-compiled kernels is per-user, under
  `%USERPROFILE%\.cache\mlxcel\hsaco\<version>\<arch>` (or under
  `MLXCEL_CACHE_DIR`, or `MLX_HSACO_CACHE_DIR\<arch>`). The profile directory is the
  one the Known Folder API reports, the same one mlxcel's other caches use, so
  overriding the `USERPROFILE` variable moves neither. A folder such as `D:\mlxcel`
  usually inherits write access for Authenticated Users from the drive, so every
  component below the drive root must have an owner that is you, SYSTEM,
  Administrators or TrustedInstaller, and no entry granting write access to any
  other account;
  otherwise the cache is off with the one line described in
  [Kernel disk cache](#kernel-disk-cache), with the reason `is writable by <SID>`,
  `is not owned by the current user`, `has no access control list`, or
  `cannot be inspected`. Remove the entry with `icacls`. The drive root is not
  checked: every drive's default ACL grants Authenticated Users the right to create
  folders there, and what it grants to inherit shows on a first component that
  keeps inheritance. A symlink or junction at `hsaco`, `<version>` or `<arch>` is
  refused. A cache entry must be a regular file, not a reparse point, that passes
  the same owner and write rules; otherwise the kernel is compiled again and the
  entry replaced, so entries left in a directory that was shared before you made
  it private are not loaded.
- The runtime kernel compiler (hiprtc) takes its headers from the first of
  these that applies (lablup/mlxcel#2639):
  1. `ROCM_HOME`, then `ROCM_PATH` (`<root>\include`), explicit overrides.
  2. The `include\` inside or beside the runtime directory, when that
     directory is a runtime bundle (it came from `MLXCEL_ROCM_RUNTIME_DIR` or
     is the executable's directory) and holds `hip\hip_runtime.h`.
  3. `HIP_PATH` (`<root>\include`).
  4. The `include\` beside the runtime directory when that directory is the
     SDK `bin` recorded at build time (a developer build).
  5. The SDK's `include\` recorded at build time.

  No variable is needed at run time. A bundle's headers outrank `HIP_PATH`
  because the AMD HIP SDK installer sets `HIP_PATH` system-wide, and a bundle
  compiled against another ROCm version's headers mixes two releases. When an
  environment variable and a bundle offer different directories, the binary
  prints one line naming both, for example
  `[mlx-rocm] hiprtc headers: C:\mlxcel\include (executable directory); ignoring C:\Program Files\AMD\ROCm\6.4\include from HIP_PATH`,
  or, when `ROCM_PATH` overrides the bundle,
  `[mlx-rocm] hiprtc headers: C:\rocm\10.1.0/include (ROCM_PATH); ignoring C:\mlxcel\include from executable directory`.
  A variable set at run time can take precedence, so it must name a directory
  with the same protection as the SDK (next item).
- The SDK directory recorded at build time must be writable only by
  administrators (or only by you). Any account that can write to its `bin\`
  can run code in every mlxcel process started from these binaries, and any
  account that can write to its `include\` can change the GPU kernels they
  compile. A directory created directly under `C:\`, such as `C:\rocm`,
  inherits Modify access for all authenticated users from the drive root, so
  on a machine with more than one account remove that inherited access after
  extracting the SDK:

  ```bat
  icacls C:\rocm /inheritance:r /grant:r *S-1-5-32-544:(OI)(CI)F *S-1-5-18:(OI)(CI)F *S-1-5-32-545:(OI)(CI)RX
  ```

  This leaves Administrators and SYSTEM with full control and Users with read
  and execute, propagated to everything under `C:\rocm`. Afterwards
  `icacls C:\rocm\10.1.0\bin` lists no `Authenticated Users` entry. The same
  applies to the directory holding `mlxcel.exe`: Windows loads
  `libopenblas.dll` from there, and searches it for any dependency of a ROCm
  DLL that is not in the SDK `bin\`.
- Uses a host-shadow memory model. Windows does not map GPU allocations into
  the CPU address space, even on an APU, so every CPU read or write of a GPU
  buffer goes through a pinned host copy, the buffer's shadow. A CPU write
  marks the shadow dirty and it is flushed back before the next kernel reads
  the buffer; mlxcel's own reads (the sampled token, byte readbacks) take a
  read-only path that leaves the shadow clean, so they are not flushed
  (lablup/mlxcel#2643). Device buffers are plain `hipMalloc` memory, which
  on the validated host reaches the full UMA carve-out (92 GiB allocated),
  while pinned host memory stops at the RAM Windows sees (about 28 GiB).
  The allocator limit on an integrated GPU is 80% of the device memory HIP
  reports: allocating in 1 GiB chunks stopped at 105 GiB of the 107.87 GiB
  reported, so unlike Linux the system RAM does not raise the limit. The
  bytes the shadows hold are printed in the `Model loaded` line (`host
  shadows`), carried in `host_shadow_bytes` log fields, and reserved by
  `mlxcel inspect` and the `--estimate-memory` preflight as a `Host shadows`
  term compared against the host RAM rather than the device limit;
  `MLX_ROCM_HOST_SHADOW_STATS=1` prints the counters at exit.

### Runtime directory and bundle

Every ROCm DLL comes from one runtime directory, chosen once per process from
these candidates (lablup/mlxcel#2606):

1. `MLXCEL_ROCM_RUNTIME_DIR`, which must be an absolute path. When it is set it
   is the only candidate: a relative path, or a directory without the HIP
   runtime, stops the binary at its first ROCm call with a message naming the
   problem.
2. The directory of `mlxcel.exe` (or `mlxcel-server.exe`), when it holds the
   HIP runtime the binary imports (`amdhip64_7.dll` for ROCm 10).
3. The SDK `bin` recorded at build time, when it holds the HIP runtime. A
   developer build with the SDK at its build path needs no bundle and no
   variable.

The binaries print the choice once, for example
`[mlx-rocm] ROCm runtime: C:\mlxcel\bin (executable directory)`. A DLL missing
from the chosen directory stops the binary with the full path it expected; it
is never taken from another candidate, because DLLs from two ROCm releases are
not guaranteed to work together: the SDK's `amdhip64_7.dll` next to the display
driver's `amd_comgr.dll` finds no device. This includes `amd_comgr*.dll` and
`hiprtc-builtins*.dll`, which the HIP runtime opens by name: when the chosen
directory holds no match for either pattern, the binary stops before loading
any ROCm DLL with a message naming the directory and the missing pattern,
instead of letting Windows find the driver's copy in `System32`.

`scripts/package_windows_rocm_runtime.py` (Python 3, standard library) builds
the runtime bundle from an SDK:

```bat
python scripts\package_windows_rocm_runtime.py --rocm-path C:\rocm\10.1.0 --arch gfx1151 --out dist
```

This writes `dist\mlxcel-rocm-runtime-10.1.0-win-x64.zip` (76 MiB, 225 MiB
extracted, for `gfx1151` with ROCm 10.1.0). Pass `--arch` once per GPU target
the build supports. The bundle keeps the SDK's layout, because rocBLAS,
hipBLASLt and rocFFT look for their data relative to their own DLL:

- `bin\` holds the ten DLLs `mlxcel` loads (`amdhip64_7`, `amd_comgr`,
  `rocm_kpack`, `hiprtc0716`, `hiprtc-builtins0716`, `rocblas`, `libhipblaslt`,
  `origami`, `hipfft`, `rocfft`) and the kernel data in `bin\rocblas\library\`
  and `bin\hipblaslt\library\`, reduced to the requested targets.
- `.kpack\` holds the device-code archives the libraries open as
  `<their directory>\..\.kpack\<library>_<target>.kpack`.
- `include\hip\` holds the headers the kernel compiler needs.
- `licenses\` holds the SDK license files of the shipped components. The
  ROCm 10.1.0 tarball has no license file for the HIP runtime, hipRTC or
  `rocm_kpack`.

The script fails when the SDK lacks any of these files, so a DLL renamed in a
later ROCm release is caught when packaging. `bin\` is the runtime directory.
Either copy `mlxcel.exe`, `mlxcel-server.exe` and `libopenblas.dll` (from the
build's `target\release\`) into the extracted `bin\`, or set
`MLXCEL_ROCM_RUNTIME_DIR` to the extracted `bin\` and keep the binaries where
they are. `--stage-dir <empty dir>` copies the tree instead of zipping it, and
`--add-binary <file>` (repeatable) copies the binaries into `bin\` in the same
step:

```bat
python scripts\package_windows_rocm_runtime.py --rocm-path C:\rocm\10.1.0 --arch gfx1151 --stage-dir dist\mlxcel --add-binary target\release\mlxcel.exe --add-binary target\release\mlxcel-server.exe --add-binary target\release\libopenblas.dll
```

Install rules:

- Do not extract the bundle into a folder that holds another application's
  ROCm runtime. llama.cpp's Windows ROCm release, for example, ships ROCm 10.0
  `amdhip64_7.dll`, `amd_comgr.dll` and `rocm_kpack.dll` beside its
  executables; extracting both into one folder replaces those files and pairs
  DLLs from two releases. Give each application its own folder, and point
  `MLXCEL_ROCM_RUNTIME_DIR` at mlxcel's when the two must sit side by side.
- The runtime directory, its parent (which holds `.kpack\` and `include\`) and
  the folder holding `mlxcel.exe` must be writable only by administrators (or
  only by you), for the reasons given for the SDK above. `C:\Program Files`
  has that protection; for a folder created directly under `C:\`, remove the
  inherited access with the `icacls` command above.
- The bundle's `include\` outranks `HIP_PATH` for the JIT headers, so a HIP
  SDK installed on the same machine needs no change. `ROCM_HOME` and
  `ROCM_PATH` still take precedence over the bundle; leave them unset for
  mlxcel unless they name the same ROCm version, and check for the
  `[mlx-rocm] hiprtc headers:` line, which names both directories when they
  differ.
- Keep the path of the runtime directory at most 130 characters long, for
  example `C:\mlxcel\bin`. rocBLAS and hipBLASLt open kernel files up to 128
  characters below it, and with the 260-character Windows path limit a longer
  location made the first matrix multiply crash with an access violation (a
  133-character directory, long paths disabled). The binaries print a warning
  when the chosen directory is longer.
- Tested with Adrenalin 32.0.31041.1004 on a Radeon 8060S (`gfx1151`). The
  bundle carries its own HIP runtime, so the driver's ROCm DLLs in `System32`
  are not used; other driver versions are untested.

### GPU targets for distributable builds

The HIP kernels are compiled ahead of time for the targets of the build, and a
binary refuses to start on a GPU outside them. A build meant for other machines
sets this list (lablup/mlxcel#2639):

```bat
set MLX_ROCM_ARCHITECTURES=gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201
cargo build --release --features rocm -j 8
```

That is RDNA3 (`gfx1100`, `gfx1101`, `gfx1102`), RDNA3.5 (`gfx1150`,
`gfx1151`) and RDNA4 (`gfx1200`, `gfx1201`). The binaries print the list once,
after the bound-device line, as
`[mlx-rocm] compiled HIP targets: gfx1100,gfx1101,gfx1102,gfx1150,gfx1151,gfx1200,gfx1201`,
and `mlxcel generate` also prints `HIP architecture <gfx>; compiled for [...]`.
Only `gfx1151` has been run (the seven-target binaries generate on it); the
other six targets were compiled with the ROCm 10.1.0 `gfx1151` tarball's
`hipcc` but not run on hardware.

The device code is stored compressed (`--offload-compress`, which the ROCm
backend always passes to `hipcc`), and the HIP runtime decompresses a code
object when it loads the module. The seven targets' code objects are nearly
identical, so each target past the first adds little. Measured on the 32 GB
validation host with ROCm 10.1.0:

| | seven targets | `gfx1151` alone |
|---|---|---|
| `mlxcel.exe` | 127,189,504 bytes (121.3 MiB) | 121,349,120 bytes (115.7 MiB) |
| `mlxcel-server.exe` | 116,089,344 bytes (110.7 MiB) | 110,248,960 bytes (105.1 MiB) |
| HIP kernel archive `mlx_rocm_kernels.lib` | 113.0 MiB | 107.4 MiB |

Without compression the `gfx1151` `mlxcel.exe` of the same commit is
208,365,568 bytes, and the seven-target one measured 745,592,320 bytes at an
earlier commit; linking both seven-target binaries at `-j 8` then ran out of
memory on this host (`link.exe` `0xC0000142`), which the compressed build no
longer does. On `gfx1151` decode speed is unchanged (Qwen3-0.6B-4bit and
Qwen3-1.7B-bf16, greedy, identical output), and a `mlxcel generate` run takes
about 0.3 s longer for the decompression.

The per-family TheRock tarball compiles for every target (its compiler and
device libraries cover them all), but it carries rocBLAS and hipBLASLt kernel
data and `.kpack` archives only for its own family: the ROCm 10.1.0 `gfx1151`
tarball has them for `gfx1151` alone. Build the bundle for the full list from
`therock-dist-windows-multiarch-10.1.0.tar.gz` (4.9 GB, same index), whose
`bin\rocblas\library\`, `bin\hipblaslt\library\` and `.kpack\` cover all seven
targets; the per-family tarballs (`gfx110X-all`, `gfx1150`, `gfx1151`,
`gfx120X-all`) each cover only their own. Pass one `--arch` per target:

```bat
python scripts\package_windows_rocm_runtime.py --rocm-path C:\rocm\10.1.0-multiarch --arch gfx1100 --arch gfx1101 --arch gfx1102 --arch gfx1150 --arch gfx1151 --arch gfx1200 --arch gfx1201 --out dist
```

When the SDK lacks kernel data for any `--arch`, the script exits with status 1
and names each such target and the files it lacks, instead of writing a bundle
that would fail at the first matrix multiply on that GPU.

### Current limits

- Without a runtime bundle the binaries need the ROCm SDK at the path they were
  built against. The kernels are compiled ahead of time only for the targets
  of the build, so a bundle runs only on those GPUs; see
  [GPU targets for distributable builds](#gpu-targets-for-distributable-builds).
  Only `gfx1151` has been tested on hardware.
- Everything in [Current limits on Windows](#current-limits-on-windows) applies:
  single node, no Unix sockets, no router-mode downloads.
- No prebuilt archives; the bundle is built locally. CI compiles the `rocm`
  feature on Windows without a GPU and runs nothing on AMD hardware; see the
  CI row in [Current limits on Windows](#current-limits-on-windows).

## Linux with AMD ROCm

**Supported since 0.8.** AMD GPU support on Linux was added in lablup/mlxcel#1802 and is tracked by lablup/mlxcel#1801.

On x86_64, the [latest release](https://github.com/lablup/mlxcel/releases/latest)
provides `mlxcel-linux-x86_64-rocm.zip` (CLI) and
`mlxcel-server-linux-x86_64-rocm.zip` (server), each with a `.sha256` file.
The release job builds both archives on a self-hosted `gfx1151` runner and
smoke-tests only that GPU. The separate ROCm CI job requires the repository
variable `ROCM_CI_ENABLED` to be `true`.

The host must supply a compatible ROCm 10 runtime with headers
for hipRTC, OpenBLAS (`libopenblas.so.0`, package `libopenblas0` on Debian and
Ubuntu) and OpenSSL 3. ROCm need not be installed at `/opt/rocm`: the loader
checks `LD_LIBRARY_PATH` and then `$ORIGIN/../lib` before the release binary's
last RUNPATH entry, `/opt/rocm/lib`. See [Runtime bundle](#runtime-bundle) for how to supply
the libraries and matching headers together.

For other GPU targets or distributions incompatible with the prebuilt
binaries, build from source as described below.

The backend is not part of upstream MLX. mlxcel vendors the ROCm backend from
the `rocm-support` branch of
[NripeshN/mlx](https://github.com/NripeshN/mlx/tree/rocm-support) (MIT) into
`src/lib/mlxcelverse/overlays/rocm/` and applies it on top of the same pinned MLX
commit that the Metal and CUDA builds use. See
[mlxcelverse](architecture.md#mlxcelverse-the-mlx-side-layer) for how the
overlay is organized, and `src/lib/mlxcelverse/overlays/rocm/LOCAL_FIXES.md` for the
changes mlxcel carries on top of the fork.

Tested configuration: AMD Ryzen AI MAX+ 395 with Radeon 8060S (`gfx1151`,
RDNA 3.5) and a 96 GiB VRAM carve-out, Debian 13, ROCm 10.0.0 packages
(HIP 7.15, AMD clang 23). Other RDNA 3, 3.5 and 4 parts are expected to build;
CDNA parts (for example MI300) compile but carry no tuning, and on them the
fused kernels that reduce across a 32-lane wavefront fall back to the MLX
graph until validated (see "Wave64 devices" below).

### Prerequisites

- Rust toolchain compatible with the Rust 2024 edition, CMake and a C++20
  compiler.
- `pkg-config` and the OpenSSL headers, which the Rust dependencies need on
  Linux.
- BLAS and LAPACK development packages, including `lapacke.h` (see
  [Linux with CUDA](#linux-with-cuda)).
- A ROCm installation that provides the `hip`, `rocblas`, `rocthrust`,
  `rocprim`, `hiprand`, `rocwmma`, `hipblaslt`, `hipfft` and `hiprtc` CMake packages
  (`ls "${ROCM_PATH:-/opt/rocm}"/lib/cmake` lists them), plus `hipcc` and
  `rocminfo`.
- Access to the GPU device nodes: the build and run user must be in the `video`
  and `render` groups.

On Debian/Ubuntu:

```bash
sudo apt-get install -y \
    build-essential cmake git pkg-config libssl-dev \
    libopenblas-dev liblapack-dev liblapacke-dev
# ROCm itself comes from AMD's repository (repo.radeon.com).
rocminfo | grep -E '^\s+Name:\s+gfx'   # should list your GPU target
```

### Build

```bash
cargo build --release --features rocm
# or
make release-rocm
```

`rocm` cannot be combined with `cuda` or `metal`; the build fails with a message
naming the conflict. The first build compiles the MLX device code with `hipcc`,
which takes a few minutes on top of the Rust build.

Incremental builds track headers: `hipcc` writes a dependency file next to
each HIP object, so after you change a header under
`src/lib/mlxcelverse/overlays/rocm/`, the next build recompiles exactly the `.hip`
files that include it, directly or transitively, and a build with no change
recompiles none. The overlay reaches the build tree through CMake's
`configure_file`, which rewrites a copy only when its content differs, so a
bare `touch` of an overlay header rebuilds nothing; its content has to change.
The dependency files also list ROCm and system headers, so updating those
rebuilds every HIP object on its own. They do not list headers that only the
device compilation includes (today only rocWMMA's), nor the compiler itself.

To force a clean HIP rebuild anyway (for example after upgrading `hipcc` or
rocWMMA, or to rule out a stale object while bisecting), delete the HIP objects
of the build profile you use and touch any overlay file so that Cargo reruns
the build script:

```bash
rm -rf target/release/build/mlxcel-core-*/out/build/_deps/mlx-build/mlx/backend/rocm/hip_objs
touch src/lib/mlxcelverse/overlays/rocm/mlx/backend/rocm/CMakeLists.txt
cargo build --release --features rocm
```

Replace `release` with the profile directory you build (`debug`, `test-fast`,
and so on). Without the `touch`, Cargo sees no changed input, skips the build
script and keeps linking the old kernels. `cargo clean -p mlxcel-core
--release` (or `--profile <name>`) also forces it, but rebuilds the whole MLX
C++ library too.

### HIP architecture selection

The build compiles MLX device code for the `gfx` targets that `rocminfo`
reports on the build host. Set `MLX_ROCM_ARCHITECTURES` to choose them
explicitly, for example to build on a host without a GPU or for several
targets:

```bash
MLX_ROCM_ARCHITECTURES=gfx1151 cargo build --release --features rocm
MLX_ROCM_ARCHITECTURES="gfx1100;gfx1151" cargo build --release --features rocm
```

Each entry must be a HIP target ID (`gfx1151`, `gfx11-generic`,
`gfx90a:xnack+`); anything else fails the configure step.

If neither the variable nor `rocminfo` yields a target, the build fails and
names the variable. The chosen list is recorded in the binary as
`MLXCEL_ROCM_ARCHITECTURES`. Set `ROCM_PATH` when ROCm is not installed under
`/opt/rocm`; the build reads its CMake packages, `hipcc` and `rocminfo` from
there.

### Running

The binaries carry `$ORIGIN/../lib:$ROCM_PATH/lib` as their runpath, so
`LD_LIBRARY_PATH` is not needed even when the ROCm libraries are not registered
with the dynamic loader. To run them from a ROCm runtime other than the one they
were built against, see [Runtime bundle](#runtime-bundle).
A GPU run prints `Runtime device: GPU` at startup, and the process appears in
`rocm-smi --showpids`:

```bash
./target/release/mlxcel generate -m models/mlx/Qwen3-0.6B-4bit -p "Hello" -n 50 --temp 0
```

To take the per-row MoE kernels instead of the expert-batched `gather_qmm` kernel
(on by default for bf16 and f16 affine and for bf16 mxfp4), for example to A/B
a throughput change or to bisect a MoE regression, set
`MLX_ROCM_GATHER_QMV_EXPERT_BATCHED=0`. The variable is read on every call. It
and the other ROCm variables the backend reads at run time are listed in
[ROCm backend variables](environment-variables.md#rocm-backend-variables).

On a UMA host the GPU shares memory with the operating system and with any
other GPU process, so check `rocm-smi --showpids` for other tenants before
loading a large model.

To check the HTTP server rather than the CLI, start it and run the chat smoke
script against it. Both a dense and an affine MoE checkpoint pass on `gfx1151`;
the results are in
[`docs/benchmark_results/versions/v0.8.0.md#rocm-correctness-gfx1151-2026-09-12`](benchmark_results/versions/v0.8.0.md#rocm-correctness-gfx1151-2026-09-12).
A sliding-window model, two SSM hybrids and a VLM were added, and compared
against an Apple M5 Max Metal reference, in
[`docs/benchmark_results/versions/v0.8.0.md#rocm-correctness-gfx1151-2026-09-30`](benchmark_results/versions/v0.8.0.md#rocm-correctness-gfx1151-2026-09-30).

```bash
./target/release/mlxcel-server -m models/mlx/Qwen3-30B-A3B-4bit --port 8080 &
./scripts/server_chat_smoke.sh --port 8080
```

The script checks `/health`, `/v1/models`, and `/v1/chat/completions` both
streaming and non-streaming. It counts the reasoning channel as output, so a
thinking model that spends its whole budget inside the thinking block reports
`channel=reasoning only` rather than looking like an empty response.

bf16 and f16 GEMMs on gfx11 (hipBLASLt, and rocBLAS with a bf16 output) run
on `v_wmma_f32_16x16x16_bf16` and its f16 twin, which do not add
opposite-sign terms the IEEE way: `1 + -1` in one instruction gives `-2^-24`.
An output whose exact value is zero can therefore come back as a value like
`-2^-22`, even for integer inputs. The error measured within 2.1% of the
standard f32 dot-product bound `K u sum_k |a_k b_k|` and no hipBLASLt solution
avoids the instruction, so the backend leaves it alone; tests that compare
bf16 GEMMs on ROCm do so within that bound rather than exactly. The
measurements, kernels and probes are in
[`docs/benchmark_results/versions/v0.8.0.md#rocm-bf16-gemm-residue-gfx1151-2026-10-08`](benchmark_results/versions/v0.8.0.md#rocm-bf16-gemm-residue-gfx1151-2026-10-08)
(lablup/mlxcel#2206).

Decode and prefill throughput on `gfx1151`, against mlx-lm on the same host, is
in
[`docs/benchmark_results/versions/v0.8.0.md#rocm-baseline-gfx1151-2026-09-30`](benchmark_results/versions/v0.8.0.md#rocm-baseline-gfx1151-2026-09-30);
`scripts/bench_decode.sh` recognises a ROCm host on its own (see
[Benchmarks](benchmarks.md#rocm-hosts-issue-1810)).
Where that decode time goes, per kernel, and the order the #1814 kernel ports
should land in, is in
[`docs/benchmark_results/versions/v0.8.0.md#rocm-decode-profile-gfx1151-2026-09-30`](benchmark_results/versions/v0.8.0.md#rocm-decode-profile-gfx1151-2026-09-30).
The unified decode engine (epic #2166) was verified on `gfx1151` after it
merged: the ROCm gate, every ROCm-only test, CLI-vs-server parity (dense and
paged) and decode throughput against the pre-epic loop, in
[`docs/benchmark_results/versions/v0.8.0.md#rocm-unified-engine-gfx1151-2026-10-08`](benchmark_results/versions/v0.8.0.md#rocm-unified-engine-gfx1151-2026-10-08).

#### Kernel disk cache

Kernels JIT-compiled through hipRTC are cached on disk, per user, in
`${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/hsaco/<version>/<arch>`, with new
directories created with mode `0700` (lablup/mlxcel#2641). This replaces the
shared `/tmp/mlx/<version>/hsaco/<arch>`, where another local user could create
the directory first and plant kernels; entries there are no longer read.
`MLX_HSACO_CACHE_DIR` overrides the location, with the architecture appended. It
and `MLXCEL_CACHE_DIR` must be absolute paths for this cache: a relative one would
resolve against the current directory.

Anyone who can write the directory could plant compiled code that loads into
the GPU, so the directory, default or explicit, is used only when every component
of its path, from the directory itself up to `/`, is owned by you or by root and
is not group- or other-writable (a root-owned sticky directory such as `/tmp` is
fine). `hsaco`, `<version>` and `<arch>` must also be real directories, not
symlinks, even to a private target; `~/.cache/mlxcel` and the directories you name
may be symlinks and are judged by their target. The part of the path that exists
is checked first, so a refused run creates nothing. A refused directory turns the
cache off, every run compiles its kernels, and mlxcel prints one line,
`mlxcel: ROCm kernel disk cache disabled: <directory> <reason>` (the reason is
`is not owned by the current user`, `is group- or other-writable`,
`is a symbolic link`, `is not a directory`, `cannot be resolved`,
`cannot be inspected`, or `cannot be created`), or, when no directory can be
named, `no directory: MLXCEL_CACHE_DIR and the home directory are unset` or
`MLX_HSACO_CACHE_DIR must be an absolute path, got "<value>"` (likewise for
`MLXCEL_CACHE_DIR`). Fix it by removing group and other write access from the named
directory (`chmod go-w <directory>`) or by pointing `MLX_HSACO_CACHE_DIR` at a
private directory.

A `umask` of `002` creates group-writable directories, so for the default location,
once everything above passes, mlxcel removes group write from the ones it manages
when you own them: `<arch>`, `<version>`, `hsaco`, plus `~/.cache/mlxcel` itself
when `MLXCEL_CACHE_DIR` is unset. A directory that is other-writable is not repaired
and is refused. A group-writable explicit `MLX_HSACO_CACHE_DIR` or
`MLXCEL_CACHE_DIR`, or a group-writable `~/.cache`, is left as it is and still
refused, unless only its group can write it and that group is provably yours
alone, by the rule and with the limit of the CUDA cache above (lablup/mlxcel#3527).
On a container volume whose root you cannot make private, `MLXCEL_CACHE_TRUSTED_ROOT`
works for this cache as it does for the CUDA one: set it to the volume root and put
mlxcel one level down (`MLXCEL_CACHE_DIR=/cache/mlxcel` with
`MLXCEL_CACHE_TRUSTED_ROOT=/cache`); everything below the root must then be a real
directory you own that no one else can write, and is never repaired.

A cache entry (`.hsaco`, `.txt` or `.hip`) is used only if it is a regular file,
not a symlink, owned by you or by root with no group or other write access, and
the `.hsaco` is not empty and every `.txt` line is well formed; otherwise the kernel
is compiled again and the entry replaced. New entries get mode `0600`.

#### Memory footprint

Two defaults keep the allocator's footprint close to the weights
(lablup/mlxcel#2062). Measured on `gfx1151` at pp512/tg128, the MLX peak for
Meta-Llama-3.1-8B-Instruct-4bit went from 20.60 GB to 6.14 GB and for
Qwen3-30B-A3B-4bit from 23.56 GB to 18.58 GB, with decode throughput
unchanged and prefill within 2%; the breakdown and every knob compared are in
[`docs/benchmark_results/versions/v0.8.0.md#rocm-memory-gfx1151-2026-09-30`](benchmark_results/versions/v0.8.0.md#rocm-memory-gfx1151-2026-09-30).

- **In-flight bound, `MLX_ROCM_MAX_INFLIGHT_MB` (default 1024).** Most of
  the old peak was not cache: a prefill allocates a transient for every
  operation (for an f16 4-bit model on the dequantize-and-GEMM path, an f16
  copy of each weight matrix), each one is released only when its command batch
  finishes on the GPU, and the host could encode far ahead of the GPU. The
  backend now commits a batch once it has allocated a quarter of this budget
  and waits for the oldest batch while more than the budget is in flight, so
  the transients stay within roughly this many MiB (the count is of
  allocations, so it is approximate). `0` restores the unbounded behavior.
- **Buffer-cache bound, `MLXCEL_CACHE_LIMIT` (default 2 GiB on ROCm).** Freed
  buffers are cached for reuse, and the ROCm allocator only reuses a buffer of
  exactly the requested size, with a cache limit that defaulted to its memory
  limit (76.8 GiB here). A ROCm build now caps the cache at 2 GiB unless
  `MLXCEL_CACHE_LIMIT` says otherwise; `0` or `none` removes the cap. Before
  this change the allocator ignored the cache limit altogether, so
  `MLXCEL_CACHE_LIMIT` had no effect on ROCm. Decode throughput did not move
  between 128 MiB and no cap on either model; prefill lost 16% on the 8B at
  128 MiB, because each f16 weight copy is reallocated once the cache cannot
  hold it, and nothing measurable from 512 MiB up. 2 GiB is four times that
  smallest free value, which leaves room for the larger weight copies of
  bigger models.

The allocator's peak counts live buffers only, so the most the allocator
holds is the peak plus the cache limit. The memory limit the pre-load
estimate reads (`memory_limit()`, 76.80 GiB) is unchanged by either default.
The estimate's total does include the in-flight budget on ROCm builds, as its
own `Backend in-flight` line in `mlxcel inspect` (lablup/mlxcel#2155): with it
the estimate is above the measured peak for Llama-3.1-8B, Qwen2.5-7B and
Qwen3-30B-A3B at 640 and 4096 tokens and budgets from 256 to 4096 MiB, where
the 1.20 headroom factor alone fell short for the dense models.

### Runtime bundle

A Linux ROCm binary does not need ROCm at `/opt/rocm`. It looks for the ROCm
libraries in this order (lablup/mlxcel#3594):

1. `LD_LIBRARY_PATH`.
2. `lib/` beside the binary's own directory (`$ORIGIN/../lib`), so a runtime
   bundle extracted into the binary's prefix is used with no variable set.
3. `$ROCM_PATH/lib` of the build host (`/opt/rocm/lib` by default). It is
   always the last entry and is never dropped, so a binary with no bundle
   anywhere and `LD_LIBRARY_PATH` unset runs against the system ROCm exactly
   as before.

The search path is a DT_RUNPATH, which the dynamic loader consults after
`LD_LIBRARY_PATH`; check it with `readelf -d mlxcel | grep RUNPATH`. Each ROCm
library finds its own dependencies, kernel data and device code relative to its
file, so a bundle only works when it is complete. At startup the binary checks
that `libamdhip64`, `librocblas`, `libhipblaslt`, `libhipfft`, `libhiprtc`,
`libamd_comgr` and `libhsa-runtime64` were all loaded from one directory
(symlinks resolved). If they were not, for example because a bundle on
`LD_LIBRARY_PATH` lacks one library and the loader took it from `/opt/rocm`, it
stops before the first HIP call and prints every library with the directory it
came from:

```text
[mlx-rocm] ROCm libraries were loaded from 2 directories; refusing to mix two ROCm installations:
  libamdhip64.so.7: /srv/mlxcel-rocm/lib
  librocblas.so.5: /opt/rocm/core-10.1/lib
  ...
```

The kernel compiler (hiprtc) takes its headers, in this order, from
`ROCM_HOME` or `ROCM_PATH` when either is set, then from `include/` beside the
directory `libamdhip64` was loaded from (the bundle's), then from
`/opt/rocm/include` as the final fallback. Leave `ROCM_HOME` and `ROCM_PATH`
unset when running from a bundle; when one of them names different headers
the binary prints `[mlx-rocm] hiprtc headers: ... ; ignoring ...`.

`scripts/package_linux_rocm_runtime.py` (Python 3, standard library) builds the
bundle from a ROCm SDK. `--rocm-path` defaults to `ROCM_PATH`, else
`/opt/rocm`; on a TheRock install `/opt/rocm` is a directory of links into
`/opt/rocm/core-<version>`, which the script follows:

```bash
python3 scripts/package_linux_rocm_runtime.py --arch gfx1151 --out dist
```

This writes `dist/mlxcel-rocm-runtime-<version>-linux-x86_64.tar.gz`
(140 MiB, 574 MiB extracted, for `gfx1151` with ROCm 10.1.0). Pass `--arch` once per GPU target the binary was built
for; the seven targets of the release build (`gfx1100`, `gfx1101`, `gfx1102`,
`gfx1150`, `gfx1151`, `gfx1200`, `gfx1201`) give 591 MiB (1.1 GiB extracted). The bundle
keeps the SDK layout:

- `lib/` holds the shared objects `mlxcel` loads (`libamdhip64`,
  `libhsa-runtime64`, `libhsa-amd-aqlprofile64`, `libamd_comgr`, `libhiprtc`,
  `libhiprtc-builtins`, `librocblas`, `libhipblaslt`, `librocroller`,
  `liborigami`, `libhipfft`, `librocfft`, `librocm_kpack`,
  `librocprofiler-register`, `libroctx64`) with their soname links,
  `lib/llvm/lib/` the `libLLVM` and `libclang-cpp` that comgr links,
  `lib/rocm_sysdeps/lib/` ROCm's private `libdrm`, `libelf`, `libnuma`, zlib,
  zstd, xz and bzip2, `lib/llvm/amdgcn/bitcode/` the device libraries, and
  `lib/rocblas/library/` and `lib/hipblaslt/library/` the kernel data reduced
  to the requested targets.
- `.kpack/` holds the rocBLAS, hipBLASLt and rocFFT device code for those
  targets.
- `include/hip/` holds the headers the kernel compiler needs.
- `licenses/` holds the SDK license files of the shipped components.

On `gfx1151` with ROCm 10.1.0, a `mlxcel generate` with an empty kernel cache
and `/opt/rocm` hidden loaded every ROCm object from the bundle in both layouts
below. That comgr build carries its device libraries inside itself (the run
passed with `lib/llvm/amdgcn` removed, and failed on `hip/hip_runtime.h` with
`include/` removed), and hiprtc did not open `libhiprtc-builtins`; both are
shipped anyway for ROCm releases that need them.

The script fails when the SDK lacks any of these, or has no kernel data for a
requested target, so a library renamed in a later ROCm release is caught when
packaging. System libraries stay host dependencies: OpenBLAS, OpenSSL,
`libstdc++` and glibc, and the `amdgpu` kernel driver with access to
`/dev/kfd` and `/dev/dri` (the `video` and `render` groups).

Two layouts work:

- One application folder. `--add-binary` (repeatable) copies the binaries into
  the bundle's `bin/`, and `--stage-dir <empty dir>` writes the tree instead of
  an archive. `bin/mlxcel` then finds `lib/` through `$ORIGIN/../lib`:

  ```bash
  python3 scripts/package_linux_rocm_runtime.py --arch gfx1151 \
      --stage-dir dist/mlxcel \
      --add-binary target/release/mlxcel --add-binary target/release/mlxcel-server
  dist/mlxcel/bin/mlxcel generate -m models/qwen3-0.6b-4bit -p "Hello" -n 32
  ```

- The runtime in a directory of its own, chosen by a launcher. Point
  `LD_LIBRARY_PATH` at the extracted `lib/` and keep the binaries anywhere:

  ```bash
  tar -xzf dist/mlxcel-rocm-runtime-10.1.0-linux-x86_64.tar.gz -C /srv
  LD_LIBRARY_PATH=/srv/mlxcel-rocm-runtime-10.1.0-linux-x86_64/lib \
      ./mlxcel generate -m models/qwen3-0.6b-4bit -p "Hello" -n 32
  ```

The bundle directory and everything above it must be writable only by trusted
accounts: its shared objects run in the mlxcel process and its headers and
bitcode are compiled into GPU kernels. `scripts/ci/rocm_smoke.sh` runs its GPU
assertions against a bundled binary when `MLXCEL_ROCM_SMOKE_BIN` names it; it
then skips the build and leaves `LD_LIBRARY_PATH` as the caller set it. The
release workflow publishes binaries only, not the bundle.

For a build with the IREE HIP backend (`IREE_ROCM_HOME`, `xla-iree`), pass
`--with-rccl` to the packager. IREE opens `librccl.so` by name; this option
adds RCCL, AMD SMI (including its private netlink libraries), rocm-core and
RCCL kernel archives for the requested `--arch` targets. The default bundle
and the sizes above exclude RCCL. For `gfx1151`, adding RCCL gives a 161 MiB
archive (603 MiB extracted), up from 140 MiB (574 MiB extracted).
AMD's Ubuntu 24.04 ROCm 10.1.0-3 packages
provide RCCL archives for six of the seven release targets, but not `gfx1150`.
Requesting that target with `--with-rccl` fails rather than producing a
bundle with missing kernels. RCCL is held to the same one-installation rule as
the other ROCm libraries: when IREE opens its HIP device, mlxcel checks the
libraries loaded at that point again, and a `librccl.so` from `/opt/rocm`
beside a bundled HIP runtime (a bundle built without `--with-rccl` on
`LD_LIBRARY_PATH`) fails the device open with the list of directories.

### Current status

| Area | Status on ROCm |
|------|----------------|
| Affine 4-bit / 8-bit checkpoints | Run natively. |
| mxfp8 and mxfp4 checkpoints | Run natively, including MoE experts through `gather_qmm` (for example gpt-oss-20b-MXFP4-Q4). mxfp4 `quantize`, `quantized_matmul` and `gather_qmm` are checked against CPU references by `tests/rocm_mxfp4_quant.rs` (lablup/mlxcel#1808). Vendor FP8 block checkpoints (`quant_method: fp8`, 128x128 blocks) are requantized to mxfp8 at load and run natively; verified end to end on a dense 0.8B Qwen3.5 FP8 checkpoint, with mxfp8 `gather_qmm` and `quantized_matmul` checked by `models::switch_layers::mxfp_tests`. The official Qwen3.5 FP8 MoE releases have not been run on ROCm (lablup/mlxcel#1807). |
| NVFP4 checkpoints | Run natively (lablup/mlxcel#2617), dense layers and MoE experts alike, with the per-expert global scale applied inside `gather_qmm`. ModelOpt NVFP4 checkpoints are transcoded to MLX-native NVFP4 at load, as on Metal and CUDA, and MLX-native NVFP4 exports (`"mode": "nvfp4"`, such as `mlx-community/*-nvfp4`) load as-is. Decode and short row counts run a dedicated NVFP4 matrix-vector kernel (eight rows share each weight load); prefill-sized dense GEMMs dequantize the weight and run hipBLASLt or rocBLAS; a sorted MoE prefill takes an expert-batched kernel that walks each expert's run (lablup/mlxcel#2665). `quantized_matmul` and `gather_qmm` are checked against CPU references by `tests/rocm_nvfp4_quant.rs`. Validated on a real checkpoint, `mlx-community/Nemotron-Cascade-2-30B-A3B-nvfp4` (`nemotron_h`, 128 experts, top-6) on `gfx1151`: coherent greedy output, 512-token prefill 269 to 328 tok/s and 2048-token prefill 237 to 330 tok/s with the expert-batched kernel (medians of three), decode about 44 to 48 tok/s, greedy output byte-identical with `MLX_ROCM_GATHER_QMV_EXPERT_BATCHED=0`. Since lablup/mlxcel#2698 an NVFP4 `dequantize` (the embedding lookup) runs on the GPU instead of the CPU stream, which had read the gathered rows from fine-grained memory for about two thirds of a 512-token prefill, and the sorted MoE prefill takes a rocWMMA tile variant on wave32 devices once experts average 16 rows: 512-token prefill 329 to 1008 tok/s, 2048-token prefill 331 to 1106 tok/s, decode 45 to 60 tok/s (medians of three); greedy output is identical with the GPU `dequantize` and changes with the WMMA variant, whose f32 accumulation order differs (`MLX_ROCM_NVFP4_GATHER_WMMA=0` restores the scalar kernel). Nemotron-H loaded no NVFP4 export before #2665; its fused Mamba2 decode step (`fused_mamba2_forward`) multiplies affine projections only, so NVFP4 projections take the unfused step. NVFP4 support for that step and for `fused_moe_forward` was built in #2698 and measured no faster (decode 61.0 against 61.9 tok/s after 512 prompt tokens), so it was not kept. Until #2617, ModelOpt NVFP4 was converted to affine 4-bit at load and MLX-native NVFP4 was refused (lablup/mlxcel#1806). |
| Affine MoE models (for example Qwen3-30B-A3B) | Run natively. Single-token decode takes the fused two-kernel MoE path (gate-up, then down) through its HIP port (lablup/mlxcel#2065), as on Metal and CUDA: Qwen3-30B-A3B-4bit decode on `gfx1151` went from 61.3 to 62.5 tok/s, with logits matching Metal's fused kernel at every decided position ([results](benchmark_results/versions/v0.8.0.md#rocm-fused-moe-gfx1151-2026-10-05)); `MLXCEL_FUSED_MOE=0` selects the `gather_qmm` graph path instead. Experts wider than `MLXCEL_FUSED_MOE_MAX_DFF` (8192 by default, as on CUDA; Mixtral-8x7B's 14336) stay on `gather_qmm`. |
| Model-specific fused kernels (Apertus xIELU, Cohere2 add3 + LayerNorm, Mamba1 selective scan, Nemotron-H's opt-in `MLXCEL_FUSED_MOE_RELU2`) | Run as HIP ports (lablup/mlxcel#2069). xIELU and the add3 LayerNorm are byte-identical to ROCm's own unfused graph; the Mamba1 scan keeps its state in f32 as on Metal; the relu2 path is performance-neutral on Nemotron-H and stays opt-in. Apertus, Cohere2 and the Mamba1 families have no checkpoint on the tested host, so they are covered by kernel tests only ([results](benchmark_results/versions/v0.8.0.md#rocm-metal-only-ports-gfx1151-2026-10-05)). |
| Fused residual-add RMSNorm and RoPE + KV append (`MLXCEL_FUSED_ADD_RMSNORM`, `MLXCEL_FUSED_ROPE_APPEND`) | On by default on ROCm (lablup/mlxcel#2145), off on Metal and CUDA. Both run as HIP ports (lablup/mlxcel#2063) whose output is byte-identical to the graph they replace, so they change no logits; decode on `gfx1151` was never slower with them (+0.3% on Llama 3.1 8B, +1.7% on Qwen2.5 7B, inside run-to-run drift). Set either variable to `0` to fall back to the graph. Llama 3.1 keeps the graph RoPE because of its `rope_scaling` table; Gemma and IQuest Loop Coder also take the norm port but have no checkpoint measured on ROCm ([results](benchmark_results/versions/v0.8.0.md#rocm-fused-norm-rope-gfx1151-2026-10-05)). |
| Paged attention (the server's batched paged decode, MLA split-KV, sparse paged decode) | The v1 decode, v2 partial and merge kernels run as HIP ports (lablup/mlxcel#2068), so these paths take the fused kernels instead of gather-then-SDPA, as on Metal and CUDA; the kernels' tests match the gather and host references on `gfx1151`. Server decode on `gfx1151` with Meta-Llama-3.1-8B-Instruct-4bit, against the gather path on the same binary: 1.28x per-request decode at batch 4 and ~16K tokens, 1.40x and 1.77x for one sequence at ~16K and ~32K, no measurable change at batch 4 and ~4K ([results](benchmark_results/versions/v0.8.0.md#rocm-paged-attention-gfx1151-2026-10-05)). `MLXCEL_PAGED_ATTENTION_NATIVE=0` forces the gather path. |
| Sampled decode (`temperature > 0`) | The fused Gumbel-max sampler (no filter) and the dual-pivot rejection sampler (top-p, and the other filter combinations its routing admits) run as HIP kernels, as on Metal and CUDA (lablup/mlxcel#2064). On `gfx1151` with Meta-Llama-3.1-8B-Instruct-4bit, decode at `--temperature 0.8 --top-p 0.95` went from 33.98 to 37.56 tok/s (medians of three; the before runs drifted from 36.26 down to 32.81, the after runs held 37.06 to 37.82); at `--temperature 0.8` alone the change is inside the noise ([results](benchmark_results/versions/v0.8.0.md#rocm-samplers-gfx1151-2026-10-05)). At the Llama 3 vocabulary (128256) and at Qwen's 151936 and 152064, top-p alone, top-p with min-p, and top-k with top-p (for example `--top-k 40 --top-p 0.95`) take the rejection kernel; top-k alone, min-p alone, and top-k with min-p take the stock chain. A ROCm build routes top-k with top-p up to vocab 152064 (32768 on Metal and CUDA): with it, `--temperature 0.8 --top-k 40 --top-p 0.95` decode went from 33.15 to 37.73 tok/s on Meta-Llama-3.1-8B-Instruct-4bit and from 41.91 to 46.92 tok/s on Qwen2.5-7B-Instruct-4bit (medians of three interleaved pairs, [joint-cap results](benchmark_results/versions/v0.8.0.md#rocm-rejection-joint-cap-gfx1151-2026-10-07), lablup/mlxcel#2157). `MLXCEL_SAMPLING_GUMBEL=0` and `MLXCEL_SAMPLING_REJECTION=0` force the graph. |
| Hybrid SSM decode (granite-4.0-h, falcon-h1, plamo-2, Nemotron-H) | The single-token Mamba2 SSM update runs the fused HIP kernel instead of the ~55-op SSD graph (lablup/mlxcel#2067): decode on `gfx1151` went from 60.4 to 88.4 tok/s on granite-4.0-h-tiny-4bit and from 51.4 to 74.4 tok/s on Nemotron-3-Nano-30B-A3B-4bit, with model logits matching the graph and Metal's kernel at every decided position ([results](benchmark_results/versions/v0.8.0.md#rocm-ssm-update-kernel-gfx1151-2026-10-04)). Measured on granite and Nemotron-H; falcon-h1 and plamo-2 take the same gate but have not been run on ROCm. `MLXCEL_SSM_KERNEL=0` forces the graph. |
| GPU faults | Reported as errors (lablup/mlxcel#1804). A launch HIP rejects (an oversized block, no code object for the device) fails the evaluation that issued it and the device stays usable. An asynchronous fault (an out-of-bounds access) fails the evaluation waiting on it within about a second instead of hanging or returning NaN; the server fails that request and answers later ones with the same error, because after a queue fault the HIP runtime rejects every call for the rest of the process, so the process has to restart, and its shutdown may need a SIGKILL (HIP's teardown waits on callbacks the faulted queue never runs). A kernel that never finishes is not detected; `MLX_ROCM_GPU_WATCHDOG_SECS` (default off) fails any single host wait that outlives it. |
| Memory estimation on UMA hosts | Correct. Measured on the tested configuration: the ROCm allocator reports a nonzero cap (76.80 GiB of the 96 GiB carve-out), which the estimator reads before it would ever reach host RAM, so nothing that fits the carve-out is refused for that reason (lablup/mlxcel#1805). |
| Diagnostics | Report the AMD vendor, device name, `gfx` target and device memory, and no longer print a CUDA compute capability for it (lablup/mlxcel#1805). A binary whose compiled `gfx` list does not cover the device refuses to start rather than failing at the first kernel launch. |
| CPU device on a ROCm build (`MLXCEL_DEVICE=cpu`) | Runs, but slowly: on the tested host a Qwen3-0.6B-4bit decode step takes about two minutes, so it is a correctness reference and an escape hatch for a mismatched `gfx` build, not a serving mode. Before lablup/mlxcel#1807 every attention model aborted at the first token with `NYI`. BLAS work on this device (f32 matmul, convolution, linear algebra) runs on one OpenBLAS thread: with OpenBLAS's default thread count it intermittently wrote wrong output columns into the ROCm allocator's fine-grained memory (lablup/mlxcel#2072, `overlays/rocm/LOCAL_FIXES.md` item 27). |
| `mlxcel-server` chat completions | Work for dense and affine MoE checkpoints, streaming and non-streaming; verified with `scripts/server_chat_smoke.sh`. |
| Audio (speech to text, text to speech) | Works. The FFT primitive runs on hipFFT; plans are cached up to `MLX_ROCM_FFT_CACHE_SIZE` (default 128, as on CUDA; lablup/mlxcel#1825, #1876); a value that is not a positive integer is ignored with a warning (#2051). |
| Wave64 devices (CDNA: MI200 `gfx90a`, MI300 `gfx942`) | Not validated; the only wave64 run so far was one MI300X bring-up (`overlays/rocm/LOCAL_FIXES.md` item 52), and lablup/mlxcel#2699 tracks validation. The fused HIP kernels that reduce across lanes (BitLinear, the two fused MoE kernels and the squared-ReLU one, the Mamba2 SSM update, the Mamba1 scan, the add3 LayerNorm, the fused residual-add RMSNorm, and the paged-attention v1 decode and v2 partial) have only run on 32-lane wavefronts, and their compile-time wavefront guards do nothing with AMD clang 23. So mlxcel selects them only when the device reports a 32-lane wavefront (the hardware value, which `MLX_ROCM_FORCE_WARP_SIZE` does not change); on a 64-lane device those paths use their MLX graph fallbacks, and stderr says so once per process (lablup/mlxcel#2147). The kernels with no cross-lane operation (xIELU, RoPE + KV append, the paged-attention merge, both samplers) are selected at any width. BitLinear has no graph fallback, so BitNet checkpoints are refused at load on a wave64 device. The rocWMMA quantized GEMMs (`qmm_wmma_dense_kernel` and the grouped-prefill gather) assume 32-lane warps too and are likewise held to wave32 devices; before that, every bf16 quantized prefill on gfx942 produced garbage (`!!!!`) unless `MLX_ROCM_WMMA_QMM=0` was set (`overlays/rocm/LOCAL_FIXES.md` item 52). |
| Windows | Supported since 0.8; see [Windows with AMD ROCm](#windows-with-amd-rocm). |
| Multiple GPUs, distributed inference | Not supported. |

Decode throughput measured on the tested configuration, for orientation only:
Qwen3-0.6B-4bit about 250 tok/s (greedy, short prompt), Qwen3-30B-A3B-4bit
about 62 tok/s with the fused MoE kernels
([results](benchmark_results/versions/v0.8.0.md#rocm-fused-moe-gfx1151-2026-10-05)),
gpt-oss-20b-MXFP4-Q4 about 64 tok/s after a 512-token prompt, through the mxfp4
warp-shared gather kernel (`overlays/rocm/LOCAL_FIXES.md` item 41; 8.3 tok/s
before it, 8.07 tok/s in the baseline page linked above;
[results](benchmark_results/versions/v0.8.0.md#rocm-moe-decode-mxfp4-gfx1151-2026-10-08)).

## Runtime environment variables

| Variable | Description | Default |
|----------|-------------|---------|
| `CUDA_HOME` | CUDA toolkit root, build-time and for runtime NVRTC headers | `/usr/local/cuda` when present |
| `MLX_CUDA_ARCHITECTURES` | CUDA SM target list, build-time | auto-detect via `nvidia-smi`, then `90a` fallback |
| `MLXCEL_CXX_MARCH` | C++ bridge `-march` value, build-time; `none` omits the flag | `native` |
| `MLXCEL_CCCL_DIR` | Override for the bundled CCCL (libcu++) header dir used by the CUDA NVRTC JIT | bundled `<exe-dir>/../include/cccl`, then build-time fallback |
| `MLXCEL_CUTLASS_DIR` | Override for the bundled CUTLASS/CuTe header dir used by the CUDA NVRTC JIT for quantized matmul kernels | bundled `<exe-dir>/../include`, then build-time fallback |
| `MLX_PTX_CACHE_DIR` | On-disk cache for JIT-compiled CUDA kernels, custom kernels included, in an `sm<cc>-nvrtc<version>` subdirectory. It must be an absolute path. On Linux it is refused (one `CUDA kernel disk cache disabled` line, kernels still compile) unless every path component is owned by you or root and not group- or other-writable; on Windows, unless every component below the drive root is owned by you, SYSTEM, Administrators or TrustedInstaller with no write entry for another account | `~/.cache/mlxcel/cuda-ptx/<mlx-commit>` for `mlxcel` and `mlxcel-server`, otherwise `$TMPDIR/mlx-<euid>/<mlx-version>/ptx` (Windows: `%TEMP%\mlx\<mlx-version>\ptx`) |
| `MLXCEL_QUIET_JIT` | Suppress the one-time "compiling CUDA kernels" notice on a cold first run | unset (notice shown) |
| `MLXCEL_DEVICE` | Runtime device hint (`gpu`, `metal`, or `cpu`) | `gpu` |
| `MLXCEL_WIRED_LIMIT` | Apple Silicon wired-memory ceiling, e.g. `64GB`; `0`/`none` disables it | `max` |
| `MLXCEL_WIRE_WEIGHTS` | macOS: `1` wires evaluated weights with `mlock`, capped to leave the [reserve](macos-memory.md) | unset (off) |
| `MLXCEL_REQUEST_MEMORY_BUDGET` | Lower-only positive byte/size ceiling for [Nemotron-H request admission](request-memory-admission.md), e.g. `24GB`; invalid explicit values stop startup | runtime device/wired/allocator minimum |
| `MLX_ROCM_*` and other ROCm backend variables | ROCm backend tuning, A/B and diagnostics, for example `MLX_ROCM_GATHER_QMV_EXPERT_BATCHED`, `MLX_ROCM_MAX_INFLIGHT_MB`, `MLX_NO_HIPBLASLT`; see [ROCm backend variables](environment-variables.md#rocm-backend-variables) | see that section |
| `LLAMA_ARG_*` | Environment-backed server options accepted by clap | unset |

For the complete `MLXCEL_*` reference, see
[Environment variables](environment-variables.md).

## Video input and ffmpeg

Video frame extraction shells out to the system `ffmpeg` and `ffprobe`. Both
must be on `PATH`, and both must come from **ffmpeg 5.0 (2022) or newer**.
Neither is a build-time dependency: a build without ffmpeg is complete and
every text, image, and audio path works, and `--video` (CLI) or a `video_url`
content block (server) returns a named error rather than failing obscurely.

```bash
# macOS
brew install ffmpeg
# Debian / Ubuntu
sudo apt-get install -y ffmpeg

ffmpeg -version | head -1   # must report 5.0 or newer
```

The floor is set by one flag. Extraction passes `-fps_mode vfr`, which ffmpeg
added in 5.0 at the same time it deprecated the older `-vsync`; ffmpeg 8
removed `-vsync` outright. On 4.x and older, `-fps_mode` is unrecognized and
video input is unsupported, so upgrade the system binary rather than trying to
work around it. There is no upper bound; releases through 9.x work unchanged.

A wrong-version ffmpeg fails at argument parsing, before any frame is decoded,
so the error names the option rather than the video:

```text
Unrecognized option 'fps_mode'.
Error splitting the argument list: Option not found
```

Contributors touching the video path should run `make verify-test-video`, which
runs the ffmpeg-backed tests for real. They are `#[ignore]` in the normal suite,
so a machine without ffmpeg reports them as ignored instead of silently passing
(#1172).

On an NVIDIA host, `make verify-test-cuda-qmm-determinism` runs the quantized
prefill determinism test against a real 4-bit Llama-3.2-1B checkpoint. It is
`#[ignore]` in `verify-test-cuda` and fails rather than skips when the
checkpoint is missing (#1558).

## Verifying the build

```bash
./target/release/mlxcel --version
./target/release/mlxcel-server --version

# `download` defaults to the global store at
# ${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/models/<owner>/<name>.
./target/release/mlxcel download mlx-community/Qwen3-0.6B-4bit
./target/release/mlxcel generate \
    -m ~/.cache/mlxcel/models/mlx-community/Qwen3-0.6B-4bit \
    -p "Hello" -n 1
```

On CUDA hosts, run the test suite single threaded. Since the 2026-07 MLX pin
the quantized kernels are JIT-compiled and module-loaded on first use, and
those first-use paths are not safe against concurrent test threads, so the
default parallel run aborts. The measured signatures are in the table below.
Inference binaries are unaffected; this is a test-parallelism artifact.

```bash
make verify-test-cuda
# which is:
cargo test --workspace --profile test-fast --features cuda --no-fail-fast -- --test-threads=1
```

Three runs of `cargo test --release --features cuda -p mlxcel-core --lib` on an
idle GB10 (sm_121) at MLX pin `2c46b953` put numbers on that (#1048):

| Threads | `MLX_USE_CUDA_GRAPHS` | Outcome |
|---|---|---|
| default (20) | on | SIGABRT, `cudaStreamEndCapture ... previous error during capture` |
| `--test-threads=1` | on | ran to a verdict, 1410 tests in 88s |
| default (20) | `0` | SIGABRT, `cuLaunchKernelEx ... invalid argument` |

The third row is why `MLX_USE_CUDA_GRAPHS=0` is not the workaround it looks
like: disabling capture does not rescue the parallel run, it only changes which
CUDA call reports the failure, from a module load racing another thread's
stream capture to a kernel-configure race. Serializing addresses the cause;
capture stays fully on under the gate, so the suite keeps exercising it. The
same command under `[profile.test-fast]`, which is what `make verify-test-cuda`
actually builds, behaves the same way: 1411 passed, 4 failed, 89.35s, no abort.
The abort site and the error text both move between runs, which is what makes
the raw SIGABRT expensive to read: it looks like whichever test happened to be
running is broken.

`mlxcel-core` carries a `the_cuda_test_suite_must_run_single_threaded`
guard (`src/lib/mlxcel-core/src/cuda_test_serialization_tests.rs`) so an
invocation that forgets the flag fails by name with the right command instead.
Being an ordinary test, the guard is filtered out of any narrowed run whose
filter does not match its name, and those runs stay parallel; scoped subsets
pass parallel and it is whole-suite runs that abort. A filter that does match
it, `--lib cuda` for one, trips the guard on a run that would have been safe;
set `MLXCEL_ALLOW_PARALLEL_CUDA_TESTS=1` to downgrade it to a warning there.

`make verify-test-cuda` is the Linux/NVIDIA counterpart of `make verify-test`.
Before #1048 there was no CUDA target that ran `mlxcel-core`'s tests at all:
`verify-test` pins `--features metal,accelerate`, and `make test-fast-cuda`
serializes but stays on the root package, so a bare `cargo test` under it
resolves to `-p mlxcel` and never builds `mlxcel-core`. That is the same
blindness #1007 removed on macOS, on the other backend.

## Fast iteration builds

`cargo build --release` (and a hand-run `cargo test --release`) use
`[profile.release]`: fat LTO across all ~439 locked crates plus
`codegen-units = 1` for the ~390k-line main crate. That is the right tradeoff
for anything you ship, but it is expensive for the day-to-day edit-test loop:
measured at 4 to 6 minutes per incremental rebuild, so a typical issue cycle of
several edit-test iterations pays 20+ minutes of pure compile time.

For local and agent development, use `[profile.test-fast]` instead (no cross-crate LTO,
`codegen-units = 16`, incremental compilation, `strip = false`; still
`opt-level = 3` so MLX-heavy numerics stay representative):

```bash
# CPU / Metal / Accelerate (macOS adds metal,accelerate automatically)
make test-fast

# Linux / CUDA
make test-fast-cuda

# Linux / ROCm (supported since 0.8): no make target yet
cargo test --profile test-fast --features rocm -- --test-threads=1

# Narrow to a subset while iterating
make test-fast-cuda FILTER=server::chat_request
```

or invoke cargo directly:

```bash
cargo test --profile test-fast --features cuda -- --test-threads=1
```

Measured on the Linux/CUDA development machine (2026-07): a cold `test-fast`
build (all dependencies plus the MLX C++ tree) takes about 4m53s, and an
incremental rebuild after touching one main-crate source file takes about 19s,
versus 4 to 6 minutes under `[profile.release]`, roughly a 13x to 19x
iteration speedup. A representative narrow test set (139 tests across model,
server, sampling, and cache modules) passes identically under both profiles.

Use `[profile.release]` (`make release*`, or plain `cargo build --release`) for
anything you ship, benchmark, or quote as representative performance:
`test-fast` trades link time and binary size for rebuild speed and is not tuned
for either.

Running *tests* is the exception. `make verify-test`, and therefore the
[nightly workflow](https://github.com/lablup/mlxcel/blob/main/.github/workflows/nightly-verify.yml)
that invokes it, builds the test binaries under `test-fast` as well. Linking
roughly 77 test binaries under fat LTO was costing that job its entire
180-minute budget before a single test ran. `opt-level = 3` is unchanged, so
the optimised MLX numerics the suite depends on are the same; what is no longer
covered is a defect that reproduces only under release LTO or `codegen-units = 1`.
Reach for `cargo test --release --features metal,accelerate` by hand when you
are chasing one of those.

### CPU-only link check

A Linux build with no GPU feature compiles MLX without any GPU backend, so MLX's GPU-side helpers (for example `copy_gpu_inplace`) do not exist in it. Bridge C++ under `src/lib/mlxcelverse/kernels/` and `src/lib/mlxcel-core/cpp/` that calls one must sit behind `MLXCEL_BRIDGE_GPU_BACKEND`, which `mlxcel-core/build.rs` defines exactly when MLX builds Metal, CUDA or ROCm. A missed guard is a link error that only this configuration shows: `cargo check` does not link, and every GB10 CI job passes `--features cuda`. Check it locally with a separate target directory so it does not evict a CUDA cache:

```bash
CARGO_TARGET_DIR=target/cpu cargo test -p mlxcel-core --profile test-fast --lib --no-run
```

Measured on GB10 (2026-10, lablup/mlxcel#2108): about 2.5 minutes cold, including the CPU-only MLX tree, and about 6 seconds to rebuild and relink after a one-file change in the bridge or in `mlxcel-core`. CI runs the same command as the `CPU-only link` job in `.github/workflows/ci.yml`, on the GB10 runner with its own persistent target directory (`$HOME/.cargo-target/mlxcel-cpu-link-ci`), whenever a pull request changes Rust sources, manifests, or the bridge C++ under `src/lib/mlxcelverse/` or `src/lib/mlxcel-core/cpp/` (lablup/mlxcel#2111).

## Why the gate says `--workspace`

`make verify-clippy` and `make verify-test` pass `--workspace`, and dropping it
changes what they cover rather than only how fast they run. The workspace root
in this repository is itself the `mlxcel` package, so a bare `cargo test` or
`cargo clippy` here resolves to `-p mlxcel` and never builds `mlxcel-core`,
`mlxcel-mlx-pin`, `mlxcel-model-spec`, `mlxcel-surgery` or `mlxcel-xla`. Until #1007 the gate did exactly that, which
left 1754 tests unrun, 1354 of them in `mlxcel-core`, the crate holding the MLX
`cxx` bridge, `layers.rs`, the KV cache and the quantization loaders. The lint
half of the hole is easier to miss: `--all-targets` without `--workspace` does
not compile a member's *test* target either, so test-only lint errors and
test-only compile errors both passed the gate.

There is deliberately no `default-members` in `Cargo.toml` doing this instead.
It would re-scope every bare cargo invocation in the repository at once,
including the `cargo build --release --target aarch64-apple-darwin --locked`
that `release.yml` runs, which would start compiling the default-off
`mlxcel-xla` into every release build.

Each member builds at the feature set the root selects. `mlxcel-core` resolves
to `metal` and `accelerate` through the root package's forwarding, so there is
one build of it shared by every member. `mlxcel-mlx-pin`, `mlxcel-model-spec`,
`mlxcel-surgery` and `mlxcel-xla` resolve to their empty defaults; in particular `mlxcel-xla`'s
`iree` feature stays off, so its build script skips the native shim and the gate
needs no IREE distribution. The code behind `iree`, `diagnostics` and
`micro-oracle` is still outside the gate for that reason, and needs a local IREE
dist to check (see `scripts/iree/setup-macos.sh`). `mlxcel-mlx-pin` is a leaf
with no production role, holding the unit tests for the MLX-pin logic in
`mlxcel-core/build_support/mlx_pin.rs`; it deliberately does not depend on
`mlxcel-core`, so `cargo test -p mlxcel-mlx-pin` runs in seconds instead of
triggering an MLX C++ build. `mlxcel-model-spec` is the other MLX-free leaf: the
backend-neutral model facts (config readers, HF defaults, quantization mode
names, the shard-name rule) that `mlxcel-core`, the root crate and `mlxcel-xla`
all read (#4203).

`make verify-test-cuda` (#1048) says `--workspace` for the same reason and
resolves the same way, with `cuda` in place of `metal,accelerate`. Pulling in
`mlxcel-surgery` and `mlxcel-xla` on the CUDA path is intended and close to
free. Both depend on `mlxcel-core`, and one `cargo test --workspace --features
cuda` unifies that into a single `cuda`-enabled build of it, so neither triggers
a second MLX compile; `mlxcel-xla`'s `iree` feature stays off there too, so it
stays pure Rust and needs no IREE distribution. What their test targets contain
is backend-agnostic Rust, so excluding them would only mean the two crates are
gated on macOS and nowhere else. `mlxcel-mlx-pin` does not depend on
`mlxcel-core` at all and costs the run seconds.

`make verify-test` also passes `--no-fail-fast`, which matters only now that
the run covers six members: without it the first failing test binary ends the
run and hides the other five behind whatever failed first. Cargo still exits
non-zero, so the gate is no weaker for it. `make verify-test-cuda` passes it
too.

Widening the scope does not put the run into the concurrency hazard of #1008,
where two `mlxcel-core` suites sharing one Metal device aborted 7 of 12 runs.
Cargo builds every test binary and then runs them one at a time, so the
`mlxcel-core` suite never overlaps the root suite on the device. That is
measured, not assumed: on cargo 1.97.1 a three-crate probe workspace completes
its entire build before the first test binary starts, and finishes each binary
before starting the next. Anything that changes it, a parallel test runner such
as `cargo nextest` for instance, has to re-establish it: the
`no_other_mlxcel_core_test_binary_is_sharing_the_gpu` guard in
`src/lib/mlxcel-core/src/gpu_exclusivity_tests.rs` detects a second
`mlxcel-core` binary, not a root-suite binary competing for the same device.

**`make verify-test` also passes `--test-threads=1` (#1092).** The sequencing
above bounds concurrency *between* binaries and nothing else, and the failure
that took `main` red on 2026-08-16 was inside one: the `mlxcel-core` binary
died with `signal: 11, SIGSEGV`, publishing no panic and no `test result` line,
so `--no-fail-fast` had nothing to collect and cargo reported a failed target
with no explanation. libtest defaults to one test thread per logical CPU, and
the macOS crash report from the local repro on an 18-core M5 Max shows what
that means here: 18 libtest workers live at the fault, all of them running
MLX-backed cache tests, two inside `iokit_user_client_trap` and two inside the
allocator, faulting on an address in no mapped region. It is the CUDA abort of
#1048 on the other backend. `--jobs 1` does not address it, because `--jobs`
bounds the build and the build has already finished by the time any test runs.

Serializing is close to free, because the work serializes on the one Metal
device whether or not the host threads do. Measured on an M5 Max at `5dfcb390`,
warm cache, whole workspace, 101 binaries and 8128 tests:

| test threads | wall clock |
|---|---|
| default (18) | 69.17s |
| `--test-threads=1` | 76.39s |

+7.2s, against a `cargo test` step the nightly budgets 180 minutes for and
whose time goes to the build rather than to running tests. The two large
members pull in opposite directions and nearly cancel: `mlxcel-core` costs
+23s serialized (10.2s to 33.2s), while the root suite *gains* 12s (23.5s to
11.6s), because thread contention across 5695 tests is worse than running them
in a row. Order matters when reproducing these numbers: a cold first run pays
roughly 50s of one-time Metal shader compilation, which is enough to invert the
comparison if the two arms are not both warm.

There is deliberately no macOS counterpart to the
`the_cuda_test_suite_must_run_single_threaded` guard. The CUDA suite aborts
every time it runs parallel, so failing by name costs nothing; the Metal suite
crashes rarely, and a hard guard would break `cargo test -p mlxcel-core --lib`,
which is three times faster parallel and succeeds nearly always. Narrowed
hand-runs are meant to stay parallel. It is the whole-suite gate that
serializes.

## Troubleshooting

**Missing Metal toolchain on macOS** — run
`xcodebuild -downloadComponent MetalToolchain` and rebuild.

**`Cannot find CUDA library directory` on Linux** — set `CUDA_HOME` to the CUDA
toolkit root and rebuild.

**`nvidia-smi` is unavailable on the build host** — set `MLX_CUDA_ARCHITECTURES`
explicitly.

**CUDA/cuDNN linker errors** — confirm that the libraries expected by the pinned
MLX version are installed and discoverable by the linker. The root build script
links CUDA runtime/math libraries directly and relies on the system driver for
`libcuda`.

**`gmake: *** Error 137` (SIGKILL) while compiling `qmm_*.cu`** — the build ran
out of memory. The CUTLASS-heavy quantized-matmul kernels peak at ~4-5 GB of
compiler memory per parallel job, so a default `-j$(nproc)` build needs roughly
`5 GB × cores`. Cap the parallelism with `cargo build -j N ...` (cargo forwards
`N` to the CMake subbuild); pick `N ≈ available_RAM_GB / 5`.

**CMake error: `LAPACK_INCLUDE_DIRS ... NOTFOUND`** — install `liblapacke-dev`
(MLX needs `lapacke.h`, which `liblapack-dev` alone does not provide) and
`libopenblas-dev`.

**ROCm: `Could NOT find hip` (or `rocblas`, `rocwmma`, ...) during the MLX
configure**: install the ROCm development packages that ship those CMake
configs, or point `ROCM_PATH` at the ROCm root that has them under `lib/cmake`.

**ROCm: `openssl-sys` fails because `pkg-config` could not be found**: install
`pkg-config` and `libssl-dev`, or set `OPENSSL_LIB_DIR` and
`OPENSSL_INCLUDE_DIR` for the build.

**ROCm: `rocminfo reported no GPU agent`**: set `MLX_ROCM_ARCHITECTURES`, and
check that the user is in the `video` and `render` groups so `rocminfo` can open
`/dev/kfd`.

**ROCm: `[cuda_kernel] No CUDA back-end.` followed by an abort**: a fused path
without a ROCm fallback was reached. lablup/mlxcel#1803 routed the fused paths
that had a graph fallback, MoE included, so this should no longer happen on a
routed path; report the model and the traceback. A direct call to a fused
kernel entry point that has no ROCm port returns an error naming the kernel and
its fallback rather than aborting (lablup/mlxcel#1885); the Gumbel-max and
rejection samplers have HIP ports (lablup/mlxcel#2064).
