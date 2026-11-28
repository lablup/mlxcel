# CUDA container image smoke test, GB10 (2026-11-29)

Issue: [#3484](https://github.com/lablup/mlxcel/issues/3484), epic [#3488](https://github.com/lablup/mlxcel/issues/3488). Question: does `docker/Dockerfile.cuda` produce an image that serves a real model as a non-root, shell-less container with only redistributable NVIDIA files, drains on `docker stop`, and reuses the PTX cache across starts; and which files must it carry.

This replaces the first run of the same day, which stopped at the CUDA header license gate (NVRTC opened `cuda_runtime.h`, `cooperative_groups.h` and `math_constants.h`). [#3538](https://github.com/lablup/mlxcel/issues/3538) removed those includes; this run is on a build that contains that fix.

## Setup

- Host: NVIDIA GB10 (spark-101), driver 580.178.04, host CUDA 13.0, Docker 29.6.2, buildx 0.35.0, NVIDIA container toolkit 1.20.1. Not quiet: other users' builds and tests ran throughout.
- Binaries: `mlxcel` and `mlxcel-server` built on the host from `main` at `15e63955` (includes #3508 graceful drain, #3509 PTX cache trust rules and #3540 allow-listed NVRTC headers, which no release has yet), `cargo build --release --features cuda --locked`, `MLX_CUDA_ARCHITECTURES=121`, packaged as the release job's `package_one` (`bin/` plus `include/{cccl,cute,cutlass}`), zipped with a `.sha256`, and fed through `--build-arg MLXCEL_SOURCE=local --build-context mlxcel-dist=<dir>`.
- Image: `--target runtime`, `--platform linux/arm64`, defaults (`ARM64_UBUNTU_VERSION=24.04`, `ARM64_CUDA_VERSION=13.0.2`, `CUDNN_VERSION=9.28.1.4-1`), dedicated `docker-container` builder.
- NVIDIA files come from NVIDIA's CUDA apt repository (`ubuntu2404/sbsa`), not from an `nvidia/cuda` image. Packages unpacked: `cuda-crt-13-0 13.0.88-1`, `cuda-cudart-13-0 13.0.96-1`, `cuda-cudart-dev-13-0 13.0.96-1`, `cuda-nvrtc-13-0 13.0.88-1`, `libcublas-13-0 13.1.1.3-1`, `libcudnn9-cuda-13 9.28.1.4-1`, `libcufft-13-0 12.0.0.61-1`, `libcusolver-13-0 12.0.4.66-1`, `libcusparse-13-0 12.6.3.3-1`, `libnvjitlink-13-0 13.0.88-1`.
- Model: `mlx-community/Qwen3-4B-4bit`, bind-mounted read-only at `/models/mlx-community/Qwen3-4B-4bit`.
- Every GPU run under `gpu-lock run --tag issue-3484`.

## Headers NVRTC reads in the runtime image

The runtime image's `/usr/local/cuda/include` holds the 23 headers of `scripts/ci/nvrtc_header_allowlist.txt` and nothing else (the build's guard walks it; an export of the rootfs agrees). A cold-cache `mlxcel generate -m mlx-community/Qwen3-4B-4bit -p Hello -n 20` ran inside the runtime image under `strace -f` (the trace tool and its loader bind-mounted, the binary started through the image's own loader) with a fresh named volume on `/cache`:

- Exit 0, 20 tokens at 72 tok/s, one `Compiling CUDA kernels` notice, no `disk cache disabled` line; PTX cache files went from 0 to 12.
- Toolkit headers opened, all allow-listed: `cuComplex.h`, `cuda_bf16.h`, `cuda_fp16.h`, `cuda_fp4.h`, `cuda_fp4.hpp`, `cuda_fp6.h`, `cuda_fp6.hpp`, `cuda_fp8.h`, `cuda_fp8.hpp`, `cuda_runtime_api.h`, `vector_types.h`. The same 11 the #3538 record measured in the devel image.
- Paths probed under `/usr/local/cuda/include` and not found: `version`, `version.stdh` (include-path probes for CCCL names, served from the bundled `include/cccl`).
- Relative names NVRTC tried before its embedded headers (`cuda_runtime.h`, `mlx/backend/cuda/device/*.cuh` and similar): not found on disk, which is expected; mlxcel registers them in memory.
- Bundled roots read: `include/cccl`, `include/cute`, `include/cutlass`.

The classification is a script over the trace that fails on any opened toolkit header outside the allow-list or any header opened outside the two include roots. Only the kernels Qwen3-4B-4bit reaches were compiled.

## Server smoke

One run per cell; timings are from a loaded host and are not GB10 start-up numbers. Each start polls `/health` every 0.2 s, sends one chat completion (`max_tokens` 24, temperature 0), then `docker stop -t 35`; the cache is snapshotted (inode, mtime, mode, owner, path) after each start.

| Cell | `/cache` | Environment | Start | JIT notice | Refusal or `ignored` line | Cache files after | Second start changed files | Ready (s) | Chat response from start (s) | `docker stop` (s) | Exit code |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | named volume (image `/cache`, `65532` `0700`) | image defaults | 1st | yes | no | 24 | | 5.6 | 19.1 | 0.86 | 0 |
| A | same | image defaults | 2nd | no | no | 24 | no (identical) | 2.1 | 2.6 | 0.67 | 0 |
| B | bind, `root:root 0777` | image defaults (Rule 2) | 1st | yes | no | 24 | | 5.3 | 18.5 | 0.85 | 0 |
| B | same | image defaults | 2nd | no | no | 24 | no (identical) | 2.0 | 2.6 | 0.66 | 0 |
| C | bind, `65532:65532 2775` | `MLXCEL_CACHE_TRUSTED_ROOT=` (empty, Rule 1) | 1st | yes | no | 24 | | 5.3 | 18.0 | 0.81 | 0 |
| C | same | same | 2nd | no | no | 24 | no (identical) | 2.0 | 2.6 | 0.62 | 0 |

- Every container ran as `65532:65532`. `mlxcel` created `/cache/mlxcel`, `/cache/mlxcel/cuda-ptx` and `/cache/mlxcel/cuda-ptx/<mlx-commit>` as `0700`, owned by 65532.
- Cell C shows Rule 1 of #3503 succeeding inside the image: the shipped `/etc/passwd`, `/etc/group` and files-only `/etc/nsswitch.conf` prove group 65532 private.
- Each `docker stop` logged `shutdown signal received: SIGTERM` and exited 0.
- Chat completions returned text; Qwen3 spent the 24 tokens in `reasoning_content`, so `content` was empty.
- `docker run --entrypoint mlxcel ... generate -m mlx-community/Qwen3-4B-4bit -p Hello -n 20` exited 0 with the warm cache (no JIT notice), 77 tok/s.
- `docker run --entrypoint sh` failed with exit 127; the rootfs export has no `sh`, `bash` or `dash`.
- `/health` never answered 503: no poll before the first 200 got an HTTP response. With `-m` the listener comes up only after the model is loaded and warmed (`Warmup complete`, then `Starting mlxcel server`), so a probe sees connection refused, then 200. `/health` returns 503 `Loading model` only while the listener is up and the model provider reports no model loaded, which this start does not reach.

## Image contents

- Runtime image size (arm64, local binaries for `sm_121` only): 2.82 GB. The previous run's 2.34 GB copied cuDNN 9 from the 13.0.2 devel image; cuDNN 9.28 from the apt repository adds two sub-libraries and is larger.
- Shared libraries in the image: CUDA `libcudart.so.13 libcublasLt.so.13 libcublas.so.13 libcufft.so.12 libcusolver.so.12 libcusparse.so.12 libnvJitLink.so.13 libnvrtc.so.13 libnvrtc-builtins.so.13.0`; cuDNN `libcudnn.so.9` and `libcudnn_{adv,cnn,engines_precompiled,engines_runtime_compiled,engines_tensor_ir,ext,graph,heuristic,ops}.so.9`; `libopenblas.so.0 libgfortran.so.5` from the Ubuntu archive; `libc libm libstdc++ libgcc_s libssl libcrypto libz` from chisel slices. The driver libraries (`libcuda.so.1`, `libnvidia-ml.so.1`, `libnvidia-ptxjitcompiler.so.1`) are injected by the toolkit and resolve without an `ldconfig` binary in the image. NCCL is not shipped.
- `/opt/mlxcel/share/{LICENSE,NOTICE,cuda-packages.txt}` in the image that was run. A review follow-up (commit `3ab35c1f`) then added `/opt/mlxcel/share/copyright` with the Debian copyright files of the OpenBLAS, libgfortran5 and libquadmath0 packages and hardened several build steps; that version was rebuilt to the build cache only (amd64 from v0.9.0-beta.3, arm64 from v0.8.1, both with the same 21 libraries and 23 headers) and was not run on the GPU.

## License basis

Recorded for owner review; not a legal opinion.

- [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html), Attachment A (section 2.2 points to it): lists as distributable each CUDA library above and the "CUDA Floating Point Type Headers" and "CUDA Headers for Runtime Compilation", which are exactly the allow-list. Distribution requirements (1.1.2): the application must have material additional functionality, the distributable files are accessed only by it, and the terms it is distributed under must be consistent with the EULA; 2.1 limits use to systems with NVIDIA GPUs. The EULA text read does not distinguish by delivery channel (apt package, archive or container).
- [cuDNN license](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html): its supplement makes "the runtime files .so and .dll" distributable, under the same six distribution requirements.
- [NVIDIA Deep Learning Container License](https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf), which covers the `nvidia/cuda` images: 1.c allows distributing a derived container that "includes the entire CONTAINER plus other software", and 4.c forbids distributing "any portion of the CONTAINER" otherwise. Section 7 says separately licensed components are governed by their own terms "only to the extent necessary to resolve the conflict", which does not clearly cover copying a file out of the image. The runtime target therefore takes no file from an `nvidia/cuda` image: every NVIDIA file comes from NVIDIA's apt repository, where the CUDA EULA and the cuDNN license govern it. The debug target is the whole `cudnn-devel` image plus mlxcel, the case 1.c describes.
- `NOTICE` carries this basis plus the CCCL (Apache-2.0 with LLVM exceptions) and CUTLASS/CuTe (BSD-3-Clause) headers the release archives already bundle.

## Cross builds (amd64, no emulation, on this arm64 host)

- Defaults for amd64 follow the x86_64 release runner: its v0.9.0-beta.3 binary carries `Cuda compilation tools, release 13.5` and needs `GLIBC_2.43` (built with GCC 15.2 on Ubuntu 26.04), so `AMD64_UBUNTU_VERSION=26.04` and `AMD64_CUDA_VERSION=13.5.0`. The aarch64 beta binary carries `release 13.0` and needs `GLIBC_2.39`, matching the arm64 defaults.
- `linux/amd64` runtime from the v0.9.0-beta.3 release zips: builds. The `ubuntu2604/x86_64` repository is signed with a different key than `ubuntu2404` (fingerprint `14BAFBC7...60DF8A40` against `EB693B30...3BF863CC`); the first attempt stopped at the fingerprint check, and both are now pinned. CUDA 13.5 packages (`cuda-cudart-13-5 13.5.37-1` and the rest), cuDNN 9.28.1.4, chisel `ubuntu-26.04` slices with the same names as 24.04, the OpenBLAS packages and the `readelf` closure all resolved: 21 libraries, rootfs glibc 2.43, `GLIBCXX_3.4.35`, 23 headers.
- `linux/amd64` runtime from the v0.8.1 release zips: builds on the same 26.04 base (glibc 2.43, 21 libraries).
- The glibc guard is kept: it rejected v0.9.0-beta.3 on a 24.04 base in the first run (`bin/mlxcel needs GLIBC_2.43 but the rootfs provides GLIBC_2.39`).

- The literal combined build, `--platform linux/amd64,linux/arm64 --build-arg MLXCEL_VERSION=v0.8.1`, cache-only, after the review follow-ups: the `runtime` target and the `debug` target both build (amd64 on the 13.5.0 `cudnn-devel` Ubuntu 26.04 base, arm64 on 13.0.2 Ubuntu 24.04).

## Not measured

- Any amd64 container run and any x86_64 GPU. The amd64 library set comes from `readelf` only and its dlopen set was assumed equal to arm64's; NVRTC 13.5 against the allow-listed headers was not run.
- The release binaries at run time: every container run used the local `main` build, because no release has #3508, #3509 and #3540 yet.
- Either debug image at run time and its size; both were built to the build cache only.
- Kernels other than those Qwen3-4B-4bit reaches (scatter, slice update, `gather_gemm`, Hopper `qmm_sm90`) inside the image.
- A 503 from `/health` (see above), a quiet host, repeated runs per cell.
