# CUDA container image smoke test, GB10 (2026-11-29)

Issue: [#3484](https://github.com/lablup/mlxcel/issues/3484), epic [#3488](https://github.com/lablup/mlxcel/issues/3488). Question: does `docker/Dockerfile.cuda` produce an image that serves a real model as a non-root, shell-less container, drains on `docker stop`, and reuses the PTX cache across starts; and which files must it carry.

**Status: blocked on the CUDA header license gate.** The image works, but the `runtime` target copies CUDA toolkit headers that the CUDA EULA does not list as redistributable (see [License gate](#license-gate)). Nothing here may be published until the owner decides how the headers reach the image.

## Setup

- Host: NVIDIA GB10 (spark-101), driver 580.178.04, host CUDA 13.0, Docker 29.6.2, buildx 0.35.0, NVIDIA container toolkit 1.20.1. Not quiet: 1-minute load 9 to 14 during the runs (other users' jobs).
- Binaries: `mlxcel` and `mlxcel-server` built on the host from `main` at `42a391c6` (includes #3508 graceful drain and #3509 PTX cache trust rules, which no release has yet), `cargo build --release --features cuda`, `MLX_CUDA_ARCHITECTURES=121`, packaged exactly as the release job's `package_one` (`bin/` plus `include/{cccl,cute,cutlass}`), zipped with a `.sha256`, and fed through `--build-arg MLXCEL_SOURCE=local --build-context mlxcel-dist=<dir>`.
- Image: `--target runtime`, `--platform linux/arm64`, `CUDA_VERSION=13.0.2`, `UBUNTU_VERSION=24.04`, built with a dedicated `docker-container` builder.
- Model: `mlx-community/Qwen3-4B-4bit`, bind-mounted read-only at `/models/mlx-community/Qwen3-4B-4bit`.
- Harness: one script run under `gpu-lock run --tag issue-3484`. Each start polls `/health` every 0.2 s, sends one chat completion (`max_tokens` 24, temperature 0), then `docker stop -t 35`. The cache is snapshotted (inode, mtime, mode, owner and path of every file) after each start.

## Results

One run per cell; timings are from a loaded host and are not GB10 start-up numbers.

| Cell | `/cache` | Environment | Start | JIT notice | Refusal or `ignored` line | Cache files after | Second start changed files | Ready (s) | Chat response from start (s) | `docker stop` (s) | Exit code |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | named volume (image `/cache`, `65532` `0700`) | image defaults | 1st | yes | no | 24 | | 8.5 | 23.6 | 1.43 | 0 |
| A | same | image defaults | 2nd | no | no | 24 | no (identical) | 2.3 | 2.9 | 0.74 | 0 |
| B | bind, `root:root 0777` | image defaults (Rule 2) | 1st | yes | no | 24 | | 6.1 | 20.8 | 4.65 | 0 |
| B | same | image defaults | 2nd | no | no | 24 | no (identical) | 2.7 | 3.3 | 1.15 | 0 |
| C | bind, `65532:65532 2775` | `MLXCEL_CACHE_TRUSTED_ROOT=` (empty, Rule 1) | 1st | yes | no | 24 | | 6.8 | 23.4 | 1.18 | 0 |
| C | same | same | 2nd | no | no | 24 | no (identical) | 2.3 | 3.0 | 0.96 | 0 |

- Every container ran as `65532:65532`. `mlxcel` created `/cache/mlxcel`, `/cache/mlxcel/cuda-ptx` and `/cache/mlxcel/cuda-ptx/<mlx-commit>` as `0700`, owned by 65532.
- Cell C shows Rule 1 of #3503 succeeding inside the image: the shipped `/etc/passwd`, `/etc/group` and files-only `/etc/nsswitch.conf` prove group 65532 private, and an empty `MLXCEL_CACHE_TRUSTED_ROOT` is treated as unset (no `ignored` line).
- Each `docker stop` logged `shutdown signal received: SIGTERM` and exited 0 well inside the 30 s drain default.
- Chat completions (non-streaming, 24 tokens) returned text; the response column is the time from `docker run` to the full response. Qwen3 spent the 24 tokens in `reasoning_content`, so `content` was empty.
- `docker run --entrypoint mlxcel ... generate -m mlx-community/Qwen3-4B-4bit -p Hello -n 20` exited 0 with the warm cache (no JIT notice).
- `docker run --entrypoint sh` failed with exit 127: the image has no shell (an export of the rootfs contains no `sh`, `bash` or `dash`).
- `/health` never answered 503: no poll before the first 200 got any HTTP response. The server log shows why: in this single-model start the listener comes up only after the model is loaded and warmed (`Warmup complete`, then `Starting mlxcel server on http://0.0.0.0:8080`), so the 503 `Loading model` answer the issue expects does not occur here. Readiness probes therefore see connection refused, then 200.

## Image contents

- Runtime image size (arm64, local binaries for `sm_121` only): 2.34 GB. The debug target built (cache-only) but was not loaded, so its size was not measured; it is the 7.04 GB `cudnn-devel` image plus `/opt/mlxcel`.
- Shared libraries the binaries need, from `readelf -d` (NEEDED, recursive) plus a cold-cache `LD_DEBUG=libs` run in the devel image: `libcudart.so.13 libcublasLt.so.13 libcublas.so.13 libcufft.so.12 libcusolver.so.12 libcusparse.so.12 libnvJitLink.so.13 libnvrtc.so.13 libnvrtc-builtins.so.13.0`, cuDNN `libcudnn.so.9` with `libcudnn_graph libcudnn_heuristic libcudnn_engines_precompiled libcudnn_engines_runtime_compiled` (loaded) and `libcudnn_adv libcudnn_cnn libcudnn_ops` (kept), `libopenblas.so.0 libgfortran.so.5`, and from chisel slices `libc libm libstdc++ libgcc_s libssl libcrypto libz`. From the driver: `libcuda.so.1`, `libnvidia-ml.so.1`, `libnvidia-ptxjitcompiler.so.1`, all injected by the toolkit and resolved without an `ldconfig` binary in the image. NCCL was not loaded and is not shipped.
- CUDA toolkit headers NVRTC opened from `/usr/local/cuda/include` in that run (strace, in a `cudnn-devel` probe container running the same binaries, not in the runtime image): `cooperative_groups.h`, `cooperative_groups/details/{driver_abi,helpers,info,invoke,memory,partitioning,sync}.h`, `cuComplex.h`, `cuda_bf16.h`, `cuda_fp16.h`, `cuda_fp4.h`, `cuda_fp4.hpp`, `cuda_fp6.h`, `cuda_fp6.hpp`, `cuda_fp8.h`, `cuda_fp8.hpp`, `cuda_runtime_api.h`, `cuda_runtime.h`, `math_constants.h`, `vector_types.h`. All other headers came from the bundled `include/{cccl,cute,cutlass}`.

## License gate

- [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html) (page updated 2026-11-02), Attachment A, lists as distributable every library above, and these headers: `nvrtc.h`, `cuda_occupancy.h`, the floating point type headers (`cuda_fp16`, `cuda_bf16`, `cuda_fp8`, `cuda_fp6`, `cuda_fp4`, `.h` and `.hpp`) and "CUDA Headers for Runtime Compilation" (`crt/host_defines.h`, `cuComplex.h`, `cuda_awbarrier*.h`, `cuda_pipeline*.h`, `cuda_runtime_api.h`, `cuda.h`, `cuda/std/{tuple,type_traits,utility}`, `device_types.h`, `vector_functions.h`, `vector_types.h`).
- Not listed: `cuda_runtime.h`, `cooperative_groups.h` with `cooperative_groups/details/*`, and `math_constants.h`. They are reached from mlxcel's own JIT sources: `cooperative_groups.h` from the generated source in the overlay's `compiled.cpp` and `custom_kernel.cpp`, `math_constants.h` from MLX's `device/unary_ops.cuh`.
- The [NVIDIA Deep Learning Container License](https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license) that covers the `nvidia/cuda` images allows distributing a derived container only when it "includes the entire CONTAINER" (1.c) and forbids distributing portions of it otherwise (4.c), so copying files out of the devel image into a chiseled rootfs needs a basis of its own for every file.
- [cuDNN SLA](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html): the runtime `.so` files are distributable with an application.

## Cross builds

- `linux/amd64` on this arm64 host, no emulation, from the v0.8.1 release zips: builds. The release download and `.sha256` check, `chisel cut --arch amd64`, the cross-architecture OpenBLAS download and the `readelf` closure all ran; 19 libraries copied, rootfs glibc 2.39.
- `linux/amd64` from v0.9.0-beta.3: fails by design in the glibc guard, `bin/mlxcel needs GLIBC_2.43 but the rootfs provides GLIBC_2.39`. The x86_64 beta binaries were built with GCC 15.2 on an Ubuntu 26.04 runner (`.comment` section) and import `GLIBC_2.43` math symbols (`log10f`, `acosf`, `atan2f`, ...). v0.8.1 x86_64 and every aarch64 release need at most `GLIBC_2.39`. That architecture needs `AMD64_UBUNTU_VERSION=26.04` and a CUDA version `nvidia/cuda` publishes for 26.04 (13.3.1 or later for cuDNN tags), or a release runner back on Ubuntu 24.04.
- `linux/arm64` from the v0.8.1 release zips: builds.

## Not measured

- Any amd64 container run, and any x86_64 GPU. The amd64 library set comes from `readelf` only; its dlopen set was assumed equal to arm64's.
- The CUDA toolkit minor of either release job. Their logs do not print it; 13.0.2 matches spark1's toolkit (13.0), and spark1 was not confirmed to be the aarch64 release runner.
- The `AMD64_UBUNTU_VERSION=26.04` path (chisel `ubuntu-26.04` slices, OpenBLAS package names there, a CUDA 13.3.1+ base), the combined `--platform linux/amd64,linux/arm64` build, and the amd64 debug target.
- The glibc of `gcr.io/distroless/cc-debian13` (2.41 is the Debian 13 version, not checked in the image).
- The release binaries at run time: every container run used the local `main` build, because no release yet has #3508 and #3509.
- The debug image at run time and its size.
- A 503 from `/health` during model load (see above).
- A quiet host; repeated runs per cell.
