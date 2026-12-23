# Technical Report: PR #3543 - Add CUDA container image for mlxcel and mlxcel-server

**Date**: 2026-11-29
**Status**: Merged (closes #3484), squash commit `66c13292`. Part of epic #3488. GPU runs were done on a GB10 (arm64) only; the amd64 image was built but never run
**Languages**: Rust, C++, Shell
**Risk Level**: Medium (new build and distribution surface with license obligations; no change to the Rust code)

## Executive Summary

The PR adds `docker/Dockerfile.cuda` with two targets for `linux/amd64` and `linux/arm64`. `runtime` is a chiseled Ubuntu root filesystem with no shell and no package manager. `debug` is the whole `nvidia/cuda` `cudnn-devel` image with the mlxcel binaries added. Both images contain `mlxcel` and `mlxcel-server` (the entrypoint is `mlxcel-server`), run as uid and gid 65532, set `HOME=/cache`, and declare `/models` and `/cache` volumes. CUDA and cuDNN files come from NVIDIA's CUDA apt repository, and the runtime image carries exactly the NVRTC headers listed in `scripts/ci/nvrtc_header_allowlist.txt`.

An arm64 runtime image built from local `main` binaries served `mlx-community/Qwen3-4B-4bit` on a GB10 and kept its kernel cache across restarts. No amd64 container, no debug container, and no image built from release binaries was run.

## 1. Problem Statement

Epic #3488 plans a Docker image and a Helm chart for `mlxcel-server` on NVIDIA hosts. #3484 is its first unit: the image itself. Three constraints shaped it.

- **Redistribution.** The NGC container license allows a derived image only when it includes the whole container (sections 1.c and 4.c), so a slim image cannot copy files out of an `nvidia/cuda` image. A previous attempt also stopped at the CUDA header license gate; #3540 removed the non-redistributable includes from the kernel JIT, which made a header allow-list possible.
- **Non-root operation.** The image has to run as a fixed non-root uid while the PTX kernel cache keeps its owner checks (#3503).
- **glibc floor.** The x86_64 release runner builds with CUDA 13.5 and its binaries need `GLIBC_2.43`, which Ubuntu 24.04 does not provide.

## 2. Change Summary

11 files, +914 / -2.

| File | Change |
|---|---|
| `docker/Dockerfile.cuda` | Multi-stage build. `cuda-debs` downloads CUDA and cuDNN packages from NVIDIA's apt repository with pinned signing key fingerprints and unpacks them without installing. `assemble` builds the chiseled rootfs, adds the `mlxcel` user (65532) and chowns `/cache` and `/models`. `runtime` is `FROM scratch` plus that rootfs; `debug` is `FROM` the `cudnn-devel` image. Base defaults: amd64 Ubuntu 26.04 with CUDA 13.5, arm64 Ubuntu 24.04 with CUDA 13.0. The binaries come from the release zips (`MLXCEL_SOURCE=release`, checked against the release `.sha256`) or a local build. |
| `docker/collect-runtime-libs.sh` | Library closure from `readelf` plus a measured dlopen set (`libcudnn*`, `libnvrtc-builtins*`, `libcublas*`), with a glibc and libstdc++ symbol-version guard. |
| `docker/copy-cuda-headers.sh`, `docker/copy-cuda-headers_test.sh` | Copy exactly the allow-listed headers into `/usr/local/cuda/include`; fail on a missing listed header or any extra file, symlink or non-regular entry. The test (5 cases, including a planted `math_constants.h` and a symlink) runs in the `CUDA architecture lists` CI job. |
| `.dockerignore` | Deny-list that keeps models, build output, `.git`, `node_modules` and other large local trees out of the build context. |
| `NOTICE` | CUDA EULA and cuDNN distribution basis; bundled CCCL (Apache-2.0 with LLVM exceptions) and CUTLASS/CuTe (BSD-3-Clause) headers. |
| `README.md`, `docs/installation.md` | Describe the image, the environment, volumes and health behavior. |
| `docs/benchmark_results/docker-cuda-smoke-gb10-2026-11-29.md` | The GB10 smoke record. |

Image environment (both targets): `HOME=/cache`, `LLAMA_ARG_HOST=0.0.0.0`, `LLAMA_ARG_PORT=8080`, `MLXCEL_MODELS_DIR=/models`, `MLXCEL_CACHE_DIR=/cache/mlxcel`, `MLXCEL_CACHE_TRUSTED_ROOT=/cache`.

## 3. Technical Decisions

- **NVIDIA files from the apt repository, not from an NGC image.** This keeps the runtime image within the CUDA EULA redistribution terms instead of the NGC container license. The package versions taken are written to `/opt/mlxcel/share/cuda-packages.txt`. The debug image takes the other route: it is the complete NGC image, which that license allows.
- **One header list.** The runtime copies `scripts/ci/nvrtc_header_allowlist.txt` verbatim rather than keeping a second list, so the image and the CI gate cannot drift apart.
- **Both binaries in one image.** By maintainer decision the image ships `mlxcel` and `mlxcel-server`; the entrypoint is the server, and the CLI is reached with `--entrypoint mlxcel`.
- **uid/gid 65532 and `HOME=/cache`.** The cache directory sits one level below the trusted root (`/cache/mlxcel` under `/cache`), so a bind-mounted or provisioner-created `/cache` root can be trusted while everything below it stays owner-checked.
- **Different bases per architecture.** amd64 uses Ubuntu 26.04 because of the `GLIBC_2.43` requirement; arm64 stays on 24.04 with CUDA 13.0 to match its release runner.
- **No `HEALTHCHECK`.** With `-m`, the listener binds only after load and warmup, so probes see connection refused until the server returns 200. The docs wording was corrected; the server was not changed.

## 4. Verification

From the PR body and `docs/benchmark_results/docker-cuda-smoke-gb10-2026-11-29.md`. All runs on a GB10, arm64 runtime image, binaries from a local build of `main` at `15e63955` (#3508, #3509, #3540), GPU runs under `gpu-lock`.

- Cold-cache `mlxcel generate` under strace: exit 0, 0 to 12 PTX files. It opened 11 toolkit headers, all allow-listed, and no header outside the toolkit and bundled include roots.
- Server smoke as 65532 with a named volume, a `root:root 0777` bind with the trusted root set, and a `65532:65532 2775` bind with the trusted root unset: every chat completion returned text, `docker stop` took under 1 s with exit 0, and the second start compiled nothing and left the cache unchanged. CLI `generate` worked; `--entrypoint sh` failed as intended.
- The combined `--platform linux/amd64,linux/arm64` build from v0.8.1 release binaries for `runtime` and `debug` (cache-only, not run); the amd64 runtime also built from v0.9.0-beta.3 (glibc 2.43 rootfs).
- `docker/copy-cuda-headers_test.sh` passes in CI.
- The GPU runs used the image from before the review commit `3ab35c1f` (Ubuntu library copyright files, build-step hardening). That version was rebuilt, not run.

Not run: any amd64 container or x86_64 GPU (including NVRTC 13.5 against the allow-listed headers), release binaries at run time (no release contained #3508, #3509 and #3540 at the time), either debug image at run time, a model download inside the container, and kernels Qwen3 does not reach.

## 5. Open Items and Risks

- **HuggingFace cache substitution through `/cache`.** Because `HOME=/cache`, `-m <owner>/<name>` reads `/cache/.cache/huggingface/hub` without an owner check and before the `/models` store (`src/downloader/store.rs`, `hf_cache_snapshot`; resolver step 2b before 2c). Whoever can write `/cache` can plant a snapshot that loads instead of the model in `/models` (weights, config, tokenizer and chat template; no code execution was shown). The security review classed it HIGH. This PR changed `docs/installation.md` to recommend a 65532-owned `0700` bind or a private group with `2775` instead of `0777`; the later guide `docs/docker.md` (#3554) carries the same warning. The Helm chart (#3549) avoids the path by setting `HF_HOME` and `HF_HUB_CACHE` under `/models/.huggingface`. A code fix in the resolver is tracked in a follow-up issue.
- **License basis.** The `NOTICE` reading of the CUDA EULA (Attachment A, 1.1.2), the cuDNN supplement and the NGC container license (1.c, 4.c, 7) is the author's reading, flagged for owner review, not legal advice.
- **Authenticity of inputs.** Release zips and the chisel tarball are checked against checksums from the same release (integrity, not authenticity). Base images are pinned by tag, not digest, and only cuDNN is version-pinned among the NVIDIA packages, so `runtime` and `debug` can differ in CUDA patch level.
- **No `NVIDIA_REQUIRE_CUDA` in the runtime image.** A driver too old for CUDA 13.5 fails at the first CUDA call instead of at container start.
- **Size.** The arm64 runtime image is 2.82 GB, mostly because every cuDNN sub-library is kept.
- **Unauthenticated server by default.** The image sets no API key and listens on `0.0.0.0` inside the container. The docs example publishes the port on `127.0.0.1` only and points at `LLAMA_API_KEY` / `--api-key-file` for wider exposure.

## 6. Learning Points

- A slim image of a vendor stack is a license question before it is a size question. Pulling from the vendor's package repository rather than copying out of its container image changed which license applied.
- Reusing the CI allow-list as the image's copy list, with a build that fails on any extra file, makes the image and the gate one source of truth.
- `strace` of a cold-cache run is a direct way to prove which headers the runtime JIT actually opens.
- Setting `HOME` to a writable volume brings in every tool that reads `$HOME`, here the HuggingFace cache lookup, and those reads need the same trust analysis as the volume's intended use.
