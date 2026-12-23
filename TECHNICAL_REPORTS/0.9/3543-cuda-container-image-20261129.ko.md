# 기술 보고서: PR #3543 - mlxcel과 mlxcel-server용 CUDA 컨테이너 이미지 추가

**작성일**: 2026-11-29
**상태**: 머지됨 (closes #3484), squash 커밋 `66c13292`. 에픽 #3488의 일부. GPU 실행은 GB10(arm64)에서만 했으며, amd64 이미지는 빌드만 하고 실행하지 않음
**언어**: Rust, C++, Shell
**위험도**: 중간 (라이선스 의무가 따르는 새 빌드/배포 표면, Rust 코드 변경 없음)

## 요약

이 PR은 `linux/amd64`와 `linux/arm64`용 타깃 두 개를 가진 `docker/Dockerfile.cuda`를 추가한다. `runtime`은 셸과 패키지 관리자가 없는 chiseled Ubuntu 루트 파일시스템이다. `debug`는 `nvidia/cuda` `cudnn-devel` 이미지 전체에 mlxcel 바이너리를 더한 것이다. 두 이미지 모두 `mlxcel`과 `mlxcel-server`를 담고(entrypoint는 `mlxcel-server`), uid와 gid 65532로 실행되며, `HOME=/cache`를 설정하고, `/models`와 `/cache` 볼륨을 선언한다. CUDA와 cuDNN 파일은 NVIDIA의 CUDA apt 저장소에서 가져오며, runtime 이미지에는 `scripts/ci/nvrtc_header_allowlist.txt`에 나열된 NVRTC 헤더만 정확히 들어간다.

로컬 `main` 바이너리로 빌드한 arm64 runtime 이미지가 GB10에서 `mlx-community/Qwen3-4B-4bit`를 서빙했고, 재시작 후에도 커널 캐시를 유지했다. amd64 컨테이너, debug 컨테이너, 릴리스 바이너리로 빌드한 이미지는 실행하지 않았다.

## 1. 문제 정의

에픽 #3488은 NVIDIA 호스트에서 `mlxcel-server`를 돌리기 위한 Docker 이미지와 Helm chart를 계획한다. #3484는 그 첫 단위로, 이미지 자체다. 세 가지 제약이 설계를 결정했다.

- **재배포.** NGC 컨테이너 라이선스는 컨테이너 전체를 포함할 때만 파생 이미지를 허용한다(1.c, 4.c 조항). 따라서 경량 이미지는 `nvidia/cuda` 이미지에서 파일을 복사해 올 수 없다. 이전 시도는 CUDA 헤더 라이선스 관문에서도 멈췄다. #3540이 커널 JIT에서 재배포 불가능한 include를 제거하면서 헤더 allow-list가 가능해졌다.
- **non-root 실행.** PTX 커널 캐시의 소유자 검사(#3503)를 유지하면서 고정된 non-root uid로 실행해야 한다.
- **glibc 하한.** x86_64 릴리스 러너는 CUDA 13.5로 빌드하며, 그 바이너리는 Ubuntu 24.04에 없는 `GLIBC_2.43`을 요구한다.

## 2. 변경 요약

11개 파일, +914 / -2.

| 파일 | 변경 |
|---|---|
| `docker/Dockerfile.cuda` | 멀티 스테이지 빌드. `cuda-debs`는 서명 키 fingerprint를 고정한 채 NVIDIA apt 저장소에서 CUDA와 cuDNN 패키지를 받아 설치 없이 풀기만 한다. `assemble`은 chiseled rootfs를 만들고 `mlxcel` 사용자(65532)를 추가하며 `/cache`와 `/models`의 소유자를 바꾼다. `runtime`은 `FROM scratch`에 그 rootfs를 얹은 것이고, `debug`는 `cudnn-devel` 이미지를 `FROM`으로 쓴다. 기본 베이스: amd64는 Ubuntu 26.04와 CUDA 13.5, arm64는 Ubuntu 24.04와 CUDA 13.0. 바이너리는 릴리스 zip(`MLXCEL_SOURCE=release`, 릴리스의 `.sha256`으로 검사) 또는 로컬 빌드에서 가져온다. |
| `docker/collect-runtime-libs.sh` | `readelf` 기반 라이브러리 closure와 측정으로 정한 dlopen 집합(`libcudnn*`, `libnvrtc-builtins*`, `libcublas*`), glibc와 libstdc++ 심볼 버전 가드. |
| `docker/copy-cuda-headers.sh`, `docker/copy-cuda-headers_test.sh` | allow-list에 있는 헤더만 `/usr/local/cuda/include`로 복사하고, 목록의 헤더가 빠졌거나 그 밖의 파일, symlink, 일반 파일이 아닌 항목이 있으면 실패한다. 테스트(심어 둔 `math_constants.h`와 symlink를 포함한 5개 케이스)는 `CUDA architecture lists` CI job에서 실행된다. |
| `.dockerignore` | 모델, 빌드 출력, `.git`, `node_modules` 등 큰 로컬 트리를 빌드 컨텍스트에서 빼는 deny-list. |
| `NOTICE` | CUDA EULA와 cuDNN 배포 근거, 번들된 CCCL(Apache-2.0 with LLVM exceptions)과 CUTLASS/CuTe(BSD-3-Clause) 헤더. |
| `README.md`, `docs/installation.md` | 이미지, 환경 변수, 볼륨, health 동작 설명. |
| `docs/benchmark_results/docker-cuda-smoke-gb10-2026-11-29.md` | GB10 smoke 기록. |

이미지 환경 변수(두 타깃 공통): `HOME=/cache`, `LLAMA_ARG_HOST=0.0.0.0`, `LLAMA_ARG_PORT=8080`, `MLXCEL_MODELS_DIR=/models`, `MLXCEL_CACHE_DIR=/cache/mlxcel`, `MLXCEL_CACHE_TRUSTED_ROOT=/cache`.

## 3. 기술적 선택과 그 이유

- **NVIDIA 파일은 NGC 이미지가 아니라 apt 저장소에서.** 이렇게 하면 runtime 이미지가 NGC 컨테이너 라이선스가 아니라 CUDA EULA의 재배포 조건 안에 머문다. 가져온 패키지 버전은 `/opt/mlxcel/share/cuda-packages.txt`에 기록된다. debug 이미지는 반대 경로를 택한다. NGC 이미지 전체이므로 그 라이선스가 허용한다.
- **헤더 목록은 하나.** runtime은 별도 목록을 두지 않고 `scripts/ci/nvrtc_header_allowlist.txt`를 그대로 복사하므로, 이미지와 CI 관문이 어긋날 수 없다.
- **두 바이너리를 한 이미지에.** 메인테이너 결정에 따라 이미지에 `mlxcel`과 `mlxcel-server`를 모두 넣는다. entrypoint는 서버이고, CLI는 `--entrypoint mlxcel`로 실행한다.
- **uid/gid 65532와 `HOME=/cache`.** 캐시 디렉터리를 trusted root 한 단계 아래(`/cache` 아래 `/cache/mlxcel`)에 두어, bind mount나 provisioner가 만든 `/cache` 루트는 신뢰하되 그 아래는 모두 소유자 검사를 받게 한다.
- **아키텍처별 다른 베이스.** amd64는 `GLIBC_2.43` 요구 때문에 Ubuntu 26.04를 쓰고, arm64는 릴리스 러너에 맞춰 24.04와 CUDA 13.0에 머문다.
- **`HEALTHCHECK` 없음.** `-m`을 주면 리스너는 로드와 warmup이 끝난 뒤에만 bind하므로, 서버가 200을 돌려줄 때까지 probe는 connection refused를 받는다. 문서 표현을 바로잡았고 서버는 바꾸지 않았다.

## 4. 검증

PR 본문과 `docs/benchmark_results/docker-cuda-smoke-gb10-2026-11-29.md` 기준. 모두 GB10, arm64 runtime 이미지, `main` `15e63955`(#3508, #3509, #3540)의 로컬 빌드 바이너리, GPU 실행은 `gpu-lock` 아래에서 수행.

- strace 아래 cold-cache `mlxcel generate`: exit 0, PTX 파일 0~12개. toolkit 헤더 11개를 열었고 모두 allow-list에 있었으며, toolkit과 번들 include 루트 밖의 헤더는 열지 않았다.
- 65532로 서버 smoke: named volume, trusted root를 설정한 `root:root 0777` bind, trusted root를 해제한 `65532:65532 2775` bind. 모든 경우 chat completion이 텍스트를 돌려주었고, `docker stop`은 1초 안에 exit 0으로 끝났으며, 두 번째 시작은 아무것도 컴파일하지 않고 캐시를 그대로 두었다. CLI `generate`는 동작했고 `--entrypoint sh`는 의도대로 실패했다.
- v0.8.1 릴리스 바이너리로 `runtime`과 `debug`의 `--platform linux/amd64,linux/arm64` 통합 빌드(캐시 전용, 실행 안 함). amd64 runtime은 v0.9.0-beta.3(glibc 2.43 rootfs)으로도 빌드.
- `docker/copy-cuda-headers_test.sh`가 CI에서 통과.
- GPU 실행은 리뷰 커밋 `3ab35c1f`(Ubuntu 라이브러리 copyright 파일, 빌드 단계 강화) 이전 이미지로 했다. 그 이후 버전은 다시 빌드만 하고 실행하지 않았다.

실행하지 않은 것: amd64 컨테이너와 x86_64 GPU(allow-list 헤더에 대한 NVRTC 13.5 포함), 런타임에서의 릴리스 바이너리(당시 #3508, #3509, #3540을 모두 포함한 릴리스가 없었음), 두 debug 이미지의 실행, 컨테이너 안에서의 모델 다운로드, Qwen3가 쓰지 않는 커널.

## 5. 남은 항목과 위험

- **`/cache`를 통한 HuggingFace 캐시 대체.** `HOME=/cache`이므로 `-m <owner>/<name>`은 `/models` 저장소보다 먼저, 소유자 검사 없이 `/cache/.cache/huggingface/hub`를 읽는다(`src/downloader/store.rs`, `hf_cache_snapshot`, resolver 단계 2b가 2c보다 앞섬). `/cache`에 쓸 수 있는 누구든 `/models`의 모델 대신 로드될 snapshot을 심을 수 있다(weights, config, tokenizer, chat template. 코드 실행은 확인되지 않음). 보안 리뷰는 이를 HIGH로 분류했다. 이 PR은 `docs/installation.md`를 고쳐 `0777` 대신 65532 소유 `0700` bind 또는 `2775` private group을 권장하게 했다. 이후 작성된 `docs/docker.md`(#3554)에도 같은 경고가 있다. Helm chart(#3549)는 `HF_HOME`과 `HF_HUB_CACHE`를 `/models/.huggingface` 아래로 지정해 이 경로를 피한다. resolver의 코드 수정은 후속 이슈에서 추적한다.
- **라이선스 근거.** `NOTICE`에 적은 CUDA EULA(Attachment A, 1.1.2), cuDNN supplement, NGC 컨테이너 라이선스(1.c, 4.c, 7) 해석은 작성자의 해석이며, 소유자 검토를 요청했고 법률 자문이 아니다.
- **입력의 진본성.** 릴리스 zip과 chisel tarball은 같은 릴리스의 checksum으로 검사한다(무결성일 뿐 진본성은 아님). 베이스 이미지는 digest가 아니라 tag로 고정되고, NVIDIA 패키지 중 버전이 고정된 것은 cuDNN뿐이어서 `runtime`과 `debug`의 CUDA patch 수준이 다를 수 있다.
- **runtime 이미지에 `NVIDIA_REQUIRE_CUDA` 없음.** CUDA 13.5에 비해 오래된 드라이버는 컨테이너 시작 시점이 아니라 첫 CUDA 호출에서 실패한다.
- **크기.** arm64 runtime 이미지는 2.82 GB이며, 대부분 cuDNN 하위 라이브러리를 모두 유지한 탓이다.
- **기본적으로 인증 없는 서버.** 이미지는 API key를 설정하지 않고 컨테이너 안에서 `0.0.0.0`으로 listen한다. 문서 예시는 포트를 `127.0.0.1`에만 publish하고, 더 넓게 노출할 때는 `LLAMA_API_KEY` / `--api-key-file`을 안내한다.

## 6. 학습 포인트

- 벤더 스택의 경량 이미지는 크기 문제이기 전에 라이선스 문제다. 벤더의 컨테이너 이미지에서 복사하지 않고 패키지 저장소에서 가져오는 것만으로 적용되는 라이선스가 달라졌다.
- CI allow-list를 이미지의 복사 목록으로 재사용하고 여분의 파일이 있으면 빌드를 실패시키면, 이미지와 관문이 하나의 기준을 공유한다.
- cold-cache 실행을 `strace`로 관찰하면 런타임 JIT가 실제로 어떤 헤더를 여는지 직접 증명할 수 있다.
- `HOME`을 쓰기 가능한 볼륨으로 지정하면 `$HOME`을 읽는 모든 도구(여기서는 HuggingFace 캐시 조회)가 함께 들어오며, 그 읽기도 볼륨의 원래 용도와 같은 신뢰 분석이 필요하다.
