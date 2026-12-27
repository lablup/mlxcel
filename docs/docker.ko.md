# Docker에서 mlxcel 실행하기

[English](docker.md) | [Kubernetes](kubernetes.ko.md) | [설치](installation.md)

릴리스 워크플로는 `mlxcel`과 `mlxcel-server`를 담은 CUDA 13 컨테이너 이미지를 `ghcr.io/lablup/mlxcel`에 게시하는데 `linux/amd64`와 `linux/arm64`를 하나의 매니페스트 리스트로 묶습니다. NVIDIA GPU가 있어야 하며 CPU, Apple Silicon, ROCm용 이미지는 없습니다. 이미지는 [`docker/Dockerfile.cuda`](../docker/Dockerfile.cuda)로 빌드하고 같은 태그의 GitHub 릴리스 바이너리를 빌드 시점에 내려받아 `.sha256`과 대조한 뒤 넣습니다.

## 이미지 태그

| 태그 | 내용 | 갱신 시점 |
|---|---|---|
| `vX.Y.Z-cuda13` | 릴리스 `vX.Y.Z`의 runtime 이미지 (`vX.Y.Z-rc.1-cuda13` 같은 프리릴리스 포함) | 바뀌지 않음 |
| `vX.Y.Z-cuda13-debug` | 같은 릴리스의 debug 이미지 | 바뀌지 않음 |
| `vX.Y-cuda13`, `vX.Y-cuda13-debug` | 해당 마이너 라인의 최신 안정 `vX.Y.Z` | 그 라인에서 가장 새로운 안정 정식 릴리스가 나올 때마다 |
| `latest-cuda13`, `latest-cuda13-debug` | 최신 안정 정식 릴리스 | 전체에서 가장 새로운 안정 정식 릴리스가 나올 때마다 |

릴리스의 Linux CUDA 빌드 두 개가 모두 성공해야 이미지가 만들어지고 프리릴리스(`-suffix`가 붙은 모든 태그)와 수동 워크플로 실행에는 버전 태그만 붙습니다. 이미지는 태그 트리에 `docker/Dockerfile.cuda`와 게시 스크립트가 있는 릴리스에만 만들어지므로 `v0.9.0-beta.3`까지의 태그에는 이미지가 없고 첫 이미지는 `v0.9.0`과 함께 게시됩니다. 이동 태그는 조건에 맞는 릴리스가 나올 때마다 다른 이미지를 가리키므로 운영 환경에서는 버전 태그(또는 다이제스트)를 고정해서 쓰세요.

각 이미지에는 BuildKit SBOM과 provenance 증명, GitHub 빌드 provenance 증명이 붙어 있습니다.

```bash
gh attestation verify oci://ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13 --repo lablup/mlxcel
```

GitHub는 컨테이너 패키지를 처음 푸시할 때 비공개로 만들고 메인테이너가 패키지 설정에서 한 번 공개로 바꿉니다. 릴리스 페이지에 있는 태그인데 `docker pull`이 `denied`나 `unauthorized`를 돌려준다면 패키지가 아직 비공개 상태입니다. 이 경우 문제를 알리거나, 패키지를 볼 수 있고 `read:packages` 권한이 있는 토큰으로 `docker login ghcr.io`를 하세요.

## 변형

- `runtime`(기본 태그)은 셸, 패키지 관리자, HTTP 클라이언트가 없는 chisel 기반 Ubuntu 루트 파일시스템입니다. `/opt/mlxcel/{bin,include,lib,share}`와 바이너리가 로드하는 공유 라이브러리가 들어 있고 `/usr/local/cuda/include`에는 커널 JIT가 읽는 CUDA 헤더, 곧 [`scripts/ci/nvrtc_header_allowlist.txt`](../scripts/ci/nvrtc_header_allowlist.txt)에 적힌 헤더만 있습니다. `/opt/mlxcel/share`에는 `LICENSE`, `NOTICE`, `cuda-packages.txt`(NVIDIA 패키지 버전 목록), OpenBLAS `copyright` 파일이 있습니다.
- `debug`(`-debug` 태그)는 NVIDIA의 `nvidia/cuda` `cudnn-devel` 이미지에 같은 바이너리, 사용자, 환경 변수, 엔트리포인트를 얹고 셸과 전체 CUDA 툴킷을 포함한 이미지입니다. 서비스용이 아니라 문제를 살펴볼 때 씁니다.

각 플랫폼의 베이스는 그 플랫폼으로 배포된 모든 릴리스를 실행할 수 있는 버전입니다.

| 플랫폼 | Ubuntu | CUDA |
|---|---|---|
| `linux/arm64` | 24.04 | 13.0 |
| `linux/amd64` | 26.04 | 13.5 (v0.10.0-rc.1까지의 x86_64 바이너리는 glibc 2.43을 요구할 수 있고 그 뒤 릴리스는 2.39를 요구) |

## 호스트 요구 사항

- NVIDIA GPU와, 이미지의 CUDA 마이너 버전(arm64는 13.0, amd64는 13.5)을 지원하는 NVIDIA 드라이버가 필요합니다. CUDA 릴리스별 최소 드라이버 버전은 NVIDIA의 [CUDA 호환성 가이드](https://docs.nvidia.com/deploy/cuda-compatibility/)에 나와 있습니다. 검증에 쓴 호스트는 드라이버 580.178.04(호스트 CUDA 13.0)를 쓰는 GB10이었습니다.
- `docker run --gpus all`이 동작하도록 Docker용으로 설정한 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)이 필요합니다(`sudo nvidia-ctk runtime configure --runtime=docker` 후 Docker 재시작). 검증 호스트의 툴킷은 1.20.1이었습니다. 드라이버 라이브러리(`libcuda.so.1` 등)는 툴킷이 컨테이너에 넣어 주고 이미지는 `NVIDIA_VISIBLE_DEVICES=all`과 `NVIDIA_DRIVER_CAPABILITIES=compute,utility`를 설정합니다.
- GPU 아키텍처가 릴리스 바이너리의 빌드 대상에 들어 있어야 합니다. [CUDA architecture selection](installation.md#cuda-architecture-selection)을 보세요.

## 빠른 시작

```bash
# 루프백에서 서버 실행. 첫 시작 때 모델을 /models 볼륨에 내려받습니다.
docker run -d --name mlxcel --gpus all -p 127.0.0.1:8080:8080 --stop-timeout 45 \
  -v mlxcel-models:/models -v mlxcel-cache:/cache \
  ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13 -m mlx-community/gemma-4-E2B-it-qat-4bit

curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'

# 같은 이미지로 CLI 실행.
docker run --rm --gpus all -v mlxcel-models:/models -v mlxcel-cache:/cache \
  --entrypoint mlxcel ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13 \
  generate -m mlx-community/gemma-4-E2B-it-qat-4bit -p Hello -n 20
```

엔트리포인트가 `mlxcel-server`라서 이미지 이름 뒤의 인자는 서버 플래그로 들어가고 `--entrypoint mlxcel`을 주면 CLI가 실행됩니다. 플래그와 `LLAMA_ARG_*` 변수는 `llama-server`를 따르며 [server features](server-features.md)와 [environment variables](environment-variables.md)에 정리되어 있습니다.

Helm 차트처럼 모델을 한 번 받아 두고 네트워크 없이 시작하려면 이렇게 합니다.

```bash
docker run --rm --gpus all -v mlxcel-models:/models -v mlxcel-cache:/cache \
  ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13 download mlx-community/gemma-4-E2B-it-qat-4bit --models-dir /models
docker run -d --name mlxcel --gpus all -p 127.0.0.1:8080:8080 --stop-timeout 45 \
  -v mlxcel-models:/models -v mlxcel-cache:/cache \
  ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13 -m mlx-community/gemma-4-E2B-it-qat-4bit --offline
```

## 환경 변수

이미지가 설정하는 값은 다음과 같습니다.

| 변수 | 값 | 용도 |
|---|---|---|
| `LLAMA_ARG_HOST` | `0.0.0.0` | 컨테이너 안의 모든 인터페이스에서 수신 |
| `LLAMA_ARG_PORT` | `8080` | 수신 포트 |
| `MLXCEL_MODELS_DIR` | `/models` | 모델 저장소 루트. 스냅샷은 `/models/<owner>/<name>`에 저장 |
| `MLXCEL_CACHE_DIR` | `/cache/mlxcel` | CUDA 커널 캐시를 포함한 mlxcel 디스크 캐시의 루트 |
| `MLXCEL_CACHE_TRUSTED_ROOT` | `/cache` | 커널 캐시의 신뢰 루트(아래 설명) |
| `HOME` | `/cache` | 이미지에 쓰기 가능한 홈 디렉터리가 따로 없음 |
| `CUDA_HOME` | `/usr/local/cuda` | JIT가 CUDA 헤더를 찾는 위치 |

어느 값이든 `-e`로 바꿀 수 있습니다. `MLXCEL_SHUTDOWN_TIMEOUT`, `LLAMA_API_KEY` 같은 서버 변수도 평소처럼 읽습니다.

## 사용자, 셸, 파일시스템

컨테이너는 uid와 gid 65532(이미지의 `/etc/passwd`와 `/etc/group`에 있는 `mlxcel` 계정)로 실행됩니다. runtime 이미지에는 셸이 없어서 `docker exec mlxcel sh`는 실패하고 `docker run --entrypoint sh`는 종료 코드 127로 끝납니다. 셸이 필요하면 `-debug` 태그를 쓰되, 전체 CUDA 툴킷 위에 만든 별개의 이미지라는 점을 감안하세요.

서버가 쓰는 위치는 `/models`, `/cache`, `/tmp`뿐입니다. Helm 차트는 루트 파일시스템을 읽기 전용으로 두고 `/tmp`에 `emptyDir`를 붙여 실행하는데 Docker에서 같은 구성은 `--read-only --tmpfs /tmp`이고 Docker로는 아직 실행해 보지 않았습니다.

## 볼륨과 커널 캐시

| 경로 | 내용 |
|---|---|
| `/models/<owner>/<name>` | 모델 스냅샷(`MLXCEL_MODELS_DIR`) |
| `/cache` | `HOME`이자 커널 캐시의 신뢰 루트 |
| `/cache/mlxcel` | `MLXCEL_CACHE_DIR`. 서버가 `0700`으로 생성 |
| `/cache/mlxcel/cuda-ptx/<mlx-commit>/sm<cc>-nvrtc<ver>/` | 컴파일된 CUDA 커널 |

MLX는 일부 CUDA 커널을 처음 실행할 때 NVRTC로 컴파일하고 mlxcel이 그 결과를 디스크에 남기므로 컴파일 비용은 첫 시작에만 듭니다. GB10 스모크 테스트(부하가 걸린 호스트)에서 첫 시작은 5.6초 만에 준비 상태가 되어 시작 19.1초 뒤 첫 채팅 요청에 응답했고 두 번째 시작은 각각 2.1초와 2.6초였습니다. 컨테이너를 교체해도 이 차이를 유지하려면 `/cache`를 볼륨에 두세요.

커널 캐시에 쓸 수 있는 사람은 서버가 로드할 컴파일 코드를 넣어 둘 수 있습니다. 그래서 캐시는 다른 사용자가 쓸 수 있는 디렉터리를 거부하고 `mlxcel: CUDA kernel disk cache disabled: <directory> <reason>` 한 줄을 출력한 뒤 매 실행마다 모든 커널을 컴파일합니다. 두 번째 시작이 첫 시작만큼 느리다면 `docker logs`에서 이 줄을 찾아보세요. 볼륨을 쓸 수 있게 해 주는 규칙은 두 가지입니다.

- **신뢰 루트(이미지 기본값).** `MLXCEL_CACHE_TRUSTED_ROOT=/cache`이면 `/cache` 자신과 그 위 경로는 검사하지 않으므로 root 소유이거나 모두가 쓸 수 있는 볼륨 루트도 쓸 수 있습니다. 그 아래의 디렉터리는 모두 65532가 소유하고 다른 누구도 쓸 수 없는 실제 디렉터리여야 하고 캐시 항목은 65532가 소유하며 그룹과 기타 사용자의 쓰기 권한이 없는 일반 파일이어야 합니다.
- **개인 그룹.** `MLXCEL_CACHE_TRUSTED_ROOT`를 비워 두면(`-e MLXCEL_CACHE_TRUSTED_ROOT=`) 그룹이 쓸 수 있는 디렉터리라도 그 그룹이 프로세스 자신의 그룹이고 다른 계정과 공유하지 않는다는 것이 증명될 때 받아들입니다. 이미지의 `/etc/passwd`, `/etc/group`, files 전용 `/etc/nsswitch.conf`가 gid 65532에 대해 이를 증명합니다.

`/cache`에 쓸 수 있는 마운트는 다음과 같습니다.

| `/cache` 마운트 | 커널 캐시 | 비고 |
|---|---|---|
| 이름 있는 볼륨(`-v mlxcel-cache:/cache`) | 유지 | Docker가 이미지의 `/cache`(65532, `0700`)를 복사합니다. 측정함. |
| 65532 소유, 모드 `0700` 바인드 마운트(`sudo install -d -o 65532 -g 65532 -m 0700 /srv/mlxcel-cache`) | 유지 | 가장 안전한 바인드 마운트입니다. |
| `65532:65532` 소유, 모드 `2775` 바인드 마운트 | 유지 | 신뢰 루트를 비워도 개인 그룹 규칙으로 동작합니다. 측정함. 호스트에서 gid 65532에 속한 계정은 `/cache`에 쓸 수 있으므로 모델 리졸버는 그곳의 HuggingFace 캐시를 쓰지 않습니다(아래 참고). |
| `root:root`, 모드 `0777` 바인드 마운트 | 유지 | 측정했지만 다른 사용자가 있는 호스트에서는 피하세요. 모델 리졸버는 그곳의 HuggingFace 캐시를 쓰지 않습니다(아래 참고). |

신뢰 루트를 쓰면 포기하는 것도 있습니다. `/cache`에 쓸 수 있는 다른 uid는 캐시를 지우거나 이름을 바꾸거나 자기 디렉터리나 심볼릭 링크로 바꿔치기할 수 있는데 그 결과는 캐시가 꺼지거나 비는 것이고 그 uid가 소유한 파일이 로드되지는 않습니다. 다만 서버가 커널을 처음 컴파일하거나 로드하기 전에, `/cache` 바로 아래에 있는 65532 소유의 다른 디렉터리를 캐시 자리로 옮겨 놓을 수 있고 그 안에 캐시 항목 이름을 가진 파일이 있으면 로드됩니다. 이미지가 `/cache` 자체가 아니라 한 단계 아래(`/cache/mlxcel`)에 캐시를 두는 이유입니다. uid 65532로 실행되는 다른 컨테이너(distroless 이미지의 기본 uid이기도 합니다)에 캐시 볼륨을 마운트하지 마세요. 그런 컨테이너는 루트 아래의 모든 소유자 검사를 통과합니다. 전체 규칙은 [`MLXCEL_CACHE_TRUSTED_ROOT`](environment-variables.md) 항목과 [Prebuilt CUDA artifact: runtime requirements](installation.md#prebuilt-cuda-artifact-runtime-requirements)에 있습니다.

### `/cache` 아래의 HuggingFace 캐시

`HOME`이 `/cache`이므로 기본 HuggingFace 캐시는 `/cache/.cache/huggingface/hub`이고 모델 리졸버는 `/models` 저장소보다 먼저 이곳을 찾습니다. 리졸버는 다른 계정이 스냅샷을 쓰거나 조회를 다른 스냅샷으로 돌릴 수 없을 때만 그 스냅샷을 재사용합니다. 다음 항목은 모두 서버 uid(65532)나 root 소유이고 그룹과 다른 사용자가 쓸 수 없어야 합니다: hub 디렉터리, 스냅샷과 그 스냅샷을 고르는 `refs/` 파일까지 거치는 모든 디렉터리(sticky 디렉터리 예외 없음), 그 ref 파일, 스냅샷 안의 모든 파일과 하위 디렉터리, 그리고 스냅샷 심볼릭 링크가 가리키는 파일(보통 `blobs/` 안)과 그 디렉터리. 이 디렉터리들의 상위 디렉터리도 `/`까지 같은 규칙을 통과해야 하며, 여기서만 `/tmp`처럼 root 소유의 sticky 디렉터리를 허용합니다. `2775`나 `0777` 마운트에서는 다른 계정이 스냅샷을 넣어 두었을 수 있으므로 리졸버는 그 스냅샷을 건너뛰고 문제의 경로와 해결 방법(저장소 항목에 쓰기 권한이 있으면 저장소에 `chmod -R go-w`, 다른 계정 소유이면 `chown`)을 밝히는 경고를 출력한 뒤 `/models`에서 모델을 찾습니다(없으면 그곳에 내려받습니다). 그룹 예외는 없고 `MLXCEL_CACHE_TRUSTED_ROOT`도 이 검사를 넓히지 않습니다. 모델 다운로드는 HuggingFace 캐시가 아니라 `/models/<owner>/<name>`에 저장됩니다. mlxcel이 저장소 id로 이 캐시에서 읽는 파일은 starmie 시기 moondream2 체크포인트용 `moondream/starmie-v1` 토크나이저 하나뿐이며, 항상 `$HOME/.cache/huggingface/hub`를 쓰고(`HF_HOME`은 무시합니다) 같은 검사를 거칩니다. 검사를 통과하지 못한 캐시 사본은 로드할 때마다 개인 임시 디렉터리로 다시 내려받습니다. HuggingFace 캐시를 `/cache` 밖에 두려면 Helm 차트처럼 모델 볼륨을 가리키게 하세요.

```bash
docker run ... -e HF_HOME=/models/.huggingface -e HF_HUB_CACHE=/models/.huggingface/hub ...
```

## 헬스 체크

`-m`을 주면 서버는 모델 로드와 워밍업이 끝난 뒤에야 포트를 바인드하므로 `GET /health`는 처음에 연결이 거부되다가 200을 돌려줍니다. 503(`Loading model`)은 리스너가 연결을 받고 있는데 로드된 모델이 없을 때만 나오고 일반적인 `-m` 시작에서는 이 상태가 생기지 않습니다. 라우터 모드에서는 라우터가 수신을 시작하자마자 `/health`가 200을 돌려줍니다. `/health`와 `/v1/health`에는 API 키가 필요 없습니다.

이미지에는 `HEALTHCHECK`를 실행할 셸이나 HTTP 클라이언트가 없어서 `HEALTHCHECK`를 선언하지 않습니다. 호스트에서 `curl -fsS http://127.0.0.1:8080/health`를 실행하거나, 오케스트레이터의 HTTP 프로브나 사이드카로 바깥에서 확인하세요.

## 정상 종료

`docker stop`은 SIGTERM을 보냅니다. 서버는 새 연결을 받지 않고 진행 중인 응답(스트림 포함)이 끝나기를 최대 `--shutdown-timeout`초(`MLXCEL_SHUTDOWN_TIMEOUT`, 기본 30) 동안 기다린 뒤 남은 연결을 끊고 모델 워커를 언로드한 다음 종료 코드 0으로 끝납니다. 드레인 도중 SIGTERM이나 SIGINT가 한 번 더 오면 드레인 없이 종료 코드 1로 끝납니다.

Docker 자체의 정지 타임아웃은 기본 10초라서 그 뒤에는 드레인 도중에 SIGKILL을 보냅니다. 드레인과 워커 정리에 필요한 시간을 주려면 예시처럼 `docker run --stop-timeout 45`를 쓰거나 `docker stop -t 45 mlxcel`을 쓰세요. GB10 스모크 테스트에서 유휴 서버는 1초 안에 종료 코드 0으로 멈췄습니다.

## API 키와 외부 노출

서버에는 기본 API 키가 없고 이미지는 컨테이너 안에서 `0.0.0.0`으로 수신하므로 예시는 포트를 루프백에만 게시합니다(`-p 127.0.0.1:8080:8080`). 다른 인터페이스에 게시하기 전에 키를 설정하세요. 키를 켜면 `/`, `/health`, `/v1/health`만 공개됩니다(`--webui`로 실행하면 정적 `/webui` 파일도 공개).

```bash
# 파일로 키 전달(`docker inspect`에 값이 드러나지 않음).
docker run -d --gpus all -p 8080:8080 --stop-timeout 45 \
  -v mlxcel-models:/models -v mlxcel-cache:/cache \
  -v /srv/mlxcel/api-key:/run/secrets/api-key:ro \
  ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13 -m mlx-community/gemma-4-E2B-it-qat-4bit --api-key-file /run/secrets/api-key

curl http://HOST:8080/v1/models -H "Authorization: Bearer $(cat /srv/mlxcel/api-key)"
```

`-e LLAMA_API_KEY=...`도 동작하지만 그러면 `docker inspect`를 실행할 수 있는 누구나 값을 볼 수 있습니다. 키 파일은 uid 65532가 읽을 수 있어야 합니다.

## 메트릭

`--metrics`를 주면 `GET /metrics`에서 Prometheus 메트릭을 제공합니다. API 키를 설정했다면 이 경로에도 키가 필요합니다.

```bash
curl http://127.0.0.1:8080/metrics -H "Authorization: Bearer $KEY"
```

## 라우터 모드

`-m` 없이 `--models-dir`을 주면 멀티 모델 라우터가 시작되고 그 디렉터리 아래의 체크포인트를 찾아 최대 `--models-max`개까지 로드해 둡니다.

```bash
docker run -d --name mlxcel-router --gpus all -p 127.0.0.1:8080:8080 --stop-timeout 180 \
  -v mlxcel-models:/models -v mlxcel-cache:/cache \
  ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13 --models-dir /models --models-max 2
```

요청은 JSON `model` 필드로 모델을 고릅니다. 라우터는 요청에 따라 모델을 내려받거나(`POST /models`) 지울(`DELETE /models`) 수도 있으니 외부에 노출하기 전에 API 키를 설정하세요. 종료할 때 라우터는 드레인 뒤 고정된 150초 한도 안에서 모델을 언로드하므로 정지 타임아웃을 더 길게 잡았습니다. [Multi-model router mode](server-features.md#multi-model-router-mode)를 참고하세요.

## 이미지 직접 빌드

```bash
docker buildx build -f docker/Dockerfile.cuda --platform linux/arm64 \
  --build-arg MLXCEL_VERSION=vX.Y.Z --target runtime -t mlxcel:cuda13 --load .
```

- `--target runtime`(기본값) 또는 `--target debug`.
- `MLXCEL_VERSION`은 `mlxcel-linux-*-cuda13` zip을 내려받을 GitHub 릴리스를 가리키며 zip은 `.sha256`과 대조합니다. `--build-arg MLXCEL_SOURCE=local --build-context mlxcel-dist=<dir>`을 주면 두 zip과 `.sha256` 파일을 `<dir>`에서 가져옵니다.
- `ARM64_UBUNTU_VERSION`, `ARM64_CUDA_VERSION`, `AMD64_UBUNTU_VERSION`, `AMD64_CUDA_VERSION`으로 베이스를 고릅니다. CUDA 버전의 패치 수준은 `debug` 베이스 이미지만 고정하고 `runtime`은 그 CUDA 마이너의 최신 패키지와 `CUDNN_VERSION`의 cuDNN 버전을 씁니다. `CHISEL_VERSION`과 `MLXCEL_RELEASE_URL`도 빌드 인자입니다.
- 바이너리가 고른 Ubuntu 릴리스보다 새로운 glibc나 libstdc++를 요구하면 빌드가 해당 심볼 버전을 알리며 멈추고 허용 목록 밖의 헤더가 `/usr/local/cuda/include`에 들어가도 실패합니다.
- 모든 `RUN`은 빌드 플랫폼에서 실행되므로 다른 아키텍처를 빌드할 때 QEMU가 필요 없습니다.

## 라이선스

runtime 이미지에는 NVIDIA CUDA 리포지토리(apt)에서 가져온 CUDA와 cuDNN 라이브러리, 커널 JIT가 읽는 CUDA 헤더가 들어 있으며 이들은 CUDA EULA와 cuDNN 라이선스에 따라 배포됩니다. debug 이미지는 NVIDIA의 `cudnn-devel` 이미지에 mlxcel을 더한 것입니다. 이 구성 요소들은 mlxcel의 Apache-2.0 라이선스 대상이 아니며 자세한 내용은 [`NOTICE`](../NOTICE)에 있습니다.

## 검증한 범위

[GB10 스모크 테스트](benchmark_results/docker-cuda-smoke-gb10-2026-11-29.md)에서는 로컬 `main` 바이너리로 빌드한 `linux/arm64` runtime 이미지가 셸 없이 65532로 `mlx-community/Qwen3-4B-4bit`(바인드 마운트)를 서비스했습니다. 이때 허용 목록에 있는 CUDA 헤더만 읽었고 이름 있는 볼륨, `0777` 바인드 마운트, 신뢰 루트를 비운 `2775` 바인드 마운트 모두에서 시작 간 커널 캐시가 유지됐으며 `docker stop`에 드레인 후 종료 코드 0으로 끝났습니다.

검증하지 않은 항목:

- 릴리스 바이너리로 빌드했거나 GHCR에서 받은 이미지. 아직 이미지를 게시한 릴리스가 없습니다.
- `linux/amd64` 컨테이너 실행, x86_64 GPU, 허용 목록 헤더만으로 돌린 NVRTC 13.5. amd64 이미지는 빌드만 했습니다.
- debug 이미지 실행.
- 컨테이너 안에서의 모델 다운로드(스모크 테스트는 체크포인트를 바인드 마운트했습니다)와 그 뒤의 `--offline` 시작.
- 컨테이너 안에서의 `/health` 503, `--read-only --tmpfs /tmp`, `--api-key-file`, `--metrics`, 라우터 모드. 모두 [server features](server-features.md)에 적힌 서버의 일반 동작이지만 이미지 안에서 돌려 보지는 않았습니다.
- Qwen3-4B-4bit가 쓰지 않는 커널.
