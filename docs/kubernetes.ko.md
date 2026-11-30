# Kubernetes에서 mlxcel 실행하기

[English](kubernetes.md) | [Docker](docker.ko.md) | [설치](installation.md)

`oci://ghcr.io/lablup/charts/mlxcel`의 Helm 차트는 [CUDA 컨테이너 이미지](docker.ko.md)로 Kubernetes GPU 노드에서 `mlxcel-server`를 실행합니다. 레플리카 하나짜리 Deployment가 GPU 하나를 쓰는 파드 하나를 실행하고 ClusterIP Service 뒤의 8080 포트로 OpenAI 및 llama-server 호환 API를 제공하는 구성입니다. 이 문서는 설치와 운영을 다루고 모든 값과 기본값은 차트의 [README](../charts/mlxcel/README.md)(`helm show readme oci://ghcr.io/lablup/charts/mlxcel --version X.Y.Z`)와 [`values.yaml`](../charts/mlxcel/values.yaml)에 있습니다.

## 차트 버전

차트 버전은 mlxcel 릴리스와 함께 움직입니다. 릴리스 워크플로는 `version`과 `appVersion`을 모두 앞의 `v`를 뗀 릴리스 버전으로 설정해 차트를 패키징하고 그 릴리스의 이미지가 게시된 뒤에 푸시합니다. 그래서 차트의 기본 이미지 `ghcr.io/lablup/mlxcel:v<appVersion>-cuda13`은 게시된 모든 차트에 대해 실제로 존재합니다. 차트만 고친 내용은 다음 릴리스에 함께 나갑니다. 차트는 이미지를 게시한 릴리스에만 만들어지므로 첫 차트는 `v0.9.0-beta.3` 다음 릴리스입니다.

| 릴리스 태그 | 차트 버전 | 기본 이미지 |
|---|---|---|
| `vX.Y.Z` | `X.Y.Z` | `ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13` |
| `vX.Y.Z-rc.1` | `X.Y.Z-rc.1` | `ghcr.io/lablup/mlxcel:vX.Y.Z-rc.1-cuda13` |

```bash
helm show chart oci://ghcr.io/lablup/charts/mlxcel --version X.Y.Z
gh attestation verify oci://ghcr.io/lablup/charts/mlxcel:X.Y.Z --repo lablup/mlxcel
```

Helm은 프리릴리스 버전을 개발 버전으로 취급합니다. `--version` 없이 실행한 `helm install`, `helm pull`, `helm show`는 프리릴리스를 건너뛰고 최신 안정 차트를 고르며 프리릴리스만 게시된 동안에는 `Could not locate a version matching provided version string`으로 실패합니다. 정확한 `--version X.Y.Z-rc.1`을 주거나, 최신 프리릴리스를 받으려면 `--devel`을 주세요. 자동화에서는 항상 `--version`을 지정하는 편이 안전합니다. 차트는 이미지를 게시한 모든 태그에 대해 게시되는데 안정 버전처럼 보이는 태그로 돌린 수동 워크플로 실행이나 프리릴리스에서 승격되지 않은 릴리스도 여기에 들어가고 이 둘은 `latest-cuda13`을 움직이지 않습니다. Helm은 여전히 가장 높은 안정 semver를 고르므로 `--version` 없는 `helm install`이 이미지 태그 기준으로는 최신이 아닌 차트를 고를 수 있습니다.

GitHub는 `charts/mlxcel` 패키지를 처음 푸시할 때 비공개로 만들고 메인테이너가 이미지와 마찬가지로 패키지 설정에서 한 번 공개로 바꿉니다. 비공개인 동안에는 `helm pull`이 `denied`나 `unauthorized`를 돌려주므로 문제를 알리거나, 패키지를 볼 수 있고 `read:packages` 권한이 있는 토큰으로 `helm registry login ghcr.io`를 하세요. 이미지 패키지가 비공개이면 나중에 파드에서 `ImagePullBackOff`로 나타납니다.

소스 체크아웃의 차트(`charts/mlxcel`)에는 마지막 릴리스 준비 때의 버전이 들어 있어서 게시된 이미지와 맞지 않을 수 있습니다. 체크아웃에서 설치하는 것은 차트 개발용이며 이때는 `image.tag`(또는 `image.digest`)를 실제로 있는 이미지로 지정하세요.

## 사전 요구 사항

- Kubernetes 1.25 이상(차트의 `kubeVersion`).
- OCI 레지스트리를 쓰려면 Helm 3.8 이상.
- NVIDIA 드라이버, NVIDIA container toolkit, [NVIDIA device plugin](https://github.com/NVIDIA/k8s-device-plugin)이 설치되어 `nvidia.com/gpu`를 할당 가능한 자원으로 보고하는 GPU 노드. NVIDIA GPU Operator를 쓰면 셋을 함께 설치합니다. 드라이버는 이미지의 CUDA 마이너 버전(arm64는 13.0, amd64는 13.5)을 지원해야 하며 [호스트 요구 사항](docker.ko.md#호스트-요구-사항)을 참고하세요.
- NVIDIA 런타임이 노드의 기본 컨테이너 런타임이 아니라면 그 런타임용 RuntimeClass(보통 `nvidia`)를 만들고 `runtimeClassName`에 지정합니다.
- 기본값이 만드는 50Gi 모델 볼륨을 위한 기본 StorageClass, 또는 `models.persistence.storageClass`.

## 설치

```bash
kubectl create secret generic mlxcel-api-key --from-literal=api-key="$(openssl rand -hex 24)"
helm install llm oci://ghcr.io/lablup/charts/mlxcel --version X.Y.Z \
  --set apiKey.existingSecret=mlxcel-api-key \
  --set cache.persistence.size=2Gi
kubectl logs -f deploy/llm-mlxcel -c download
kubectl rollout status deploy/llm-mlxcel --timeout 30m

kubectl port-forward svc/llm-mlxcel 8080:8080
curl http://127.0.0.1:8080/health
KEY=$(kubectl get secret mlxcel-api-key -o jsonpath='{.data.api-key}' | base64 -d)
curl http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

기본값은 `nvidia.com/gpu` 하나로 `mlx-community/Qwen3-4B-4bit`를 서비스합니다. 리소스 이름은 `<release>-mlxcel`(위 예시에서는 `llm-mlxcel`)입니다. `--set` 몇 개를 넘어가면 설정을 values 파일로 관리하세요.

```yaml
# values-prod.yaml
model:
  name: mlx-community/Qwen3-4B-4bit
  source: hf
apiKey:
  existingSecret: mlxcel-api-key
cache:
  persistence:
    size: 2Gi
runtimeClassName: nvidia
nodeSelector:
  nvidia.com/gpu.present: "true"
```

```bash
helm upgrade --install llm oci://ghcr.io/lablup/charts/mlxcel --version X.Y.Z -f values-prod.yaml
```

위 `nodeSelector` 레이블은 NVIDIA GPU feature discovery가 붙이는 것이니 GPU 노드에 실제로 붙어 있는 레이블을 쓰고 노드에 taint가 있으면 `tolerations`도 추가하세요. 캐시 크기 2Gi는 예시일 뿐이며 모델별 커널 캐시 크기는 측정하지 않았습니다.

## 모델 소스

모드는 정확히 하나만 렌더링되고 그 밖의 조합이면 `helm install`이 고쳐야 할 값을 알려 주며 실패합니다.

| 모드 | 값 | 실행 내용 |
|---|---|---|
| 다운로드(기본값) | `model.name`, `model.source: hf`, 선택적으로 `model.revision`, `model.hfToken.existingSecret` | `download` initContainer가 `mlxcel-server download <name> --models-dir /models`를 실행해 이미 있는 파일은 건너뛰고 그다음 서버가 `--model <name> --offline`으로 시작합니다. |
| 미리 채운 볼륨 | `model.name`, `model.source: pvc`, 보통 `models.persistence.existingClaim` | 스냅샷이 `/models/<owner>/<name>`에 이미 있어야 하고 서버는 오프라인으로 시작하며 스냅샷이 없으면 오류로 종료합니다. |
| 라우터 | `router.enabled: true`, `router.modelsDir`, `router.modelsMax`, `model.name: ""` | `--models-dir`과 `--models-max`. [라우터 모드](#라우터-모드)를 보세요. |

`hf` 모드의 다운로드 단계는 이미 있는 파일을 건너뛰기 전에 파드가 시작할 때마다 HuggingFace API에 접속합니다. 그래서 HuggingFace 장애나 인터넷이 없는 클러스터에서는 재시작이 진행되지 않으니, 이것이 문제라면 볼륨을 채운 뒤 `model.source: pvc`로 바꾸세요. `model.revision`은 다운로드에만 전달되므로 이미 모델이 있는 볼륨에서 값을 바꿔도 새 리비전을 받지 않습니다.

다운로드 initContainer는 같은 이미지를 쓰고 그 바이너리가 NVIDIA 드라이버 라이브러리를 링크하므로 기본적으로 GPU를 포함한 서버의 `resources`를 그대로 받습니다. kubelet은 같은 장치를 서버 컨테이너에 다시 넘겨줍니다. `model.download.useServerResources: false`와 `model.download.resources`로 바꿀 수 있습니다.

## 스토리지와 커널 캐시

| 마운트 | 값 | 기본값 | 유지되는 범위 |
|---|---|---|---|
| `/models` | `models.persistence.*` | 50Gi PVC(`size: ""`이면 emptyDir) | 파드 교체 후에도 유지 |
| `/cache` | `cache.persistence.*`, `cache.emptyDir.sizeLimit` | emptyDir | 컨테이너 재시작까지만 |
| `/tmp` | `tmp.sizeLimit` | 1Gi emptyDir | 컨테이너 재시작까지만 |
| `/dev/shm` | `shm.sizeLimit` | 메모리 기반 8Gi emptyDir | 컨테이너 재시작까지만 |

`/cache`는 `HOME`이고 컴파일된 CUDA 커널 캐시를 `/cache/mlxcel`에 담습니다(`MLXCEL_CACHE_DIR`, `MLXCEL_CACHE_TRUSTED_ROOT=/cache`). 기본값인 emptyDir에서는 `Recreate` 업그레이드, 축출, 재스케줄 때마다 빈 캐시로 시작해 모든 커널을 다시 컴파일하므로 그만큼 시작이 길어집니다. 운영 환경에서는 `cache.persistence.size`(차트가 PVC를 만듭니다)나 `cache.persistence.existingClaim`을 설정하세요.

커널 캐시에 쓸 수 있는 사람은 서버가 로드할 컴파일 코드를 넣어 둘 수 있으므로 캐시는 다른 사용자가 쓸 수 있는 디렉터리를 거부합니다. 거부되어도 오류는 아니고 서버가 `mlxcel: CUDA kernel disk cache disabled: <directory> <reason>`을 출력한 뒤 시작할 때마다 모든 커널을 컴파일할 뿐입니다. `kubectl logs deploy/llm-mlxcel | grep 'disk cache'`로 확인할 수 있습니다. 차트는 root 단계 없이 캐시를 쓸 수 있게 다음과 같이 구성합니다.

- 다운로드 initContainer를 포함한 모든 컨테이너가 `fsGroup: 65532`와 함께 `65532:65532`로 실행되므로 init 단계의 `chown` 없이도 볼륨 루트에 쓸 수 있습니다. root 컨테이너는 없습니다.
- `/cache` 자체가 신뢰 루트라서 root 소유이거나 그룹 또는 모두가 쓸 수 있는 볼륨 루트도 받아들입니다. 그 아래는 서버가 `0700`으로 만들고 uid 65532 기준으로 소유자를 검사하며 캐시 항목은 65532가 소유하고 그룹과 기타 사용자의 쓰기 권한이 없어야 합니다.
- 기본값 `fsGroupChangePolicy: OnRootMismatch`는 그대로 두세요. `Always`이면 소유권 관리를 지원하는 볼륨에서 kubelet이 마운트할 때마다 모든 파일에 그룹 쓰기 권한을 다시 부여하고 캐시는 두 번째 파드부터 그룹이 쓸 수 있게 된 디렉터리와 항목을 거부합니다.

kind v0.33.0(Kubernetes v1.37)에서 `fsGroup: 65532`로 kubelet이 `/cache`에 적용한 결과는 [차트 검증 기록](benchmark_results/helm-chart-kind-2026-11-29.md)에 있습니다.

| 볼륨 | 정책 | 볼륨 루트 | 다음 파드의 캐시 디렉터리 | 다음 파드의 캐시 항목 |
|---|---|---|---|---|
| emptyDir | 둘 다 | `2777 root:65532` | (새 파드, 비어 있음) | (비어 있음) |
| kind `local-path` PVC(hostPath) | 둘 다 | `777 root:root` | `700`, 그대로 | `600`, 그대로 |
| `local` PV | `OnRootMismatch` | `2775 root:65532` | `2700`, 그대로 | `600`, 그대로 |
| `local` PV | `Always` | `2775 root:65532` | `2770` | `660` |

여기서 본 볼륨 루트는 모두 root 소유이고 그룹이나 모두가 쓸 수 있었는데 차트가 루트를 신뢰하고 캐시를 그 한 단계 아래에 두는 이유가 이것입니다. `Always` 행에서 예상되는 서버 반응(`disk cache disabled` 알림)은 소스 코드에서 도출한 것이고 실제로 관찰하지는 않았습니다.

신뢰 루트를 쓰면 포기하는 것과, 그에 따라 캐시 볼륨에 지켜야 할 점은 다음과 같습니다.

- 캐시 볼륨을 다른 워크로드에 마운트하지 마세요. 볼륨 루트에 쓸 수 있는 다른 uid는 캐시를 끄거나 비우는 데 그치지만 같은 uid로 실행되는 워크로드는 루트 아래의 모든 소유자 검사를 통과해 서버가 로드할 컴파일된 커널을 넣어 둘 수 있습니다. 65532는 distroless 이미지의 기본 uid이기도 합니다. 같은 이유로 직접 관리하지 않는 릴리스 사이에서 캐시 PVC를 재사용하지 마세요.
- 서버가 커널을 처음 컴파일하거나 로드하기 전이라면, 볼륨 루트에 쓸 수 있는 쪽이 `/cache` 바로 아래에 있는 65532 소유의 다른 디렉터리를 캐시 자리로 옮겨 놓을 수 있습니다. 차트가 `/cache` 바로 아래에 두는 것은 캐시 외에 없습니다.
- 신뢰 루트가 설정된 동안에는 루트 아래 모든 것이 그룹 쓰기 불가여야 하므로 그룹 공유(`fsGroup`, `runAsGroup`, `supplementalGroups`)로 캐시가 열리지는 않습니다. 그래도 이 값들은 파드 전용으로 두세요.

전체 규칙은 [`MLXCEL_CACHE_TRUSTED_ROOT`](environment-variables.md) 항목에 있습니다.

### HuggingFace 캐시

`HF_HOME`과 `HF_HUB_CACHE`는 모델 볼륨(`/models/.huggingface`)을 가리킵니다. 그렇지 않으면 `HOME=/cache` 때문에 모델 리졸버가 `/cache/.cache/huggingface/hub`의 HuggingFace 캐시 스냅샷을 `/models`보다 먼저 찾습니다. 리졸버는 다른 계정이 쓰거나 조회를 돌릴 수 있는 스냅샷을 거부하므로 그룹 쓰기가 가능한 캐시 볼륨에서는 그런 스냅샷을 경고와 함께 건너뛰며, HuggingFace 캐시를 모델 볼륨으로 옮기면 캐시 볼륨이 모델 해석에 아예 관여하지 않습니다. `download` initContainer는 모델을 HuggingFace 캐시가 아니라 `/models/<owner>/<name>`에 쓰므로 서버는 그곳에서 모델을 찾습니다. 차트는 `extraEnv`로 이 두 변수를 설정하려는 시도를 거부합니다.

## GPU 스케줄링

`resources` 기본값은 `limits: {nvidia.com/gpu: 1}`이며 모델에 맞는 CPU와 메모리 요청을 추가하세요. 파드는 할당되지 않은 `nvidia.com/gpu`가 남아 있는 노드에만 배치되므로 `Insufficient nvidia.com/gpu`로 `Pending`에 머문다면 device plugin이 없거나 모든 GPU가 사용 중이라는 뜻입니다. `runtimeClassName`, `nodeSelector`, `tolerations`, `affinity`, `priorityClassName`은 그대로 전달됩니다. 파드 하나가 GPU 하나를 쓰며 차트는 여러 파드에 걸친 병렬 실행을 지원하지 않습니다.

## 프로브, 업그레이드, 종료

`--model`을 주면 서버는 모델 로드와 워밍업이 끝난 뒤에야 포트를 바인드하므로 프로브는 그때까지 연결 거부를 받다가 `200`을 받습니다. `startupProbe`(`/health`, 10초 간격, 실패 180회)가 여기에 30분을 허용하며 큰 모델이라면 `startupProbe.failureThreshold`를 올리세요. `hf` 다운로드는 initContainer에서 돌기 때문에 프로브 시간에 포함되지 않습니다. 준비 상태(10초 간격, 실패 3회)와 활성 상태(30초 간격, 타임아웃 10초, 실패 6회) 프로브도 API 키가 필요 없는 `/health`를 씁니다. 라우터 모드의 `/health`는 라우터가 수신을 시작하자마자 `200`을 돌려주므로 Ready 상태로는 모델 로드 여부를 알 수 없습니다.

SIGTERM을 받으면 서버는 진행 중인 요청을 `server.shutdownTimeoutSeconds`(기본 30, `MLXCEL_SHUTDOWN_TIMEOUT`으로 전달) 동안 드레인하고 모델 워커를 정리한 뒤 종료 코드 0으로 끝납니다. `terminationGracePeriodSeconds`는 `shutdownTimeoutSeconds + server.terminationGraceExtraSeconds`이고 기본값은 45초입니다. 워커 정리는 최대 120초(라우터 모드에서는 150초)로 제한되지만 보통 몇 초면 끝나니, 모델을 언로드하는 데 더 오래 걸린다면 `server.terminationGracePeriodSeconds`를 직접 지정하세요. 이 값은 드레인 타임아웃보다 커야 합니다.

Deployment는 `strategy: Recreate`를 씁니다. 롤링 업데이트에서는 새 파드가 하나뿐인 GPU나 이전 파드가 잡고 있는 `ReadWriteOnce` 볼륨을 필요로 할 때 업데이트가 끝나지 않기 때문입니다. 그래서 업그레이드 동안 모델 로드 시간만큼, 캐시가 emptyDir이면 커널 컴파일 시간까지 더해 서비스가 중단됩니다. `pdb.enabled`는 `minAvailable: 1`인 PodDisruptionBudget을 추가하는데 레플리카가 하나뿐이라 이를 제거할 때까지 노드 드레인이 진행되지 않습니다.

## API 키, 외부 노출, 메트릭

- `apiKey.existingSecret`과 `apiKey.key`는 Secret에서 `LLAMA_API_KEY`를 설정합니다. 키가 없으면 Service에 닿을 수 있는 누구나 API를 쓸 수 있고 설치 안내문이 이를 경고합니다. 키를 설정하면 `/`, `/health`, `/v1/health`만 공개됩니다(`extraArgs`로 `--webui`를 넘기면 정적 `/webui` 파일도 공개).
- Service는 기본적으로 `ClusterIP`입니다. API 키 없이 `service.type`을 `LoadBalancer`나 `NodePort`로 바꾸거나 `ingress`를 켜지 마세요. `ingress.enabled`는 `networking.k8s.io/v1` Ingress를 렌더링하며 스트리밍 응답을 쓰려면 대부분의 컨트롤러에서 프록시 읽기 타임아웃을 길게 잡아야 합니다.
- `metrics.enabled`는 `--metrics`를 추가합니다. 키를 설정했다면 `/metrics`에도 API 키가 필요합니다.
- `metrics.serviceMonitor.enabled`는 `monitoring.coreos.com/v1` ServiceMonitor(Prometheus Operator CRD가 있어야 함)를 `http` 포트, `/metrics` 경로로 렌더링하고 `bearerTokenSecret`은 `apiKey`나 `metrics.serviceMonitor.bearerTokenSecret`에서 가져옵니다. 이 Secret 키에는 API 키가 하나만 들어 있어야 합니다.

## 라우터 모드

```yaml
# values-router.yaml
model:
  name: ""
router:
  enabled: true
  modelsDir: /models
  modelsMax: 2
apiKey:
  existingSecret: mlxcel-api-key
```

라우터는 `/models` 아래의 체크포인트를 찾아 최대 `modelsMax`개까지 로드해 두고 요청은 JSON `model` 필드로 모델을 고릅니다. 요청에 따라 모델을 내려받거나(`POST /models`) 지울(`DELETE /models`) 수도 있어서 이 모드에서는 `HF_TOKEN`이 서버로 전달되고 `model.hfToken`을 설정하면 차트가 `apiKey.existingSecret`을 요구합니다. [Multi-model router mode](server-features.md#multi-model-router-mode)를 참고하세요.

## 추가 인자와 환경 변수

`extraArgs`는 서버 인자 뒤에, `extraEnv`는 서버 환경 변수 뒤에 붙으며 llama-server 플래그나 `LLAMA_ARG_*` 변수를 넘길 때 씁니다. `extraEnv`(와 `model.download.extraEnv`)에는 차트가 직접 설정하는 변수(`LLAMA_ARG_HOST`, `LLAMA_ARG_PORT`, `HOME`, `MLXCEL_*` 경로, `HF_HOME`, `HF_HUB_CACHE`, `MLXCEL_SHUTDOWN_TIMEOUT`, `LLAMA_API_KEY`, `HF_TOKEN`)를 다시 넣을 수 없고 넣으면 전용 값을 안내하며 렌더링이 실패합니다.

```yaml
extraArgs: ["--ctx-size", "16384"]
extraEnv:
  - name: LLAMA_ARG_PARALLEL
    value: "4"
```

## 보안 컨텍스트

파드와 모든 컨테이너는 `restricted` Pod Security Standard를 만족합니다. `runAsNonRoot`, uid와 gid 65532, `seccompProfile: RuntimeDefault`, `allowPrivilegeEscalation: false`, 모든 capability 제거, 읽기 전용 루트 파일시스템을 쓰고 서비스 어카운트 토큰과 서비스 링크 변수는 넣지 않습니다. `podSecurityContext`로 uid, gid, `fsGroup`을 바꿀 수 있지만 uid, gid, `fsGroup` 중 하나라도 0이거나 `runAsNonRoot: false`이면 렌더링이 실패합니다. uid를 65532가 아닌 값으로 바꾸면 이미지의 계정 파일에 그 uid가 없게 되는데 신뢰 루트까지 비울 때만 문제가 됩니다.

## 검증한 범위

- CI에서 `helm lint`, `ct lint`, 기본값과 모든 `ci/*-values.yaml`의 `helm template` 결과를 `kubeconform`과 차트 불변 조건으로 검사(`scripts/ci/check_helm_chart.py`).
- kind에서 `restricted` Pod Security Standard 승인과 위의 볼륨 모드([기록](benchmark_results/helm-chart-kind-2026-11-29.md)). kind에는 GPU가 없고 차트의 이미지도 게시되지 않아서 mlxcel을 실행한 파드는 없었습니다.
- 릴리스 패키징. `scripts/ci/helm_chart_package_test.sh`가 안정, 프리릴리스, 수동 실행 태그로 차트를 패키징하고 패키지의 `version`, `appVersion`, 렌더링된 모든 `image:`가 릴리스가 게시하는 이미지 태그와 일치하는지 확인합니다. 패키지를 로컬 OCI 레지스트리에 푸시한 뒤 `helm show chart`, `helm pull`, `helm template`(Helm 3.22.1과 4.3.2)으로 다시 읽었고 위에서 설명한 프리릴리스 동작도 여기서 확인했습니다([기록](benchmark_results/helm-chart-oci-publish-2026-11-29.md)). 이 패키지를 로컬 레지스트리에서 `restricted` Pod Security Standard를 강제하는 kind 네임스페이스에 `helm install`하자 두 컨테이너 모두 `ghcr.io/lablup/mlxcel:v<version>-cuda13` 이미지로 파드가 승인 실패 없이 생성됐습니다. 이미지가 존재하지 않아 파드는 `Pending`에 머물렀습니다.

검증하지 않은 항목:

- Kubernetes에서 GPU 파드를 돌리는 모든 경우. 파드가 모델로 Ready가 되는 것, Service를 거친 `/v1/chat/completions`, `disk cache disabled` 줄이 없는지, 컨테이너 재시작 후와 캐시 PVC를 쓴 파드 교체 후의 커널 캐시 재사용, Ready까지 걸리는 시간이 모두 여기에 해당합니다. GPU가 있는 Kubernetes 클러스터를 쓸 수 없었습니다.
- 실제 device plugin 환경에서 kubelet이 다운로드 initContainer의 GPU를 서버 컨테이너에 재사용하는지, 그리고 클러스터 안에서의 다운로드.
- `ghcr.io`로의 푸시와 풀, 차트 증명, 패키지 공개 설정. 릴리스에서 게시 작업이 아직 실행되지 않았습니다.
- `linux/amd64` 컨테이너 실행([Docker](docker.ko.md#검증한-범위) 참고).
- kind의 `local-path`와 직접 만든 `local` PV 외의 프로비저너(클라우드 CSI 드라이버, NFS).
