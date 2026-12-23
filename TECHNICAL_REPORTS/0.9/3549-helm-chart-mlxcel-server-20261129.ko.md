# 기술 보고서: PR #3549 - mlxcel-server용 Helm chart 추가

**작성일**: 2026-11-29
**상태**: 머지됨 (closes #3486), squash 커밋 `0ecb30f4`. 에픽 #3488의 일부. lint, template 검사, kind admission으로만 검증했으며, mlxcel을 실행한 pod는 없고 GPU 노드도 없었음
**언어**: Python, Shell, YAML
**위험도**: 중간 (새 배포 표면, Rust 코드 변경 없음)

## 요약

이 PR은 GPU 노드 하나에서 `mlxcel-server`를 실행하는 Helm chart `charts/mlxcel`과 `helm-chart` CI job을 추가한다. chart는 `strategy.type: Recreate`인 replica 하나, Service, 선택적인 Ingress, PodDisruptionBudget, ServiceMonitor, `/models`용 PVC, 그리고 `/cache`용 emptyDir(기본값) 또는 PVC를 렌더링한다. download initContainer를 포함한 모든 컨테이너는 `fsGroup: 65532`, `fsGroupChangePolicy: OnRootMismatch`와 함께 65532:65532로 실행되며, 기본 렌더링은 kind에서 `restricted` Pod Security Standard 아래 admission을 통과한다.

chart는 HuggingFace 캐시를 `/models/.huggingface`로 옮겨, #3543 리뷰에서 발견된 `/cache`를 통한 모델 대체 경로를 chart 사용자에 대해 막는다.

## 1. 문제 정의

#3486은 에픽 #3488의 Kubernetes 단위다. #3543의 이미지는 non-root uid로 실행되며, PTX 커널 캐시는 trusted root 아래 항목의 소유자를 검사한다(#3503). chart는 루트 소유자와 모드가 provisioner마다 다른 볼륨에서도 root 컨테이너 없이 이 캐시를 쓸 수 있게 하고, `restricted` Pod Security Standard를 통과해야 했다. 또한 #3543의 발견 사항도 피해야 했다. `HOME=/cache`이면 resolver가 소유자 검사 없이 `/models`보다 먼저 `/cache/.cache/huggingface/hub`를 읽는다.

## 2. 변경 요약

26개 파일, +1667 / -0.

| 영역 | 변경 |
|---|---|
| `charts/mlxcel/Chart.yaml` | apiVersion v2, `version`과 `appVersion` `0.9.0-beta.3`, `kubeVersion >=1.25.0-0`. |
| `charts/mlxcel/values.yaml`, `values.schema.json` | 이미지 `ghcr.io/lablup/mlxcel`, tag 기본값 `v<appVersion>-cuda13`. `models.persistence`(기본 50Gi PVC), `cache.persistence`(기본 emptyDir), `/tmp` emptyDir, 메모리 기반 `/dev/shm`(8Gi). GPU limit `nvidia.com/gpu: 1`. pod security context는 `runAsNonRoot`, user, group, `fsGroup` 모두 65532, `OnRootMismatch`, `RuntimeDefault` seccomp. |
| `charts/mlxcel/templates/` | Deployment, Service, Ingress, PDB, PVC, ServiceMonitor, `_helpers.tpl`(검증), `NOTES.txt`. |
| `charts/mlxcel/ci/*-values.yaml` | `hf`, `pvc`, `router`, `ingress`, `metrics-with-key`, `kind` values 세트. |
| `charts/mlxcel/README.md`, `docs/installation.md` | chart 가이드, 설치 가이드에서 한 줄 링크. |
| `scripts/ci/check_helm_chart.py` | template 행렬, kubeconform, chart 불변식, 거부 케이스. |
| `scripts/ci/check_helm_chart_kind.sh` | 음성 대조 pod를 포함한 `enforce=restricted` 아래 kind 설치. |
| `.github/workflows/ci.yml` | `charts/**` 변경 시 실행되는 `helm-chart` job: `helm lint --strict`, `ct lint`, kubeconform, kind 설치. |
| `docs/benchmark_results/helm-chart-kind-2026-11-29.md` | admission과 볼륨 모드에 대한 kind 기록. |

모델 모드는 세 가지이며 릴리스마다 정확히 하나만 쓴다. 그렇지 않으면 해당 값을 지목하는 메시지와 함께 렌더링이 실패한다.

- `model.source: hf`(기본값): `download` initContainer가 `mlxcel-server download <name> --models-dir /models`를 실행하고(이미 있는 파일은 건너뜀), 이후 서버가 `--model <name> --offline`으로 시작한다.
- `model.source: pvc`: snapshot이 이미 `/models` 아래에 있다.
- `router.enabled`: `--models-dir`과 `--models-max`.

## 3. 기술적 선택과 그 이유

- **root 컨테이너도 권한 스위치도 없음.** chart에는 root init 단계가 없고, 그런 단계를 추가하는 values 키도 없다(#3486은 `cache.fixPermissions` 값을 두지 않기로 했다). 볼륨 루트는 `fsGroup: 65532`로 쓰기 가능해지며, 캐시는 #3503 규칙에 의존한다. `/cache` 루트는 `MLXCEL_CACHE_TRUSTED_ROOT=/cache`로 신뢰되고, 그 아래는 모두 서버가 만들고 소유자를 검사한다. 컨테이너 security context는 고정되어 있고(`readOnlyRootFilesystem`, `allowPrivilegeEscalation: false`, 모든 capability 제거), template은 schema 검증을 건너뛰어도 uid, gid, `fsGroup` 0을 거부한다.
- **`fsGroupChangePolicy: OnRootMismatch`.** kind에서 직접 만든 `local` PV에서 `Always`는 다시 마운트할 때 서버가 만든 형태의 항목을 디렉터리 `2770`, 파일 `660`으로 바꿨고, `OnRootMismatch`는 `2700`/`600`을 유지했다. 캐시 규칙은 trusted root 아래의 group 쓰기 가능 항목을 거부하므로, `Always`는 두 번째 pod부터 캐시를 비활성화한다. 이 결론은 소스에서 도출한 것이며, 이 조건에서 서버를 실행하지는 않았다.
- **기본은 emptyDir 캐시, PVC 권장.** 메인테이너 결정에 따라 캐시 기본값은 emptyDir이다. emptyDir은 컨테이너 재시작에는 남지만 pod 교체(`Recreate` 업그레이드, eviction, 재스케줄링)에는 남지 않으므로, 새 pod마다 커널을 다시 컴파일한다. `values.yaml`과 README는 커널을 유지하려면 `cache.persistence.existingClaim`이나 `size`를 설정하라고 안내한다.
- **HuggingFace 캐시는 `/models` 아래.** `HF_HOME`과 `HF_HUB_CACHE`는 `/models/.huggingface`를 가리키고 `extraEnv`는 chart가 설정한 이름을 반복할 수 없으므로, 쓰기 가능한 캐시 볼륨으로 모델을 대체할 수 없다. router는 점으로 시작하는 디렉터리를 건너뛰므로 `.huggingface`를 목록에 올리지 않는다.
- **서버는 `--offline`, token은 initContainer에만.** 모델 모드에서는 initContainer만 다운로드하고, `HF_TOKEN`은 서버에 전달되지 않으며, `--revision`은 다운로드에만 넘긴다(revision을 붙인 `-m`은 resolver에서 `/models` 저장소를 건너뛴다).
- **initContainer가 GPU limit을 물려받음.** 바이너리가 NVIDIA 드라이버 라이브러리를 링크하므로 download 컨테이너는 서버의 `resources`를 받고, kubelet은 같은 장치를 서버 컨테이너에 넘길 것으로 예상된다(kubelet의 문서화된 동작이며 관찰하지는 않음). `model.download.useServerResources: false`로 바꿀 수 있다.
- **HF token을 쓰는 router 모드는 API key 필수.** router의 `POST /models`와 `DELETE /models`는 key 없이 열려 있어, router에 준 token을 Service에 접근하는 어떤 클라이언트든 쓸 수 있었다. `router.enabled`에 `model.hfToken.existingSecret`이 있고 `apiKey.existingSecret`이 없으면 렌더링이 실패한다(보안 리뷰 HIGH, 머지 전 수정).
- **`enableServiceLinks: false`, `automountServiceAccountToken: false`.** 그렇지 않으면 `mlxcel`이라는 이름의 릴리스가 서버 환경에 `MLXCEL_*` service 변수를 주입한다.
- **`/health` probe.** 서버는 로드와 warmup 뒤에만 bind하므로 startup probe는 30분(주기 10초, 실패 180회)을 허용한다. `/health`는 API key 인증을 건너뛴다. router 모드에서는 router가 listen하자마자 200을 돌려준다.

## 4. 검증

PR 본문과 `docs/benchmark_results/helm-chart-kind-2026-11-29.md` 기준.

- 기본값과 모든 `ci/*-values.yaml`에 대한 `helm lint --strict`, `ct lint`(chart-testing v3.15.0).
- Helm 4.3.2와 Helm 3.16.4에서 `scripts/ci/check_helm_chart.py`, kubeconform v0.8.0 strict와 ServiceMonitor CRD schema 사용.
- kind v0.33.0(Kubernetes v1.37.0)에서 `scripts/ci/check_helm_chart_kind.sh`: 기본(`hf`), `hf`, `pvc`, router 릴리스가 `enforce=restricted` 아래 admission을 통과했고 대조 pod는 거부되었다. GPU limit 0(`ci/kind-values.yaml`).
- kind의 볼륨 루트: emptyDir `2777 0:65532`, `local-path` PVC `777 0:0`(hostPath PV라 kubelet이 `fsGroup`을 적용하지 않음), 직접 만든 `local` PV `2775 0:65532`.
- actionlint 1.7.12. PyYAML 설치를 `uv pip`로 바꾼 뒤 `helm-chart` CI job이 통과했다(chart-testing-action이 pip 없는 venv를 `PATH` 앞에 둠).

검증하지 않은 것: GPU pod 일체(Qwen3-4B로 Ready, 캐시 거부 로그 없음, 컨테이너 재시작 후와 캐시 PVC를 쓴 pod 교체 후의 PTX 재사용, cold/warm Ready 시간), initContainer에서 서버로의 장치 재사용, 클러스터 안에서의 다운로드. GPU가 있는 Kubernetes 클러스터가 없었고 chart의 이미지가 publish되지 않아, mlxcel을 실행한 pod는 없다.

## 5. 남은 항목과 위험

- **커밋된 기본 이미지가 존재하지 않음.** `Chart.yaml`이 `0.9.0-beta.3`이므로, 소스 체크아웃에서 설치한 chart의 기본 이미지는 `ghcr.io/lablup/mlxcel:v0.9.0-beta.3-cuda13`이다. 그 릴리스는 publish job(#3550)보다 앞서므로 이 tag는 영원히 publish되지 않는다. 릴리스 워크플로(#3554)는 패키징 시점에 tag로 `version`과 `appVersion`을 설정하므로 publish된 chart는 실제 이미지를 가리킨다. 첫 chart는 다음 릴리스와 함께 나온다.
- **GPU 인수 조건 미확인.** GPU 노드에 대한 #3486 기준(Qwen3-4B로 Ready, `CUDA kernel disk cache disabled` 로그 없음, 캐시 재사용)은 체크되지 않았다.
- **`hf` 모드는 시작할 때마다 HuggingFace API 필요.** pod가 시작할 때마다 이미 있는 파일을 건너뛰기 전에 API를 호출하므로, 장애나 외부 통신이 없는 클러스터에서는 snapshot이 PVC에 있어도 재시작이 막힌다. 우회: `model.source: pvc`.
- **key 없는 router 모드.** 클러스터 내부 클라이언트는 여전히 공개 저장소를 models 볼륨에 다운로드하고 snapshot을 삭제할 수 있다. key 없이 Ingress, NodePort, LoadBalancer를 쓰면 API가 클러스터 밖에 노출되며, 경고는 `NOTES.txt`에만 있다.
- **캐시 볼륨의 같은 uid 워크로드.** 65532(distroless `nonroot` 기본값이기도 함)로 실행되는 워크로드는 모든 소유자 검사를 통과해 커널을 심을 수 있다. README와 `values.yaml`은 캐시 볼륨을 다른 어떤 워크로드에도 마운트하지 말라고 안내한다.
- 리뷰의 작은 항목: `router.modelsDir`가 `/models` 아래인지 검사하지 않음, kind와 kubeconform 다운로드는 버전만 고정하고 checksum은 검사하지 않음, ServiceMonitor는 클러스터 안에서 bearer token을 평문 HTTP로 보냄, kind `local-path`와 `local` PV 외의 provisioner(클라우드 CSI, NFS)는 확인하지 않음.

## 6. 학습 포인트

- `fsGroup`은 root init 컨테이너 없이 볼륨 루트를 쓰기 가능하게 하지만, 효과는 볼륨 유형에 따라 다르다. kubelet은 kind `local-path` 같은 hostPath 기반 PV에는 적용하지 않는다.
- `fsGroupChangePolicy: Always`는 마운트할 때마다 기존 파일을 다시 라벨링한다. group 쓰기 가능 파일을 거부하는 구성 요소는 두 번째 마운트에서 깨지므로, 소유자를 검사하는 캐시에는 `OnRootMismatch`가 더 안전한 기본값이다.
- 애플리케이션과 이름이 같은 Kubernetes Service는 `<NAME>_*` 환경 변수를 주입한다. `MLXCEL_` 같은 접두사를 읽는 애플리케이션에서는 `enableServiceLinks: false`로 이를 막는다.
- 거부 조건을 `values.schema.json`뿐 아니라 template에서도 검증하면, 사용자가 `--skip-schema-validation`을 넘겨도 계속 적용된다.
