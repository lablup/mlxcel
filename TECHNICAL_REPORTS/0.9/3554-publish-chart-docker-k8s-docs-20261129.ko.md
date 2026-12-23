# 기술 보고서: PR #3554 - chart를 GHCR에 publish하고 Docker와 Kubernetes 문서 추가

**작성일**: 2026-11-29
**상태**: 머지됨 (closes #3487), squash 커밋 `1c55de0b`. 에픽 #3488의 마지막 단위. 패키징은 로컬 OCI registry와 kind로 확인했으며, GHCR push와 chart attestation은 아직 실행되지 않음
**언어**: Python, Shell, YAML
**위험도**: 낮음~중간 (registry 쓰기 권한을 가진 릴리스 워크플로 변경과 사용자 문서, 제품 코드 변경 없음)

## 요약

이 PR은 `.github/workflows/release.yml`에 `publish-chart` job을 추가한다. 이 job은 `publish-images`(#3550)가 같은 tag의 이미지를 push한 뒤 `charts/mlxcel`(#3549)을 패키징해 `oci://ghcr.io/lablup/charts/mlxcel`에 push한다. chart의 `version`과 `appVersion`은 패키징 시점에 릴리스 tag(`v` 제외)로 설정되므로, publish된 chart의 기본 이미지 `ghcr.io/lablup/mlxcel:v<appVersion>-cuda13`은 항상 그 릴리스가 push한 이미지다. 새 스크립트가 push 전에 패키징된 `.tgz`를 이미지 tag 규칙과 대조한다.

또한 `docs/docker.md`와 `docs/kubernetes.md`, 그리고 한국어 번역을 추가해 `docs/installation.md`의 컨테이너 절(이제 링크만 남음)을 대체한다.

## 1. 문제 정의

#3487은 에픽 #3488의 마지막 단위다. #3549 이후 chart는 소스 트리에만 있었고, 커밋된 `version`과 `appVersion`(`0.9.0-beta.3`)은 영원히 publish되지 않을 이미지를 가리켰다. 사용자에게는 기본 이미지가 실제로 존재하는 버전 붙은 chart가 registry에 필요했고, 에픽 중 발견된 보안 주의 사항(`/cache` 아래 HuggingFace 캐시, trusted root 캐시 규칙, 인증 없는 기본값)을 포함해 Docker와 Kubernetes 안내를 각각 한곳에 모아야 했다.

## 2. 변경 요약

14개 파일, +1246 / -26.

| 파일 | 변경 |
|---|---|
| `.github/workflows/release.yml` | `publish-images`에 `published` output 추가. 새 `publish-chart` job: `publish-images`의 결과가 `success`이고 `published == 'true'`일 때 실행, chart나 패키징 스크립트가 없는 tag는 건너뜀, Helm v3.22.1 설치, chart 패키징과 검사, token을 stdin으로 넘기는 `helm registry login`, `helm push`, push 출력에서 digest 추출, attestation을 위해 push 뒤에 Docker로 GHCR 로그인, digest attest, `helm show chart`로 다시 읽어 확인. `packages`, `id-token`, `attestations` 쓰기 권한은 job 범위, 모든 action은 SHA로 고정. |
| `scripts/ci/helm_chart_package.sh` | tag로 `--version`과 `--app-version`을 지정해 패키징한 뒤 `.tgz`를 검사한다. `helm show chart`의 version과 appVersion, chart 이름 `mlxcel`, 렌더링된 모든 `image:`를 `docker_image_tags.sh`의 `runtime_tags`와 대조한다. 불일치하면 push 전에 `.tgz`를 지운다. |
| `scripts/ci/helm_chart_package_test.sh` | 16개 케이스: stable, prerelease, dispatch tag, 거부되는 tag, 실패해야 하는 패키지 세 개. `helm-chart` CI job에서 실행. |
| `.github/workflows/ci.yml` | `helm-chart`에서 패키지 테스트 실행. |
| `docs/docker.md`, `docs/docker.ko.md` | 이미지 tag, variant, 호스트 요구 사항, 환경 변수, 사용자와 파일시스템, 볼륨과 커널 캐시, `/cache` 아래 HuggingFace 캐시, health, 종료, API key와 노출, metrics, router 모드, 직접 빌드, 라이선스, 검증된 범위. |
| `docs/kubernetes.md`, `docs/kubernetes.ko.md` | chart 버전, 사전 요구 사항, 설치, 모델 소스, 저장소와 커널 캐시, HuggingFace 캐시, GPU 스케줄링, probe와 종료, API key와 metrics, router 모드, pass-through, security context, 검증된 범위. |
| `docs/installation.md`, `README.md`, `docs/README.md`, `charts/mlxcel/README.md` | 새 가이드로의 링크. |
| `docs/benchmark_results/helm-chart-oci-publish-2026-11-29.md` | 패키징과 registry 왕복 기록. |

## 3. 기술적 선택과 그 이유

- **버전은 트리와 대조하지 않고 패키징 시점에 설정.** 이슈는 `Chart.yaml`이 오래되면 릴리스를 실패시키라고 요구했다. PR은 대신 모든 이벤트에서 tag로 `version`과 `appVersion`을 설정하고, 트리와 다르면 notice를 남긴다. chart만의 수정은 다음 릴리스와 함께 나가며, publish된 기본 이미지는 항상 그 tag에 대한 `publish-images`와 일치한다.
- **이미지가 실제로 push된 경우에만 실행.** `publish-chart`는 `publish-images`가 성공하고 `published == 'true'`를 보고할 때만 실행되므로, Dockerfile보다 앞선 tag(예: `v0.9.0-beta.3`)는 chart를 publish하지 않는다.
- **소스가 아니라 패키지를 검사.** 스크립트는 push될 `.tgz`를 검사하므로, 다른 이미지를 렌더링하게 만드는 template이나 values 변경을 결과물에서 잡아낸다.
- **Docker 로그인은 push 뒤에.** `actions/attest`는 registry 인증 정보를 `~/.docker/config.json`에서만 읽으므로, attestation에는 `docker/login-action` 단계가 필요했다(구현 리뷰에서 발견. 없었다면 모든 릴리스가 push 후 실패했을 것이다). 이후 보안 리뷰에 따라 이 로그인을 tag 트리의 스크립트를 실행하는 단계 뒤로 옮겨, 그 스크립트들이 인증 정보를 볼 수 없게 했다.
- **chart 이름 확인.** push, attestation, 재확인은 `mlxcel`을 대상으로 하므로, 스크립트는 다른 `name`을 거부해 이름이 바뀐 `Chart.yaml`이 다른 패키지로 push되지 않게 한다.
- **게이트 대신 문서화: Helm의 암묵적 `latest`.** stable처럼 보이는 tag의 dispatch나 승격되지 않은 릴리스도 chart `X.Y.Z`를 publish한다. Helm은 `--version`이 없으면 가장 높은 stable semver를 고르므로, `latest-cuda13`이 가리키지 않는 chart를 bare `helm install`이 고를 수 있다. 문서는 항상 `--version`을 넘기라고 안내한다.

## 4. 검증

PR 본문, 리뷰 코멘트, `docs/benchmark_results/helm-chart-oci-publish-2026-11-29.md` 기준. macOS arm64 호스트, Docker 29.8.2, kind v0.33.0(Kubernetes v1.37), `127.0.0.1`에서 `--plain-http`로 띄운 `registry:2`.

- `helm_chart_package_test.sh`: Helm 3.22.1과 4.3.2에서 16개 케이스 통과. `docker_image_tags_test.sh` 통과.
- `actionlint`: CI 모드에서 깨끗함. 기본 모드는 `main`에 이미 있는 9개 finding만 보인다.
- registry 왕복: `helm push` 후 로컬 registry에서 `helm show chart`, `helm pull`, `helm template`. registry에 prerelease만 있을 때 `--version` 없는 `helm pull`은 실패했고, `--devel`이나 정확한 `--version`은 동작했다. stable 버전을 push한 뒤에는 bare `helm pull`이 그것을 가져왔다.
- 그 registry에서 `restricted`를 강제하는 kind namespace로 `helm install`: 릴리스가 배포되었고 pod는 initContainer와 서버 컨테이너 모두 `ghcr.io/lablup/mlxcel:v1.2.3-cuda13`으로 admission 실패 없이 생성되었다. 이미지가 존재하지 않으므로 pod는 `Pending`에 머물렀다.
- digest 추출 `sed`를 실제 `helm push` 출력으로 확인했다(Helm 3는 digest를 stderr에만 출력하며 `2>&1`이 이를 처리한다).
- `check_helm_chart.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py`, 변경된 페이지의 링크 검사 통과. 구현 리뷰는 한국어 페이지를 영어 페이지와 줄 단위로 비교했다.

검증하지 않은 것: `ghcr.io`로의 push와 pull, chart attestation과 `gh attestation verify`, 패키지 공개 설정, Kubernetes의 GPU pod 일체, publish된 이미지의 `docker run`, amd64 컨테이너 실행 일체.

## 5. 남은 항목과 위험

- **에픽 전체의 공백이 남아 있음.** 에픽 #3488 어디에서도 실제 GHCR push(이미지와 chart), 실제 Kubernetes 클러스터의 GPU pod, amd64 이미지 실행, debug 이미지 실행이 이루어지지 않았다.
- **첫 publish는 다음 릴리스.** chart에 커밋된 기본값 `v0.9.0-beta.3-cuda13`은 publish되지 않는다. 첫 chart와 이미지는 `v0.9.0-beta.3` 다음 릴리스와 함께 나온다.
- **public으로 바꿔야 할 GHCR 패키지 두 개.** `ghcr.io/lablup/mlxcel`과 `ghcr.io/lablup/charts/mlxcel`은 첫 push 때 private으로 만들어지며 각각 한 번씩 public으로 바꿔야 한다. 그 전까지 `helm pull`은 `denied`를 돌려주고 pod는 `ImagePullBackOff`를 보인다.
- **일반 Docker에서의 HuggingFace 캐시 대체.** `docs/docker.md`는 쓰기 가능한 `/cache`가 `-m owner/name`의 모델을 대체할 수 있음을 문서화하고, `2775` bind mount의 경우를 포함해 `HF_HOME`과 `HF_HUB_CACHE`를 `/models` 아래로 두는 완화책을 보여 준다. chart는 이미 이를 피한다. resolver 수정은 후속 이슈에서 추적한다.
- **릴리스 표 항목.** 머지 후 해결됨(2026-11-30): 메인테이너 가이드라인의 릴리스 버전 표에 `charts/mlxcel/Chart.yaml`(`version`과 `appVersion`, 앞의 `v` 없음)을 추가했고, `make bump-version`이 이 파일을 고치지 않으므로 두 필드는 직접 설정한다고 적었다.
- **재dispatch 덮어쓰기.** 기존 tag를 다시 dispatch하면 chart `X.Y.Z`가 새 digest로 덮어쓰이며, 재확인은 push된 digest가 아니라 tag로 읽는다. bare `ref:`로 checkout하므로 #3550에서 언급한 branch 가림 주의 사항도 같다.

## 6. 학습 포인트

- Helm은 semver prerelease를 개발 버전으로 취급한다. `--version` 없이는 `install`, `pull`, `show`가 이를 건너뛰고, prerelease만 publish된 상태에서는 실패한다. chart registry로 beta를 내보내는 프로젝트는 사용자에게 `--version`이나 `--devel`을 넘기라고 안내해야 한다.
- 패키징 시점에 릴리스 tag로 chart 메타데이터를 설정하면 "`Chart.yaml` 버전 올리는 것을 잊음" 유형의 실패가 사라지는 대신, 트리의 버전은 참고용이 된다.
- `actions/attest`와 `helm registry login`은 인증 정보를 서로 다른 곳에 둔다. 한 도구로 push하고 다른 도구로 attest하려면 두 로그인이 모두 필요하고, 그 순서가 신뢰할 수 없는 단계가 무엇을 읽을 수 있는지를 결정한다.
- 소스가 아니라 빌드된 결과물(`.tgz`)을 검증하면 소스 수준 검사가 놓치는 렌더링 경로를 잡을 수 있다.
