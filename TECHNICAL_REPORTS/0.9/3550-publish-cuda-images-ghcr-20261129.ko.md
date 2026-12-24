# 기술 보고서: PR #3550 - 멀티 아키텍처 CUDA 이미지를 GHCR에 publish

**작성일**: 2026-11-29
**상태**: 머지됨 (closes #3485), squash 커밋 `29b2d651`. 에픽 #3488의 일부. 빌드 플래그는 loopback registry로 시험했으며, 실제 GHCR push는 아직 실행되지 않음
**언어**: C++, Python, Shell, YAML
**위험도**: 중간 (registry 쓰기 권한을 가진 릴리스 워크플로 변경, 제품 코드 변경 없음)

## 요약

이 PR은 `.github/workflows/release.yml`에 `publish-images` job을 추가한다. 두 Linux CUDA 빌드 job이 성공하면, 그 job들이 방금 올린 릴리스 zip으로 `docker/Dockerfile.cuda`(#3543)의 `runtime`과 `debug` 타깃을 `linux/amd64`와 `linux/arm64`용으로 빌드하고, SBOM, provenance, GitHub attestation과 함께 타깃당 manifest list 하나를 `ghcr.io/lablup/mlxcel`에 push한다. Dockerfile이 있는 모든 릴리스는 `<tag>-cuda13`과 `<tag>-cuda13-debug`를 받는다. 이동 tag `vX.Y-cuda13`과 `latest-cuda13`(및 `-debug`)은 그 라인에서 가장 새로운 stable full release에만 붙는다.

`ci.yml`에는 push하지 않는 `docker-build` job과 `docker-image-tags` 테스트 job이 추가된다. 아직 어떤 릴리스도 publish job을 실행하지 않았으므로 GHCR에 push된 것은 없다.

## 1. 문제 정의

#3485는 에픽 #3488의 publish 단위다. #3543의 이미지는 수동으로만 빌드할 수 있었다. 릴리스는 사용자가 고정해 쓸 수 있는 tag 규약 아래 두 아키텍처의 두 타깃을 모두 publish해야 했고, prerelease, 수동 dispatch, 오래된 tag의 재실행, backport가 `latest`를 옮기지 않아야 했다. 릴리스 흐름이 이를 복잡하게 만든다. 릴리스는 prerelease로 publish되고 빌드 job이 통과한 뒤 full release로 승격되므로, 이벤트의 prerelease 플래그만으로는 beta와 앞으로 stable이 될 릴리스를 구별할 수 없다.

## 2. 변경 요약

6개 파일, +701 / -1.

| 파일 | 변경 |
|---|---|
| `.github/workflows/release.yml` | `publish-images` job. `build-linux-cuda`, `build-linux-x86_64-cuda`, `promote-release`에 의존하며, 두 Linux 빌드가 성공했을 때 `!cancelled()` 조건으로 `release` 이벤트 또는 `targets == 'all'`인 `workflow_dispatch`에서 실행된다. runtime을 빌드해 push하고 attest한 뒤 빌드 캐시를 지우고, debug를 빌드해 push하고 attest한 다음, `docker buildx imagetools create`로 이동 tag를 옮긴다. `packages`, `id-token`, `attestations` 쓰기 권한은 job 범위, 모든 action은 SHA로 고정, tag별 concurrency group. |
| `scripts/ci/docker_image_tags.sh` | tag 규칙. `RELEASE_TAG`(선택적 접미사가 붙은 `vX.Y.Z`, 최대 115자)를 검증하고 `runtime_tags`, `debug_tags`, alias 목록을 출력한다. |
| `scripts/ci/docker_image_tags_test.sh` | 규칙에 대한 20개 케이스. `docker-image-tags` CI job에서 실행. |
| `scripts/ci/free_docker_disk.sh` | 미리 설치된 SDK를 지우고, `/mnt` 디스크가 더 크면 Docker data root를 그곳으로 옮긴다. `RUNNER_ENVIRONMENT`가 `github-hosted`가 아니면 실행을 거부한다. |
| `.github/workflows/ci.yml` | `docker-build`: `docker/**`, `.dockerignore`, 헤더 allow-list, 디스크 스크립트 변경 시, CUDA zip 네 개를 모두 가진 가장 새 릴리스로 두 타깃을 두 플랫폼에 대해 빌드한다. 로그인과 push 없음. `docker-image-tags`: tag 테스트 실행. |
| `docs/installation.md` | 이미지 tag와 publish 규칙. |

tag 규약:

| Tag | push 조건 |
|---|---|
| `vX.Y.Z-cuda13`, `vX.Y.Z-cuda13-debug` | Dockerfile과 스크립트를 가진 모든 publish된 tag, prerelease 포함 |
| `vX.Y-cuda13`, `vX.Y-cuda13-debug` | `release` 이벤트, stable `vX.Y.Z`, full release, 해당 `X.Y`의 최고 stable |
| `latest-cuda13`, `latest-cuda13-debug` | `release` 이벤트, stable `vX.Y.Z`, full release, 전체 최고 stable |

## 3. 기술적 선택과 그 이유

- **소스가 아니라 릴리스 zip으로 빌드.** 이미지에는 릴리스에 첨부된 바이너리를 내려받아 `.sha256`으로 검사한 뒤 넣는다.
- **QEMU 없음.** Dockerfile의 모든 `RUN` 단계는 빌드 플랫폼에서 실행되고, 타깃 아키텍처 파일은 실행하지 않고 풀기만 한다. 따라서 amd64 hosted runner가 에뮬레이션 없이 arm64 이미지를 cross build한다.
- **full release 여부는 승격 결과로 판단.** `promote-release`가 성공했거나 처음부터 full release로 publish된 경우를 full release로 본다. 하이픈 접미사는 모두 prerelease로 취급하므로(`alpha`, `beta`, `rc`에 한정하지 않음) `v0.0.0-docker.1` 같은 tag는 `latest`를 옮기지 않는다.
- **versioned tag 먼저, 이동 tag는 마지막에 그 시점에서 다시 판단.** 이동 tag는 두 빌드가 끝난 뒤, 이동 직전에 새로 읽은 릴리스 목록을 바탕으로 `imagetools create`로 붙인다. debug 빌드가 실패해 runtime만 `latest`가 옮겨진 상태로 남을 수 없고, 늦게 끝난 오래된 릴리스가 `latest`를 가져갈 수 없다. 리뷰에서 첫 버전이 job 시작 시점에 alias를 계산한다는 점이 지적되었고, 머지 전에 수정되었다(`fix(release): decide moving image tags just before moving them`).
- **`always()` 대신 `!cancelled()`.** Linux 빌드 뒤에 취소된 실행은 publish하지 않는다. 구현 리뷰가 `always()`를 MEDIUM으로 지적했고 머지 전에 바뀌었다.
- **이슈 규약에 없던 `vX.Y-cuda13` 추가.** `latest-cuda13`과 같은 조건 규칙을 따른다.
- **Dockerfile이 없는 tag는 notice와 함께 건너뜀.** dispatch로 다시 실행한 오래된 tag가 워크플로를 실패시키지 않는다.
- **분리된 권한 범위.** `packages: write`, `id-token: write`, `attestations: write`는 이 job만 가진다. `RELEASE_TAG`는 `env`를 통해서만 셸에 전달되고, build-arg, label, annotation에 쓰이기 전에 `docker_image_tags.sh`가 검증한다.

## 4. 검증

PR 본문과 리뷰 코멘트 기준.

- CI의 shellcheck 하한을 적용한 `actionlint` 1.7.7. full-severity finding 수는 `main`과 같다. `check_cuda_arch_lists.py` 통과.
- `docker_image_tags_test.sh`: macOS와 Linux에서 20개 케이스 통과, 이벤트 조건을 바꾼 mutation을 잡아낸다. 실제 릴리스 목록으로는 `v0.9.0`이 이동 tag를 받고 beta는 받지 않는다.
- spark1(arm64)에서 job의 빌드 플래그로 dry run, `v0.9.0-beta.3`을 loopback `registry:2`에 push: 두 index 모두 `linux/amd64`, `linux/arm64`와 attestation manifest 두 개를 나열하고, 두 플랫폼의 SPDX SBOM과 provenance, index annotation을 갖췄다. `latest-cuda13`, `v0.9-cuda13`, `latest-cuda13-debug`에 대한 `imagetools create`는 index digest를 그대로 유지했다. builder 저장소 최대 사용량은 28.9 GB(runtime)와 47.5 GB(debug).
- 이 PR의 `docker-build` CI job이 hosted amd64 runner에서 12분 만에 통과했다. `v0.9.0-beta.3`으로 두 타깃을 두 플랫폼에 대해 빌드했으므로 amd64 호스트에서의 arm64 cross build가 동작한다. 정리 후 루트에 113 GB가 남아 `/mnt` 이동은 일어나지 않았다.
- loopback registry에서 pull한 arm64 이미지로 GPU smoke를 실행했고, 이 PR과 무관한 이유로 실패했다. `v0.9.0-beta.3`은 #3540보다 앞서므로 CLI가 `cooperative_groups.h`에서 실패한다. Dockerfile을 가진 모든 tag는 #3540을 포함한다.

검증하지 않은 것: 실제 GHCR push, `GITHUB_TOKEN` 패키지 권한, `gh attestation verify`, hosted runner에서의 SBOM과 attestation push(`docker-build`는 push도 attest도 하지 않음), `/mnt` 이동 분기, 두 아키텍처 어느 쪽에서든 publish된 이미지의 GPU smoke 통과.

## 5. 남은 항목과 위험

- **첫 사용 가능한 이미지는 다음 릴리스와 함께.** `v0.9.0-beta.3`과 그 이전의 모든 tag에는 Dockerfile과 스크립트가 없어 건너뛴다. chart에 커밋된 기본 이미지 `v0.9.0-beta.3-cuda13`(#3549)은 앞으로도 존재하지 않는다.
- **GHCR 패키지 공개 설정.** GitHub는 첫 push 때 container 패키지를 private으로 만든다. 메인테이너가 패키지 설정에서 `ghcr.io/lablup/mlxcel`을 한 번 public으로 바꿔야 하며, 그 전에는 인증 없는 pull이 모두 `denied`로 실패한다.
- **첫 실제 실행이 곧 시험.** attestation push, QEMU 없는 arm64 이미지의 SBOM 스캔, push 중 디스크 최대 사용량은 릴리스에서 처음 실행된다.
- **#3484에서 넘어온 공급망 항목.** 베이스 이미지는 digest가 아니라 tag로 고정되고, chisel `.sha384`와 릴리스 zip `.sha256`은 검사 대상과 같은 릴리스에서 가져온다. `mode=max` provenance는 확정된 베이스 digest를 기록한다. setup-buildx는 BuildKit 이미지를, `sbom: true`는 syft 스캐너를 floating tag로 가져온다.
- **한정되지 않은 `ref:`.** checkout은 `release.yml`의 다른 곳과 마찬가지로 bare tag 이름을 받으므로, `vX.Y.Z`라는 branch가 tag를 가릴 수 있다. 쓰기 권한자만 만들 수 있다. 워크플로 전체의 수정(`refs/tags/` 또는 tag ruleset)은 열린 상태로 남았다.
- **승격 실패의 경계 사례.** 승격에 실패한 stable tag도 최신 stable로 계산되어, 그보다 낮은 이후 tag는 `latest-cuda13`을 옮기지 않는다. 순서가 뒤바뀌는 race를 피하기 위해 받아들인 쪽이다.
- `docker` 경로 필터에 `ci.yml`이 없으므로, `docker-build` job만 바꾼 변경은 이 job을 실행하지 않는다.

## 6. 학습 포인트

- 릴리스를 prerelease로 publish하고 나중에 승격하는 흐름에서는 이벤트의 prerelease 플래그가 믿을 만한 stable 신호가 아니다. tag 형식과 승격 job의 결과로 판단하면 이 모호함을 피할 수 있다.
- 이동 tag는 동시에 진행되는 릴리스 사이의 race다. 마지막에, 그 순간 읽은 상태를 바탕으로, 기존 index에 tag만 다시 붙이는 방식(`imagetools create`)으로 적용하면 판단과 실행이 가까워지고 아무것도 다시 빌드하지 않는다.
- `RUN` 단계가 빌드 플랫폼 도구만 실행하는 Dockerfile은 QEMU 없이 다른 아키텍처 이미지를 만들 수 있어, hosted runner에서도 cross build가 빠르다.
- tag 규칙을 자체 테스트를 가진 독립 스크립트로 두면 워크플로 밖에서 리뷰하고 mutation 테스트할 수 있다.
