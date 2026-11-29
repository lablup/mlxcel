# Helm chart OCI packaging and round trip (2026-11-29)

Issue: [#3487](https://github.com/lablup/mlxcel/issues/3487), epic [#3488](https://github.com/lablup/mlxcel/issues/3488). Questions: does the release packaging give the chart a `version`, `appVersion` and default image that agree with the image `publish-images` pushes for the same tag, and does the packaged chart survive a push to an OCI registry and a read-back, including the prerelease case.

## Setup

- macOS arm64 host, Docker 29.8.2, Helm v3.22.1 (the version `ci.yml` and `release.yml` pin) and v4.3.2, kind v0.33.0 (Kubernetes v1.37), `registry:2` on `127.0.0.1` with `--plain-http`. One run per step; these are deterministic behaviors, not timings.
- No GPU, no push to `ghcr.io`.

## Packaging

`scripts/ci/helm_chart_package_test.sh` passed all 16 cases under both Helm versions: stable (`v1.2.3`), prerelease (`v0.9.0-rc.1`, `v0.10.0-beta.12`) and dispatch (`v0.0.0-chart.1`, `v2.0.0`) tags each produced `mlxcel-<version>.tgz` whose `helm show chart` reports `version` and `appVersion` equal to the tag without `v` and whose default `helm template` has `ghcr.io/lablup/mlxcel:<tag>-cuda13` on every `image:` line, the `runtime_tags` of `scripts/ci/docker_image_tags.sh`. Tags without `v`, without a patch, with a leading zero, a trailing space or shell metacharacters, an empty tag and a missing chart were rejected; a copy of the chart with `image.tag` pinned and a mismatched image repository were rejected after packaging and the package removed, and a copy renamed in `Chart.yaml` was rejected before packaging (the job pushes and attests `charts/mlxcel` only). The tree's `Chart.yaml` (`0.9.0-beta.3`) was not modified and was reported as `committed_version`.

## Registry round trip

- `helm push` (Helm 3.22.1) printed `Pushed:` and `Digest: sha256:...` on stderr and nothing on stdout, which is why the workflow captures `2>&1`.
- With only `0.9.0-rc.1` in the registry: `helm pull oci://.../charts/mlxcel` without `--version` failed with `Could not locate a version matching provided version string`; `--version 0.9.0-rc.1` and `--devel` pulled it. `helm show chart --version 0.9.0-rc.1` (Helm 3 and 4) reported `version` and `appVersion` `0.9.0-rc.1`, and `helm template` rendered `ghcr.io/lablup/mlxcel:v0.9.0-rc.1-cuda13`.
- After pushing `1.2.3` as well: `helm pull` without `--version` pulled `1.2.3` under both Helm versions.
- `helm install llm oci://.../charts/mlxcel --version 1.2.3 -f charts/mlxcel/ci/kind-values.yaml --set apiKey.existingSecret=...` into a kind namespace labelled `pod-security.kubernetes.io/enforce=restricted`: release `deployed`, the pod was created with `ghcr.io/lablup/mlxcel:v1.2.3-cuda13` in the `download` initContainer and the server container, no `FailedCreate` event and no Pod Security warning. The image does not exist, so the pod stayed `Pending`.

## Not measured

- A push to `ghcr.io`, `helm registry login` and `docker/login-action` against it, the chart attestation and `gh attestation verify` on it, and the GHCR package visibility step. These run only in the release workflow.
- Any GPU pod; see the [chart validation record](helm-chart-kind-2026-11-29.md).
