# Technical Report: PR #3554 - Publish the chart to GHCR and add Docker and Kubernetes docs

**Date**: 2026-11-29
**Status**: Merged (closes #3487), squash commit `1c55de0b`. Last unit of epic #3488. Packaging was checked against a local OCI registry and kind; the GHCR push and the chart attestation have not run yet
**Languages**: Python, Shell, YAML
**Risk Level**: Low to Medium (release workflow change with registry write permissions, plus user documentation; no product code changed)

## Executive Summary

The PR adds a `publish-chart` job to `.github/workflows/release.yml` that packages `charts/mlxcel` (#3549) and pushes it to `oci://ghcr.io/lablup/charts/mlxcel` after `publish-images` (#3550) has pushed the images for the same tag. The chart's `version` and `appVersion` are set from the release tag (without `v`) at package time, so the published chart's default image `ghcr.io/lablup/mlxcel:v<appVersion>-cuda13` is always an image that release pushed. A new script checks the packaged `.tgz` against the image tag rule before the push.

It also adds `docs/docker.md` and `docs/kubernetes.md` with Korean translations, which replace the container section of `docs/installation.md` (now a pointer).

## 1. Problem Statement

#3487 is the final unit of epic #3488. After #3549 the chart existed only in the source tree, and its committed `version` and `appVersion` (`0.9.0-beta.3`) pointed at an image that will never be published. Users needed a versioned chart in a registry whose default image exists, and one place each for Docker and Kubernetes instructions, including the security caveats found during the epic (the HuggingFace cache under `/cache`, the trusted-root cache rules, unauthenticated defaults).

## 2. Change Summary

14 files, +1246 / -26.

| File | Change |
|---|---|
| `.github/workflows/release.yml` | `publish-images` gains a `published` output. New `publish-chart` job: needs `publish-images` with result `success` and `published == 'true'`; skips tags whose tree has no chart or packaging script; sets up Helm v3.22.1; packages and checks the chart; `helm registry login` with the token on stdin; `helm push`; extracts the digest from the push output; logs Docker in to GHCR after the push for the attestation; attests the digest; reads the chart back with `helm show chart`. Job-scoped `packages`, `id-token` and `attestations` write; all actions SHA-pinned. |
| `scripts/ci/helm_chart_package.sh` | Packages with `--version` and `--app-version` from the tag, then checks the `.tgz`: `helm show chart` version and appVersion, chart name `mlxcel`, and every rendered `image:` against `runtime_tags` from `docker_image_tags.sh`. A mismatch deletes the `.tgz` before any push. |
| `scripts/ci/helm_chart_package_test.sh` | 16 cases: stable, prerelease and dispatch tags, rejected tags, three packages that must fail. Runs in the `helm-chart` CI job. |
| `.github/workflows/ci.yml` | Runs the package test in `helm-chart`. |
| `docs/docker.md`, `docs/docker.ko.md` | Image tags, variants, host requirements, environment, user and filesystem, volumes and the kernel cache, the HuggingFace cache under `/cache`, health, shutdown, API key and exposure, metrics, router mode, building the image, licenses, what has been validated. |
| `docs/kubernetes.md`, `docs/kubernetes.ko.md` | Chart versions, prerequisites, install, model sources, storage and the kernel cache, the HuggingFace cache, GPU scheduling, probes and shutdown, API key and metrics, router mode, pass-through, security context, what has been validated. |
| `docs/installation.md`, `README.md`, `docs/README.md`, `charts/mlxcel/README.md` | Pointers to the new guides. |
| `docs/benchmark_results/helm-chart-oci-publish-2026-11-29.md` | Packaging and registry round-trip record. |

## 3. Technical Decisions

- **Version set at package time, not checked against the tree.** The issue asked a release to fail on a stale `Chart.yaml`. The PR instead sets `version` and `appVersion` from the tag for every event and records a notice when the tree disagrees. A chart-only fix ships with the next release, and the published default image always matches `publish-images` for that tag.
- **Gate on images actually pushed.** `publish-chart` runs only when `publish-images` succeeded and reports `published == 'true'`, so a tag that predates the Dockerfile (for example `v0.9.0-beta.3`) publishes no chart.
- **Check the package, not the source.** The script inspects the `.tgz` that will be pushed, so a template or values change that renders a different image is caught on the artifact.
- **Docker login after the push.** `actions/attest` reads registry credentials only from `~/.docker/config.json`, so the attestation needed a `docker/login-action` step (found in implementation review; without it every release would push and then fail). The security review then moved that login after the step that runs the tag tree's scripts, so those scripts never see the credential.
- **Chart name assertion.** The push, attestation and read-back target `mlxcel`; the script refuses any other `name` so a renamed `Chart.yaml` cannot push to a different package.
- **Documented, not gated: Helm's implicit `latest`.** A dispatch for a stable-looking tag or a release that was never promoted still publishes chart `X.Y.Z`. Helm picks the highest stable semver without `--version`, so a bare `helm install` can select a chart that `latest-cuda13` does not point at. The docs say to always pass `--version`.

## 4. Verification

From the PR body, review comments and `docs/benchmark_results/helm-chart-oci-publish-2026-11-29.md`. macOS arm64 host, Docker 29.8.2, kind v0.33.0 (Kubernetes v1.37), `registry:2` on `127.0.0.1` with `--plain-http`.

- `helm_chart_package_test.sh`: 16 cases pass under Helm 3.22.1 and 4.3.2. `docker_image_tags_test.sh` passes.
- `actionlint`: CI mode clean; default mode shows only the 9 findings already on `main`.
- Registry round trip: `helm push`, then `helm show chart`, `helm pull` and `helm template` from the local registry. With only a prerelease in the registry, `helm pull` without `--version` failed and `--devel` or an exact `--version` worked; after pushing a stable version, a bare `helm pull` took it.
- `helm install` from that registry into a kind namespace enforcing `restricted`: the release deployed and the pod was created with `ghcr.io/lablup/mlxcel:v1.2.3-cuda13` in both the initContainer and the server container, with no admission failure. The image does not exist, so the pod stayed `Pending`.
- The digest `sed` was checked against a real `helm push` output (Helm 3 prints the digest on stderr only, which `2>&1` covers).
- `check_helm_chart.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py`, and a link check of the changed pages pass. The implementation review compared the Korean pages with the English ones line by line.

Not validated: a push to or pull from `ghcr.io`, the chart attestation and `gh attestation verify`, package visibility, any GPU pod on Kubernetes, any `docker run` of a published image, and any amd64 container run.

## 5. Open Items and Risks

- **Epic-wide gaps remain open.** No real GHCR push (images or chart), no GPU pod on a real Kubernetes cluster, no amd64 image run and no debug image run has happened anywhere in epic #3488.
- **First publish is the next release.** The chart's committed default `v0.9.0-beta.3-cuda13` will never be published; the first chart and image come with the release after `v0.9.0-beta.3`.
- **Two GHCR packages to make public.** `ghcr.io/lablup/mlxcel` and `ghcr.io/lablup/charts/mlxcel` are created private on first push and must each be switched to public once. Until then `helm pull` answers `denied` and pods show `ImagePullBackOff`.
- **HuggingFace cache substitution in plain Docker.** `docs/docker.md` documents that a writable `/cache` can substitute the model for `-m owner/name`, and shows `HF_HOME` and `HF_HUB_CACHE` under `/models` as a mitigation, including for the `2775` bind-mount case. The chart already avoids it. A resolver fix is tracked in a follow-up issue.
- **Release table row.** Resolved after merge (2026-11-30): the maintainer guidelines' release-version table now lists `charts/mlxcel/Chart.yaml` (`version` and `appVersion`, no leading `v`) and notes that `make bump-version` does not edit it, so both fields are set by hand.
- **Re-dispatch overwrites.** A re-dispatch for an existing tag overwrites chart `X.Y.Z` with a new digest, and the read-back reads by tag rather than by the pushed digest. Checkout with a bare `ref:` shares the branch-shadowing caveat noted in #3550.

## 6. Learning Points

- Helm treats any semver prerelease as a development version: without `--version`, `install`, `pull` and `show` skip it, and with only prereleases published they fail. A project that ships betas through a chart registry has to tell users to pass `--version` or `--devel`.
- Setting chart metadata from the release tag at package time removes a class of "forgot to bump `Chart.yaml`" failures, at the cost of the tree's version being advisory.
- `actions/attest` and `helm registry login` keep credentials in different places. Pushing with one tool and attesting with another needs both logins, and the order matters for what untrusted steps can read.
- Validating the built artifact (the `.tgz`) rather than its sources catches rendering paths that a source-level check would miss.
