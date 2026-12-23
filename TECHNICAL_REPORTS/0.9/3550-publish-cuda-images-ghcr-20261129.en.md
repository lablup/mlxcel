# Technical Report: PR #3550 - Publish multi-arch CUDA images to GHCR

**Date**: 2026-11-29
**Status**: Merged (closes #3485), squash commit `29b2d651`. Part of epic #3488. The build flags were exercised against a loopback registry; the real GHCR push has not run yet
**Languages**: C++, Python, Shell, YAML
**Risk Level**: Medium (release workflow change with write permissions to the registry; no product code changed)

## Executive Summary

The PR adds a `publish-images` job to `.github/workflows/release.yml`. After both Linux CUDA build jobs succeed, it builds the `runtime` and `debug` targets of `docker/Dockerfile.cuda` (#3543) for `linux/amd64` and `linux/arm64` from the release zips those jobs just uploaded, and pushes one manifest list per target to `ghcr.io/lablup/mlxcel` with SBOM, provenance and a GitHub attestation. Every release that has the Dockerfile gets `<tag>-cuda13` and `<tag>-cuda13-debug`. The moving tags `vX.Y-cuda13` and `latest-cuda13` (plus `-debug`) are added only for a stable full release that is the newest of its line.

`ci.yml` gains a no-push `docker-build` job and a `docker-image-tags` test job. No release has run the publish job yet, so nothing has been pushed to GHCR.

## 1. Problem Statement

#3485 is the publishing unit of epic #3488. The image from #3543 could only be built by hand. Releases needed to publish both targets for both architectures under a tag contract users can pin, without letting a prerelease, a manual dispatch, a re-run of an older tag or a backport move `latest`. The release flow complicates this: releases are published as prereleases and promoted to full releases after the build jobs pass, so the event's prerelease flag alone cannot tell a beta from a future stable release.

## 2. Change Summary

6 files, +701 / -1.

| File | Change |
|---|---|
| `.github/workflows/release.yml` | `publish-images` job. Needs `build-linux-cuda`, `build-linux-x86_64-cuda` and `promote-release`; runs on `!cancelled()` when both Linux builds succeeded, for a `release` event or a `workflow_dispatch` with `targets == 'all'`. Builds and pushes runtime, attests it, drops the build cache, builds and pushes debug, attests it, then moves the moving tags with `docker buildx imagetools create`. Job-scoped `packages`, `id-token` and `attestations` write; every action SHA-pinned; concurrency group per tag. |
| `scripts/ci/docker_image_tags.sh` | The tag rule. Validates `RELEASE_TAG` (`vX.Y.Z` with an optional suffix, at most 115 characters) and emits `runtime_tags`, `debug_tags` and the alias lists. |
| `scripts/ci/docker_image_tags_test.sh` | 20 cases for the rule; runs in the `docker-image-tags` CI job. |
| `scripts/ci/free_docker_disk.sh` | Removes preinstalled SDKs and moves Docker's data root to `/mnt` when that disk is larger. Refuses to run unless `RUNNER_ENVIRONMENT` is `github-hosted`. |
| `.github/workflows/ci.yml` | `docker-build`: on `docker/**`, `.dockerignore`, the header allow-list or the disk script, builds both targets for both platforms from the newest release with all four CUDA zips; no login, no push. `docker-image-tags`: runs the tag tests. |
| `docs/installation.md` | Image tags and publish rules. |

Tag contract:

| Tag | Pushed when |
|---|---|
| `vX.Y.Z-cuda13`, `vX.Y.Z-cuda13-debug` | every published tag whose tree has the Dockerfile and scripts, prereleases included |
| `vX.Y-cuda13`, `vX.Y-cuda13-debug` | `release` event, stable `vX.Y.Z`, full release, highest stable of its `X.Y` |
| `latest-cuda13`, `latest-cuda13-debug` | `release` event, stable `vX.Y.Z`, full release, highest stable overall |

## 3. Technical Decisions

- **Build from the release zips, not from source.** The images contain the binaries attached to the release, downloaded and checked against their `.sha256`.
- **No QEMU.** Every `RUN` step in the Dockerfile executes on the build platform; the target-architecture files are unpacked, not executed. An amd64 hosted runner therefore cross-builds the arm64 image without emulation.
- **Full-release check by promotion result.** A release counts as full when `promote-release` succeeded or it was published as a full release to begin with. Any hyphen suffix is a prerelease (not only `alpha`, `beta`, `rc`), so a tag like `v0.0.0-docker.1` never moves `latest`.
- **Versioned tags first, moving tags last, re-decided at that point.** The moving tags are applied after both builds with `imagetools create`, from a fresh release list read just before the move. A failed debug build cannot leave `latest` moved for runtime alone, and an older release finishing last cannot take `latest`. The review found the first version computed aliases at job start; this was fixed before merge (`fix(release): decide moving image tags just before moving them`).
- **`!cancelled()` instead of `always()`.** A run cancelled after the Linux builds does not publish. The implementation review had noted `always()` as MEDIUM; it was changed before merge.
- **`vX.Y-cuda13` added beyond the issue's contract**, under the same gating rule as `latest-cuda13`.
- **Tags without the Dockerfile are skipped with a notice.** Older tags re-run through dispatch do not fail the workflow.
- **Separate permission scope.** Only this job holds `packages: write`, `id-token: write` and `attestations: write`. `RELEASE_TAG` reaches shell only through `env`, and `docker_image_tags.sh` validates it before it is used in build-args, labels or annotations.

## 4. Verification

From the PR body and review comments.

- `actionlint` 1.7.7 with CI's shellcheck floor; the full-severity finding count is unchanged from `main`. `check_cuda_arch_lists.py` passes.
- `docker_image_tags_test.sh`: 20 cases pass on macOS and Linux; a mutation of the event gate is caught. Against the real release list, `v0.9.0` gets the moving tags and a beta gets none.
- spark1 (arm64) dry run of the job's build flags, pushing `v0.9.0-beta.3` into a loopback `registry:2`: both indexes list `linux/amd64`, `linux/arm64` and two attestation manifests, with SPDX SBOM and provenance for both platforms and the index annotations. `imagetools create` for `latest-cuda13`, `v0.9-cuda13` and `latest-cuda13-debug` kept the same index digests. Builder storage peaked at 28.9 GB (runtime) and 47.5 GB (debug).
- The `docker-build` CI job on this PR passed on a hosted amd64 runner in 12 minutes, building both targets for both platforms from `v0.9.0-beta.3`, so the arm64 cross build from an amd64 host works. Root had 113 GB free after cleanup, so the `/mnt` move did not trigger.
- A GPU smoke of the arm64 image pulled from the loopback registry was run and failed for a reason outside this PR: `v0.9.0-beta.3` predates #3540, so the CLI fails on `cooperative_groups.h`. Every tag that carries the Dockerfile contains #3540.

Not validated: the real GHCR push, `GITHUB_TOKEN` package permissions, `gh attestation verify`, SBOM and attestation push on a hosted runner (`docker-build` neither pushes nor attests), the `/mnt` relocation branch, and a passing GPU smoke of a published image on either architecture.

## 5. Open Items and Risks

- **First usable image comes with the next release.** `v0.9.0-beta.3` and every earlier tag lack the Dockerfile and scripts, so they are skipped. The chart's committed default image `v0.9.0-beta.3-cuda13` (#3549) will never exist.
- **GHCR package visibility.** GitHub creates the container package private on its first push. A maintainer has to switch `ghcr.io/lablup/mlxcel` to public once in the package settings, or every unauthenticated pull fails with `denied`.
- **First real run is the test.** The attestation push, the SBOM scan of the arm64 image without QEMU and the disk peak while pushing will first run on a release.
- **Supply-chain items carried from #3484.** Base images are pinned by tag, not digest, and the chisel `.sha384` and release zip `.sha256` come from the same release as the files they check. `mode=max` provenance records the resolved base digests. setup-buildx pulls the BuildKit image by floating tag, and `sbom: true` pulls the syft scanner the same way.
- **Unqualified `ref:`.** Checkout takes a bare tag name, as elsewhere in `release.yml`; a branch named `vX.Y.Z` could shadow the tag. Only a writer can create one. A workflow-wide fix (`refs/tags/` or a tag ruleset) is left open.
- **Promotion failure edge.** A stable tag whose promotion failed still counts as the newest stable for later lower tags, so they do not move `latest-cuda13`. This is the accepted side of avoiding the out-of-order race.
- The `docker` path filter does not include `ci.yml`, so a change to the `docker-build` job alone does not trigger it.

## 6. Learning Points

- When a release is published as a prerelease and promoted later, the prerelease flag on the event is not a reliable stable signal. Deciding from the tag format plus the promotion job's result avoids that ambiguity.
- Moving tags are a race between concurrent releases. Applying them last, from state read at that moment, and only by retagging an existing index (`imagetools create`) keeps the decision close to the action and does not rebuild anything.
- A Dockerfile whose `RUN` steps only run build-platform tools can produce foreign-architecture images without QEMU, which keeps cross builds fast on hosted runners.
- Keeping the tag rule in a standalone script with its own tests makes it reviewable and mutation-testable outside the workflow.
