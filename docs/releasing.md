# Releasing mlxcel

Maintainer checklist for cutting a release from `lablup/mlxcel`. Releases are tagged and published from this repository; there is no separate release repository. Versions are semver (`0.10.0`, `0.10.0-beta.1`).

## Which tag to compare against

- A pre-release (`-alpha.N`, `-beta.N`, `-rc.N`) is compared against the previous non-canary tag, stable or pre-release.
- A stable release is compared against the previous stable tag, and its changelog section replaces the pre-release sections of the same line.

## Steps

All of these land in one `chore(release): prepare vX.Y.Z` commit on `main`.

1. Bump the versions with `make bump-version VERSION=X.Y.Z`. It sets the root `mlxcel` crate, every version-tracking workspace crate (`mlxcel-core`, `mlxcel-mlx-pin`, `mlxcel-model-spec`, `mlxcel-surgery`, `mlxcel-xla`) and the Helm chart's `version` and `appVersion`, then syncs `Cargo.lock`. `make verify-versions` checks the result.
2. Regenerate the recipes registry with a release build: `make recipes-registry` on macOS, `make recipes-registry RELEASE_FEATURES=cuda` on Linux (about 23 minutes on GB10). It writes `recipes/registry/<version>.json` from `mlxcel arch --json` and repoints `recipes/registry/CURRENT`. Compare the family list with the previous snapshot; a family that disappears needs an explanation.
3. Add the `## [vX.Y.Z] - YYYY-MM-DD` section to `CHANGELOG.md` above the previous release, and its compare link (`[vX.Y.Z]: https://github.com/lablup/mlxcel/compare/<previous>...vX.Y.Z`) above the previous link at the bottom. Every Known Issues entry cites an open issue.
4. Update the release pointers. Grep the tree for the previous tag and the previous minor line rather than trusting this list:
   - [Current main highlights](../CHANGELOG.md#current-main-highlights): update the version and the highlights for the new release.
   - `CITATION.cff`: `version` and `date-released`.
   - `.github/ISSUE_TEMPLATE/bug_report.yml`: the version placeholder.
   - `docs/distributed.md` and `src/distributed/cluster_handshake.rs`: the note that the previous and new release cannot share a cluster.
   - `TECHNICAL_REPORTS/README.md`: the version example, when the minor line changes.
   - `SECURITY.md`: the supported line, only when a stable release opens a new minor line.
   - The first-release notes in `docs/docker.md`, `docs/kubernetes.md` and their Korean versions, when they name a release.
5. When the minor line changes, run `make reports-index` so the line that just shipped gets its `TECHNICAL_REPORTS/<X.Y>/README.md` index, and stage it with `git add -f`: `TECHNICAL_REPORTS/` is in `.gitignore`, so a plain `git add` skips it and `make verify-reports-index` still passes locally while CI's python tooling job fails.
6. Make sure the GitHub milestone for the next line exists, and close the finished one after a stable release.
7. Run the cheap gates (`make verify-versions`, `make verify-reports-index`, `python3 scripts/ci/check_binary_assets.py`, `cargo fmt --check`), commit, and push to `main`.
8. Build macOS the way the release does, without uploading: `gh workflow run release.yml --ref main -f targets=macos`, and wait for it to pass. The nightly builds for the runner's own macOS version, so only this run compiles the Metal kernels for the minimum version that `MACOSX_DEPLOYMENT_TARGET` sets.
9. Create an annotated tag (`git tag -a vX.Y.Z -m vX.Y.Z`) and push it.
10. Create the GitHub release as a draft (`gh release create vX.Y.Z --draft --title vX.Y.Z --notes-file <notes>`, plus `--prerelease` for alpha, beta and rc). The notes use the H3 sections New Features, Improvements, Bug Fixes, CI/CD Improvements, Technical Details, Dependencies, Breaking Changes and Known Issues, with `None` for an empty section.

## Publishing

`.github/workflows/release.yml` runs when the release is published, not when the tag is pushed. Publishing the draft starts the macOS, Linux CUDA (`x86_64` and `aarch64`) and Linux ROCm (`x86_64`) builds, attaches their archives (the macOS archive includes `mlx.metallib`, and the build fails if it is missing), generates the SBOM, and publishes the container images and the Helm chart. A run can also be started with `workflow_dispatch`; leaving `release_tag` empty builds without uploading, and Windows CUDA/ROCm builds run only via `workflow_dispatch` with `windows: true` or `targets: windows`.
