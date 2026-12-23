# Technical Report: PR #3549 - Add Helm chart for mlxcel-server

**Date**: 2026-11-29
**Status**: Merged (closes #3486), squash commit `0ecb30f4`. Part of epic #3488. Validated by lint, template checks and kind admission only; no pod ran mlxcel and no GPU node was available
**Languages**: Python, Shell, YAML
**Risk Level**: Medium (new deployment surface; no Rust code changed)

## Executive Summary

The PR adds `charts/mlxcel`, a Helm chart that runs `mlxcel-server` on one GPU node, and a `helm-chart` CI job. It renders one replica with `strategy.type: Recreate`, a Service, an optional Ingress, PodDisruptionBudget and ServiceMonitor, a PVC for `/models`, and either an emptyDir (default) or a PVC for `/cache`. Every container, including the download initContainer, runs as 65532:65532 with `fsGroup: 65532` and `fsGroupChangePolicy: OnRootMismatch`, and the default render is admitted under the `restricted` Pod Security Standard on kind.

The chart moves the HuggingFace cache to `/models/.huggingface`, which closes the `/cache` model substitution path found in the #3543 review for chart users.

## 1. Problem Statement

#3486 is the Kubernetes unit of epic #3488. The image from #3543 runs as a non-root uid with a PTX kernel cache that owner-checks its entries under a trusted root (#3503). The chart had to keep that cache usable on volumes whose root ownership and mode depend on the provisioner, without adding a root container, and pass the `restricted` Pod Security Standard. It also had to avoid the #3543 finding: with `HOME=/cache`, the resolver reads `/cache/.cache/huggingface/hub` before `/models` without an owner check.

## 2. Change Summary

26 files, +1667 / -0.

| Area | Change |
|---|---|
| `charts/mlxcel/Chart.yaml` | apiVersion v2, `version` and `appVersion` `0.9.0-beta.3`, `kubeVersion >=1.25.0-0`. |
| `charts/mlxcel/values.yaml`, `values.schema.json` | Image `ghcr.io/lablup/mlxcel`, tag defaulting to `v<appVersion>-cuda13`. `models.persistence` (50Gi PVC by default), `cache.persistence` (emptyDir by default), `/tmp` emptyDir, memory-backed `/dev/shm` (8Gi). GPU limit `nvidia.com/gpu: 1`. Pod security context `runAsNonRoot`, 65532 for user, group and `fsGroup`, `OnRootMismatch`, `RuntimeDefault` seccomp. |
| `charts/mlxcel/templates/` | Deployment, Service, Ingress, PDB, PVC, ServiceMonitor, `_helpers.tpl` (validation), `NOTES.txt`. |
| `charts/mlxcel/ci/*-values.yaml` | `hf`, `pvc`, `router`, `ingress`, `metrics-with-key` and `kind` value sets. |
| `charts/mlxcel/README.md`, `docs/installation.md` | Chart guide; one-line pointer from the installation guide. |
| `scripts/ci/check_helm_chart.py` | Template matrix, kubeconform, chart invariants and rejection cases. |
| `scripts/ci/check_helm_chart_kind.sh` | kind install under `enforce=restricted` with a negative control pod. |
| `.github/workflows/ci.yml` | `helm-chart` job on `charts/**`: `helm lint --strict`, `ct lint`, kubeconform, kind install. |
| `docs/benchmark_results/helm-chart-kind-2026-11-29.md` | kind record of admission and volume modes. |

Three model modes, exactly one per release, otherwise rendering fails with a message naming the value:

- `model.source: hf` (default): a `download` initContainer runs `mlxcel-server download <name> --models-dir /models` (present files are skipped), then the server starts with `--model <name> --offline`.
- `model.source: pvc`: the snapshot is already under `/models`.
- `router.enabled`: `--models-dir` and `--models-max`.

## 3. Technical Decisions

- **No root container and no permission switch.** The chart has no root init step and no values key that adds one (#3486 ruled out a `cache.fixPermissions` value). Volume roots are made writable by `fsGroup: 65532`, and the cache relies on the #3503 rules: the `/cache` root is trusted through `MLXCEL_CACHE_TRUSTED_ROOT=/cache`, and everything below it is created and owner-checked by the server. The container security context is fixed (`readOnlyRootFilesystem`, `allowPrivilegeEscalation: false`, all capabilities dropped), and the templates reject uid, gid or `fsGroup` 0 even with schema validation skipped.
- **`fsGroupChangePolicy: OnRootMismatch`.** On a hand-made `local` PV in kind, `Always` relabeled server-style entries on remount to `2770` directories and `660` files, while `OnRootMismatch` kept `2700`/`600`. The cache rules refuse group-writable entries below the trusted root, so `Always` would disable the cache from the second pod on. This conclusion follows from the source; the server was not run against it.
- **emptyDir cache by default, PVC recommended.** By maintainer decision the cache defaults to an emptyDir. An emptyDir survives container restarts but not pod replacement (a `Recreate` upgrade, eviction or rescheduling), so kernels are recompiled on every new pod. `values.yaml` and the README say to set `cache.persistence.existingClaim` or `size` to keep them.
- **HuggingFace cache under `/models`.** `HF_HOME` and `HF_HUB_CACHE` point into `/models/.huggingface`, and `extraEnv` may not repeat a chart-set name, so a writable cache volume cannot substitute the model. The router skips dot directories, so it never lists `.huggingface`.
- **`--offline` server, token only in the initContainer.** In model mode only the initContainer fetches, `HF_TOKEN` never reaches the server, and `--revision` goes to the download only (a revision-qualified `-m` would skip the `/models` store in the resolver).
- **initContainer inherits the GPU limit.** The binary links the NVIDIA driver library, so the download container gets the server's `resources`; kubelet is expected to hand the same device on to the server container (documented kubelet behavior, not observed). `model.download.useServerResources: false` overrides it.
- **Router mode with an HF token requires an API key.** The router's `POST /models` and `DELETE /models` are open without a key, so a token given to the router could be spent by any client reaching the Service. Rendering fails for `router.enabled` with `model.hfToken.existingSecret` and no `apiKey.existingSecret` (security review, HIGH, fixed before merge).
- **`enableServiceLinks: false`, `automountServiceAccountToken: false`.** A release named `mlxcel` would otherwise inject `MLXCEL_*` service variables into the server environment.
- **Probes on `/health`.** The startup probe allows 30 minutes (10 s period, 180 failures) because the server binds only after load and warmup. `/health` skips API-key auth. In router mode it returns 200 as soon as the router listens.

## 4. Verification

From the PR body and `docs/benchmark_results/helm-chart-kind-2026-11-29.md`.

- `helm lint --strict` on the default and every `ci/*-values.yaml`, and `ct lint` (chart-testing v3.15.0).
- `scripts/ci/check_helm_chart.py` under Helm 4.3.2 and Helm 3.16.4, with kubeconform v0.8.0 strict and the ServiceMonitor CRD schema.
- `scripts/ci/check_helm_chart_kind.sh` on kind v0.33.0 (Kubernetes v1.37.0): default (`hf`), `hf`, `pvc` and router releases admitted under `enforce=restricted`; the control pod was rejected. GPU limit 0 (`ci/kind-values.yaml`).
- Volume roots on kind: emptyDir `2777 0:65532`; `local-path` PVC `777 0:0` (a hostPath PV, kubelet applies no `fsGroup`); hand-made `local` PV `2775 0:65532`.
- actionlint 1.7.12; the `helm-chart` CI job passed after the PyYAML install was switched to `uv pip` (chart-testing-action puts a pip-less venv first on `PATH`).

Not validated: any GPU pod (Ready on Qwen3-4B, no cache refusal line, PTX reuse after a container restart and after pod replacement with a cache PVC, cold and warm time to Ready), device reuse from the initContainer to the server, and an in-cluster download. No Kubernetes cluster with a GPU was available, and the chart's image was not published, so no pod ran mlxcel.

## 5. Open Items and Risks

- **The committed default image does not exist.** `Chart.yaml` carries `0.9.0-beta.3`, so a chart installed from a source checkout defaults to `ghcr.io/lablup/mlxcel:v0.9.0-beta.3-cuda13`. That release predates the publish job (#3550), so the tag will never be published. The release workflow (#3554) sets `version` and `appVersion` from the tag at package time, so published charts point at existing images; the first one comes with the next release.
- **GPU acceptance criterion open.** The #3486 criterion for a GPU node (Ready on Qwen3-4B, no `CUDA kernel disk cache disabled` line, cache reuse) is unchecked.
- **`hf` mode needs the HuggingFace API on every start.** Each pod start calls the API before skipping present files, so an outage or a cluster without egress blocks a restart even when the snapshot is on the PVC. Workaround: `model.source: pvc`.
- **Router mode without a key.** In-cluster clients can still download public repos into the models volume and delete snapshots. Ingress, NodePort or LoadBalancer without a key exposes the API beyond the cluster; only `NOTES.txt` warns.
- **Same-uid workloads on the cache volume.** A workload running as 65532 (also the distroless `nonroot` default) passes every owner check and could plant kernels. The README and `values.yaml` say to mount the cache volume into no other workload.
- Smaller items from review: `router.modelsDir` is not checked to be under `/models`; kind and kubeconform downloads are version-pinned without checksums; the ServiceMonitor sends the bearer token over plain HTTP inside the cluster; provisioners other than kind `local-path` and a `local` PV (cloud CSI, NFS) were not checked.

## 6. Learning Points

- `fsGroup` makes volume roots writable without a root init container, but the effect depends on the volume type: kubelet does not apply it to hostPath-backed PVs such as kind's `local-path`.
- `fsGroupChangePolicy: Always` relabels existing files on every mount. Any component that refuses group-writable files will break on the second mount, which is why `OnRootMismatch` is the safer default for owner-checked caches.
- A Kubernetes Service named like the application injects `<NAME>_*` environment variables; `enableServiceLinks: false` keeps them out of an application that reads a prefix such as `MLXCEL_`.
- Validating rejections in the template (not only in `values.schema.json`) keeps them in force when users pass `--skip-schema-validation`.
