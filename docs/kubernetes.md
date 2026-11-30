# Running mlxcel on Kubernetes

[한국어](kubernetes.ko.md) | [Docker](docker.md) | [Installation](installation.md)

The Helm chart at `oci://ghcr.io/lablup/charts/mlxcel` runs `mlxcel-server` from the [CUDA container image](docker.md) on a Kubernetes GPU node: one Deployment with one replica, one pod, one GPU, and an OpenAI and llama-server compatible API on port 8080 behind a ClusterIP Service. This page covers installing and operating it. The full list of values, with their defaults, is the chart's own [README](../charts/mlxcel/README.md) (`helm show readme oci://ghcr.io/lablup/charts/mlxcel --version X.Y.Z`) and [`values.yaml`](../charts/mlxcel/values.yaml).

## Chart versions

The chart moves in lockstep with mlxcel: the release workflow packages it with `version` and `appVersion` both set to the release version without the leading `v`, and pushes it after the release's images are published. The chart's default image is therefore `ghcr.io/lablup/mlxcel:v<appVersion>-cuda13`, which exists for every published chart. A chart-only fix ships with the next release. Charts exist only for releases that published images, so the first one is the release after `v0.9.0-beta.3`.

| Release tag | Chart version | Default image |
|---|---|---|
| `vX.Y.Z` | `X.Y.Z` | `ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13` |
| `vX.Y.Z-rc.1` | `X.Y.Z-rc.1` | `ghcr.io/lablup/mlxcel:vX.Y.Z-rc.1-cuda13` |

```bash
helm show chart oci://ghcr.io/lablup/charts/mlxcel --version X.Y.Z
gh attestation verify oci://ghcr.io/lablup/charts/mlxcel:X.Y.Z --repo lablup/mlxcel
```

Helm treats a prerelease version as a development version: `helm install`, `helm pull` and `helm show` without `--version` pick the newest stable chart and skip prereleases, and while only prereleases are published they fail with `Could not locate a version matching provided version string`. Pass the exact `--version X.Y.Z-rc.1`, or `--devel` to accept the newest prerelease. Always pass `--version` in automation. A chart is published for every tag that published images, including a manual workflow run for a stable-looking tag and a release that was never promoted from prerelease, neither of which moves `latest-cuda13`; Helm still picks the highest stable semver, so a bare `helm install` can select a chart that the image tags do not call latest.

GitHub creates the `charts/mlxcel` package private on its first push, and the maintainers then make it public once in the package settings, as for the image. While it is private, `helm pull` answers `denied` or `unauthorized`; report it, or run `helm registry login ghcr.io` with a token that has `read:packages` and can see the package. A private image package shows up later, as `ImagePullBackOff` on the pod.

The chart in a source checkout (`charts/mlxcel`) carries the version of the last release preparation, which may not match a published image. Installing from a checkout is for chart development; set `image.tag` (or `image.digest`) to an image that exists.

## Prerequisites

- Kubernetes 1.25 or newer (the chart's `kubeVersion`).
- Helm 3.8 or newer, for OCI registries.
- GPU nodes with the NVIDIA driver, the NVIDIA container toolkit and the [NVIDIA device plugin](https://github.com/NVIDIA/k8s-device-plugin) (or the NVIDIA GPU Operator, which installs all three), so that nodes advertise `nvidia.com/gpu`. The driver must support the image's CUDA minor (13.0 on arm64, 13.5 on amd64); see [host requirements](docker.md#host-requirements).
- Where the NVIDIA runtime is not the node's default container runtime, a RuntimeClass for it (usually `nvidia`), set as `runtimeClassName`.
- A default StorageClass, or `models.persistence.storageClass`, for the 50Gi model volume the defaults create.

## Install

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

The defaults serve `mlx-community/Qwen3-4B-4bit` on one `nvidia.com/gpu`. Resources are named `<release>-mlxcel` (`llm-mlxcel` above). For anything beyond a couple of `--set` flags, keep the settings in a values file:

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

The `nodeSelector` label above is the one NVIDIA's GPU feature discovery sets; use whatever label your GPU nodes carry, plus `tolerations` if they are tainted. The 2Gi cache size is an example; the kernel cache's size per model has not been measured.

## Model sources

Exactly one mode renders; any other combination fails `helm install` with a message naming the value to fix.

| Mode | Values | What runs |
|---|---|---|
| Download (default) | `model.name`, `model.source: hf`, optional `model.revision`, `model.hfToken.existingSecret` | A `download` initContainer runs `mlxcel-server download <name> --models-dir /models`, skipping files already present, then the server starts with `--model <name> --offline`. |
| Pre-populated volume | `model.name`, `model.source: pvc`, usually `models.persistence.existingClaim` | The snapshot must already be at `/models/<owner>/<name>`; the server starts offline and exits with an error if it is missing. |
| Router | `router.enabled: true`, `router.modelsDir`, `router.modelsMax`, `model.name: ""` | `--models-dir` and `--models-max`; see [router mode](#router-mode). |

In `hf` mode the download step contacts the HuggingFace API on every pod start before it skips the files already present, so a HuggingFace outage or a cluster without internet access blocks a restart. Switch to `model.source: pvc` once the volume is populated if that matters. `model.revision` is passed to the download only: changing it on a volume that already holds the model does not fetch the new revision.

The download initContainer uses the same image and its binary links the NVIDIA driver library, so by default it gets the server's `resources`, GPU included; kubelet hands the same device on to the server container. `model.download.useServerResources: false` and `model.download.resources` change that.

## Storage and the kernel cache

| Mount | Values | Default | Survives |
|---|---|---|---|
| `/models` | `models.persistence.*` | 50Gi PVC (`size: ""` gives an emptyDir) | pod replacement |
| `/cache` | `cache.persistence.*`, `cache.emptyDir.sizeLimit` | emptyDir | container restarts only |
| `/tmp` | `tmp.sizeLimit` | 1Gi emptyDir | container restarts only |
| `/dev/shm` | `shm.sizeLimit` | 8Gi memory-backed emptyDir | container restarts only |

`/cache` is `HOME` and holds the compiled CUDA kernel cache at `/cache/mlxcel` (`MLXCEL_CACHE_DIR`, with `MLXCEL_CACHE_TRUSTED_ROOT=/cache`). With the emptyDir default, a `Recreate` upgrade, an eviction or a reschedule starts with an empty cache and compiles every kernel again, which lengthens that start. For production, set `cache.persistence.size` (the chart creates a PVC) or `cache.persistence.existingClaim`.

The kernel cache refuses directories that other users could write, since whoever can write it could plant compiled code the server loads. A refused cache is not an error: the server prints `mlxcel: CUDA kernel disk cache disabled: <directory> <reason>` and compiles every kernel on every start. `kubectl logs deploy/llm-mlxcel | grep 'disk cache'` shows it. The chart keeps the cache usable without any root step:

- Every container, the download initContainer included, runs as `65532:65532` with `fsGroup: 65532`, so volume roots are writable without an init `chown`. There is no root container.
- `/cache` itself is the trusted root, so a root-owned, group- or world-writable volume root is accepted. Everything below it is created `0700` by the server and owner-checked against uid 65532; each cache entry must be owned by 65532 with no group or other write access.
- `fsGroupChangePolicy: OnRootMismatch` is the default and should stay. With `Always`, kubelet re-applies group write to everything on a volume that supports ownership management at each mount, and the cache then refuses the group-writable directories and entries from the second pod on.

What kubelet did to `/cache` on kind v0.33.0 (Kubernetes v1.37) with `fsGroup: 65532`, from the [chart validation record](benchmark_results/helm-chart-kind-2026-11-29.md):

| Volume | Policy | Volume root | Cache directories in the next pod | Cache entry in the next pod |
|---|---|---|---|---|
| emptyDir | either | `2777 root:65532` | (new pod, empty) | (empty) |
| kind `local-path` PVC (hostPath) | either | `777 root:root` | `700`, unchanged | `600`, unchanged |
| `local` PV | `OnRootMismatch` | `2775 root:65532` | `2700`, unchanged | `600`, unchanged |
| `local` PV | `Always` | `2775 root:65532` | `2770` | `660` |

Every root seen there is root-owned and group- or world-writable, which is why the chart trusts the root and keeps the cache one level below it. The server's reaction to the `Always` row (the expected `disk cache disabled` notice) follows from the source and was not observed.

What the trusted root gives up, and what follows for the cache volume:

- Mount the cache volume into no other workload. Another uid that can write the volume root can only turn the cache off or cold, but a workload running as the same uid passes every owner check below the root and could plant compiled kernels; 65532 is also the default uid of distroless images. For the same reason, do not reuse a cache PVC across releases you do not control.
- Before the server first compiles or loads a kernel, a writer of the volume root could rename another directory owned by 65532 that sits directly in `/cache` into the cache's place. Nothing else of the chart's lives directly in `/cache`.
- Group sharing (`fsGroup`, `runAsGroup`, `supplementalGroups`) does not open the cache while the trusted root is set, because everything below the root must be unwritable by its group, but keep those private to the pod anyway.

The full rule is in the [`MLXCEL_CACHE_TRUSTED_ROOT`](environment-variables.md) entry.

### The HuggingFace cache

`HF_HOME` and `HF_HUB_CACHE` point into the model volume (`/models/.huggingface`). With `HOME=/cache`, the model resolver would otherwise look for a HuggingFace cache snapshot under `/cache/.cache/huggingface/hub` before `/models`. It refuses a snapshot that another account can write or redirect the lookup to, so on a group-writable cache volume such a snapshot is skipped with a warning; pointing the HuggingFace cache into the model volume keeps the cache volume out of model resolution altogether. The `download` initContainer writes the model to `/models/<owner>/<name>`, never into the HuggingFace cache, so the server resolves it from there. The chart rejects an `extraEnv` entry that tries to set them.

## GPU scheduling

`resources` defaults to `limits: {nvidia.com/gpu: 1}`; add CPU and memory requests that fit the model. The pod lands only on a node that advertises a free `nvidia.com/gpu`, so a pod stuck in `Pending` with `Insufficient nvidia.com/gpu` means the device plugin is missing or every GPU is taken. `runtimeClassName`, `nodeSelector`, `tolerations`, `affinity` and `priorityClassName` are passed through. One pod uses one GPU; multi-pod parallelism is not supported by the chart.

## Probes, upgrades and shutdown

With `--model`, the server binds its port only after the model is loaded and warmed up: probes see connection refused until then, then `200`. The `startupProbe` (`/health`, every 10 s, 180 failures) gives that a 30 minute budget; raise `startupProbe.failureThreshold` for larger models. The `hf` download runs in the initContainer, outside the probe budget. Readiness (every 10 s, 3 failures) and liveness (every 30 s, timeout 10 s, 6 failures) also use `/health`, which needs no API key. In router mode `/health` answers `200` as soon as the router listens, so Ready says nothing about model loads.

On SIGTERM the server drains in-flight requests for `server.shutdownTimeoutSeconds` (default 30, passed as `MLXCEL_SHUTDOWN_TIMEOUT`), then joins its model workers and exits 0. `terminationGracePeriodSeconds` is `shutdownTimeoutSeconds + server.terminationGraceExtraSeconds`, 45 s by default. The worker join is bounded at 120 s (150 s in router mode) but normally takes seconds; set `server.terminationGracePeriodSeconds` explicitly if your models take longer to unload. It must exceed the drain timeout.

The Deployment uses `strategy: Recreate`: a rolling update would wait forever when the new pod needs the only GPU or the `ReadWriteOnce` volume the old pod still holds. An upgrade therefore has downtime for the length of a model load, plus the kernel compilation when the cache is an emptyDir. `pdb.enabled` adds a PodDisruptionBudget with `minAvailable: 1`, which with one replica blocks node drains until it is removed.

## API key, exposure and metrics

- `apiKey.existingSecret` and `apiKey.key` set `LLAMA_API_KEY` from a Secret. Without it the API is open to anything that can reach the Service, and the install notes warn about it. With a key, only `/`, `/health` and `/v1/health` are public (plus the static `/webui` files when `--webui` is passed through `extraArgs`).
- The Service is `ClusterIP` by default. Do not change `service.type` to `LoadBalancer` or `NodePort`, or enable `ingress`, without an API key. `ingress.enabled` renders a `networking.k8s.io/v1` Ingress; streaming responses need a long proxy read timeout on most controllers.
- `metrics.enabled` adds `--metrics`. `/metrics` requires the API key when one is set.
- `metrics.serviceMonitor.enabled` renders a `monitoring.coreos.com/v1` ServiceMonitor (the Prometheus Operator CRD must exist) on port `http`, path `/metrics`, with `bearerTokenSecret` taken from `apiKey` or from `metrics.serviceMonitor.bearerTokenSecret`. That secret key must hold a single API key.

## Router mode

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

The router discovers checkpoints under `/models` and keeps at most `modelsMax` loaded; requests select one with the JSON `model` field. It can download (`POST /models`) and delete (`DELETE /models`) models on request, so `HF_TOKEN` goes to the server in this mode, and with `model.hfToken` set the chart requires `apiKey.existingSecret`. See [Multi-model router mode](server-features.md#multi-model-router-mode).

## Pass-through

`extraArgs` is appended to the server arguments and `extraEnv` to its environment, for any llama-server flag or `LLAMA_ARG_*` variable. `extraEnv` (and `model.download.extraEnv`) may not repeat a variable the chart sets itself (`LLAMA_ARG_HOST`, `LLAMA_ARG_PORT`, `HOME`, the `MLXCEL_*` paths, `HF_HOME`, `HF_HUB_CACHE`, `MLXCEL_SHUTDOWN_TIMEOUT`, `LLAMA_API_KEY`, `HF_TOKEN`): rendering fails with a pointer to the dedicated value.

```yaml
extraArgs: ["--ctx-size", "16384"]
extraEnv:
  - name: LLAMA_ARG_PARALLEL
    value: "4"
```

## Security context

The pod and every container satisfy the `restricted` Pod Security Standard: `runAsNonRoot`, uid and gid 65532, `seccompProfile: RuntimeDefault`, `allowPrivilegeEscalation: false`, all capabilities dropped, a read-only root filesystem, no service account token and no service link variables. `podSecurityContext` can change the uid, gid and `fsGroup`, but a zero uid, gid or `fsGroup`, or `runAsNonRoot: false`, fails rendering. Changing the uid away from 65532 means the image's account files no longer name it, which matters only if you also unset the trusted root.

## What has been validated

- `helm lint`, `ct lint`, and `helm template` of the default and every `ci/*-values.yaml` through `kubeconform` plus the chart invariants (`scripts/ci/check_helm_chart.py`), in CI.
- Admission under the `restricted` Pod Security Standard on kind, and the volume modes above ([record](benchmark_results/helm-chart-kind-2026-11-29.md)). kind has no GPU and the chart's image was not published, so no pod ran mlxcel.
- The release packaging: `scripts/ci/helm_chart_package_test.sh` packages the chart for stable, prerelease and manual-dispatch tags and checks that the packaged `version`, `appVersion` and every rendered `image:` agree with the image tag the release publishes. The package was pushed to a local OCI registry and read back with `helm show chart`, `helm pull` and `helm template` (Helm 3.22.1 and 4.3.2), including the prerelease behavior described above ([record](benchmark_results/helm-chart-oci-publish-2026-11-29.md)). `helm install` of that package from the local registry into a kind namespace enforcing the `restricted` Pod Security Standard created the pod with `ghcr.io/lablup/mlxcel:v<version>-cuda13` in both containers and no admission failure; the image does not exist, so the pod stayed `Pending`.

Not validated:

- Any GPU pod on Kubernetes: a pod becoming Ready on a model, `/v1/chat/completions` through the Service, the absence of a `disk cache disabled` line, kernel cache reuse after a container restart and after pod replacement with a cache PVC, and time to Ready. No Kubernetes cluster with a GPU was available.
- Whether kubelet reuses the download initContainer's GPU for the server container on a real device plugin, and an in-cluster download.
- A push to and pull from `ghcr.io`, the chart attestation, and the package visibility step: the publish job has not run for a release yet.
- Any `linux/amd64` container run (see [Docker](docker.md#what-has-been-validated)).
- Provisioners other than kind's `local-path` and a hand-made `local` PV (cloud CSI drivers, NFS).
