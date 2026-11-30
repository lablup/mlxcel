# mlxcel Helm chart

Runs `mlxcel-server` from the `ghcr.io/lablup/mlxcel` CUDA image on a Kubernetes GPU node: one pod, one GPU, an OpenAI and llama-server compatible API on port 8080.

```bash
kubectl create secret generic mlxcel-api-key --from-literal=api-key="$(openssl rand -hex 24)"
helm install llm oci://ghcr.io/lablup/charts/mlxcel --version X.Y.Z \
  --set apiKey.existingSecret=mlxcel-api-key
kubectl port-forward svc/llm-mlxcel 8080:8080
curl http://127.0.0.1:8080/health
```

Each mlxcel release publishes the chart with `version` and `appVersion` equal to the release version (no leading `v`), so its default image `ghcr.io/lablup/mlxcel:v<appVersion>-cuda13` is the image of that release. Prerelease charts need an explicit `--version` or `--devel`. Installing from a source checkout (`helm install llm charts/mlxcel`) uses the checkout's `appVersion`, whose image may not be published; set `image.tag` there. The operator guide is `docs/kubernetes.md` in the repository.

The defaults download `mlx-community/Qwen3-4B-4bit` into a 50Gi PVC and serve it on one `nvidia.com/gpu`. The node needs the NVIDIA device plugin; set `runtimeClassName` (for example `nvidia`) when the NVIDIA runtime is not the node default.

## Model modes

Exactly one mode renders; any other combination fails `helm install` with a message naming the value to fix.

| Mode | Values | What runs |
|---|---|---|
| Download (default) | `model.name`, `model.source: hf`, optional `model.revision`, `model.hfToken.existingSecret` | A `download` initContainer runs `mlxcel-server download <name> --models-dir /models` (files already present are skipped), then the server starts with `--model <name> --offline`. |
| Pre-populated volume | `model.name`, `model.source: pvc` | The snapshot must already be at `/models/<owner>/<name>`; the server starts offline and exits with an error if it is missing. |
| Router | `router.enabled: true`, `router.modelsDir`, `router.modelsMax`, `model.name: ""` | `--models-dir` and `--models-max`; see `docs/server-features.md` in the repository. `HF_TOKEN` goes to the server here, since the router downloads (`POST /models`) and deletes (`DELETE /models`) models on request; with `model.hfToken` the chart therefore requires `apiKey.existingSecret`. |

In `hf` mode the download step contacts the HuggingFace API on every pod start before it skips the files already present, so a HuggingFace outage or a cluster without internet access blocks a restart; switch to `model.source: pvc` once the volume is populated if that matters.

`model.revision` is passed to the download only. The server resolves `/models/<owner>/<name>` without a revision, so changing `model.revision` on a volume that already holds the model does not fetch the new revision (files with the same names are skipped); delete the snapshot directory or use a new volume.

The download initContainer uses the same image, and its binary links the NVIDIA driver library, so by default it gets the server's `resources` (and therefore the GPU runtime); kubelet hands the same device on to the server container. Set `model.download.useServerResources: false` and `model.download.resources` to change that.

## Volumes and the kernel cache

| Mount | Values | Default |
|---|---|---|
| `/models` | `models.persistence.{existingClaim,size,storageClass,accessModes,annotations}` | 50Gi PVC (`size: ""` gives an emptyDir) |
| `/cache` | `cache.persistence.*`, `cache.emptyDir.sizeLimit` | emptyDir |
| `/tmp` | `tmp.sizeLimit` | 1Gi emptyDir |
| `/dev/shm` | `shm.sizeLimit` | 8Gi memory-backed emptyDir |

`/cache` is `HOME` and holds the compiled CUDA kernel cache at `/cache/mlxcel` (`MLXCEL_CACHE_DIR`, with `MLXCEL_CACHE_TRUSTED_ROOT=/cache`). The emptyDir default survives container restarts but not pod replacement: a `Recreate` upgrade, an eviction or a reschedule starts with an empty cache and compiles every kernel again, which lengthens that start. To keep the cache, set `cache.persistence.size` (the chart creates a PVC) or `cache.persistence.existingClaim`. This is the recommended setting for production.

The kernel cache refuses directories other users could write. The chart keeps it usable without any root step:

- Every container, the download initContainer included, runs as `65532:65532` with `fsGroup: 65532`, so volume roots are writable without an init `chown`. There is no root container and no values switch that adds one.
- `/cache` itself is the trusted root, so a root-owned, group- or world-writable volume root is accepted (an emptyDir root is `2777 root:65532`; a `local` PV with `fsGroup` is `2775 root:65532`; kind's `local-path` hostPath PV is `777 root:root`). Everything below it is created `0700` by the server and owner-checked.
- `fsGroupChangePolicy: OnRootMismatch` is the default. With `Always`, kubelet re-applies group write to everything on the volume at each mount (measured on kind: directories `2770`, entries `660`). Below the trusted root the cache accepts only directories and entries no group can write, so from the second pod on the cache would be refused with `CUDA kernel disk cache disabled` and every kernel compiled again (from the cache rules in the source; not observed with the server).
- Mount the cache volume into no other workload. Another uid that can write the volume root can only turn the cache off or cold, but a workload running as the same uid passes every owner check below the root and could plant compiled kernels the server loads; 65532 is also the default uid of distroless images. For the same reason do not reuse a cache PVC across releases you do not control. Group sharing (`fsGroup`, `runAsGroup`, `supplementalGroups`) does not open the cache while `MLXCEL_CACHE_TRUSTED_ROOT` is set, because everything below the root must be unwritable by its group, but keep those private to the pod anyway.

`HF_HOME` and `HF_HUB_CACHE` point into the model volume (`/models/.huggingface`). With `HOME=/cache`, the model resolver would otherwise look for a HuggingFace cache snapshot under `/cache/.cache/huggingface/hub` before `/models`. It refuses a snapshot that another account can write or redirect the lookup to (skipped with a warning); pointing `HF_HOME` into `/models` also keeps the cache volume out of model resolution altogether. The `download` initContainer writes the model to `/models/<owner>/<name>`, never into the HuggingFace cache.

## Probes and shutdown

With `--model`, the server binds its port only after the model is loaded and warmed up: probes see connection refused until then, then `200`. The `startupProbe` (`/health`, every 10 s, 180 failures) gives that a 30 minute budget; raise `startupProbe.failureThreshold` for larger models or slow downloads in `pvc` mode (the `hf` download runs in the initContainer, outside the probe budget). Readiness (every 10 s, 3 failures) and liveness (every 30 s, timeout 10 s, 6 failures) also use `/health`, which needs no API key. In router mode `/health` answers `200` as soon as the router listens, so Ready says nothing about model loads.

On SIGTERM the server drains in-flight requests for `server.shutdownTimeoutSeconds` (default 30, `MLXCEL_SHUTDOWN_TIMEOUT`) and then joins its model workers. `terminationGracePeriodSeconds` is `shutdownTimeoutSeconds + server.terminationGraceExtraSeconds` (default 45). The worker join is bounded at 120 s (150 s in router mode) but normally takes seconds; set `server.terminationGracePeriodSeconds` explicitly if your models take longer to unload. It must exceed the drain timeout.

The Deployment uses `strategy: Recreate` with one replica: a rolling update would wait forever when the new pod needs the only GPU or the `ReadWriteOnce` volume the old pod still holds. An upgrade therefore has downtime for the length of a model load. `pdb.enabled` adds a PodDisruptionBudget with `minAvailable: 1`, which with one replica blocks node drains until it is removed.

## API key, metrics and ingress

- `apiKey.existingSecret` / `apiKey.key` sets `LLAMA_API_KEY`. Without it the API is open to anything that can reach the Service; NOTES.txt warns about this.
- `metrics.enabled` adds `--metrics`. `/metrics` requires the API key when one is set.
- `metrics.serviceMonitor.enabled` renders a `monitoring.coreos.com/v1` ServiceMonitor on port `http`, path `/metrics`, with `bearerTokenSecret` taken from `apiKey` (or `metrics.serviceMonitor.bearerTokenSecret`). The secret key must hold a single API key.
- `ingress.enabled` renders a `networking.k8s.io/v1` Ingress. Streaming responses need a long proxy read timeout on most controllers.

## Pass-through

`extraArgs` is appended to the server arguments and `extraEnv` to its environment, for any llama-server flag or `LLAMA_ARG_*` variable. `extraEnv` (and `model.download.extraEnv`) may not repeat a variable the chart sets itself (`LLAMA_ARG_HOST`, `LLAMA_ARG_PORT`, `HOME`, `MLXCEL_*` paths, `HF_HOME`, `HF_HUB_CACHE`, `MLXCEL_SHUTDOWN_TIMEOUT`, `LLAMA_API_KEY`, `HF_TOKEN`): server-side apply rejects duplicate names, so rendering fails with a pointer to the dedicated value.

## Security context

The pod and every container satisfy the `restricted` Pod Security Standard: `runAsNonRoot`, uid and gid 65532, `seccompProfile: RuntimeDefault`, `allowPrivilegeEscalation: false`, all capabilities dropped, a read-only root filesystem, no service account token and no service link variables. The container security context is fixed; `podSecurityContext` can change the uid, gid and `fsGroup`, but a zero uid, gid or `fsGroup`, or `runAsNonRoot: false`, fails rendering.

## Testing

`ci/*-values.yaml` cover the pvc, hf, router, metrics-with-key, ingress and kind (no GPU) cases. From the repository root:

```bash
helm lint charts/mlxcel
ct lint --config charts/ct.yaml --charts charts/mlxcel
python3 scripts/ci/check_helm_chart.py          # helm template + kubeconform + chart invariants
scripts/ci/check_helm_chart_kind.sh             # restricted Pod Security admission on the current cluster
```
