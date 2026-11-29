# Helm chart validation on kind (2026-11-29)

Issue: [#3486](https://github.com/lablup/mlxcel/issues/3486), epic [#3488](https://github.com/lablup/mlxcel/issues/3488). Questions: does the default `charts/mlxcel` render pass the `restricted` Pod Security Standard, and what ownership and mode do `/cache` volume roots and the cache entries below them get under `fsGroup: 65532` with each `fsGroupChangePolicy`.

## Setup

- macOS arm64 host, Docker 29.8.2, kind v0.33.0 (Kubernetes v1.37.0, single node), Helm v4.3.2 locally and v3.16.4 inside `quay.io/helmpack/chart-testing:v3.15.0`, kubeconform v0.8.0.
- No GPU. The chart's image (`ghcr.io/lablup/mlxcel:v0.9.0-beta.3-cuda13`) is not published yet, so no pod ran mlxcel.
- Volume probe: `busybox:1.37` pods with `runAsUser/runAsGroup/fsGroup: 65532`. Pod 1 runs `umask 077; mkdir -p /cache/mlxcel/cuda-ptx; echo x > /cache/mlxcel/cuda-ptx/e.ptx` (the modes the server creates) and prints `stat -c '%a %u:%g'`; it is then deleted and pod 2 mounts the same volume and prints the same stats. One run per cell; the results are deterministic kubelet behavior, not timings.

## Restricted Pod Security admission

`scripts/ci/check_helm_chart_kind.sh` on a namespace labelled `pod-security.kubernetes.io/enforce=restricted` and `warn=restricted`:

- Control: `kubectl run` of a pod with no security context was rejected (`violates PodSecurity "restricted:latest"`).
- Releases with `ci/kind-values.yaml` (GPU limit 0, 1Gi models PVC; security context identical to the defaults): default (`model.source: hf`, with the `download` initContainer), `ci/hf-values.yaml`, `model.source: pvc` with a cache PVC, and `ci/router-values.yaml`. Each Pod object was created, with no FailedCreate event and no Pod Security warning from the install or from a server-side dry run of the manifest.

## `/cache` root and entries under `fsGroup: 65532`

| Volume | Policy | Root | `/cache/mlxcel`, `cuda-ptx` (pod 1) | `e.ptx` (pod 1) | Dirs in pod 2 | `e.ptx` in pod 2 |
|---|---|---|---|---|---|---|
| emptyDir | OnRootMismatch | `2777 0:65532` | `2700 65532:65532` | `600` | (new pod, empty) | (empty) |
| emptyDir | Always | `2777 0:65532` | `2700 65532:65532` | `600` | (new pod, empty) | (empty) |
| local-path PVC (kind default class, a `hostPath` PV) | OnRootMismatch | `777 0:0` | `700 65532:65532` | `600` | `700` | `600` |
| local-path PVC | Always | `777 0:0` | `700 65532:65532` | `600` | `700` | `600` |
| `local` PV (root created `755 0:0`) | OnRootMismatch | `2775 0:65532` | `2700 65532:65532` | `600` | `2700` | `600` |
| `local` PV | Always | `2775 0:65532` | `2700 65532:65532` | `600` | `2770` | `660` |

- kubelet does not apply `fsGroup` to kind's `local-path` volumes (`hostPath`, `DirectoryOrCreate`), so both policies look the same there and the root is world-writable `0777`.
- On a volume type that supports ownership management (`local`), `Always` re-applies group read and write to every existing file on the next mount: cache directories become `2770` and entries `660`. Per the cache rules (`MLXCEL_CACHE_TRUSTED_ROOT` requires every directory below the root to be unwritable by group and others, and an entry with group write is not loaded), the server would refuse that cache and compile every kernel on each later start; this follows from the source and was not observed with the server. `OnRootMismatch` left the entries as created. The chart defaults to `OnRootMismatch`.
- Every root seen here is root-owned and group- or world-writable, which the cache trust rule refuses unless the root is trusted. The chart sets `MLXCEL_CACHE_TRUSTED_ROOT=/cache` with `MLXCEL_CACHE_DIR=/cache/mlxcel`, so only the root is waived and the `0700` directories below it stay owner-checked.

## Not measured

- Any GPU pod: the default pod becoming Ready on `mlx-community/Qwen3-4B-4bit`, the absence of a `CUDA kernel disk cache disabled` line, PTX reuse after a container restart and after pod replacement with a cache PVC, and cold or warm time to Ready. No Kubernetes cluster with a GPU was available (the GB10 host has Docker and the NVIDIA container toolkit but no Kubernetes, and kind with GPUs would need a host runtime configuration change).
- Whether kubelet reuses the `download` initContainer's GPU for the server container on a real device plugin; this follows from kubelet's documented init-container device reuse but was not observed.
- An in-cluster `mlxcel-server download`, including whether it writes anywhere outside `/models`, `/cache` and `/tmp`.
- The server's reaction to the `Always` relabel (expected: the `disk cache disabled` notice).
- Provisioners other than kind's `local-path` and a hand-made `local` PV (cloud CSI drivers, NFS).
