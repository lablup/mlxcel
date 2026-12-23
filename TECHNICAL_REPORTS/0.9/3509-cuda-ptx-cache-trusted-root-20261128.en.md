# Technical Report: PR #3509 - Let the CUDA PTX disk cache trust a container volume root

**Date**: 2026-11-28
**Status**: Merged as `ec87f9df7` (closes #3503; part of epic #3488). 20 files, +2230 / -87. Validated on GB10 and on macOS host tests; not run in a real Kubernetes pod, a minimal image, or a Windows build
**Languages**: Rust, C++, Python
**Risk Level**: Low

## Executive Summary

The CUDA kernel (PTX) disk cache refused any cache directory under a group- or other-writable path component. A Kubernetes volume root is root-owned `0777`, or group-writable through `fsGroup`, so in a pod the cache was always off and every pod start compiled its kernels again. The PR adds two trust rules. Rule 1 (no opt-in) lets a component pass that only its group can write when that group is the process's effective gid and is provably private. Rule 2 (opt-in, `MLXCEL_CACHE_TRUSTED_ROOT=<absolute dir>`) names an ancestor whose owner and mode are not judged, and descends below it with `openat(O_NOFOLLOW)`, requiring every component to be a directory owned by the current user with no group or other write (created `0700` when missing). On GB10 with Qwen3-4B-4bit, a second start under either kind of root reaches the first token in about 2 s against about 18 s cold, while `main` refuses both roots.

## 1. Problem Statement

The existing trust walk protects the PTX cache against another account planting or swapping compiled kernels: if any component of the cache path is writable by a group or by others, the cache is disabled with `mlxcel: CUDA kernel disk cache disabled: <root> is group- or other-writable`. That rule is right for a shared host, but it cannot tell a hostile shared directory from a container volume. `emptyDir`, local-path and NFS volume roots are expected to be `0777` owned by root (not checked on a cluster in this PR), and `fsGroup` makes them group-writable. A nonroot container cannot chmod them. The result for the container image of epic #3488 was that the cache never activated and each pod paid the full JIT cost at every start (about 16 s of an 18 s time to first token on GB10 for Qwen3-4B-4bit).

## 2. Change Summary

Paths starting with `overlays/` are under `src/lib/mlxcelverse/`, and `mlxcel-core/` is `src/lib/mlxcel-core/`.

| File | Change |
|---|---|
| `overlays/cuda/mlx/backend/cuda/ptx_cache_trust.h` (new, +375) | The POSIX trust rules, moved out of `jit_module.cpp` so a host test can run them without a GPU. Holds the Rule 1 group check and the Rule 2 `openat(O_NOFOLLOW)` descent. |
| `overlays/cuda/mlx/backend/cuda/jit_module.cpp` | Rule 2 keeps the cache directory's descriptor, opens the device subdirectory from it, and reads, publishes, discards and sweeps entries through that descriptor. Stores the trusted gid set by `set_ptx_cache_trusted_group`. The Windows publish branch was restructured without a behavior change. |
| `overlays/cuda/mlx/backend/cuda/ptx_cache_dir.h` | New refusal reason below a trusted root: `<path> cannot be created (<error>)`. |
| `mlxcel-core/cpp/mlx_cxx_bridge.h`, `mlx_cxx_ext.cpp`, `src/lib.rs` | cxx-bridge setter `set_ptx_cache_trusted_group(gid: i64)`. `ensure_persistent_ptx_cache` passes the effective gid only when `private_group::own_group_is_private()` proves no other account is in the group, otherwise `-1`, and calls it before the `MLX_PTX_CACHE_DIR` early return. |
| `mlxcel-core/src/ptx_cache_dirs.rs` | `ptx_cache_trusted_gid`; with `MLXCEL_CACHE_TRUSTED_ROOT` set, the Rust side leaves directory creation to the overlay. |
| `tests/cuda_ptx_cache_trust/trusted_root.rs` (new), `pinned_dir.rs` (new), `entries.rs`, `tests/cuda_ptx_cache_trust.rs` | GPU tests through a real kernel, 13 new scenarios. |
| `scripts/mlxcelverse/cuda_runtime_dir_test.*` | Host test of the rules against real directories, run by CI job `overlay-host-tests`. |
| `scripts/bench/ptx_cache_trust_ttft.py` (new), `docs/benchmark_results/ptx-cache-trust-gb10-2026-11-28.md` (new) | TTFT harness with hit attribution, and the GB10 record. |
| `docs/environment-variables.md`, `docs/installation.md` | `MLXCEL_CACHE_TRUSTED_ROOT`, the two rules, the recommended layout and the residuals. |

The PR records the rule for #3484 and #3486: use `MLXCEL_CACHE_DIR=/cache/mlxcel` with `MLXCEL_CACHE_TRUSTED_ROOT=/cache`, not `MLXCEL_CACHE_DIR=/cache`, so the model store does not sit next to `cuda-ptx` directly in the trusted root.

## 3. Technical Decisions

- **Rule 1 trusts only a provably private group.** Group write is harmless only if nobody else is in the group. `own_group_is_private()` reads `/etc/nsswitch.conf`, `/etc/passwd` and `/etc/group` and fails closed when it cannot prove that. It cannot see groups given by the pod spec (`fsGroup`, `runAsGroup`, `supplementalGroups`), so the chart must not give those to a container running as another uid on the cache volume.
- **Rule 2 is a descriptor descent, not a flag on the canonical-path walk.** A canonical-path walk with relaxed checks would accept `<root>/cuda-ptx` after it was replaced by a symlink to another directory the user owns. Descending component by component with `openat(O_NOFOLLOW)` from the root, checking each descriptor with `fstat`, and then keeping the cache directory's descriptor means every later read and publish happens in the tree that was checked.
- **Root ownership does not count below a trusted root.** The strict walk accepts components owned by root or by the current user. Below a trusted root every component must be owned by the current user, so the only directories trusted there are ones this account created (`0700`) or already owns with no group or other write.
- **An unusable value degrades to the strict walk.** A relative path, a path that cannot be resolved, a non-directory, or a root that is not an ancestor of the cache path prints `mlxcel: MLXCEL_CACHE_TRUSTED_ROOT ignored: <reason>` once and keeps the old behavior, so a misconfiguration never widens trust.
- **Rules in a header the host test can include.** Moving them to `ptx_cache_trust.h` lets CI check them on real directories without a GPU. Four deliberate rule breaks each fail that test.

## 4. Verification

- macOS: host test script (four deliberate rule breaks fail it), `cargo test --release -p mlxcel-core ptx_cache_dirs::`, clippy on `mlxcel-core`, fmt, env-var and native-env checkers.
- GB10, `--features cuda`: `tests/cuda_ptx_cache_trust.rs` under the GPU lock, 30 passed (13 new), including a symlink planted at the first component below the trusted root, a group-writable and a root-owned directory below it, a group-writable entry, the stale-temporary sweep through the pinned descriptor, and each unusable value of the variable.
- GB10, `mlxcel-server`, Qwen3-4B-4bit, five runs per cell, host load 3.7 to 8.0. A warm run counts as a hit only if it prints no JIT notice and writes no cache file; the harness refuses to print a table otherwise. Medians, start to first token:

| Arm | Binary | Volume root | Environment | Cache | Seconds |
|---|---|---|---|---|---|
| A cold | branch | `root:root 0777` | `MLXCEL_CACHE_TRUSTED_ROOT=<root>` | accepted | 17.98 |
| A warm | branch | `root:root 0777` | same | hit | 2.10 |
| B cold | branch | `root:1000 2775` | none (Rule 1) | accepted | 17.96 |
| B warm | branch | `root:1000 2775` | none (Rule 1) | hit | 1.99 |
| C | branch | `root:root 0777` | no opt-in | refused | 18.13 |
| D | main | `root:root 0777` | `MLXCEL_CACHE_TRUSTED_ROOT=<root>` | refused | 17.35 |
| E | main | `root:1000 2775` | none | refused | 19.51 |

- The recommended layout (`MLXCEL_CACHE_DIR=<root>/mlxcel`, two runs per cell): cold 18.16 s, warm 1.99 s.
- The absolute times come from a loaded host. The cold-to-warm ratio (about 9x) is well outside the spread within any cell, and the hit signals do not depend on load.

## 5. Open Items and Risks

- **Rule 2 residual (documented).** Another uid that can write the trusted root, or a directory above it, can rename a sibling directory the user owns into the cache's first component before the process first resolves the cache. The owner checks pass and files there named like cache entries would load. The recommended layout removes the practical case; no in-code mitigation was found.
- **Rule 1 pins nothing (documented, not fixed).** A group member the proof cannot see can do the same swap, also while the process runs. Options not taken: run the pinned descent below the topmost Rule 1 component, or limit Rule 1 to ancestors above the cache directory as #3248 did.
- **`fsGroupChangePolicy: Always` not checked.** The kubelet's recursive relabel at each mount may make directories and entries group-writable, which both rules then refuse or miss. `OnRootMismatch` or no `fsGroup` on the cache volume would avoid it. Unverified.
- **Not run:** a real Kubernetes pod (the actual owner and mode of `emptyDir`, local-path and NFS roots were shaped by hand, not observed), a minimal image where Rule 1 fails closed, a Windows build, any GPU other than GB10, any model other than Qwen3-4B-4bit, and a quiet host.
- **Windows branch** of `jit_module.cpp` is compiled by no CI job; its restructuring was checked by reading only.
- **Post-review changes** (kept descriptor, descriptor sweep, Rust-side skip) were tested but not reviewed a second time.
- The ROCm follow-up was filed later as #3527 and landed in #3530.

## 6. Learning Points

- A permission check that walks a path and then uses the path by name has a check-to-use gap. Holding the checked descriptor and doing all later I/O relative to it (`openat`, `renameat`, `unlinkat`) removes the gap for everything below that descriptor.
- `O_NOFOLLOW` applies only to the last component of the path it opens. A descent that opens one component at a time with `O_NOFOLLOW` applies it to every component.
- An opt-in that relaxes a security rule should fail toward the strict rule on any invalid value, and say so once on stderr.
- Cache hit attribution should come from signals that move only one way (a JIT notice, files written), not from timing.
