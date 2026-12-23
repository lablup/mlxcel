# Technical Report: PR #3530 - Let the ROCm hsaco disk cache trust a container volume root

**Date**: 2026-11-29
**Status**: Merged as `76599fcab` (closes #3527; part of epic #3488). 18 files, +1246 / -47. Validated on one ROCm host (gfx1151) with user-owned volume roots; root-owned roots, Windows, CUDA and Metal builds of the bridge change, multi-architecture hosts and a Kubernetes pod were not run
**Languages**: Rust, C++, Python, Shell
**Risk Level**: Low

## Executive Summary

The ROCm kernel (hsaco) disk cache had the same problem #3503 fixed for CUDA: it refused any cache directory under a group- or other-writable component, so on a Kubernetes volume root it was always off. The PR applies the two rules of #3509 to the ROCm cache on POSIX. Rule 1 lets a component pass that only its group can write when that group is the effective gid and provably private, handed over through a new `set_hsaco_cache_trusted_group` cxx-bridge setter called by `mlxcel_core::ensure_hsaco_cache_trust()` at startup. Rule 2 honors `MLXCEL_CACHE_TRUSTED_ROOT` with an `openat(O_NOFOLLOW)` descent and pinned descriptors. On gfx1151 both rules turn a refused cache into a hit; for the tested model this saves no measurable time, because it JIT-compiles only one module.

## 1. Problem Statement

The hsaco cache walk refused every directory under a group- or other-writable component, printing `mlxcel: ROCm kernel disk cache disabled: <root> is group- or other-writable`. On a root-owned `0777` volume, or a group-writable `fsGroup` volume, every pod start compiled its kernels again. #3509 fixed this for CUDA only. The ROCm backend resolves its cache directory itself in `hsaco_cache_dir.h` and never sees the CUDA overlay, so the CUDA change did not reach it. The PR body of #3509 listed this follow-up as not yet filed; it became #3527.

## 2. Change Summary

Paths starting with `overlays/` are under `src/lib/mlxcelverse/`, and `mlxcel-core/` is `src/lib/mlxcel-core/`.

| File | Change |
|---|---|
| `overlays/rocm/mlx/backend/rocm/hsaco_cache_dir_trust.h` (new, +396) | Rule 2 descent: splits `MLXCEL_CACHE_TRUSTED_ROOT` on the cache path as given, before anything is resolved, created or repaired, opens every component below it with `openat(O_NOFOLLOW)`, creates missing ones `0700`, and requires each to be owned by the current user (root does not count) with no group or other write. A copy of the CUDA `ptx_cache_trust.h` adapted to this cache. |
| `overlays/rocm/mlx/backend/rocm/hsaco_cache_dir.h` | Rule 1 in `cache_component_refusal`. The directory above `<arch>` is opened once per process and kept, so a second GPU architecture is opened from it. The `<arch>` descriptor is pinned. An unusable value prints `mlxcel: MLXCEL_CACHE_TRUSTED_ROOT ignored: <reason>` once and the walk applies. |
| `overlays/rocm/mlx/backend/rocm/jit_module.cpp` | `set_hsaco_cache_trusted_group`. Entries are read, published (`openat`, `renameat`, `unlinkat`) and nested directories created through the pinned `<arch>` descriptor. |
| `mlxcel-core/cpp/mlx_cxx_bridge.h`, `mlx_cxx_ext.cpp`, `src/lib.rs` | Bridge setter and `ensure_hsaco_cache_trust()`, which passes the effective gid only when `private_group` proves it private. |
| `src/main.rs`, `src/bin/mlx_server.rs` | Call `ensure_hsaco_cache_trust()` at startup next to `ensure_persistent_ptx_cache`. |
| `scripts/mlxcelverse/rocm_hsaco_cache_test_trust.inc` (new, +482), `rocm_hsaco_cache_test.{sh,cpp}` | Host test of both rules against real directories. |
| `scripts/bench/ptx_cache_trust_ttft.py` | `--backend rocm`. |
| `docs/benchmark_results/hsaco-cache-trust-gfx1151-2026-11-29.md` (new) | gfx1151 record. |
| `docs/environment-variables.md`, `docs/installation.md`, overlay `README.md`, `LOCAL_FIXES.md` | Rules and residuals for ROCm. `installation.md` was edited beyond the two env-var rows the issue named, because its ROCm "Kernel disk cache" section said a group-writable explicit directory is always refused. |

Commits: `a43056040` (main change), `979c026a6` (gfx1151 record), `d350c1849` (test for a trusted root that is the direct parent of `<arch>`), `4df3b4f41` (macOS clippy fix), `2feeca7f2` (doc for the direct-parent residual).

## 3. Technical Decisions

- **Copy the CUDA header instead of sharing it.** A ROCm build never sees `overlays/cuda`, and only `overlays/core`, which holds upstream-provenance files, reaches every build. The implementation review compared the bodies and found the descent, root split and entry-ref code to be a faithful copy. The cost is two copies to keep in sync.
- **A separate startup call.** The CUDA overlay receives its gid from `ensure_persistent_ptx_cache`, which also resolves the CUDA cache directory. The ROCm header resolves its own directory, so `ensure_hsaco_cache_trust()` is a separate call placed next to it in both binaries.
- **Keep the parent of `<arch>` open.** A process can use more than one GPU architecture. Each `<arch>` is opened from the kept parent descriptor instead of descending from the root again, so later architectures are reached through the tree that was already checked.
- **Fix the macOS clippy failure without changing behavior.** Review found that off Linux the body of `ensure_hsaco_cache_trust` reduced to a lone `if !cfg!(feature = "rocm") { return; }`, which `clippy::needless_return` rejects under `-D warnings`. PR CI runs clippy on Linux only, so this would first have broken the nightly macOS `make verify`. The `rocm` check was moved inside the Linux block (`4df3b4f41`).

## 4. Verification

- `scripts/mlxcelverse/rocm_hsaco_cache_test.sh` with macOS clang and Debian gcc 14, `-Werror`. The new `.inc` covers a symlink planted at the first component below the root, a root-owned component below it, entries read and published through the pinned descriptor after the path is swapped, a second architecture from the kept parent, and a root that is the direct parent of `<arch>`. Eight deliberate rule breaks each fail it. The implementation review separately ran three mutations (dropping the descent's uid check, dropping `O_NOFOLLOW`, routing entries by path); each failed the host test.
- `cuda_runtime_dir_test.sh`, `make verify-rocm-overlay`, env-var and native-env checkers, and `cargo clippy --release --features rocm -p mlxcel-core --lib -- -D warnings` on the ROCm host (halo).
- halo (AMD Strix Halo, gfx1151), `mlxcel-server` with Qwen3-4B-4bit, five runs per cell, load 1.5 to 4.9 from the runs themselves. The ROCm backend prints no JIT notice, so one signal decides a hit: no file under `hsaco` created, replaced or touched. Every accepted cold run published the same three files and every warm run found those three and changed none. `main` (D, E) and the branch without the opt-in (C) refused with one line and cached nothing.

| Arm | Binary | Volume root | Environment | Cache | Start to first token (median s) |
|---|---|---|---|---|---|
| A cold | branch | `0777` | `MLXCEL_CACHE_DIR=<root>/mlxcel`, `MLXCEL_CACHE_TRUSTED_ROOT=<root>` | accepted | 1.53 |
| A warm | branch | `0777` | same | hit | 1.48 |
| B cold | branch | `2775`, own private group | `MLXCEL_CACHE_DIR=<root>` (Rule 1) | accepted | 1.47 |
| B warm | branch | `2775`, own private group | same | hit | 1.48 |
| C | branch | `0777` | no opt-in | refused | 1.49 |
| D | main | `0777` | `MLXCEL_CACHE_TRUSTED_ROOT=<root>` | refused | 1.47 |
| E | main | `2775`, own private group | none | refused | 1.47 |

- `mlxcel generate` (the `src/main.rs` startup path) was checked the same way under a `2775` root of the private group.
- Timing shows no difference: Qwen3-4B-4bit on gfx1151 JIT-compiles one module (a fused sigmoid-multiply kernel). The value of the cache on ROCm scales with the number of modules a model compiles; no model that compiles more was measured.
- The security review found nothing CRITICAL or HIGH. It ran the host test and `make verify-rocm-overlay` on macOS only; it had no ROCm GPU, ran no cargo build, read the Linux errno paths without running them, and reviewed the Rust handover by inspection.

## 5. Open Items and Risks

- **Volume roots were user-owned, not root-owned.** The host had no sudo, docker or `newuidmap`. Rule 2 does not judge the root's owner and the walk treats root and the current user alike, so the mode decides; the root-owned cases (`02775` with the trusted gid, a root-owned component below the trusted root) are covered by the host test only.
- **Clippy reshape after GPU validation.** `4df3b4f41` landed after the halo GPU and clippy runs. It was checked by reproducing the lint in a standalone crate on macOS, not by a new ROCm build.
- **Windows.** The trust header and its callers are under `!_WIN32` and the Windows `resolve_hsaco_cache_dir` signature is unchanged. The Windows host-test job passed; the Windows compile-only job was still pending when the implementation review was written.
- **Not run:** a Windows build or the Windows host test locally, a CUDA or Metal build of the bridge and `lib.rs` change, a host with two GPU architectures (the kept-parent path is covered by the host test only), a model that compiles many modules, a quiet host, and a real Kubernetes pod (including the kubelet's recursive `fsGroup` change and a minimal image where Rule 1 fails closed).
- **Residuals carried over from CUDA:** the sibling-rename window before the first resolve, and Rule 1's proof not seeing pod-spec groups. ROCm-specific: with `MLX_HSACO_CACHE_DIR` equal to the trusted root, each `<arch>` sits directly in the root, so the window reopens at each new architecture's first use. Documented; the recommended layout (`MLXCEL_CACHE_DIR=<root>/mlxcel`) is not affected.
- **LOW notes from the security review, not fixed:** `hsaco_cache_entry_ref` falls back to by-path I/O when the lexical prefix does not match (fail-open); `safe_filename` and `arch` are not validated against `..` or `/` (both come from in-process sources); a one-off `resolve_hsaco_cache_dir` without `parent` adds its descriptor to the process-wide pin list (tests only); a writer of an ancestor of the as-given path can make a prefix canonicalize to the trusted root, which is the same class as the accepted residual.

## 6. Learning Points

- A security rule implemented per backend has to be ported per backend. When backends are isolated by build overlays, list each backend's copy of the rule in the issue that changes it.
- `cfg!` is an ordinary boolean expression, so the code around it is linted on every target. Off Linux the function body reduced to a lone `if ... { return; }`, which `needless_return` rejects. A Linux-only CI clippy run does not catch a lint that fires only on macOS.
- When a backend prints no JIT notice, a file-system signal (inode and mtime of every cache file before and after) is enough to attribute a hit.
- A cache that saves nothing for the test model can still be validated for correctness; say plainly that the speed benefit was not shown.
