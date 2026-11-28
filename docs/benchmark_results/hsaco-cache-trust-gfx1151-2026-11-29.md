# hsaco cache under a container volume root, gfx1151 (2026-11-29)

Issue: [#3527](https://github.com/lablup/mlxcel/issues/3527), the ROCm follow-up of [#3503](https://github.com/lablup/mlxcel/issues/3503) ([CUDA record](ptx-cache-trust-gb10-2026-11-28.md)). Question: with the two trust rules, is the ROCm kernel cache on a volume root the process cannot chmod hit on the second start.

## Setup

- Host: AMD Strix Halo (gfx1151), ROCm at `/opt/rocm`, 32 cores. The 1-minute load was 1.5 before the runs and 2.2 to 4.9 during them, from the runs themselves (no other GPU job; GPU use 0 % before the start).
- Binaries: `mlxcel-server` built with `cargo build --release --features rocm`. Branch arms at `51ed364d`; control arms from `main` at `42a391c6`.
- Model: `mlx-community/Qwen3-4B-4bit` (local `models/qwen3-4b-4bit`).
- Volume roots under a fresh `/tmp` directory: `vol-0777` mode `0777` and `vol-2775` mode `2775` with group `devops` (gid 1001), the user's own group. Neither sudo nor docker was available, and `newuidmap` is not installed, so the roots are owned by the test user, not by root. Rule 2 does not judge the root's owner at all, and the walk treats an owner of root and of the current user alike, so the owner does not change which branch decides; only the mode does, and that is what `main` refuses. The user is uid 1001, gid 1001; `/etc/nsswitch.conf` lists `files systemd` for `passwd` and `group` (no `initgroups` line), `/etc/group` has no other member of gid 1001 and no other `/etc/passwd` account has it as primary group, so the group is provably private.
- Harness: `scripts/bench/ptx_cache_trust_ttft.py --backend rocm`. One run starts the server with `MLXCEL_CACHE_DIR` set, waits for `/health`, sends one streaming chat request (`max_tokens` 16, temperature 0) and stops the server. A cold run deletes the `hsaco` directory first. Five runs per cell.

## Attribution

The ROCm backend prints no JIT notice, so one signal decides: whether any file under the `hsaco` directory was created, replaced or touched (inode and mtime of every file before and after). A miss in an accepted cache always publishes its entries; a hit writes nothing. The harness exits without a table when a cold run publishes nothing, when a warm run changes a file or finds none, or when a refused arm does not print exactly one refusal line and leave the cache empty. All 35 timed runs and the two populating runs agreed with their arm. Every accepted cold run published the same three files (`.hsaco`, `.txt`, `.hip` of the one module this model JIT-compiles) and every warm run found those three and changed none.

## Results

Seconds, median (min, max), n = 5 per cell.

| Arm | Binary | Volume root | Environment | Cache | Start to first token | Start to ready | Runs that wrote cache files | Load (1 min) |
|---|---|---|---|---|---|---|---|---|
| A cold | branch | `0777` | `MLXCEL_CACHE_DIR=<root>/mlxcel`, `MLXCEL_CACHE_TRUSTED_ROOT=<root>` | accepted | 1.53 (1.46, 2.19) | 1.33 (1.27, 1.42) | 5/5 | 2.29-2.34 |
| A warm | branch | `0777` | same | accepted, hit | 1.48 (1.47, 1.54) | 1.32 (1.32, 1.37) | 0/5 | 2.18-4.57 |
| B cold | branch | `2775`, own private group | `MLXCEL_CACHE_DIR=<root>` (Rule 1) | accepted | 1.47 (1.44, 1.54) | 1.32 (1.27, 1.37) | 5/5 | 4.10-4.57 |
| B warm | branch | `2775`, own private group | same | accepted, hit | 1.48 (1.47, 1.53) | 1.32 (1.32, 1.37) | 0/5 | 3.85-4.90 |
| C | branch | `0777` | no opt-in | refused | 1.49 (1.46, 1.50) | 1.33 (1.32, 1.33) | 0/5 | 4.30-4.90 |
| D | main | `0777` | `MLXCEL_CACHE_TRUSTED_ROOT=<root>` | refused | 1.47 (1.46, 1.48) | 1.32 (1.32, 1.32) | 0/5 | 3.79-4.30 |
| E | main | `2775`, own private group | none | refused | 1.47 (1.45, 1.53) | 1.32 (1.32, 1.37) | 0/5 | 3.57-3.79 |

Refused arms printed `mlxcel: ROCm kernel disk cache disabled: <root> is group- or other-writable` once per run and created nothing. In arm A `mlxcel`, `hsaco`, `<version>` and `gfx1151` were created `0700`; in arm B `hsaco`, `<version>` and `gfx1151` came out `2700` (setgid inherited from the root, no group write) and the root kept `2775`.

`mlxcel generate` (the `src/main.rs` start-up path) was checked the same way under a `2775` root of the private group: the first run published the three files with no refusal, the second left their inodes and mtimes unchanged, and `main` refused the same kind of directory.

## Reading

- Both rules turn a refused cache into a hit: on `main` (D, E) and on the branch without the opt-in (C) nothing is cached, and with the rule that applies the second start reads the entries and writes nothing.
- For this model the hit saves no measurable time. A cold run of Qwen3-4B-4bit on gfx1151 published one module (a fused sigmoid-multiply kernel), so cold and warm medians sit within 0.06 s of each other and inside each cell's spread. The value of the cache on ROCm scales with how many modules a model JIT-compiles; none was measured that compiles more.

## Not measured

- Root-owned volume roots: no sudo, docker or `newuidmap` on the host. The owner rule for root-owned components (`02775` with the trusted gid passes, root does not count below a trusted root) is covered by `scripts/mlxcelverse/rocm_hsaco_cache_test.sh`.
- A real Kubernetes pod, a minimal image where Rule 1 fails closed, and the kubelet's recursive `fsGroup` change, as in the CUDA record.
- A host with two GPU architectures; the second architecture opened from the kept parent descriptor is covered by the host test only.
- A model that JIT-compiles many modules, and a quiet host.
