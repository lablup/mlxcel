# Technical Report: PR #4600 - Bind precision profiles to what they were measured on

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4588)
**Languages**: Rust, C++, documentation
**Risk Level**: Low (no start applies a precision entry yet; the visible change is that tuners refuse files they used to overwrite)

## Executive Summary

A tuning profile can hold FP4 precision selections, each bound to the content of the checkpoint and its adapters, the device, the build and the settings that change FP4 arithmetic. `lookup_precision` returns the selection that applies or a typed reason why none does, and `mlxcel tune --show-profile -m MODEL` prints it. Nothing writes or applies an entry in normal use yet: that is the work of #4592 and #4593. All profile writers now share one locked, atomic path.

## 1. Problem Statement

A profile matches by architecture, quantization label and layer dimensions. That is enough for knobs that only change speed. A W4A4 selection changes the numbers, and its loss was measured on one set of weights. A fine-tune of the same architecture has another loss, and both share a default profile file. Profiles also arrive with downloaded models and from shared directories, so a stranger could decide how much quality a user gives up.

The writers added two risks. They used a plain write, which an interruption can cut short, and `tune --serving` rebuilt the profile from an empty one and would have deleted a section it did not know.

## 2. Measurements

Identity cost on a GB10:

| Checkpoint | Reading all weights once | Lookup in a start, digests cached |
|---|---|---|
| gpt-oss-20b-mxfp4-q4, 3 shards, 11.2 GB, local disk, empty page cache | 16.8 s | 0.8 to 1.2 ms |
| nvidia-nemotron-3-nano-30b-a3b-nvfp4, 5 shards, 19.3 GB, NFS, client cache empty | 10.3 s | 14 to 21 ms |

The NFS server may have had the files in memory, so the two rows do not compare storage. No inference speed or quality was measured, because nothing that runs a model changed.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Trust a declared revision instead of the weights | Rejected: a local directory cannot prove which revision it holds, and an edit keeps the name |
| Hash all weights at every start | Rejected: 17 s for 11 GB, minutes for the largest checkpoints |
| Hash only headers or samples | Rejected: a fine-tune can keep every header, and a sample misses a local edit |
| **Adopted: full SHA-256 with a digest cache** | A digest is reused while size, inode, modification time and change time are the same. A start without a valid digest is refused instead of delayed |
| A typed section in `TuningProfile` | Rejected: one unreadable entry would reject the knobs of the same file. The section is raw JSON and is decoded separately, entry by entry |
| Let `select_profile` choose the file first | Rejected: an entry can sit in a file that loses that contest. The lookup reads every visible file, in the catalog's order |
| Accept entries from shared catalogs and model directories | Rejected: others can write them. The entry is reported, and copying or naming the file adopts it |
| One reason for every mismatch | Rejected: an upgrade is not corruption. A difference in the build alone is reported as stale |
| Store the whole search report | Rejected: fallback reasons are free text that could hold a path. An entry keeps the controls and the winning trial, without them |
| Merge concurrent writes after the fact | Rejected: a lock with a fresh read before each write is simpler and loses nothing |

## 4. Implementation

| File | Change |
|---|---|
| `src/lib/mlxcel-core/src/autotune/precision/identity.rs` | What an entry is bound to, and why a checkpoint may have no identity |
| `.../precision/digest_cache.rs` | Digests of weight files, kept under the cache root |
| `.../precision/entry.rs` | Format, limits and storage of entries |
| `.../precision/lookup.rs` | Search order, trust and refusal reasons |
| `.../autotune/profile_file.rs`, `src/lib/mlxcel-core/src/atomic_file.rs` | The one path that writes profiles, and the atomic replacement that the tactic store also uses |
| `.../autotune/catalog.rs` | Raw `precision` section, unknown fields kept on rewrite, size limit |
| `src/lib/mlxcel-core/src/content_digest.rs` | Hashing shared with the external prefix cache |
| `src/lib/mlxcel-core/build.rs`, `cpp/mlx_cxx_bridge.cpp` | Digest of the native kernel sources, cuBLASLt version |
| `src/commands/tune.rs`, `tune_serving.rs`, `tune_kernels.rs` | Report in `--show-profile`, writers moved to the shared path |

## 5. Verification

- On the real GPT-OSS checkpoint, `--show-profile` of the CLI selected an entry that another program had written, also for a linked copy in another directory. It refused the same entry under `MLXCEL_FP4_MODE=w4a4`, from a shared catalog, from the model directory, with an older version, with a corrupt section and after an edit of `config.json`, each with its own reason. The entry was a test fixture, not a search result.
- That run found two problems that the unit tests had not. A refusal said only "settings", so it now names the variable. Checking the difference showed that int8 activations and the lossy KV switches were not bound, and now they are.
- One review pass covered correctness, interface and security. It found that `--surgery` and RoPE overrides change the model without changing its identity. The caller must now state them, and such a process has no identity. The review also led to a check of the directory and of links in the user's tuning directory, a lock and a probe that follow no planted link, a limit on entries per file, a check that a search can call before it measures, and digests that `--show-profile` computes whatever the KV format is.
- Before those changes, removing each of 23 checks one at a time (three in the CLI together) made a test fail in 22 cases, among them trust, weight digests, adapters, device, stale builds, atomic writes and locking. The exception is the second look at a file right after it is read. The later look at all files covers the same change, so no test isolates it. Removing each of nine checks that the review added also made a test fail.
- The digests of the external prefix cache are persisted keys. A test with values from a separate Python implementation passed before and after the code was shared.
- Tests of `autotune`, `atomic_file`, `content_digest`, `fp4_capability`, `weights`, `external_prefix` and the tune commands pass on the GB10 CUDA build.

## 6. Caveats and Follow-ups

- The digest cache does not notice a write by someone who can set the clock or write the block device, a flush of an older memory mapping, or corruption below the file system. `docs/tuning-profiles.md` lists the cases.
- A selection holds only while adapters and their scales stay as they were looked up. The server can change them for each request, which #4593 has to handle.
- Two builds of one version that differ only in Rust code have the same identity.
- Windows reports no change time, so nothing is cached there and a start cannot use an entry.
- A checkpoint with an external embedding table, or with GGUF or NPZ weights, has no identity.
- #4593 must call the lookup after startup has set its environment variables and settled the KV storage, which for FP8 happens after loading, and not in a process that loads only a part of the model.
- Metal, ROCm and Windows were not built or run.
