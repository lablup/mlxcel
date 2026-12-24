# Technical Report: PR #3870 - Asynchronous external prefix restore, donation and bounded SSD offload

**Date**: 2026-12-10
**Status**: Needs Follow-up (open draft at the time of writing; closes #3699; one acceptance checkbox is left for the maintainer)
**Languages**: Rust
**Risk Level**: Medium (new admission and donation paths in the scheduler, new on-disk trust surface; off unless `--external-prefix-dir` is set)

## Executive Summary

This PR wires the ADR 0011 external prefix contract into the serving scheduler. With `--external-prefix-dir DIR`, a prompt prefix survives local eviction and a process restart: at donation, full chunks are written to a private directory, and at admission a request that the store can extend is parked while a worker reads the missing chunks, then attached at a single scheduler boundary. On Qwen2.5-0.5B bf16 with C = 256 and N = 526 tokens (512 shared), a second process prefilled 14 tokens instead of 526 and produced identical greedy tokens (16 of 16). The log-probability tolerance declared before the run (0.5) was not met against a single-pass cold run (largest delta 0.875); the delta is exactly 0.0 against a cold run split 512 + 14 and against a local prompt-cache hit, so it comes from split prefill and not from restore. The acceptance checkbox was left unchecked for the maintainer.

---

## 1. Problem Statement

### 1.1 Background

#3698 defined the external prefix contract (ADR 0011): identity, key chain, shard layout, an adapter trait. #3699 asks for the serving side: restore on admission, publication on donation, and one concrete tier (local SSD), without the scheduler ever waiting on storage.

### 1.2 Existing Issues

- **Prefixes die with local eviction.** The prompt cache and block pool hold prefixes only in device memory. Eviction or a restart means a full prefill of a prompt the server has already computed.
- **Storage latency must not reach decode.** Reads and writes take milliseconds to seconds. A synchronous lookup on the scheduler thread would stall every running sequence.
- **A shared directory is an attack surface.** Shard files are bytes that become KV state. A directory that another account can write to, swap, or link out of is a way to feed a server arbitrary cache contents or to make cleanup delete files elsewhere.
- **Identity must be exact.** A prefix is only reusable under the same weights, tokenizer, template, adapters, namespace and KV element type.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Restored KV differs from computed KV | High | Low (checksums per chunk, geometry and identity bound into the key, checkpoint against cold runs) |
| Restore stalls or starves decode | High | Low (bounded staging, deadline, reservation given up before queued adoptions are dropped) |
| Enabling the tier turns an admitted request into a queue-full error | Medium | Low (parked requests count against the prefill queue limit and re-enter without a capacity check) |
| Directory swap or link following | High | Low after hardening (ownership, ancestor permission and no-follow checks, see 2.1) |
| Disk growth | Medium | Low (LRU quota, TTL, restart cleanup) |

---

## 2. Technical Review

### 2.1 Security

The store directory is operator input, and its contents are trusted only after verification.

- Mode 0700 for directories and 0600 for files. The directory must belong to the server's user, and neither it nor any ancestor may be group- or other-writable. Root-owned sticky ancestors such as `/tmp` are accepted. `hf_cache_trust::component_refusal` is reused for the ancestor check (now `pub(crate)`, behavior unchanged).
- The store's own subdirectories must be real 0700 directories, and cleanup never follows links.
- Reads are capped at the expected shard object size (`MAX_CHUNK_BYTES` is 256 MiB), so a file replaced by a huge one cannot exhaust memory.
- Writers delete only shards they created, and a commit refuses a manifest whose shards are missing.
- The checks run when the store is opened. A swap after open is not re-checked on every read; reads are checksum-verified and size-capped instead.

| Issue | Severity | Status |
|-------|----------|--------|
| Two HIGH findings from the code review round: a parked request rejected as queue-full on return, and a cancelled writer deleting shards a concurrent writer created | High | Fixed (`fix(prefix): keep a parked request's queue slot for its return`, `fix(prefix): harden the filesystem tier against concurrent writers`) |
| Two HIGH findings from the security round: cleanup following links out of the store and accepting a directory owned by another account, and chain hashing on the scheduler thread taking about 156 ms at 64k tokens (now about 20 ms) | High | Fixed (`fix(prefix): stop the SSD tier from following links out of its dir`, `fix(perf): cut per-token hashing from external prefix chain derivation`) |
| Ancestor directory another account could swap | High | Fixed (`refuse SSD tier paths another account could swap`) |
| `unsafe` in the prompt-cache digest rewrite | Medium | Removed (`hash tokens through a stack buffer, not unsafe`) |
| Unbounded read of a shard file | Medium | Fixed (read cap at the expected object size) |

### 2.2 Performance

Checkpoint on GB10, `mlxcel-server`, Qwen2.5-0.5B-Instruct-bf16, C = 256, pool block 32, greedy, 16 new tokens, reader prompt N = 526 sharing 512 tokens with the writer prompt. Full evidence is in https://github.com/lablup/mlxcel/issues/3699#issuecomment-7566798198.

| Area | Cold | Process B (restored from disk) |
|------|------|-------------------------------|
| Prefill tokens executed | 526 | 14 |
| External tokens adopted | n/a | 512 |
| Local-hit tokens | 0 | 0 |
| Bytes read from the store | n/a | 6,291,456 |

Other results from the same run:

- Exact prompt (N = 512): attached 480 (`whole_prompt_reuse_cap` leaves the last token, floored to the 32-token block), prefilled 32 instead of 512, largest log-probability delta 0.375.
- Wrong namespace on the same directory: lookup miss, 526 prefill tokens, same tokens as cold.
- Chat route across two processes (487 prompt tokens): 256 attached, 231 prefilled, identical content.

Scheduler-side costs left in place: chain derivation still runs on the scheduler thread (about 20 ms at 64k tokens after the one-pass rewrite), and donation syncs per layer. `PromptCacheKey::digest` now hashes through a 4 KiB stack buffer, byte-identical to per-token hashing (checked in tests), which removes a per-token `update` from every request's key.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. With the flag unset every hook is one untaken branch.
- **New Dependencies**: none.
- **Compatibility**: shards hold the pool's own 16-bit words, so the layout fingerprint binds the pool element type and a float16 pool and a bfloat16 pool never share keys (recorded in ADR 0011). Quantized KV, dense backend, cache off and a chunk size that is not a multiple of the block are CLI errors. Model family, runtime LoRA and node role are known only after load, so they follow the failed-load convention: logged, and inference answers 501 while the process stays up.
- Only CUDA on GB10 was run. Metal and families other than Qwen2.5 bf16 and the tiny float16 Llama fixture were not.

### 2.4 Code Quality

- **Test Coverage**: `distributed::external_prefix` 53 tests, `scheduler::external_prefix` 17, plus `scheduler::block_reclaim`, `batch::queue`, `prompt_cache::key`, `hf_cache_trust` and neighbouring scheduler, CLI and route tests, all on GB10. Clippy `-D warnings` and `cargo fmt --check` pass. The whole lib suite was not run.
- **Technical Debt**: increased by the limitations in section 8.

---

## 3. Technical Decisions

### 3.1 Park the request, restore on a worker, attach at one boundary

**Context:** The scheduler thread must never block on storage, and a restore can fail in several ways.

| Option | Pros | Cons |
|--------|------|------|
| Synchronous read in admission | Simple | Stalls every running sequence |
| Read into pool blocks directly from the worker | No staging copy | Worker would touch scheduler-owned device state |
| **Chosen: park with generation, deadline and reservation; worker fills bounded host staging; attach on the scheduler thread** | Scheduler stays non-blocking; single point where state changes | Extra host copy; parked requests need accounting |

**Rationale:** Admission keeps its local hit and parks a request only when the store can extend it by at least one block. The worker reads only the chunks past the local boundary. The verified bytes are appended past the local hit and evaluated at one scheduler boundary, then the offsets move. Cancel, timeout, corruption or lost capacity queue the request exactly as admission built it, so every failure collapses to a normal prefill. The generation guards against late completions for a request that already moved on.

**Trade-offs:** A parked request counts against the prefill queue limit and re-enters without a capacity check, so the tier can delay a request by up to the restore timeout (default 1000 ms) but never turns it into a queue-full error.

### 3.2 Reservation is given up before queued adoptions

**Context:** A provisional block reservation protects the restore, but decode must keep priority under memory pressure.

**Rationale:** The reservation counts in the reclaimer's reserved blocks and is released before a queued adoption is dropped. Cold local entries are released as before; the published copy stays discoverable, which is the point of the tier.

### 3.3 Filesystem layout: temp, fsync, rename, manifest last

**Context:** Several processes may share one directory and may crash at any point.

**Rationale:** Each shard is written to a temp file, fsynced, then renamed. The manifest is hard-linked last and never replaced, so a reader that finds a manifest finds complete shards, and identical writers of the same chain converge while conflicting content is refused. Open collects temp files and manifest-less generations and repairs damaged chunks. Eviction is by LRU against a byte quota, with a TTL.

**Trade-offs:** The oldest manifest goes first, so a quota smaller than one chain can evict the root of the chain being written, and processes sharing a store can exceed the quota by about one chunk each.

### 3.4 Do not change the declared tolerance

**Context:** The 0.5 nat tolerance was written before any checkpoint server started. The first run missed it.

**Rationale:** The PR leaves the tolerance as declared and reports the miss. Two controls, declared before they were run, locate the cause: a cold run split 512 + 14 (`--prefill-chunk-size 512`) and a local prompt-cache hit on a server without the tier both give 0.0 against the restored run, while the local hit against single-pass cold shows the same 0.875. Whether the criterion should be stated against the split-matched control is the maintainer's decision.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
admission -> local prompt cache / block pool -> prefill -> decode

[After]
admission -> local hit
          -> store could extend by >= 1 block?
               yes: park (generation, deadline, reservation)
                      -> PrefixWorker reads chunks -> bounded staging
                      -> scheduler boundary: attach + evaluate + move offsets
                      -> else (cancel, timeout, corruption, capacity): normal prefill
               no: prefill
donation -> pin full chunks, eval, copy to staging, unpin -> PrefixWorker
            (checksum, encode, file I/O) -> filesystem adapter
```

### 4.2 Key Code Changes

- `src/distributed/external_prefix/`: `adapter.rs` (the `PrefixAdapter` boundary), `fs_adapter.rs`, `fs_io.rs`, `fs_gc.rs` (the SSD tier), `codec.rs` (shard encoding, checksums, read cap), `identity.rs` (SHA-256 of weights, tokenizer, template, adapter files, namespace), `worker.rs` and `worker_jobs.rs` (the read and write workers), `metrics.rs`.
- `src/server/batch/scheduler/external_prefix*.rs`: park, restore, attach and publish paths. `admission.rs`, `block_reclaim.rs`, `run_loop.rs` and `batch/queue.rs` carry the hooks.
- `src/server/prompt_cache/key.rs`: `PromptCacheKey::digest` hashes tokens through a 4 KiB stack buffer, byte-identical to per-token hashing.
- Surface: `--external-prefix-*` flags (`dir`, `namespace`, `chunk-tokens`, `quota-bytes`, `ttl-seconds`, `staging-bytes`, `restore-timeout-ms`, `max-pending-reads`, `max-pending-writes`, `weights-revision`), `mlxcel_external_prefix_*` metrics, an `external_prefix` object in `/v1/cache/stats`, and `docs/server-features.md`.

### 4.3 Data Model Changes

On disk: per-chunk shard objects plus a manifest per generation, under a 0700 directory. The v1 shard holds the pool's own 16-bit words, with the element type bound in the layout fingerprint (ADR 0011).

---

## 5. Learning Points

### 5.1 Contract-first tiering

**Concept:** The tier is defined by an adapter trait and a key chain, not by the filesystem. `PrefixAdapter` handed to `PrefixWorker::spawn` is the boundary for #3700, #3701 and #3703; none of them is implemented here.

**Application in this PR:** The scheduler only sees a worker with bounded queues and staging. Every failure mode of storage is mapped to one outcome, normal prefill.

### 5.2 Manifest-last publication

**Concept:** Write data, make it durable, then publish a small record that makes it visible. A reader that never sees a manifest never sees a partial write.

**Application in this PR:** Temp file, fsync, rename for shards; hard-link the manifest last and never replace it; commit refuses a manifest whose shards are missing.

### 5.3 Controls that isolate a miss

**Concept:** A failed tolerance is only informative when a control separates the candidate causes.

**Application in this PR:** Comparing against a split-matched cold run and a local hit showed the delta tracks the prefill split, not the restore.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `whole_prompt_reuse_cap` | Limit that keeps the last prompt token to be computed, floored to the block | Why an exact 512-token prompt attaches 480 |
| Manifest-last commit | Visibility record written after data | Crash and concurrent-writer safety |
| Reservation | Provisional block claim for a parked restore | Keeps decode priority |

### Related PRs/Issues
- Issue #3699: this work. Issue #3698: the contract (ADR 0011).
- Issues #3700, #3701, #3703: further adapters behind `PrefixAdapter`, not implemented here.
- PR #3869: the previous report in this folder, unrelated code.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 52 |
| Lines added | +7172 |
| Lines deleted | -19 |
| Tests added | 70 (53 external_prefix, 17 scheduler::external_prefix) plus key, queue and CLI tests |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | Restore, publication, SSD tier, flags, metrics, stats |
| Security | 5 | Ownership, ancestor, no-follow, concurrent writers, read cap |
| Performance | 1 | Stack-buffer chain and key hashing |
| Documentation | 3 | ADR 0011, `docs/server-features.md`, `docs/environment-variables.md` |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| (14 commits) | feat/fix/refactor/docs/test | `feat(prefix): add external prefix restore, publication and SSD tier` through `test(prefix): parse every documented --external-prefix flag through clap` |

---

## 8. Follow-up Actions

### Required
- [ ] Maintainer call on the acceptance criterion: restored versus single-pass cold log-probabilities exceed the declared 0.5 (max 0.875, 254 of 31,312 values), while restored equals a split-matched cold run and a local hit exactly.

### Known Limitations
- `tokens_adopted_total` counts an attach that `drop_queued_adoption` later discards, as the local prompt-cache hit counters already do.
- Quota eviction picks the oldest manifest first; a quota smaller than one chain can evict the chain root being written, and processes sharing a store can exceed the quota by about one chunk each.
- Chain derivation still runs on the scheduler thread, and donation syncs per layer.
- An operator directory under a group-writable parent (umask 002 setups) is refused at startup with a `chmod go-w` hint.
- Not run: the whole lib suite, macOS/Metal, model families other than Qwen2.5-0.5B bf16 and the float16 Llama fixture.

### Future Improvements
- Adapters for #3700, #3701 and #3703 behind `PrefixAdapter`.

---

## Appendix

### A. Test Results
See 2.4. The checkpoint run is reproducible from the issue comment linked in 2.2.

### C. References
- ADR 0011: `docs/adr/0011-external-prefix-kv.md`
- Server docs: `docs/server-features.md`
