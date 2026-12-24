# Technical Report: PR #3868 - Run Mellum's bundled MTP head as a speculative drafter

**Date**: 2026-12-10
**Status**: Needs Follow-up (open draft at the time of writing; closes #3263)
**Languages**: Rust
**Risk Level**: Medium (new speculative path; the target loader change is limited to dropping `mtp.*` tensors)

## Executive Summary

`JetBrains/Mellum2.1-12B-A2.5B-Thinking-MTP` ships a one-layer next-token-prediction head under `mtp.*`. Passing the checkpoint again as `--draft-model` (`mlxcel generate`) or `--model-draft` (`mlxcel-server`) now drafts through that head. Temperature-0 output is byte-identical with and without the drafter on the CLI, including a 1,828-token prompt that passes the 1024-token sliding window, and on the server for a short prompt. It is not a speed-up: block 2 runs at 31 to 40 tok/s against 42 tok/s classic on a short prompt, and 31 to 33 against 32 on the long one, because verify replays the block one row at a time. A batched verify is the follow-up.

---

## 1. Problem Statement

### 1.1 Background

#3263 asks for the Mellum 2.1 bundled head to run as a drafter, the same way #3869 does it for Nemotron-H and earlier work does for GLM and Qwen 3.5. mlxcel had no Mellum MTP draft model, no `MtpTarget` adapter. The Mellum target mixes sliding-window layers (a rotating KV cache, window 1024) with full-attention layers, so rejecting a draft is not a plain row trim.

### 1.2 Existing Issues

- **Rotating caches cannot drop rows freely.** Once a sliding layer has wrapped, a rejected row has overwritten a slot that held an older token. Rollback needs the overwritten content back, not just a shorter length.
- **Byte identity is the contract.** Speculative decoding must produce classic decode's bytes (#1201), including past the window where the rotating cache is in play.
- **Prompt-cache prefixes must stay reusable.** The drafter must not take ownership of layer state that the scheduler pools and snapshots.
- **Untrusted head tensors.** The head comes from a checkpoint directory the user supplies. A wrong `fc.weight` shape or a huge block size would crash on the first MTP request rather than at load.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Drafter changes output bytes past the sliding window | High | Low (checked on a 1,828-token prompt, 3 of 3 byte-identical) |
| Rollback after a partial failure leaves layers inconsistent | High | Low (unreachable while MTP declines non-FP16 sliding layers) |
| Malformed head crashes at the first MTP request | Medium | Medium before this PR, now refused at load by tensor name |
| Users enable the drafter expecting a speed-up | Medium | High (stated in the PR body, docs and here) |

---

## 2. Technical Review

### 2.1 Security

Head shape and size are validated at load.

- `fc.weight` must be `[hidden, 2*hidden]`; the check is skipped when `fc` is quantized.
- The three norms must hold `hidden` values each.
- Block size is capped at 16 in the split config's `block_size`, the server and CLI gate (`mtp_exactness_allows`) and `draft_block`, all before any `Vec` allocation.
- `num_nextn_predict_layers != 1` and a hidden or vocabulary mismatch with the target are refused by field name.

| Issue | Severity | Status |
|-------|----------|--------|
| Unchecked head tensor shapes and block size | Medium | Fixed in `bdf1a8888` |
| Rollback is not atomic across layers | Medium | Open, unreachable (see 3.3) |

### 2.2 Performance

Measured on GB10 (CUDA), BF16 checkpoint, temperature 0, 256 tokens.

| Prompt | Classic | With drafter, block 2 | Acceptance |
|--------|---------|-----------------------|------------|
| 18 tokens, CLI | 42 tok/s | 31 to 40 tok/s | 0.861 (118 of 137 at the final head) |
| 1,828 tokens, CLI | 32 tok/s | 31 to 33 tok/s | 0.72 to 0.77 |
| 18 tokens, CLI, block 4 | - | slower (18 to 24 tok/s before the default change) | about 0.50 |
| 18 tokens, server | - | MTP engaged: 136 rounds, 117 accepted | - |
| 1,828 tokens, server | - | MTP engaged: 145 rounds, 109 accepted | - |

Acceptance is reasonable. The slowdown is structural: verify runs one decode step per row of `[bonus] ++ draft`, so a block of B costs about B target steps plus the draft, which cancels the gain from skipping steps. That is why the default block is the head's configured width (2) and not the flat MTP default of 4: block 4 ran at 18 to 24 tok/s against 42 classic. Each figure is a small number of runs on a single host, so read them as direction, not as a ratio.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. The target loader now drops `mtp.*` explicitly, so the checkpoint still loads as a plain target.
- **New Dependencies**: none.
- **Compatibility**: only CUDA on GB10 was run, with the BF16 checkpoint. Metal and quantized sliding layers were not (the latter decline by design).

### 2.4 Code Quality

- **Test Coverage**: 27 `mellum` lib tests, 4 `drafter_loader`, 24 `speculative_args`, 8 `speculative_burst_tests::mtp_` and 357 `mlxcel-core drafter::` pass on GB10, plus clippy `-D warnings` and `cargo fmt --check`.
- **Technical Debt**: increased by the per-row verify loop (main follow-up) and the non-atomic rollback (documented).

---

## 3. Technical Decisions

### 3.1 Verify as a replay of single-token decode steps

**Context:** The head's verify must return exactly the logits classic decode would, including after a sliding layer has wrapped.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Batched block verify | One weight read per round, the real speed-up | Not shown byte-identical to the decode chain; rotating cache writes for a block need their own undo story |
| Batched verify behind `MLXCEL_MTP_ALLOW_INEXACT` | Fast | Opt-in only; the default stays unusable |
| **Chosen: replay each row as a single-token decode step** | Byte-identical by construction; reuses the decode path | Slower than classic decode |

**Rationale:** Correctness first. The scheduler's decline message no longer suggests `MLXCEL_MTP_ALLOW_INEXACT` for Mellum, since it does not apply to a replayed verify.

**Trade-offs:** The drafter is exact but a net throughput loss until verify is batched.

### 3.2 Borrow the scheduler's pool-owned layer state, undo through the rotating cache's decode-write log

**Context:** Rejected rows must be unwound without copying whole caches, and prompt-cache snapshots must stay valid.

**Rationale:** The adapter borrows the sequence's pool-owned layer state (on the CLI, the wrapper's fallback slot). Prefill follows the classic chunk and snapshot partition, so prefixes remain reusable (139 cached tokens on turn 2 of a prompt-cache check, with MTP engaged). Verify flushes the sliding caches' undo rows per step, and a rejected tail is unwound through the rotating cache's existing decode-write undo log. The test `sliding_rollback_after_verify_matches_shorter_forward` uses a window of 4 and rolls back to 0..=3 kept rows; the reference chain runs through `LanguageModel::forward`, the classic path `mlxcel generate` takes, so a defect shared by verify and rollback can fail it (`90c7f49c6` fixed a version of the test whose reference used the verify hook itself).

**Trade-offs:** Rollback is applied layer by layer and is not atomic across layers.

### 3.3 Decline when a sliding layer is not FP16

**Context:** The undo log restores overwritten rotating-cache rows. Only the FP16 store is covered.

**Rationale:** MTP declines up front with a reason naming the FP16 or block-range cause. That makes the non-atomic rollback unreachable in practice: the rotating cache interleaves validation and apply in core, so a pre-check would need a core refactor, which was left out of scope and noted in the doc comment.

**Trade-offs:** Quantized-KV sliding layers get no MTP.

### 3.4 Default block 2, maximum 16

**Rationale:** `resolve_draft_block_size` reads the head's configured width (`num_nextn_predict_layers + 1` for a `mellum` checkpoint, `block_size` for a split `mellum_mtp` directory), as it does for GLM and Qwen 3.5. `--draft-block-size` still overrides it. The cap of 16 matches the other drafters and bounds allocation.

### 3.5 Target loader drops `mtp.*`; the head loads from its own shard only

**Rationale:** `sanitize_weights` drops `mtp.*` so the plain target ignores the head. The drafter opens only the head's shard (0.80 GiB), not the whole checkpoint, and a split `mellum_mtp` directory loads too. The drafter reuses Mellum's `DecoderLayer`, `stack_experts` and the target's embedding table and `lm_head`, with unshifted norms and a plain trimmable KV cache.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
Mellum target  (not an MTP target)

[After]
Mellum target <-> MellumMtpTargetAdapter (borrows pool-owned layer state)
   |  prefill: classic chunk and snapshot partition, keeps hidden
   |  verify: one T=1 decode step per row, undo rows flushed per step
   |  rollback: rotating-cache decode-write undo log, KV trim
   v
MellumMtpDraftModel (fc over [enorm(embed), hnorm(hidden)], one sliding decoder layer, final norm)
   shares embeddings and lm_head with the target
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/models/mellum_mtp_drafter.rs`, `mellum_mtp_config.rs` | Drafter and config; head shape validation; block size cap |
| `src/models/mellum_mtp_hooks.rs`, `mellum_mtp_target.rs` | Target hooks and `MtpTarget` adapter; B = 1 only, tree rounds refused by name |
| `src/models/mellum.rs` | `mtp.*` dropped in target loading; helpers shared with the head |
| `src/lib/mlxcel-core/src/drafter/mod.rs` | Mellum checkpoints resolve to `Mtp`; block-size resolution; refusal in core |
| `src/server/batch/speculative_burst.rs`, `scheduler.rs`, `src/commands/generate.rs`, `src/bin/speculative_bench.rs`, `src/models/drafter_loader.rs`, `src/cli/speculative_args.rs`, `src/bin/mlx_server.rs` | Wiring into the burst gate, scheduler slice path, offline generate, bench, drafter factory, CLI help |

### 4.3 Data Model Changes

None. Nothing is written to disk.

---

## 5. Learning Points

### 5.1 Why a rotating cache needs an undo log

**Concept:** A sliding-window cache overwrites its oldest slot when full. Dropping the newest rows is therefore not enough to return to an earlier state: the old content that was overwritten must be restored.

**Application in this PR:** Verify writes block rows through the normal decode path, which records each overwrite in the cache's decode-write undo log. A rejected tail replays that log backward. Output past the 1024-token window is byte-identical on the 1,828-token prompt.

### 5.2 A test whose reference shares the code under test proves little

**Concept:** The first rollback test built its reference chain through the same MTP verify hook it checked.

**Application in this PR:** `90c7f49c6` changes the reference to `LanguageModel::forward`, the classic path, and the logits for every kept count still match exactly.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| MTP head | Multi-token-prediction block bundled with the checkpoint | The drafter being run |
| Rotating KV cache | Fixed-size sliding-window cache that overwrites old slots | Source of the rollback requirement |
| Decode-write undo log | Per-write record of overwritten rotating-cache content | Mechanism for rejecting rows |

### Related PRs/Issues
- Issue #3263: this work; closed by the PR.
- PR #3869: Nemotron-H bundled MTP head; the merge commit `86060ab14` resolved additive conflicts with it (family lists, dispatch sites, docs).
- Issue #1201: MTP byte-identity contract.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 20 |
| Lines added | +2316 |
| Lines deleted | -16 |
| Tests added | new files `mellum_mtp_drafter_tests.rs` (about 390 lines), additions to `mellum_tests.rs`, `speculative_args_tests.rs`, `speculative_burst_tests.rs` |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | Drafter, config, hooks, adapter, core dispatch, wiring |
| Security | 1 | Load-time validation of head tensors and block size |
| Tests | 1 | Rollback check against the classic path |
| Documentation | 2 | `docs/supported-models.md`, `docs/mtp-policy-api.md` |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `55ae0f2db` | feat | run Mellum's bundled MTP head as a drafter |
| `a19f8f6a9` | update | default the Mellum MTP head to its 2-row block |
| `90c7f49c6` | test | check Mellum MTP rollback against plain decode |
| `bdf1a8888` | fix | harden the Mellum MTP head load and block size |
| `86060ab14` | merge | origin/main (additive conflicts with #3869) |

---

## 8. Follow-up Actions

### Required
- [ ] Batched verify, validated against the byte-identity check, including past the sliding window. Without it the drafter is no faster than classic decode.

### Monitoring Required
- Decode tok/s with and without the drafter; do not recommend the drafter for speed until verify is batched.

### Future Improvements
- Rollback is not atomic across layers; a failure part way would leave some layers rolled back. Unreachable while MTP declines non-FP16 sliding layers; a core refactor of the rotating cache's validate-then-apply split would remove the dependency.
- Drafter prefill is not chunked, so a long prompt prefills the head in one pass.
- `speculative_bench` skips the FP16 decline check.
- Long-prompt server identity is undecidable: two classic-server runs on the 1,828-token prompt differed from each other, and this was not checked against main. Output after a prompt-cache hit is not byte-compared with a cold classic run.
- Not run: Metal, quantized sliding layers, image requests with a drafter configured.

---

## Appendix

### A. Test Results
- `mellum` 27, `drafter_loader` 4, `speculative_args` 24, `speculative_burst_tests::mtp_` 8, `-p mlxcel-core drafter::` 357 passed; clippy `-D warnings` and `cargo fmt --check` clean. The unit tests include head shape and block-size refusals, expert stacking, unshifted norms, depth and vocabulary refusals, split-directory routing, `sanitize_drops_mtp_tensors` and `sliding_rollback_after_verify_matches_shorter_forward`.
- CLI, `generate --temp 0 -n 256`, with and without the drafter: byte-identical 3 of 3 at block 2 on the 18-token prompt (acceptance 0.861), 3 of 3 on the 1,828-token prompt (0.72 to 0.77), and also at block 4 (acceptance about 0.50). Re-run at the final head `bdf1a8888` on the short prompt: identical.
- Server, `--model-draft` against no draft: identical on the short prompt (chat and completions). Prompt-cache reuse with MTP works (139 cached tokens on turn 2).

### B. Performance Benchmarks
See section 2.2. Few runs, single host; indicative of direction only.

### C. References
- Issue #3263 and the PR body of #3868.
