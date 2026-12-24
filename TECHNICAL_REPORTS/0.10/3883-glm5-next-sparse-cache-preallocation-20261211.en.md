# Technical Report: PR #3883 - Preallocate GLM-5 Next sparse-layer caches and size them in kv_arch

**Date**: 2026-12-11
**Status**: Completed (closes #3880)
**Languages**: Rust
**Risk Level**: Low (in-place writes reuse the proven `KVCache` scheme; the shared change in `mlxcel-core` is a move of existing growth code)

## Executive Summary

GLM-5 Next sparse layers used to concatenate their whole latent history, and their pooled indexer keys, on every decode token. They now keep both in buffers grown 256 rows at a time and write each new row in place when the layer's own last write produced the buffer. The growth code is the existing `KVCache` scheme moved into `mlxcel_core::cache::step_rows`, which the quantized MLA latent now also uses. `kv_arch` gets a `glm5_next` arm, so memory estimates stop sizing all 45 layers as DeepSeek-V2 per-head K/V. On GLM-5.3-Flash-4bit (M3 Ultra) decode at 16k context improves 1.3% and the allocator cache after decode drops from 17.8 to 14.6 GB; at 2k the builds match.

---

## 1. Problem Statement

### 1.1 Background

#3867 added GLM-5 Next with sparse NoPE MLA layers that keep a `[1, S, kv_lora_rank]` latent and, for layers that run their own indexer, `[1, S / index_kpool, index_head_dim]` pooled keys. Both lived in the layer's recurrent slots and grew by `concatenate` each step. The #3867 security and performance review recorded two consequences, filed as #3880.

### 1.2 Existing Issues

- **O(S) copy per decode token.** Concatenation copies the whole history each step. At 16k context on GLM-5.3-Flash that is 11 layers x 16384 x 512 x 2 bytes, 176 MiB per token, and each step leaves a superseded buffer in the allocator cache.
- **Wrong memory estimate.** `kv_arch` saw `kv_lora_rank` in the config and sent GLM-5 Next down the DeepSeek-V2 decompressed branch, sizing all 45 layers at 64 per-head K/V rows per token. The 34 KDA layers hold fixed-size state and only the 11 sparse layers grow.
- **A third growth scheme was about to appear.** `KVCache` and the quantized MLA latent each grew buffers their own way; a GLM-specific version would have been a third.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| In-place write corrupts a buffer shared with a prompt-cache snapshot | High | Low (same proof as #1959; snapshots and restores copy, so restored slots get new array ids) |
| A restored state whose offset outruns its buffers panics a server forward | Medium | Fixed in `21cb0ba3b` (refused with an error) |
| Stale in-place marker keeps a replaced buffer alive outside `nbytes` | Low | Fixed in `21cb0ba3b` |
| `kv_arch` underestimates by the unaligned chunk tail | Low | Accepted (up to `step - 1` rows per sparse layer, about 3 MB across 11 layers; `KVCache` behaves the same) |

---

## 2. Technical Review

### 2.1 Security

| Issue | Severity | Status |
|-------|----------|--------|
| `StepRows::append` asserts `prev <= capacity`; a recurrent state whose offset claims more rows than its slots hold (a snapshot that does not match its token count) panicked inside a server forward | Medium | Fixed in `21cb0ba3b`: `LayerCache::take` checks every step-grown slot against the offset before moving tensors out and returns an error, leaving the state intact |
| `RecurrentState::put` kept a slot's marker after a restore replaced the slot | Low | Fixed in `21cb0ba3b`: `put` drops the marker |

The review found no CRITICAL or HIGH issue. The in-place write is safe for the same reasons as `KVCache::inplace_marker`: a row goes in place only when the buffer is the array the owner's last write produced and the row lands exactly at that write's length. Any other holder of the buffer has a valid length at or below the marker's, so the in-place row is spare for it. Recurrent layers do not support rewind, so no path lowers the offset under a live marker.

### 2.2 Performance

GLM-5.3-Flash-4bit, M3 Ultra, `mlxcel-bench-decode -n 64 --ignore-eos`, before (`dd7e845e5`) and after (`4f42606ee`), interleaved in one GPU lock window (`docs/benchmark_results/glm5-next-sparse-cache-m3ultra-2026-12-11.md`):

| Prompt tokens | Before (tok/s) | After (tok/s) |
|---|---|---|
| 2048, quiet host (round 2) | 4.54, 4.53 | 4.53, 4.54 |
| 16384 | 4.45, 4.50 | 4.53, 4.54 |

At 16k both after runs beat both before runs (mean 4.535 against 4.475 tok/s). The gain is small because the removed copy is about 0.2 ms of memory bandwidth against a 220 ms step dominated by the 288-expert MoE and the 34 KDA layers. It grows linearly with context. The allocator cache after decode fell from 17.8 to 14.6 GB at 16k because no superseded history buffer is left behind per step; the phase peak barely moved (211.83 to 211.76 GB). One 2k after run (4.36) overlapped two `cargo` builds and is excluded from the reading. Prefill was unchanged.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. Layer state keeps the same named recurrent slots; buffers now carry spare rows past the valid length.
- **Configuration**: `docs/environment-variables.md` records that the GLM-5 Next sparse buffers take the same proven in-place write described under `MLXCEL_KV_INPLACE_WRITE`.
- **New Dependencies**: none.
- **Shared code**: `latent_quant.rs` now grows through `grow_rows` / `write_rows` (-25 / +7 lines), with a regression test.

### 2.4 Code Quality

- **Test Coverage**: `glm5_next` parity tests unchanged and green; new step-growth, step-boundary decode-versus-prefill and layer-state tests (`glm5_next_cache_tests.rs`); `step_rows_tests.rs` including snapshot-sharing safety; `kv_arch_glm5_next_tests.rs` against the published GLM-5.3-Flash `config.json` at 2048 and 16384 tokens.
- **Validation note**: the follow-up commit `21cb0ba3b` records that its new tests compiled but were not run at commit time because a benchmark held the GPU lock; the PR test plan lists the `glm5_next` and `cache::` runs as passing before merge.

---

## 3. Technical Decisions

### 3.1 Move the `KVCache` growth scheme into `step_rows` rather than write a GLM-specific one

**Context:** The sparse buffers live in recurrent slots, not in a `KVCache`, so they cannot simply use `KVCache`.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Keep `concatenate` | No change | O(S) copy and allocator churn per token |
| Store the latent in a `KVCache` | Reuses the cache type | GLM's layer state is all recurrent and scheduler-owned; the pooled keys grow at 1/`index_kpool` the token rate |
| GLM-local preallocation | Contained | A third growth scheme beside `KVCache` and `latent_quant` |
| **Chosen: `mlxcel_core::cache::step_rows` (`grow_rows`, `write_rows`, `StepRows`)** | One scheme for all three users | Touches `mlxcel-core` |

**Rationale:** `grow_rows` extends a buffer by the append rounded up to `step` rows, `write_rows` writes into spare rows, and `StepRows` carries the buffer plus its in-place proof between steps. The quantized MLA latent moved to the same helpers, so a future fix to growth lands once.

### 3.2 Keep the in-place proof on `RecurrentState`, outside snapshot state and `nbytes`

**Context:** The #1959 in-place write needs a handle to the array the owner's last write produced. If that handle were part of snapshot state, snapshots would carry it and memory accounting would count the buffer twice.

**Rationale:** `StepRows` splits into `(buffer, marker)` for storage between steps; the marker lives on `RecurrentState` beside the slots. A state restored from a prompt-cache snapshot has a fresh array id, fails the proof, takes one copying `slice_update`, and is back to in-place writes on the next token. `put` drops the marker when a slot is replaced, so a stale marker cannot pin a superseded buffer.

### 3.3 Refuse an inconsistent restored state instead of asserting

**Rationale:** `StepRows::append` asserts that the caller's valid length fits the buffer. That holds for states the layer built itself but not for a restored snapshot that does not match its token count. Checking every step-grown slot in `LayerCache::take`, before any tensor is moved out, turns a server-thread panic into an error and leaves the state intact.

### 3.4 Size only what grows in `kv_arch`

**Rationale:** The `glm5_next` arm charges per token the `kv_lora_rank` latent for every sparse layer plus `index_head_dim / index_kpool` of pooled key for each layer with its own indexer, rounded to `KV_CACHE_ALLOC_STEP` through `sum_groups`. Fixed state is charged once per sequence: each KDA layer's float32 `[H, D, D]` state and `[K - 1, 3 * H * D]` conv window, and the indexer layers' pending pool rows (at most `index_kpool - 1`). This follows how Raon-1's RDA state is sized.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
decode token -> latent = concatenate(latent, row)          O(S) copy, old buffer to allocator cache
             -> pooled = concatenate(pooled, new_pool)

[After]
decode token -> StepRows::append(row, prev = offset)
                  fits and marker proves own last write -> in-place row write
                  fits, no proof (restored, shared)      -> one copying slice_update
                  no room                                -> grow_rows by 256-row step
             marker stored on RecurrentState (not snapshotted, not in nbytes)
kv_arch: glm5_next arm = per-token (latent + pooled/kpool) x sparse layers
                       + per-sequence (KDA state + conv window + pending pool rows)
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/lib/mlxcel-core/src/cache/step_rows.rs` | `grow_rows`, `write_rows`, `StepRows`, in-place marker |
| `src/lib/mlxcel-core/src/cache/latent_quant.rs` | Uses the shared helpers |
| `src/lib/mlxcel-core/src/cache/layer_state.rs` | Marker storage on `RecurrentState`; `put` drops it |
| `src/models/glm5_next_sparse_cache.rs`, `glm5_next_attention.rs`, `glm5_next.rs` | Sparse latent and pooled keys through `StepRows`; offset check in `LayerCache::take` |
| `src/execution/kv_arch_glm5_next.rs`, `kv_arch.rs` | `glm5_next` sizing arm |
| `docs/benchmark_results/glm5-next-sparse-cache-m3ultra-2026-12-11.md` | Before and after measurements |

### 4.3 Data Model Changes

None. Snapshot contents are unchanged in meaning; buffers may hold spare rows past the valid length.

---

## 5. Learning Points

### 5.1 Functional updates and in-place writes can coexist with a proof

**Concept:** MLX's `slice_update` is functional and copies when another holder shares the buffer. Writing in place is safe only when the writer can prove no holder treats the target row as valid.

**Application in this PR:** The proof is a second handle to the array the owner's last write produced and the length right after it. If the buffer is still that array and the row lands at that length, the row was never valid for anyone else.

### 5.2 A small per-step saving can still matter for memory

**Concept:** Throughput gains from removing a copy scale with how much of the step the copy takes; allocator pressure scales with what each step leaves behind.

**Application in this PR:** The copy was 0.2 ms of a 220 ms step, so tok/s moved 1.3% at 16k, while the allocator cache dropped 3.2 GB. Both effects grow with context.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| Step growth | Extend a buffer in fixed row increments and fill spare rows | Replaces per-token concatenation |
| In-place marker (#1959) | Proof that a single-row write may skip MLX's copy | Makes decode writes O(1) |
| `kv_arch` | Per-architecture KV and state memory estimator | Scheduler and admission sizing |

### Related PRs/Issues
- Issue #3880: this work; closed by the PR.
- PR #3867: GLM-5 Next, whose review recorded the concatenation cost and the accounting gap.
- Issue #1959: the in-place write proof reused here.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 16 |
| Lines added | +1338 |
| Lines deleted | -107 |
| Tests added | `step_rows_tests.rs`, `glm5_next_cache_tests.rs`, `kv_arch_glm5_next_tests.rs`, `glm5_next_tests.rs` updates |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Performance | 1 | Step-grown sparse buffers with in-place row writes |
| Refactor | 1 | Shared `step_rows` helpers, `latent_quant` moved onto them |
| Feature | 1 | `kv_arch` arm for GLM-5 Next |
| Fix | 1 | Refuse inconsistent restored states; drop stale markers |
| Documentation | 2 | Benchmark record; `MLXCEL_KV_INPLACE_WRITE` entry now names the GLM-5 Next sparse buffers |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `4f42606ee` | perf | preallocate sparse-layer caches and size them in kv_arch |
| `21cb0ba3b` | fix | refuse sparse states whose offset outruns their buffer |
| `53b7cc262` | docs | add GLM-5 Next sparse-cache decode benchmark for #3880 |
| `e39b3a03b` | merge | origin/main |

---

## 8. Follow-up Actions

### Required
None.

### Monitoring Required
- Decode tok/s and allocator cache at contexts beyond 16k, where the removed copy grows.

### Future Improvements
- The indexer's `astype(pooled, FLOAT32)` still copies every pooled row each decode step, about 2 MiB per indexer layer at 16k (pre-existing). Storing pooled keys in float32, or scoring in the activation dtype, would remove it.
- `act_bytes` reads the dtype from the config; a float32 checkpoint whose config does not declare float32 is estimated at half its real size.

---

## Appendix

### A. Test Results
- `cargo test --lib glm5_next`: parity tests and the new step-growth, step-boundary and layer-state tests pass.
- `cargo test --lib execution::kv_arch`: GLM-5.3-Flash config fixture at 2048 and 16384 tokens.
- `cargo test -p mlxcel-core --lib cache::`: `step_rows` tests including snapshot-sharing safety, and the `latent_quant` regression.
- clippy `--lib --tests -D warnings` on both crates, `cargo fmt --check`: clean.

### B. Performance Benchmarks
See section 2.2 and `docs/benchmark_results/glm5-next-sparse-cache-m3ultra-2026-12-11.md`. Few runs on one host.

### C. References
- Issue #3880 and the PR body and review comments of #3883.
