# Technical Report: PR #3915 - Adopt non-16-aligned whole prompt-cache entries, guard the paged multimodal floor, and log the chat-after-MTP-burst reuse gap

**Date**: 2026-12-13
**Status**: Needs Follow-up (open draft at the time of writing; closes #3909)
**Languages**: Rust
**Risk Level**: Medium (changes the match length the store reports for every APC lookup that extends a non-aligned whole entry, and therefore where a dense-KV hit splits a text prompt)

## Executive Summary

Issue #3909 collected two prompt-cache adoption gaps (plus a paged guard found while fixing the first) measured in the #3898 investigation (PR #3908). First, an APC match was floored to a 16-token block, so a multimodal request, which must adopt the whole stored entry (#124), could never hit an entry whose length is not a multiple of 16. The store now hashes the request's partial tail block and reports the entry length when it equals the entry's stored tail hash. Granite Docling with one image and `--enable-vlm-prefix-cache` now caches 0, 928 and 955 tokens over three turns (turn 3 was 0). Added during implementation: on the paged backend the adopt floors to 32-token pool blocks after the #124 gate, so each paged arm now declines a multimodal adopt when the floor would install less than the verified match. The second gap, a chat turn after an MTP burst that caches 0, took the log-and-document branch: the exact fix (boundary snapshots captured inside each drafter target's prefill) was not done. Text requests also get the whole-entry match, which moves the split point of a dense-KV hit and exposes one documented prefill-partition near-tie on Granite Docling turn 2.

---

## 1. Problem Statement

### 1.1 Background

PR #3908 reproduced two prompt-cache gaps on current main and left them open. Both concern the point where a stored entry becomes an adopted prefix, and both are server-only. Issue #3909 asked for both to be fixed in one PR with a single verification pass, with the store fix at the call site rather than in `apc_consistent_prefix_len`, whose doc says the flooring is deliberate.

### 1.2 Existing Issues

- **A multimodal hit needs an entry length that is a multiple of 16.** With `--enable-vlm-prefix-cache`, Granite Docling (`ibm-granite/granite-docling-v2-2b`) chat turn 2 cached 928 of 942, but turn 3 cached 0. `lookup_longest_prefix` clamps the trie match with `apc_consistent_prefix_len`, which floors to a 16-token block (944 of a 955-token entry). `adopt_dense_prefix` then applies the #124 whole-entry rule and declines. A 928-token entry (58 blocks) hit only because it happened to be aligned.
- **The paged pool-block floor can leave part of a whole-entry match to the token path.** On the paged backend the adopt floors to the 32-token pool block after the #124 gate has already accepted the match. Once the store reports whole non-aligned entries, the floor can install less than the verified match, and the floored-off tail of the stored entry, which can hold media placeholder tokens, would be re-prefilled through the token path of a multimodal request.
- **A chat turn after an MTP burst caches 0.** On Nemotron 3.5 Super VL NVFP4 with `--model-draft`, raw `/v1/completions` chains reuse the cache (537, then 600), but a chat turn 2 after a turn-1 burst caches 0. A burst runs its prefill inside the drafter target and stores only an end-of-generation entry keyed by `prompt + reply`, which the re-rendered next turn does not extend (#3794 item 2, #3040). Nothing logged this.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Multimodal follow-up turns miss whenever the stored entry is not 16-aligned, so `--enable-vlm-prefix-cache` pays off on a fraction of turns | Medium (lost reuse, no wrong output) | High before this PR |
| A pool-floored multimodal adopt re-prefills media placeholder tokens through the token path | High (wrong prompt state) | Low (needed whole entries to be reported first; guarded in this PR) |
| The whole-entry match changes the split point of text dense-KV hits and so the prefill partition | Low to Medium (near-tie token flips at temperature 0) | Medium; observed once on Granite Docling turn 2 |
| An MTP chat turn caching 0 looks like a broken cache | Medium (wrong debugging path) | Medium before this PR |

---

## 2. Technical Review

### 2.1 Security

No new input surface. The tail check reuses `hash_block`, the same keyed digest as the stored chain (`mlxcel:apc:block:v1` domain, parent hash, tokens, `key.mm_digest` as the extra input), so a request cannot match a tail stored under another media digest. `apc_whole_entry_tail_check_respects_multimodal_digest` pins that. The new INFO line is fixed text with no request content.

### 2.2 Performance

No decode-path code changed. The tail check adds one `hash_block` over fewer than `block_size` tokens per candidate lookup that reaches it, and only for non-aligned entries.

Granite Docling 2B, `--enable-vlm-prefix-cache`, one image, three chat turns, GB10:

| Case | Adopted tokens (turns 1/2/3) | Output vs cold |
|------|------------------------------|----------------|
| Before this PR | 0 / 928 / 0 | not run |
| After | 0 / 928 / 955 | all three replies equal a `--no-cache-prompt` run of the same messages, under `MLXCEL_SDPA_DETERMINISTIC=1` |

Text requests, `--decode-storage-backend dense`, `MLXCEL_SDPA_DETERMINISTIC=1`, three chat turns:

| Case | Adopted tokens (turns 1/2/3) | Output vs cold |
|------|------------------------------|----------------|
| Pre-fix control (2026-12-10 build from the primary tree, not `0c8e94979`) | 0 / 176 / 224 | turn 2 matched cold |
| After | 0 / 182 / 244 | turns 1 and 3 equal cold; turn 2 diverges at completion token 31 |

The turn-2 divergence is a near-tie: ` in` at -0.8125 against `,` at -0.875 warm, reversed cold. A cold run with `--prefill-chunk-size 182` reproduces the warm reply byte for byte, so it is the documented prefill-partition class: the hit now splits the prompt at 182 where it split at 176 before, and a cold run that splits at 182 agrees. The pre-fix turn 2 also split the prompt, at 176. The orchestrator accepted this as consistent with the existing prompt-cache contract (equal output needs equal partitions, `docs/CONTINUOUS_BATCHING.md`). The paged backend's adopted lengths for text do not change, because floor32(floor16(n)) == floor32(n).

Mellum2.1-12B-A2.5B-Thinking-MTP with `--model-draft` pointing at itself and `MLXCEL_ENABLE_MTP_B1=1` (every turn ran as a burst):

| Chat | Cached tokens, turns 2 / 3 | INFO line |
|------|----------------------------|-----------|
| 156-token first turn (below the 1,024-token window) | 156 / 170 (truncated completion snapshot restores) | not logged |
| 2,354-token first turn (past the window, ring wrapped) | 0 / 0 | logged exactly once |

Not rerun: Nemotron 3.5 Super VL NVFP4 (70 GB). Its pool state uses `LayerState::Recurrent`, which the log predicate covers. Not run: the Qwen3.8-27B MTP check (the probe declined) and a short-prompt Mellum rerun with the final, widened predicate.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. The store reports a longer match only when the request extends a whole non-aligned entry and the tail block hash verifies. A diverging tail keeps the floored match. `apc_consistent_prefix_len` is unchanged.
- **New Dependencies**: none. `hash_block` in `block_hash.rs` becomes `pub(super)`.
- **Compatibility**: CUDA on GB10 only. Metal was not run.

### 2.4 Code Quality

- **Tests**: seven new tests (section 7). Scoped suites under `gpu-lock` with `--test-threads=1` (implementer): `apc_integration_tests` 14, `apc_lookup` 10, `scheduler_whole_prompt_hit_tests` 5, `scheduler_burst_snapshot_tests` 6, `scheduler_prompt_cache_tests` 31, `server::prompt_cache::store` 63, `scheduler_model_owned_cache_tests` 10, `scheduler_prompt_cache_metrics_tests` 7, `scheduler_completion_snapshot_tests` 9, `scheduler_paged_sliding_tests` 10. Implementer-side also: clippy `-D warnings` (lib and tests, cuda), `cargo fmt --check`, `check_used_by`, `check_env_var_docs`, `check_cross_repo_refs`.
- **Orchestrator gate on the branch merged with main**: clippy `-D warnings` (lib and tests), `cargo fmt --check` and the four `scripts/ci` checks clean; tests all pass: apc_integration_tests 14, apc_lookup 10, scheduler_whole_prompt_hit_tests 5, scheduler_burst_snapshot_tests 6, scheduler_prompt_cache_tests 31, server::prompt_cache::store 63, scheduler_model_owned_cache_tests 10, scheduler_prompt_cache_metrics_tests 7, scheduler_completion_snapshot_tests 9, scheduler_paged_sliding_tests 10, scheduler_concurrent_capture 2, snapshot_sizing 32, speculative_burst 75.
- **Technical Debt**: unchanged. The exact branch of item 2 is a known limit filed as a follow-up.

---

## 3. Technical Decisions

### 3.1 Verify the partial tail block at the store call site

**Context:** `apc_consistent_prefix_len` floors to a block boundary on purpose, so a non-aligned entry cannot be matched in full by it.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Change `apc_consistent_prefix_len` to return the entry length | One function | Its doc says the flooring is deliberate; other callers expect block-aligned results |
| Extend only when `key.mm_digest` is non-empty (multimodal-only) | Text hit split points and warm-versus-cold output unchanged | Text requests keep missing non-aligned whole entries; two lookup behaviours to maintain |
| **Chosen: new helper `apc_whole_entry_prefix_len`, called at the store call site after the floor, for all requests** | Helper unchanged; the stored chain already hashes the partial tail; text gains the same whole-entry reuse | Moves where a dense-KV text hit splits the prompt (section 2.2) |

**Rationale:** The helper returns `entry_len` only when it is not block-aligned, the trie match covers the whole entry, the request holds at least `entry_len` tokens, the floored match equals the entry's full-block length (every full block agreed), the candidate chain has exactly `full_blocks + 1` hashes, and the recomputed tail hash (parent = last full block hash, or `ApcBlockHash::ZERO` for an entry shorter than one block) equals the entry's last hash. Any other case returns `floored` unchanged, so a request that differs inside the tail block keeps the floored result.

**Trade-offs:** The multimodal-only fallback was considered and not taken. It would keep text output exactly as before, at the price of text requests not reusing non-aligned whole entries. If exactness for text matters more than that reuse, it remains available as a one-condition change.

### 3.2 Decline a multimodal adopt when the pool floor installs less than the verified match

**Context:** The paged backend floors the adopt to 32-token pool blocks after the #124 gate. With whole non-aligned entries now reported, the floor can fall short of the match.

**Rationale:** Each paged arm computes `adoptable` and now declines (`PromptCacheRejectReason::ModeMismatch`, with the floor and match lengths in the message) when `require_whole_entry && adoptable < matched_len`. This covers the sliding-family arm (`largest_reusable_prefix`), the plain paged arm, and the detached-paged release path (which releases the detached set, records the reject and falls back to cold prefill). No part of the stored entry then reaches the token-path suffix. The test `multimodal_request_declines_a_pool_floored_whole_entry` pins it. It also passes on the pre-fix lookup, which declined earlier at the gate, so it guards the new combination rather than proving a regression.

**Trade-offs:** A multimodal request on the paged backend whose entry length is not a multiple of 32 still prefills cold. That is the safe outcome, and matches what happened before.

### 3.3 Log and document the MTP chat gap instead of capturing a boundary snapshot

**Context:** The exact branch needs the burst to store a history-boundary entry that the next turn adopts, byte-identical to a cold turn 2 and to classic decode (#1201).

**Rationale:** That needs a capture hook inside each drafter target's prefill loop (the model MTP prefill loops), which a sibling unit was editing, plus #1201 byte-identity proofs. The issue allowed the alternative: one INFO reason per process, following `multimodal_cache_bypass` and `log_once`, plus a note in `docs/CONTINUOUS_BATCHING.md`. `burst_misses_history_boundary` is true only when the state cannot be truncated (a snapshot family whose layers include `Recurrent` or `KvAndRecurrent`, or a `Rotating` ring whose offset passed its window, searched through `Composite`), the family is not paged-sliding (which anchors on pool blocks), and the chat history boundary lies strictly inside the prompt and is a prefix of it. Truncatable families, such as Mellum below its window, reuse the truncated completion snapshot and so are not logged.

**Trade-offs:** The next chat turn on these families still caches 0. Exact post-burst boundary snapshots were filed as a follow-up issue by the orchestrator.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
trie match -> apc_consistent_prefix_len (floor to 16) -> 944 of a 955-token entry
  -> adopt_dense_prefix: multimodal needs whole entry (#124) -> decline

[After]
trie match -> apc_consistent_prefix_len (unchanged) -> apc_whole_entry_prefix_len
  -> tail block hash equals the entry's stored tail hash -> 955 (whole entry)
  -> adopt; paged arms decline a multimodal adopt if the 32-token floor < match
```

### 4.2 Key Code Changes

**File: `src/server/prompt_cache/apc_lookup.rs`** (+63/-1): `apc_whole_entry_prefix_len`, documented with its six conditions. Imports `hash_block`.

**File: `src/server/prompt_cache/store.rs`** (+18/-2): the APC-on branch of `lookup_longest_prefix` binds the floored result and passes it through `apc_whole_entry_prefix_len`.

**File: `src/server/prompt_cache/block_hash.rs`** (+1/-1): `hash_block` becomes `pub(super)`.

**File: `src/server/batch/scheduler/prompt_cache_adopt.rs`** (+36): `multimodal_floor_short` and `multimodal_floor_decline` closures used by the two paged arms of the clone path, and the same check in the detached-paged adopt path.

**File: `src/server/batch/scheduler/burst_donation.rs`** (+84): `log_burst_boundary_gap_once` (an `AtomicBool`-guarded INFO line, called from `donate_finished_burst_cache`), `blocks_snapshot_truncation` and `burst_misses_history_boundary`.

**Tests**: `apc_integration_tests.rs` (+78), `scheduler_whole_prompt_hit_tests.rs` (+107), `scheduler_burst_snapshot_tests.rs` (+58). `scheduler_prompt_cache_metrics_tests.rs` (+6/-2) only widens `production_scheduler` and `run_turn` to `pub(super)` for reuse.

**Docs**: `docs/CONTINUOUS_BATCHING.md` (+3/-1: the speculative chat gap and the corrected Docling flag-on account with the new 0/928/955 and 0/182/244 measurements), `docs/turbo-kv-cache.md` (+3/-1: APC matching of a whole entry's partial last block).

### 4.3 Data Model Changes

None. Stored chains already contained the tail block hash.

---

## 5. Learning Points

### 5.1 A deliberate floor and a whole-entry rule compose into a silent miss

Each rule was correct alone: APC verifies in whole blocks, and a multimodal hit must cover the whole entry so media placeholders never reach the token path. Together they made the hit depend on the entry length modulo 16. Because the stored chain already covers the tail, the fix is a verification, not a new data structure.

### 5.2 Fixing a lookup moves downstream floors into view

Reporting a longer match exposed the 32-token pool floor, which sat behind the old shorter match. A guard test can pass on the pre-fix lookup (as `multimodal_request_declines_a_pool_floored_whole_entry` does) and still be worth keeping, because it pins the new combination.

### 5.3 Warm-versus-cold equality needs matched partitions

Moving the adoption length from 176 to 182 changed one token at a near-tie. The cold run with `--prefill-chunk-size 182` is the control that separates a partition effect from an adoption defect.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `apc_whole_entry_prefix_len` | Lifts a floored APC match to the whole entry when the partial tail block hash verifies | The store-side fix |
| `apc_consistent_prefix_len` | APC floor to a block boundary, unchanged | Cause of the turn 3 miss |
| `require_whole_entry` | Multimodal adopt rule from #124 | Why a floored match was declined |
| `burst_misses_history_boundary` | Predicate for the INFO log | Which families cannot reuse after a burst |
| `MLXCEL_SDPA_DETERMINISTIC` | Routes CUDA decode to `sdpa_vector` | Needed for the warm-versus-cold comparisons |

### Related PRs/Issues
- Issue #3909: this work; PR #3908 and issue #3898: the investigation that found both gaps.
- #124: the multimodal whole-entry gate.
- #3794 item 2 and #3040: a burst stores only an end-of-generation entry.
- #1201: MTP byte-identity with classic decode, required by the exact branch.
- #3907: snapshot captured during a multi-row decode, same scheduler code.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 11 |
| Lines added | +457 |
| Lines deleted | -8 |
| Tests added | 7 |

New tests: `apc_whole_entry_match_covers_non_aligned_entry_tail` (35-token entry: 35 on extend, 32 on a differing token 35) and `apc_whole_entry_tail_check_respects_multimodal_digest` (digest isolation) in `apc_integration_tests`; `multimodal_request_adopts_non_aligned_whole_entry_under_apc` and `multimodal_request_declines_a_pool_floored_whole_entry` in `scheduler_whole_prompt_hit_tests` (with the helper `non_aligned_entry_fixture`); `burst_misses_history_boundary_only_for_snapshot_chat_turns` in `scheduler_burst_snapshot_tests`. The store tests and `multimodal_request_adopts_non_aligned_whole_entry_under_apc` fail on the pre-fix lookup (32 versus 35; declined).

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Fix | 2 | Non-aligned whole-entry match; paged multimodal floor guard |
| Observability | 1 | One-time INFO line for the chat-after-burst gap |
| Documentation | 2 | Batching limit and Docling measurements; APC partial-tail note |
| Tests | 3 | Store, scheduler and predicate tests |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `209120677` | fix | adopt non-aligned whole entries and log the MTP chat gap |
| `bfc53b485` | fix | guard multimodal paged floor and widen the MTP chat log |
| `5d723887f` | merge | origin/main into the branch (local at the time of writing) |

---

## 8. Follow-up Actions

### Required
- [x] Orchestrator gate on the merged branch (clippy, scoped tests, `scripts/ci` checks): passed.
- [ ] Exact branch of item 2: capture a history-boundary snapshot inside each drafter target's prefill so the next chat turn after a burst adopts it, byte-identical to a cold turn and to classic decode (#1201). Filed as a follow-up issue by the orchestrator.

### Monitoring Required
- `cached_tokens` on multimodal follow-up turns with `--enable-vlm-prefix-cache`, and the `ModeMismatch` reject count on paged backends.
- Whether the speculative-chat INFO line appears in deployments that expect chat reuse.

### Future Improvements
- If text exactness against a cold run matters more than non-aligned whole-entry reuse, apply the tail extension only when `key.mm_digest` is non-empty (considered, not taken).
- Not done: Nemotron Super rerun, Qwen3.8-27B MTP check (probe declined), short-prompt Mellum rerun with the widened predicate, Metal. The text near-tie rests on one Granite Docling run.

---

## Appendix

### A. Test Results
- Implementer scoped suites: see 2.4.
- Orchestrator gate: clippy `-D warnings` (lib and tests), `cargo fmt --check` and the four `scripts/ci` checks clean; tests all pass: apc_integration_tests 14, apc_lookup 10, scheduler_whole_prompt_hit_tests 5, scheduler_burst_snapshot_tests 6, scheduler_prompt_cache_tests 31, server::prompt_cache::store 63, scheduler_model_owned_cache_tests 10, scheduler_prompt_cache_metrics_tests 7, scheduler_completion_snapshot_tests 9, scheduler_paged_sliding_tests 10, scheduler_concurrent_capture 2, snapshot_sizing 32, speculative_burst 75.

### B. Performance Benchmarks
- Adoption and output comparisons: see 2.2. No throughput benchmark was run; no decode-path code changed.

### C. References
- Issue #3909 and PR #3908.
- `docs/CONTINUOUS_BATCHING.md`, `docs/turbo-kv-cache.md`.
