# PR #3964: Stop burst chat turns from storing a decode-written snapshot

**Date**: 2026-12-14
**Reviewer**: -
**Status**: Completed (draft PR, open at the time of writing; closes #3934; validated on GB10 sm_121 only; no replay arm on unfixed main)
**Languages**: Rust (scheduler, tests), Python (bench script), Markdown (docs)
**Risk Level**: Low (the code change is one early branch in `donate_finished_burst_cache` that reuses the classic #3040 bookkeeping; the cost is lost truncated reuse on speculative paths that capture no boundary, the same trade #3040 made for classic serving)

## Executive Summary

Classic serving has stored no completion snapshot for a chat turn with a history boundary since #3040, because rows written by single-token decode (and the few generation-prompt rows past the boundary) reproduce no cold run. The speculative (`--model-draft`) bursts never run the classic `finish_prefill`, so that rule did not reach them: `donate_finished_burst_cache` stored an end-of-generation `Completion` entry keyed by the prompt plus the reply rows its state held. The prompt cache picks the longest exact prefix regardless of origin, so a next turn whose render extended `prompt + reply` adopted those decode-written rows over the boundary snapshot (23 tokens against the 10-token boundary on the tiny Mellum fixture, logprobs 1 to 2 ULP off a cold run from the first row, per the #3934 reproduction). A #1144 next-turn warm-up restoring that entry would also re-store the rows under the `Boundary` origin. The PR applies the classic predicate at the burst finish (option (a) in #3934): a snapshot-family chat turn with a boundary, with `MLXCEL_PROMPT_CACHE_DECODED_TAIL` off, is recorded in `prompt_cache_prompt_end_stored` before the donation's `considered` check, so the existing delegation stores nothing. It also adds `--no-tools` and `--turn-gap` to `scripts/bench_prompt_cache_replay.py`, because the chat route skips the warm-up for any request that parses tool calls and the script always sent tools, and it documents the warm-up and its partition in `docs/CONTINUOUS_BATCHING.md`. Six new tests cover the arms; four of them fail on unfixed `burst_donation.rs` (per the PR body). The live Mellum MTP replay inserted only `Boundary` snapshots, but no arm ran on unfixed main, so the PR claims no change in match counts.

---

## 1. Problem Statement

### 1.1 Background
- **#3040 rule (classic path).** `insert_prompt_end_snapshot` (`src/server/batch/scheduler/prompt_end_snapshot.rs`) records every snapshot-family sequence with a prompt-cache context in `prompt_cache_prompt_end_stored`, and returns without storing anything when the turn has a history boundary. At the finish, `donate_finished_sequence_cache` (`src/server/batch/scheduler/prompt_cache.rs`) removes the sequence from that set, removes its context, and stores nothing for a recorded snapshot-family sequence. The next chat turn resumes from the history-boundary snapshot (#1143) and prefills the generation prompt, the reply and its new text.
- **Burst path.** Every speculative arm donates through `donate_finished_burst_cache` (`src/server/batch/scheduler/burst_donation.rs`): the B=1 slice and the legacy run-to-completion burst (`MLXCEL_MTP_TICK_SLICE=0`) through `finish_speculative_b1` (`speculative_finalize.rs:484`), and the B>1 batched burst per row (`speculative_finalize.rs:347`). Since #3922 a B=1 slice on Mellum, Nemotron-H or Qwen 3.5 also stores the boundary snapshot during its prefill.
- **Lookup.** `snapshot_lookup` and `peek_snapshot_prefix` in `src/server/prompt_cache/store.rs` choose the longest exact prefix of any `SnapshotOrigin`.

### 1.2 Existing Issues
- **Decode-written rows adopted by the next turn.** A burst chat turn stored both `Boundary@10` and `Completion@23`. When turn 2's render reproduced turn 1's prompt and reply ids, the `Completion` entry was the longest prefix and won (reproduced in #3934 with a scratch test on the tiny Mellum fixture).
- **Warm-up relabelling (read from code in #3934, not reproduced there).** `run_next_prompt_cache_warmup` restores the longest prefix of any origin and stores its result as `SnapshotOrigin::Boundary`. Starting from a burst `Completion` entry, it re-stores decode-written rows under the `Boundary` origin, where no later rule can tell them apart.
- **A replay that never ran the warm-up.** `scripts/bench_prompt_cache_replay.py` always sent a tool list, and the chat route skips the #1144 warm-up for a request that parses tool calls, so its warm-up-on and `MLXCEL_DISABLE_CACHE_WARMUP=1` runs measured the same thing.
- **Docs that disagreed with the code.** `docs/CONTINUOUS_BATCHING.md` said the B>1 batched burst stores an end-of-generation snapshot; the doc comment on `donate_finished_burst_cache` said batched rows read offset 0 and are declined.

### 1.3 Risk Assessment
| Risk | Impact | Likelihood |
|------|--------|------------|
| Lost truncated reuse on paths that capture no boundary (B>1 batched, legacy burst, other drafter targets) | Medium (TTFT on those chat turns: the Mellum setup reused 156 and 170 tokens of a 156-token chat before #3922) | Certain on those paths; accepted as the #3040 trade |
| Default config affected | None today (no drafter, DECODED_TAIL off) | Becomes relevant if #3929 makes B=1 MTP the default on GB10 |
| Raw completion chains lose reuse | Low | Low: the skip requires `history_prefix_tokens`, which a raw completion does not set; a test pins that the raw chain still adopts its entry |
| Skip fires on an unhealthy or cache-inactive finish | Low | None: the branch requires `healthy_finish` and `prompt_cache_active()` |

---

## 2. Technical Review

### 2.1 The fix reuses the classic bookkeeping
The new branch at the top of `donate_finished_burst_cache` runs when the finish is healthy, the prompt cache is active, and `burst_turn_skips_end_snapshot(seq_id)` holds. That predicate is the classic one: `supports_snapshot_reuse()`, `!decoded_tail_snapshot_enabled()`, and a `prompt_cache_seq_ctx` entry with `history_prefix_tokens.is_some()`. The branch logs the once-per-process INFO line and inserts the sequence into `prompt_cache_prompt_end_stored`. The `considered` check then reads false, and the existing `!considered` branch calls `donate_finished_sequence_cache`, which clears the set entry and the context and stores nothing. No new storage path exists, and because the state offset is never read, no `state_offset_mismatch` reject is recorded for a skipped turn.

### 2.2 The predicate is "the turn has a boundary", not "this burst captured it"
A regenerated turn adopts the boundary snapshot an earlier request of the same turn stored, so its burst captures nothing (`burst_boundary_captured` stays empty), yet its end entry would still be the next turn's longest match. Keying on `burst_boundary_captured` would leave that case open. This matches the reasoning already written for the classic path in `prompt_end_snapshot.rs`.

### 2.3 What keeps the end-of-generation entry
Raw completions (no boundary), detached-KV (non-snapshot) families, and `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1`. One asymmetry with the classic path remains on purpose: a classic raw completion stores a prompt-end snapshot when its prefill finishes, while a raw-completion burst keeps its decode-written end-of-generation entry, because the burst has no prompt-end hook. Raw `/v1/completions` chains extend `prompt + reply`, so that entry is still what they reuse.

### 2.4 The INFO log
The log call moved ahead of the skip (it previously ran after the `considered` check, which a skipped turn no longer passes) and now runs only inside the skip branch. Its condition changed from "an untruncatable snapshot state" (recurrent layers or a wrapped sliding ring) to any snapshot family: once the end entry is gone, a truncatable state no longer gets truncated reuse either, so any snapshot-family chat turn without a captured boundary leaves the next turn nothing of its own. `blocks_snapshot_truncation` is deleted, the first parameter of `burst_misses_history_boundary` is renamed to `snapshot_family`, and the message now says the turn stores no end-of-generation entry and the next turn resumes from a boundary an earlier request stored or prefills cold.

### 2.5 B>1 batched arm (read from code)
`BurstContext::layer_state` is `None` for batched bursts (`src/server/batch/speculative_burst.rs`), so neither the MTP nor the DFlash batched arm is handed the rows' pool state; the adapters build their own caches from the prompts. A batched row's pool entry therefore reads offset 0, and a raw-completion row is declined as `state_offset_mismatch`. The doc comment was right and `docs/CONTINUOUS_BATCHING.md` was wrong; the doc now says the batched burst stores nothing for a raw completion either. A chat-turn row is skipped before the offset is read. This was not measured live.

### 2.6 `burst_donation_key` arm for Qwen 3.5 and Nemotron-H
#3934 asked which arm these families hit. The PR answers from the code only: both declare scheduler-owned layer state, so the B=1 slice's offset is the real state offset (the first arm, or a decline one past the tail). Chat turns no longer reach the key at all. Neither family was measured: no Nemotron-H MTP checkpoint is on the host, and a raw `/v1/completions` probe on `qwen3.8-27b-4bit` with the `qwen3.8-27b-mtp-bf16` drafter did not engage MTP (the exactness probe declined at block size 3 even with `MLXCEL_MTP_ALLOW_INEXACT=1`, not investigated).

### 2.7 Replay script
`--no-tools` drops the tool list so the warm-up can run, and the summary JSON records a `tools` field. `--turn-gap` sleeps after every request, cached and cold: the queued warm-up then runs on an idle scheduler, and a cold reference's own warm-up finishes before the next `/v1/cache/reset`, so the next reference does not adopt it. The default (`--turn-gap 0`, tools on) keeps the previous behavior.

### 2.8 Code Quality
- Stale comments are rewritten in `burst_donation.rs`, `prompt_end_snapshot.rs`, `burst_prefill_capture.rs` and `store.rs` (the last now says a chat turn, classic or speculative, stores a `Completion` entry only with DECODED_TAIL on since #3040 and #3934).
- The new tests live in a separate file, `scheduler_burst_chat_turn_tests.rs`, wired through `#[path]` in `scheduler/mod.rs`, and reuse helpers made `pub(super)` in `scheduler_burst_snapshot_tests.rs`.

---

## 3. Technical Decisions

### 3.1 Skip at the donation (option (a)) instead of an origin rule in lookup (option (b))
**Context:** Two places could stop the decode-written entry from winning: the burst finish, or the store's lookup.

**Alternatives considered:**
- Option (b): make lookup refuse to let a `Completion` entry beat the request's `Boundary` entry. This would not stop the warm-up from restoring the `Completion` entry and re-storing its rows as `Boundary`, and it adds origin policy to the store.
- Option (a): do not store the entry (chosen).

**Reason for choice:** Not storing the entry closes both the lookup path and the warm-up path, and it brings the burst finish to the same predicate the classic finish uses, so one rule governs both.

**Trade-off:** Chat turns on paths that capture no boundary lose the truncated reuse they had (the 156 and 170 token figures, now qualified in the doc as pre-#3922 and as including decode-written rows).

### 3.2 Record in `prompt_cache_prompt_end_stored` instead of an early return
**Reason for choice:** The `!considered` branch already clears the per-sequence bookkeeping the donation owns (the set entry and the context). Inserting into the set and letting that branch run keeps the cleanup in one place and keeps the reject counter untouched.

### 3.3 Drive the legacy and batched arms at their call sites
**Context:** The tiny fixtures cannot run a legacy burst (selected only by `MLXCEL_MTP_TICK_SLICE=0`) or a batched burst (only Gemma 4 and the DFlash targets batch).

**Reason for choice:** Both arms reach the same function. The tests call `finish_speculative_b1` (the B=1 and legacy call) and `donate_finished_burst_cache` directly as the batched loop does, on a classic fixture stopped mid-decode, with the sequence removed from `prompt_cache_prompt_end_stored` to mimic a burst that never finished its prefill classically.

**Trade-off:** These tests prove the donation logic, not that a real legacy or batched burst reaches it with the expected context.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
  burst finish -> donate_finished_burst_cache
    considered? -> read state offset -> burst_donation_key
                -> store Completion(prompt + reply rows held)
  next turn lookup: longest prefix wins -> Completion@23 over Boundary@10
  #1144 warm-up: restores Completion, re-stores as Boundary

[After]
  burst finish -> donate_finished_burst_cache
    healthy && cache active && snapshot family && !DECODED_TAIL && history boundary?
      -> log_burst_boundary_gap_once ; prompt_end_stored.insert(seq)
    considered (now false) -> donate_finished_sequence_cache -> clears, stores nothing
  next turn lookup / warm-up: longest prefix is the Boundary snapshot
  raw completion / detached-KV / DECODED_TAIL=1: unchanged
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/server/batch/scheduler/burst_donation.rs` | New `burst_turn_skips_end_snapshot`; skip branch before `considered`; log moved into it with a new condition and message; `blocks_snapshot_truncation` removed; `burst_misses_history_boundary` parameter renamed to `snapshot_family`; doc comments rewritten |
| `src/server/batch/scheduler/prompt_end_snapshot.rs`, `burst_prefill_capture.rs`, `src/server/prompt_cache/store.rs` | Comment updates only |
| `src/server/batch/scheduler/mod.rs` | Registers `scheduler_burst_chat_turn_tests` |
| `src/server/batch/scheduler_burst_chat_turn_tests.rs` (new) | Five tests: raw burst chain keeps its entry, warm-up restores the boundary, B=1/legacy finish stores nothing, batched row stores nothing, DECODED_TAIL keeps the entry |
| `src/server/batch/scheduler_burst_snapshot_tests.rs` | `stopped_mid_decode_with_history`, `peek_origin`; `run_mellum_chat` takes `Option<&[i32]>` and `max_tokens`; new extending-turn test; log-predicate test updated |
| `scripts/bench_prompt_cache_replay.py` | `--no-tools`, `--turn-gap`, `tools` field in output |
| `docs/CONTINUOUS_BATCHING.md` | #3040, warm-up, #3922 and #3907 paragraphs updated |

### 4.3 Data Model Changes
None. No API, flag, or environment variable change on the server.

---

## 5. Learning Points

### 5.1 A rule enforced in one finish path does not cover a parallel path
**Concept:** When several execution paths end in the same storage step, a policy enforced at a step only one of them passes through (`finish_prefill`) leaves the others uncovered.

**Application in this PR:** The #3040 rule lived in the classic prefill finish. The fix moves the same predicate into the function every burst arm calls, so the rule now applies at the common point.

### 5.2 "Longest prefix wins" turns any stored entry into policy
**Concept:** An origin-agnostic cache returns whatever is longest; a correctness rule about which rows may be reused has to be enforced at insert time, or every consumer (lookup and warm-up here) needs its own filter.

**Application in this PR:** Option (b) would have filtered lookup only and missed the warm-up. Not storing the entry covers every consumer.

### 5.3 Check that a benchmark actually exercises the feature
**Concept:** A feature gated off by a request property can silently make two benchmark arms identical.

**Application in this PR:** The replay always sent tools, so the warm-up never ran and its on/off rows were one measurement. The PR says so, adds `--no-tools`, and states the #3040 table's no-warm-up status as read from code, not re-measured.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| History boundary snapshot (#1143) | State captured where the chat history ends, keyed by the history tokens | The restore point a next chat turn should use |
| Completion snapshot | End-of-generation state keyed by `prompt + reply` rows held | The decode-written entry the PR stops storing for chat turns |
| `prompt_cache_prompt_end_stored` | Per-sequence set meaning "store nothing more at the finish" | The bookkeeping the fix reuses |
| #1144 next-turn warm-up | Idle-time prefill of the next turn's history from the longest stored snapshot, stored as `Boundary` | Second path through which decode-written rows could spread |
| `MLXCEL_PROMPT_CACHE_DECODED_TAIL` | Opt-in that restores the pre-#3040 behavior | Keeps the end entry for both classic and burst turns |

### Related PRs/Issues
- #3934 (closed by this PR), #3040, #3922 / PR #3923, #3909, #3907, #1144, #1143, #3929 (may make B=1 MTP the default on GB10), #3930 (cached-versus-cold partition for classic turn 2).

---

## 7. Verification

### PR test plan (from the PR body)
- Failing first: on unfixed `burst_donation.rs`, 4 of the 5 new chat-turn tests fail. The extending turn and the warm-up peek return `Completion@23` instead of `Boundary@10`; the B=1/legacy finish and batched-row tests store a snapshot.
- With the fix, `scheduler_burst_snapshot_tests` plus `scheduler_burst_chat_turn_tests`: 13 passed.
- Instead of the full `server::batch::scheduler` filter that #3934 lists, the PR ran these modules, all passing: completion_snapshot 9, model_owned_cache 10, warmup_boundary 7, prompt_cache_metrics 7, dflash_routing 4, quantized_snapshot 4, whole_prompt_hit 5, state_checkpoint 4, raon 2, request_memory 6, prompt_lookup 29, inkling_prompt_lookup 2, structure 2, prefill_span_coverage 3.
- `cargo clippy --profile test-fast --features cuda -p mlxcel --lib --tests -- -D warnings`, `cargo fmt --check` and the three `scripts/ci` checks pass. `ruff` is not installed on the host; the script passed only `py_compile`.

### Live replay (GB10, from the PR body)
`Mellum2.1-12B-A2.5B-Thinking-MTP`, `--model-draft` pointing at the model itself, `MLXCEL_ENABLE_MTP_B1=1`, `MLXCEL_SDPA_DETERMINISTIC=1`, `--live-replies --verify`, n=1 per arm. Every run inserted only `origin=Boundary` snapshots (0 `Completion`) and logged 0 `state_offset_mismatch`.

| workload | warm-up | warm-ups run | match cold |
|---|---|---|---|
| issue default (thinking on, tools) | on | 0 | 8 of 16 |
| issue default (thinking on, tools) | `MLXCEL_DISABLE_CACHE_WARMUP=1` | 0 | 8 of 16 |
| thinking off, tools | on / off | 0 / 0 | 14 / 14 of 16 |
| thinking off, `--no-tools --turn-gap 3` | on | 16 | 14 of 16 (C2, C3) |
| thinking off, `--no-tools --turn-gap 3` | `MLXCEL_DISABLE_CACHE_WARMUP=1` | 0 | 15 of 16 (C2) |

In the issue's configuration the two warm-up arms are one measurement: the requests carry tools, so no warm-up runs (and with thinking on and 32 tokens the replies are empty, which also skips it). In the `--no-tools` rows the warm-up entry was adopted at boundary + 40 tokens. C3 differs only with the warm-up: it adopted 7,054 tokens (restored from the 7,014-token boundary) where the other arm adopted 7,014. Both are chained hits off the cold grid, consistent with #3930 but not attributed further.

### Orchestrator gate
Orchestrator gate on bb7be1231 (main merged, GB10, gpu-lock, `--test-threads=1`): clippy `-D warnings` (lib and tests) clean; lib filters `server::batch::scheduler` 400 passed, `prompt_cache` 435, `burst` 102, `mtp_policy` 66, `model_provider` 90, `prompt_lookup` 41, 0 failed, every run exited cleanly; contract checks and fmt green.

Nemotron-H live replay (orchestrator, fix branch only, n=1): `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` with its embedded MTP head as drafter (adaptive policy loaded a persisted Enable verdict, acceptance about 0.71), `MLXCEL_SDPA_DETERMINISTIC=1`, `--ctx-size 32768` (the checkpoint resolves to 4096 otherwise), `bench_prompt_cache_replay.py --verify` with tools: 16 requests, 124,710 of 178,282 prompt tokens reused, 9 of 16 identical to the cold reference (mismatches A3 to A7, A9, C3). The server inserted 32 snapshots, all `origin=Boundary`, and no end-of-generation entry. No unfixed-main arm ran, so the 9 of 16 is not compared against a baseline, and the mismatches are not attributed (the #3930 partition effect is the likely cause, unverified). The `--no-tools --turn-gap 3` arm, which exercises the warm-up, was stopped by host memory pressure before it produced results and was not rerun.

Correction (2026-12-14): this replay did not exercise the speculative burst. With `--ctx-size 32768` and the default auto `--parallel`, startup logged `kv_unified=true`, and in that mode `try_speculative_burst` declines without a log line (found during #3960, PR #4035). The "acceptance about 0.71" is the persisted verdict the policy loaded at startup, not a measurement from this run. The row therefore shows classic decode storing only `Boundary` snapshots, which #3040 already covered, and is not evidence for the burst fix on Nemotron-H. Without `--ctx-size` the burst on this checkpoint aborts the server on the second burst request on current main; that crash is tracked in #4036.

---

## 8. Change Summary

### Statistics (PR commits only)
| Item | Value |
|------|-------|
| Files changed | 9 |
| Lines added | +419 |
| Lines deleted | -85 |
| Tests added | 6 (5 in `scheduler_burst_chat_turn_tests.rs`, 1 in `scheduler_burst_snapshot_tests.rs`); 2 existing tests adapted |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Bug fix | 1 | Burst chat turns with a boundary store no end-of-generation snapshot |
| Tests | 6 | Extending turn, raw chain, warm-up, B=1/legacy finish, batched row, DECODED_TAIL |
| Tooling | 1 | Replay script `--no-tools` and `--turn-gap` |
| Docs | 1 | `docs/CONTINUOUS_BATCHING.md` paragraphs for #3040, the warm-up, #3922 and #3907 |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `8a2848b70` | fix | stop burst chat turns from storing a decode-written snapshot |
| `626a5736a` | update | let the prompt-cache replay exercise the next-turn warm-up |
| `a8d08e673` | docs | qualify the burst donation and warm-up replay claims |

The branch also carries `bb7be1231`, a merge of main, which adds no change of its own.

---

## 9. Limitations and Follow-up

### Not validated in this PR
- **No unfixed-main replay arm.** Every live row ran on the fix, so the PR claims no change in match counts. On Mellum the next render does not extend `prompt + reply`, so main likely adopted the boundary too; the defect evidence is the seam tests and the #3934 reproduction.
- **`burst_donation_key` arm unmeasured.** The arm for Nemotron-H and Qwen 3.5 is stated from code only. No Nemotron-H MTP checkpoint was available, and the Qwen 3.5 probe (`qwen3.8-27b-4bit` with `qwen3.8-27b-mtp-bf16`) did not engage MTP; why the exactness probe declined at block size 3 was not investigated.
- **Warm-up reachable only without tools.** The chat route skips the #1144 warm-up for any request that parses tool calls, so the warm-up arm can be measured only with `--no-tools`; the issue's default workload cannot exercise it, and the #3040 replay table's no-warm-up status is read from code, not re-measured.
- **Mismatches not attributed.** #3934 defines a pass as every row matching cold or every mismatch attributed. The C2 and C3 mismatches are described as consistent with the #3930 partition effect, not attributed.
- **Real legacy and batched bursts not run.** Those arms are covered at their donation calls only; the B>1 decline for raw completions is read from code.
- The `--no-cache-prompt` turn-2 comparison was not run (that server uses a different partition on every turn, #3930). The full `server::batch::scheduler` filter and `ruff` were not run.

### Recommended
- [ ] Re-run the replay on unfixed main against this branch in an extending-render workload to show the match-count effect directly.
- [ ] Measure the `burst_donation_key` arm on Nemotron-H and Qwen 3.5 once an MTP pairing engages.
- [ ] Revisit this trade if #3929 makes B=1 MTP the default.

---

## Appendix

### A. Reproduction
```sh
cargo test --profile test-fast --features cuda -p mlxcel --lib scheduler_burst_snapshot_tests -- --test-threads=1
cargo test --profile test-fast --features cuda -p mlxcel --lib scheduler_burst_chat_turn_tests -- --test-threads=1
scripts/bench_prompt_cache_replay.py --port 8080 --label warmup-on --live-replies --verify --no-tools --turn-gap 3 --out r.json
```

### B. References
- `src/server/batch/scheduler/burst_donation.rs`
- `src/server/batch/scheduler/prompt_end_snapshot.rs`, `src/server/batch/scheduler/prompt_cache.rs`
- `src/server/batch/scheduler/speculative_finalize.rs` (donation call sites)
- `src/server/batch/scheduler_burst_chat_turn_tests.rs`, `src/server/batch/scheduler_burst_snapshot_tests.rs`
- `scripts/bench_prompt_cache_replay.py`, `docs/CONTINUOUS_BATCHING.md`
- Issue #3934 and the PR body of #3964
