# Technical Report: PR #3923 - Capture the chat history-boundary snapshot inside the MTP drafter prefill

**Date**: 2026-12-13
**Status**: Needs Follow-up (open at the time of writing; closes #3922; Qwen 3.5 and Nemotron-H are verified on tiny fixtures only)
**Languages**: Rust
**Risk Level**: Medium (moves the burst prefill partition of Nemotron-H and Qwen 3.5 chat prompts onto the classic snapshot boundaries, and adds a prompt-cache insert from slice 0 of every covered B=1 MTP slice)

## Executive Summary

A B=1 MTP speculative slice runs its prompt prefill inside the drafter target, over sequence state it borrows from the pool for all of slice 0. The scheduler therefore never saw the state at the chat history boundary, and the burst stored only an end-of-generation snapshot keyed by `prompt + reply`. On a state that cannot be truncated (Nemotron-H and Qwen 3.5 recurrent layers, Mellum once its 1,024-token ring wraps) the next chat turn cached 0 tokens. PR #3915 only logged that gap. This PR closes it for the Mellum, Nemotron-H (text and Nano Omni) and Qwen 3.5 (text, MoE and VLM) targets: the scheduler builds a capture for the history boundary before it borrows the pool, the adapter runs its prefill in segments that end at that boundary and hands the borrowed `&[LayerState]` to the capture right after the boundary segment, and the scheduler stores the copy through the classic insert path (`prompt[..boundary]`, `SnapshotOrigin::Boundary`, same gates) before slice 0 can finish. On GB10, `Mellum2.1-12B-A2.5B-Thinking-MTP` over three chat turns starting at 2,354 tokens now caches 0/2351/2365 tokens (main: 0/0/0), with every reply byte-identical to a cached classic server (#1201). To get a segment that ends at the boundary, Nemotron-H and Qwen 3.5 now split their burst prefill at the classic plan's snapshot boundaries, which is a partition change for those two families. The B>1 batched burst, the legacy run-to-completion burst (`MLXCEL_MTP_TICK_SLICE=0`) and the other drafter targets (including Gemma 4) still store no boundary snapshot and still log the #3915 INFO line.

---

## 1. Problem Statement

### 1.1 Background

Classic serving splits a chat prompt's prefill at its history boundary and copies the sequence state there (#1143). The next chat turn, whose prompt starts with the same rendered history, resumes from that copy. Since #3040 a chat turn with a history boundary stores no completion snapshot at all, because a decode-written tail does not match any cold prefill partition; the boundary snapshot is the only entry the next turn can adopt.

A speculative MTP burst (`--model-draft`) does not finish its prefill through the classic path. The drafter target adapter forwards the prompt itself and keeps the hidden states the drafter needs, and in the B=1 slice design (#3052) the adapter holds `pool.layer_state_mut(seq_id)` for the whole of slice 0. The scheduler cannot read the state between pieces, so no boundary snapshot was taken.

### 1.2 Existing Issues

- **A chat turn after a burst caches 0 on untruncatable states.** The burst's only stored entry is the end-of-generation snapshot keyed by `prompt + reply`. The re-rendered next chat turn does not extend that key, and a recurrent state or a wrapped sliding ring cannot be cut back to the shared prefix. Mellum with a 2,354-token first turn cached 0 on turns 2 and 3; Nemotron 3.5 Super VL NVFP4 cached 0 on chat turn 2 while raw `/v1/completions` chains reused 537 and 600 tokens (measured in #3915).
- **#3915 took the log-and-document branch.** It added `burst_misses_history_boundary` and a once-per-process INFO line, and filed the exact fix as #3922. #3878 (PR #3911), which blocked edits to the target adapters, has since merged.
- **Nemotron-H and Qwen 3.5 burst prefills did not split at snapshot boundaries.** Nemotron-H forwarded the prompt in prefill-chunk pieces only, and Qwen 3.5 in one forward. Neither had a piece that ends at the history boundary, so even a capture hook would have had no point to fire at.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Speculative chat on Nemotron-H, Qwen 3.5 or long-context Mellum re-prefills the whole history every turn | Medium (TTFT grows with conversation length; no wrong output) | High before this PR |
| The new segmenting changes the arithmetic of the burst prefill and breaks drafter-versus-classic byte identity (#1201) | High (silent output divergence) | Low on Mellum (partition unchanged, measured identical); unmeasured on real Nemotron-H and Qwen 3.5 checkpoints |
| A captured snapshot is stored under the wrong key or after the request's prompt-cache context is dropped | High (wrong prefix state adopted) or lost reuse | Low (stored through the classic insert path, before the slice-0 finish check) |

---

## 2. Technical Review

### 2.1 Security

No new input surface. The capture positions come from `history_boundary_split`, which the classic plan already uses, and the stored key is `seq.prompt_tokens[..boundary]`. The insert goes through the same gates as `insert_history_boundary_snapshot` (minimum prefix, memory reserve, snapshot growth gate, unsupported KV modes), so a burst cannot store anything classic serving would refuse.

### 2.2 Performance

The decode loop is unchanged. The prefill gains one `eval` of the boundary segment's hidden state and one state copy per covered chat turn, the same work classic prefill does at that boundary. Nemotron-H and Qwen 3.5 chat prompts forward in more pieces than before (split at the system-prompt root, the history boundary and the periodic checkpoints). No throughput or TTFT benchmark was run.

GB10, `Mellum2.1-12B-A2.5B-Thinking-MTP` with `--model-draft` pointing at itself, `MLXCEL_ENABLE_MTP_B1=1`, `MLXCEL_SDPA_DETERMINISTIC=1`, three chat turns starting at 2,354 tokens (past the 1,024-token window):

| Case | Cached tokens (turns 1/2/3) | Output |
|------|-----------------------------|--------|
| main | 0 / 0 / 0 | not compared |
| This PR | 0 / 2351 / 2365 | every turn ran as an MTP slice (acceptance 0.74 to 0.92); each reply byte-identical to a classic server with the same cache settings (#1201) |

A `--no-cache-prompt` classic server matched turns 1 and 3 but differed on turn 2 from about the sixth reasoning token. The same difference appears between the cached and uncached classic servers, so it is classic cache-resume against cold prefill, predates this change, and was not investigated here.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none in API or flags. Behavior change: Nemotron-H and Qwen 3.5 burst prefills (B=1 slice and legacy burst) now split a chat prompt at the classic snapshot boundaries. A raw completion keeps the old partition unless `--checkpoint-min-step` configures periodic checkpoints. Qwen 3.5 still forwards each segment in one piece, where classic cuts a segment longer than the prefill chunk into chunk pieces, so its burst partition moves closer to classic but does not equal it for long segments.
- **New Dependencies**: none.
- **Compatibility**: CUDA on GB10 for the Mellum real-checkpoint run. Qwen 3.5 MTP cannot run on GB10 (`Qwen35Model::mtp_exactness_allows` requires Metal; `qwen3.8-27b-4bit` declined to classic even with `MLXCEL_MTP_ALLOW_INEXACT=1`). Nemotron 3.5 Super VL NVFP4 (about 70 GB) was not run on the shared host. Metal was not run.

### 2.4 Code Quality

- **Tests**: five new tests and one extended (section 7). Implementer scoped suites under `gpu-lock` with `--test-threads=1`: 117 passed, 0 failed, 3 ignored (need a real checkpoint). Implementer also ran clippy `-D warnings` (lib and tests, cuda), `cargo fmt --check` and the three `scripts/ci` checks.
- **Orchestrator gate (clippy plus scoped tests)**: passed on 10379ebf9 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` clean; 12 scoped filters (mtp_prefill_capture, scheduler_burst_snapshot_tests, nemotron_h_mtp, qwen3_5_mtp_target, mellum_mtp, state_snapshot, speculative_burst, speculative_slice_tests, prompt_cache, scheduler_completion_snapshot_tests, scheduler_whole_prompt_hit_tests, scheduler_state_checkpoint_tests) 606 passed, 0 failed, 20 ignored; contract checks and `cargo fmt --check` green
- **Structure**: the segmenting lives in one helper (`run_prefill_segments`) shared by the three adapters, so each adapter only supplies its per-segment forward and its way of reaching the borrowed state. The insert path gained a `SnapshotSource` parameter instead of a second copy of its gates.
- **Technical Debt**: the B>1 batched burst, the legacy burst and Gemma 4 remain uncovered (section 8).

---

## 3. Technical Decisions

### 3.1 Capture inside the adapter's prefill rather than prefill the history classically first

**Context:** The scheduler needs the state at the history boundary, but the adapter holds it borrowed for the whole of slice 0.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Run the history segment through the classic planned prefill, snapshot, then start the burst at the boundary | No adapter changes | The drafter loses the prefix hidden states it seeds from; draft quality drops on every chat turn |
| End the borrow at the boundary and re-borrow | Scheduler reads the pool as usual | Splits slice 0 into two sessions; the adapter owns sampling of the first token at the end of the prefill |
| **Chosen: a `PrefillCapture` the scheduler builds before borrowing, called by the adapter on the borrowed `&[LayerState]` right after the boundary segment** | Drafter keeps its full prefix; forwarded arithmetic is unchanged; one borrow | Each covered adapter needs the hook; families without it stay uncovered |

**Rationale:** The issue rejected the first option for the drafter-context reason. The capture only reads the state, and each capture point ends one of the prefill's ranges, so the adapter runs the same ranges in the same order with or without it. `run_prefill_segments` groups ranges into runs ending at capture points, forwards each run, evaluates the run's hidden before calling back (as classic prefill evaluates the piece that ends on a snapshot boundary), and concatenates the hidden states along the sequence axis so the caller sees the shapes one call would have returned. Without a capture it forwards all ranges in one call, the previous behavior.

**Trade-offs:** The extra `eval` at the boundary forces materialization one piece earlier than the uncaptured path. It does not change values, and classic prefill does the same.

### 3.2 Detach snapshot capture from the pool (`LayerStateCapture`)

**Context:** `snapshot_sequence_state` read the layers from `pool.layer_state(seq_id)`, which the borrowed adapter makes unavailable.

**Rationale:** `LayerStateCapture` holds the family's `StatePolicy` and the sequence id, is built from the model before the pool is borrowed (returning `None` when the model keeps its own snapshot hooks, has no snapshot encoding, or declines this sequence), and applies `policy.snapshot` to any `&[LayerState]`. `snapshot_sequence_state` now builds one and applies it to the pool state, so both paths share the same encoder and the same refusal logging.

### 3.3 Store through the classic insert path, before the slice-0 finish check

**Context:** The captured copy must be keyed and gated exactly like a classic boundary snapshot, and a request that finishes within slice 0 drops its prompt-cache context in the finalize step.

**Rationale:** `insert_model_state_snapshot` was split into `insert_state_snapshot` with a `SnapshotSource` (`Pool` or `Captured(Option<ModelStateSnapshot>)`); every gate before the snapshot read is shared. `store_burst_prefill_capture` runs right after `begin_slice_session` returns `Ok` and before `job.finished()` is checked, while `prompt_cache_seq_ctx` still holds the context. The key is `prompt[..boundary]` with `SnapshotOrigin::Boundary`, and `encoded_span` is the full prompt length, which selects the RoPE regime of the key as classic does. If the adapter never reached the boundary, nothing is stored and a debug line records it.

**Trade-offs:** If `begin_slice_session` fails, the capture is dropped with it; the request then has no boundary entry, as on main.

### 3.4 Split Nemotron-H and Qwen 3.5 at the classic snapshot boundaries

**Context:** The capture needs a prefill piece that ends at the boundary. Mellum (like Gemma 4) already split at the classic boundaries via `mtp_prefill_ranges`; Nemotron-H and Qwen 3.5 did not.

**Rationale:** Nemotron-H gains `NemotronHModel::mtp_prefill_ranges`, which builds `PrefillPlan::with_prefix(len, start, splits, chunk, caps)` with the model's own `PrefillCaps`, the plan classic prefill builds; `forward_prefill_ranges_with_hidden_for_sequence` now takes those ranges. Qwen 3.5 uses the shared `mtp_prefill_ranges` with chunk 0 (no chunking), so it splits only at boundaries. Both adapters gain `with_prefill_boundary`, which the scheduler and the legacy burst (`speculative_burst.rs`) now pass. This moves the burst partition onto the classic one, which is what #1201 byte identity requires, rather than away from it.

**Trade-offs:** The partition change is a behavior change for those families even where no capture is taken (legacy burst, raw completions with periodic checkpoints). Qwen 3.5 still differs from classic for any segment longer than the prefill chunk. Neither family's real-checkpoint output was compared against classic in this PR.

### 3.5 Suppress the #3915 INFO line only when an entry was stored

**Rationale:** `burst_misses_history_boundary` gains a `boundary_captured` argument fed from `burst_boundary_captured`, a per-sequence set filled only when the insert raised the store's `inserts` counter, and cleared in `release_sequence_caches`. A capture that the insert gates declined (prefix too short, memory reserve) still logs the gap at finish, so the log keeps meaning "this turn left nothing to resume from".

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
slice 0: borrow pool -> adapter prefill (Nemotron-H: chunks only; Qwen 3.5: one forward)
  -> first token -> ... -> finish: store end-of-generation snapshot (prompt + reply)
next chat turn on an untruncatable state: cached 0

[After]
slice 0: burst_prefill_capture(seq) (boundary from history_boundary_split, LayerStateCapture)
  -> borrow pool -> adapter prefill split at classic boundaries
       -> segment ending at boundary: eval hidden, capture.take(boundary, &layers)
  -> adapter releases pool -> store_burst_prefill_capture: insert prompt[..boundary], Boundary
  -> (finish check) -> ... -> finish: end-of-generation donation unchanged
next chat turn: adopts the boundary snapshot as after classic decode
```

### 4.2 Key Code Changes

**File: `src/models/mtp_prefill_capture.rs`** (new, +142): `PrefillCaptureSink` (blanket impl for closures), `PrefillCapture` (points plus sink, `segments`, `take`), and `run_prefill_segments`.

**File: `src/server/batch/scheduler/burst_prefill_capture.rs`** (new, +183): `SnapshotSource`, `mtp_prefill_captures_snapshots` (the seven covered `LoadedModel` variants), `BurstPrefillCapture` (single point, key tokens, `encoded_span`, `LayerStateCapture`, `RefCell` slot), `burst_prefill_capture` and `store_burst_prefill_capture`.

**File: `src/server/prompt_cache/state_snapshot_dispatch.rs`** (+58/-17): `LayerStateCapture` and the refactored `snapshot_sequence_state`.

**File: `src/server/batch/scheduler/prompt_cache.rs`** (+70/-11): `insert_state_snapshot` with `SnapshotSource`, `insert_captured_state_snapshot`, doc updates on `history_boundary_split` and `snapshot_splits`.

**File: `src/server/batch/scheduler.rs`** (+26/-5): builds the capture in `start_mtp_slice_b1`, passes `with_prefill_boundary` and `with_prefill_capture` to the Mellum, Nemotron-H, Nano Omni and Qwen 3.5 adapters, and stores the capture before the finish check.

**Adapters**: `mellum_mtp_target.rs` (+31/-5), `nemotron_h_mtp_target.rs` (+55/-11), `nemotron_h_mtp_hooks.rs` (+44/-15), `qwen3_5_mtp_target.rs` (+82/-8, including the VLM wrapper's forwarding builders).

**Other**: `burst_donation.rs` (+11/-1), `mod.rs`, `config.rs`, `handoff.rs` (the `burst_boundary_captured` set and its lifecycle), `speculative_burst.rs` (+8/-4, legacy burst passes boundaries), `state_snapshot.rs` (re-export), `mellum_mtp_drafter.rs` (test module made `pub(crate)` for fixture reuse).

**Docs**: `docs/CONTINUOUS_BATCHING.md` (+2/-2): rewrites the speculative chat paragraph with the covered paths, the partition change and the GB10 measurement, and lists the paths that still log the gap.

### 4.3 Data Model Changes

None. The stored entry has the same format and origin as a classic boundary snapshot.

---

## 5. Learning Points

### 5.1 A borrow that spans a phase hides the state from its owner

The B=1 slice borrows pool state for all of slice 0 for good reasons (the adapter owns the prefill and the first sample). The cost was that every scheduler-side hook keyed on "state after piece N" stopped working. Handing the adapter a prebuilt, read-only capture restores the hook without splitting the borrow.

### 5.2 A capture point must be a partition point

A snapshot of a recurrent or ring state is only valid at a position the prefill actually stops at. Adding the hook to Nemotron-H and Qwen 3.5 therefore required changing their partition, which is the part of this PR with real output risk. Mellum needed only the hook because it already followed the classic plan.

### 5.3 Gate side effects on what actually happened

The INFO suppression keys on the store's insert counter, not on "a capture was attempted". A declined insert leaves the gap visible.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `PrefillCapture` | Capture positions plus a sink, handed to an MTP target adapter | The hook into the drafter prefill |
| `run_prefill_segments` | Forwards ranges in runs ending at capture points and calls back between them | Shared segmenting for three adapters |
| `LayerStateCapture` | Snapshot encoder detached from the pool | Captures from borrowed layers |
| `history_boundary_split` | Classic chat history boundary for a sequence | Source of the capture point and key |
| `SnapshotOrigin::Boundary` | Origin tag for history-boundary entries | Same tag classic uses |
| `MLXCEL_SDPA_DETERMINISTIC` | Deterministic CUDA SDPA routing | Needed for the #1201 comparison |

### Related PRs/Issues
- Issue #3922: this work. #3915 / #3909: logged the gap and documented it.
- #3878 (PR #3911): adapter edit lock, now merged.
- #1143: classic history-boundary snapshot. #3040: no completion snapshot for chat turns with a boundary.
- #1201: MTP output byte-identical to classic decode. #3794: burst cache donation.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 22 |
| Lines added | +1148 |
| Lines deleted | -85 |
| Tests added | 5 (plus 1 extended) |

New tests: `chat_turn_after_a_burst_adopts_the_boundary_snapshot` in `scheduler_burst_snapshot_tests` (tiny Mellum with a 4-token window, a real slice through the scheduler, a 10-token history: turn 2 caches 10; with the capture disabled it fails with 0 versus 10); `mellum_prefill_capture_reads_the_boundary_state`, `nemotron_h_prefill_capture_reads_the_boundary_state` and `qwen35_prefill_capture_reads_the_boundary_state` in `mtp_prefill_capture_adapter_tests` (the capture changes neither the first token, the drafter hidden nor the final state, and the copy equals a separate prefill of `prompt[..boundary]`); `segments_end_at_capture_points_and_cover_every_range` in `mtp_prefill_capture_tests`. Extended: `burst_misses_history_boundary_only_for_snapshot_chat_turns` covers `boundary_captured`.

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | Boundary snapshot capture in the B=1 MTP slice for Mellum, Nemotron-H and Qwen 3.5 |
| Behavior change | 1 | Nemotron-H and Qwen 3.5 burst prefill split at classic snapshot boundaries |
| Refactor | 2 | `LayerStateCapture`; `insert_state_snapshot` with `SnapshotSource` |
| Observability | 1 | INFO gap line skipped when the boundary entry was stored |
| Documentation | 1 | `docs/CONTINUOUS_BATCHING.md` speculative chat paragraph |
| Tests | 3 files | Scheduler, adapter and segmenting tests |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `10379ebf9` | feat | capture the history boundary inside the MTP prefill |

---

## 8. Follow-up Actions

### Required
- [x] Orchestrator gate (clippy plus scoped tests): passed on 10379ebf9 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` clean; 12 scoped filters (mtp_prefill_capture, scheduler_burst_snapshot_tests, nemotron_h_mtp, qwen3_5_mtp_target, mellum_mtp, state_snapshot, speculative_burst, speculative_slice_tests, prompt_cache, scheduler_completion_snapshot_tests, scheduler_whole_prompt_hit_tests, scheduler_state_checkpoint_tests) 606 passed, 0 failed, 20 ignored; contract checks and `cargo fmt --check` green

### Monitoring Required
- `cached_tokens` on chat turns 2+ of speculative servers on Nemotron-H and Qwen 3.5; the INFO gap line should no longer appear for B=1 slices on covered families.
- Drafter-versus-classic output identity on Nemotron-H and Qwen 3.5 chat prompts, since their burst partition changed.

### Future Improvements
- Verify on real checkpoints: Qwen 3.5 MTP on Metal (blocked on GB10 by `mtp_exactness_allows`), Nemotron 3.5 Super VL NVFP4.
- Cover the B>1 batched burst and the legacy burst (`MLXCEL_MTP_TICK_SLICE=0`), which still store no boundary snapshot, and the other drafter targets such as Gemma 4, which already split at the boundaries but take no capture.
- Chunk Qwen 3.5 burst segments longer than the prefill chunk to match the classic partition exactly.
- Investigate the classic cached-versus-`--no-cache-prompt` turn-2 divergence on Mellum (predates this PR).

---

## Appendix

### A. Test Results
- Implementer: scoped suites under `gpu-lock`, `--test-threads=1`: 117 passed, 0 failed, 3 ignored; clippy `-D warnings` (lib and tests, cuda), `cargo fmt --check`, three `scripts/ci` checks.
- Orchestrator gate: passed on 10379ebf9 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` clean; 12 scoped filters (mtp_prefill_capture, scheduler_burst_snapshot_tests, nemotron_h_mtp, qwen3_5_mtp_target, mellum_mtp, state_snapshot, speculative_burst, speculative_slice_tests, prompt_cache, scheduler_completion_snapshot_tests, scheduler_whole_prompt_hit_tests, scheduler_state_checkpoint_tests) 606 passed, 0 failed, 20 ignored; contract checks and `cargo fmt --check` green

### B. Performance Benchmarks
- Adoption and output comparison: see 2.2. No throughput or TTFT benchmark was run.

### C. References
- Issue #3922, PR #3923.
- `docs/CONTINUOUS_BATCHING.md`.
