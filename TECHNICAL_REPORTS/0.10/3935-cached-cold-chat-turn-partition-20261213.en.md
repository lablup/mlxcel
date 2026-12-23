# Technical Report: PR #3935 - Explain the cached versus cold chat turn 2 difference

**Date**: 2026-12-13
**Status**: Needs Follow-up (open at the time of writing; closes #3930; the issue's original prompt was not reproduced)
**Languages**: Rust, Markdown
**Risk Level**: Low (no behavior change: one debug log line, two tests, test helper visibility, and a documentation paragraph)

## Executive Summary

Issue #3930 reported that a classic cached server and a classic `--no-cache-prompt` server agreed on chat turns 1 and 3 but diverged on turn 2 on Mellum, and asked whether the history-boundary restore breaks the bit-identity guarantee in `docs/CONTINUOUS_BATCHING.md`. This PR finds that it does not: the difference is the prefill partition, and no code fix is made. A chained turn 2 adopts turn 1's history-boundary snapshot (2,717 tokens in the measured prompt), and 2,717 is not a split point of a cold turn 2 plan, so `PrefillPlan::reproduces` is false and the hit forwards pieces the cold run never ran. The issue's baseline mixes in a second difference: a `--no-cache-prompt` server has no history-boundary split on any turn, so it is a different partition from a cache-enabled server even on turn 1. On GB10 with `Mellum2.1-12B-A2.5B-Thinking-MTP` and `MLXCEL_SDPA_DETERMINISTIC=1`, the chained turn 2 parts from a cache-enabled cold turn 2 at completion token 11 on a one-unit near-tie, and pinning `--prefill-chunk-size 2717` on both servers makes them identical in tokens and top-two logprobs at all 64 positions. The PR adds a per-piece `tracing::debug!` line in `run_prefill_piece`, two scheduler tests on the tiny Gemma 3 fixture that pin both partition shapes, and a documentation paragraph that records the accepted difference.

## 1. Problem Statement

### 1.1 Background

Classic serving splits a chat prompt's prefill at its history boundary and stores the sequence state there (#1143). The next chat turn, whose prompt starts with the same rendered history, adopts that snapshot and prefills the rest. The prefill plan (`src/lib/mlxcel-core/src/prefill_plan.rs`) states the guarantee precisely: two runs that forward the same pieces from the same KV state are bitwise identical, so a hit reproduces the cold run exactly only when its adopted prefix ends on a split point of the cold plan (`PrefillPlan::reproduces`). `docs/CONTINUOUS_BATCHING.md` already recorded that a chained multi-turn hit usually fails the plan half of that condition and that bf16 logit differences of one to three units in the last place then move a greedy stream at a near-tie.

### 1.2 Existing Issues

- **Unexplained turn 2 divergence.** During #3922 / PR #3923 validation (Mellum, three chat turns, first turn 2,354 tokens, `max_tokens` 48), the cached classic server and the `--no-cache-prompt` classic server diverged on turn 2 from about the sixth reasoning token. The MTP burst server matched the cached classic server on every turn, so the effect predates #3923; the #3923 report listed it under Future Improvements.
- **The comparison itself was not the guaranteed one.** The plan guarantee covers a cache hit against a cold request on a cache-enabled server. The issue compared against a server with no prompt cache, which plans no history-boundary split at all.
- **No way to see the partition.** Nothing logged which ranges each request forwarded, so two runs could not be compared piece by piece without a debugger.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| The restore loses or corrupts state and chat turns 2+ silently change output | High (wrong prefix state) | Ruled out for the measured case: the partition-matched control is bit-identical |
| Operators read cached versus `--no-cache-prompt` divergence as a cache bug | Low (support load, wasted investigation) | High without the documentation paragraph |
| The new debug line costs time on the prefill path | Low | Low (one event per prefill piece, filtered out at the default level) |

---

## 2. Technical Review

### 2.1 Security

No new input surface. The debug line logs the sequence id and integer ranges only, no prompt text or tokens.

### 2.2 Performance

The decode loop and the prefill arithmetic are unchanged. The added `tracing::debug!` fires once per prefill piece (not per token), and its fields are integers and two plan lookups (`adopted()`, `ends_at_boundary()`, the latter a small split-set `contains`). No benchmark was run because no compute path changed.

Measurement that settled the root cause, GB10, `Mellum2.1-12B-A2.5B-Thinking-MTP` bf16, `MLXCEL_SDPA_DETERMINISTIC=1`, temperature 0, 64 completion tokens, three chat turns of 2,720 / 2,785 / 2,829 tokens with fixed assistant history, partitions read from the new `prefill piece` lines:

| Turn 2 comparison | Partition | Result |
|---|---|---|
| Cold, cache-enabled, default chunk (reference) | `prefill[0..2048)+prefill[2048..2782)+prefill[2782..2785)` | reference |
| Chained hit, default chunk | `adopted[0..2717)+prefill[2717..2782)+prefill[2782..2785)`; donor wrote `[0..2048)+[2048..2717)` | parts at completion token 11: ` would` (-0.75) over ` listed` (-0.875) chained, ` listed` (-0.625) over ` would` (-0.875) cold |
| Repeat adopting its own boundary (2,782) | `adopted[0..2782)+prefill[2782..2785)` | identical tokens and top-two logprobs, 64/64 |
| Chained hit vs cold, `--prefill-chunk-size 2717` on both servers | hit `adopted[0..2717)+prefill[2717..2782)+prefill[2782..2785)`, cold `prefill[0..2717)+prefill[2717..2782)+prefill[2782..2785)` | identical tokens and top-two logprobs, 64/64 |
| `--no-cache-prompt` run twice (null arm) | turn 1 `prefill[0..2048)+prefill[2048..2720)` | identical, 64/64 |

The bf16 logit spacing at this magnitude is 0.125, so the flip at token 11 is a one-unit near-tie. None of these runs adopted a decode-written snapshot; every adopted entry was a prefill-written boundary snapshot. In this prompt the `--no-cache-prompt` server already differed from the cached server on turn 1 (the issue saw them agree there, which is consistent with the cache-off run having a different partition and simply no near-tie on that turn).

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. No API, flag or default changed.
- **New Dependencies**: none.
- **Compatibility**: real-checkpoint evidence is CUDA on GB10 only. Metal was not run. The tests use the tiny Gemma 3 fixture and are backend-independent in what they assert (plan shapes plus a token comparison).

### 2.4 Code Quality

- **Tests**: two new tests in `src/server/batch/scheduler_chained_turn_partition_tests.rs`. Implementer: the `scheduler_prompt_cache_plan_tests`, `scheduler_chained_turn_partition_tests` and `planned_prefill` filters under gpu-lock with `--test-threads=1`, 18 passed; clippy `-D warnings` (lib and tests, cuda), `cargo fmt --check` and the three `scripts/ci` checks.
- **Orchestrator gate**: passed on 4add44c9f (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` clean; filters scheduler_chained_turn_partition_tests 2, scheduler_prompt_cache_plan_tests 15, planned_prefill 1, prompt_cache 433 (17 ignored), scheduler_whole_prompt_hit_tests 5, scheduler_completion_snapshot_tests 9 passed, 0 failed; contract checks and `cargo fmt --check` green
- **Structure**: the new test module reuses `plan_scheduler` and `run_turn` from `scheduler_prompt_cache_plan_tests` (made `pub(super)`) and `prompt` / `test_store` from `scheduler_model_owned_cache_tests` rather than copying a scheduler harness.
- **Technical Debt**: unchanged. The accepted difference is documented rather than removed (section 3.1).

---

## 3. Technical Decisions

### 3.1 Document the difference instead of changing the partition

**Context:** the chained hit forwards from turn 1's boundary, and the cold run of turn 2 splits only at chunk edges and at turn 2's own boundary. Turn 1's boundary is on that cold grid only by coincidence.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Adopt and split only on a fixed grid (periodic checkpoints at a small interval) and stop adopting the history-boundary snapshot | Chained hits would reproduce cold runs exactly | Re-prefills up to one interval per turn; loses the reuse #1143 exists for |
| Make the cold plan also split at every earlier turn's boundary | Cold and chained grids would match | A cold request does not know the previous turns' boundaries; the partition would depend on conversation history the server is not given |
| Disable boundary adoption (`MLXCEL_DISABLE_BOUNDARY_SNAPSHOT=1` already exists) | Removes the split | Turn 2+ re-prefills the whole history |
| **Chosen: no code change; record the measurement and the reason in `docs/CONTINUOUS_BATCHING.md`** | Keeps full reuse; the guarantee in `prefill_plan.rs` already says when identity holds | A chained chat turn matches its cold run only when the partitions happen to coincide |

**Rationale:** the partition-matched control (chunk 2717 on both servers) is bit-identical over 64 tokens and the self-adopting hit is too, so the restore loses no state. The only remaining difference is rounding from a different partition, which the documentation already accepted for chained hits. A fix would trade a large, guaranteed TTFT cost for exactness that greedy decoding only needs at near-ties.

**Trade-offs:** cached and cold chat turns can still produce different greedy text. The documentation now says so with a concrete measurement, so the next report of this shape can be closed by comparing `prefill piece` lines.

### 3.2 Compare against a cache-enabled cold run, not `--no-cache-prompt`

**Context:** the issue's baseline was a `--no-cache-prompt` server.

**Rationale:** without a prompt cache the scheduler plans no history-boundary split, so turn 1 is `prefill[0..2048)+prefill[2048..2720)` where the cache-enabled server runs `prefill[0..2048)+prefill[2048..2717)+prefill[2717..2720)`. That server is a third partition on every turn, so any agreement with it is coincidental and it cannot test the restore. The guarantee is stated for a hit against a cold request on the same (cache-enabled) configuration, so that is the comparison the PR measures and the tests pin. The first test also pins the cache-off plan explicitly (`off_first.boundary() == None`) so the distinction survives in code.

### 3.3 A debug log line per prefill piece

**Context:** diagnosing the issue required knowing the exact ranges each request forwarded.

**Rationale:** the line sits in `run_prefill_piece`, the single place every planned piece goes through, and logs `start`, `end`, `padded_len`, `prompt_len`, `adopted` and `boundary_split`. At `debug` level it costs nothing in normal operation and gives an operator a direct way to check `reproduces` by eye on a real server. A metrics counter was not needed because the question is per request, not aggregate.

### 3.4 Pin plan shapes on the tiny fixture, scaled to the Mellum geometry

**Context:** the tiny Gemma 3 fixture cannot be relied on to produce a specific near-tie flip.

**Rationale:** the tests scale the Mellum geometry down (H1 = 20, H2 = 30, chunk 8, generation prompt 3 tokens): the adopted prefix lies past the first chunk edge and is not a multiple of the chunk, as 2,717 is relative to 2,048. The negative test asserts plan facts only (`!miss_plan.split_points().contains(&H1)`, `!hit_plan.reproduces(&miss_plan)`, and the cache-off plans differ), not a token difference. The positive test pins the chunk to H1 on both schedulers and asserts `reproduces` plus equal generated tokens (4 tokens). The claim that the partition alone causes the real Mellum flip therefore rests on the GB10 control arm, not on the tiny test.

---

## 4. Implementation Details

### 4.1 Architecture Changes

None. The partition the scheduler plans is unchanged:

```
cold turn 2 (default chunk 2048):  [0..2048) [2048..2782) [2782..2785)
chained turn 2:                    adopted[0..2717) [2717..2782) [2782..2785)
cold tail from 2717:               [2782..2785) only, since [2048..2782) starts before 2717
=> tail has 1 piece, hit has 2 pieces => reproduces == false
```

### 4.2 Key Code Changes

**File: `src/server/batch/scheduler/planned_prefill.rs`**
```rust
tracing::debug!(
    seq_id = %seq.seq_id,
    start = piece.range.start,
    end = piece.range.end,
    padded_len = piece.padded_len,
    prompt_len = seq.prompt_tokens.len(),
    adopted = plan.adopted(),
    boundary_split = plan.ends_at_boundary(piece),
    "prefill piece"
);
```

The module doc now points at the #3930 case as a documented instance of a hit that does not reproduce.

**File: `src/server/batch/scheduler_chained_turn_partition_tests.rs`** (new, registered in `scheduler/mod.rs`)

- `a_chained_turn_is_a_different_partition_from_its_cold_run`: chunk 8. Turn 1 plans `[0,8) [8,16) [16,20) [20,23)`; the chained turn 2 caches 20 and plans `[20,28) [28,30) [30,33)`; the cold turn 2 plans `[0,8) [8,16) [16,24) [24,30) [30,33)`, which has no split at 20, so `reproduces` is false. The cache-off scheduler (`with_prompt_cache(None)`) plans no boundary, `[0,8) [8,16) [16,23)` for turn 1 and `[0,8) [8,16) [16,24) [24,32) [32,33)` for turn 2, different from both.
- `a_chained_turn_reproduces_a_cold_run_when_the_chunk_lands_on_its_boundary`: chunk 20. The donor writes `[0,20)` as one piece, the chained turn plans `[20,30) [30,33)`, the cold turn plans `[0,20) [20,30) [30,33)`; `reproduces` is true and the four generated tokens are equal.

**File: `src/server/batch/scheduler_prompt_cache_plan_tests.rs`**: `plan_scheduler` and `run_turn` become `pub(super)`.

**File: `docs/CONTINUOUS_BATCHING.md`**: a paragraph and table after the chained-hit paragraph with the Mellum measurement, the cache-off distinction, and the conclusion that this is the accepted partition difference, not a restore defect.

### 4.3 Data Model Changes

None.

---

## 5. Learning Points

### 5.1 Check that the baseline is the configuration the guarantee covers

The issue compared a cached server with a server that had no prompt cache. Turning the cache off also removes the history-boundary split, so the baseline changed two things at once. Before attributing a divergence to restore, compare against a cold request on the same configuration, and read both partitions.

### 5.2 A chunk grid restarts at the adopted prefix

In the tiny test the chained turn's chunk pieces run from where it resumed (`[20,28)`), while the cold run's chunk edges stay at 16 and 24. So a hit that resumes off the cold grid differs in more than its first piece: every later chunk edge up to the next shared split moves too. `reproduces` compares the whole tail from the adopted prefix on, not only the first piece, so it reports that as well.

### 5.3 A partition-matched control separates rounding from state loss

Pinning `--prefill-chunk-size` to the adopted boundary on both servers puts the boundary on the cold grid. If the outputs then agree bit for bit, the restore lost nothing and the original difference is partition rounding. Pair it with a null arm (`--no-cache-prompt` run twice) to show the setup is deterministic.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `PrefillPlan::reproduces` | True when the hit's pieces equal the cold plan's pieces from the adopted prefix on | The exact condition for bit identity |
| `PrefillPlan::split_points` | The plan's split positions | 2,717 is absent from the cold turn 2 plan |
| History-boundary snapshot | State stored at the end of the rendered chat history | What turn 2 adopts |
| `--prefill-chunk-size` | Prefill chunk length (default 2048) | Used to put the boundary on the cold grid |
| `MLXCEL_SDPA_DETERMINISTIC` | Deterministic CUDA SDPA routing | Required for run-to-run identity on GB10 |
| `prefill piece` | New debug event in `run_prefill_piece` | Reads each request's partition |

### Related PRs/Issues
- Issue #3930: this work. Surfaced during #3922 / PR #3923 validation.
- #1143: classic history-boundary snapshot. #3040: no completion snapshot for chat turns with a boundary.
- #3898: the earlier partition explanation in `docs/llama-server-compat.md` ("Reproducible greedy output").
- #3906 / PR #3910: a different bf16 flip (snapshot captured beside another row); not this cause.
- #3934: decode-written burst snapshots and the #1144 warm-up, a separate partition question.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 5 (before this report) |
| Lines added | +171 |
| Lines deleted | -3 |
| Tests added | 2 |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Observability | 1 | `prefill piece` debug line per forwarded piece |
| Tests | 1 file (2 tests) | Chained versus cold versus cache-off partitions on tiny Gemma 3 |
| Test support | 1 | `pub(super)` on `plan_scheduler` and `run_turn` |
| Documentation | 2 | `docs/CONTINUOUS_BATCHING.md` paragraph and table; `planned_prefill.rs` module doc |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `63ba05799` | test | pin the chained chat turn partition against its cold run (WIP) |
| `4add44c9f` | docs | explain the cached versus cold chat turn 2 difference |

The first commit's subject still carries "(WIP)" and its body says it was not yet compiled; the tests were run afterwards (section 2.4), and the squash merge uses the PR title.

---

## 8. Follow-up Actions

### Required
- [ ] passed on 4add44c9f (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` clean; filters scheduler_chained_turn_partition_tests 2, scheduler_prompt_cache_plan_tests 15, planned_prefill 1, prompt_cache 433 (17 ignored), scheduler_whole_prompt_hit_tests 5, scheduler_completion_snapshot_tests 9 passed, 0 failed; contract checks and `cargo fmt --check` green

### Monitoring Required
- Further reports of cached versus cold chat divergence: compare the `prefill piece` lines of both runs before investigating restore.

### Future Improvements
- Reproduce the issue's original prompt (first turn 2,354 tokens, 2,351 adopted on turn 2, `max_tokens` 48, divergence near the sixth token). This PR measured a different three-turn prompt.
- Record turn 3 pieces and top-two gaps, which the issue asked for; the PR's evidence covers turn 2 only.
- If exact chained-versus-cold identity is ever required, the fixed-grid option in section 3.1 is the known route, at the cost of re-prefilling up to one interval per turn.
- #3934 covers the decode-written burst snapshot partition, which this PR does not address.

---

## Appendix

### A. Test Results
- Implementer: `scheduler_prompt_cache_plan_tests`, `scheduler_chained_turn_partition_tests` and `planned_prefill` filters under gpu-lock, `--test-threads=1`: 18 passed. clippy `-D warnings` (lib and tests, cuda), `cargo fmt --check`, three `scripts/ci` checks.
- Orchestrator gate: passed on 4add44c9f (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` clean; filters scheduler_chained_turn_partition_tests 2, scheduler_prompt_cache_plan_tests 15, planned_prefill 1, prompt_cache 433 (17 ignored), scheduler_whole_prompt_hit_tests 5, scheduler_completion_snapshot_tests 9 passed, 0 failed; contract checks and `cargo fmt --check` green

### B. Performance Benchmarks
- None run; no compute path changed. Output comparison: see 2.2.

### C. References
- Issue #3930, PR #3935.
- `docs/CONTINUOUS_BATCHING.md` (chained-hit paragraphs).
- `src/lib/mlxcel-core/src/prefill_plan.rs` (`PrefillPlan::reproduces`).
- `TECHNICAL_REPORTS/0.10/3923-mtp-burst-boundary-snapshot-capture-20261213.en.md` (section 2.2, where the divergence was first noted).
