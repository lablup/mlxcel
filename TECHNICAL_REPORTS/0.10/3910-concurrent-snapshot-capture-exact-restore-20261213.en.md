# Technical Report: PR #3910 - Pin exact restore of a prompt-cache snapshot captured beside another decoding row

**Date**: 2026-12-13
**Status**: Needs Follow-up (open draft at the time of writing; closes #3907)
**Languages**: Rust, Markdown
**Risk Level**: Low (two tests and a documentation paragraph; no runtime change)

## Executive Summary

Issue #3907 reported that a 35-token prefix snapshot captured while another request was decoding made a later sequential request flip one token, and suspected the capture or the restore. It is neither. On `0c8e94979` with `SenseNova-Loop-9B` bf16, the sequential rerun that restores the concurrently captured snapshot matches a solo cold run bit for bit over 96 positions, and all 126 tensors of the stored snapshot hash identically to a solo capture. The output that moves is the concurrent request's own B=2 decode, which the original report used as its reference. The PR adds two scheduler tests that pin the restore contract (they pass on main by design) and documents batch shape as a separate near-tie source in `docs/CONTINUOUS_BATCHING.md`. No runtime code changed.

---

## 1. Problem Statement

### 1.1 Background

While validating #3899 (PR #3906) on `SenseNova-Loop-9B` bf16, a Qwen 3.5 hybrid with model-owned sequence state, two requests of 20 and 42 prompt tokens (96 output tokens, temperature 0, thinking off, prompt cache on) were sent concurrently and then sequentially. The sequential 42-token request restored a 35-token snapshot captured during the concurrent run, and one token flipped at a position with a top-two gap of 0.125 nats. Controls in the issue: the 42-token request alone twice (cold, then restored from its own snapshot) was identical, and with `--no-prompt-cache` the concurrent and sequential outputs were identical. The issue therefore read the flip as a capture or restore defect, with candidates in padded batched prefill and in state read from a multi-row layout. It asked for a scheduler test that fails on main if this is a defect, or a documented accepted batch-numerics difference backed by a direct state comparison.

### 1.2 Existing Issues

- **Wrong reference**: the flip compared the restored sequential rerun against the concurrent run. The concurrent run decodes at B=2, and that decode is the output that differs from solo.
- **Control did not isolate the variable**: the issue's `--no-prompt-cache` control was reported identical, but the verification here found concurrent and sequential also differ from logprob position 8 without the prompt cache. The cache was never the source.
- **No test covered capture beside another row**: the existing scheduler snapshot tests did not exercise a boundary snapshot taken while a second row is in the decode batch.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A real snapshot defect is dismissed as batch numerics | High (wrong tokens served from cache) | Low (state hashes and bit-exact restore show none for boundary snapshots) |
| A future change makes capture depend on neighbouring rows and nothing fails | Medium | Medium (before this PR no test pinned it) |
| The B=2 difference is mistaken for a cache bug again | Low (wasted triage) | Medium (before the docs paragraph) |

---

## 2. Technical Review

### 2.1 Security

No security-relevant change.

### 2.2 Performance

No runtime change. No performance measurement was taken.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none.
- **New Dependencies**: none.
- **Compatibility**: the new tests use `crate::models::qwen3_5_tests::two_layer_model()` with dense decode storage. The server's paged decode storage is covered only by the real-checkpoint runs.

### 2.4 Code Quality

- **Test Coverage**: +2 scheduler tests in a new module `scheduler_concurrent_capture_tests`, registered in `src/server/batch/scheduler/mod.rs`.
- **Technical Debt**: unchanged. Open items are listed in section 8.

---

## 3. Technical Decisions

### 3.1 Close as a non-defect with tests instead of changing capture or restore

**Context:** the issue's acceptance criteria allow either a failing test that exposes a defect, or a documented accepted batch-numerics difference shown by comparing state directly against a solo capture.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Change capture to snapshot at a different point or shape | Would remove a suspected cause | There is no defect to fix; changes a path whose state is already identical to solo |
| Document only, no tests | Smallest diff | Nothing prevents a future regression where capture reads neighbouring rows |
| **Chosen: tests that pass on main plus documentation** | Pins the contract at tensor level and at token and logprob level; records the measurement | The tests cannot fail on main, so they guard the future only |

**Rationale:** the stored snapshot is tensor-identical to a solo capture, so the restore cannot be the source of a token difference. The tests turn that fact into a regression guard.

**Trade-offs:** a test that passes on main gives no evidence about the original observation. That evidence comes from the real-checkpoint runs recorded below.

### 3.2 State the cause as batch shape without attributing a kernel

**Context:** the B=2 decode differs from solo from logprob position 8, and the repeat run reproduces it, so it is not noise.

**Rationale:** the PR claims only what was measured: the difference follows decode batch width, appears with and without the prompt cache, and its kernel-level cause was not attributed. Making a batched decode match B=1 bit for bit would need batch-invariant kernels, which this PR does not attempt.

**Trade-offs:** the document names the phenomenon but gives no fix and no kernel, so a reader cannot yet tell whether it is attention, GEMM tiling or a reduction order.

### 3.3 Scope the "unaffected" claim to boundary snapshots

**Context:** Qwen 3.5 and the other families whose `supports_padded_prefill()` is false never pad a prompt of a different length into another row's prefill, and the history-boundary snapshot is taken after a single-row prefill piece, before the first shared decode step.

**Rationale:** the docs paragraph (narrowed in the second commit, `2fedbc725`) says explicitly that snapshots whose rows were written by decode steps (the speculative bursts' end-of-generation snapshot, `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1`) can carry the batch-shape difference and were not measured.

**Trade-offs:** the claim is narrower than "snapshots are batch-invariant", which is all the evidence supports.

---

## 4. Implementation Details

### 4.1 Architecture Changes

None. Capture still goes through `insert_model_state_snapshot` into `snapshot_sequence_state`, and restore through `try_adopt_cached_prefix`.

### 4.2 Key Code Changes

**File: `src/server/batch/scheduler_concurrent_capture_tests.rs` (new, +339)**

Helpers build a two-layer Qwen 3.5 scheduler with a prompt-cache store, submit requests, tick the scheduler, and collect a trace of tokens and logprobs. The second commit adds guards so a trace that is empty or decoded at the wrong width cannot pass silently. Two tests:

- `a_boundary_snapshot_captured_beside_a_decoding_row_equals_the_solo_capture`: a shorter row is mid-decode (decode width 2 asserted) when the longer row's boundary snapshot is captured. The stored entry is compared tensor by tensor with a snapshot captured by a solo request.
- `a_snapshot_captured_beside_a_decoding_row_restores_like_a_cold_solo_run`: a sequential rerun restores that snapshot (adopted prefix length checked) and reproduces a cold solo run's tokens and logprobs bit for bit.

**File: `src/server/batch/scheduler/mod.rs` (+4)** registers the test module.

**File: `docs/CONTINUOUS_BATCHING.md` (+12)** adds a paragraph and the measurement table below.

**Reason for change:** record why the observed flip is not a restore defect, with the evidence a maintainer can recheck.

### 4.3 Data Model Changes

None.

---

## 5. Learning Points

### 5.1 Check which run the reference is

The report compared a restored rerun against a concurrent run. Both differ from a solo cold run only in batch shape, so a matching solo reference is the only valid control. The restore matched solo exactly, and the concurrent run did not.

### 5.2 A null arm separates drift from signal

Three solo cold processes matched each other bit for bit, which shows the method has no noise floor at this setting (`MLXCEL_SDPA_DETERMINISTIC=1`, `MLX_ENABLE_TF32=0`). Only then is a difference at position 8 attributable to batch shape. The concurrent output reproduced across two server processes.

### 5.3 Tests that pass on main are still useful, if labelled

A non-defect has no failing test. The tests say so in the PR body and here, so a reader does not look for the failure.

---

## 6. Further Learning

### Key Terms

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| boundary snapshot | Model state saved at the history boundary after a single-row prefill piece | The object that was suspected |
| B=2 decode | One decode step over two rows | Source of the logit difference |
| `supports_padded_prefill()` | Whether a family pads unequal prompts into one batched prefill | False for Qwen 3.5, so the snapshot never sees padding |
| `MLXCEL_SDPA_DETERMINISTIC=1` | Disables the default cuDNN decode attention on CUDA | Removes a separate run-to-run source (see #3908) |

### Related PRs/Issues

- Issue #3907: the report this PR closes.
- Issue #3899 and PR #3906: the SenseNova-Loop validation where it was found.
- Issue #3898 and PR #3908: prompt-cache anomalies, including the temperature-0 cuDNN decode difference.
- Issue #3862: Gemma 4 warm vs cold, resolved as a partition question.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 3 |
| Lines added | +355 |
| Lines deleted | -0 |
| Tests added | 2 |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Security | 0 | None |
| Performance | 0 | None |
| Code Quality | 1 | Two scheduler tests for capture beside a decoding row |
| Documentation | 1 | Batch shape as a near-tie source, with the measurement table |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `72d8934c9` | test | pin exact restore of a snapshot captured beside another row |
| `2fedbc725` | test | guard concurrent-capture traces and narrow the docs claim |

---

## 8. Follow-up Actions

### Required

- [x] Orchestrator re-run of the scheduler tests on the final branch: `scheduler_concurrent_capture` 2 passed, `scheduler_model_owned_cache_tests` 10 passed.

### Monitoring Required

- None for runtime. The tests run with the lib suite.

### Future Improvements

- Attribute the B=2 difference to a kernel (attention, GEMM tiling or reduction order). Not done.
- Examine decode-written snapshots (speculative bursts, `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1`). Not examined.
- Explain a 139-token post-generation snapshot that was stored during the runs although the docs say a chat turn with a history boundary stores none. Unexplained.
- A test with a row that shares the long row's batched prefill is not possible for unequal lengths on Qwen 3.5, since it never pads. Equal-length cohorts take no boundary snapshot.
- Cover the paged decode storage path in a unit test; only real runs cover it now.

---

## Appendix

### A. Test Results

- `cargo test --profile test-fast --features cuda -p mlxcel --lib scheduler_concurrent_capture -- --test-threads=1`: 2 passed, 3 repeats (implementer).
- clippy `-D warnings` clean (implementer).
- Orchestrator gate: `scheduler_concurrent_capture` 2 passed. Orchestrator re-run on the final branch: `scheduler_concurrent_capture` 2 passed and `scheduler_model_owned_cache_tests` 10 passed; contract checks and `cargo fmt --check` clean.

### B. Real-checkpoint measurement

GB10, `SenseNova-Loop-9B` bf16, `MLXCEL_SDPA_DETERMINISTIC=1`, `MLX_ENABLE_TF32=0`, temperature 0, thinking off, prompts of 20 and 42 tokens from #3906, 96 tokens each, on `0c8e94979`. Logprobs of the 42-token request compared bit for bit at 96 positions.

| comparison | first logprob diff | first token diff |
|---|---|---|
| solo cold across three processes (null arm) | none | none |
| solo cold vs restore of its own 35-token snapshot | none | none |
| solo cold vs sequential rerun restoring the concurrently captured snapshot | none | none |
| solo cold vs concurrent run (B=2 decode) | position 8 | position 31 (` labor` and ` expensive` tie at -1.0 alone, ` expensive` -0.875 at B=2) |
| `--no-prompt-cache`, concurrent vs sequential | position 8 | none |

A temporary, uncommitted debug build hashed all 126 tensors of the stored 35-token snapshot, identical between the solo and the concurrent capture. The 20-token request, which stores no snapshot, also differs concurrent vs sequential from position 12 in both cache arms.

### C. References

- Issue #3907 and its Resolution section.
- `docs/CONTINUOUS_BATCHING.md`, the batch-shape paragraph.
