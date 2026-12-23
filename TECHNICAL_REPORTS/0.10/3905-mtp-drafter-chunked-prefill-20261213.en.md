# Technical Report: PR #3905 - Chunk MTP drafter prefill for Mellum and Nemotron-H, gate speculative_bench on Mellum's decline

**Date**: 2026-12-13
**Status**: Needs Follow-up (open draft at the time of writing; closes #3900)
**Languages**: Rust
**Risk Level**: Low (drafter prefill only; neither verify path is touched)

## Executive Summary

The Mellum and Nemotron-H MTP drafter heads fed the whole prompt through `forward_hidden_stack` in one call, although both targets already chunk their own prefill. `prefill_from_target_hidden` now splits the shifted tokens and hidden states with `mtp_prefill_ranges` and `PrefillChunk::process_default`, runs the head once per range and seeds from the last range only. A prompt that fits one chunk, or a chunk size of 0, takes the single-pass path as before. `speculative_bench` also applies Mellum's exactness decline before it loads the drafter, with the same message as the CLI. On the real Mellum checkpoint, output at chunk 512 is byte-identical to chunk 0 and to classic decode. The memory benefit was not measured, and the Nemotron-H real checkpoint was not run.

---

## 1. Problem Statement

### 1.1 Background

#3868 (Mellum) and #3869 (Nemotron-H) added bundled-head drafters and listed two small follow-ups in their reports: the drafter prefill is not chunked, and `speculative_bench` skips the FP16 decline check. #3900 collects both. Batched verify is tracked separately (#3878) and is not part of this PR.

### 1.2 Existing Issues

- **Whole-prompt head forward.** The targets prefill in `PREFILL_CHUNK`-sized pieces to bound activation memory. The head then ran one forward over all `p` positions, so on a long prompt its activations scaled with the prompt even though the target's did not.
- **Bench times configurations production refuses.** The CLI and the server call `MellumWrapper::mtp_exactness_allows`. `run_mtp` in `speculative_bench` did not, so it could time a pairing (non-FP16 sliding layers, block size out of range) that production declines.
- **Duplicated decline text.** The refusal message lived inline in `generate.rs`, so a second caller would have copied it.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Chunked drafter prefill changes draft proposals and so acceptance | Low (the verify step decides output) | Medium (a different partition changes KV in the last bit) |
| Chunking changes output bytes | High | Low (checked on a real checkpoint, see 2.2) |
| Bench numbers reported for a configuration users cannot run | Medium | Medium before this PR |

---

## 2. Technical Review

### 2.1 Security

No new input surface. The existing hidden-shape check (`[B, p, hidden]` with `p` equal to the prompt length) still runs before any slicing, so a mismatched hidden tensor is refused before `slice` is called. Both heads keep their load-time shape and block-size validation from #3868 and #3869.

### 2.2 Performance

Real checkpoint `Mellum2.1-12B-A2.5B-Thinking-MTP`, prompt over 3,000 tokens, 64 new tokens, greedy, seed 1, on a GPU that other jobs were using.

| Run | Generated text | Speed | MTP rounds |
|-----|----------------|-------|------------|
| Classic (no drafter) | reference | 16.35 tok/s | - |
| Drafter, `MLXCEL_PREFILL_CHUNK=512` | byte-identical to classic | 5.56 tok/s | rounds=27 proposed=80 accepted=36 |
| Drafter, chunk 0 | byte-identical to classic | 18.21 tok/s | rounds=27 proposed=80 accepted=36 |

- The two drafter runs report identical round, proposed and accepted counts, so on this prompt the partition did not change what the head proposed.
- Speeds are single runs on a contended GPU. They carry no speed claim in either direction. The 5.56 tok/s figure for chunk 512 sits between 16.35 and 18.21 for the two other runs and is not explained by this change; it was not repeated.
- **Peak memory was not measured.** Only the load-time figure (22.63 GB) was captured, and it was the same in all three runs. There is no before/after evidence for the motivating memory benefit (Follow-up).

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. The `Drafter` trait signature is unchanged; `prefill_from_target_hidden` delegates to a new `prefill_chunked` with the process default chunk.
- **New Dependencies**: none.
- **Compatibility**: CUDA on GB10 only. Metal was not run.

### 2.4 Code Quality

- **Test Coverage**: five tests added. Per head: a prompt that fits one chunk seeds bit-identically to an independent single-pass reference (the pre-#3900 behaviour written out in the test), and a chunked prefill seeds within 1e-4 of the single pass. One more, in the Mellum file, rejects `MAX_BLOCK_SIZE + 1` through the shared decline helper on the tiny target. Run under gpu-lock with `--test-threads=1`: `mellum` 30 passed; `nemotron_h` 114 passed, 3 ignored.
- **Technical Debt**: decreased. The decline text has one definition, and the two per-head prefill bodies are identical in structure (a shared helper is possible but was not extracted, see 3.3).
- **Lint**: `cargo clippy --profile test-fast --features cuda -p mlxcel --lib --tests -- -D warnings` clean on the branch merged with main (orchestrator gate).

---

## 3. Technical Decisions

### 3.1 Reuse the target's range planner

**Context:** The head needs the same partition rule as the target so that both walk the prompt the same way.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Fixed chunk constant inside each drafter | Simple | Drifts from the target's `MLXCEL_PREFILL_CHUNK` handling |
| New planner in the drafter | Self-contained | A second partition rule to keep in sync |
| **Chosen: `mtp_prefill_ranges(0, p, PrefillChunk::process_default(), None)`** | One rule shared with the targets and Gemma 4 MTP; chunk 0 and short prompts collapse to one range | Drafter depends on a function in `gemma4_mtp_target.rs` |

**Rationale:** The head's accept path already runs multi-token forwards on a non-empty cache, so the cache offset carries RoPE position and mask across ranges without further changes. Only the last range's output feeds `set_seed`.

**Trade-offs:** A different partition changes KV in the last bit (the caveat noted above `mtp_prefill_ranges`), so a chunked seed is close to, not equal to, the single-pass seed. That is why the gate for the chunked case is a 1e-4 tolerance and the bit-identity gate applies only to the single-range case.

### 3.2 Move the decline message into one helper

**Context:** Two callers (CLI, bench) must print the same refusal.

**Rationale:** `check_mellum_mtp_allowed(target, block_size) -> Result<(), String>` wraps `mtp_exactness_allows` and owns the message. The CLI maps the error into `anyhow!`; the bench maps it to `MTP bench: {reason}`. The bench calls it before the drafter is loaded, so a declined pairing costs no drafter IO. The server keeps logging the reason from its own call.

**Trade-offs:** The server path does not use the helper, so its text can still diverge from the CLI's.

### 3.3 Keep two near-identical `prefill_chunked` bodies

**Rationale:** The Mellum and Nemotron-H heads differ in error text and in the order of `clear_runtime_state` against the shape check. Merging them would need a trait over `forward_hidden_stack` and `set_seed`, which is more surface than the change warrants. The cost is that a fix to the range loop has to be made twice.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
prefill_from_target_hidden: forward_hidden_stack(all p positions) -> set_seed

[After]
prefill_from_target_hidden -> prefill_chunked(chunk = process_default)
   ranges = mtp_prefill_ranges(0, p, chunk, None)
   for each range: slice hidden, forward_hidden_stack(shifted[range], piece)
   set_seed(output of the last range)
```

A single range (`range.len() == p`) skips the slice and passes the original hidden array, which is what keeps that case bit-identical to the old path.

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/models/mellum_mtp_drafter.rs` | `prefill_chunked`; `check_mellum_mtp_allowed` |
| `src/models/nemotron_h_mtp_drafter.rs` | `prefill_chunked` |
| `src/commands/generate.rs` | CLI uses the shared decline helper (-12 lines inline) |
| `src/bin/speculative_bench.rs` | `run_mtp` declines before loading the drafter |
| `src/models/mellum_mtp_drafter_tests.rs`, `nemotron_h_mtp_drafter_tests.rs` | single-range bit-identity, chunked tolerance, oversized block |

### 4.3 Data Model Changes

None.

---

## 5. Learning Points

### 5.1 Pin the old behaviour inside the test

**Concept:** A bit-identity claim is only meaningful against an independent reference.

**Application in this PR:** `prefill_single_pass` in each test file reimplements the pre-#3900 body (one whole-prompt `forward_hidden_stack`, then seed). The single-range test compares against it, not against `prefill_chunked` with a different argument, so a bug in the new path cannot cancel itself.

### 5.2 Equal on the same input is not equal across partitions

**Concept:** Splitting a matmul-heavy forward changes accumulation order and so the low bits of KV.

**Application in this PR:** The single-range case is asserted bit-identical, the multi-range case within 1e-4. The real-checkpoint run adds the end-to-end check that this drift does not move the output text.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `mtp_prefill_ranges` | Plans prefill ranges from a start, length and `PrefillChunk` | Shared partition rule |
| `PrefillChunk::process_default()` | Chunk size from `MLXCEL_PREFILL_CHUNK` or the default; 0 disables chunking | Controls the head's partition |
| `forward_hidden_stack` | The head's forward over token and hidden pairs | Called once per range |

### Related PRs/Issues
- Issue #3900: this work; closed by the PR.
- PR #3868 and PR #3869: the drafters whose follow-ups this closes.
- Issue #3878: batched verify, not part of this PR.
- Issues #3260 and #3263: the original Nemotron-H and Mellum MTP requests.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 6 |
| Lines added | +305 |
| Lines deleted | -48 |
| Tests added | 5 (Mellum 3, Nemotron-H 2) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Performance | 2 | Chunked drafter prefill for two heads |
| Code Quality | 2 | Shared decline helper; bench gate |
| Tests | 2 | New tests in both drafter test files |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `fab61fdbe` | update | chunk MTP drafter prefill and gate the bench on Mellum's decline |
| `ae1d95b88` | merge | origin/main (local merge commit) |

---

## 8. Follow-up Actions

### Required
- [ ] Measure peak memory on a long prompt before and after the change (the issue's third checkbox). Only the load-time figure of 22.63 GB was captured.
- [ ] Run the Nemotron-H real checkpoint (about 70 GB pack) once the GPU lock is free, and compare text with and without chunking.

### Monitoring Required
- Drafter-on decode tok/s on a long prompt at chunk 512 against chunk 0, with n >= 3 repeats on an idle GPU. The single contended runs here (16.35 / 5.56 / 18.21 tok/s) say nothing about a difference.

### Future Improvements
- Extract one shared range loop for the two heads if a third head needs it.
- Have the server path call `check_mellum_mtp_allowed` so all three surfaces share the text.
- Not run: Metal.

---

## Appendix

### A. Test Results
- Under gpu-lock, `--test-threads=1`: `mellum` 30 passed; `nemotron_h` 114 passed, 3 ignored.
- New tests: single-range seed bit-identical to an independent single-pass reference; chunked seed within 1e-4 of single-pass; decline helper rejects `MAX_BLOCK_SIZE + 1`.
- Clippy `-D warnings`: clean (orchestrator gate on the branch merged with main). The same gate re-ran `mellum` 30, `nemotron_h` 114 (3 ignored), `drafter_loader` 5 and `speculative_burst` 75, all passing.

### B. Performance Benchmarks
See section 2.2. Single runs, contended GPU, no speed claim.

### C. References
- Issue #3900 and the PR body of #3905.
- `TECHNICAL_REPORTS/0.10/3868-mellum-mtp-drafter-20261210.en.md` and `3869-nemotron-h-mtp-drafter-20261210.en.md`.
