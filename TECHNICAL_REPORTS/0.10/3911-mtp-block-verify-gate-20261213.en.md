# Technical Report: PR #3911 - Gate a block MTP verify for Mellum and Nemotron-H

**Date**: 2026-12-13
**Status**: Needs Follow-up (open draft at the time of writing; closes #3878; the throughput goal is a documented negative result, follow-up #3912)
**Languages**: Rust
**Risk Level**: Medium (changes the verify forward of two shipped drafters; every block width is guarded by a byte-identity probe and `MLXCEL_MTP_VERIFY_BLOCK=0` restores the old path)

## Executive Summary

The Mellum (#3868) and Nemotron-H (#3869) bundled-head drafters verified `[bonus] ++ draft` as one single-token decode step per position, which is byte-identical to classic decode and slower than it. This PR adds a block verify forward and a gate that serves it only where the block is byte-identical to classic decode. On GB10 only the norms and the routed-expert gathers batch bit-exactly, because dense BF16 `matmul` is not row-invariant between `M = 1` and `M = K` (`gemv_single` for one row, cuBLASLt for several). MLX's NVFP4 `fp_qmv` is row-identical; the first version of this report blamed it, and PR #3924 showed that was wrong. The block verify is faster than the decode-step chain (Nemotron-H block 4: 12 to 14 percent), but both pairings stay below classic decode (Nemotron-H 12 to 17 percent under, Mellum block 2 not above). The issue's throughput goal is therefore documented as a negative result, and #3912 tracks the kernel work that would change it (its `fp_qmv` premise was wrong; PR #3924 closed it with a dense-GEMV kernel instead).

---

## 1. Problem Statement

### 1.1 Background

#3878 asked for a batched verify so the two bundled MTP heads could beat classic decode. Nemotron-H on the NVFP4 120B pack accepted 75.5 to 77.5 percent at block 4 but decoded at 8.6 to 9.0 tok/s against 12.9 classic. Mellum at block 2 ran 31 to 40 tok/s against 42 classic on an 18-token prompt. The cause named in both earlier reports is the per-position replay: a block of B costs about B target steps plus the draft, which cancels the saving from skipping steps.

### 1.2 Existing Issues

- **The byte-identity contract (#1201) limits what may batch.** A block call of a stateless operation is only usable if each of its rows equals the single-row call classic decode makes. `MLXCEL_MTP_ALLOW_INEXACT` is explicitly not the answer in the issue.
- **Stateful operations cannot batch simply.** KV and rotating-cache writes, the attention call, and the Mamba-2 convolution and SSM steps feed the rollback paths. The Mellum rotating cache's undo log is per decode write; the Nemotron-H Mamba capture is per position.
- **Mellum had no probe.** `mtp_exactness_allows` only checked block size and the FP16 decline, so nothing measured block against chain on the loaded checkpoint.
- **Default long-prompt decode is not reproducible on CUDA.** Any block-versus-chain comparison on a long context needs a reference that repeats.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A batched sub-operation changes output bytes on a host or checkpoint other than the one surveyed | High | Low (the per-width probe runs on the loaded checkpoint and falls back to the chain on any difference) |
| Rollback of a rejected block diverges from classic state, including across the rotating-cache wrap | High | Low (cache writes and attention stay per position; tests cover the wrap point inside a block) |
| Users read the block verify as a speed-up | Medium | Medium (stated in the PR body, the benchmark record and here: still below classic) |
| The probe declines MTP at long block widths on Mellum by default | Low | Medium at blocks 15 and 16 (see 2.2) |

---

## 2. Technical Review

### 2.1 Which sub-operations are row-identical on GB10

Each sub-operation was run over a `[1, K, ..]` block and over its K rows one at a time on the same activations, K = 2, 3, 4, comparing bytes (ignored surveys in `mellum_mtp_verify_survey_tests.rs` and `nemotron_h_mtp_verify_survey_tests.rs`, plus `mtp_verify_subop_survey.rs`).

| Sub-operation | Mellum (BF16) | Nemotron-H (NVFP4) |
|---|---|---|
| Embedding, RMS norms, final norm | equal | equal |
| Gated Mamba norm, causal conv1d | n/a | equal |
| RoPE (isolated, one offset) | equal | n/a |
| Attention q/k/v/o projections | differ at every K | differ at every K |
| Mamba `in_proj` / `out_proj`, MoE latent projections | n/a | differ at every K |
| MoE router gate | differs in 1 of 6 draws | scores differ at every K |
| Routed experts (gather), shared expert | equal | equal |
| LM head | differs at every K | differs at every K |

Dense products differ by 5 to 885 bytes of a surveyed block's output. The Nemotron-H `in_proj` and LM head products are BF16 in the pack (only the experts are NVFP4), so they take the dense `matmul`, which sends `M == 1` to `gemv_single` and `M > 1` to cuBLASLt (80 of 74240 bytes for a Mamba `in_proj` block of 2, 220 of 524288 for the LM head). MLX's NVFP4 `fp_qmv` is row-identical (PR #3924). RoPE compared equal at the one offset surveyed, but MLX's CUDA RoPE uses a different kernel for one row than for several and is known to round differently on occasion (#2191), so the byte-identical plan keeps it per row.

Probe verdicts per plan, every width in `2..=K`, rejected block rolled back in between:

| Plan | Mellum, K = 2, 3, 4 | Nemotron-H, K = 2, 3, 4 |
|---|---|---|
| Decode-step chain | equal | equal |
| Everything batched | differs at position 0 (89587 of 196608 logit bytes) | differs at position 0 (105186 of 262144) |
| Everything but the router | differs at position 0 | differs at position 0 |
| Norms and routed experts only | equal | equal |

### 2.2 Performance

Verify cost, one verify forward of K rows after a 64-token prompt, in units of one classic decode step (medians of 9, interleaved arms):

| Plan | Mellum K=2 | K=3 | K=4 | Nemotron-H K=2 | K=3 | K=4 |
|---|---|---|---|---|---|---|
| Decode-step chain | 1.69 | 2.39 | 3.35 | 2.01 | 3.07 | 4.03 |
| Norms and experts only (byte-identical) | 1.66 | 2.23 | 2.80 | 1.79 | 2.65 | 3.42 |
| Everything batched (not byte-identical) | 1.49 | 1.93 | 2.33 | 1.26 | 1.48 | 1.68 |

`speculative_bench`, B = 1, temperature 0, three interleaved rounds of classic, chain (`MLXCEL_MTP_VERIFY_BLOCK=0`), block verify and classic again as a null arm, tok/s:

| Arm | Nemotron-H, block 4, 200 tokens | Mellum, block 2, 256 tokens |
|---|---|---|
| Classic | 13.7, 13.4, 13.3 | 44.4, 38.0, 40.7 |
| Classic again (null arm) | 13.6, 13.3, 13.8 | 44.5, 41.0, 39.7 |
| Drafter, chain | 10.1, 10.4, 10.3 | 40.1, 35.3, 33.2 |
| Drafter, block verify | 11.4, 11.7, 11.7 | 41.3, 39.0, 37.8 |

Nemotron-H: the block verify is 12 to 14 percent over the chain in every round (null arm moves at most 4 percent) and 12 to 17 percent under classic. Acceptance is the same in every drafter run (79.3 percent, 2.38 accepted drafts per round), as it must be when the verify logits are. Mellum: the block verify leads the chain by 1.2 to 4.6 tok/s in every round, but the null arm moves up to 3.0 tok/s on this loaded host, so only direction is established; it is below classic in two rounds of three and inside the null spread in the third. Acceptance is 88.9 percent.

Why the ceiling is low. A Nemotron-H round at block 4 emits about 3.4 tokens and pays the verify plus about 0.4 to 0.5 steps for the three head steps and the round loop. At 3.42 steps of verify that loses to classic; at 1.68 it would be about 1.5 times faster, which is what the non-row-invariant dense BF16 `matmul` (`gemv_single` against cuBLASLt) keeps out of reach. At Mellum block 2 a round emits about 1.87 tokens, and even the fully batched, inexact verify (1.49) would not beat classic: two tokens route to two sets of experts and the experts dominate a Mellum step.

Caveats on the numbers: three other build jobs shared the host, the first three Nemotron-H rounds and the cost surveys ran on an intermediate build with the same verify forward and an earlier probe (a fourth round on the final build: 13.2 classic, 10.2 chain, 11.3 block, 13.2 null), and GB10 single-run decode is bimodal, so these are direction, not ratios.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. The chain remains the fallback for any width without a byte-identical plan, and MTP still engages in that case.
- **New Dependencies**: none.
- **Kill switch**: `MLXCEL_MTP_VERIFY_BLOCK=0` (also `false`, `no`, `off`) keeps the chain for every Mellum and Nemotron-H verify; documented in `docs/environment-variables.md`.
- **Compatibility**: only CUDA on GB10 was run. Metal, affine-quantized Mellum or Nemotron-H checkpoints and image requests with a drafter configured were not.

### 2.4 Output identity and reproducibility

- **CLI** (`mlxcel generate --temp 0 -n 256 --show-reasoning`, classic against `--draft-model` set to the target): Mellum on a 15-token prompt is byte-identical for classic, block verify at block 2 (119 of 137 drafts accepted, 18 rejected tails rolled back), the chain and block 4 (155 of 299). Nemotron-H on `Write a quicksort in Python.` is byte-identical for classic, block 4 (179 of 231, 52 rejected drafts rolled back) and the chain.
- **Server** (`/v1/completions` 160 tokens, `/v1/chat/completions` 200 tokens, temperature 0, drafter server against a server without a drafter): identical on both checkpoints. The drafter server needs `MLXCEL_ENABLE_MTP_B1=1`; without it the adaptive policy declines the B = 1 burst on this host and the requests run classic decode, so the comparison would not exercise MTP. Mellum: chat 109 rounds with 91 accepted, completion 80 rounds with 79. Nemotron-H: chat 63 rounds with 137 of 187, completion 42 rounds with 118 of 124.
- **Long-prompt Mellum identity holds under `MLXCEL_SDPA_DETERMINISTIC=1`.** On a 2,563-token prompt, three classic runs, the block verify at blocks 2 (114 of 142 drafts accepted, 28 rejected drafts rolled back past the window) and 4 (142 of 340), and the chain are byte-identical. Two classic servers and the drafter server return identical completions and chat responses (142 and 141 rounds, 113 and 114 accepted).
- **Default mode is not reproducible from 256 tokens.** Without the switch two classic runs of that prompt differ, with or without a drafter. The cause is the cuDNN one-row decode SDPA on CUDA (#2128), the same symptom #3898 found on Mellum (ten cold runs of one long prompt gave seven different replies; PR #3908). `mellum_decode_reproducibility` (five repeats per length, four classic decode steps each) counts repeats that differ: 0 of 5 at 240 tokens, 5 at 256, 1 at 260, 3 at 280, 1 at 400, 5 at 1000, 0 at 1023, 1 at 1500; with the switch, 0 at every length. `MLXCEL_KV_INPLACE_WRITE=0` does not change it, and a binary built from main on 2026-12-10 shows the same variation. The drafter does not add to it: its verify logits are the chain's.
- **The probe passes under the switch at 18 prompt lengths** (16, 240 to 600, 1000, 1021 to 1025 with the rotating-cache wrap inside the block, 1032, 1500) for the chain and the byte-identical plan at blocks 2 and 4. Without the switch the plan and the chain fail at similar rates from 260 tokens, which is the reference moving, not the verify.
- **Mellum gate draws are 16 tokens** because default attention cannot serve as a longer reference. At blocks 15 and 16 the probe's own walk crosses 256 tokens, so by default the gate may decline MTP there.

### 2.5 Code Quality

- **Test Coverage**: `nemotron_h` 114, `mellum` 29, `mtp_block_verify` 7, `speculative_exactness` 28 lib tests passed on GB10 under `gpu-lock` with `--test-threads=1`. `mamba_rollback_matches_shorter_forward` and `sliding_rollback_after_verify_matches_shorter_forward` drive both the chain and the block forward, the latter with the wrap point inside the block. Forced-inexact tests show the gate declining a width and the verify falling back to the chain. clippy `-D warnings`, `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py` and `check_cross_repo_refs.py` were run before the draft.
- **Technical Debt**: increased by the block forwards, two probes and the ignored real-checkpoint survey modules (the diff is +3262 lines, most of it tests and surveys). On GB10 the gate serves only the "norms and experts" rung, so the more batched rungs are exercised only by the probe.

---

## 3. Technical Decisions

### 3.1 Batch only stateless operations; keep every stateful one on the decode step's own call

**Context:** Rollback of a rejected block must match classic state, including the rotating cache's wrap handling and the Mamba-2 per-position capture.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Batch attention and Mamba scans too | Largest possible saving | Needs a block-level rotating-cache undo and a bit-identical T>1 SSM path; the issue notes the fused T=1 kernel and chunked SSD scan differ in bits |
| Behind `MLXCEL_MTP_ALLOW_INEXACT` | Fast | Breaks #1201; the issue rules it out |
| **Chosen: cache writes, attention, conv and SSM stay per position; stateless ops batch under a plan** | Rollback code unchanged; byte-identity decidable per sub-operation | The expensive stateful parts never share weight reads |

**Rationale:** The saving that matters is weight traffic in projections, experts and the head, all stateless. Keeping the stateful calls identical to the decode step avoids a new rollback story.

**Trade-offs:** Attention and Mamba cost stay at the chain's level.

### 3.2 A plan ladder with a per-width probe, instead of a fixed plan

**Context:** Whether a block call is row-identical depends on the kernel MLX picks at `M = K` on the loaded checkpoint and GPU.

**Rationale:** `BlockVerifyPlan` carries one flag per sub-operation (projections, norms, RoPE, router, mlp, head). `candidate_plans()` tries `BATCHED`, then `ROW_ROUTER`, then `ROW_PROJECTIONS` (norms and experts only) and `mtp_exactness_gate` serves the first that the probe finds equal for each width in `2..=K`. The probe rolls a rejected block back and replays classic decode steps on the same state, so the rollback path is under test too. A width with no byte-identical plan keeps the chain and MTP still engages. A plan that batches fewer sub-operations than a proven one is proven by intersection. A host with row-invariant kernels would promote itself with no code change.

**Trade-offs:** A ladder that is fixed in code: a new rung (for example batched projections with RoPE and router per row) needs a code change. #3912 names that rung.

### 3.3 Mellum goes through `mtp_exactness_gate`, with 16-token draws

**Context:** Mellum had no probe. Long draws on default attention cannot be a reference.

**Rationale:** The Mellum probe reuses the shared gate and `ProbeKey` machinery, keeps the FP16-only decline and uses 16-token draws, since default attention cannot serve as a longer reference.

**Trade-offs:** At blocks 15 and 16 the default-mode probe may decline.

### 3.4 Document the negative result and do not default-gate the drafter on speed

**Context:** The issue's acceptance criterion offers a documented negative result if bit-exact batching cannot beat classic.

**Rationale:** The block verify is still exact, 12 to 14 percent faster than the chain on Nemotron-H and costs less past the sliding window on Mellum (after an 1100-token prompt: 1.57 against 1.93 steps at block 2, 2.74 against 3.76 at block 4). It ships behind the gate with a kill switch, and the record states that neither pairing beats classic here.

**Trade-offs:** The drafters remain a net throughput loss on GB10 until #3912 lands.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
verify([bonus] ++ draft) = K x single-token decode step (per position)

[After]
mtp_exactness_allows -> mtp_exactness_gate -> per-width probe over candidate_plans()
   probe: block under plan vs classic decode steps on the same state, rejected block rolled back
verify:
   plan found  -> block forward: norms, routed-expert gathers over [1, K, ..];
                  cache write, attention, Mamba conv/SSM, projections, RoPE, router, LM head per position
   none / MLXCEL_MTP_VERIFY_BLOCK=0 -> decode-step chain
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/models/mtp_block_verify.rs` | `BlockVerifyPlan`, `MtpVerifyMode`, `candidate_plans()`, per-width gate, `MLXCEL_MTP_VERIFY_BLOCK` read; test hooks for installed plan and forced-inexact fault |
| `src/models/mellum_mtp_block_verify.rs`, `nemotron_h_mtp_block_verify.rs` | Block verify forwards for each family |
| `src/models/mellum_mtp_probe.rs`, `nemotron_h_mtp_probe.rs` | Block-versus-chain probes (Mellum's is new; Nemotron-H's existed and moved into its own file) |
| `src/models/mellum_mtp_hooks.rs`, `nemotron_h_mtp_hooks.rs`, `mellum.rs`, `nemotron_h.rs` | Hook wiring and the family forward entry points |
| `src/models/mtp_verify_subop_survey.rs`, `*_mtp_verify_survey_tests.rs` | Ignored real-checkpoint surveys for sub-operations, plans and classic decode reproducibility |
| `src/models/mellum_mtp_block_verify_tests.rs`, `nemotron_h_mtp_block_verify_tests.rs`, `mellum_tests.rs`, `nemotron_h_tests.rs` | Rollback tests driving chain and block forwards, forced-inexact tests |
| `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`, `docs/environment-variables.md`, `docs/supported-models.md` | Measurement record, kill switch, family rows |

### 4.3 Data Model Changes

None.

---

## 5. Learning Points

### 5.1 Row invariance is a kernel property, not a math property

**Concept:** Mathematically a row of an `M = K` product equals the `M = 1` product, but the kernel MLX selects at each M reduces in a different order, so bytes differ.

**Application in this PR:** Dense `matmul` fails at every K (the NVFP4 `fp_qmv` was first blamed too, but PR #3924 showed it is row-identical), norms and expert gathers pass, so the plan is chosen by measurement on the loaded checkpoint rather than by reasoning about the model.

### 5.2 A control that separates the reference from the subject

**Concept:** A byte comparison is only meaningful if the reference repeats.

**Application in this PR:** Long-prompt probe draws declined at random for the chain too. The reproducibility sweep and `MLXCEL_SDPA_DETERMINISTIC=1` showed the reference was moving (cuDNN decode SDPA), and a binary from main confirmed it predates the branch. The first commit's wording placed the boundary at about 1000 tokens; the controls moved it to 256, the KV cache's growth step (see 7).

### 5.3 Null arms

**Concept:** Throughput deltas on a shared GB10 can be real or noise.

**Application in this PR:** Classic was run twice per round. The Nemotron-H gap (12 to 14 percent) is larger than the null arm's 4 percent; Mellum's is not larger than its 3.0 tok/s spread, so only direction is claimed.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `BlockVerifyPlan` | Flags naming which stateless sub-operations run over the block | The unit the gate chooses |
| Chain | Verify as one decode step per position | Fallback and reference |
| Null arm | A repeated control arm with identical code | Sets the noise floor of a tok/s comparison |
| `fp_qmv` | MLX's NVFP4 quantized matrix-vector kernel on CUDA | Row-identical (PR #3924); the dense BF16 `matmul` is what blocks the 1.68-step verify |
| `MLXCEL_SDPA_DETERMINISTIC=1` | Turns off the non-deterministic cuDNN decode SDPA | Required for long-prompt byte identity |
| `MLXCEL_ENABLE_MTP_B1=1` | Forces the B = 1 burst on this host | Required for the server comparison to engage MTP |

### Related PRs/Issues
- Issue #3878: this work; closed by the PR.
- Issue #3912: row-invariant NVFP4 `fp_qmv`; would make Nemotron-H block-4 verify about 1.5 times classic.
  **Correction:** PR #3924 disproved the premise of #3912 as filed. The mismatch was in dense BF16 `matmul`, not `fp_qmv`.
- PR #3868 and PR #3869: the Mellum and Nemotron-H drafters whose reports named batched verify as the follow-up.
- Issue #1201: MTP byte-identity contract.
- Issue #2128, issue #3898, PR #3908: cuDNN one-row decode SDPA and its non-determinism.
- Issue #2191: CUDA RoPE one-row versus multi-row rounding.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 20 |
| Lines added | +3262 |
| Lines deleted | -307 |
| Tests added | new files `mellum_mtp_block_verify_tests.rs` (181 lines), `nemotron_h_mtp_block_verify_tests.rs` (104), two ignored survey modules (385 and 348 lines), `mtp_verify_subop_survey.rs` (225), plus changes to `mellum_tests.rs` and `nemotron_h_tests.rs` |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | Block verify forward, plan ladder, gate for both families; Mellum probe |
| Performance | 1 | Block verify 12 to 14 percent over the chain on Nemotron-H; negative against classic |
| Tests | 1 | Rollback through chain and block, forced-inexact fallback, real-checkpoint surveys |
| Documentation | 3 | Benchmark record, `MLXCEL_MTP_VERIFY_BLOCK`, supported-models rows |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `cc27065e2` | update | gate a block MTP verify for Mellum and Nemotron-H (its message says classic Mellum decode is not reproducible past about 1000 tokens; the PR body, which the squash message uses, carries the corrected 256-token wording) |
| `73d54e70c` | docs | correct where classic Mellum decode stops being reproducible |
| `5e8aceac1` | docs | attribute long-prompt nondeterminism to cuDNN decode SDPA |
| `876dc82d7` | merge | origin/main into the branch |

---

## 8. Follow-up Actions

### Required
- [ ] #3912: row-invariant NVFP4 `fp_qmv`, with a kernel-level bitwise test and a ladder rung if the gate then accepts `ROW_ROUTER` or `BATCHED` on the Nemotron-H pack.
  **Correction:** PR #3924 disproved the premise of #3912 as filed. The mismatch was in dense BF16 `matmul`, not `fp_qmv`.

### Monitoring Required
- Drafter tok/s against classic in `speculative_bench` with n >= 3 interleaved rounds and a null arm; do not recommend either drafter for speed on GB10 until #3912 or an equivalent lands.

### Future Improvements
- Dense BF16 row invariance (as Inkling uses on Metal through `mlxcel_core::row_invariant`) for Mellum: measurement only, since even the inexact verify (1.49) does not beat classic.
- Not run: Metal, affine-quantized Mellum or Nemotron-H checkpoints, image requests with a drafter configured.
- Mellum blocks 15 and 16 may be declined by the default-mode probe; the switch avoids it.

---

## Appendix

### A. Test Results
- Lib tests on GB10 under `gpu-lock`, `--test-threads=1`: `nemotron_h` 114, `mellum` 29, `mtp_block_verify` 7, `speculative_exactness` 28 passed.
- Real-checkpoint probes pass on the block path for both families (plan: norms and routed experts).
- CLI and server byte identity as in 2.4.
- Final gate on the head merged with main: clippy `-D warnings` (lib and tests), `cargo fmt --check` and the four `scripts/ci` checks clean; tests all pass: `mellum` 33 (3 ignored), `nemotron_h` 117 (4 ignored), `mtp_block_verify` 7, `speculative_exactness` 28 (1 ignored), `drafter_loader` 5, `speculative_burst` 75, `speculative_args` 24, `mlxcel-core drafter::` 360 (2 ignored).
- CI at merge: branch runs cancelled by design; the merge gates on the local run above.

### B. Performance Benchmarks
See 2.2 and `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`. Single host, shared with three build jobs; direction only.

### C. References
- Issue #3878 and #3912, the PR body of #3911, and the benchmark record above.
