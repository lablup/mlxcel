# Technical Report: PR #4388 - Qwen4 DFlash drafting on CUDA

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4291)
**Languages**: Rust, documentation
**Risk Level**: Low (the change takes effect off Metal only, behind the startup exactness probe)

## Executive Summary

`mlxcel-server` now runs DFlash drafting for Qwen4-35B-A3B (`qwen4_exp`) on CUDA. The block-versus-chain probe that MTP already uses decides each width on the running backend, and no CUDA kernel fix was needed: replies at temperature 0 are byte-identical to classic decode. Speed is the limit. On GB10 the drafter gains a few percent on code and loses on English prose, so off Metal each round chooses between the probed width and a one-row classic step.

## 1. Problem Statement

#4228 enabled MTP and prompt lookup on CUDA but kept DFlash for this target behind `mlxcel_core::metal_is_available()`. The DFlash verify block is the MTP verify forward plus hidden-state tap captures that feed the `MixedHiddenDFlash2` drafter, and neither the taps nor the drafter had been measured on CUDA. The probe compares logits only, and a wrong tap would only lower acceptance without changing the output, so the taps needed their own check.

## 2. Measurements

Hardware: GB10 (sm_121), driver 580.196.07, `MLX_ENABLE_TF32=0`. Target `models/qwen4-35b-a3b-oq4e-mtp`, drafter `models/qwen4-35b-a3b-dflash2` (`RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b2`, taps 19, 23, 27, 31, 35). No server run passed `--ctx-size`.

### 2.1 Stages per width

From the ignored test `dflash_burst_stages_on_the_real_checkpoint` with `MLXCEL_REQUIRE_MODELS=1`. No width was declined and no stage differed.

| Width | Verify forward (probe) | Verify logits rows differing | Tap capture rows differing | After rollback, logits / taps rows differing |
|---|---|---|---|---|
| 2 | byte-identical | none | none | none / none |
| 3 (default) | byte-identical | none | none | none / none |
| 4 | byte-identical | none | none | none / none |
| 8 | byte-identical | none | none | none / none |

The prefill capture uses the classic partition by construction and does not depend on the width. The drafter forward only moves acceptance, which the server runs cover.

### 2.2 Tap-capture test

`dflash_verify_taps_match_chained_steps` runs tiny dense and packed fixtures at widths 2, 3, 4 and 8 under `QmvWideOff` and requires verify-block taps to equal chained single-row captures bit for bit wherever the probe admits the width. It requires admission for the packed fixture wherever the row groups were measured (Metal, sm_121) and for the dense fixture only off Metal, because on Metal a float32 matmul takes another kernel for several rows than for one. A mutation that collapses the verify taps in the prefill form makes it fail on GB10 (dense, width 2, tap layer 1).

### 2.3 Server

Two prompts, `temperature: 0`, `max_tokens: 256`. The whole `message` object (`content` and `reasoning_content`) equals the reply of a server without a drafter, at width 3 and at width 8. Burst lines at width 3 (code, then English):

```
DFlash diagnostics block_size=3 rounds=104 proposed_tokens=208 accepted_tokens=151 acceptance_rate=0.7259615384615384 emitted_per_verify=2.451923076923077
Speculative burst completed prompt_tokens=50 generated_tokens=256 burst_ms=8018 cancelled=false
DFlash diagnostics block_size=3 rounds=125 proposed_tokens=250 accepted_tokens=130 acceptance_rate=0.52 emitted_per_verify=2.04
Speculative burst completed prompt_tokens=37 generated_tokens=256 burst_ms=8610 cancelled=false
```

At width 8 acceptance was 0.37 on the code prompt and 0.21 on the English prompt. A width-8 server (60 tokens, code prompt) logged `finishing with classic steps width=2 probed=Some([8])` after 15 rounds with 44 accepted drafts, and its reply equals the classic server's.

### 2.4 Throughput

Width 3, 256 tokens, completion tokens per second of request wall time. Two interleaved sets of three rounds on one binary, four arms per round (classic A, width held with `MLXCEL_DFLASH_ADAPTIVE_WIDTH=0`, default policy, classic B as the null arm), every arm in a fresh server. Sibling builds and a CI job shared the host. Deltas are paired against the mean of the two classic arms of the same round.

| Prompt | Classic (tok/s) | Held width | Default policy |
|---|---|---|---|
| code (acceptance 0.73) | 34.35 / 34.28 / 34.62 / 34.47 | +6.6 / +8.1 / -5.2 / +8.7 % | +1.9 / +3.7 / +4.5 / +2.6 % |
| English (acceptance 0.45) | 35.80 / 36.05 / 35.41 / 34.44 | -19.5 / -29.4 / excluded / -14.0 % | -10.0 / -7.8 / -7.2 / -0.9 % |

Rounds left out, so the selection can be checked:

- Code: the two rounds whose classic arms disagree by more than 3.5% (set 1 round 3, set 2 round 1).
- English: set 2 round 1, for the same reason, and set 1 round 3. The classic arms of the latter agree (35.74 and 35.32), but the default-policy server of that round was slow (20.63 tok/s on its code request, a classic step at 44 to 66 ms instead of about 28). Its English figures were -17.9% held and -24.7% with the default policy.
- The excluded held-width English figure is a run that stalled on the host (14.1 tok/s).

A width-3 verify round costs 61 to 66 ms against 27 to 30 ms for a classic step, which matches a classic decode step. With the default policy most steps are classic, and 11 to 58 rounds per request draft (more on code; the slow server above drafted 82). Every reply in both sets equals classic decode. An earlier set on this PR, before the policy, measured the held width at about -10% on code on average, including a -24% round that points to host noise, and prose lost at the held width in every set.

## 3. Technical Decisions

| Decision | Reason | Rejected |
|---|---|---|
| Remove the Metal precondition and let the probe decide | The verify forward is the MTP forward, and the taps are covered by their own test and the real-checkpoint stage test | A new CUDA-only allowlist |
| Verify only the requested width off Metal | The gate probes only that width | Verifying narrower, unprobed widths in the budget-limited last round |
| Use the acceptance-aware width policy off Metal (#3410, #4260) | A held width served prose 14 to 29% below classic decode | Holding the width; changing the shared `width_policy.rs`, which Muse Glimmer and Inkling 2 also use |
| Leave Metal as it was | #4291 requires unchanged Metal behavior and no Metal host was available | Probed-width list on Metal |

## 4. Implementation

| File | Change |
|---|---|
| `src/server/batch/dflash_target.rs` | `exactness_allows` drops the Metal precondition; `b1_probed_widths` returns the requested width off Metal |
| `src/models/qwen4_exp_dflash.rs` | `adapts_over_probed_widths` returns true |
| `src/models/qwen4_exp.rs` | `Used by:` note |
| `src/models/qwen4_exp_dflash_tests.rs` | Tap equality, policy wiring and classic-step equality tests |
| `src/models/qwen4_exp_rollback_tests.rs` | Gate tests follow the MTP probe on every backend and pin the probed widths |
| `src/models/qwen4_exp_dflash_checkpoint_tests.rs` | Ignored real-checkpoint stage test |
| `docs/supported-models.md`, `docs/environment-variables.md` | CUDA support, the fallback and the GB10 numbers |

### Changes made during review

- The arm left `b1_probed_widths` at `None`, so a last round narrowed by the token budget was verified at a width never probed off Metal. It now finishes with classic steps.
- The tap test required dense admission on Metal and ran with `qmv_wide` on. Both gate tests now run under `QmvWideOff`, and the real-checkpoint test takes `mlx_test_guard`.
- The held width was slower than classic decode on prose, so the target now opts into the width policy. `the_classic_step_of_the_round_loop_matches_a_decode_step` checks that the policy's classic step has the logits and taps of a plain one-row forward.

## 5. Verification

- GB10: the `qwen4_exp` filter passed 319 tests and the `dflash` filter 78, with `--test-threads=1`, `MLX_ENABLE_TF32=0` and `--skip honest`. The real-checkpoint stage test passed.
- `cargo clippy --release --features cuda --lib --tests -- -D warnings` and `cargo fmt --check` are clean.
- Not run: Metal, ROCm. The Metal code path is unchanged, but the new and rewritten fixture tests have not been run on Metal.

## 6. Unresolved

- With the default policy prose is still up to 10% below classic decode on the clean rounds. The rest comes from the acceptance prior and re-try backoff in `width_policy.rs`, which needs its own measurement on the other families that share it.
- Probing width 2 off Metal as well could let the policy draft on prose, at the cost of another startup probe.
- On Metal a width narrowed by the token budget still verifies without its own probe, as it has since #3771.
- A DFlash burst runs to completion and holds back concurrent classic rows, which is the documented behavior of every DFlash arm.
