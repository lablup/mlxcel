# PR #4438 - DFlash-family drafting speed on GB10

**Date**: 2026-12-25
**Status**: Partial (implements #4400; one acceptance criterion is not fully met)
**Languages**: Rust, Markdown
**Risk Level**: Medium (width policy, verify submission and dispatch selection change off Metal; Metal behavior is gated unchanged)

## Executive Summary

Qwen4-35B-A3B DFlash drafting on GB10 now beats classic decode on a code prompt in every measured round and stays between +0.5% and -5.9% of classic on English prose, byte-identical to classic at temperature 0. Muse Glimmer 1.0 and Inkling 2 Mini cannot draft on GB10 because the block-versus-chain exactness probe declines their drafters, so their servers now drop the dispatch at startup. Every change is gated off Metal (`metal_is_available()`); nothing was measured on Metal or ROCm.

## 1. Problem

After #4388 (#4291), Qwen4 DFlash on CUDA was byte-exact but slower than classic on prose: with the default width policy, code ran +1.9 to +4.5% and English -0.9 to -10% against classic. A width-3 verify round cost about twice a classic step, the policy could only choose the configured width or a one-row classic step, and accepts that come in runs left the decayed average needing several paying re-tries to recover. The other DFlash-family targets had not been measured against classic on GB10.

## 2. What changed

| Change | Detail |
|---|---|
| Per-layer verify submission off Metal | A Qwen4 verify block submits each layer for evaluation as it is built, as a one-row decode step does (`LayerTaps::submits_each_layer`). Its rows run one at a time to keep decode's bytes, so building the lazy graph of a 3-row block took about 8 ms of host time with the GPU idle. A width-3 round went from 59 ms to 51 to 56 ms against a 27.6 ms step. |
| `[2, block]` probe list | Off Metal the Qwen4 target probes width 2 as well as the requested width. The new `DFlashTargetModel::b1_exact_widths` lists width 2 only when its own probe passes; a failed probe drops the width, not the burst. A width-2 round costs 40 to 45 ms. The extra probe adds 0.88 to 0.94 s to worker startup; requests only read memoized verdicts. |
| Repeat a paying round | `ExpectedThroughputWidth::repeating_paying_rounds` follows a drafted round whose own tokens beat classic decode by 10% over the running cost of its width with another drafted round. A re-try counts as won only when the averages ask for the next round, so prose is not re-tried more often. Only the B = 1 round loop asks for it, off Metal; the every-width mode, the batched row window and every Metal burst keep the average alone. |
| Drop a declined DFlash dispatch off Metal | `BatchScheduler::with_mtp_policy` disables the dispatch when the B = 1 gate declines and no window size has an exact width, so decode ticks are those of a server without a drafter. The policy endpoint still reports `exactness_declined`. A Metal worker keeps declining per request. |

## 3. Measurements

GB10 (sm_121, driver 580.196.07), `mlxcel-server`, no `--ctx-size`, `temperature: 0`, `max_tokens: 256`, one warm-up request then a code and a prose prompt, a fresh server per arm, arms interleaved classic A, DFlash, classic B. tok/s is completion tokens over request wall time. Delta is paired against the mean of that round's two classic arms; null is (B - A) over that mean.

### 3.1 Qwen4-35B-A3B (`qwen4-35b-a3b-oq4e-mtp` + `qwen4-35b-a3b-dflash2`, width 3, default policy, 4 rounds)

| Prompt | Classic A | Classic B | Null % | DFlash | Delta % | Acceptance | Drafted rounds / classic steps | Identical |
|---|---|---|---|---|---|---|---|---|
| code | 35.46 / 35.51 / 34.91 / 34.70 | 34.88 / 34.97 / 33.99 / 34.16 | -1.7 / -1.5 / -2.7 / -1.6 | 36.54 / 40.33 / 34.98 / 36.62 | +3.9 / +14.4 / +1.5 / +6.4 | 0.56 / 0.64 / 0.54 / 0.51 | 72/123, 125/3, 43/167, 56/143 | 4/4 |
| prose | 35.95 / 37.28 / 36.57 / 35.67 | 35.81 / 36.38 / 35.61 / 35.52 | -0.4 / -2.4 / -2.6 / -0.4 | 35.83 / 35.67 / 33.95 / 35.77 | -0.1 / -3.1 / -5.9 / +0.5 | 0.48 / 0.47 / 0.42 / 0.45 | 82/96, 58/160, 40/182, 32/195 | 4/4 |

Three more rounds on the final commit of the implementation gave code +21.4 / +23.0 / +11.3% and prose -1.7 / -2.4 / -1.0%, with classic arms that differed by up to 14.9% on code and 4.2% on prose; all six replies were byte-identical.

### 3.2 Muse Glimmer 1.0 (drafters `muse-glimmer-30b-assistant` and `muse-glimmer-30b-dflash2`, 3 rounds)

The probe declines both drafters (verify position 0 differs from the single-token chain at block 4 for the assistant and block 8 for DFlash2), so these rows are classic decode with a drafter configured.

| Target | Prompt | Classic A | Classic B | Null % | Assistant | Delta % | Identical | DFlash2 | Delta % | Identical |
|---|---|---|---|---|---|---|---|---|---|---|
| muse-glimmer-30b-4bit | code | 12.32 / 12.63 / 12.41 | 12.33 / 12.37 / 12.43 | +0.1 / -2.1 / +0.2 | 12.01 / 12.60 / 12.44 | -2.6 / +0.8 / +0.2 | 3/3 | 12.56 / 12.40 / 12.55 | +1.9 / -0.8 / +1.1 | 3/3 |
| muse-glimmer-30b-4bit | prose | 12.41 / 12.64 / 12.48 | 12.53 / 12.36 / 12.54 | +1.0 / -2.2 / +0.5 | 12.19 / 12.73 / 12.55 | -2.2 / +1.8 / +0.3 | 0/3 | 12.47 / 12.35 / 12.44 | +0.0 / -1.2 / -0.6 | 0/3 |
| muse-glimmer-30b-optiq-4bit | code | 10.46 / 10.14 / 10.36 | 10.22 / 10.27 / 10.45 | -2.3 / +1.2 / +0.8 | 10.31 / 10.31 / 10.25 | -0.3 / +1.1 / -1.5 | 0/3 | 9.97 / 10.27 / 10.39 | -3.6 / +0.7 / -0.2 | 3/3 |
| muse-glimmer-30b-optiq-4bit | prose | 10.56 / 10.28 / 10.33 | 10.34 / 10.17 / 10.49 | -2.0 / -1.0 / +1.5 | 9.93 / 10.31 / 10.29 | -5.0 / +0.9 / -1.1 | 3/3 | 10.30 / 10.35 / 10.43 | -1.5 / +1.3 / +0.1 | 3/3 |
| muse-glimmer-30b | code | 4.07 / 4.17 / 4.14 | 3.99 / 4.15 / 3.97 | -1.9 / -0.3 / -4.2 | 4.03 / 4.05 / 4.14 | -0.1 / -2.5 / +2.2 | 3/3 | 4.13 / 4.17 / 4.08 | +2.5 / +0.3 / +0.8 | 3/3 |
| muse-glimmer-30b | prose | 4.11 / 4.18 / 4.16 | 4.02 / 4.16 / 3.77 | -2.1 / -0.4 / -9.7 | 4.07 / 4.13 / 4.12 | +0.2 / -0.8 / +4.0 | 3/3 | 4.11 / 4.13 / 4.08 | +1.0 / -1.0 / +2.9 | 3/3 |

### 3.3 Inkling 2 Mini (bundled DSpark drafter, 4 rounds, quiet host)

The probe declines the drafter at block 8 on both checkpoints.

| Target | Prompt | Classic A | Classic B | Null % | Drafter configured | Delta % | Identical |
|---|---|---|---|---|---|---|---|
| inkling-2-mini | code | 12.60 / 12.12 / 12.17 / 12.58 | 11.90 / 12.73 / 12.46 / 12.37 | -5.7 / +4.9 / +2.4 / -1.6 | 12.01 / 11.56 / 11.77 / 11.60 | -2.0 / -6.9 / -4.4 / -7.0 | 4/4 |
| inkling-2-mini | prose | 12.39 / 12.21 / 12.69 / 12.28 | 12.02 / 13.69 / 13.17 / 12.13 | -3.0 / +11.5 / +3.7 / -1.2 | 12.04 / 11.88 / 11.98 / 11.28 | -1.3 / -8.3 / -7.4 / -7.6 | 4/4 |
| inkling-2-mini-4bit | code | 14.58 / 13.53 / 13.61 / 15.83 | 13.91 / 14.53 / 14.13 / 15.32 | -4.7 / +7.1 / +3.7 / -3.3 | 14.72 / 13.59 / 13.77 / 14.34 | +3.4 / -3.2 / -0.7 / -7.9 | 4/4 |
| inkling-2-mini-4bit | prose | 15.73 / 13.66 / 14.05 / 14.94 | 13.95 / 14.75 / 14.25 / 15.02 | -12.0 / +7.7 / +1.4 / +0.5 | 13.67 / 13.38 / 14.27 / 14.07 | -7.9 / -5.8 / +0.8 / -6.0 | 4/4 |

The native target is below the mean of the two classic arms in 8 of 8 cells (-1.3 to -8.3%), so a server with a declined drafter is probably a few percent slower than one without, even with the dispatch dropped. The cause is not identified (#4420).

## 4. Byte identity

- Qwen4: 8 of 8 DFlash replies in the table rounds and 6 of 6 on the final implementation commit equal the classic server's `message` object.
- Inkling 2 Mini and Mini 4-bit: every reply equals classic.
- Muse Glimmer: 27 of 36 replies equal classic. The other 9 are 3 of 12 target, prompt and drafter combinations, the same in every round (#4420). Before the change 11 of 36 differed and the outcome varied between runs.
- `dflash_burst_stages_on_the_real_checkpoint` (ignored test, real Qwen4 checkpoint): widths 2, 3, 4 and 8 show no differing logits rows, tap rows or rows after rollback.

## 5. Rejected levers

| Lever | Reason |
|---|---|
| Looser repeat rule (any width-3 round emitting two tokens, paying re-try resets the backoff) | -5.3% on code and -5.8% on prose in the one round whose classic arms agreed. A width-3 round costs 1.9 to 2.1 steps. |
| Holding or widening the width | Already measured for #4291: held width 3 loses 14 to 29% on prose, width 8 accepts 0.37 (code) and 0.21 (English). |
| Decode-graph replay for the burst's classic steps | Not reachable from the burst's own caches. Classic prose runs 36.8 to 36.9 tok/s with decode graphs and 35.48 without (#4421). |
| Repeat rule in the every-width mode | Its targets (Inkling 2 with the row kernel, first-generation Inkling MTP) cannot be measured on GB10. |
| Decode graphs as the cause of the Inkling 2 gap | A `MLXCEL_DECODE_GRAPHS=0` classic arm fell inside the null spread. |

## 6. Criterion not fully met

The requirement was DFlash at or above classic minus the null-arm floor on every row. Code is above classic in all four rounds and above the null floor in three. Qwen4 prose is inside the floor in two rounds and below it in two of four: -3.1% against a 2.4% floor and -5.9% against 2.6%. The spread follows the policy, which decides from measured round times. The remaining cost is the classic step inside the burst (#4421). Muse Glimmer and Inkling 2 Mini do not draft at all on GB10 (#4419).

## 7. Review and verification

Implementation review ([comment](https://github.com/lablup/mlxcel/pull/4438#issuecomment-8046376124)) and security and performance review ([comment](https://github.com/lablup/mlxcel/pull/4438#issuecomment-8047667233)) findings were fixed on the branch: the dispatch drop is limited to off Metal, a failing width-2 probe is exercised through `exact_listed_widths`, a failed narrow probe logs that the burst still drafts, per-layer submission and the repeat branch have their own tests, and the width-2 startup cost is documented. No critical, high or medium security finding.

Finalization run on `360b189b0` (GB10, release test binaries, `--test-threads=1`, `MLX_ENABLE_TF32=0`, under `gpu-lock`): `mlxcel-core` filter `drafter::dflash` 221 passed; root filters `qwen4_exp`, `dflash`, `speculative`, `mtp_policy`, `scheduler_burst` and `scheduler_mtp_known_slower` 735 passed, 21 ignored, 0 failed (`--skip honest`). `cargo fmt --check`, `make verify-used-by`, `verify-env-var-docs`, `verify-report-layout` and `verify-reports-index` pass. Not run: Metal, ROCm, the full `make verify-test-cuda` suite.

## 8. Follow-ups

- #4419: make the CUDA verify exact for Muse Glimmer and Inkling 2 so their pairings can draft.
- #4420: Muse Glimmer text still differs on 3 of 12 combinations, and an Inkling 2 Mini server with a declined drafter measures a few percent below one without.
- #4421: give the burst's classic steps the scheduler's decode step, and draft on adopted prefixes.
