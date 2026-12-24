# Technical Report: PR #4389 - Store the prompt end for every MTP burst first turn

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (follow-up to #4351, refs #4337)
**Languages**: Rust, documentation
**Risk Level**: Low (prompt-cache snapshot choice of speculative MTP serving on Mellum, Nemotron-H and Qwen 3.5)

## Executive Summary

A first chat turn has no history boundary, so a classic server stores the state at the prompt end and no end-of-generation entry (#3040). The MTP burst on Qwen3.8-Flash-Next did the same since #4228, but on Mellum, Nemotron-H and Qwen 3.5 it still stored the end-of-generation entry that verify and rollback wrote. The #1144 warm-up for turn 2 restored that entry, the longest stored prefix of the next history, and turn 2 resumed from a state classic serving never produces. Every MTP capture family now stores the prompt end, on the B=1 slice and on the legacy burst. The gate change is the commit of #4351 by Mario Cho; this PR adds per-family three-turn tests, docs and the GB10 server comparison.

## Reconciliation with #4351 as merged

#4351 was merged to main (e6c243250) while this PR was in review, in a revised form with its own `scheduler_burst_prompt_end_tests.rs`, and #4337 closed with it. This PR was then merged with main, keeping main's code wherever both expressed the same behavior. What this PR still adds: the legacy burst builds its prompt capture only when the block width is at least 2 and `mtp_capable_target` admits the pairing (a declined pairing such as Qwen 3.5 off Metal no longer copies the prompt prefix on every request), gate tests for that rule in `scheduler_burst_chat_turn_tests.rs`, a store footprint comparison (snapshot and state-checkpoint entry counts and bytes) in main's prompt-end tests, a declined Qwen 3.5 pairing test, and the GB10 server results in `docs/CONTINUOUS_BATCHING.md`. `scheduler_burst_first_turn_tests.rs`, the test-only tick-slice override and the generalized `mtp_burst_scheduler` described below were dropped as redundant with main; the measurements in section 2 were taken with them before the reconciliation.

## 1. Problem Statement

`mtp_prefill_captures_prompt_end` matched only `Qwen4ExpVLM`, and the legacy run-to-completion burst (`MLXCEL_MTP_TICK_SLICE=0`) handed a prefill capture to the Qwen4 arm only. The other families' adapters already fired the capture at every prefill segment end, so the gap was in the scheduler gates and in the five legacy arms of those families (Qwen 3.5 text and VLM, Nemotron-H text and Omni, Mellum).

## 2. Measurements

Tiny-model scheduler tests, three chat turns with the warm-up between them, classic against MTP, each on the tick slice and on the legacy burst (`override_mtp_tick_slice_for_test`):

| Family | Gate reverted to Qwen4-only | Capture left out of the legacy arms | Gate widened |
|---|---|---|---|
| Mellum | fails on turn 1: warm-up source `(Completion, 21)`, classic `(Completion, 16)` | passes on the tick slice, fails on turn 1 of the legacy burst: warm-up source `None`, classic `(Completion, 16)` | passes |
| Nemotron-H | fails on turn 1: `(Completion, 21)` against `(Completion, 16)` | passes on the tick slice, fails on turn 1 of the legacy burst: `None` against `(Completion, 16)` | passes |
| Qwen 3.5 | passes: the tiny model declines MTP on every backend, every turn runs classic | passes, as above | passes |

The tiny Qwen 3.5 model's linear-attention key head dim is 2. `Qwen35Model::mtp_exactness_allows` requires Metal and a key head dim that is a multiple of 32 (the chain-parity gated-delta kernel), so the fixture declines on Metal too, and the test branches on `mtp_capable_target` rather than on the backend.

Server, GB10 (driver 580.196.07), `MLXCEL_ENABLE_MTP_B1=1`, no `--ctx-size`, a 3 s pause between turns, temperature 0, at most 96 tokens per turn, `"model"` set to the directory name, the drafter of Mellum and Nemotron being the checkpoint itself. In every row MTP and classic reported the same cached-token count on every turn, so each compared turn resumed from the same cached prefix. "Thinking off" sends `chat_template_kwargs.enable_thinking=false`.

| Checkpoint | Template | Mode | Cached tokens per turn | Byte-equal to classic | Burst evidence |
|---|---|---|---|---|---|
| `Mellum2.1-12B-A2.5B-Thinking-MTP` | default | tick slice | 0, 92, 147 | 3 of 3 | `Speculative burst completed` on each turn; turn 1 logged `burst_prompt_end_snapshot` with a 33-token entry, the length classic's `prompt_end_snapshot` stored |
| same | default | legacy burst | 0, 92, 147 | 3 of 3 | same, on the legacy arm |
| same | thinking off | tick slice and legacy | 0, 33, 201 | 2 of 3: turn 3 gave 52 tokens against classic's 55 | burst on each turn, 39-token prompt-end entry on turn 1 |
| same | thinking off, `MLXCEL_SDPA_DETERMINISTIC=1` | tick slice and legacy | 0, 33, 201 | 3 of 3 | burst on each turn |
| `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | default | tick slice and legacy | 0, 0, 58 | 3 of 3 | burst on each turn; every reply went to `reasoning_content`, so turn 2 shared no reply tokens and cached nothing |
| same | thinking off | tick slice and legacy | 0, 101, 177 | 3 of 3 | burst on each turn; turn 1 logged a 36-token `burst_prompt_end_snapshot`, as classic's `prompt_end_snapshot` |
| `qwen3.8-27b-4bit` + `qwen3.8-27b-mtp-bf16` | default | tick slice and legacy | 0, 68, 300 | 3 of 3 | none: MTP declined on CUDA, also with `MLXCEL_MTP_ALLOW_INEXACT=1`, so this is a classic-against-classic result |

The Mellum thinking-off turn 3 is not the snapshot rule. Both servers stored and restored entries of the same lengths at the same points (39, 118, 201 and 211 tokens), a second run of each reproduced its own text, and with the warm-up off both resumed from the 118-token boundary and still differed (52 against 49 tokens). Sent cold as one request, the same turn-3 prompt gave the same 59 tokens on both servers, and with `MLXCEL_SDPA_DETERMINISTIC=1` the whole chat matched. That points at the attention kernels MLX picks by row count, which the switch pins (#4370); which resumed forward picks a different one was not traced. Default mode keeps accepting such near-tie differences, as before this PR.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Keep the per-family opt-in and add families one at a time | Rejected: every capture family's adapter already fires the capture, and the rule is the same as classic |
| **Adopted: the prompt-end gate follows the capture families** | One predicate, `mtp_prefill_captures_snapshots`, decides both captures |
| Force Qwen 3.5 MTP on CUDA in the test through a test-only seam | Rejected: the production gate never engages it there, so the test would cover a path no server runs |

## 4. Implementation

| File | Change |
|---|---|
| `scheduler/burst_prefill_capture.rs` | Both gates follow `mtp_prefill_captures_snapshots`; the test-only opt-in is removed (#4351) |
| `speculative_burst.rs` | The Qwen 3.5, Nemotron-H and Mellum legacy arms pass `ctx.prefill_capture` (#4351) |
| `mtp_prefill_capture_adapter_tests.rs` | Prompt-end adapter tests for Mellum, Nemotron-H and Qwen 3.5 (#4351) |
| `scheduler_burst_prompt_end_tests.rs` (main's file) | Store footprint comparison and a declined Qwen 3.5 pairing test added; the earlier `scheduler_burst_first_turn_tests.rs` was dropped as redundant |
| `scheduler/burst_prefill_capture.rs`, `scheduler_burst_chat_turn_tests.rs` | `legacy_burst_takes_prefill_capture` requires block width >= 2 and `mtp_capable_target`, with gate tests |
| `qwen3_5_mtp_yarn_tests.rs` | `write_tiny_drafter` shared with the first-turn test instead of a second Qwen 3.5 drafter fixture |
| `scheduler_burst_snapshot_tests.rs` | `mtp_burst_scheduler` builds a classic or MTP scheduler over any model |
| `burst_donation.rs`, `prompt_end_snapshot.rs`, `scheduler.rs`, `speculative_finalize.rs`, `speculative_burst.rs`, `docs/CONTINUOUS_BATCHING.md` | Comments and docs state the rule as it now stands |

## 5. Verification

- GB10, CUDA release test binary, `MLX_ENABLE_TF32=0 --test-threads=1`: `scheduler_burst` 22, `mtp_prefill_capture` 9, `prompt_end` 7, `burst_donation` 1, `speculative_burst` 80, `speculative_slice` 27 and `qwen3_5_mtp_yarn` 6 tests pass. The three-turn tests were also run with temporary switches that restored the Qwen4-only gate or left the capture out of the Mellum and Nemotron-H legacy arms, with the results in section 2; the switches are not in the PR.
- `cargo clippy --release --features cuda --lib --tests -- -D warnings`, `cargo fmt --all -- --check` and `make verify-used-by` pass.
- Security and performance review: the burst's prompt-end capture goes through the prompt-cache context, key and memory gates classic serving's snapshot goes through, and its copies share the live buffers, so a first turn's stored entry costs what classic's costs. The three-turn tests also compare the store's snapshot and state-checkpoint entries and bytes after every turn, equal on both schedulers. The legacy burst builds its capture only past the exactness gate, as the tick slice does, so a declined pairing copies no prompt prefix per request. `scheduler_burst mtp_prefill_capture prompt_end burst_donation speculative_burst speculative_slice burst_prefill_capture`: 138 passed.

## 6. Caveats and Follow-ups

- Mellum with thinking off differs from classic on turn 3 in default mode and matches with `MLXCEL_SDPA_DETERMINISTIC=1` (section 2).
- Qwen 3.5 MTP engages only on Metal, and the tiny test model declines there as well (section 2), so no scheduler test drives a Qwen 3.5 burst on any backend; its full-comparison branch runs only where the gate admits the model. The Qwen 3.5 coverage is the gate predicate, the adapter's prompt-end capture test, and the family-independent scheduler path the Mellum and Nemotron-H tests drive. On CUDA no burst runs, so the gap does not occur.
- On both Mellum MTP arms, turn 2 logged the once-per-process notice that a speculative chat turn stored no history-boundary snapshot. Turns 2 and 3 still cached what classic cached, from the warm-up entry. Read from the code: turn 2 adopted the warm-up's `Boundary` entry, which ends at its history boundary, so `history_boundary_split` builds no capture (the adopted prefix already reaches the boundary, the rule classic prefill follows too), and `burst_misses_history_boundary` does not consider the adopted prefix. The notice is a false positive in that case. Silencing it needs the adopted offset at the burst finish on both paths, which this PR does not change.
- The B>1 batched burst still stores no snapshot; out of scope.
