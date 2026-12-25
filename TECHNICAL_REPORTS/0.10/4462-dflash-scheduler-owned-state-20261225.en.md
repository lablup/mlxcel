# PR #4462 - The Qwen4 DFlash burst over scheduler-owned state

**Date**: 2026-12-25
**Status**: Partial (implements #4421; the prose throughput criterion holds in three of four rounds, and the handed step is not a decode-graph replay)
**Languages**: Rust, Markdown
**Risk Level**: Medium (the Qwen4-35B-A3B DFlash burst changes whose state it runs over, and its sequence can move between the burst and the classic decode batch within one request; off Metal only, every other target and Metal unchanged)

## Executive Summary

Off Metal the Qwen4-35B-A3B DFlash burst now runs over the sequence's scheduler-owned layer state. A second chat turn adopts its prompt-cache prefix and still drafts (the baseline DFlash server cached nothing for it), and the classic runs the width policy asks for are decoded by the scheduler's own decode tick, which also captures the drafter's hidden rows. On GB10, over four interleaved rounds, an English prose prompt runs at +1.6, -4.5, +2.5 and -1.1% of classic decode against a null floor of 1.0 to 4.5%, and a code prompt at +12.5 to +30.8%; all 20 DFlash replies of the measured binary are byte-identical to classic. After the review fixes of sections 11 and 12, a live re-check on the final code (section 13) is byte-identical again. The handed step is the plain decode tick: this family replays no decode graph on any server, so the mechanism the issue named does not exist here. Nothing was measured on Metal or ROCm.

## 1. Problem

The B = 1 DFlash burst built caches of its own for every request. The scheduler could not read them, and three things followed for Qwen4-35B-A3B on GB10:

- A request with an adopted prompt-cache prefix declined to classic decode, because the fresh caches did not hold the prefix.
- The burst stored no prompt-cache snapshot, so no later turn of a conversation served by bursts had a prefix to adopt. On the baseline binary the second chat turn of a DFlash server reports `cached_tokens: 0` where a server without a drafter reports 55 and 45 for the two test conversations.
- The classic steps the acceptance-aware width policy asks for (#4400) ran inside the round loop as one-row verify forwards, each with a rollback capture and the drafter's tap captures. #4438 left Qwen4 prose between +0.5% and -5.9% of classic decode and named that step as what remains.

The issue attributed the step's cost to decode-graph replay, which the scheduler's decode step has and the burst's caches cannot use. That part does not hold for this family; see section 3.

## 2. What changed

| Change | Detail |
|---|---|
| Burst over the sequence's layer state | Off Metal, `run_dflash_burst` drives `Qwen4ExpSequenceDFlashTarget` over `BurstContext::layer_state`, the pool rows the native MTP adapter and classic decode use. The prefill, verify and rollback are the burst-owned target's forwards made generic over the layer cache, so the verify block is still the forward the exactness probe measures. Metal and the offline CLI keep `Qwen4ExpDFlashCache`. |
| Start from an adopted prefix | `dflash_prefill_for_sequence` forwards only the prompt suffix past `prefill_start_offset`, in the pieces classic prefill runs, and tells the drafter how many rows precede the ones it captured. `dflash_burst_would_engage` and `run_dflash_burst` admit the prefix through one predicate (`dflash_adopted_prefix_reusable`); a prefix that covers the whole prompt still goes to classic decode. |
| Prompt-cache snapshot | The burst takes the capture the MTP bursts take (`legacy_burst_takes_prefill_capture`), so a chat turn stores its history-boundary snapshot and a first turn its prompt-end snapshot, as classic prefill does. A finish follows the burst donation rules of #3794 and #3934. |
| Rollback of the last round | A run that ends inside a round left that round's rejected rows in the caches, which a burst that drops its caches never noticed. `SpeculativeTarget::rolls_back_final_round` makes the loop keep the bonus row and one row per token the round emitted before the last, so the state holds what classic decode forwarded. A classic run inside the loop that ends the request likewise rolls back the pipelined step it had already queued (section 11). Default `false`; only the sequence target says `true`. |
| Classic handoff | With `DFlashGenerator::set_classic_handoff`, a greedy run without logprobs returns from the loop with `ClassicHandoff { steps, resumes }` when the policy asks for a classic run of four steps or more (the first run, which times a step, stays in the loop). `resumes` is `false` for a tail narrowed to an unprobed width and for a run the token budget ends, so the decode steps capture no drafter rows for them. `resume_observed` continues from the caller's tokens and hidden rows; `abandon_suspended` ends a run the caller finished. |
| Scheduler handback | `begin_dflash_handback` puts the sequence in the active batch as a decoding row; the suspended loop and its drafter wait in `DFlashHandback`. After each tick `service_dflash_handback` resumes the burst once the row decoded the run, unless another request shares the worker, in which case the row stays classic. A queued request counts only when the batch has a slot for it or it may preempt the row (`handback_shares_worker`, section 12). The finalize log's burst time counts the burst's own segments, not the classic runs between them (`BurstHold`). A row that finishes in the batch is finished by `finalize_completed`, which closes the session for the response's drafter counters and the `DFlash diagnostics` line. A request that arrives while a session is parked decodes classically. |
| Hidden rows of handed steps | While a session waits, the row's decode step runs the tapped forward and keeps the drafter's row of each step (`Qwen4ExpModel::start_decode_taps`), a lazy side branch of the same forward. The burst resumes with one row per handed token, so the drafter's context is the one the loop's own classic steps would have built. |
| Kill switch | `MLXCEL_DFLASH_CLASSIC_HANDOFF=0` keeps every classic step in the round loop. The burst still runs over the pool state and still starts from an adopted prefix. |

## 3. The handed step is not a decode-graph replay

`Engine::graph_rows` admits a row as a decode-graph step only when every layer keeps its state in the paged pool. Qwen4-35B-A3B keeps `Recurrent` and `KvWithAux` layers, so no row of it qualifies. A server without a drafter on GB10 reports `mlxcel_batch_decode_steps_total 158` with `mlxcel_batch_decode_graph_captures_total 0` and `mlxcel_batch_decode_graph_replays_total 0` (1115 steps and 0 replays in each classic arm of a two-turn round). The 36.8 against 35.48 tok/s the issue measured with `MLXCEL_DECODE_GRAPHS=0` therefore has another cause, which was not looked for.

What a handed step saves is the work a classic step inside the round loop does beyond a decode step: the verify form of the forward and its rollback capture. The dispatch gate in `decode_graph_tick` is unchanged; relaxing it would be untested code today, and it needs revisiting if this family's state becomes pool-backed.

## 4. Measurements

GB10 (sm_121, driver 580.196.07), `mlxcel-server` from the branch merged with `main` at `ece3a4f27`, `qwen4-35b-a3b-oq4e-mtp` with `qwen4-35b-a3b-dflash2`, width 3, no `--ctx-size`, `temperature: 0`, `max_tokens: 256`, a 96-token warm-up then a code and a prose prompt, a fresh server per arm, arms in the order classic A, DFlash, DFlash with `MLXCEL_DFLASH_CLASSIC_HANDOFF=0`, classic B. tok/s is completion tokens over request wall time. Delta is paired against the mean of the round's two classic arms; null is (B - A) over that mean. The host is shared: the 1-minute load average was 7 to 8 during these rounds (20 cores), and each round waited for it to fall below 10.

| Round | Prompt | Classic A | Classic B | Null % | DFlash | Delta % | Acceptance | Rounds (classic, handed) | No handoff | Delta % | Identical |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | code | 34.61 | 34.25 | -1.0 | 44.51 | +29.3 | 0.75 | 111 (11, 8) | 39.95 | +16.0 | yes |
| 1 | prose | 34.52 | 36.10 | +4.5 | 35.87 | +1.6 | 0.54 | 210 (145, 142) | 33.98 | -3.8 | yes |
| 2 | code | 34.83 | 35.16 | +0.9 | 45.46 | +29.9 | 0.77 | 112 (11, 8) | 39.24 | +12.1 | yes |
| 2 | prose | 35.75 | 36.65 | +2.5 | 34.56 | -4.5 | 0.46 | 229 (196, 193) | 35.42 | -2.1 | yes |
| 3 | code | 34.13 | 34.25 | +0.3 | 38.46 | +12.5 | 0.76 | 184 (131, 128) | 37.47 | +9.6 | yes |
| 3 | prose | 35.62 | 35.26 | -1.0 | 36.31 | +2.5 | 0.56 | 209 (151, 148) | 34.87 | -1.6 | yes |
| 4 | code | 34.14 | 32.61 | -4.6 | 43.65 | +30.8 | 0.76 | 124 (35, 32) | 45.12 | +35.2 | yes |
| 4 | prose | 35.90 | 34.36 | -4.4 | 34.75 | -1.1 | 0.47 | 207 (155, 152) | 33.93 | -3.4 | yes |

Prose with the handoff averages -0.4% of classic and without it -2.7%. A handed step took 27.4 to 28.3 ms on prose (handed time over handed steps, scheduler tick included); a classic server's request of 7149 ms for 256 tokens and a 49-token prompt puts its step near 27 ms.

## 5. Adopted prefix and byte identity

Two-turn round (each prompt, then a follow-up with the reply in the history), final binary, host load 30 to 38, so its throughput is not reported:

- Second turn, `usage.prompt_tokens_details.cached_tokens`: 55 (code) and 45 (prose) on the DFlash server, the same as both classic servers. The baseline binary's DFlash server reported 0 for both.
- The DFlash server's log for the second code turn: `DFlash diagnostics block_size=3 rounds=177 proposed_tokens=126 accepted_tokens=78 acceptance_rate=0.6190476190476191 emitted_per_verify=1.4406779661016949 zero_accept_rounds=115 partial_accept_rounds=8 full_accept_rounds=54 classic_steps=89 handed_classic_steps=86 handed_classic_ms=2688.875617`. For the second prose turn: `rounds=191 proposed_tokens=117 accepted_tokens=64 ... classic_steps=121 handed_classic_steps=118`.
- `choices[0].message` equals the classic server's in 20 of 20 DFlash replies of the final binary: 16 in the table (both DFlash arms) and 4 of 4 in the two-turn round, the turns with an adopted prefix included. The 28 replies of earlier iterations of this branch (two-turn and timing rounds) were identical too.

## 6. Tests and the revert run

- `mlxcel-core`, `round_loop_handoff_tests` (6): on a token-chain target whose state is the list of tokens it was fed, a long classic run is handed and resumed with the caller's rows, the drafter's context loses no row, the state at every handoff and at the end is every committed token but the last, an unprobed tail is handed without a resume, hidden rows that do not match are refused and leave the run suspended, and the last round is rolled back only for a target that keeps its state.
- `qwen4_exp_dflash_sequence_tests` (4), tiny `qwen4_exp` fixture, dense and packed: the sequence target's prefill, verify, rollback and step produce the burst-owned target's bytes; a prefill from an adopted prefix forwards only the suffix and lands on the cold prefill's logits, taps and state; the snapshot capture is taken at its position; a classic decode step of a parked sequence captures the rows a classic step of the loop captures, without changing its logits.
- `scheduler_dflash_handback_tests` (5), the same fixture behind a scheduler with a scripted drafter, each held to a scheduler with no drafter token for token: the classic tail of a burst decodes in the scheduler batch; a turn that adopts a classic prefix still drafts; a burst stores the history snapshot the next burst resumes from; every path reproduces classic decode with a drafter that is always right and one that never is; a request arriving during a handback decodes beside it.
- `dflash_pooled_tests` (4): which targets run the pooled burst, the kill switch, and the routing predicate.

Revert run: the five scheduler tests were built against the root crate's implementation at `main` (the burst over caches of its own; `speculative_burst.rs`, the scheduler files and `qwen4_exp*.rs` checked out from `origin/main`, with the new `mlxcel-core`, whose handoff is off unless the server asks for it). Four fail and one passes: `the_classic_tail_of_a_burst_decodes_in_the_scheduler_batch` (`the burst hands its sequence to the decode batch`, left 0, right 1), `a_turn_that_adopts_a_classic_prefix_still_drafts` (`the turn with an adopted prefix drafts`), `a_burst_stores_the_history_snapshot_the_next_burst_resumes_from` (`the burst stores the history snapshot`, left 0, right 1) and `a_request_arriving_during_a_handback_decodes_beside_it` (`the first request is handed back`, left 0, right 1). `every_path_of_a_pooled_burst_reproduces_classic_decode` passes there too, as it should: the old burst was exact. On the branch all five pass. The other new tests call functions that do not exist at `main`.

## 7. Rejected levers

| Lever | Reason |
|---|---|
| Leave a hole in the drafter's context for the handed steps, with two classic steps of the loop before each re-try | Three rounds on a loaded host: acceptance fell to 0.67, 0.60 and 0.36 on runs where the loop's own classic steps gave 0.84, 0.75 and 0.45, the policy backed off further after each weak re-try, and the handoff arm was slower than the arm without it in five of six cells. The decode step captures the rows instead. |
| Capture the rows lazily and evaluate them when the burst resumes | The rows of a long run reach the device as one commit of thousands of small kernels, inside the first drafted round the policy times. Each row is submitted with its step. |
| Decode graphs for the handed row | Not reachable for this family (section 3). |
| The output thread for the handed row | It takes the request's detokenizer and has no way to hand it back when the burst resumes. A DFlash server therefore streams inline, as it did. |
| The pooled burst on Metal | Not measured there; Metal keeps the burst-owned caches and declines an adopted prefix. |

## 8. Criteria

| Criterion | Result |
|---|---|
| Temperature-0 output byte-identical to classic | Met: 20 of 20. |
| A second chat turn with an adopted prefix logs `DFlash diagnostics` | Met (section 5). |
| Prose within the null-arm floor of classic | Three of four rounds. Round 2 is -4.5% against a 2.5% floor; the policy drafted 33 rounds there at 0.46 acceptance. Before the change the same comparison failed in two of four rounds (#4438). |
| Tests cover the handback and the adopted prefix and fail on current code | Section 6. |
| The handed step replays a decode graph | Not applicable to this family (section 3). |

## 9. Verification

GB10, release test binaries, `--test-threads=1`, `MLX_ENABLE_TF32=0`, under `gpu-lock`, on the merged tree: root filters `dflash_handback` 5, `dflash_pooled` 4, `qwen4_exp` 333, `dflash` 101, `speculative` 254, `mtp_policy` 72, `scheduler_burst` 39, `scheduler_mtp_known_slower` 3, `scheduler_startup_probe` 5, `scheduler_token_only` 4, `scheduler_prompt_cache` 53, `scheduler_model_owned` 32, `scheduler_dflash` 15, all passed (`--skip honest`). `mlxcel-core` filter `drafter::` 461 passed, 2 ignored. `cargo clippy --release --features cuda --lib --tests -- -D warnings` is clean; it asked for one `matches!` rewrite in `dflash_handback.rs`, made after the test runs above and compiled by that clippy run. `cargo fmt`, `make verify-used-by`, `verify-env-var-docs`, `verify-report-layout`, `verify-reports-index` and `scripts/ci/check_cross_repo_refs.py` pass. Not run: Metal, ROCm, the full `make verify-test-cuda` suite.

## 10. Follow-ups

- The pooled burst on Metal, once measured there.
- Prose still loses where the policy keeps drafting at break-even acceptance (round 2); that is the width policy's decision, not the classic step.
- A row a burst handed back cannot use the output thread; a handed step is about as long as a classic server's, so the gain would be small.
- `speculative_burst.rs` grew by the handback entry points and is past the file-size guideline it was already past.

## 11. Review fixes

The implementation review merged `main` at `e232bee4c` into the branch. It brings #4458, which records the first token the thinking budget replaced and keeps a burst from donating a prompt-cache entry that reaches it; the branch's B = 1 finish helpers carry that field, and a row a burst handed to the decode batch donates with none replaced, because the handoff is taken only for a row with no thinking budget or reasoning control. The review also fixed three gaps:

| Finding | Fix |
|---|---|
| A policy classic run that the token budget cuts short was handed with `resumes: true`, so the decode tick captured and evaluated a drafter row on every remaining step and dropped them unread | Handed with `resumes: false`, as the unprobed tail is |
| A fresh `run_observed` kept a suspended run's `LoopState`, so a later `resume_observed` could join two unrelated runs | `reset_run_state` ends the suspension |
| A classic run inside the round loop that ends on EOS or a stop has already queued the next pipelined step, which forwarded the ending token into the scheduler-owned state; the end-of-generation donation was then declined as a state offset mismatch | For a target that keeps its state the queued step is rolled back, keeping no row of it (`accepted == -1` of a one-row block); targets that own their caches are unchanged |

New tests: `a_classic_run_the_budget_ends_is_handed_without_a_resume`, `a_fresh_run_ends_a_suspended_one` and `a_classic_run_that_ends_on_eos_leaves_the_state_classic_decode_leaves` in `round_loop_handoff_tests`, and `a_one_row_step_rolls_back_to_the_state_before_it` on the tiny `qwen4_exp` fixture. Each of the three handoff tests fails with its fix reverted (`drafter::dflash`: 232 passed, 3 failed) and passes with it.

The merged tree also failed `a_replaced_token_ends_the_stored_kv_before_it` (#4458) on GB10: the block-vs-chain exactness probe of its synthetic Gemma 4 model declines on CUDA, so the request decoded classically before reaching the donation the test checks. The unchanged test passed with `MLXCEL_MTP_ALLOW_INEXACT=1`, and it now seeds the verdict for that model and width, as the paged slab budget tests do. A handoff test assertion no longer trips `clippy::int_plus_one` under `-p mlxcel-core --tests`.

Verification after the review, GB10, release test binaries, `--test-threads=1`, `MLX_ENABLE_TF32=0`, under `gpu-lock`: core `drafter::` 464 passed; root `dflash_handback` 5, `dflash_pooled` 4, `scheduler_dflash` 15, `qwen4_exp` 334, `dflash` 102, `speculative` 256, `scheduler_burst` 44, `finish_step` 13, `scheduler_prompt_cache` 53, `mtp_policy` 72, `scheduler_model_owned` 32, `scheduler_paged_slab` 16 and `scheduler_paged_sliding` 10 passed, none failed. `cargo clippy --release --features cuda --lib --tests -- -D warnings` passes for the root package and for `-p mlxcel-core`. Metal, ROCm, the full `make verify-test-cuda` suite and a live server run were not repeated after these fixes.

## 12. Security and performance review

The security and performance review found no cross-request leak. A parked session is found by its sequence id, which preemption replaces; the drafter is reset when it returns to the worker's slot and bound and reset again when a run starts; the captured drafter rows are dropped on every end of a session and with the sequence's state; the burst's prefill stores its snapshots through the classic insert path, under the request's own prompt-cache context, and a row that finishes in the decode batch donates only under the key its state offset backs. A Mirostat turn that adopts the history snapshot a burst stored decodes the tokens it decodes from a classic server's snapshot. With no session parked, the decode tick adds an `Option` check per tick and per finished row and, on this family, an emptiness check of the tap map per row step. The review fixed four smaller gaps:

| Finding | Fix |
|---|---|
| A queued request kept a parked row in classic decode even when it could not join the batch (one slot without `--enable-preemption`): the row lost drafting for the rest of its generation while the waiter waited for it anyway (MEDIUM) | `handback_shares_worker` counts a waiter only when the batch has a slot for it or it may preempt the row |
| A resumed burst's `burst_wall_ms`, `burst_active_ms` and `slices` in the finalize log counted the classic runs in the decode batch, which stall no other row, as burst time (LOW) | `BurstHold` records each segment of the burst; the finish reports the longest, their sum and their count |
| A resume that finds no layer state for its sequence failed the request without giving the session's drafter back, so the next request would load one from disk (LOW, a defensive path) | The session is closed first |
| The `Used by:` of `pooled_dflash_target` named a decode-graph gate that does not exist and left out the handback callers (LOW) | Corrected |

New tests in `scheduler_dflash_handback_tests`: `a_classic_turn_resumes_from_the_snapshot_a_burst_stored`, `a_handed_back_row_the_client_leaves_returns_the_drafter_and_its_slot`, `a_handed_back_row_preempted_from_the_batch_closes_its_session`, `a_resume_without_the_sequence_state_returns_the_drafter` and `a_waiter_that_cannot_join_the_batch_does_not_keep_the_row_classic`; in `speculative_burst_tests`: `a_handed_back_burst_reports_the_worker_time_of_its_segments`.

Not fixed: when another request shares the worker during a handed run and leaves before the run ends, the classic time the resume reports includes that request's work, so the width policy takes one inflated classic step cost (an exponential average with weight 0.3, refreshed by the next classic run). Timing such a run needs its own decision (drop the sample, extrapolate from the ticks the row decoded alone, or keep the row classic), so it is left for a follow-up.

Verification on GB10 (CUDA, sm_121), release lib test binary with `MLX_ENABLE_TF32=0 --test-threads=1 --skip honest`: `dflash_handback` 10 passed, `dflash_pooled` 4, `scheduler_dflash` 20, `qwen4_exp` 334 (5 ignored), `dflash` 107 (11 ignored), `speculative` 257 (8 ignored), `scheduler_burst` 44, `scheduler_prompt_cache` 53, `mtp_policy` 72, `scheduler_model_owned` 32, no failures. With the sharing rule and the drafter return reverted, `a_waiter_that_cannot_join_the_batch_does_not_keep_the_row_classic` and `a_resume_without_the_sequence_state_returns_the_drafter` fail. `cargo clippy --release --features cuda --lib --tests -- -D warnings` passes for the root package (`mlxcel-core` is unchanged by these fixes). Metal, ROCm, the full `make verify-test-cuda` and a real-checkpoint server run were not rerun after these fixes.

## 13. Live re-check on the final code

After the fixes of sections 11 and 12 changed when a parked row resumes, `mlxcel-server` was rebuilt from `945fb9ecf` (the commit that adds this section changes only tests and documents) and checked once on GB10: one `gpu-lock` hold, a classic server then a DFlash server, each fresh, the same checkpoints, flags and prompts as section 4, no `--ctx-size`, `temperature: 0`, 256 tokens, two turns per prompt. This is a correctness check: the host was compiling, so throughput is not compared.

| Prompt | Turn | `choices[0].message` equals classic | `cached_tokens` classic / DFlash | DFlash `rounds` / `handed_classic_steps` |
|---|---|---|---|---|
| code | 1 | yes | 0 / 0 | 133 / 48 |
| code | 2 | yes | 55 / 55 | 155 / 16 |
| prose | 1 | yes | 0 / 0 | 218 / 159 |
| prose | 2 | yes | 45 / 45 | 175 / 64 |

The rounds and handed steps are read from the `DFlash diagnostics` line of each request. Both second turns adopted their prefix, drafted and handed classic runs to the decode batch.

The same pass added `a_burst_stores_the_prompt_end_of_a_request_without_a_history_boundary` (`scheduler_dflash_handback_tests`), which covers the prompt-end capture of a pooled burst. Release lib test binary, `MLX_ENABLE_TF32=0 --test-threads=1 --skip honest`, under `gpu-lock`: `dflash_handback` 11 passed, `dflash_pooled` 4, `scheduler_dflash` 21, `qwen4_exp` 334 (5 ignored), `speculative` 257 (8 ignored), `scheduler_burst` 44, no failures. `cargo clippy --release --features cuda --lib --tests -- -D warnings` passes for the root package and for `-p mlxcel-core`. Metal, ROCm and the full `make verify-test-cuda` suite were not run.
