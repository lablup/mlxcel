# Technical Report: PR #3723 - Admissions join the pipelined decode loop, and streaming moves to an output thread on CUDA

**Date**: 2026-12-03
**Status**: Open draft (part 2 of #3669, closes it; part of epic #3671; part 1 is #3719, report `3719-pipelined-decode-graph-replay-20261203.en.md`)
**Languages**: Rust (scheduler admission and decode-tick routing, a new `admission_join` scheduler module, a new `output_thread` batch module and its scheduler side `output_routing`, finish hooks, sequence result building, metrics), Markdown (scheduler and env-var docs)
**Risk Level**: Medium. Two changes of ownership on the CUDA decode path. First, an admission no longer tears down a pipelined decode-graph lookahead: the step in flight is kept with its speculative append across the admission's prefill, so `lookahead_safe` on an armed pipelined tick no longer looks at the prefill queue or a parked chunked prefill, and every path that changes membership (preemption, pad-row release, mixed and budgeted steps) had to learn to wait for or unwind the kept step. Review found one such path that did not (the `MLXCEL_MIXED_STEP` arm, MEDIUM, fixed). Second, for routable requests the detokenizer state and the client sender move to a per-worker output thread, so the order of everything the client sees now depends on a queue handoff. Kill switches: `MLXCEL_PIPELINE_ADMISSION_JOIN=0` restores the teardown on every admission, `MLXCEL_OUTPUT_THREAD=0` keeps all streaming on the scheduler thread, and `MLXCEL_DECODE_GRAPH_PIPELINE=0` (from #3719) turns off the pipelined graph ticks the join depends on. Metal, ROCm and CPU cannot reach either change.

## Summary

#3719 delivered item 1 of #3669: on CUDA, a decode-graph tick the #632 lookahead pipeline can run launches step n+1's graph before step n's tokens are read. It left three things for this PR. An admission still tore the pipeline down, detokenization and streaming still ran on the scheduler thread, and most of the host-read audit was undone.

This PR does all three. Before an admission's prefill, `prepare_admission` reads the step in flight (step n+1) to the host and keeps it with its speculative append. The next decode tick takes a new arm, `pipelined_join_decode`: it commits step n+1 to the old rows and primes step n+2 over the old and new rows together, so a new row joins at step n+2 and nothing is unwound or run twice. A request whose text cannot decide its next step (no stop strings, no generation bound, no token-only drafter) is routed to a per-worker output thread when it joins the decode batch. From then on the scheduler only pushes token ids onto a bounded queue, and the thread detokenizes, streams, builds the final result and sends `Done`. The remaining synchronous host reads on the decode path are listed with reasons in `docs/CONTINUOUS_BATCHING.md`.

All validation ran on a shared GB10 host. The parity runs used test-fast binaries, and no throughput was measured, so every number here is indicative: it shows correctness and parity on GB10, not performance. A null control (main against main) changed one prompt in one cell per run under `--max-num-batched-tokens 256`, so a single differing row under that budget is within existing timing variance. The B200 measurements that #3669's acceptance criteria ask for (nsys idle gaps, serving table) are deferred, which means this PR closes #3669 with those two criteria unmet (section 4).

## 1. Problem

After #3719, the CUDA decode loop overlapped step n's host work with step n+1's GPU work, but only while batch membership stayed the same. Two costs remained.

- **Admissions.** Every admission (a queued prompt's prefill, a parked prefill's next chunk, the prefill pieces of a budgeted step under `--max-num-batched-tokens`) called `discard_lookahead`: it waited for step n+1, unwound its speculative KV append, and the next decode tick ran step n+1 again synchronously over the new membership. Step n+1's forward was computed twice, and the pipeline had to refill. `lookahead_safe()` was also false while anything waited in the prefill queue or a chunked prefill was parked, so under steady arrivals the pipeline was often not primed at all.
- **Streaming.** `SequenceFinishHooks::stop_text` (`finish.rs`) ran the incremental detokenizer and `emit_decoded_piece` for every committed token on the scheduler thread. With #3719 that work overlapped the next step's GPU time, but it still sat on the thread that has to launch the step after.

Issue #3669 asked for four items. #3719 delivered item 1 and part of item 4 (#3719 report section 4). This PR takes:

2. Admissions that join at step N+2 without tearing the pipeline down.
3. Off-thread detokenization and streaming.
4. The rest of the audit of synchronous host reads in the step loop.

## 2. Design

### 2.1 Preparing an admission

`BatchScheduler::prepare_admission` (new `scheduler/admission_join.rs`) replaces the unconditional `discard_lookahead` before a prefill. It keeps the stored lookahead when all of these hold:

- the join is on (`admission_joins_pipeline`: `MLXCEL_PIPELINE_ADMISSION_JOIN` not off and `pipelined_graphs()` true, which is CUDA only),
- the lookahead is a decode-graph step (`LookaheadRead::Graph`), not an eager one,
- no preemption is pending.

Then it calls `settle_lookahead`, which reads the in-flight step's tokens from their pinned copy (`read_lookahead`) and stores them in the lookahead as `StepTokens::Host`. The speculative append stays, so the lookahead still covers its rows. A failed read fails the step's rows through `fail_lookahead_readback`, as a failed steady read does. In every other case `prepare_admission` is the old teardown, `discard_lookahead`, and counts `record_admission_teardown`.

**Deviation from the issue.** #3669 described step n+1 running with the old membership while the new rows join at n+2. That holds, but the join reads step n+1 to the host before the prefill instead of leaving it on the device and feeding it into step n+2. The prefill's forward runs on the same generation stream and would wait for step n+1 anyway, so the read costs no overlap the prefill had not already given up. In return, step n+2 needs no mixed host and device staging (old rows' tokens on the device, new rows' first tokens on the host), and the KV invariant stays simple: only the old rows hold a speculative append. What the join saves is the unwind and the re-run of step n+1, not continuous overlap across the admission.

### 2.2 The join tick

`run_lookahead_tick` gains an arm before the stale-id-set fallback. It applies when `lookahead_params` is some, `lookahead_safe()` holds, and `admission_join_applies(la, seq_ids)`:

- the join is on, the tick is an armed decode-graph tick (`decode_graphs_armed`) and the lookahead is a graph step, so both steps run the replayable structure,
- `seq_ids` is a strict superset of `la.ids`,
- every row not in `la.ids` is live (not finished) and has its first token committed.

`pipelined_join_decode` then reads `la`'s tokens (already on the host after `settle_lookahead`) and checks each old row with `lookahead_token_finishes` (end of sequence, `max_tokens`, cancellation). If none finishes, it commits the tokens with `apply_fused_decode_tokens`, counts `record_lookahead_step` and `record_admission_join`, and calls `maybe_prime_lookahead(seq_ids)`, which primes step n+2 over the whole batch. The new rows' first tokens, sampled by their prefill, are their inputs in that step. From the tick after, the steady pipeline runs over the joined batch.

If an old row stops on step n+1's token, the tick behaves like a stale lookahead: `apply_lookahead_trim` unwinds the old rows' append, the tick runs synchronously over the live rows (`dispatch_sync_decode`) and primes again. Only the old rows hold a speculative append, so the trim covers exactly them.

### 2.3 What still tears the pipeline down

- **Preemption.** `preempt_sequence` calls `discard_lookahead` first when the join is on, so a kept lookahead that covers the victim is unwound before the victim's caches are released. Without the join every caller has already torn it down.
- **Any finish or cancellation.** `finalize_completed` is unchanged: a finished or cancelled row in the batch discards the lookahead before KV donation or slot reuse.
- **An eager lookahead.** `prepare_admission` keeps only graph steps.
- **A row that stops on step n+1's token** (section 2.2).

Releasing a decode pad row is not a teardown. `release_decode_pad_rows` calls `settle_lookahead` before the pad rows' blocks go back to the pool, because the kept step may still be reading them. The lookahead is kept.

### 2.4 The wider prime gate

`lookahead_safe` on an armed pipelined tick with the join on now returns `!should_preempt()` only. A queued prompt or a parked chunked prefill no longer stops the prime, because the admission that follows keeps the lookahead. Off the join, or on a tick that is not an armed graph tick, the old gate (`lookahead_pipeline_safe`: empty prefill queue, no chunked prefill, no pending preemption) applies unchanged.

### 2.5 Mixed and budgeted steps

Both run a decode and a prefill piece in one tick.

- `execute_budgeted_step` (`--max-num-batched-tokens`, #3717): without the join, `prepare_admission` (the teardown) runs before the decode, as before. With the join, the decode runs first and may keep and prime a lookahead, then `prepare_admission` settles it before the prefill pieces.
- The `MLXCEL_MIXED_STEP` arm of the run loop (#908 prototype) does the same. Before review fix 4685a8126 it primed a graph step that the chunk then ran under, and the next tick threw that step away. It now calls `prepare_admission` after the decode and before the chunk, as the budgeted step does.

### 2.6 Routing to the output thread

`spawn_model_worker_with_batch_config` calls `enable_output_thread` before `serve()` in the `Hybrid` and `Router` serving modes (the standard loop). The thread starts when `output_thread_requested()` is true (CUDA, and `MLXCEL_OUTPUT_THREAD` not off) and the scheduler does not dispatch speculative decoding. The disaggregated prefill and decode roles do not start it, nor do schedulers built by tests unless a test asks.

`finish_prefill` calls `route_output` just before a sequence enters the active batch, after its first token has been streamed and after `prime_prompt_lookup` has set any token-only drafter. `output_thread::routable` admits the request when:

- its stop matcher is inactive (no stop strings),
- its `GenerationBounds` is inactive (no `n_indent`, no `t_max_predict_ms`),
- it has no token-only drafter (`token_only` is `None`: no prompt lookup, no full-model draft),
- it is not finished.

These are the requests whose text cannot decide whether their next step runs. Finishes that depend on token ids only (end of sequence, `max_tokens`, the context bound) stay on the scheduler thread and need no text.

On attach, the request's `StreamingDecodeState` and client sender move to the thread in an `Attach` record, and `seq.routed` holds a `RoutedOutput` link in their place. `seq.response_tx` becomes the sender of a private channel whose receiver is in the link.

### 2.7 Order of everything the client sees

The scheduler still sends some events itself for a routed request, through `seq.response_tx` (an error, a failed forward). These land on the private channel. `RoutedOutput::token` first drains that channel into `Event` records (`forward_events`), then pushes the `Token` record, and `finish`, `detach` and the link's drop do the same. The thread handles one request's records in queue order, so the client sees exactly the sequence of events the scheduler thread would have sent. `SequenceFinishHooks::stop_text` pushes the token and returns `false`, which is what the inactive stop matcher would have returned.

### 2.8 Finishing a routed request

`finalize_completed` takes the link out of the sequence and sends a `Finish` record with a `ResultTemplate`. That type is the non-detokenizer half of `take_generation_result`, factored out in `sequence.rs` so both paths build the same result. The thread streams the detokenizer's held tail, builds the result, records the completion telemetry (`record_request_completion`) and sends `Done`. An unrouted request goes through the new `send_finished_result`, which is the old inline code. Review fix 4685a8126 keeps a routed row registered on the thread until `Done` is sent, so a panic during the finish still answers the client with an error.

A link dropped without a finish (an abort, a shutdown drain) forwards what it was sent and pushes `Close`, so the client's stream ends.

### 2.9 Failure handling and slow clients

- The queue is a `sync_channel` of 4096 records (`QUEUE_CAPACITY`), one per worker. The client channel is the existing unbounded `mpsc` sender, so the output thread never waits on a client. The scheduler waits only if the output thread itself falls 4096 records behind.
- Each record runs under `catch_unwind`. A panic answers that request with an error, sets its `cancelled` flag for the scheduler and drops its later records. Other requests continue.
- `OutputWorker`'s drop closes the queue and joins the thread after it has handled every queued record. The `output_worker` field is declared after every field that holds a `SequenceInfo`, because a routed row's queue handle must drop before the join can return. Review fix e77c84fe6 documents that requirement on the field.

### 2.10 Preemption takes the request back

`preempt_sequence` calls `unroute_output` on the victim. `RoutedOutput::detach` forwards pending events, pushes a `Detach` record and waits up to `DETACH_TIMEOUT` (10 s) for the client sender to come back after every record queued before it. The re-prefill then streams on the scheduler thread with that sender. A request the thread already failed, or one it does not hand back in time, is cancelled.

### 2.11 Audit of synchronous host reads (item 4)

- `step_rows.rs` performs no device reads: the row hooks read host state only (stop matcher, bounds, structured matcher).
- `speculative_finalize.rs` performs none directly: speculative rounds verify on the host inside the drivers, and those ticks never pipeline.

The reads that remain on the decode path, and the reason each stays, are a table in `docs/CONTINUOUS_BATCHING.md`: `read_lookahead_tokens` on the eager pipeline (no captured graph, so no pinned copy), the synchronous step `Engine::step_padded` through `run_engine_step` (the fallback for everything the pipeline does not run), a synchronous graph replay's readback (no step to overlap with), and the pinned read in `settle_lookahead` from `prepare_admission` and `release_decode_pad_rows`. No read was replaced in this PR; the audit documents them.

### 2.12 Kill switches and observability

- `MLXCEL_PIPELINE_ADMISSION_JOIN`: read once by `admission_join_requested`. `0`, `false`, `off` or `no` (trimmed, case-insensitive) restores the teardown on every admission. `admission_join_from(env, pipelined_graphs)` is the pure form and is false whenever pipelined graphs are off, so it is false on Metal, ROCm and CPU whatever the environment says.
- `MLXCEL_OUTPUT_THREAD`: read once by `output_thread_requested`. The same four values keep all streaming on the scheduler thread. `output_thread_from(env, backend)` is false on every backend but CUDA.
- `MLXCEL_DECODE_GRAPH_PIPELINE=0` (#3719) turns off pipelined graph ticks and with them the join.
- `/metrics` gains `mlxcel_batch_decode_lookahead_admission_joins_total` and `mlxcel_batch_decode_lookahead_admission_teardowns_total`. The output thread has internal counters (`OutputStats`: attached, tokens, failed) logged at shutdown, not exported.

## 3. Validation (GB10, sm_121, shared host)

All GPU tests ran under `gpu-lock` with `--test-threads=1` and the test-fast profile. The source for this section is the PR body. No throughput or latency was measured, and the host was shared with other work.

### 3.1 Unit tests (9 of 9 pass)

`output_thread_tests.rs` (8) and the gate test in `admission_join.rs` (1):

| Test | What it checks |
|---|---|
| `the_output_thread_streams_what_the_scheduler_thread_streams` | Four multi-byte replies stream identically on both threads |
| `a_detokenization_failure_fails_only_its_request` | An injected panic on one token fails only that request |
| `the_failed_request_is_cancelled_for_the_scheduler` | The failed request's `cancelled` flag is set |
| `scheduler_events_keep_their_order_with_routed_tokens` | Scheduler-sent events interleave with routed tokens in send order |
| `a_client_that_never_reads_does_not_stall_the_scheduler` | The scheduler keeps pushing while a client never reads |
| `a_detached_request_gets_its_client_back_after_its_queued_pieces` | Detach returns the sender after the queued pieces |
| `requests_whose_text_decides_the_next_step_are_not_routed` | Stop strings, bounds and token-only rows stay inline |
| `the_output_thread_is_cuda_only_and_has_a_kill_switch` | Gate and switch |
| `admission_join_needs_pipelined_graphs_and_has_a_kill_switch` | Gate and switch |

### 3.2 Scheduler pipeline tests

`scheduler_decode_graphs_tests::pipeline` passed in full on Llama 3.2 1B 4bit and on Gemma 4 12B 4bit. New tests in `scheduler_decode_graph_pipeline_tests.rs`:

- `an_admission_during_the_pipeline_joins_at_the_step_after_next`, run with no budget and with `--max-num-batched-tokens 256`. Both late rows join, no admission teardown happens, the KV-length invariant of #3719 holds after every tick, the pool slabs do not move, and tokens equal the teardown arm row for row.
- `a_natural_end_of_sequence_with_the_next_step_in_flight_matches_the_synchronous_path`. This closes the test gap #3719 section 5.2 listed.
- `four_concurrent_multibyte_requests_stream_the_same_on_the_output_thread`. It uses the Llama 3 chat format and skips on other tokenizers.

### 3.3 Greedy parity on the server

`mlxcel-server` binaries built with the test-fast profile (not release), Llama 3.2 1B 4bit, `--parallel 8`, 8 chat prompts of 64 tokens, temperature 0, streamed. Two traffic shapes: a burst, and arrivals staggered 150 ms apart. Each shape ran with no budget and with `--max-num-batched-tokens 256`, so a run has four cells. Arms: main at `ac5716b8f`, the branch at its defaults, the branch with both new switches off, and a second main run as a null control.

Across two full runs of the matrix, the branch at its defaults was byte-identical to main in all 8 cells.

### 3.4 Null control

The second main run differed from the first in one prompt (#5) in one cell per run: the 256-budget burst in run 1 and the 256-budget stagger in run 2. The branch with both switches off showed the same change once. Main against main differing under budget 256 means the budgeted scheduler's output already depends on batching timing there. A single differing row under that budget is therefore not evidence against this PR, and equally the 8 of 8 result does not exclude a timing-dependent difference that these runs did not hit.

### 3.5 Counters (run 2)

| Arm | Joins | Admission teardowns | Pipelined replays |
|---|---|---|---|
| Branch, no budget | 5 | 0 | 209 |
| Branch, budget 256 | 7 | 0 | 209 |
| Branch, switches off, no budget | 0 | 6 | 197 |
| Branch, switches off, budget 256 | 0 | 5 | 198 |
| Main, no budget | n/a | n/a | 207 |

The counters show that the join path ran and replaced the teardowns. The replay counts depend on arrival timing on a shared host and are not a speed measurement.

### 3.6 Static checks

- `cargo fmt --all --check`: clean.
- Scoped clippy (`--features cuda --lib --tests -D warnings`): clean.
- `cargo check -p mlxcel --lib --tests` at default features: clean.
- Contract checks (`make verify-*`): all pass.

## 4. Scope against the issue

| #3669 item | Status | Notes |
|---|---|---|
| 1. Graph-replay lookahead | Delivered in #3719 | |
| 2. Admissions join at step N+2 | Delivered, default on CUDA | Step n+1 is read to the host before the prefill (section 2.1) |
| 3. Off-thread detokenization and streaming | Delivered, default on CUDA | One bounded queue per worker, not a bounded channel per request (section 5.3) |
| 4. Audit of synchronous host reads | Delivered as documentation | No read replaced; the remaining ones are tabled with reasons |

| Acceptance criterion | Status |
|---|---|
| nsys median idle gap under 100 us, p99 under 500 us at c=8 | Not met here, deferred to B200 (section 5.6) |
| Serving table at c=1, 8, 32 before and after | Not met here, deferred to B200 |
| Test: stop at step N with N+1 in flight matches the synchronous path | Met (#3719 tests, plus the natural end-of-sequence test here) |
| Test: an admission joins at the step after next without teardown | Met |
| Test: output-thread text matches the scheduler thread for 4 multi-byte requests | Met |
| Greedy parity, 64 tokens x 8 prompts, against the pre-change server | Met on Llama 3.2 1B 4bit on GB10, with the null control of section 3.4 |
| Metal unreachable | Met: both gates are tested pure functions that are false off CUDA |
| Default decode loop on CUDA | Met |

The PR body says `Closes #3669`. Merging it closes the issue with the two B200 performance criteria still open, so they need a home in epic #3671.

Part 1's follow-up list (#3719 report section 5.5), item by item: item 2 is delivered (section 2.1 to 2.5); item 3 is delivered for routable requests, with `bounds` rows staying inline rather than `bounds` moving to the thread; the rest of item 4 is the audit table, with `read_lookahead_tokens` on the eager pipeline kept and documented; the B200 measurements are still deferred; the natural end-of-sequence test is delivered.

## 5. Open items

### 5.1 Review follow-ups

The review findings come from the PR body's Review section; the PR has no review comments of its own.

pr-reviewer found no CRITICAL or HIGH issues and two MEDIUM ones, both fixed in 4685a8126:

- The `MLXCEL_MIXED_STEP` arm primed a graph step that the chunk then ran under, and the next tick discarded it. It now keeps the joined lookahead through its decode and calls `prepare_admission` before the chunk (section 2.5).
- A routed row was unregistered before `Done` was sent, so a panic while finishing left the client without an error. It now stays registered until `Done` (section 2.8).

pr-security-checker found no CRITICAL, HIGH or MEDIUM issues. One LOW was fixed in e77c84fe6: the required drop order of the `output_worker` field is documented on it.

### 5.2 LOW findings left open

- Taking back a preempted routed request blocks the scheduler for up to 10 s (`DETACH_TIMEOUT`) if the output thread is that far behind. After the timeout the request is cancelled.
- `record_admission_teardown` also counts teardowns of eager lookaheads, so `mlxcel_batch_decode_lookahead_admission_teardowns_total` is not limited to graph ticks.
- The membership check in `admission_join_applies` (`la.ids.iter().all(|id| seq_ids.contains(id))` and its inverse) is quadratic in batch size. It runs only on ticks whose id set differs from the lookahead's.

### 5.3 Deviations from the issue

- **Join reads step n+1 to the host** before the prefill rather than feeding it on the device (section 2.1).
- **One bounded queue per worker.** The issue asked for a bounded channel per request with today's drop-to-disconnect policy. The PR uses one 4096-record queue per worker, and the client channel stays the existing unbounded one. A client that never reads therefore does not stall the scheduler, but its unread events stay in memory until the request ends, as on main.
- **Rows with generation bounds stay inline.** The issue listed `bounds` among what moves to the thread. The PR routes only requests without bounds, because `n_indent` and `t_max_predict_ms` can end a request on its text or time before the next step.

### 5.4 Known limits and test gaps

- **One model on the server.** Server parity ran on Llama 3.2 1B 4bit only. Gemma 4 12B 4bit ran the scheduler tests, not the server matrix.
- **Parity under budget 256 is bounded by the null control** (section 3.4).
- **The budgeted and mixed-step join paths** are covered by the admission test with `--max-num-batched-tokens 256` and by the server matrix; the `MLXCEL_MIXED_STEP` arm's fix has no dedicated test in the PR body.
- **The multi-byte scheduler test skips** on tokenizers without the Llama 3 chat format.
- **No test drives a preemption of a routed request** through the scheduler; detach is covered at the output-thread level.

### 5.5 Docs against code

Fixed in this PR in a separate commit (8a115b5af):

- `docs/CONTINUOUS_BATCHING.md` listed the release of a decode pad row under "Teardown remains for". `release_decode_pad_rows` calls `settle_lookahead`, which reads the step and keeps the lookahead. The paragraph now says so.
- The `MLXCEL_PIPELINE_ADMISSION_JOIN` row of `docs/environment-variables.md` said "a cancellation that frees blocks" tears the pipeline down, taking the issue's wording. `finalize_completed` tears down on any finished or cancelled row, as `docs/CONTINUOUS_BATCHING.md` already said. The row now says "any finish or cancellation".
- The host-read table had a row for `prepare_admission` only. `release_decode_pad_rows` takes the same pinned read through `settle_lookahead`, and the row now names both.
- Both docs said every worker on CUDA runs an output thread. `enable_output_thread` is called only in the `Hybrid` and `Router` serving modes and returns early under speculative dispatch. Both docs now say the disaggregated roles (`--node-role`) keep streaming inline.
- `docs/CONTINUOUS_BATCHING.md` said the routing excludes a "prompt-lookup drafter". `routable` excludes any token-only drafter (`token_only`), which also covers a full-model `--draft-model`. The text now says so.
- The join paragraph said a new row "decodes its first token" at step n+2. Its first token comes from its prefill; step n+2 forwards it. The text now says that.

Not fixed (source comments, left to avoid touching Rust in a docs commit):

- The `admission_join.rs` module doc also lists "a released decode pad row" under teardown.
- `prepare_admission`'s "Used by" names the Prefill arm and `execute_budgeted_step` but not the `MLXCEL_MIXED_STEP` arm, which calls it since 4685a8126.

### 5.6 Deferred to the B200 follow-up (epic #3671)

- nsys idle gaps between consecutive decode graphs over 25 s of steady c=8 decode on Gemma 4 31B NVFP4 (targets: median under 100 us, p99 under 500 us).
- The `scripts/bench/serving_compare.py` table at c=1, 8 and 32 before and after, with the c=1 regression bound of 2% and the c=8 and c=32 TPOT improvement.
- Steps/s at 1, 4, 8 and 64 rows.

GB10 is the only validation target in this wave. No B200 measurement backs anything in this report.

## 6. Learning points

- **Keeping a step across a membership change is cheaper when it is settled first.** Reading step n+1 to the host before the prefill gave up no overlap the shared stream had not already given up, and it kept the KV invariant to "only the old rows hold a speculative append". Feeding it on the device would have needed mixed staging for one tick.
- **Widening a gate moves the burden to every path the old gate excluded.** `lookahead_safe` used to keep the pipeline off whenever an admission was near, so admission-adjacent paths never saw a lookahead. Once it no longer did, the mixed-step arm, preemption and pad-row release each needed their own wait or unwind, and review found the one that did not have it.
- **Moving a sender changes who controls ordering.** Events the scheduler sends for a routed request go through a private channel that the routed link drains before every token, so the client sees one ordered stream from two producers.
- **A null control sets the bar for parity claims.** Main against main differed under budget 256, so the branch's 8 of 8 is read against that floor, and a future single-row difference under the budget is not by itself a regression.
- **Report what a closing PR leaves open.** The PR closes #3669 with its two performance criteria unmet on purpose; stating that in the report keeps the B200 work from looking done.
