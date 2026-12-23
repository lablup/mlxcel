# Technical Report: PR #3719 - Pipelined decode-graph replays on the lookahead pipeline on CUDA

**Date**: 2026-12-03
**Status**: Open draft (part 1 of #3669, which stays open; part of epic #3671)
**Languages**: Rust (scheduler tick routing, a new `graph_pipeline` scheduler module, engine submit path, metrics), C++ (asynchronous graph launch with pinned readback, device-fed step-input staging), Markdown (scheduler and env-var docs)
**Risk Level**: Medium. On CUDA, a decode-graph tick that the #632 lookahead pipeline can run now launches step n+1's graph before step n's tokens are read, and the arrays of that launch are marked evaluated before their kernels have run. That is sound only for consumers on the same stream, so every path that drops an in-flight step has to wait for it first; review found four drop sites that did not wait (one MEDIUM finding), and they were fixed. The PR also changes the default routing: multi-row ticks that used to run on the eager lookahead pipeline now run as pipelined graph replays, and the replayable step structure does not always round like the eager one. Kill switch: `MLXCEL_DECODE_GRAPH_PIPELINE=0` restores #3668's routing exactly. Metal, ROCm and CPU cannot reach any of this.

## Summary

#3714 (closing #3668) answered an eligible CUDA decode step by launching a captured graph, but the replay was synchronous: launch, wait for the sampled tokens, then do the step's host bookkeeping while the GPU idled. On GB10 that made multi-row replay slower than the eager lookahead pipeline, so #3714 kept multi-row ticks on the pipeline by default and listed pipelined replay as not built.

This PR runs decode-graph replays on the existing lookahead state machine. While the GPU runs step n+1's graph, the host commits step n (stop checks, detokenization, streaming). Step n+1's input tokens are step n's sampled tokens, copied device to device into the persistent step-input buffer, so the pipelined step keys like the synchronous one and replays the same graph. Step n's tokens come back through one of two pinned readback slots per graph, guarded by a sequence number. Every teardown (a finishing row, an admission, a preemption, a changed id set) waits for the in-flight step, unwinds the speculative append and re-runs the tick as a synchronous replay.

This is item 1 of #3669 only. Admissions joining at step N+2, off-thread detokenization and streaming, and most of the host-read audit remain (section 5.5). On GB10, pipelined replay is token-identical to synchronous replay and to the `MLXCEL_DECODE_GRAPHS=eager` arm in every test and server comparison. The timing in section 3.4 comes from a shared GB10 host and is indicative only. Nothing in this report is a B200 measurement.

## 1. Problem

#3714 section 2.6 and the decode-graphs section of `docs/CONTINUOUS_BATCHING.md` measured the cost of synchronous replay on GB10 with Llama 3.2 1B: the eager lookahead pipeline decoded 134 and 100 steps/s at four and eight rows, against 126 and 95 replayed. A single row replayed faster (206 against 180). Replay removed most host launch cost, but it gave up the pipeline's overlap of one step's host work with the next step's GPU work, and at four and eight rows that overlap was worth more. #3714 therefore replayed multi-row ticks only with `MLXCEL_DECODE_GRAPHS=always`, and its sections 5.2 and 5.4 listed pipelined replay as not built.

Issue #3669 asked for four things to overlap host and GPU work in decode:

1. Graph-replay lookahead with device-side token feedback and an asynchronous readback.
2. Admissions that join at step N+2 without tearing the pipeline down.
3. Off-thread detokenization and streaming.
4. An audit of the remaining synchronous host reads in the step loop.

This PR delivers item 1 and part of item 4 (section 4).

## 2. Design

### 2.1 Routing

`BatchScheduler::graph_pipeline_tick` decides, for a tick that is already a decode-graph tick, whether it runs on the lookahead pipeline with the engine armed for graphs instead of as a synchronous replay. It requires `pipelined_graphs()` (the mode replays without verifying and `MLXCEL_DECODE_GRAPH_PIPELINE` is not off) and `lookahead_params_with(seq_ids, true)`. The pipeline engages only where it engages for eager steps: no `--max-kv-size` bound (which a single-slot `--ctx-size` launch also sets), no speculative dispatch, no loop detection on any row, the batched fused sampling gate passes, and every row can unwind its speculative append. Priming the next step additionally needs `lookahead_safe()`: no pending admission, no chunked-prefill interleave and no pending preemption.

`pipeline_from(env, mode)` is the pure form of the gate. `DecodeGraphMode::pipelines()` is true for `Replay` and `ReplayAlways` only, so `eager` and `verify` never pipeline. `mode_from` returns `Off` on every backend but CUDA, so the result is false on Metal, ROCm and CPU whatever the environment says. `pipelined_replay_is_cuda_only_and_has_a_kill_switch` tests this.

### 2.2 Submit

Step n+1 is built in the replayable structure through `Engine::submit_graph_padded`. When it matches a captured graph, `StepGraph::launch_async` launches it and queues, on the same stream, a `cudaMemcpyAsync` of output 0 (the sampled tokens) into one of the graph's two pinned slots, followed by a `cudaEventRecord`. Nothing waits. The step's arrays are adopted from the graph right away. They hold the step's values once its kernels have run, which every later consumer on the stream waits for, and they are never read on the host through MLX. A step that matches no graph yet is evaluated or captured as before, so it has completed when the submit returns (`StepTokens::Host`).

### 2.3 Feedback on the device

Step n+1's input tokens are step n's sampled tokens. `lookahead_feed_input` calls `step_inputs::stage_i32_from_device`, which registers a device-to-device copy from the leading elements of step n's token array into the token slot of the persistent step-input buffer. The copy is issued in `upload()` after the step's host bytes and before the slot's event. The staged view has exactly the layout `stage_i32` would give the same shape, so a device-fed step hashes to the same key as a host-staged one and replays the same graph. When the feed cannot be staged (no active step, no room, a source with no buffer yet, a different item size, a non-contiguous source), the caller falls back to the lazy cast the eager pipeline has always used.

### 2.4 Collect and the slot guard

`read_lookahead` reads step n's tokens. For a pipelined replay it calls `PendingTokens::wait`, which blocks on that step's event only, while step n+1 keeps running, then copies from the pinned slot. Two slots per graph are enough because at most two steps are in flight. Each launch records a per-slot sequence number, and `wait_read` throws when the slot it names was reused by a later launch, so a stale read is refused rather than answered with another step's tokens. `wait_read` also refuses a read larger than the output, and the slots are sized by `pinned_bytes_`, which is at least the largest output. The slots and events are allocated with `cudaHostAlloc` on a graph's first asynchronous launch, and the graph destructor synchronizes both events before freeing them. `PendingTokens` holds the graph through `MlxStepGraphRead`'s `shared_ptr`, so an LRU eviction with a read outstanding defers the destructor.

### 2.5 Teardown waits for the in-flight step

The rest is the #632 state machine. A row that stops at step n (length, end of sequence, a stop string, a cancellation), an admission, a preemption or a changed id set calls `quiesce_lookahead`, which waits for the in-flight step without reading it, then `apply_lookahead_trim` unwinds the speculative append and the tick re-runs synchronously. For a graph tick that rerun is a synchronous replay. A stored lookahead dropped unread goes through `unwind_stored_lookahead`, which waits first for a pending replay (disabling graphs and counting an eval failure on error) and then trims (review fix 95b188d46, section 5.1).

### 2.6 Gemma 4 rows join on graph ticks only

The eager pipeline refuses rows whose state the scheduler cannot unwind exactly. `Engine::pool_layer_state_unwinds` is true when every layer of a row is pool-backed layer state, which is Gemma 4 with its default paged sliding state on CUDA. The pool's block tables unwind a speculative append exactly through the default `rewind_layer_state`. `lookahead_params_with` accepts such a row only when `graph_tick` is true, so Gemma 4 rows pipeline on graph ticks and stay synchronous on the eager path as before. Review fix 8a420e459 closes the case where an armed tick's prime turned out not to be a graph step (graphs disabled, capped or suspended mid-tick): such a row is now left unprimed instead of being primed with an eager speculative append.

### 2.7 An eager lookahead never feeds a graph tick

A lookahead primed outside a graph tick ran the eager step structure, which does not round like the replayable one (#3714 section 4.2). Feeding its tokens into a pipelined graph tick mixed the two structures, and long runs drifted from the synchronous replay by one near-tie token. 9bd22bb34 makes a pipelined graph tick unwind such a lookahead first, and 56de0069e skips an unarmed prime that the next pipelined graph tick would unwind anyway.

### 2.8 Multi-row replay is now the default on CUDA

Two different step structures are both called "eager" in this area, and they behave differently:

- **The `MLXCEL_DECODE_GRAPHS=eager` arm** is the replayable structure, evaluated instead of replayed. Pipelined replay matches it token for token in every test and server comparison in section 3.
- **The eager lookahead step** is main's ordinary decode step on the #632 pipeline. Its plan shape differs (gather path below the fused floor, per-step chunk plan), so its rounding can differ from the replayable structure in the last bit.

Before this PR a multi-row tick that the eager lookahead pipeline could run stayed on the eager lookahead step. With the pipeline on, such ticks run as pipelined graph replays. #3714 measured the replayable structure against graphs off as not always token-identical (Llama 17 of 20 server rows unpinned). The main-binary comparison in section 3.3 shows the same effect: Llama is 7 of 8 identical against main's default and 8 of 8 against main with `MLXCEL_DECODE_GRAPHS=always`. That supports attributing the one differing row to the structure, not to pipelining. `MLXCEL_DECODE_GRAPH_PIPELINE=0` restores main's routing.

### 2.9 Kill switch, failure and observability

- `MLXCEL_DECODE_GRAPH_PIPELINE` is read once by `step_graph::pipeline_requested`. `0`, `false`, `off` or `no` (trimmed, case-insensitive) turn it off; anything else keeps it on. Off restores #3668's routing: a replay is synchronous, and multi-row ticks the pipeline can run stay on the eager lookahead step.
- A CUDA error while waiting for a pipelined replay's tokens fails that step's rows like a failed synchronous readback and disables graphs for the engine.
- `/metrics` gains `mlxcel_batch_decode_graph_pipelined_replays_total`, the replays launched before the previous step's tokens were read. It is 0 off CUDA.
- The non-CUDA C++ stubs of `launch_async` and `wait_read` throw, and `stage_i32_from_device` returns null. None of them is reachable off CUDA, because no tick is a graph tick there.

### 2.10 Interaction with the per-step token budget (#3717)

#3717 merged into main while this PR was open and was merged into the branch at e52e24166. A budgeted step that plans prefill pieces calls `discard_lookahead` before `execute_decode_step`, so the in-flight replay is waited for and unwound before rows change. `lookahead_safe()` is false while prefill is queued, so nothing is primed during admissions. The PR body's server smoke covers this combination (section 3.2). The reviewer checked the budgeted-step path by reading the code only, because the scheduler test harness does not drive `BudgetedStep`.

## 3. Validation (GB10, sm_121, shared host)

All GPU runs were on GB10 under `gpu-lock` with `--test-threads=1`.

### 3.1 Three-arm scheduler tests

`scheduler_decode_graph_pipeline_tests.rs` (8 tests, ignored, need GPU and checkpoints) runs the same requests through three arms: pipelined replay, synchronous replay (`PIPELINE=0` with `GRAPHS=always`) and the evaluated replayable structure (`GRAPHS=eager`). Tokens, text and finish reason must be equal across all three. After every tick, each live row's layer-0 KV length must equal prompt plus committed minus one, plus one when the stored lookahead covers the row, and the test asserts that this check ran both with and without a step in flight.

| Test | What it exercises |
|---|---|
| `rows_that_stop_with_the_next_step_in_flight_match_the_synchronous_path` | Staggered `max_tokens` 17/30/44/64, so the batch shrinks to one row and then none while steps are in flight |
| `a_stop_string_with_the_next_step_in_flight_matches_the_synchronous_path` | A stop string matched with the next step launched |
| `a_cancellation_with_the_next_step_in_flight_matches_the_synchronous_path` | A cancellation at tick 20 |
| `a_single_row_pipelines_to_its_length_limit` | One row to its length limit |
| `eight_and_padded_rows_pipeline_what_they_evaluate` | Eight rows, and five rows padded to bucket 8 |
| `rows_that_stop_after_the_window_slid_match_the_synchronous_path` | A run past 1024 tokens with a 1024 window (review fix) |
| `a_discarded_in_flight_replay_is_waited_for_and_its_failure_counted` | An injected failure on a discarded in-flight replay (review fix) |
| `an_armed_tick_that_is_not_a_graph_step_does_not_prime_a_graph_only_row_eagerly` | The armed fallback; fails on Gemma 4 12B without its guard (review fix) |

At the final head, 8 of 8 passed on Llama 3.2 1B 4bit and on Gemma 4 12B 4bit.

### 3.2 Server smoke (greedy parity)

The release `mlxcel-server` of the branch at its default launch with `--parallel 8 --metrics`, 8 concurrent chat requests per arm, 64 tokens each, temperature 0. The baseline arms are the same binary with `MLXCEL_DECODE_GRAPH_PIPELINE=0`. Every request finished on `length`.

| Model | vs `PIPELINE=0 GRAPHS=always` | vs `GRAPHS=eager` | vs `GRAPHS=0` | Pipelined replays (default arm) |
|---|---|---|---|---|
| Llama 3.2 1B 4bit | 8/8 | 8/8 | 8/8 | 61 of 62 |
| Gemma 4 12B 4bit | 8/8 | not run | 4/8 (paged structure vs graphs off, the known #3714 difference) | 61 of 62 |
| Gemma 4 e2b 4bit | 8/8 | not run | 8/8 | 0 (not graph-eligible, section 3.6) |

With the token budget (#3717) merged in: Llama 3.2 1B with `--max-num-batched-tokens 256`, 8 requests arriving 0.3 s apart with 0, 120 and 240-word prompts, was 8 of 8 identical between pipelined and `PIPELINE=0`, with no errors in either log. The pipelined arm pipelined 358 of 379 replays and ran 8 budgeted mixed steps. A repeat gave the same 8 outputs. `budgeted_steps_decode_and_prefill_together_on_a_real_model` passed with the pipeline on and off, with no classic-vs-budgeted divergence in any of 4 requests.

### 3.3 Against a main binary

`mlxcel-server` built from origin/main at beedecbb1 (includes #3714 and #3717) against the branch's final head, default launch, the same 8 greedy requests:

| Model | Branch default vs main default | Branch default vs main `GRAPHS=always` | Replays (main default / branch) |
|---|---|---|---|
| Llama 3.2 1B 4bit | 7/8 (row 6 differs) | 8/8 | 0 / 62 (61 pipelined) |
| Gemma 4 12B 4bit | 8/8 | not run | 60 / 62 (61 pipelined) |

Main's default keeps Llama's multi-row ticks on the eager lookahead step and replays none of them, so the branch default replaces those steps with the replayable structure. The branch is 8 of 8 against main forced to replay, which is the control for section 2.8. Gemma 4 12B already replayed synchronously on main and is identical.

The Llama branch default is 8 of 8 against its own `GRAPHS=0` arm (section 3.2) but 7 of 8 against main's default. Both are reported as measured. They differ in binary and in routing, and the run does not isolate which of the two produced row 6's difference.

### 3.4 Indicative timing (not a benchmark)

One two-round interleaved pair, Llama 3.2 1B 4bit, `--parallel 8`, 256 tokens per request. Throughput is wall clock over the whole request batch, prefill included. Host: load average 5.5 from other work, 106 GiB available. The baseline is the branch with `MLXCEL_DECODE_GRAPH_PIPELINE=0`, which at this setting runs multi-row ticks on the eager lookahead pipeline (main's default routing), not as synchronous replays.

| Concurrency | Pipelined, rounds 1/2 | `PIPELINE=0`, rounds 1/2 | Ratio of means |
|---|---|---|---|
| 4 | 490.0 / 487.4 tok/s | 436.1 / 438.4 tok/s | about 1.12 |
| 8 | 809.2 / 808.9 tok/s | 620.6 / 638.4 tok/s | about 1.29 |

There is no null arm, n is 2 rounds, and the host was shared, so these numbers say only that the direction is favorable on GB10 at this setting.

### 3.5 Tests

The sources ran at different commits, so their counts differ.

- **PR body, final head.**
  - Core (`mlxcel-core`, filters `step_graph step_inputs decode_graphs`): 44 passed, including the new `a_pipelined_replay_feeds_the_next_step_on_the_device`, `a_device_feed_needs_an_evaluated_source_of_the_same_item_size`, `pipelined_replay_is_cuda_only_and_has_a_kill_switch` and `a_flush_after_an_early_upload_keeps_a_device_fed_region`.
  - Pipeline tests: 8 of 8 on Llama 3.2 1B 4bit and on Gemma 4 12B 4bit.
  - Existing `scheduler_decode_graphs_tests` (replay arm now pipelined and compared to a synchronous-replay arm as well as eager; `the_default_mode_pipelines_multi_row_replays` replaces the old yield test): Llama 3.2 1B 4bit 22 of 22, Gemma 4 12B 4bit 14 of 14 on a selected subset (buckets 1/3/4, admission, logit bias, speculative, default mode, the pipeline tests).
  - Contract checks (`verify-versions`, `verify-kernel-dtype-keys`, `verify-used-by`, `verify-env-var-docs`, `verify-kernel-port-dispatch`, `verify-llama-compat`, `verify-report-layout`, `verify-binary-assets`, `verify-windows-paths`), scoped clippy with `--features cuda` for `mlxcel` and `mlxcel-core`, `cargo fmt` on the PR's files, and a default-features `cargo check` (compiles the non-CUDA stubs) passed.
- **pr-reviewer, at 8a420e459.** Core filters passed, including the flush test, which fails without its fix. `scheduler_decode_graphs_tests` passed on Llama 3.2 1B 4bit (18 plus 8 pipeline tests). On Gemma 4 12B 4bit, all 8 pipeline tests passed, plus the admission and default-mode tests.
- **pr-security-checker, at 8a420e459.** No code changed, no test counts reported.

### 3.6 Gemma 4 e2b is not graph-eligible

`gemma-4-e2b-it-4bit` has 20 KV-shared layers, so `Engine::graph_rows` declines its rows ("a row keeps KV outside the paged pool, or the bucket is over the cap"). This PR does not change that gate, and the pipeline never engages on e2b. The Gemma 4 graph evidence above comes from the 12B 4bit, the model #3714 validated on. The e2b server smoke checks only that its default path is unchanged.

## 4. Scope against the issue

| #3669 item | Status | Reason |
|---|---|---|
| 1. Graph-replay lookahead, device-side feedback, asynchronous readback | Delivered, default on CUDA | |
| 2. Admissions join at step N+2 without teardown | Not delivered | An admission still tears the pipeline down. Joining changes the membership invariant of `apply_lookahead_trim` and touches `admission.rs`, which sibling #3670 was editing in the same wave. The admission test now runs through the pipelined arm. |
| 3. Off-thread detokenization and streaming | Not delivered | A separate change to `finish.rs` ownership (`decode_state`, `bounds` and `response_tx` would move to an output thread). Its multi-byte UTF-8 acceptance test on 4 requests is not delivered either. With item 1, detokenization already overlaps the next step's GPU work on the scheduler thread. |
| 4. Audit of synchronous host reads | Partial | On a pipelined graph tick the step loop's reads are the pinned-slot wait (`read_lookahead`) and the teardown wait (`quiesce_lookahead`), which replace the two `try_eval` calls of the steady path. The eager pipeline keeps `read_lookahead_tokens` on its lazy array. `step_rows.rs` and `speculative_finalize.rs` are unchanged. |

## 5. Open items

### 5.1 Review follow-ups

pr-reviewer found three MEDIUM issues, all fixed with tests. pr-security-checker found no CRITICAL, HIGH or MEDIUM issues and changed no code.

| Commit | Finding | Test |
|---|---|---|
| 95b188d46 | `discard_lookahead`, the stale-id-set arm of `run_lookahead_tick`, the synchronous graph branch and the stale arm of the prompt-lookup tick trimmed a pending replay without waiting. A CUDA error from that launch then surfaced in a later unrelated evaluation, graphs stayed enabled, and the adopted arrays carry no event. These sites now go through `unwind_stored_lookahead`, which waits first. | `a_discarded_in_flight_replay_is_waited_for_and_its_failure_counted`, `rows_that_stop_after_the_window_slid_match_the_synchronous_path` |
| f114564fe | A second upload in the same step (an early evaluation followed by `flush`) re-copied the head from the host slot, whose bytes for the device-fed region were never written, and skipped the feed. Latent: reproduced at the step-input API, not seen in a scheduler run. Feeds are now copied by every upload whose range covers them. | `a_flush_after_an_early_upload_keeps_a_device_fed_region` (reads `[-7, -7, -7, -7]` without the fix) |
| 8a420e459 | On an armed tick whose prime was not a graph step, a Gemma 4 row admitted only through the graph-tick gate fell back to an eager speculative append. | `an_armed_tick_that_is_not_a_graph_step_does_not_prime_a_graph_only_row_eagerly` |

LOW, not fixed:

- `read_seq_` is set after the copy and event are queued in `launch_async`, so a failed `cudaEventRecord` leaves a stale guard. Graphs are disabled on that error path anyway.
- An `adopt` failure after a successful `launch_async` drops the pending read without a wait. `matches()` has already checked the signature, so this is not expected.
- `rows * 4` in `PendingTokens::wait` is unchecked. `rows` is the batch size.
- The read path allocates three small vectors per step.
- Read slots are allocated lazily with `cudaHostAlloc` on a graph's first pipelined launch, once per captured graph.
- `cudaEventSynchronize` in `wait_read` and in the destructor is unbounded, like the existing synchronous readback.
- Eligibility is evaluated twice per pipelined tick (`decode_graph_tick`, then `graph_pipeline_tick`).

### 5.2 Known limits and test gaps

- **Not always token-identical to main's default.** Multi-row CUDA ticks now use the replayable structure (section 2.8). Llama 3.2 1B was 7 of 8 against main's default.
- **Natural end of sequence with a step in flight is not exercised.** The EOS-honoring row in the stop-string test did not reach EOS within 48 tokens.
- **The window test does not assert that a head block was retired.** It runs past 1024 tokens with a 1024 window and checks tokens and KV length only.
- **No test waits on a `PendingTokens` after its graph is dropped,** or asks for more rows than the output holds.
- **Gemma 4 12B coverage is a subset.** The decode-graph suite ran on a selected 14-test subset (buckets 1/3/4, admission, logit bias, speculative, default mode and the pipeline tests), and the `GRAPHS=eager` server arm was not run for it.
- **The budgeted-step interaction is code-read only** in review (section 2.10). The server smoke exercised it, the test harness does not.

### 5.3 Docs against code

Fixed in this PR in a separate commit (7f1561e73):

- `docs/CONTINUOUS_BATCHING.md` said only `verify` mode never pipelines. `DecodeGraphMode::pipelines` excludes `eager` as well, as `docs/environment-variables.md` and the PR body already said.
- The `MLXCEL_DECODE_GRAPHS` row of `docs/environment-variables.md` said a replay error disables graphs "for the process". The state is a field of each engine's `DecodeGraphs`, so the scope is per engine, as `docs/CONTINUOUS_BATCHING.md` already said (#3714 section 5.3 had noted this). The same row's counter list now includes `mlxcel_batch_decode_graph_pipelined_replays_total`.

Not fixed:

- **Gemma 3's dense default rationale.** The eligibility paragraph of `docs/CONTINUOUS_BATCHING.md` says Gemma 3 keeps dense sliding storage on CUDA because its multi-row ticks run on the lookahead pipeline, where its paged path measured slower. With this PR a paged Gemma 3 (`MLXCEL_PAGED_SLIDING=1`) would run multi-row graph ticks pipelined, so the measurement behind that sentence no longer describes the alternative. Changing the text or the default needs a new measurement.
- **`stage_i32_from_device`'s "Used by" comment** names `BatchScheduler::pipelined_steady_decode`. The direct caller is `lookahead_feed_input`, which `pipelined_steady_decode` calls. The comment is accurate at one remove.
- **Review comment test counts.** The pr-reviewer comment notes that the PR body's counts predated the review commits. The PR body has since been updated to the final head.

### 5.4 Deferred to the B200 follow-up (epic #3671)

- nsys idle gaps between consecutive decode graphs at c=8 on Gemma 4 31B NVFP4 (targets: median under 100 us, p99 under 500 us).
- The `scripts/bench/serving_compare.py` table at c=1, 8 and 32, before and after, including the c=1 regression bound and the c=8 and c=32 TPOT targets.
- Greedy parity on the 31B, which the wave rules did not allow loading on GB10.

No B200 measurement backs anything in this report.

### 5.5 Remaining for #3669

#3669 stays open. A follow-up unit takes:

- **Item 2:** admissions join at step N+2 without tearing the pipeline down, with its acceptance test.
- **Item 3:** off-thread detokenization and streaming (`decode_state`, `bounds` and `response_tx` move to an output thread), with the multi-byte UTF-8 acceptance test on 4 requests.
- **The rest of item 4:** the remaining synchronous host reads in `step_rows.rs`, `speculative_finalize.rs` and the eager pipeline's `read_lookahead_tokens`.
- The B200 measurements in section 5.4.
- A test with a natural end of sequence while a step is in flight.

## 6. Learning points

- **Marking arrays evaluated before they run moves the burden to every drop site.** Adopting a replay's arrays at launch is what lets the host build the next step without a sync, but it makes "evaluated" a promise that only same-stream consumers can rely on. Every path that drops an in-flight step, not only the ones that read it, has to wait on the step's event. Review found four drop sites that trimmed without waiting.
- **Keep the device feed on the same key.** The device-to-device copy writes into the same slot and layout a host-staged token would occupy, so the pipelined step hashes to the graph the synchronous step captured. A feed with its own layout would have doubled the captures and broken the synchronous-vs-pipelined parity test.
- **A sequence number per slot turns reuse into an error.** With two slots and at most two steps in flight, reuse should never happen. The guard makes a violated assumption fail loudly instead of returning later tokens.
- **Do not mix step structures inside one pipeline.** An eager lookahead fed into a graph tick drifted by one near-tie token over long runs. Equality across three arms (pipelined, synchronous replay, evaluated replayable structure) is the gate that caught it, and the fix keeps each pipeline run on a single structure.
- **Name the baseline structure.** "Eager" means both the evaluated replayable structure and main's ordinary step. Parity against the first is exact. Against the second it is the #3714 rounding difference, so a 7 of 8 result against main's default is consistent with the routing change, and the 8 of 8 control against main forced to replay supports that reading without isolating it (section 3.3).
