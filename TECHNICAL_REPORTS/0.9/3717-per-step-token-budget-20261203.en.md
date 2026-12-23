# Technical Report: PR #3717 - A per-step token budget that mixes decode and chunked prefill

**Date**: 2026-12-03
**Status**: Open draft (closes #3670, part of epic #3671)
**Languages**: Rust (tick policy, a new scheduler executor module, CLI and config plumbing, metrics), Markdown (new ADR 0014, ADR 0005 amendment, scheduler and env-var docs), TypeScript (one WebUI settings strings file)
**Risk Level**: Low with the flag unset, medium with it set. Unset is the default on every backend, and the unset dispatcher is proven equal to `decide_tick` over its whole state space, so a default launch runs the scheduler as before. The one shared-path change is that the admission core of `execute_prefill` moved into `admit_queue_head`. With `--max-num-batched-tokens` set, a new run-loop arm decodes, continues the parked prefill and admits queued prompts in one tick, which changes admission order timing and how a parked prompt competes for paged KV blocks. The way out is to leave the flag unset.

## Summary

The PR adds `--max-num-batched-tokens N` (env `MLXCEL_MAX_NUM_BATCHED_TOKENS`, the flag wins), a vLLM-style per-step token budget for the continuous-batching scheduler. With it set, every tick decodes each running row (one token each), then spends the rest of the budget on the parked chunked prefill and on queued prompts, which are admitted in the same tick. Admission no longer waits behind a parked prefill.

The planner is a pure function next to `decide_tick`, so the tests run the shipped planner. The executor is advisory: it re-checks the queue head, slots, the parked slot and LoRA compatibility before every admission, and the next tick re-plans from the real state. Decode and prefill run as two back-to-back forwards in one tick, not as one fused forward. ADR 0014 records the rule that would reopen fusion, and that rule needs B200 measurements.

On GB10 the unset branch is token-identical to `main@517ede2d7` in every parity arm. With the budget set, greedy outputs match `main` except where a smaller chunk changes prefill reduction order, which reproduces on `main` with the same chunk. The serving numbers in section 3.4 come from a shared GB10 host and are indicative only. Nothing in this report is a B200 measurement.

## 1. Problem

mlxcel alternated decode and prefill ticks. ADR 0005 found that a chunked prefill parked next to a live decode batch yielded every tick, and #1011 bounded that wait with `--prefill-grant-interval` (one granted chunk per 16 contended decode ticks by default). Two limits remained:

- **A grant tick stops decode** for a whole chunk forward.
- **A parked prompt blocks admission.** The scheduler holds the parked prompt in a single slot, and the chunked branch of `decide_tick` returns above the admission branch, so while one prompt is mid-prefill no other request is admitted. ADR 0005 already noted that a policy that mixes every tick also has to let admission proceed past a parked prefill.

There was also no option that corresponds to vLLM's `max_num_batched_tokens`. An operator porting a vLLM configuration found `--prefill-chunk-size`, `--max-batch-prefill`, `--max-batch-prefill-tokens` and `--prefill-grant-interval`, none of which is a per-step budget.

## 2. Design

### 2.1 The flag and when it engages

`mlxcel serve` and `mlxcel-server` both accept the flag and the env var. It reaches the scheduler through `ServerConfig`, `model_provider`, `WorkerSchedulerConfig` and `with_max_num_batched_tokens`, and it shows in runtime settings (read-only in the WebUI). llama-server has no equivalent, and its `-b/--batch-size` already maps to `--prefill-chunk-size`, so there is no alias.

Startup checks (`resolve_max_num_batched_tokens` in `src/server/cli_input.rs`):

- `0` is an error.
- A value above `--ctx-size` times `--parallel` is an error when `--ctx-size` is explicit. With `--ctx-size 0` (the model's own length) the bound is not checked.
- A budget below `--parallel` is warned about, not refused. Such a step is decode only.
- `--prefill-grant-interval` and `MLXCEL_MIXED_STEP` are ignored under a budget, and startup warns when either is set with it.

The budget does not engage, with a one-time warning (`warn_budget_inactive_once`), when the batch is one sequence wide (`--parallel 1`, `--no-cont-batching`), when speculative decoding is configured, or when the request-memory admission policy is active. Speculative bursts own their own prefill and decode, which keeps the existing rule that speculative rounds and mixed steps exclude each other. The request-memory branch is unreachable today, because that policy requires a one-wide batch, which the first check catches. It is kept so a later policy change cannot silently mix the two.

### 2.2 The planner

`plan_budgeted_step(&BudgetState) -> BudgetedStep` in `src/server/batch/tick_policy.rs` is pure:

1. Every decoding row is scheduled and costs one token.
2. The remaining `N - decode_rows` tokens go first to the parked prefill, then to queued prompts in dequeue order (priority lane first, FIFO within a lane). Each prompt takes `min(remaining prompt, remaining budget, --prefill-chunk-size)`.
3. At most `--max-batch-prefill` prompts take prefill tokens in one step, the parked one included, and a prompt is admitted only while a batch slot is free. The parked prompt's slot is reserved.
4. The first prompt the step cannot finish ends the plan. At most one prompt is ever mid-prefill (the scheduler has one parked slot), and FIFO order holds.
5. An unsplittable prompt (pre-merged VLM embeddings, images or audio, a model without chunked prefill) is admitted whole when it fits, or when it is the step's first prefill, so a prompt longer than `N` still makes progress.
6. Only the uncached suffix of a prompt-cache hit is charged. A whole-prompt hit still forwards one token (#1760).

`decide_scheduler_tick(state, None)` returns exactly `decide_tick(state)`. `budget_unset_reproduces_decide_tick_over_the_full_state_space` sweeps every boolean `TickState` on both sides of the grant threshold to pin that.

The per-prompt ceiling is the idle chunk (`--prefill-chunk-size`, default 2048), not the 512-token contended chunk. The contended chunk existed to protect decode latency under alternation. Under a budget, `N` is the knob that bounds how much prefill shares a step with decode.

### 2.3 The executor

`src/server/batch/scheduler/budgeted_step.rs` runs one `BatchSchedulerAction::BudgetedStep` per tick:

1. **Decode** over every active row, against the id set captured at planning time (the replayed CUDA decode graph from #3668 where it applies). A prompt admitted later in the tick joins the batch on the next tick. A step with prefill pieces discards the prebuilt lookahead first (#632 invalidation), and a decode-only step keeps the lookahead pipeline.
2. **Continuation** of the parked prefill, but only if the parked prompt and cursor are the ones the plan saw. The piece size is pinned through a scoped `prefill_chunk_override` that is restored on every path, and `prefill_chunk_for_tick` returns it while set.
3. **Admissions.** Each one re-checks that the queue head is the planned sequence, that a slot and the parked slot are free, and that the head's LoRA snapshot matches the batch. The step stops at the first mismatch or paged-KV deferral. Two or more consecutive prompts that the plan finishes whole go through one cold-cohort batched prefill (`execute_batched_prefill_rows`, capped at that count). A prompt the plan leaves partial starts its chunked prefill and parks.

### 2.4 The unset path and `admit_queue_head`

The admission core of `execute_prefill` (dequeue, cancel and memory gates, the paged block-budget gate, the speculative burst, the planned prefill) moved into `admit_queue_head`, which returns `HeadAdmission::{Empty, Started, Dropped, Deferred}` instead of running a decode step on a deferral. The classic `execute_prefill` wraps it and still runs the #1982 decode step when the head is deferred, so a deferral cannot spin without freeing blocks. The budgeted executor calls `admit_queue_head` directly and stops on `Deferred`, because its decode step already ran.

With the flag unset, `budget_state()` returns `None` before allocating anything, and the tick is `decide_tick`.

### 2.5 A parked prefill under tight paged KV

The plan is made before the decode step takes its blocks, so a planned continuation may no longer fit. The first version halved the piece and, when nothing fit, skipped it until the batch drained. The review follow-up (014767efc, tightened in cd1495cda) changed `fit_continuation_to_kv` to:

1. Run `reclaim_chunk_blocks_without_preemption`: release spare decode pad rows and evict cold prompt-cache prefixes, never preempt and never drop a queued request's adopted prefix.
2. Halve the piece until it fits the free blocks.
3. When not even one token fits, run a piece no longer than the contended chunk through the classic continuation reservation (`reserve_prefill_chunk_blocks`), which reclaims, preempts or fails as the alternation tick does. A parked prompt therefore never waits for the whole batch to drain.

While a budget is engaged, the parked prefill's reservation is sized by the planner's ceiling (`prefill_chunk_policy.alone`) instead of the contended chunk.

### 2.6 Metrics

`/metrics` gains `mlxcel_batch_budgeted_steps_total` (zero unless the budget is set, so it proves dispatch), `mlxcel_batch_budgeted_mixed_steps_total` (steps that decoded and also forwarded prefill) and `mlxcel_batch_budgeted_prefill_tokens_total`. Since cd1495cda the token counter records what ran rather than what was planned. Before that, the tight-KV parity arm reported 167 mixed steps and 41344 tokens, against 17 and 8145 that actually ran. The budgeted arm also no longer publishes metrics twice per tick.

### 2.7 The fused forward: ADR 0014's rule

ADR 0005 rejected fusing decode and prefill on the MLX path from Apple Silicon numbers. The share a fused forward can recover, per admitted chunk of `C` tokens, is

```
saving = D_lin / (C / P + D)
```

with `D` the decode step at the measured concurrency, `D_lin` its non-attention share, and `P` the prefill throughput at chunk `C`. On an M1 Ultra that was under 7%. A B200 after #3668 is the "prefill fast relative to decode" backend ADR 0005 named as the reopening condition. ADR 0014 sets the rule: on the B200 with `nvidia/Gemma-4-31B-IT-NVFP4` at c=32, measure `D`, `D_lin` (nsys on the replayed decode graph) and `P` at `C` in {256, 512, 1024}. A `saving` of 15% or more opens a follow-up issue for a fused ragged decode+prefill forward for Gemma 4 on CUDA. Otherwise the rejection is recorded in the ADR with the B200 numbers. The PR implements neither outcome.

## 3. Validation (GB10, sm_121, shared host)

All figures here are from the PR body. They were not re-run for this report.

### 3.1 Tests

`test-fast` profile, `--features cuda`, `--test-threads=1`:

- `tick_budget` 13 passed. The tests cover the unset path over the full state space, the shipped default being unset on every backend, decode rows always scheduled, a split across a parked prefill and two queued prompts, admission while parked, a budget below the decode rows, multi-step chunking, uncached-suffix charging, unsplittable prompts, slot and sequence caps, closed admission, the chunk ceiling, and swept invariants.
- Same binary: `tick_policy` 32, `cli_input` 173, `runtime_settings` 14, `routes::metrics` 7, `structure_tests` 2, `batch::queue` 24, `batch::observability` 19, `serve_tests` 15, all passed. `batch::scheduler` 349 passed, 37 ignored.
- Scoped clippy with `-D warnings`, `cargo fmt --all --check` and the contract targets (`verify-env-var-docs`, `verify-report-layout`, `verify-webui-contract` and seven more) pass.

### 3.2 Real-model scheduler test

The `#[ignore]` test `scheduler_budget` on llama-3.2-1b-instruct-4bit with budget 96: a long prompt arriving while two rows decode was forwarded as pieces of 94, 94, 42 and 8 tokens (96 minus two decode rows), 30 budgeted steps ran with 3 of them mixed, and all four requests completed token-identical to the classic run.

### 3.3 Greedy parity on the server

Temperature 0, `ignore_eos`, six requests including two of about 1150 tokens, sequential and staggered arrival, against `main@517ede2d7`:

| Model / arm | Parity | Budget counters |
|---|---|---|
| llama-1b, branch unset | 6/6, both modes | 0 budgeted steps |
| llama-1b, N=4096 / N=256 | 6/6, both modes | 621 / 628 steps, 5 mixed |
| llama-1b `--no-prompt-cache`, N=256 / N=4096 | 6/6, both modes | 12 / 5 mixed |
| llama-1b, tight `--kv-cache-budget` (624 blocks), N=256 | 6/6, both modes | final build: 687 steps, 17 mixed, 35 chunks, 8145 prefill tokens, no errors |
| gemma-4-e2b-it-4bit, branch unset | 6/6, both modes | 0 |
| gemma-4-e2b, N=4096 | 6/6 sequential; staggered 5/6 once, 6/6 on repeat | 506 steps |
| gemma-4-e2b, N=256 | identical to `main` run with `--prefill-chunk-size 256`, 6/6 both modes | 512 steps |

The final build was re-run on the tight-KV N=256, llama N=4096 and both unset arms, all 6/6 in both modes. The e2b N=256 difference from `main`'s default is the chunk size changing prefill reduction order, and it reproduces exactly on `main` with a 256 chunk. The one staggered e2b N=4096 difference did not recur and depends on arrival timing. It was not investigated further. The parity gate is the unset branch, which matches `main` everywhere.

### 3.4 Indicative serving numbers (not a decision input)

These numbers are indicative only. The host was shared (load average 5.8 to 8.4, 92 to 107 GB available), each arm ran two interleaved rounds, the model is llama-3.2-1b rather than the Gemma 4 31B target, the figures are serving metrics rather than nsys traces, and the table was taken on the build before the review fixes. Those fixes touch only the tight-KV continuation path and the counters, and the bench never ran under KV pressure.

llama-3.2-1b-instruct-4bit, `--parallel 32 --ctx-size 65536`, `scripts/bench/serving_compare.py` 512x128:

| c | arm | mean TTFT ms (r1 / r2) | mean TPOT ms | output tok/s |
|---|---|---|---|---|
| 1 | main | 47.6 / 48.1 | 5.92 / 5.78 | 159.4 / 163.0 |
| 1 | N=4096 | 47.6 / 46.6 | 5.82 / 5.76 | 162.0 / 163.8 |
| 8 | main | 312.4 / 299.0 | 13.36 / 13.01 | 508.6 / 523.7 |
| 8 | N=4096 | 283.7 / 292.6 | 12.94 / 13.14 | 524.7 / 518.1 |
| 32 | main | 970.1 / 961.0 | 51.47 / 51.79 | 545.0 / 539.4 |
| 32 | N=4096 | 623.8 / 638.8 | 54.77 / 56.30 | 529.2 / 515.1 |

At c=32 the budget cuts mean TTFT by about 35% and costs about 7.5% TPOT and 4% output throughput. More prompts reach decode sooner, so each step decodes a fuller batch and also carries prefill. At c=1 and c=8 the arms are within run-to-run spread. ADR 0014 derives two indicative terms from the same runs, `D` of about 52 ms at c=32 and `P` of about 10,700 tokens/s at C=512 (the latter includes HTTP and tokenization overhead). `D_lin`, and so `saving`, were not measured.

## 4. Deviations from the issue

- The ADR is numbered 0014, because 0011 to 0013 already exist on `main`.
- Decode and prefill are back-to-back forwards in one tick, not one fused forward. ADR 0014 records the rule that would reopen this.
- The per-prompt ceiling is the idle chunk size, not the contended 512.
- The budget is disengaged, with a warning, under speculative decoding, the request-memory policy and `--parallel 1`.
- KV shortening happens in the executor, not the planner, because only the executor sees the blocks after the decode step.
- The plan stops at the first prompt it cannot finish, so at most one prompt is parked. A head prompt longer than the chunk ceiling can leave some budget unused in its step.
- A budget below `--parallel` is warned about, not refused.

## 5. Open items

### 5.1 Review follow-ups

The PR has no GitHub review comments. The review round is recorded in the PR body and in commits 014767efc and cd1495cda. Applied:

- A parked continuation no longer stalls under tight KV (section 2.5).
- The parked reservation is sized by the planner's ceiling.
- The counters record what ran.
- Warnings about a budget below `--parallel` and a superseded `MLXCEL_MIXED_STEP` moved to the startup notices.
- `docs/CONTINUOUS_BATCHING.md` states what `N` bounds and what it does not.
- The queue snapshot is bounded by free slots.
- The duplicate `publish_metrics` call is removed.
- Code comments cite ADR 0014.

Left as LOW follow-ups:

- The KV fit check counts unpadded positions and ignores tile padding. The continuation reservation covers the extra block.
- The inactive-budget warning fires once per process, not per engine.
- There is no startup notice for `--no-batch` combined with the flag.
- The `--ctx-size` times `--parallel` upper bound is loose.

### 5.2 Known limits

- **`N` bounds planned tokens, not forwarded tokens.** A piece that ends on a prompt-cache snapshot boundary runs together with the next piece, padded chunks forward their pad positions, a batched prefill pads rows to the longest one, and an unsplittable prompt runs whole.
- **One parked slot.** The planner cannot spend the budget on several long prompts at once.
- **TPOT cost at high concurrency.** The indicative c=32 TPOT rose about 7.5%. Whether a fused forward recovers it is the B200 question.
- **No CUDA default.** The flag is unset everywhere until the B200 sweep.

### 5.3 Docs against code

These differences were found while writing this report and are not fixed in the PR:

- **What the token counter counts.** ADR 0014 (Execution, `/metrics` paragraph) still says `mlxcel_batch_budgeted_prefill_tokens_total` counts "prefill tokens planned". The code, the `/metrics` help text and `docs/CONTINUOUS_BATCHING.md` say tokens that ran, which matches cd1495cda.
- **How exact "ran" is.** A finished continuation is measured from the cursor, but a started admission adds its planned length and a batched cohort adds the planned lengths of the rows it took. The counter is therefore the prompt-token length of the pieces that ran. It is not a measured forward count, and it excludes pads and snapshot-boundary merges.
- **The tight-KV sequence in ADR 0014.** Execution step 2 describes the pre-review behavior: halve until the piece fits, and run the classic continuation only when nothing fits and no row is decoding. The code now reclaims without preemption first, then halves, then runs a contended-size piece through the continuation reservation whether or not rows are decoding.
- **The upper bound.** The `--ctx-size` times `--parallel` error applies only when `--ctx-size` is explicit (`ctx_size > 0`). ADR 0014 says so. The PR body and `docs/CONTINUOUS_BATCHING.md` state the error without that condition.
- **Host load.** ADR 0014 gives the GB10 load average as 6 to 9. The PR body gives 5.8 to 8.4 for the same runs.

### 5.4 Deferred to the B200 follow-up (epic #3671)

- Measuring `D`, `D_lin`, `P` and `saving` on the B200 with Gemma 4 31B NVFP4 at c=32 (nsys on the replayed decode graph, `P` at `C` in {256, 512, 1024}), and applying ADR 0014's 15% rule for a fused ragged forward.
- The CUDA default sweep: `N` in {2048, 4096, 8192} at c=8 and c=32 with 512x128 and 8192x128 prompts. The smallest `N` whose c=32 mean TTFT is within 10% of the best becomes the default, if its c=32 TPOT is within 10% of the budget-off TPOT. Until then the default stays unset.
- The vLLM 290 ms TTFT reference comparison.
- The 8192x128 long-prompt TPOT cell.
- The c=32 TTFT and TPOT improvement criterion from the issue.

No B200 measurement backs anything in this report.

## 6. Learning points

- **Keep the default path the old function, and prove it.** Routing the unset case through `decide_scheduler_tick(state, None) == decide_tick(state)` and sweeping the whole boolean state space turns "Metal unchanged" from a claim into a test.
- **A plan made before the decode step is a forecast.** The decode step takes KV blocks and can finish or drop rows, so the executor re-checks every admission and fits the continuation to the blocks free at that moment. The next tick re-plans from the real state rather than carrying a stale plan.
- **Fallbacks need a progress guarantee.** The first tight-KV fallback skipped a piece that did not fit, which could park a prompt until the batch drained. The fix orders the options from cheapest to most disruptive (non-preempting reclaim, a shorter piece, a contended-size piece through the preempting reservation), and the last one always runs.
- **Count what ran, not what was planned.** Counting planned tokens overstated the tight-KV arm about fivefold (41344 against 8145 tokens). A counter that is meant to attribute a run has to be fed from the executor.
- **Parity differences need a control before they count.** The e2b N=256 difference reproduced exactly on `main` with the same chunk size, which attributed it to reduction order rather than to the budget.
