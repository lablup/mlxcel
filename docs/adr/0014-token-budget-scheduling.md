# ADR 0014: Per-step token budget scheduling

**Status:** Accepted (2026-12-03), issue #3670, epic #3671. Amends [ADR 0005](0005-mixed-prefill-decode-step-execution.md). The fused-forward decision below is open until the B200 follow-up measures it.

**Decision in one line:** add `--max-num-batched-tokens N`, a vLLM-style per-step token budget that decodes every running row and spends the rest of the budget on chunked prefill and admission in the same tick, unset by default on every backend; keep the decode and prefill forwards back to back rather than fused, and decide the fused ragged forward from B200 measurements with the rule below.

## Context

vLLM and SGLang plan each step against `max_num_batched_tokens`: every running sequence contributes one decode token, and the remaining budget goes to chunked prefill of waiting prompts in the same step. Time to first token under load then never waits for the decode batch to drain, and decode never stops for a whole prefill forward.

mlxcel alternated instead. [ADR 0005](0005-mixed-prefill-decode-step-execution.md) found that a chunked prefill parked next to a live decode batch yielded every tick, and issue #1011 bounded that wait with `--prefill-grant-interval` (one granted chunk per 16 contended decode ticks by default). Two limits remained. A grant tick stops decode for a whole chunk forward, and while one prompt is parked no other request is admitted at all, because the scheduler holds the parked prompt in a single slot and the chunked branch of `decide_tick` returns above the admission branch. ADR 0005 recorded the corollary: a policy that mixes every tick also has to let admission proceed past a parked prefill.

There was also no single option corresponding to vLLM's. An operator porting a vLLM configuration found `--prefill-chunk-size`, `--max-batch-prefill`, `--max-batch-prefill-tokens` and `--prefill-grant-interval`, none of which is a per-step budget.

## Decision

### The flag

`--max-num-batched-tokens N` (env `MLXCEL_MAX_NUM_BATCHED_TOKENS`, the flag wins). llama-server has no equivalent; its `-b/--batch-size` already maps to `--prefill-chunk-size`, so there is no alias. `0`, and a value above `--ctx-size` times `--parallel` when the context size is explicit, are startup errors. With the model-default context, the worker warns once if the budget exceeds the model context window times `--parallel`. A budget below `--parallel` remains valid with a warning because steps with more decoding rows than the budget can run decode only until rows finish. Setting it together with `--prefill-grant-interval` (or `MLXCEL_PREFILL_GRANT_INTERVAL`) logs a startup warning, because the grant has nothing left to space out.

Unset is the default on every backend and reproduces `decide_tick` byte for byte: the dispatcher `decide_scheduler_tick(state, None)` is `decide_tick(state)`, pinned over the full boolean `TickState` space and both sides of the grant threshold by `tick_budget_tests::budget_unset_reproduces_decide_tick_over_the_full_state_space`. Metal keeps it unset by design. The CUDA default is left unset until the B200 sweep below picks one.

The budget does not engage, with a one-time warning, when the batch is one sequence wide (`--parallel 1`, `--no-cont-batching`), when speculative decoding is configured (the speculative burst and slice own their own prefill and decode; this keeps the existing rule that speculative rounds and mixed steps exclude each other), or when the request-memory admission policy is active (it admits one request at a time against a quiet batch).

### The planner

`plan_budgeted_step(&BudgetState) -> BudgetedStep` in `src/server/batch/tick_policy.rs` is pure, like `decide_tick`, so the tests run the shipped planner:

1. Every decoding row is scheduled and costs one token.
2. The remaining `N - decode_rows` tokens go first to the parked chunked prefill and then to queued prompts in dequeue order (priority lane, FIFO within a lane). Each prompt takes `min(remaining prompt, remaining budget, --prefill-chunk-size)` tokens.
3. At most `--max-batch-prefill` prompts take prefill tokens in one step, the parked one included, and a prompt is admitted only while a batch slot is free (the parked prompt's slot is reserved).
4. The first prompt the step cannot finish ends the plan. This keeps at most one prompt mid-prefill across steps, which is the scheduler's single parked slot, and it keeps FIFO order. A prompt that does not fit the budget left but fits a step of its own is not started behind other prefill work; it waits for the next step and runs whole there (amended by issue #4390, where the pieces cost two extra forwards per step).
5. A prompt that cannot be split (pre-merged VLM embeddings, a model without chunked prefill) is admitted whole when it fits the budget left, or when it is the first prefill of the step, so a prompt longer than `N` still makes progress.
6. When `N <= decode_rows` the step is decode only, and startup logs that the budget is below `--parallel`.

Only the uncached suffix of a prompt-cache hit counts against the budget (the candidate starts at the adopted prefix), and image or audio placeholder tokens count like any other token.

The per-prompt ceiling is the idle `--prefill-chunk-size` (2048 by default), not the 512-token contended chunk. The contended chunk existed to protect live decode latency under tick alternation; under a budget, `N` is the knob that bounds how much prefill shares a step with decode, and the paged admission watermark (`--kv-admission-watermark`) is a fraction of the block budget, not a function of the chunk size.

### Execution

A budgeted step runs in `src/server/batch/scheduler/budgeted_step.rs`, as one run-loop arm (`BatchSchedulerAction::BudgetedStep`):

1. The decode step over every active row (the replayed CUDA graph for its bucket where #3668 applies).
2. The parked prefill's continuation checks the planned piece's padded writes against the paged KV blocks left after decode. If it needs more blocks, the scheduler first reclaims spare decode pad rows and cold prompt-cache prefixes without preemption, then repeatedly halves the piece until it fits. If no candidate fits, it runs a piece capped at the contended chunk size through the continuation's own reservation, which can preempt rows.
3. The planned admissions. Two or more consecutive prompts the plan finishes whole go through the existing cold-cohort batched prefill, capped at that count; a prompt the plan leaves partial starts its chunked prefill and parks. Each admission re-checks that the queue head is the planned sequence, that a slot and the parked slot are free, and that the head's LoRA snapshot matches the batch, and the step stops at the first mismatch or paged-KV deferral. The next tick re-plans from the real state.

The admission core of `execute_prefill` moved into `admit_queue_head`, which reports what it did instead of running a decode step on a deferral; the classic path keeps that decode fallback in its wrapper, so the unset path is unchanged.

`/metrics` reports `mlxcel_batch_budgeted_steps_total` (zero unless the budget is engaged) and `mlxcel_batch_budgeted_mixed_steps_total` (steps that decoded and prefilled in the same tick). The `mlxcel_batch_budgeted_prefill_tokens_total` counter credits prompt tokens from executed pieces and excludes tile padding. An admission contributes its planned length and a continuation that finishes contributes its fitted length. Any extra work at a snapshot boundary is outside those lengths. A continuation that stays parked contributes its actual cursor advance.

### The fused ragged forward: ADR 0005 revisited

The decode and prefill portions of a budgeted step are separate forwards. ADR 0005 rejected fusing them on the MLX path from Apple Silicon numbers: the work a fused forward can recover is the decode step's non-attention share, so per admitted chunk of `C` tokens

```
saving = D_lin / (C / P + D)
```

where `D` is the decode step at the measured concurrency, `D_lin` its non-attention (linear layer) share, `P` the prefill throughput in tokens per second at chunk `C`, and the denominator the wall clock of one unfused budgeted step. On an M1 Ultra (`D` 58 ms, a 512-token chunk 775 ms) that was under 7% of an admission window. ADR 0005's "What reopens this" named a backend whose prefill is fast relative to its decode step, which a B200 after the decode-graph work (#3668) is.

**Decision rule.** Measure on the B200 with `nvidia/Gemma-4-31B-IT-NVFP4` at c=32: `D`, `D_lin` from an nsys trace of the replayed decode graph, and `P` at `C` in {256, 512, 1024}. If `saving` is at least 15% at c=32 with the chosen budget, open a follow-up issue for a fused ragged decode+prefill forward for Gemma 4 on CUDA and link it here; otherwise record the rejection here with the B200 numbers. This ADR does not implement the fused forward either way.

**Status of the measurement.** The B200 is not available on the development host, so the rule is evaluated in the B200 follow-up issue of epic #3671. GB10 values are not a substitute: the GB10 decode step is launch-bound and bimodal (ADR 0005's appendix and the #755 lessons), and the host is shared.

**GB10 indicative values (not the decision input).** Measured on one GB10 (sm_121, shared host, indicative load average about 6 to 9) with `llama-3.2-1b-instruct-4bit`, `--parallel 32`, `scripts/bench/serving_compare.py` at 512x128, two interleaved rounds per arm. They come from serving metrics, not from nsys, so `D_lin` and therefore `saving` are not measured here:

| Term | GB10 value | Source |
|---|---|---|
| `D` (c=32) | about 52 ms | mean TPOT at c=32 with the budget unset (51.5 and 51.8 ms), which includes the interleaved admission ticks |
| `P` (C=512) | about 10,700 tokens/s | 512 tokens over the c=1 mean TTFT (47.6 and 48.1 ms), which includes HTTP and tokenization overhead |
| `D_lin`, `saving` | not measured | needs an nsys trace of the replayed decode graph; B200 follow-up |

The same runs give the indicative effect of `--max-num-batched-tokens 4096` at c=32: mean TTFT 966 to 631 ms (about -35%, both rounds), mean TPOT 51.6 to 55.5 ms (about +7.5%), output throughput about -4%. More prompts reach decode sooner, so each step decodes a fuller batch and carries prefill. Whether a fused forward recovers that TPOT is exactly what the B200 `saving` decides.

### The CUDA default

The issue's sweep picks the CUDA default: `N` in {2048, 4096, 8192} at c=8 and c=32 with 512x128 and 8192x128 prompts; the smallest `N` whose mean TTFT at c=32 is within 10% of the best measured becomes the default, provided its c=32 TPOT is within 10% of the budget-off TPOT; otherwise the default stays unset with the reason recorded here. That sweep needs B200 timings, so it moves to the same follow-up, and until then the flag is unset on CUDA as on every other backend.

## Consequences

- With the budget set, a queued prompt is admitted in the same tick as the decode step even while another prompt is mid-prefill, and every tick decodes every running row. `--prefill-grant-interval` stops applying.
- With the budget unset, nothing changes: the tick policy, its tests, and the run loop's existing arms are as before.
- The parked slot stays single. A budget that would leave two prompts mid-prefill instead ends the plan at the first unfinished prompt, which can leave some budget unused in a step whose head prompt is longer than the chunk ceiling.
- The scheduler can now express the vLLM configuration directly: the option mapping table lives in [`docs/CONTINUOUS_BATCHING.md`](../CONTINUOUS_BATCHING.md#mapping-from-vllm-and-sglang-options).

## What reopens this

- The B200 measurement above: a `saving` of 15% or more opens the fused-forward issue; the sweep sets the CUDA default.
- A scheduler that can hold more than one prompt mid-prefill, which would let the planner spend the budget on several long prompts at once.
