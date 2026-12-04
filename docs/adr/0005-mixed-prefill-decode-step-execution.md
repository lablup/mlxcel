# ADR 0005: Mixed prefill/decode step execution

**Status:** Accepted (2026-08-03), issue #908, final sub-issue of epic #909. Amended by [ADR 0014](0014-token-budget-scheduling.md) (issue #3670): `--max-num-batched-tokens` adds an opt-in per-step token budget that decodes and prefills in every tick and admits past a parked prefill; the fused ragged forward is re-evaluated there with B200 measurements.

**Decision in one line:** reject model-level ragged mixing and kernel-level mixing on the MLX path; keep tick alternation; fix the chunked-prefill starvation this spike found, which is the real defect behind the symptom issue #908 set out to solve.

## Context

Issue #908 opens with a premise: mlxcel's scheduler alternates prefill and decode by tick, so "while a prefill chunk runs, every decoding stream waits a full model forward, which shows up as inter-token latency (ITL) spikes on admission". The proposed remedy is to stop alternating and start mixing, at one of two maturity levels: a ragged forward that concatenates the decode batch with one prefill chunk, or a single-launch kernel that serves both from one work queue.

The premise is wrong, and it is wrong in the direction that removes the motivation. `decide_action` does not alternate. Reading the branch that fires while a long prompt is mid-prefill (`src/server/batch/scheduler.rs`, now `src/server/batch/tick_policy.rs::decide_tick`):

```rust
// A chunked prefill is parked mid-prompt.
if state.chunked_prefill_in_progress {
    if !state.active_is_empty {
        return TickChoice::Decode;
    }
    return TickChoice::Prefill;
}
```

The policy is a pure function of scheduler state, and running a decode changes none of the state it reads. So when a chunked prefill is parked and any sequence is decoding, the tick resolves to `Decode`, and the next tick resolves to `Decode` again, and so on until the last decoding sequence finishes. The parked prompt runs chunk 0 at admission and then makes no further progress. Decoding streams are never blocked by a chunked prefill. The chunked prefill is blocked by them.

That behaviour has been in place, asserted, and mislabelled for some time. `scheduler_tests.rs` carried a test named `chunked_prefill_interleaving_pattern` whose third assertion expects `Decode` where its own comment says "after decode, back to prefill continuation", annotated "(still interleaving because batch is non-empty)". The assertions were correct and the name was not, because the tests re-implemented the policy in a local helper instead of calling it: a mirrored policy is only as truthful as the copy, and this copy was kept in sync with the code while its naming stayed with the intent. Issue #908 landed exactly on that gap.

Two further facts bound the problem before any execution model is considered.

**The issue's scenario is unreachable under the shipped defaults.** The admission branch fires only when `!active_batch.is_full() && !prefill_queue.is_empty()`. `--parallel` defaults to 4 and sets the batch ceiling, so with 4 decode streams the batch is full, the admitted request stays in the queue, and no prefill runs during decode at all. Reproducing the scenario at all requires `--parallel` strictly greater than the stream count.

**Chunked prefill bounds the admission spike to one forward.** When a slot is free, admission runs exactly one prefill forward before decode reclaims every subsequent tick: one chunk of `--prefill-chunk-size` (512 by default when this was written; 2048 since ADR 0007), or one unchunked forward for a prompt below that threshold. The sustained window of alternating spikes the issue describes does not occur, because there is no sustained window.

One corollary belongs to the follow-up issue rather than to this decision, but it comes from the same structure and is worth recording: the chunked branch short-circuits above the admission branch, so while a prefill is parked, no further request can be admitted either, whatever the batch's occupancy. A parked long prompt therefore holds up the whole queue behind it, not just itself.

So the question this ADR has to answer is not the one it was asked. It is: given that the interleave does not exist today, is a fused ragged step the right thing to build once it does?

## Candidate execution models

**(a) Tick alternation, as designed.** One workload per tick, chunk size trading ITL against the admitted request's TTFT. Requires the starvation fix to actually alternate. No change to any family forward.

**(b) Ragged mixed forward at the model level.** Pack the decode batch's `q_len=1` rows and one prefill chunk's `q_len=N` rows into one tensor, run the linear layers over all rows at once, split at the attention boundary, recombine.

**(c) Kernel-level mixing.** One launch carries both workloads, decode executed as tiny-q prefill, CTAs claiming tiles from a shared atomic work counter.

### What (b) can recover, exactly

Within one transformer layer, the two workloads fuse very differently.

The projections (QKV, O) and the MLP (gate, up, down) are row-wise. Appending `B` decode rows to a `C`-row prefill chunk turns a `C`-row GEMM into a `(C+B)`-row GEMM, which at `C=512, B=4` is 0.8% more rows for the same weight read. Under alternation those same `B` rows pay a second full read of every weight in the model. This is the entire win.

Attention does not fuse at all. The prefill rows attend causally within the chunk plus their own past; each decode row attends to its own separate KV history. There is no single SDPA that serves both, so a mixed step runs the same attention calls the two separate steps ran, just inside one forward. Nothing is saved.

The recoverable fraction of an admission window is therefore

```
saving  =  D_lin / (C/P + D)
```

where `C` is the chunk size, `P` the prefill throughput at that chunk, `D` a decode step's wall time, and `D_lin` the part of `D` that is not attention. The denominator is one co-scheduled tick under (a) with the starvation fixed; the numerator is what (b) removes from it.

Grounding the terms in already-published in-tree measurements, not in a run made for this ADR: `docs/benchmark_results/versions/v0.4.0.md#longprompt-prefill-gb10` puts llama-3.1-8b-4bit at 3286 tok/s prefill at 512 tokens and 1666 tok/s averaged over 8192, so a 512-token chunk costs roughly 160 ms early in a prompt and 310 ms or more late in one, since the average hides an attention term that grows with position. A batched decode step on the same class of model is tens of milliseconds. Across those ranges `saving` spans roughly 3% at the pessimistic end to about 20% at the optimistic one, and the optimistic end pairs the fastest chunk with the slowest decode step, which is not a combination one machine produces. At the shipped 512-token chunk it sits toward the low end, and it falls further as the chunk grows, because `C/P` grows with `C` while `D_lin` does not.

That upper bound is worth taking seriously rather than rounding away, and it still does not carry the decision. A 20% saving would apply only to admission windows, which are a small fraction of serving wall time; `--prefill-chunk-size` reaches the same frontier from the other direction for free; and this epic has now watched op-level wins shrink on contact with their call sites more than once (#899 measured 2.78x fused and 1.15x end to end). A bound of that size does not justify a per-family ragged execution path. It does justify measuring both terms rather than asserting them, which is what the harness below does.

The same formula explains where (b) would be worth something: small chunks. At `C=128` the denominator shrinks about fourfold while `D_lin` is unchanged, so the saving rises correspondingly. But that regime is reachable today by setting `--prefill-chunk-size 128`, which costs one flag and no code, and which moves the ITL/TTFT frontier over a far wider range than (b) can. `--prefill-chunk-size` is the first-order lever. A ragged forward is a second-order correction on top of it.

### What (b) and (c) would cost

The tree has no mechanism for a genuinely ragged batch, and the places that look like one are not. `plan_prefill_cohorts` pads every cohort member to the window's longest prompt. Gemma 4's batched MTP path, whose helper is named for ragged shapes, left-pads every row to `max_prompt_len`. `create_padded_prefill_mask` and `create_causal_mask_with_window_and_left_padding` both take a single `size`/`padded_len` for the whole batch axis. Every production caller of `BatchedAttentionMetadata` builds it through `uniform_kv_caches`, which forces one shared query length even though the struct can carry per-row lengths. The one true variable-length pattern in the tree, `cu_seqlens` segment loops, lives only in the vision towers, where attention is non-causal, has no KV cache, and needs no RoPE offset, so it solves a structurally easier problem.

Building (b) therefore means: a packed `[1, N]` layout, per-token rather than per-row RoPE positions, a new segment-loop attention entry point, and logits extraction that picks different rows for the decode segments and the prefill segment. Per family. Llama 3 alone is a prototype; feature parity is every family.

**Graph-cache churn is a real second cost, not a footnote.** MLX keys its compiled-graph and kernel-selection caches on shapes. Today the decode path sees one shape per active batch size (`[B, 1]`, `B` in 1 to `--parallel`) and the chunked prefill path sees the chunk size plus one terminal remainder, so the working set is a handful of shapes that stay resident. A packed mixed step has row count `B + C`, which varies with the decode batch *and* the terminal chunk's length, so the product of both axes churns through the cache. The effect is worst exactly where mixing is supposed to help, because the decode batch changes as sequences complete during the very window a long prefill occupies. Padding the packed length to a tile boundary would bound the shape set, at the cost of wasted rows in the GEMM the whole design exists to make efficient. That trade is unresolved and would have to be measured, which is more work before (b) could even be evaluated.

(c) inherits all of that and adds a fused kernel. Two adjacent measurements say what to expect from that. ADR 0001's Phase 6 built the fused paged-attention kernel and found it lost to gather-then-SDPA at long context on Apple Silicon, because MLX folds the gather into a tuned SDPA and unified memory removes the host copy a discrete-GPU design is avoiding. Issue #899's fused decode measured 2.78x at op level and 1.15x end to end. Nothing about (c) suggests it would escape that pattern, and its ceiling is still the `saving` formula above, since a kernel cannot recover work that is not there.

## Decision

**Reject (b) and (c). Adopt (a).**

The symptom issue #908 names is real but misattributed: admission does perturb serving latency, and the perturbation worth fixing is the admitted request's unbounded time to first token, not the decoding streams' ITL. That is a scheduler-policy defect measured in a handful of lines, not an execution-model limitation. Fusing the forward addresses a cost that is bounded by the formula above at single-digit to low-teens percent of an admission window, in a regime that `--prefill-chunk-size` already reaches more cheaply, at the price of a per-family ragged execution path the tree has no precedent for.

A "defer" would be the wrong shape here. Defer implies a trigger that later evidence could fire, as ADR 0001 did for its fused kernel. There is no such trigger for (b): its ceiling is a structural property of which layers are row-wise, and no workload makes attention fusible across a prefill chunk and unrelated decode histories. What could reopen this is listed at the end, and it is a different design, not more of this one.

### What this issue ships

**The starvation is pinned, not silently fixed.** The policy moved to `src/server/batch/tick_policy.rs` as one pure `decide_tick` over a flattened `TickState`, called by both `BatchScheduler::decide_action` and the tests, so there is no copy left to drift. `chunked_prefill_starves_until_active_batch_drains` asserts the fixed point directly. The default policy is unchanged: `mixed_step_off_is_identical_to_the_pre_908_policy` compares `decide_tick` against a transcription of the pre-#908 policy over the complete 128-state space.

Fixing the starvation itself is deliberately not part of this issue. Changing which workload wins a contended tick changes the latency profile of every concurrent workload, it needs its own fairness policy (a grant counter, a starvation deadline, or a prefill-priority mode), and it needs its own measurement. This spike's job was to decide about mixed execution, and shipping a scheduler fairness change under that heading would bury it. It is split out; see "Consequences".

**The prototype is the scheduling half, on purpose.** `MLXCEL_MIXED_STEP=1` adds `BatchSchedulerAction::MixedStep`, a tick that decodes the active batch and then advances the parked chunk, so both workloads progress. It is not a fused ragged forward: the two forwards still run back to back.

That split is what makes the experiment decisive rather than expensive. Total benefit of a full mixed step decomposes as

```
benefit(ragged fused step)  =  benefit(tick co-schedule)  +  D_lin per chunk
```

The prototype measures the first term end to end on a real server. The second term is bounded by the formula above and is measurable from the same run. If the first term is where the value is, the fused forward was never the interesting part; if the first term is small, the second is smaller still, and (b) is dead without writing it. Either way the decision does not require a per-family ragged execution path to exist first, which is the trap this epic hit when op-level wins failed to survive contact with their call sites.

**One measurement confound was removed rather than tolerated.** `continue_chunked_prefill` cleared the MLX buffer cache on every chunk. That was harmless while it could only run with an empty batch, but on a mixed tick it would put an unconditional per-step clear on the decode hot path for the whole duration of a long prefill, inflating exactly the inter-token latency the Results table is supposed to read. The decode path deliberately clears on a cadence instead (256 tokens on Metal, off by default on CUDA, because a per-step clear churns the pool and defeats CUDA-graph reuse, ml-explore/mlx#2358). The clear is now suppressed on mixed ticks and left untouched everywhere else, so the prototype arm's ITL reflects scheduling rather than an allocator artifact.

**Default off, structurally.** With `MLXCEL_MIXED_STEP` unset, `MixedStep` is unreachable. The flag is read once at scheduler construction into a `bool` field, so the tick loop never touches the environment. It changes behaviour only in the `chunked_prefill_in_progress && !active_is_empty` branch, so the pure-decode control (no chunked prefill parked) and the pure-prefill control (empty batch) take a byte-identical path with the flag on. The "under 1% overhead when idle" bar in the issue is met structurally, not statistically; the harness confirms it rather than establishing it.

**Greedy token parity is structural, not measured.** The issue asks for greedy parity between the arms for both the decoding streams and the admitted request. The prototype changes only which tick a unit of work runs on. It calls the same `execute_decode_step` and the same `continue_chunked_prefill`, with the same arguments, against the same per-sequence KV caches; no forward signature, mask, RoPE offset, or sampling path differs between the arms. Decode and the chunk continuation also touch disjoint sequences, since a sequence being chunk-prefilled is owned by `chunked_prefill_seq` and is not in the active batch until `finish_prefill` admits it. The paged block pool may hand out different physical block ids under the interleaved allocation order, but block contents are per-sequence, so the values read back are identical. Block *availability* is a genuine behaviour change and is called out separately below. The lookahead pipeline is inert in both arms, because `lookahead_safe()` already returns false whenever a chunked prefill is parked, so decode is synchronous either way.

The honest caveat: this is an argument from the code, and this epic has repeatedly found that arguments from the code were wrong about what the code did. The harness run is what confirms it, and greedy parity across the two arms at `temperature 0` is worth checking on the first real run. What would break parity is a future change that lets the two workloads share a cache or a graph, which is precisely what (b) would have introduced.

**Two behaviour changes the prototype does introduce, neither of them a parity break.** First, paged block *availability*. Before #908 the chunk continuation only ran with an empty active batch, so a decode batch and a chunked prefill never grew pool blocks at the same time. Under `MixedStep` with the default `--kv-cache-budget auto` and paged decode they do, and `admit_paged_prefill` is a point-in-time check rather than a reservation. Exhaustion is graceful (block acquisition returns an error), so the effect is a higher request-failure rate under memory pressure, not a crash. It is compounded slightly by `finalize_completed()` running after the chunk, so sequences the decode half just finished have not yet released their KV when the chunk allocates. Second, the #734 head-of-line bound roughly doubles: `MixedStep` occupies the arbitration slot `Decode` used to, but a mixed tick is two forwards, so a pending speculative slice waits about twice as long between rounds while a chunked prefill is parked. Both belong to the fairness policy the follow-up issue owns.

**Speculative rounds and mixed steps exclude each other,** as the issue anticipated. `MixedStep` sits where `Decode` sat in the #734 alternation, so a pending speculative slice still outranks it and a yielded slice still falls through to it. `speculative_round_outranks_mixed_step` and `yielded_speculative_slice_falls_through_to_mixed_step` pin both directions. A speculative round never carries prefill work in this prototype.

## Measurement

Two harness changes exist because the scenario could not previously be expressed.

`scripts/bench_serving_concurrency.py` fires N identical requests simultaneously and reports per-request aggregates. It has no staggered admission and no per-token timestamps, so it can measure neither "a long prompt arrives while others decode" nor "ITL during the prefill window". `scripts/bench_mixed_step_admission.py` adds both: it starts `--streams` decode streams, waits `--settle-s`, admits one `--admit-prompt-tokens` request, and reports per-stream ITL p50/p95 split into a quiet window and an admission window, plus the admitted request's TTFT.

`mlxcel_batch_mixed_steps_total` on `/metrics` is the dispatch proof. It can only move when `MLXCEL_MIXED_STEP` is set and a tick advanced both workloads. The harness refuses to print a latency table when attribution fails, following `examples/sparse_paged_decode_bench.rs`:

- `/metrics` unavailable: no counter can attribute the run.
- Prefill-chunk counter flat: the admitted prompt never entered the chunked path, so there was no prefill-during-decode window at all. Usually `--parallel` was not above `--streams`, or the prompt fit in one unchunked forward.
- `--expect mixed` with a flat mixed-step counter: the run measured the default policy against itself. This is the failure mode #899 shipped.
- `--expect baseline` with a moving mixed-step counter: `MLXCEL_MIXED_STEP` leaked into the server's environment.

### Reproduce

Serve with a batch ceiling above the stream count, or the admitted request never leaves the queue:

```bash
# Baseline arm.
./target/release/mlxcel-server -m models/llama-3.1-8b-4bit \
    --parallel 8 --prefill-chunk-size 512 --metrics --port 8080
python3 scripts/bench_mixed_step_admission.py --expect baseline

# Prototype arm, same server flags.
MLXCEL_MIXED_STEP=1 ./target/release/mlxcel-server -m models/llama-3.1-8b-4bit \
    --parallel 8 --prefill-chunk-size 512 --metrics --port 8080
python3 scripts/bench_mixed_step_admission.py --expect mixed
```

Controls, both arms, confirming the flag is inert when no chunked prefill is parked:

```bash
# Pure decode: no admission, so MixedStep is never selected.
python3 scripts/bench_serving_concurrency.py --concurrency 4 --prompt-tokens 128 --max-tokens 256
# Pure prefill: empty batch, so the chunked branch continues as before.
python3 scripts/bench_serving_concurrency.py --concurrency 1 --prompt-tokens 8192 --max-tokens 8
```

Run under `caffeinate -i` and let the machine cool between arms; Apple Silicon down-clocks under sustained load and a hot machine inflates the later arm. Repeat each arm and report dispersion, not a single number.

### Results

M1 Ultra, `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`, `--parallel 8 --prefill-chunk-size 512`. Full table: `docs/benchmark_results/versions/v0.5.0.md#mixed-step-prototype-m1ultra-2026-08-03`.

**Cell 1, the starvation, is confirmed on hardware.** The machine was carrying load from unrelated work during the window available for this run, so the ITL harness above would have produced numbers that say more about the load than about the scheduler. The claim in cell 1 is about *progress*, not latency, so it was measured as a counter comparison instead, via `scripts/bench/starvation_probe.sh`: sample `mlxcel_batch_prefill_chunks_total` every 5 s while four decode streams run and one ~10k-token prompt is admitted. Whether a counter is pinned or advancing does not care how busy the machine is.

Baseline: the prefill sits at chunk 1 of 19 for 20 s while decode advances 138 → 394 steps, resumes only once decode drains to its ceiling, and completes at t=40 s. Prototype: chunks advance concurrently from the first sample and all 19 are done at t=20 s, with decode reaching the same 399 steps. `mlxcel_batch_mixed_steps_total` is 0 in the baseline arm and 18 in the prototype arm, so both arms are what they claim to be. The follow-up issue is therefore justified on measurement, not on code reading.

**Cell 2, the ITL price of interleaving, is now measured (issue #1011).** It was left open here because it is the fairness policy's tuning input and belongs to whichever policy ships; that policy shipped as `--prefill-grant-interval N`, which grants the parked prefill one tick after every `N` contended decode ticks. Full table, five intervals times three interleaved repeats: `docs/benchmark_results/versions/v0.5.0.md#prefill-fairness-m1ultra-2026-08-03`.

The result is a clean frontier rather than a single number, and it is predictable rather than empirical. One grant cycle is `N` decode ticks plus one chunk, so a `C`-chunk prompt takes `C * (N * D + P)` and the decoding streams' mean inter-token latency over the window is `D + P / N`. On a quiet M1 Ultra, `D` = 58 ms and `P` = 775 ms for a 512-token chunk, and the fit is within 4% at every interval measured. At the shipped default of 16 the admitted request's TTFT falls from 51 s (and unbounded, since the disabled arm's figure is just however long the batch takes to drain) to 23.8 s with a spread of 0.3 s across a 4x range of machine load, and the decoding streams pay 1.6 to 1.8x mean inter-token latency for the duration of the admission window only. Their p50 does not move at all.

Two things worth carrying forward. First, the p95 inflation is 11 to 16x at every interval below 19 and 1.0x at and above it, for the arithmetic reason that exactly one gap in `N + 1` carries a chunk: nothing improves at the larger interval, the same hiccups move from p95 to p99. The lever that shrinks a hiccup rather than relocating it is `--prefill-chunk-size`, which is the same conclusion this ADR reaches about `saving` from the other direction. Second, `P / D` = 13 on this hardware is a per-machine number, so a tick-counted interval grants a different share of wall clock elsewhere; that is the price of a policy that costs one comparison and can be tested without faking a clock.

Neither result moves the rejection of (b), and the contention pushes the same way the rejection does. `saving = D_lin / (C/P + D)`, and the loaded run puts `C/P` at roughly 830 ms per 512-token chunk against the 160-310 ms this ADR grounds the formula in. Contention inflates `C/P`, which shrinks `saving`. A quiet machine would land back at the 3-20% band already argued, and no lower `C/P` than the clean figure is available on this hardware.

The #1011 quiet-machine run settles that last point: `C/P` is 775 ms per 512-token chunk on an unloaded M1 Ultra, against a 58 ms decode step. `saving` is therefore `D_lin / 833 ms` with `D_lin` under 58 ms, so under 7% of an admission window even before subtracting attention from `D`. That is inside the band this ADR argued from published numbers, at the pessimistic end, and it is the figure a fused ragged forward would be competing for.

## Consequences

- **`decide_action` semantics are unchanged** with `MLXCEL_MIXED_STEP` unset, proven exhaustively rather than by inspection. Every existing scheduler unit test passes untouched.
- **The mirrored-policy pattern is gone** from the scheduler tests. This is the durable part of the change: the starvation was invisible for as long as it was because the tests asserted against a copy. `scheduler_tests.rs` helpers now delegate to `decide_tick`.
- **The starvation fix shipped as issue #1011**, and it is the grant counter this section named as the cheaper alternative: `--prefill-grant-interval N` / `MLXCEL_PREFILL_GRANT_INTERVAL`, default 16, `0` to restore the arbitration described above. `TickState` gained the counter and `decide_tick` returns its successor alongside the choice, so the single place that applies a decision cannot take one without the other. Cell 2 above records what the bound costs. Two details of this ADR were superseded rather than confirmed by it: the `mixed_tick` flag that suppressed `continue_chunked_prefill`'s per-chunk buffer-cache clear is now derived from the active batch instead of passed in, because the default policy also runs chunks next to a live decode batch and a caller that forgot the flag would put an allocator clear on the decode hot path; and the paged-block-availability change this section attributes to the prototype now applies by default, for the same reason. `finish_prefill` gained an explicit full-batch guard, because a chunked prefill can now complete against a non-empty batch and `ActiveBatch::add` consumes the sequence it cannot place.
- **The two tests this ADR names by their #908 form were re-aimed, not deleted, by #1011.** `chunked_prefill_starves_until_active_batch_drains` became `a_parked_chunked_prefill_is_never_starved_by_a_live_decode_batch`, with the old fixed point kept as `grant_interval_zero_restores_the_pre_1011_fixed_point` so the escape hatch's promise is pinned. `mixed_step_off_is_identical_to_the_pre_908_policy` lost its premise, since the default policy deliberately changed, and became `default_policy_differs_from_pre_908_only_where_the_grant_fires`: the same exhaustive comparison against the same transcription, now asserting soundness (every divergence is a fired grant) and completeness (every due grant fires) instead of equality. `grant_disabled_is_identical_to_the_pre_908_policy` keeps the original equality proof for `--prefill-grant-interval 0`.
- **No CUDA path was written.** The prototype is scheduler-level and backend-agnostic, so it needs none, and no GB10 hardware was available to validate one.
- **The prototype stays experimental.** It is not wired to a CLI flag and is not documented as an operator knob beyond the environment-variable reference, because the fairness question belongs to the follow-up issue.

## What reopens this

- **A serving workload where `D` is a large fraction of `C/P`.** Small models with heavy per-step overhead, or a backend whose prefill is fast relative to its decode step, push the `saving` formula up. It is a per-hardware, per-model question, and the harness above measures both terms directly, so the check is cheap.
- **Genuine varlen attention in MLX.** The rejection of (b) rests partly on the tree having no ragged mechanism and on attention not fusing across the two workloads. A fused variable-length attention primitive that serves a packed `[1, N]` batch with per-segment KV would remove the per-family cost, though not the ceiling.
- **A scheduler that needs to run prefill and decode concurrently for a different reason,** such as disaggregated serving collapsing back into one process. The packing work would then be paid for by that requirement, and mixing would be a free rider rather than the justification.

## References

- Issue #908, this spike. Epic #909. Issue #1011, the fairness policy that fills cell 2 and fixes the starvation.
- `docs/benchmark_results/versions/v0.5.0.md#prefill-fairness-m1ultra-2026-08-03`, the interval sweep behind cell 2.
- `src/server/batch/tick_policy.rs`, the extracted policy and the `MLXCEL_MIXED_STEP` gate.
- `src/server/batch/tick_policy_tests.rs`, the starvation pin and the exhaustive default-off parity proof.
- `scripts/bench_mixed_step_admission.py`, the admission-during-decode harness.
- `docs/CONTINUOUS_BATCHING.md`, scheduler flags and the chunked-prefill contract.
- `docs/benchmark_results/versions/v0.4.0.md#longprompt-prefill-gb10`, the compute-bound prefill throughput the `saving` formula is grounded in.
- ADR 0001, the precedent for a measured adopt/defer decision on an execution-path change, and the Apple-Silicon unified-memory reasoning that its Phase 6 outcome confirmed.
- `examples/sparse_paged_decode_bench.rs`, the `NOT COMPARABLE` guard pattern the harness follows.
