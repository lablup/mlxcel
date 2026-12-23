# Technical Report: PR #3695 - Host-built inputs removed from the CUDA decode step

**Date**: 2026-12-02
**Status**: Open draft (closes #3667, part of epic #3671)
**Languages**: Rust, C++ (bridge, a CUDA staging module and an allocator overlay change)
**Risk Level**: Medium. Every CUDA decode step now reads its small integer inputs from one persistent device buffer, and pooled steps run extra pad rows. Both are on by default on CUDA and have kill switches (`MLXCEL_STEP_INPUTS=0`, `MLXCEL_DECODE_PADDING=0`). Metal, ROCm and CPU are unchanged and cannot be switched on.

## Summary

On CUDA the scheduler's decode step no longer builds its per-step inputs as fresh host arrays. Token ids, RoPE offsets, paged page tables and plan arrays, KV write slots and token-bias rows are written into a pinned staging slot. One lazy upload node moves them into a device buffer whose address is fixed for the scheduler's life, and the kernels read typed views of that buffer. Pooled decode steps are also padded to bucket sizes from `decode_bucket_for`, the function #3668 will key its graph capture on. The CUDA allocator overlay counts the unified buffers it hands out, and `/metrics` exposes that count and the padded steps.

On GB10 the unified buffer requests per steady decode step drop to 0 on every measured path: from 163 on Llama 3.2 1B pooled, 483 on Gemma 4 12B with `MLXCEL_PAGED_SLIDING=1`, and 99 on Gemma 4 12B dense. Greedy output matches the `main` binary on every arm run (f16 pool, every token). This PR does not make the step graph-capturable; it removes the host-array obstacle and leaves a short list of remaining host inputs for #3668.

## 1. Problem

#3667 set out to make the decode step allocation-free so #3668 can capture it as a replayable CUDA graph. A graph replays fixed device addresses, so any input built from a host slice each step (`mx::array(host_data, ...)`, which takes a fresh unified buffer) breaks replay, whatever the driver does underneath.

The issue cited about 99k `cudaMallocManaged` / `cudaFree` calls per profiling window. Those figures came from the unmerged #3650 branch, which released the allocator cache between steps. `main` never did (`clear_cache_between_steps` and `MLXCEL_STEP_CACHE_CLEAR` do not exist there and are not added here), so MLX's size-keyed buffer cache already served the host arrays. On GB10, `main` was under the issue's nsys thresholds before this PR. The arrays were still requested every step, and that per-step request is what blocks #3668.

## 2. Design

### 2.1 The counter counts requests, not driver calls

Because the cache absorbs the arrays on `main`, a driver-call count would read near zero before and after and prove nothing. The overlay in `mlxcelverse/overlays/cuda/mlx/backend/cuda/allocator.cpp` therefore adds three relaxed atomics:

- `requests`: every `malloc_async` that resolves to a unified buffer above the scalar pool's 8-byte block, counted before the cache lookup;
- `moves`: every device buffer moved to unified memory because the host read it;
- `driver_allocs`: calls into `unified_malloc`.

`mlxcel_core::memory::unified_alloc_count()` returns `requests + moves`. `/metrics` publishes it as `mlxcel_cuda_unified_buffer_requests_total` (the name says requests, the value includes moves), next to `mlxcel_batch_decode_padded_steps_total`. Off CUDA it is 0.

The 8-byte floor is a blind spot. A one-element int32 array lands in the scalar pool and is not counted, so a flat counter does not mean the step holds no host arrays (see 4.1).

### 2.2 One device buffer, two staging slots, a lazy upload

`mlxcelverse/kernels/step_inputs.{h,cpp}` holds the state: one device buffer of the planned capacity, two pinned host staging slots of the same size, and one CUDA event per slot.

- `stage` copies the host values into the current slot and returns a lazy `StepInputsView` array, a typed view of the device buffer at an offset. Every view depends on one `StepInputsUpload` node for the current generation.
- When any consumer is evaluated, the upload node's `eval_gpu` calls `encoder.commit()` first, so kernels already encoded that read the previous contents run before they are overwritten. It then issues one `cudaMemcpyAsync` per used extent (head and tail, so at most two per generation) on MLX's stream and records the slot's event.
- `begin_step` flips to the other slot and waits on that slot's event only if its last copy has not completed. The lookahead pipeline builds step N+1 while step N's copy may still be queued, which is why there are two slots. The measured fused and lookahead arms show `slot_waits` 0 and one upload per step over 50 steps.

There is one device buffer, not two. The next step's upload overwrites it, and correctness rests on stream order plus the commit before the copy.

Ordering comes from the graph rather than from an explicit upload call. The issue text proposed `V2Context::from_persistent` and a `mlxcel_step_inputs_upload` function; neither exists. Consumers call `stage_i32` / `stage_i32_tail` / `stage_f32`, and a failed copy surfaces as that step's eval error with the CUDA error string. If something evaluates part of the step before the rest is staged, the later arrays open a new generation with its own upload, so a step can issue more than two copies. The table in 3.1 shows about 2 copies per step where tail arrays exist and about 1 on dense Gemma.

A view or upload evaluated after the next `begin_step` throws instead of reading another step's values. The `unevaluated` counter and a once-only warning report views a step left behind.

The buffer has a head region (arrays whose size depends on the batch only, in call order from offset 0) and a tail region (variable-length arrays such as CSR page indices, from the end down), so the fixed-size arrays keep their offsets when page counts change.

### 2.3 Where staging applies

`StepInputScope` installs the scheduler's buffers in a thread-local. Inside a scope the staging helpers return views; outside one they are exactly `from_slice_i32` / `from_slice_f32`. The thread-local owns an `Rc`, so scopes dropped out of order cannot leave a dangling buffer (a review fix).

Call sites moved to the helpers: the decode token ids, `rope_offsets_array`, `V2Context::build` and `launch_with_lse` (CSR arrays, request and tile indices, `o_indptr`), `PagedBlockPool::paged_decode_fused` and `gather_visible`, the batched KV write slots, and `apply_token_bias_rows`.

Only the synchronous decode tick, the single-row tick and the lookahead prime open a scope. Prefill, speculative and MTP verify (L > 1), the cascade launch (off by default) and the per-row sampler chain keep host arrays. The lookahead's next-step token ids already live on the device, so nothing is staged for them.

The buffers are created at the scheduler's first decode step (the startup warmup), because the per-layer slab sizes that size them (`capacity_for`, clamped to 256 KiB to 64 MiB) are installed after construction. A batch that does not fit builds the rest of that step as host arrays and logs once.

### 2.4 Pad rows are real pool sequences

`decode_bucket_for(rows, max_batch)` in `src/server/batch/scheduler/step_rows.rs` returns the smallest of 1, 2, 4, 8, 16, 24, 32, then every 16, capped at `--parallel`. It panics if `rows` exceeds the cap. It is the single source of bucket sizes for this PR and #3668.

A pad row is an ordinary open sequence in the paged pool. Before each padded forward, `Engine::forward_padded` rewinds it to one token. Its KV write therefore lands in the second slot of its one block every step, its input token is id 0 and its logits are sliced off before sampling. The alternative, an empty CSR range per pad row, was tried and rejected: a zero-page request breaks the paged plan's chunk-per-request assumption and produced NaN rows. One kept token also means the pad row owns its block before every step, which the batched in-place KV write of #3691 requires.

Padding applies only when the buffers are on, the step has at least two rows and every row is plain paged-backed. Gemma 4 on its default dense path and any model-owned sequence state run unpadded. Their host arrays still move to the buffer.

### 2.5 Pad-row reclaim paths

Pad rows hold pool slots and KV blocks that no request needs, so every path that needs them gets them back first:

- **Pool slots**: `allocate_sequence_state` closes the pad rows and retries once when an open fails. Pad rows themselves use `open_sequence_state`, which never evicts siblings.
- **KV blocks**: `reclaim_blocks`, the single choke point for decode reservation, prefill admission and chunked-prefill reservation, now calls `PagedBlockReclaimer::release_spare_blocks` before evicting a prefix or preempting a request. Review found that prefill admission and the chunk reservation were missing this, and it was fixed in 46fa9137d.
- **Opening under pressure**: a pad row is not opened when free blocks do not exceed the real rows' need plus the admission headroom. This stops an open-then-close cycle on every tick of a busy pool.
- **Idle**: an empty batch closes all pad rows, so an idle scheduler holds no sequence or block of its own.

When none can be had, the step runs unpadded and logs once.

### 2.6 The Metal gate

`step_inputs::enabled_from(env, backend)` returns false whenever the backend is not CUDA, whatever the environment says. The variable can only turn the feature off. `padding_enabled_from` requires the buffers. On Metal, ROCm and CPU the scheduler never constructs the buffers, no scope is ever active and every helper is `from_slice_*`. Unit tests walk every backend.

The upload is a CUDA stream copy from pinned memory with no port elsewhere. Metal's unified memory does not have the managed-memory cost this PR removes, so the gate rules out a Metal port, not just defers it.

## 3. Validation (GB10, sm_121)

### 3.1 Requests and driver calls

Four concurrent greedy requests of about 430 prompt tokens, `--parallel 8 --ctx-size 65536`, 10 s steady window. "Requests per step" is from `/metrics`; "before" is the same binary with `MLXCEL_STEP_INPUTS=0`. The nsys columns are per window, and steps in the window are in brackets.

| Config | Requests per step | `cudaMallocManaged` | `cudaFree` / `cudaFreeAsync` | `cudaMallocAsync` | `cudaMemcpyAsync` after |
|---|---|---|---|---|---|
| Llama 3.2 1B 4bit, pooled | 163 -> 0 | 18, 16 -> 0 | 0 / 6, 7 -> 0 / 0 | 0 -> 1 | 1990 (994 steps) |
| Gemma 4 12B 4bit, `MLXCEL_PAGED_SLIDING=1` | 483 -> 0 | 0 -> 0 | 0 -> 0 | 204, 176 -> 176 (about 126 steps) | 254 |
| Gemma 4 12B 4bit, default dense | 99 -> 0 | 0 -> 0 | 0 -> 0 | 322, 322 -> 322, 322 (about 118 steps) | 117 |

The remaining `cudaMallocAsync` on Gemma (1.4 to 2.7 per step, under the issue's 8) is identical with and without the change. It was not attributed further. `cudaGraphLaunch` per step on Llama is unchanged at 17.2. The nsys rows were taken on a19f08101 plus the pad-row eviction change, not on the final commit. The counter and parity runs below are on the final commit.

Over each whole server smoke run (prefill included), default against the kill switch: 161 vs 18458 requests (Llama 3.2 1B f16 pool), 226 vs 18462 (FP8 pool), 1338 vs 13810 (Gemma 4 12B default), 1728 vs 61093 (Gemma 4 12B paged sliding with FP8), 351 vs 31544 (Qwen3 1.7B).

### 3.2 Tests

- The `scheduler_step_inputs` server test (Llama 3.2 1B 4bit, 4 rows, 50 steady steps) shows +0 unified requests on the gather, fused v2 and lookahead arms. On `main` plus the counter it showed +12150, +8630 and +12132. The Gemma 4 12B arms show +0 with and without `MLXCEL_PAGED_SLIDING=1`. After merging `main`, it passes 8/8 on the f16 pool and 8/8 on the FP8 pool.
- `step_inputs` unit tests (13) cover values, a fixed device address, an in-flight step surviving the next step's staging, a stale evaluation error, overflow fallback, scopes dropped out of order, negative and oversized shapes, and the gates.
- `block_reclaim` passes 31, including 7 pad-row reclaim tests. `batch::scheduler` passes 349, core `paged_` 285.

### 3.3 Greedy parity

Against the `main` 11f1c0ab4 binary on `mlxcel-server`, 64 tokens, two repetitions each, matched repetition to repetition (`main`'s own repetitions differ in one row at c=5 and on Gemma):

- Llama c=4: 4/4.
- Llama c=3 padded to 4: 3/3.
- Llama c=5 padded to 8: 5/5.
- Gemma 4 12B default 4/4, `MLXCEL_PAGED_SLIDING=1` 4/4.

Padding on against off: three rows in the 4-row bucket give the same 114 greedy tokens per request on the gather, fused and lookahead arms.

### 3.4 Timing (indicative only)

Shared host, load 2.4 to 8.8, n=2. Llama 3.2 1B decode steps per second at c=8: `main` 93 and 90, branch 90 and 90 (paired -3.2% and -0.6%). Padding on against off: c=3 119 and 115 against 109 and 112, c=5 78 and 83 against 77 and 81. These do not support a speed claim in either direction. The c=1/8/32 serving table was not run, per the 2026-12-02 decision that timing is optional for this epic.

## 4. Open items

### 4.1 What #3668 still has to do

The counter reading 0 is necessary for graph capture but not sufficient:

- **`params` in `V2Context::launch_with_lse`**: a one-element int32 array (`pages_per_chunk`) built per paged v2 launch. It sits in the 8-byte scalar pool, so the counter does not see it. It must become resident before capture.
- **The cascade launch arrays**: the cascade path is off by default and kept host arrays.
- **The FP8 `full_f32` scale constant**: built when a checkpoint declares a KV scale other than 1.0.
- **Sampler scalars**: temperature, top-p, top-k and seed for the fused sampler are passed by value into the kernel launch, not as arrays. They are not leftover host arrays, but a captured graph freezes kernel arguments, so #3668 has to move them into the buffer or recapture when they change.
- **Staging layout not pinned per bucket**: the C++ `stage` takes a `reserve_bytes` argument for pinning offsets, but the bridge always passes 0. Head offsets follow call order, so an optional array (token-bias rows present on some steps and not others) or a rejected array shifts every offset after it. For a given bucket the views' offsets are therefore not guaranteed stable from step to step. #3668 has to reserve per-bucket slots before relying on fixed view offsets. This is a reading of the code, not something the PR states.
- **Dense Gemma 4 attend**: the #3691 report deferred the per-row dense attend (row slices plus concatenate in `attend_batched_rows`) to #3667/#3668. This PR moves dense Gemma's host arrays into the buffer but neither pads it nor rewrites the attend, so the per-row copies remain and the item sits with #3668. The decision on the `MLXCEL_PAGED_SLIDING` default, also left for the end of #3668, decides how much of this matters.

### 4.2 FP8 batch-shape observation

With an FP8 pool (#3666/#3693, merged into this branch), a request's greedy tokens depend on the batch shape late in a long generation. With `MLXCEL_STEP_INPUTS=0` and no padding, request 0 alone against the same request in a batch of 3 or 4 diverges near token 47 on Llama 3.2 1B. The f16 pool does not. As a result, padded and unpadded FP8 runs diverge between about token 100 and 150 at 160 tokens, although each arm is deterministic and 64-token runs match. The FP8 arm of the padding test therefore compares only the first 32 tokens, while the f16 arm compares every token.

This PR did not introduce the effect; it shows up without staging or padding. It looks like a property of the fused FP8 decode kernel, which is not batch-shape invariant. It matters to #3668 because padding changes the batch shape by design: with an FP8 pool, padded output cannot be held token-exact against unpadded output over long generations. It needs a follow-up issue against #3666 before FP8 parity is used as a gate.

### 4.3 Known gaps and latent risks

- **Stale-view failure (latent, MEDIUM)**: a view evaluated after the next `begin_step` throws. A family whose KV write is not an ancestor of the step's logits would therefore fail every CUDA decode step. `unevaluated` was 0 on every measured arm and warns once otherwise, but no test covers every family. A new model family on CUDA should be checked for this warning first.
- **Memory outside the startup plan (LOW)**: the buffers are sized after the #3680 memory plan and can take up to 64 MiB of device memory plus 2 x 64 MiB of pinned host memory that the plan does not count. On GB10 test configurations the buffer is a few hundred KiB.
- **Pad-row accounting (LOW)**: `paged_prefill_room` (the batched-prefill window) and the prompt-lookup verify fit check count free blocks without reclaiming, so pad rows can shrink a batched prefill or turn a verify step into a plain decode. Surplus pad rows after a bucket shrink stay open until the batch empties or a reclaim runs, and they count in the `active_count()` gauge.
- **Doc wording**: the new section in `docs/CONTINUOUS_BATCHING.md` lists "the sampling parameters" among the staged arrays. Per the code, only token-bias rows are staged and the sampler scalars are passed by value.

### 4.4 Deferred to the B200 follow-up measurement issue

- nsys over a 25 s c=8 512/128 window on Gemma 4 31B NVFP4 (managed plus `cudaFree` under 100, `cudaMallocAsync` at most 8 per step).
- The c=1, 8, 32 serving table with the 3% regression bound, and any 31B number. The 31B was not loaded for this PR.
- The cost of padding between buckets, including 5 to 7 rows padded to 8 past the 7-row amortizing kernel.

No B200 measurement backs anything in this report.

## 5. Learning points

- When a cache hides the cost you are removing, count requests, not driver calls. The issue's driver-call numbers came from a branch that defeated the cache. On `main` they were already low, and only a request counter shows whether the step would still break graph replay.
- Ordering through the lazy graph keeps the upload correct without a new synchronization contract. The upload is an ancestor of every staged view, so it runs before any consumer, and commit-before-copy protects kernels that read the previous contents.
- A pad row has to be a real sequence. An empty range looks cheaper but breaks invariants that downstream kernels rely on (one chunk per request, an owned destination block). Once it is a real sequence, every path that frees resources has to know to free it first, and the reclaim choke point is where that belongs.
- A counter has a threshold. The 8-byte floor that makes this counter cheap also hides the `params` array, so the remaining-work list for #3668 has to be built by reading call sites, not from the metric.
