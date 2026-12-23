# Technical Report: PR #3714 - CUDA decode steps captured and replayed as bucketed graphs

**Date**: 2026-12-03
**Status**: Open draft (closes #3668, part of epic #3671)
**Languages**: Rust, C++ (a CUDA encoder overlay change, a new step-graph bridge module, step-input staging changes)
**Risk Level**: Medium to high. On CUDA an eligible greedy decode step can now be answered by launching a graph captured from an earlier step instead of evaluating it, so a wrong key would return tokens computed on another step's buffers. The PR also turns `MLXCEL_PAGED_SLIDING` back on by default on CUDA, which moves Gemma 3 and Gemma 4 onto the paged pool and, for a checkpoint that declares FP8 KV, onto an FP8 pool. Kill switches: `MLXCEL_DECODE_GRAPHS=0` and `MLXCEL_PAGED_SLIDING=0`. Metal, ROCm and CPU cannot turn decode graphs on.

## Summary

#3695 moved every per-step input of the CUDA decode step into one persistent device buffer and padded pooled steps to bucket sizes. This PR uses that to capture an eligible decode step once as a single CUDA graph and launch it for every later step with the same key. A replayed step costs one `cudaGraphLaunch`, one upload of the staged inputs and one readback of the sampled tokens. It issues no `cudaGraphAddKernelNode`, `ExecUpdate`, `Instantiate` or `Destroy` calls, which `main` issues for every step.

Capture is a new step-capture mode in the CUDA encoder overlay, not `cudaStreamBeginCapture`. It works whether MLX builds per-commit CUDA graphs or launches kernels directly (`MLX_USE_CUDA_GRAPHS=0`, which mlxcel sets for Gemma 4). Replay is keyed by a hash of the step's lazy graph, its input addresses, small constants, the staging layout and the sampler values, and a replay is also checked primitive by primitive and address by address before launch. On GB10, nsys shows one `cudaGraphLaunch` per step against 17.2 on `main` for Llama 3.2 1B, and against 1341 direct kernel launches for Gemma 4 12B on the paged path. Replay against evaluation of the same step structure was token-identical on every model and bucket tested.

A replayed step is synchronous, so by default multi-row ticks that the lookahead pipeline can run stay with the pipeline. Paged sliding state is the CUDA default again because on GB10 the paged Gemma 4 12B path decoded faster than the dense ring at one, four and eight requests. Nothing in this report is a B200 measurement.

## 1. Problem

On CUDA most of a decode step's host time goes into evaluating its lazy MLX graph. Each kernel becomes a `cudaGraphAddKernelNode`, and each encoder commit (one per 20 to 100 kernels) looks up, updates or instantiates a `cudaGraphExec_t`, launches it and destroys the builder graph. For Llama 3.2 1B on GB10 that is 345 `AddKernelNode` and 17.2 each of `Create`, `ExecUpdate`, `AddDependencies`, `Destroy` and `cudaGraphLaunch` per step. Gemma 4 runs with MLX CUDA graphs off (#688), so its step is 1341 direct kernel launches.

#3668 asked for whole-step capture and replay keyed by bucket. #3667/#3695 removed the per-step host arrays that a replay cannot follow and left a list of remaining blockers (section 5.1 shows which this PR closes). A second issue came with it. #3676 had turned `MLXCEL_PAGED_SLIDING` off on CUDA after a B200 regression (Gemma 4 31B NVFP4 went from 63.1 to 50 to 51 tok/s at pp512/tg128). The epic's rule was to turn it back on only if paged is not slower, after a correctness check. Only the paged path can be replayed, because dense ring caches change shape every step.

## 2. Design

### 2.1 Step capture in the encoder, not stream capture

Two ways to get one graph per step were considered:

- **`cudaStreamBeginCapture` around an ordinary evaluation.** Rejected by analysis, not by measurement. During an evaluation MLX makes stream-ordered allocations and records events on the stream, and stream capture would capture those into the graph too. A replay would then repeat allocations and event records that belong to the capturing step.
- **A step-capture mode in the encoder overlay** (`src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/device.cpp`). This was chosen. Between `begin_step_capture` and `end_step_capture`, `commit_impl` returns without launching, `needs_commit` is false, and `synchronize` throws, because nothing captured has run yet and a host read would see unwritten buffers. Every kernel node and cuBLAS child graph of one `mx::eval` lands in one `cudaGraph_t`. `end_step_capture` adds the edges once (`finish_graph_edges`), instantiates the graph without launching it, and hands over the encoder's temporaries as `StepGraphCapture::held`. `launch_step_graph` commits anything pending and launches the exec.

The rest of the encoder (dependency tracker, kernel node construction, child graphs) is reused unchanged. Capture therefore sees exactly the nodes an eager evaluation would issue. A side effect is that no input or temporary is released during a capture, so no buffer is reused within the graph.

`mlxcelverse/kernels/step_graph.{h,cpp}` wraps the overlay: `walk`, `capture`, `mismatch`, `launch`, `read_output`, `adopt`. `mlxcel_core::step_graph` is the Rust face, and `mlxcel_core::engine::decode_graphs::DecodeGraphs` owns one engine's graphs and decides per step whether to evaluate, capture or replay.

### 2.2 Two dependency modes

- **MLX CUDA graphs on (default for most families).** Nodes keep the dependencies the encoder's tracker derives from buffer addresses, now across what would have been commit boundaries, because nothing commits mid-capture.
- **`MLX_USE_CUDA_GRAPHS=0` (Gemma 4, set in `src/loading/mod.rs` because of the #688 graph hazard).** Normally there are no graph nodes at all, since kernels launch directly. Under a step capture, `add_kernel_node_raw`, `add_graph_node` and `CaptureContext` take the graph path anyway. `insert_graph_dependencies` then makes each node depend on the one encoded before it (`step_chain_`, `chain_tail_`). The captured graph is a single chain in the order the direct launches would have run, so it does not rely on the dependency tracker that #688 avoided.

The chain gives up intra-step concurrency on Gemma 4, but Gemma 4 did not have it under direct launches either. Core tests were run in both modes (section 4.2).

### 2.3 What the key covers, and why a baked-in value is not replayed

A captured kernel node freezes its arguments: buffer addresses, grid, scalars. The design rule is that a replayed step must hand the GPU the same kernels on the same buffers with the same by-value arguments, and only the contents of the step-input buffer and the pool may differ. There are three layers.

**The key** (`StepKey` in `engine/decode_graphs.rs`):

- `signature`, a 64-bit FNV-1a hash from `walk` over the lazy graph in deterministic post-order. It covers each node's primitive name, output shapes and dtypes, stream, input ordinals (the topology) and, for `CustomKernel`, the kernel name, source hash, grid, block, shared memory, init value and every scalar. For each evaluated leaf it covers either the contents (host-resident, at most 4096 bytes, row-contiguous) or the device address plus `nbytes`, `data_size`, strides and contiguity flags.
- `layout`, a hash of every staged array's region, offset, size, dtype and shape (`step_inputs_layout_hash`).
- `notes`, a hash of host values that kernels take by value and that the walk cannot see. The caller folds them in with `step_graph::note`. These are the fused sampler parameters (`note_params`) and, on the per-row KV write path, the layer, row and slot offset.

**Two checks run before every launch** (`mismatch` in `step_graph.cpp`):

- Direct comparison of the captured leaf device addresses and of which leaves were content-keyed. A 64-bit collision therefore cannot launch a graph over different buffers.
- `Primitive::is_equivalent` on every node against the captured step's primitive, since MLX's own primitives carry parameters (slice bounds, axes) the hash does not cover. A primitive without `is_equivalent` counts as a mismatch, except `StepInputsView`, `StepInputsUpload` and `CustomKernel`, whose parameters are covered by the layout hash, the buffer address and `hash_custom_kernel`.

**A key audit** (pr-reviewer comment). The unique primitives of a Llama 3.2 1B and a Gemma 4 12B graph step were listed from `MLXCEL_DECODE_GRAPH_DUMP`, and each one's `is_equivalent` was checked to cover every parameter it holds.

Scope matters for a maintainer. Only addresses and the content-or-address kind are compared directly. Strides, sizes, constant contents, topology, custom-kernel scalars, layout and notes rest on the 64-bit hashes (the security review rates this LOW). By-value host values outside custom kernels are covered only where a caller remembered to `note` them. A new kernel that takes a per-step value by value, outside `CustomKernel` and with no `note`, would be replayed with the captured value. `verify` mode (replay, then evaluate and compare) is the tool for catching that on a new family.

A key is captured at its second sighting (`MAX_SEEN` = 64 remembered keys), so a structure that never repeats costs no capture.

### 2.4 Graph-owned buffers and pool slabs

A graph keeps alive what its step allocated (intermediates and outputs) and the small host constants it was keyed by. That set is the capture arena, reported as `mlxcel_batch_decode_graph_bytes`. It holds no reference to a buffer that existed before the step and was keyed by address: weights, pool slabs, the step-input buffer. After `end_step_capture`, `capture` removes those from `held` by `array::Data` identity, with a control-block check so a reused address is not mistaken for the leaf.

This is the slab-ownership fix (2a2303149). An extra owner on a pool slab stops MLX from donating it, so a later `slice_update` copies the whole slab. With the fix reverted locally, the admission test failed, the slabs moved, and the graphs held 1.6 GB.

On replay, `adopt` gives each lazy array of the new build either the buffer the captured node owns (`copy_shared_buffer`) or, for a node that shared a pre-existing buffer (an in-place write into a slab, a staged view), a view of the replayed step's own input at the recorded strides, flags and offset. The arrays are then marked evaluated and detached. State the model keeps, such as a slab handle replaced by an in-place write, is a plain evaluated array again although no primitive ran. Eviction cannot free a buffer a live array uses, because adopted arrays share ownership.

### 2.5 Step structure of a graph step

The replayed step still builds its lazy graph every time. That build is the host plan shared with the eager step: it advances block tables and lengths and stages every per-step value, so replay and evaluation cannot diverge on bookkeeping. It costs 0.2 ms of a 4.7 ms step for one Llama 3.2 1B row and 1.0 ms of 74 ms for four Gemma 4 12B rows, and the walk costs about the same again. Inside a `StructureScope`, several paths change so the shape depends only on the bucket and a page tier:

- **Fused paged read, always.** The gather path, whose shapes grow with context, is never taken (`floor` 0, batch-1 special cases skipped).
- **Tier plan.** `PagedDecodePlan::uniform` plans every request as if it had `tier_pages` pages, the smallest power of two at least 8 that holds the longest row. Chunk arrays, grid and partial-output shapes are then fixed per tier, and a chunk past a row's last page yields `-inf` LSE and is skipped by the merge. The FP8 cascade launch is not used.
- **Page table at tier size.** The CSR indices are zero-padded to `batch * tier_pages`, so offsets after them do not move. The kernel indexes through `indptr`, so the padding is never read.
- **Pinned staging layout.** `pin_active_layout` places tail requests in the head region, so offsets follow the call sequence alone. The layout hash is part of the key. `flush_active` uploads the step's bytes before the walk-key match, because a captured graph reads the buffer but holds no upload node.
- **Fresh blocks through the batched in-place write.** A row entering a new block gets its block row assigned first, so crossing a page boundary does not change the structure.
- **One row through the batched entry.** The engine, Gemma 3 and Gemma 4 route a single row through the batched forward, so its RoPE offset and write slot are staged arrays, not host values. This is gated by `structure_active()`, so nothing changes outside a graph step.
- **Draw over the whole bucket.** Pad rows are sampled too, and their tokens are dropped on the host.
- **Gemma 4 KV donor rows.** A checkpoint with no KV-shared layer (`stored_kv_unread`) skips the per-row donor path, because nothing reads what it stores.

A request crossing a tier costs one capture per doubling of its context. The cost of the tier plan: with one long row among short ones, every row gets the long row's chunk count, so the long row gets about 1/B of the attention parallelism the per-step heuristic would give it. This was found in review and left open.

### 2.6 Eligibility and routing: replay is synchronous

A step is a graph step when:

- every row (pad rows included) keeps every layer's KV in the paged pool, as plain caches or pool-backed layer state;
- the model supports batching;
- all rows share one greedy fused draw (`temperature 0` or `top_k 1`);
- no penalty, structured-output mask, token override or logprobs is set (a token bias is staged data and stays eligible);
- no speculative dispatch drives the tick;
- the bucket is within `MLXCEL_DECODE_GRAPH_MAX_BS`.

A stochastic draw is ineligible because its random key advances on the host.

Replay launches the graph and then reads back the tokens with a stream synchronize. The lookahead pipeline's overlap of one step's sampling and bookkeeping with the next step's GPU work is therefore lost. Measured on GB10 with Llama 3.2 1B (default launch), pipelined eager ran 134.3, 133.9 and 134.2 steps/s at four rows against 127.1, 125.5 and 126.3 replayed, and 100.5 against 94.8 at eight. One row replayed at 205.6 and 207.4 against 179.8 and 180.5 eager.

That drives the default routing (`DecodeGraphMode::Replay`, `yields_to_lookahead`):

- A multi-row tick the pipeline can run stays with the pipeline.
- A single row is replayed.
- Every tick the pipeline cannot run is replayed: `--ctx-size` or `--max-kv-size` set, a pending admission, chunked prefill or preemption (`lookahead_safe`).
- `MLXCEL_DECODE_GRAPHS=always` replays the multi-row ticks too.

Routing differs by family:

- **Llama, Qwen and other pooled families.** In a default launch one row replays (90 of 95 steps) and four rows go to the pipeline (93 of 95).
- **Gemma 4.** The pipeline does not run Gemma 4 rows, so its multi-row ticks replay by default.
- **Gemma 3.** With `MLXCEL_PAGED_SLIDING=1`, multi-row ticks go to the pipeline like Llama (one row replayed, 60 of 63 steps). By default Gemma 3 stays on dense sliding state on CUDA (see the paged-sliding decision), so it does not replay.

When a tick is a graph tick, `run_decode_tick` tears down any running lookahead (trimming its speculative position), arms the engine, runs the synchronous step and disarms.

### 2.7 The failed-capture HIGH and its fix

`mx::eval` under step capture marks every array evaluated before any kernel has run, since the kernels only run when the graph is launched. The first version mishandled three exits:

- an `instantiate` failure in `end_step_capture`, after which `abort_step_capture` re-ran `finish_graph_edges` on the same graph (CUDA rejects an existing edge) and the error was swallowed;
- a throw in the middle of the evaluation;
- a refusal after capture (an output without a contiguous device buffer).

In each case the graph was dropped unlaunched. The Rust fallback `evaluate(tokens)` was then a no-op on arrays already marked evaluated, so unwritten tokens came back as `Ok`, the step's KV writes were skipped, and the pool bookkeeping had already advanced.

The fix (c9b08f401, bcb83ae1c):

- Every exit of `step_graph::capture` either launches what was captured once and waits before the held buffers go, so the arrays hold real values and the ordinary evaluation can continue, or throws an error prefixed `[step_graph] fatal:`.
- On a fatal error, `DecodeGraphs::capture` disables graphs and fails the step instead of evaluating it.
- `GraphEdges { none, adding, added }` makes edge insertion happen at most once. A graph whose edges were only partly added is treated as unlaunchable, so it is fatal.
- `begin_step_capture` failing is also fatal, because it commits pending work first.
- A lazy node on another stream (another GPU stream or the CPU) is refused before anything is evaluated. Captured nodes run only on the default GPU stream, and such a node would run at capture and never on replay.

Tests cover a refused strided output (still yields reference values), a mid-step throw, an empty capture and a CPU-stream node, with MLX CUDA graphs on and off.

### 2.8 Bounds on churn and memory

All constants are in `engine/decode_graphs.rs`, per engine:

- **24 graphs** (`MAX_GRAPHS`), least recently launched evicted.
- **2 GiB of step buffers** (`MAX_GRAPH_BYTES`), oldest first. A single graph over the cap is dropped after its step has run. Its bucket and larger ones then run eagerly (`max_bucket = bucket - 1`), and at bucket 1 graphs are disabled. Measured arenas: 554 MB for one 256-row Llama graph and 352 MB for two 8-row Gemma 4 12B graphs. The Gemma 4 12B 256-row graph goes over the cap because of its vocabulary.
- **Churn**: 24 evictions within 60 s suspend graphs for 60 s (706d09313). The cumulative thrash rule below cannot fire once replays have built up, and a request mix that keeps changing bucket and page tier could otherwise capture and evict forever.
- **Miss streak**: 64 eligible steps in a row that match no graph suspend graphs for 60 s. A family whose step changes every time keeps its previous path, including the pipeline.
- **Thrash**: 48 or more captures with fewer replays than captures disables graphs for that engine.
- **Capture failures**: a non-fatal capture failure evaluates the step, and three of them disable graphs.
- **Replay errors**: a CUDA error on a launch or readback fails the step and disables graphs.

Graph buffers sit outside the #3680 startup memory plan. `held_bytes` counts the step's array outputs but not encoder scratch temporaries in `held`. Both were left open.

### 2.9 The Metal gate

`step_graph::mode_from(env, backend, step_inputs, capture_available)` returns `Off` unless the backend is CUDA, the #3695 step-input buffers are on, and the build can capture. The environment can only choose among modes on CUDA. Off CUDA no structure scope, capture or graph is constructed, and the non-CUDA bridge is a refusing stub. Unit tests walk every backend, and the default-features check passes.

## 3. `MLXCEL_PAGED_SLIDING` back on by default

`paged_sliding_state_default_from` loses its `cuda` argument: on unless the value is an off spelling, on every backend.

**Speed.** Gemma 4 12B 4bit, final binary, default launch flags (`--parallel 8` for eight requests), default graph mode, 20 s windows, two interleaved rounds, steps/s:

| Requests | Dense, round 1 / 2 | Paged, round 1 / 2 | Paged steps replayed |
|---|---|---|---|
| 1 greedy | 15.9 / 15.9 | 16.5 / 16.6 | 510 of 516 |
| 4 greedy | 12.2 / 12.4 | 13.6 / 13.7 | 423 of 429 |
| 8 greedy | 8.9 / 8.7 | 10.3 / 10.3 | 317 of 323 |
| 4 at temperature 0.7 | 12.2 / 12.3 | 12.3 / 12.5 | none (eager) |

The greedy gain comes from replay: paged is the only path that can be captured. A separate single-request run at temperature 0.7, which is never replayed, measured paged 15.45 and 15.46 tok/s against dense 15.74 and 15.78. That is about 2% slower, the same sign in both rounds, and inside the GB10 noise floor. It isolates the cost of the storage change alone, and should be re-checked on the B200.

**Correctness.** Greedy output is not always token-identical between the two storages. At four concurrent requests two of four rows matched over 64 tokens. At one request the single row did not match. The result was the same with graphs off. With top-2 logprobs, the first differing token was a near-tie every time:

| Request | Token | Dense | Paged |
|---|---|---|---|
| 1 request, row 0 | 21 | ` frequently` -1.125, ` often` -1.25 | ` often` -1.125, ` frequently` -1.25 |
| 4 requests, row 0 | 21 | same | both -1.125 |
| 4 requests, row 1 | 42 | ` escapes` -0.6875, ` goes` -0.8125 | both -0.75 |

The margin is at most 0.125 nats, one step of the logits' resolution, so this is kernel rounding rather than a storage bug.

**Knock-ons.**

- **FP8 for Gemma 4 checkpoints that declare it.** With Gemma 4's layers in the pool, a checkpoint that declares FP8 KV (the 31B NVFP4) now stores FP8 by default on CUDA sm_89 and newer. That checkpoint was not run. The 12B 4bit declares none and ran f16, as its log confirms. `docs/turbo-kv-cache.md`, `docs/CONTINUOUS_BATCHING.md` and the `kv_fp8.rs` warning text were updated to describe `MLXCEL_PAGED_SLIDING=0` as the way out of the pool.
- **Gemma 3.** The flip first moved Gemma 3 too. At its default launch its four-row ticks ran eagerly on the pipeline and the paged path was slower than dense (Gemma 3 1B 4bit, two interleaved rounds: 123.1 and 123.4 steps/s paged against 130.8 and 135.7 dense; one replayed row was faster, 102.2 and 97.5 against 78.1 and 79.2), so the final commit gives Gemma 3 its own `gemma3_paged_sliding_state_default`, which keeps the #3676 CUDA default off. Its default launch on the final binary is token-identical to main with 0 replays. With `MLXCEL_PAGED_SLIDING=1` it gave coherent output, no `verify` mismatch at one and four rows, and against dense the same tokens at one request and in three of four rows at four.
- **Gemma 4 12B with no environment set.** The default launch takes the paged path, replays 60 of 63 steps at one request and 121 of 126 after four, and gives the same tokens as the earlier explicit `MLXCEL_PAGED_SLIDING=1` run.

#3676's B200 figure has not been re-measured with graphs. The decision rests on GB10 alone.

## 4. Validation (GB10, sm_121, shared host, load 3 to 7)

### 4.1 Replay against evaluation

Each case used `verify` mode, plus replay against the `eager` arm of the same structure, over 70 to 280 steps crossing page and tier boundaries:

| Model | Buckets and cases | Result |
|---|---|---|
| Llama 3.2 1B 4bit, f16 pool | 1, 4, 8, 32, 256, 3 padded to 4, logit bias, context past 1024, admission between replays | identical |
| Llama 3.2 1B 4bit, FP8 pool | 1, 4, 32, 3 padded to 4 | identical |
| Qwen3 1.7B 4bit | 1, 4 | identical |
| Gemma 3 1B 4bit, paged sliding | 1, 4 | identical |
| Gemma 4 12B 4bit, paged sliding | 1, 4, past the 1024 window, admission; FP8 at 4 | identical |

On `mlxcel-server` (`--parallel 8 --ctx-size 16384`, 64 to 96 tokens, two repetitions), graphs on against the `eager` arm matched in every row. A default launch with the prompt cache on ran `verify` at one and four requests, repeated so the second pass adopts cached prefixes, with no mismatch.

Eager fallbacks were tested for: stochastic draw, penalty, logprobs, structured-output mask, dense caches, bucket over the cap, graphs off, and speculative dispatch. A host constant above 4096 bytes is keyed by address, and the LRU eviction with recapture after two sightings was tested as well.

### 4.2 Graphs on against graphs off

This comparison is not exact, and the cause is plan shape. The graph step always takes the fused read with a tier plan. The off arm uses the gather path below the fused floor and a per-step chunk plan.

- **Unpinned.** Llama f16 matched in 17 of 20 server rows and Gemma 4 paged in 5 of 10.
- **Pinned to the fused read and one chunk per request** (`MLXCEL_PAGED_ATTENTION_NATIVE=1 MLXCEL_PAGED_DECODE_V2_TARGET_CTAS=1`). Llama matched 20 of 20 server rows. The 32-row scheduler test matched 32 of 32 on f16 and FP8 pools, against 27 of 32 unpinned.
- **Gemma 4 pinned.** 8 of 10 rows matched. The suspected remaining difference is the two KV donor layers (per-row gather in the off arm, fused read in the graph step). This was not isolated.

The gate for "no baked value" is replay against the same structure (4.1), which is exact.

### 4.3 Driver calls

nsys, four concurrent greedy requests, 10 s steady window, calls per decode step. The main-side counts are from 22ee93927. The branch counts were rerun on the final head.

| | graph build and update | launches | `cudaMemcpyAsync` |
|---|---|---|---|
| Llama 1B, main | 345 `AddKernelNode`, 17.2 each of `Create`, `ExecUpdate`, `AddDependencies`, `Destroy` | 17.2 `cudaGraphLaunch` | 2.0 |
| Llama 1B, this PR | 0 on 1170 replayed steps | 1.0 `cudaGraphLaunch` | 2.0 |
| Gemma 4 12B paged, main | none (`MLX_USE_CUDA_GRAPHS=0`) | 1341 direct kernel launches | 2.0 |
| Gemma 4 12B paged, this PR | 0 | 1.0 `cudaGraphLaunch` | 2.0 |

The Llama window also held one evaluated step and one capture at a tier crossing (674 `AddKernelNode`, 18 `Create`, 1 `Instantiate`).

Indicative timing with `--ctx-size` set (no pipeline), median decode tick, one instrumented build, n=1, off against on: 6.23 to 4.75 ms at one row, 9.06 to 7.76 ms at four, 12.0 to 10.9 ms at eight.

### 4.4 Tests

The three sources ran different filters at different commits, so their counts differ.

- **PR body, final head.** Core tests pass with CUDA graphs on (43) and with `MLX_USE_CUDA_GRAPHS=0` (29). `batch::scheduler` passes 349. Scoped clippy, `cargo fmt`, the default-features check and the `verify-*` contract list pass.
- **pr-reviewer, after c9b08f401.** Core filters `step_graph decode_graphs paged_v2 step_inputs engine::` passed 219, and 133 with `MLX_USE_CUDA_GRAPHS=0`. `scheduler_decode_graphs_tests --ignored` passed 18 of 18 on Llama f16, 4 of 4 on FP8, 2 of 2 on Gemma 3 1B, and 3 of 3 on Gemma 4 12B replay.
- **Security review.** `decode_graphs` 14 (both CUDA-graph modes), `step_graph` 15, `paged_v2` 96.

Not run: Gemma 4 above four rows, and the FP8 pool at 256 rows.

With #3692's stalled-engine detection merged in, a capture tick is one slower step and replayed ticks count as progress. With `--stall-timeout 3`, no stall was reported (capture took 10 ms on Llama and about 90 ms on Gemma 4).

## 5. Open items

### 5.1 #3695's list for #3668

| #3695 item | Outcome here |
|---|---|
| `params` (`pages_per_chunk`) host array in `launch_with_lse` | Still a host array. It is under 4096 bytes and host-resident, so it is keyed by content and held by the graph. |
| Cascade launch arrays | A graph step never takes the cascade launch (flat launch forced under `structure_active`). |
| FP8 `full_f32` scale constant | No specific change. A host-built constant under 4096 bytes is content-keyed by the general rule. No run exercised a checkpoint with a non-unit KV scale. |
| Sampler scalars passed by value | Folded into the key by `note_params`. Stochastic draws stay ineligible. |
| Staging layout not pinned per bucket | Not reserved per bucket (`reserve_elems` is still always 0). The layout is pinned to call order and hashed into the key instead, so a shifted layout is a different key, not a wrong replay. |
| Dense Gemma 4 per-row attend | Not rewritten. The dense path stays eager, and paged sliding is the default again. |

### 5.2 Known limits

- **Tier plan parallelism (MEDIUM).** With one long row among short ones on a multi-row graph step, the long row gets about 1/B of the heuristic's attention parallelism.
- **Gemma 4 paged vs graphs off, pinned 8 of 10 (MEDIUM).** Not attributed.
- **FP8 by default for the 31B (MEDIUM).** No run behind it. See section 3.
- **Paged stochastic Gemma 4 about 2% slower (MEDIUM).** n=2, inside noise, same sign.
- **Arena accounting (MEDIUM).** Graph buffers are outside the startup memory plan, and `held_bytes` omits encoder scratch.
- **Fresh-row write bypasses #1965's copy rule (LOW).** A fresh or recycled row is written in place on a graph step. No lazy reader that outlives the block's release was found on the decode path.
- **`OxideFusedAddRmsNorm` never replays (LOW).** It is opt-in and defines no `is_equivalent`, so a step that uses it never replays and graphs suspend after 64 misses.
- **`dense_caches_run_eagerly` is plain-cache only (LOW).** The Gemma 4 dense path cannot be reached in test builds (`cfg!(test)` forces paged sliding on).
- **Not built.** Capture happens at first use (second sighting), not at startup. There is no pipelined replay.

### 5.3 Docs against code

These differences were found while writing this report and are not fixed in the PR:

- **What the pre-launch comparison covers.** The PR body says each captured input's "device address, strides and size" is compared before each launch. `mismatch` compares only leaf addresses and the content-or-address flags. Strides and sizes are in the 64-bit signature, not compared directly. `docs/CONTINUOUS_BATCHING.md` says "device address" only, which matches the code.
- **What a graph holds.** `docs/CONTINUOUS_BATCHING.md` and the `StepGraphCapture` comment in the `device.h` overlay say a captured graph keeps every buffer its nodes read or write. `step_graph.cpp` drops the address-keyed leaves (slabs, weights, step-input buffer) from `held`, which is the slab-ownership fix. `step_graph.h` describes this correctly.
- **Failure handling.** The docs say a failed capture leaves the step to be evaluated. The code also fails the step and disables graphs on a fatal capture, disables after three non-fatal capture failures, and disables permanently at 48 or more captures with fewer replays than captures.
- **"For the process".** Docs and the PR body say a replay error disables graphs "for the process". `disabled` is a field of one engine's `DecodeGraphs`, so with several engines (router mode) the scope is per engine.
- **Gemma 4 bucketing.** Gemma 4 rows are not padded (`row_is_pooled` is false for layer-state rows), so its graphs are keyed per exact row count and tier ("two graphs per row count"). A Gemma 4 server cycling row counts reaches the 24-graph cap sooner than a padded family. `decode_graph_decline` checks the cap against the padded bucket while the engine checks the real row count. That is conservative only at the `MLXCEL_DECODE_GRAPH_MAX_BS` boundary.
- **Metrics.** Only replays, captures, graphs held and held bytes reach `/metrics`. Misses, parameter mismatches, evictions, suspensions, capture failures and verify mismatches are in `DecodeGraphStats` and the logs only.

### 5.4 Deferred to the B200 follow-up measurement issue

- Serving TPOT from `scripts/bench/serving_compare.py` (targets 12.0 ms at c=1, 8.5 ms at c=8, 10.5 ms at c=32) and the c=1, 8, 32 serving table.
- nsys over 25 s at c=8 on Gemma 4 31B NVFP4.
- Paged against dense sliding state with graphs, on the B200 and the 31B, including its FP8 pool and the stochastic-draw gap. This is the measurement that decides whether #3676's regression still holds.
- Pipelined replay (which would let multi-row ticks replay by default), a device-side random key for stochastic draws, startup capture of every bucket, and charging graph buffers to the startup memory plan.

No B200 measurement backs anything in this report.

## 6. Learning points

- **Capture where the nodes are made, not on the stream.** Deferring the encoder's commits reuses MLX's own node construction and dependency tracking, and it avoids capturing MLX's stream-ordered allocations and event records. It also gives a single place to add a dependency mode for `MLX_USE_CUDA_GRAPHS=0`.
- **Under deferred execution, "evaluated" is a promise.** Once `eval` has marked arrays evaluated and nothing has run, every error path has to either run what was captured or fail loudly. A quiet fallback to evaluation reads garbage as success.
- **A hash key needs a direct check on what a collision would break.** The 64-bit signature covers everything, but the thing a wrong replay would corrupt is the buffer addresses, so those are compared directly. Values a kernel takes by value are only safe where a caller notes them, which is why `verify` mode exists.
- **Not owning is part of correctness.** A graph that held pool slabs looked safer but forced MLX to copy slabs on every in-place write. Keying by address while leaving ownership with the pool keeps both replay and donation working.
- **Fewer launches did not make every case faster.** Replay removed most host launch cost but gave up the pipeline's overlap, and on a small model at four and eight rows the overlap was worth more. The default routing follows that measurement.
