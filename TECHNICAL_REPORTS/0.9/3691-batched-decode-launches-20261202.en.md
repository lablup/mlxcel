# Technical Report: PR #3691 - Batched RoPE and paged KV write launches in batched decode

**Date**: 2026-12-02
**Status**: Merged (closes #3665, part of epic #3671)
**Languages**: Rust, C++ (bridge and a CUDA JIT kernel)
**Risk Level**: Medium. It changes the CUDA batched decode path: RoPE kernel selection and a new in-place indexed KV write. Metal, ROCm and CPU keep the per-row code by default.

## Summary

On CUDA, batched decode now issues one RoPE launch per layer for the whole batch. On the pooled paged path it also issues one KV write launch per side per slab. Before, each row cost a slice, an op and a concatenate. A backend gate, `MLXCEL_BATCHED_DECODE_LAUNCHES`, defaults on for CUDA only, and the per-row code remains the Metal path and the fallback.

On GB10 with Gemma 4 12B at c=8, RoPE launches per step drop from 689 to 97, the c=1 count. On the pooled paths, copies per step drop from 1661 to 515 (Llama 3.1 8B) and from 2028 to 214 (Gemma 4 with `MLXCEL_PAGED_SLIDING=1`). Greedy output matches `main` except at near-ties. The near-ties are traced to a one-ulp bf16 difference between MLX's general and single-row RoPE kernels.

## 1. Problem

An nsys profile of Gemma 4 31B NVFP4 serving on B200 (#3650) showed small per-row kernels dominating the launch count. The kernels were `copy_v`, `copy_gg_nd`, `rope_single`, `rms_norm_small` and `gather`, and their number grew linearly with the batch.

`fast_rope_batched` sliced the batch into rows, called the scalar-offset RoPE per row and concatenated the results. It did this because of the transposed `[B, H, 1, D]` decode tensor:
- On that tensor the batch stride equals the sequence stride.
- Metal's RoPE kernel then assigns position `offset + b` to row `b`.

The pooled paged decode appended K and V with two slices and two writes per row per layer.

## 2. Design

### 2.1 Array-offset RoPE

MLX's `fast::rope` already accepts a `[B]` offset array, and the CUDA kernel indexes each axis by its own stride. The bridge now exposes this overload as `fast_rope_offsets` and `fast_rope_offsets_with_freqs`.

Where the gate holds, three functions use it:
- `fast_rope_batched`;
- `fast_rope_batched_with_freqs`;
- `apply_proportional_rope_batched` for full-head input, which is Gemma 4's full-attention decode.

Each one makes `x` contiguous so the batch stride differs from the sequence stride, builds one int32 offsets array for the step and makes one call. `B == 1` keeps the scalar path.

### 2.2 Batched paged KV write

`PagedBlockPool::write_decode_rows` runs in two stages.

First it does each row's host bookkeeping exactly as `write_prefill` does:
- window settle;
- `append_tokens(1)`;
- span presize;
- copy-on-write of a block another sequence still references.

Then it collects `(batch row, slab row)` pairs per slab and moves the tensor data with one in-place indexed write per side per slab.

A row is eligible when all of these hold:
- the pool is FP16;
- the in-place write is enabled;
- its target block is already owned and exclusive;
- the slot geometry matches.

Other rows use the existing per-row `write_block` in the same step. `paged_decode_rows` uses this path for `B > 1`, and falls back to its per-row loop when two rows share one sequence state.

MLX `scatter` returns a new array, which would copy the full slab every step. The write therefore uses a new primitive, `InplaceScatterRows` (`mlxcelverse/kernels/kv_inplace_scatter.{h,cpp}`):
- Its output shares the destination buffer, like the existing in-place slice write.
- A JIT CUDA kernel copies the raw row bits for each pair, for 1-, 2- and 4-byte element types.
- It registers the source and the pairs as inputs, so the graph orders it against the step's producers.
- The fused paged read that follows depends on its output.

### 2.3 What needed no code

- **q/k norm**: the Gemma 4 batched decode already normalizes q, k and v on the whole batch tensor before any split. nsys shows 339 `rms_norm` launches per step at every batch size, on both arms.
- **K == V write once**: in Gemma 4 only the raw projection is shared. After that, K gets `k_norm` and RoPE while V gets `v_norm`, so they differ and are written separately.
- **MTP verify**: the per-row RoPE loops in `gemma4.rs` serve `L > 1` verify and are unchanged.

### 2.4 Interaction with #3676

#3676 merged after this issue was written. It made dense per-sequence caches the CUDA default for Gemma 4. On CUDA the batched paged write therefore runs by default only for the pooled families: Llama 3, Qwen 2/2.5/3, Helium and their VLMs. Gemma 4 uses it with `MLXCEL_PAGED_SLIDING=1`.

On the dense Gemma 4 path, the per-row attend (row slices and output concatenate in `attend_batched_rows`) remains, so copies there still scale with the batch. Removing that is left to #3667/#3668.

### 2.5 Gating

`batched_decode_launches_from(env, backend)` accepts 1/true/on/yes and 0/false/off/no, and otherwise returns `backend == Cuda`. A test walks `GpuBackendKind::ALL`.

The indexed write kernel is compiled only for CUDA, and `inplace_scatter_rows_available()` is false elsewhere. A forced gate on Metal therefore still writes per row.

## 3. Validation (GB10, sm_121)

### 3.1 Launch counts per decode step

Counts are divided by the forward steps, using one greedy `arg_reduce` per step.

Gemma 4 12B 4-bit, default CUDA:

| arm | c | steps | rope/step | copy/step | kv_scatter/step | rms_norm/step | launches/step | GPU ms/step |
|---|---|---|---|---|---|---|---|---|
| main-aa52c2f6e | 1 | 137 | 97 | 106 | 0 | 339 | 1272 | 68.2 |
| 3665 | 1 | 137 | 97 | 106 | 0 | 339 | 1272 | 71.3 |
| main-aa52c2f6e | 8 | 144 | 689 | 2243 | 0 | 339 | 4816 | 105.0 |
| 3665 | 8 | 144 | 97 | 1058 | 0 | 339 | 3038 | 102.5 |
| main-aa52c2f6e | 32 | 295 | 1336 | 4528 | 0 | 338 | 8628 | 98.6 |
| 3665 | 32 | 168 | 97 | 3595 | 0 | 339 | 7852 | 118.3 |

Llama 3.1 8B 4-bit, pooled paged decode, c=8:

| arm | c | steps | rope/step | copy/step | kv_scatter/step | rms_norm/step | launches/step | GPU ms/step |
|---|---|---|---|---|---|---|---|---|
| main-aa52c2f6e | 8 | 144 | 459 | 1661 | 0 | 64 | 3288 | 67.5 |
| 3665 | 8 | 144 | 63 | 515 | 56 | 64 | 1722 | 63.0 |

Gemma 4 12B 4-bit with `MLXCEL_PAGED_SLIDING=1`, c=8:

| arm | c | steps | rope/step | copy/step | kv_scatter/step | rms_norm/step | launches/step | GPU ms/step |
|---|---|---|---|---|---|---|---|---|
| main-aa52c2f6e | 8 | 144 | 689 | 2028 | 0 | 339 | 4525 | 105.5 |
| 3665 | 8 | 144 | 97 | 214 | 81 | 339 | 2200 | 103.5 |

### 3.2 Greedy parity and the near-ties

All runs used 64 tokens at temperature 0. Results against `main`:
- Llama 3.1 8B, batched write active: 12/12 rows identical.
- Gemma 4 31B NVFP4, default path: 11/12 rows identical.
- Gemma 4 12B, paged path: 5 of the 8 distinct-prompt rows identical. The 4 same-prompt rows share one divergence.

Two control runs located the cause:
- With the gate off, the branch matched `main` everywhere.
- With the in-place write off (per-row writes, batched RoPE), the 12B divergences were unchanged. That places the cause in RoPE.

A bf16 unit test on Gemma 4's proportional table compares the two forms. They are bit-identical except one element at one ulp, and that element is the same distance from an f32 reference on both forms.

Every divergent token was a near-tie in `main`'s own logprobs: top-2 gaps of 0 to 0.375, where the bf16 logprob granularity is 0.125.

### 3.3 Serving (Gemma 4 31B NVFP4, one round)

`models/gemma-4-31b-it-nvfp4`, `--parallel 32 --ctx-size 32768`, random ~512-token prompts, 128 output tokens with `ignore_eos` (16 requests at c=1, 4c otherwise), one warmup request first. On this default CUDA path Gemma 4 rows are dense, so this table measures the batched RoPE change only.

Only round 1 completed, so n=1. After the branch arm, the kernel log showed one new `NV_ERR_NO_MEMORY` line (18:12:20, during that arm's c=32 cell; host-wide peak 81.6 GiB, against 83.4 GiB for the `main` arm). The run stopped there, per the rule of stopping after any NVRM out-of-memory event on this host. The host was shared with other sessions' workloads: the 1-minute load average was 4.3 at the start of the `main` arm and 2.3 at the start of the branch arm, with 109 and 104 GiB available. With n=1 on a shared host these numbers are indicative only. Within this noise neither direction is claimed, and they do not gate the merge. The c=1 cell is within the issue's 2% bound, though with n=1 that is not a measurement of it.

| c | ok/failed (main / branch) | TPOT median ms (main / branch, delta) | TTFT median ms (main / branch) | output tok/s (main / branch) |
|---|---|---|---|---|
| 1 | 16/0 / 16/0 | 155.0 / 156.9 (+1.2%) | 795 / 790 | 6.26 / 6.18 |
| 8 | 32/0 / 32/0 | 280.9 / 265.5 (-5.5%) | 3563 / 3484 | 26.12 / 27.54 |
| 32 | 128/0 / 128/0 | 536.9 / 477.7 (-11.0%) | 13236 / 12842 | 50.28 / 55.70 |

## 4. Deferred

These go to the B200 follow-up measurement issue:
- the per-step GPU time bound (c=32 within 1.5x of c=1);
- the B200 serving table;
- the nsys capture on the target checkpoint.

On GB10 with the default dense Gemma 4 path, per-step GPU time at c=32 is 1.66x that at c=1. The op that breaks the bound is the per-row dense attend.
