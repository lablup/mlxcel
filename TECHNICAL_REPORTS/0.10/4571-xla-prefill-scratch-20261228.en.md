# Technical Report: PR #4571 - Keep the CUDA scratch buffer across the chunks of one OpenXLA prefill

**Date**: 2026-12-28
**Status**: Complete, report recorded before merge (closes #4469)
**Languages**: Rust, C, documentation
**Risk Level**: Medium (changes how the language model's CUDA device is created and how long its pool keeps memory; graphs and other backends are unchanged)

## Executive Summary

Since #4417 the OpenXLA prefill runs in chunks of 1024 tokens. IREE's CUDA memory pool returned the scratch buffer to the driver after every chunk and mapped it again for the next one. The pool now keeps it until the prefill ends. On Ministral 3 3B a prompt that fills capacity 16896 takes 32.6 s instead of 36.7 s, and one that fills 4096 takes 2.29 s instead of 2.58 s. A 512-token prompt, the memory peak and the idle memory do not change. The server's decode is faster too, because its K/V results come from the same pool.

## 1. Problem Statement

IREE 3.14.0's driver registry creates the CUDA driver with a `release_threshold` of 0. The pool then releases every free block at the next synchronization, and each chunk ends with one. How much of the slowdown of a full prompt this explained was unknown, because a one-pass prefill uses the same pool.

## 2. Measurements

GB10, shared host, medians. Ranges, more cells and the method are in `docs/benchmark_results/xla-chunked-prefill-gb10-2026-12-25.md`.

| Checkpoint, server engine, capacity | Prompt | Before | After |
|---|---|---|---|
| ministral-3-3b-instruct-2512-4bit, 2048 | 2047 | 0.94 s | 0.89 s |
| ministral-3-3b-instruct-2512-4bit, 4096 | 512 | 0.65 s | 0.65 s |
| ministral-3-3b-instruct-2512-4bit, 4096 | 4079 | 2.58 s | 2.29 s |
| ministral-3-3b-instruct-2512-4bit, 16896 | 16748 | 36.7 s | 32.6 s |
| gemma-4-e4b-it-4bit, 4096 | 4079 | 2.52 s | 2.37 s |
| llama-3.2-1b-instruct-4bit, 4096 | 4079 | 1.29 s | 1.09 s |

The pool costs the chunks 0.06 s at 2048, 0.23 s at 4096 and 5.4 s at 16896. At the two smaller capacities one pass loses a little more to the pool, and chunks and one pass take the same time with the default pool.

`mlxcel-server` with its default settings decodes one request at 2.71 tokens/s instead of 1.66.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Pass our own pool to the allocation call | Not possible: IREE 3.14.0's CUDA driver returns `UNIMPLEMENTED` |
| A limit that covers only the scratch | Rejected: the driver compares the limit with everything in the pool. After a decode the K/V are in it, and 8 GiB then had no effect at 16896 |
| No limit | Rejected: a one-pass prefill could leave tens of GiB in the pool |
| **Adopted: K/V of all rows and buckets plus 8 GiB** | Finite, and it still works after a decode |
| Limit from the first capacity bucket | Rejected in review: a default server opens the device with its 256 bucket, which has no chunks, so the server would have gained nothing |
| Trim when one bucket is idle | Rejected: a short request that ends in one bucket would empty the pool under a decode in another |
| **Adopted: trim when no bucket has work** | Also after a chunked prefill, after a failure and before a bucket allocates its K/V |

## 4. Implementation

| File | Change |
|---|---|
| `csrc/xla_local_task.c` | `xla_open_model_device` creates the CUDA driver with the registry's settings and the limit |
| `csrc/xla_iree.c`, `csrc/xla_prefill_chunk.h` | `xla_llama_trim_pool` and its calls |
| `csrc/xla_pool_probe.h` | Test support: reads the pool's reserved memory from the driver |
| `src/iree.rs` | `pool_bytes`, the limit, and `load_for_buckets` |
| `src/batch.rs`, `src/lib.rs` | The trim when a bucket set or a CLI generation has finished |

Paths are under `src/lib/mlxcel-xla/`.

## 5. Verification

- A device test runs a three-chunk prefill and one that fails in its third chunk, on a single engine and on a bucket. It checks that the pool keeps the scratch between chunks and gives it back afterwards. It fails with the limit set to 0, and its bucket case fails when the limit ignores the other buckets.
- The first version of that test passed without the change. It subtracted the driver's "used" counter, which can stay above what is reserved, and the unsigned result wrapped around. The probe now reads only the reserved memory, after a synchronization.
- 48 greedy tokens after a four-chunk prompt are exact on Ministral 3 3B, Gemma 4 E4B and Llama 3.2 1B.
- Idle GPU memory of `mlxcel-server` was read after a prefill, a decode, four requests at once, a client disconnect and 30 more requests. At each of these points it is the same before and after the change, to the MiB. The idle memory after a failed prefill was checked on the engine.

## 6. Caveats and Follow-ups

- While requests run, other allocations cannot use the kept memory. An image or audio encoder that starts during a decode has less free GPU memory, at most the limit minus the K/V in use. This was not tested on a nearly full discrete GPU.
- A ragged decode step holds the old and the new K/V of every row. At large capacities that exceeds the limit, so part of it is still mapped again in every step.
- A repeated one-pass prefill at 16896 was not measured, because the process reached 90 GiB of host memory.
- Metal and ROCm were not run.
