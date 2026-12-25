# Technical Report: PR #4449 - Process the OpenXLA prefill in chunks

**Date**: 2026-12-25
**Status**: Complete, report recorded before merge (closes #4417)
**Languages**: Rust, C, documentation
**Risk Level**: Medium (changes the prefill graph and the KV write of most OpenXLA models above a capacity of 1024; decode graphs and smaller capacities are unchanged)

## Executive Summary

The OpenXLA prefill computed the whole context capacity in one call, whatever the prompt length. On Ministral 3 3B a 512-token prompt took 2.54 s at capacity 4096, and at 32768 the graph reserved a 194 GiB buffer and could not run. The prefill now runs 1024 tokens at a time against the KV cache. The same short prompt takes 0.68 s, and prompts of more than 16384 tokens complete at 32768 through `mlxcel generate` and `mlxcel-server`.

## 1. Problem Statement

A one-pass prefill has `[heads, capacity, capacity]` attention scores and pads every prompt to the capacity. Time grew with the capacity, scratch memory with its square. The server graph also made a transposed copy of the output head on every prefill.

## 2. Measurements

Server engine, GB10, medians on a shared host. Ranges, the CLI, decode and the chunk-size comparison are in `docs/benchmark_results/xla-chunked-prefill-gb10-2026-12-25.md`.

| Checkpoint, capacity | Prompt | Before | After | Peak before | Peak after |
|---|---|---|---|---|---|
| ministral-3-3b-instruct-2512-4bit, 1024 | 512 | 0.46 s | 0.46 s | 9.1 GiB | 9.1 GiB |
| ministral-3-3b-instruct-2512-4bit, 2048 | 512 | 1.00 s | 0.49 s | 10.2 GiB | 9.6 GiB |
| ministral-3-3b-instruct-2512-4bit, 4096 | 512 | 2.54 s | 0.68 s | 14.6 GiB | 11.6 GiB |
| ministral-3-3b-instruct-2512-4bit, 4096 | 4079 | 2.55 s | 2.69 s | 14.7 GiB | 11.7 GiB |
| ministral-3-3b-instruct-2512-4bit, 16896 | 16748 | 36.0 s | 36.3 s | 62.7 GiB | 24.4 GiB |
| gemma-4-e4b-it-4bit, 4096 | 512 | 2.56 s | 0.67 s | 16.8 GiB | 15.3 GiB |
| llama-3.2-1b-instruct-4bit, 4096 | 512 | 1.29 s | 0.36 s | 7.3 GiB | 4.8 GiB |

The 16896 row is the first prefill of a process. Later prefills of the process, and `mlxcel generate`, are about 15% slower after the change.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Chunk of 256 | Rejected: slower than 512 on short and long prompts |
| Chunk of 512 | Rejected: 0.2 s faster on a 512-token prompt at capacities 2048 and 4096, but 22 to 28% slower than one pass on a prompt that fills capacity 4096 |
| **Adopted: chunk of 1024** | 1 to 11% slower than one pass on that full prompt, and 4 times faster on the short one |
| Mask as a `[chunk, keys]` tensor | Rejected: IREE runs its addition as a separate pass over the scores of every layer (0.55 s of GPU time per 4095-token prompt) |
| Split the scores into a block per attention head | Used only where the mask stays a `[chunk, keys]` tensor (windowed layers and the embeddings entry): the addition fuses, but the matmul is slower |
| **Adopted: index mask plus a key vector** | Both parts fuse into the score matmul |
| Overwrite the whole slot after the last chunk | Rejected: later chunks read the earlier ones from the slot |
| **Adopted: zero a reused slot first** | A masked NaN is still NaN, so stale rows must be finite |
| Chunk packed expert banks | Rejected: every call dequantizes the whole bank (#4418, #3591) |

## 4. Implementation

| File | Change |
|---|---|
| `emitter/prefill_plan.rs` | `Config::prefill_plan`: the chunk length, or the reason for one pass |
| `emitter/model_prefill_chunk.rs` | The chunk graph (`prefill.main`, `prefill_embeddings.main`) and `prefill.head` |
| `emitter/model.rs` | The layer code reads cached rows before the chunk's own |
| `csrc/xla_prefill_chunk.h` | Runs the chunks, writes their rows into the cache on the device, reads the logits once |
| `iree.rs` | Loads the entry points, puts the plan in the bundle identity, refuses a bias that attends past its chunk |

Paths are under `src/lib/mlxcel-xla/`. A slot is invalid from before the first chunk until the last chunk, the head and the readback have succeeded.

## 5. Verification

- An evaluator test compares chunked and one-pass K/V and logits within 2e-5 at lengths 1, chunk-1, chunk, chunk+1 and full capacity, on nine model shapes with stale rows in the cache. Another asserts that no tensor of a chunked graph has two capacity-sized axes.
- Device tests on `cuda` and `local-task`: chunk edges over a reused slot, a failure in the second chunk, the single-sequence engine, and a clean prompt after one that left NaN in the slot. The last one fails without the clearing. Embeddings prompts have a `local-task` test.
- 48 greedy tokens are identical on Llama 3.2 1B, Gemma 3 1B, Gemma 4 E2B and E4B, and with an image on Qwen2-VL 2B and Gemma 3 4B. Ministral 3 3B has one near-tie (margins under 0.002 logits).
- `local_task_gemma3_vlm_prefill_matches_mlx_mask` fails on this host with the same numbers on main (1.075e-3 against a bound of 1e-3).

## 6. Caveats and Follow-ups

- A prompt that fills its capacity is slower than before: 17% at 2048 and about 15% at 16896. Part of it is IREE returning its scratch buffer to the driver after every call.
- One-pass prefills remain for the families listed in the crate README. They keep the transposed head copy.
- An embeddings prompt still builds a `[capacity, capacity]` attention bias on the host.
- Packed projection weights in the prefill are #4418.
- Metal and ROCm were not run.
