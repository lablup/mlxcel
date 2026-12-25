# OpenXLA prefill in chunks, GB10 CUDA (2026-12-25)

Issue #4417. The OpenXLA prefill computed the whole context capacity in one call, so its time and scratch memory followed the capacity and not the prompt. It now runs 1024 tokens at a time against the KV cache. This page has the timings and memory before and after, the chunk-size comparison and the greedy check.

## Host

NVIDIA GB10 (sm_121, 121 GiB of unified memory), IREE 3.14.0, release build with `--features cuda,xla-iree`. "Before" is main at `49a8a6d62`. Prompts are token ids of real text, greedy, default precision. Every GPU command ran under `gpu-lock`.

The host was shared: other sessions were compiling, with a 1-minute load of 11 to 30, after a 30-minute wait for a quiet host. Before and after runs alternate, each in a new process. "First" is the first prefill of a process, which also allocates its buffers. Metal and ROCm were not run.

## Before and after

Server engine, 4 slots, seconds. Three processes per cell with three prefills each; the cell is the median of the second and third prefills of each process, with the range in brackets. Peak is the highest GPU memory `nvidia-smi` reported for the process, sampled during the prefill; with no process it is zero, so it is also the peak over the idle baseline, weights included. System memory is not used for this because other sessions moved it by tens of GiB.

| Checkpoint, capacity | Prompt | Before | After | First, before | First, after | Peak before | Peak after |
|---|---|---|---|---|---|---|---|
| ministral-3-3b-instruct-2512-4bit, 1024 | 512 | 0.46 (0.45 to 0.50) | 0.46 (0.45 to 0.47) | 0.51 | 0.52 | 9.1 GiB | 9.1 GiB |
| ministral-3-3b-instruct-2512-4bit, 2048 | 512 | 1.00 (0.95 to 1.10) | 0.49 (0.48 to 0.50) | 1.09 | 0.58 | 10.2 GiB | 9.6 GiB |
| ministral-3-3b-instruct-2512-4bit, 4096 | 512 | 2.54 (2.48 to 2.74) | 0.68 (0.66 to 0.74) | 2.82 | 0.87 | 14.6 GiB | 11.6 GiB |
| ministral-3-3b-instruct-2512-4bit, 4096 | 4079 | 2.55 (2.45 to 2.85) | 2.69 (2.57 to 3.02) | 2.56 | 2.66 | 14.7 GiB | 11.7 GiB |
| llama-3.2-1b-instruct-4bit, 4096 | 512 | 1.29 (1.24 to 2.22) | 0.36 (0.33 to 0.41) | 1.36 | 0.41 | 7.3 GiB | 4.8 GiB |
| llama-3.2-1b-instruct-4bit, 4096 | 4079 | 1.32 (1.27 to 1.56) | 1.34 (1.31 to 1.44) | 1.27 | 1.30 | 7.4 GiB | 4.9 GiB |
| gemma-4-e4b-it-4bit, 4096 | 512 | 2.56 (2.52 to 2.58) | 0.67 (0.66 to 0.68) | 2.84 | 0.84 | 16.8 GiB | 15.3 GiB |
| gemma-4-e4b-it-4bit, 4096 | 4079 | 2.58 (2.55 to 2.96) | 2.69 (2.51 to 2.77) | 2.57 | 2.70 | 16.8 GiB | 15.3 GiB |

The 16748-token prompt at capacity 16896, median and range:

| Engine | Prefills | Before | After | Peak before | Peak after |
|---|---|---|---|---|---|
| Server | first of a process, three processes | 36.0 s (33.6 to 37.8) | 36.3 s (36.2 to 36.4) | 62.7 GiB | 24.4 GiB |
| Server | second and third of one process | 32.5 and 34.3 s | 38.0 and 38.5 s | 76.1 GiB | 24.4 GiB |
| `mlxcel generate` | first of a process, three processes | 33.1 s (32.7 to 44.8) | 37.7 s (37.0 to 37.9) | 63.4 GiB | 15.1 GiB |

The chunks cost about 15% on this prompt, except on the first prefill of a server process. In the `nsys` trace of that case the one-pass graph spent 7.8 s allocating its 52 GiB of scratch. The "after" values of the second row are from the chunk-size runs below. The host had too little free memory for a full set of one-pass runs in one block, so the "before" runs are spread over the day, and one of them was stopped in the decode by a guard on the host's free memory, after its prefill had been timed.

`mlxcel generate`'s engine, one sequence, capacity 4096, 512-token prompt: 2.52 s (2.42 to 2.86) before and 0.66 s (0.64 to 0.68) after, with a peak of 12.9 and 9.9 GiB.

`mlxcel-server` itself answered a 498-token `/v1/completions` request for one token at capacity 4096 in 2.58 s before (five requests, 2.49 to 2.70) and 0.70 s after (0.68 to 0.71). The 16-token replies are identical.

A 512-token prefill used to take twice as long at 2048 and five times as long at 4096 as at 1024. Now it takes 1.1 and 1.5 times as long, because each chunk still scores against the whole cache. A prompt that fills capacity 4096 is 2 to 5% slower at the median, with overlapping ranges.

### Decode

Tokens/s over 16 steps after the prefill, all rows of the server engine active, capacity 4096. Median and range of the same processes.

| Checkpoint, engine | Prompt | Before | After |
|---|---|---|---|
| ministral-3-3b-instruct-2512-4bit, server | 512 | 5.76 (3.99 to 6.05) | 5.47 (4.99 to 5.75) |
| ministral-3-3b-instruct-2512-4bit, server | 4079 | 5.59 (4.45 to 5.98) | 5.59 (4.16 to 5.78) |
| ministral-3-3b-instruct-2512-4bit, `mlxcel generate` engine | 512 | 3.91 (3.82 to 4.09) | 3.86 (3.80 to 3.94) |
| gemma-4-e4b-it-4bit, server | 512 | 4.37 (3.67 to 4.58) | 4.47 (4.19 to 4.90) |
| gemma-4-e4b-it-4bit, server | 4079 | 4.43 (3.68 to 4.65) | 4.62 (3.84 to 5.05) |
| llama-3.2-1b-instruct-4bit, server | 512 | 16.73 (11.51 to 17.90) | 16.64 (14.24 to 17.84) |
| llama-3.2-1b-instruct-4bit, server | 4079 | 14.06 (12.05 to 18.72) | 16.81 (15.27 to 17.91) |

The decode graphs do not change and every pair of ranges overlaps.

## Capacity 32768

Ministral 3 3B now completes a prompt of more than 16384 tokens at capacity 32768, where the one-pass graph reserved a single 194 GiB buffer.

| Path | Prompt | Prefill | Reply |
|---|---|---|---|
| `mlxcel generate` | 17270 tokens | 67.2 s | 48 tokens, coherent |
| `mlxcel-server`, `/v1/completions` | 16735 tokens | 66.9 s for one token | 48 tokens, coherent |

The server process used 40 GiB during the prefill and 60 GiB during the decode, whose step holds the four-slot KV cache twice. The decode graph did not change. A first server attempt was stopped by the test's own guard, which ends a run when the host has less than 8 GiB left.

## Chunk size

One process per cell, seconds, median of the second and third prefill. The build is the one that landed except for the zeroing of a reused cache.

| Checkpoint, capacity | Prompt | One pass | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| ministral-3-3b-instruct-2512-4bit, 2048 | 512 | 0.97 | | 0.32 | 0.55 |
| ministral-3-3b-instruct-2512-4bit, 2048 | 2047 | 0.98 | | 1.36 | 1.14 |
| ministral-3-3b-instruct-2512-4bit, 4096 | 512 | 2.49 | 0.44 | 0.40 | 0.64 |
| ministral-3-3b-instruct-2512-4bit, 4096 | 4095 | 2.55 | 3.51 | 3.25 | 2.58 |
| ministral-3-3b-instruct-2512-4bit, 16896 | 512 | | | 1.13 | 2.36 |
| ministral-3-3b-instruct-2512-4bit, 16896 | 16748 | 33.42 | | 41.42 | 38.28 |
| gemma-4-e4b-it-4bit, 4096 | 512 | 2.52 | | 0.42 | 0.64 |
| gemma-4-e4b-it-4bit, 4096 | 4095 | 2.50 | | 3.20 | 2.56 |
| llama-3.2-1b-instruct-4bit, 4096 | 512 | 1.26 | | 0.20 | 0.36 |
| llama-3.2-1b-instruct-4bit, 4096 | 4095 | 1.26 | | 1.54 | 1.39 |

The default is 1024. A chunk of 512 is about 0.2 s faster on a short prompt at capacities 2048 and 4096 (1.2 s at 16896), but it makes a prompt that fills a 4096 capacity 22 to 28% slower than one pass, where 1024 stays within 1 to 11%. 256 loses to 512 on both prompts.

A prompt that fills its capacity still pays for the chunks: 17% at capacity 2048 and about 15% at 16896. `nsys` on the full prompts shows two causes. The matmuls have fewer rows per call, and the IREE CUDA pool returns the scratch buffer to the driver after every call and maps it again for the next one, about 90 ms per chunk of 512 at capacity 4096.

## Where the memory goes

Transient memory that the compiler reserves for one prefill call (`iree-compile --compile-to=stream`, `sm_121`):

| Graph, capacity | Before | After, main | After, head |
|---|---|---|---|
| ministral-3-3b-instruct-2512-4bit server, 4096 | 3.45 GB | 0.90 GB | 12 KB |
| gemma-4-31b-it-4bit server, 4096 | 3.71 GB | 1.10 GB | 22 KB |
| gemma-4-e2b-it-4bit server, 4096 | 1.15 GB | 0.33 GB | 6 KB |
| ministral-3-3b-instruct-2512-4bit CLI, 32768 | 208 GB (194 GiB) | 6.84 GB | 0.5 MB |

- **Scores.** One call scores the chunk against the whole cache, so its scratch grows linearly with the capacity and not with its square.
- **Output head.** The server layout holds the head as `[V, H]`, and the old graph made a transposed f16 copy of it on every prefill (805 MB on Ministral 3 3B). `prefill.head` contracts it in place. One-pass prefills keep the copy: capacities up to 1024 and the model families listed in the crate README.
- **Mask.** The causal mask of a global layer is a function of the indices plus a vector along the keys. A `[chunk, keys]` mask tensor did not fuse into the score matmul and cost one more pass over the scores per layer, 0.55 s of GPU time for a 4095-token prompt.

The prefill is still one compiled module. Its artifact and compile time, one compile each on the shared host, went from 4.58 MB in 5.1 s to 4.62 MB in 3.2 s on Ministral 3 3B, from 25.91 MB in 9.3 s to 25.97 MB in 13.9 s on Gemma 4 31B, and from 28.09 MB in 10.4 s to 28.18 MB in 10.7 s on Gemma 4 E2B.

## Greedy output

48 greedy tokens before and after, capacity 1536:

| Checkpoint | Covers | Result |
|---|---|---|
| llama-3.2-1b-instruct-4bit, 1088 tokens | dense | exact |
| ministral-3-3b-instruct-2512-4bit, 1088 tokens | dense | one near-tie at step 2: same top two, margins 0.0010 and 0.0016 logits; the other 47 steps match |
| gemma-3-1b-it-4bit, 1088 tokens | sliding window | exact |
| gemma-4-e2b-it-4bit, 1088 tokens | KV sharing, per-layer inputs | exact |
| gemma-4-e4b-it-4bit, 1088 tokens | KV sharing, per-layer inputs | exact |
| qwen2-vl-2b-instruct-4bit, one image and a long prompt | embeddings entry, M-RoPE | same 48 tokens |
| gemma-3-4b-it-4bit, one image and a long prompt | bidirectional image mask, still one pass | same 48 tokens |

Text rows use `xla_traj_dump` before and `xla_oracle_check` after, which feeds the reference token after a near-tie. Image rows compare the text of `mlxcel generate`.
