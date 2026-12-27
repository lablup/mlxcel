# OpenXLA prefill in chunks, GB10 CUDA (2026-12-25)

Issue #4417. The OpenXLA prefill computed the whole context capacity in one call, so its time and scratch memory followed the capacity and not the prompt. It now runs 1024 tokens at a time against the KV cache. This page has the timings and memory before and after, the chunk-size comparison and the greedy check.

## Host

NVIDIA GB10 (sm_121, 121 GiB of unified memory), IREE 3.14.0, release build with `--features cuda,xla-iree`. "Before" is main at `49a8a6d62`. Prompts are token ids of real text, greedy, default precision. Every GPU command ran under `gpu-lock`.

The host was shared: other sessions were compiling, with a 1-minute load of 11 to 30, after a 30-minute wait for a quiet host. Before and after runs alternate, each in a new process. "First" is the first prefill of a process, which also allocates its buffers. Metal and ROCm were not run.

The sections up to "Greedy output" describe #4417. Since #4469 the chunks of one prefill keep their scratch buffer, and a prompt that fills its capacity no longer pays for mapping it again: see [Scratch kept across the chunks](#scratch-kept-across-the-chunks-4469).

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

## Scratch kept across the chunks (#4469)

IREE's CUDA pool returned the scratch buffer to the driver after every chunk and mapped it again for the next one. The pool now keeps it until the prefill ends and is trimmed then. The crate README has the limit and the trim points.

GB10, 2026-12-27 and 28, IREE 3.14.0. The host was shared again: the 1-minute load at the start of a run was 6 to 30, because other sessions were building. Before and after are main at `c321efc5c` without and with the change, in alternating order, each run in a new process. The engine tables come from the first version of the change, which sized the limit for one capacity. The server runs with the default settings use the final version, which counts every bucket; the limit for a single capacity is the same in both. No counted run started with less than 35 GiB of available memory, and swap traffic was at most 45 MiB in and 164 MiB out per run.

### How much of the slowdown was the pool

Measured before the change was written, on main at `86f0b7d55`, with a development build that can set the pool limit. Ministral 3 3B 4-bit, server engine, second and later prefills of three processes, seconds, median and range.

| Capacity, prompt | Chunks, default pool | Chunks, scratch kept | One pass, default pool | One pass, scratch kept |
|---|---|---|---|---|
| 2048, 512 | 0.47 (0.46 to 0.48) | 0.47 (0.46 to 0.49) | 0.93 (0.91 to 0.93) | 0.84 (0.83 to 0.85) |
| 2048, 2047 | 0.93 (0.92 to 0.99) | 0.87 (0.86 to 0.90) | 0.93 (0.91 to 0.94) | 0.83 (0.83 to 0.87) |
| 4096, 512 | 0.63 (0.63 to 0.65) | 0.66 (0.64 to 0.67) | 2.52 (2.49 to 2.63) | 2.23 (2.19 to 2.33) |
| 4096, 4079 | 2.56 (2.53 to 2.74) | 2.33 (2.23 to 2.36) | 2.53 (2.49 to 2.61) | 2.24 (2.22 to 2.30) |
| 16896, 16748 | 38.0 (35.8 to 39.5) | 32.6 (32.4 to 34.0) | 38.9, one first prefill | not run |

- **2048 and 4096.** On this main the chunks are no longer measurably slower than one pass on a full prompt. The pool costs them 0.06 s (6%) and 0.23 s (9%). One pass pays a little more, 0.10 s and 0.29 s. With the scratch kept on both sides the chunks are 0.04 s and 0.09 s slower, which leaves the smaller matmuls as the cause.
- **16896.** The pool costs the chunks 5.4 s (14%). That covers the whole slowdown of about 4.6 s against the two repeated one-pass prefills of #4417 (32.5 and 34.3 s). This main has no repeated one-pass prefill to compare: the process reached 90 GiB of host memory in its first prefill, a guard stopped it when the host had less than 8 GiB left, and it was not tried again.
- `nsys` at 4096 with 4079 tokens shows that the setting reaches the pool: allocations take 249 ms with the default and 51 ms with the scratch kept, all of it in the first chunk.

### Before and after

Seconds, median and range of the second and later prefills.

| Checkpoint, engine, capacity | Prompt | Before | After | Peak before | Peak after |
|---|---|---|---|---|---|
| ministral-3-3b-instruct-2512-4bit, server, 2048 | 512 | 0.47 (0.46 to 0.49) | 0.48 (0.46 to 0.49) | 9.6 GiB | 9.6 GiB |
| ministral-3-3b-instruct-2512-4bit, server, 2048 | 2047 | 0.94 (0.93 to 0.96) | 0.89 (0.86 to 0.91) | 9.6 GiB | 9.6 GiB |
| ministral-3-3b-instruct-2512-4bit, server, 4096 | 512 | 0.65 (0.62 to 0.68) | 0.65 (0.63 to 0.79) | 11.6 GiB | 11.6 GiB |
| ministral-3-3b-instruct-2512-4bit, server, 4096 | 4079 | 2.58 (2.50 to 2.62) | 2.29 (2.26 to 2.37) | 11.6 GiB | 11.6 GiB |
| ministral-3-3b-instruct-2512-4bit, server, 16896 | 512 | 2.29 (2.20 to 2.31) | 2.22 (2.18 to 2.23) | 24.4 GiB | 24.4 GiB |
| ministral-3-3b-instruct-2512-4bit, server, 16896 | 16748 | 36.7 (36.3 to 38.2) | 32.6 (32.3 to 32.9) | 24.4 GiB | 24.4 GiB |
| ministral-3-3b-instruct-2512-4bit, `mlxcel generate`, 4096 | 512 | 0.63 (0.62 to 0.64) | 0.63 (0.62 to 0.65) | 9.9 GiB | 10.0 GiB |
| ministral-3-3b-instruct-2512-4bit, `mlxcel generate`, 4096 | 4079 | 2.52 (2.46 to 2.71) | 2.26 (2.24 to 2.29) | 10.4 GiB | 10.4 GiB |
| ministral-3-3b-instruct-2512-4bit, `mlxcel generate`, 16896, first prefill | 16748 | 37.0 (36.8 to 37.3) | 32.6 (32.4 to 33.0) | 15.1 GiB | 15.1 GiB |
| gemma-4-e4b-it-4bit, server, 4096 | 512 | 0.65 (0.64 to 0.65) | 0.64 (0.63 to 0.66) | 15.3 GiB | 15.3 GiB |
| gemma-4-e4b-it-4bit, server, 4096 | 4079 | 2.52 (2.44 to 2.55) | 2.37 (2.35 to 2.42) | 15.3 GiB | 15.3 GiB |
| llama-3.2-1b-instruct-4bit, server, 4096 | 512 | 0.32 (0.31 to 0.33) | 0.33 (0.32 to 0.36) | 4.8 GiB | 4.8 GiB |
| llama-3.2-1b-instruct-4bit, server, 4096 | 4079 | 1.29 (1.28 to 1.30) | 1.09 (1.05 to 1.10) | 4.9 GiB | 4.9 GiB |

The 512-token row at 4096 has ten process pairs with six repeated prefills each. The difference of the paired medians is 5 ms (-16 to 34 ms), so a prompt of one chunk neither gains nor loses. The trim at the end of a prefill takes about 20 ms, and the default pool spends a similar time on releasing the scratch during later calls.

A decode step of the server engine allocates new K/V for all rows from the same pool, so it gains too. Tokens/s over all four rows, 16 steps (8 at 16896):

| Checkpoint, engine, capacity | Prompt | Before | After |
|---|---|---|---|
| ministral-3-3b-instruct-2512-4bit, server, 4096 | 4079 | 6.07 (5.40 to 6.14) | 10.23 (9.91 to 10.33) |
| ministral-3-3b-instruct-2512-4bit, server, 16896 | 512 | 1.62 (1.33 to 1.84) | 2.36 (2.30 to 2.44) |
| gemma-4-e4b-it-4bit, server, 4096 | 4079 | 4.86 (4.66 to 4.94) | 7.70 (7.62 to 7.79) |
| llama-3.2-1b-instruct-4bit, server, 4096 | 4079 | 18.7 (15.8 to 19.1) | 36.3 (35.7 to 37.1) |
| ministral-3-3b-instruct-2512-4bit, `mlxcel generate`, 4096 | 4079 | 3.94 (3.91 to 3.98) | 3.99 (3.84 to 4.09) |

The idle GPU memory of the process after a prefill, a decode and a failed prefill is the same as before in all of these runs, to the MiB.

`mlxcel-server` with Ministral 3 3B over `/v1/completions`, median and range. The default settings load the capacity buckets 256 and 4096, and a 3887-token prompt runs in the second one. Two processes per cell at the default settings, one at 16896.

| Setting | Prompt | One token, before | One token, after | Decode tokens/s, before | Decode tokens/s, after |
|---|---|---|---|---|---|
| default | 3887 | 2.38 s (2.32 to 2.40) | 2.19 s (2.17 to 2.21) | 1.66 (1.27 to 1.75) | 2.71 (2.65 to 2.73) |
| `MLXCEL_XLA_CONTEXT_CAPACITY=16896` | 16687 | 35.0 s (34.4 to 35.5) | 30.5 s (30.5 to 30.5) | 0.52 (0.50 to 0.52) | 0.70 (0.69 to 0.71) |

Decode is one request of 48 tokens here, so one of the four rows is in use. The replies are identical before and after. The idle GPU memory of the server is the same to the MiB after a prefill, a decode, four requests at once, a client that disconnected and 30 more requests: 11034 to 11066 MiB with the default settings, 21263 to 21295 MiB at 16896. The highest GPU memory of the whole session with the default settings, decode included, is 14.8 GiB in both builds.

48 greedy tokens after a prompt of four chunks at capacity 4096 are exact against the build before the change, with `xla_traj_dump` and `xla_oracle_check`: ministral-3-3b-instruct-2512-4bit (3887 tokens), gemma-4-e4b-it-4bit (3809) and llama-3.2-1b-instruct-4bit (3729).
