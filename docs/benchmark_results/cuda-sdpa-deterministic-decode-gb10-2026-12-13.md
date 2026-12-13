# Deterministic CUDA decode SDPA: cost, a grouped-query pass, and the default (GB10)

Issue lablup/mlxcel#3928 asked for a temperature-0 decode on CUDA that is reproducible without the throughput loss of `MLXCEL_SDPA_DETERMINISTIC=1`, and for a recommendation on the default. This record holds the measurements. The short version: the vector route gained a grouped-query first pass that gives the same bits as the upstream pass. Before it the switch cost 3 to 9 percent of decode throughput at 7K to 16K keys on the two models with four query heads per KV head; with it the switch is inside the null arm's range in 10 of 12 cells, 1.8 percent behind in one (Qwen3-4B at 3K keys) and 4 percent ahead in one (Llama-3.2-1B at a few hundred keys). No cuDNN engine with stream-K off is competitive. The recommendation is to keep the switch opt-in for now; the reasons are at the end.

## Setup

mlxcel `85a9a7f0e` plus the change for #3928, `--profile test-fast --features cuda`, MLX pin `5a48f9cc`. NVIDIA GB10 (sm_121, `MLX_CUDA_ARCHITECTURES=121`), 121 GiB unified memory, kernel 7.0.0-1019-nvidia, driver 580.178.04, CUDA 13.0, cuDNN 9.27.0. The host was shared: two other units were building and taking the GPU between this record's lock holds, so every GPU run here ran under `gpu-lock`, and the null arm is the measure of what that sharing does to a number. Checkpoints: `qwen3-1.7b-4bit` (16 query heads over 8 KV heads, head_dim 128, 28 layers), `qwen3-4b-4bit` (32 over 8, head_dim 128, 36 layers), `llama-3.2-1b-instruct-4bit` (32 over 8, head_dim 64, 16 layers), `Mellum2.1-12B-A2.5B-Thinking-MTP` bf16 (32 over 4, head_dim 128).

Raw records and the scripts are in `data/cuda-sdpa-deterministic-decode-gb10-2026-12-13/`.

## Where the vector route's time goes

`nsys` with `MLX_USE_CUDA_GRAPHS=0` (it does not attribute kernels launched from a captured graph, and it did not list cuDNN's decode engine at all), `mlxcel generate --profile`, a 15.3K to 15.9K token prompt and 60 generated tokens, one run per row:

| Model | First-pass kernel | Calls | Average per call | Median |
|---|---|---|---|---|
| Llama-3.2-1B | `kernel_sdpav_2pass_1` (upstream, one block set per query head) | 944 | 196.9 us | 192.7 us |
| Llama-3.2-1B | `kernel_sdpav_2pass_1_gqa` (one block set per KV head) | 944 | 170.4 us | 169.9 us |
| Llama-3.2-1B | the same, repeated in a second session | 944 | 172.7 us | 171.4 us |
| Llama-3.2-1B | the same with 4 key rows read ahead | 944 | 154.7 us | 153.0 us |
| Qwen3-4B | `kernel_sdpav_2pass_1` | 2124 | 332.3 us | 330.1 us |
| Qwen3-4B | `kernel_sdpav_2pass_1_gqa` | 2124 | 295.3 us | 294.4 us |
| Qwen3-4B | the same, repeated in a second session | 2124 | 296.8 us | 295.9 us |
| Qwen3-4B | the same with 4 key rows read ahead | 2124 | 301.1 us | 300.1 us |

The second pass is 2 to 3 us per call in every row. A decode step at 15.5K keys reads 32 MB of keys and values per layer on Llama-3.2-1B and 65 MB on Qwen3-4B, so the grouped pass moves about 190 and 220 GB/s, and 205 GB/s on Llama-3.2-1B with the read-ahead. GB10's memory bandwidth is 273 GB/s on paper, which leaves little for any kernel to gain: the route is bound by the read of the cache, not by its arithmetic. That is also why the grouped pass gains 11 to 14 percent and not the factor of 4 its read count suggests (the repeated reads of the upstream pass mostly hit the GPU's cache), and why reading ahead helps the head_dim 64 pass, whose rows are 128 bytes, and not the head_dim 128 one.

Two other fixed-order kernels were built, measured and dropped:

- A tiled pass (one thread per key for the scores, the softmax weights formed once per 256-key tile, one warp per key for the values). It needs a fraction of the instructions per key and was slower: 225.7 us per call on Llama-3.2-1B and 430.4 us on Qwen3-4B in the same profile, and 6 to 19 percent behind the default end to end at 7K to 16K keys in one round. One thread reading one key row puts 32 separate rows behind every load of a warp, and the read is what binds.
- The grouped pass over contiguous key runs instead of every 256th key. It changes the summation order, so it loses the bit-identity with the upstream pass, and one end-to-end round showed no gain over the strided grouped pass.

With graphs off the grouped route was ahead of the cuDNN default in the one profiled run per arm (130.5 against 126.6 tok/s on Llama-3.2-1B, 40.8 against 36.1 on Qwen3-4B). That is one run per arm under a profiler, so it is an observation and not a result, and the default configuration has graphs on.

## cuDNN engines with stream-K off

With the switch on, `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1` keeps decode on cuDNN with stream-K barred, `MLXCEL_SDPA_PLAN_SKIP=N` also bars the first N stream-K-off candidates, and `MLXCEL_SDPA_PLAN_DEBUG=1` prints the candidate tags. Decode graphs at 2826 and 15653 keys:

| Shape (query heads / KV heads / head_dim) | Candidates in the heuristics' order |
|---|---|
| 16/8/128, 32/4/128 | `eng8_k40=0_k41=2_k24=2_k38=1_k27=0` (stream-K), `eng8_k40=2_k41=1_k24=1_k38=0_k27=0` |
| 32/8/64 | `eng8_k40=0_k41=2_k24=2_k38=1_k27=0` (stream-K), `eng8_k40=3_k41=1_k24=1_k38=0_k27=0`, `eng8_k40=3_k41=0_k24=1_k38=0_k27=0`, `eng8_k40=2_k41=1_k24=1_k38=0_k27=0` |

So head_dim 128 has exactly one stream-K-off engine and head_dim 64 has three. The head_dim 64 decode graph's first engine is a stream-K engine too, and it gave 2 distinct outputs over 300 repeats of one call at 2826 keys in each process that measured it. That is a candidate cause for the Llama-3.2-1B variability that lablup/mlxcel#2174 recorded without one.

Per-call time of the decode call alone (`tests/cuda_sdpa_decode_bench.rs`, over 16 separate caches per shape so that a call finds its keys and values cold, the fastest of 7 batches of 200 calls across 2 processes per arm; "distinct" is the largest number of different outputs over 300 repeats of one call). The vector column is the grouped pass before the read-ahead.

| Shape | Keys | stream-K (default) | 1st stream-K-off | 2nd | 3rd | `sdpa_vector`, grouped pass |
|---|---|---|---|---|---|---|
| 16/8/128 | 2826 | 152 us, 2 distinct | 133 us, 1 distinct | none | none | 138 us, 1 distinct |
| 16/8/128 | 15653 | 557 us, 1 distinct | 582 us, 1 distinct | none | none | 556 us, 1 distinct |
| 32/8/64 | 2826 | 107 us, 2 distinct | 132 us, 1 distinct | 199 us, 1 distinct | 99 us, 1 distinct | 94 us, 1 distinct |
| 32/8/64 | 15653 | 295 us, 1 distinct | 616 us, 1 distinct | 704 us, 1 distinct | 514 us, 1 distinct | 422 us, 1 distinct |
| 32/4/128 | 2826 | 82 us, 2 distinct | 100 us, 1 distinct | none | none | 148 us, 1 distinct |
| 32/4/128 | 15653 | 355 us, 4 distinct | 554 us, 1 distinct | none | none | 486 us, 1 distinct |

No stream-K-off engine was faster than the vector route at 15.6K keys, and each was 1.0 to 2.4 times the stream-K engine's time there. At 2.8K keys the differences are inside this bench's noise, except the 32/4/128 shape (Mellum's), where the one stream-K-off engine was ahead of the vector route (100 against 148 us); that cell was not followed up end to end. Selecting a cuDNN engine per shape therefore has nothing to select at long context, which is where the cost was.

The same bench across the three decode routes, one process per arm (the host was building at the time, so read differences under about 20 percent as noise):

| Shape | Keys | cuDNN stream-K (default) | `sdpa_vector`, upstream pass | `sdpa_vector`, grouped pass |
|---|---|---|---|---|
| 16/8/128 | 300 | 29 us, 2 distinct | 43 us, 1 distinct | 44 us, 1 distinct |
| 16/8/128 | 1000 | 135 us, 1 distinct | 72 us, 1 distinct | 77 us, 1 distinct |
| 16/8/128 | 2826 | 142 us, 2 distinct | 145 us, 1 distinct | 124 us, 1 distinct |
| 16/8/128 | 7366 | 311 us, 1 distinct | 305 us, 1 distinct | 270 us, 1 distinct |
| 16/8/128 | 15653 | 447 us, 1 distinct | 571 us, 1 distinct | 464 us, 1 distinct |
| 32/8/128 | 300 | 39 us, 1 distinct | 50 us, 1 distinct | 31 us, 1 distinct |
| 32/8/128 | 1000 | 52 us, 1 distinct | 85 us, 1 distinct | 90 us, 1 distinct |
| 32/8/128 | 2826 | 154 us, 1 distinct | 148 us, 1 distinct | 138 us, 1 distinct |
| 32/8/128 | 7366 | 280 us, 1 distinct | 364 us, 1 distinct | 242 us, 1 distinct |
| 32/8/128 | 15653 | 445 us, 1 distinct | 593 us, 1 distinct | 452 us, 1 distinct |
| 32/8/64 | 300 | 26 us, 1 distinct | 24 us, 1 distinct | 28 us, 1 distinct |
| 32/8/64 | 1000 | 60 us, 1 distinct | 94 us, 1 distinct | 78 us, 1 distinct |
| 32/8/64 | 2826 | 89 us, 2 distinct | 128 us, 1 distinct | 106 us, 1 distinct |
| 32/8/64 | 7366 | 159 us, 2 distinct | 293 us, 1 distinct | 135 us, 1 distinct |
| 32/8/64 | 15653 | 286 us, 1 distinct | 474 us, 1 distinct | 263 us, 1 distinct |
| 32/4/128 | 300 | 35 us, 1 distinct | 28 us, 1 distinct | 27 us, 1 distinct |
| 32/4/128 | 1000 | 47 us, 2 distinct | 70 us, 1 distinct | 79 us, 1 distinct |
| 32/4/128 | 2826 | 82 us, 2 distinct | 144 us, 1 distinct | 130 us, 1 distinct |
| 32/4/128 | 7366 | 164 us, 1 distinct | 239 us, 1 distinct | 213 us, 1 distinct |
| 32/4/128 | 15653 | 217 us, 4 distinct | 426 us, 1 distinct | 307 us, 1 distinct |

An op-level number is not a decode number: each of these calls pays an evaluation and a synchronization, which a decode step does not. The 32/4/128 rows are the reason the recommendation below is careful about eight query heads per KV head: there the vector route is behind the stream-K engine at every length past 1000 keys in this bench.

## End to end

`mlxcel generate --profile --temp 0 --no-chat-template -n 200` on a raw-text prompt, reading the `Decode:` rate (the decode loop alone; the plain `[Generated ...]` line times the prefill too and is not used). Every run is a fresh process. A round runs each arm once plus a repeat of the default arm (the null arm, same binary and environment) in an order rotated by one position per round; one round of all 12 cells ran inside one `gpu-lock` hold, and there are 5 rounds. The driver is `scripts/generate_env_ab_rounds.py`. Arms:

- `default`: cuDNN, stream-K.
- `switch, upstream pass`: `MLXCEL_SDPA_DETERMINISTIC=1 MLXCEL_SDPA_VECTOR_GQA=0`, which is the switch as it was before this change.
- `switch, grouped pass`: `MLXCEL_SDPA_DETERMINISTIC=1`.

Cells are the median of the 5 paired per-round deltas in percent, with the range. The first three delta columns are against `default`; the last pairs the two switch arms with each other.

| Model | Keys | default tok/s | null arm | switch, upstream pass | switch, grouped pass | grouped against upstream |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 262 to 462 | 176.3 | +0.2 (-2.6 to +0.6) | +1.0 (-2.8 to +1.5) | +0.9 (-6.7 to +1.7) | -0.5 (-4.0 to +0.4) |
| Qwen3-1.7B | 3090 to 3290 | 141.5 | -0.7 (-1.4 to +0.2) | +0.9 (-1.2 to +5.4) | +0.5 (-1.4 to +1.5) | -0.2 (-6.5 to +1.8) |
| Qwen3-1.7B | 7794 to 7994 | 101.8 | -0.3 (-0.9 to +0.8) | +1.3 (-0.1 to +5.4) | +0.9 (-2.2 to +5.0) | -0.4 (-3.4 to +2.4) |
| Qwen3-1.7B | 15877 to 16077 | 73.8 | +0.0 (-0.6 to +2.3) | -0.3 (-0.6 to +2.8) | +0.4 (-1.2 to +2.4) | -0.4 (-0.6 to +1.8) |
| Qwen3-4B | 262 to 462 | 81.0 | -0.1 (-0.5 to +10.1) | +0.4 (-4.4 to +11.7) | -0.0 (-4.8 to +10.4) | -0.4 (-5.2 to +2.9) |
| Qwen3-4B | 3090 to 3290 | 71.3 | -0.2 (-1.6 to +0.6) | -2.0 (-3.1 to -0.2) | -1.8 (-3.0 to -1.7) | +0.1 (-1.5 to +0.6) |
| Qwen3-4B | 7794 to 7994 | 56.6 | -0.2 (-0.9 to +4.9) | -3.1 (-3.5 to +1.7) | -1.7 (-3.0 to +5.3) | +1.9 (+0.2 to +3.6) |
| Qwen3-4B | 15877 to 16077 | 45.2 | -1.1 (-6.8 to +2.5) | -6.0 (-10.1 to -5.2) | -1.1 (-6.6 to +2.3) | +6.2 (-0.2 to +10.0) |
| Llama-3.2-1B | 251 to 451 | 242.4 | -0.6 (-13.4 to +0.9) | +4.5 (+0.6 to +13.5) | +4.2 (+2.0 to +9.7) | -0.0 (-3.4 to +1.4) |
| Llama-3.2-1B | 3041 to 3241 | 217.4 | -0.1 (-5.4 to +7.7) | +0.6 (-1.9 to +10.7) | +3.6 (+2.4 to +22.5) | +3.0 (+2.0 to +19.6) |
| Llama-3.2-1B | 7548 to 7748 | 192.7 | -0.5 (-4.1 to +0.3) | -4.9 (-7.7 to -0.6) | +0.7 (-11.7 to +2.3) | +5.7 (-4.3 to +7.0) |
| Llama-3.2-1B | 15333 to 15533 | 156.7 | -0.3 (-2.5 to +8.2) | -9.4 (-9.8 to -4.8) | -0.7 (-1.2 to +6.8) | +9.6 (+7.9 to +12.2) |

Reading it against the null arm:

- The grouped pass overlaps the null arm's range in 10 of 12 cells, and no cell's median is more than 1.8 percent behind the default.
- Qwen3-4B at 3K keys is the cell where it is behind and resolved: -1.8 percent (-3.0 to -1.7) against a null arm of -0.2 (-1.6 to +0.6). The upstream pass is in the same place there (-2.0), so this is not the first pass's kernel time; at that length the vector route launches two kernels and allocates three temporaries where cuDNN runs one graph, and that fixed cost is the likely difference. It was not isolated.
- Llama-3.2-1B at a few hundred keys is ahead and resolved, +4.2 percent (+2.0 to +9.7), with either pass: below 1024 keys the vector route is its one-pass kernel, which this change does not touch.
- The upstream pass is behind at 7K to 16K keys on both models with four query heads per KV head: -3.1 and -6.0 percent on Qwen3-4B, -4.9 and -9.4 on Llama-3.2-1B. Against this series' wide null ranges only the last of those is resolved; in the earlier series below, with a tighter null arm, all four are. Paired directly, the grouped pass is 6.2 percent (-0.2 to +10.0) and 9.6 percent (+7.9 to +12.2) ahead of it at 16K keys on those two models, and level with it on Qwen3-1.7B (two query heads per KV head), where the upstream pass was never behind.
- This run's ranges are wide in places (a null arm of -13.4 to +0.9 in one cell): the host was building other work between the lock holds. Read a single cell with its null arm, not alone.

In every cell and round the two switch arms printed the same text (the same SHA-256 of the generated text), on a float16 and on a bfloat16 checkpoint, which is the real-checkpoint form of the bit-identity the unit test asserts. Over the 5 rounds each switch arm gave one output per cell; the default and its repeat together (10 processes per cell) gave up to 7 distinct outputs.

The grouped pass here includes the read-ahead (four key rows requested per warp before the first is used). An earlier 5-round series, run the same way on the build before the read-ahead, is in the data as `before-read-ahead`:

| Model | Keys | default tok/s | null arm | switch, upstream pass | switch, grouped pass | grouped against upstream |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 262 to 462 | 172.6 | -1.3 (-9.2 to +0.4) | +1.1 (+0.4 to +18.5) | +1.5 (+0.9 to +8.7) | +0.3 (-8.2 to +0.8) |
| Qwen3-1.7B | 3090 to 3290 | 139.0 | -0.4 (-1.5 to +12.3) | +2.4 (+0.6 to +13.2) | +0.3 (-0.6 to +9.8) | -2.0 (-3.1 to -0.5) |
| Qwen3-1.7B | 7794 to 7994 | 100.2 | -0.9 (-1.5 to +0.4) | +2.2 (-3.0 to +2.4) | -1.4 (-4.1 to -0.1) | -2.9 (-3.6 to -1.1) |
| Qwen3-1.7B | 15877 to 16077 | 73.1 | +0.5 (-1.5 to +2.4) | -0.3 (-1.7 to +5.5) | -3.1 (-5.4 to +0.9) | -3.6 (-4.4 to -0.7) |
| Qwen3-4B | 262 to 462 | 79.1 | +0.2 (-1.5 to +6.9) | +0.9 (-0.3 to +13.6) | +0.4 (-0.2 to +9.4) | -0.5 (-3.7 to +1.5) |
| Qwen3-4B | 3090 to 3290 | 68.2 | +0.4 (-0.4 to +0.9) | -2.3 (-6.4 to -0.8) | -1.2 (-2.0 to -0.2) | +0.9 (+0.4 to +4.7) |
| Qwen3-4B | 7794 to 7994 | 54.6 | -0.3 (-0.8 to +2.0) | -2.0 (-3.5 to -1.5) | +0.4 (-0.6 to +2.0) | +2.8 (+2.3 to +3.6) |
| Qwen3-4B | 15877 to 16077 | 43.5 | -0.9 (-1.5 to +0.5) | -6.4 (-6.7 to -5.6) | -1.9 (-3.0 to -0.8) | +5.1 (+3.8 to +5.3) |
| Llama-3.2-1B | 251 to 451 | 240.4 | -0.2 (-1.7 to +16.4) | +6.0 (+4.7 to +20.7) | +5.4 (+4.7 to +17.9) | -0.4 (-5.2 to +0.0) |
| Llama-3.2-1B | 3041 to 3241 | 220.5 | -0.5 (-1.1 to +7.4) | +0.1 (-0.3 to +1.5) | +2.4 (+1.8 to +6.1) | +2.2 (+1.1 to +6.0) |
| Llama-3.2-1B | 7548 to 7748 | 193.0 | -0.7 (-1.3 to +0.6) | -4.5 (-5.9 to -3.9) | -1.1 (-2.7 to -0.1) | +3.7 (+3.1 to +4.1) |
| Llama-3.2-1B | 15333 to 15533 | 156.5 | +0.6 (-1.2 to +2.0) | -8.9 (-12.0 to -8.0) | -5.2 (-6.0 to -3.2) | +5.2 (+4.2 to +6.8) |

No arm isolates the read-ahead in an interleaved run, so the two series are not to be subtracted from each other. Its evidence is the profile below: one run per build.

## Reproducibility across fresh processes

Five fresh `mlxcel generate --temp 0` processes per arm, on the final build, comparing the SHA-256 of the generated text:

| Fixture | Keys | `MLXCEL_SDPA_DETERMINISTIC=1` | Default |
|---|---|---|---|
| Llama-3.2-1B 4-bit, the lablup/mlxcel#2174 prompt, chat template, 800 tokens | 67 to 867 | 1 output; the same output with `MLX_USE_CUDA_GRAPHS=0` (5 more processes) | 3 outputs; 3 outputs with `MLX_USE_CUDA_GRAPHS=0` |
| Llama-3.2-1B 4-bit, raw 3K-token prompt, 400 tokens | 3041 to 3441 | 1 output; the same output with `MLX_USE_CUDA_GRAPHS=0` | 1 output |
| Qwen3-1.7B 4-bit, raw 3K-token prompt, 400 tokens | 3090 to 3490 | 1 output | 2 outputs |
| Qwen3-4B 4-bit, raw 3K-token prompt, 400 tokens | 3090 to 3490 | 1 output | 3 outputs |
| Mellum2.1-12B-A2.5B-Thinking-MTP bf16, a 2505-token chat prompt, 600 tokens with `--show-reasoning` | 2505 to 3105 | 1 output | 4 outputs |

Limits, stated plainly:

- Five identical runs are a bounded observation, not a proof of determinism.
- The Mellum prompt is not the 2,336-token prompt of #3898, which was not recorded; it is a prompt of the same length class on the same checkpoint. A first attempt at 256 tokens with the reasoning hidden gave one output in both arms, so it showed nothing and is not counted; the row above is the rerun in which the default arm varies.
- The #2174 fixture decodes at 67 to 867 keys, below the two-pass kernel's 1024-key threshold, so it exercises the switch's one-pass kernel and not the grouped pass. The 3K-token rows are the ones that run the grouped pass, and on Llama-3.2-1B the default arm did not vary at that length in 5 processes, so that row shows the switch's output is stable and nothing about the default.
- The A/B rounds above add 10 processes per cell under the switch (5 with each first pass), one output per cell in all 12 cells.

`tests/cuda_sdpa_determinism.rs` passes on the final build (7 tests, CUDA, `--test-threads=1`), and again with `MLXCEL_SDPA_VECTOR_GQA=0`. It now also asserts that the grouped pass gives the bits of the upstream per-query-head pass (run on keys and values repeated per query head, for one and two sequences, and with attention sinks), that the vector kernels match a float64 CPU reference, and that the group sizes 4 and 8 repeat over 2000 calls. Run with `MLXCEL_SDPA_DETERMINISTIC=0`, the two repeatability tests of the Qwen3-1.7B shape fail, as they should: the default route is the one that varies.

## Recommendation on the default

Keep `MLXCEL_SDPA_DETERMINISTIC` opt-in, default off, in this change. The case for flipping it is much stronger than it was, and what is left is specific:

1. One measured cell is behind and resolved: Qwen3-4B at 3K keys, 1.8 percent. The maintainer's bar was "within the null arm's noise at every context length listed", and that cell does not meet it.
2. Eight query heads per KV head was not measured end to end with a null arm. On Mellum the switch was 1.9 percent behind the default at 2.5K keys in the repeatability runs (median of 5 paired runs, range -4.9 to +5.2, no null arm), and the op-level bench puts the vector route behind the stream-K engine for that shape at every length past 1000 keys.
3. Flipping the default changes temperature-0 output for every head_dim 64 to 128 model on CUDA past 256 keys (a different, fixed summation order), so it wants its own change with its own kill switch and release note, not a ride on a kernel change.

What would close it: a decode-loop A/B with a null arm on a quiet host for Qwen3-4B at 1K to 4K keys and for an eight-heads-per-KV-head model at 3K to 16K, and, if the 3K-key cost is the second kernel launch, folding the two passes' intermediates into one allocation or raising the one-pass threshold for the grouped kernel. If those come back inside the null range, flipping the default is a one-line change in `sdpa_deterministic()` and `MLXCEL_SDPA_DETERMINISTIC=0` is its kill switch.

What changed for users who already set the switch: at 7K to 16K keys on models with four query heads per KV head the switch used to cost 3 to 9 percent of decode throughput and now costs nothing that this measurement can resolve, with the same output bits as before.
