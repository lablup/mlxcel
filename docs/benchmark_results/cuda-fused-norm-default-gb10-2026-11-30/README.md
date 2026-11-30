# CUDA fused add+RMSNorm default, end-to-end on larger checkpoints, GB10, 2026-11-30 (issue #3586)

#3510 made the CUDA fused residual-add + RMSNorm kernel (`MLXCEL_FUSED_ADD_RMSNORM=1`) byte-identical to the default `add` + `fast_rms_norm` pair, and #3518 put its kernel time below that pair's two kernels with CUDA graphs off ([kernel time](../cuda-fused-norm-kernel-time-gb10-2026-11-29/README.md)). This directory measures the switch end to end, CUDA graphs on, on six checkpoints that reach a fused caller, and applies the #3586 decision rule to decide the CUDA default.

**Decision: the CUDA default stays off.** Greedy output is token-identical in every cell, but the rule fails on peak memory in 19 cells of 5 models after their extra rounds (fused peaks 2.8 to 58 MiB higher, 0.02 to 0.63 %), and on decode throughput in 4 cells of 2 models (fused 0.19 to 0.31 % slower, every round, above the null spread). The maintainer kept the fusion opt-in through `MLXCEL_FUSED_ADD_RMSNORM=1`. The extra rounds were stopped by maintainer decision before IQuest Loop Coder 40B had any kept extra round, so its 9 flagged cells stay "flagged", neither reproduced nor cleared.

Host `spark-101` (NVIDIA GB10, sm_121, driver 580.178.04, kernel 7.0.0-1019-nvidia), `MLXCEL_CUDA_ARCHITECTURES=121` (every record reports `cuda_architectures` 121), MLX pin `5a48f9cc2631804ea985c4289e34f0b1e4f66c60`. One release build from main `4d09a1bd1` plus this PR's change to `examples/oxide_fused_norm_checkpoint_bench.rs` (the `cuda_architectures` field) made with `MLXCEL_BUILD_CUDA_OXIDE_FUSED_NORM=1` for the route counters and `MLXCEL_CUDA_OXIDE_FUSED_NORM` unset; that binary (SHA-256 `9bb74d6d824bbd4e9431ed4993d14b3eaedfca46dcd5ac4cea8a0609da806f77`) served every run. Every GPU process ran under `gpu-lock`, one model process at a time.

| File | Contents |
| --- | --- |
| `end-to-end.csv` | Every measured pass, kept or dropped (`kept` column): model, arm, round, cell, TTFT, prefill and decode throughput, MLX peak memory, route counters, the switch values the process saw, and the SHA-256 prefix of all generated rows |
| `host-state.csv` | One row per process: start and end, one-minute load at start, end and maximum, kernel, driver, CUDA architectures, one-second samples that saw a CI job, a foreign GPU user or a compiler, NV_ERR_NO_MEMORY totals at start and end, and `idle` |
| `summary-first-pass.csv` | `summarize --experiment cuda-default` over the first five rounds of each model, written before any extra round ran |
| `summary.csv` | The same over every kept round, with `--first-pass summary-first-pass.csv`: per model, cell and metric, the three arms' median, min and max, the paired fused-vs-graph median, min and max, the null spread and the verdict |

## Method

Three arms, each a fresh process: `graph` and `graph-null` with `MLXCEL_FUSED_ADD_RMSNORM=0`, and `fused` with `=1`. The switch is set in every arm, `MLX_USE_CUDA_GRAPHS`, `MLXCEL_FUSED_ROPE_APPEND` and the oxide variables are unset (the `env_cuda_graphs` column is empty in all 842 rows). Every run passed `--expect-route` (`graph` for both graph arms, `fused` for fused; the fused arm moved `native_routes` in every pass, so the server path runs its decoder layers). Cells are CLI B=1, server B=1 and server B=4, each at a 128- and a 2048-token synthetic prompt, 128 generated tokens after a 16-token warmup. The arm order rotates by one position each round.

A round is kept when every one of its runs was idle and it holds every arm of every cell. Idle here is stricter than the issue's definition: no one-second sample saw a `Runner.Worker` CI job, a foreign GPU user (a `gpu-lock` holder other than this run while it held the lock, another CUDA compute process, or a foreign model process), or a compiler-like process, and the one-minute load never exceeded 6.0 (no kept run exceeded 3.54). Before each run the harness waited for 5 consecutive idle checks.

Decision rule (#3586), per model, cell and metric over kept rounds, deltas signed so positive is better: unresolved with fewer than 3 kept rounds or a non-finite value; flagged when the paired median is negative, its magnitude exceeds the null spread (the largest absolute graph-null vs graph paired delta), and fused is worse in at least n-1 of n rounds; reproducible when a cell flagged in the first five rounds is still flagged after 3 more interleaved rounds. Flip only if every model is token-identical in every cell, no cell of any metric is a reproducible regression, and no cell of the required models is unresolved.

## Models

| Checkpoint | model_type, dtype | Fused caller | Kept rounds | Dropped rounds |
| --- | --- | --- | --- | --- |
| `gemma-1.1-2b-it-4bit` | gemma, 4-bit | `gemma.rs` | 8 | 0 |
| `qwen2.5-7b-instruct-8bit` | qwen2, 8-bit | `llama3.rs` via `qwen2.rs` | 8 | 0 |
| `meta-llama-3.1-8b-instruct-4bit` | llama, 4-bit | `llama3.rs` | 8 | 0 |
| `llama-3.1-8b-instruct-bf16` | llama, bf16 | `llama3.rs` | 8 | 0 |
| `mistral-small-3.1-24b-instruct-2503-4bit` (optional) | mistral3 VLM, text decoder `Llama3Model` | `llama3.rs` | 8 | 0 |
| `iquest-coder-v1-40b-loop-instruct-4bit` | iquestloopcoder, 4-bit | `iquestloopcoder.rs` | 5 | 2 (5 and 6) |

IQuest round 5 had a CI job (`Runner.Worker`, 128 samples) and compiler processes during its graph server B=4 run; round 6 had CI-job samples in two runs and was then stopped part-way by the maintainer decision. Neither was rerun. Every other round of every model was idle. IQuest B=4 at 2048 tokens peaked at 39.2 GiB of MLX memory, the largest of the set.

## Token identity

Every kept run of every arm has the same `tokens_sha256_16` within each model and cell (36 cells, one digest each), as byte identity predicts. The CLI and server B=1 digests also agree with each other.

## Decode throughput

tok/s, median (min..max) over kept rounds. Gemma's B=1 128-token cell stops at EOS after 5 tokens, so its decode window is 4 tokens and its spread is wide; its 2048-token B=1 cells stop after 37.

| Model | Cell | graph | graph-null | fused | Fused vs graph, paired median (min..max) | Rounds worse | Null spread | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma-1.1-2b-it-4bit | cli B=1 p128 | 71.57 (69.83..74.43) | 72.26 (69.57..73.85) | 72.83 (70.73..74.21) | +1.25 % (-2.88..+4.33) | 2/8 | 5.77 % | no regression |
| gemma-1.1-2b-it-4bit | cli B=1 p2048 | 92.99 (91.77..93.58) | 92.93 (92.17..93.57) | 92.78 (92.04..93.31) | -0.26 % (-0.29..+0.44) | 6/8 | 0.73 % | no regression |
| gemma-1.1-2b-it-4bit | server B=1 p128 | 52.78 (51.91..53.31) | 52.89 (51.27..53.46) | 52.62 (51.94..54.30) | -0.22 % (-2.37..+2.91) | 6/8 | 2.82 % | no regression |
| gemma-1.1-2b-it-4bit | server B=1 p2048 | 88.12 (87.50..88.78) | 88.13 (87.44..88.80) | 88.03 (87.28..88.92) | -0.23 % (-0.97..+0.85) | 5/8 | 1.52 % | no regression |
| gemma-1.1-2b-it-4bit | server B=4 p128 | 155.78 (155.16..157.22) | 156.13 (154.50..157.67) | 156.97 (156.11..158.13) | +0.75 % (-0.59..+1.92) | 2/8 | 1.36 % | no regression |
| gemma-1.1-2b-it-4bit | server B=4 p2048 | 74.41 (73.85..74.58) | 74.25 (73.57..74.64) | 74.69 (74.35..74.94) | +0.48 % (-0.31..+1.07) | 1/8 | 1.16 % | no regression |
| iquest-coder-v1-40b-loop-instruct-4bit | cli B=1 p128 | 4.67 (4.67..4.68) | 4.67 (4.62..4.69) | 4.62 (4.61..4.65) | -1.07 % (-1.41..-0.73) | 5/5 | 1.26 % | no regression |
| iquest-coder-v1-40b-loop-instruct-4bit | cli B=1 p2048 | 4.51 (4.50..4.54) | 4.51 (4.51..4.54) | 4.50 (4.49..4.52) | -0.40 % (-0.55..-0.18) | 5/5 | 0.13 % | flagged (run 3 more rounds) |
| iquest-coder-v1-40b-loop-instruct-4bit | server B=1 p128 | 4.56 (4.55..4.58) | 4.58 (4.57..4.59) | 4.54 (4.53..4.57) | -0.64 % (-0.81..-0.13) | 5/5 | 0.46 % | flagged (run 3 more rounds) |
| iquest-coder-v1-40b-loop-instruct-4bit | server B=1 p2048 | 4.45 (4.44..4.46) | 4.45 (4.44..4.47) | 4.42 (4.40..4.46) | -0.52 % (-0.85..-0.09) | 5/5 | 0.27 % | flagged (run 3 more rounds) |
| iquest-coder-v1-40b-loop-instruct-4bit | server B=4 p128 | 9.67 (9.67..9.70) | 9.71 (9.69..9.72) | 9.76 (9.75..9.80) | +0.94 % (+0.53..+1.30) | 0/5 | 0.51 % | no regression |
| iquest-coder-v1-40b-loop-instruct-4bit | server B=4 p2048 | 7.30 (7.26..7.31) | 7.32 (7.30..7.35) | 7.27 (7.26..7.28) | -0.45 % (-0.55..+0.01) | 4/5 | 1.16 % | no regression |
| llama-3.1-8b-instruct-bf16 | cli B=1 p128 | 15.52 (15.26..15.54) | 15.51 (15.46..15.53) | 15.50 (15.45..15.52) | -0.13 % (-0.27..+1.33) | 6/8 | 1.36 % | no regression |
| llama-3.1-8b-instruct-bf16 | cli B=1 p2048 | 15.20 (15.10..15.23) | 15.20 (15.16..15.22) | 15.19 (15.14..15.21) | -0.06 % (-0.14..+0.26) | 5/8 | 0.44 % | no regression |
| llama-3.1-8b-instruct-bf16 | server B=1 p128 | 15.34 (15.29..15.36) | 15.34 (15.11..15.37) | 15.34 (15.29..15.36) | -0.05 % (-0.14..+0.33) | 5/8 | 1.33 % | no regression |
| llama-3.1-8b-instruct-bf16 | server B=1 p2048 | 14.10 (13.94..14.13) | 14.11 (13.93..14.14) | 14.11 (14.05..14.12) | -0.13 % (-0.27..+1.21) | 7/8 | 0.92 % | no regression |
| llama-3.1-8b-instruct-bf16 | server B=4 p128 | 54.95 (54.39..55.12) | 54.90 (54.13..55.02) | 54.65 (54.27..54.86) | -0.34 % (-1.38..+0.20) | 7/8 | 1.60 % | no regression |
| llama-3.1-8b-instruct-bf16 | server B=4 p2048 | 48.60 (47.54..48.84) | 48.71 (47.87..48.91) | 48.59 (48.30..48.77) | +0.11 % (-0.92..+1.76) | 4/8 | 2.74 % | no regression |
| meta-llama-3.1-8b-instruct-4bit | cli B=1 p128 | 49.94 (49.85..50.00) | 49.93 (49.83..50.00) | 49.84 (49.75..49.88) | -0.19 % (-0.48..-0.02) | 8/8 | 0.26 % | no regression |
| meta-llama-3.1-8b-instruct-4bit | cli B=1 p2048 | 47.14 (47.05..47.23) | 47.10 (47.06..47.21) | 47.01 (46.95..47.10) | -0.32 % (-0.51..+0.11) | 7/8 | 0.35 % | no regression |
| meta-llama-3.1-8b-instruct-4bit | server B=1 p128 | 48.73 (48.70..48.76) | 48.70 (48.66..48.74) | 48.59 (48.57..48.69) | -0.26 % (-0.36..-0.10) | 8/8 | 0.12 % | REPRODUCIBLE regression |
| meta-llama-3.1-8b-instruct-4bit | server B=1 p2048 | 38.12 (38.06..38.15) | 38.11 (38.06..38.11) | 38.05 (38.01..38.09) | -0.13 % (-0.34..-0.02) | 8/8 | 0.12 % | flagged (run 3 more rounds) |
| meta-llama-3.1-8b-instruct-4bit | server B=4 p128 | 102.70 (99.49..102.79) | 102.57 (100.95..102.94) | 101.77 (101.64..102.29) | -0.73 % (-1.03..+2.27) | 7/8 | 2.98 % | no regression |
| meta-llama-3.1-8b-instruct-4bit | server B=4 p2048 | 73.65 (73.30..73.92) | 73.81 (73.11..74.10) | 73.42 (72.99..74.13) | -0.46 % (-1.24..+1.14) | 5/8 | 0.94 % | no regression |
| mistral-small-3.1-24b-instruct-2503-4bit | cli B=1 p128 | 16.12 (16.09..16.16) | 16.12 (16.07..16.15) | 16.10 (16.04..16.14) | -0.15 % (-0.37..-0.04) | 8/8 | 0.23 % | no regression |
| mistral-small-3.1-24b-instruct-2503-4bit | cli B=1 p2048 | 15.75 (15.72..15.79) | 15.75 (15.71..15.76) | 15.73 (15.69..15.75) | -0.18 % (-0.29..+0.02) | 7/8 | 0.18 % | no regression |
| mistral-small-3.1-24b-instruct-2503-4bit | server B=1 p128 | 15.95 (15.91..15.98) | 15.96 (15.91..15.99) | 15.93 (15.89..15.96) | -0.07 % (-0.31..+0.06) | 6/8 | 0.28 % | no regression |
| mistral-small-3.1-24b-instruct-2503-4bit | server B=1 p2048 | 14.31 (14.28..14.35) | 14.32 (14.29..14.38) | 14.29 (14.26..14.31) | -0.13 % (-0.33..+0.06) | 6/8 | 0.38 % | no regression |
| mistral-small-3.1-24b-instruct-2503-4bit | server B=4 p128 | 35.52 (35.42..35.64) | 35.53 (35.48..35.66) | 35.58 (35.57..35.75) | +0.16 % (-0.16..+0.66) | 1/8 | 0.69 % | no regression |
| mistral-small-3.1-24b-instruct-2503-4bit | server B=4 p2048 | 25.51 (25.30..25.72) | 25.50 (25.34..25.86) | 25.38 (25.33..25.54) | -0.50 % (-1.30..+0.55) | 7/8 | 0.69 % | no regression |
| qwen2.5-7b-instruct-8bit | cli B=1 p128 | 29.88 (29.77..30.13) | 29.86 (29.80..30.03) | 29.83 (29.75..29.92) | -0.20 % (-0.70..+0.02) | 6/8 | 0.33 % | no regression |
| qwen2.5-7b-instruct-8bit | cli B=1 p2048 | 29.41 (29.29..29.65) | 29.39 (29.33..29.57) | 29.30 (29.25..29.45) | -0.31 % (-0.68..-0.06) | 8/8 | 0.29 % | REPRODUCIBLE regression |
| qwen2.5-7b-instruct-8bit | server B=1 p128 | 29.72 (29.66..29.80) | 29.75 (29.62..29.79) | 29.67 (29.58..29.75) | -0.19 % (-0.30..-0.04) | 8/8 | 0.12 % | REPRODUCIBLE regression |
| qwen2.5-7b-instruct-8bit | server B=1 p2048 | 27.36 (27.29..27.45) | 27.35 (27.28..27.45) | 27.28 (27.23..27.32) | -0.27 % (-0.50..-0.12) | 8/8 | 0.21 % | REPRODUCIBLE regression |
| qwen2.5-7b-instruct-8bit | server B=4 p128 | 99.72 (98.66..100.66) | 99.24 (98.12..99.93) | 99.25 (97.71..100.03) | -0.15 % (-2.44..+0.69) | 7/8 | 1.05 % | no regression |
| qwen2.5-7b-instruct-8bit | server B=4 p2048 | 75.70 (75.11..75.97) | 75.66 (75.05..75.89) | 75.33 (74.92..75.47) | -0.31 % (-1.30..+0.12) | 7/8 | 0.82 % | no regression |

The 8 decode cells still flagged after all kept rounds: 4 are reproducible (Qwen2.5 7B 8-bit CLI B=1 p2048 -0.31 %, server B=1 p128 -0.19 %, server B=1 p2048 -0.27 %; Llama 3.1 8B 4-bit server B=1 p128 -0.26 %), 3 are IQuest cells that had no extra rounds (-0.40, -0.64 and -0.52 %), and Llama 3.1 8B 4-bit server B=1 p2048 (-0.13 % against a 0.12 % spread) was not flagged in the first pass, so the rule has no follow-up for it. In the first five rounds 10 decode cells were flagged (-0.13 to -0.64 %); three (Llama 3.1 8B 4-bit CLI p2048, Llama 3.1 8B bf16 server B=1 p2048, Mistral Small CLI p2048) cleared with the extra rounds. All flagged decode cells are B=1. No B=4 decode cell is flagged, and one cell is faster beyond its spread: IQuest server B=4 p128, +0.94 % against a 0.51 % spread, from five rounds only.

## TTFT and prefill

All 36 cells of each metric are "no regression" (see `summary.csv`).

## Peak memory

MLX peak memory over the measured pass.

| Model | Cell | graph median GiB | fused median GiB | fused minus graph, MiB | Paired median | Null spread | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gemma-1.1-2b-it-4bit | cli B=1 p128 | 2.124 | 2.126 | +2.8 | +0.13 % more | 0.01 % | REPRODUCIBLE regression |
| gemma-1.1-2b-it-4bit | cli B=1 p2048 | 2.880 | 2.884 | +3.9 | +0.13 % more | 1.22 % | no regression |
| gemma-1.1-2b-it-4bit | server B=1 p128 | 2.124 | 2.126 | +2.8 | +0.13 % more | 0.00 % | REPRODUCIBLE regression |
| gemma-1.1-2b-it-4bit | server B=1 p2048 | 2.861 | 2.888 | +27.9 | +0.95 % more | 1.37 % | no regression |
| gemma-1.1-2b-it-4bit | server B=4 p128 | 2.137 | 2.140 | +2.9 | +0.13 % more | 0.01 % | REPRODUCIBLE regression |
| gemma-1.1-2b-it-4bit | server B=4 p2048 | 3.935 | 3.919 | -16.1 | -0.64 % more | 0.50 % | no regression |
| iquest-coder-v1-40b-loop-instruct-4bit | cli B=1 p128 | 21.285 | 21.288 | +3.8 | +0.02 % more | 0.00 % | flagged (run 3 more rounds) |
| iquest-coder-v1-40b-loop-instruct-4bit | cli B=1 p2048 | 26.005 | 26.024 | +19.6 | +0.07 % more | 0.00 % | flagged (run 3 more rounds) |
| iquest-coder-v1-40b-loop-instruct-4bit | server B=1 p128 | 21.285 | 21.288 | +3.8 | +0.02 % more | 0.02 % | flagged (run 3 more rounds) |
| iquest-coder-v1-40b-loop-instruct-4bit | server B=1 p2048 | 26.005 | 26.024 | +20.0 | +0.08 % more | 0.00 % | flagged (run 3 more rounds) |
| iquest-coder-v1-40b-loop-instruct-4bit | server B=4 p128 | 22.339 | 22.343 | +3.8 | +0.02 % more | 0.00 % | flagged (run 3 more rounds) |
| iquest-coder-v1-40b-loop-instruct-4bit | server B=4 p2048 | 39.217 | 39.237 | +20.0 | +0.05 % more | 0.00 % | flagged (run 3 more rounds) |
| llama-3.1-8b-instruct-bf16 | cli B=1 p128 | 15.042 | 15.044 | +3.0 | +0.02 % more | 0.01 % | REPRODUCIBLE regression |
| llama-3.1-8b-instruct-bf16 | cli B=1 p2048 | 16.864 | 16.895 | +32.0 | +0.19 % more | 0.14 % | REPRODUCIBLE regression |
| llama-3.1-8b-instruct-bf16 | server B=1 p128 | 19.012 | 19.015 | +3.0 | +0.02 % more | 0.00 % | REPRODUCIBLE regression |
| llama-3.1-8b-instruct-bf16 | server B=1 p2048 | 19.286 | 19.301 | +16.0 | +0.08 % more | 0.00 % | REPRODUCIBLE regression |
| llama-3.1-8b-instruct-bf16 | server B=4 p128 | 19.678 | 19.682 | +4.5 | +0.02 % more | 2.01 % | no regression |
| llama-3.1-8b-instruct-bf16 | server B=4 p2048 | 20.639 | 20.670 | +32.0 | +0.15 % more | 0.83 % | no regression |
| meta-llama-3.1-8b-instruct-4bit | cli B=1 p128 | 4.360 | 4.368 | +7.5 | +0.17 % more | 0.01 % | REPRODUCIBLE regression |
| meta-llama-3.1-8b-instruct-4bit | cli B=1 p2048 | 6.199 | 6.231 | +32.0 | +0.50 % more | 0.00 % | REPRODUCIBLE regression |
| meta-llama-3.1-8b-instruct-4bit | server B=1 p128 | 8.333 | 8.341 | +8.0 | +0.09 % more | 0.01 % | REPRODUCIBLE regression |
| meta-llama-3.1-8b-instruct-4bit | server B=1 p2048 | 8.543 | 8.559 | +16.0 | +0.18 % more | 0.00 % | REPRODUCIBLE regression |
| meta-llama-3.1-8b-instruct-4bit | server B=4 p128 | 9.053 | 9.067 | +14.0 | +0.15 % more | 4.49 % | no regression |
| meta-llama-3.1-8b-instruct-4bit | server B=4 p2048 | 9.889 | 9.920 | +32.0 | +0.32 % more | 1.77 % | no regression |
| mistral-small-3.1-24b-instruct-2503-4bit | cli B=1 p128 | 12.494 | 12.499 | +5.0 | +0.04 % more | 0.00 % | REPRODUCIBLE regression |
| mistral-small-3.1-24b-instruct-2503-4bit | cli B=1 p2048 | 14.916 | 14.955 | +40.0 | +0.26 % more | 0.10 % | REPRODUCIBLE regression |
| mistral-small-3.1-24b-instruct-2503-4bit | server B=1 p128 | 17.457 | 17.469 | +13.0 | +0.07 % more | 0.00 % | REPRODUCIBLE regression |
| mistral-small-3.1-24b-instruct-2503-4bit | server B=1 p2048 | 17.838 | 17.858 | +20.0 | +0.11 % more | 0.00 % | REPRODUCIBLE regression |
| mistral-small-3.1-24b-instruct-2503-4bit | server B=4 p128 | 18.173 | 18.178 | +5.0 | +0.03 % more | 0.34 % | no regression |
| mistral-small-3.1-24b-instruct-2503-4bit | server B=4 p2048 | 19.366 | 19.405 | +40.0 | +0.20 % more | 0.90 % | no regression |
| qwen2.5-7b-instruct-8bit | cli B=1 p128 | 7.648 | 7.653 | +5.0 | +0.06 % more | 0.02 % | REPRODUCIBLE regression |
| qwen2.5-7b-instruct-8bit | cli B=1 p2048 | 8.968 | 9.025 | +58.0 | +0.63 % more | 0.35 % | REPRODUCIBLE regression |
| qwen2.5-7b-instruct-8bit | server B=1 p128 | 9.389 | 9.394 | +5.3 | +0.05 % more | 0.03 % | REPRODUCIBLE regression |
| qwen2.5-7b-instruct-8bit | server B=1 p2048 | 9.658 | 9.671 | +14.0 | +0.14 % more | 0.00 % | REPRODUCIBLE regression |
| qwen2.5-7b-instruct-8bit | server B=4 p128 | 9.821 | 9.829 | +8.5 | +0.10 % more | 0.18 % | no regression |
| qwen2.5-7b-instruct-8bit | server B=4 p2048 | 11.097 | 11.125 | +28.0 | +0.25 % more | 1.20 % | no regression |

The difference is deterministic within a cell (null spread mostly 0.00 %), so a few MiB is enough to flag a cell. It grows with prompt length: 2.8 to 14 MiB at 128 tokens and up to 58 MiB at 2048, which is the size of one to four `2048 x hidden` activation buffers, as if the fused path keeps one or two more full-width buffers alive at the prefill peak than the graph pair does. That is an observation, not a diagnosis. One cell goes the other way, Gemma server B=4 p2048 (16 MiB lower, beyond the spread).

## Decision with the rule applied

- Token identity: pass, all 36 cells of all six models.
- `decode_tok_s`: fails. 4 reproducible regressions (Qwen2.5 7B 8-bit and Llama 3.1 8B 4-bit, listed above).
- `peak_memory_bytes`: fails. 19 reproducible regressions over Gemma 1.1 2B, Qwen2.5 7B, both Llama 3.1 8B checkpoints and Mistral Small.
- `ttft_ms`, `prefill_tok_s`: pass.
- Unresolved cells: none (IQuest has 5 kept rounds).

`FUSED_ADD_RMSNORM_DEFAULT` stays `cfg!(feature = "rocm")`. The maintainer kept the CUDA fusion opt-in.

Still flagged and not followed up, because the extra rounds were stopped by maintainer decision: all 9 IQuest cells (decode CLI B=1 p2048, server B=1 p128 and p2048; peak memory in all six cells) and Llama 3.1 8B 4-bit server B=1 p2048 decode. The extra rounds that ran are partial: rounds 5 to 7 of the five smaller models completed and are kept, IQuest round 5 completed but is dropped (not idle), IQuest round 6 was stopped part-way, and IQuest round 7 was not run.

## Open question

Why is the fused path 0.1 to 0.6 % slower at B=1 decode with CUDA graphs on, when its kernel alone is faster than the graph pair with graphs off (2.30 against 2.46 µs at one row, #3518)? One hypothesis is the 1-element int64 `n_rows` input that #3518 added to every call: it is one more buffer per fused join for the graph to carry. That is not verified. The extra peak memory is a separate question.

## Driver log

| Window (UTC) | NVRM lines | NV_ERR_NO_MEMORY | Xid |
| --- | --- | --- | --- |
| Preflight, 05:28 to 07:12 | 142 | 3 | 138 |
| Rounds, 07:12 to 13:21 | 5 | 5 | 0 |
| Boot total at the end | 246 | 43 | 138 |

The harness recorded only NV_ERR_NO_MEMORY totals (`host-state.csv`). The Xid lines were counted afterwards from `journalctl -k`. All 138 fall in the preflight window and none in the measured rounds:

- 132 `Xid 13, Graphics SM Warp Exception ... MMU Fault` lines at 06:17:11, followed by `Xid 43, pid=2526450, name=iree-run-module` at 06:17:12. The IQuest preflight's graph CLI run held the GPU lock until 06:17:10 and had exited (its host-state row ends 06:17:11). Another session's `gpu-lock run --tag issue-3585-probe` (pid 2525977) took the lock at 06:17:10, and the faulting process named by Xid 43 is its `iree-run-module`. The fault came from that job, not from this measurement, and not from the fused path.
- 5 `Xid 31` MMU faults between 06:06 and 06:12, each naming an `iree-run-module` process of the same session.

The Mistral Small preflight stopped with exit 1 at 06:14:23 because the pre-run gate timed out: other sessions kept compilers running and held the GPU lock for more than its 1200 s limit during the server B=4 cell. Its remaining server B=4 fused run was repeated by hand afterwards, passed `--expect-route fused` and matched the graph digests, so Mistral Small was measured.

## Not covered

- Arcee (`arcee.rs`): no checkpoint.
- Every GPU other than GB10 sm_121, and Windows. The kernel's byte identity follows from copying MLX's geometry, so it is not GB10-specific; the speed and memory numbers are.
- `MLXCEL_FUSED_ROPE_APPEND`: unset in every arm, not measured.
- Gemma's B=1 128-token decode: a 4-token window, so its decode cell says little.
- IQuest extra rounds, and the follow-up for Llama 3.1 8B 4-bit server B=1 p2048 decode, as listed above.

## Reproduce

```bash
export MLXCEL_BUILD_CUDA_OXIDE_FUSED_NORM=1 MLXCEL_CUDA_ARCHITECTURES=121
cargo build --release --features cuda --example oxide_fused_norm_checkpoint_bench
for M in gemma-1.1-2b-it-4bit qwen2.5-7b-instruct-8bit meta-llama-3.1-8b-instruct-4bit \
         llama-3.1-8b-instruct-bf16 mistral-small-3.1-24b-instruct-2503-4bit \
         iquest-coder-v1-40b-loop-instruct-4bit; do
  for r in 0 1 2 3 4; do   # one invocation per round; rerun a dropped round with a new id
    python3 scripts/oxide_fused_norm_rounds.py run --experiment cuda-default --model models/$M \
      --model-label $M --first-round $r --rounds 1 --tag issue-3586 --run-timeout 2400 \
      --out $OUT/end-to-end.csv
  done
done
python3 scripts/oxide_fused_norm_rounds.py summarize --experiment cuda-default \
  $OUT/end-to-end.csv --out $OUT/summary-first-pass.csv
# 3 more rounds (ids 5..7) for each model with a flagged cell, then:
python3 scripts/oxide_fused_norm_rounds.py summarize --experiment cuda-default \
  $OUT/end-to-end.csv --first-pass $OUT/summary-first-pass.csv \
  --out $OUT/summary.csv --kept-out $OUT/end-to-end-kept.csv
```
