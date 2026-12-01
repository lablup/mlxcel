# Paged Sliding-Window KV Validation on Apple Silicon (Metal)

- **Issue / PR**: #3256 / PR #3334 (part of epic #3259)
- **Date**: 2026-12-02
- **Hardware**: Apple Silicon (Metal, unified memory, 107.5 GB wired limit)
- **Baseline (`main`)**: `973db4882` (includes #3324–#3329 scheduler-owned migrations and #3406 execution-overhead fixes)
- **Branch**: `feature/issue-3256-paged-sliding-kv` (`202c0a7a8`)

## 1. Real-model prompt-cache replay (`gemma-4-12b-it-4bit`, default 2 GiB budget)

Command: `scripts/bench_prompt_cache_replay.py --edit-target 3` against `mlxcel-server` with default prompt-cache settings (`capacity_bytes = 2 GiB`, `block_size = 32`, Gemma 4 sliding window `1024`).

- **Requests**: 16 (Session A turns 1–10 with turn 8 editing turn 3; Sessions B and C turns 1–3 sharing the same system prompt and tools)
- **Hits**: **15 / 16** (every non-cold request hit, including Turn 8 edit and Sessions B/C Turn 1)
- **Cached tokens**: **136,000 / 175,605** (77.4%)
- **Total TTFT**: **127.19 s** vs **543.79 s** cold (**4.28x speedup**)
- **Edited turn (Session A Turn 8, 15,966 prompt tokens)**: `cached_tokens = 4,544`, TTFT `36.61 s` (vs `50.98 s` cold), output SHA `cb7844915012648e` identical to cold.
- **Cross-session system-prompt reuse**:
  - Session B Turn 1 (`6,010` tokens): `cached_tokens = 4,512`, TTFT `4.71 s` (vs `17.70 s` cold, **3.76x faster**), SHA `6c1c479facc5fd18` identical to cold.
  - Session C Turn 1 (`5,995` tokens): `cached_tokens = 4,512`, TTFT `4.66 s` (vs `17.68 s` cold, **3.80x faster**), SHA `18be621c3b3264f5` identical to cold.
- **Final `/v1/cache/stats`**: `entries = 2`, `bytes = 1,667,760,128` (`1.67 GB / 2.00 GB`), `sliding_retired_blocks = 2,680` (`702.5 MB`), `reject_sliding_window_evicted = 0`, `reject_oversized = 0`.
- **Cold verification (`--verify` on `78fc9ca2d`)**: 14 / 16 turns bit-identical to cold; turns A4 and A5 differed by a greedy tie flip across different prefill chunk boundaries (cached suffix vs 2048-token cold chunks).

## 2. Interleaved decode throughput (`gemma-3-1b-it-4bit`, release build)

Command: `BENCH_ALLOW_EARLY_STOP=1 BENCH_LOGIT_BIAS='{"106": -100}' bench_decode.py --rounds 2 --reps 2 --max-tokens 256` (`main-a`, `branch`, `main-b` interleaved, `--parallel 4 --no-prompt-cache -c 65536`).

| Prompt | Batch | `main-a` median (tok/s) | `main-b` median (tok/s) | `branch` median (tok/s) | Null spread | Branch vs main | Text identical |
|---|---:|---:|---:|---:|---:|---:|---|
| 256 | 1 | 93.61 | 87.18 | **116.78** | 6.43 | **+28.68%** | yes |
| 256 | 4 | 251.99 | 251.26 | **291.67** | 0.73 | **+16.08%** | greedy tie flip |
| 8192 | 1 | 96.96 | 96.39 | **103.39** | 0.57 | **+6.64%** | yes |
| 8192 | 4 | 262.24 | 262.78 | **233.38** | 0.54 | **-11.01%** | yes |

Notes:
- Both B=1 cells are faster than `main` on Apple Silicon Metal (+28.68% at 256, +6.64% at 8192).
- The `8192 x B=4` cell generates 3,072 tokens per row (`4 * (8192 + 3072) / 32 = 1,408` blocks), exceeding the default `slab_blocks = 1024` single-slab limit and falling back to 2-slab gather.

## 3. Unmeasured cells

- `gemma-4-12b-it-4bit` interleaved B=1 / B=4 decode throughput cells (not run on this box in this pass).
- Re-measurement on GB10 CUDA after rebasing onto `main` (`#3406` + Wave 0); prior GB10 CUDA B=1 results (-5.9% / -6.4%) remain recorded in `docs/benchmark_results/paged-sliding-decode-gb10-2026-11-23/`.
