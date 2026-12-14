# Gemma 4 cohort prefill on gfx1151 (#3983)

Keep the current defaults. To investigate the throughput and latency tradeoff on an AMD Radeon 8060S, run a separate server with `MLXCEL_GEMMA4_COHORT_PREFILL=0`. Unset it and restart to restore the default. Check greedy outputs and the slowest stream before considering deployment. This experiment does not install a tuning profile.

## Reproduction

The release server came from `38937f1f4669eb826f6ed04eb4b4c38f50b98115` (SHA-256 `ed286bb9c2353dadd2797297e517d5dca85eb1d94d0423c28194635ac1febc02`). Run the harness from this checkout, pointing `SERVER` to that executable. The GPU was gfx1151 wave32 with ROCm 10.1.0 and HIP 7.16.26385. Set `MODEL` to the local `mlx-community/gemma-4-e2b-it-4bit` snapshot `238767527555cb75a05732a84dff5d6ba0dd6809` (4-bit affine, BF16 config, FP16 KV). This checkpoint uses a 512-token sliding window.

```sh
d=$(mktemp -d)
export MLXCEL_CACHE_DIR="$d/cache-release"
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  timeout 260 python3 scripts/bench_rocm_cohorts.py --server "$SERVER" \
  --model "$MODEL" --out "$d/release" --clients 8 --cases equal uneven \
  --rounds 5 --tokens 8 --arms default off 16384 legacy 2048 4096 8192
python3 scripts/bench_rocm_cohorts.py --report "$d/release/raw.jsonl"
```

The guard reported 110 clean monitoring samples. Each setting runs in a fresh server with eight slots. One warm-up precedes five measured bursts per input mix. All arms replay identical tokenizer-verified prompts by seed and request index. Arrival order can vary. The paired runs are grouped by setting, so time drift is possible. Greedy streams ignore EOS, disable prompt caching and must finish at the length limit with all eight token IDs. The server uses `MLXCEL_TUNING_PROFILE=off` and `MLXCEL_AUTOTUNE=cache` with an initially empty cache. To test existing tactics, point `MLXCEL_CACHE_DIR` at a copy of the populated cache, or pass `--autotune off` for a negative control.

Automatic caps are 64 rows and 16,384 padded tokens. Setting `MLXCEL_MAX_BATCH_PREFILL_TOKENS` suppresses the automatic row increase, so numeric arms also pass `--max-batch-prefill 64`. The 16384 arm repeats the effective default through explicit overrides. The legacy arm sets `MLXCEL_PREFILL_COHORT_CAPS=0` for four rows and a derived 4,096-token budget. The off arm disables cohort prefill. All measured release arms leave paged row scatter disabled.

## Release results

[Raw bursts](../benchmarks/rocm_3983_gfx1151.jsonl) include ordered output IDs and the scheduler's batched prefill log entries as pairs of row count and padded width. Equal prompts total 4,096 real tokens. Uneven prompts alternate 512 and 256 for 3,072 real tokens. A single 8 × 512 batch or two 4 × 512 batches both process 4,096 padded tokens. Empty traces indicate no logged batched step. Individual forwards are outside that counter.

Output throughput includes prefill and up to one 5 ms polling interval. The table shows medians across bursts and the full throughput range. Nearest-rank p95 TTFT is the slowest of eight clients. Max TPOT measures the slowest stream's mean time per token after the first, so individual decode stalls can be longer. Peak memory is the highest sampled device-wide VRAM reading at 5 ms intervals, including allocations retained by the server between cases.

| c | Input | Arm | Bursts | Output tok/s (range) | p95 TTFT ms | Peak GiB | Max TPOT ms | Changed streams vs default |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 8 | equal | default | 5 | 36.69 (36.30–36.87) | 1366.4 | 15.255 | 54.3 | 0/40 |
| 8 | uneven | default | 5 | 36.46 (36.16–36.67) | 1366.7 | 15.640 | 55.6 | 0/40 |
| 8 | equal | off | 5 | 68.23 (65.91–68.75) | 561.7 | 13.699 | 123.1 | 4/40 |
| 8 | uneven | off | 5 | 73.85 (72.97–75.12) | 480.9 | 13.685 | 114.5 | 7/40 |
| 8 | equal | 16384 | 5 | 36.99 (36.30–37.15) | 1355.3 | 15.694 | 53.7 | 2/40 |
| 8 | uneven | 16384 | 5 | 36.83 (36.62–36.99) | 1345.7 | 15.487 | 55.7 | 5/40 |
| 8 | equal | legacy | 5 | 37.12 (36.96–37.26) | 1344.9 | 12.755 | 148.2 | 3/40 |
| 8 | uneven | legacy | 5 | 42.95 (36.92–43.07) | 1101.1 | 12.886 | 152.1 | 3/40 |
| 8 | equal | 2048 | 5 | 37.17 (37.01–37.30) | 1347.3 | 12.761 | 147.7 | 4/40 |
| 8 | uneven | 2048 | 5 | 36.86 (36.79–37.06) | 1345.7 | 12.837 | 150.1 | 4/40 |
| 8 | equal | 4096 | 5 | 36.88 (36.59–37.00) | 1355.7 | 15.169 | 54.3 | 5/40 |
| 8 | uneven | 4096 | 5 | 36.83 (36.61–36.86) | 1348.3 | 15.839 | 56.1 | 5/40 |
| 8 | equal | 8192 | 5 | 37.19 (37.02–37.30) | 1345.3 | 15.251 | 53.4 | 3/40 |
| 8 | uneven | 8192 | 5 | 36.60 (36.41–36.75) | 1355.8 | 15.474 | 55.3 | 4/40 |

The legacy arm grouped all four short prompts together in three of five uneven bursts, dispatching 4 × 256 followed by 4 × 512 for 3,072 tokens. The remaining two bursts dispatched 4 × 512 twice. This admission-order effect explains why the legacy median includes less work than the nominally similar 2,048-token cap.

Across the two input mixes, disabling cohorts changed 11 of 80 greedy streams, five at the very first token. Even the explicit 16,384-token control changed seven streams, four at the first token, despite the same effective caps and the same 8 × 512 dispatches. The server logged zero cached tokens on all completed requests, including warm-ups. Differences can arise before subsequent decode. The experiment cannot attribute them uniquely to the budget because it does not pin row order or capture logits.

The off arm improves throughput and TTFT, but more than doubles the slowest stream's mean token interval. Splitting the burst into smaller batches reduces sampled peak VRAM and also slows that stream. Larger token budgets cannot change the full 4,096-token dispatch in this workload. These results do not justify registering a different default in the tuning profile.

## Further checks

For a longer run omit `--clients`, `--cases` and `--arms` to sweep c=1/4/8/16, add the 4,096-token outlier and retest with `MLXCEL_PAGED_PREFILL_ROWS=1` on builds supporting HIP scatter. Increase the timeout for that matrix. Use `--verify-alone` to save each prompt's single-request output in a separate file after timed bursts. Use `--tune` with a sibling `mlxcel` executable to profile paged decode splits once per geometry in a private cache before starting the first server. This tunes decode tactics independently of the prefill budget.

The short run excludes those extra controls, direct last-real logits, rewind offsets, prompt-cache reuse, unsupported models and other devices or weight formats. It cannot establish equivalence across sliding-window eviction. The existing Rust unit test `cohort_capable_models_get_the_cohort_caps_only_at_the_defaults` covers automatic selection, unsupported models and override precedence. Run `python3 tests/test_bench_rocm_cohorts.py` for the harness tests. A separate test-fast run with HIP scatter was rejected by the GPU guard due to compiler contention and is excluded.
