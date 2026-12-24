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

[Raw bursts](../../benchmarks/rocm_3983_gfx1151.jsonl) include ordered output IDs and the scheduler's batched prefill log entries as pairs of row count and padded width. Equal prompts total 4,096 real tokens. Uneven prompts alternate 512 and 256 for 3,072 real tokens. A single 8 × 512 batch or two 4 × 512 batches both process 4,096 padded tokens. Empty traces indicate no logged batched step. Individual forwards are outside that counter.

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

## Concurrency and long-prompt controls

Use the same release executable, model, and cache as above. The first command keeps 16 slots available at every concurrency level. The second uses eight slots to match the preceding budget sweep. A 4,096-token prompt replaces the first 512-token prompt in each outlier burst. At c=1 the equal and uneven cases both replay a 512-token prompt. They serve as repeat controls. The additional c=1/4/16 sweeps use four output tokens to bound GPU time. Compare settings within each row pair because output lengths and available slots affect throughput.

```sh
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  timeout 260 python3 scripts/bench_rocm_cohorts.py --server "$SERVER" \
  --model "$MODEL" --out "$d/extended" --clients 1 4 16 \
  --cases equal uneven outlier --rounds 5 --tokens 4 --arms default off
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  timeout 240 python3 scripts/bench_rocm_cohorts.py --server "$SERVER" \
  --model "$MODEL" --out "$d/outlier" --clients 8 \
  --cases outlier --rounds 5 --tokens 8 --arms default off
cat "$d/extended/raw.jsonl" "$d/outlier/raw.jsonl" > "$d/controls.jsonl"
python3 scripts/bench_rocm_cohorts.py --report "$d/controls.jsonl"
```

[Raw controls](../../benchmarks/rocm_3983_gfx1151_controls.jsonl) record only the default and off arms for this wider matrix.

| c | Input | Arm | Bursts | Output tok/s (range) | p95 TTFT ms | Peak GiB | Max TPOT ms | Changed streams vs default |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | equal | default | 5 | 35.54 (35.18–35.68) | 71.5 | 11.164 | 13.1 | 0/5 |
| 4 | equal | default | 5 | 19.84 (19.75–20.17) | 686.8 | 14.411 | 39.2 | 0/20 |
| 16 | equal | default | 5 | 19.74 (19.69–19.89) | 2790.3 | 21.038 | 150.0 | 0/80 |
| 1 | uneven | default | 5 | 35.28 (33.38–37.10) | 73.8 | 11.548 | 13.0 | 0/5 |
| 4 | uneven | default | 5 | 19.69 (19.53–20.09) | 688.2 | 14.847 | 40.3 | 0/20 |
| 16 | uneven | default | 5 | 19.75 (19.69–19.78) | 2805.1 | 20.944 | 145.3 | 0/80 |
| 1 | outlier | default | 5 | 5.98 (5.91–6.19) | 620.1 | 12.796 | 15.3 | 0/5 |
| 4 | outlier | default | 5 | 1.74 (1.73–2.35) | 9076.3 | 17.259 | 43.2 | 0/20 |
| 16 | outlier | default | 5 | 17.28 (17.15–17.70) | 3656.5 | 19.239 | 911.8 | 0/80 |
| 1 | equal | off | 5 | 37.08 (35.61–37.39) | 68.9 | 10.996 | 12.1 | 0/5 |
| 4 | equal | off | 5 | 39.53 (39.38–40.96) | 283.1 | 13.531 | 109.6 | 2/20 |
| 16 | equal | off | 5 | 40.83 (40.63–41.25) | 1131.7 | 14.879 | 495.8 | 8/80 |
| 1 | uneven | off | 5 | 34.79 (33.35–35.50) | 76.2 | 11.404 | 12.4 | 0/5 |
| 4 | uneven | off | 5 | 44.11 (43.17–45.33) | 240.3 | 13.555 | 102.2 | 1/20 |
| 16 | uneven | off | 5 | 45.15 (44.84–45.53) | 952.0 | 14.383 | 447.5 | 7/80 |
| 1 | outlier | off | 5 | 6.05 (5.92–6.14) | 616.5 | 12.609 | 15.3 | 0/5 |
| 4 | outlier | off | 5 | 16.59 (16.42–16.88) | 919.3 | 13.603 | 97.2 | 2/20 |
| 16 | outlier | off | 5 | 29.88 (29.54–30.15) | 2091.4 | 15.488 | 479.5 | 5/80 |
| 8 | outlier | default | 5 | 29.93 (28.34–30.13) | 2043.5 | 14.411 | 198.7 | 0/40 |
| 8 | outlier | off | 5 | 41.72 (41.20–41.90) | 1436.5 | 13.017 | 115.1 | 4/40 |

One long prompt at c=4 exposed the largest padding cost. In four of five bursts 5,632 real tokens became 16,384 padded tokens, with 9.08 s median p95 TTFT across all five bursts. The off arm reduced this to 0.92 s but increased the slowest stream's average interval from 43.2 to 97.2 ms and changed two of twenty greedy outputs. At c=16 the scheduler kept the 4,096-token request out of the logged batches in every measured burst. The off arm then improved both metrics but changed five of eighty outputs.

All 15 single-client controls matched across settings. Within each setting the first request at c=4 and c=16 used the same prompt and seed as c=1. One of those 30 comparisons differed with default caps (c=4 outlier), none with cohorts disabled. Request order in the client does not identify an internal scheduler row. Greedy discrepancies and stream latency regressions preclude an automatic change on this device.

## Regression coverage

The 24 tests under `server::batch::prefill_cohort::tests::` passed, including `cohort_capable_models_get_the_cohort_caps_only_at_the_defaults` for automatic selection, unsupported models, CLI limits, and environment precedence. The eight host tests in `python3 tests/test_bench_rocm_cohorts.py` also passed.

Both additional sweeps completed with a clean guard (117 and 20 samples). Across all three release sweeps 40 of the 435 paired off-vs-default streams differed. On the integration test-fast binary the following focused Gemma fixtures passed under the GPU guard. They compare rows to standalone prefill, including last-real logits, padded rewind offsets, subsequent decode and rollback on sliding layers. Tiny-model parity does not establish full-checkpoint parity.

```sh
"$TEST_BINARY" server::batch::prefill_cohort::tests:: --test-threads=1
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  timeout 60 "$TEST_BINARY" \
  models::gemma4::gemma4_paged_sliding_tests::a_cohort_prefill_matches_each_row_prefilled_alone \
  models::gemma4::gemma4_paged_sliding_tests::a_padded_cohort_prefill_matches_each_row_prefilled_alone \
  models::gemma4::gemma4_paged_sliding_tests::speculative_rollback_rewinds_paged_sliding_layers \
  --test-threads=1
```

## Further checks

Omit `--clients`, `--cases` and `--arms` for all cap combinations and the extra `MLXCEL_PAGED_PREFILL_ROWS=1` control on builds supporting HIP scatter. Increase the timeout for that matrix. Use `--verify-alone` to save each prompt's single-request output in a separate file after timed bursts. Use `--tune` with a sibling `mlxcel` executable to profile paged decode splits once per geometry in a private cache before starting the first server. This tunes decode tactics independently of the prefill budget.

The release runs exclude those extra controls, full-checkpoint cache reuse, direct logit traces, other GPUs and additional weight formats. A separate test-fast sweep with HIP scatter was rejected by the GPU guard due to compiler contention and is excluded.
