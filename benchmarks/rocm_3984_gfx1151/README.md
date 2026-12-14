# Idle-wake admission on gfx1151

Keep the 5000 µs default. Disabling the window cut median cold TTFT from 55.12 to 52.76 ms, but jittered p95 rose from 242.81 to 260.80 ms. Serial replacements already bypass the wait when the scheduler expects one request. Their remaining variation shows the limits of attributing client latency differences to this knob.

The 2000 µs arm improved median jittered throughput by 5.5% (60.09 to 63.38 tokens/s) and matched every jittered output. Its synchronized throughput overlapped the default range and one synchronized stream changed. Every alternative gap changed at least one greedy burst output. Arrival order and batch composition can vary between runs, and these results cannot establish the cause of the differences. All single-client IDs matched. For a strictly interactive deployment, evaluate `MLXCEL_ADMISSION_COALESCE_US=0` against the local latency target before allowing concurrent traffic.

The GPU guard accepted the run as clean across 66 samples. The following results describe a short workload on one device.

## Release measurements

Each row uses five bursts. TTFT percentiles pool individual requests within a case and gap. The observed p95 is the maximum for singles. The throughput column reports the median and the observed range. Changed streams compare complete greedy ID sequences against the 5000 µs arm by case, client and round. [Raw bursts](raw.jsonl) include every output ID.

| Trace | Gap (µs) | TTFT p50 / p95 (ms) | Output tok/s (min–max) | Changed streams |
|---|---:|---:|---:|---:|
| cold | 0 | 52.76 / 53.58 | 52.81 (48.56–53.60) | 0 |
| cold | 500 | 52.82 / 53.16 | 52.33 (52.04–53.01) | 0 |
| cold | 1000 | 48.93 / 56.51 | 54.26 (51.67–54.85) | 0 |
| cold | 2000 | 51.72 / 55.83 | 51.66 (50.12–54.31) | 0 |
| cold | 5000 | 55.12 / 56.58 | 50.88 (49.95–51.55) | 0 |
| jitter | 0 | 230.64 / 260.80 | 59.96 (57.30–62.83) | 3 |
| jitter | 500 | 232.11 / 233.68 | 61.66 (61.10–61.97) | 3 |
| jitter | 1000 | 198.45 / 237.44 | 62.04 (61.76–63.37) | 3 |
| jitter | 2000 | 222.16 / 225.28 | 63.38 (61.98–63.91) | 0 |
| jitter | 5000 | 239.29 / 242.81 | 60.09 (58.88–60.65) | 0 |
| serial | 0 | 40.12 / 40.82 | 58.84 (57.49–61.24) | 0 |
| serial | 500 | 39.60 / 40.50 | 60.12 (59.09–61.71) | 0 |
| serial | 1000 | 39.59 / 40.27 | 58.97 (58.41–59.51) | 0 |
| serial | 2000 | 39.34 / 42.59 | 60.18 (55.79–60.53) | 0 |
| serial | 5000 | 42.59 / 50.37 | 58.12 (51.43–59.35) | 0 |
| sync | 0 | 238.14 / 242.62 | 60.41 (59.78–62.18) | 1 |
| sync | 500 | 241.92 / 243.94 | 59.76 (59.69–60.44) | 2 |
| sync | 1000 | 243.64 / 246.14 | 59.97 (59.15–60.16) | 0 |
| sync | 2000 | 244.82 / 246.83 | 59.52 (59.13–60.10) | 1 |
| sync | 5000 | 240.79 / 248.08 | 59.67 (59.02–60.04) | 0 |

Across all arms, peak sampled device usage was 12.31 GiB and host RSS reached 4.68 GiB. All 250 requests met the length and stop checks.

## Reproduction

The release comparison uses the #3981 baseline build at `38937f1f4669eb826f6ed04eb4b4c38f50b98115` for every arm. The only treatment is the server environment variable `MLXCEL_ADMISSION_COALESCE_US`. The server caches this setting at first use, so the harness restarts it between arms. Run from a checkout containing the harness with the baseline worktree and model paths adjusted to match the host.

```bash
export ROCM_PATH=/opt/rocm MLX_ROCM_ARCHITECTURES=gfx1151
git worktree add --detach ../wt-epic-3980-38937f1f4 38937f1f4669eb826f6ed04eb4b4c38f50b98115
(cd ../wt-epic-3980-38937f1f4 && cargo build -p mlxcel --release --features rocm --bin mlxcel --bin mlxcel-server --bin mlxcel-bench-decode)
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  python3 scripts/bench_rocm_admission.py \
  --server ../wt-epic-3980-38937f1f4/target/release/mlxcel-server \
  --model ../../../models/gemma-4-e2b-it-4bit --out /tmp/ep3984-release
python3 scripts/bench_rocm_admission.py --out /tmp/ep3984-release --summary
```

AMD Radeon 8060S Graphics (gfx1151), ROCm 10.1.0, Gemma 4 E2B IT at revision `238767527555cb75a05732a84dff5d6ba0dd6809`, affine 4-bit weights in groups of 64, FP16 KV. Four slots, 2,048 prefill tokens, greedy sampling, cache_prompt false, ignore_eos true. Every completion must evaluate 32 input tokens and deliver six output IDs with a length stop and no truncation. The client reuses the exact-length tokenizer and streaming parser from [the paired benchmark](../../docs/rocm-paired-benchmark.md).

Each server receives a discarded warm-up for all four cases. Five paired rounds reuse identical seeds across gaps, with fresh prompts per round and client. The arms run in order 5000, 0, 2000, 500, 1000 µs, so slow changes in system state can affect comparisons. Cold and synchronized traces start after a 1.1 second pause. Serial starts immediately after a cold single finishes. Jitter starts after all four synchronized streams finish, with intended client offsets of 0, 1, 2 and 3 ms. Each burst uses a client barrier. The raw `sent_ms` field captures actual relative client start times. The four-client traces exercise full slot demand for short bursts. Sustained overload, other architectures and larger checkpoints remain unmeasured.

The harness disables tuning profiles to isolate admission. Pass `--autotune-cache DIR` to repeat with the same precomputed kernel cache across all arms, prepared with `MLXCEL_CACHE_DIR=DIR mlxcel tune --kernels --quick -m MODEL --parallel 4`. The existing [autotune catalog](../../src/lib/mlxcel-core/src/autotune/catalog.rs) includes 0, 2000, 5000 and 10000 µs. The 500 and 1000 µs sensitivity checks use explicit overrides. Unset the override and restart to restore the normal policy.

## Reading the traces

TTFT is the time from each client's HTTP request to its first streaming token. Completed output tokens/s divides all returned tokens by elapsed time from the first client start through the final stop, including arrival offsets and prefill. Device memory samples read card0's device-wide VRAM usage every 10 ms during requests and can miss short peaks. Host RSS is the process high-water mark including warm-up.

The baseline predates the optional debug events, so its `events` lists are empty. Repeat the same command with a server built from this checkout and a fresh output directory to measure scheduler behavior. The harness sets `RUST_LOG=info,mlxcel::admission_probe=debug`. The wake event records expected replacements (zero denotes cold), generation arrivals including the initial wake and pending prefill depth when the window closes. Disabled windows report one arrival and the historical estimate for reference. Cancelled generations can count as arrivals even if they never enter prefill. Cache warm-ups do not count. A busy scheduler can skip the idle wake entirely.

The prefill event records microseconds from scheduler sequence creation at enqueue to entry into prefill. It excludes HTTP parsing, time in the inbound channel and the subsequent GPU forward pass. It includes scheduler preparation after sequence creation and can include earlier work on resumed sequences. These short traces assume no preemption. Do not infer queue time from client TTFT or treat the extra logging as free.
