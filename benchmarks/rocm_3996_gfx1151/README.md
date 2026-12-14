# ROCm QMM profile smoke, 2026-12-14

The local Wave 2 integration included 5ee88e4e1, #3994 and #3995.
Radeon 8060S gfx1151, ROCm 10.1.0, HIP runtime 71626385, 96 GiB.
The optimized test-fast build exercised the new profile path. Release
measurements for the individual routes are in PR #4013. These smoke
measurements do not establish a release speedup.

Used mlx-community/Qwen3-8B-4bit at
`545dc4251c05440727734bcd94334791f6ab0192`, BF16, affine4 group 64.
The GPU guard accepted all three windows with 29, 5 and 16 samples.
Use a private empty cache for the first command and keep it for all trials.

```bash
export MLXCEL_CACHE_DIR=$(mktemp -d) MLXCEL_AUTOTUNE=cache
bin=target/test-fast
model=models/qwen3-8b-4bit
"$bin/mlxcel" tune --kernels --rocm-qmm --parallel 9 --quick -m "$model" --output exact.json
"$bin/mlxcel" tune --kernels --rocm-qmm --parallel 9 --quick --include-numeric -m "$model" --output q.json
"$bin/mlxcel" tune --kernels --rocm-qmm --parallel 9 --include-numeric --max-reps 25 --warmup-ms 5 --sample-ms 10 -m "$model" --output full.json
QMM_PROFILE_MODEL="$model" MLXCEL_TUNING_PROFILE=q.json MLXCEL_ROCM_QMM_TRACE=1 SHAPE=1024,4096 "$bin/examples/qmm_rows_sweep" 8,9,10 2 1
# Alternate off and q.json in fresh processes, five pairs.
QMM_PROFILE_MODEL="$model" MLXCEL_TUNING_PROFILE=q.json SHAPE=1024,4096 CHECK=1 QMM_REPORT=1 "$bin/examples/qmm_rows_sweep" 9 64 1
# Alternate off and full.json in fresh processes, five pairs.
MLXCEL_TUNING_PROFILE=full.json "$bin/mlxcel" generate -m "$model" --no-chat-template -p 'A B C D E F G H I' --temp 0 -n 8
```

The exact pass left the default. In the numerical pass, dequantization plus
GEMM differed from the rule by at most 0.0078125 with relative RMS error
0.00006826. Its medians were 81.71 and 81.99 µs versus 313.39 and
313.24 µs for the rule. Only M=9 matched the KV entry. A stale ABI,
`MLXCEL_AUTOTUNE=off`, `MLXCEL_TUNING_PROFILE=off` and
`MLX_ROCM_WMMA_QMM=0` each suppressed hits in separate processes.

| Workload | Off, median [min, max] | Profile, median [min, max] |
|---|---|---|
| KV 9 × 4096 by 1024, µs | 362.31 [295.71, 396.88] | 97.56 [87.44, 101.44] |
| KV peak active bytes over 64 products | 77,676,544 | 614,547,456 |
| Greedy generation, tokens/s | 19.08 [16.35, 21.54] | 21.64 [17.90, 22.39] |

Each QMM process warms up a full group before timing. Both arms had
0.03108 maximum absolute error against a float32 reference. Single-launch
dequantization used 8,421,376 extra bytes during tuning. Queuing 64 products
amplified that peak. Check memory for your actual workload before deployment.

The KV-only profile had no hits on this model run. An untimed trace with
the full profile logged 144 QMV and 72 dequantization decisions on the
12288 and 4096 output widths. A selector query can also come from the
dense substitution predicate. All ten fresh runs produced the same eight
tokens and reported 4.29 GB peak during load. The generation ranges overlap.
See [raw measurements](raw.jsonl). Leave defaults unchanged.
