# gfx1151 serving slots (#4001)

Keep four automatic slots for these two models. No alternative preserved
every greedy stream across the workload mix. No automatic override is
published. The serving tuner can still search process-wide knobs at four
slots. Use [the profile guide](../../docs/tuning-profiles.md#rocm-automatic-serving-slots)
for qualification and rollback.

## Release comparison

Radeon 8060S, gfx1151 wave32, 96 GiB visible GPU memory, ROCm 10.1.0.
The server was built at 38937f1f4 with the release profile. Both local
MLX checkpoints use affine 4-bit weights. Local download metadata identifies
Gemma 4 E2B revision `238767527555cb75a05732a84dff5d6ba0dd6809` and
Qwen3 8B revision `545dc4251c05440727734bcd94334791f6ab0192`.
The harness leaves admission,
cohort and QKV policy at their defaults, turns off tuning and uses the
same 16384-token unified context at each width. It checks current host
and GPU memory before every load. The fixture estimate is specific to
these two small checkpoints and this machine.

| Model and workload | Slots | Median output tok/s | TTFT p95 ms | TPOT p95 ms | Changed streams vs four |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 E2B burst | 4 | 70.40 | 262.75 | 29.78 | reference |
| Gemma 4 E2B burst | 8 | 67.03 | 280.89 | 30.37 | 2/20 |
| Qwen3 8B mixed | 4 | 28.10 | 1709.49 | 82.70 | reference |
| Qwen3 8B mixed | 8 | 32.42 | 996.81 | 144.18 | 7/40 |

See [all 48 cells](summary.csv) and the raw [Gemma](gemma.jsonl) and
[Qwen](qwen.jsonl) records. Each width uses a fresh server. Each case
warms up once, then measures five back-to-back rounds. Rounds pair by
seed, prompt hash and client index. Widths run in fixed order, so the
comparison is vulnerable to drift. A repeated four-slot control was
not included. The separate [cohort controls](../../docs/rocm-cohort-prefill.md)
show run-to-run variation even at identical caps. A different stream
blocks promotion but does not establish the cause.

All requests generate eight greedy tokens. Single and burst use one and
four clients respectively with 64 prompt tokens. Mixed uses eight clients
alternating 128 and 64 tokens. The held-out case uses four alternating
256 and 128 tokens. Throughput includes prefill. Tail columns are
nearest-rank percentiles across requests in ms. TPOT averages the intervals
after the first token per request. With only five single-client samples
p95 and p99 both select the maximum. Peak VRAM samples the entire device
every 20 ms during requests. Blank queue times mean the release build
predates admission tracing. Spill log lines are a diagnostic proxy.
The server exposes no exact spill counter in this trace.

## Reproduce

Use local models from the same revisions and a quiet card0. The script
requires a successful GPU guard and stops at the first failed request.

```bash
d=benchmarks/rocm_4001_gfx1151
for model in gemma-4-e2b-it-4bit qwen3-8b-4bit; do
  MLXCEL_CACHE_DIR=$(mktemp -d) scripts/rocm_gpu_guard.sh \
    --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
    python3 scripts/bench_rocm_slots.py "$server" "models/$model" --unified > "$model.jsonl"
done
python3 "$d/report.py" gemma-4-e2b-it-4bit.jsonl qwen3-8b-4bit.jsonl > summary.csv
python3 -m unittest discover -s "$d"
```

The release sweep completed 1020 measured requests without a failure.
Relative to four slots, 55 of 425 Gemma responses and 58 of 425 Qwen
responses differed at other widths.

## Integrated check

At f7af2b5d4 in the test-fast profile, the commands below record separate
diagnostics with four slots. Admission wait samples are in microseconds.
The four-client burst changed one stream. All other streams including
the 4096-token prompt matched. The longer case is a single smoke check.
The scatter switches request a path and do not prove its use on every row.

```bash
model=models/gemma-4-e2b-it-4bit
for b in 0 1; do
  MLXCEL_ROCM_PAGED_SLAB_PLAN=$b MLXCEL_PAGED_PREFILL_ROWS=$b \
  MLXCEL_ROCM_KV_SCATTER=$b MLXCEL_KV_INPLACE_WRITE=1 \
  scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
    python3 scripts/bench_rocm_slots.py "$server" "$model" --slots 4 \
    --unified --runs 1 --long >"slots-combined$b.jsonl"
done
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  mlxcel tune --serving --parallel 4 --ctx-size 16384 --serve-arg=--kv-unified \
  --clients 4 --prompts 8 --input-len 64 --output-len 8 \
  --knob MLXCEL_PREFILL_CHUNK -m "$model" --output e2b-serving.json
```

The tuner requested 64 input tokens and reported 49 actual prompt tokens.
The initial winner (4096) fell from 72.7 to 69.7 tok/s. Its two-run
mean of 71.2 against 70.3 did not clear the gain threshold. The
[recorded profile](e2b-serving.json) keeps defaults. A separate startup
fixture with the two-slot single-client measurements selected two slots,
respected an explicit four and rejected a stale version. The fixture
does not qualify across workloads and is excluded from shipped profiles.
