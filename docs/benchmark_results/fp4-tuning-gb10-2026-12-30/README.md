# FP4 profile qualification on GB10, 2026-12-30

This is a local acceptance run for [#4595](https://github.com/lablup/mlxcel/issues/4595).
Keep the shipping defaults unchanged. A profile selects arithmetic only for
its own checkpoint, device and execution identity. It can be used beyond
the workload that earned it, so check that workload separately.

## Hardware and scope

| Device | Evidence in this run |
|---|---|
| NVIDIA GB10, SM121 | CUDA, driver 580.196.07, unified memory, one GPU. All GPU work serialized with `gpu-lock`. |
| B200, SM100 | No device available. No runtime qualification. See [B200 serving work](https://github.com/lablup/mlxcel/issues/3725). |
| B300, SM103 | No device available. No runtime qualification. |

**Clock conditions matter.** The operator reported a stability-related clock
limit. We preserved the machine configuration. The local 300–2200 MHz GPU
clock service was inactive and samples exceeded 2200 MHz. NVIDIA reported
2418 MHz for both application and default application clocks and 3003 MHz
as the maximum. None of those fields establishes an active lock.
We sampled [GPU telemetry](clocks.csv) about every two seconds during part
of the run. Across 204 of 566 samples with GPU utilization at least 50%,
SM clocks ranged from 2359 to 2561 MHz, with a median of 2502 MHz.
The effective cap is unconfirmed. A CPU build overlapped part of tuning
and may have affected host timings.
Treat these as within-run comparisons on this host. Do not extrapolate
absolute throughput to an unrestricted GPU or normalize earlier results by
an assumed clock ratio.

The [hardware matrix](../fp4-blackwell-qualification-2026-12-28/README.md)
distinguishes compiled images from executed kernels. The earlier
[MXFP4](../gpt-oss-mxfp4-qualification-gb10-2026-12-28.md) and
[NVFP4](../nvfp4-qualification-sm121-2026-12-28.md) traces supply the
full-W4A4 baselines. In particular, full W4A4 raised 20B PPL by 16.379%,
and the routed Gemma 26B case flipped 46/630 decided positions. Their
corpora, policies and TF32 settings differ from this run. The static
Gemma 31B exploratory result does not qualify a production path.

## Retained KV quality and synchronous timing

The two candidates request W4A4 for ordinary and chunked prefill, then
W4A16 for decode and speculative verification. The protected candidate keeps
the first and last four layers on W4A16 throughout. The evaluator retains
the KV cache through each history. It scores the last position of a 512-token
prefill or each of five chunks of a 513-token prefill (128, 128, 128, 128, 1),
then 64 one-token steps and two four-token verification blocks. Each split
has 150 scored positions. The held-out split evaluates only the finalist.
This small, repository-text integration check does not establish task accuracy.

PPL change is 100 times `expm1` of the difference in summed negative log
likelihood divided by scored tokens, relative to forced W4A16. A decided
position has a reference top-two gap of at least two logits. The gate allows
at most +2% PPL and zero decided flips. Quality failures receive no timing.
Totals below are synchronous model timings for 512 input and 64 output
tokens at one client, medians of three warm measurements. The 20B worker
also had the staged kernel tactics. Other models used standalone precision
search. Compare each worker with its own controls.

| Checkpoint | W4A16 ms | Protected tuning PPL, flips | Unprotected tuning PPL, flips | Held-out PPL, flips | Outcome |
|---|---:|---|---|---|---|
| GPT-OSS 20B | 1332.80 | +1.468%, 0/49 | +16.036%, 1/49 | −0.356%, 0/65 | Protected, 1067.36 ms |
| GPT-OSS 120B | 2431.09 | −2.616%, 0/59 | −1.045%, 0/59 | +0.049%, 0/69 | Unprotected, 1588.47 ms |
| Gemma 4 26B-A4B | 2477.72 | +1.565%, 2/96 | +44.528%, 4/96 | No finalist | Both rejected |
| Gemma 4 31B | — | Ineligible | Ineligible | No finalist | Device target unregistered |
| Qwen3 30B-A3B | 1585.15 | −1.307%, 0/76 | −1.304%, 0/76 | +0.568%, 0/74 | Protected, 1450.54 ms |

Gemma 31B had all 180 gated MLP projections across 60 layers excluded
by the GB10 target registry. Recheck with `tune --precision --dry-run`.
Only the config SHA-256 was recorded for this checkpoint,
`aa03a6a490fb743b8186f09c60ec39a30fdbaf7c3a18dfef8e52a62c2beb9ae4`.

GPT-OSS 120B selected unprotected prefill. It saved 182 ms compared with
protected prefill (1770.44 ms) but used 796 MiB more at peak. It used
933 MiB more than the unchanged default. The 20B choice therefore does
not provide a general rule for which layers to protect.

The 26B protected candidate met the PPL limit but changed two decided
positions, one with a 5.75-logit margin. No profile was written. On Qwen3,
unprotected prefill took 1448.99 ms, only 1.55 ms less than protected
prefill, within the measured variation. The protected arm used 292 MiB
less peak memory and won the tie. Relative to forced W4A16 the protected
arm reduced first-token time from 274.44 to 151.33 ms. Against the
unchanged default, time per subsequent token rose from 20.49 to 20.67 ms.

A separate [earlier Qwen3 run](https://github.com/lablup/mlxcel/pull/4615)
shows why a fast finalist still needs validation. At 128 input and 32
output tokens, unprotected full W4A4 took 603.99 ms against 694.97 ms
by default but exceeded the held-out limit (+5.353%). That result was
rejected. It is not a timing control for this workload.

[Per-split quality](quality.csv) includes flips, non-finite counts and
logit errors. [Timings](timing.csv) include the relative median absolute
deviation, output rate and allocator peak. [Dispatch](dispatch.csv) records
the actual kernel sites observed by the counter mask. A request can reach
both guarded W4A16 and W4A4 sites. Site records do not count individual layers.
[Checkpoint identities](checkpoints.json) bind the weight files and metadata.

## Streaming verification

The GPT-OSS 20B combined run at 512 input and 64 output tokens used a fresh
server per arm, a warmup and three measured rounds. The table gives medians.
Total latency fell 19.3% against the unchanged process. Peak allocation rose
by about 397 MiB. The gain came mainly from prefill. Two kernel tactics and
the protected precision policy were published. The serving knob stayed at
its default. This comparison includes the kernel tactics.

| Arm | TTFT ms | TPOT ms | Total ms | Output tokens/s | Spread | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 485.05 | 13.01 | 1304.72 | 49.05 | 0.35% | 14776545432 |
| Forced W4A16 | 500.04 | 12.94 | 1315.13 | 48.66 | 0.39% | 15305425048 |
| Combined | 239.68 | 12.84 | 1052.79 | 60.79 | 1.31% | 15192567960 |

### Profile versus explicit rollback

The [streaming probe](serve.py) uses one server with the selected profile
and a fresh server with the same file and `MLXCEL_FP4_MODE=w4a16`. Both
keep the kernel tactics. This isolates the effect of the precision setting
from disabling the entire file. The process has 32 slots and a shared
81920-token context. One client sends 2048 input tokens and requests 256
outputs. Eight and 32 clients each send 512 input tokens and request 64
outputs. Every response must report the requested lengths. The server
reported four 512-token chunks on each long prompt.

The probe warms up with one 512+64 request per server and replays the same
prompts across arms. All three rounds count, including first use of each
batch size. Values below are medians of per-round request means. Throughput
divides the whole round's output token count by its wall time. Spread is the
median absolute deviation of that rate divided by its median. The peak is
the largest allocator reading so far in that server. See [all rounds](streaming.csv).

| Clients | Mode | TTFT ms | TPOT ms | Total ms | Output tokens/s | Spread | Peak bytes |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | profile | 1255.86 | 12.58 | 4447.71 | 57.55 | 0.01% | 15314407576 |
| 1 | rollback | 2194.68 | 12.59 | 5386.38 | 47.52 | 0.24% | 14898402072 |
| 8 | profile | 1040.55 | 48.26 | 4072.98 | 125.63 | 0.38% | 15673162648 |
| 8 | rollback | 2112.91 | 61.54 | 5992.55 | 85.41 | 1.04% | 15655267736 |
| 32 | profile | 3816.38 | 132.27 | 12156.78 | 168.36 | 0.15% | 16192218456 |
| 32 | rollback | 7766.57 | 191.55 | 19834.28 | 103.21 | 0.20% | 15766891904 |

The profile arm's first 8-client round took 21.67 s per request on average
versus about 4.06 s in the following rounds. At 32 clients, the first
round took 26.32 s versus about 12.15 s. The median hides this delay.
Caution is warranted when extrapolating from warmed servers. The profile
arm ran first. Reusing its port immediately failed before the rollback
server started, so the probe uses separate ports and the rollback arm ran
separately. Process order and shared compilation caches can affect first use.

## Cold starts and rollback

Each selected file was inspected with `tune --show-profile` and loaded in
a new generation process. The [execution traces](reload.csv) show W4A4
only with the profile active. Forcing W4A16 with the file still present
and setting the profile to `off` both ran only W4A16 and yielded identical
16-token greedy sequences for each model. The digest covers decimal token
IDs joined by single spaces. An unknown phase means the trace omitted it.

GPT-OSS 20B (`all20`) and Qwen3 30B (`qwen`) also matched with the profile
active. GPT-OSS 120B (`mx120`) changed the fifth token from 7890 to 8224.
Passing the quality gate does not guarantee identical generated text.

## Reproduction

The CUDA test-fast binary used the sources of
`3c51e21ae001305392b701027b7d2bfdb937f0d5` (PR #4635),
SHA-256 `45629e51ea295ff57068208c2dff30b87f418567a5db1f839f2637213ebb58c4`.
The report worktree was based on `d3a6b7f25`. MLX was pinned to
`de54280a69d82dbdb0e7394b696773e7961317cc`. The corpus was that checkout's
`README.md`, SHA-256 `32e50c0777399afa9aba1df105700df4bfe0d78d3d5f89c382069d42939fe2a4`.
Leave TF32, tuning and FP4 overrides unset. Use a fresh output directory.

```bash
cargo build --profile test-fast --features cuda --bin mlxcel
bin=target/test-fast/mlxcel
out=$(mktemp -d)
common=(--parallel 1 --clients 1 --prompts 1 --input-len 512 --output-len 64
        --max-ppl-increase 2% --max-trials 2 --eval-corpus README.md)
model=models/gpt-oss-20b-mxfp4
gpu-lock run --tag combined -- "$bin" tune --all -m "$model" "${common[@]}" \
  --include-numeric --ctx-size 4096 --port 19895 --knob MLXCEL_PREFILL_CHUNK \
  --quick --reps 5 --max-reps 5 --warmup 1 --sample-ms 1 --warmup-ms 1 \
  --output "$out/all20.json"
for name in qwen3-30b-a3b-nvfp4 gemma-4-26b-a4b-it-nvfp4 \
            gemma-4-31b-it-nvfp4 gpt-oss-120b-mxfp4-q4; do
  gpu-lock run --tag precision -- "$bin" tune --precision -m "models/$name" \
    "${common[@]}" --output "$out/$name.json"
done
```

The standalone search keeps a `.precision-progress.json` sidecar. For the
combined run the sidecar was copied from the private trial directory during
the final comparison, before automatic cleanup. Preserve the published
file only if a winner passes. A different device or run can reject every arm.

To repeat the cold-start check, use the published file for each selected
model. The example uses the combined 20B file. Run the trace outside the
timing loop.

```bash
prompt=$(printf ' The city is on the river.'%.0s {1..72})
profile="$out/all20.json"
gpu-lock run --tag inspect -- env MLXCEL_TUNING_PROFILE="$profile" \
  "$bin" tune --show-profile -m "$model"
for arm in profile forced off; do
  (
    export MLXCEL_TUNING_PROFILE="$profile"
    if [ "$arm" = forced ]; then export MLXCEL_FP4_MODE=w4a16; fi
    if [ "$arm" = off ]; then export MLXCEL_TUNING_PROFILE=off; fi
    gpu-lock run --tag reload -- env MLXCEL_PRINT_TOKEN_IDS=1 MLXCEL_FP4_TRACE=1 \
      "$bin" generate -m "$model" -p "$prompt" -n 16 --temp 0 --no-chat-template \
      >"$out/$arm.log" 2>&1
  )
done
gpu-lock run --tag stream -- python3 docs/benchmark_results/fp4-tuning-gb10-2026-12-30/serve.py \
  "$bin" "$model" "$profile"
```

## Checks and limits

- CUDA test-fast on GB10 passed 115 focused tests for tuning, profile
  startup, quality and FP4 runtime selection. The ignored checkpoint identity
  test passed separately with GPT-OSS 20B. All five tests from
  `make verify-test-cuda-qmm-determinism` passed with TF32 disabled.
- `cargo check --workspace --no-default-features -j4` passed on Linux
  aarch64, as did `make verify-env-var-docs verify-kernel-dtype-keys`.
- The streaming sweep covers only GPT-OSS 20B. Its longer contexts and
  concurrent requests measure service behavior without a separate quality
  evaluation at those shapes. The full CUDA suite, Metal, ROCm, B200 and
  B300 were not run.
