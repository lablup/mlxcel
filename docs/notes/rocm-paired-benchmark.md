# Paired ROCm benchmarks for #3981

Use the same host, compiler, runtime, power settings, model files and client for both builds. For the #3650 comparison the two detached worktrees must contain the exact source revisions below. Keep their Cargo output directories separate and leave the source trees clean until the run ends.

```bash
export ROCM_PATH=/opt/rocm MLX_ROCM_ARCHITECTURES=gfx1151
export OPENSSL_LIB_DIR=/usr/lib/x86_64-linux-gnu OPENSSL_INCLUDE_DIR=/usr/include
export CARGO_BUILD_JOBS=6 CMAKE_BUILD_PARALLEL_LEVEL=4
unset CARGO_TARGET_DIR
for rev in 5e9cd000a 38937f1f4; do
    git worktree add --detach "../baseline-$rev" "$rev" || exit 1
    (cd "../baseline-$rev" && cargo build -p mlxcel --release --features rocm \
        --bin mlxcel --bin mlxcel-server --bin mlxcel-bench-decode) || exit 1
done

scripts/rocm_gpu_guard.sh --max-attempts 1 --log /tmp/pair-guard.log -- \
    python3 scripts/bench_rocm_pair.py --before ../baseline-5e9cd000a \
    --after ../baseline-38937f1f4 --out benchmarks/pair-untuned \
    --model-dir models --device gfx1151 --rocm "$(cat /opt/rocm/core/.info/version)" --mixed
```

Use a fresh output directory per attempt. A guard exit of 75 invalidates the entire attempt. A benchmark exit of 1 indicates incomplete data, failed measurements or a greedy trace discrepancy. Inspect the JSONL and logs before drawing conclusions. Save checkpoint repository revisions alongside the report. The config and weight index fingerprints in the rows identify metadata, not weight bytes. Archive the exact build flags and any environment overrides. Keep all unrelated tuning overrides unset.

The default matrix includes Gemma 4 31B affine, NVFP4, MXFP4, Gemma 4 E2B affine and Qwen3 8B affine. The five rounds alternate A/B and B/A, followed by a repeated A for the noise estimate. Each direct process warms up on the deterministic built-in prompt before measuring. Every serving arm runs in a fresh process and warms each workload separately. Use `--clients 1 4 8 16 32` only where capacity allows. The independent `--slots` setting defaults to four. The mixed case alternates the target and half-length prompts. The native streaming endpoint reports the actual prompt and completion counts, stop type and generated token IDs. Direct measurements expose counts and timing only. Check greedy token traces on the serving path. The prompt seed varies between rounds and remains identical across arms.

For a short validation run add `--models gemma-4-e2b-it-4bit --contexts 512 --clients 1 --samplers greedy --rounds 1 --output-tokens 16`. Use five or more rounds and the full 128-token budget for a performance decision.

## Autotuning control

Repeat the same command with a different output directory and `--tune`. This profiles `mlxcel tune --op paged-decode-splits` in each worktree before timing, with separate tactic caches under the run directory. The shape list uses the checkpoint's local and global dimensions. Gemma 4 31B uses 256/32/16 and 512/32/4 for head dimension, query heads and KV heads. A rejected sweep stops the tuned run and preserves its log. The measured processes consume cached tactics via `MLXCEL_AUTOTUNE=cache`. A cache miss still uses the default tactic. A populated cache alone does not prove the model dispatch reached the v1 paged kernel. Both arms disable automatic serving profiles with `MLXCEL_TUNING_PROFILE=off` to isolate the kernel treatment. Compare separate untuned and tuned reports before enabling a tactic.

## Interpretation

- `manifest.json` records source and ROCm overlay revisions, settings and reported device limits. `raw.jsonl` retains each measurement and any failures. Direct peak memory is the MLX allocator high-water mark. Serving peak RSS is the lifetime host-process high-water mark, including warm-up. It cannot establish device memory usage.
- `comparison.json` groups complete triplets by workload. The table reports median rates, median paired percent changes, their full range and the maximum absolute repeated-A delta. A change inside this observed noise floor or based on fewer than five rounds remains unresolved. Do not promote a change on a failed or incomplete run.
- Serving TTFT and TPOT are in milliseconds. Each row reports nearest-rank p50/p95/p99 over successful requests in that burst. Small bursts cannot estimate population tail latency reliably. TPOT includes stream finalization after the first token. Throughput divides successful output tokens by wall time including failed requests. Trace mismatches and missing streamed IDs are reported separately.

## Radeon 8060S results for #3981

[Measurements](../../benchmarks/rocm_3981_gfx1151/measurements.csv) cover ROCm 10.1.0, gfx1151, Gemma 4 E2B affine 4-bit, greedy 512 in and 128 out, four server slots and one client. Both revisions used cargo build --release --features rocm with MLX_ROCM_ARCHITECTURES=gfx1151. Each treatment ran five alternating pairs plus a repeat of the older build in every round. The GPU guard marked both runs clean. The CSV records the model configuration and shard index hashes, seed, counts, memory and serving token hashes. Serving latency observations are per request. Five requests per arm cannot estimate production tail latency reliably.

| Mode | Path | 5e9cd000a tok/s | 38937f1f4 tok/s | Median paired change | Largest repeat difference |
| --- | --- | ---: | ---: | ---: | ---: |
| [Default](../../benchmarks/rocm_3981_gfx1151/default.json) | Direct | 78.25 | 77.46 | -1.41% | 2.22% |
| Default | Serving | 74.85 | 75.23 | +1.90% | 4.71% |
| [Cache](../../benchmarks/rocm_3981_gfx1151/cache.json) | Direct | 78.06 | 77.65 | -0.85% | 1.10% |
| Cache | Serving | 75.05 | 75.43 | +0.06% | 3.57% |

Every throughput change was within the repeat differences. All serving traces matched across revisions in each round. Both revisions kept the default split counts of 28 and 14. The server also used paged v2, so this experiment cannot establish v1 cache hit rates. Preserve the defaults.

Reproduce by restricting the command above to `--models gemma-4-e2b-it-4bit --contexts 512 --clients 1 --samplers greedy --rounds 5 --output-tokens 128`, then repeat with a fresh output path and `--tune`. Use separate release builds of the three executables in each checkout.

The 31B measurements remain separate. NVIDIA Gemma-4-31B-IT-NVFP4 revision 4135a98a9b728a548947683219633b25682223ac timed out during ModelOpt repacking after 1200 seconds on 5e9cd000a while compilation was active. This was a load diagnostic. The MLX Community MXFP4 checkpoint at 727417543e2bf99528c00d70d35a76cc0df5b0ab generated a correct short completion on the existing 0.10.0-beta.2 build. Neither diagnostic supplies paired rates. The E2B result cannot be extrapolated to 31B, longer contexts, higher concurrency or other architectures.
