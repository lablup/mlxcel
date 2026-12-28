# Benchmark results

Keep results and decisions, not the history of every attempt. See [methodology and retention rules](../benchmarks.md#result-retention-and-release-consolidation).

## Final reports

Reports keep their own measured versions, workload definitions and caveats. They are not all measurements of the latest release; do not combine their rates without matching conditions. Historical decode-rate definitions are preserved, not silently recalculated.

- [Cross-hardware navigation and compatibility](model_tests.md)
- [Historical Apple Silicon/reference-runtime comparison (2026-05-19)](benchmark-report.md)
- [GB10 text and VLM final sweep](model_tests_gb10.md)
- [M1 Ultra text and VLM final sweep](model_tests_m1ultra.md)
- [M5 Max text and VLM final sweep](model_tests_m5max.md)
- [Strix Halo text, VLM and serving sweep](model_tests_strixhalo-gfx1151.md)
- [GB10 embeddings/rerank](embeddings-rerank-gb10-2026-11-04.md)
- [M1 Ultra embeddings/rerank](embeddings-rerank-m1ultra-2026-09-09.md)
- [M5 Max embeddings/rerank](embeddings-rerank-m5max-2026-09-09.md)
- [GB10 image generation/editing](imagegen-gb10-2026-11-04.md)
- [M3 Ultra final native-batching qualification](native-batched-decode-m3ultra-2026-10-27.md)
- [M1 Ultra final window-SDPA routing evidence](native-window-sdpa-m1ultra-2026-10-26.md)
- [M3 Ultra Qwen3.8-Flash-Next qualification](qwen4-exp-m3-ultra-2026-10-23.md)
- [M3 Ultra final MTP/streaming/memory acceptance](qwen4-exp-deferred-measurements-m3ultra-2026-11-10.md)
- [ROCm OpenXLA/IREE qualification and boundaries](xla_iree_rocm_qualification.md)

## Records with explicit validation gaps

These remain standalone because their reports leave a substantive measurement gate unfilled. This list describes the evidence in the records, not the current GitHub issue status.

- [FP4 Blackwell hardware qualification matrix](fp4-blackwell-qualification-2026-12-28/README.md): GB10/SM121 has native, composed, and fallback runtime evidence, while B200/GB200, B300/GB300, Jetson Thor, and RTX Blackwell remain compile-only or untested with exact runnable commands (#4546).
- [IREE v3.14.0 pin re-qualification, gfx1151](xla-iree-3.14-requalification-gfx1151-2026-12-03.md): paired old/new gates on `local-task` and `hip` all pass, but batched Llama-3.2-1B throughput on `hip` falls 17% at v3.14.0, traced to slower capacity-256 prefill matmuls from the new compiler with unchanged lowering configs (#3429). Metal and CUDA were not run.
- [Plain versus block-built KV history on Qwen3-0.6B, GB10](kv-history-classification-qwen3-gb10-2026-12-19.md): every reproducible run with `W >= 16` is rounding-equivalent under the per-element comparator of #4121 (at most 111 bf16 steps against a bound of 256, 4 in layer 0), and the CUDA kernels change at 4 and 8 rows, not between 8 and 16; the Metal step is in the M3 Ultra record below.
- [OpenXLA prefill in chunks, GB10](xla-chunked-prefill-gb10-2026-12-25.md): a prefill of 1024 tokens per call makes a 512-token prompt about four times faster at capacity 4096 and lets Ministral 3 3B run at 32768 (#4417). A prompt that fills its capacity can be slower, and Metal and ROCm were not run.
- [OpenXLA prefill compiled for the running GPU, GB10](xla-cuda-prefill-gb10-2026-12-24.md): naming the GPU in the IREE compile lets the prefill matmuls use tensor cores, 10 times faster on Gemma 4 31B and 3.8 times on GLM-4.5-Air (#4365). Metal, ROCm and other NVIDIA GPUs were not run.
- [Decode across the LongRoPE threshold, GB10](longrope-crossing-gb10-2026-12-24.md): encoding a Phi-3.5 sequence again at position 4096 keeps decode coherent where switching tables in place broke it, for one pause of about 0.7 s (#4381). Metal and ROCm were not run.
- [Verify-block rows on the decode step's kernels, GB10](verify-block-rows-gb10-2026-12-24.md): with `MLXCEL_SDPA_DETERMINISTIC=1` a token-only verify block equals single-token decode on ten 4-bit dense checkpoints at widths 2 to 16 (#4324). Unquantized products and MoE layers still differ, and Metal and ROCm were not run.
- [Muse Glimmer and Inkling 2 DFlash verify on the decode step's kernels, GB10](muse-inkling2-dflash-verify-gb10-2026-12-25.md): the exactness probe now passes on GB10 for both families (#4419); Glimmer drafts 20 to 46% faster than classic decode on code and 7 to 29% on prose on the 4-bit target, 31 to 62% on OptiQ 4-bit and 2 to 3.4 times as fast on bf16, while Inkling 2 Mini is exact but not faster. Glimmer text matches a drafter-less server below 256 cached positions, or at any length with `MLXCEL_SDPA_DETERMINISTIC=1` on both. Metal and ROCm were not run.
- [Plain versus block-built KV history on Qwen3-0.6B, M3 Ultra Metal](kv-history-classification-qwen3-metal-2026-12-21.md): every run is equal or rounding-equivalent (at most 147 bf16 steps at `W = 16` against a bound of 256, 4 in layer 0); the Metal step between `W = 8` and `W = 16` is attention leaving `sdpa_vector` for the full-attention kernel at 9 query rows. The M1 Pro boundary of #4121 was not re-measured on M1 hardware.
- [Few-row dense GEMV cap on M1 Pro against the 32x32 steel tile](few-row-dense-gemv-rows-m1pro-2026-12-21.md): the batched GEMV wins at 2 rows and the steel tile from 3, so `MLXCEL_DENSE_GEMV_ROWS` defaults to 2 (#3774); M1 Ultra and M2 were not measured, and run 1's cap-0 steel-tile cells were not reproducible (run 2's same-boot cap 2 against cap 6 pairing and the rebuilt-default ladder carry the decision).
- [MLA absorbed decode](mla-absorbed-decode-m1ultra-2026-08-02.md): real-checkpoint token parity was not available; default-on is not justified by synthetic memory savings.
- [Gemma 4 block-4 verification with affine `qmv_wide` on M2 Pro](qmv-wide-m2-pro-2026-12-23.md): `MLXCEL_QMV_WIDE=force` fails the MTP exactness probe, also when every 4-row affine product is made to reach `qmv_wide`, so the generation-15 threshold stays (#3402). The host was busy and decode spreads were 4.2% to 14.5%, so the timings are diagnostic only.
- [Scheduler-owned sequence state, decode rate on GB10](scheduler-owned-state-decode-gb10-2026-11-23.md): main against the #3254 branch for Gemma 3 and Qwen 3.5 with a null arm; no cell shows a decode regression. Gemma 3 at `B = 4` was 2% to 4% below main on a loaded host and is at or above main (+3% to +6%) on a quiet one.
- [Turbo3Asym KV host readbacks and the on-device codec on GB10](turbo3-readback-share-gb10-2026-11-27.md): the readback share before #3274 (76% / 78% / 82% of a decode step) and decode after it (4.1x / 3.8x / 4.4x); no Apple Silicon run, and no batched (B>1) decode step was timed.
- [CUDA graph commits per decode step on GB10](cuda-graph-commit-audit-gb10-2026-11-27.md): which launches pay the graph byte budget for a buffer they read part of (#3387), and the decode rate after the fused decode-MoE kernels stop paying it. MiniMax-M3 and `gemma4` were not measured on a checkpoint, the sparse path only at batch 1 on synthetic tensors, and Metal and ROCm not at all; the builtin gathers it found are left to a follow-up.
- [One-row MoE gathers on gather_qmv, GB10](moe-gather-one-row-qmv-gb10-2026-12-03.md): #2784 sends the one-row MoE gathers that ran `qmm_naive` to the per-pair `gather_qmv`: Gemma 4 26B A4B decode +23.0% at 4 clients and +7.7% at 8 (1 client unchanged), 8- to 127-token prefill 5% to 10% faster, Qwen3-30B-A3B 3-bit +17.8% to +31.7%, n = 3 with a null arm; kernel timings from 8 to 16384 pairs, and why a grouped read-each-expert-once kernel was not shipped (slower than the per-pair launch). Two checkpoints on one host; devices below sm_80 and the N1X host of #2796 were not run.
- [Qwen3.8 snapshot capacity](qwen38-snapshot-capacity-default-2026-08-30.md): sizing unit tests are not a rerun of the Apple Silicon multi-turn benchmark.
- [Four-row `mlxcel_affine_qmm_t_rows` for Gemma 4 MTP verification on M2 Pro](gemma4-four-row-verify-m2-pro-2026-12-23.md): lowering the kernel's floor from five rows to four fails the MTP exactness probe and shows no reliable speedup, so the floor stays (#3401). The host was busy, and no Ultra part was measured.
- [GB10 fused decode-MoE Dff crossover](fused-moe-dff-crossover-gb10-2026-11-11.md): the 8192 bound is confirmed by the decision rule, but no fused-path model has been measured between Dff 6400 and 14336, and the fast models' run-to-run spread is unexplained.
- [ROCm flash prefill](sdpa-flash-prefill-gfx1151-2026-10-13.md): kernel timings exist, but model-level before/after was not measured.
- [PTX cache under a container volume root, GB10](ptx-cache-trust-gb10-2026-11-28.md): both trust rules of #3503 turn a refused kernel cache into a second-start hit (about 2 s against 18 s to first token for Qwen3-4B), on directories shaped like volume roots; a real Kubernetes pod and a minimal image were not run.
- [hsaco cache under a container volume root, gfx1151](hsaco-cache-trust-gfx1151-2026-11-29.md): both trust rules of #3527 turn a refused ROCm kernel cache into a second-start hit, shown by the cache files alone; Qwen3-4B JIT-compiles one module there, so no time saving was measurable, and root-owned roots were not available.
- [CUDA container image smoke test, GB10](docker-cuda-smoke-gb10-2026-11-29.md): the chiseled runtime image carries only the 23 allow-listed CUDA headers and NVIDIA files from NVIDIA's apt repository; a cold-cache Qwen3 generation inside it opened 11 toolkit headers, all allow-listed, and the server ran as uid 65532, drained on `docker stop` and reused the PTX cache on a named volume, a `0777` bind mount and a private-group `2775` bind mount. amd64 was cross-built only, never run.
- [Helm chart on kind](helm-chart-kind-2026-11-29.md): every `charts/mlxcel` mode is admitted under the restricted Pod Security Standard; `fsGroupChangePolicy: Always` turns kernel cache entries group-writable (`660`) on remount of a `local` PV while `OnRootMismatch` leaves them `600`, and kind's `local-path` volumes get no `fsGroup` at all (`777 root:root` root). No GPU pod was run.
- [Helm chart OCI packaging](helm-chart-oci-publish-2026-11-29.md): the release packaging sets `version` and `appVersion` from the tag and every default `image:` matches the image tag `publish-images` pushes, for stable, prerelease and dispatch tags under Helm 3.22.1 and 4.3.2; a local registry round trip and a restricted-PSS install on kind work, and with only prereleases published `helm pull` needs `--version` or `--devel`. No push to `ghcr.io`.
- [CUDA toolkit headers the NVRTC JIT reads, GB10](nvrtc-headers-gb10-2026-11-29.md): after #3538 a cold-cache run opens 11 toolkit headers, all in the CUDA EULA's Attachment A, where it opened 21 to 26; generated text is byte-identical on five model families and seven interleaved cold starts per model show no slowdown. Only NVRTC 13.0 on Linux aarch64 was run, the product was not run against a toolkit directory holding only those headers, and the scatter and slice-update kernels were compiled but not launched.
- [Fused tanh-GELU f32 on CUDA](fused-gelu-tanh-f32-cuda-gb10-2026-11-11.md): the `xla-iree` StableHLO twin re-check was not run on the measuring host, and the new tests were not run on Metal.
- [cuda-oxide fused residual-add + RMSNorm on GB10](../mlxcelverse/cuda-oxide-benchmark-evidence.md) ([raw rows and commands](cuda-oxide-fused-norm-gb10-2026-11-27/)): same kernel time as the existing fused kernel, no end-to-end effect, recommendation stop (#2834). Hardware counters, a CPU profile of the host path and an idle host were not available; one end-to-end cell could not resolve the 2 % threshold.
- [Fused add+RMSNorm greedy divergence on Llama 3.2 1B, GB10](issue-3501-fused-norm-divergence-gb10-2026-11-28/README.md): the graph and fused paths differ by the fp32 summation order of the sum of squares (a near-tie, not a defect); the fused kernel is not byte-identical to MLX's CUDA `rms_norm` (#3501). One model, one prompt, one host; the two-ulp output bound exceeds the issue's one-ulp budget.
- [CUDA fused add+RMSNorm made byte-identical to the graph, GB10](cuda-fused-norm-byte-identity-gb10-2026-11-28/README.md): after #3510 the fused kernel, the regenerated cuda-oxide artifact and the graph path give the same bytes and the same greedy tokens on Llama 3.2 1B; the fused kernel now takes 1.3 to 2 times its earlier kernel time at the five model shapes, which leaves the graph path the faster one. One model, one host, kernel time not repeated on an idle host; Compute Sanitizer and the Metal parity tests were not rerun.
- [CUDA fused add+RMSNorm kernel time recovered with byte identity, GB10](cuda-fused-norm-kernel-time-gb10-2026-11-29/README.md): after #3518 the fused kernel is below the graph path's two kernels at all five model shapes (2.30 against 2.46 µs at one row, 140.1 against 143.8 at 2048 rows) and still byte-identical. The margins at one and 2048 rows are 6 % and 3 %, the host had no CI job or other GPU user during the captures but its CPUs were busy with another process, and no end-to-end throughput was measured.

## Release decision archives

One concise file per release containing completed investigations, including negative/null results, rejected alternatives and superseding corrections. Placement is the **first stable Git tag containing the original report**, not the filename date and not a claim about the measured binary's version. Actual experiment provenance remains in the frozen full record linked from every section. Reports absent from all stable tags are in `unreleased.md`. No empty files are created for releases with no archived investigations.

- [v0.1.4](versions/v0.1.4.md) — 1 investigation.
- [v0.3.0](versions/v0.3.0.md) — 2 investigations.
- [v0.3.2](versions/v0.3.2.md) — 3 investigations.
- [v0.4.0](versions/v0.4.0.md) — 18 investigations.
- [v0.5.0](versions/v0.5.0.md) — 11 investigations.
- [v0.5.1](versions/v0.5.1.md) — 2 investigations.
- [v0.5.2](versions/v0.5.2.md) — 4 investigations.
- [v0.6.0](versions/v0.6.0.md) — 4 investigations.
- [v0.7.0](versions/v0.7.0.md) — 8 investigations.
- [v0.8.0](versions/v0.8.0.md) — 84 investigations.
- [v0.8.1](versions/v0.8.1.md) — 1 investigation.
- [unreleased](versions/unreleased.md) — 4 investigations.

## Retained measurement evidence

The ordinary model/embedding/image sweeps also retain their CSVs under [`benchmarks/`](../../benchmarks/), linked from the final reports. Below are the smaller evidence sets kept with this directory. CSVs preserve observations, including warmup/status fields where present; do not silently filter or pool them. Compact legacy JSON preserves nested correctness/provenance fields rather than forcing them into a lossy table. Paths to retired captures inside those unchanged JSON objects refer to the frozen tree below.

- [data/fused-moe-dff-crossover-gb10-2026-11-11/runs.csv](data/fused-moe-dff-crossover-gb10-2026-11-11/runs.csv)
- [data/turbo3-readback-share-gb10-2026-11-27/bench_decode.csv](data/turbo3-readback-share-gb10-2026-11-27/bench_decode.csv)
- [data/turbo3-readback-share-gb10-2026-11-27/example.csv](data/turbo3-readback-share-gb10-2026-11-27/example.csv)
- [data/turbo3-readback-share-gb10-2026-11-27/server.csv](data/turbo3-readback-share-gb10-2026-11-27/server.csv)
- [data/native-batched-decode-m3ultra-2026-10-27/gpt-oss-20b.json](data/native-batched-decode-m3ultra-2026-10-27/gpt-oss-20b.json)
- [data/native-batched-decode-m3ultra-2026-10-27/linear-attention.json](data/native-batched-decode-m3ultra-2026-10-27/linear-attention.json)
- [data/native-batched-decode-m3ultra-2026-10-27/mamba2-families.json](data/native-batched-decode-m3ultra-2026-10-27/mamba2-families.json)
- [data/native-batched-decode-m3ultra-2026-10-27/mixed-cache-families.json](data/native-batched-decode-m3ultra-2026-10-27/mixed-cache-families.json)
- [data/native-batched-decode-m3ultra-2026-10-27/model-owned-attention.json](data/native-batched-decode-m3ultra-2026-10-27/model-owned-attention.json)
- [data/native-batched-decode-m3ultra-2026-10-27/recurrent-families.json](data/native-batched-decode-m3ultra-2026-10-27/recurrent-families.json)
- [data/qmm-dequant-lru-off-gfx1151-2026-10-13/decode.csv](data/qmm-dequant-lru-off-gfx1151-2026-10-13/decode.csv)
- [data/rocm-memory-gfx1151-2026-09-30/harness-bounds-off.csv](data/rocm-memory-gfx1151-2026-09-30/harness-bounds-off.csv)
- [data/rocm-memory-gfx1151-2026-09-30/harness-defaults.csv](data/rocm-memory-gfx1151-2026-09-30/harness-defaults.csv)
- [data/rocm-moe-prefill-right-sorted-gfx1151-2026-10-09/moe_prefill.csv](data/rocm-moe-prefill-right-sorted-gfx1151-2026-10-09/moe_prefill.csv)
- [data/rocm-unified-engine-gfx1151-2026-10-08/engine/bench_engine_rounds.csv](data/rocm-unified-engine-gfx1151-2026-10-08/engine/bench_engine_rounds.csv)
- [data/rocm-unified-engine-gfx1151-2026-10-08/gemma3-pp2048/gemma3_pp2048.csv](data/rocm-unified-engine-gfx1151-2026-10-08/gemma3-pp2048/gemma3_pp2048.csv)
- [data/rocm-unified-engine-gfx1151-2026-10-08/moe-prefill/moe_prefill.csv](data/rocm-unified-engine-gfx1151-2026-10-08/moe-prefill/moe_prefill.csv)
- [data/rocm-unified-engine-gfx1151-2026-10-08/rounds/rounds.csv](data/rocm-unified-engine-gfx1151-2026-10-08/rounds/rounds.csv)
- [data/switch-gate-up-batch-m3ultra-2026-11-04/decode.csv](data/switch-gate-up-batch-m3ultra-2026-11-04/decode.csv)
- [data/switch-gate-up-batch-m3ultra-2026-11-04/focus-parallel4.csv](data/switch-gate-up-batch-m3ultra-2026-11-04/focus-parallel4.csv)
- [data/wrapped-ring-lookahead-gfx1151-2026-10-12/nofix-pp2048/rounds.csv](data/wrapped-ring-lookahead-gfx1151-2026-10-12/nofix-pp2048/rounds.csv)
- [data/wrapped-ring-lookahead-gfx1151-2026-10-12/pp512-gfx1151-2026-10-12/rounds.csv](data/wrapped-ring-lookahead-gfx1151-2026-10-12/pp512-gfx1151-2026-10-12/rounds.csv)
- [data/wrapped-ring-lookahead-gfx1151-2026-10-12/rounds.csv](data/wrapped-ring-lookahead-gfx1151-2026-10-12/rounds.csv)
- [fused-moe-decode-dff-sweep-gb10-2026-07-03.csv](fused-moe-decode-dff-sweep-gb10-2026-07-03.csv)
- [gemma4-12b-mtp-exactness-m1-ultra-2026-10-15.json](gemma4-12b-mtp-exactness-m1-ultra-2026-10-15.json)
- [gemma4-31b-mtp-exactness-2026-09-26.json](gemma4-31b-mtp-exactness-2026-09-26.json)
- [macos-memory-soak-lablup-macstudio-02-2026-11-10/samples-60G.csv](macos-memory-soak-lablup-macstudio-02-2026-11-10/samples-60G.csv)
- [macos-memory-soak-lablup-macstudio-02-2026-11-10/samples-default.csv](macos-memory-soak-lablup-macstudio-02-2026-11-10/samples-default.csv)
- [macos-memory-soak-lablup-macstudio-02-2026-11-10/samples-none.csv](macos-memory-soak-lablup-macstudio-02-2026-11-10/samples-none.csv)
- [macos-memory-soak-lablup-macstudio-02-2026-11-10/summary.md](macos-memory-soak-lablup-macstudio-02-2026-11-10/summary.md)
- [macos-memory-soak-lablup-macstudio-02-2026-11-10-wire-weights/samples-default.csv](macos-memory-soak-lablup-macstudio-02-2026-11-10-wire-weights/samples-default.csv)
- [macos-memory-soak-lablup-macstudio-02-2026-11-10-wire-weights/summary.md](macos-memory-soak-lablup-macstudio-02-2026-11-10-wire-weights/summary.md)
- [native-window-sdpa-m1ultra-2026-10-26-full-model.csv](native-window-sdpa-m1ultra-2026-10-26-full-model.csv)
- [native-window-sdpa-m1ultra-2026-10-26-microbench.csv](native-window-sdpa-m1ultra-2026-10-26-microbench.csv)
- [qwen4-exp-2026-10-23/mlxcel-128.csv](qwen4-exp-2026-10-23/mlxcel-128.csv)
- [qwen4-exp-2026-10-23/mlxcel-4608.csv](qwen4-exp-2026-10-23/mlxcel-4608.csv)
- [qwen4-exp-2026-10-23/mlxcel-dense.tsv](qwen4-exp-2026-10-23/mlxcel-dense.tsv)
- [qwen4-exp-2026-10-23/mlxcel-sparse.tsv](qwen4-exp-2026-10-23/mlxcel-sparse.tsv)
- [qwen4-exp-2026-10-23/reference-128.csv](qwen4-exp-2026-10-23/reference-128.csv)
- [qwen4-exp-2026-10-23/reference-4608.csv](qwen4-exp-2026-10-23/reference-4608.csv)
- [qwen4-exp-2026-10-23/reference-dense.tsv](qwen4-exp-2026-10-23/reference-dense.tsv)
- [qwen4-exp-2026-10-23/reference-sparse.tsv](qwen4-exp-2026-10-23/reference-sparse.tsv)

- [data/ssm-bf16-parity-gb10-2026-10-11/granite-parity/comparison.json](data/ssm-bf16-parity-gb10-2026-10-11/granite-parity/comparison.json)

## Recovering a retired record or capture

The pre-consolidation snapshot is [`2dc8ed47`](https://github.com/lablup/mlxcel/tree/2dc8ed47b30dc204d892328098e8cc34ec02ddc1/docs/benchmark_results/). Every archive section links to its exact original report there, whose relative links also resolve against that commit. A historical GitHub issue/PR link using `blob/main` may no longer resolve: replace `main` with `2dc8ed47b30dc204d892328098e8cc34ec02ddc1`, or find the report's basename in `versions/`. No GitHub discussion bodies were rewritten.

For an offline reproduction, restore the old report and its campaign into a separate temporary directory, not into the current result tree:

```sh
REPRO=$(mktemp -d)
git archive 2dc8ed47b30dc204d892328098e8cc34ec02ddc1 docs/benchmark_results | tar -x -C "$REPRO"
```

This is recovery from existing Git history, not a new compressed artifact. Deleting captures reduces checkout/search noise; it does not reduce already-published Git history size.

## Maintenance

- During development, retain the measured commit, host/model, exact command/flags, arm-attribution evidence, repetitions and dispersion, decision and unmeasured cells.
- At release, summarize completed experiments into the release archive, update incoming links and keep only necessary final evidence. An inconclusive measurement is not a speedup; a rejected optimization is still a useful decision.
- Keep raw output in ignored `bench-results/`. Maintained harnesses belong in `scripts/`; do not import tools from result folders. The former host gate now lives in `scripts/bench_hostgate.py`.
- Run `make verify-benchmark-raw-logs`, check local links/anchors and verify retained CSV/JSON evidence before committing cleanup. Preserve original metric definitions and corrections.
