# CUDA fused add+RMSNorm kernel time recovered with byte identity, GB10, 2026-11-29 (issue #3518)

#3510 made the CUDA fused residual-add + RMSNorm kernel (`MLXCEL_FUSED_ADD_RMSNORM=1`) byte-identical to the default `add` + `fast_rms_norm` pair and left it 1.3 to 2 times slower than before, and slower than the graph path's two kernels at all five model shapes ([`cuda-fused-norm-byte-identity-gb10-2026-11-28/`](../cuda-fused-norm-byte-identity-gb10-2026-11-28/README.md)). #3518 changes how the kernel moves data and nothing about what it computes. This directory holds the kernel times after that change. Host `spark-101` (NVIDIA GB10, sm_121, driver 580.178.04, kernel 7.0.0-1019-nvidia), `MLXCEL_CUDA_ARCHITECTURES=121`, MLX pin `fc344c986c4169d99f76b5d95ae6b4a58a359a63`, one release build made with `MLXCEL_BUILD_CUDA_OXIDE_FUSED_NORM=1` from commit `efd82ff8d`, Nsight Systems 2025.3.2. Every GPU command ran under `gpu-lock`.

| File | Contents |
| --- | --- |
| `m4-nsys-kernels.csv` | Kernel durations from `nsys --trace=cuda`, one row per capture, kernel, grid and block; the `stage` column names the run of the stage |
| `m4-nsys-cuda-api.csv` | CUDA API calls of the same captures |
| `m4-summary.csv` | `scripts/fused_norm_m4_summarize.py` over the kernel rows: per shape and arm the median of the capture medians with the smallest and largest capture, the two bars, and the captures in which the fused kernel was below its own graph pair |
| `host-state.csv` | One row per run of the stage: start and end, load average, exit status, one-second samples that saw a CI job or another `gpu-lock` holder, and whether the stage was idle |

Profiler captures and PTX caches were written to a scratch directory outside the checkout and are not kept.

## What changed in the kernel

The summation order, the FMA, the two xor butterflies and every cast point are those of #3510. The changes are in `src/lib/mlxcelverse/kernels/fused_norm_cuda.h`:

- A thread reads `x`, `residual` and the weight and writes both outputs one vector at a time through MLX's `load_vector` and `store_vector`, where it read and wrote single elements. A vector is `N = 16 / sizeof(compute)` elements, 16 bytes at the measured shape. The functions test the row pointer at run time and fall back to element-wise access for a row that does not start on a vector boundary, because the launcher builds the node before its inputs have device pointers and cannot pass MLX's `ALIGNED` flag.
- On the small path (a row of at most `N * 1024` elements) a thread keeps the residual sums of its `Chunks = ceil(nvec / block)` vectors in registers across the reduction, so the second pass reads nothing back. The looped path (1024 threads) re-reads `new_residual`, as MLX's looped `rms_norm` re-reads its input.
- A thread that owns one or two vectors requests its weight vectors together with the row's, and the row count is read after the first row, so neither load has to finish before the next step of a single-row launch starts. With vector loads alone one row measured 2.69 µs in one informal capture, above the graph path's 2.46, and 2.34 with both of these applied; the two were not measured apart.
- Rows are walked grid-stride on grid x from at most 65535 blocks, with the row count in a 1-element int64 input. Up to 65535 rows that is still one block per row. Past it a launch used to fail, because a row was a block on grid z.

The cuda-oxide kernel has the same split at run time. Whole vectors move as 64-bit words when the row starts on a word boundary, and a lane keeps two vectors of sums in registers, not eight: the entries are one body for every width, and eight kept vectors need 72 registers, over the 64 a 1024-lane block may use. The artifact was regenerated: PTX SHA-256 `fb873d30443256e61b5cdcabbb6a0b0189531c19a2d52968f0c16e4b2b795d0f`, cubin `c30e3a6ac78600d79959bff9bc3884274242119aee23c2a160e9d009eb92cb04` (123,464 bytes, 92,000 before).

## Kernel time

bf16 activations and weight, width 2048, 128-thread block, two vectors per thread. Median of the capture medians in µs, with the smallest and largest capture in parentheses for the fused kernel. "Before #3510" is `cuda-oxide-fused-norm-gb10-2026-11-27/m4-nsys-kernels.csv`, first set, and "#3510" is the 2026-11-28 directory, both on this host with this method. Graphs off is not the production mode, so these are kernel durations, not throughput.

| Rows | Model step | Fused, before #3510 | Fused, #3510 | Fused, now | Graph path now: `binary_vv` + `rms_norm_small` | At or below before #3510 | Below the graph path | cuda-oxide through MLX, #3510 | now | cuda-oxide standalone, now |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | decode, B=1 | 2.21 | 3.39 | 2.30 (2.304 to 2.304) | 1.02 + 1.44 = 2.46 | miss | pass | 4.06 | 4.10 | 4.10 |
| 4 | decode, B=4 | 2.59 | 3.90 | 2.27 (2.272 to 2.304) | 1.47 + 1.44 = 2.91 | pass | pass | 4.06 | 4.10 | 4.10 |
| 128 | prefill 128, B=1 | 6.53 | 12.74 | 2.82 (2.816 to 2.880) | 1.63 + 1.89 = 3.52 | pass | pass | 12.80 | 4.80 | 4.80 |
| 512 | prefill 128, B=4 | 24.13 | 43.94 | 6.82 (6.720 to 6.848) | 4.48 + 3.94 = 8.42 | pass | pass | 43.71 | 10.88 | 10.88 |
| 2048 | prefill 2048, B=1 | 139.68 | 185.50 | 140.11 (137.376 to 142.144) | 112.24 + 31.58 = 143.82 | miss | pass | 182.83 | 141.71 | 110.27 |

The acceptance bar of #3518 is per shape: at or below the fused time before #3510, or below the graph path's two kernels together. The fused kernel is below the graph path at all five shapes, on the medians and in every capture taken alone (6 of 6 captures at each shape, `paired` rows of `m4-summary.csv`), and at or below its time before #3510 at 4, 128 and 512 rows. At one row it takes 2.30 µs against 2.21 before #3510 and 2.46 for the graph path, and at 2048 rows 140.11 against 139.68 and 143.82. At 128 and 512 rows it is faster than it was before #3510 (2.82 against 6.53 µs, 6.82 against 24.13), because the earlier kernel also read single elements.

The margins at the two ends are small. At one row the kernel is 6 % below the graph path. At 2048 rows it is 2.6 % below, and the captures there spread over 137.376 to 142.144 µs while the graph path's `binary_vv` alone spreads over 109.952 to 114.464. That shape moves 8 MB per buffer. The likely reason the gain is small there is that the time goes to memory traffic, where the fused kernel saves one buffer written and read back out of five; that was not isolated.

The cuda-oxide kernel is recorded, not gated. It went from 12.80 to 4.80 µs at 128 rows and from 43.71 to 10.88 at 512, from the word-wide loads and stores. At one and four rows it is unchanged at 4.10 µs, and at every shape it is slower than the NVRTC kernel. Its bf16 conversion in software, with a branch per element, is the likely cause and was not isolated.

## Method

The #2834 M4 method, unchanged: `cuda-oxide-fused-norm-gb10-2026-11-27/run.sh m4`, that is `nsys --trace=cuda`, the standalone driver-API program, and `oxide_fused_norm_bench --mode iso` through MLX with `MLX_USE_CUDA_GRAPHS=0`, three captures each per run of the stage, 821 launches per capture and shape standalone and 1100 through MLX. All arms of a capture run in one process, so the fused kernel, the cuda-oxide kernel and the graph path's kernels are measured side by side in every capture.

The stage ran 2 times (6 captures per arm), with the host sampled once a second for a CI job and a `gpu-lock` holder while it ran. The first stage started after the host had shown neither for 45 seconds in a row; the second started 5 seconds after the first ended, with no separate idle wait. `host-state.csv` has one row per stage: `busy_samples` is 0 and `idle` is `true` on each, so no capture overlapped a CI job or another GPU user. The CPUs were not idle: the 1-minute load average was 20.1 to 21.0 on this 20-core host, from another project's test process that held about 16 cores and used neither the GPU nor `gpu-lock`. Two earlier runs of the stage that a CI job overlapped were discarded; their medians were within 4 % of these at every shape.

Correctness was checked on the same binaries before the stage: `fused_norm_parity_tests` 17 passed with `MLXCEL_FUSED_ADD_RMSNORM` unset, `=0` and `=1` before the stage (18 with the wider grid-stride case added afterwards, run once), among them the byte-identity cases of #3510 unchanged, the new case on views whose base is not vector-aligned (8 dtype pairs, widths 2048, 2049 and 8193, 33 rows) and launches of 65535, 65536 and 70000 rows at width 8, plus 70000 rows at width 2048 and 66000 rows at width 8200 (bf16/bf16, the grid-stride walk with the wider and the looped bodies); 35 `cuda_oxide` tests with the adapter matrix at `cases=130 failed=0 bitwise_identical_to_fused_cuda=130`; and the standalone harness with `scripts/compare.sh` at 130 of 130 bitwise against the fused kernel and the graph. The compare step reads the harness outputs on the host and does not use the GPU, so its record in `results/compare-sm_121.json` has `gpu_lock_kind` `unspecified`.

## Not covered

- A host with idle CPUs. The stages had no CI job and no other GPU user, but an unrelated process held about 16 of the 20 cores (see Method). The durations are GPU timestamps of the kernels, and the graph path's kernels read as on 2026-11-28, but a run on a fully idle host was not obtained.
- One host, one architecture (GB10, sm_121), one shape family (bf16, width 2048). Other widths and dtype pairs are covered for bytes, not for time. In particular the early weight load applies only to threads with one or two vectors, and wider rows were not timed.
- End-to-end throughput. `MLXCEL_FUSED_ADD_RMSNORM` stays off by default on CUDA; a kernel time below the graph path's with graphs off does not show a decode or prefill gain in production mode, and none was measured.
- Metal: the parity tests were not run on Metal. The Metal and ROCm bodies, launch geometry, template arguments and cache keys are unchanged in the diff; the launcher's dtype refusal is the one change they share.
- Compute Sanitizer was not rerun on the regenerated artifact.

## Reproduce

```bash
export MLXCEL_BUILD_CUDA_OXIDE_FUSED_NORM=1 MLXCEL_CUDA_ARCHITECTURES=121
cargo test --release -p mlxcel-core --lib --features cuda --no-run
cargo build --release -p mlxcel-core --features cuda --example oxide_fused_norm_bench
T=target/release/deps/mlxcel_core-<hash>
gpu-lock run --tag issue-3518 -- $T fused_norm_parity_tests --test-threads=1
gpu-lock run --tag issue-3518 -- $T cuda_oxide --test-threads=1 --nocapture
WORK=/tmp/issue-3518/work SET=-issue3518-s1 docs/benchmark_results/cuda-oxide-fused-norm-gb10-2026-11-27/run.sh m4
python3 scripts/fused_norm_m4_summarize.py \
    --before docs/benchmark_results/cuda-oxide-fused-norm-gb10-2026-11-27/m4-nsys-kernels.csv \
    --out m4-summary.csv docs/benchmark_results/cuda-oxide-fused-norm-gb10-2026-11-27/m4-nsys-kernels-issue3518-s1.csv
```

`run.sh m4` writes `m4-nsys-*-issue3518-s1.csv` and a `host-state.csv` row into the 2026-11-27 directory. The CSVs were moved here, with a `stage` column added in front, and the row was not kept.
