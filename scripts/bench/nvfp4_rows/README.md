# Dense NVFP4 QMV row tiles on gfx1151

The process switch `MLX_ROCM_NVFP4_QMV_SMALL_ROWS` (on by default since the serving results below) selects two rows for M=2 and four for M=3 or M=4 after dense dispatch has chosen transposed NVFP4 QMV. The same weight matrix must serve all rows. FP16 and BF16 use the existing width-16 shuffle reduction. M=1, M≥5, FP32, gather, batched weights, non-transposed matrices and the dequantization plus GEMM crossover keep their existing behavior. The physical wave size must equal 32 even with a host override. Set it to `0` in a fresh process for the eight-row reference.

## Reproduction

Use the MLX headers from a ROCm build. From the repository root, set `deps` to that build's `target/<profile>/build/mlxcel-core-<hash>/out/build/_deps` directory.

```bash
out=$(mktemp -d)
scripts/rocm_gpu_guard.sh --hold --max-wait 3600 -- \
  bash scripts/bench/nvfp4_rows/build.sh "$out" "$deps"
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  bash -ec 'for v in shipped wave vector; do "$1/$v" > "$1/$v.csv"; done' _ "$out"

for b in 1 0; do
  MLX_ROCM_NVFP4_QMV_SMALL_ROWS=$b cargo test --profile test-fast \
    --features rocm -p mlxcel --test rocm_nvfp4_quant -- quantized_matmul --test-threads=1
done
```

The standalone probe builds with HIP `-O3 -DNDEBUG` against the production kernel. The two controls each change one detail in a temporary header. `wave` uses a width-32 reduction with eight output columns per block. `vector` reads the two packed words as one aligned `uint2`. Real weight views may start on a four-byte boundary and a change in reduction order may affect rounding, so neither control is a production option.

The probe fixes the seed to 3994 and uses synthetic inputs for Gemma 4 31B KV and gate/up dimensions from #3986. No checkpoint or model profile is loaded. The N=129 K=272 fixture checks partial columns, a seventeenth group, independent rows, both signs, zeros and a global factor of 1344 / 2688. A scalar host calculation decodes the low nibble first with a lookup table and four E4M3 scale values. Each launch verifies all tail fixture values, the first and last columns of larger matrices and guard values after the last valid row. Every candidate must also match every output of the reference tile within its build. Exact dyadic inputs make these numerical checks independent of the order of summation.

Each sample warms up three launches after validation, then times twelve launches with HIP events. Five pairs alternate the order of reference and candidate tiles. Compare tile widths within each CSV. The separate builds run sequentially, so comparisons between builds are exploratory. Columns `vgpr` and `active_blocks` come from HIP function attributes and the occupancy API and describe registers per thread and theoretical active blocks per multiprocessor. `allocated_bytes` sums all live device buffers including canaries. `weight_bytes` counts logical packed weight and scale reads across row tiles. Hardware cache traffic, achieved occupancy and driver allocations are unmeasured.

## Radeon 8060S results

On 2026-12-14 the GPU guard accepted the run on gfx1151, ROCm 10.1.0, wave32. The tested production source is e07485049. All 1,440 samples passed the checks. The table gives median microseconds and the five-sample range for K=5376. Compact uses two rows at M=2 and four at M=3 or 4. See [shipped.csv](shipped.csv), [wave.csv](wave.csv) and [vector.csv](vector.csv) for the raw measurements, including M=1,5,7,8,9 and the partial tile.

| N | Dtype | M | Eight rows | Compact | Compact width 32 | Compact uint2 |
|---|---|---|---|---|---|---|
| 4096 | fp16 | 2 | 51.7 (51.3–51.7) | 41.2 (40.9–41.6) | 42.8 (42.7–43.4) | 40.9 (40.9–41.3) |
| 4096 | fp16 | 3 | 62.6 (62.4–62.7) | 51.5 (50.8–51.8) | 54.8 (54.6–55.2) | 51.3 (50.8–51.8) |
| 4096 | fp16 | 4 | 77.3 (77.2–77.3) | 59.3 (59.1–59.6) | 64.3 (63.3–65.3) | 59.2 (59.0–59.8) |
| 4096 | bf16 | 2 | 54.7 (54.3–55.2) | 44.0 (43.8–44.3) | 46.7 (46.3–47.0) | 44.2 (43.6–44.3) |
| 4096 | bf16 | 3 | 73.9 (73.7–74.2) | 57.0 (56.8–57.3) | 61.6 (61.2–61.8) | 57.2 (56.8–57.7) |
| 4096 | bf16 | 4 | 84.5 (83.8–85.1) | 73.0 (71.1–73.7) | 75.4 (75.1–75.8) | 72.7 (71.2–74.2) |
| 21504 | fp16 | 2 | 378.4 (377.5–379.0) | 335.6 (335.1–340.6) | 338.4 (336.8–433.2) | 336.8 (335.4–342.9) |
| 21504 | fp16 | 3 | 431.5 (430.1–501.9) | 385.7 (375.9–480.8) | 396.8 (384.1–491.5) | 376.5 (375.8–488.3) |
| 21504 | fp16 | 4 | 529.9 (487.6–632.8) | 418.0 (417.9–444.2) | 430.3 (429.6–431.5) | 418.5 (417.4–419.3) |
| 21504 | bf16 | 2 | 390.3 (389.6–393.0) | 344.9 (344.5–346.1) | 345.1 (344.0–395.7) | 340.6 (339.0–342.3) |
| 21504 | bf16 | 3 | 452.1 (451.5–453.7) | 395.9 (395.0–397.9) | 404.5 (403.9–416.6) | 393.8 (392.5–394.8) |
| 21504 | bf16 | 4 | 516.2 (512.2–517.5) | 437.4 (435.3–439.6) | 522.8 (452.2–530.5) | 437.8 (436.3–439.5) |

At M=2,3,4 the compact tile cut median kernel time by 10.6–23.3% on these two projection shapes. Both dtypes used 51 VGPRs for two rows and 53 for four, versus 56 for eight in FP16 and 57 in BF16. HIP reported the same theoretical occupancy of eight blocks for each tile. At N=21504, K=5376 all tiles used 65,511,968 buffer bytes and read 65,028,096 logical weight and scale bytes for these three row counts. Above four rows the four-row tile can reread the weight and the results vary. For example, at M=5 with BF16 and N=4096 the median increased from 95 to 103 µs. Keep the production experiment limited to one weight pass.

The switch remains off by default. These measurements isolate QMV and exclude dispatch, full decode and speculative verification. The 31B NVFP4 model did not finish transcoding within the available model-loading window. No wave64 hardware was available for #2699. The direct probe refuses devices other than wave32, and production falls back to the reference through the physical wave-size check.

## Serving results on 2026-12-15

The kernel numbers above did not cover a full model, so the default stayed off until a served model was measured. On gfx1151 (ROCm 10.1.0) the release build at `3c37fb9d3` served MLX-community NVFP4 checkpoints with `mlxcel serve --parallel 4` and the client in `scripts/bench_rocm_pair.py` (`serve_level`: 64-token prompts, greedy, `ignore_eos`, one warm-up round per process). Each pair ran off and on in fresh processes with alternating order.

| Checkpoint | Clients | Pairs | Off tok/s | On tok/s | Median on/off |
|---|---:|---:|---|---|---:|
| mlx-community/Qwen3-4B-Instruct-2507-nvfp4 | 2 | 5 | 40.2 to 45.9 | 43.8 to 54.7 | 1.075 (0.989 to 1.347) |
| mlx-community/Qwen3-4B-Instruct-2507-nvfp4 | 4 | 5 | 56.8 to 60.9 | 61.6 to 64.9 | 1.075 (1.026 to 1.121) |
| mlx-community/gemma-4-31b-it-nvfp4 | 4 | 3 | 10.17 to 10.67 | 13.56 to 14.31 | 1.355 (1.270 to 1.395) |

Every Qwen3 greedy stream was token-identical between the arms. On Gemma 4 31B, 11 of 12 streams matched. One stream diverged in the first pair. A Gemma 4 E4B 4-bit pair whose arms differed only by two row copies also diverged on one of four streams, so batched Gemma 4 serving is not token-stable across processes on its own. The switch is now on by default; `0` restores the eight-row tile.
