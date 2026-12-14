# ROCm QMM projection sweep

Run one fixture at a time on an idle GPU. The default row counts are 1, 2, 3, 4, 5, 8, 9, 16, 32, 64, 128 and 512. Use `--help` for all projection names. LM heads need substantial host and device memory for the dense FP32 reference and temporary quantization buffers.

```bash
cargo build --release --features rocm --example qmm_rows_sweep
bin=target/release/examples/qmm_rows_sweep
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  env MLXCEL_AUTOTUNE=cache python3 scripts/bench_rocm_qmm.py "$bin" \
  --shape qwen3-8b.kv --layout affine64 --rows 1 9 128 --trace > qmm.jsonl
```

Change `--layout` to affine32, affine128, nvfp4 (group 16) or mxfp4 (group 32). Use `--shape odd --repeat-row` for N=129 and `--shape invalid` for rejected K=129. All fixtures use transposed weights. N and K follow the Gemma 4 31B IT and Qwen3 8B projection dimensions. Synthetic deterministic BF16 inputs and weights isolate dispatch from checkpoint loading. A layout sweep may apply a packing format to a layer that the source checkpoint keeps dense.

Each row of JSONL gives one M/N/K and requested route, five fresh-process samples by default, and the median and range in microseconds per QMM including accumulation. Arms reverse order on alternating pairs. Each sample runs an FP32 dense check on the first quantized weight and one warmup before timing a single round of 64 products. The timed graph synchronizes at its boundary. Compare maximum absolute error and reference magnitude with the automatic arm on the same inputs. Peak minus active memory includes live outputs and allocator temporaries. Library paths describe linkage, not device capability. HIP graphs are disabled. The runner preserves the autotune setting for registered operations. Dense ROCm QMM still uses its own dispatch controls.

With `--trace`, a separate rocprofv3 process runs one warmup and one product without the dense reference. The final QMV, WMMA or dequantization kernel starts the reported interval. Copy counts cover only kernels in this interval, scratch is the largest profiler Scratch_Size there, and dequantization time is in nanoseconds. A cached GEMM can lack a visible dequantization kernel. Inspect the kernel names before attributing a win. Unverified, unsupported and fallback rows cannot establish a crossover. Trace collection never runs inside a latency sample. No backend defaults change.

## gfx1151 smoke run

AMD Radeon 8060S Graphics, wave32, HIP 7.16.26385-0000000, hipBLASLt BF16 available, FP8 unavailable. The existing test-fast example at b5a44b1937907cddee92bc49bd50833b4c175958 supplied the baseline. No checkpoint revision applies to synthetic inputs. The GPU guard reported CLEAN. This limited smoke run used eight products and no release LTO. Repeat in release with the longer default run before changing policy.

The table gives raw microseconds per product in pair order, median, and largest absolute error against the dense reference. An independent automatic rocprofv3 trace observed affine wide QMV, WMMA and dequantization plus GEMM at M=1, 9 and 128 respectively. The corresponding NVFP4 trace showed QMV, QMV and dequantization plus GEMM. Forced columns describe the requested settings. WMMA at M=1 was ineligible and its fallback is excluded.

| M | Request | Five timings (µs) | Median (µs) | Max error |
|---|---|---|---|---|
| 1 | auto | 51.36, 51.22, 69.17, 22.13, 20.63 | 51.22 | 0.01593 |
| 1 | qmv | 25.54, 22.98, 51.74, 25.64, 59.65 | 25.64 | 0.01593 |
| 1 | gemm | 104.13, 133.77, 155.07, 97.87, 113.89 | 113.89 | 0.01556 |
| 9 | auto | 357.81, 291.87, 309.15, 296.69, 297.12 | 297.12 | 0.03108 |
| 9 | qmv | 119.81, 129.61, 126.79, 177.96, 135.41 | 129.61 | 0.03148 |
| 9 | gemm | 96.96, 99.44, 156.04, 133.69, 100.47 | 100.47 | 0.03108 |
| 9 | wmma | 292.89, 349.26, 289.6, 298.76, 327.29 | 298.76 | 0.03108 |
| 128 | auto | 131.86, 122.81, 123.44, 127.19, 122.48 | 123.44 | 0.03141 |
| 128 | qmv | 1265.98, 1348.79, 1343.29, 1240.62, 1290.07 | 1290.07 | 0.03162 |
| 128 | gemm | 126.52, 133.44, 121.37, 134.38, 129.47 | 129.47 | 0.03141 |
| 128 | wmma | 345.0, 356.35, 402.22, 345.64, 394.75 | 356.35 | 0.03141 |

To reproduce the baseline with the old binary, set `binary` to its absolute path and run this script under the GPU guard with the flags above. The two profile invocations used a separate guarded slot.

```bash
set -e
export SHAPE=1024,4096 MODE=affine MLX_USE_HIP_GRAPHS=0 CHECK=1
for i in {1..5};do
  arms='auto qmv gemm wmma'
  if ((i%2==0));then arms='wmma gemm qmv auto';fi
  for a in $arms;do
    (case $a in
       qmv) export MLX_ROCM_WMMA_QMM=0 MLX_ROCM_QMM_DEQUANT_GEMM=0;;
       wmma) export MLX_ROCM_WMMA_QMM=1;;
       gemm) export MLX_ROCM_WMMA_QMM=0 MLX_ROCM_QMM_DEQUANT_GEMM=1 MLX_ROCM_QMM_DEQUANT_M_THRESHOLD=1;;
    esac
    "$binary" 1,9,128 8 1 >"$a.$i" 2>&1)
  done
done
unset CHECK
for mode in affine nvfp4; do
    MODE=$mode rocprofv3 --kernel-trace -f csv -o "$mode" -d "$PWD" -- "$binary" 1,9,128 2 1
done
```
