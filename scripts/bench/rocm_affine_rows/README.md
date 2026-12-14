# Padded affine rows on ROCm

`MLX_ROCM_QMV_DIRECT_ROWS=1` lets wave32 wide QMV read the row stride of
a sliced 2D activation or a decode batch shaped `[B,1,K]`. The activation
needs aligned 16-byte starts, contiguous columns and 2 to 8 non-overlapping
rows. The normal packed path already accepts a single sliced row. Leave the
switch unset to restore the default.

The option never selects a different algorithm. A WMMA or GEMM selection
still packs the view. The probe compares each result bitwise with a
separately packed activation. It slices a partial batch from an allocation
with two extra rows. The controls cover one row, nine rows, a zero row
stride, a two-byte misalignment, interleaved columns, packed rows and 6-bit
weights. The supported cases include FP16 and BF16, 4- and 8-bit affine
weights and groups 32, 64 and 128. Affine weights without bias are invalid
at the public MLX API boundary.

## Reproduce

Use a release ROCm build of mlxcel with this overlay. Set `b` to its MLX
CMake build directory. Start in the repository root with an otherwise
default environment and an idle GPU. The regression trace counts are
specific to gfx1151. The test needs rocprofv3 on PATH.

```bash
b=$(dirname "$(dirname "$(find target/release/build -path '*/out/build/lib/libmlx.a' -print -quit)")")
p=scripts/bench/rocm_affine_rows
o=$(mktemp -d)
g++ -std=c++20 -O3 -I"$b/include" "$p/probe.cpp" \
  -L"$b/lib" -L"$b/_deps/mlx-build/mlx/backend/rocm" \
  -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
  -Wl,--start-group -lmlx -lmlx_rocm_kernels -Wl,--end-group \
  -lopenblas -llapack -lamdhip64 -lrocblas -lhiprand -lhiprtc \
  -lhipblaslt -lhipfft -o "$o/probe"
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 \
  -- bash "$p/run.sh" "$o"
python3 "$p/check.py" "$o"
```

The benchmark uses seeded synthetic BF16 values and affine 4-bit group 64
weights for Llama 3.1 8B KV (`N=1024, K=4096`) and Gemma 4 31B local KV
(`N=4096, K=5376`). These are individual projections. Neither a checkpoint
nor an end-to-end decode or MTP run is involved. Rows 2, 4 and 8 model
verification widths. Each sample averages 64 synchronized MLX calls after
one reference call and one view warm-up. Peak extra bytes measure the MLX
allocator above the live inputs and reference outputs. Row and column strides
are in elements and offsets are in bytes. The two primary arms alternate order
across five fresh-process pairs. The three extra route requests rotate order
in their own five rounds. Timing excludes profiling.

## Local result on 2026-12-14

The Radeon 8060S (gfx1151, ROCm 10.1.0) ran the overlay at `da2ecac5b`.
To reuse the local release build, we linked only the changed HIP object
ahead of the MLX archives from `38937f1f4`. To repeat that incremental
build, point `b` at that release tree and use the command below before
the link step above. Insert `"$o/qmm.o"` before the library arguments.

```bash
q=src/lib/mlxcelverse/overlays/rocm/mlx/backend/rocm/quantized/qmm.hip
/opt/rocm/bin/hipcc -O3 -c "$q" -o "$o/qmm.o" -fPIC -DMLX_USE_ROCM \
  --offload-arch=gfx1151 --offload-compress -I"$b/_deps/mlx-src" \
  -I/opt/rocm/include -I/usr/include/c++/14 -I/usr/include/x86_64-linux-gnu/c++/14 \
  -I/usr/include/c++/14/backward -I/usr/include/x86_64-linux-gnu -I/usr/include \
  -I/opt/rocm/core-10.1/include -I/opt/rocm/core-10.1/include/hiprand -std=c++20 -parallel-jobs=16
```

The guard accepted the off/on sequence and the separate layout probes.
All 26 cases matched the packed reference in each of four fresh processes
(default, direct rows, direct with forced WMMA, direct with wide QMV
disabled). In the two profiled layout processes wide QMV launched 57
times each. The row-copy kernel launched 32 times by default and 12
times with direct rows. Ten eligible views each avoided two copies,
one during the parity check and one in the timed call.

| Projection | M | Default µs median [min, max] | Direct µs median [min, max] | Peak extra KiB off / on |
|---|---:|---:|---:|---:|
| Llama | 1 | 41.85 [37.90, 58.80] | 38.33 [37.17, 39.69] | 12 / 4 |
| Gemma | 1 | 46.18 [43.97, 47.28] | 44.91 [44.31, 46.66] | 16 / 20 |
| Llama | 2 | 32.79 [30.85, 33.92] | 29.23 [28.48, 31.77] | 20 / 8 |
| Gemma | 2 | 70.43 [68.33, 72.45] | 68.77 [67.41, 69.29] | 88 / 32 |
| Llama | 4 | 40.72 [40.08, 40.94] | 38.90 [37.94, 39.59] | 40 / 12 |
| Gemma | 4 | 119.45 [117.67, 122.34] | 119.42 [117.54, 120.19] | 160 / 64 |
| Llama | 8 | 56.35 [53.06, 56.59] | 52.87 [52.72, 53.64] | 96 / 16 |
| Gemma | 8 | 222.87 [220.65, 226.18] | 218.59 [216.64, 223.95] | 320 / 128 |
| Llama | 9 | 302.83 [296.66, 305.28] | 304.53 [300.37, 306.65] | 112 / 224 |
| Gemma | 9 | 449.72 [446.42, 452.60] | 449.14 [446.66, 454.18] | 352 / 352 |

M=1 and M=9 are unchanged controls. Treat their timing and allocator
differences as variability. Peak extra bytes include allocator rounding
and asynchronous frees. The Llama shape showed reduced latency across
the three verification widths. Gemma's intervals overlap, so the option
stays off. Packed traffic has no copies to remove.

The guard also accepted five rounds of route requests with direct rows
enabled. These compare complete dispatches with their own packed reference.
Cross-algorithm numerical agreement is outside this check.

| Projection | M | QMV request µs | WMMA request µs | GEMM request µs |
|---|---:|---:|---:|---:|
| Llama | 8 | 54.45 | 305.33 | 69.36 |
| Llama | 9 | 124.98 | 298.20 | 70.32 |
| Gemma | 8 | 221.59 | 447.98 | 562.90 |
| Gemma | 9 | 523.64 | 447.37 | 562.19 |

M=9 changes the ordering differently for each projection. The GEMM request
also raised peak extra memory at M=9 to 16.2 MiB for Llama and 84.3 MiB
for Gemma. Preserve existing routing and explicit overrides.

[Timing samples](bench.csv) and [layout checks](check.csv) include the
original file stem as the first column. A suffix of 0 or 1 selects direct
rows off or on. Named route arms request that route with direct rows on.
[Filtered trace events](launches.csv) include every row-copy and wide
QMV launch from the two profiled checks.

## Served workloads on 2026-12-15

A kernel trace (`rocprofv3 --kernel-trace`) of real decoding found almost no padded views for this option to read. Qwen3-8B 4-bit prompt-lookup speculative decode (64 tokens, verify widths up to 8) launched `qmv_wide_kernel` 12,492 times and `strided_row_copy_kernel` zero times in both arms. Gemma 4 E4B 4-bit served at four clients launched two row copies out of about 152,000 dispatches with the option off and none with it on. Five alternating pairs of Qwen3-8B 4-bit at four clients measured 58.77 to 58.86 tok/s in both arms with token-identical streams. Because no served workload measured faster, the default stays off.
