# Dense NVFP4 prefill on gfx1151 (#3997)

## Reproduction

Run from the repository root with ROCm 10.1.0 on a Radeon 8060S (gfx1151,
wave32). The baseline sources come from
`874787c83f1bdfc37d0ad061d8905ea7162d6cb1`. Use
[nvidia/Gemma-4-31B-IT-NVFP4](https://huggingface.co/nvidia/Gemma-4-31B-IT-NVFP4/tree/4135a98a9b728a548947683219633b25682223ac)
at revision `4135a98a9b728a548947683219633b25682223ac`.
The local fixture contains only layer zero's language MLP gate weight,
E4M3 group scales and `weight_scale_2`. Its SHA-256 is
`fbe22fbce49e44a846c63169e3b9a4d54826f731b1565033f3e9bfc00794eb8e`.

```sh
export ROCM_PATH=/opt/rocm
d=$(mktemp -d)
p=scripts/bench/nvfp4_dense
python3 "$p/extract.py" models/gemma-4-31b-it-nvfp4 "$d/gate.bin"
scripts/rocm_gpu_guard.sh --hold --max-wait 3600 -- bash "$p/build.sh" "$d/probe"
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  timeout 265 "$d/probe" "$d/gate.bin" > "$d/times.csv"
python3 "$p/report.py" < "$d/times.csv"
/opt/rocm/llvm/bin/llvm-objdump --offloading "$d/probe"
/opt/rocm/llvm/bin/llvm-readelf --notes "$d"/probe.0.hip*
```

## Scope and controls

- The standalone release probe uses hipcc -O3. It compiles the dense
  dequantization kernel from the production HIP source, followed by
  rocBLAS GEMM Ex with standard solution selection, transposed weights,
  BF16 operands and output, FP32 accumulation. The two baseline columns
  represent a fresh materialization and a BLAS call. A cache hit can skip
  materialization. No MLX allocator, profile override, or tuning cache
  participates. This does not exhaustively tune rocBLAS solution indices.
- The candidate decodes 16 consecutive K values per group into BF16
  registers using the same E2M1 and E4M3 helpers. A second stage groups
  two K fragments before the WMMA instructions. Each wave owns its output
  tile. A masked 19×35×48 control exercises both edge dimensions, an odd
  group count, zero, subnormal and maximum positive scales, all nibbles
  and a non-unit global factor. The executable rejects other GPU targets.
- Inputs are deterministic BF16 activations, seeded with 3997. Both paths
  round to BF16 before multiplying by the FP32 global scalar and rounding
  again on the host, matching the dense sidecar convention. That common
  final scaling step is outside HIP event timing. Compare every scaled
  output with rocBLAS, then compare all control entries and 257 evenly
  spaced entries per real shape to an independent FP32 CPU dot product.
  The direct path aborts if sampled absolute error exceeds
  `0.01 + 0.02 * abs(reference)`. This sanity bound cannot establish model
  quality or token parity.
- Allocate inputs, output and the shared baseline plane before timing.
  A warm-up for each shape and variant populates the correctness buffers.
  Record five pairs per real tile, alternating which arm goes first. Times
  are in milliseconds. The control has one pair and is excluded from timing
  conclusions. See [raw pairs](times.csv).

## Memory and traffic

The block scales and packed weights occupy 65,028,096 bytes. Materializing
BF16 requires an additional 231,211,008 bytes, written once and read back
by BLAS on a cache miss. The direct kernel requires zero global scratch.
At M=2048, the explicit live data would total 175,128,576 bytes for the
candidate alone. The harness holds 406,339,584 bytes for both paths,
excluding runtime and library workspace. These are exact buffer sizes,
not sampled device peaks. Direct decoding rereads a weight group for
each output row tile and repeats inputs in both half waves. Cache behavior
determines actual external traffic. No hardware bandwidth counters were
collected.

LLVM code object metadata reports 40, 83, 115 and 135 VGPRs for
16/16/1/1, 32/32/1/4, 32/32/2/4 and 64/32/1/2 respectively. There are
zero VGPR and SGPR spills, zero private scratch and no LDS traffic or LDS
bank conflicts. The HIP occupancy API reports a theoretical ceiling of
64, 14, 11 and 22 active blocks per multiprocessor in that order. Actual
residency was not sampled.

## Results and decision

The guard accepted five one-second monitoring samples on 2026-12-14.
The extracted scalar is 9.73656061e-05. All four synthetic controls
matched the scaled rocBLAS outputs. The table selects the fastest direct
median at each M and shows the baseline from those same five pairs.
Tile fields are M/N/stages/waves. Brackets give minimum and maximum.
Changed counts and maximum absolute differences compare full scaled
outputs. The final column gives sampled maximum absolute errors against
FP32 for the baseline and direct paths.

| M | Tile | Dequant | BLAS | Baseline sum | Direct | Changed | Max difference | FP32 errors |
|---|---|---|---|---|---|---|---|---|
| 16 | 32/32/2/4 | 2.855 | 1.271 | 4.127 [4.125, 4.763] | 1.858 [1.849, 1.913] | 151 | 0.001953125 | 0.008425951 / 0.008425951 |
| 32 | 32/32/2/4 | 2.856 | 1.272 | 4.126 [4.126, 5.031] | 1.857 [1.851, 1.992] | 297 | 0.00390625 | 0.008425951 / 0.008425951 |
| 64 | 64/32/1/2 | 2.855 | 1.293 | 4.148 [4.134, 4.788] | 1.891 [1.879, 1.910] | 593 | 0.00390625 | 0.008425951 / 0.008425951 |
| 128 | 64/32/1/2 | 2.854 | 1.336 | 4.195 [4.188, 5.433] | 3.598 [3.557, 3.626] | 0 | 0 | 0.008425951 / 0.008425951 |
| 512 | 64/32/1/2 | 2.856 | 2.669 | 5.525 [5.515, 6.143] | 15.231 [14.901, 16.623] | 0 | 0 | 0.0085777044 / 0.0085777044 |
| 2048 | 64/32/1/2 | 2.855 | 10.375 | 13.231 [13.209, 16.346] | 64.818 [64.273, 65.020] | 18715 | 0.0078125 | 0.0065280199 / 0.0065280199 |

**Keep every tested shape out of production dispatch and the tuning
search.** At M=16, 32 and 64 the direct kernel beats uncached BLAS plus
dequantization, but some outputs differ. M=128 matches in this fixture
and saves 0.597 ms when materializing weights, yet BLAS with an existing
plane takes just 1.336 ms. At M=512 and 2048 the direct path takes 2.76×
and 4.90× the uncached baseline. The direct kernel repeats decoding for
each row tile. At M=2048 increasing the row tile from 16 to 64 and the
column tile from 16 to 32 cuts the number of weight decodes per column
by four and reduces median direct time from over 230 ms to under 65 ms.
The remaining repetitions outweigh the saved materialization in this
large prefill regime.

No shared production code changes, expert routing changes or automatic
selection follow from this result. The isolated layer cannot establish
full-model prompt throughput, logits or token parity. Those checks remain
open after NVFP4 loading timed out during transcoding. A future M=128
candidate would need to beat the actual selected route, including cache
hits, and pass those checks before promotion.
