# FP4 Blackwell hardware qualification matrix

This record qualifies the merged FP4 implementation for issue #4546 without turning compilation, a capability fixture, or execution on one compute capability into acceptance for another. The matrix is intentionally partial: GB10/SM121 has runtime evidence; B200/GB200, B300/GB300, Jetson Thor, and RTX Blackwell remain compile-only or untested exactly as recorded in [`matrix.csv`](matrix.csv).

## Provenance

| Item | Value |
|---|---|
| Source tree | `256bdb5c3c4068b0a71df4d9c7a2e5a65d10b85f` (`main`, includes PR #4581) |
| Runtime qualification revision | `8c2f99c9eef3e263877248e3c4b29f3d801bddf6` (local acceptance merge based on the source tree) |
| Runtime host | NVIDIA GB10, compute capability 12.1 |
| Driver / CUDA compiler | 580.196.07 / CUDA 13.0.88 |
| Rust / CUTLASS | rustc 1.97.1 / pinned CUTLASS 4.4.2 |
| Build | `--profile test-fast --features cuda`, `MLX_CUDA_ARCHITECTURES=121`, CMake Release CUDA flags `-O3 -DNDEBUG` |
| Core test binary | `mlxcel_core-c3e1fb29017b6fb3`, SHA-256 `ef93684b06ed6ea04b6285a77f538ea0129838bd96b3203a4f95cc06fff07117` |

The core library-test binary was built from local acceptance merge `8c2f99c9e`, whose base contains the implementation merged at `256bdb5c3`. It was reused rather than rebuilt. The cited focused GB10 GPU processes ran serially through `gpu-lock`, after the sibling full CUDA suite released the lock.

## Classification matrix

The labels have strict meanings. `native` means the named W4A4 kernel executed on matching hardware. `composed` means a real model graph used multiple native projection kernels around an unfused activation. `fallback` means production deliberately retained W4A16 and recorded the reason. `compile-only` means an exact image and, where stated, native SASS exist but matching hardware was not used. `untested` means neither compilation evidence specific enough for the cell nor matching-hardware execution is claimed.

| Hardware | NV dense | NV gated MLP | NV grouped MoE | MX dense | MX gated MLP | MX grouped MoE |
|---|---|---|---|---|---|---|
| B200/GB200 (SM100) | compile-only | compile-only | compile-only | untested | untested | untested |
| B300/GB300 (SM103) | compile-only | compile-only | compile-only | compile-only | compile-only | untested |
| Jetson Thor (SM110) | untested | untested | compile-only | compile-only | compile-only | untested |
| RTX Blackwell (SM120) | untested | untested | untested | untested | untested | untested |
| GB10 (SM121) | native | fallback | native | native | composed | native |

[`matrix.csv`](matrix.csv) is the normative cell-by-cell record. Every row names the dtype, required row set, actual or expected kernel, numerical observation, fallback reason, and evidence source. An expected route in an untested cell is a command target, not a result.

## GB10 runtime results

The corrected harness at 725677fd2 ran all nine probes serially on GB10 under `gpu-lock` against the core test binary from the local integration of #4582 and #4579. All nine passed with zero skips. The six operator probes validated execution traces, including the experimental direct NVFP4 gated kernel. The production gated fallback remains in place.

- NVFP4 dense executed `nvfp4_cublaslt_block_scaled_gemm` for decode-sized rows and `nvfp4_cublaslt_block_scaled_prefill` for prefill at f16 and bf16 rows 1, 8, 32, 33, and 512. The focused oracle bound passed, trace masks proved both W4A4 sites, and Qwen3 8B and Gemma 4 31B checkpoint traces contained no non-finite values.
- Production NVFP4 gated MLP stays on W4A16 on SM121 because the lazy static cuBLASLt entry cannot safely return a no-algorithm result to the Rust fallback. The direct-only kernel passed its row-width fixture, but that does not qualify production native dispatch; the matrix records `fallback` and `w4a4_path_unavailable`.
- Routed NVFP4 executed `fused_moe_sm12x`. Synthetic rows 1 and 8, route boundaries 63/64/65, a 600-row batch, and a real 513-row Gemma 4 call passed. Exact synthetic rows 32, 33, and 512 are still untested and remain visible rather than being inferred from 513.
- Dense MXFP4 executed `mxfp4_cutlass_block_scaled_gemm` for f16 and bf16 at rows 1, 8, 32, 33, and 512. Relative L2 error against the independent oracle ranged from 0.000094 to 0.001612; the doubled-scale negative control stayed near 0.5.
- A real MiniCPM-V MXFP4 decoder composed its gated MLP from dense native projections at 512 rows. This qualifies the composed checkpoint cell, not the missing exact 1/8/32/33 gated end-to-end fixtures.
- Grouped MXFP4 executed `mxfp4_cutlass_grouped_gemm` for 1, 5, and 195 routed pairs against the per-expert oracle, and real GPT-OSS 20B and 120B traces were finite. Exact routed-pair counts 8, 32, 33, and 512 remain untested.

No GB10 run reported `invalid device function` or `no kernel image is available`. This statement applies only to SM121. It is not evidence about any other target.

## Negative and reduced-build evidence

Pure resolver fixtures cover compute capability 9.0, unregistered 10.x/11.x/12.x minors, 13.0, and 99.9. They return `unsupported device` and assert that the launch closure is never reached. Separate reduced-build fixtures distinguish `kernel not compiled` from `missing symbol`; non-CUDA returns `not a CUDA device`. These fixtures validate fail-closed dispatch logic, not physical pre-Blackwell or future hardware.

The exact-target compile evidence comes from the implementation reports:

- [PR #4565 report](../../../TECHNICAL_REPORTS/0.10/4565-fp4-exact-capability-dispatch-20261227.en.md): SM100a and SM103a dense/gated objects, 56 FP4 `UTCOMMA` instructions each, plus reduced and representative fat builds.
- [PR #4570 report](../../../TECHNICAL_REPORTS/0.10/4570-mxfp4-dense-w4a4-20261228.en.md): SM103a and SM110a dense MXFP4 objects with native MXF4 `UTCOMMA`.
- [PR #4572 report](../../../TECHNICAL_REPORTS/0.10/4572-nvfp4-routed-experts-20261228.en.md): routed SM100a, SM103a, and SM110a objects with eight block-scaled `UTCOMMA` instructions each.
- [PR #4569](../../../TECHNICAL_REPORTS/0.10/4569-nvfp4-dense-w4a4-20261228.en.md), [PR #4573](../../../TECHNICAL_REPORTS/0.10/4573-grouped-mxfp4-gpt-oss-20261228.en.md), and [PR #4581](../../../TECHNICAL_REPORTS/0.10/4581-routed-fp4-model-adapters-20261228.en.md): GB10 runtime dispatch, grouped MXFP4 hardening, and real model integration evidence.

## Reproduction on each missing target

Build once on the target host, then run the maintained harness against the resulting `mlxcel_core` library-test binary. The harness refuses a compute-capability mismatch, records its hash and the toolchain identity, runs one test process at a time, checks every exact filter matched a nonzero test count, validates structured execution traces, reports explicit skips as `UNVERIFIED`, and rejects invalid-device-function text. Libtest may print trace JSON after its inline `test ... ... ` prefix, so the harness preserves each raw `.txt` log, extracts only valid JSON objects marked `mlxcel_fp4_trace=1` into a separate `.normalized.trace`, and validates that normalized artifact. It applies `gpu-lock` only on NVIDIA GB10, as required by that host's policy; other target machines do not need the utility installed. Raw logs and `summary.tsv` default to a unique `/tmp/mlxcel-fp4-hardware-qualification-<UTC>-<PID>` directory; do not copy them into this result tree.

```bash
case "$TARGET" in
  b200) ARCH=100; CC=10.0 ;;
  b300) ARCH=103; CC=10.3 ;;
  thor) ARCH=110; CC=11.0 ;;
  rtx-blackwell) ARCH=120; CC=12.0 ;;
  gb10) ARCH=121; CC=12.1 ;;
esac

MLX_CUDA_ARCHITECTURES="$ARCH" cargo test --workspace --profile test-fast --features cuda --lib --no-run -- --test-threads=1

MLXCEL_FP4_CORE_TEST_BIN=/path/to/mlxcel-core-test \
MLXCEL_FP4_SOURCE_REVISION="$(git rev-parse HEAD)" \
MLXCEL_FP4_EXPECTED_CC="$CC" \
scripts/fp4_hardware_qualification.sh
```

For real generation, set `MLXCEL_FP4_LOGIT_BIN`, `MLXCEL_FP4_CORPUS`, and any available `MLXCEL_FP4_{NV,MX}_{DENSE,GROUPED}_MODEL` paths. The harness runs paired forced-W4A16 and W4A4 traces at two 512-position chunks, compares decided positions, and validates the actual execution trace. Use local paths under `models/`; do not pass a Hugging Face ID that can download into the global cache.

## Limitations and disposition

- B200/GB200, B300/GB300, Jetson Thor, and RTX Blackwell have no matching-hardware runtime result in this record. Their matrix cells remain outstanding.
- Exact grouped row counts 32, 33, and 512 are absent for NVFP4; exact 8, 32, 33, and 512 routed-pair counts are absent for MXFP4. The harness exercises current focused tests, and future target runs must extend the fixtures before checking those cells.
- The only physical negative device available was none: pre-Blackwell and unknown-future coverage is simulated and proves resolver refusal only.
- Real generation exists on GB10 for NV dense, NV grouped, MX dense, and MX grouped. There is no separate native MX gated kernel; its evidence is explicitly composed. Production NV gated on SM121 is explicitly fallback.
- No throughput or automatic-default decision is made here. Quality and performance policy remain separate from hardware qualification.

This is therefore a reproducible partial qualification record, not closure of #4546 across all requested hardware.
