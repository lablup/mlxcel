# Technical Report: PR #4584 - Blackwell FP4 hardware qualification matrix

**Date**: 2026-12-28
**Status**: Partial; GB10 runtime qualified, four hardware families outstanding
**Languages**: Bash, Markdown, CSV
**Risk Level**: Medium

## Executive Summary

PR #4584 publishes a reproducible 30-cell qualification matrix for NVFP4 and MXFP4 dense, gated-MLP, and grouped-MoE execution across B200/GB200, B300/GB300, Jetson Thor, RTX Blackwell, and GB10. It prevents compilation or execution on one compute capability from being reported as acceptance for another by assigning every cell exactly one evidence class: native, composed, fallback, compile-only, or untested.

The only matching-hardware runtime acceptance is GB10/SM121. The other targets remain outstanding with exact build-and-run commands. A maintained harness runs a prebuilt `mlxcel_core` library-test binary serially, applies `gpu-lock` on GB10 only, binds the record to the physical compute capability and binary hash, and optionally produces paired real-checkpoint W4A16/W4A4 traces.

## 1. Problem Statement

The FP4 implementation had accumulated exact-target capability tests, direct architecture compiles, SASS inspection, focused numerical tests, and real-checkpoint traces across PRs #4565, #4569, #4570, #4572, #4573, and #4581. Those records answered different questions. A native instruction in an SM103 object proved compilation but not launch safety on B300; a successful SM121 launch proved GB10 only; and a production W4A16 fallback could look numerically correct without exercising W4A4.

Issue #4546 requires one hardware-independent view that names the actual kernel, dtype, row coverage, numerical result, and fallback reason for every target/operator/format cell. It also requires unavailable hardware to remain visible with runnable commands, rather than collapsing compile-only and untested evidence into a generic supported label.

## 2. Change Summary

| Area | Change |
|---|---|
| Evidence matrix | Added 30 unique cells: five hardware families × two formats × three operator families. Each row records required rows 1/8/32/33/512, dtype, classification, actual or expected kernel, numerical observation, fallback reason, and source. |
| GB10 record | Bound runtime evidence to driver 580.196.07, CUDA 13.0.88, rustc 1.97.1, CUTLASS 4.4.2, exact source revisions, build flags, the core test-binary name, and its SHA-256 hash. The current qualification binary records local acceptance revision `8c2f99c9e` and SHA-256 `ef93684b...f07117`. |
| Reproduction harness | Added `scripts/fp4_hardware_qualification.sh`, which accepts a prebuilt core library-test binary, refuses device/expected-capability mismatches, serializes focused tests, applies the GB10 `gpu-lock` rule, records provenance outside the checkout, preserves raw libtest logs, normalizes marked trace JSON separately, and fails on zero matched tests, invalid execution traces, explicit skips, or invalid-device-function evidence. |
| Real checkpoints | Added optional paired W4A16/W4A4 teacher-forced traces for NV/MX dense and grouped models, including trace validation and decided-position comparison. |
| Documentation | Linked the matrix from the benchmark-result index and FP4 execution guide, and recorded missing exact routed-row fixtures as outstanding. |

The initial implementation changes five files with 241 added lines. This report pair is committed separately under `TECHNICAL_REPORTS/0.10/` as required by the repository report policy.

## 3. Technical Decisions

### Use mutually exclusive evidence classes

`native` requires the named W4A4 kernel to execute on matching hardware. `composed` requires a real graph to execute multiple native projections around an unfused activation. `fallback` records deliberate W4A16 execution and its reason. `compile-only` requires an exact target image, with SASS evidence where stated, but grants no runtime acceptance. `untested` grants neither. The taxonomy makes the missing work machine-readable and prevents a capability fixture from silently becoming a hardware claim.

### Reuse an immutable binary instead of rebuilding during qualification

The current GB10 qualification uses the `mlxcel_core` library-test binary from local acceptance merge `8c2f99c9e`, based on source-tree merge `256bdb5c3`. Its SHA-256 hash is `ef93684b06ed6ea04b6285a77f538ea0129838bd96b3203a4f95cc06fff07117`, so a later run can distinguish source identity from binary identity. The harness consumes an explicit binary path and never builds, which keeps a hardware replay from changing the artifact under test.

### Bind execution to the physical target

The harness requires exactly one visible GPU and an expected compute capability. It refuses unknown or mismatched devices before launching, then runs each test separately and applies `gpu-lock` only when the device name is `NVIDIA GB10`. This preserves the GB10 host rule without requiring an unrelated utility on other target machines. A passing runtime case additionally requires a nonzero exact-filter match, no explicit skip, and the expected structured W4A4 execution trace. This matters because a fat binary can contain several images and forward-compatible PTX without proving that the intended exact FP4 image was selected.

### Preserve missing rows instead of interpolating

Dense NVFP4 and MXFP4 have exact 1/8/32/33/512 fixtures on GB10. Routed NVFP4 lacks exact synthetic 32/33/512 rows, and grouped MXFP4 lacks exact 8/32/33/512 routed-pair counts. Larger or adjacent passing shapes are recorded but do not fill those cells. Future runs must extend the fixtures before checking the missing rows.

## 4. Verification Results

CPU-only verification on the PR branch passed: Bash syntax, ShellCheck, exact test-filter source inspection, 30-cell schema uniqueness, all five evidence classes, NVFP4 and MXFP4 arithmetic goldens, 14 `tests.test_fp4_reference` cases, cross-repository references, technical-report layout, benchmark raw-log policy, and `git diff --check`. The parser regression uses the observed GB10 libtest form where valid gated-MLP and routed-MoE JSON immediately follows the inline `test ... ... ` prefix; normalization preserves the raw log and the resulting canonical trace validates.

The consolidated GB10 evidence records native NVFP4 dense, native routed NVFP4, native MXFP4 dense, composed MXFP4 gated MLP, native grouped MXFP4, and production NVFP4 gated fallback. The real Qwen3, Gemma 4, MiniCPM-V, and GPT-OSS traces were finite. No GB10 evidence reported `invalid device function` or `no kernel image is available`.

The corrected harness at 725677fd2 ran all nine probes serially on GB10 under `gpu-lock` against the core test binary from the local integration of #4582 and #4579. All nine passed with zero skips. The six operator probes validated execution traces, including the experimental direct NVFP4 gated kernel. The production gated fallback remains in place.

## 5. Learning Points

Hardware support is a conjunction of physical device identity, exact compiled image, linked entry point, admissible shape and dtype, safe fallback semantics, and an observed launch. Compilation and SASS can validate the intended instruction family but cannot validate runtime behavior. Conversely, correct output is insufficient when tracing shows W4A16 fallback instead of the requested W4A4 path.

A qualification matrix should preserve negative information. The outstanding SM100/103/110/120 cells and exact routed-row gaps are useful results because they prevent later policy or release work from treating an incomplete campaign as finished.

## 6. Follow-up Actions

- Execute the harness on B200/GB200 (SM100), B300/GB300 (SM103), Jetson Thor (SM110), and RTX Blackwell (SM120), then replace only the corresponding cells with matching-hardware evidence.
- Add exact routed NVFP4 fixtures for rows 32, 33, and 512 and exact grouped MXFP4 fixtures for routed-pair counts 8, 32, 33, and 512.
- Run the optional real-checkpoint arms on every available target and retain actual trace kernels and fallback reasons.
- Keep throughput, quality thresholds, and automatic-default decisions in their separate epic acceptance work.

## 7. References

- Issue #4546 and parent epic #4534
- PR #4565: exact FP4 capability dispatch
- PR #4569: dense NVFP4 W4A4
- PR #4570: dense MXFP4 W4A4
- PR #4572: routed NVFP4
- PR #4573: grouped MXFP4
- PR #4581: shared routed FP4 model adapters
- `docs/benchmark_results/fp4-blackwell-qualification-2026-12-28/`
