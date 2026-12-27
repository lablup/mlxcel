# PR #4573 — Grouped MXFP4 GPT-OSS experts

**Date**: 2026-12-28

**Status**: Complete for the issue implementation scope; draft pending real-checkpoint acceptance

**Languages**: C++, CUDA, Rust, Markdown

**Risk Level**: High (new quantization arithmetic, routed GPU execution, and model dispatch)

## Executive Summary

PR #4573 adds a native grouped MXFP4 W4A4 projection for GPT-OSS experts. It dynamically quantizes the sorted routed activations in group-32 E2M1/UE8M0 form, keeps the packed checkpoint weights in place, builds the expert problem table on the device, and invokes a CUTLASS pointer-array grouped GEMM. The path is enabled only by an explicit `MLXCEL_FP4_MODE=w4a4`; `auto`, forced W4A16, unsupported shapes, unsupported devices, and non-contiguous expert banks retain the existing `gather_qmm` behavior.

The model continues to apply gate/up/down expert biases, clamped and alpha-scaled SwiGLU, the down projection, unsorting, and routing weights in their original order. Affine attention and all non-MX projections are unchanged. Local GB10 evidence validates the grouped projection and execution trace; a real GPT-OSS 20B teacher-forced trace remains part of the epic acceptance batch.

## 1. Problem Statement

GPT-OSS stores routed expert weights as MXFP4 but declares weight-only activation metadata. Before this change, even an explicit W4A4 experiment continued through W4A16 `gather_qmm`. Reusing the dense MX kernel was insufficient because routed execution must preserve the expert attached to each group-32 scale plane, handle empty and highly skewed experts, and support narrow decode without reading route counts back to the host.

The canonical GPT-OSS 20B expert width is 2880, which is valid at the MX group boundary but not a multiple of 128. A correct implementation also had to preserve the model's per-expert bias and custom SwiGLU ordering rather than hiding them in an incompatible fused epilogue.

## 2. Change Summary

| Area | Change |
|---|---|
| Routing layout | Added one device-side pass over sorted expert IDs to produce row counts, compact offsets, and 128-row-padded activation offsets, including empty experts. |
| Activation packing | Added BF16/F16 dynamic MXFP4 packing with group-32 E2M1 values and UE8M0 scales in CUTLASS's tiled layout. |
| Native GEMM | Added SM100/SM120 CUTLASS grouped constructions selected only from exact compiled Blackwell target images. Output width may be a multiple of 8 and K a multiple of 32, covering the 2880 residue. |
| Device table | Added device-written problem shapes, operand pointers, scale layouts, strides, and workspace initialization. No route metadata is synchronized to the host. |
| Memory behavior | Packed expert weights are referenced in place. Non-contiguous banks are rejected before construction, and tiled weight scales are converted once and cached by device and source-buffer identity. |
| Model dispatch | GPT-OSS forces its existing device sort for eligible explicit W4A4 projections, including narrow decode. `auto` remains W4A16. |
| Semantics | Gate/up/down biases share one post-projection helper. SwiGLU clamp, alpha, argument order, down projection, unsorting, and routing reduction remain separate model graph operations. |
| Evidence | Added an explicit per-expert dequantized oracle, policy test, pre-launch shape rejection, bias permutation test, clamp-boundary assertions, trace site, and execution documentation. |

Implementation commit `248ca43f4` changes 15 files (+1,454/-6).

## 3. Technical Decisions

### Keep routing metadata and CUTLASS setup on the device

The sorted ID vector is consumed directly by CUDA kernels. The first kernel constructs expert counts and offsets. A second setup kernel clears the CUTLASS workspace and writes the grouped problem shapes, pointers, strides, and tiled-scale layouts. The MLX command graph declares the shared workspace on both nodes so setup and GEMM remain correctly ordered without a host-side count read or synchronization.

### Preserve the model activation instead of fusing it

GPT-OSS uses a clamped SwiGLU with a checkpoint-defined expert bias on every projection. The grouped primitive implements one projection only. The existing model graph still computes the up and gate projections separately, applies each bias, evaluates `(linear + 1) * gate * sigmoid(alpha * gate)` after the original clamps, then performs the down projection and routing reduction. This avoids an epilogue that would silently change the checkpoint's arithmetic.

### Admit group-valid residue shapes and fall back before launch

The grouped construction admits N multiples of 8 and K multiples of 32, rather than inheriting the dense kernel's 128-by-128 restriction. Rust and C++ apply matching shape checks. Unsupported valid tensors return to `gather_qmm` while the graph is being constructed, before a custom primitive can launch.

### Keep W4A4 explicit

The shared policy resolves a weight-only routed MXFP4 plane to W4A16 in `auto` and to W4A4 only under an explicit request. This PR adds no automatic heuristic or new default because full-checkpoint quality and throughput evidence belongs to the epic acceptance batch.

## 4. Verification Results

All GPU commands ran under `gpu-lock` on NVIDIA GB10, compute capability 12.1.

- The prescribed CUDA test-fast no-run build passed with `MLX_CUDA_ARCHITECTURES=121` and `CARGO_TARGET_DIR=/tmp/target-4543`.
- The grouped oracle passed for one-row decode, a route with empty experts, and a 195-row skewed/chunked route. The fixture used four independently scaled expert planes, repeated IDs, N=160, and K=288 to exercise the same group-valid residue class as GPT-OSS 20B.
- The explicit per-expert reference dequantized each selected expert weight, multiplied the matching activation rows in FP32, and compared against the grouped result. Every case stayed below the frozen relative-L2 bound of 0.35.
- The execution trace reported `format=mxfp4`, `op=routed_moe`, `effective_mode=w4a4`, `device=sm_121`, and `kernel=mxfp4_cutlass_grouped_gemm` with no fallback reason.
- The policy test proved `auto` and forced W4A16 retain W4A16 while only forced W4A4 selects the native routed capability.
- The invalid-width test rejected an output width not divisible by 8 before native launch.
- The route-hardening test first produced a nonzero result for valid sorted IDs, then proved an out-of-range vector and a descending vector both return bit-identical zero buffers. Validation and fail-closed initialization remain device-side and add no host synchronization.
- Bias tests use independently perturbed expert planes and a repeated, nontrivial ID permutation. SwiGLU tests include negative, interior, and upper-clamp inputs and check both BF16/F16 dtype preservation and the declared alpha-scaled formula. These model-package tests were committed but were not executed in the intentionally narrow core-only local build.
- `cargo fmt --all -- --check`, `make verify-kernel-dtype-keys`, `git diff --check`, and `python3 scripts/ci/check_cross_repo_refs.py` passed.

One development failure was diagnostically useful: the first numeric run returned zeros because the command graph had not declared the device table workspace as a dependency of both setup and GEMM. Declaring it at each node fixed graph ordering; the corrected oracle and trace then passed. A later assertion expected the unshifted trace bit; MX sites occupy the upper 32 bits, and correcting the test to bit 51 made the trace assertion pass. Neither error remains in the committed revision.

## 5. Performance and Correctness Impact

The implementation removes the need to run routed MXFP4 expert projections with higher-precision activations when W4A4 is explicitly requested. It packs only routed activation rows. Expert weights are never copied or dequantized in the hot path; the smaller scale plane is tiled once and cached. Route counts and pointer tables remain device-resident.

No end-to-end performance claim is made from the synthetic fixture. The added operations include sorting for narrow explicit-W4A4 decode, activation packing, padded expert rows, and device-table setup. Their net effect must be measured on GPT-OSS 20B/120B with the actual route distribution. Correctness evidence currently covers intermediate grouped projections; the parent acceptance run owns final teacher-forced logits and decided-position comparisons.

## 6. Risks and Follow-up

- Runtime execution was validated only on GB10/SM121. Other registered Blackwell targets were not executed in this worktree.
- A real GPT-OSS 20B trace proving both grouped stages and the final routed reduction was not run locally. The epic acceptance batch must record W4A16 versus W4A4 teacher-forced logits, the actual execution path, and a reverting negative control.
- The grouped table reserves one entry per expert, including empty groups. The oracle proves CUTLASS accepts empty expert shapes on SM121; other target families still require hardware validation.
- Weight-scale tiling is a cached full scale-plane conversion during first evaluation. Packed weights and route metadata are not copied to the host or into a selected-expert bank.
- Public primitive dimensions are checked with 64-bit padding arithmetic; tiled scale planes, activation buffers, and CUTLASS workspace are rejected before any narrowing allocation when they exceed the supported int32 boundary.
- The PR intentionally remains draft and explicit-only. It does not make W4A4 an automatic default.

Related work: issue #4543, epic #4534, dense MXFP4 PR #4570, routed NVFP4 issue #4542, and full-checkpoint acceptance issue #4548.

## 7. Checklist

- [x] Native grouped MXFP4 projection implemented
- [x] Empty, repeated, narrow, and skewed routes covered by a GPU oracle
- [x] Unsupported widths rejected before launch
- [x] `auto` remains weight-only W4A16
- [x] Expert bias and SwiGLU ordering preserved in the model graph
- [x] CUTLASS attribution and execution documentation updated
- [x] GB10 build, targeted tests, formatting, and repository checks recorded
- [ ] GPT-OSS 20B real-checkpoint trace and final-reduction quality comparison (epic acceptance)
