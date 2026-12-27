# PR #4577 — FP4 compressed metadata boundaries

**Date**: 2026-12-28
**Status**: Completed
**Languages**: Rust, Markdown
**Risk Level**: High (loader metadata controls whether dense projections may dynamically quantize activations)

## Executive Summary

The dense FP4 annotation added by PR #4576 exposed two post-merge regressions. Compressed-tensors configurations that explicitly named a non-FP4 format were inferred as FP4 from group size, and a numerical-twin test incorrectly required a weight-only ModelOpt fixture to carry the dynamic activation disposition declared only by its compressed-tensors counterpart. This follow-up restores the format boundary, preserves distinct activation contracts, and keeps malformed supported FP4 declarations fail-closed.

## 1. Problem Statement

Dense annotation now parses every final checkpoint configuration. Compressed-tensors reuses `config_groups` for integer, mixed, FP8, and FP4 formats, so group size 16 alone is not proof of NVFP4. Parsing an explicit `pack-quantized` group as FP4 changed an otherwise unrelated loader path; parsing `nvfp4-pack-quantized` with 8-bit weights raised the correct malformed-FP4 question but the old test classified it as merely unrelated.

The parity fixture compared identical packed weight bytes from two producers. Its compressed-tensors configuration declares dynamic FP4 activations, while the original ModelOpt configuration has no `input_activations` and is correctly weight-only. Numerical equivalence does not imply identical activation policy.

## 2. Technical Decisions

| Decision | Rationale |
|---|---|
| Require an explicit FP4 format hint for compressed-tensors groups | Prevents group-size inference from claiming integer or mixed containers while retaining per-group FP4 formats inside mixed exports. |
| Reject malformed weights once the container names a supported FP4 format | Invalid required FP4 metadata remains a contextual load error rather than silently falling through. |
| Inherit the weight format only while parsing activation metadata | Valid abbreviated activation entries resolve correctly; static or dynamic NV/MX mismatches remain explicit and incompatible. |
| Assert producer-specific dispositions in the numerical-twin test | Preserves the original ModelOpt weight-only coverage and the compressed dynamic coverage without weakening output parity. |

## 3. Implementation Details

`Fp4CheckpointMetadata::parse_vendor` now distinguishes compressed-tensors container formats before consulting block size. `activation_scheme` receives the resolved weight format as its inherited hint, then recovers a conflicting activation format only to mark the projection incompatible. The production-loader regression accepts an expected disposition per producer and still requires byte-identical outputs for equal tensor scales.

## 4. Verification

| Check | Result |
|---|---|
| Narrow CUDA library build using `CARGO_TARGET_DIR=/tmp/target-4541`, `MLX_CUDA_ARCHITECTURES=121`, test-fast profile, CUDA feature | Passed; existing native warnings only. |
| FP4 metadata tests | 13/13 passed, including non-FP4 containers, malformed FP4 weights, and static/dynamic format mismatches. |
| Compressed-tensors / ModelOpt numerical twin | Passed under `gpu-lock` with one test thread; Dynamic and WeightOnly dispositions remained distinct while outputs matched. |
| Non-FP4 and malformed compressed declarations | Passed under `gpu-lock` with one test thread; unrelated formats loaded unchanged and malformed supported FP4 returned a contextual error. |
| Parent integration with PR #4572 | 139/139 targeted tests passed on NVIDIA GB10. |
| Formatting and whitespace | `cargo fmt --all` and `git diff --check` passed. |

No broad workspace suite, release build, CPU/Metal runtime test, or real-checkpoint inference was run. The change does not alter kernels, arithmetic, environment variables, or automatic FP4 defaults.

## 5. Learning Points

- Shared schema shape is not a format declaration. A container discriminator must be resolved before shape-based details.
- Weight encoding and activation execution remain separate contracts even when two fixtures produce identical numerical weights.
- Recovery from conflicting metadata is safe only when the conflict remains visible to policy as incompatible.

## 6. Change Summary

| Item | Value |
|---|---|
| Production/test files changed | 3 |
| Lines changed before reports | +137 / -33 |
| Implementation commit | `c64206ddc` — `fix(fp4): classify compressed metadata before dense annotation` |
| Related work | PR #4576, issue #4541, epic #4534, integration PR #4572 |

## 7. Follow-up Actions

- Keep PR #4577 draft for review and hosted checks; do not merge from this implementation run.
- Continue default-mode qualification only through epic #4534 acceptance tasks.

## References

- [FP4 execution guide](../../docs/fp4-execution.md)
- [PR #4576 report](4576-shared-dense-fp4-execution-20261228.en.md)
