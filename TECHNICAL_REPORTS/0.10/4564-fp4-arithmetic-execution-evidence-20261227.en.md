# PR #4564 — Independent FP4 arithmetic and dispatch evidence

2026-12-27 · Python, Rust and CUDA C++ · Open draft · Low runtime risk · #4538

## Summary

This PR makes FP4 correctness claims falsifiable. It adds an arithmetic oracle that does not call the production decoder, reads an actual packed CUDA test artifact at the backend boundary, and records the kernel that successfully enqueued work instead of treating a load-time choice as execution proof. The diagnostics are opt-in and do not change default inference numerics.

## Problem statement

A forced W4A4 run can match an automatic run when both selected the same fallback or shared the same arithmetic defect. The previous fused-MoE reference dequantized weights through production code and accumulated with a wider host type, so a decoder bug or accumulation-contract mismatch could be hidden by agreement between the implementation and its reference. Logit comparison also did not reject NaN or infinity explicitly.

The resulting risks were false-positive hardware qualification, incorrect attribution of a quality change to W4A4, and tolerance widening after seeing a candidate. A load message established intent but could not prove that a dense, routed, or static gated-MLP kernel ran.

## Technical decisions

- `scripts/fp4_reference.py` uses only the Python standard library. It manually decodes and encodes E2M1, E4M3 and E8M0, applies NVFP4 block-16 plus tensor scales or MXFP4 block-32 scales, rounds each accumulation step to FP32, and performs the declared final dtype conversion.
- The Rust fused-MoE test reads the weight and scale bytes produced by the real MLX quantizer and decodes them independently. This checks the handoff between stored packing and kernel arithmetic without sharing the production dequantization helper.
- `MLXCEL_FP4_TRACE=1` emits JSON only after a dispatch site accepts or enqueues work. Records separate `requested_mode` from `effective_mode` and carry the format, operation, shape, device, kernel and fallback reason.
- Trace emission is bounded to the first format/kernel pair. With tracing disabled, the hot path performs one cached boolean check and no allocation, atomic operation, device query or synchronization.
- Sensitivity is part of the contract: swapped scale blocks and forced fallback must fail. The documented arithmetic bound is fixed before evaluation as `gamma(K) * sum(abs(a_i * w_i))` plus one output-dtype ULP.

## Implementation and change summary

| Area | Change |
|------|--------|
| Independent oracle | Added exact NVFP4 and MXFP4 vectors covering zeros, signs, round-to-even ties, clipping, scale extremes, K tails and shuffled experts |
| Backend reference | Replaced production weight dequantization in the strict fused-MoE oracle with manual decoding of actual packed bytes and FP32 accumulation |
| Execution evidence | Instrumented successful dense, gather/routed, fused routed and static gated-MLP CUDA dispatch sites with bounded stderr JSON |
| Quality comparison | Rejected non-finite NLL and top-logit values before computing disagreement or perplexity statistics |
| Documentation | Added a fixed 512-context, 256-token, top-8 paired recipe for widths 1, 4 and 32, with a 2.0-logit decided-position margin |

The PR changes 11 files with 1,083 additions and 24 deletions in one commit (`1be353403`). It adds no package dependency, service endpoint or checkpoint conversion. CUDA gains an opt-in diagnostic; Metal and ROCm behavior is unchanged.

## Evidence and learning points

Nineteen Python tests passed. Both NVFP4 and MXFP4 scale-swap command controls returned failure as required. A standalone C++ probe compiled with `-Wall -Wextra -Werror`, wrote no stdout, and validated both a W4A4 record and a forced W4A16 fallback.

On NVIDIA GB10 (`sm_121`), the locked fused-MoE oracle test passed and the committed validator accepted this actual execution path:

```json
{"format":"nvfp4","op":"routed_moe","requested_mode":"w4a4","effective_mode":"w4a4","device":"sm_121","kernel":"fused_moe_sm12x","fallback_reason":null}
```

The central lesson is that three kinds of evidence answer different questions: load policy states what was requested, a post-dispatch record states what ran, and an independent arithmetic oracle states whether the packed values were interpreted correctly. Negative controls demonstrate that each check can detect the defect it claims to guard against.

## Follow-up and limitations

Real-checkpoint paired traces, SM10x dense/static execution, Metal and ROCm were not run in this PR. The committed recipe defines those measurements and requires non-finite counts, decided-position disagreement, reference-choice logit-error percentiles and perplexity change to be reported separately. This PR establishes evidence infrastructure; it makes no model-quality or throughput claim.

The global selection semantics come from [PR #4559](4559-fp4-activation-policy-20261227.en.md). The consumer inventory and rollout boundaries are documented in [`docs/fp4-execution.md`](../../docs/fp4-execution.md). Follow-up coverage remains under epic #4534.
