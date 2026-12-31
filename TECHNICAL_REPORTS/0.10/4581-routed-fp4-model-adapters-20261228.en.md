# PR #4581 — Shared routed FP4 model adapters

**Date**: 2026-12-28

**Status** Implemented and verified on GB10

**Languages**: Rust, Markdown

**Risk Level**: High (shared quantized model dispatch, checkpoint materialization, and routed numerical semantics)

## Executive Summary

PR #4581 connects model-family expert implementations to the native routed FP4 kernels delivered by PRs #4572 and #4573. It adds one shared static NVFP4 three-projection adapter and one shared dynamic grouped MXFP4 projection adapter, then uses them from Gemma 4, GPT-OSS, Qwen3-MoE, Qwen3-VL-MoE, Nemotron-H, and limited-SwiGLU expert families.

The adapters are capability-gated and fail closed. Mixed formats, partial or invalid activation calibration, unsupported activation contracts, unavailable exact target images, and incompatible shapes retain each model's existing W4A16 graph. The change does not add an FP4 default, alter router quantization, or move model-local biases, clamps, shared experts, routing normalization, or weighted reduction into a semantically different kernel.

## 1. Problem Statement

The routed NVFP4 and grouped MXFP4 primitives existed, but their model integration was split across private implementations. Gemma 4 owned an NVFP4 binder, GPT-OSS duplicated grouped MXFP4 eligibility and shape logic, and shared `SwitchGLU` consumers could not submit routing weights to the native NVFP4 primitive. Specialized expert wrappers also had no common way to reuse a compatible projection kernel while retaining their own activation.

Production numbered-expert loading added another boundary. ModelOpt stores static activation calibration beside every `experts.{e}.{projection}` plane. The normal Qwen and pipeline materialization path stacked weight, block scales, zero points, and tensor scales, but did not carry `input_scale`; a correct adapter would therefore decline after a real checkpoint load even if direct unit fixtures bound successfully.

## 2. Change Summary

| Area | Change |
|---|---|
| Capability registry | Added a distinct grouped MXFP4 routed-MoE capability with expert-major layout, N multiple-of-8 and K multiple-of-32 constraints, dynamic MXFP4 activation, and exact Blackwell image selection. |
| Shared NV adapter | Added `RoutedNvfp4Adapter`, which borrows three compatible `SwitchLinear` planes, validates static activation calibration, selects GeGLU-tanh or SwiGLU explicitly, and owns only the two layer activation scales. |
| Shared MX adapter | Added `Mxfp4ExpertPlane`, which centralizes group-32 format, shape, policy, target, and bridge checks and returns a refusal to the original projection graph on any runtime error. |
| Materialization | Extended numbered expert stacking to preserve complete scalar `input_scale` banks in expert order. Partial, non-scalar, non-finite, or all-zero banks are removed without invalidating otherwise usable W4A16 weights. |
| Shared consumers | Qwen3 text and VLM decoders now call `SwitchGLU::forward_weighted`, which attempts routed NVFP4 and otherwise executes the original expert graph and f32 weighted sum. |
| Specialized consumers | Gemma 4 uses the shared GeGLU adapter with its model-local 32x down-scale headroom. GPT-OSS retains its biases and clamped/alpha-scaled SwiGLU around the shared MX projections. Nemotron-H and limited-SwiGLU families sort eligible explicit MXFP4 routes before the shared projection adapter. |
| Documented boundary | Nemotron-H's two-projection ReLU-squared bank cannot use the three-projection fused NV primitive. Shared experts, latent projections, and other custom layouts remain on their established graphs. |

The implementation commit is `3c1e3ac7b`.

## 3. Technical Decisions

### Share binding and projection logic, not model activations

The NV primitive accepts three expert planes, routing scores, and a declared fused activation. It is suitable for Gemma 4 GeGLU-tanh and conventional SwiGLU, so the shared adapter carries that semantic selector. MX grouped execution implements one projection at a time. This lets GPT-OSS keep its per-expert biases and custom clamp formula, and lets Nemotron-H and DeepSeek-family wrappers keep ReLU-squared or limited SwiGLU between otherwise compatible projections.

### Preserve routing and reduction at the caller boundary

Only consumers whose existing contract is `experts.forward` followed by the standard f32 `moe_weighted_sum` use `forward_weighted`. Families that multiply scores before the down projection or implement a custom reduction are not redirected. Qwen's router, top-k normalization, expert IDs, and score tensor are passed unchanged.

### Materialize calibration with the expert bank

The common `StackedParts` bundle now carries optional activation calibration. The numbered-expert helper reads every scalar without compacting missing entries, validates the complete bank before stacking, and the production materializer removes all source aliases. Valid calibration lands at `switch_mlp.{projection}.input_scale`; invalid optional calibration leaves no misleading partial alias and simply disables static W4A4 dispatch.

### Keep explicit policy and exact capability checks

Grouped MXFP4 still resolves weight-only expert planes to W4A16 in `auto`; only explicit W4A4 can select it. NVFP4 routed execution still follows the existing global/legacy mode precedence. Both paths require the exact registered device image and linked entry point. This PR adds no heuristic and no new default.

## 4. Verification Results

The local hardware was NVIDIA GB10, compute capability 12.1. Every GPU test binary ran serially through `gpu-lock`.

- `cargo test --workspace --profile test-fast --lib --features cuda --no-run -j5` passed and produced the prescribed `mlxcel-9d684ffc1613e966` test binary.
- The `fp4` filter passed 130 tests. It includes the production numbered-loader binding test and a real quantized NVFP4 fallback comparison with a deliberately partial activation-scale bank.
- The `gpt_oss` filter passed 31 tests, `compressed_tensors` passed 24, and `generic_expert_stack` passed 5.
- The separate `mlxcel-core` `fp4_capability` filter passed 12 tests, including exact grouped MXFP4 targets, alignment, non-CUDA refusal, and runtime bridge agreement.
- Independent NVFP4 and MXFP4 arithmetic golden fixtures passed. Swapping scale planes made both negative controls fail as expected.
- `make verify-used-by`, `python3 scripts/ci/check_cross_repo_refs.py`, `cargo fmt --all`, and `git diff --check` passed.
- On GB10 at `3c1e3ac7b`, auto matched the W4A16 baseline at all 1,024 positions per model (two 512-token chunks, TF32 disabled). Forced W4A4 changed top-1 at 46/630 decided positions (gap ≥ 2) for Gemma 4 26B-A4B and 0/568 for Qwen3 30B-A3B using fused_moe_sm12x. GPT-OSS 20B changed 1/439 with mxfp4_cutlass_grouped_gemm. Nemotron Nano 30B-A3B fell back to W4A16 with 0/543 changes. All traces were finite. CUDA load order passed 1/1 and QMM determinism passed 5/5.

The focused regressions cover complete and partial calibration, mixed projection formats, unsupported activation fallback, alternating policy decisions, production numbered materialization, Qwen text/VLM weighted dispatch, and grouped MXFP4 capability selection.

## 5. Performance and Correctness Impact

Eligible explicit-W4A4 routed layers can now reach the native primitives through their real model paths. Shared MX consumers sort even narrow decode routes when the grouped kernel is eligible, which is necessary for the device-side expert grouping contract. No throughput claim is made here; sorting, activation packing, and fused execution must be measured in the broader FP4 acceptance batch.

Correctness is guarded by retaining the established graph as the fallback. The adapter does not synthesize calibration, reinterpret a partial bank, or silently select a related architecture image. Model-local activation and scale rules remain visible at the integration point.

## 6. Risks and Follow-up

- Runtime tests in this PR were executed only on GB10/SM121. Other registered Blackwell images were selected by pure capability tests but not executed locally.
- The observed numerical differences preclude broadening automatic selection.
- The grouped MXFP4 adapter intentionally changes no `auto` decision. Performance and quality data are required before any future default change.
- Custom expert reductions must opt in only after their weighting order is demonstrated equivalent; the shared method is not a blanket replacement for every `SwitchGLU` call site.
- Nemotron-H NVFP4 remains W4A16 because its ReLU-squared two-projection contract needs a distinct native capability.

Related work: issue #4544, epic #4534, routed NVFP4 PR #4572, grouped MXFP4 PR #4573, shared dense constraints PR #4576, and full-checkpoint acceptance issue #4548.

## 7. Checklist

- [x] Shared routed NVFP4 adapter implemented
- [x] Shared grouped MXFP4 projection adapter implemented
- [x] Production numbered activation calibration materialized
- [x] Qwen3 text and VLM weighted paths connected
- [x] Gemma 4 and GPT-OSS private duplication removed
- [x] Specialized compatible MX paths connected without activation changes
- [x] Unsupported and partial configurations preserve fallback output
- [x] GB10 build, focused tests, independent arithmetic oracle, and repository checks recorded
- [x] Real-checkpoint teacher-forced traces recorded
- [ ] Broader throughput and quality acceptance completed
