# PR #4567 — Preserve FP4 metadata through loading

**Date**: 2026-12-28
**Status**: Partial (implementation and CUDA compilation complete; focused runtime and real-checkpoint acceptance pending)
**Languages**: Rust, Markdown
**Risk Level**: Medium (loader metadata can admit static activation calibration, but existing execution gates remain unchanged)

## Executive Summary

The loader now normalizes FP4 weight and activation declarations from ModelOpt, compressed-tensors, and MLX configuration layouts, then carries valid static NVFP4 activation scales through repacking and expert stacking. Required weight metadata is validated strictly, while missing or malformed optional activation calibration falls back to W4A16 without invalidating the weights. This PR does not enable an A4 kernel by default.

## 1. Problem Statement

FP4 checkpoint facts were spread across root and `text_config` objects, group rules, per-module overrides, exclusion lists, and generated MLX quantization maps. The loader discarded activation calibration during repacking and expert stacking, so a later execution policy could not distinguish a calibrated static NVFP4 projection from a dynamic or weight-only one. Treating every sidecar alike was unsafe: bad weight scales make a packed tensor unusable, while bad activation calibration should leave the W4A16 path available.

The main risks were silent namespace mismatches, router-index shifts when expert sidecars were partial, device synchronization once per expert scalar, and accidental A4 admission for GPT-OSS MXFP4 or explicit W4A16 checkpoints.

## 2. Change Summary

| Area | Change |
|---|---|
| Metadata | Normalize root and text declarations, vendor groups, module overrides, exclusions, regex/prefix targets, and original/rewritten namespaces into projection facts. |
| Precedence | The most-specific module rule wins. Weight-format conflicts fail the load; activation conflicts fail closed to weight-only. Generated MLX weight metadata does not erase richer vendor activation declarations. |
| Calibration | Retain only finite static NVFP4 scalar calibration, invert compressed-tensors conventions, and preserve expert order as a flat f32 bank. Partial, negative, non-finite, or wholly-zero banks are dropped. |
| Weight validation | Check packed weight shape and dtype, block-scale shape/dtype/value range, and a finite positive tensor scale before binding native planes. Block-scale zero remains valid. |
| Expert stacking | Carry `input_scale` through shared and family-specific stacking for DeepSeek V3, Mistral 4, and PhiMoE without compacting missing router slots. |
| Documentation and tests | Document the metadata contract and add fixtures for conflicts, exclusions, mixed formats, dynamic/weight-only checkpoints, invalid scales, and expert order. |

Implementation commit `28d86b5e1` changes 11 files (+1,393/-140).

## 3. Technical Decisions

### Carry facts without selecting kernels

The metadata layer returns projection facts only. Static calibration may be retained before the live device is known, but the existing dense and routed mode/capability checks remain the only A4 admission points. Unset switches therefore keep legacy W4A16 behavior. A weight-only declaration still honors an explicit legacy/global W4A4 request, preserving the precedence established by PR #4559.

### Separate required weight validity from optional calibration availability

Malformed packed weights or weight scales are load errors because no correct matmul can use them. Activation calibration is optional: an unusable sidecar is removed and the valid W4A16 weight bank remains loadable. Dynamic schemes never fabricate a static scale, and MXFP4 remains weight-only.

### Bound validation work

Weight-scale reductions are evaluated in batches of 32 checks so a large MoE does not materialize all finite/range masks concurrently. An expert input-scale bank is concatenated and transferred once, replacing one evaluation and item read per scalar; only the small calibration vector is materialized on the host.

## 4. Learning Points

- Quantization metadata has two independent contracts: the stored weight encoding and the activation execution scheme. A shared format name is insufficient to infer both.
- Optional expert metadata must be ordered by router slot. Skipping one missing expert and compacting later entries silently associates calibration with the wrong expert.
- A loader can preserve future execution facts without changing defaults when kernel admission remains a separate, explicit decision.

## 5. Verification and Follow-up

Passed on NVIDIA GB10 with CUDA: `cargo check --lib --tests --features cuda -j 4`. Formatting, diff whitespace, cross-repository reference, and technical-report layout checks also passed.

On GB10, the test-fast build with main at `73559e5c9` passed 122 model tests and 32 core tests, including all four grouped threshold cases. The debug linker had exceeded the AArch64 branch range. The optimized test profile linked successfully. Forced W4A16 top-8 logit traces matched the saved controls byte for byte after excluding the corpus path for Gemma 4 26B-A4B NVFP4 (2 × 512 positions) and Qwen3 8B NVFP4 (64). GPT-OSS 20B MXFP4 auto and forced W4A16 traces matched byte for byte over 64 positions. This run did not repeat the two-checkpoint load-order test.

Related work: issue #4536, epic #4534, policy PR #4559, and device/capability issue #4537.
