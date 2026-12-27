# PR #4576 — Shared dense FP4 execution integration

**Date**: 2026-12-28
**Status**: Complete (implementation, focused GB10 validation, and parent-epic real-checkpoint acceptance complete)
**Languages**: Rust, CUDA C++, Markdown, Python
**Risk Level**: High (quantization policy and fused-path routing can change logits or select an incompatible kernel)

## Executive Summary

Shared `UnifiedLinear`, tied quantized heads, fused QKV, and Gemma 4 gated-MLP paths now consume the normalized FP4 activation contract produced by checkpoint loading. Dynamic and weight-only projections may use W4A4 only when the existing policy explicitly requests it. Static, excluded, incompatible, conflicting, or active-adapter projections remain W4A16. Automatic mode remains W4A16 on GB10; this PR adds no default promotion.

MoE routing-score projections are also excluded from dense activation quantization because small router-logit changes can alter discrete expert selection. The loader leaves stacked expert banks, including OLMoE `.switch_mlp`, to the routed FP4 integrations.

The W4A16 guard uses a singleton batch axis so both NVFP4 and MXFP4 dynamic selectors decline before activation packing. CUDA vector and matrix inputs recover zero-copy two-dimensional views only after every W4A4 admission point has declined, preserving ordinary W4A16 qmv, qmm, and dequant-GEMM selection. Genuinely batched inputs retain the supported batched composition. No host copy, device synchronization, f32 sentinel multiply, or retained dequantized weight was introduced.

## 1. Problem Statement

FP4 metadata was normalized by the loader, but the production dense execution graph did not retain that information through every shared linear and fused helper. A forced or legacy W4A4 request could therefore dynamically quantize a projection whose checkpoint declared static calibration, excluded the module, or carried incompatible activation metadata. Fused Gemma 4 MLP, per-layer-input, and Phi3 QKV paths could bypass the shared guard by borrowing packed weights directly. Gemma 4 and Qwen 3.5 tensor-parallel loaders also returned before marker annotation, leaving their planes in the legacy disposition.

The direct SM11/SM12 static gated cuBLASLt primitive could not be used as the production fallback. Its algorithm availability is discovered during lazy evaluation, after a Rust-level error return is possible. A missing heuristic would cross the primitive boundary as an error instead of safely resuming W4A16.

## 2. Technical Review

### Correctness and security

- Activation-format mismatches and conflicting static/dynamic declarations are represented as incompatible. They cannot collapse to an overridable weight-only state.
- Reserved scalar markers are attached after final sanitization and namespace remapping, before tensor-parallel sharding. Routed expert prefixes are left to routed execution, while router and score projections receive the explicit excluded disposition.
- Fused helpers decline packed access when the projection needs the W4A16 guard or has active runtime LoRA. The composable path applies scale and bias in their original order.
- ModelOpt NVFP4 `global_scale` remains external to QMM and is cast back to the output dtype. MXFP4 does not accept or synthesize a fourth global-scale input.

### Performance and compatibility

- The guard is active only in CUDA builds. CPU, Metal, and ROCm behavior is unchanged.
- Vector and matrix guards recover standard W4A16 dispatch through shared-buffer views after W4A4 admission. Rank-three and higher inputs preserve their batch semantics.
- The trace assertion checks the upper 32-bit MXFP4 site mask as well as the NVFP4 mask, proving that neither dynamic selector ran.
- The conservative fused accessor remains row-independent. Fused launchers that cannot carry an explicit policy flag keep falling back rather than inferring safety from a different row decomposition.

## 3. Technical Decisions

| Decision | Alternatives | Rationale and trade-off |
|---|---|---|
| Carry an explicit dense FP4 disposition on packed weights | Reparse metadata during forward; infer from format | Loader facts survive namespace transforms and can fail closed. The extra field is metadata only. |
| Use singleton-batch preflight for blocked W4A4 | f32 multiply sentinel; dequantize and cache; direct static gated kernel | The layout is supported by QMM, uses lazy zero-copy reshapes, and makes both dynamic selectors decline without numeric promotion. |
| Remove the singleton only after CUDA W4A4 admission for 2-D activations | Keep every guarded call batched; add a public per-op flag | Restores existing W4A16 fast paths without exposing a new API or changing batched semantics. Shape is the preflight signal and no data-dependent check is needed. |
| Decline incompatible fused paths | Teach every fused ABI a new policy parameter | Composition is slower but correct. ABI expansion can follow only with dedicated parity and performance evidence. |
| Keep automatic mode unchanged | Promote dense W4A4 on GB10 | Prior forced-mode traces show material model-dependent divergence, so default promotion remains owned by #4549. |

## 4. Implementation Details

The loader emits exactly one of `weight_only`, `dynamic`, `static`, `excluded`, or `incompatible` for each dense FP4 projection. `Fp4Projection.compatible` preserves declaration conflicts through metadata merging. Text, VLM, tied embedding, and tensor-parallel paths copy or shard the marker with the packed plane. Terminal MoE router/score projections such as OLMoE `.mlp.gate` are marked excluded, while stacked `.experts`, `.switch_glu`, and `.switch_mlp` planes receive no dense marker.

At forward time, the row-aware policy combines the global FP4 request, legacy NV rollout switches, projection disposition, and active adapter state. A blocked call reshapes the packed two-dimensional weight and scales to `[1, N, K]`. CUDA dynamic W4A4 admission sees that rank and declines. For a vector or matrix activation, the evaluator then creates two-dimensional shared-buffer views and continues through W4A16 dispatch; higher-rank activations remain batched. The existing NV tensor scale and linear bias are applied after the guarded QMM in the same order as before.

Gemma 4 first attempts its supported dedicated static primitive where available. Generic compiled MLP and per-layer-input helpers require guarded packed access. Phi3 SuScaledRoPE uses the same guarded accessor. Mixed Q/K/V dispositions stay split instead of being concatenated under one policy decision.

## 5. Learning Points

- Weight encoding and activation execution are independent contracts. `nvfp4` or `mxfp4` alone does not authorize W4A4.
- A lazy primitive cannot promise a recoverable fallback when algorithm discovery occurs during evaluation.
- A shape sentinel can be a safe preflight only when all accelerated selectors validate rank before allocating or packing activations.
- Trace masks for MXFP4 are format-shifted; a negative control that checks only lower bits can falsely report that no selector ran.

## 6. Verification

| Check | Result |
|---|---|
| CUDA no-run build, `CARGO_TARGET_DIR=/tmp/target-4541 MLX_CUDA_ARCHITECTURES=121 cargo test --profile test-fast --lib --features cuda --no-run -j4` | Passed on NVIDIA GB10 / SM121. Existing native C++ warnings only. |
| Exact locked regression, `dense_fp4_w4a16_fallback_preserves_rank_scale_and_dispatch` | Passed for NVFP4 and MXFP4 vector, matrix, and `[1, ...]` inputs with `--test-threads=1`. Output rank and bf16 dtype were preserved. |
| Dispatch negative control | Forced W4A4 produced W4A16 `fp_qmv` traces; NVFP4 and shifted MXFP4 W4A4 site masks stayed zero. Auto also remained W4A16. |
| NV global-scale ordering | Bit-equal to the existing external scale order in the focused fixture. |
| FP4 policy tests | 7 passed. |
| FP4 metadata tests | 10 passed. |
| Production loader marker tests | Dynamic/excluded MXFP4, static compressed-tensors NVFP4, and W4A16 NVFP4 cases passed. |
| OLMoE router/expert loader regression | Passed under `gpu-lock`: dense `q_proj` remained weight-only eligible, `.mlp.gate` loaded as excluded/W4A16, and `.switch_mlp` received no dense marker. |
| Environment verifier | `make verify-env-var-docs` and the direct Python verifier passed; 15 Python tests passed. |
| Formatting and whitespace | `cargo fmt --all` and `git diff --check` passed. |

Parent-epic acceptance used the benchmark procedure at README commit `abc520dab`, two 512-token teacher-forced traces, top-8 capture, and TF32 disabled. Gemma 4 31B and Qwen3 8B static NVFP4 checkpoints both selected W4A16 `qmm_sm80` in auto and forced-W4A4 modes and recorded 0/1,024 top-1 differences against baseline. MiniCPM-V 4.6 MXFP4 auto also recorded 0/1,024 differences. Its forced native MXFP4 CUTLASS path recorded 216/1,024 total differences, including 17/477 positions whose baseline gap was at least 2, with a maximum decided-position flip gap of 7.75. All traces had zero non-finite values.

These measurements confirm the policy boundary: static declarations and automatic GB10 mode remain W4A16, while explicit eligible MXFP4 activation quantization reaches the native production kernel and moves the numbers. No broad workspace suite, release build, or CPU/Metal runtime test is claimed.

## 7. Change Summary

| Item | Value |
|---|---|
| Production/test files changed before this report | 15 |
| Lines changed before this report | +1,238 / -195 |
| Main implementation commit | `2525e81e1` — `feat: integrate dense FP4 execution policy` |
| Review/performance commit | `14530bd94` — `perf: restore W4A16 dispatch after FP4 guard` |
| Router safety commit | `8fd1f536b` — `fix: keep FP4 routers on W4A16` |

The change adds loader annotations, fail-closed metadata, dense execution policy, fused-path and tensor-parallel propagation, CUDA W4A16 preflight recovery, tests, environment documentation, and this execution guide. It adds no dependency and no production environment variable.

## 8. Follow-up Actions

- Keep SM11/SM12 direct static gated cuBLASLt production-disabled until availability can be preflighted without a lazy error boundary.
- Evaluate default admission only in #4549 against the recorded divergence thresholds.
- Routed NVFP4 and grouped MXFP4 experts remain owned by #4542 and #4543.

## References

- [FP4 execution and validation guide](../../docs/fp4-execution.md)
- [Environment-variable reference](../../docs/environment-variables.md)
- [PR #4569 NVFP4 report](4569-nvfp4-dense-w4a4-20261228.en.md)
- [PR #4570 MXFP4 report](4570-mxfp4-dense-w4a4-20261228.en.md)
