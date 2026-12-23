# Technical Report: PR #4114 - Validate kimi_linear MLA quantized planes through the core loader

**Date**: 2026-12-19
**Status**: Complete (closes #4113; no real Kimi or GLM-5 Next checkpoint was loaded)
**Languages**: Rust, Markdown
**Risk Level**: Low (load-time checks only; the dense path is unchanged)

## Executive Summary

KimiLinear, Kimi K3 and GLM-5 Next load their MLA `embed_q` and `unembed_out` projections through a private `MultiLinear::from_weights` in `src/models/kimi_linear.rs`. Its quantized branch checked only the declared group size and bits and the mode/biases pairing. It had none of the plane checks the shared core loader gained in PRs #4108 and #4112, so a crafted checkpoint could make `quantized_matmul` read past the scales or biases buffer on the GPU. The branch now calls `QuantizedMultiLinear::from_weights` and takes over its resolved fields, so both loaders run one set of checks.

## 1. Problem

Found in the security review of PR #4112 and filed as #4113 (security, MEDIUM). The path is reachable: a checkpoint that ships already quantized `embed_q` / `unembed_out` planes and no `kv_b_proj.weight` passes `sanitize_weights` untouched and reaches this loader.

- **Out-of-bounds read.** Scales or biases with a short head or row axis were stored and indexed past their buffer by the kernel.
- **Uncatchable aborts.** A non-`uint32` packed weight, a weight/scales width mismatch, or a bias-free plane with float scales or no MLX block-float layout loaded, and MLX then threw inside `quantized_matmul`, which crosses the cxx bridge as a process abort at the first forward pass.

## 2. Technical Decisions

| Topic | Decision |
|---|---|
| Where the checks live | Delegate to `QuantizedMultiLinear::from_weights` (its fields are `pub`) instead of a second copy, so a future check reaches all three families |
| Dense branch | Unchanged. A stray `.biases` on a plane without `.scales` is no longer stored; the dense `matmul` path never read it |
| Behavior changes | 1-bit planes are refused; a bias-free plane uses the block-float layout its shapes name; an affine plane at an undeclared width loads at the shape-solved width (#2356). All three match the core loader |
| Fixtures | Two existing tests built float32 packed planes through the expert-plane helper. They now use a uint32 MLA plane fixture with real per-mode geometry |

## 3. Verification

**Developer:** six new refusal tests (short scales axis, short biases axis, float32 packed weight, width mismatch, bias-free float scales, bias-free plane naming no layout) each fail with `main`'s `kimi_linear.rs` swapped in and pass with the fix. A positive test loads an affine 4-bit plane and an mxfp4 plane and runs a forward pass.

**Orchestrator, on the branch merged with main `2ef40a05c`:** fmt, clippy with `-D warnings` on both crates, five CI scripts and the `mlx_test_guard_coverage` contract test pass; core `layers::` and main-crate selectors kimi, glm5_next, raon and bailing_moe_v3 pass.

**Reviewer:** no finding at MEDIUM or above; four LOW fixes (a sharper error assertion, doc and "Used by" updates). **Security checker:** no CRITICAL or HIGH finding; every plane combination is either refused at load or safe for MLX to run.

Not run: CUDA, Linux, the workspace-wide suite, a real checkpoint with pre-decomposed quantized MLA planes.

## 4. Known Limits

Raised by the security checker, present before this PR and not fixed here:

- Nothing checks MLA planes against the config dimensions (heads, `kv_lora_rank`, head dims), at load or at forward, in this loader or in any core `MultiLinear` caller (DeepSeek V3/V3.2/V4, GLM4 MoE Lite, LongCat Flash NGram, Bailing, Omoikane). A self-consistent plane with the wrong input width aborts at the first forward. `decompose_kv_b_proj` checks this only on the `kv_b_proj` path. MEDIUM, abort rather than out-of-bounds read.
- A dense `embed_q.weight` of the wrong rank or an integer dtype aborts in `swap_axes` or `matmul`. MEDIUM.
- `quantized_fold` in `src/lib/mlxcel-core/src/mla/absorb.rs` builds `QuantizedMultiLinear::new` from `kv_b_proj` slices without the uint32 or width check. Its source already passed the leading-axes check, so the worst case is an abort. LOW.
