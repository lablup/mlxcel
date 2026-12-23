# Technical Report: PR #4031 - Keep float32 hidden states across ACE-Music loop entries on CUDA

**Date**: 2026-12-15
**Status**: Complete (closes #4007; B200 and ROCm not run)
**Languages**: Rust
**Risk Level**: Low (one module, used by ACE-Music only; no change for bf16 hidden states)

## Executive Summary

The loop boundary of the ACE-Music language model multiplied a float32 hidden state with bf16 weights. The CUDA dtype overlay types that product as bf16, so a model that runs in float32 lost precision at the first loop entry and two parity tests failed on CUDA (#4007). The boundary now widens its bf16 operands before they meet a float32 hidden state. The released 8-bit checkpoint runs with bf16 hidden states and takes none of the new casts.

## 1. Problem

Upstream MLX promotes bf16 with float32 to float32. The CUDA overlay (`src/lib/mlxcelverse/overlays/cuda/mlx/dtype.cpp`) gives bf16. `BoundaryPass::apply` in `src/models/loop_boundary.rs` relied on promotion in three products: hidden state with projection, projected vector with scale, and looped state with decay. On CUDA every visit from the first loop entry on was bf16, and the float32 decode test reported a maximum error of 0.15625 against a limit of 0.00002. The tests pass on Metal, so #3952 did not show it.

## 2. Fix

- `projection` and `scale` are cast to float32 before the write vector is computed, and `decay` before a later entry multiplies the hidden state. Casting the result back would be too late, because the product is already rounded.
- The initial table keeps its own bf16 product with `decay`, and orthogonalization still returns the dtype of the retained state, as in the reference. Only the retained part is widened before the write vector is added.
- Nothing is cast unless the hidden state is float32.

| Option | Result |
|---|---|
| Hold the boundary weights in float32 | Rejected: changes the arithmetic of the initial table, which the reference does in bf16, and keeps a second projection in memory |
| Cast the injected state back to float32 | Rejected: the rounding has already happened |
| **Chosen: widen the operands per forward** | Exact, and the same casts that MLX inserts on Metal |

The cost is one projection cast per forward for float32 models on CUDA. It was not measured.

## 3. Verification

**CUDA, reported by the author (GB10).** Both tests from #4007 fail before and pass after. All 14 parity and boundary tests pass, and the maximum float32 error is 0.0000057. With the 8-bit checkpoint, 96 visit states and the logits at depths 1 to 3 are byte-identical before and after. The full CUDA workspace run has failures that the author reproduced on the unmodified base.

**Metal, run for this review (M3 Ultra, stock build, main `4799f0f65` merged in).**

- 30 parity, loop and boundary tests pass, including the two from #4007 and the new one.
- The 8-bit checkpoint against ACE-Music's own implementation: the logits are identical (error 0) at depths 1, 2 and 3, and over 6,134 tokens at depth 2.
- 231 tests of `models::qwen3_5` and `musicgen` pass (37 ignored), as do clippy with `-D warnings`, `cargo fmt --check` and the contract tests.

**New test.** `float32_hidden_keeps_its_low_bits_across_bf16_entries` checks exact values and dtype at the first and a later entry, with inputs whose low bits bf16 cannot hold. It can only fail on a backend with the overlay rule, so Metal does not guard this fix.

**Not run.** The B200 from the issue, ROCm, and any throughput measurement.

## 4. Learning Point

Code that relies on implicit promotion to keep float32 is right on Metal and wrong on CUDA. #4034 fixed the same class of error in the gated-delta step. Cast the operands, not the result.

## 5. Files

| File | Change |
|---|---|
| `src/models/loop_boundary.rs` | Widen bf16 operands for a float32 hidden state |
| `src/models/loop_boundary_tests.rs` | New precision test, shared bf16 boundary helper |
