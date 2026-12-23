# Technical Report: PR #4290 - Absorbed MLA decode on OpenXLA

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4251, part of epic #4242)
**Languages**: Rust (OpenXLA emitter, IREE loader)
**Risk Level**: Medium (the default decode graph of every MLA family changes; the previous graph stays available through one switch, and its goldens are byte-identical)

## Executive Summary

The OpenXLA MLA decode cached the compressed latent but expanded all of it to per-head keys and values on every step. Decode now folds the expansion into the query and the attention output and attends over the latent itself. On GB10 this is 1.1 to 1.2 times faster at a capacity of 256 and 1.5 to 2.2 times faster at 2048, on three checkpoints, with identical greedy tokens. `MLXCEL_XLA_MLA_ABSORB=0` restores the expanded form.

## 1. Problem Statement

For a cached latent `c`, a head's key and value are `W_UK c` and `W_UV c`. The expanded decode computed both for every slot of the static cache, so the step cost grew with the context capacity rather than with the work the new token needs. The absorbed form uses two identities:

```text
score:  q_nope . (W_UK c)  ==  (W_UK^T q_nope) . c
output: attn @ (W_UV c)    ==  (attn @ c) @ W_UV
```

They hold in exact arithmetic and differ by rounding in f32.

## 2. Technical Decisions

### 2.1 One implementation for every family

`emitter/model_mla.rs` describes each factor by its weight and the position of its head, rank and width axes (`HeadFactor`). The fused `kv_b_proj` in both projection layouts and the split `embed_q` / `unembed_out` pair become the same two factors, and the expansion and the absorbed contractions are each written once. DeepSeek-V2/V3, GLM-4.7-Flash, MiniCPM3, Youtu-VL and Kimi-Linear's MLA layers all use it.

### 2.2 The large operand goes on the left

The first version put the query on the left and was slower than the expanded decode. IREE 3.14.0 tiles the CUDA dispatch by the left operand's rows, and 16 query heads give it almost nothing to distribute. The absorbed contractions put the factor or the cached slab on the left and transpose the small result.

| Kernel time, 16 heads, f32 | Query on the left | Slab on the left |
|---|---|---|
| Latent score, 2048 rows | 1.88 ms | 0.06 ms |
| Rope score, 2048 rows | 0.31 ms | 0.012 ms |
| Latent context, 2048 rows | 3.03 ms | 0.14 ms |
| Output unfold, batch of 4 | 1.27 ms | 0.02 ms |

The wall-clock figures of a short benchmark hid this difference; the kernel times from `nsys` showed it.

### 2.3 Prefill still expands

One expansion serves every query of the prompt there, and the prefill graph is unchanged.

### 2.4 The default follows the measurement

A parsed config expands, so the goldens stay as they are. The loader turns absorption on in `RuntimeConfig::from_json`, the one function both engines load through. The switch reuses `mlxcel_core::mla::AbsorbedMode`, so it takes the MLX switch's spellings.

## 3. Verification

- The test-only HLO evaluator now covers a whole dense decode graph. Absorbed and expanded logits agree within 1e-4 relative on random weights for the fused and the split layout, single and ragged, in both projection layouts.
- A shape test checks that no absorbed decode tensor holds per-head keys or values of every cached position. It includes Kimi-Linear.
- DeepSeek-V2-Lite, GLM-4.7-Flash and MiniCPM3-4B (4-bit, CUDA) give the same 48 greedy tokens in both forms on two prompts each.
- The ragged engine matches its single-sequence reference on the same checkpoints.

Decode-only tok/s, two runs per cell:

| Checkpoint | Capacity | Absorbed | Expanded |
|---|---|---|---|
| DeepSeek-V2-Lite | 256 | 3.29, 3.18 | 2.98, 2.98 |
| DeepSeek-V2-Lite | 2048 | 3.22, 3.21 | 2.13, 2.15 |
| GLM-4.7-Flash | 256 | 3.03, 2.98 | 2.54, 2.54 |
| GLM-4.7-Flash | 2048 | 2.63, 2.64 | 1.18, 1.18 |
| MiniCPM3-4B | 256 | 8.57, 8.49 | 7.25, 7.14 |
| MiniCPM3-4B | 2048 | 6.12, 6.06 | 3.13, 3.13 |

Other builds ran on the host during some of these runs, and the PR body gives the load averages.

## 4. Follow-up Actions and Caveats

- #4255 can repeat the table on an idle host.
- The full DeepSeek-V3 checkpoint does not fit this host. Only its first five layers ran, and their output is degenerate, so V3 has compile and run evidence but little numerical evidence.
- The operand order was measured on CUDA with IREE 3.14.0. Metal, ROCm and CPU use the same graph and were not measured.
- Absolute decode rates stay low on the MoE checkpoints, because the packed expert dequantization dominates the step.
