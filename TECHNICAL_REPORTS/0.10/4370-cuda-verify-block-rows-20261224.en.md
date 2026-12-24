# Technical Report: PR #4370 - Match CUDA verify blocks to single-token decode

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4324)
**Languages**: Rust, documentation
**Risk Level**: Low (active only on CUDA with `MLXCEL_SDPA_DETERMINISTIC=1`, inside a verify block)

## Executive Summary

On CUDA, a model drafting for itself could change its own greedy text, even with `MLXCEL_SDPA_DETERMINISTIC=1`. MLX picks its attention and quantized-product kernels by the number of rows, so the logits of a verify block depended on its width. Under that switch the shared layers now run each row of the block with the kernels its decode step uses. Ten 4-bit dense checkpoints are byte-identical to single-token decode at every width measured. Default behavior does not change.

## 1. Problem Statement

`ernie-4.5-0.3b-4bit` with itself as the drafter gave different text from plain decode on both prompts of the issue. The drafter accepts only tokens the target would pick, so the difference had to come from the target's logits.

## 2. Measurements

GB10, switch on, prompts of 8, 250, 600, 1020 and 2100 tokens. The result is the same at every length.

| Width | First differing op of ERNIE 4.5 | Cause |
|---|---|---|
| 2, 3 | none | |
| 4, 7 | layer 0 attention | `sdpa_vector` takes fewer than 4 query rows |
| 8, 9, 16 | layer 0 `q_proj` | `qmv` gives way to `qmm_sm80` at 8 rows |

Gemma 2 and MiniCPM3 differed from 2 rows, because they pass their own causal mask and `sdpa_vector` takes no mask array.

Drafter throughput with the switch on went from a median of 309.5 to 302.8 tok/s (12 runs each, ranges 207.7 to 328.8 and 206.2 to 320.3, other builds running).

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| Fix ERNIE only | Rejected: the same kernels serve every dense family |
| Always split the block | Rejected: the default accepts near-tie differences for speed |
| Attention in groups of 3 rows | Rejected: one-row attention changes to two passes past 1024 keys, and a group can straddle that point |
| Replace fused QKV launchers with separate ops | Rejected: tried on Phi-3.5, which then still differed from 8 rows |
| **Adopted: split in the shared layers, in a scope opened by `Engine::verify`** | Chunks of at most 7 rows for quantized products, single rows for attention |

## 4. Implementation

| File | Change |
|---|---|
| `row_invariant.rs` | `DecodeRowsScope` and the row splits for products, fused QKV launchers and attention |
| `layers.rs`, `lib.rs`, `gemma.rs`, `gemma2.rs` | Shared projections, fused MLPs, QKV launchers and `causal_attention` use the splits |
| `utils.rs` | The mask builders return no plain causal mask inside the scope |
| `engine/speculative.rs` | `Engine::verify` opens the scope |
| `ernie4_5.rs` | Capture points for the survey |
| `tests/cuda_verify_block_rows.rs` | Block logits against the single-token chain, and drafted against plain text |

## 5. Verification

- `cuda_verify_block_rows` failed at widths 4, 7, 8, 9 and 16 before the change and passes after it, on synthetic weights and on `ernie-4.5-0.3b-4bit`.
- On both prompts of the issue, drafted text equals plain text with the switch on. Plain text at both settings, and drafted text with the switch off, equal the earlier binary's output.
- Three chat replies through `mlxcel-server` are the same with and without the drafter.
- Clippy for the main and core crates, fmt and the env-var docs check are clean.

## 6. Caveats and Follow-ups

- Unquantized products and mixture-of-experts layers still depend on the width: `llama-3.2-1b-instruct-bf16`, `gemma-2b-4bit` and `qwen3-8b-nvfp4` (unquantized heads), and `ernie-4.5-21b-a3b-pt-4bit`.
- A Phi-3 block that crosses the LongRoPE threshold (position 4096 on Phi-3.5) takes one rotation table for all rows, while single-token decode picks it per token. This was found by reading the code, predates the PR, and does not depend on the switch.
- Attention past a sliding window or with sinks, quantized KV cache modes, and server decode on pool-backed paged attention were not surveyed.
- Throughput was not measured at long contexts.
- Metal and ROCm were not run.
