# Technical Report: PR #4398 - Ministral 3 text decoder on OpenXLA

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4282)
**Languages**: Rust, Python (reference script), documentation
**Risk Level**: Low (existing emitted graphs are byte-identical)

## Executive Summary

The OpenXLA backend now runs the text decoder of Ministral 3 and Devstral Small 2. On CUDA the 3B 4-bit and 8B BF16 checkpoints match Hugging Face fp32 token for token, including a 3B run behind a 16748-token prompt where the position-dependent query scale is active.

## 1. Problem Statement

The backend refused the `mistral3` wrapper. Its `ministral3` decoder is the Llama forward with YaRN and one addition: every layer multiplies its queries by `ln(1 + floor(pos / original_max_position_embeddings)) * llama_4_scaling_beta + 1`. On the released Ministral 3 checkpoints the scale is exactly 1 below position 16384 and about 1.07 after it, so a short prompt cannot show that it is missing.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| A separate Ministral 3 scale in the emitter | Rejected: Llama 4 already emits the same curve for its NoPE layers |
| **Adopted: generalize the Llama 4 scale** | A position offset (1 for Llama 4, 0 for Ministral 3) and a layer rule (NoPE or all). Llama 4 graphs stay byte-identical |
| Add the scale to the uniform batched decode | Rejected: that graph is superseded. It has its own attention and would have dropped the scale silently, so it refuses the family |
| Accept `sliding_window` as MLX does | Rejected: no published causal checkpoint sets it, so it could not be verified |

The 8B and Devstral configs declare `tie_word_embeddings: false` only at the wrapper root, while the family default is tied. The wrapper reader passes that key and the quantization blocks to the decoder when `text_config` does not set them. A top-level `ministral3` config must declare the key, because Hugging Face defaults it to untied and MLX to tied.

## 3. Implementation

| File | Change |
|---|---|
| `mlxcel-model-spec/src/llama4.rs` | `query_scale`, the scalar reference, used by MLX Ministral 3 and Mistral 4 and by the graph tests |
| `mlxcel-model-spec/src/ministral3.rs` | The `NemotronForDecision` marker, shared with the MLX decision loader |
| `emitter/mistral3_config.rs` | Wrapper detection, inherited keys, refusal of bidirectional checkpoints |
| `emitter/dense_family_readers.rs` | The `ministral3` reader and its refusals |
| `emitter/model.rs` | The generalized scale in single decode, ragged decode and prefill |
| `spike/openxla/oracle_continuation.py` | Loads `mistral3` checkpoints for the fp32 reference |

## 4. Verification

GB10, CUDA, default f16, against Hugging Face fp32 on CPU.

| Checkpoint and prompt | Result |
|---|---|
| 3B 4-bit and 8B BF16, `validate_arch.sh` | 40 of 40 tokens exact, batched requests equal single ones |
| 3B, 16748-token prompt, capacity 16896 | 40 of 40 tokens exact |
| 3B with original context 32 | 64 of 64 tokens exact |
| Same copy, 8 batched requests with prompts of 20 to 111 tokens | Same tokens as one at a time |
| Same copy, scale removed from the graph only | 5 of 64 steps diverge, none a near-tie |
| Server, 3B and 8B, 4 concurrent requests | Same text as one at a time |
| Devstral Small 2 4-bit | Same 96 tokens as the MLX backend |

Whole-graph unit tests use an original context of 4. RoPE is linear, so scaling the query equals scaling the query projection weights, and the tests compare the two. They fail when the scale is dropped, applied to one layer only, or given the other family's offset.

## 5. Caveats and Follow-ups

- Capacity 32768 runs out of memory in the prefill, whose attention scores grow quadratically with the static capacity. 16896 fits.
- `MLXCEL_XLA_QUANT=packed` gives the same Devstral text but does not lower the peak memory, and it is much slower than the default.
- The vision tower is not compiled, and an image request is refused by name.
- Metal and ROCm were not run.
