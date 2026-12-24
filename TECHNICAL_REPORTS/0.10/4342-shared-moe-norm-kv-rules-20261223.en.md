# Technical Report: PR #4342 - Share MoE, norm and KV-tail rules across backends

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4254)
**Languages**: Rust (OpenXLA crate, model-spec crate, MLX models)
**Risk Level**: Low (cleanups; some malformed configs are now refused at load)

## Executive Summary

Seven cleanups left over from the OpenXLA model coverage epic (#4202). Rules that the MLX and OpenXLA backends each kept a copy of now have one source. gpt-oss gains one capability: OpenXLA accepts any `layer_types` schedule.

## 1. Changes

| Rule | Before | Now |
|---|---|---|
| Stacked expert bank name | An inline `dots1` special case | `expert_layout::stacked_bank_stem`, read by both backends for dots.llm1 |
| Granite router fields | Read separately by GraniteMoE and GraniteMoeHybrid | One `granite_router` |
| MoE tensor prefix | Joined separately by the dense and recurrent paths | `weight_names::moe_tensor_prefix` |
| gpt-oss `layer_types` | Only the released alternation or all-full | Any schedule, through the per-layer attention table |
| OLMo norms without a weight | Multiplied by a constant one | No multiply |
| Start of the KV-shared layers | Counted separately in several places | `kv_sharing::first_kv_shared_layer` and `kv_donor` |
| `lfm2_attention_layers` doc | Named the wrong caller | Names the actual caller |

The released gpt-oss schedule keeps its period-2 form, so its graphs do not change. Four lib tests that passed silently without their checkpoint are now `#[ignore]` and fail when it is missing.

## 2. Behavior Changes

- Gemma 3n and Gemma 4 family configs, the Gemma 4 assistant drafter included, are refused at load when `layer_types` does not have `num_hidden_layers` entries. No local checkpoint has this mismatch.
- The MLX Gemma 3n loader refuses a KV-shared layer that has no unshared layer of its type. It used to read layer 0's cache.
- The uniform batched decode graph refuses LayerNorm families, which it normalized with RMSNorm. Serving does not use this graph.

## 3. Verification

- On GB10 with OpenXLA CUDA, greedy 32-token output is the same text as the base binary for OLMo 1B, OLMo 2 7B, Granite 4.0 H Tiny, LFM2 8B, Gemma 3n E2B, Gemma 4 E2B, gpt-oss 20B and GLM-4.5-Air.
- `olmo/decode.mlir` and `olmo/prefill.mlir` were re-frozen. Each loses 5 multiplies with their constants and broadcasts; the rest is renumbering. No other golden changed.
- gpt-oss with an edited schedule (every third layer full, window 24) runs on both backends, but the text differs from the first analysis token. The top two candidates there are equal on MLX and 0.053 logits apart on OpenXLA, a near-tie. The same schedule with window 8192, and the alternating schedule with window 24, give identical text on both.
- `gpt_oss_refuses_what_the_primitives_do_not_compute` lost its non-alternating case, which now parses and has its own test.

These runs predate the merge with #4339. The gates were rerun after it.

## 4. Caveats

- No released gpt-oss checkpoint has a non-alternating schedule, so that path was run only with an edited config.
- Metal and HIP were not run.
