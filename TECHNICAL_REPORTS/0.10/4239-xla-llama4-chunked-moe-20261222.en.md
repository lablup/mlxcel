# Technical Report: PR #4239 - Llama 4 chunked attention and top-1 routed MoE on OpenXLA

**Date**: 2026-12-22
**Status**: Complete, report recorded before merge (closes #4201, part of epic #4202)
**Languages**: Rust (shared spec crate, OpenXLA emitter, config reader and weight list, MLX Llama 4 model), Python (fp32 oracle), MLIR goldens
**Risk Level**: Medium (the shared attention core and MoE block gain new branches that every family's graph passes through; existing goldens are byte-identical)

## Executive Summary

The OpenXLA emitter refused `llama4` and `llama4_text`. This PR reads the Llama 4 text decoder onto the standard decoder path for `MLXCEL_BACKEND=xla` generate and serve. RoPE layers attend in chunks, NoPE layers attend to the whole causal context and scale their queries by position, the q/k norm is a weightless per-head L2 norm, and the MoE router picks the top logit and scales the expert input by its sigmoid. The vision tower is not read.

On GB10 with CUDA, the full `llama-4-scout-17b-16e-instruct-4bit` checkpoint generates and serves coherent text, and a 4-layer, 2-expert truncation of it passes both oracle gates against Hugging Face fp32. No throughput was measured.

## 1. Problem Statement

Llama 4 differs from a Llama decoder in five places the emitter had no component for:

| Feature | Behavior |
|---|---|
| Attention schedule | A RoPE layer sees key `s` iff `s <= pos` and `s / C == pos / C` (`C = attention_chunk_size`); a NoPE layer (`no_rope_layers[i] == 0`) sees the whole causal context |
| Temperature tuning | NoPE layers scale q by `log1p(floor((pos + 1) / floor_scale)) * attn_scale + 1` |
| q/k norm | `Llama4TextL2Norm`: no weight, after RoPE, RoPE layers only |
| Router | Top-k by raw logit; `sigmoid(logit)` multiplies the expert input, plus an ungated shared expert |
| Dense layers | With `interleave_moe_layer_step > 1`, non-MoE layers are MLPs of `intermediate_size_mlp` |

The released Scout 4-bit checkpoint is 57 GB, so the expert bank has to stay packed.

## 2. Technical Review

### 2.1 Security

The config is untrusted input. The implementation review and the security review reported no CRITICAL, HIGH or MEDIUM finding in the PR's own code. Two LOW findings in the reader were fixed before merge:

| Finding | Severity | Status |
|---|---|---|
| `no_rope_layer_interval` was ignored, so a config without `no_rope_layers` and with an interval other than 4 would get the wrong NoPE schedule | LOW | Fixed: the interval is read, must be a positive integer below 2^31, and drives the schedule as in Hugging Face |
| A `layer_types` value that was not an array was ignored | LOW | Fixed: refused by name |

The reader also refuses by name an unknown `layer_types` entry, an `attention_chunk_size` of 0, or `null` with chunked layers, a `floor_scale` that is not a positive integer while tuning is on, and `no_rope_layers` or `moe_layers` that do not fit the layer count.

### 2.2 Performance

Not measured. The epic measures once at the end. The affine expert bank stays packed; MoE configs keep their attention and shared-expert projections dequantized because the packed dense paths exclude MoE.

### 2.3 Compatibility

- Existing families: every registered golden is byte-identical, Cohere2 and SmolLM3 included (`validation::tests::registered_fixtures_are_byte_exact`).
- MLX: `src/models/llama4.rs` reads its default constants and default RoPE rule from the spec module; its behavior is unchanged.
- New dependencies: none.

## 3. Technical Decisions

### 3.1 The schedule lives in the per-layer attention table

Chunked attention is a new `AttnKind::Chunked` row of the table added in #4236, not a global per-layer flag. Each graph builds one windowed key mask over its causal mask, and the windowed rows read it. A table that mixes sliding and chunked rows is refused.

### 3.2 The cache keeps the standard row when shapes are uniform

A stored table used to switch the KV cache to a flattened `[1, n_kv * head_dim]` row. All Llama 4 rows have the global `[n_kv, head_dim]` shape, so `Config::table_flattens_cache` now flattens only for shape-heterogeneous tables such as Gemma 4.

### 3.3 One NoPE gate

`Config::layer_uses_rope` reads the layer row's `rope` for stored tables and for the rows a uniform family derives, so SmolLM3's mask, Cohere2's full layers and Llama 4's NoPE layers go through one path.

### 3.4 Route on logits, not on sigmoid scores

`MoeScoring::SigmoidInputScaled` selects by raw logit. The sigmoid saturates in f32, so selecting on scores would change tie-breaks. The masked-dense bank, the packed decode gather and the packed prefill chunks all take the scaled input.

### 3.5 L2 norm epsilon follows Hugging Face

The emitter uses `rms_norm_eps` (1e-5 in Scout). The MLX model uses 1e-6. The oracle is Hugging Face, so the emitter follows it.

## 4. Implementation Details

- `mlxcel-model-spec/src/llama4.rs`: NoPE and MoE schedules, defaults, tensor stems and the scalar temperature reference, shared with the MLX model.
- `mlxcel-xla/src/emitter/llama4_config.rs`: the reader (table, `QkNorm { weightless, rope_layers_only }`, temperature constants). The dense family row and `moe_families::llama4` carry the block and MoE facts; a `llama4` wrapper is read from `text_config` with the top-level quantization.
- `emitter/model.rs`: the chunk mask for decode, ragged decode and prefill, and the query scale computed once per graph from the RoPE positions.
- `emitter/moe.rs`, `moe_routing.rs`, `moe_packed.rs`: the input-scaled sigmoid routing.
- `spike/openxla/oracle_continuation.py`: maps an MLX Llama 4 conversion back to Hugging Face `Llama4ForCausalLM` (fused `gate_up_proj`, text config).
- `assets/llama4-tiny`: chunk 4, a NoPE layer, a dense layer, top-1 routing, with decode, ragged decode and prefill MLIR goldens. The config is refused on main.

## 5. Verification

GB10, `MLXCEL_XLA_DEVICE=cuda`, as recorded in the PR body:

| Target | Result |
|---|---|
| 4-layer, 2-expert truncation of Scout 4-bit (NoPE layer 3 kept, packed bank) | Gate 1 token-exact against HF fp32 (40 tokens) and gate 2 reference-exact (B=4, 8 requests) |
| The same truncation with `attention_chunk_size = 4`, `floor_scale = 4` | Both gates pass, so the chunk mask and the temperature scale are exercised |
| Full Scout, `mlxcel generate` | "The capital of France is Paris." |
| Full Scout, `mlxcel-server` | "Red, blue, yellow." and "84" |

The fp32 oracle was run only on the truncation; the full model in fp32 does not fit in host memory.

Unit tests compare the chunk masks with Hugging Face's chunked causal mask on decode, ragged decode and prefill, and the in-graph temperature scale with the spec reference at positions including 0, 8190, 8191 and 8192. `cargo test -p mlxcel-xla --profile test-fast --lib -- llama4 validation::tests` (26 tests) and `cargo test -p mlxcel-model-spec --profile test-fast llama4` (4) pass after the review fixes.

## 6. Learning Points

- Hugging Face builds `no_rope_layers` from `no_rope_layer_interval` in `__post_init__`, so a reader that sees only the raw JSON has to apply the same derivation.
- A truncated checkpoint with a small chunk size and floor scale reaches code paths that the released values (8192) would not reach in a 40-token run.

## 7. Follow-up Actions

- The MLX model applies the default every-fourth NoPE rule regardless of `no_rope_layers` or `no_rope_layer_interval`. Released checkpoints use the default schedule; a checkpoint with another one would differ between the backends.
- The MLX model's L2 norm epsilon (1e-6) differs from `rms_norm_eps`.
- Packed dense projections for MoE configs.
