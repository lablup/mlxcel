# Technical Report: PR #4294 - Keep f32-scale, K=V and per-layer weights packed on OpenXLA

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4250, part of epic #4242)
**Languages**: Rust (mlxcel-xla), Markdown (OpenXLA docs)
**Risk Level**: Medium (changes the default load path of the Gemma 4 E2B / E4B embedding table and of f32-scale expert banks off Metal)

## Executive Summary

Three kinds of affine weights were dequantized to f32 at load on the OpenXLA backend although a packed on-device path exists for their shape: f32-scale expert banks (LFM2-MoE), Gemma 4 projections with K=V layers, and the Gemma 4 E2B / E4B `embed_tokens_per_layer` table. All three now stay packed.

On GB10, peak device memory fell from 31.9 to 8.0 GiB on LFM2-8B, from 20.0 to 7.2 GiB on E2B and from 25.0 to 13.0 GiB on E4B. The opt-in `packed` projections on the 31B use more device memory, 81.3 GiB against 63.3 GiB.

## 1. Problem Statement

### 1.1 Background

Dequantizing at load costs host and device memory and load time. On an expert bank it also forces the masked-dense dispatch, which runs every expert for every token.

### 1.2 Root cause

| Weights | Why they dequantized at load |
|---|---|
| LFM2-8B expert bank | The packed paths accepted only f16 and bf16 scales and biases, and this checkpoint stores f32 |
| Gemma 4 projections under `MLXCEL_XLA_QUANT=packed` | A per-layer attention table disabled packing, because K=V layers have no `v_proj` |
| `embed_tokens_per_layer` (E2B / E4B) | Declared as an f32 table like `embed`: about 9.4 GB on E2B and 11.3 GB on E4B |

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|---|---|---|
| The in-graph dequant differs from the dequantized load | High (wrong output) | Low: CI compares the two on values, and greedy text matched on five checkpoints |
| `packed` raises device memory on a large dense model | Medium | Observed on the 31B; `packed` stays opt-in |

## 2. Technical Review

### 2.1 Compatibility

- `packed` is read by the single-sequence engine only. One projection with its own bits, or left unquantized, dequantizes the whole set. The docs now say so.
- Dense Gemma 4 with `MLXCEL_XLA_QUANT=packed` on `metal` is now refused at load, like Llama. It used to load dequantized.
- The E2B / E4B table stays packed off Metal without any switch.

### 2.2 Performance

The PR records peak memory only (see section 5). Throughput and load time are not reported.

## 3. Technical Decisions

### 3.1 K=V layers read the packed key projection as the value

A K=V layer declares no `v_proj` operand. This removes the reason a per-layer attention table disabled packing, and `MLXCEL_XLA_QUANT=packed` and `native` now cover such a table.

### 3.2 Gather the embedding rows, then dequantize

Each graph dequantizes only the rows of its tokens. When the table is not stored in a form that can be packed, or on Metal, it is dequantized at load as before.

### 3.3 One resolve step and one operand type

Both engines decide the table and the expert bank in one step (`resolve_packed_parts`), so the emitted graph arguments and the uploaded buffers come from the same flags. Both use one operand type (`StoredWeight`).

## 4. Implementation Details

All source paths are under `src/lib/mlxcel-xla/src/`.

| File | Change |
|---|---|
| `emitter/quant_scale.rs`, `emitter/builder.rs` | `QuantScaleDtype::F32`; `dequant_affine` skips the widening convert for f32 metadata |
| `emitter/config.rs` | A per-layer attention table no longer disables packing; new `packed_ple` flag |
| `emitter/moe.rs`, `emitter/moe_packed.rs` | Shared `StoredWeight` operand; row gather for a plain matrix |
| `iree_packed_ple.rs` (new), `iree.rs` | Loader decision for the packed table, inside `resolve_packed_parts` |
| `emitter/packed_layer_tests.rs` (new), `emitter/hlo_eval_tests.rs` | Value comparisons of packed and dequantized whole graphs |

## 5. Verification

As recorded in the PR body.

**Real checkpoints:** GB10, `MLXCEL_XLA_DEVICE=cuda`, greedy, up to 48 tokens. "Before" is `fb7f615a3` for LFM2, E2B and E4B, and the same build without `MLXCEL_XLA_QUANT` for the 31B and 26B. The text is identical before and after in every run. The comparison was of text, not token ids.

| Checkpoint | Peak host RSS before | after | Peak device memory before | after |
|---|---|---|---|---|
| `lfm2-8b-a1b-4bit` | 6.2 GiB | 5.4 GiB | 31.9 GiB | 8.0 GiB |
| `gemma-4-e2b-it-4bit` | 19.5 GiB | 5.3 GiB | 20.0 GiB | 7.2 GiB |
| `gemma-4-e4b-it-4bit` | 23.4 GiB | 8.5 GiB | 25.0 GiB | 13.0 GiB |
| `gemma-4-31b-it-4bit`, `packed` | 17.1 GiB | 17.1 GiB | 63.3 GiB | 81.3 GiB |
| `gemma-4-26b-a4b-it-4bit`, `packed` | 14.0 GiB | 14.0 GiB | 20.1 GiB | 20.1 GiB |

- The LFM2 dequantize warning is gone.
- The 31B peaks higher on the device under `packed`, because the graphs dequantize the projections to f32 transients.
- The 26B run does not exercise the K=V change. `packed` excludes MoE configs, as the issue asks, so its bank was already packed and its projections stay dequantized.
- Every local Gemma 4 stores bf16, which `native` refuses, so `packed` and `native` were also run on a temporary E2B copy with f16 scales. The text matches the bf16 checkpoint's.

**Tests:** the test-only HLO evaluator now runs whole graphs, so CI compares packed and dequantized prefill, single decode and ragged decode on values for f16, bf16 and f32 metadata. Reverting each of the three behaviors makes its tests fail. The `iree`-feature library tests pass on GB10 with `MLXCEL_REQUIRE_IREE=1`. Metal and HIP were not run.

**Changed expectations:**

- `wrapper_quantization_reaches_the_decoder`: a K=V config now supports packing.
- `unsupported_metadata_dtype_is_rejected`: the unsupported example is F64, since F32 is now accepted.
- `gemma4_e2b_cuda_decode_compiles`: compiles the packed-table graphs that production emits.

## 6. Learning Points

- A packed weight lowers resident memory, but the peak also includes the f32 transients the graph creates to dequantize it. On the 31B the peak rose.
- A checkpoint run can pass without reaching the changed code. The 26B run is one, because MoE configs are excluded from `packed`.

## 7. Follow-up Actions and Caveats

- The 31B uses more device memory under `packed` than without it. `packed` stays opt-in.
- The 26B run gives no evidence for the K=V change.
- Metal and HIP were not run.
- Dense Gemma 4 with `packed` on `metal` is now refused at load.
- Real-checkpoint comparisons were of generated text, not token ids.

## 8. Change Summary

| Item | Value |
|---|---|
| Files changed | 21 (without this report) |
| Lines added | +1020 |
| Lines deleted | -161 |

| Hash | Type | Message |
|---|---|---|
| `b9589422d` | update | keep f32-scale, K=V and per-layer weights packed |
| `9d3106758` | update | share one packed operand and one resolve step |
| `72781ea22` | test | compile the packed E2B table from the config-only asset |
| `6aaeeef74`, `aa6ec6832`, `642881cf0` | merge | origin/main |
