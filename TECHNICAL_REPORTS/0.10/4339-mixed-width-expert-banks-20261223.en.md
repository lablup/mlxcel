# Technical Report: PR #4339 - Keep mixed-width expert banks packed on OpenXLA

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4298)
**Languages**: Rust (OpenXLA crate)
**Risk Level**: Medium (every packed MoE bank now takes its width from a per-tensor table)

## Executive Summary

A MoE expert bank whose tensors have different affine widths now stays packed on OpenXLA. Before, one 8-bit tensor in a 4-bit export sent the whole bank to f32. Peak device memory falls from 5380 to 1804 MiB on GraniteMoE 1B and from 33668 to 9108 MiB on LFM2.5 8B-A1B. The gain is memory, not speed.

## 1. Problem Statement

| Export | What differs from the top-level 4-bit spec |
|---|---|
| mlx-lm's default GraniteMoE conversion | `down_proj` is 8-bit in every layer |
| `LFM2.5-8B-A1B-OptiQ-4bit` | The experts of two layers and some conv projections are 8-bit |

The packed path had one bit width and group size for the whole bank, the top-level one. LFM2.5 failed earlier still: the header check that runs while the config is read compared `conv.in_proj` with the top-level width and refused the checkpoint.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| Let the emitter read `config.json` overrides | Rejected: the header is what the loader dequantizes from, and an override can be missing |
| **Chosen: the loader resolves each tensor and records a table** | `Config::packed_expert_specs` maps layer and projection to a spec; the emitter, weight list and upload all read it |
| Repack every tensor to one width | Rejected: narrowing loses precision and widening gives back memory |
| Mix affine and mxfp4 in one bank | Not supported: one scale dtype serves every packed part, so such a bank falls back to f32 |

Widths of 1, 2, 4 and 8 bits can be mixed because they divide a `u32` word. A 3, 5 or 6-bit tensor still sends the bank to f32 under the existing memory guard.

The bank follows its tensors, not the top level, so an all-mxfp4 bank under an affine top level also packs. The issue did not ask for this.

## 3. Implementation Details

| File | Change |
|---|---|
| `emitter/config.rs`, `emitter/moe_packed.rs` | The spec table, keyed by layer and `ExpertSlot` |
| `emitter/model.rs` | Each projection is declared at its own width and group size |
| `weights.rs` | `moe_projection_names` is the one list of expert tensors for the upload and the resolver |
| `iree_quant_load.rs` | `resolve_packed_specs` reads the headers through the shared `HeaderProbe` (#4332) |
| `emitter/recurrent_checkpoint.rs`, `emitter/short_conv_checkpoint.rs` | The config-time checks use each module's declared width |

The files are in `src/lib/mlxcel-xla/src/`. A tensor whose width differs from the one `config.json` implies is named by the loader instead of reaching the compiler.

## 4. Verification

GB10, OpenXLA CUDA, greedy.

| Checkpoint | Bank | Peak device memory | Peak host RSS | Decode tok/s |
|---|---|---|---|---|
| granite-3.1-1b-a400m 4-bit | dequantized | 5380 MiB | 1465 MiB | 14.96 |
| granite-3.1-1b-a400m 4-bit | packed | 1804 MiB | 1383 MiB | 15.58 |
| LFM2.5-8B-A1B-OptiQ-4bit | dequantized | 33668 MiB | 6639 MiB | 6.71 |
| LFM2.5-8B-A1B-OptiQ-4bit | packed | 9108 MiB | 5983 MiB | 6.27 |

- The decode rate is the mean of three runs on a shared host and is indicative only. Packed LFM2.5 measured about 6% slower.
- The Granite rows for dequantized memory come from main, which prints the fallback warning. main refuses LFM2.5, so its dequantized rows come from this branch with `MLXCEL_XLA_QUANT_EXPERTS=dequant`, as do both dequantized rates.
- Packed and dequantized text is identical for two prompts, with and without the chat template, through `mlxcel generate` and `mlxcel-server`. These measurements predate the merge of #4332.
- After that merge, packed LFM2.5 peaked at 9108 MiB again and `gpt-oss-20b-mxfp4` at 15294 MiB. Both gave coherent chat text without a fallback warning.
- `mlxcel-xla` lib tests: 958 passed with `iree`, 889 without. Clippy, fmt and the env-var docs check are clean.

`an_unfittable_dequantized_bank_is_refused_by_name` expects a new message that names the widths that pack.

## 5. Caveats and Follow-ups

- LFM2.5 matches the MLX backend on three of four prompts. The fourth differs by one punctuation token, the same packed and dequantized. Its logit margin was not measured, because OpenXLA has no logit readback.
- Mixed-width Nemotron-H and Qwen3.5 exports are covered by unit tests only.
- Metal and HIP were not run. The packed bank stays off on Metal.
