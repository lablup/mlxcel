# PR #4296 - Serve quantized GraniteMoE exports on OpenXLA

**Date**: 2026-12-23

**Status**: Complete, report recorded before merge (closes #4252, part of epic #4242)

**Languages**: Rust (mlxcel-xla, mlxcel-model-spec, MLX loader), Markdown (docs)

**Risk Level**: Medium (changes how both backends choose the GraniteMoE expert bank layout)

## Executive Summary

OpenXLA refused every quantized GraniteMoE checkpoint, because its reader knew only the original release's fused gate/up expert bank, which cannot be split once packed. An `mlx_lm.convert` export stores the split bank as stacked `switch_mlp` tensors, and OpenXLA now serves those.

A default 4-bit export runs, but its expert bank is dequantized to f32 at load. A bank stays packed only when every expert projection uses one width.

## 1. Problem Statement

### 1.1 Background

The MLX backend already served quantized GraniteMoE. The OpenXLA port from #4196 covered only the bf16 checkpoint.

### 1.2 Root cause

The OpenXLA reader took only the fused `block_sparse_moe.input_linear` / `output_linear` pair and returned an error whenever the config was quantized. It did not read the stacked `switch_mlp` layout, although the shared MoE code already handles stacked banks.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|---|---|---|
| The two backends pick different bank layouts for one checkpoint | High (wrong output) | Low: both use `granitemoe_bank` |
| A directory that loaded before is now refused | Medium | Low: it needs a broken index or an incomplete or mixed bank |

## 2. Technical Review

### 2.1 Compatibility

- A quantized fused bank is still refused, and the message names the supported export. Mixed layouts across layers and incomplete banks are refused by layer.
- The layout check reads tensor headers at config read. A fused checkpoint whose index is stale (it names a shard that does not exist) is now refused there. The weight loader's fallback to scanning the directory is not reached. A directory with neither `model.safetensors` nor an index skips the check.
- If one layer ships both complete banks, the MLX loader now reads `switch_mlp`. It used to read `input_linear`. The PR author knows of no such checkpoint.

### 2.2 Performance

The PR records no memory, throughput or load time figures. It states that mixed-width banks are dequantized to f32 and that uniform-width banks stay packed.

## 3. Technical Decisions

### 3.1 Choose the layout from tensor names, in one place

`mlxcel_model_spec::fused_gate_up::granitemoe_bank` returns the stacked layout when all three `switch_mlp` projections are present, else the fused one when `input_linear` is. The OpenXLA loader and the MLX sanitizer both call it.

### 3.2 Refuse the quantized fused bank after the layout is known

Config text alone does not show the layout. `Config::from_json` reads the config, adopts the bank from the checkpoint, then refuses a quantized fused bank. `from_json_str` still refuses it, and the recurrent-state query reads the config before that refusal so it answers for models OpenXLA now serves.

### 3.3 Do not pack mixed widths in this PR

mlx-lm keeps this family's expert `down_proj` at 8 bits beside 4-bit `gate_proj` / `up_proj`. The packed bank handles only the top-level width, so such an export is dequantized at load, with a message naming the tensor.

## 4. Implementation Details

| File | Change |
|---|---|
| `src/lib/mlxcel-model-spec/src/fused_gate_up.rs` | `GraniteMoeBank` and `granitemoe_bank`, the shared layout rule |
| `src/lib/mlxcel-xla/src/emitter/moe_families.rs` | `adopt_granitemoe_bank` and `refuse_quantized_fused_bank` |
| `src/lib/mlxcel-xla/src/emitter/config.rs`, `lib.rs` | `read_checked` separates the config read from the layout-dependent refusal |
| `src/lib/mlxcel-xla/src/emitter/quant_plan.rs`, `mla_config.rs` | `checkpoint_header_if_present` replaces the weights-present check repeated by the config probes and the quantization check |
| `src/models/granitemoe.rs` | The MLX sanitizer splits the fused bank only when `granitemoe_bank` says fused |

## 5. Verification

As recorded in the PR body.

**Checkpoints:** no MLX export of a GraniteMoE model is published, and the `mlx-community` 4-bit name in the issue does not resolve. `granite-3.1-1b-a400m-instruct` was converted locally with mlx-lm 0.32.2, once with the default predicate (4/8-bit) and once at a uniform 4 bits. Neither was added to the model store.

GB10, CUDA, greedy, up to 32 tokens, two prompts, each with and without the chat template. The reference is mlx-lm in f32 on CPU.

| Checkpoint | XLA = f32 reference | XLA = MLX | First divergence from MLX |
|---|---|---|---|
| 4-bit default (f32 bank) | 4 of 4 | 4 of 4 | none |
| 4-bit uniform (packed bank) | 4 of 4 | 3 of 4 | step 25, margin 0.25 |
| bf16 original | 4 of 4 | 2 of 4 | step 14 (margin 0.03) and step 29 (margin 0.23) |

The margin is how far MLX's token is below the top logit of the f32 reference. OpenXLA picked the reference's token in all three divergences. The epic's near-tie threshold is 0.05: the 0.03 case is within it, while 0.25 and 0.23 are above it and are not near-ties by that definition.

Through the server's continuous batching, four concurrent raw-prompt requests on each 4-bit export return the CLI's text.

**Tests:** the new tests fail on main's code, and no existing expectation changed. The emitter tests and the MLX GraniteMoE tests pass. Clippy is clean for `mlxcel-xla` with `iree`, and for the root crate with `cuda,xla-iree,test-utils --all-targets` (the latter run before merging main). The checkpoint runs were repeated after merging main (#4294) with the same output.

## 6. Learning Points

- A quantized export can mix widths. Supporting "4-bit" at the top-level width does not keep a default 4-bit GraniteMoE bank packed.
- A check that depends on tensor names cannot run on config text alone, so callers that only have the text need a separate path.

## 7. Follow-up Actions and Caveats

- The 4-bit checkpoint the issue names is not available. The results come from local mlx-lm conversions.
- mlx-lm's default export has a mixed-width bank, which is dequantized to f32 at load. Packing mixed widths is not part of this PR.
- A fused checkpoint with a stale index is now refused.
- Two of the three divergences from MLX have margins (0.25, 0.23) above the 0.05 near-tie threshold.

## 8. Change Summary

| Item | Value |
|---|---|
| Files changed | 10 (without this report) |
| Lines added | +356 |
| Lines deleted | -44 |

| Hash | Type | Message |
|---|---|---|
| `684e4d504` | feat | serve quantized GraniteMoE exports on OpenXLA |
| `7a212cf4a` | fix | tighten the GraniteMoE bank layout checks |
| `324c6359e` | merge | origin/main |
