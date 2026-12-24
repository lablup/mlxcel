# PR #4305 - Check tensor shapes against config before widening weights on OpenXLA

**Date**: 2026-12-23

**Status**: Complete, report recorded before merge (closes #4272, part of epic #4242)

**Languages**: Rust (mlxcel-xla), Markdown (mlxcel-xla README)

**Risk Level**: Medium (a new refusal on every language-model load of the OpenXLA backend)

## Executive Summary

The OpenXLA weight loader widened every checkpoint tensor to f32 at the size its safetensors header states and never compared that size with `config.json`. It now compares every language-model tensor with the shape its graph declares, from headers alone, and refuses a mismatch by name before anything is restacked, widened or uploaded.

A header sweep of the local model store (352 directories) checked 165, skipped 187 and refused none. No performance was measured.

## 1. Problem Statement

### 1.1 Threat

A crafted local checkpoint can pair a small config with larger tensors. The tensors, not the config, then decide how much memory the load takes, and the load can exhaust it. The host-memory guard from #4243 sizes the MoE expert bank from the config, so it does not catch this, and #4244 bounds the config's own dimensions without looking at tensors. The impact is denial of service on the machine that loads the checkpoint.

### 1.2 Honest mismatch

A checkpoint that disagrees with its config without any intent was compiled and partly uploaded instead of being refused by name.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|---|---|---|
| An expected shape is wrong and a valid checkpoint is refused | High (model does not load) | Low for the checked set: the sweep refused none of 165. 187 directories were skipped and give no evidence |
| A new packing flag changes the declared shapes | High (valid checkpoints refused) | Depends on the rule in section 3.4 being followed |

## 2. Technical Review

### 2.1 Security

| Issue | Severity | Status |
|---|---|---|
| Tensor sizes from the header were widened to f32 without a comparison with the config | Denial of service on the loading machine | Fixed |
| The SSM model check (`load_host_weights`) skipped the host-memory guard | Low | Fixed |
| The Gemma 3n audio loader compared the shape after decoding | Low | Fixed |
| On the raw packed path, a float weight could let an unchecked companion reach the device before the load failed | Found during the work | Fixed: the upload refuses the float weight first |

### 2.2 Compatibility

A checkpoint whose tensors do not match its config now fails at load with the tensor name, its shape and the implied shape. The SSM model check, a developer tool, can also refuse a model that would fit as f16 (section 3.3).

## 3. Technical Decisions

### 3.1 Expected shapes come from the emitter's argument declarations

`graph_weight_shapes` reads the shapes the graphs declare for their weight arguments and pairs them with `weight_specs` by position (`gemma3n_graph_weight_shapes` for Gemma 3n). It works on a copy of the config with the packing flags cleared and the `OutIn` layout, so the shapes are the logical checkpoint shapes.

A per-family shape list was not added. It would repeat what the emitter already declares, would have to be extended for every new family, and could drift from the graph. With the declarations as the source, a new family is checked without any shape code.

### 3.2 One check in the upload, not in the config reader

The call is in `upload_weights_with_sink`, the only reader of language-model weights, after names are resolved. Checking in `Config::from_json` was rejected: Gemma 3n does not go through it, and its header readers can pick different files than the loader.

### 3.3 Reuse the host-memory guard for the SSM model check

`load_host_weights` keeps every weight as f32 in host memory. It now passes the total, including the second copy of a tied head, to the existing `refuse_unfittable_f32_bank` through a new reason, `F32BankReason::ModelCheck`, instead of adding a second guard. The shape check makes the config-derived total the size that gets allocated. The total counts projections as f32 even for an f16 graph, so the tool can refuse a model that would fit as f16.

### 3.4 Rule for future packing flags

A packing flag that changes what the graph declares for a weight must be cleared in `graph_weight_shapes`. Otherwise the expected shape is the packed form and not the logical one. This came up during the work: #4294 added `packed_ple` on main, and the branch had to clear it (`6108776ae`). The unit test `expected_shapes_are_logical_whatever_the_packing_decision` sets the existing flags, so a new flag should be added there too.

## 4. Implementation Details

All source paths are under `src/lib/mlxcel-xla/src/`.

### 4.1 Comparison rules (`checkpoint_shapes.rs`)

| Stored form | What is compared |
|---|---|
| Float tensor | The header shape, after the layout rewrites of `whole_graph_shape` for tensors read whole, equals the declared shape |
| Packed `U32` tensor | The spec is resolved through the shared `QuantPlan`, the last axis is unpacked with checked arithmetic, and the logical shape is compared |
| Companions of a packed tensor | `.scales` and `.biases` have the group shape. `.global_scale` has one value, or one per expert for a stacked bank |
| Fused tensor read in row, expert-row or element bands | The bands tile the axis from 0 without a gap or an overlap, with equal other axes, and the tensor has exactly the tiled shape |
| Per-expert tensors | `Shards::header_or_restack` returns the stacked dtype and shape without copying data, under the same expert-count, duplicate and equal-shape checks as the restack |
| Tensor named by several specs (tied head) | Checked against each |

### 4.2 Other changes

| File | Change |
|---|---|
| `emitter/model.rs`, `emitter/gemma3n_schema.rs` | `graph_weight_shapes` and its Gemma 3n source |
| `iree.rs` | Name resolution split into `language_shard_paths` and `resolve_checkpoint_names`; the check runs before the upload loop; a float weight on the raw packed path is refused; `load_host_weights` applies the guard |
| `checkpoint_shards.rs` | Header-only form of the per-expert stack |
| `gemma3n_audio_runtime.rs` | The logical shape and the companion shapes are compared before decoding |
| `iree_packed_experts.rs` | New `ModelCheck` reason and module comment |

`whole_graph_shape` and its test moved out of `iree.rs` unchanged.

The Gemma 3n audio tower has its own loader, so it does not go through the upload check. `decode_weight` computes the logical shape from the header, accepts the torch conv orientation as before, and refuses a mismatch before reading the data.

## 5. Verification

As recorded in the PR body.

- Header sweep of the local model store, 352 directories: 165 checked, 187 skipped, 0 refused. The skips are the config readers' or name resolvers' own refusals (mostly architectures this backend does not read), plus five directories (`molmo2-4b` and the 8B and 32B Qwen3-VL 4-bit conversions) whose `model.safetensors.index.json` names shard files that are not there: the conversion rewrote the shards and kept the source index. Their tensor files are complete; this backend already could not open them before this PR.
- On GB10 (OpenXLA CUDA), gpt-oss-20b mxfp4, Llama 4 Scout, DeepSeek-V2-Lite, LFM2-8B-A1B, Granite 4.0 H Tiny, Gemma 4 E2B and Gemma 3n E2B each answer that the capital of France is Paris. Granite also does through `mlxcel-server`.
- Before the last merge of main, Gemma 3n E2B loaded its audio tower and answered an audio prompt, and the SSM model check ran on mamba2-130m. Neither was repeated after that merge. The audio prompt was a test tone, so it shows loading, not quality.
- Llama 3.2 1B with `intermediate_size` halved in its config is refused: `checkpoint tensor model.layers.0.mlp.down_proj.weight has shape [2048, 8192] (stored [2048, 1024] as 4-bit U32), config.json implies [2048, 4096]`.
- The `mlxcel-xla` lib tests pass with and without the `iree` feature (897 and 836), and clippy is clean on both the crate and the root `cuda,xla-iree,test-utils` build.

No golden and no existing test expectation changed.

## 6. Learning Points

- A safetensors header states dtype and shape, so the size a tensor will widen to is known before any data is read.
- Taking expected values from the code that declares the graph avoids a second table, but the source then has to be asked for the logical form, not the one the current packing decision selected.

## 7. Follow-up Actions and Caveats

- The audio prompt and the SSM model check ran before the last merge of main and were not repeated.
- The sweep skipped 187 of 352 directories, so it says nothing about them.
- The model-check total can refuse a model that would fit as f16.
- No performance was measured.
- A new packing flag must be cleared in `graph_weight_shapes` (section 3.4).
- Comparing with available instead of total memory, a memory guard for dense models whose config and tensors agree, and the MLX backend's loaders are out of scope in #4272.

## 8. Change Summary

| Item | Value |
|---|---|
| Files changed | 14 (without this report) |
| Lines added | +1508 |
| Lines deleted | -181 |

| Hash | Type | Message |
|---|---|---|
| `f1ca48c10` | fix | check tensor shapes against config before widening |
| `5ec78af3b` | fix | refuse a float weight on the raw packed path |
| `9ab565efa` | test | build the packed-path fixture from the unpacked weight list |
| `6108776ae` | fix | take logical shapes for the packed per-layer table |
| `3b6a0d058`, `d61c6eab6` | merge | origin/main |
