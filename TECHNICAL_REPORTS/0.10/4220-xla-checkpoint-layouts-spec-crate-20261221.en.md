# Technical Report: PR #4220 - Resolve OpenXLA checkpoint layouts through the shared spec crate

**Date**: 2026-12-21
**Status**: Complete, report recorded before merge (closes #4191, part of epic #4202)
**Languages**: Rust (shared spec crate, OpenXLA loader and emitter config, MLX model sanitize call sites)
**Risk Level**: Medium (every OpenXLA dense upload now reads through a new cross-shard index and a name-rewrite layer; the MLX call sites switch to the shared rules with unchanged results, and the `iree`-gated unit tests that cover the upload run in no CI job)

## Executive Summary

The OpenXLA loader hard-coded one tensor layout per model family, so it refused or mis-read stock mlx-community checkpoints that the MLX loader already accepted: Qwen3.5 under the mlx-vlm root, PLaMo 2 with MLX-orientation convolutions, the Hugging Face export of the Gemma 3n audio tower, LLaVA-NeXT on a Mistral text config, MoE checkpoints that store one tensor per expert, and checkpoints whose quantization companions sit in a different shard from their weight.

This PR moves those layout facts into the backend-neutral `mlxcel-model-spec` crate (`tensor_names`, `layout`, `expert_layout`, a `mistral` row in `config_defaults`) and has both the MLX sanitize code and the XLA loader read them. On the XLA side a new `Shards` index resolves any tensor by name in any shard and restacks per-expert tensors into the `[E, ...]` bank the graph takes; a new `CheckpointRoot` rewrites expected names to the root the checkpoint uses. All fourteen checkpoint and mode combinations in the PR's GB10 IREE CUDA table produce coherent text, the expected image description, or an exact audio transcript.

## 1. Problem Statement

### 1.1 Background

The GB10 sweep for epic #4202 (main `21e8d2a6f`) found four checkpoints that the OpenXLA emitter accepts but the IREE loader rejects at load:

| Checkpoint | Error |
|---|---|
| qwen3.5-0.8b-4bit | `checkpoint has no tensor model.language_model.layers.0.linear_attn.in_proj_qkv.weight` (shipped keys are `language_model.model.*`) |
| plamo-2-1b | conv1d shape `[4096, 4, 1]` where config implies `[4096, 1, 4]` |
| gemma-3n-e4b-bf16 (audio) | audio tower tensors missing (shipped keys are `model.audio_tower.*`) |
| llava-v1.6-mistral-7b-4bit | `text_config.model_type="mistral" has no known Hugging Face default` for `hidden_size` |

The MLX loader handled every one of these in its per-model `sanitize` functions. The XLA loader, written later, had its own expected-name list and a single assumed layout.

Two scope additions arrived as issue comments while the work was in progress:

- **Per-expert restacking** (06:46 comment, from #4189 / PR #4208). With the MoE compile error fixed, `mixtral-8x7b-instruct-v0.1-4bit` (`block_sparse_moe.experts.N.w1/w2/w3`) and `qwen1.5-moe-a2.7b-chat-4bit` (`mlp.experts.N.gate_proj/up_proj/down_proj`) reached the XLA loader and failed with "dense checkpoint is missing 96 / 72 graph weight(s)". The loader read only the stacked `switch_mlp` layout. Hand-restacked copies already generated coherent text, so only the loader was missing.
- **Cross-shard quantization companions** (08:14 comment, from #4195 / PR #4212). With YaRN supported, `olmo-3.1-32b-think-4bit` stopped in the IREE loader with `model.layers.37.mlp.up_proj.biases ... not found`: the `.biases` tensor sits in shard 3 while `.weight` and `.scales` are in shard 2. `upload_weights_with_sink` looked companions up only in the weight's own shard. `olmo3-32b-4bit` has the same layout.

### 1.2 Existing Issues

- **One layout per family on XLA**: name roots, conv orientation and expert storage were fixed assumptions in the XLA reader.
- **Duplicated knowledge**: the correct rules already existed in `src/models/qwen3_5.rs`, `src/loading/vlm_gemma.rs`, `src/models/plamo2.rs`, `src/models/switch_layers.rs` and `src/models/mixtral.rs`, tied to `MlxArray`, where XLA could not reuse them.
- **Shard locality**: a weight's `.scales` / `.biases` / `.global_scale` were read from the weight's own `SafeTensors` view.
- **Silent fallback** (found in review): the dtype probes behind the native head, `MLXCEL_XLA_QUANT=packed` and the packed expert-bank decision did not apply the resolved root, so on an mlx-vlm Qwen3.5 conversion every probe read as absent and the loader fell back to dequantize-at-load without saying so.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Stock checkpoints unusable on OpenXLA | High | High (all nine checkpoints in the issue failed) |
| MLX and XLA drift on what a checkpoint means | Medium | High (two copies of every rule) |
| A packed checkpoint silently loses its packed path | Medium | Medium (the dtype-probe bug) |

## 2. Technical Review

### 2.1 Security

Shard names still pass `is_plain_shard_name`, so a traversal entry in the index fails the load. `Shards` never builds a path from index or header content; it only indexes the paths it was given. The restack buffer size uses `checked_mul` and returns a named error on overflow. A tensor name stored in more than one shard is refused when read, naming both shards, for the stacked name and for each per-expert source. Restacked banks require one dtype and shape across every expert plus agreement with the config's expert count. The Gemma 3n conv permute runs only on the exact PyTorch form of the expected shape.

| Issue | Severity | Status |
|-------|----------|--------|
| Unchecked `len * sources.len()` in `tensor_or_restack` | Low | Fixed (`eac665783`) |
| Per-expert source stored in two shards read from the first without error | Low | Fixed (`eac665783`) |
| Gemma 3n conv2d orientation ambiguous when `H == W == I` (read as MLX) | Low | Open; no shipped audio conv has that shape |

### 2.2 Performance

No decode-path change. Load-time costs:

- A restacked bank is an owned copy held for one tensor at a time (about 235 MB for a Mixtral 4-bit `w1` bank). All shards stay mapped for the upload; those pages are clean and file-backed.
- Each `checkpoint_tensor_dtypes` probe (head, scales, packed experts) maps and parses every shard header again, and the Gemma 3n and Molmo2 resolvers parse them once more. Small next to the upload; sharing one `Shards` would remove it.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. Checkpoints that loaded before resolve to `CheckpointRoot::IDENTITY` and the direct (non-restack) path.
- **New Dependencies**: none (`memmap2` and `safetensors` were already used).
- **MLX path**: the sanitized weight maps for Qwen3.5, Gemma 3n, PLaMo 2, SwitchGLU and Mixtral are unchanged; existing tests stay as they were.

### 2.4 Code Quality

- **Tests**: 43 new `#[test]` functions across the spec crate, `checkpoint_root`, `checkpoint_shards_tests.rs`, `iree_checkpoint_tests.rs`, `gemma3n_audio_weights`, `qwen3_next_config`, `emitter::config`, `quant_plan_tests.rs` and the MLX `qwen3_5` sanitize.
- **One changed expectation**: `iree::whole_graph_shape_tests::mlx_depthwise_conv_takes_the_graph_layout_on_every_stem` listed `linear_attn.conv1d.weight` among tensors that keep the MLX `[C, K, 1]` shape. That tensor is now reshaped to the `[C, 1, K]` layout `delta_model.rs` declares, which is the behavior this issue changes, so the name moved to the reshaped list.
- **Technical debt**: decreased; each layout fact now has one definition.

## 3. Technical Decisions

### 3.1 Shared spec crate instead of an XLA-local resolver

**Context:** the issue body required "Do not add a resolver local to XLA", following the #4203 direction that backend-neutral model facts live in `mlxcel-model-spec`.

| Option | Pros | Cons |
|--------|------|------|
| XLA-only resolver | Smallest diff | A third copy of each rule; drifts from MLX |
| **Chosen: spec crate rules, both backends call them** | One rule per fact; MLX tests guard the XLA behavior | MLX call sites must be rewired with unchanged output |

**Rationale:** the MLX sanitize code is the tested reference for these layouts. Lifting its rules into pure functions over names and shapes (`resolve_root(family, has_tensor)`, `depthwise_conv_orientation(shape)`, `per_expert_sources(stacked, expected, has_tensor)`) makes them callable from a loader that has no `MlxArray`.

### 3.2 Resolve the root once, rewrite expected names

**Context:** the XLA loader starts from an expected-name list written in the Hugging Face form, and a missing tensor must still fail with its exact name.

| Option | Pros | Cons |
|--------|------|------|
| Canonicalize every checkpoint key (as MLX sanitize does) | Mirrors MLX | Error text names the canonical form, not the file's key |
| **Chosen: probe one tensor per layout, then rewrite each expected name to that root** | One probe per checkpoint; errors name the real checkpoint key | Needs a probe tensor per family |

`resolve_root` refuses a checkpoint where no layout matches (naming every probe tried) and one where two match (both roots present), rather than guessing. Qwen3.5 probes `model.embed_tokens.weight` under `model.language_model.*`, `language_model.model.*` and bare `model.*`; Gemma 3n probes the first audio subsample conv under `model.*` and bare.

### 3.3 Restack per-expert tensors at upload, not on disk

**Context:** the graph takes a stacked `[E, ...]` expert bank. Mixtral and Qwen1.5-MoE conversions store `experts.N.*`.

| Option | Pros | Cons |
|--------|------|------|
| Require users to run a restack script | No loader change | Every stock checkpoint needs a manual step |
| Change the graph to take per-expert inputs | No copy | Graph and kernels change; packed expert path diverges |
| **Chosen: `Shards::tensor_or_restack` builds the bank in memory at upload** | Stock checkpoints load; graph untouched | One owned copy per bank during upload |

Experts are gathered contiguously from 0 until the first gap, as mlx-lm and the MLX loader do, and the count is checked against the config. The same rule restacks `.scales`, `.biases` and `.global_scale`, so packed expert banks keep their packed path (qwen1.5-moe-a2.7b-chat-4bit was verified with the bank kept packed).

### 3.4 A name index over every shard

**Context:** olmo-3.1-32b-think-4bit stores a weight's `.biases` in a different shard.

**Chosen:** `Shards::new` parses each shard header once and records a name to shard map. Every read (weight, companion, per-expert source) goes through it, so shard locality no longer matters. A name stored twice is recorded rather than refused at index time, so only a tensor that is actually read fails on it.

### 3.5 Resolving the merge with #4216

**Context:** #4216 (per-tensor quantization plan and enforcement) landed on main while this branch was open. It rewrote the same upload path: `quant_load::dequantize_packed` resolved a per-tensor `QuantSpec` from one shard's `SafeTensors`, and `quant_plan::validate_checkpoint_quantization` checked headers using the name as written or `language_model.`-wrapped.

**Resolution (merge commit `01433a2ab`):** keep #4216's per-tensor resolution and route its lookups through this branch's resolved root and cross-shard index.

- `iree_quant_load.rs`: `dequantize_packed`, `resolve` and `global_scales` take `&Shards` and the config's expert count instead of `&SafeTensors`. `.scales`, `.biases` and `.global_scale` resolve from any shard and restack from per-expert tensors like the weight. `packed_parts_match_top_level` reads the same shard set as the dtype probes (`checkpoint_shard_paths`) and resolves names through the checkpoint root, the `language_model.` prefix and per-expert restacking.
- `emitter/quant_plan.rs`: new `header_tensor` (direct, or a synthesized `[E, ...]` entry from per-expert headers, refusing mismatched experts) and `header_checkpoint_tensor` (root rewrite, then as written and `language_model.`-wrapped). `validate_checkpoint_quantization` and `resolve_header_tensor` use them, so a root-wrapped or per-expert checkpoint is checked at config time instead of skipped.
- `gemma3n_audio_runtime.rs`: keeps the branch's optional quantization and resolved audio root, adapted to `QuantConfig` no longer being `Copy`.
- A branch fixture that built `QuantConfig` by struct literal now uses `QuantConfig::affine`; a new unit test covers per-expert restacking in header resolution.

**Trade-off:** the config-time check and the upload now share the name rule but not the code that applies it (header map versus `Shards`). The two are kept aligned by the same spec-crate functions and by tests on both sides.

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
XLA expected names (HF form) -> shard of weight -> .weight, .scales, .biases from that shard

[After]
mlxcel-model-spec: tensor_names / layout / expert_layout / config_defaults
        |                                      |
MLX sanitize (qwen3_5, vlm_gemma,      XLA: CheckpointRoot::resolve (once)
plamo2, switch_layers, mixtral)              -> rewrite expected name
                                             -> Shards (all shards indexed)
                                             -> tensor or restack [E, ...]
                                             -> companions by name, any shard
```

### 4.2 Key Code Changes

- `src/lib/mlxcel-model-spec/src/tensor_names.rs`: `NameLayout`, `RootRule`, `TensorFamily::{Qwen35Text, Gemma3n}`, `resolve_root`, `translate`.
- `src/lib/mlxcel-model-spec/src/layout.rs`: `depthwise_conv_orientation`, `is_depthwise_conv_shape`, `is_raw_conv1d_layout`, torch-to-MLX conv1d / conv2d axes.
- `src/lib/mlxcel-model-spec/src/expert_layout.rs`: stacked-name parsing, Mixtral `w1/w3/w2` aliases, `per_expert_sources`.
- `src/lib/mlxcel-xla/src/checkpoint_root.rs`, `checkpoint_shards.rs`: the root rewrite and the cross-shard index with restacking.
- `src/lib/mlxcel-xla/src/iree.rs`: dense upload through `Shards`; `checkpoint_tensor_dtype(s)` rewrite names with the resolved root (`712389932`); the whole-graph reshape accepts an MLX-orientation conv.
- `src/lib/mlxcel-xla/src/emitter/recurrent_checkpoint.rs`: conv checks accept either orientation; `adopt_delta_norm_layout` turns off the `1 + w` norm convention when every gated-delta conv is already in MLX layout, because an mlx conversion has already folded the `+1` into the norm weights.
- `src/lib/mlxcel-xla/src/emitter/config.rs`: `model_type = "mistral"` maps to the Llama attention graph; a set `sliding_window` is refused by name.

## 5. Learning Points

### 5.1 Layout facts as pure functions over names and shapes

A layout rule that takes `has_tensor: &dyn Fn(&str) -> bool` or a `&[usize]` shape runs equally over an `MlxArray` map, a safetensors header map or a `Shards` index. This is what lets the config-time header check, the dtype probes and the upload apply the same rule without sharing a data structure.

### 5.2 Refuse ambiguity instead of guessing

Both-roots checkpoints, duplicated tensor names across shards, non-contiguous expert indices and mismatched expert shapes all fail with a message naming the tensors involved. A loader that picks one silently can load the wrong weights with no visible error.

## 6. Further Learning

### Related PRs/Issues
- Issue #4191: the issue this PR closes, with both scope-addition comments.
- Epic #4202: OpenXLA checkpoint coverage.
- PR #4209 / issue #4203: the `mlxcel-model-spec` crate this builds on.
- PR #4208 / issue #4189: MoE f16 compile fix that exposed the per-expert layout.
- PR #4212 / issue #4195: YaRN, needed by the Olmo checkpoints, which exposed cross-shard companions.
- PR #4216 / issue #4193: per-tensor quantization plan, merged into this branch in `01433a2ab`.

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 29 |
| Lines added | +2552 |
| Lines deleted | -325 |
| Tests added | 43 |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Spec crate | 4 modules | `tensor_names`, `layout`, `expert_layout`, `config_defaults` Mistral row |
| XLA loader | 2 new modules, 8 changed | cross-shard index, root rewrite, conv orientation, Gemma 3n audio root, quant companions |
| MLX call sites | 5 | switch to shared rules, unchanged results |
| Documentation | 2 | `src/lib/mlxcel-xla/README.md` "Checkpoint layouts", `docs/architecture.md` |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `c7352b4f1` | fix | resolve checkpoint layouts through the shared spec crate |
| `c4a25d5a6` | merge | origin/main (brings in #4212 YaRN for the Olmo checkpoints) |
| `712389932` | fix | resolve the checkpoint root in the tensor dtype probes |
| `eac665783` | fix | harden restacking and fill checkpoint layout test gaps |
| `01433a2ab` | merge | origin/main (brings in #4216 and #4217; conflicts resolved as in 3.5) |

## 8. Follow-up Actions

### Required
- [ ] Known CI gap: no CI job runs the `iree`-gated `mlxcel-xla` unit tests. `checkpoint_shards` and the `iree` module (including `iree_checkpoint_tests.rs` and `whole_graph_shape_tests`) are `#[cfg(feature = "iree")]`. `xla-compile` runs `cargo check` / `cargo clippy --features cuda,xla-iree --all-targets` on the root `mlxcel` package only, so `mlxcel-xla` is compiled as a plain dependency and its `#[cfg(test)]` modules are never built; nightly-verify runs `mlxcel-xla` tests at default features, where `iree` is off. The stale `whole_graph_shape` expectation above was found only by a hand run. In this PR those tests were built with the IREE link recipe and run by hand with `--test-threads=1` (696 passed).

### Future Improvements
- Share one `Shards` between the dtype probes and the upload to stop re-parsing headers.
- Expose the XLA expected-name list to the MLX loader as an optional precheck (named as a follow-up in the issue).
- Remove the redundant `depthwise_conv_orientation == Mlx` re-check inside the `[c, k, 1]` arm of `whole_graph_shape` (cosmetic).

## Appendix

### A. Test Results

GB10, IREE CUDA, release build, greedy, prompt `Explain in two sentences why the sky is blue.` unless noted.

| Checkpoint | Mode | Result |
|---|---|---|
| plamo-2-1b | generate, serve | coherent |
| qwen3.5-0.8b-4bit | generate, serve | coherent (reasoning); also coherent with `MLXCEL_XLA_QUANT=packed`, no dequantize fallback |
| gemma-3n-e4b-bf16 | generate text; generate and serve audio | coherent; exact transcript of `speech.flac` |
| llava-v1.6-mistral-7b-4bit, llava-next-mistral-7b-4bit | generate and serve, text and image | coherent; correct shape description |
| mixtral-8x7b-instruct-v0.1-4bit | generate, serve | coherent |
| qwen1.5-moe-a2.7b-chat-4bit | generate, serve | coherent, expert bank kept packed |
| olmo-3.1-32b-think-4bit, olmo3-32b-4bit | generate, serve | coherent (reasoning) |

Local checks: `cargo test -p mlxcel-model-spec`; `mlxcel-xla` `iree` lib tests (696 passed, by hand); `mlxcel-xla` release lib tests for the touched modules (191 passed); scoped MLX lib tests (`qwen3_5`, `switch_layers`, `plamo2`, `mixtral`, `llava`, `gemma3n`, `sanitize_gemma`); clippy `-D warnings` with and without `iree`; `cargo fmt --check`. After the #4216 merge: fmt, license headers, clippy, the `mlxcel-model-spec` and `mlxcel-xla` lib suites, and the IREE `checkpoint_layout_tests` and `whole_graph_shape_tests`.
