# PR #4460 - Refuse checkpoints whose tensors disagree with config.json

**Date**: 2026-12-25
**Status**: Complete (closes #4451)
**Languages**: Rust, Markdown
**Risk Level**: Medium (new load errors in shared model blocks; the load dtype of some VLM checkpoints changes)

## Executive Summary

A checkpoint whose tensors did not match its `config.json` used to load. A projection of another width then aborted the process in the first forward, and an embedding table with too few rows printed garbage with exit code 0. Both are now load errors that name the tensor, the expected shape and the found one. The PR also makes the VLM loaders recognize `quantization_config`, and puts size limits on the stop-token and sampling-default readers.

## 1. Changes

| Item | Problem | Change |
|---|---|---|
| Shape checks | The layer loaders compared a module's tensors with each other, never with the config. | `check_shape` and the `from_weights_with_*` constructors in `src/lib/mlxcel-core/src/layers_shape_check.rs`, called by the model constructors. `src/models/projection_shapes.rs` covers the gated MLP. |
| VLM load dtype | The VLM loaders looked only at `quantization`, so a checkpoint that declares `quantization_config` was converted from bf16 to f16. | They use the text loader's `config_has_quantization_metadata`. A JSON `null` in either key counts as absent, for both loaders. |
| Unbounded reads | Stop-token and sampling-default readers read whole files of any size. | `read_sidecar` in `src/loading/sidecar.rs`: 16 MiB for config files, 256 MiB for `tokenizer.json`, one warning per refused file. |

Llama, Mistral, Qwen2, Qwen3, Gemma 3, Mixtral and the models, VLM text towers and pipeline stages that build on their blocks are covered. Arcee, Mllama and IQuestLoopCoder are covered in part. Families with their own attention and MLP code are not covered; the PR body lists examples.

## 2. Design decisions

- **Compare logical widths.** A packed plane is judged at the width it dequantizes to, so every bit width and group size passes.
- **Refuse only what cannot work.** Tables with extra rows, tied heads and heads with fewer rows than `vocab_size` still load. So does an MLP whose three projections agree on a width other than `intermediate_size`, because no forward reads that field; it gives a warning.
- **Check q/k/v before fusing.** After the concatenation a short plane cannot be told from its neighbor, and dense planes of different input widths abort inside the concatenation.
- **Gemma 3 has no default `vocab_size`.** Published multimodal configs omit it and the reference implementations disagree on the default, so an omitted size does not constrain the table.

## 3. Results

Apple M3 Ultra, Metal. Damaged copies of `qwen3-0.6b-4bit`:

| Damage | Before | After |
|---|---|---|
| one `up_proj` cut to 1536 rows | abort, exit 134 | load error, exit 1 |
| `embed_tokens` cut to 1000 rows | garbage, exit 0 | load error, exit 1 |

- The headers of 83 local checkpoints were scanned before the rules were settled. None is refused.
- Greedy replies of 48 tokens are identical before and after on seven checkpoints, two of them also with an image.
- `muse-glimmer-1.5-30b-int4` is the only local checkpoint whose load dtype changes. Teacher-forced trace:

| Trace | Top-1 disagreement | At decided positions | Perplexity |
|---|---|---|---|
| text, width 256 | 0 / 1024 | 0 / 409 | unchanged |
| text, width 1 | 0 / 512 | 0 / 279 | unchanged |
| behind an image | 14 / 256 | 0 / 154 | 8.4914 to 8.2480 |

## 4. Review findings fixed

- The first version refused every Idefics2 checkpoint, because its connector reuses the Llama MLP at other widths. The connector is now checked at its own widths.
- Pipeline-stage heads and a Mixtral router that does not match the expert stack were not checked.
- A bias present on only some of the fused q/k/v planes was dropped without a message. It is now refused.

## 5. Verification

The merge commit lists the tests of the merged tree. Not run: CUDA, ROCm, `make verify` as a whole, and real Mixtral, Mistral, Qwen2, Idefics2 or per-tensor FP8 checkpoints, which have synthetic tests only. The traces were taken before the review fixes, which do not change load dtypes.

## 6. Open follow-ups

- A tokenizer or an untied head larger than the embedding table can still produce ids past its end. Refusing that could reject checkpoints that work today.
- Norm weights of another length and integer-typed quantization scales still abort.
- `num_attention_heads: 0` and an absurd `num_hidden_layers` still panic.
- Reads in `src/tokenizer/mod.rs` are still unbounded, and a FIFO in place of a tokenizer file hangs `generate`.
- `src/imagegen/qwen3_text_encoder.rs` still looks only at `quantization`.
