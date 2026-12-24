# Technical Report: PR #4223 - Declarative dense family table and six new OpenXLA families

**Date**: 2026-12-22
**Status**: Complete, report recorded before merge (closes #4194, part of epic #4202)
**Languages**: Rust (shared spec crate, OpenXLA emitter and loader, MLX model files), MLIR goldens
**Risk Level**: Medium (eleven existing OpenXLA families move onto a new code path with byte-identical goldens; one MLX correctness fix for GLM-4 and one MLX behavior change for HunYuan's RoPE base)

## Executive Summary

Before this PR every dense OpenXLA family was an arm of `Config::from_json_str`, each repeating the same Llama defaults with a few overrides, and the backend-neutral facts about a family (norm kind, block layout, RoPE layout, tie default) were written separately in the OpenXLA emitter and in the MLX model files. The PR replaces those arms with a declarative table (`src/lib/mlxcel-xla/src/emitter/dense_family.rs`) whose rows read their backend-neutral facts from a new `mlxcel_model_spec::dense_family` module that the MLX models read as well.

Eleven families move onto the table with byte-identical goldens, six new families are added (mistral, ernie4_5, exaone4, hunyuan_v1_dense, olmo, glm4), and each new family decodes on a real checkpoint on GB10 with the same token ids as the MLX backend. Comparing the two backends found a residual bug in the MLX GLM-4 block, fixed in its own commit (`77c874ccb`).

## 1. Problem Statement

### 1.1 Background

Epic #4202 widens the OpenXLA backend to the dense families the MLX backend already serves. Most of them differ from Llama only in configuration: a bias switch, a fused projection, a different norm, a partial rotary width. Under the old structure each new family meant another match arm in `emitter/config.rs` copying Llama's defaults, and another place where a fact such as "GLM-4 rotates adjacent pairs" or "HunYuan's q/k bias default is on" had to agree with the MLX model by hand.

### 1.2 Existing Issues

- **Duplicated arms**: llama, minicpm, seed_oss, mimo, internlm3, exaone, granite, cohere, cohere2, stablelm and starcoder2 each had an arm in `Config::from_json_str` that restated the same settings.
- **Facts written twice**: the norm kind, RoPE layout, RoPE base rule, tie default and q/k norm defaults lived as literals in both backends, with nothing keeping them equal.
- **Stale refusals**: ERNIE 4.5 was refused for its interleaved RoPE (`rejects_ernie4_5_interleaved_rope`), and the unsupported-family message still cited #501 instead of listing what the emitter serves.
- **Missing families**: mistral (only as a #4220 special case), ernie4_5, exaone4, hunyuan_v1_dense, olmo and glm4 could not run under `MLXCEL_BACKEND=xla`.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A ported family emits a different graph | High | Low (all registered goldens reproduce byte-exact) |
| A shared fact drifts between backends again | Medium | Low once both read the spec crate |
| A config variant the emitter cannot reproduce is served silently | High | Medium without named refusals |

## 2. Technical Review

### 2.1 Security

The security pass (commit `a1ab05f15`) hardened the config readers against hostile or malformed `config.json` values. Each case is now refused by name at parse time instead of failing late or computing a wrong shape:

| Input | Before | After |
|-------|--------|-------|
| OLMo `d_model * mlp_ratio` overflow | unchecked multiply | `olmo_mlp_hidden_size` returns `None`, the config is refused |
| OLMo `d_model` not a positive multiple of `n_heads` | late shape failure | refused in `olmo_canonical_config` |
| OLMo `n_kv_heads != n_heads` | late failure | refused by name |
| OLMo `rope_traditional = true` | rotated differently from MLX | refused by name |
| `partial_rotary_factor` not finite or not positive, or giving an odd or zero rotated width | accepted | refused |
| HunYuan alpha on a head width of 2 or less, or a non-finite stretched base | division by zero or infinite base | `checked_ntk_alpha_rope_base` returns `None`; the MLX model fails the load |
| EXAONE-4 hybrid layout given only through `layer_types` | served as full attention | refused |

The named refusals added with the new rows cover the configurations whose graph the emitter does not reproduce: Mistral non-null `sliding_window`, ERNIE `use_bias`, EXAONE-4 `sliding_window_pattern`, and on OLMo `clip_qkv`, `rope = false`, `alibi`, non-sequential `block_type`, non-swiglu `activation_type`, non-default `layer_norm_type`, `layer_norm_with_affine`, `attention_layer_norm`, `multi_query_attention`, `include_bias` and `scale_logits`.

### 2.2 Performance

GLM-4 joins Molmo and OLMo in `Config::supports_f16_resident` (`emitter/config.rs`). Its checkpoint fuses `gate_up_proj`, and fused rows used to force f32 upload; under f16 precision they now upload f16, which roughly halves weight memory and per-step weight reads on glm-4-9b. No throughput numbers were measured for this PR.

### 2.3 Compatibility & Dependencies

- **Breaking changes**: none at the API level. Two MLX behavior changes:
  - GLM-4 (`src/models/glm4.rs`) now keeps the un-normed residual around the MLP. Output changes, from garbage to correct (section 3.3).
  - HunYuan (`src/models/hunyuan_v1_dense.rs`) applies the NTK-alpha stretch only for a `dynamic` `rope_scaling` block with a non-zero `alpha`. It used to apply `alpha` under any scaling type, and `alpha = 0` gave a RoPE base of 0. Stock HunYuan checkpoints declare `dynamic`, so their base is unchanged.
- **Stop tokens**: `mlxcel_model_spec::stop_tokens` gains rows for the six new families. The MLX `eos_token_ids()` of ERNIE, EXAONE-4, HunYuan, OLMo and GLM-4 return `canonical_stop_ids` for the same row, with the same ids as before.
- **New dependencies**: none.

### 2.4 Code Quality

- `Config::from_json_str` loses about 290 lines of per-family arms. The table (`dense_family.rs`), the family readers (`dense_family_readers.rs`) and their tests (`dense_family_tests.rs`, 19 tests) replace them.
- The spec module carries 6 tests and the stop-token table 9.
- `models::popular_dense_batched_decode_tests::glm4_block_keeps_the_unnormed_residual_around_the_mlp` pins the GLM-4 fix with a synthetic one-block check.

## 3. Technical Decisions

### 3.1 Split a family into backend-neutral facts and XLA-only switches

**Context:** Some facts about a family hold on every backend: GLM-4 rotates adjacent pairs, OLMo's LayerNorm has no weights, HunYuan stretches its base by alpha. Others only concern how the OpenXLA emitter builds the graph: the weight scheme, bias and fusion switches, the partial-rotary default.

| Option | Pros | Cons |
|--------|------|------|
| A: one table inside `mlxcel-xla` | single file | MLX keeps its own literals, drift continues |
| B: everything in the spec crate | one source | the spec crate would learn about XLA weight schemes and graph switches |
| **Chosen: facts in `mlxcel_model_spec::dense_family`, switches in the XLA row** | each fact has one owner, the spec crate stays backend-neutral | a row is read in two places |

**Rationale:** `DenseFamilyFacts` (`NormKind`, `BlockLayout`, `RopeLayout`, `RopeBase`, `QkNormFacts`, tie default) is what both backends must agree on, so it lives where both depend. A `DenseFamily` row holds a `&'static DenseFamilyFacts` plus the switches, and resolves to `DenseSettings` for one config. MLX code reads the same constants: `olmo.rs` takes its norm epsilon, `mlp_ratio` and `rope_theta` defaults and `olmo_mlp_hidden_size`; `ernie4_5.rs` and `glm4.rs` take their RoPE layout; `hunyuan_v1_dense.rs` takes `ntk_alpha_applies` and `checked_ntk_alpha_rope_base`; GLM-4's `attention_bias`, HunYuan's `use_qk_norm` and ERNIE's tie default also come from the module.

### 3.2 One NTK-alpha rule on both backends

**Context:** HunYuan computes its RoPE base as `theta * alpha^(d / (d - 2))`. The MLX model applied it whenever a `rope_scaling` block was present, with any type; the new OpenXLA row had to pick a rule.

**Decision:** `ntk_alpha_applies(scaling_type, alpha)` is true only for type `dynamic` with a non-zero `alpha`, and both backends call it. `rope_config::rope_base_from_json` is the XLA reader. The base is computed in f32, the precision the MLX model always used, so both backends rotate with the same value.

**Trade-off:** this changes MLX behavior for a non-stock config (a non-`dynamic` block carrying `alpha`, or `alpha = 0`). Keeping two rules would have made the XLA vs MLX comparison meaningless for those configs.

### 3.3 Fix the GLM-4 MLX block in a separate commit

**Context:** The first GLM-4 comparison disagreed. The MLX block replaced the residual with `post_attention_layernorm(h)` before the MLP, so the MLP output was added to the normed stream. transformers' `Glm4DecoderLayer`, mlx-lm's `glm4.py` and this repository's GLM-4V block all normalize only the MLP input. On glm-4-9b-0414-4bit the MLX backend decoded `isisisis...`.

**Decision:** keep `h` as the residual and feed `post_attention_layernorm(h)` to the MLP, in both `forward` and `forward_batched`. The fix is commit `77c874ccb`, separate from the table work, so it can be dropped or split into its own PR without touching the OpenXLA changes. After it, MLX and XLA are token-identical on that checkpoint.

### 3.4 Refuse by name rather than approximate

Where a config asks for something the emitted graph does not do (a sliding window on Mistral, biased ERNIE projections, OLMo's `clip_qkv`), the reader returns an error naming the field. Serving those configs with the plain graph would produce plausible but wrong text, which is harder to diagnose than a load error.

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
config.json -> Config::from_json_str -> match model_type { llama => ..., cohere => ..., ... }
src/models/<family>.rs -> own literals for the same facts

[After]
config.json -> dense_family::lookup(model_type) -> DenseFamily row
                 |-- canonicalize (OLMo hf_olmo names -> HF Llama names)
                 |-- shared switches + reader (family-only fields, refusals)
                 `-- facts: &mlxcel_model_spec::dense_family::<FAMILY>
             -> DenseSettings -> Config
src/models/<family>.rs -> mlxcel_model_spec::dense_family::<FAMILY> / helpers
```

The table has 15 rows covering 17 `model_type` values. The MoE arms are untouched (#4196 edits them). The `mistral` arm #4220 added is replaced by the table row, and its two tests pass unchanged. The unsupported-family message lists the table's labels.

### 4.2 Emitter and loader additions for the new rows

| Addition | Used by | Effect |
|----------|---------|--------|
| `qk_norm_after_rope` | hunyuan_v1_dense | per-head q/k RMSNorm applied after RoPE |
| `norm_weightless` | olmo | graph takes no norm argument and the loader reads no norm tensor |
| `WeightScheme::Olmo` | olmo | fused `att_proj` and `ff_proj` |
| `WeightScheme::Hunyuan` | hunyuan_v1_dense | HunYuan tensor names |
| `WeightScheme::Glm4` | glm4 | q/k/v bias, fused `gate_up_proj`, sandwich norms |
| `rope_config::rope_base_from_json` | hunyuan_v1_dense | NTK-alpha stretched base |
| `rope_interleaved_key` / `RopeLayout::Interleaved` | ernie4_5, glm4 | adjacent-pair rotation |

Six new golden directories (`src/lib/mlxcel-xla/assets/{mistral,ernie4_5,exaone4,hunyuan_v1_dense,olmo,glm4}/`) were frozen by `validation::tests::freeze_dense_family_goldens` under `MLXCEL_FREEZE_DENSE_FAMILIES=1`.

### 4.3 Changed test expectation

`emitter::config::tests::rejects_ernie4_5_interleaved_rope` asserted the refusal this PR removes. It is renamed `parses_ernie4_5_with_interleaved_rope` and asserts that the config parses with `rope_interleaved` set. No other existing expectation changed.

## 5. Learning Points

### 5.1 A second backend is a reference implementation

The GLM-4 MLX bug survived because nothing compared that model's output against an independent implementation. Writing the XLA graph from the transformers definition and comparing token ids with MLX exposed it on the first run. Token-id comparison across backends (`MLXCEL_PRINT_TOKEN_IDS=1`) is cheap and worth running whenever a family gains a second backend.

### 5.2 Struct-update rows keep a family to its differences

Rows are written as `DenseFamily { model_types: &["mistral"], facts: &spec::LLAMA_UNTIED, reader: Some(readers::mistral), ..LLAMA }`. A reviewer sees only what differs from Llama, and a new family whose differences fit the existing switches is one row plus a golden.

## 6. Further Learning

### Related PRs/Issues

- Issue #4194: the dense family descriptors this PR implements.
- Epic #4202: OpenXLA family coverage.
- PR #4220: added the `mistral` special case this table replaces, and the shared checkpoint-layout rules in the same spec crate.
- Issue #4196: edits the MoE arms this PR leaves alone.

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 40 |
| Lines added | +5389 (about 3,200 are MLIR goldens and their configs) |
| Lines deleted | -264 |
| Tests added | 19 table tests, 6 spec tests, 9 stop-token tests, 1 GLM-4 block test |

### Changes by Category

| Category | Summary |
|----------|---------|
| Architecture | dense family table, `mlxcel_model_spec::dense_family` |
| New families | mistral, ernie4_5, exaone4, hunyuan_v1_dense, olmo, glm4 on OpenXLA |
| Correctness | GLM-4 MLX MLP residual, shared NTK-alpha rule |
| Security | named refusals and overflow checks in the config readers |
| Performance | GLM-4 f16-resident under f16 precision |
| Documentation | mlxcel-xla README and `docs/architecture.md` describe the table |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `a0e6e328b` | feat | declarative dense family table and six new families |
| `77c874ccb` | fix | keep the un-normed residual around the GLM-4 MLP |
| `86937f44e` | refactor | read the remaining dense family defaults from the spec crate |
| `a1ab05f15` | fix | harden the dense family config readers and keep GLM-4 f16-resident |
| `ceca687c4` | update | document the dense family table and test two refusals |

## 8. Follow-up Actions

### Required

- [ ] ERNIE tokenizer: mlxcel tokenizes ernie-4.5-0.3b-pt's `tokenizer.json` with a `<0x20>` token per space and splits `<|begin_of_sentence|>` into pieces (the file has no Metaspace step and lists three added tokens). Both backends therefore see a malformed chat prompt and give the same poor text. With sentencepiece spaces written by hand, XLA answers correctly and stops on `</s>`. The defect is in the tokenizer, outside the emitter.
- [ ] gpu-lock leak: an `iree-compile` process left orphaned during the validation runs kept the gpu-lock held after its parent was gone. The validation tooling should make sure the compiler child dies with its parent or releases the lock.

### Future Improvements

- OLMo's parameter-free norms still multiply by a ones vector in the emitted graph. Removing the multiply would rewrite the frozen OLMo golden, so it was left for a change that refreezes it deliberately.

## Appendix

### A. Test Results

Goldens: no change under the existing `src/lib/mlxcel-xla/assets/` directories; `validation::tests::registered_fixtures_are_byte_exact` and `emit_all_reproduces_registered_goldens` pass.

Real checkpoints on GB10 (`MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, `--temp 0`), compared with MLX by token id:

| Checkpoint | XLA vs MLX ids | XLA serve |
|---|---|---|
| mistral-7b-instruct-v0.3-4bit | identical (187) | `The capital of France is Paris.`, `stop` |
| ernie-4.5-0.3b-pt-4bit | identical (64) with the chat template | `length` (base model, tokenizer defect above) |
| exaone-4.0-1.2b-4bit | identical for 86 tokens, then a different wording of the same reasoning | same answer, `stop` |
| hunyuan-1.8b-4bit | identical (77) | same answer, `stop` |
| olmo-1b-hf-4bit-mlx | identical (48) | `length` (base model) |
| glm-4-9b-0414-4bit | identical (8) after the MLX fix | same answer, `stop` |

The generate and serve runs were repeated on the tree merged with main through #4224 and gave the same answers; the id comparison is from the build before that merge.

`scripts/xla/validate_arch.sh --model models/<name> --device cuda --skip-structural --oracle <f32 local-task oracle>` passes both execution gates (token-exact single sequence against the HF-precision oracle, and serve reference-exact) on all six checkpoints. The structural gate (`cargo test -p mlxcel-xla --lib validation::tests`) ran separately on CPU and passes.

Unit and lint runs on the merged tree: `cargo test -p mlxcel-model-spec --profile test-fast`; `cargo test -p mlxcel-xla --lib -- validation::tests emitter::` (425 passed); `cargo clippy -p mlxcel-xla -p mlxcel-model-spec --lib --tests --profile test-fast -- -D warnings`. MLX model tests on GB10 (`--features cuda --profile test-fast -- --test-threads=1`) covering OLMo, GLM, the GLM-4, HunYuan and EXAONE-4 last-row-logits cases, the GLM-4 pipeline stage executor, the popular dense batched-decode tests, the EXAONE-4 mixed-cache case, `stop_tokens` and the HunYuan tensor-parallel test: 55 passed, 0 failed.
