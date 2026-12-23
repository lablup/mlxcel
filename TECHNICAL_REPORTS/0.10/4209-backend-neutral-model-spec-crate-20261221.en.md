# Technical Report: PR #4209 - Add the backend-neutral mlxcel-model-spec crate

**Date**: 2026-12-21
**Status**: Complete (closes #4203, phase 1 of epic #4202; follow-up #4206)
**Languages**: Rust (new workspace crate, mlxcel-core, mlxcel-xla, root crate loaders), workflow and Makefile comments, docs
**Risk Level**: Low (moved code is re-exported at its old paths; the only behavior changes are two shard-name tightenings that no loadable checkpoint depends on)

## Executive Summary

The MLX path and the OpenXLA backend each kept their own copy of model facts that need no tensor runtime: the tolerant `config.json` readers, the LLaVA text-config defaults, the Falcon-H1 muP layout classifier, the MLX quantization mode names, and the rule for shard names in `model.safetensors.index.json`. This PR adds `src/lib/mlxcel-model-spec`, a leaf crate that depends on `serde_json` only, and moves those facts into it. `mlxcel-core`, the root crate and `mlxcel-xla` all depend on it, and every moved item stays reachable at its old path through `pub use`, so call sites did not change. It is the foundation that the later sub-issues of epic #4202 (stop tokens #4190, checkpoint layouts #4191, quantization mode #4193, dense descriptors #4194) build on, so that they move existing MLX knowledge into one place instead of writing XLA-only resolvers.

## 1. Problem

`mlxcel-xla` cannot depend on `mlxcel-core`: core carries the MLX `cxx` bridge, and the XLA crate must build and test without MLX C++. The only earlier exception was `falcon_h1_layout`, a shapes-only module in core that both sides read. Everything else drifted into duplicates:

- `mlxcel-xla/src/hf_json.rs` and `src/models/sanitize.rs` both parsed configs with Python's bare `Infinity`/`NaN` tokens, in different ways.
- `mlxcel-xla/src/llava_text_defaults.rs` held the HF `LlamaConfig` defaults that the MLX LLaVA loader also needed, so the root crate imported them from the XLA crate behind `xla-backend`.
- Three shard-name checks (core `validate_index_shards`, xla `index_shard_path`, SAM 3D `validate_headers`) each spelled the rule differently, and they did not agree on `.` or on nested names.

Epic #4202 is about to add stop-token, layout and quantization resolution for many XLA families. Without a shared home, each of those would become a second copy of logic the MLX models already have.

## 2. Change Summary

| Module in `mlxcel-model-spec` | Came from | Old path kept by |
|---|---|---|
| `falcon_h1_layout` | `mlxcel-core/src/falcon_h1_layout.rs` (moved unchanged) | `mlxcel_core::falcon_h1_layout` re-export |
| `config` | `parse_hf_config_json`, `parse_hf_config_json_tracked` from `mlxcel-xla/src/hf_json.rs`; `sanitize_config_json` from `src/models/sanitize.rs` | `mlxcel_xla::parse_hf_config_json`, `crate::models::sanitize_config_json` |
| `config_defaults` | `mlxcel-xla/src/llava_text_defaults.rs` | `mlxcel_xla::` re-exports; `src/loading/vlm_llava.rs` now imports from the spec crate directly |
| `quant` | `QuantMode`, `SUPPORTED_QUANTIZATION_MODES`, `validate_quantization_mode`, `infer_quantization_mode` from `mlxcel-core` `hardware.rs` and `layers.rs` | `mlxcel_core::hardware::QuantMode`, `mlxcel_core::layers::*` |
| `shard` | new `is_plain_shard_name` | called by core `validate_index_shards`, xla `index_shard_path`, SAM 3D `validate_headers` |

Unit tests moved with their code (19 unit and 3 doc tests in the new crate). The workspace now has six members, so the `--workspace` comments in `Cargo.toml`, the `Makefile`, `ci.yml`, `nightly-verify.yml` and `docs/installation.md` were updated, and `docs/architecture.md` gained a section on the crate. No CI job logic changed.

The second commit narrowed the public surface: `quote_non_finite_json` went back to `pub(crate)` because nothing outside the crate calls it, while `parse_hf_config_json_tracked` stays public for `mlxcel-xla` `emitter/config.rs` and `gemma3n_audio_config.rs`, and gained a direct test.

## 3. Technical Decisions

| Topic | Decision | Reason |
|---|---|---|
| Crate shape | A leaf with `serde_json` as its only dependency | `cargo test -p mlxcel-model-spec` runs in seconds without building MLX, and `mlxcel-xla` can read it without pulling in core. `cargo tree` confirms the single dependency. |
| Compatibility | `pub use` at every old path | Zero call-site churn in a 35-file move, and later sub-issues can migrate callers one at a time. |
| What stays in core | `QuantModeSupport`, `quant_mode_support`, the `_runnable` validators and anything touching `MlxArray` | Those depend on the GPU backend or the runtime. Only the name set and pure checks are backend-neutral. |
| Two JSON readers | Kept separate, documented in the `config` module rustdoc | `parse_hf_config_json` quotes `Infinity`/`NaN` into strings, only after strict parsing fails, and the tracked variant reports it so a reader can refuse. `sanitize_config_json` rewrites them to `1e38`/`0.0` before parsing, inside string literals too. Merging them would change the values one path reads for the same config and would fail `sanitize_config_json_replaces_non_standard_values`. |
| One shard rule | Exactly one `Component::Normal`, no NUL | This is the strictest of the three existing checks (the XLA one). Each caller keeps its own error message, so user-facing text did not change. |

Ruled out: a single merged JSON reader (changes MLX config values), moving `QuantModeSupport` (it needs backend detection), and having the root crate keep importing LLaVA defaults from `mlxcel-xla` (it tied an MLX loader to an optional backend crate).

## 4. Behavior Changes

Two checks became stricter. Neither affects a checkpoint that could load before:

- **Core `validate_index_shards` now rejects `.`.** The old check counted components and looked for `ParentDir`, and `.` is one `CurDir` component, so it passed and would have resolved to the model directory itself. No real index names its shard `.`.
- **SAM 3D `validate_headers` now rejects nested names.** It used to accept any all-Normal path such as `sub/model.safetensors`. The SAM 3D bundle loads weights through `load_weights_from_dir_index_filtered`, which already refused nested names in `validate_index_shards`, so such a checkpoint could never load.

## 5. Shard-Reader Audit

The PR body lists every non-test reader that turns `weight_map` values into paths. Core, SAM 3D and the XLA loader now share `is_plain_shard_name`. `rfdetr` and the pipeline-parallel partial loader have their own single-component checks, and the qwen4-exp readers use `resolve_contained` (all-Normal components plus canonicalized containment), so all of them keep the name inside the model directory. Three readers have no check (`cli/kv_fp8.rs` `read_checkpoint_kv_scales`, `qwen4_exp_ple_footprint.rs` `index_weight_bytes`, `ace_music/checkpoint.rs` `weight_files`), and three have weaker ones (`downloader/completeness.rs`, `webui/catalog_fs.rs`, which accept `.` and NUL, and `deepseek_v41_engram_table.rs`, which allows nested names). These six are filed as #4206 (`type:security`) and are intentionally not fixed here, to keep a pure refactor separate from a security change with its own review.

## 6. Verification

- `cargo test -p mlxcel-model-spec`: 19 unit and 3 doc tests pass.
- `cargo test -p mlxcel-xla --profile test-fast --lib`: 636 pass, MLIR goldens included, and `src/lib/mlxcel-xla/assets` is unchanged against main, so the emitter output did not move.
- mlxcel-core on CUDA (`--test-threads=1`): `weights::`, `hardware::` and `layers::` pass, except the known MLX CUDA `quantized_matmul` abort tracked as #4173.
- Root crate on CUDA with `xla-backend`: the sanitize, Falcon-H1, SAM 3D, LLaVA, Gemma3, Llama3, Kimi-Linear, config-field and embedding-loader modules pass, with the two #4173-class Kimi-Linear honest-pair tests skipped.
- Clippy with `-D warnings` across the spec crate, core, xla and the root crate; `cargo fmt --check` and rustdoc `-D warnings` are clean.
- Real checkpoints on GB10 (release `cuda,xla-iree`, `--max-tokens 64 --temp 0`): OpenXLA output matches the epic sweep logs exactly for `falcon-h1-tiny-90m-instruct-4bit`, `qwen3-0.6b-4bit` and `llava-interleave-qwen-0.5b-bf16` (text and image). The MLX path is coherent on the same checkpoints and on `llava-1.5-7b-4bit` with an image, which exercises the moved LLaVA defaults.

## 7. Known Limits and Follow-ups

- **#4206**: the six unchecked or weaker shard readers in Section 5 still need to be routed through `is_plain_shard_name`.
- **Epic #4202**: this PR only creates the home. Stop-token resolution (#4190), checkpoint layout resolution (#4191), quantization mode enforcement on XLA (#4193) and declarative dense descriptors (#4194) are the sub-issues that populate it, and they should add to this crate rather than to `mlxcel-xla`.
- **Platform coverage**: the local runs above were on GB10 CUDA. Metal and the CPU-only build rely on CI, as does the branch after its merge of current main.
- **`config_defaults` scope**: it still covers only the LLaVA `text_config` wrappers. Other families' implicit HF defaults remain where they were.
