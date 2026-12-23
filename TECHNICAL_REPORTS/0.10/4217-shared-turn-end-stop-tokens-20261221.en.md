# Technical Report: PR #4217 - Resolve chat turn-end stop tokens from a shared table

**Date**: 2026-12-21
**Status**: Complete (closes #4190, part of epic #4202; builds on the spec crate from #4209)
**Languages**: Rust (mlxcel-model-spec, root crate loaders, 27 MLX model overrides, mlxcel-xla emitter)
**Risk Level**: Low (stop sets only grow; the MLX override ids are pinned by a table-driven test; the MiniCPM change narrows scalar detection to `model_type = "minicpm"`)

## Executive Summary

Several chat checkpoints declare only `<eos>` or `<|endoftext|>` in their sidecars while their chat template ends a turn with `<end_of_turn>` or `<|im_end|>`. The MLX path knew the turn-end ids through per-model `eos_token_ids` overrides, which the OpenXLA backend cannot reach, so XLA generation ran past the turn end until the token cap. This PR moves those ids into a per-family table in `mlxcel_model_spec::stop_tokens`, resolves the token strings through the checkpoint's tokenizer inside `loading::read_eos_token_ids`, and has the migrated MLX overrides read the same table. XLA and MLX now stop on the same set, StableLM and Falcon-Mamba gain `<|im_end|>` on both paths, and a MiniCPM llama-format checkpoint that decoded `>` forever on XLA now produces coherent text.

## 1. Problem

The GB10 OpenXLA sweep found three checkpoints that answered correctly and then kept generating: gemma-3-1b-it-4bit (`<end_of_turn>` repeated), stablelm-2-1_6b-chat-4bit and falcon-mamba-7b-4bit-instruct (both ran past `<|im_end|>`). In all three, `config.json` `eos_token_id` omits the turn-end token, `tokenizer_config.json` `eos_token` names the end-of-text token, and there is no `generation_config.json`.

`xla_stop_token_ids` already merged the sidecar ids through `loading::merged_eos_token_ids` over `read_eos_token_ids`. The missing ids lived in `fn eos_token_ids` overrides on MLX model structs (`gemma3.rs` returned `vec![0, 1, 106]`), so Gemma 3 overran only on XLA. StableLM and Mamba take their ids from `config.json` alone, so the PR's MLX baseline confirmed that they overran on MLX too: StableLM printed `<|im_end|>` and continued to the 64-token cap, Falcon-Mamba printed it and stopped later on `<|end_of_text|>`.

Two further XLA defects from the same sweep were in scope for diagnosis: minicpm-2b-sft-4bit-llama-format-mlx emitted 64 `>` tokens, and phi-3-mini-4k emitted one corrupt token.

## 2. Change Summary

- `src/lib/mlxcel-model-spec/src/stop_tokens.rs` (new): `StopToken` is either `Token { text, canonical_id }` or `LegacyId(id)`. `family_stop_tokens(model_type)` maps the families the emitter accepts to their entries, in the order the MLX override reported them. `resolve_stop_ids(declared, model_type, lookup)` returns the declared ids followed by each family token the tokenizer lookup resolves, deduplicated; it never applies a `LegacyId`. `canonical_stop_ids(model_type)` returns the reference-vocabulary ids for callers with no tokenizer.
- `src/loading/stop_tokens.rs` (new): `with_family_stop_ids` reads `config.json` through `sanitize_config_json`, picks the top-level `model_type` or, when that has no entries, `text_config.model_type`, builds a content-to-id map from `added_tokens_decoder` and, only when that misses a family token, from `tokenizer.json` `added_tokens`, then calls `resolve_stop_ids`.
- `src/loading/mod.rs`: `read_eos_token_ids` ends with `with_family_stop_ids`. `tokenizer_json_added_tokens` is split out of `tokenizer_json_eos_token_ids` so both readers share one `added_tokens` parser.
- 27 MLX model files (`gemma*.rs`, `qwen*.rs`, `phi3.rs`, `olmo*.rs`, `smollm3.rs`, `exaone.rs`, and others): the hardcoded `vec![...]` in `eos_token_ids` becomes `canonical_stop_ids("<family>")`.
- `src/lib/mlxcel-xla/src/emitter/config.rs`: MiniCPM scalars (`scale_emb`, `scale_depth`, `dim_model_base`) apply only when `model_type == "minicpm"`. The `minicpm` fixture's `config.json` now says `model_type = "minicpm"`; its goldens are byte-identical.
- `src/backend/xla.rs`: doc comment only; `xla_stop_token_ids` already went through `read_eos_token_ids`.
- Tests: `stop_tokens_tests.rs` in the spec crate (canonical ids equal the former overrides, Gemma 3 and ChatML vocabularies, vocabulary-specific resolution, skipped legacy ids, ordering) and in `loading` (Gemma 3, NaN in `config.json`, a wrapper using `text_config`, StableLM, Falcon-Mamba, unresolvable families).

## 3. Technical Decisions

**Token strings, not ids, are the source of truth.** An id is meaningful only within one vocabulary. StableLM 2 and Falcon-Mamba instruct both use `<|im_end|>`, at ids 100278 and 10. Keying the table by string and resolving it through the checkpoint's tokenizer means a checkpoint with a shifted or extended vocabulary never inherits a stop id that belongs to a different token. The alternative of moving the MLX id lists as they are would have given XLA exactly the vocabulary-specific ids the issue warned against.

**A canonical id per token, for the MLX overrides only.** `LanguageModel::eos_token_ids` runs without a tokenizer, so it cannot resolve strings. Rather than change that trait, each `Token` carries the id it has in the family's reference vocabulary, and `canonical_stop_ids` returns exactly what the override hardcoded before. `canonical_ids_match_the_former_mlx_overrides` pins all 27. On MLX, the CLI and server already merge the override with `read_eos_token_ids`, so a checkpoint whose vocabulary differs from the reference now also gets the tokenizer-resolved id; the merge only adds.

**`LegacyId` keeps three ids that nothing backs.** SmolLM3 and MiMo report id 2, which is `#` in their vocabularies, and ExaOne reports id 0, which is `[PAD]`. Removing them would change MLX behavior in a PR about stop resolution, and applying them on XLA would make XLA stop on a literal `#`. They stay MLX-only, documented as a follow-up.

**`lookup_only` for ChatML families whose ids disagree.** `canonical_id: None` means the entry is applied only through a tokenizer. That is how StableLM and Falcon-Mamba reach MLX: their overrides are config-derived and unchanged, and `<|im_end|>` arrives through `read_eos_token_ids`.

**Only added tokens are consulted.** Turn-end tokens are special tokens, so the lookup reads `added_tokens_decoder` and `tokenizer.json` `added_tokens` and skips the vocabulary. `tokenizer.json` is read only when the decoder leaves a family string unresolved, and only for a family with table entries, so most loads pay one extra small `config.json` and `tokenizer_config.json` read.

**MiniCPM scalars by `model_type`, not by field presence.** The llama-format MiniCPM conversions are `LlamaForCausalLM` with the scalars already folded into the weights; the fields are leftovers that Transformers' Llama and the MLX Llama ignore. Detecting by presence applied the scalars a second time and broke the hidden state. Gating on `model_type = "minicpm"` matches the reference implementations. The cost is that a hypothetical `model_type = "llama"` checkpoint with unfolded scalars would now be treated as plain Llama, which is also how Transformers treats it.

## 4. Behavior Changes

- XLA generate and serve stop at `<end_of_turn>` on Gemma 3 and at `<|im_end|>` on StableLM and Falcon-Mamba, with `finish_reason: stop`.
- MLX gains `<|im_end|>` for StableLM and Falcon-Mamba; migrated families keep the same override ids.
- XLA stop sets for migrated families now include every resolvable entry, for example Gemma 3's `<pad>`, which MLX already stopped on.
- The XLA emitter no longer applies MiniCPM scalars to `model_type = "llama"` configs. The renamed test `minicpm_config_detects_scalars` asserts both cases.

## 5. Verification

- `cargo test -p mlxcel-model-spec`, `loading::` (511 pass), `backend::xla`, `tokenizer::`, `mlxcel-xla` `validation::tests` and `emitter::tests::minicpm_config_detects_scalars`.
- GB10 XLA generate and serve plus MLX generate stop at the turn end: gemma-3-1b-it-4bit (43 tokens), stablelm-2-1_6b-chat-4bit (54), falcon-mamba-7b-4bit-instruct (XLA 63, MLX 55).
- minicpm on XLA matches MLX text, and `scripts/xla/validate_arch.sh --device cuda` passes both gates.

## 6. Known Limits and Follow-ups

- Only families the OpenXLA emitter accepts were migrated. The PR body lists roughly a hundred MLX overrides in other families that still hardcode ids; they should move into the table when the emitter accepts them.
- The `LegacyId` entries (SmolLM3, MiMo, ExaOne) are probably wrong on MLX: id 2 is `#` and id 0 is `[PAD]` in those vocabularies. Nothing here verifies what those checkpoints should stop on.
- phi-3-mini-4k's corrupt token (`Earth'seload`) reproduces on MLX, so it is not an XLA emitter defect and not shared with MiniCPM. It is recorded, not fixed.
- `loading::vlm::muse_glimmer::tests::muse_glimmer_video_markers_expand_to_timestamped_pair_blocks` aborts with a CUDA illegal memory access when run alone on GB10; it is unrelated to stop ids and remains open.
- When `tokenizer.json` is read, the whole file is loaded into memory even though only `added_tokens` is deserialized. This happens once per load and only on a decoder miss.
