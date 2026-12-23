# Technical Report: PR #3576 - Build a tokenizer from GPT-2 slow files (vocab.json + merges.txt)

**Date**: 2026-11-30
**Status**: PR open (closes #3569). CPU and CUDA verification on spark-102 (GB10); the Metal build was not run
**Languages**: Rust, Python
**Risk Level**: Low

## Executive Summary

`Nikity/lille-130m-instruct` ships `vocab.json`, `merges.txt` and `tokenizer_class: GPT2Tokenizer` but no `tokenizer.json`, and loading it failed with `No tokenizer found`. This PR adds a GPT-2 slow-file builder that follows transformers' `GPT2Tokenizer`, tried last in `load_tokenizer` and only for `GPT2Tokenizer` / `GPT2TokenizerFast`. Encoding matches transformers 5.24.1 on 28 of 28 fixture prompts and matches the `tokenizer.json` of `mlx-community/lille-130m-instruct-8bit`; decode matches on 56 of 56 checks. The Qwen2 path shares the new helpers and keeps its behavior and error messages.

## 1. Problem Statement

### 1.1 Cause

The `vocab.json + merges.txt` fallback in `src/tokenizer/mod.rs` was Qwen2-only. `is_qwen2_slow_tokenizer_dir` accepts only `Qwen2Tokenizer` / `Qwen2TokenizerFast`, and an existing test asserts that a `GPT2Tokenizer` directory is refused. That refusal is correct: `build_qwen2_bpe_tokenizer` applies NFC and the Qwen2 split regex, so GPT-2 text would tokenize differently. It also refuses any added token whose id is inside the base vocab, and Lille's five specials (ids 32763..32767) are already in `vocab.json` with those ids.

### 1.2 Impact

`docs/supported-models.md` told users to copy a `tokenizer.json` into the model directory by hand. On main, `MLXCEL_DEVICE=cpu mlxcel generate -m <view without tokenizer.json> -p Hello` printed `No tokenizer found in ...`.

## 2. Change Summary

| Area | Change |
|---|---|
| `src/tokenizer/mod.rs` | `is_gpt2_slow_tokenizer_dir` and `build_gpt2_bpe_tokenizer`; GPT-2 fallback at the end of `load_tokenizer`. |
| `src/tokenizer/mod.rs` (shared) | `build_slow_byte_level_bpe` (vocab/merges parsing, `validate_dense_vocab_ids`, BPE model), `register_slow_added_tokens` (sorted batched registration plus the declared-id check), `tokenizer_config_bool`. The Qwen2 builder uses them with `InVocabAddedTokens::Refuse`. |
| `tests/gpt2_slow_tokenizer_parity.rs` (new) | Parity against transformers ids, against the `tokenizer.json` build, and a check that specials still split without `added_tokens_decoder`. |
| `tests/fixtures/` | `generate_lille_tokenizer_fixture.py` and `lille_tokenizer/transformers_ids.json` (28 prompts). |
| `docs/supported-models.md` | The copy-a-`tokenizer.json` workaround is replaced by a description of the slow-file path. The `No tokenizer found` message names the accepted `tokenizer_class` values. |

5 files, +1833 / -63 lines (diff against the merge base).

## 3. Technical Decisions

### 3.1 Follow transformers' `GPT2Tokenizer`, not the Qwen2 builder

The builder matches what transformers 5.x constructs: byte-level BPE with no normalizer, a `ByteLevel(add_prefix_space, trim_offsets=true, use_regex=true)` pre-tokenizer and decoder, and a `ByteLevel(trim_offsets=false)` post-processor. When `add_bos_token` or `add_eos_token` is true it builds the `TemplateProcessing` from `update_post_processor` (`{bos:0 }$A:0{ eos:0}`, pair adds `{ bos:1} $B:1{ eos:1}`). `add_prefix_space`, `add_bos_token` and `add_eos_token` come from `tokenizer_config.json` and default to `false`. Lille sets `add_prefix_space: true`, which is why `Hello` is `ĠHello` (18435). A flag whose token is `null` is dropped with a warning, as transformers does; a declared BOS/EOS missing from the vocab is refused rather than given a new id.

### 3.2 Share helpers, split the in-vocab policy

Alternatives are copying the Qwen2 builder or loosening its check. The PR instead extracts shared helpers and passes an `InVocabAddedTokens` policy. Qwen2 keeps `Refuse`. GPT-2 uses `AcceptSameEntry`: an added token inside the base vocab is accepted only when `vocab.json` maps the same content to the same id, and is refused otherwise with a message naming the conflict.

### 3.3 Detection runs last and requires the class

The GPT-2 fallback is tried after every other format and after the model-type remote tokenizer fallback (moondream3), and only when `tokenizer_class` names GPT-2, so it does not claim a directory an existing loader handles. A directory with the file pair but no class is still refused.

### 3.4 Named specials registered from the vocab

Like `GPT2Tokenizer`, the path registers `bos_token`, `eos_token`, `unk_token` (each defaulting to `<|endoftext|>`), `pad_token` and `additional_special_tokens` as special tokens at their `vocab.json` ids when `added_tokens_decoder` did not already cover them. Without this, a checkpoint lacking `added_tokens_decoder` would BPE-split `<|endoftext|>` in text. Sources follow transformers 5.x: `tokenizer_config.json`, plus `special_tokens_map.json` (overriding it) only when the config has no `added_tokens_decoder`; a non-empty `extra_special_tokens` list replaces `additional_special_tokens`, and a dict contributes its values. A named token missing from `vocab.json` is skipped with a warning instead of getting an invented id.

### 3.5 Security review fix: template built from pieces

The security review found one MEDIUM issue, fixed in `2c2b3f97`. The BOS/EOS post-processor was built from a template string, so a `bos_token` or `eos_token` of `$A` or `$B` became a second sequence reference and silently duplicated every encode (with or without special tokens), and a token containing a space or `:` failed the load. The template is now built from structured `Piece` values, so token text is literal. `gpt2_slow_tokenizer_template_treats_bos_eos_text_literally` fails with the string template restored.

## 4. Results

### 4.1 Parity

- The issue's four reference encodings from transformers 5.24.1 match: `Hello` -> `[18435]`, `Hello, world!` -> `[18435, 11, 995, 0]`, `<|user|>Hi there<|assistant|>` -> `[32766, 15902, 612, 32765]`, `naïve café 123` -> `[12385, 26884, 303, 19945, 2634, 17031]`.
- The fixture (transformers 5.24.1 / tokenizers 0.23.3 `GPT2Tokenizer` on the slow files only) holds 28 prompts: unicode, emoji, CJK, Korean, NBSP / em space / zero-width space, whitespace runs, tabs, CRLF, newlines, specials embedded and spaced, empty and whitespace-only inputs. Ids match 28/28 without and with special tokens. Decode with and without `skip_special_tokens` matches 56/56.
- The same test compares the slow build with the `tokenizer.json` of `mlx-community/lille-130m-instruct-8bit` on all 28 prompts: ids and decoded strings match, and both report a 32768-entry vocab.
- With `added_tokens_decoder` removed from Lille's config, transformers and mlxcel still give the same 28 results.
- `MLXCEL_DEVICE=cpu mlxcel generate` on a view without `tokenizer.json` prints `Hello! How can I assist you today` for `Hello`. With `-t 0`, `What is the capital of France?` gives identical output on the slow-only view and on the original directory.

### 4.2 Tests

New unit tests: `load_tokenizer_builds_a_gpt2_slow_tokenizer`, `gpt2_slow_tokenizer_honors_prefix_space_bos_and_in_vocab_specials`, `gpt2_slow_tokenizer_refuses_conflicting_in_vocab_added_tokens`, `gpt2_slow_tokenizer_registers_named_specials_from_the_vocab`, `gpt2_slow_tokenizer_honors_add_eos_and_the_legacy_special_tokens_map`, `gpt2_slow_tokenizer_template_treats_bos_eos_text_literally`. Revert checks: disabling the fallback fails all new unit tests and both Lille parity tests; switching GPT-2 to `Refuse` fails both Lille parity tests; disabling `add_eos_token` or the named-special registration fails the matching tests.

Run on spark-102 (GB10, `--features cuda`): `--lib tokenizer::` (156 passed after the security fix), `--test gpt2_slow_tokenizer_parity` with `MLXCEL_REQUIRE_MODELS=1` (3 passed, not skipped), `--bin mlxcel` (363 passed), clippy `-D warnings`, fmt and the `scripts/ci` contract checks.

### 4.3 Review findings

- An independent review against the transformers 5.24.1 source found no CRITICAL/HIGH issues and four config cases Lille does not hit, fixed in `ac5d654f`: `add_eos_token` ignored, `special_tokens_map.json` precedence, `extra_special_tokens` not read, and `add_bos_token` with a `null` bos failing the load.
- The security and performance review found the MEDIUM above and nothing else. Crafted `vocab.json`, `merges.txt` and `added_tokens_decoder` inputs (u32::MAX or negative ids, sparse or duplicate ids, empty content, duplicate added content, malformed merge lines, non-object configs, non-string token values) return errors without panicking. Allocations are linear in file size.

## 5. Limits

- **Metal not run.** Tokenization is CPU-only and nothing here is Metal-specific, but the Metal build was not run on this host.
- **Specials match in user text.** Checkpoint-declared specials and in-vocab added tokens are matched in user text, as in transformers and the `tokenizer.json` path (LOW, unchanged).
- **Repeated config parse.** `tokenizer_config.json` is parsed about six times per load (LOW, unchanged).
- **Scope of parity.** Parity data covers Lille and a toy fixture for the config branches; other GPT-2 slow-file checkpoints were not tested.
- **A GPT-2 slow-file directory without `tokenizer_class` is still refused.**

## 6. Learning Points

- Do not build a processor template from interpolated strings when the token text comes from a checkpoint: `$A` and `$B` are template syntax. Build it from structured pieces.
- A shared builder needs an explicit policy parameter (`InVocabAddedTokens`) where two tokenizer families legitimately differ, so the existing family keeps its exact behavior and tests.
- Validate against the reference implementation on config branches the target checkpoint does not exercise; the review found four such gaps.

## Related Commits

| Hash | Type | Message |
|---|---|---|
| `60b99950` | fix | build a tokenizer from GPT-2 slow files |
| `47e7333f` | fix | register GPT-2 named specials held in vocab.json |
| `ac5d654f` | fix | match transformers for GPT-2 EOS and special-token sources |
| `2c2b3f97` | fix | build the GPT-2 BOS/EOS template from structured pieces |
