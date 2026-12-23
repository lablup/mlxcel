# Technical Report: PR #4262 - Load ERNIE-4.5 token ids from tokenizer.model

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4246, part of epic #4242)
**Languages**: Rust (tokenizer), Markdown (supported-models docs)
**Risk Level**: Medium (an affected directory changes tokenizer backend and loses structured outputs and `--lang-bias`; other classes keep their `tokenizer.json`)

## Executive Summary

An ERNIE-4.5 directory that holds a lossy `tokenizer.json` next to its `tokenizer.model` was tokenized wrongly on both the MLX and OpenXLA backends. It now loads its ids from `tokenizer.model` through the existing SentencePiece path, and they match its own slow `Ernie4_5_Tokenizer`.

The published `mlx-community/ERNIE-4.5-0.3B-PT-4bit` ships only `tokenizer.model` and was not affected. The copy in the issue is a local re-save that gained a `tokenizer.json`. No performance was measured.

## 1. Problem Statement

### 1.1 Background

`load_tokenizer` prefers a root `tokenizer.json`. The issue (#4246), found during #4202, reported that ERNIE-4.5 turned spaces into `<0x20>` byte-fallback tokens and split `<|begin_of_sentence|>` (id 100273) into ordinary pieces. The chat template opens every conversation with that token, so every prompt on an affected directory was off-distribution.

### 1.2 Root cause

The affected `tokenizer.json` comes from re-saving the checkpoint locally. The published 0.3B checkpoint has no such file.

| Property of the re-saved `tokenizer.json` | Effect |
|---|---|
| Never maps a space to `U+2581` | An inner space reaches BPE byte fallback |
| Lists 3 added tokens instead of 1019 | `<\|begin_of_sentence\|>` is not marked as added |
| 93,592 merges, against 182,926 in Baidu's own fast tokenizer | Words split differently |

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|---|---|---|
| Preferring `tokenizer.model` changes ids for another family | High (silent change of model input) | Low, the class list holds only `Ernie4_5_Tokenizer` |
| Sampling a padded logit row fails the whole SentencePiece decode | Medium (can blank the rest of a reply) | ERNIE-4.5 has 2120 such rows |

## 2. Technical Review

### 2.1 Compatibility

On an affected directory, which switches to the SentencePiece backend:

- Structured output requests now return HTTP 400.
- `mlxcel generate --lang-bias` returns an error.
- The server ignores the language bias with a warning.

Directories with only `tokenizer.model` already behaved this way. The loader logs when it ignores a `tokenizer.json`, and `docs/supported-models.md` records the limitation.

### 2.2 Performance

Not measured.

## 3. Technical Decisions

### 3.1 Load `tokenizer.model` for a listed class

| Option | Assessment |
|---|---|
| Patch the normalizer and added tokens of `tokenizer.json` in memory | Rejected: it still mismatches the slow tokenizer on 51 of 62 texts ("Hello" becomes `H` + `ello`), because merges are missing too |
| Prefer `tokenizer.model` for every directory that has both | Would change ids for other families |
| **Chosen: prefer it only for classes in `SP_CLASSES_PREFERRING_TOKENIZER_MODEL`** | The list holds only `Ernie4_5_Tokenizer`, whose slow tokenizer runs the SentencePiece model directly |

The existing SentencePiece path with `SpAddedVocab` does the rest. It already matches every `added_tokens_decoder` entry, including ids the vocabulary holds. A class should be added to the list only after its `tokenizer.json` has been compared with its slow tokenizer, since a listed class loses structured outputs and `--lang-bias`.

### 3.2 Skip ids with no vocabulary entry on decode

SentencePiece decode now drops an id that is neither an added token nor inside the vocabulary, as the `tokenizers` backend does. Before, one such id failed the whole decode.

### 3.3 One lookup per token length

ERNIE-4.5 has 1019 added tokens that all start with `<`. `SpAddedVocab` used to compare each of them at every `<`; it now does one `by_content` lookup per distinct token length, longest first. Matches are unchanged. The speed effect was not measured.

## 4. Implementation Details

| File | Change |
|---|---|
| `src/tokenizer/mod.rs` | `SP_CLASSES_PREFERRING_TOKENIZER_MODEL`, `prefers_sentencepiece_model`, `load_sentencepiece_tokenizer` (shared with the existing fallback), `read_tokenizer_class`; decode skips ids outside the vocabulary; `byte_fallback_ids` comment corrected (a lone byte decodes to U+FFFD, not a panic) |
| `src/tokenizer/sp_added_vocab.rs` | `lengths_by_first_byte` replaces the per-byte list of token indices |
| `src/tokenizer/sp_added_vocab_tests.rs` | New tests (section 5) |
| `docs/supported-models.md` | ERNIE 4.5 entry describes the behavior |

## 5. Verification

As recorded in the PR body.

**Before and after over every tokenizer directory under `~/models`** (303 directories, 62 texts, three encode modes): ids and decodes changed only on the re-saved 0.3B ERNIE directory. All 62 of its texts now equal the slow `Ernie4_5_Tokenizer`; 61 differed before. The slow tokenizer and Baidu's `ERNIE-4.5-21B-A3B-PT` fast `tokenizer.json` agree on all 62, so the reference does not rest on one implementation. The published 0.3B files match on 61; the last is the `<mask:7>` case in section 7.

**Tests:** a synthetic re-saved checkpoint that needs no download, a check that other classes and `tokenizer.json`-only directories are unaffected, pinned ids, round trips and partial-emoji decodes on both ERNIE checkpoints, ids outside the vocabulary, and overlapping added tokens. No existing expectation changed. `tokenizer::` passes on GB10 (201 passed, 5 ignored). Clippy passes on the root crate and on `mlxcel-xla` with `iree`.

**Real checkpoints:**

| Target | Result |
|---|---|
| 0.3B, `mlxcel generate`, MLX, "What is the capital of France?", greedy | "The capital of France is Paris, which is located in the northern part of the country." |
| 0.3B, same prompt, OpenXLA on CUDA | Same text up to "country", then ", in the Seine River valley." On MLX, "." and "," are an exact tie at that position (logprob -1.0 each) |
| 21B 4-bit, MLX | Answers correctly |
| 0.3B, `mlxcel serve` | Streams byte-fallback emoji whole |

## 6. Learning Points

- A converted `tokenizer.json` can differ from the SentencePiece model in its merges, not only in its normalizer and added tokens, so patching the visible differences is not enough.
- Check where an affected file came from before blaming the published checkpoint. Here it was a local re-save.
- When a slow tokenizer is the reference, a second independent implementation (Baidu's fast tokenizer) guards against a fault in the reference.

## 7. Follow-up Actions and Caveats

- `<mask:4>` to `<mask:7>` encode as text on the published 0.3B and 21B 4-bit checkpoints. Their configs declare them only through `sys_start_token`-style keys, not in `added_tokens_decoder`, and the chat template does not use them.
- A re-saved InternLM3 directory can hold the same kind of lossy `tokenizer.json` (61 of 62 texts differ from its slow tokenizer). It is left alone because this PR must not change ids for other families.

## 8. Change Summary

| Item | Value |
|---|---|
| Files changed | 4 (without this report) |
| Lines added | +261 |
| Lines deleted | -40 |

| Hash | Type | Message |
|---|---|---|
| `0ec744531` | fix | load ERNIE-4.5 ids from tokenizer.model |
| `7e28914bf` | fix | harden the SentencePiece path for ERNIE-4.5 |
| `58ec6ac08` | merge | origin/main |

The body of `0ec744531` says the published 0.3B repository ships the lossy `tokenizer.json`. That is incorrect; section 1.2 states the cause, and `7e28914bf` corrects the code comments and docs.
