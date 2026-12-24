# Technical Report: PR #4292 - Load InternLM3 token ids from tokenizer.model

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4264, part of epic #4242)
**Languages**: Rust (tokenizer), Markdown (supported-models docs)
**Risk Level**: Medium (a re-saved InternLM3 directory changes tokenizer backend and loses structured outputs and `--lang-bias`)

## Executive Summary

A re-saved InternLM3 directory loaded a lossy `tokenizer.json` that the published checkpoint does not ship, so nearly every prompt got wrong ids and no BOS. `InternLM3Tokenizer` is now in both tokenizer class lists: `tokenizer.model` wins over `tokenizer.json`, and an absent `add_bos_token` means a BOS. An explicit `false` still wins.

This extends the class list from PR #4262 (ERNIE-4.5, issue #4246); see that report for the background. No performance was measured.

## 1. Problem Statement

### 1.1 Background

`load_tokenizer` prefers a root `tokenizer.json`. The published `mlx-community/internlm3-8b-instruct-4bit` and the base `internlm/internlm3-8b-instruct` ship none. The local copy has one, and its `tokenizer_config.json` carries `"backend": "custom"` and `"is_local": true`. How the file was made was not reproduced.

### 1.2 Root cause

| Change in the re-saved directory | Effect |
|---|---|
| `tokenizer.json` normalizer prepends `▁` but never replaces a space with it | Spaces split into byte and subword pieces |
| `tokenizer.json` lists 11 added tokens, only 9 of them among the 25 in `added_tokens_decoder` | Most added tokens are split |
| `tokenizer_config.json` lost `add_bos_token` (published value: true) | An absent key read as false for this class, so no BOS |

The third row also means that switching backend alone, or deleting only `tokenizer.json`, would have dropped the BOS. The constructor in `tokenization_internlm3.py` defaults `add_bos_token` to true.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|---|---|---|
| Preferring `tokenizer.model` changes ids for another family | High (silent change of model input) | Low, only listed classes are affected; the sweep found changes on InternLM3 alone |
| A re-saved directory loses a feature that needs `tokenizer.json` | Medium | Certain for structured outputs and `--lang-bias`, as on the published checkpoint |

## 2. Technical Review

### 2.1 Compatibility

A re-saved InternLM3 directory now uses the SentencePiece backend: structured output requests return HTTP 400, `mlxcel generate --lang-bias` returns an error, and the server ignores the bias with a warning. The published checkpoint, which has only `tokenizer.model`, already had these limits. A published-layout InternLM3 config that omits `add_bos_token` now gets a BOS too.

### 2.2 Performance

Not measured.

## 3. Technical Decisions

### 3.1 List InternLM3 instead of cleaning up the local copy

| Option | Assessment |
|---|---|
| Remove the stray `tokenizer.json` and restore the published `tokenizer_config.json` | Fixes only this machine's copies, with the same feature limits |
| **Chosen: add `InternLM3Tokenizer` to `SP_CLASSES_PREFERRING_TOKENIZER_MODEL`** | The slow tokenizer is confirmed correct, and a `tokenizer.json` for this slow-only class can only be a conversion, so every user with a re-saved copy is covered |

### 3.2 Default BOS on for the class

`InternLM3Tokenizer` is also in `SP_CLASSES_DEFAULTING_TO_BOS`, next to `Xing4_0Tokenizer`. An absent `add_bos_token` means a BOS; an explicit value wins.

### 3.3 Keep the ERNIE-4.5 0.3B files

The ERNIE class is already listed, so mlxcel ignores the stray files, and removing them would restore no feature. No model file was changed.

## 4. Implementation Details

| File | Change |
|---|---|
| `src/tokenizer/mod.rs` | `InternLM3Tokenizer` added to both class lists, with comments |
| `src/tokenizer/sp_added_vocab.rs` | Module comment names re-saved InternLM3 directories |
| `src/tokenizer/sp_added_vocab_tests.rs` | `ernie_like_checkpoint` generalized to `resaved_sp_checkpoint`; new fixture and real-checkpoint tests |
| `docs/supported-models.md` | InternLM entry no longer says the published checkpoint ships a `tokenizer.json`, and states which file mlxcel loads |

## 5. Verification

As recorded in the PR body.

**Comparison with the slow tokenizers**, id mismatches without / with special tokens:

| Directory | Texts | Before | After |
|---|---|---|---|
| `internlm3-8b-instruct-4bit` (one copy, two names) | 126 | 117 / 126 | 0 / 0 |
| `ernie-4.5-0.3b-pt-4bit` (two identical copies) | 2114 | 1102 / 2114 before #4262, 0 / 2114 on main | unchanged |

- The 126 texts cover 9 English, 16 leading, repeated or special spaces, 8 newlines, 8 CJK, 6 emoji, 7 code, 10 other Unicode, 4 numbers, every added token alone and as `a <token> b`, all added tokens joined, 4 broken or near-miss tokens, and 2 rendered chat templates.
- The references are the checkpoint's own class under transformers 4.57.6 and 5.12.1 on the published files, and SentencePiece run directly on `tokenizer.model`. All agree on ids.
- The issue's reported 61 of 62 mismatches cannot be re-run because those texts are not in the repository. The defect is confirmed: all 68 texts that are not about added tokens mismatch.

**Remaining differences:**

- ERNIE ids with special tokens: the slow class wraps every text as `<s><|begin_of_sentence|>...<|end_of_sentence|>`. mlxcel adds nothing, like Baidu's fast tokenizer and Baidu's README, which passes `add_special_tokens=False`. Closing a prompt with `<|end_of_sentence|>` would be wrong for generation.
- InternLM3 decode: 8 of 126 texts differ. The class drops the first leading space although its model adds none, so mlxcel is the side that round-trips.
- ERNIE decode: 24 of 2114 texts differ from transformers 5.12.1, all texts with special tokens, where the slow class inserts spaces. mlxcel round-trips them.
- Decode with special tokens skipped: transformers 4.57.6 agrees apart from that leading space. 5.12.1 keeps most added tokens (59 InternLM3 and 2020 ERNIE texts differ) although the checkpoints mark them `"special": true`; mlxcel follows the checkpoints.

**Other directories:** in all 19 other directories that hold both files, `tokenizer.json` is byte-identical to its source repository (`gemma-3n-e4b-bf16` compared through the LFS pointer hash of the gated `google/gemma-3n-E4B-it`), so no id comparison was needed. In a sweep of 392 local tokenizer directories, only InternLM3 changes ids or decodes.

**Tests:** the new fixture test covers `tokenizer.model` winning and BOS with the key absent, false and true. It and the new real-checkpoint pin test both fail with the two class-list entries removed. No existing expectation changed. 203 `tokenizer::` tests pass. With `MLXCEL_REQUIRE_PINNED_CHECKPOINTS=1`, 13 fail only because the Kimi K3 and Qwen4 tokenizers are not on this host. Both InternLM3 tests in `causal_prefill_greedy_parity` pass unchanged on CUDA.

**Real checkpoint:** `mlxcel generate` on CUDA answers "The capital of France is Paris." The OpenXLA path was not run; it uses the same `load_tokenizer`.

## 6. Learning Points

- A re-save can change `tokenizer_config.json` as well as `tokenizer.json`. A backend switch has to account for keys the re-save dropped, using the defaults of the tokenizer's constructor.
- A slow tokenizer is a reference to check, not ground truth: here mlxcel keeps a leading space on decode that the class drops.

## 7. Follow-up Actions and Caveats

- The stray local files remain. Removing or replacing any model file needs the user's explicit approval.
- A re-saved InternLM3 directory has no structured outputs or `--lang-bias`; adding them to the SentencePiece backend was out of scope.
- OpenXLA was not run for this change.

## 8. Change Summary

| Item | Value |
|---|---|
| Files changed | 4 (without this report) |
| Lines added | +121 |
| Lines deleted | -25 |

| Hash | Type | Message |
|---|---|---|
| `fe08c2157` | fix | load InternLM3 ids from tokenizer.model |
| `6034df4cc` | merge | origin/main |
