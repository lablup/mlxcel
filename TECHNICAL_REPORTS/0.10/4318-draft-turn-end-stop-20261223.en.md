# Technical Report: PR #4318 - Stop full-model draft blocks at the target's stop tokens

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4301; also closes #4300, a test-only fix)
**Languages**: Rust (full-model drafter, tests)
**Risk Level**: Low (proposals after a stop were never emitted, so only draft length changes)

## Executive Summary

A full-model drafter kept proposing tokens past the end of the target's turn when only the target knew the turn-end token. `FullModelDrafter::draft_block` now also ends the block on the sampler's `stop_token_ids`. On real checkpoints the text is unchanged and up to 9 draft forwards per reply are saved. Speed was not measured.

## 1. Problem Statement

The drafter ended its block only on the draft model's `eos_token_ids()`. That override has no tokenizer, so it lacks a turn-end token that `read_eos_token_ids` resolves for the target: `<|im_end|>` for StableLM 2 and InternLM 2/3, `<|end_of_sentence|>` for ERNIE 4.5. An id declared only in a sidecar such as `generation_config.json` is missed the same way.

`Engine::verify_round` stops at the first position that finishes the row, so the output was correct. Up to `block_size - 1` draft forwards and as many verify positions were wasted, normally once per reply.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| Call `read_eos_token_ids` on the draft checkpoint | Rejected: needs a path in `mlxcel-core`, and the ids that end the row are the target's |
| **Chosen: read `sampler.stop_token_ids` in `draft_block`** | The CLI and the server already merge the target's stop ids there; no signature, loader or CLI change |

The stop token stays in the block, and an empty list keeps the old behavior. If the target rejects a proposed stop, the round ends at that position, so the later proposals would have been dropped anyway.

Other drafters are out of scope for #4301:

| Drafter | Waste past a stop | Why it is left alone |
|---|---|---|
| Prompt lookup | Verify positions only | No draft forward to save |
| DFlash | Verify positions only | One masked forward yields the whole block |
| MTP | Draft forwards and verify positions | Shorter blocks would affect the block-size controllers, batched rows and tests that expect `block_size - 1` proposals |

## 3. Implementation Details

| File | Change |
|---|---|
| `speculative/full_model_drafter.rs` | The loop condition also tests `sampler.stop_token_ids` |
| `speculative/full_model_drafter_tests.rs` | A stop only in the sampler ends the block; an empty list does not |
| `engine/speculative_full_model_tests.rs` | The stream equals plain decode when the target confirms or rejects a proposed stop |

The files are in `src/lib/mlxcel-core/src/`.

## 4. Verification

GB10, CUDA, temperature 0, each checkpoint drafting for itself. The "before" binary is main at `c5762edf1` plus PR #4299. The text is the same before, after, and in plain decode in every row.

| Checkpoint | Block size | Draft forwards before | After |
|---|---|---|---|
| `stablelm-2-1_6b-chat-4bit`, the issue's command | 8 | 40 | 38 |
| `stablelm-2-1_6b-chat-4bit` | 6 / 11 | 30 / 33 | 27 / 29 |
| `internlm2_5-7b-chat-4bit` | 6 / 11 | 24 / 33 | 23 / 24 |
| `internlm3-8b-instruct-4bit` | 6 / 11 | 24 / 33 | 24 / 25 |
| `ernie-4.5-21b-a3b-pt-4bit` | 6 / 11 | 24 / 25 | 24 / 25 |
| `ernie-4.5-0.3b-4bit` | 6 / 11 | 14 / 15 | 14 / 15 |

- The ERNIE counts do not change because these replies end on `</s>`, which is already ERNIE's own EOS. No ERNIE reply ending on `<|end_of_sentence|>` was observed.
- On `mlxcel serve` with StableLM 2, "Say hello." proposals drop from 36 to 33 with the same text. Two concurrent requests return the same text as before.
- The new drafter test returns 4 proposals instead of 2 without the fix. No existing assertion changed.

## 5. Caveats and Follow-ups

- **ERNIE 4.5 0.3B text differs with and without a drafter on some prompts.** This predates the change, and `MLXCEL_SDPA_DETERMINISTIC=1` does not remove it. For "Say hello.", output token 10 (counting from 0) is the first difference. Single-token decode has " friendly" 17.75 and " wonderful" 17.75; a 9-token verify block has " wonderful" 17.75 and " friendly" 17.625. The gap is one bf16 step, so this is a tie broken by block width, not a wrong acceptance decision.
- **Muse Glimmer 1.0 declares a video processor, contrary to our docs and comments.** The local `processor_config.json` is identical to the file in `meta-models/Muse-Glimmer-30B`. It has no `video_compression_ratio`, mlxcel defaults that to 4, and so the code accepts video on the original 1.0 checkpoint with the 1.5 pooling. Transformers' processor for this block uses 28-pixel cells without that pooling. This was read from code, not run, and is not fixed here.
