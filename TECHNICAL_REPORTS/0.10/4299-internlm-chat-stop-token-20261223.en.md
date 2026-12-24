# PR #4299 - Stop InternLM2 and InternLM3 chat at `<|im_end|>`

**Date**: 2026-12-23

**Status**: Complete, report recorded before merge (closes #4293, part of epic #4242)

**Languages**: Rust (stop-token table, InternLM2 override, tests), Markdown (supported-models docs)

**Risk Level**: Low (only `internlm2` and `internlm3` stop sets change)

## Executive Summary

InternLM3 and InternLM2.5 chat checkpoints answered correctly and then printed `<|im_end|>` until the token limit. The shared stop table now gives both families `</s>` plus `<|im_end|>`, resolved through the checkpoint's own tokenizer. All real-checkpoint runs stop by themselves. No performance was measured.

## 1. Problem Statement

Both chat templates end every turn with `<|im_end|>` (128131 in InternLM3, 92542 in InternLM2.5). The base repositories declare it in `generation_config.json`, but the MLX conversions do not publish that file and their `config.json` declares only `eos_token_id: 2`. The family table listed `</s>` alone for `internlm3` and had no `internlm2` entry, and the InternLM2 MLX override returned a hard-coded `vec![2]`. The defect predates PR #4292.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| Add `<\|im_end\|>` for every family whose tokenizer has it | Rejected: changes unrelated families; an existing test pins the opposite for `llama` |
| Hard-code the ids | Rejected: the id differs between the two vocabularies |
| **Chosen: one `lookup_only` entry shared by both families** | Needs no `generation_config.json`, the same pattern as `ERNIE4_5` |

`canonical_stop_ids` still returns `[2]` for both families, so the MLX `eos_token_ids` overrides return what they did. The turn end arrives through `read_eos_token_ids`, which the MLX CLI, the server and the OpenXLA merge all read.

## 3. Implementation Details

| File | Change |
|---|---|
| `src/lib/mlxcel-model-spec/src/stop_tokens.rs` | `INTERNLM` entry for `internlm2` and `internlm3` |
| `src/models/internlm2.rs` | `eos_token_ids` reads the shared table |
| `src/backend/xla.rs` | Doc comment: lookup-only tokens come from the sidecar read |
| `stop_tokens_tests.rs` (spec crate and `src/loading`) | Both vocabularies, missing token, already declared id |
| `docs/supported-models.md` | InternLM turn end |

## 4. Verification

Greedy, `--max-tokens 120`, one-sentence question about the capital of France, CUDA on GB10, branch merged with main. No model file was changed.

| Checkpoint | Path | Tokens before | Tokens now |
|---|---|---|---|
| `internlm3-8b-instruct-4bit` | MLX CLI | 120 (limit) | 35 |
| `internlm3-8b-instruct-4bit` | MLX server | not run | 35, `finish_reason: "stop"` |
| `internlm3-8b-instruct-4bit` | OpenXLA CUDA CLI | 120 (limit) | 35 |
| `internlm3-8b-instruct-4bit` | OpenXLA CUDA server | not run | 35, `finish_reason: "stop"` |
| `internlm2_5-7b-chat-4bit` | MLX CLI | 120 (limit) | 7 |

The "before" counts are from the issue. The new resolution tests failed before the change. The `mlxcel-model-spec` tests, the `loading::stop_tokens` tests, clippy on the three affected crates and `cargo fmt --check` pass. No existing expectation changed.

`loading::` on CUDA, before merging main: 515 pass and 9 are ignored with one test skipped. `muse_glimmer_video_markers_expand_to_timestamped_pair_blocks` aborts with a CUDA illegal memory access when run alone, also in a test binary built from another branch without this change.

## 5. Caveats and Follow-ups

- Base InternLM checkpoints whose tokenizer lists `<|im_end|>` now stop on it too.
- A draft model stops proposing only on its own `eos_token_ids()`, so an InternLM draft can propose tokens past `<|im_end|>` in its last round. The target still stops correctly. This predates the change and applies to every family with a lookup-only turn end.
- The `muse_glimmer` video test abort is outside this change and is not yet explained.
