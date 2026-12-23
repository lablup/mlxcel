# Technical Report: PR #4333 - Hide Harmony reasoning in complete CLI replies

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4328)
**Languages**: Rust (CLI display)
**Risk Level**: Low (terminal display only; server content is unchanged)

## Executive Summary

`mlxcel generate` printed gpt-oss analysis text and raw Harmony markers before the answer, with or without `--show-reasoning`. It now prints only the answer by default, and the reasoning without markers when asked.

## 1. Problem Statement

The CLI tries the Muse channel renderer before the shared `StreamFilter`. The Muse gate accepted any text with `<|message|>` and `<|start|>assistant`. Every complete Harmony reply has both, because its final message opens a second turn. A truncated reply does not, so short smoke tests never showed the leak and it looked like a difference between backends.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| Remove the Muse renderer and use `StreamFilter` for both | Rejected: Muse output would lose the newline between shown reasoning and content |
| **Chosen: the Muse gate declines Harmony** | A reply whose first header holds `<|channel|>` goes to `StreamFilter`. A Muse header names a recipient, never a channel |

Only the first header is examined, so a Muse reply that quotes Harmony text is still rendered as Muse.

## 3. Implementation Details

| File | Change |
|---|---|
| `src/server/tool_calls/atem.rs` | `first_header_is_harmony` in the gate of `render_muse_channels_for_display` |
| `src/commands/generate.rs` | `render_reply_for_display` extracted so the display path can be tested |

## 4. Verification

GB10, temperature 0, "What is the capital of France?", with and without `--show-reasoning`.

- `gpt-oss-20b-mxfp4` on MLX CUDA and OpenXLA CUDA, on the branch with #4311 merged: answer only by default, reasoning then answer when shown, no raw marker in the four outputs.
- `muse-glimmer-30b-4bit` on MLX CUDA, before that merge: output keeps its newline.
- The new CLI test fails on the previous code. No existing expectation changed.

## 5. Caveats

- Shown Harmony reasoning runs straight into the answer with no newline, as `<think>` models already do.
- A reply that is only a tool call prints nothing by default, because `StreamFilter` hides commentary addressed to a tool.
