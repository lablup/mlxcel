# Technical Report: PR #4126 - Honor `chat_template_type` and render DeepSeek V3.2 natively

**Date**: 2026-12-19
**Status**: Complete (closes #4123; real DeepSeek V3.2 4-bit checkpoint answers correctly)
**Languages**: Rust, Markdown
**Risk Level**: Medium (new prompt path for checkpoints that set `chat_template_type`; shared DSML tool-call parser and stream filter changed)

## Executive Summary

The mlx-community DeepSeek V3.2 checkpoint ships no Jinja chat template. Its `tokenizer_config.json` sets `"chat_template_type": "deepseek_v32"`, which mlx-lm resolves to a built-in Python template. mlxcel ignored the key, so the model received the bare prompt: "What is the capital of France?" produced unrelated XML text and "Hello" produced "Hello" sixteen times. mlxcel now reads the key, renders V3.2 with a native Rust port of mlx-lm's template, and parses the V3.2 DSML tool-call blocks into structured `tool_calls`. With the fix the same prompt reasons briefly and answers "The capital of France is Paris."

## 1. Problem

Found while checking a load test from PR #4116 and filed as #4123. Both the CLI (`generate`) and the server build prompts through `ChatTemplateProcessor::from_model_path`, which never looked at `chat_template_type`. A second gap appeared in review: once the template advertised tools, the model's `<｜DSML｜function_calls>` output still reached clients as raw text.

## 2. Technical Decisions

| Topic | Decision |
|---|---|
| Precedence | mlx-lm's rule (`tokenizer_utils.py:748-756`): a type in the tokenizer config replaces a shipped template; `--chat-template` / `--chat-template-file` still win; an unknown type warns and falls back |
| Allowlist | `NativeChatTemplate::from_type_name` is a fixed match on `deepseek_v32`; the value never selects a path or module |
| Renderer | `deepseek_v32_chat.rs` ports the Python template and reuses the V4 DSML helpers; golden strings generated from the reference match byte for byte, including thinking on and off and multi-call tool histories |
| Thinking default | On, as mlx-lm's `enable_thinking=has_thinking` |
| Tool calls | The existing DSML parser and streaming filter accept both block spellings (`tool_calls` for V4, `function_calls` for V3.2); each block ends only at its own close; the caps are shared; `deepseek_v32` maps to the DSML tool-call format |
| Rendering cost | The last-user index and the calling assistant are found once per render instead of per message, so long histories render in linear time |

## 3. Verification

- Real checkpoint (352 GB, release build): before, unrelated XML text; after, three lines of reasoning and "The capital of France is Paris." in 80 tokens.
- Reviewer ran the Python reference and confirmed all golden strings, plus four added multi-tool cases; BOS appears once (`add_bos_token: false`, no post-processor special tokens).
- Security checker: 3,000 hostile replies mixing both block spellings, split at every boundary, gave no panic and streamed output equal to the final parse; 2 MB inputs parsed in about 0.5 s with the filter buffer under 16 bytes.
- Orchestrator, on the branch merged with main: server chat, template, tool-call and route tests, the CLI `commands::generate` tests, clippy, fmt, `check_used_by.py` and `mlx_test_guard_coverage` pass. The three tool-call timing tests pass on an idle machine on both main (35 s) and the branch (34 s).

Not run: CUDA, Linux, the workspace-wide suite, a real tool-calling session against the 352 GB model.

## 4. Known Limits

- Special-token text inside message content is not escaped, the same as the mlx-lm reference and the existing V4 encoder. Escaping would need a cross-family decision.
- As in the reference, tool schemas are rendered only into a system or developer message; a request with `tools` and neither gets no schemas.
- The V4 block in the stream filter now ends only at its own close tag instead of at any tool-call exit marker. All V4 tests pass.
