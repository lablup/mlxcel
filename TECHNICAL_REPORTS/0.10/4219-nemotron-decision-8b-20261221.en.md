# Technical Report: PR #4219 - NVIDIA Nemotron 3.5 Decision 8B as a decision family

**Date**: 2026-12-21
**Status**: Complete (closes #4162)
**Languages**: Rust, Python (fixture generator), Markdown
**Risk Level**: Medium (moves the Nemotron-3-Embed bidirectional loop into `Ministral3Model`, and changes the shared decision worker's cache and cancellation behavior)

## Executive Summary

Nemotron 3.5 Decision 8B is a Ministral 3 decoder run with full bidirectional attention that answers typed questions with calibrated probabilities. Its `config.json` keeps the generator's `model_type: ministral3`, so before this PR `-m` loaded it as a causal chat model and `--decision-model` refused it. The PR adds a `nemotron_decision` family behind the existing `/v1/decisions` contract and `mlxcel decide`, ported from the checkpoint's own `modeling_nemotron_decision.py` and `decision_utils.py`. Both the BF16 and the ModelOpt NVFP4 exports load and answer.

## 1. Technical Decisions

- **Detection by architecture.** The family keys on `NemotronForDecision` in `architectures[0]` or an `auto_map` value, because the NVFP4 export has no `auto_map`. `mlxcel generate` refuses the checkpoint with a pointer to the decision entry points; Nemotron-3-Embed and plain Ministral 3 keep their routes.
- **One bidirectional loop.** The embedder's loop moved to `Ministral3Model::forward_bidirectional_hidden`, shared by the embedder and the scorer, and was checked byte-identical to the former code.
- **Prompt rendering as in transformers.** The checkpoint's `decision_template.jinja` is rendered with minijinja over Python-style `json.dumps` text, and `sanitize_control_tokens` is ported so caller text cannot inject control tokens.
- **NVFP4 needed no loader change.** The 139 NVFP4 linears repack and the 99 per-tensor FP8 linears requantize to mxfp8 through the existing `sanitize_modelopt_nvfp4_weights` path; the `quantized layout does not match declared metadata` warning did not appear with a warn-level subscriber active, so the issue's decision rule selected "no config merge".
- **Limits beyond the reference.** A request's reads may total at most 2^22 tokens, because each question repeats the state on the single decision worker. A `bool` criteria key other than `false`/`true` is a 400, matching the reference where the shared validation only ignored it.

## 2. Changes during review

`pr-reviewer` found no CRITICAL or HIGH issue. Its MEDIUM finding (the `Used-by` roster in `mlxcel-core` still named the embedder, which turned the used-by check red) and four LOW findings on sidecar validation were fixed. `pr-security-checker` added byte-length refusal of oversized state and question text before tokenizing, linear control-token marking, vocabulary-range checks with a startup probe read, an MLX cache clear after each decision request, and a thread-local cancellation flag so a timed-out request stops at its next read. The security agent never delivered its final report; the orchestrator re-ran the gate on the final head instead (below).

## 3. Verification

All on GB10 CUDA, on the branch merged with main (`2461877e4`):

- Fixture from transformers 5.23.0 (bf16, SDPA, on the GB10 GPU), five requests: prompt token ids and `usage` match exactly; BF16 argmax matches everywhere, largest gap 8.41e-4 (gate 1e-2); NVFP4 vs mlxcel BF16 same argmax, largest gap 8.15e-3 (gate 5e-2).
- Lib filters `decision::`, `models::detection`, `ministral3`, `server::decision_worker`, `server::routes::decisions` with `MLXCEL_REQUIRE_MODELS=1`, `MLX_ENABLE_TF32=0`, ignored tests included: 385 passed, 0 failed.
- End to end on the final head: `mlxcel decide` on BF16 and NVFP4 gives the same answers (bool probability 0.9933 vs 0.9937, choice probability 0.99839 vs 0.99829, 290 input tokens); `mlxcel-server --decision-model <BF16>` returns the same JSON as the CLI, lists the `decision` capability in `/v1/models`, and answers 400 `q: instructions is required by this model` for a question without `instructions`.
- Clippy `--release --features cuda --lib --tests -D warnings`, `cargo fmt --check`, and the report, used-by and env-var contract checks pass.

## 4. Known Limits

- Two real-checkpoint Nemotron-3-Embed batch-consistency tests in `models::ministral3_embedding` scored cosine 0.9999884 against a 1e-6 gate on GB10 CUDA when run through a scratch alias; they normally skip on this host because the store names the checkpoint in lowercase. The moved loop is byte-identical, so this is not attributed to the PR, but it was not compared against a main build.
- Unknown question fields are ignored, which is the shared contract for every decision family.
- Only the default `state_sees_own_question` layout is ported.
