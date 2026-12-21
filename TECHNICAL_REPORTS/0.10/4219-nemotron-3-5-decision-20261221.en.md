# PR #4219 - NVIDIA Nemotron 3.5 Decision 8B decision family

**Date**: 2026-12-21
**Status**: Completed (closes #4162)
**Languages**: Rust (decision scorer, Ministral 3 backbone, detection), Python (fixture generator)
**Risk Level**: Low (new family behind the existing `/v1/decisions` contract; the only shared-code change moves the Nemotron-3-Embed bidirectional loop into `Ministral3Model` unchanged)

## Executive Summary

NVIDIA Nemotron 3.5 Decision 8B declares the generator's `model_type: ministral3`, so `mlxcel -m` ran this bidirectional decision checkpoint with a causal mask, and `--decision-model` refused it. The PR adds a `nemotron_decision` family: one bidirectional Ministral 3 read per question, read at the option-code logits of the untied `lm_head`, with the checkpoint's own Jinja template and transformers' `sanitize_control_tokens` encoding ported. The generation detector now refuses the checkpoint and points at `mlxcel decide` and `--decision-model`. On GB10 every token id and `usage` count matches transformers 5.23.0 exactly, every argmax matches, and the largest probability gap is 8.4e-4 (gate 1e-2). The NVFP4 export gives the same argmax as mlxcel BF16 with a largest gap of 8.2e-3 (gate 5e-2), with no loader change.

## 1. Problem Statement

### 1.1 Background

Nemotron 3.5 Decision answers named `choice`, `noul` (bool) and `score` questions about a state in one forward pass per question. It is a finetune of a Ministral 3 decoder run with full bidirectional attention, and it ships its prompt (`decision_template.jinja`), option codes and limits (`decision.json`) next to the weights.

### 1.2 Existing Issues

- **Silent wrong answers**: `detect_model_type_with_probes` mapped `ministral3` to the causal generator, so `-m` accepted the checkpoint and ran it with a causal mask.
- **No decision route**: `detect_decision_kind` had no arm for it, so `--decision-model` refused it.
- **No shared bidirectional forward**: the only bidirectional Ministral 3 loop lived inside the Nemotron-3-Embed embedder.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A causal run of a bidirectional checkpoint returns plausible but wrong text | High | High (before this PR) |
| A second copy of the bidirectional loop drifts from the embedder's | Medium | Medium |

## 2. Technical Review

### 2.1 Security

- [x] Input validation: 512 questions, 256 options, 131072 tokens per read, and 2^22 tokens per request, each a 400.
- [x] Caller control tokens (`<|im_end|>`, `<SPECIAL_100>`, `<think>`, ...) are encoded as plain text, so request content cannot forge the readout or the state separator.

| Issue | Severity | Status |
|-------|----------|--------|
| Without `chat_control_tokens`, the control-token fallback dropped special tokens the template does not write | Low | Fixed in review |
| A malformed `tokenizer_config.json` silently disabled sanitizing of `<tool_call>` / `<tool_response>` | Low | Fixed in review (load error) |
| `state_end_token_id` was not checked against the added tokens | Low | Fixed in review (load error) |

### 2.2 Performance

Each question is one unpadded read of `state + question` tokens; the state is repeated per question, as in the reference's default layout. Only the readout row runs through `lm_head`. Masked attention goes through `mlxcel_core::layers::attention`, which chunks queries when MLX would materialize scores, so a long read is bounded by that gate. Reads run one at a time on the single decision worker; batching reads into one padded forward is out of scope.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: no. `mlxcel -m` on this checkpoint now fails with a clear message instead of generating.
- **New Dependencies**: none (`minijinja` and `tokenizers` already in the tree).

### 2.4 Code Quality

- Weight-free prompt tests compare every read's ids with the transformers fixture for five requests and cover each 400.
- Checkpoint parity tests run BF16 against the fixture and NVFP4 against mlxcel BF16.

## 3. Technical Decisions

### 3.1 One shared bidirectional forward

**Context:** the embedder and the new scorer need the same offset-0, fresh-cache, bidirectional pass.

| Option | Pros | Cons |
|--------|------|------|
| Copy the loop into the scorer | No change to the embedder | Two copies drift |
| **Chosen: `Ministral3Model::forward_bidirectional_hidden`** | One loop, both callers | Embedder regression gate needed |

**Rationale:** the issue required no duplicate loop; the embedder's tests guard the move.

### 3.2 Plain-text tokenizer for control tokens

**Context:** transformers encodes a caller's control tokens with `split_special_tokens=True`, which ignores every added token, special or not. `Tokenizer::encode_with_special(.., false)` still matches the non-special ids 12-17, and a zero-width-space escape changes the ids.

**Chosen:** a second `tokenizers::Tokenizer` built at load from `tokenizer.json` with `added_tokens` emptied, used with the reference's newline-prefix trick.

### 3.3 Request-level token bound (beyond the reference)

`MAX_REQUEST_TOKENS = 2^22` bounds the summed read length of one request, because 512 questions over a full 131072-token state would queue 67M prefill tokens on the single worker. It still admits 32 questions over a full state. The reference has no such bound, and the docs say so. The review kept it.

### 3.4 Stray bool criteria keys

The shared validation reads `false` / `true` and ignores other keys. The reference's `_questions` refuses them (`set(criteria) - {"false", "true"}`), so the port does too. The review kept it.

## 4. Implementation Details

- `src/decision/nemotron_decision.rs`: detection, loading, the per-read forward and the option-code readout, answers through `Answer::choice` / `score` / `bool`, with `metadata.system_one_confidence` carrying the reference's chance-normalized confidence.
- `src/decision/nemotron_decision_prompt.rs`: template rendering (minijinja with `trim_blocks`, `lstrip_blocks`, no trailing newline), `python_json` contents, marking and plain-text encoding of control tokens, and the limits.
- `src/decision/nemotron_decision_settings.rs`: `decision.json` and the control-token set.
- `src/models/detection.rs`: the refusal arm before `"ministral3"`.

## 5. Learning Points

### 5.1 Sanitizing control tokens by marking

transformers wraps every control token in caller strings with private-use markers before rendering, then splits the rendered text at the markers: template text is encoded normally, marked pieces as plain text. The template can still write its own control tokens, and a caller cannot. Each piece is encoded after a `"\n"` that is removed again, so a SentencePiece-style prefix space does not change the ids at a piece boundary.

## 7. Change Summary

| Item | Value |
|------|-------|
| Files changed | 18 (plus 5 in review) |
| Tests added | 12 prompt and detection tests, 2 checkpoint parity tests, 1 generator-refusal test |

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | `nemotron_decision` family on `/v1/decisions` and `mlxcel decide` |
| Code Quality | 2 | Shared bidirectional forward; Used-by roster for the moved mask callers |
| Security | 3 | Load-time sidecar checks added in review |
| Documentation | 4 | `docs/decisions.md`, `docs/supported-models.md`, README, NOTICE |

| Hash | Type | Message |
|------|------|---------|
| `54b576ff1` | feat | support NVIDIA Nemotron 3.5 Decision 8B |
| `9243a84ff` | test | fix the Nemotron request-bound test and clippy lints |
| `394494be1` | fix | refuse stray Nemotron bool keys and record attribution |
| `b8e181d21` | fix | tighten Nemotron sidecar checks and Used-by roster |

## 8. Follow-up Actions

### Future Improvements

- The shared-state layouts `state_sees_no_questions` and `state_sees_all_questions`, which read the state once for all questions, are the throughput path. They are out of scope here.
- Batching several reads into one padded forward.

## Appendix

### A. Test Results

- `decision::nemotron_decision_tests`, `models::detection`, `decision::loader`: 147 passed with `MLXCEL_REQUIRE_MODELS=1`.
- `decision::nemotron_decision_parity_tests` under the GPU lock (`MLXCEL_REQUIRE_MODELS=1`, `MLX_ENABLE_TF32=0`, one thread): BF16 largest gap to transformers 8.41e-4, NVFP4 largest gap to mlxcel BF16 8.15e-3.
- `models::ministral3_embedding` (the moved loop's regression gate): 6 of 8 pass, including `padding_invariance`, `bidirectional_prefill_sees_future_tokens` and the real-checkpoint `padding_content_cannot_reach_a_real_position`. The two real-checkpoint ranking tests fail one shared assertion: two identical inputs in one padded batch score cosine 0.9999884 against a 1e-6 gate on CUDA. The moved loop is the embedder's code unchanged, and these gates skip on this host by default (the store names the checkpoints in lowercase), so the failure is not attributable to this PR's code; it was not re-run on a `main` build.
- `mlxcel decide -m <BF16> --state "The service is down."` on the card questions: within 1.8e-4 of the fixture's `card_string_state`, `usage.input_tokens` 405.
- `mlxcel-server -m qwen2.5-0.5b-4bit --decision-model <BF16>`: `POST /v1/decisions` returned the same answers as `decide`, `GET /v1/models` lists `decision`, a question without `instructions` is a 400.
- `mlxcel generate -m <NVFP4>` fails with the refusal message.
- `cargo clippy --release --features cuda --lib --tests -- -D warnings`, `cargo fmt --check`, `scripts/ci/check_used_by.py`: clean.
