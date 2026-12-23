# Technical Report: PR #3542 - Add Lille 130M (lille-130m) fused-QKV GQA text model

**Date**: 2026-11-29
**Status**: PR open, draft (closes #1363). Verified on GB10 CUDA only; Metal, batched decode on a real checkpoint, the bf16 pack, the base model and workspace-wide tests were not run
**Languages**: Rust, Python
**Risk Level**: Low

## Executive Summary

The PR adds Nikity's Lille 130M decoder (`model_type` `lille-130m`, also spelled `lille_130m`) as a config-backed text model. It is a small Llama-style network with a fused grouped-query `qkv_proj`, RMSNorms that live inside the `attention` and `feed_forward` sub-modules, traditional (interleaved) RoPE, a SwiGLU width that `config.json` does not store, and a tied output head. It runs through `mlxcel generate` and `mlxcel-server`, with native batched decode and the last-row prefill hook. Tensor parallelism is not enabled.

Three decisions carry most of the weight. The MLP width is derived from `n_embd` with Python's round-half-to-even and then proven against the checkpoint shapes at load. Every quantized matrix, the embedding table included, has its `scales`/`biases` checked against `weight` before the first op, because the shared embedding loader does not and the GPU gather would read past a short buffer. The context limit key `block_size` is honored only for the Lille model types, so no other family's config changes meaning.

## 1. Problem Statement

Issue #1363 asked for Lille 130M. The architecture is not a config entry on an existing family:

- **Fused QKV with GQA.** One bias-free `qkv_proj` is split into `[n_head * hd, n_kv * hd, n_kv * hd]` (10 query heads and 2 KV heads on the published instruct checkpoints).
- **Norms inside sub-modules.** `attention.norm` and `feed_forward.norm` replace the usual block-level `input_layernorm` and `post_attention_layernorm`. The block has two residual adds and no norms of its own.
- **Traditional RoPE** over the full head width.
- **Derived MLP width.** `config.json` has no intermediate size. The reference computes `256 * round(int(8 * n_embd / 3) / 256)`.
- **A context key with a generic name.** The only context length key is `block_size`, which other families use for other things. Without handling it, the server would report a wrong `n_ctx` and the CLI would not clamp to 512.
- **Untrusted checkpoints.** The tied head and the embedding gather index `scales` by row without a bounds check.

## 2. Change Summary

| Area | Files | What changed |
|---|---|---|
| Model | `src/models/lille_130m.rs` (new, 476 lines) | `Attention`, `FeedForward`, `Block`, `Lille130mModel`; `LanguageModel` impl with `last_row_logits`, `BatchedDecodeKind::Native` and `forward_batched`; sanitize |
| Config | `src/models/lille_130m_config.rs` (new) | `ModelArgs` with base-model defaults (768 / 12 / 12 / 12 / 50304 / 2048), `mlp_hidden()`, bounded `validate()` |
| Shape contract | `src/models/lille_130m_shapes.rs` (new) | Load-time checks of every matrix, packed layout and embedding planes included |
| Wiring | `models/mod.rs`, `registry.rs`, `detection.rs`, `loaded_model.rs`, `model_metadata.rs`, `memory_estimate.rs`, `loading/mod.rs` | Detection of both spellings, `ModelType::Lille130m`, `LoadedModel`, registry, memory estimate |
| Context window | `src/loading/mod.rs` | `context_window_from_config` reads `block_size` for Lille types only |
| Tensor parallel | `src/distributed/tensor_parallel/inference.rs` | Arch-string arm `lille_130m` only, to keep the dispatch table total |
| Core docs | `mlxcel-core/src/layers.rs`, `utils.rs` | Doc comments list the new users of shared helpers |
| Docs | `docs/supported-models.md`, `docs/CONTINUOUS_BATCHING.md` | Supported-model entry and the tokenizer caveat; batched decode coverage |
| Tests | `lille_130m_tests.rs` (620 lines), `detection_tests.rs`, `loading/tests.rs`, `batched_decode_coverage_tests.rs`, `rope_parameters_lift_tests.rs` | See section 4 |

The model reuses shared pieces rather than adding its own: `FusedQKVLinear`, `compiled_swiglu_mlp`, `forward_split_attention` for batched decode (through the `SplitAttention` trait, with `rope_batched` using traditional RoPE), `uniform_layer_metadata`, and `select_row` for the prefill last-row path. The final norm and the tied head act per position, so slicing the hidden row before the norm equals slicing the full logits. Embedding inputs are declined (`last_row_logits` returns `None`), so the default path keeps its behavior there.

## 3. Technical Decisions

### 3.1 Deriving the MLP width, and proving it

`mlp_hidden()` computes `(8 * n_embd) / 3` with integer division, divides by 256 as `f64`, and applies `round_ties_even`. Python's `round` is ties-to-even, and Rust's `f64::round` is ties-away-from-zero, so the choice matters at exact halves. 640 gives 1792 and 768 gives 2048. The derivation is a guess about the reference, so it is not trusted: `shapes.rs` compares the logical shapes of `gate_proj`, `up_proj` and `down_proj` against it, including the packed quantized layout (logical width is `packed * 32 / bits`). A mismatch is a load error that names the derived width. A test reverts `round_ties_even` and fails.

### 3.2 Bounding quantized planes, embedding included

The linear loader checks `scales` against the packed weight; the quantized embedding loader does not. The gather and the tied head then index `scales` by row with no bounds check, so a crafted `tok_embeddings.scales` with fewer rows than `vocab_size` loaded fine and read past its buffer on the GPU at the first token. `check_packing` now requires `scales` and `biases` to match `weight` on the row axis (via the shared `check_scales_leading_axes`) and `groups * group_size` to equal the unpacked input width. The second condition matters on its own: a disagreeing group count makes MLX throw at the first forward, and MLX throws abort the process. Errors are returned as strings at load time instead. This was added after review as commit `6d56f0f5`, with a test that loads a half-height embedding scales plane.

The check lives in the Lille-specific `shapes.rs`, not in the shared embedding loader. That keeps the PR's blast radius to one model, at the cost that other families using the same embedding loader are still exposed. That is an open item (section 5).

### 3.3 `block_size` is gated on model type

`context_window_from_config` now reads `block_size`, but only when `model_type` is `lille-130m` or `lille_130m` (compared lowercased, the same way detection does). The key name is too generic to read for every config. The alternative of reading it globally would silently change the context limit of any family that uses `block_size` for something else. The effect for Lille: the server reports `n_ctx` 512 and the CLI clamps to it.

### 3.4 Rejecting what it cannot serve correctly

`tie_word_embeddings: false` is rejected, since the head is always the embedding table and serving it would give wrong logits. `validate()` bounds every architecture scalar read from the config (n_embd 1 to 65536, layers and heads 1 to 1024, vocab 1 to 4194304) before it sizes an allocation, and requires `n_embd % n_head == 0`, `n_head % n_kv_heads == 0`, an even head_dim of at least 2, and finite positive `rope_theta` and `layer_norm_eps`. `layer_norm_eps` is used as the RMSNorm epsilon.

### 3.5 Sanitize

Sanitize drops `lm_head.*` and any key containing `rotary_emb`. The f32 original stores `cos_cached`, `sin_cached` and `inv_freq`, while RoPE here is recomputed from `rope_theta`. Sanitize runs only if something would be dropped, and a second pass is a no-op.

### 3.6 No tensor parallelism

Only the arch-string arm is added, so the dispatch table stays total. The planner rejects the string because the fused `qkv_proj` under `attention.` and the in-sublayer norm key names have no shard rules. Enabling TP would need new rules for the fused split; it was left out of scope.

## 4. Results

Oracle: `mlx-lm` 0.32.2 (its own `lille-130m` model) on mlx 0.32.5, CUDA backend, GB10. Greedy decode with the chat template, six prompts of 48 tokens each, token ids compared directly through `mlxcel-server` `/completion` with `return_tokens`, after confirming identical prompt tokenization, on the final head of the branch:

- `mlx-community/lille-130m-instruct-8bit`: 6 of 6 prompts match 48/48 ids.
- `Nikity/lille-130m-instruct` (f32, with `rotary_emb` buffers, loaded as f16): 6 of 6 match 48/48 ids against the f32 oracle.
- `mlxcel generate --temp 0` text matches the oracle on all prompts, and the server reports `n_ctx` 512.

Tests added: the MLP formula, config defaults and rejection, sanitize idempotence, the QKV split at 10/2, traditional RoPE against a CPU reference, 96 vs 48 token causal prefill, batched decode, last-row logits, an 8-bit synthetic checkpoint, width-mismatch and short-scales load errors, detection of both spellings, and the `block_size` gating. Per the PR body, reverting `round_ties_even`, traditional RoPE, the `rotary_emb` filter, the `block_size` branch, or the embedding scales check each fails a test. Narrow CUDA selectors, `cargo clippy --lib --tests --features cuda -- -D warnings`, `cargo fmt --check` and the four `scripts/ci` checks passed. These results are as reported in the PR; this report did not rerun them.

## 5. Learning Points and Open Items

- **The tokenizer caveat is real.** `Nikity/lille-130m-instruct` ships only slow GPT-2 tokenizer files (`vocab.json`, `merges.txt`), and mlxcel builds a tokenizer from that pair only for the Qwen2 class, so a fresh download fails with `No tokenizer found`. The parity run copied `tokenizer.json` from the mlx-community pack (identical 32768-id vocabulary), and `docs/supported-models.md` says so. Loading the slow pair directly would remove the step.
- **Reference check caught a doc error.** The module doc first claimed no mlx-lm implementation existed; mlx-lm 0.32.2 ships `lille-130m.py`, which became the parity oracle. The sanitize comment also called the original bf16 when it is f32.
- **Unverified:** Metal; batched decode on a real checkpoint (a synthetic parity test only); the bf16 pack; the base model; workspace-wide tests.
- **Shared-loader gap.** The quantized embedding loader still lacks the scales check. Other families that load quantized embeddings through it have the same out-of-bounds read on a crafted checkpoint. Moving the check into the shared loader would cover them and make `shapes.rs` simpler.
- **Why not a generic llama path.** Fused QKV, in-module norms and traditional RoPE together do not fit the existing Llama config mapping, and the derived MLP width needs its own validation, so a dedicated module was the smaller change.
