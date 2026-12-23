# Technical Report: PR #4149 - Per-request cache_salt isolates prompt-prefix reuse between tenants

**Date**: 2026-12-20
**Status**: Complete (closes #4106; vision feature cache and nested-salt Debug redaction follow up in #4155)
**Languages**: Rust, Markdown
**Risk Level**: Medium (a security boundary; every prompt-cache key and the APC chain seed gain a salt dimension, while unsalted keys stay byte-identical)

## Executive Summary

Every request that reaches an engine shared one prompt-prefix cache, so a caller could time the first token of a guessed prompt and learn whether another tenant had sent the same prefix. The only control was turning the cache off for everyone. Requests may now carry a vLLM-compatible `cache_salt`; a cached prefix is reused only under the same salt, unsalted traffic behaves as before and can never reach a salted prefix. The router already sends a per-tenant salt, so isolation now continues into the engine.

## 1. Request surface

- Accepted on `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` and the native `/completion` and `/infill`, as a root field or nested in `extra_body`. One rule everywhere: a non-empty root wins, a root `""` or `null` defers to the nested value, and `""`/`null` alone mean no salt.
- A non-string value or one over 256 bytes is a 400 `invalid_request_error` that does not quote the value. The native routes hold the root field as a deferred value so they return that 400 instead of the extractor's 422.

## 2. Technical Decisions

- **Seed, not salt, crosses the route layer.** `seed = SHA-256("mlxcel:prompt-cache:cache-salt-seed:v1" || u64 len || salt)`. Length prefixing and the domain tag make the derivation unambiguous; no salt can produce `ApcBlockHash::ZERO`.
- **Hard bucket dimension.** The seed is part of `PromptCacheKey`, `BucketKey` and `SessionlessBucketKey`, so isolation holds whether or not APC is on, and it replaces `ZERO` as the first APC block's parent, including the partial-tail check. Unsalted digests, chains and external shard names are byte-identical to main because the salted segments are appended only when a salt is present.
- **Reuse paths audited:** dense and paged KV adoption, the trie and cross-session fallback, snapshots, state checkpoints and warm-ups, the external prefix tier (filesystem and LMCache; the seed depends only on the salt, so replicas agree and #3698 stays compatible), reasoning echo, and the Anthropic, Responses and chat-compaction translators. Admission coalescing has no prompt dedup; slot save/restore stores tokens only.
- **Confidentiality.** `CacheSalt` and `CacheSaltSeed` print redacted `Debug`; traces carry sequence ids and lengths only; error messages are fixed strings.

## 3. Changes during review

The security review found that a nested `extra_body.cache_salt` was read on Chat only, so on three endpoints a tenant using the nested spelling fell into the shared unsalted pool. All endpoints now share Chat's rule, and the native routes, which accepted no salt at all, were brought under it as well.

## 4. Verification

- 36 CPU unit tests across the hash chain (same, different and absent salt; first block, partial block and multimodal path), the store through its metrics with APC on and off, snapshots, external shard keys, translators, per-endpoint nested and root resolution, and redaction. Removing the seed from the scheduler key and `SessionlessBucketKey` made 6 of them fail.
- Regression filters over the prompt cache, scheduler, reasoning echo, external prefix and every affected route: 1017 passed under gpu-lock.
- `tests/prompt_cache_salt_e2e.rs` on qwen3-0.6b-4bit (GB10): 3 passed, covering hit and miss through `cached_tokens` and `/v1/cache/stats`, nested and root salts on all endpoints, the 400s, `--no-prompt-cache`, and a log scan with debug logging and `MLXCEL_APC_TRACE=1` that finds no salt.
- `cargo clippy --features cuda --lib --tests -- -D warnings`, `cargo fmt --check`, `make verify-used-by`, `make verify-env-var-docs` pass.

## 5. Known Limits

- The vision feature cache is still shared across salts, so time to first token can reveal a repeated image (#4155).
- A nested salt stays a raw JSON value in the Debug output of the raw request structs; no reachable print exists (#4155).
- `/v1/cache/stats` and `/metrics` expose engine-wide aggregates; they are documented as operator-only.
