# Technical Report: PR #4165 - cache_salt partitions the vision feature cache

**Date**: 2026-12-21
**Status**: Complete (closes #4155, the follow-up to #4149)
**Languages**: Rust, Markdown
**Risk Level**: Medium (a tenant-isolation boundary; unsalted vision cache keys stay byte-identical)

## Executive Summary

#4149 gave each request a `cache_salt` that isolates prompt-prefix reuse, but the vision feature cache stayed shared, so time to first token could still reveal that another tenant had sent the same image. Salted requests now look up and insert vision features under their own partition. The PR also stops a nested `extra_body.cache_salt` from appearing in the `Debug` output of the raw request structs.

## 1. Technical Decisions

- **Key derivation.** `CacheKey::salted(Option<CacheSaltSeed>)` returns the key unchanged without a seed and otherwise a domain-separated SHA-256 over the seed and the key, for both path keys and pixel-hash keys. The seed is the one `resolve_cache_salt()` already computes for the prompt cache, so both caches follow the same root-wins and empty-string rules.
- **Carrier.** The seed rides on a new `ServerGenerateOptions.cache_salt_seed`, not on `PromptCacheRequestContext`. That context is absent when the prompt cache is off or the request sets `cache_prompt: false`, yet the vision cache is still consulted then, so tying the salt to it would have left those requests in the shared partition.
- **One install point.** `PreparedChatRequest::install_media_options` replaces eight hand-written option assignments across chat, Responses (including compaction), Anthropic and prompt inspection, so a new route cannot forget the seed.
- **Keyed sites.** Qwen-VL request keys (explicit and pixel-hash fallback), Gemma 4 and LFM2-VL per-image keys, and Granite Docling's page cache, which hashes pixels itself. Other families do not use the cache; the CLI and the Qwen video path pass no cache.
- **Redaction over normalization.** `RedactCacheSalt<T>` is a transparent serde wrapper with `Deref`; its `Debug` prints any `cache_salt` key at any depth, objects and arrays, as `<redacted>`. It wraps `extra_body` on chat, completion and native completion and `extra` on Responses and Anthropic. Normalizing at parse time would have needed a duplicate wire struct per request type to keep the existing 400-without-echo behavior.

## 2. Changes during review

The security review found no fail-open path. It traced every caller of the image-taking provider methods back to `install_media_options`, including server-built compaction and MCP rounds, and confirmed that both scheduler admission sites pass the seed. It fixed one build break: `examples/logit_trace/video.rs` still called `compute_qwen_vl_media_embeddings` with the old argument count, which CI's clippy step over `--examples` would have rejected.

## 3. Verification

- New tests: key unchanged when unsalted and distinct per salt, a real `VisionFeatureCache` hitting only within one salt, Granite Docling page and per-image key partitioning, and `{:?}` of every affected request and translated request containing no salt value.
- Filters under gpu-lock on GB10: 411 server and vision-cache tests and 136 VLM runtime tests during implementation; `salt`, `cache_salt`, `vision::feature_cache`, `granite_docling` and `server::types` again after review, all passing.
- Live `mlxcel-server -m lfm2-vl-1.6b-4bit` with `RUST_LOG=mlxcel::vision_cache=debug`, one image sent seven times: salt A miss then hit, salt B miss, nested salt A hit, unsalted miss then hit, and salt A with `cache_prompt: false` hit. Three entries remained (A, B, unsalted).
- `cargo clippy --features cuda --lib --tests --examples -- -D warnings`, `cargo fmt --check` and `make verify-used-by` pass.

## 4. Known Limits

- All salts share one LRU (20 entries by default), so one tenant can evict another's features. That leaks no content but can be observed as a miss.
- Five public request fields changed type to `RedactCacheSalt<...>`; reads are unchanged through `Deref`, but code outside this repository that constructs those structs needs `.into()`.
- `prepare_kimi_k3_chat_request` re-resolves the salt with `.ok().flatten()`; it is safe because its only caller has already validated the salt, and passing the resolved seed in would remove the pattern.
