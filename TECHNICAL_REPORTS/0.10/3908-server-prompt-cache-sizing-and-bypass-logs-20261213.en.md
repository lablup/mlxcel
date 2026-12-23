# Technical Report: PR #3908 - Size Nemotron-H and Mellum prompt-cache snapshots, log cache bypasses, and explain Mellum temperature-0 differences

**Date**: 2026-12-13
**Status**: Needs Follow-up (open draft at the time of writing; closes #3898)
**Languages**: Rust
**Risk Level**: Low (store sizing and log lines only; no change to what is cached or adopted)

## Executive Summary

Issue #3898 listed three server-only prompt-cache anomalies. None turned out to be a prompt-cache adoption bug. Nemotron-H and Mellum had a store-sizing gap: the sizing read the Nemotron Omni wrapper at the wrong level and did not count Mamba-2 state, so the 512 MiB default held three 174 MB entries, and Mellum was not in the model-aware snapshot families. Cache declines for multimodal requests and for exact replays on recurrent or wrapped-ring models were silent, and now log their reason once per process at INFO. The Mellum temperature-0 run-to-run difference comes from the default cuDNN decode attention on CUDA, not from the cache, and is documented with the `MLXCEL_SDPA_DETERMINISTIC=1` switch. One flag-on Granite Docling miss and one Nemotron chat limit are recorded as a separate follow-up.

---

## 1. Problem Statement

### 1.1 Background

The 2026-12-10 validation runs for #3868 (Mellum), #3869 (Nemotron-H) and #3865 (Granite Docling) each saw something that looked like a prompt-cache fault on `mlxcel-server`: Mellum replies that differ at temperature 0 on a prompt over 1,024 tokens, Nemotron-H `cached_tokens` 0 on turn 2, and Granite Docling `cached_tokens` 0 on a repeated request. The issue asked for each to be reproduced on current main first, and for an item that is expected behaviour to be closed with a documented reason rather than a code change. All three were reproduced on a default-launch `mlxcel-server` (`--features cuda`, GB10, current main).

### 1.2 Existing Issues

- **Mellum temperature 0 (cause: not the cache).** Ten raw `/v1/completions` requests for one 2,336-token prompt, 256 tokens each, all prefilled cold with identical pieces (`cached_tokens` 0, because an exact replay cannot truncate the wrapped 1,024-token ring), gave 7 distinct replies, parting at generated token 6. The CLI is not repeatable either.
- **Nemotron-H store sizing.** The reported turn-2 `cached_tokens` 0 did not reproduce on main (489 raw and 137 chat on turn 2; Super VL NVFP4 chained raw completions reported 0, 489 and 552, chat turns 0, 137 and 154). The real defects were two sizing errors: sizing read the Omni wrapper where the decoder sits under `llm_config`, and it did not count Mamba-2 state. A Nemotron-H snapshot measured 174 MB at about 500 tokens, nearly all of it Mamba-2 state, so the 512 MiB default held three entries and evicted twice in one short session.
- **Mellum store sizing.** Mellum was not in the model-aware families that raise the store for a full KV entry. No failure needed it; the raise is preventive.
- **Silent declines.** An image request on Granite Docling reports `cached_tokens` 0 by default (multimodal sharing is off unless `--enable-vlm-prefix-cache`), and nothing said so. The same held for video, for Phi-4-multimodal, and for an exact replay on a recurrent or wrapped-ring model.
- **Granite Docling flag-on miss (not fixed here).** With the flag, turn 2 cached 928 of 942, but turn 3 cached 0. The APC lookup floors the match to a 16-token block (944 of a 955-token entry) and the multimodal whole-entry gate (#124) then declines it.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A store smaller than one entry makes every turn miss, indistinguishable from a broken cache | Medium (lost reuse, no wrong output) | High before this PR on Nemotron Omni |
| Sizing raise over-allocates host memory | Low (not measured) | Low |
| A user treats a cache miss as the cause of nondeterministic output | Medium (wrong debugging path) | Medium before this PR |

---

## 2. Technical Review

### 2.1 Security

No new input surface. The sizing change reads fields from the model `config.json` with the same `get_u64` and `saturating` arithmetic already used for the other families, and the byte count saturates instead of overflowing. The new log lines carry fixed text and a stored-token count, no request content.

### 2.2 Performance

Fixed-binary default launches on GB10:

| Model | Result |
|-------|--------|
| Mellum | 2.8 GB snapshot store; a raw chain caches 2,336 then 2,369 tokens |
| Nano Omni | 596 MB store (`fixed_state_bytes` 49,082,368); caches 489 then 535 |
| Super VL with `--model-draft` | store raised to 1.42 GB (`fixed_state_bytes` 170,229,760, measured entries 173.7 MB); chained raw completions cache 537 then 600 |

Mellum determinism, `JetBrains/Mellum2.1-12B-A2.5B-Thinking-MTP` (bf16), 2,336-token prompt at temperature 0:

| Setup | Result |
|-------|--------|
| Ten cold server `/v1/completions`, 256 tokens, default | 7 distinct replies, parting at generated token 6 |
| Ten `mlxcel generate` runs, chat-templated prompt, 256 tokens, defaults | 5 distinct replies |
| Ten server chat requests | 9 distinct replies |
| Ten cold server requests with `MLXCEL_SDPA_DETERMINISTIC=1` | all 10 identical |
| Warm hit vs cold, `--prefill-chunk-size 1168` (donor 2,336, then +46 tokens adopting 2,336), switch on | identical over 64 tokens |
| Warm hit vs cold at the default chunk | parts at generated token 22, where the warm top two candidates are tied at -1.25 |

At the default chunk the cold run forwards `[2048, 2382)` as one piece, while the hit forwarded `[2048, 2336)` in the donor and `[2336, 2382)` now. That is a different partition, so the divergence is the accepted partition difference, not a defect in adoption. The reported CLI-versus-server asymmetry did not reproduce: both are non-repeatable by default. A chat warm hit (history-boundary split, 2,341 cached) matched cold, but that rests on one warm run per arm at 96 tokens.

No decode throughput change: the PR adds no code on the decode path.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. Store capacity for Nemotron Omni and Mellum rises; other families are unchanged (`llm_config_is_not_unwrapped_for_other_families` pins this).
- **New Dependencies**: none.
- **Compatibility**: CUDA on GB10 only. Metal was not run.

### 2.4 Code Quality

- **Tests**: four new tests (below). Scoped suites pass on CUDA with `--test-threads=1`: `snapshot_sizing` 32, `scheduler_whole_prompt_hit_tests` 3, `scheduler_model_owned_cache_tests` 10, `prompt_cache::state_snapshot` 21, `server::prompt_cache::store` 63, `mellum` 28, plus the VLM gate tests. Other callers of the sizing functions: `prompt_cache::ctx_checkpoints` 7, `prompt_cache::hybrid_ssm` 23, `prompt_cache::policy` 3, `server::startup` 122, `server::in_process` 28.
- **Technical Debt**: unchanged. The two follow-ups below are known limits, not new debt.
- **Lint**: `cargo clippy -D warnings` on lib and tests, `cargo fmt --check` and the three `scripts/ci` checks passed on the branch before the merge of main. Gate on the branch merged with main: clippy `-D warnings` (lib and tests), `cargo fmt --check` and the four `scripts/ci` checks clean; scoped tests all pass: snapshot_sizing 32, scheduler_whole_prompt_hit_tests 3, scheduler_model_owned_cache_tests 10, prompt_cache::state_snapshot 21, server::prompt_cache::store 63, mellum 31, prompt_cache::hybrid_ssm 23, server::startup 122, server::in_process 28, multimodal_cache_bypass 1, vlm_prefix_sharing 1, sensenova 36.

---

## 3. Technical Decisions

### 3.1 Unwrap `llm_config` only for the Nemotron Omni model types

**Context:** The Omni checkpoints (`nemotron_h_omni`, Nano Omni and Nemotron 3.5 Super VL) nest the Nemotron-H decoder under `llm_config`. The shared `text_config` helper unwraps `llm_config` only for OXR, so the decoder had no layer count at the wrapper level and no raise applied.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Always unwrap `llm_config` in the shared `text_config` | One place | Changes sizing for every family that carries an `llm_config` |
| Per-model sizing function for Omni | Explicit | Duplicates the Nemotron-H arithmetic |
| **Chosen: `sizing_config`, unwrapping when `model_type` is a Nemotron Omni key, `llm_config` is an object and `text_config` is absent** | Other families untouched; reuses the Nemotron-H path | Keyed on the registry's model-type list, so a new Omni spelling needs registering |

**Rationale:** The wrapper-level read was the bug. Keying on the registry's `model_type_keys` for `NemotronHNanoOmniVLM` keeps the unwrap narrow, and the test `llm_config_is_not_unwrapped_for_other_families` guards the narrowness.

**Trade-offs:** A future wrapper with a differently nested decoder still needs its own entry.

### 3.2 Count Mamba-2 state as fixed per-entry bytes

**Context:** A Nemotron-H snapshot is mostly Mamba-2 state, whose size tracks model width rather than prompt length. Sizing counted only attention KV, about 67 MB at 8,192 tokens on Super VL, against a measured 174 MB entry at 500 tokens.

**Rationale:** `nemotron_h_mamba_state_bytes` sums, per Mamba layer, the float32 SSM state (`mamba_num_heads x mamba_head_dim x ssm_state_size x 4`) and the bf16 convolution window (`(mamba_num_heads x mamba_head_dim + 2 x n_groups x ssm_state_size) x (conv_kernel - 1) x 2`). The layer count comes from `hybrid_override_pattern` ('M' characters), falling back to `layers_block_type` or `layer_types`. For Super VL that is 40 x (4,194,304 + 61,440) = 170,229,760 bytes, within about 2% of the measured 173.7 MB entries (the remainder is attention KV). It is added to `fixed_state_bytes`.

**Trade-offs:** The formula mirrors the model's state layout, so a change to the Mamba state layout must update it. The test pins the Super VL figure to catch that.

### 3.3 Log declines once per process rather than per request

**Context:** `cached_tokens: 0` on every image turn reads as a broken cache.

**Rationale:** `MultimodalCacheBypass` names three refusals (sharing off, video, adapter-mode restore), and its reason function is built from the same arguments as `vlm_prefix_sharing_allowed`, so the test `multimodal_cache_bypass_names_every_refusal` checks over all 8 argument combinations that a reason exists exactly when the gate refuses. One `AtomicBool` per reason and one `Once` for the exact-replay case keep each line to one emission per process, so a busy server does not log per request.

**Trade-offs:** A reason that appears only once can scroll out of a long log. The doc paragraphs in `docs/CONTINUOUS_BATCHING.md` repeat it.

### 3.4 Document the Mellum cause instead of changing code

**Context:** Acceptance box 1 asked for byte-identical temperature-0 output, or a divergence shown to be an accepted partition difference.

**Rationale:** The difference reproduces with no cache adoption at all (identical cold prefill pieces), in the CLI as well as the server, and disappears with `MLXCEL_SDPA_DETERMINISTIC=1`. The analysis recorded in `docs/environment-variables.md` places it in cuDNN's decode SDPA, which rounds differently in some calls on GB10 (cuDNN 9.27, stream-K engine). Making it the default would cost decode throughput (0.87x to 1.00x at 15K to 16K keys in the existing measurements), which is a maintainer decision. With matched partitions a warm hit equals cold, which satisfies the partition branch of the criterion.

**Trade-offs:** Default CUDA decode attention stays non-deterministic at temperature 0. Use the switch for parity work and determinism tests, and leave it off for throughput.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
config.json -> text_config(config) -> no layers for Omni wrapper -> default 512 MiB store
Nemotron-H entry bytes = attention KV only

[After]
config.json -> sizing_config(config) -> llm_config for Nemotron Omni -> model-aware store
Nemotron-H entry bytes = attention KV + fixed Mamba-2 state (fixed_state_bytes)
Mellum joins the full-KV-entry snapshot families
```

### 4.2 Key Code Changes

**File: `src/server/prompt_cache/snapshot_sizing.rs`** (+73/-2): `sizing_config` is applied at the three public sizing entry points; `nemotron_h_mamba_state_bytes` is added to the fixed state; `"mellum"` joins the attention-cache snapshot families. Tests in `snapshot_sizing_tests.rs` (+145).

**File: `src/server/batch/scheduler/mod.rs`** (+76): `MultimodalCacheBypass`, its `reason` and `log_once`, and `multimodal_cache_bypass`.

**File: `src/server/batch/scheduler/admission.rs`** (+12): when a multimodal request is not admitted to sharing and a prompt-cache context exists, the bypass reason is logged.

**File: `src/server/batch/scheduler/prompt_cache.rs`** (+14/-1): the exact-replay decline logs once at INFO with the stored token count.

**File: `src/server/batch/scheduler/prompt_cache_adopt.rs`** (+5): a debug line when a partial match is declined for a multimodal request.

**Docs**: `docs/CONTINUOUS_BATCHING.md` (+4), `docs/environment-variables.md` (3+/3-, Mellum and Nemotron snapshot sizing plus the Mellum measurements under `MLXCEL_SDPA_DETERMINISTIC`), `docs/llama-server-compat.md` (+2, the second cause of run-to-run differences).

### 4.3 Data Model Changes

None.

---

## 5. Learning Points

### 5.1 Reproduce before fixing

The issue named three suspected causes. Reproducing on a default-launch server showed that Nemotron-H turn 2 did hit on main, that Mellum's difference exists with the cache fully cold, and that the Docling image misses are by design. Only the sizing defects were real code faults. The same exercise corrected an earlier claim: the CLI-versus-server asymmetry for Mellum did not reproduce.

### 5.2 A cache that cannot hold one entry looks like a cache that never hits

With the 512 MiB default and 174 MB entries, the store evicted after three turns. `cached_tokens` 0 can mean entry larger than the store, a wrapper gap, or a declined hit. The INFO lines and `snapshot_bytes_per_entry` in `/v1/cache/stats` separate these.

### 5.3 A determinism claim needs a controlled comparison

Ten runs is enough to see 7 distinct replies, but only the matched-partition comparison with the switch on shows the cache is not the cause. Equal output needs equal partitions and a deterministic kernel at once.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `fixed_state_bytes` | Per-entry bytes that do not grow with prompt length | Where Mamba-2 state is counted |
| `llm_config` | Nested decoder section in Nemotron Omni configs | Wrapper-level sizing read it wrongly |
| `MLXCEL_SDPA_DETERMINISTIC` | Switch that routes CUDA decode to `sdpa_vector` | Makes temperature-0 output reproducible |
| `--enable-vlm-prefix-cache` | Turns on multimodal prefix sharing | Default-off reason now logged |
| `apc_consistent_prefix_len` | APC floor to a 16-token block | Cause of the flag-on Docling turn 3 miss |

### Related PRs/Issues
- Issue #3898: the three anomalies; closed by this PR.
- #3868, #3869, #3865: the validation runs that reported them.
- #3794 item 2: the design limit that an MTP burst stores only an end-of-generation entry.
- #124: the multimodal whole-entry gate.
- #3862: the Gemma 4 warm-adoption fix the issue suspected for Mellum.
- #2128: the origin of `MLXCEL_SDPA_DETERMINISTIC`.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 10 |
| Lines added | +375 |
| Lines deleted | -9 |
| Tests added | 4 named below, plus `llm_config_is_not_unwrapped_for_other_families` and an updated import block in `scheduler_tests.rs` |

New failing-first tests: `nemotron_h_snapshot_counts_its_mamba_state`, `nemotron_omni_wrapper_is_sized_from_its_llm_config` and `mellum_snapshot_store_is_sized_for_a_full_kv_entry` fail with main's `snapshot_sizing.rs` and pass here. `multimodal_cache_bypass_names_every_refusal` covers a function that does not exist on main.

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Fix | 3 | Omni `llm_config` read, Mamba-2 state, Mellum sizing |
| Observability | 3 | multimodal bypass INFO, exact-replay INFO, partial-match debug |
| Documentation | 3 | batching, environment variables, llama-server compat |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `b2ab3c47f` | fix | size Nemotron-H and Mellum snapshots and log cache bypasses |
| `9c2235cf3` | docs | correct the Docling flag-on miss and add the Mellum CLI runs |
| `391810f2f` | merge | origin/main into the branch |

---

## 8. Follow-up Actions

### Required
- [x] Orchestrator gate on the merged branch (clippy, scoped tests, `scripts/ci` checks): passed.
- [ ] Flag-on multimodal hit needs an entry length that is a multiple of 16 (944 of a 955-token entry via `apc_consistent_prefix_len`, and the whole-entry rule refuses it). Filed as a separate issue.
- [ ] Chat turn 2 after an MTP burst caches 0, because the burst stores only an end-of-generation entry that the re-rendered turn does not match (#3794 item 2 limit). Filed in the same follow-up.

### Monitoring Required
- `snapshot_bytes_per_entry` and eviction counts in `/v1/cache/stats` on Nemotron Omni and Mellum deployments, to confirm the new capacity holds a conversation.

### Future Improvements
- Default CUDA decode attention is non-deterministic at temperature 0; `MLXCEL_SDPA_DETERMINISTIC=1` is the switch. Whether to change the default is a maintainer decision weighed against the decode cost. Acceptance box 1's first branch (byte-identical by default) is not met.
- Not run: Metal. The with-draft Nemotron Super run was on the fixed binary only, not on main. The Mellum sizing raise is preventive. The chat warm-hit match rests on one warm run per arm at 96 tokens.

---

## Appendix

### A. Test Results
- Scoped CUDA suites with `--test-threads=1`: see 2.4.
- Orchestrator gate: clippy `-D warnings` (lib and tests), `cargo fmt --check` and the four `scripts/ci` checks clean; scoped tests all pass: snapshot_sizing 32, scheduler_whole_prompt_hit_tests 3, scheduler_model_owned_cache_tests 10, prompt_cache::state_snapshot 21, server::prompt_cache::store 63, mellum 31, prompt_cache::hybrid_ssm 23, server::startup 122, server::in_process 28, multimodal_cache_bypass 1, vlm_prefix_sharing 1, sensenova 36.

### B. Performance Benchmarks
- Determinism and sizing measurements: see 2.2. No throughput benchmark was run for this change.

### C. References
- Issue #3898 and its resolution note.
- `docs/environment-variables.md`, `docs/llama-server-compat.md`, `docs/CONTINUOUS_BATCHING.md`.
- `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md`.
