# Technical Report: PR #3793 - Share DSA top-k selections across GLM-5.2 IndexShare layers

**Date**: 2026-12-05
**Status**: Open, pre-merge report (head `739ba2893`, part of #2964)
**Languages**: Rust (`deepseek_v32` MLA attention, latent window, verify block, batched decode, `glm_moe_dsa` config and loader, pipeline stage loader, KV sizing), Python (fixture generator, binary-asset budget), Markdown (docs)
**Risk Level**: Medium. A wrong schedule or a selection handed to the wrong layer would load and run without error and only change the logits, so the schedule is checked against the reference derivation and the forward against mlx-lm logits on a tiny fixture. No real GLM-5.2 checkpoint has been run. DeepSeek-V3.2 and Hy4 configs are unaffected (`indexer_types` is never read from their `config.json`). GLM-5 is affected by one change outside IndexShare: its stop ids now come from `config.json`.

## Summary

GLM-5.2 keeps the GLM-5 `glm_moe_dsa` model type and adds IndexShare: each layer is either `full`, which runs its own DSA lightning indexer, or `shared`, which ships no indexer weights and attends with the top-k selection of the nearest earlier `full` layer. On main a `shared` layer loaded with no indexer and took the absent-weights dense fallback, so every shared layer attended densely without any error.

This PR implements steps 1 to 3 of #2964: the schedule is resolved from the config with the reference precedence, the selection is passed from producer to consumers inside one forward on every MLA path, and the loader requires indexer weights on exactly the `full` layers. Step 4 (recipe, registry overlay, verified claims) is not part of it. The PR also fixes the GLM MoE DSA stop ids, which were hardcoded to GLM-4 values.

## 1. Problem statement

- **Silent dense attention.** The DeepSeek-V3.2 MLA code treats a layer without indexer weights as dense, which was the intended fallback for checkpoints converted without indexers. A GLM-5.2 `shared` layer looks identical, so on main about three quarters of GLM-5.2's layers (the released schedule has 21 `full` layers out of 78) attended over the whole window instead of the producer's selection.
- **Schedule sources.** The released config carries both an explicit `indexer_types` list and `index_topk_freq: 4` / `index_skip_topk_offset: 3`. The references also accept `index_topk_pattern` (`F`/`S` string or list). Each source has to resolve the same way the references resolve it, and an all-`full` result must follow for a GLM-5 config that has none of the fields.
- **Every attention path.** The selection is consumed in full prefill, chunked prefill, single-token decode, the int8 latent window, the row-invariant speculative verify block, and native batched decode. Each has its own way of computing and applying top-k, and the last two select per row.
- **Stop ids.** `GlmMoeDsaModel::eos_token_ids()` returned `[151329, 151336, 151338]`. GLM-5 and GLM-5.2 (vocab 154880) declare `[154820, 154827, 154829]`, and the old ids are ordinary tokens there. The CLI and server already add the sidecar ids, so the effect was an early stop on those ordinary tokens.

## 2. Change summary

| Area | Change |
|---|---|
| Schedule (`glm_moe_dsa_indexshare.rs`, new) | `IndexShareConfig` is flattened into `glm_moe_dsa::ModelArgs`. `resolve` takes `indexer_types`, else `index_topk_pattern`, else `index_topk_freq` (default 1) and `index_skip_topk_offset` (default 2): layer `i` is `full` iff `max(i - offset + 1, 0) % freq == 0`. It refuses a wrong list length, an unknown entry or pattern character, a `shared` layer 0 and `index_topk_freq < 1`, naming the field and layer. `explicit_list_disagreement` reports layers where the list and the scheduling fields differ; `to_dsv32_args` logs it and the list wins. `index_share_for_mtp_iteration` is parsed only. |
| Handoff (`deepseek_v32_share.rs`, new) | `DsaHandoff` holds the last producer's selection for one forward: `Step` (one selection plus the window length it was made over) or `Rows` (one per verify row or batch row). `consume_step` / `consume_row` panic when there is no producer, when the shape (step vs rows) differs, or when the window length differs. `RowSelection::{Own, Shared(Option<&MlxArray>)}` tells a single-query path whether to run its indexer or use the given selection. |
| MLA attention (`deepseek_v32.rs`) | `MLAAttention` gains `shares_indexer`; `forward_with_handoff` and `forward_batched_decode_with_handoff` replace the old entry points, which survive as `#[cfg(test)]` wrappers with a fresh handoff. Full and chunked prefill compute `own_topk`, pick it or the producer's, and record `own_topk` after a `full` layer. Batched decode moves the dense row logic into `select_dense_row` and collects per-row `Selected` values in a `RefCell` because the selector closure is `Fn`. |
| Latent window, verify (`deepseek_v32_latent.rs`, `deepseek_v32_verify.rs`) | `select_quantized_window`, `quantized_decode` and `single_query_attention` take a `RowSelection` and return the layer's own selection. `verify_block_attention` consumes per row and records `Rows` on a `full` layer. Top-k tracing runs only for the layer's own selection. |
| Loader (`deepseek_v32.rs`) | When the schedule names any `shared` layer, `load_mla_attention_with_rope` refuses `indexer.wk.weight` on a `shared` layer and its absence on a `full` layer. A `shared` layer never loads an indexer. A config with no `shared` layer keeps the absent-weights dense fallback. |
| Decoder and models | `DeepSeekV32Model::forward`, `forward_batched` and `DeepSeekV32StageModel` create one `DsaHandoff` per forward and pass it through `DecoderLayer`. |
| Pipeline | `DeepSeekV32StageModel::from_filtered_weights` refuses a stage whose first layer is `shared`, naming the producer layer on the earlier stage. `docs/distributed.md` says to split on `full` layers. |
| KV sizing (`kv_arch.rs`) | `glm_moe_dsa` uses `indexshare::full_indexer_layers` beside the existing Hy4 path, so the indexer key is counted on `full` layers only. |
| Stop ids (`glm_moe_dsa.rs`) | `ModelArgs` parses `eos_token_id` (single id or list); `GlmMoeDsaModel` reports it and falls back to the GLM-4 ids only when the config declares none. |
| Fixture and CI | `tests/fixtures/glm_moe_dsa_indexshare/`: an 8-layer float32 random-weight model (99,114 bytes), expected logits from the pinned mlx-lm, the generator script and the released 4-bit `config.json`. `check_binary_assets.py` declares the checkpoint and raises the total budget by its size. |
| Docs | `docs/supported-models.md` describes GLM-5.2 as implemented but unverified on a real checkpoint. |

## 3. Technical decisions

### 3.1 A forward-local handoff instead of state on the model or cache

mlx-lm passes `prev_topk_indices` from layer to layer within one call. The port does the same with a `DsaHandoff` created at the top of each forward and dropped at its end, passed by `&mut` through `DecoderLayer`. Storing the last selection on the model or in a `KVCache` would have been less plumbing, but then a selection could leak between requests, batch rows or across a cache reset or rewind. With the handoff a consumer can only see a selection computed in the same forward over the cache contents it is about to attend to. Every consume also checks that the producer's window length equals the consumer's, which catches layer caches that have gone out of step.

### 3.2 Panic on a broken invariant, never fall back to dense

A consumer with no producer, with the wrong selection shape, or with a different window length panics. The config refuses a `shared` layer 0 and the stage loader refuses a stage starting on a `shared` layer, so these states should be unreachable; if one is reached, attending densely would silently change the model, which is the exact bug this PR fixes. The one case where a consumer does attend densely is when its producer selected nothing (window at or below `index_topk`), because the producer is dense too and the references behave the same way.

### 3.3 Schedule precedence copied from the references, validation added

The resolution follows mlx-lm `glm_moe_dsa/config.py` at `3c5fda5c` and transformers `GlmMoeDsaConfig.__post_init__`: first source present wins, and an explicit list overrides disagreeing fields (logged, not refused, since the references accept it). Neither reference validates the schedule. The port refuses what they would run wrongly or not at all: mlx-lm would attend densely on a `shared` layer 0 and transformers raises there, and both clamp `index_topk_freq` below 1. The defaults (`freq` 1, `offset` 2) make every layer `full`, so a GLM-5 config resolves to the previous behavior without a special case.

### 3.4 Strict weight check only under a schedule with `shared` layers

The absent-weights dense fallback exists for DeepSeek-V3.2 and GLM-5 checkpoints converted without indexers, and `MLXCEL_DSA_DENSE` deliberately produces the same state. Requiring indexers everywhere would break those. The strict check is therefore gated on `declares_shared_indexers()`: once a config says some layers share, a missing producer indexer would make the producer and every consumer after it dense, and stray weights on a consumer mean the schedule does not describe the checkpoint. Under `MLXCEL_DSA_DENSE` the weights are still present, so the check passes, the producers load no indexer, select nothing, and the consumers follow them densely.

### 3.5 Stages may not start on a `shared` layer

The selection is not sent between pipeline stages. Sending it would add a new inter-stage payload (`[B, 1, L, index_topk]` per step) to the stage protocol. Refusing a stage that starts on a `shared` layer keeps the protocol unchanged; the cost is that stage boundaries must fall on `full` layers (0, 1, 2, then every fourth from 6 on GLM-5.2). The automatic planner does not know this yet (section 6).

### 3.6 Read the stop ids from the config

The fix changes GLM-5 as well as GLM-5.2, since both declare the 154820-series ids. Keeping the GLM-4 ids as the fallback when a config declares none preserves behavior for any older `glm_moe_dsa` config without `eos_token_id`. `EosTokenIdField` is `untagged` so both a single id and a list parse; a type mismatch would otherwise fail the whole config.

## 4. Validation (from the PR body)

The numbers below come from the PR body and were not re-run for this report.

**Against the pinned mlx-lm reference.** Expected logits were generated by mlx-lm at `3c5fda5c` (mlx 0.32.5) on the fixture: 8 layers on GLM-5.2's schedule (`F F F S S S F S`), `index_topk` 4, prompts of 10 to 16 tokens, so the top-k is active. Full prefill, chunked prefill, decode, cache rewind and re-feed, a second request, and batched decode rows all match within 2e-2 and stay more than 0.5 from the logits of a dense-consumer model (gap about 1.7). On main the same tests fail with max error 1.07 to 1.70.

**Self-consistency only (no reference logits).** These compare mlxcel against itself on a synthetic schedule in `deepseek_v32_share_tests.rs`:
- int8 latent window: the int8 run stays within 0.1 relative error of the fp16 run, and a `shared` selection gathers exactly the given rows of a packed latent-only window.
- Batched decode (fp16 and int8): matches sequential decode within 1e-4, with rows on both sides of the top-k threshold.
- Verify block: each row matches the equivalent decode chain within 1e-3 and every layer takes the verify path.
- A `shared` layer with no producer panics.

**Schedule and loading.** The resolver matches mlx-lm's own derivation for ten schedule configs. The released config resolves to `full` on layers 0, 1, 2, 6, 10, ..., 74, which are exactly the 21 layers whose indexer tensors the 4-bit index lists. A Python mirror of the loader's key requests, run over the 4-bit `model.safetensors.index.json` and range-fetched safetensors headers, found all 3481 requested keys, none missing and none unused; that script is not in the tree. Malformed schedules, misplaced indexer weights and a stage starting on a `shared` layer are refused in unit tests.

**Dense diagnostic.** With `MLXCEL_DSA_DENSE` the shared-schedule fixture loads and runs prefill, decode and batched decode without a consumer panicking, and matches an indexer-free all-`full` model within 1e-5.

**Test filters.** Run on GB10 CUDA with `--test-threads=1`: `glm_moe_dsa`, `deepseek_v32`, `hy_v4`, `kv_arch`, `mla_batched`, `stage_executor::glm_moe_dsa`, `family_parity_tests` (pipeline split parity including DeepSeek-V3.2). Scoped clippy, fmt and the CI lint scripts pass.

### Not validated

- No real GLM-5.2 run of any kind. `mlx-community/GLM-5.2-4bit` is 418.3 GB and the development host has 121 GB, so there is no real-checkpoint load, CLI generation, OpenAI-compatible serving, parity trace or peak-memory figure. The fixture is float32, so the quantized-weight path of a real checkpoint and a real-size top-k (2048) over long windows are not exercised by the parity tests.
- The real-weight 3481-key check is a static key-name match, not a load.
- The recipe criterion of #2964 waits on that real-model pass. The docs mark GLM-5.2 as implemented but unverified.

## 5. Technical review findings

The PR has no GitHub reviews or comments at the time of this report.

## 6. Known limits

- The pipeline planner does not place stage boundaries on `full` layers, so an automatic split of GLM-5.2 can be refused at load; a manual split on `full` layers works.
- `index_share_for_mtp_iteration` has no effect because no GLM-5.2 MTP head is served.
- A broken handoff invariant is a panic at forward time, not a returned error. The config and stage checks are meant to make it unreachable.
- `full_indexer_layers` returns `None` for a schedule that does not resolve, and `kv_arch` then falls through to its previous sizing. The model refuses that config at load, so the estimate is only wrong for a config that cannot run.

## 7. Learning points

- A fallback that is correct for one checkpoint shape (no indexer means dense) becomes a silent bug when a new variant produces the same shape for a different reason. Gate strict checks on the config that declares the new meaning, so the old fallback keeps working where it was intended.
- Cross-layer state that only exists within one forward should be scoped to that forward and passed explicitly. Recording the window length with the selection turns a cache desynchronization into an immediate, named failure.
- A tiny random-weight fixture with a small `index_topk` (4) and prompts longer than it exercises the sparse path that a real checkpoint only reaches at 2048 tokens, and a dense-model separation margin proves the test would catch the dense fallback.
