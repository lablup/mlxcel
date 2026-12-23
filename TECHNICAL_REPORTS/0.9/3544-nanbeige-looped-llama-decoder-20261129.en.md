# Technical Report: PR #3544 - Add Nanbeige4.2 (nanbeige) looped Llama decoder

**Date**: 2026-11-29
**Status**: PR open, draft (closes #2373). Verified on GB10 CUDA only; Metal was not run and the workspace-wide test suite was not run
**Languages**: Rust, Python
**Risk Level**: Low

## Executive Summary

The PR adds Nanbeige4.2 (`model_type: nanbeige`, `NanbeigeForCausalLM`), a looped Llama decoder ported from `mlx_lm/models/nanbeige.py` (ml-explore/mlx-lm#1597). One stack of `llama3::TransformerBlock` is loaded once and run `effective_num_loops` times over the same tokens. Loop `i` uses KV cache slots `[i * n, (i + 1) * n)` of one flat cache vector, all loops share the caller's mask and position offsets, and `model.norm` runs after every loop unless `skip_loop_final_norm` is set. The model is wired through detection, `ModelType`, `LoadedModel`, the config-backed loader, `mlxcel arch`, `mlxcel generate` and `mlxcel-server`, with native batched decode and the last-row prefill hook.

The main design decision is the cache surface: the model reports `num_layers() = effective_num_loops * n_layers` (44 for the 3B checkpoint) and goes through the standard dense `LanguageModel` path, instead of introducing model-owned sequence state. The PR audits every consumer of `num_layers()` to justify that. A review round added a load-time bound for `num_hidden_layers: 0` configs and exact norm-placement tests.

## 1. Problem Statement

Issue #2373 asked for Nanbeige4.2 support. It is a Llama decoder in every weight, but three properties make it more than a registry entry:

- **Shared weights, per-loop state.** The layer stack is loaded once and applied `effective_num_loops` times. Each loop attends over its own keys and values, so one sequence needs `loops * n_layers` KV caches, not `n_layers`. Every engine path that sizes per-sequence state from the layer count must agree on that number.
- **Norm placement.** `model.norm` runs after every loop by default and once at the end when `skip_loop_final_norm` is true. A wrong placement still produces plausible text, so only an exact check catches it.
- **Config surface that cannot be honoured.** The reference exposes `enable_double_loop_split`, `loop_share_kv` and `enable_depth_attention`, which have no weights of their own. Upstream raises `NotImplementedError` for them. The published config carries them as `null`, not `false`. Loading a checkpoint with one enabled would silently run a different model.
- **Untrusted loop counts.** `num_loops` and `loop_loss_weights` come from `config.json`. A hostile or corrupt value must be a named load error, not an allocation of millions of caches or an endless lazy graph on the first request.

## 2. Change Summary

| Area | Change |
|---|---|
| `src/models/nanbeige.rs` | `NanbeigeModel`: embeddings, one `Vec<TransformerBlock>`, norm, lm head. `hidden_states` loops over the stack with a per-loop cache slice; `forward`, `last_logits` (row taken after the final norm), `forward_batched_impl` (loop `i` reads slot `i * n + j` of every row) and `make_caches`. `LanguageModel` impl: `BatchedDecodeKind::Native`, `last_row_logits`, `num_layers()` returning `cache_slots()`. `sanitize_weights` drops `rotary_emb.inv_freq`. |
| `src/models/nanbeige_config.rs` | `ModelArgs` wraps `llama3::ModelArgs` and parses the loop fields from the same JSON object. `effective_num_loops`, `cache_slots`, `validate`, `MAX_CACHE_SLOTS = 65536`, and the `UNSUPPORTED_FLAGS` refusal. |
| `src/execution/kv_arch.rs` | `nanbeige_loop_count` multiplies the config-based layer count so memory estimates and `paged_block_bytes` account for per-loop caches. |
| `src/models/llama3.rs` | Doc comment only: `forward_batched` of `TransformerBlock` is also used by Nanbeige. |
| Wiring | `detection.rs`, `registry.rs`, `model_metadata.rs`, `loaded_model.rs`, `memory_estimate.rs`, `models/mod.rs`, and a total-dispatch arm in `distributed/tensor_parallel/inference.rs` (not shardable by the generic plan). |
| Tests | `nanbeige_tests.rs` (347 lines), `kv_arch` loop-count test, detection tests, entries in the batched-decode, last-row and rope-parameter coverage suites. |
| Docs | `docs/supported-models.md`, `docs/CONTINUOUS_BATCHING.md`. |

17 files, +932 / -2, of which about 820 lines are the three new `nanbeige*` files. Three commits: the feature, the zero-layer rejection, and the exact norm-placement tests.

## 3. Technical Decisions

### 3.1 Flat cache vector with `num_layers()` equal to loops times layers

Alternatives were (a) report the decoder depth (22) and use model-owned sequence state for the extra loops, or (b) report loops times layers and let the standard path allocate everything. The PR takes (b) after auditing the consumers of `num_layers()`:

- Dense cache pool, detached-cache validation on prompt-cache adopt (`scheduler/mod.rs`) and the KV mode tables (`engine/direct.rs`, `scheduler/paged_layout.rs`) size or check the per-sequence cache vector from it. Reporting 22 would give loop 2 no caches, or reject a valid detached cache.
- Block-budget admission (`scheduler/admission.rs`) and paged slab and budget sizing (`model_worker.rs`) treat it as the per-sequence cache count.
- `execution/kv_arch.rs` multiplies the config layer count by the loop count, so per-token bytes divided by `num_layers()` stays the per-cache size.
- Drafter pairing uses it as target depth; no drafter targets Nanbeige.

Nothing needed `len == num_hidden_layers`, so `ModelOwnedSequenceState` was not required, and prompt-cache snapshot, adopt, trim and batched decode come for free. The cost: any future consumer that assumes `num_layers()` is the decoder depth (for example a layer-indexed feature) will be wrong for this family. Keep the doc comment on `LanguageModel::num_layers` in `nanbeige.rs` as the pointer.

Left off on purpose: the paged decode backend and batched prefill (trait defaults). `CachePool::allocate` on the paged backend already builds `num_layers()` pool-backed caches, so enabling paged decode later should size correctly, but that is untested here.

### 3.2 One shared mask and one position offset for all loops

All loops reprocess the same tokens, and upstream builds the mask from cache slot 0 where every slot holds the same length. The model therefore passes the caller's mask and offsets to every loop. Ruled out: per-loop masks. An unrolled-Llama equivalence test and an incremental-decode test pin this.

### 3.3 Norm after every loop, row selection after the last norm

`hidden_states` applies `model.norm` per loop (or once at the end), and `last_logits` takes the requested row afterward. This is valid because every loop attends over all positions: slicing earlier would starve later loops of context. After the final norm positions are independent, so slicing is safe and saves the lm-head cost on prefill.

### 3.4 Refuse unsupported flags by name; tolerate `null`

`enable_double_loop_split`, `loop_share_kv`, `enable_depth_attention` parse as `Option<bool>`. `null`, absent and `false` mean off, `true` is a load error that names the flag and says why. This matches upstream's `NotImplementedError` while accepting the published config.

### 3.5 Bounded loop count at load

`effective_num_loops` is `len(loop_loss_weights) + 1` when the list is non-empty, else `num_loops` (default 1), so `[]` means `num_loops`. `cache_slots` rejects zero loops, overflow, and products above 65536. The review-round fix: with `num_hidden_layers: 0` the product is 0 for any loop count, so the cap never fired and the first request would build an unbounded lazy graph. Zero layers are now a load error, and with at least one layer the cap also bounds the loop count. A test covers a huge `num_loops` and a 1M-entry `loop_loss_weights`.

### 3.6 Exact norm-placement tests

The first test only checked that toggling `skip_loop_final_norm` changes hidden states. Review replaced that with two exact checks: a two-loop model against an explicit unroll with the norm after each loop, and a one-loop model against a plain Llama stack.

## 4. Results

Hardware: GB10, CUDA. Reference: `mlx-lm` 0.32.2 (mlx 0.32.5, CUDA). Checkpoint: `MercuriusDream/Nanbeige4.2-3B-mlx-4bit`, greedy, 64 tokens, token ids compared through `MLXCEL_PRINT_TOKEN_IDS`.

| Case | Result |
|---|---|
| Raw prompt (`--no-chat-template` vs `tok.encode`) | 64/64 match, identical prompt ids |
| Chat template | Identical 39 prompt ids; first 49 of 64 tokens match. Token 50 is an exact tie in the reference (`question` and `phrasing` both 43.5 in bf16) |
| `mlxcel-server` multi-turn | Turn 2 served with an 80-token cached prefix, and its repeat with 96, returned the same 48 tokens as the same 109-token prompt on a fresh server (0 cached) |
| `/v1/completions` continuation | 64 cached tokens, matched across two server runs |

Unit and static checks: `cargo test --profile test-fast --features cuda --lib` on the `nanbeige`, `kv_arch`, `memory_estimate`, `detection`, `registry`, `model_metadata`, `loaded_model`, `batched_decode_coverage`, `last_row_logits_coverage`, `rope_parameters_lift`, `tensor_parallel::inference` and `llama3` selectors; `cargo check` and `cargo clippy -D warnings` on `--lib --tests --features cuda`; `cargo fmt --check`; the four `scripts/ci` contract checks.

Revert checks (each makes a test fail, which shows the tests are not vacuous): reporting decoder depth from `num_layers()` fails the 4-cache test; reusing slots `0..n` in every loop fails 5 tests (unrolled-Llama equivalence, incremental decode, batched harness, last-row, cache lengths); dropping the `kv_arch` multiplier fails its test; counting `[]` as one loop fails 6; adding an extra norm after the loops fails both exact norm tests plus the batched harness.

## 5. Learning Points and Open Items

- A model that reuses weights but not state belongs on the flat-cache path when every consumer treats `num_layers()` as a cache count. Auditing consumers before choosing model-owned state kept this PR to about 650 lines of model code.
- A cap on a product is only a cap if no factor can be zero. Check bounds on each factor that feeds a loop count.
- A test that only shows "output changed" does not pin placement. Compare against an explicit unrolled reference.
- Chat-template divergence at token 50 is a tie in the reference, not a defect, but the 64/64 raw-prompt match is the stronger evidence.
- Not verified: Metal builds and tests, the workspace-wide suite (left to CI), the paged decode backend and batched prefill (off for this family), longer contexts than the multi-turn runs, and checkpoints other than the 3B 4-bit one (including `skip_loop_final_norm: true` on a real checkpoint; it is covered only by unit tests).
- Open: tensor-parallel sharding is not supported by the generic plan, since the shard planner does not model per-loop caches.
