# Technical Report: PR #3603 - Add the DeepSeek-V4.1 text decoder (deepseek_v41)

**Date**: 2026-12-01
**Status**: PR open (closes #2386). Unit and static verification passed; no real-checkpoint validation (the smallest pack is ~239 GB and is not in the local store).
**Languages**: Rust, Python
**Risk Level**: Low

## Executive Summary

DeepSeek-V4.1 is not a configuration variant of the existing DeepSeek-V4 family. Its compressor, indexer, layer cache and cross-layer sharing are new, so this PR adds a separate `deepseek_v41` model family rather than extending `deepseek_v4`. The port follows mlx-lm for attention, compression and the indexer, and mlx-vlm for engram, because mlx-lm refuses a non-empty `engram_layer_ids` and every published checkpoint sets it. The family is wired through detection, metadata, the loader, `mlxcel arch` and the memory estimator, and 61 narrow tests cover the behaviors that can be checked without the real weights.

## 1. Problem Statement

### 1.1 Why V4 cannot be reused as-is

`deepseek_v4` pools kv with overlapping windows and uses HiSA. V4.1 pools non-overlapping groups of `ratio` tokens with rows carried across calls, adds a candidate-block layer that restricts later index layers, and shares compressed KV and top-k through explicit source-layer lists. Adding boolean flags for those behaviors to the V4 modules would leave two incompatible code paths in one file and make the V4 path harder to reason about, so the PR writes V4.1-specific compressor and indexer modules and reuses V4 only where the math is identical.

### 1.2 Engram is mandatory, and mlx-lm breaks on it

Every published pack (`deepseek-ai/DeepSeek-V4.1-Flash`, both `mlx-community` quants, `inferencerlabs` and `pipenetwork`) sets `engram_layer_ids: [1, 14]`. mlx-lm's `ModelArgs.__post_init__` raises on that field, so an mlx-lm-shaped port cannot load a real checkpoint. Engram is therefore in scope for this text issue, taken from mlx-vlm, including the n-gram hash, the gate, the token history in the cache, and a table loader that does not make the two roughly 384M-row tables resident.

## 2. Change Summary

| Area | Change |
|---|---|
| `src/models/deepseek_v41.rs`, `_config.rs`, `_block.rs` | Model, nested `text_config` merge, layer stack, forward, cache ownership through the existing `ModelOwnedSequenceState` pattern. |
| `src/models/deepseek_v41_attention.rs`, `_rope.rs` | Window plus selected-compressed attention with sinks, FP8/FP4 fake-quant, inverse RoPE, grouped `o_a`/`o_b`, trailing-64 interleaved RoPE. |
| `src/models/deepseek_v41_compress.rs`, `_indexer.rs`, `_moe.rs` | Non-overlapping pooling with pending carry, `_shared_reads`, candidate-block retention, top-k with -1 meaning none, the V4.1 router and limited SwiGLU. |
| `src/models/deepseek_v41_engram.rs`, `_engram_apply.rs`, `_engram_table.rs` | Prime layout, hash ids, gate and per-copy residual write, token history, and the row-offset offloaded table. |
| `src/models/deepseek_v41_numpy_rng.rs` | Bit-exact NumPy `SeedSequence` + PCG64 + Lemire port used for the engram multipliers. |
| `src/models/deepseek_v41_sanitize.rs`, `_fakequant.rs` | Three key layouts, fp8/fp4 repack, `wo_a` split, expert stacking, coverage validation, FP8/FP4 round trips. |
| `src/models/mod.rs`, `detection.rs`, `registry.rs`, `model_metadata.rs`, `loaded_model.rs`, `execution/memory_estimate.rs`, `distributed/tensor_parallel/inference.rs` | `ModelType::DeepSeekV41`, detection for top-level `deepseek_v41` and `deepseek_v41_text`, registry keys, loader dispatch, arch listing, memory estimate. |
| `src/models/deepseek_v4_hyper.rs` | `coefficients()` split out of `forward` without changing V4 behavior, so V4.1 can reuse the pre/post/comb math. |
| `docs/supported-models.md` | V4.1 row with the memory requirement and the not-validated caveats. |

36 files, +6046 / -12 lines.

## 3. Technical Decisions

### 3.1 Engram multipliers are a NumPy PRNG port, not a convenient hash

The reference derives one odd multiplier per (layer, lookback) from `np.random.default_rng(10007 * layer_id).integers(0, bound, size=max_ngram_size, dtype=np.int64)`. A generic 64-bit mixer produces different multipliers, which means different table rows for the same token n-gram, which means engram contributes the wrong values on every real checkpoint. The first implementation used SplitMix64 and was caught in review. The PR now ports the exact NumPy pieces the reference calls: the 4-word `SeedSequence` pool with its `hashmix`/`mix` passes, `generate_state(4, uint64)`, the PCG64 XSL RR 128/64 seeding and output, and the Lemire bounded draw with its rejection threshold. The port is pinned to golden vectors generated from numpy 2.0.2: seed-sequence states, raw PCG64 draws, and the final multiplier rows for layers 1, 14 and 20 at both published compressed vocab sizes. This is the difference between "engram is wired in" and "engram produces the reference values".

### 3.2 Offset-based engram tables instead of residency

At 2 bits the checkpoint is still about 239 GB, and the engram tables dominate it. `MLXCEL_ENGRAM_OFFLOAD=1` parses the safetensors header and reads only the rows a step needs, with their scales and biases, from the shard by byte offset, dequantizing on the host side. The resident path remains the default for hosts that can hold the tables. Because the offloaded path turns a model file into an input parser, it was the security focus of this PR (section 3.5).

### 3.3 Three key layouts normalize to one map

Real packs arrive in three shapes: native DeepSeek names, mlx-lm converted `model.*`/`lm_head.*`, and the mlx-vlm layout used by `mlx-community/DeepSeek-V4.1-Flash-MLX-2bit`, which is `language_model.*` plus top-level `vision.*`, `aligner.*`, `image_*` and `mtp.*`. mlx-lm's sanitize handles only the first two, so it cannot load the mlx-community pack even aside from engram. The V4.1 sanitize accepts all three, strips `language_model.`, and drops vision, aligner and MTP for the text model. The test compares the three layouts at the key, shape and value level, so a layout that rewrote a tensor would fail.

### 3.4 Fake-quant is matched, not skipped

mlx-lm notes that skipping the FP8/FP4 round trips is more precise but diverges from the reference. The PR implements the round trips once and both the attention KV path and the compressor/indexer paths use them. The tests pin e4m3 rounding, subnormal steps, saturation and the e2m1 threshold table against hand-computed values.

### 3.5 Safetensors parsing was hardened before merge

The first offloaded-table implementation trusted the header: shape entries were cast with `as i32` after `unwrap_or(0)`, row widths and byte counts were multiplied without checks, and `data_offsets` were never compared against the file length or the declared extent. A malformed shard could panic on overflow, allocate on a bogus width, read past the file, or pass bad dims across the MLX FFI. The merge-blocking fix validates header length, integer and positive dims, exact offset extent against the file, scale/bias row counts, and uses checked arithmetic. Shard names from `model.safetensors.index.json` are rejected when absolute or containing `..`, and each layer's table is checked at load to be large enough for its hash-id range. Offline tests cover each rejection.

## 4. Verification

Narrow and static checks passed in the worktree: `cargo test --lib models::deepseek_v41` (61 tests), `models::detection` (109), `models::deepseek_v4` (111), `models::registry` (22), `models::metadata_tests` (4), `cargo check --lib --tests`, `cargo clippy --lib --tests -- -D warnings`, `cargo fmt --all -- --check`, `scripts/ci/check_cross_repo_refs.py` and `scripts/ci/check_used_by.py`. Detection is covered for a top-level VLM config routed to the text model and for a text-only export. The compressor test proves chunked prefill equals one-shot prefill, `_shared_reads` is checked against the published layer lists, candidate selection is checked to always keep the newest block, and engram ids are checked against a committed golden and an independent integer implementation.

## 5. What Remains Unverified

No real checkpoint was loaded. The smallest pack, `mlx-community/DeepSeek-V4.1-Flash-MLX-2bit`, is about 239 GB and was not downloaded. Unverified: coherent greedy generation, `mlxcel arch` on a real pack, greedy parity against `mlx_vlm.generate --temp 0` including a prompt over 4096 tokens, and an `mlxcel-server` smoke test. The residual risks that remain after review are the resident engram table's row count not being cross-checked against `engram_num_embeddings`, a malformed fp8 tile scale surfacing as an MLX error rather than a Rust error, and no upper bound on engram config values, which a hostile config could use for a slow prime-table build. Engram ids still depend on the shipped `engram_token_map.json` matching the config; derivation from `tokenizer.json` is approximate.

## 6. Learning Points

A model family that looks like a config variant can still be a new family once its cache, its cross-layer sharing and its mandatory side tables differ. Porting the reference's PRNG is part of porting the reference, not an incidental detail, and a self-consistent test with the wrong PRNG will pass and still be wrong. Any path that turns a model file into an input parser needs the same bounds and overflow discipline as a network parser, and that review is cheapest before the first merge.
