# Technical Report: PR #3865 - Verify Granite Docling against upstream fixtures and real checkpoints

**Date**: 2026-12-10
**Status**: Open draft at the time of writing (closes #3229)
**Languages**: Rust, JSON
**Risk Level**: Low (tests, fixtures and one loader refinement; no change to any numeric path)

## Executive Summary

The `granite_docling` runtime landed in #3640, but the acceptance items of #3229 that prove it matches upstream were still open. This PR commits the published `config.json` of both checkpoints as fixtures, splits config validation into a testable `parse_config`, checks the `dense_*` tile grid, `pixel_shuffle` and the sine-cosine table against mlx-vlm 4a59281a, and adds end-to-end tests on a tiny model. It also records a real-checkpoint comparison on GB10: the 500M checkpoint is token-exact for all 566 generated ids, and the 2B checkpoint matches 562 of 564 ids, the one divergence being a bf16 tie that realigns afterwards. The loader no longer materializes the unused `connector.fine.*` tensors.

## 1. Problem Statement

#3640 shipped the vision tower, the coarse connector and DeepStack injection into the shared Granite decoder, but verified them mostly against self-consistency. Four things were missing for #3229 to close:

- No test read the real published configs, so a width, depth, tap list or `rope_theta` that was wrong for one revision would pass. The 2B and 500M checkpoints differ in every one of them (text 2048x24 against 1024x28, vision 1152x27 against 768x12, scale factor 2 against 4, 256 against 64 tokens per tile, taps [8,16,24] against [3,7,10]).
- The tile grid rule, `pixel_shuffle` and the position table had no reference values from the upstream implementation.
- No test showed that image positions go through the same decoder state machinery as text: chunked prefill, feature-cache hits, and DeepStack actually being consulted.
- No run compared generated ids with mlx-vlm on a real page, and the claim that dropping the tied `lm_head` of the 2B is lossless was unchecked.

`rope_theta` is the sharpest trap: the top-level value is null and the real 1e7 sits in `text_config.rope_parameters`, while the upstream `config.py` default of 1e4 is wrong for these checkpoints.

## 2. Technical Decisions

### 2.1 Keep the module layout from #3640

Issue #3229 proposed `src/vision/connectors/`. The tower and coarse connector stay in `src/vision/granite_docling_tower.rs`. Moving them would touch files this PR does not otherwise need and would obscure the test additions. The cost is a layout that differs from the issue text, noted in the PR body.

### 2.2 Split `parse_config` out of the loader

Validation previously ran inside the load path that needs weights on disk. `parse_config` takes the JSON and returns the validated config, so the two real configs can be committed under `tests/fixtures/granite_docling/ref/` (2B, rev 1188de9c) and `ref-500m/` (rev 5c755096) and asserted field by field. Three malformed inputs are tested as load errors: `out_hidden_size` not matching the text width, a density router without `use_fine_route`, and a `scale_factor` that does not divide the patch grid.

### 2.3 Fixtures generated from the oracle, not from mlxcel

`connector_reference.json` was produced from mlx-vlm 4a59281a `vision.py` (pixel_shuffle at scale 2 and 4, sine-cosine table), and the `dense_*` grid is checked on eight page sizes against `get_tile_grid` with each published `processor_config.json`. A fixture produced by mlxcel itself would only freeze current behaviour.

### 2.4 Tiny end-to-end model mirroring upstream `TestModels.granite_docling`

A real tower with two taps and a small decoder gives checks that need no checkpoint: chunked prefill [1, 3, 5] equals one prefill, a feature-cache hit gives identical logits, and zeroing DeepStack changes the image-position logits (so the taps are genuinely consulted). A plain Granite decoder fed through the token path, the no-tap path and an all-zero tap gives bit-identical logits, which shows the extra embedding channels are inert when unused.

### 2.5 Do not materialize `connector.fine.*`

The fine route is out of scope. The loader now skips those tensors instead of loading them, saving memory and avoiding a silent dependency on tensors nothing reads. The tied `lm_head` of the 2B is still dropped, and the bitwise check below is what justifies it.

## 3. Real-Checkpoint Results

Setup: GB10 CUDA, `MLX_ENABLE_TF32=0`, page `docling_technical_report_p1.png` (13 tiles of 512x512), prompt `<doclang>`, greedy, `-n 4096`, ids compared through `MLXCEL_PRINT_TOKEN_IDS`. Oracle: Blaizzy/mlx-vlm 4a59281a with mlx 0.32.5.

| Check | 500M | 2B |
|-------|------|----|
| Prompt ids | equal (872) | equal (3368) |
| Generated ids (EOS excluded) | 566/566 equal | 562/564 equal |

- **The 2B divergence** is at step 116, "Lokesh" against "Lohesh". mlx-vlm's own bf16 forward scores both candidates 17.375, so the argmax is a tie broken by evaluation order. In f32 the oracle token leads by 0.17. Every later id realigns, which is what a tie looks like and what a real numeric bug does not. Consistent with the reduction-order contract (#932): per-op parity and greedy exactness gate, accumulated drift is recorded.
- **Server equals CLI.** `mlxcel-server` with an `image_url` data URL returned exactly the CLI output (564 tokens) on two requests.
- **Tied head.** The 2B `lm_head.weight` equals `model.text_model.embed_tokens.weight` bitwise (0 of 274,022,400 elements differ), so dropping it under `tie_word_embeddings` is lossless.

## 4. Change Summary

| Item | Value |
|------|-------|
| Files changed | 8 (commit 719480aea) |
| Lines added | +967 / -5 |
| New fixtures | 2 configs, 1 connector reference JSON |
| Tests | `granite_docling` filter 23 passed (includes 3 tokenizer-fixture tests gated on `MLXCEL_TEST_GRANITE_DOCLING_TOKENIZER`); `docling` 22 and `granite` 98 passed |
| Gates | clippy `--lib --tests -D warnings`, `cargo fmt --check`, `check_used_by.py` clean; `mlxcel arch --json` lists `granite_docling` |

Changed areas: `src/loading/vlm_granite_docling.rs` (parse_config split, fine tensors skipped), `src/vision/granite_docling_tests.rs`, `src/vision/granite_docling_tower_tests.rs`, `src/vision/processors/granite_docling_tests.rs`, `tests/fixtures/granite_docling/`, and one line in `docs/supported-models.md`.

## 5. Follow-up and Unverified Areas

- Only one page was run end to end on real checkpoints. Other layouts (tables, multi-column) exercise the same code but were not compared id by id.
- The tie at step 116 is argued from the oracle's own scores; no test pins it. A future f32 reference run would turn the argument into a fixture.
- Fine route, density router, mtp heads and tool calling stay out of scope; their tensors load or drop without error.
- Related: #3640 (the port), #3229 (this issue), #932 (reduction-order contract).
