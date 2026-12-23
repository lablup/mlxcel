# Technical Report: PR #3533 - Support the LiquidAI d1-omni-600M decision model (issue #2368)

**Date**: 2026-11-29
**Status**: Written before the squash merge and included in it. 6 commits, 35 files. Validated on a GB10 (CUDA) host against mlx-vlm 0.8.1 on `mlx-cuda-13` with `MLX_ENABLE_TF32=0` on both sides; Metal and the `-MLX-fp16` export were not run.
**Languages**: Rust
**Risk Level**: Medium (a new decision family, but it adds opt-in paths to shared LFM2 and Nemotron-H Nano Omni audio code; every shared change is additive or off by default)

## Executive Summary

`model_type: d1_omni` (`LiquidAI/d1-omni-600M`, plus the `-MLX-8bit` export) now loads as a decision model over text, images or speech and serves `mlxcel decide` and `POST /v1/decisions`. A bidirectional LFM2 trunk reads an optional media prefix (SigLIP2 image features or FastConformer speech features) in front of the text, and the decision head from the Laya port (#3514) scores the option markers. On the f32 checkpoint every fixture probability is within 2.1e-6 of mlx-vlm (README text, mixed text, cats image, speech), and the 8-bit export keeps every argmax.

## 1. Problem Statement

- **No loader arm.** `d1_omni` was unknown to the decision loader and to `mlxcel generate`.
- **Trunk rules the LFM2 stack lacked.** Media-prefix queries must not attend to text keys, and the centred conv's right tap at the last media position must not read the first text position.
- **Speech did not match upstream.** The first port answered 0.019 where upstream answers 0.9999. mlxcel's Nemotron audio front end uses a periodic Hann window and a different frame count, and its subsampling convolutions drop their biases. Current mlx-vlm and both checkpoints use a symmetric window and biases.
- **The head had to be shared.** The chain ran #2363 first so that this issue could reuse Laya's head instead of writing a second one.

## 2. Technical Decisions

### 2.1 Reuse the Laya head unchanged

`DecisionHead`, `MarkerScorer`, `MarkerBatch`, `add_type_embedding`, `option_bucket` and `sanitize_marker_head` from `src/decision/marker_head.rs` are used as is, over the text slice of the trunk output. Laya behavior that upstream d1-omni does not share was left out on purpose: temperatures are not clamped, `confidence` is the argmax probability rather than Laya's entropy measure, and image and audio rows are not calibrated. The 8-bit export quantizes `head.head.*`, so those weights are dequantized once at load through `UnifiedLinear`, which also checks their shapes.

### 2.2 Additive LFM2 changes, opt-in audio changes

| Area | Change | Effect on existing users |
|---|---|---|
| `src/models/lfm2_media_prefix.rs` | new `Lfm2Model` methods: prefix-block mask, gated conv tap, `media_prefix_state`, `forward_embeds_after_media_prefix` | none; only d1-omni calls them, so the LFM2 logit trace was not needed |
| Nemotron feature extractor | `with_mlx_audio_stft()`: symmetric window, `1 + len / hop` frames | off by default |
| Nemotron audio config | `subsampling_conv_bias` | default false |
| Nemotron subsampling linear | reads the encoder's quantization instead of hardcoded 64/4 | identical for the released 4-bit export |

The Nemotron model itself keeps the old window and the missing biases. That is now a known divergence from upstream, recorded for a separate issue.

### 2.3 Encode a shared media prefix once

The first version reran the media prefix for every question. An image prefix can be around 2800 positions against an 896-position text budget, so multi-question image requests did several times the trunk work. Review ported upstream's `prefix_state` / `after`: the prefix runs once, its attention keys and values and the conv tap input are kept, and each batch tiles that state and runs only its text. The cats parity gap fell from 5.5e-6 to 1.5e-6, because upstream shares the prefix the same way.

### 2.4 Bound media before the towers run

Security review moved request checks ahead of the vision and audio towers (`media_plan`): exclusivity, image shape, lengths, then the rows and `MAX_REQUEST_TOKENS`. A very narrow strip (past about 256:1) keeps a 32 px short side while its long side grows, so a tiny PNG could become one crop of about 40000 patches. Such images are now a 400. Non-finite audio is a 400 rather than a NaN answer that surfaced as a 500.

### 2.5 Where the port follows upstream instead of the issue body

The batch budget is 16384 positions with no row padded past twice its length (the body said 65536). In-memory images are not EXIF-rotated; paths and URLs are, as upstream's `load_image` does.

## 3. Change Summary

- `src/decision/d1_omni/` (`mod.rs`, `trunk.rs`, `prompt.rs`, `vision.rs`, `audio.rs`, `rows.rs`, with tests beside each): the scorer.
- `src/decision/loader.rs`, `src/models/detection.rs`: loader arm and `generate` refusal.
- `src/models/lfm2_media_prefix.rs`, `src/audio/nemotron_h_nano_omni/`: the shared additions above.
- `src/test_support/checkpoint_serial.rs`: a lock the d1-omni and Laya checkpoint tests take, because two of them on parallel threads abort the CUDA binary (`cudaStreamEndCapture`).
- Fixtures: `tests/fixtures/decision/d1_omni_parity.json` and its generator, `tests/fixtures/audio/speech.flac` with a README carrying its LibriSpeech CC BY 4.0 attribution.
- Docs: `docs/decisions.md` (including the new 400 limits), `docs/supported-models.md`.

## 4. Verification

- Parity (f32, max abs gap of unrounded probabilities): README text 9.2e-7, mixed text 2.1e-6, cats 1.5e-6, speech 7.0e-10; bound 1e-4. Speech log-mel 1.2e-5. Prompt ids and markers are exact for 11 cases; image layouts and resize are bit-exact.
- 8-bit: same argmax, 4.2e-3 from the f32 answers.
- End to end on the final release build: text, image-only and audio-only requests succeed through `mlxcel decide` and `POST /v1/decisions`, and images plus audio returns 400 with the exclusivity message. With `MLX_ENABLE_TF32=0` the CLI reproduces the fixture's cats answers exactly. Under CUDA's default TF32 GEMMs they move by about 4e-3; that comes from the runtime's GEMM precision, not from the port.
- Revert checks fail their tests for the prefix block, gated tap, subsampling bias, loader arm, escape and shared-prefix tap.
- `decision::`, `models::lfm2`, Nemotron audio, detection and `modernbert`: 332 pass with `--test-threads=1`.

## 5. Not Verified / Follow-ups

- Metal and the `-MLX-fp16` export.
- mlxcel's default Nemotron-H Nano Omni audio path still diverges from current mlx-vlm (window and subsampling biases). Needs its own parity issue.
- A misshaped trunk, vision or audio tensor still aborts at the first forward, because those shared loaders do not check shapes.
- Wide parallel GPU test selections can still hit the CUDA capture abort; run checkpoint tests with `--test-threads=1`.

## 6. Learning Points

- A saturated parity fixture can hide a real front-end bug. The window revert passed the speech parity test, so a direct log-mel check was added.
- When CUDA numbers drift a few 1e-3 from a fixture, check `MLX_ENABLE_TF32` before suspecting the model code.
