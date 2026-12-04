# Technical Report: PR #3716 - feat(decision): add LFM3 d1 decision models

**Date**: 2026-12-03
**Status**: Implemented, open PR (pre-merge; closes #3218)
**Languages**: Rust, Markdown
**Risk Level**: Medium

---

## Executive Summary

LiquidAI's LFM3-based d1 checkpoints, `d1-2B` and `d1-Omni-2B`, share the `lfm3_vl` and `lfm3_omni` model types and declare `D1Model`. Before this PR, the generation loaders refused them correctly but nothing answered them. The PR adds two `DecisionModel` implementations behind the typed decision API from #2343: config validation, the System One ChatML prompt, option aliases, set packing and the set-attention mask, bucket calibration, and the option readout. It reuses the LFM3-VL tower and projector from #3208 and the LFM3-Omni audio stack from #3216, and adds a hidden-only masked forward on `Lfm3Model` without touching the generation path. Verification on the bf16 checkpoints found two real defects, both fixed here: a test that asserted cross-question isolation that upstream's set mask does not provide across layers, and an LFM3-Audio downsampler that did not relayout raw-HF convolution kernels, which aborted the d1-Omni audio path. On the real checkpoints, d1-2B and d1-Omni both read a test image correctly, d1-Omni separates a speech clip from a tone clip by a wide margin, and the refund example answers true at 0.9863.

---

## 1. Problem Statement

### 1.1 Background

d1 answers named `choice`, `score` and `bool` questions about a text, image or audio state in one forward pass per group of questions and reads probabilities at answer slots. Nothing is decoded. `LiquidAI/d1-2B` uses the LFM3-VL backbone with images; `LiquidAI/d1-Omni-2B` uses the LFM3-Omni backbone with images and audio. Both declare `architectures: ["D1Model"]` and must not run through the generation loader.

### 1.2 Existing Issues

- **Issue 1**: No decision arm existed for either checkpoint, so `mlxcel decide` reported that the path was not a decision checkpoint.
- **Issue 2**: The d1 config keys (`d1_attention`, `d1_set_size`, `d1_codes`, `d1_numbers`, `d1_vision_max_pixels`, `d1_box_edges`, `d1_prompt`) and the calibration buckets had no parser.
- **Issue 3**: The set-attention mask needs a hidden-only forward with a per-layer-kind additive mask; the generation forward could not carry it.
- **Issue 4**: Real-checkpoint verification exposed an LFM3-Audio loader gap: raw-HF convolution kernels were loaded without the OIHW to OHWI relayout, so the d1-Omni audio encoder aborted on its first convolution.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Set mask is applied to the wrong layer kinds | High | Medium |
| Option aliases collide on one token | High | Medium |
| Calibration bucket chosen wrong | Medium | Medium |
| Raw-HF audio kernels keep the wrong layout | High | Medium (found) |
| d1 checkpoints still reachable through generation | Medium | Low |

---

## 2. Technical Review

### 2.1 Security

The change adds no network authentication surface. Config validation names the offending key and value. A `causal` `d1_attention` is refused at load. Option codes that collide on one token fall back to the upstream fallback pool, and a token gap is an internal error rather than an out-of-range read. Audio codes are range-checked before the codebook embedding. The shared layer still validates state, media, question type and criteria before `predict`.

**Checklist:**
- [x] Input validation (config keys, set size, calibration buckets, token gaps)
- [x] No new authentication or authorization surface
- [x] No data encryption surface touched
- [x] Errors name keys, counts and ranges; no state or media contents logged

**Issues Found:** none in the new surface; the audio loader gap is recorded above.

### 2.2 Performance

Groups run sequentially; batched multi-row prefill is not required by this issue. Media is encoded once per request. No throughput numbers are claimed.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. Two new `DecisionKind` arms and two new loader entry points; generation behaviour is unchanged.
- **New Dependencies**: none.
- **Compatibility**: CUDA verified on spark-102. Metal and Apple Silicon are not verified. The audio relayout is idempotent on the MLX conversions.

### 2.4 Code Quality

- **Test Coverage**: 47 `d1_lfm3` tests and 230 decision tests pass, plus 13 `lfm3_tests` (3 ignored). The set-mask matrix is tested directly; a one-layer model test pins group isolation; config, prompt, alias, packing, calibration and readout each have tests.
- **Code Complexity**: the module is split by concern; media encoding reuses the LFM3-VL and LFM3-Omni types instead of copying them.
- **Technical Debt**: one prompt and calibration observation remains, noted under Follow-up.

---

## 3. Technical Decisions

### 3.1 Reuse the parent media encoders

d1-2B loads `Lfm3VlModel`; d1-Omni loads `Lfm3OmniModel`. The decision module takes the tower, projector and audio encoder from them. A second copy would diverge from the generation path.

### 3.2 Hidden-only masked forward on `Lfm3Model`

`forward_hidden_with_layer_masks` takes one optional additive mask per layer kind. Full-attention layers get the set mask, sliding layers stay windowed causal, and convolution layers stay causal, matching upstream's `set_masks`. The generation forward is untouched.

### 3.3 One-layer model for the isolation test

The set mask allows the state to read every question and every question to read the state. Across two or more layers the state is therefore a channel from an earlier question to a later one, which is upstream's own behaviour. The model-level isolation test uses a one-layer model, where no such channel exists; the mask matrix itself is asserted directly for the multi-group case.

### 3.4 Relayout raw-HF audio kernels at load

The MLX conversions already hold `(O, kh, kw, I)` and a two-dimensional `lin_out`. Raw HF exports hold `(O, I, kh, kw)` and a 1x1 `lin_out`. The sanitizer detects the layout from the shape and transposes or reshapes only when needed, so both layouts load and the rule is idempotent.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
Before: lfm3_vl / lfm3_omni with D1Model -> refused for generation, no decision path

After:  detection "lfm3_vl" | "lfm3_omni" + D1Model marker
          -> decision/loader.rs: D1Lfm3Vl | D1Lfm3Omni
          -> decision/d1_lfm3/ (config, prompt, pack, readout, calibration, media)
               -> vision/lfm3_vl.rs (tower and projector)
               -> models/lfm3_omni.rs (audio encoder and projector)
               -> models/lfm3.rs (forward_hidden_with_layer_masks)
```

### 4.2 Key Code Changes

**File: `src/decision/d1_lfm3/pack.rs`**: `pack_set` groups questions by `d1_set_size` and `full_set_mask` builds `(q < s) | (k < s) | (g[q] == g[k])`.

**File: `src/decision/d1_lfm3/prompt.rs`**: the ChatML prefix and per-question suffix, option codes, single-token aliases and the fallback pool.

**File: `src/decision/d1_lfm3/readout.rs`**: option logits from the tied head in f32, best-form scoring, calibration and softmax.

**File: `src/decision/d1_lfm3/media.rs`**: tokenizer, picture cap and the image and audio encoders.

**File: `src/models/lfm3.rs`**: `Lfm3LayerMasks` and `forward_hidden_with_layer_masks`.

**File: `src/audio/lfm3_audio/mod.rs`**: `relayout_audio_convs`, the idempotent downsampler relayout.

### 4.3 Data Model Changes

None.

---

## 5. Learning Points

### 5.1 The set mask is not per-question isolation

**Concept:** In one layer the mask blocks an earlier question from a later one. In a multi-layer stack the state carries information between questions by design, so a model-output isolation assertion only holds for one layer.

**Application:** the integration test uses one full-attention layer; the mask matrix is tested directly for the multi-group shape.

### 5.2 Layout detection must be shape-driven

**Concept:** The same checkpoint family ships in two layouts: raw HF and MLX conversions. A transform keyed on a key prefix misses the renamed canonical layout; a shape-driven transform catches both and is idempotent.

**Application:** the audio downsampler relayout checks the weight shape, not the key prefix.

---

## 6. Further Learning

### Key Terms

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| set attention | Full-attention mask over packed question groups | d1's one-pass readout |
| answer slot | The suffix's last token | Where probabilities are read |
| option alias | A single token per option code | Readout addressing |
| calibration bucket | Per-question-shape temperature | Softmax scaling |

### Related PRs/Issues

- Issue #2343 / PR #3247: typed decision API.
- Issue #3282: d1-3B on LFM2-VL, the implementation precedent.
- Issue #3208 / PR #3605: LFM3-VL backbone for d1-2B.
- Issue #3216 / PR #3621: LFM3-Omni backbone for d1-Omni-2B.
- Blaizzy/mlx-vlm PR #2611 (`29e033ae`): upstream reference implementation.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 27 |
| Lines added | +3314 |
| Lines deleted | -10 |
| Tests added | 47 `d1_lfm3` tests plus the set-mask test |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Decision runtime | 12 | Config, prompt, pack, readout, calibration, media, tests |
| Model forward | 3 | Masked hidden forward and tests |
| Loading and registration | 6 | Decision loader arms, LFM3-VL and LFM3-Omni decision entry points |
| Audio loader fix | 1 | Idempotent downsampler relayout |
| Documentation and NOTICE | 3 | decisions, supported models, attribution |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `6520e23b4` | feat | feat(decision): add LFM3 d1 decision models |
| `c42961de3` | fix | fix(models): relayout raw-HF LFM3 audio downsampler convs |

---

## 8. Follow-up Actions

### Required

- [ ] Generate numeric parity fixtures against mlx-vlm on Apple Silicon: the README ticket example at `set_size` 16 and 1, the COCO two-cats picture, and one audio clip on d1-Omni, with probabilities within 1e-4.
- [ ] Exercise `POST /v1/decisions` end to end over HTTP.
- [ ] Verify Metal on Apple Silicon.

### Monitoring Required

- The d1-Omni direct bool question lands near 0.5 on both test clips while the three-way choice separates them. Watch whether real users need a calibration bucket or a prompt hint for bare yes/no questions.

### Future Improvements

- Multiple choice, typed reads, estimates, boxes, video and spoken questions remain out of scope and are refused.

---

## Appendix: Verification

```bash
cargo test --profile test-fast --features cuda --lib decision -- --test-threads=1   # 230 passed
cargo test --profile test-fast --features cuda --lib d1_lfm3 -- --test-threads=1    # 47 passed
cargo test --profile test-fast --features cuda --lib lfm3_tests -- --test-threads=1 # 13 passed, 3 ignored
cargo clippy --profile test-fast --lib --tests -- -D warnings
cargo fmt --all -- --check
```

Real-checkpoint checks on the bf16 checkpoints under `gpu-lock` with CUDA:

- d1-2B bool: the refund example answers true at 0.9863.
- d1-2B image choice: `square` 0.9979 against `circle` 0.0021.
- d1-Omni image choice: `square` 0.9858.
- d1-Omni audio choice on `speech.flac`: `speech` 0.7505, `music` 0.1436, `silence` 0.1059.
- d1-Omni audio choice on `tone.flac`: `silence` 0.7163, `speech` 0.1759, `music` 0.1078.
- d1-2B audio is refused by the shared gate; `generate -m models/d1-2b` fails with the d1 refusal.
