# Technical Report: PR #3867 - Add GLM-5 Next VLM with image and video input

**Date**: 2026-12-11
**Status**: Completed (closes #2403; follow-ups split into #3879 and #3880)
**Languages**: Rust, Python (fixture generator and oracle script), Jinja
**Risk Level**: Medium (new model family; shared code changes are a `KdaSpec` extraction in Kimi K3, one chat-template branch and `Used by:` comments)

## Executive Summary

GLM-5 Next (`model_type: glm5_next`, `Glm5NextForConditionalGeneration`, released as GLM-5.3-Flash) now loads as a VLM on `mlxcel generate` and `mlxcel-server`, with image input and native video input. The text stack combines KDA linear layers borrowed from Kimi K3, NoPE sparse MLA with a pooled top-k indexer, 4-stream HyperConnection, and sigmoid-routed MoE. On `mlx-community/GLM-5.3-Flash-4bit` (M3 Ultra) a teacher-forced 3,072-token trace disagrees with mlx-vlm on 0 of 1,345 decided positions, perplexity 6.3814 against 6.4017. Decode runs at about 4.4 tok/s with B = 1 per row, no tensor parallelism and no prompt-cache snapshot reuse.

---

## 1. Problem Statement

### 1.1 Background

#2403 asks for GLM-5 Next support. The architecture shares parts with three families mlxcel already runs: Kimi Delta Attention (KDA) from Kimi K3, HyperConnection and the limited SwiGLU MoE from DeepSeek V4, and the MLA latent decomposition from Kimi Linear. What is new is the sparse attention: a pooled indexer selects which past tokens each sparse layer attends, and some sparse layers (`shared`) reuse the previous layer's selection instead of running their own indexer. The vision side is also new: its own tower with a 2x2 downsample, a processor with a resize-then-pad canvas and temporal patching, and per-second video timestamps rendered into the prompt.

### 1.2 Existing Issues

- **No loader, config validation, or sanitize path** for `glm5_next`, including the block-FP8 sources, fused q/k/v and conv layouts, and the per-path quantization widths (5-bit dense down projection, 6-bit shared experts) in the published conversion.
- **The published chat template cannot render media.** The mlx-community conversion ships a text-only template that turns every image or video part into an "unable to process" reminder.
- **mlx-vlm cannot load the published conversion either.** Its fused `gate_up_proj` falls back to 4 bits, so even producing a reference trace needs a workaround.
- **Request text can carry special tokens.** Prompt expansion must survive injected `<|begin_of_video|>` markers rather than index out of bounds in the model worker.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Sparse selection drifts from the reference past the dense region | High | Low (0 of 464 disagreements past position 2,048 where the indexer selects) |
| KDA gate lower bound missing or wrong | High | Low (negative arm disagrees on 213 of 802 positions, so the trace detects it) |
| Injected media markers panic the worker | High | Fixed during review (`fe22f7031`) |
| Unbounded decoded video bytes on the server | High | Open at merge, cross-model; fixed later in #3882 |
| Sparse caches grow by `concatenate` and are invisible to KV accounting | Medium | Open at merge; fixed later in #3883 |

---

## 2. Technical Review

### 2.1 Security

| Issue | Severity | Status |
|-------|----------|--------|
| Media expansion counted image markers over the whole prompt but expanded only the tail after the last `<|user|>`, resetting the video-span depth there; an unclosed `<|begin_of_video|>` earlier in the prompt made the tail index past the supplied images and panic the worker | High | Fixed in `fe22f7031` |
| `index_topk = 0` reached `argpartition` with `kth = -1`; `index_topk` / `index_kpool` beyond `i32` | Low | Fixed in `fe22f7031` (refused at load) |
| Timestamp tokenizer error swallowed with `unwrap_or_default`, silently dropping tokens | Low | Fixed in `fe22f7031` (request fails) |
| Server video paths decode at source resolution with no byte budget; with `max_frames = 2048` and request-controlled `fps`, a 600 s 4K clip can decode tens of GB | High | Not fixed here (pre-existing, every model); #3879, fixed by #3882 |
| `refuse_sequence_id` and the batched-decode closure `panic!` on misuse | Low | Accepted: internal invariants, not request-reachable |

Config validation follows upstream `__post_init__` and names the field in every error: KV heads, list lengths, RoPE attention, `mla_use_nope`, `index_kpool` / `index_topk`, unknown layer kinds, a leading `shared` layer (it would have no selection to reuse), grouped routing, `num_experts_per_tok`, `scoring_func`, `hc_mult`, and zero dimensions.

### 2.2 Performance

Real checkpoint `mlx-community/GLM-5.3-Flash-4bit` on an M3 Ultra: 184.66 GB resident, load about 14 s, decode about 4.4 tok/s. Decode speed was not tuned. Two costs were known at merge:

- Sparse-layer latent and pooled index-key caches grow by `concatenate` each decode step, an O(S) copy per token. #3883 replaced this with step-grown buffers.
- Video preprocessing originally cloned every decoded clip; `fe22f7031` patchifies one temporal group at a time and borrows the frames, cutting peak host memory on long clips.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. `KimiK3DeltaAttention::from_weights` now builds a `KdaSpec` from `KimiK3TextConfig` and delegates to `from_spec`; Kimi K3 behavior is unchanged.
- **New Dependencies**: none. The release chat template (MIT, Z.ai) is bundled as `src/server/glm5_next_chat_template.jinja`.
- **Binary assets**: two safetensors fixtures (996,492 bytes in total) are declared in `scripts/ci/check_binary_assets.py` with exact ceilings (`3b9409613`).

### 2.4 Code Quality

- **Test Coverage**: `cargo test --lib glm5_next`, 41 passed, against fixtures generated by the pinned mlx-vlm (`tests/fixtures/generate_glm5_next_fixture.py`). Each core mechanism has a positive test and, where it matters, a negative arm that shows the test can fail.
- **Reuse**: KDA, `HyperConnection`, `hc_expand`, `limited_swiglu`, `LimitedSwitchGlu`, `MultiLinear`, `decompose_kv_b_proj` and the gated-delta lower bound are borrowed, and their `Used by:` comments now list Glm5Next.

---

## 3. Technical Decisions

### 3.1 Borrow Kimi K3's KDA layer through a `KdaSpec`

**Context:** GLM-5 Next's linear layers are the same KDA as Kimi K3, but the constructor took a `KimiK3TextConfig`.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Copy the KDA layer into `glm5_next.rs` | No change to Kimi K3 | Two copies of a numerically delicate layer (gate lower bound, fused conv) |
| Build a synthetic `KimiK3TextConfig` from the GLM config | No new type | Couples GLM to every field of another family's config |
| **Chosen: extract `KdaSpec` (geometry, gate options, quantization) and `from_spec`** | One implementation; the borrower states exactly what the layer needs | Small refactor of a shipped family |

**Rationale:** The KDA gate lower bound is the single most sensitive piece: the negative arm without it misses the reference by 0.69 against a 2e-3 tolerance in the unit test, and by 213 of 802 decided positions on the real checkpoint. Keeping one implementation keeps the two families from diverging on it.

### 3.2 Pooled indexer with a dense shortcut that still accumulates pools

**Context:** Each sparse layer with its own indexer pools keys `index_kpool` at a time, scores complete pools ending at or before the query, keeps the best `index_topk / index_kpool` in chronological order, and always appends the query's incomplete tail pool.

**Rationale:** While every complete pool fits in the budget, the selection is exactly the causal prefix, so the layer reports `TopkSelection::Dense` and attends densely, which avoids a gather. The pools are still accumulated during that phase, so the switch to sparse selection once the context outgrows the budget sees the same pools upstream does. `shared` layers reuse the previous sparse layer's selection; the model-level test shows a dense-shared arm misses the reference by 1.36. Attention runs in absorbed latent form (`embed_q` / `unembed_out` through `MultiLinear`), so the layer stores only the `[1, S, R]` latent.

**Trade-offs:** The latent and pool buffers grew by concatenation at merge, and their growth was not visible to the scheduler's KV accounting. #3883 addresses both.

### 3.3 Mean collapse of the HyperConnection streams

**Context:** DeepSeek V4 collapses its 4 residual streams with a learned `HyperHead` before the final norm.

**Rationale:** The GLM checkpoint has no `hc_head` keys. `final_collapse_is_the_mean_over_the_streams` pins three facts: the keys are absent, `HyperHead::from_weights` fails on them, and a first-stream collapse misses the reference. So the collapse is a mean over the streams.

### 3.4 Upstream's per-second video frame picker, not the shared sampler

**Context:** The first version used the shared `smart_nframes`, which spreads frames with linspace over the clip.

**Rationale:** The reference samples one frame per `1/fps` step in its loader and only respreads or replaces when the walk is short or long. With linspace, mlxcel fed the model different frames and different timestamp text (0.0/1.1/2.2/3.3 s instead of 0/1/2/3 s on a 4 s clip). `Glm5NextProcessor::sample_video_frame_indices` ports the picker, pinned by seven reference outputs; `--video-num-frames` keeps the exact-count path. A floor of `temporal_patch_size` frames keeps sub-second clips usable where the reference would pick none.

### 3.5 Bundle the release chat template, used only when the checkpoint's cannot render media

**Rationale:** `ChatTemplateProcessor` swaps in `GLM5_NEXT_CHAT_TEMPLATE` for the `Glm5NextVLM` family whenever the checkpoint's template lacks `<|begin_of_image|>`. A checkpoint that ships a media-capable template keeps its own. The CLI renders a native `<|video|>` part as well, so CLI and server video prompts have the same digest.

### 3.6 One span-depth walk for media expansion

**Rationale:** The fix for the worker panic walks the whole prompt once with the same depth logic used for counting, splices blocks only when a kind has no marker in the prompt (right after the last `<|user|>`, not ahead of `[gMASK]`), and bounds-checks every lookup. The same change fixed images in earlier user turns being left unexpanded. The wrapper's scatter refuses an image or video row count mismatch and names both numbers.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
config.json (glm5_next) --detection--> Glm5NextVLM, native video
        |
loading/vlm_glm5_next.rs: validate config by field, sanitize (renames, drop MTP,
        |                 block-FP8 dequant, q/k/v and conv fusion, kv_b_proj split)
        v
Glm5Next text stack, per layer:
  KDA (KimiK3DeltaAttention::from_spec)  |  sparse NoPE MLA
                                         |    indexer (full) or previous selection (shared)
  HyperConnection x4 streams, dense or sigmoid-routed MoE MLP (limited SwiGLU)
  mean over streams -> final norm -> lm_head
Vision: processor (smart_resize, bicubic resize-then-pad, patch 14 / merge 2 / temporal 2)
        -> tower (2x2 downsample, limited-SwiGLU merger) -> scatter into image/video spans
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/models/glm5_next.rs` | Text stack, config and validation, layer state (`forward_layer_state`, all recurrent, scheduler-owned) |
| `src/models/glm5_next_attention.rs` | Sparse NoPE MLA and pooled indexer |
| `src/models/glm5_next_sanitize.rs` | Weight renames, FP8 dequant, fusions, `kv_b_proj` decomposition |
| `src/models/kimi_k3.rs` | `KdaSpec` and `KimiK3DeltaAttention::from_spec` |
| `src/vision/encoders/glm5_next.rs`, `src/vision/glm5_next.rs`, `src/vision/processors/glm5_next.rs` | Vision tower, VLM wrapper and scatter, processor and frame picker |
| `src/multimodal/glm5_next_prompt.rs` | Image and video prompt expansion with per-group timestamps |
| `src/loading/vlm_glm5_next.rs`, `src/models/detection.rs`, `registry.rs`, `src/model_metadata.rs`, `src/multimodal/vlm_runtime.rs` | Loader, detection, registry and runtime wiring |
| `src/server/model_worker.rs`, `src/server/chat_template.rs`, `src/server/glm5_next_chat_template.jinja` | Server video embeddings and bundled template |
| `scripts/glm5_next_oracle_trace.py` | mlx-vlm reference arm for `examples/logit_trace`, with `--no-gate-lower-bound` |

### 4.3 Data Model Changes

None.

---

## 5. Learning Points

### 5.1 A negative arm proves the parity test can fail

**Concept:** A parity test that passes says little unless the same harness fails when the property under test is removed.

**Application in this PR:** The KDA test runs without the gate lower bound (gap 0.69), the model test runs with a dense instead of shared selection (miss of 1.36), the collapse test tries the first stream, and the real-checkpoint trace has a `--no-gate-lower-bound` arm (perplexity 54.08 against 6.38). Each one shows the check has teeth.

### 5.2 Teacher-forced traces count only decided positions

**Concept:** Comparing argmax at every position flags ties that are noise. Counting only positions where the top-two logit gap is at least 2 separates real disagreement from near-ties.

**Application in this PR:** 0 of 1,345 decided positions disagree overall, and 0 of 464 past position 2,048, which is the region where the indexer actually selects instead of attending densely.

### 5.3 Sampling policy is part of the model contract for video

**Concept:** Which frames are sampled and what timestamps are printed change the prompt. A generic sampler that produces plausible frames still changes model output.

**Application in this PR:** Porting the reference picker made the 4 s clip read `[0.0, 1.0, 2.0, 3.0]`, matching mlx-vlm.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| KDA | Kimi Delta Attention, a gated delta-rule linear attention | Linear layers of the stack |
| Pooled indexer | Scores compressed pools of keys and keeps the top pools plus the tail | Sparse attention selection |
| NoPE MLA | Multi-head latent attention without rotary position encoding | Sparse layers |
| HyperConnection | Multiple residual streams mixed per sublayer | Residual structure |

### Related PRs/Issues
- Issue #2403: this work; closed by the PR.
- Issue #3879 / PR #3882: per-request decoded-video byte budget, the cross-model gap noted here.
- Issue #3880 / PR #3883: step-grown sparse caches and the `kv_arch` arm for GLM-5 Next.
- PR #3884: pins GLM-5 Next in the decode coverage lists.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 47 |
| Lines added | +8887 |
| Lines deleted | -25 |
| Tests added | `glm5_next_tests.rs`, `vision/glm5_next_tests.rs`, `processors/glm5_next_tests.rs`, detection and CLI tests; 41 `glm5_next` lib tests |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | Text stack, vision tower, processor, prompt expansion, loader and wiring |
| Fix | 2 | Reference parity on the published conversion; reference frame picker |
| Security | 1 | Media expansion hardening and config refusals |
| Tests and tooling | 2 | mlx-vlm parity fixtures; oracle trace script |
| Documentation | 2 | `docs/supported-models.md`, `--video` help |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `e77e6f8e3` | test | add mlx-vlm parity fixture for GLM-5 Next |
| `203406a8a` | feat | add GLM-5 Next text stack, vision tower and video input |
| `71441f355` | fix | match the reference on the published GLM-5.3-Flash conversion |
| `721b2fdf6` | fix | sample video frames with the reference picker |
| `fe22f7031` | fix | harden media prompt expansion and config validation |
| `9311e2f82` | docs | list GLM-5 Next among native-video families in `--video` help |
| `3b9409613` | chore | declare the GLM-5 Next parity fixtures as binary assets |

---

## 8. Follow-up Actions

### Required
- [x] Decoded-video byte budget on every server video path (#3879, done in #3882).
- [x] Step-grown sparse caches and KV accounting (#3880, done in #3883).

### Monitoring Required
- Decode throughput on long contexts, where the indexer switches from dense to sparse selection.

### Future Improvements
- Tensor parallelism and prompt-cache snapshot reuse; rows currently run B = 1 each.
- The mlx-vlm fused `gate_up_proj` quantization bug is upstream and was not filed; the oracle script works around it with a symlinked view that mirrors the `gate_proj` quantization entries.

---

## Appendix

### A. Test Results
- `cargo test --lib glm5_next`: 41 passed. Covers KDA prefill and decode (plus the unbounded-gate arm), indexer selection with exact indices on prefill and cached paths, the dense report, the shared-selection model test, 4-layer logits for prefill, decode, chunked prefill and layer-state forward, the vision tower on 2- and 4-frame clips, processor geometry, the mean collapse, config validation errors one per field, detection of the published config with native video, and the CLI media block rendering (bin).
- Real checkpoint: `generate -p "Hello" -n 32` coherent; the shapes image described correctly; an ffmpeg `testsrc` clip gives group timestamps `[0.0, 1.0, 2.0, 3.0]` matching mlx-vlm; server text, image and video chat completions match the CLI.

### B. Performance Benchmarks
See section 2.2. Single host, not tuned.

### C. References
- Issue #2403 and the PR body and review comments of #3867.
