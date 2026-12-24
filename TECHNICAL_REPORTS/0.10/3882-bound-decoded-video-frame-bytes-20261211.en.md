# Technical Report: PR #3882 - Bound decoded video frame bytes on every server video path

**Date**: 2026-12-11
**Status**: Completed (closes #3879)
**Languages**: Rust
**Risk Level**: Medium (request-path change on every server video family; downscaled frames differ slightly in pixel values)

## Executive Summary

Every server video path now decodes under one per-request budget of decoded-frame bytes, `--max-video-decode-bytes` (env `MLXCEL_VIDEO_MAX_DECODE_BYTES`, default 4 GiB), on `mlxcel serve` and `mlxcel-server`. Before this, a single GLM-5.3-Flash request of 2048 4K frames could ask for about 68 GB. Each clip reserves `frames * w * h * 4` bytes before ffmpeg starts. Five families also downscale oversized frames inside ffmpeg, but only to a size that leaves their processor's layout unchanged. The ffmpeg output is held to the planned stream, frame count, frame size and bit depth. A refusal is HTTP 400 with code `video_decode_budget_exceeded`.

---

## 1. Problem Statement

### 1.1 Background

The security review of #3867 (GLM-5 Next) found that server video paths decode sampled frames at source resolution with no limit on total decoded bytes (`max_decoded_bytes = None`). The probe caps `MLXCEL_VIDEO_MAX_PIXELS` and `MLXCEL_VIDEO_MAX_DURATION_SEC` bound the size of one frame and the length of one clip, not their product. With a checkpoint `max_frames` of 2048 and a request-controlled `fps`, one request could make the server hold tens of GB of RGBA frames. The issue was filed as #3879, a pre-existing gap across all video families.

### 1.2 Existing Issues

- **No product bound.** Frame count times frame size was unbounded per request, and several clips in one request added up.
- **Frames decoded far larger than needed.** Families such as Qwen-VL and Kimi-VL resize every frame under a pixel ceiling, so decoding a 4K source at full size wastes memory the processor discards.
- **The probe is not what ffmpeg decodes.** Found during review: ffmpeg's default stream choice, mid-stream resolution changes and high bit-depth output can each make the decoded bytes exceed what the probe measured.
- **Per-family decode lived inside `model_worker.rs`**, so it could not be tested without loading weights.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A single request exhausts host memory | High | High before this PR for any server with a video-capable model |
| Downscale changes the processor's grid and so the model input | High | Fixed during review (`f8bc179ec`) |
| Downscale squashes rotated (portrait) clips | Medium | Fixed during review (`f8bc179ec`) |
| ffmpeg decodes a larger stream, extra frames, or 16-bit pixels than charged | High | Fixed during review (`90cba6011`) |
| Legitimate long clips refused under the default | Medium | Low for downscaling families; the 4 GiB default can be raised by flag or env |

---

## 2. Technical Review

### 2.1 Security

| Issue | Severity | Status |
|-------|----------|--------|
| Unbounded decoded-frame bytes per request (#3879) | High | Fixed in `ed6929cb1` |
| Container with a tiny probed first video stream and a larger default-disposition stream: probe and budget pass at the tiny size, ffmpeg decodes the large one (reproduced: 32x32 probed, 1024x1024 decoded). Also affected the source-size paths | High | Fixed in `90cba6011` (`-map 0:v:0`) |
| Mid-stream resolution change re-initializes the filter graph and restarts `select`'s counter, emitting planned indices again (reproduced: 3 frames for 2 planned) | High | Fixed in `90cba6011` (PNG reader refuses extra and oversized frames before decoding them, then kills and reaps ffmpeg) |
| 10-bit source makes ffmpeg emit 16-bit PNG, 6 or 8 bytes per pixel against 4 charged | Medium | Fixed in `90cba6011` (narrowed to 8-bit) |
| Sampled path reserved `nframes` while ffmpeg received `indices.len()` | Low | Fixed in `90cba6011` |

Reviewed with no change: the reservation runs before ffmpeg on every path; arithmetic overflow refuses; the geometry fallback charges source size; the `scale` and `select` filters only interpolate integers, so there is no filter-injection surface; probe-to-decode TOCTOU no longer matters for memory because the reader enforces the plan; the refusal message drops the worker's server-side path prefix.

### 2.2 Performance

- A 1920x1080 clip under a 448x448 processor target now decodes at 597x336 and is charged at that size, so memory and PNG transfer per frame drop accordingly.
- The geometry search tries at most 61 constant-time layout pairs per clip.
- No throughput benchmark was run. The manual 600 s 4K GLM-5.3-Flash request was not run either.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: requests whose decoded frames exceed 4 GiB after downscaling are now refused with 400. `VideoFrameKnobs::load_source` now requires a `DecodeControl` (internal API).
- **Behavior change**: downscaled frames differ slightly in pixel values from a full-size decode followed by the processor's resize (ffmpeg `area` scaling first). The grid is preserved; numeric parity with the reference holds only for frames under the target.
- **Unchanged**: frame sampling, the probe caps, and the CLI (`mlxcel generate` / `predict`). Inkling keeps its existing 512 MiB pair budget.
- **New Dependencies**: none.

### 2.4 Code Quality

- **Test Coverage**: per-family refusals on a synthetic clip, budget arithmetic, the 1080p downscale, a layout sweep over every family and orientation, the Kimi-VL 1080p grid, a rotated-clip decode, six reader and mapping guard tests (two ffmpeg fixtures fail with the guards removed), route classification to 400, and flag parsing in both binaries. The scoped run passed 1136 tests with `MLXCEL_TEST_VIDEO=1` and `--include-ignored`.
- **Structure**: per-family decode moved from `model_worker.rs` (-311 lines) to `server/video_decode.rs`, so each family path is testable without weights.

---

## 3. Technical Decisions

### 3.1 One request-wide byte budget, reserved before ffmpeg starts

**Context:** The bound must cover every clip in a request, including the chat video-to-frames fallback that decodes on the blocking pool.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Lower the probe caps (pixels or duration) | No new mechanism | Still no product bound; hurts legitimate clips of either kind |
| Cap the frame count | Simple | Does not account for resolution or multiple clips |
| Count bytes as frames arrive | Exact | The memory is already allocated when the check fires |
| **Chosen: `VideoDecodeBudget`, reserve `frames * w * h * 4` per clip after sampling is planned** | Refuses before any decode; one counter across clips and threads | Charges the RGBA worst case |

**Rationale:** Cloning the budget shares the counter, so the blocking-pool hop still charges one total. A refused clip reserves nothing. The refusal text starts with fixed words that the HTTP layer keys on to return 400, since the worker reports errors as strings.

### 3.2 Downscale in ffmpeg, but only when the processor's layout is unchanged

**Context:** GLM-5 Next, Qwen-VL, Kimi-VL, LFM3-VL and LFM3-Omni resize frames under a pixel ceiling anyway. Decoding at a smaller size saves memory, but an area target alone cannot promise the same model input.

**Rationale:** The target is twice the processor's pixel ceiling, so the processor still resizes from a frame of the source aspect. The first version stopped there, and review found grids drifting: Kimi-VL floors its patch count, so 1920x1080 moved from a 42x24 to a 43x24 merged grid (about 11% of downscaled sizes drifted), and Qwen-VL, GLM-5 Next and LFM3 drifted at 0.2 to 1.7% of off-ratio sizes. `DecodeControl` now takes an optional `FrameGeometry`, the family's own layout function (MoonViT crop, Qwen `smart_resize`, GLM-5 Next geometry, LFM3 video target size). The decoder accepts a downscaled size only when its layout matches the source's in both orientations, tries larger sizes upward from the target, and otherwise decodes at source size, still budgeted.

**Trade-offs:** Pixel values of downscaled frames differ slightly from a full-size decode. Families without a pixel ceiling (Gemma 4, Gemma 4 Unified, LLaVA OneVision, the chat fallback) decode at source size under the budget.

### 3.3 Scale on the frame ffmpeg delivers, not the probed size

**Context:** ffprobe reports the coded size; ffmpeg applies the container rotation before `-vf`. A fixed `scale=W:H` forced a 1080x1920 portrait frame into 597x336.

**Rationale:** The scale filter puts the long edge on whichever axis is longer in the frame it receives, so the frame keeps its display orientation at the same charged area.

### 3.4 Enforce the plan in the reader, not only in the probe

**Rationale:** The budget is computed from the probe, so anything that makes ffmpeg emit more than probed defeats it. Three fixes close that: `-map 0:v:0` selects the stream `ffprobe -select_streams v:0` measured; the PNG reader checks each frame's IHDR before decoding it and refuses a frame beyond `indices.len()` or larger than planned; frames wider than 8 bits per channel are narrowed so held bytes match the 4 charged. This also makes probe-to-decode TOCTOU irrelevant for memory.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
request -> VideoDecodeBudget (per request, shared by clones)
  for each clip:
    probe (v:0) -> plan sampled indices
    FramePixelTarget (per family) + FrameGeometry -> decoded size (layout-preserving, or source)
    budget.reserve(frames, w, h)  -- refuse -> 400 video_decode_budget_exceeded
    ffmpeg -map 0:v:0 -vf select,...,scale(long edge on longer axis)
    PNG reader: <= planned count, <= planned pixels, narrow >8-bit
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/multimodal/video_budget.rs` | `VideoDecodeBudget`, `FramePixelTarget`, `FrameGeometry`, scaled-size math |
| `src/multimodal/video.rs` | `DecodeControl`, `-map 0:v:0`, scale filter, reader guards, bit-depth narrowing |
| `src/server/video_decode.rs` | Per-family decode moved out of the worker; `decode_kimi_vl_videos` |
| `src/server/model_worker.rs` | Calls into `video_decode.rs` (-311 lines) |
| `src/server/chat_request.rs`, `src/server/routes/mod.rs` | Budget on the chat fallback; 400 classification |
| `src/vision/processors/kimi_vl.rs`, `lfm3_vl.rs` | Rescale and video target size factored into methods the geometry reuses |
| `src/bin/mlx_server.rs`, `src/main.rs`, `src/commands/serve.rs`, `src/server/startup.rs` | Flag, env and startup propagation |
| `docs/environment-variables.md`, `docs/server-features.md`, `docs/llama-server-compat.md` | Flag and env documentation |

### 4.3 Data Model Changes

None. New error code `video_decode_budget_exceeded` in the OpenAI-style error body.

---

## 5. Learning Points

### 5.1 Bound the product, not the factors

**Concept:** Separate caps on frame size and clip length leave their product, and the sum across clips, unbounded.

**Application in this PR:** The budget is in bytes and spans the request, which is the quantity that actually exhausts memory.

### 5.2 A downscale must preserve what the consumer computes

**Concept:** Processors that floor or round patch counts read aspect ratio at grid resolution, so a smaller input of the same aspect can produce a different grid.

**Application in this PR:** Each family's own layout function is the acceptance test for a decode size, and the search falls back to the source size rather than accept drift.

### 5.3 Validate the output against the plan

**Concept:** A budget derived from metadata only holds if the producer is forced to match the metadata.

**Application in this PR:** Stream mapping, frame-count and IHDR checks, and bit-depth narrowing make ffmpeg's output conform to what was charged, and the two ffmpeg fixtures fail with the guards removed.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| Decoded-frame budget | Byte limit on frames held for one request | Core mechanism |
| IHDR | PNG header chunk carrying width, height and bit depth | Checked before decoding each frame |
| Display matrix rotation | Container tag that makes ffmpeg rotate frames before filters | Source of the squashed-portrait bug |

### Related PRs/Issues
- Issue #3879: this work; closed by the PR.
- PR #3867: GLM-5 Next, whose review surfaced the gap.
- PR #3875: changed `VideoSource` to `Arc<VideoSource>`; `ea3fc1aba` adapts the new test after merging main.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 27 |
| Lines added | +2279 |
| Lines deleted | -356 |
| Tests added | `video_budget_tests.rs` (449 lines), `video_decode_tests.rs` (373 lines), route, chat, CLI and binary flag tests |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Security | 3 | Request budget; layout- and rotation-preserving downscale; output held to the plan |
| Refactor | 1 | Per-family decode moved to `server/video_decode.rs` |
| Build fix | 1 | Test adapted to `Arc<VideoSource>` after merging main |
| Documentation | 3 | Environment variables, server features, llama-server compatibility |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `ed6929cb1` | fix | bound decoded video frame bytes on every server video path |
| `f8bc179ec` | fix | keep processor grids and rotation when downscaling video |
| `90cba6011` | fix | hold ffmpeg output to the planned frames and stream |
| `8b2da8b44` | merge | origin/main |
| `ea3fc1aba` | fix | wrap the video decode test source in `Arc` after merging main |

---

## 8. Follow-up Actions

### Required
- [ ] Decide what #3879's manual check should expect: it describes a 600 s 4K GLM request being refused, but under the 4 GiB default the GLM path downscales such a clip to about 3 GB and admits it. The issue text needs updating, not the code.

### Monitoring Required
- Rate of `video_decode_budget_exceeded` refusals in deployments, to judge whether 4 GiB is the right default.

### Future Improvements
- `bench_single_pass_768_frames` fails on ffmpeg 9.0.2 with a select-expression parse error. It failed before this PR.
- The CLI paths (`mlxcel generate` / `predict`) keep their existing, unbudgeted behavior; this PR scoped the budget to the server.

---

## Appendix

### A. Test Results
- `cargo fmt --all -- --check`, `cargo clippy --features metal,accelerate --lib --tests --bins -- -D warnings`: clean.
- `MLXCEL_TEST_VIDEO=1 cargo test --lib -- --include-ignored` over `video_decode`, `multimodal::video`, `chat_request`, `routes`, `cli_input`: 1136 passed. Regression: `server::model_worker`, `server::chat_request`, `glm5_next`, `server::local_media`, `native_route_tests`: 234 passed.
- `check_env_var_docs.py`, `check_used_by.py`, `check_binary_assets.py`: pass.
- Not run: a manual 600 s 4K GLM-5.3-Flash request.

### B. Performance Benchmarks
None measured. See section 2.2.

### C. References
- Issue #3879 and the PR body and review comments of #3882.
