# PR #3948: Port the ACE-Music spectral audio decoder

**Date**: 2026-12-14

**Reviewer**: -

**Status**: Completed (Closes #3941; the decoder is a library API with no CLI or server entry until #3942, and nobody has listened to its output)

**Languages**: Rust, C++, Python (fixture generator and CI budget)

**Risk Level**: Medium (the decoder is new and unreachable from the CLI and server, but code used by Kokoro, the Nemotron codec, LFM3-Audio and Qwen3-Omni moved onto shared modules; byte comparisons in unit tests cover the moves, a speech run on those checkpoints does not)

## Executive Summary

This PR adds the ACE-Music audio decoder: latents `[frames, 128]` at 25 Hz become exactly `frames * 1920` samples per channel of 48 kHz stereo f32 PCM, whole or piece by piece from any start sample. On the real weights with synthetic latents, the FP16 output matches upstream's FP16 output at 53.86 dB (Gaussian) and 52.47 dB (AR(1)), about the same distance as upstream's own FP16 run has from its FP32 run. The inverse STFT, Snake activation, chunk planning and Winograd-free convolution are shared modules, and Nemotron, LFM3-Audio, Kokoro and Qwen3-Omni moved onto the parts where their output stayed byte-equal.

**Not run:** real music latents; speech on the real Kokoro, Nemotron, LFM3-Audio and Qwen3-Omni checkpoints; CUDA; ROCm; the CPU backend; the full test suite. Nobody has listened to any output. Every quality claim here is numeric.

---

## 1. Problem Statement

### 1.1 Background
Issue #3941 is part of the ACE-Music epic #3937. It asks for the last stage of music generation, the network that turns latents into PCM, as a function that can also yield PCM incrementally. #3942 connects it to the CLI and server, and #3943 needs the start sample and the piece iterator.

### 1.2 Existing Issues
- **No decoder**: mlxcel could not turn ACE-Music latents into audio.
- **Duplicated signal code**: the Nemotron codec had two inverse STFT functions (LFM3-Audio called the second), Kokoro had a third on the host, and Snake existed separately in Kokoro and Qwen3-Omni.
- **Hop restriction**: the Nemotron functions returned an error when the hop did not divide the FFT size. ACE-Music uses FFT size 4096 and hop 480, which does not divide it.
- **Winograd**: upstream sets `MLX_CONV_WINOGRAD=0`. mlxcel does not, and the variable is process-wide.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Moving a speech model to shared code changes its audio | High | Low (raw bytes compared with verbatim copies of the old code; no checkpoint speech run) |
| Synthetic latents hide an error that real music latents would show | Medium | Unknown (not tested; block-level fixtures and an FP32 run agree with upstream) |
| Memory grows with song length | High | Low (measured at 30 s and 600 s) |
| A seam between chunks drops or repeats samples | High | Low (plan compared with the upstream loop, byte-equal tails on the decode path) |

---

## 2. Technical Review

### 2.1 Security
The review found no CRITICAL, HIGH or MEDIUM issue. Truncated, empty and oversized-header files, wrapped offsets, huge and negative shapes, F64 tensors and `width` 65,536 ran through the release example without an abort. All but the wrapped offsets were load errors; those read other bytes of the same file as weights.

| Issue | Severity | Status |
|-------|----------|--------|
| `hop_size` above half of `fft_size` loaded and evaluated a chunk before every decode failed | Low | Fixed: rejected at load (2,049 and 4,096 refused, 2,048 decodes) |
| `decode` aborted the process when its output buffer could not be allocated | Low | Fixed by `try_reserve_exact`; the failing allocation itself has no test |
| The f32 readback copies one byte at a time (5.7 ms per 96-frame piece, about 2% of a 600 s decode) | Low | Open, predates this PR |
| A NaN in the weights gives non-finite PCM without an error | Low | Open, for #3942 |
| The MLX cache kept after a decode follows `chunk_frames` | Low | Open, for #3942 |

### 2.2 Performance

**Parity with upstream.** 750 latent frames (30 s), real weights, M3 Ultra, release build. The reference is upstream at d51f48d9 on PyPI MLX 0.32.5 with `MLX_CONV_WINOGRAD=0`. Latents are synthetic: seeded unit Gaussian noise, and an AR(1) sequence in time with coefficient 0.95.

| Compared | Latents | Max abs | RMS error | SNR |
|----------|---------|---------|-----------|-----|
| mlxcel FP16 vs upstream FP16 | Gaussian | 3.73e-3 | 2.20e-4 | 53.86 dB |
| mlxcel FP16 vs upstream FP32 | Gaussian | 5.76e-3 | 2.81e-4 | 51.76 dB |
| upstream FP16 vs upstream FP32 (yardstick) | Gaussian | 3.99e-3 | 2.77e-4 | 51.86 dB |
| mlxcel FP16 vs upstream FP16 | AR(1) | 5.67e-3 | 4.64e-4 | 52.47 dB |
| mlxcel FP16 vs upstream FP32 | AR(1) | 6.44e-3 | 5.62e-4 | 50.81 dB |
| upstream FP16 vs upstream FP32 (yardstick) | AR(1) | 6.61e-3 | 5.68e-4 | 50.72 dB |
| mlxcel FP32 vs upstream FP32 (experiment build) | AR(1) | 1.32e-5 | 1.10e-6 | 104.95 dB |

The FP32 row places the FP16 difference in half-precision rounding, not in the port or the MLX version difference. For 600 s, FP16 against upstream FP16 gives 51.58 dB.

**Time and memory.**

| Area | 30 s (750 frames) | 600 s (15,000 frames) |
|------|-------------------|------------------------|
| Wall time | 2.18 s | 42.1 s (upstream: 38.0 s) |
| Weights (FP16) | 362 MB | 362 MB |
| MLX peak, weights included | 2,517 to 2,785 MB | 2,528 to 2,796 MB |
| MLX cache after decode | 3,518 MB | 3,527 MB |
| Output buffer | 11.5 MB | 230.4 MB |
| Process max RSS | 741 MB | 748 MB |
| Process peak footprint | 4,631 MB | 4,641 MB |

The MLX peak does not follow song length. It varies between runs of the same input. Max RSS is dominated by the mapped 724 MB weights file during load, which hides the output buffer. mlxcel is slower than upstream on the 600 s input (42.1 s against 38.0 s).

Peak memory and the cache follow `chunk_frames` instead. Over 600 s, `chunk_frames` of 256, 512, 1,023 and 1,024 give the same 51.58 dB as 128, with peaks of 4.7, 9.0, 17.6 and 19.8 GB. The cache after a decode is 3.5 GB at 128 and 28 GB at 1,024, the largest value the config check accepts.

### 2.3 Compatibility & Dependencies
- **Breaking Changes**: none. The two old Nemotron inverse STFT functions were crate-private.
- **New Dependencies**: none. One bridge function, `compiled_snake`, is new in `mlxcel-core`.
- **Compatibility**: measured on Metal (M3 Ultra) only. CUDA, ROCm and the CPU backend were not run.
- **Licensing**: `NOTICE` credits ACE-Music-V1-Flash and EAR_VAE2, both Apache-2.0.

### 2.4 Code Quality
- **Test Coverage**: 31 new tests. Fixtures come from the upstream classes (one random decoder at width 1, 135 KB).
- **Technical Debt**: lower for the inverse STFT, Snake, the periodic Hann window and the f32 readback. The exceptions are listed in 3.1.

---

## 3. Technical Decisions

### 3.1 Which models moved to the shared modules, and which stayed

**Context:** The epic's rule is that a reusable part is a shared module, and an existing model moves onto it only when its output stays identical and a test proves it.

| Shared part | Moved | Stayed, and why |
|-------------|-------|-----------------|
| `src/audio/istft.rs` | Nemotron codec and LFM3-Audio. Their two old functions are gone. Raw bytes equal a verbatim copy of the old code for 7 frame counts and 2 batch sizes each | Kokoro, see below |
| `src/audio/snake.rs`, `snake` | Kokoro (f32, FP16) and Qwen3-Omni (f32, FP16, BF16), both byte-equal to the old code | none |
| `whisper_mel::periodic_hann` | Nemotron codec, with equal bits for sizes 1 to 64, 1280 and 4096 | Kokoro (f32 arithmetic). The inline windows of the Inkling and USM front ends were not touched |
| `utils::try_array_to_vec_f32` | Kokoro and Qwen3-Omni | LFM3-Audio: its `read_f32` turns a failed readback into empty audio, so moving it changes error behavior |
| `src/audio/overlap_chunks.rs` | ACE-Music only | Qwen3-Omni `decode_chunked`: left context only, a growing first step and a short last chunk |
| `src/audio/direct_conv.rs` | ACE-Music only | Other `conv2d` callers keep MLX's default, since the route changes their output |
| `weights::take_float_tensor` | ACE-Music only | The private helpers of LLaDA-Image, Ideogram 4 and the decision heads borrow instead of take, and name their model in the error |

**Why Kokoro's inverse STFT stayed.** Kokoro runs on the host with FFT size 20 and hop 5. It computes an explicit DFT and builds its window in f32, while the shared version uses MLX's `irfft` and takes a window computed in f64 and stored as f32. On the same 240-frame input, 1,185 of 1,195 samples differ, by at most 5.8e-7 at a peak of 0.28. That is small, but it is not identical, so the rule keeps Kokoro on its own code. The reason is recorded in `src/models/kokoro/stft.rs`.

**How the two users of the shared inverse STFT differ.** Nemotron clamps each frame to the window and keeps the whole overlap-add. LFM3-Audio supplies the window shipped with its codec, does not clamp, and trims both ends. Window, clamp and output range are therefore arguments.

**Why Snake takes its gain as an enum.** Kokoro multiplies by a reciprocal and Qwen3-Omni divides. The two round differently, so `SnakeGain::Multiply` and `SnakeGain::Divide` keep each model's bytes.

**Trade-offs:** The byte comparisons show that the replaced functions are equivalent on test inputs. They are not a speech run: three Kokoro tests that need its checkpoint skipped because it is not on this machine, and Nemotron, LFM3-Audio and Qwen3-Omni were checked by unit tests only. Changing the rounding order on purpose made the codec, Kokoro and Qwen3-Omni tests fail, but the codec test stopped at its Nemotron comparison, so its LFM3 half was not shown to fail separately.

### 3.2 Keeping 3x3 convolutions off Winograd

**Context:** The pinned MLX does use Winograd for these convolutions. The variants below ran on the 30 s AR(1) input in one experiment build that carried about 215 MB of extra weight copies in every row. SNR is against upstream FP32.

| Variant | Time | MLX peak | SNR |
|---------|------|----------|-----|
| **Chosen: direct 3x3, `conv_transpose2d`, fused Snake** | 2.18 s | 2,731 MB | 50.81 dB |
| Winograd 3x3 (MLX default) | 1.89 s | 4,726 MB | 42.39 dB |
| Per-phase transposed convolution | 2.08 s | 3,808 MB | 50.80 dB |
| Per-phase, evaluating after each step | 2.16 s | 3,002 MB | 50.80 dB |
| Snake as separate FP16 operations | 2.38 s | 3,268 MB | 48.96 dB |

**Rationale:** Winograd is faster on this machine, contrary to upstream's comment, but costs 8.4 dB and 2 GB. Upstream shows the same loss with it on (42.37 dB). `DirectConv2d` runs the layer as a stride-1 transposed convolution with a reversed kernel, which is the same convolution and which MLX never sends to Winograd. No process-wide variable is set, so no other model changes.

**Trade-offs:** 2.18 s instead of 1.89 s for 30 s of audio.

### 3.3 One transposed convolution instead of upstream's per-phase split

**Context:** Upstream splits each transposed convolution into one ordinary convolution per output phase for speed. The issue asked to optimize only with a measurement.

**Rationale:** The split is 5% faster on the whole decode and needs 0.3 to 1.1 GB more memory, so it was not added.

### 3.4 Snake in one fused kernel

**Context:** Separate FP16 operations round at every step.

**Rationale:** `snake_fused` computes in f32 and rounds once. In the table above it is faster, uses less memory and is 1.85 dB closer to FP32 than the separate operations. Kokoro and Qwen3-Omni keep the separate form, because fusing would change their output.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
latents [frames, 128]
  -> overlap_chunks: 128-frame chunks every 96 frames, the last aligned to the end
  -> per chunk: bottleneck -> pre-split block -> left/right on the batch axis
               -> 7 shared upsampling blocks -> output convolution (FP16)
  -> zero Nyquist bin, istft (f32, FFT 4096, hop 480, centred)
  -> keep the planned sample range -> PcmPiece (interleaved stereo f32)
```

Half of the overlap (16 frames) is dropped after each chunk except the last, and the next chunk continues from the last sample written. Samples are cut, never crossfaded. The chunk grid does not move with the start sample, so a sample has the same value wherever decoding started.

### 4.2 Key Code Changes

**File: `src/musicgen/ace_music/decoder/`**: `config.rs` validates `config.json` against the fixed network layout, `network.rs` holds tensor names and wiring, and `mod.rs` holds the public API: `AceMusicDecoder::{load, pieces, decode}`, plus getters. Each block is evaluated before the next one is built, which releases its intermediates. There is one network evaluation per `next()`, so dropping the iterator cancels the rest.

**File: `src/audio/istft.rs`**: a hop that does not divide the FFT size is handled by zero-padding each windowed frame to whole hops before the overlap-add.

```rust
// Segments of one hop per frame. When the hop does not divide n_fft the
// windowed frame is zero-padded to whole segments.
let segments = dim(config.n_fft.div_ceil(config.hop))?;
let padded_len = dim(segments as usize * config.hop)?;
```

**Reason for change:** 4096 is not a multiple of 480. When the hop divides the FFT size, no padding is added, and the Nemotron and LFM3-Audio bytes stay the same.

**File: `src/audio/direct_conv.rs`**: reverses the kernel once at construction and calls `conv_transpose2d` with padding `kernel - 1 - padding`.

**Explicit output length:** the decoder passes the sample range to `istft`, because `frames * 1920` is 480 samples more than a centred inverse STFT returns by default.

---

## 5. Learning Points

### 5.1 Measure half-precision error against a yardstick

**Concept:** An FP16 port never matches FP32 exactly, so an SNR alone does not say whether the port is correct.

**Application in this PR:** Upstream FP16 against upstream FP32 gives 50.72 dB on AR(1) latents, and mlxcel FP16 against the same reference gives 50.81 dB. An FP32 run of the port reaches 104.95 dB. Together they separate rounding from porting errors.

### 5.2 Equivalent formulas are not equal bytes

**Concept:** Multiplying by `1 / a` and dividing by `a`, or an explicit DFT and `irfft`, agree mathematically and differ in the last bits.

**Application in this PR:** Snake keeps both gain forms, and Kokoro keeps its own inverse STFT.

**Common Use Cases:**
- Merging duplicated numeric code without changing a shipped model.
- Comparing raw bytes with a verbatim copy of the old code, then breaking the new code on purpose to check that the test can fail.

### 5.3 The convolution algorithm is part of numerical accuracy

**Concept:** Winograd trades multiplications for additions on transformed values, which loses accuracy in half precision.

**Application in this PR:** on this decoder the default route costs 8.4 dB. A reversed-kernel transposed convolution avoids it for one layer type without a global switch.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| Inverse STFT | Windowed overlap-add of inverse FFT frames, divided by the summed squared window | Turns the predicted spectrum into samples |
| Snake | `x + gain * sin(alpha * x)^2` | Activation of every block |
| Winograd convolution | Fast algorithm for small stride-1 kernels | MLX's default here, avoided for accuracy and memory |
| SNR | Signal power over error power, in dB | Metric of the parity tables |

### Related PRs/Issues
- Issue #3941: the issue this PR closes.
- Issue #3937: the ACE-Music epic.
- Issue #3942: CLI and server entry, blocked by this work.
- Issue #3943: needs the start sample and the piece iterator.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 42 before this report, 44 with it |
| Lines added | +2,856 (before this report) |
| Lines deleted | -226 (before this report) |
| Tests added | 31 |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | ACE-Music audio decoder with whole and piecewise decoding |
| Code Quality | 4 | Nemotron and LFM3-Audio on the shared inverse STFT; Kokoro and Qwen3-Omni on the shared Snake; one f64 periodic Hann function; one fallible f32 readback |
| Security | 2 | Uncoverable hop rejected at load; output buffer reserved fallibly |
| Documentation | 2 | `docs/audio-api.md` module list, `NOTICE` credits |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `649b2997b` | refactor | share inverse STFT, Snake and chunk planning |
| `272656009` | feat | port the ACE-Music spectral audio decoder |
| `c34292e24` | test | list the chunk plan tests as CPU only |
| `09ac58af1` | test | size the decoder example's output buffer once |
| `dacc5fb37` | refactor | reuse shared window, readback, tensor and conv helpers |
| `9950248fc` | fix | reject uncoverable hops at load, reserve PCM fallibly |

---

## 8. Follow-up Actions

### Required
- [ ] Decode real music latents and listen to the result, once the earlier stages can produce them.
- [ ] Run speech on the real Kokoro, Nemotron, LFM3-Audio and Qwen3-Omni checkpoints.
- [ ] Run the decoder on CUDA and ROCm.
- [ ] In #3942: decide when to release the MLX cache, cap the requested latent length, and decide whether to report non-finite PCM.

### Monitoring Required
- None until #3942 exposes the decoder.

### Future Improvements
- Replace the byte-at-a-time readback loop in `mlxcel-core`, which many callers share.
- Make LFM3-Audio `read_f32` return an error instead of empty audio.
- Use the shared Hann window in the Inkling and USM front ends if their bits stay equal.

---

## Appendix

### A. Test Results
- **Upstream parity on fixtures (FP32)**: 1e-5 for the bottleneck, each stride type, the output convolution and the full path; 1e-7 for the inverse STFT. The FP16 full path is held to 5e-3.
- **Chunk plan**: equals a literal eager version of the upstream loop for every chunk size below 10, every overlap including 0 and odd ones, and every start sample.
- **Decode path**: exact output length for 1, 127, 128, 129, 224 and 500 frames, and byte-equal tails for start samples around the cuts. With a margin wider than the receptive field, a chunked decode equals the unchunked one within 1e-5 at every sample.
- **Review run**: 329 library tests of the audio, music and Kokoro modules, two core unit tests, the contract checks, clippy and fmt pass locally. The full test suite was not run.

### B. Performance Benchmarks
See 2.2 and 3.2. `examples/ace_music_decoder.rs` produced the mlxcel numbers of the parity and the time and memory tables.

### C. References
- Upstream source: `acemusic/backend/mlx/audio_decoder.py` and `istft.py` in https://github.com/ACE-Music/ACE-Music-V1-Flash at d51f48d9.
- EAR_VAE2, which upstream names as the origin of the decoder: https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE2
