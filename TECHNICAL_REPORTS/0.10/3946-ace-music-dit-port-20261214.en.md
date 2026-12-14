# PR #3946: Port the ACE-Music DiT from music tokens to latents

**Date**: 2026-12-14

**Reviewer**: -

**Status**: Completed (Closes #3940; a library function that nothing calls yet, wired up by #3942 and #3943; not run on CUDA or with real music tokens, and nobody has listened to its output)

**Languages**: Rust, Python (fixture generator)

**Risk Level**: Medium (a new model with no caller yet; shared code changes are a projection helper split out of `Qwen3NextAttention`, a new constructor on `RMSNorm`, and one `addmm` method that replaces private copies in LLaDA-Image and Sapiens2)

## Executive Summary

This PR ports the diffusion transformer of ACE-Music V1 Flash. It turns music tokens and a text condition into `[frames, 128]` float32 latents at 25 frames per second, for a whole song in one pass or for a 768-frame window with a locked prefix. On the real 8-bit checkpoint its distance to upstream run in float32 is about the same as the distance of upstream's own BF16 result (whole-song latents: 9.41e-3 against 9.35e-3 relative RMS). Speed is close to upstream, but a 10-minute song peaks at 12.83 GiB where upstream needs 8.92 GiB. The music tokens in every measurement were random ids, so the numbers say nothing about how the audio sounds.

---

## 1. Problem Statement

### 1.1 Background
Epic #3937 adds text-to-music generation with ACE-Music V1 Flash. A language model writes music tokens, the DiT turns them into audio latents, and a decoder turns the latents into sound. Issue #3940 covers the middle stage: 24 backbone layers that mix full attention with Gated Delta Net, two 24-layer Qwen3.5 text encoders, a refiner on the last six layers, an AB3 solver and adaptive projected guidance (APG).

### 1.2 Existing Issues
- **Solver and guidance**: `src/imagegen/scheduler.rs` had only flow-match Euler, and no APG existed.
- **Gated Delta Net**: the existing layers are built for decode. They carry state between calls and round it to the activation dtype. The DiT needs the whole sequence at once, a float32 recurrence, and a time-reversed scan on odd layers.
- **Offset norms**: the checkpoint stores norm weights as offsets from one. `GemmaRMSNorm` adds the one in the weight's dtype, which in BF16 drops every offset below `2^-8`.
- **Epic rule**: a part that another model could use must be a shared module that names no ACE type, constant or tensor prefix.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A wrong term that rounding noise hides in the parity comparison | High | Low to Medium (bounds are relative to upstream's own rounding; smaller defects have exact tests, see 3.3) |
| A bad checkpoint or request ends the server process in MLX | High | Low after the fixes in 2.1 |
| Peak memory on long songs | Medium | High at the default chunk budget (see 2.2) |
| Different behavior on CUDA | Medium | Unknown, not run |

---

## 2. Technical Review

### 2.1 Security
The checkpoint directory, its tokenizer and the request are untrusted. Many bridge calls into MLX cannot return an error, so an MLX exception inside one ends the process. The security pass found three inputs of HIGH severity that did this, all fixed in `42b44639a`.

| Issue | Severity | Status |
|-------|----------|--------|
| A config whose rotary width is zero, odd or wider than the head makes `fast::rope` throw in the middle of a forward pass | High | Fixed: `check_supported` refuses it when `config.json` is parsed |
| A tokenizer that turns a prompt into no tokens makes MLX throw on an empty sequence | High | Fixed: `TextEncoder::encode` returns an error |
| A head count past 32 bits becomes zero as `i32`, and the refiner divides by it while loading | High | Fixed: each size must be in 1 to 65,536, checked before the refiner loads |
| Integer and complex weight tensors loaded and could make MLX throw later | Medium | Fixed: every tensor must be BF16, F16 or F32 |
| `cfg_scale` and the sampler values were checked as f64 but used as f32, and NaN latents came back as a normal result | Medium | Fixed: both are errors |
| Row arithmetic on table lengths could overflow; a condition of another width ended the process | Low | Fixed |
| The whole caption and lyrics are tokenized before the cut to 512 and 2,048 tokens: 5 MB of lyrics takes 1.7 s and about 1 GB of memory | Low | Open, for #3942: the server should limit their size |

The earlier implementation review (`104a1d260`) had already fixed a whole song of exactly 20,475 frames reading past the time embedding table, evaluation failures that ended the process, and a missing upper limit on `steps` (now 1,000). The one `unsafe` block added here holds a live array for the duration of the call.

### 2.2 Performance
Apple M3 Ultra, `ACE-Music-V1-Flash-8bit`, 8-bit text encoders, one whole-song pass with 16 model evaluations.

| Frames | This port | Upstream |
|--------|-----------|----------|
| 4,500 (3 min) | 12.2 s, peak 5.52 GiB | 12.8 s, peak 5.28 GiB |
| 15,000 (10 min) | 51.3 s, peak 12.83 GiB | 48.6 s, peak 8.92 GiB |

**Long songs need more memory than upstream.** The difference is small at 3 minutes and 3.91 GiB at 10 minutes. It comes from the six full-attention layers. With a mask and 256-wide heads, MLX's unfused attention holds the full score matrix, 3.4 GiB in BF16 at 15,000 frames. mlxcel's shared `attention()` splits the queries into chunks to limit that, with a 256 MiB budget by default, yet the peak exceeds one chunk many times over. The most likely reason is that several chunks are in flight at once. That was not proven, and neither was why turning chunking off peaks higher than upstream. Graph compilation is not the cause: upstream without it peaks at 8.96 GiB.

A smaller budget lowers the peak at nearly the same speed:

| `MLXCEL_ATTENTION_CHUNK_BUDGET_MB`, 15,000 frames | Time | Peak |
|---|---|---|
| 256 (default) | 51.4 s | 12.83 GiB |
| 128 | 51.7 s | 9.65 GiB |
| 64 | 51.9 s | 7.35 GiB |
| Chunking off | 51.9 s | 16.88 GiB |

The default stays at 256 because every model shares it. A whole song attends to every position, so it may not need a mask at all: a single attention call on upstream's MLX 0.32.5 took 0.06 GiB without a mask and 3.38 GiB with one. This port has not tried that.

### 2.3 Compatibility & Dependencies
- **Breaking Changes**: no. There is no CLI, server or docs change.
- **New Dependencies**: none. `NOTICE` gains an entry for the ported upstream code (Apache 2.0).
- **Compatibility**: measured on Apple Silicon only. `patch_size` other than 1, a `guidance_mode` other than `apg` and a partial guidance interval are refused by name.

### 2.4 Code Quality
- **Test Coverage**: 58 new tests, 132 KB of fixtures. The fixture weights are a closed form that Rust regenerates, so only upstream's outputs are stored.
- **Code Complexity**: ACE modules hold config parsing, tensor names, prompts and wiring; the numerics sit in shared modules.
- **Technical Debt**: other private copies of the fused-bias linear remain (ERNIE-Image, DINOv2 objects, SAM 3 and others). The PR body lists them for a separate change that can run each model's parity tests.

---

## 3. Technical Decisions

### 3.1 AB3 and APG as shared modules in `src/diffusion`

**Context:** The issue offered a neutral diffusion module or an extension of `src/imagegen/scheduler.rs`.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Extend `src/imagegen/scheduler.rs` | No new module | An audio model would depend on an image module for its solver |
| Keep both inside `musicgen/ace_music` | Least work | Breaks the epic's sharing rule |
| **Chosen: `src/diffusion/{adams_bashforth,guidance}.rs`** | Modality neutral, parameters are arguments | A new top-level module with one user so far |

**Rationale:** Neither part knows about audio. `solve_ab3` takes a start state, a strictly decreasing grid and a closure. `adaptive_projected_guidance` takes two predictions, a mask, the previous difference and an axis. The time grid still comes from `FlowMatchEulerDiscrete::static_shift` and the timestep embedding from `flux2::embeddings`.

**Trade-offs:** The APG momentum is state that the solver must not know about, yet the solver evaluates once off the grid, at the midpoint of the first interval. `VelocityPoint::midpoint` tells the caller, and the DiT keeps its momentum unchanged there.

### 3.2 A separate sequence tower instead of `Qwen35Model`

**Context:** Both text encoders and the backbone are stacks of Qwen3.5-style layers, run once over a complete sequence.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Add modes to `Qwen35Model` | One type | It keeps the recurrent state in the activation dtype, carries decode policies, and shifts norm weights under its own key names |
| **Chosen: `Qwen35SequenceTower`** | No cache, float32 recurrence, one type for three stacks | A second assembly of the same layer type |

**Rationale:** The tower reuses the parts (`gated_delta_update_precise`, `normalize_qk`, `RMSNormGated`, `MLP`, `Qwen3NextAttention`) and replaces only the wiring. A hook sees each mixer's output and query before the residual add, which is where the ACE refiner attaches without the tower knowing about it.

**Trade-offs:** `normalize_qk` is used instead of upstream's BF16 `rsqrt` form. On the checkpoint the two are equally far from upstream (6.4e-3 against 6.7e-3 relative RMS for one whole-song evaluation).

### 3.3 Parity measured against upstream's own rounding error

**Context:** Upstream runs the backbone in BF16. Two correct BF16 implementations differ by rounding, so a fixed tolerance would be a guess.

**Rationale:** Upstream was run twice, in BF16 and with everything in float32. The relative RMS between the two is the floor: the error upstream itself accepts by using BF16. A port is as good as upstream when its distance to the float32 result is about the floor. A wrong term shows up as a larger distance.

**The tolerance was loosened after a miss.** The fixture bound on the tiny model was first 1.5 times the floor. One case, the guided window with locked rows, missed it at 1.67 times, measured against upstream's BF16 result. The bound was then raised to 2 times. Two facts support the change:
- A comparison of two BF16 results holds two independent rounding errors, so it can exceed the floor without a defect. Against the float32 result the same case is within the floor (1.84e-2 against 1.90e-2).
- Kernels round differently between GPUs, so a bound that only just passes on one machine would be fragile.

The DiT fixture tests now assert the distance to float32 and only print the distance to BF16. The tests of the shared tower and of the Gated Delta Net still compare with the BF16 result, also at 2 times the floor.

**Trade-offs:** A bound changed after seeing the result is weaker evidence than one fixed beforehand, and a wider bound hides more. Defects were therefore seeded one at a time. Several stayed inside the bound at 1.5 as well as at 2 times: momentum moved by the midpoint evaluation, the padding row of an odd song started at zero or not held, and locked rows pinned at the wrong time. Those now have exact tests, and every seeded defect fails at least one test.

### 3.4 Precision of the text encoders

**Rationale:** Upstream packs both encoders to the precision of the language model in use, so `AceMusicDit::load` takes that precision as an argument (BF16, 8-bit or 4-bit). The backbone stays in BF16. The weights are read directly, so the loader step that converts BF16 to F16 on Apple Silicon does not apply.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
caption, lyrics -> tokenizer -> 2 x Qwen35SequenceTower (causal) -> EncodedCondition (reusable)
                                                                        |
music tokens -> Layout::check -> Inputs --------------------------------+
                                                                        v
noise -> solve_ab3 -> Network::velocity -> [APG when cfg_scale != 1] -> latents [frames, 128]
                      Qwen35SequenceTower (bidirectional) + Refiner hook
```

| Shared component | Where | State |
|---|---|---|
| AB3 solver, `ab_weights` | `src/diffusion/adams_bashforth.rs` | new |
| APG | `src/diffusion/guidance.rs` | new |
| Full-sequence, reversible Gated Delta Net | `src/models/gated_delta_sequence.rs` | new |
| Sequence tower with a mixer hook | `src/models/qwen3_5_sequence_tower.rs` | new |
| `forward_sequence`, `use_offset_qk_norms` | `src/models/qwen3_next.rs` | extended |
| `RMSNorm::from_offset`, `Linear::forward_fused_bias` | `src/lib/mlxcel-core/src/layers.rs` | extended |
| `quantize_matrices_in_place` | `src/lib/mlxcel-core/src/weights.rs` | new |

### 4.2 Key Code Changes

**File: `src/diffusion/adams_bashforth.rs`**: the first interval is a midpoint step, the second AB2 and the rest AB3. `ab_weights` integrates the Lagrange interpolant with two-point Gauss-Legendre quadrature, which is exact for these degrees, so the grid may be non-uniform. 15 intervals cost 16 evaluations. The state is evaluated after each step, so no graph reaches into the next one.

**File: `src/models/gated_delta_sequence.rs`**: reversal is one index array.

```rust
let order: Vec<i32> = (0..len)
    .map(|i| if i < valid { valid - 1 - i } else { i })
    .collect();
```

**Reason for change:** the array is its own inverse, so it maps into scan order and back, and padding after the valid prefix stays in place. The valid prefix includes the text, so the text is reversed with the audio. The layer also returns its query as it leaves the convolution, in song order, which is what the refiner reads.

**File: `src/musicgen/ace_music/dit/refiner.rs`**: a missing, incomplete, misshapen or misplaced refiner is a typed load error. It is checked first, before gigabytes of weights are read.

**File: `src/musicgen/ace_music/dit/mod.rs`**: the API is `load`, `encode_condition` and `generate`. A callback runs before each model evaluation, and an error from it ends the call, which is how a caller cancels.

---

## 5. Learning Points

### 5.1 Use the reference's own rounding error as the yardstick

**Concept:** When the reference runs in half precision, its output is only one of many correctly rounded results. Running the reference once more in float32 shows how far rounding alone moves it.

**Application in this PR:** every parity row carries its own floor. Guidance 3.0 has an error of 3.32e-2, which looks poor beside 9.41e-3 without guidance, but its floor is 3.57e-2.

**Common Use Cases:**
- Porting a model whose reference runs in BF16 or F16.
- Separating a real defect from rounding that guidance or many solver steps amplify.

### 5.2 A tolerance test needs to know what it cannot see

**Concept:** Seeding defects shows which mistakes a bound lets through. Widening a bound without doing so hides the cost.

**Application in this PR:** three kinds of defect stayed inside the parity bound and now have exact tests.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| AB3 | Third-order Adams-Bashforth, a multistep solver that reuses earlier velocities | One new evaluation per step after the first |
| APG | Adaptive projected guidance: reverse momentum, a norm limit, and a split into parallel and orthogonal parts | Used when `cfg_scale` is not 1 |
| Gated Delta Net | A linear recurrence used between the attention layers | Run over the whole sequence, reversed on odd backbone layers |
| Floor | Relative RMS between upstream in BF16 and upstream in float32 | The unit of every parity bound |

### Related Technologies/Frameworks
- **ACE-Music V1 Flash**: the reference, at commit d51f48d9.
  - Source: https://github.com/ACE-Music/ACE-Music-V1-Flash
- **APG paper**: https://arxiv.org/abs/2410.02416

### Related PRs/Issues
- Issue #3940: the issue this PR closes.
- Issue #3937: the ACE-Music epic.
- Issue #3942: CLI and HTTP, uses the whole-song mode.
- Issue #3943: streaming, uses the window mode.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 43 before this report, 45 with it |
| Lines added | +5952 (before this report) |
| Lines deleted | -45 (before this report) |
| Tests added | 58 |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | ACE-Music DiT with whole-song and window modes |
| Shared components | 7 | See 4.1 |
| Security | 3 HIGH, 2 MEDIUM | Inputs that ended the process, or passed silently, are errors |
| Performance | 0 | No optimization; the memory gap on long songs is documented |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `79a661941` | feat | add offset RMSNorm, fused-bias linear, load-time packing |
| `0c31de1e9` | feat | port the ACE-Music DiT from music tokens to latents |
| `104a1d260` | fix | return errors for ACE-Music inputs that could crash |
| `d045882fb` | test | cover ACE-Music DiT defects below the parity bound |
| `42b44639a` | fix | refuse ACE-Music inputs that end the process in MLX |
| `1aa854eb5` | docs | wrap the Errors section of quantize_matrices_in_place |

---

## 8. Follow-up Actions

### Required
- [ ] Wire the whole-song mode to the CLI and server, and limit the size of caption and lyrics there (#3942).
- [ ] Wire the window mode (#3943).
- [ ] Listen to audio made from real music tokens once the other stages are in place. No parity number replaces this.

### Monitoring Required
- Peak memory for long songs once the server can request them.

### Future Improvements
- Try whole-song attention without a mask.
- Find out why the chunked path peaks so far above its budget, and why the path without chunking peaks higher than upstream.
- Move the remaining private fused-bias linears to the shared method, one model's parity tests at a time.

---

## Appendix

### A. Test Results
On an M3 Ultra:
- Affected tests of the main crate (the new ones plus Qwen3.5, Qwen3-Next, Gated Delta Net, LLaDA-Image, Sapiens2, the image scheduler and `batched_decode_coverage`): 316 passed, 43 ignored.
- `mlxcel-core` layer, weight and dtype tests: 189 passed, 1 ignored.
- `mlx_test_guard_coverage` (6) and `model_loader_stdout_guard` (2) pass, as do clippy, fmt and the repository check scripts.

**Not run:**
- Anything on CUDA.
- The workspace test suite. The ignored tests were not run either, and remote CI was cancelled.
- Real music tokens. All checkpoint measurements used random ids.
- A listening test. Nobody has listened to the output.

The checkpoint comparison used a local harness that is not part of the PR, so it cannot be repeated from the repository alone.

### B. Parity on the Real Checkpoint
Relative RMS on an M3 Ultra with `ACE-Music-V1-Flash-8bit`. The floor is upstream in BF16 against upstream in float32. Rows below the encoders use upstream's encoded text.

| Stage | Port vs upstream BF16 | Port vs upstream float32 | Floor |
|---|---|---|---|
| Caption encoder, BF16 | 1.58e-2 | 1.22e-2 | 1.25e-2 |
| Lyrics encoder, BF16 | 4.11e-3 | 4.80e-3 | 5.26e-3 |
| One evaluation, whole song (751 frames) | 6.40e-3 | 9.22e-3 | 9.20e-3 |
| One evaluation, window (500 frames) | 6.29e-3 | 8.89e-3 | 8.86e-3 |
| Latents, whole song | 8.95e-3 | 9.41e-3 | 9.35e-3 |
| Latents, window | 7.42e-3 | 8.19e-3 | 7.61e-3 |
| Latents, window, 300 reference frames, redo 16 | 5.13e-3 | 4.76e-3 | 4.85e-3 |
| Latents, whole song, guidance 3.0 | 3.86e-2 | 3.32e-2 | 3.57e-2 |

| Packed encoder | Port vs upstream, same bits | Upstream vs its own BF16 |
|---|---|---|
| Caption, 8-bit | 1.61e-2 | 2.83e-2 |
| Lyrics, 8-bit | 4.05e-3 | 6.84e-3 |
| Caption, 4-bit | 1.57e-2 | 2.82e-1 |
| Lyrics, 4-bit | 3.26e-3 | 5.55e-2 |

Seeded noise is identical to upstream's on this machine. The comparison was repeated after the review and security fixes with the same results.

### C. References
- Issue #3940, and the review and security comments on PR #3946.
- Fixture generator: `tests/fixtures/generate_ace_music_dit_fixtures.py`.
