# PR #3952: Run the ACE-Music looped language model

**Date**: 2026-12-14

**Reviewer**: -

**Status**: Completed (Closes #3938; the model runs as a plain text model, and music generation needs #3939 and #3942)

**Languages**: Rust, Python (fixture generator and CI checks)

**Risk Level**: Medium (the Qwen 3.5 visit walker that SenseNova-Loop uses was generalized, and the config reader behind all memory estimates changed; SenseNova-Loop was checked by its unedited unit tests, not on a real checkpoint)

## Executive Summary

The language model of ACE-Music-V1-Flash is a 24-layer Qwen 3.5 decoder whose layers 8 to 15 run one to three times. Its `config.json` says only `qwen3_5`, so mlxcel loaded it as plain Qwen 3.5 and dropped the loop without an error. It now loads as its own type, `AceMusicLM`, in the CLI and the server. On the real 8-bit checkpoint the logits equal the upstream MLX implementation bit for bit at depths 1, 2 and 3. The first version did not: its error grew with sequence length because the Metal gated-delta kernel rounds the decay gate and recurrent state to bf16.

**Not run:** CUDA, a real SenseNova-Loop checkpoint, a real unquantized ACE-Music checkpoint, generation up to the 24,576-token limit, and the full test suite.

---

## 1. Problem Statement

### 1.1 Background
Issue #3938 is part of the ACE-Music epic #3937. The language model writes a plan and the semantic audio codes of a song, which #3939 turns into a pipeline stage. Upstream's `flash_loop.py` runs physical layers `0..8`, then `8..16` `depth` times, then `16..24`, and changes the hidden state before every entry into the repeated range.

### 1.2 Existing Issues
- **Silent wrong output**: only the `loop/` directory beside the weights reveals the loop, and detection did not look there.
- **Loop code tied to one model**: the visit walker took a `SenseNovaLoopPlan`, and the speculative refusal text was hard-coded for SenseNova-Loop.
- **A table that is not in the checkpoint**: upstream computes the 24,576 x 2,048 initial state from a seeded random generator, so parity depends on MLX producing the same bits.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Generalizing the walker changes SenseNova-Loop output | High | Low (its tests pass unedited; no checkpoint run) |
| Rounding error accumulates over a song | High | Low (measured as 0 over 6,134 positions) |
| A different MLX version generates a different initial state | High | Low (whole rows 0, 1, 12345 and 24575 are hashed at load; a change in other rows only would be missed) |
| A position past the table reads a clamped row | High | Low (checked before prefill and again before every use) |

---

## 2. Technical Review

### 2.1 Security
Neither review found a CRITICAL or HIGH issue.

| Issue | Severity | Status |
|-------|----------|--------|
| The 24,576-token limit of one sequence also capped the budget that all slots share under `--kv-unified` | Medium | Fixed in `src/server/model_worker.rs` |
| Three correctness and reuse findings of the implementation review | Medium | Fixed |
| `num_attention_heads: 0` panics at load | Low | Open, affects every Qwen 3.5 checkpoint and predates this PR |
| `loop/config.json` is read without a size cap | Low | Open |
| NaN or infinite loop tensors load | Low | Open |

On a live server, a 24,575-token prompt produced one token and a 24,576-token prompt was refused with HTTP 400.

### 2.2 Performance and accuracy

**Parity with upstream.** M3 Ultra, teacher-forced logits. The reference is upstream's `flash_loop.py` on Python MLX 0.32.5.

| Comparison | First version | Final |
|------------|---------------|-------|
| Fixture, bf16, max error at depth 1 / 2 / 3 | 0.19 / 0.36 / 0.42 | 0 / 0 / 0 |
| Fixture, float32, max error | 8.8e-6 | 8.8e-6 |
| 8-bit checkpoint, depth 2, 390 positions, max error | 0.75 | 0 |
| Same, positions with the same best token | 371 | 390 |
| 8-bit checkpoint, depths 1 and 3, 64 positions each, same best token | 61 and 61 | 64 and 64 |
| 8-bit checkpoint, 6,134 positions, worst mean total variation per 1,000 | 0.17 | 0 |

**Cost of the fix.** Median of 16 runs each, 2,048-token prompt, 512 new tokens, depth 2.

| Area | First version | Final |
|------|---------------|-------|
| Prefill | 5,348 tok/s | 5,340 tok/s |
| Decode | 155.1 tok/s | 154.7 tok/s |
| Recurrent state per sequence | about 13 MB | 26 MB (26,050,560 bytes) |

### 2.3 Compatibility & Dependencies
- **Breaking Changes**: a directory with the loop files no longer loads as plain Qwen 3.5. That output was wrong.
- **Refused**: speculative decoding, adapters, tensor and pipeline parallelism, and the XLA backend.
- **Shared behavior**: `read_config` now accepts `Infinity` and `NaN` in `config.json`, so some other models gain memory estimates they did not have.
- **New Dependencies**: none.
- **Licensing**: `NOTICE` credits ACE-Music-V1-Flash (Apache-2.0).

### 2.4 Code Quality
- **Test Coverage**: the fixture compares the hidden state after every visit, not only the logits. Prefill, token-by-token decode, split prefill and batched rows at different offsets are compared with each other.
- **Technical Debt**: lower. The loop plan, walker, runtime refusals and sizing reader no longer belong to one model.

---

## 3. Technical Decisions

### 3.1 Float32 for the decay gate and recurrent state

**Context:** The first version matched upstream closely on 390 positions (371 of 390 best tokens), which could pass for ordinary bf16 noise. Longer runs showed the distance growing. With the suspected cast added to upstream itself, mean total variation per 1,000 sampled tokens rose from 0.030 to 0.247 over seven windows, and best-token agreement fell from 0.94 to 0.60.

**Finding the cause:** The MLX version was ruled out by building mlxcel's pinned MLX commit for Python: upstream on that build equals upstream on 0.32.5 bit for bit in bf16. The cause was the standard Metal gated-delta kernel, which stores the decay gate and state in the activation dtype. Putting the same cast into upstream reproduced mlxcel's output with error 0.

**Options Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Keep bf16 and document the difference | No extra memory | Drift grows over the thousands of tokens of a song |
| Use float32 for all Qwen 3.5 models | One behavior | Changes the output of shipped models |
| **Use float32 for ACE-Music only (Chosen)** | Exact parity, other models unchanged | State memory doubles |

**Rationale:** The kernel already had a `preserve_precision` option, used by OlmoHybrid. `LoopInstall` now carries a flag for it. Plain Qwen 3.5 4B gives the same 600 greedy tokens as before.

**Trade-offs:** Plain Qwen 3.5 and SenseNova-Loop on Metal still round both to bf16. #3945 fixed the gate dtype on CUDA only. Whether to change Metal is a separate decision.

### 3.2 One walker and a boundary hook

**Context:** The epic requires reusable parts to be shared modules without model names.

**Rationale:** `LayerVisitPlan` says which physical layer each visit runs. `LoopBoundary` holds only weights, and each forward owns a `BoundaryPass` with the state it carries between entries, because a server interleaves sequences on one model. SenseNova-Loop uses the plan and walker without a boundary.

### 3.3 Hash whole rows of the generated table

**Context:** The issue asked for a few rows to be checked.

**Rationale:** Four whole rows, including the first and last, are compared by SHA-256 of their bf16 bytes. One detail mattered: upstream divides by `sqrt(2048)`. Multiplying by the reciprocal already differs at row 0, column 2.

**Trade-offs:** The check detects a changed generator, not an arbitrary change in another row.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
loop/config.json, depth --> LayerVisitPlan: 0..8, (8..16) x depth, 16..24
                                  |
Qwen35Model::install_visits(LoopInstall) --> one cache slot per visit
                                  |
run_visits: read each row's start position, then for every visit
            entry into the core? --> BoundaryPass changes the hidden state
            run the physical layer with the visit's own cache slot
```

First entry: `write = (hidden @ projection.T) * scale`, and the state comes from the table at the token's absolute position. Later entries use the hidden state instead and reuse `write`. The state is decayed, its part along `write` is removed in float32, and `write` is added.

### 4.2 Key Code Changes

**`src/models/ace_music_loop.rs`**: validates `loop/config.json`, builds the plan and loads the loop tensors. Everything that the configs can refuse is refused before weights are read. Depth comes from the caller, then `loop/config.json`, then 2.

**`src/models/layer_visits.rs`, `loop_boundary.rs`, `qwen3_5_visits.rs`**: the shared plan, state injection and walker.

**`src/models/looped_runtime.rs`**: one place where the CLI and server ask which options a looped family refuses.

**`src/execution/config_fields.rs`**: `read_sizing_config` gives every memory estimate the view that counts 24, 32 or 40 visits.

**`mlxcel_core::weights::take_float_tensor`**: from #3948, used for the loop tensors in place of a private copy.

---

## 5. Learning Points

### 5.1 A short parity run can hide a compounding error

**Concept:** In a recurrent layer a rounding error in the decay enters the state and is carried to every later token.

**Application in this PR:** 390 positions looked like noise and several thousand did not. Measure at the length the model is used at, and look at the trend rather than one average.

### 5.2 Reproduce a suspected cause in the reference

**Concept:** Showing that a fix removes an error does not prove the explanation.

**Application in this PR:** Adding the suspected cast to upstream gave mlxcel's exact output. Building the pinned MLX for Python separately removed the version as an explanation.

### 5.3 Per-sequence and shared limits are different values

**Concept:** A model's position limit bounds one sequence. A unified KV pool is shared by many.

**Application in this PR:** Applying one number to both reduced the shared pool, which is why the slot size and the configured budget are now separate.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| Looped decoder | A decoder that runs a range of layers more than once with the same weights | The architecture added here |
| Gated delta | Linear attention whose per-head state decays by a learned gate per token | Source of the drift |
| Teacher forcing | Feeding fixed tokens instead of the model's own choices | Makes logits comparable position by position |
| Total variation | Half the summed absolute difference of two distributions | Metric of the long run |

### Related PRs/Issues
- Issue #3938: the issue this PR closes. Issue #3937: the epic.
- PR #3945: the same gate rounding on CUDA.
- Issue #3939: the planner and semantic-code stage built on this model.
- Issue #3942: the user option for depth. It must also pass the chosen depth to `sizing_config`, which reads only the checkpoint's depth.
- Issue #3944: lifts the speculative refusal. A verify pass must go through `run_visits`.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 56 before this report |
| Lines added | +3,261 (before this report) |
| Lines deleted | -277 (before this report) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | ACE-Music looped language model in the CLI and server |
| Code Quality | 4 | Shared visit plan, boundary, runtime refusals and sizing config reader |
| Correctness | 2 | Float32 gate and state; unified KV budget separate from the slot limit |

### Related Commits
| Hash | Message |
|------|---------|
| `d436c2119` | refactor(qwen3_5): share the visit plan and walker across looped models |
| `bc1df4638` | feat(models): run the ACE-Music looped language model |
| `e38051cb1` | test(models): bound the ACE-Music parity errors in float32 and bf16 |
| `831c484fb` | refactor(qwen3_5): move the SenseNova installer out of the visit walker |
| `b0e6da3c0` | fix(models): check whole initial-state rows and cap ACE-Music positions |
| `34d0328f9` | fix(models): keep the ACE-Music gated-delta gate and state in float32 |
| `1f2af8c18` | fix(server): keep the unified KV budget above one sequence's limit |
| `4c447f29f` | test: cover the sizing config reader and the float32 state marker |

---

## 8. Follow-up Actions

### Required
- [ ] Run a real SenseNova-Loop checkpoint on the generalized walker.
- [ ] Run the model on CUDA.
- [ ] Decide whether plain Qwen 3.5 and SenseNova-Loop should keep the gate and state in float32 on Metal.

### Future Improvements
- Reject `num_attention_heads: 0` at load for all Qwen 3.5 checkpoints.
- Cap the size of `loop/config.json` and reject non-finite loop tensors.

---

## Appendix

### A. Test Results
- **After merging main with #3946 and #3948**: 479 library tests of the touched modules passed, 0 failed, 9 ignored. The real-checkpoint comparison ran separately with max error 0 at depths 1, 2 and 3.
- **Before that merge**: 1,947 library tests passed over a wider selection.
- **Ignored by default**: the checkpoint comparisons, because they need local files.

### B. References
- Upstream source: `acemusic/lm/flash_loop.py` and `loop_config.py` in https://github.com/ACE-Music/ACE-Music-V1-Flash at d51f48d9.
