# Technical Report: PR #3956 - Generate the ACE-Music plan, ABC score and music tokens

**Date**: 2026-12-14
**Status**: Completed (Closes #3939; a library API with no CLI or server entry until #3942, and nobody has listened to any output)
**Languages**: Rust, Python (fixture generator and CI checks)
**Risk Level**: Medium (the stages are new and unreachable from the CLI and server, but the logits forward of every Qwen 3.5 model now shares its layer walk with the hidden-state entry points)

## Executive Summary

This PR drives the ACE-Music language model from #3952 through its three stages: a YAML plan, an optional ABC score and the music codes. It returns them with the `Condition` that the DiT reads. On the real 8-bit checkpoint, the distribution after penalty and truncation equals upstream's exactly at 256 teacher-forced positions in each stage. The count-scaled penalty, exact truncation and partial-vocabulary output head are shared parts in `mlxcel-core`. Existing samplers were not changed.

**Not run:** the BF16 checkpoint, CUDA, a song near the 15,000-token limit, and the full test suite. Nobody has listened to any output, so this report makes no claim about how a song sounds.

---

## 1. Problem Statement

### 1.1 Background
Issue #3939 is part of the ACE-Music epic #3937. #3952 made the looped language model run as a text model. A song also needs the exact upstream prompt, rules for what each stage may write and when it ends, and checks on what the model wrote.

### 1.2 Existing Issues
- **Samplers with other rules**: mlxcel's repetition penalty counts a repeated token once, and its top-k keeps every token tied at the cut. Upstream scales by the number of occurrences in a window and keeps exactly `k` tokens.
- **Whole-vocabulary scoring**: the music stage may emit 32,770 of 280,845 tokens, but the tied head scored all of them.
- **No hidden-state entry with per-sequence state**: an output head of one's own needs the final-norm hidden state that the decode path projected at once.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Sharing the layer walk changes a Qwen 3.5 model | High | Low (order of operations checked by reading; the model tests and the #3952 checkpoint comparison pass) |
| Text differs from upstream by a byte | High | Low (committed vectors, plus a differential fuzz against the reference Python) |
| Model output causes a panic or an endless loop | High | Low (every loop has a fixed bound) |
| A sampling rule drifts from upstream | Medium | Low (distributions compared with total variation 0) |

---

## 2. Technical Review

### 2.1 Security
Neither review found a CRITICAL or HIGH issue.

| Issue | Severity | Status |
|-------|----------|--------|
| A supplied score had no length limit and failed only after the plan stage | Medium | Fixed: refused above 256 KiB, and its tokens are counted before the model runs |
| The last stage's caches stayed allocated after the song | Medium | Fixed: released on success, error and cancel (89 MB of active memory after 3,600 positions) |
| A cancel during prefill took effect only after the whole prefill | Medium | Fixed: checked before every 2,048-token piece |
| A prompt that fills the context caused five empty plan attempts | Low | Fixed: a request error |
| A key or metre could close the plan early with `</think>` | Low | Fixed: refused, and limited to 64 characters |
| Token ids without a row in the embedding table were not checked | Low | Fixed: refused |
| Special tokens in the caption, lyrics or score are encoded as special tokens | Low | Open, as upstream does; by reading, it affects only the requester's own song |

400,000 generated plan texts caused no panic. Scanning cost is linear: at most 38.5 ms for scores up to 800 KB and 8.5 ms for YAML up to 128 KB.

### 2.2 Performance and accuracy

**Parity with upstream.** M3 Ultra, 8-bit checkpoint, depth 2, 256 teacher-forced positions per stage.

| Stage | Largest score difference, first position | Positions keeping another token set | Largest total variation |
|-------|------------------------------------------|-------------------------------------|-------------------------|
| Plan | 0 | 0 | 0 |
| Score | 0 | 0 | 0 |
| Music | 0 | 0 | 0 |

Sampled tokens are not upstream's for the same seed, because upstream draws inside its speculative round. The same seed repeats a song in mlxcel.

**Text rules.** A differential fuzz compared the port with the reference Python during review. The script is not in the repository.

| Input | Cases | Mismatches |
|-------|-------|------------|
| Prompts, including the 4,096-character cut | 2,857 | 0 |
| Score completion | 20,000 | 0 |
| Score metadata | 20,000 | 0 |
| Cuts at given values | 20,000 | 0 |
| YAML plans | 60,000 | Only the listed differences: tabs, repeated anchors, fields read as text |
| Duration rewrites | 1,917 | 78, all on tagged, anchored or block-scalar durations |

**Speed**, optimized build, prefill included, measured before the review changes:

| Stage | Tokens/s |
|-------|----------|
| Plan | 110 to 118 |
| Score | 125 |
| Music | 134 to 139 |

Upstream without its drafter ran the music stage at 126 tokens/s with the prefill excluded, so the two figures are not measured the same way.

### 2.3 Compatibility & Dependencies
- **Breaking Changes**: none.
- **New Dependencies**: `granit-parser` becomes a direct dependency. It was already in the lock file through `serde-saphyr`, which does not expose source spans.
- **Licensing**: `NOTICE` credits ACE-Music-V1-Flash (Apache-2.0) for the derived parts.

### 2.4 Code Quality
- **Test Coverage**: committed vectors come from the reference Python. Stage logic runs against a scripted model without weights. The review broke eight behaviors on purpose: existing tests caught seven, and a new tiny-model test now catches the eighth.
- **Technical Debt**: lower for the Qwen 3.5 forward, where two copies of the layer walk became one, and for `splitmix64`, which moved to `mlxcel_core::utils`. Inlined copies in LFM3-Audio and `imagegen/run.rs` stay, because no test pins their output.

---

## 3. Technical Decisions

### 3.1 New sampling parts instead of options on the existing sampler

**Context:** Existing samplers must not change output, and the two rules differ exactly where values tie, which happens often with bf16 logits.

**Options Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Add modes to `SamplingConfig` | One entry point | Touches the path of every model |
| Keep the rules inside the ACE-Music module | Small change | Not reusable by other models |
| **Separate parts in `mlxcel-core` (Chosen)** | Reusable, existing paths untouched | Two sets of sampling rules to know about |

**Trade-offs:** The server's batched sampler does not know the new rules. #3944 can use the penalty directly, since it takes one history per row.

### 3.2 An output head over part of the vocabulary

**Context:** Upstream gathers the allowed rows of the quantized table.

**Rationale:** `VocabSubsetHead` takes token ranges. One contiguous range is a slice that shares the table's memory, which covers the plan and score stages. Several ranges are copied once at load, which covers the music stage. Scores equal the full head bit for bit for bf16 and nine packed layouts. A table with an active runtime LoRA is refused, because its terms are not stored per row.

**Trade-offs:** A dense float32 table differs by up to 1.9e-6 when the subset has one or two tokens.

### 3.3 Share one stage, not the stage order

**Context:** The issue asked whether a generic multi-stage driver can be separated from the ACE-Music rules.

**Rationale:** Sampling one stage until a marker, a stop token or a limit is neutral and lives in `src/musicgen/stage_decode.rs` behind a model trait and a text trait. Which stage follows, what a retry changes and how a score is repaired are ACE-Music rules and stay in `stages/driver.rs`.

### 3.4 Read plan fields as text

**Context:** PyYAML follows YAML 1.1, where a bare `no`, the code for Norwegian, becomes false.

**Rationale:** The reader keeps the text and source span of every field. `language: no` and `timesignature: 4/4` stay as written, and the duration can be replaced without changing anything else.

**Trade-offs:** A few inputs are accepted or refused differently from PyYAML. A refused plan is repeated, not fatal.

### 3.5 Require a language when nothing names one

**Context:** Upstream falls back to the `py3langid` classifier.

**Rationale:** The issue proposed no new dependency. An explicit option wins over the plan, lyrics without words give `zxx`, and otherwise the error names `vocal_language`. The maintainer has still to confirm this rule.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
SongRequest -> checks -> prompt
  plan:  <think> YAML </think>, up to 5 attempts, up to 8 passes to write given values
  score: optional; supplied, generated, or repaired to its last complete bar
  music: music tokens until a stop token or floor(seconds * 25)
-> Song { plan, metadata, score, codes, condition, stages, warnings }
```

### 4.2 Key Code Changes

**`src/musicgen/ace_music/stages/`**: the public API, `AceMusicLm::load` and `AceMusicLm::write_song`. The callback runs before every model evaluation, and an error from it cancels, as in the DiT.

**`src/musicgen/stage_decode.rs`**: random numbers come from the stage seed and the token's position, never from MLX's global generator, so other work in the process cannot change a song.

**`src/models/qwen3_5.rs`**: `forward_layer_state_hidden` returns the hidden state and checks shape, state and position limit before any cache moves.

**`src/musicgen/python_text.rs`, `yaml_fields.rs`**: Python's line splitting, stripping and `.15g` formatting, and YAML fields with spans.

**`src/tokenizer/qwen3_5.rs`**: the text split that transformers uses for Qwen 3.5. The published `tokenizer.json` gives other ids for Thai and Hindi.

---

## 5. Learning Points

### 5.1 Ties are common in half precision

**Concept:** bf16 logits near 12 move in steps of 1/16, so equal values are normal and a rule for ties changes the kept set.

**Application in this PR:** Truncation counts tied tokens in id order, as upstream does, and the penalty runs in float32.

### 5.2 Compare the reference in the way it is really run

**Concept:** A reference script can take a path that the real program never takes.

**Application in this PR:** The first comparison differed by up to 0.0625 because the script scored all prompt rows in one quantized product. Upstream scores only the last row. Fixing the script gave 0, and no tolerance was widened.

### 5.3 A text format is defined by its reader

**Concept:** Python's `splitlines`, `strip` and `\d` accept more characters than Rust's `lines`, `trim` and `is_ascii_digit`.

**Application in this PR:** Small helpers implement the Python rules, with vectors that contain those characters.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| ABC notation | Text format for melodies, with a header and bars | The optional score |
| Nucleus (top-p) | The most probable tokens whose mass reaches `p` | Measured here after top-k renormalization |
| Tied head | An output layer that reuses the embedding table | What the subset head takes rows from |
| Teacher forcing | Feeding fixed tokens instead of sampled ones | Makes the distributions comparable |

### Related PRs/Issues
- Issue #3939: the issue this PR closes. Issue #3937: the epic.
- PR #3952: the looped language model. PR #3946: the DiT and its `Condition`. PR #3948: the audio decoder.
- Issue #3942: CLI and server. It must set `use_abc` (off by default here, on upstream) and expose `vocal_language`.
- Issue #3944: the drafter.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 53 before this report |
| Lines added | +6,505 (before this report) |
| Lines deleted | -86 (before this report) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | ACE-Music plan, score and music token stages |
| Shared parts | 4 | Window penalty, exact truncation, subset head, stage decoding |
| Code Quality | 2 | One layer walk in Qwen 3.5; one shared `splitmix64` |

### Related Commits
| Hash | Message |
|------|---------|
| `21cd05d94` | feat(sampling): add window penalty, exact truncation, subset head |
| `7520c65e5` | refactor(qwen3_5): share one walk between logits and hidden states |
| `6ca428d53` | feat(audio): generate the ACE-Music plan, score and music tokens |
| `6d48dc3b1` | refactor(audio): share splitmix64 with the stage decoder |
| `c4373d9b8` | test(audio): cover the stage model without the real checkpoint |
| `a8cc6156b` | test(audio): fail when a stage scores tokens it may not emit |
| `3f12d9a60` | docs(core): name both callers of splitmix64 the way the roster check reads |
| `e5292a57c` | fix(audio): refuse ACE-Music requests that cannot fit before the plan |
| `47c3384c3` | fix(audio): release ACE-Music caches and cancel inside a prefill |
| `7948ce2cd` | test(audio): pin ACE-Music cancellation and release, document request limits |

---

## 8. Follow-up Actions

### Required
- [ ] Confirm the language rule (maintainer).
- [ ] Run the BF16 checkpoint and CUDA.
- [ ] Write a song near 15,000 tokens on the real checkpoint. Memory at that length is only extrapolated (about 17 KB per token, measured over 3,000 tokens).
- [ ] Listen to output once the pipeline is connected.

### Future Improvements
- Check whether mlxcel's general loader should use the transformers split for other Qwen 3.5 checkpoints. Only the ACE-Music tokenizer was compared, so this is an inference.

---

## Appendix

### A. Test Results
All on the branch after merging main at `43cfb45c4`:
- **Main crate**: 577 library tests of the music, Qwen 3.5, Qwen3-Next, Qwen4-Exp, SenseNova-Loop and tokenizer modules passed, 0 failed, 34 ignored.
- **`mlxcel-core`**: 229 sampling, subset head and `splitmix64` tests passed, 0 failed, 1 ignored.
- **Real 8-bit checkpoint**: the four stage tests pass, with the distributions equal to upstream's. The #3952 logit comparison still gives a maximum error of 0 at depths 1, 2 and 3.
- **Contract tests, repository check scripts, fmt and clippy**: pass.
- **Ignored by default**: the checkpoint tests, because they need local files.

### B. References
- Upstream source: `acemusic/lm/contract.py`, `stages.py`, `conditions.py` and `acemusic/backend/mlx/sampled_round.py` in https://github.com/ACE-Music/ACE-Music-V1-Flash at d51f48d9.
