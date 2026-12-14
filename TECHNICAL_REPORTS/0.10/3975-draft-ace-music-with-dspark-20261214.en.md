# PR #3975: Draft ACE-Music's language model with DSpark

**Date**: 2026-12-14

**Reviewer**: -

**Status**: Completed (Closes #3944; nobody has listened to the songs, and speed was not measured again after the review fixes and the merges of main)

**Languages**: Rust, Python (CI allowlist)

**Risk Level**: Medium (drafting is on by default when the checkpoint has a drafter that fits, and it can change which song a seed gives)

## Executive Summary

ACE-Music's language model now uses the small DSpark drafter that ships in the checkpoint's `drafter/` directory. The drafter proposes the next tokens, the language model checks them as one block, and every token is still drawn by the language model with the stage's own sampler. On an M3 Ultra with the 8-bit checkpoint the plan went from 123 to 176 tokens per second, the score from 124 to 310 and the music from 143 to 182. `--draft` and `--music-draft` control it.

**Read the speed with these limits.** The numbers are from before the review fixes and before main was merged, and were not measured again. The table comes from a test binary, not from a release build. Only the 8-bit checkpoint on one M3 Ultra was run.

**A seed can give a different song with drafting on than with it off** on the real checkpoint. The distribution of songs is meant to stay the same; section 3.1 says why, and what rounding does to it. Nobody has listened to any of the songs.

---

## 1. Problem Statement

### 1.1 Background
The language model writes a song in three stages: plan, score and music tokens. In the 60 s songs of this PR it takes 18 to 21 s without drafting, against 8 to 9 s for the DiT and the decoder together. The checkpoint brings a drafter for it, `Qwen3DSparkModel` with five layers, which mlxcel ignored until now. Issue #3944, part of the ACE-Music epic #3937, asks to use it without changing the distribution of what is sampled.

### 1.2 Existing Issues
- **Speculation did not know the loop**: ACE-Music runs its layers 8 to 15 up to three times per token. The capture, verify and rollback code of Qwen 3.5 walked physical layers, so looped models refused it.
- **No stochastic DSpark**: the existing DSpark path drafts for greedy decoding only, and every ACE-Music stage samples.
- **Penalty inside a block**: the stage sampler penalizes recent tokens. In a block the recent tokens are drafts that are not yet on the host.
- **Full output heads**: the drafter scores 280,845 tokens, while the music stage can emit 32,770.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A song for a known seed changes after the update | Medium | High with a drafter in the checkpoint; `--draft off` gives the earlier song |
| Drafted songs sound worse | High | Unknown (nobody has listened) |
| A damaged drafter stops the server | High | Low (every tensor is checked before use) |
| Drafting is slower on other hardware or precisions | Medium | Unknown (not run) |

---

## 2. Technical Review

### 2.1 Security
The implementation review found no CRITICAL or HIGH issue. The security review found one HIGH issue.

| Issue | Severity | Status |
|-------|----------|--------|
| Most drafter tensors were loaded without a shape check, and a wrong one would make MLX throw in the middle of a request, which ends the server | High | Fixed in `f192e0c1a` |
| An unasked drafter with unusable tensors or a damaged shard index stopped music generation | Medium | Fixed in `89ebe1f7f` |
| An unasked drafter could fail the memory preflight | Medium | Fixed in `f192e0c1a` |
| Nothing tested that the drafter reads every kept token once | Medium | Fixed in `89ebe1f7f` |
| Quantizing the drafter left the stored tensors in MLX's buffer cache until the first song | Medium | Fixed in `f192e0c1a` |
| The generic `--draft-model` loader lacks the same shape checks | Low | Open, older than this PR |
| The accepted count includes drafts after the stop of a stage's last block | Low | Left, at most 8 per stage |

**The HIGH finding.** Drafting is on by default, so a bad `drafter/` directory reaches users who never asked for it. `take_dspark_tensors` now takes exactly the tensors a DSpark drafter runs and refuses, by name, one that is missing, misshaped or not dense floating point. `check_dspark_dimensions` refuses zero, huge and inconsistent dimensions from `config.json` alone. The review found the problem by reading; the abort itself was not reproduced.

### 2.2 Performance
Mac Studio, M3 Ultra, 512 GB, `ACE-Music-V1-Flash-8bit`, loop depth 2, drafter quantized to 8 bits. Each figure is the mean over three 60 s requests, with the prefill included. The plain column averages 24 runs placed between the drafted ones. The table was recomputed from the logs for this report and matches the PR.

| Stage | Plain | Best greedy length | Best coupled length | Default |
|---|---|---|---|---|
| Plan | 123 | 176 (length 4, 1.85 accepted) | 173 (length 4, 2.13 accepted) | greedy 4 |
| Score | 124 | 310 (length 8, 5.75 accepted) | 284 (length 7, 5.52 accepted) | greedy 8 |
| Music | 143 | 118 (length 1, 0.15 accepted) | 182 (length 3, 1.21 accepted) | coupled 3 |

**Where these numbers come from.** They are from an optimized test binary (Cargo profile `test-fast`), built before the review fixes `89ebe1f7f` and `f192e0c1a` and before main was merged. `89ebe1f7f` changed how a round reads its results, and the merges changed shared code in `mlxcel-core`. The PR notes that compiles ran beside the third request; its plain score runs vary from 92 to 127 tokens per second.

**A release build, also from before the fixes.** Six prompt and seed pairs, once each with drafting off and on:

| Stage | Off | On |
|---|---|---|
| Plan | 116 to 120 | 120 to 220 |
| Score | 121 to 127 | 264 to 391 |
| Music | 135 to 142 | 167 to 185 |

Drafting was faster in every stage of every pair, but the smallest gain is small: 117 to 120 tokens per second for one plan. The two songs of a pair usually differ, so this compares rates and not the same work.

**Loop depths 1 and 3**, one 60 s song each, also before the fixes: music went from 175 to 201 and from 112 to 137 tokens per second.

**Memory**, drafter at 8 bits:

| Song | Peak without drafting | Peak with drafting | `--estimate-memory` with drafting |
|---|---|---|---|
| 60 s | 8.6 to 8.9 GiB | 10.2 to 10.5 GiB | 12.4 GiB |
| 600 s | not run here | 11.5 GiB | 13.9 GiB |
| 600 s, streamed, one solver step | not run here | 10.8 GiB | 13.9 GiB |

### 2.3 Compatibility & Dependencies
- **Breaking Changes**: no API is removed. With a drafter in the checkpoint the default changes: a seed can give another song than before. `--draft off` restores the earlier behavior, and both sample songs are then byte-identical to those of #3965.
- **New options**: `--draft` for `generate-music` and `--music-draft` for both server binaries. Values are `on`, `off`, or lengths of 0 to 8 such as `plan=4,score=8,music=3`.
- **New Dependencies**: none.
- **Licensing**: `NOTICE` names the new file that derives from upstream's `sampled_round.py`.

### 2.4 Code Quality
- **Test Coverage**: 36 new tests that need no checkpoint and 5 ignored ones that do.
- **Technical Debt**: the parts meant for reuse (the visit-plan speculation, the restricted heads, the tensor check and the drafted round) name ACE-Music only in comments. `sampled_verify.rs` was left alone, because it has no window penalty and no noise by position.

---

## 3. Technical Decisions

### 3.1 The target's own draw decides, with the noise of its position

**Context:** Plain decoding already draws a token as the argmax of `log p + noise`, where the Gumbel noise depends only on the stage's seed and the token's position.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Accept with probability `p / q`, redraw from the residual (upstream, route B) | Accepts somewhat more | Needs a redraw, and gives another text than plain decoding even without rounding |
| **Compare each draft with the target's own draw (Chosen, route A)** | One rule, and the plain text wherever the scores are equal | Accepts less than the bound of route B |

**Rationale:** A verified block gives the target's scores for every position. Each row is sampled as plain decoding would sample it: the same penalty, with the drafts before the row counted in its window, the same truncation and the same noise. The stage keeps these draws up to and including the first that differs from its draft. A draft is therefore never emitted because the drafter proposed it. It only decides how many of the target's draws one round can use.

**What is exact and what is not.** Where a block computes the same scores as single steps, the drafted text *is* the plain text. The tests show this on a tiny looped model: for the score stage at depths 1 to 3, and for the plan and the music at depth 2. The real 8-bit checkpoint does not have this property. A block rounds differently from single steps, and at all positions compared the scores differed. A draw near a tie can then fall the other way, and the song goes on from that token. In the three measured requests the music tokens of the drafted song equal the plain ones for only 2 to 75 tokens.

The size of the effect was measured as the total variation between the two distributions a token is drawn from. In the music stage the mean is 0.017 for blocks against single steps, and 0.018 for two plain runs whose prefill is cut differently. So drafting adds about as much rounding noise as plain decoding already has. In the plan single positions can move much further: the largest distance is 0.93 for blocks and 0.71 for the other prefill. This is evidence about token distributions, not about how songs sound.

**Trade-offs:** The same seed repeats its song only with the same `--draft` setting. The length matters too, since it changes the blocks.

### 3.2 Two ways to propose

**Context:** A draft is accepted when it equals the target's draw. The drafter can guess that draw in two ways.

- **Greedy**: propose the drafter's best token. This is right as often as the target draws that token.
- **Coupled**: draw from the drafter's scores with the same penalty, truncation and noise that the target will use at that position. Where the two distributions agree, so do the draws.

**Rationale:** The plan and the score are predictable, and there greedy is the faster rule at its best length, although coupled accepts slightly more. In the music the best token is rarely the one drawn: greedy accepts 0.15 to 0.21 per round and is slower than plain decoding at every length. Coupled accepts 1.21 of 3. Without it, music drafting would have to be off, as it is in upstream's C++ backend according to issue #3944.

**Why upstream's rule was not ported:** the mean of `sum(min(p, q))` bounds what it can accept. For the music at length 3 that is 1.61 per round, against 1.37 for coupled drafts on the same blocks. Counting the extra token each round yields, this is at most 10% more tokens per round, before the cost of the redraw.

### 3.3 On by default, strict only when asked

**Rationale:** Issue #3944 wants drafting off wherever it is not faster. It was faster in all three stages, so it is on when the checkpoint has a drafter that fits. How a problem is reported depends on who asked:

| Setting | Drafter missing | Drafter incomplete or unusable |
|---|---|---|
| omitted | Plain decoding | Warning, plain decoding |
| `on` or lengths | Error | Error |
| `off` | Not loaded | Not loaded |

"Fits" means: a list of visits for the loaded loop depth in `target_layer_ids_by_depth`, the language model's width and vocabulary, and a block at least as long as the longest draft.

**Trade-offs:** Users get the speed without an option, but also about 2 GiB more memory and other songs for known seeds.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
newest token --> StageDrafter --> up to 8 proposals
                     ^                  |
                     |                  v
     hidden states   |      [newest token, proposals]
     of 5 visits     |                  |
                     |                  v
                     +---- verify_layer_state (one block, all visits)
                                        |
                     stage sampler, one draw per row
                                        |
                keep up to the first draw that differs
                                        |
                          rollback_layer_state
```

### 4.2 Key Code Changes

**`src/models/qwen3_5_visit_speculation.rs`**: capture, verify and rollback over the visit plan. Caches, snapshots and taps have one entry per visit, so a layer that runs twice has two. Depth 2 has 32 visits. MTP and DFlash of Qwen 3.5 now use the same walk. SenseNova-Loop keeps its refusal.

**`src/models/gated_delta.rs`**: the verify block and the replay after a rollback now take the layer's options. ACE-Music keeps the recurrent state in float32, and a replay that rounded it would leave a different state than plain decoding.

**`src/lib/mlxcel-core/src/drafter/dflash/restricted.rs`**: `RestrictedHead` keeps the rows of `lm_head` and `markov_w2` that a stage may emit. Positions in these scores are the same as in the stage's own head, so drafts and draws can be compared directly.

**`src/lib/mlxcel-core/src/drafter/dflash/tensors.rs`**: the checks from section 2.1.

**`src/musicgen/stage_draft.rs`**: the round, without a model name. Proposals, draws and probabilities are read as one array, so a round waits for the device once.

**`src/musicgen/stage_decode.rs`**: `StageModel::advance` may return several tokens. The decoder still checks each of them for stop token, marker and limit.

**`src/musicgen/ace_music/stages/{drafter,draft_options,lm}.rs`**: what is specific to ACE-Music, that is the config checks, the option values and the wiring.

### 4.3 Streaming

The streaming mode of #3970 runs inside the callback between rounds, so it sees only final tokens. On the real checkpoint a streamed song had the same tokens, plan and score as the whole song with the same seed, with drafting off and on. With the default length of 3 the first window can fill up to three tokens late. A drafted stream through the HTTP server was not run.

---

## 5. Learning Points

### 5.1 Noise by position makes speculation easy to reason about

**Concept:** If the random numbers belong to the position and not to the order of calls, a sampled token is a pure function of the scores and the position.

**Application in this PR:** Verification becomes a comparison of two integers. The tests can demand equal texts instead of similar statistics, and the same noise makes better drafts.

### 5.2 Equal in theory is not equal in floating point

**Concept:** A block and a chain of single steps are the same function, but not the same operations.

**Application in this PR:** The comparison with a second plain run, whose prefill is cut differently, shows how much of the difference plain decoding already has. Without it a distance of 0.017 could not be judged.

### 5.3 Some errors only cost speed

**Concept:** When the target decides every token, a drafter that has lost its place still gives correct text. Text tests cannot see it.

**Application in this PR:** `the_drafter_reads_every_kept_token_once` compares the drafter's scores with those of one that read the whole text at once.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| DSpark | A drafter that proposes a block from the target's hidden states, with a Markov head that links neighboring tokens | Ships with the checkpoint |
| Visit | One run of a layer for a token | A looped layer has several, each with its own cache |
| Total variation | Half the summed difference of two distributions, 0 to 1 | Measures what block rounding does |
| Coupled draft | A draft drawn with the target's random numbers | Makes drafting pay in the music stage |

### Related PRs/Issues
- Issue #3944: the issue this PR closes. Issue #3937: the epic.
- [PR #3952](3952-ace-music-looped-language-model-20261214.en.md): the looped language model. [PR #3956](3956-ace-music-plan-score-tokens-20261214.en.md): its three stages and their sampler.
- [PR #3965](3965-ace-music-cli-http-generation-20261214.en.md): the CLI and the server route. [PR #3970](3970-stream-ace-music-over-http-20261214.en.md): streaming.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 57 before this report |
| Lines added | +4,857 (before this report) |
| Lines deleted | -412 (before this report) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | Drafted stages, with `--draft` and `--music-draft` |
| Shared parts | 4 | Visit-plan speculation, restricted heads, drafter tensor check, drafted round |
| Review fixes | 5 | The fixed rows of section 2.1 |
| Documentation | 4 | `docs/music-generation.md`, `docs/audio-api.md`, `docs/supported-models.md`, `docs/README.md` |

### Related Commits
| Hash | Message |
|------|---------|
| `35f6f80ea` | feat(qwen3_5): run the speculative forwards over the visit plan |
| `33e721263` | feat(drafter): read quantized DSpark matrices and score a vocabulary subset |
| `904fe61bf` | feat(musicgen): draft ACE-Music's stages with the checkpoint's drafter |
| `30f872cb9` | docs(musicgen): describe drafting for ACE-Music |
| `98949d507` | test(musicgen): check the law of drafted text at each stage's sampling |
| `89ebe1f7f` | fix(musicgen): keep songs running when an unasked drafter fails to load |
| `f192e0c1a` | fix(musicgen): check every drafter tensor before MLX sees it |
| `ba6ebfa1b` | docs(musicgen): state when a drafter is refused or passed over |
| `6a8b2a6e1` | merge: bring main with ACE-Music streaming into the drafting branch |

Two more merges of main followed, `12fa67a31` and `5675c28b9`.

---

## 8. Follow-up Actions

### Required
- [ ] Listen to drafted songs next to plain ones (maintainer).
- [ ] Measure the speed again on a release build of the merged code.

### Future Improvements
- Run the bfloat16 and 4-bit checkpoints, and other hardware. The default lengths come from one machine.
- Run a drafted stream through the HTTP server.
- Give the generic `--draft-model` loader the same tensor checks.

---

## Appendix

### A. Test Results
- **After the first merge of main (`6a8b2a6e1`)**, from the logs: `musicgen::` 157 passed, ACE-Music loop 24, visit speculation 6, SenseNova-Loop 33, Qwen 3.5 18, gated delta 25, DFlash in `mlxcel-core` 155, window penalty 5. Formatting and clippy pass. The two later merges are not covered by these runs.
- **Songs with drafting off**: both sample songs are byte-identical to the earlier ones, whole and streamed. This was checked with a test binary after the first merge.
- **Server and CLI**: the same request gave the same WAV, for `on` and for `off`. This was checked before the review fixes.
- **Other speculative models**: Qwen3.5-4B with DFlash and Qwen3.8-27B with MTP gave the same text, rounds and acceptance as a binary from before the PR.
- **Failures that are not new**: three ignored tests in `qwen38_mtp_chain_parity` fail on this host, and fail in the same way on the base build.
- **Distribution test**: it fails when the penalty ignores the drafts of the block, and when all positions share one random number.
- **Reported by the PR, no log found**: drafter scores and proposals equal those of mlx-dspark 0.21.3 exactly, in bfloat16 and 8 bits, for one context per stage.
- **Not run**: the bfloat16 and 4-bit checkpoints, hardware other than the M3 Ultra, and a drafted stream over HTTP.

### B. Draft length in the music stage

Tokens per second and accepted drafts per round, mean of the three requests, from the test binary of section 2.2. Plain decoding: 143.

| Length | Greedy | Coupled |
|---|---|---|
| 1 | 118 (0.15) | 153 (0.58) |
| 2 | 114 (0.18) | 178 (0.96) |
| 3 | 102 (0.19) | 182 (1.21) |
| 4 | 98 (0.19) | 177 (1.36) |
| 6 | 86 (0.20) | 155 (1.44) |
| 8 | 74 (0.21) | 145 (1.68) |

### C. References
- User documentation: [`docs/music-generation.md`](../../docs/music-generation.md), section "Drafting".
- Upstream: `acemusic/backend/mlx/sampled_round.py` and `acemusic/backend/mlx/lm_runtime.py` in https://github.com/ACE-Music/ACE-Music-V1-Flash at d51f48d9.
