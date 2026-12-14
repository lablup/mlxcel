# PR #3965: Generate songs with ACE-Music from the CLI and HTTP

**Date**: 2026-12-14

**Reviewer**: -

**Status**: Completed (Closes #3942; nobody has listened to any output, and what to do about replies held by slow readers needs a maintainer decision)

**Languages**: Rust, TypeScript (WebUI strings), Python (CI check)

**Risk Level**: Medium (music is new and opt-in, but the audio worker, the attention budget lookup in `mlxcel-core` and the server's no-chat-model mode are shared with existing features)

## Executive Summary

This PR adds `mlxcel generate-music` and `POST /v1/audio/music`. Both turn a description and optional lyrics into a 48 kHz stereo WAV with ACE-Music-V1-Flash, connecting the language model stages (#3956), the DiT (#3946) and the decoder (#3948). The command, route, provider and worker talk to a family table in `src/musicgen/` and name no ACE type. A song can be cancelled before every token, solver evaluation and decoder chunk. A 600 s song took 276 s on an M3 Ultra and peaked at 9.79 GiB.

**Not done:** nobody has listened to any output, so this report makes no claim about how a song sounds. CUDA and ROCm were not run. Only the 8-bit conversion was run; the original repository's language models are covered by layout tests alone.

---

## 1. Problem Statement

### 1.1 Background
Issue #3942 is the integration step of the ACE-Music epic #3937. Before it, the three models were library functions that nothing called. It uses the whole-song mode: plan, optional score, music tokens, one DiT pass, decode, WAV. Streaming is #3943.

### 1.2 Existing Issues
- **No cancellation on the audio worker**: a timeout freed the caller, but the work ran on. That is tolerable for speech and not for work that takes minutes.
- **A 120 s timeout**: the speech default is shorter than a long song takes.
- **Misleading errors**: a music checkpoint has no `model_type` in its root config, so chat paths could not say what it is.
- **DiT memory**: with Metal's default attention budget, a 600 s song peaked at 15.37 GiB.
- **Image-only special case**: starting a server without `-m` was written for `--image-model` alone.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Speech behavior changes with the shared worker | High | Low (speech commands keep their path and their 120 s default) |
| The scoped budget leaks into another model | High | Low (thread-local, restored on drop and on a panic; unit test) |
| A song that cannot be stopped blocks the route | High | Low (a stop was observed in all five stages on the real checkpoint) |
| Slow readers hold many finished songs in memory | Medium | Open (section 3.6) |
| Songs sound wrong | High | Unknown (nobody has listened) |

---

## 2. Technical Review

### 2.1 Security
The implementation review and the security review each found one HIGH issue. There was no CRITICAL finding.

| Issue | Severity | Status |
|-------|----------|--------|
| A request cancelled while it waited kept its queue place until the running song ended, so clients that had left could hold everyone else at `503` for minutes | High | Fixed in `072cabfb4`, order corrected in `20fddf0dc` |
| The music routes accepted bodies up to the shared JSON limit, about 1.4 GB by default | High | Fixed in `20fddf0dc`: 2 MiB on both paths, `413` above it |
| The first queue fix let a new request pass clients that had waited longer | Medium | Fixed in `20fddf0dc` |
| A finished WAV stays in memory until its client has read it | Medium | Open, needs a decision |
| A rejected plan with a tab put model text close to the prompt into the log | Low | Fixed: the error no longer repeats the value |
| A panic in the language model stages kept the song's caches | Low | Fixed: released by a drop guard |
| The memory estimate could wrap to a small number on absurd tensor shapes | Low | Fixed: saturating arithmetic |
| With a repository id, the checkpoint is downloaded before the request is checked | Low | Left: the limits belong to the detected family. No model work starts |

**Why 1.4 GB.** The shared limit leaves room for 16 images of 64 MiB each in base64. A 400 MB body was read and parsed. Length checks count characters after stripping white space, so padded text passed them and could wait in the queue at that size. The 2 MiB limit comes from the largest legitimate field: a 256 KiB score with every byte written as a six-character `\u` escape is 1.5 MiB.

### 2.2 Performance
Mac Studio, M3 Ultra, 512 GB, `mlx-community/ACE-Music-V1-Flash-8bit`, release build, default settings.

| | Instrumental, 60 s, seed 42 | Lyrics, 60 s, seed 7 | Instrumental, 600 s, seed 42 |
|---|---|---|---|
| Music tokens | 1,475 | 1,492 | 15,000 |
| Samples per channel | 2,832,000 | 2,864,640 | 28,800,000 |
| Plan / score / music | 1.79 / 8.09 / 10.77 s | 1.36 / 6.39 / 10.90 s | 1.79 / 66.83 / 114.36 s |
| DiT / decoder | 4.20 / 4.33 s | 4.25 / 4.33 s | 51.13 / 42.06 s |
| Peak memory (MLX) | 8.85 GiB | 8.60 GiB | 9.79 GiB |
| `--estimate-memory` | 10.19 GiB | 10.19 GiB | 11.57 GiB |
| Raw peak, gain applied | 1.0616, 0.9420 | 0.9641, 1.0 | 0.5610, 1.0 |

The sample count is always `music tokens * 1920`. The two 60 s requests gave byte-identical WAV files through the CLI and HTTP, as did a second set with other seeds and inputs.

**Time from disconnect to the log line that reports the stop:**

| Stage | Stopped at | Delay |
|---|---|---|
| plan | token 119 | 8 ms |
| score | token 397 | 8 ms |
| music | token 686 | 8 ms |
| DiT | evaluation 7 | 76 ms |
| decoder | chunk 9 | 272 ms |

The next request succeeded each time. After the review fixes the runs were repeated on `6f46c98e1`: the WAV files were the same, and the five stops took 8 to 174 ms. The branch has merged main since; the measurements were taken before that merge.

### 2.3 Compatibility & Dependencies
- **Breaking Changes**: none. `--image-model` with `--music-model` but no `-m` is refused.
- **New Dependencies**: none.
- **New settings**: `--music-model` (`MLXCEL_MUSIC_MODEL`), `--music-lm-variant`, `--music-loop-depth`, `--music-request-timeout-secs` (`MLXCEL_MUSIC_REQUEST_TIMEOUT_SECS`).
- **Licensing**: the weights have their own community license, which `docs/music-generation.md` links. Whoever serves them must check it. `NOTICE` already covered the ported directories.

### 2.4 Code Quality
- **Test Coverage**: a stub family drives the run function, command, provider and route without weights. Its limits differ from ACE-Music's, so an ACE-Music limit hard-coded in shared code would show up in the tests. The route is also driven through the real worker for timeout, full queue and disconnect.
- **Technical Debt**: the image-only branches in startup became one "sole side model" path for images and music. The image worker and the audio worker stay two types, because their commands and results differ.

---

## 3. Technical Decisions

### 3.1 A family layer that names no model

**Context:** The epic requires that a second music model can be added without touching the command or the route.

**Rationale:** `src/musicgen/` follows `src/imagegen/`. A `MusicFamily` is a table row: a match on the root config, limits as data, and functions to check a request, check the files, estimate memory and load. `load` returns a `Box<dyn MusicGenerationModel>` with one method, `generate`. Every function but `load` reads only small files and starts no MLX work, so a wrong checkpoint or request fails before the device is initialized. Errors name a `MusicField`, which the CLI turns into an option and the route into a JSON field. A new family adds its module, a row in `FAMILIES` and a row in the architecture registry (`src/models/registry.rs`); a test keeps the two tables in step.

**Trade-offs:** The separation covers code, not every text. The help of `generate-music` states ACE-Music's values (600 s, depth 1 to 3, 15 steps), so a second family would need those lines reworded. The server also does not log `MusicOutput::warnings` itself; they reach the log because the ACE-Music stages write them there.

### 3.2 Cancel through one callback

**Context:** MLX work cannot be interrupted from another thread.

**Rationale:** The model calls `control` before every evaluation, and an error from it ends the request. On the server it reads `MusicCancel`, which holds two flags. The request's flag is set when axum drops the handler of a disconnected client and when the timeout passes. The worker's flag is set at shutdown. A request cancelled before its turn never starts.

**Trade-offs:** The delay is one evaluation, so it grows with the size of a step. The decoder is the slowest to stop.

### 3.3 Queue places that can change hands

**Context:** The queue is a bounded `mpsc` channel, and an entry cannot be taken out of its middle. With songs that run for minutes, the places of departed clients mattered.

**Options Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Leave the entry until its turn | No new code | The HIGH finding |
| Swap the new request into the departed one's place | Small | Passes clients that waited longer (the first fix) |
| **Move the later requests up and put the new one last (Chosen)** | Keeps the order | Holds the locks of all waiting slots for a moment |

**Rationale:** The channel carries an `Arc<Mutex<Option<MusicJob>>>` instead of the job, and the worker keeps weak references to the slots in order. Only when the channel is full does `dispatch_music` look for the oldest cancelled job. It answers that job at once, shifts the later ones up and puts the new one in the last slot. Holding all slots during the move keeps the worker from meeting a gap. Speech commands do not use slots.

### 3.4 An attention budget for one scope

**Context:** The DiT attends over the whole song. Long attention calls are split so that one score matrix stays within a budget, which is 256 MiB on Metal for every model. Several chunks are alive at once, so the peak is a multiple of it.

| 600 s song | 256 MiB (default) | 64 MiB (chosen) |
|---|---|---|
| Peak memory | 15.37 GiB | 9.79 GiB |
| DiT time | 51.3 s | 51.2 s |
| WAV | | identical |

**Rationale:** `AttentionChunkBudget` is a thread-local guard held around the DiT only. A lower global default would have changed every model, and an option would have had to pass through every attention call. `MLXCEL_ATTENTION_CHUNK_BUDGET_MB` still wins.

**Trade-offs:** The budget is read when the graph is built, so the guard must be held while building. 64 MiB was measured on one Mac. On CUDA the default is 1,024 MiB, so the same guard cuts it much further, and nobody has measured the effect. The memory estimate uses constants measured with 64 MiB and does not read the variable. From the code, setting it to 256 would give a peak above the 11.57 GiB estimate.

### 3.5 One peak gain instead of loudness normalization

**Context:** Upstream normalizes to -16 LUFS, applies a soft clip and writes 24-bit samples.

**Rationale:** mlxcel writes the decoder's samples as 16-bit PCM. Only a song whose peak is above full scale is changed, by one gain for the whole song, so nothing is clipped and no distortion is added. A whole-song loudness gain cannot be known while streaming, which #3943 will need. For the two 60 s songs upstream's `track_gain` would have been 0.9943 (raw -15.95 LUFS) and 0.8256 (raw -14.34 LUFS).

**Trade-offs:** Songs differ in loudness. The peak gain has the same problem under streaming, because the peak is known only at the end, so #3943 has to choose another protection.

### 3.6 Timeout, and no cap on finished replies

**Timeout:** 1,800 s, against 276 s for the longest song measured. Time in the queue counts. The default queue holds 8 requests, so by arithmetic the last of 8 waiting 600 s songs would start after about 2,200 s and time out first. Speech keeps 120 s.

**Finished replies:** The server builds the whole WAV before it sends a byte. It stays in memory until the client has read it, 115 MB for a 600 s song. The queue limit does not bound this, because a request leaves the queue when its song starts. `--timeout` ends only connections that stop completely. Songs are made one at a time, so the security review put the growth at roughly 25 to 45 MB a minute on this machine. A cap was not added, because a few stalled clients could then block the route. Streaming changes this path, and the decision is the maintainer's.

### 3.7 Keep all three models loaded
The issue allowed releasing one model before the next. The measured peak does not call for it, and keeping them avoids a reload for every song. MLX's buffer cache is given back after the DiT pass and at the end of every request.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
mlxcel generate-music                POST /v1/audio/music (2 MiB body limit)
        |                                   |
        |                            MusicModelProvider -> AudioWorker
        |                              (queue, timeout, cancel, one thread)
        +--------------+--------------------+
                       v
   musicgen: FAMILIES -> validate_request -> run_request -> limit_peak
                       v
   musicgen/ace_music: plan, score, music -> DiT (64 MiB budget) -> decoder
```

### 4.2 Key Code Changes

**`src/musicgen/{pipeline,registry,probe,run}.rs`**: types and trait, table, detection, request checks and the run function.

**`src/musicgen/ace_music/{checkpoint,model,memory}.rs`**: the directory layout with every missing file in one error, the request mapping, and the estimate. The precision is read from the language model's own config, because the root config of the 8-bit conversion still says `bf16`.

**`src/server/audio_worker.rs`**: `MusicCancel`, the slots and `dispatch_music`.

**`src/server/model_source.rs`, `startup.rs`**: `resolve_sole_model_mode` replaces `resolve_image_only_mode`.

**Shared parts**: `src/audio/peak.rs`, `src/execution/memory_estimate_parts.rs`, `mlxcel-core/src/attention_budget.rs`, and `safetensors_bytes_where` in `mlxcel-core/src/weights.rs`.

---

## 5. Learning Points

### 5.1 A bounded queue bounds entries, not live clients

**Concept:** Admission control counts what is in the channel. If clients can leave, the count includes work that nobody wants.

**Application in this PR:** A cancelled entry makes room when the queue is full. The first fix solved the blocking and broke the order; a test now checks which songs start, and in which sequence.

### 5.2 A shared limit has the size of its largest user

**Concept:** A server-wide body limit is set by the route that needs the most.

**Application in this PR:** A limit sized for images applied to a route whose largest valid body is about 1.5 MiB. A new route should derive its own limit from its fields.

### 5.3 Check length before and after normalization

**Concept:** A check on stripped text does not bound the text that is stored.

**Application in this PR:** White space passed the character limit, and the body limit now bounds it.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| LUFS | Perceived loudness of a whole recording (BS.1770) | What upstream normalizes and mlxcel does not |
| Score matrix | Query-by-key attention weights before the softmax | What the chunk budget bounds |
| Admission control | Refusing work at the door instead of queueing without limit | The `503` of a full queue |

### Related PRs/Issues
- Issue #3942: the issue this PR closes. Issue #3937: the epic.
- [PR #3952](3952-ace-music-looped-language-model-20261214.en.md): the language model. [PR #3956](3956-ace-music-plan-score-tokens-20261214.en.md): its stages.
- [PR #3946](3946-ace-music-dit-port-20261214.en.md): the DiT. [PR #3948](3948-ace-music-spectral-audio-decoder-20261214.en.md): the decoder.
- Issue #3943: streaming. Issue #3944: the drafter.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 87 before this report |
| Lines added | +5,571 (before this report) |
| Lines deleted | -232 (before this report) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 2 | `mlxcel generate-music`; `POST /v1/audio/music` with `--music-model` |
| Shared parts | 5 | Family layer, peak gain, pipeline estimate, attention budget guard, selective tensor sizes |
| Security | 2 | Queue places of departed clients; body limit |
| Documentation | 1 | `docs/music-generation.md` and the pages that link it |

### Related Commits
| Hash | Message |
|------|---------|
| `9e7a12a08` | feat(core): scope the attention chunk budget to a model's pass |
| `b23003bff` | feat(audio): add a music family runtime and the ACE-Music family |
| `c94b35172` | feat(cli,server): generate songs from the CLI and HTTP |
| `819a36914` | test: cover the music flags and preflight in both binaries |
| `c72b26331` | docs: describe music generation |
| `fa2926d82` | update: tidy audio worker comments |
| `f00395ece` | fix: name Metal's real default attention budget in a comment |
| `072cabfb4` | fix(server): give a departed client's queue place to a new song |
| `20fddf0dc` | fix(security): bound music request bodies and keep the queue's order |
| `6f46c98e1` | test: cover the music types, the CLI option names and the route's worker |

---

## 8. Follow-up Actions

### Required
- [ ] Listen to the two sample songs (maintainer).
- [ ] Decide whether finished replies need a bound before #3943 (maintainer).
- [ ] Run CUDA and ROCm, and measure the 64 MiB budget there.
- [ ] Run the original repository's `lm`, `lm-mlx-8bit` and `lm-mlx-4bit`.

### Future Improvements
- Choose a peak protection that works while streaming (#3943).
- Make the memory estimate follow an explicit `MLXCEL_ATTENTION_CHUNK_BUDGET_MB`.
- The language model reads at most 4,096 characters of the block that holds the description, the lyrics and their headings, as upstream does. A request at the limit passes the check and loses its last characters. The docs say so.
- Return warnings about a song, such as a cut score, to the HTTP client. They only reach the server log.

---

## Appendix

### A. Test Results
As reported in the PR and its reviews; nothing was rerun for this report.
- **Implementation review**: 230 unit tests of the touched modules passed. **Security review**: 214 passed, plus the ignored repeat, cancel and panic test on the real language model.
- **Real checkpoint**: an ignored test compares the tokens and samples of two direct runs and the server's provider. Others stop the song in each of the five stages and compare the estimate with the peak at 10 s and 600 s.
- **Timeout**: with 8 s the request got `504` at 8.0 s, stopped in the score, and the next request succeeded.
- **Shutdown**: `SIGTERM` during a song with `--shutdown-timeout 3` cancelled it when the drain ended, exit code 0.
- **Next to a chat model**: a chat request during a song answered in 0.2 s.
- **Contract tests, repository check scripts, WebUI contract check, fmt and clippy**: pass.

### B. References
- User documentation: [`docs/music-generation.md`](../../docs/music-generation.md).
- Upstream loudness code: `acemusic/audio_output.py` in https://github.com/ACE-Music/ACE-Music-V1-Flash at d51f48d9.
