# PR #3970: Stream ACE-Music songs over HTTP while they are written

**Date**: 2026-12-14

**Reviewer**: -

**Status**: Completed (Closes #3943; nobody has listened to any output, and whether one client should be limited needs a maintainer decision)

**Languages**: Rust, Python (CI allowlist)

**Risk Level**: Medium (streaming is opt-in, but the finished WAV of `POST /v1/audio/music` now goes through the new reply too, and a slow reader can hold the only music worker)

## Executive Summary

`POST /v1/audio/music` with `"stream": true` now sends 16-bit PCM while the language model is still writing the song. On an M3 Ultra a 175 s song starts to play after 31 s and arrives 1.8 times faster than it plays. The song is rendered in fixed windows of 768 tokens that are crossfaded, and the audio reaches the client through a bounded reply that pauses the worker when the client is slow and gives up when it is too slow. Without `stream` the reply keeps its headers and its bytes.

**Not done:** nobody has listened to the output, so this report says nothing about how a stream or its window seams sound. Linux, CUDA and ROCm were not run, nor were the bfloat16 and 4-bit checkpoints.

---

## 1. Problem Statement

### 1.1 Background
PR #3965 added whole songs: plan, score, music tokens, one DiT pass, decode, WAV. The client hears nothing until all of it is done. Issue #3943, part of the ACE-Music epic #3937, asks for audio during the writing, as upstream does it.

### 1.2 Existing Issues
- **No partial reply**: the audio worker returned one finished buffer.
- **No part for growing audio**: `overlap_chunks` needs the total length in advance and cuts in the overlap instead of blending. `istft` adds windowed spectrum frames.
- **Replies without a bound**: a finished WAV, 115 MB for a 600 s song, stayed in memory until its client had read it. The report of #3965 left this open.
- **Tokens hidden from the caller**: the stage callback reported only how many tokens existed, not which.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A few slow clients keep all others waiting | High | Open (section 3.3) |
| Window seams or the level sound wrong | High | Unknown (nobody has listened) |
| A player runs dry on a slower machine | Medium | Expected below about 1/2.4 of the measured speed |
| The finished WAV changes with the new reply | High | Low (both reference songs have the same MD5 as before) |

---

## 2. Technical Review

### 2.1 Security
The implementation review found one HIGH issue. The security review found no CRITICAL or HIGH one.

| Issue | Severity | Status |
|-------|----------|--------|
| The client limits stopped when the model failed in the middle of a stream | High | Fixed in `a44b26528` |
| A few clients can keep all others waiting, because nothing limits one client | Medium | Open, documented |
| The docs gave the limits of one slow client, not what they add up to | Medium | Fixed in `5addfde86` |
| `start` and `send` woke the connection while holding the reply's lock | Low | Fixed in `248babd86` |
| A song whose worker finished just after its last chunk was taken was missing from the metrics | Low | Fixed in `248babd86` |
| A finished reply given up before its head was sent claimed a `content-length` of 0 and looked complete | Low | Fixed in `248babd86` |
| A request timeout too long for the clock made every streamed request panic (only the operator can set it) | Low | Fixed in `248babd86` |
| The socket of a client that was cut off stays open until `--timeout` | Low | Left, as on every route |

**The HIGH finding.** When the model fails, the audio it has finished stays in the queue, because it is still good. `Shared::check`, the function behind the watchdog, ended as soon as the reply was broken. From then on nothing timed the client, and one that had stopped reading could hold up to 8 MiB until the socket timeout, an hour by default. The check now ends only when the reply has ended **and** the queue is empty. The test `the_tail_of_a_failed_worker_is_given_up_too` fails without the change.

### 2.2 Performance
Mac Studio, M3 Ultra, 512 GB, `ACE-Music-V1-Flash-8bit`, default settings. The song is an instrumental with `duration` 180 and seed 42: 4,374 tokens, 175.0 s, through HTTP, three runs per variant.

| | One worker (shipped) | Second thread (experiment) |
|---|---|---|
| First audio | 31.31, 31.48, 30.77 s (mean 31.19) | 31.49, 30.81, 30.94 s (mean 31.08) |
| Last audio | 96.59, 95.96, 95.70 s | 93.26, 92.12, 91.96 s |
| Real-time factor | 0.552, 0.549, 0.547 | 0.533, 0.527, 0.526 |
| Smallest lead before a window arrives | 11.92, 12.13, 12.01 s | 12.47, 12.52, 12.54 s |
| Moments with a lead below zero | none | none |

The lead is how far the received audio is ahead of a player that starts at the first byte. Its true minimum is 0.34 s, right after that byte: the first 64 KiB chunk has arrived and the rest of the decoder's first 4.5 s piece follows. About 22 s of the wait for the first audio are the plan and the score. A window takes 2.6 s in the DiT and 2.2 s in the decoder.

**Model memory**, one solver interval:

| Streamed | MLX peak | `--estimate-memory` |
|---|---|---|
| 180 s (4,374 tokens) | 8.98 GiB | 10.24 GiB |
| 600 s (15,000 tokens) | 9.22 GiB | 11.57 GiB |

### 2.3 Compatibility & Dependencies
- **Breaking Changes**: none over HTTP. In Rust, `MusicGenerationModel` and `MusicModelProvider` each have a new required method, `stream`.
- **New Dependencies**: none.
- **New request field**: `stream`, default `false`. A streamed reply is `audio/pcm;rate=48000;channels=2` with `x-mlxcel-seed`. It has no `content-length` and no `x-mlxcel-music-tokens`, because neither is known at the start.
- **Licensing**: `NOTICE` names the upstream files that the timeline and the streaming mode follow.

### 2.4 Code Quality
- **Test Coverage**: 46 new tests that need no checkpoint, and 3 ignored ones that do. The limits are tested with paused time, the route over real sockets.
- **Technical Debt**: `crossfade_timeline.rs`, `audio_reply.rs` and `musicgen/streaming.rs` name no ACE type. Speech replies were not moved to the new reply, since nothing streams speech.

---

## 3. Technical Decisions

### 3.1 Fixed windows and a timeline that only does bookkeeping

**Context:** Music tokens arrive one at a time. The DiT renders windows, and a window's end changes once the next one exists.

**Rationale:** The mode is the one that upstream's `generate.py` selects with `fixed_window=True`. Windows cover the tokens 0..768, 512..1280, 1024..1792 and so on; the last one ends with the song. The overlap of 256 frames is used twice:

- **In the DiT**, the last window's latents are the reference. The first 240 are locked, and the last 16 (`redo`) may change. Every window uses the song's seed.
- **In the audio**, the new window is faded in linearly over the whole overlap.

`CrossfadeTimeline` answers three questions: which window is next, how its samples blend, and which samples no later window can change. After a window that ends at frame `e`, everything before `e - 256` is final and leaves at once. The rest waits as `pending`. When the song ends exactly on a window, no further window exists and `finish` gives the tail out.

The timeline takes a window's audio in pieces of any length. This is why the first audio leaves after the decoder's first piece and not after the whole window. A property test compares every sample, bit for bit, with a formula that does not know the arrival order, for songs of 2 to 15,000 frames.

**Trade-offs:** The tokens equal those of the whole song, because every draw is keyed by seed and position. The audio does not: the whole-song mode renders everything in one DiT pass. A stream is another rendering of the same tokens, not a copy with small errors. A song shorter than 768 tokens sends nothing until it is complete.

### 3.2 A bounded reply with its watchdog beside the body

**Context:** The worker is a thread that produces audio faster than it plays. The client is a socket of unknown speed.

**Rationale:** `ReplyProducer` (worker) and `AudioReply` (response body) share a queue of chunks of at most 64 KiB. At 8 MiB, 43 s of audio, `send` blocks, and since the model calls it, the song pauses. Dropping the body cancels the song.

A blocked worker needs a limit on the wait. A timer inside the body would not work: hyper does not poll a body while its socket is blocked, so the timer would sleep in exactly the case it exists for. The watchdog is therefore a Tokio task of its own. It sleeps until the next limit could be reached, checks, and either sleeps again or gives the reply up.

| Limit | Value | Meaning |
|---|---|---|
| Idle | 30 s | Audio waits and the client takes none of it. Each chunk taken starts the time again |
| Average | 64 KiB/s after 30 s of grace | Total waiting time may not exceed 30 s plus the bytes taken at that rate |
| Request timeout | 1,800 s by default | Covers the song until it is written, queueing included |

Only time in which audio waited counts, so a slow model is never charged to the client. 64 KiB/s is a third of playback speed, so a player that reads in real time is never cut off. The request timeout ends with the writing; the tail in the queue has only the client limits. Because a full queue stops the writing, slow reading does use up the request timeout until the last 8 MiB.

**The finished WAV uses the same type.** It is not bounded in bytes, since all of it is queued from the start. It is bounded in time, and its memory is freed chunk by chunk as it is read. In the test on the real server the heap fell from 181.5 MB to 166.1 MB after 15.8 MB were read, and to 149.7 MB after the client was cut off; an idle server had 146.6 MB.

### 3.3 What the limits still allow

A slow client pauses the only worker, so the limits for one client decide how long others wait. A 600 s song is 115.2 MB. Read at just above 64 KiB/s, it keeps the worker until all but the last 8 MiB are taken: **about 28 minutes after the first audio**, against 276 s for the same song without `stream`. The request timeout is the upper limit. The calculation was checked with a smaller case: a 90 s song read at 72 KiB/s held the worker for 107 s.

There is no limit per client, so a few such clients can keep everyone else waiting. The docs say so and advise a limit in front of the server. A limit per client or a higher minimum speed was left as a separate decision, because the first needs a notion of client identity and the second cuts off slow but honest connections.

Memory is the smaller problem. Calculated for this machine, finished WAVs that are all read at the slowest speed take 0.7 GB together with one solver step and no score, and 0.44 GB with the default settings. Streams add about 0.1 GB.

### 3.4 One worker that alternates

**Context:** The language model, the DiT and the decoder share one GPU. The issue asked to measure both designs and set the criteria: no playback gap first, then time to first audio.

| Option | Pros | Cons |
|--------|------|------|
| Second thread for DiT and decoder | Song complete 3.8% sooner | Own MLX stream, a second owner of model state, cancellation and errors across threads |
| **One worker that alternates (Chosen)** | One owner, one cancellation path | The language model waits 4.8 s per window |

**Rationale:** Neither variant has a gap. The first audio differs by 0.1 s, less than the 0.7 s between runs of one variant. The criteria do not separate them, so the simpler one ships. All six runs gave the same bytes.

**Trade-offs:** The 3.8% is given up. A second thread gains little here because both compete for the same GPU. On hardware where that is not so, the measurement would have to be repeated. The experiment build is not in the PR.

### 3.5 Errors after the first byte

**Rationale:** The response head is sent when the first audio is queued. Until then an error has its status: `400`, `500`, `503`, `504`. Afterwards the only honest signal is a body that does not end properly. HTTP/1.1 lacks the final chunk, HTTP/2 resets the stream, and the reason is in the server's log. With a request timeout of 28 s in the middle of a song, curl reported 18 over HTTP/1.1 and 92 over HTTP/2. Dropping a `ReplyProducer` without `finish` counts as a failure, so a panic cannot look like a complete song.

What happens to finished audio depends on the cause. After a model error it stays queued for the client. After a timeout or a shutdown it is discarded, because the server should not wait for a client then.

**Trade-offs:** Raw PCM has no header that could state a length, so a client that ignores how the reply ended cannot tell a broken song from a short one.

**Two gaps, found by reading the code for the first version of this report and closed afterwards:**
- `started()` looked at the format before the error, and the worker named the format before it queued audio. A timeout or a shutdown in between gave the client `200` and a broken body without audio. The format now counts only while audio is queued. Otherwise the caller gets the stored error, so the client gets `504` or `503`, also when the audio was discarded before the handler looked.
- hyper 1.13.0 returns from its HTTP/1.1 write loop on a body error before it flushes, and drops what it has taken, up to about 400 KB (2 s). Over a real socket a worker that had failed after its first 4 bytes gave a connection that closed without a single byte, not even the response head. Returning `Pending` once before the error is not enough: hyper then tries one flush, and when the socket is blocked it polls the body again before the rest is written. The reply therefore counts the chunks that the transport holds. hyper keeps the `Bytes` of a chunk until the socket has accepted its last byte, so the drop of the chunk is the signal, and the error follows only when all are gone. The limits for slow clients cover this wait, and a timeout or a shutdown skips it.

**What can still be lost:** over TLS, rustls accepts the bytes before the socket does, up to 64 KiB (0.3 s). With HTTP/1.1 and a client that is behind, that rest can be lost after a model error. HTTP/2 flushes the socket before it lets go of a chunk.

### 3.6 No gain on a stream

**Rationale:** The whole-song mode multiplies a song whose peak is above full scale by one gain. A stream sends its first sample before the peak is known. A gain that changes on the way would be a compressor, with an audible effect that nobody has judged. So samples keep the decoder's level, those above full scale are clipped, and the log has their number: 140 of 16,796,160 in the 175 s song.

**Trade-offs:** A streamed and a finished version of a loud song differ in level by that gain. Issue #3977 will normalize finished songs to -16 LUFS; it does not cover streams, so the two will then differ more often.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
worker thread                                              Tokio
language model --tokens so far--> SongStream
   (waits)                          | window of 768 tokens
                                    v
                           DiT -> decoder -> CrossfadeTimeline
                                                | final samples
                                                v
                     append_pcm16 -> ReplyProducer ==8 MiB==> AudioReply -> hyper -> client
                                                     ^
                                              watchdog task
```

### 4.2 Key Code Changes

**`src/musicgen/stage_decode.rs`, `ace_music/stages/`**: the callback ahead of each token receives the tokens instead of their number, and in the music stage the condition as well. That is the whole hook: streaming runs inside the cancellation callback that already existed. It accepts any number of new tokens per call, which the drafter of #3944 needs.

**`src/musicgen/ace_music/streaming.rs`**: `SongStream` joins tokens, timeline, models and sink. The models sit behind `WindowRenderer`, so the window logic is tested without weights.

**`src/musicgen/streaming.rs`**: `stream_request` checks every piece for shape and non-finite samples before the sink gets it.

**`src/server/{audio_worker,music_model}.rs`, `routes/music.rs`**: a music job is answered whole or streamed, with the same queue places and the same cancellation.

### 4.3 Parity with upstream

Upstream at d51f48d9 wrote 1,494 tokens for a 60 s request: three windows, the last of 470 frames. The same tokens, condition and seeds went through this code.

| Compared with upstream | Max abs | RMS error | Relative RMS |
|---|---|---|---|
| Crossfade alone, equal random windows | 0 | 0 | 0 (bit-identical) |
| Decoder alone, upstream's latents, windows 0 to 2 | 2.05e-2 | 3.9e-4 to 5.0e-4 | 2.7e-3 to 3.2e-3 |
| Latents, upstream's encoded text, windows 0 to 2 | 1.50e-1 | 4.1e-3 to 4.5e-3 | 1.01e-2 to 1.10e-2 |
| Song, upstream's encoded text | 2.55e-1 | 7.26e-3 | 5.00e-2 |
| Song, our own encoded text | 3.07e-1 | 7.96e-3 | 5.48e-2 |
| Floor: upstream with its DiT in BF16 against float32 | 1.41e-1 | 7.51e-3 | 5.18e-2 |

**How to read it.** The last row compares upstream with itself and shows how far the rounding of BF16 alone moves a song. Our RMS difference has the same size: slightly below the floor with upstream's encoded text, slightly above it with our own. The largest single difference is about twice the floor's. This fits BF16 rounding in the DiT as the cause and gives no sign of a logic error, but equal size is not proof of an equal cause. The ignored test fails above a relative RMS of 0.1.

---

## 5. Learning Points

### 5.1 A timeout must run where it is still polled

**Concept:** Backpressure stops the polling of whatever is upstream of it, timers included.

**Application in this PR:** A stalled socket silences the body, so the limit lives in a separate task that shares its state.

### 5.2 "Ended" and "nothing left to do" are different states

**Concept:** Failure ends the production of data, not the ownership of what was already produced.

**Application in this PR:** The HIGH finding came from a watchdog that treated the two as one. The exit condition now names both.

### 5.3 Measure the reference against itself

**Concept:** A relative error of 5% says little without knowing what the reference's own rounding does.

**Application in this PR:** The BF16 against float32 run of upstream turns the number into a comparison and gives the test its limit.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| Backpressure | A slow consumer slows its producer | A full queue pauses the language model |
| Real-time factor | Time to make audio divided by its length | 0.55 here; above 1 a stream cannot keep up |
| Locked prefix | Latents the DiT must keep | 240 of the 256 overlap frames |

### Related PRs/Issues
- Issue #3943: the issue this PR closes. Issue #3937: the epic.
- [PR #3965](3965-ace-music-cli-http-generation-20261214.en.md): whole songs from the CLI and HTTP.
- [PR #3956](3956-ace-music-plan-score-tokens-20261214.en.md): the language model's stages. [PR #3946](3946-ace-music-dit-port-20261214.en.md): the DiT and its window mode. [PR #3948](3948-ace-music-spectral-audio-decoder-20261214.en.md): the decoder.
- Issue #3944: the drafter, which changes the same callback. Issue #3977: loudness of finished songs.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 40 before this report |
| Lines added | +3,866 (before this report) |
| Lines deleted | -140 (before this report) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | `"stream": true` on `POST /v1/audio/music` |
| Shared parts | 4 | Crossfade timeline, bounded reply, `append_pcm16`, streaming method of the family layer |
| Review fixes | 7 | One HIGH, four LOW and the two gaps of section 3.5, each with a test |
| Documentation | 2 | `docs/music-generation.md`, `docs/audio-api.md` |

### Related Commits
| Hash | Message |
|------|---------|
| `dcbd72836` | feat(audio): add a crossfade timeline for growing signals |
| `fced6ab6f` | feat(server): add a bounded audio reply between worker and client |
| `a02ded319` | feat(server): stream ACE-Music songs while they are written |
| `278e0cfdd` | chore: log when the last music token of a streamed song is written |
| `8e0899d5d` | test(audio): compare streamed ACE-Music songs with upstream |
| `8b6f6f5b4` | fix(server): log one line for a streamed song whose client left |
| `cee6efc7c` | chore(ci): allow the reference path of the music parity test |
| `4242338ba` | docs(audio): describe streamed songs |
| `d629cc630` | test(audio): list the crossfade timeline tests as CPU-only |
| `a44b26528` | fix(server): watch the audio a failed worker left |
| `248babd86` | fix(server): close small gaps in the audio reply |
| `5addfde86` | docs(audio): state what slow clients can hold |
| `5bb969053` | docs(audio): point the audio API page at streamed songs |
| `106c5999d` | fix(server): keep status and finished audio of failed streams |
| `04334a3a8` | test(server): make the log test of broken replies parallel-safe |

---

## 8. Follow-up Actions

### Required
- [ ] Listen to a streamed song, above all at the window seams, every 20.5 s (maintainer).
- [ ] Decide on a limit per client or a higher minimum speed (maintainer).
- [ ] Run Linux, CUDA and ROCm, and measure the real-time factor there. Below about 1/2.4 of this machine's speed a player has to buffer.

### Future Improvements
- Normalize finished songs to -16 LUFS (#3977, in progress). Streams are not part of it.
- Run the bfloat16 and 4-bit checkpoints.
- Use the bounded reply for speech once a speech model streams.

---

## Appendix

### A. Test Results
As reported in the PR and its reviews.
- **Unit tests**: crossfade timeline 9, WAV writer 7, `musicgen::` 134, audio reply 21, audio worker 21, music model 4, music route 19, audio route 18, batched decode coverage 14. The contract tests, clippy, fmt and the checks in `scripts/ci` pass.
- **Tokens**: a song of 1,228 tokens, streamed twice, has the plan, score and tokens of the whole one. The first audio comes at token 768.
- **Whole songs**: both reference songs of #3942 are unchanged, MD5 `55024a64e32bd7cfe106e39759d3bfe8` and `c88c8f45674ad8ed0fced06e12ee0e15`.
- **Build under test**: the scheduling, parity and memory numbers come from earlier commits of the branch. A release build of `5bb969053` repeated both whole songs, the 175 s stream (first audio 31.8 s, real-time factor 0.555, same bytes), a streamed song with lyrics, a stalled client and a disconnect. The merge of main in `925aa7ef4` came after that and also brings changes to `mlxcel-core`. On a release build of `04334a3a8`, which includes it, the 175 s stream gave the same bytes again: first audio 30.6 s, real-time factor 0.546, smallest lead 0.34 s. The other checks were not repeated there.
- **Not run**: the full test suite, remote CI, Linux, CUDA, and the bfloat16 and 4-bit checkpoints.

### B. Clients on the real server

| Client | Result |
|---|---|
| Reads at playback speed, 179.5 s song | Complete after 189.4 s |
| Reads at 32 KiB/s | Cut off 100 s after the first audio, with 4.59 MB taken and 8.33 MB waiting |
| Reads nothing after the first bytes | Cut off after 30 s with 8.34 MB waiting; the heap grew by 19 MB at most. The request behind it got its first audio 40.3 s after the stall began |
| Closes during plan, score or music | The song stops within 30 ms |
| Closes at the first audio, or 3 s later | Stops within 271 ms and 30 ms; the next song succeeds |
| HTTP/2 | Same bytes as HTTP/1.1; a reset stops the song |

### C. References
- User documentation: [`docs/music-generation.md`](../../docs/music-generation.md), section "Streaming".
- Upstream: `acemusic/timeline.py`, `acemusic/pipeline.py` and `src/tests/test_timeline.py` in https://github.com/ACE-Music/ACE-Music-V1-Flash at d51f48d9.
