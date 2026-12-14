# PR #3979: Normalize finished songs to -16 LUFS

**Date**: 2026-12-14

**Reviewer**: -

**Status**: Completed (Closes #3977; nobody has listened to the songs, and no song was made with the code after drafting was merged)

**Languages**: Rust

**Risk Level**: Medium (every finished song changes, and there is no off switch)

## Executive Summary

Songs from `mlxcel generate-music` and from `POST /v1/audio/music` without `stream` are now brought to -16 LUFS, as upstream ACE-Music does it. mlxcel measures the loudness of the whole song, applies one gain and then a soft clip. Before, it only lowered songs whose peak was above full scale, so the three songs measured here lay between -14.34 and -23.99 LUFS at the decoder's output. Their files now measure between -16.0000 and -16.0022 LUFS.

**What stays different.** A streamed song keeps the decoder's level, so a streamed and a whole reply to the same request differ in loudness. The file stays 16-bit PCM, where upstream writes 24-bit. There is no option to turn the step off.

**Read the measurements with these limits.** The songs were made before drafting (#3975) was merged into this branch. Drafting is on by default when the checkpoint has a drafter that fits, so the default output for the same seed can now be another song. Only the 8-bit checkpoint on one M3 Ultra was run. Nobody has listened to any of the songs.

---

## 1. Problem Statement

### 1.1 Background
PR #3965 wrote the decoder's audio as it was, with one gain only when the peak was above full scale. Upstream normalizes its listening output instead. Issue #3977, part of the ACE-Music epic #3937, reverses the choice of #3965 for finished songs.

### 1.2 Existing Issues
- **Songs differ in level**: the 60 s lyrics sample measures -14.34 LUFS and the 600 s instrumental -23.99 LUFS at the decoder's output. The second has a peak of 0.5610, so the old code would have left it 9.65 LU quieter than the first.
- **A peak says little about loudness**: the 60 s instrumental has a decoder peak of 1.0616. The old gain took it from -15.95 to -16.47 LUFS because of that peak alone.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Someone needs the decoder's own level in a file | Medium | Low; there is no option for it, only the stream keeps that level |
| A client mixes streamed and whole replies and hears a jump | Low | Medium (documented) |
| The normalized songs sound worse | Medium | Unknown (nobody has listened) |
| The stage is slow on x86 CPUs | Low | Unknown (not run there) |

---

## 2. Technical Review

### 2.1 Security
Neither review found a CRITICAL, HIGH or MEDIUM issue.

| Issue | Severity | Status |
|-------|----------|--------|
| A finite sample near the largest f32, in the last incomplete 100 ms that the measurement drops, gave NaN in the soft clip | Low | Fixed in `c0785f5ef` |
| Two comments were wrong: the reach of the filter, and where `MusicControl` runs | Low | Fixed in `c0785f5ef` |
| After exact digital silence the state of the loudness filter becomes subnormal, which some x86 CPUs compute slowly | Low | Open, not measured on x86 |
| The two outermost filter taps are 1.7e-36 instead of 0, which gives subnormal products for quiet samples | Low | Open, not measured on x86 |

**Finite output.** The first row cannot come from real audio, but the module promises samples in [-1, 1] for every finite input. The filter's input is now limited to 1e30. Upstream's own functions return values that are not finite for such a signal. For this report the fuzz program of the security review was run again: 121,870 random cases with 1, 2, 3 and 7 channels gave only finite samples within [-1, 1], and every block size gave the same bits.

### 2.2 Performance
Mac Studio, M3 Ultra, 512 GB, `ACE-Music-V1-Flash-8bit`, release build, on `099d36ed1`. The loudness, gain, peak and difference rows were computed again for this report, with upstream's `track_gain` and `processed_range` at d51f48d9 on the decoder's float samples. They match the PR.

| | Instrumental, seed 42 | Lyrics, seed 7 | Instrumental, seed 42, 600 s |
|---|---|---|---|
| Length | 59.00 s | 59.68 s | 600.00 s |
| Decoder output | -15.95 LUFS, peak 1.0616 | -14.34 LUFS, peak 0.9641 | -23.99 LUFS, peak 0.5610 |
| Gain, the same in mlxcel and upstream | 0.9943 | 0.8256 | 2.5081 |
| mlxcel's file | -16.0004 LUFS | -16.0000 LUFS | -16.0022 LUFS |
| Upstream's result | -16.0004 LUFS | -16.0000 LUFS | -16.0022 LUFS |
| Peak of the file | 0.9422 | 0.7960 | 0.9886 |
| Largest error of a float sample | 8.3e-7 | 8.3e-7 | 9.5e-7 |
| 16-bit samples that differ, each by one step | 4,006 of 5,664,000 | 3,516 of 5,729,280 | 42,329 of 57,600,000 |
| Time of the stage | 0.29 s | 0.30 s | 3.03 s |
| Peak memory (MLX) | 8.60 GiB | 8.60 GiB | 9.79 GiB |

**What the 16-bit row compares.** It sets mlxcel's file against upstream's float result rounded to 16 bits for this comparison. Upstream itself writes 24-bit samples.

**Cost.** The stage is about 1% of the time of each song. Nearly all of it is the soft clip: in a small program with the same two modules, 600 s took 0.2 s to measure and 2.6 to 2.8 s to clip. The work runs on one CPU thread. It is done in place: that program needed 1.1 MB more at its peak than when it only loaded the 600 s song.

### 2.3 Compatibility & Dependencies
- **Breaking Changes**: no option, request field or reply header changes. The samples of every finished song change. The command prints `measured loudness: -14.34 LUFS, gain: 0.8256` where it printed `raw peak: .., gain: ..`. In the library, `GeneratedMusic.level` has another type and `audio::peak` is gone.
- **Server**: the log has the time of the stage. The loudness and the gain are neither in the log nor in the reply; only the command shows them.
- **New Dependencies**: none.
- **Licensing**: `NOTICE` names the two new files, which derive from upstream's `audio_output.py`.

### 2.4 Code Quality
- **Test Coverage**: 13 unit tests for the two modules and 2 new ones for `run_request`. The 3 tests of `peak.rs` are removed with it. Reference values in the tests come from upstream's functions.
- **Technical Debt**: both modules take their parameters as arguments and use no music type. ACE-Music appears only in the comments that name the source.

---

## 3. Technical Decisions

### 3.1 Upstream's algorithm, sample for sample

**Context:** "-16 LUFS" alone leaves many details open: the gates, what happens to short audio, the curve of the clip and its filter.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Gain only, then clamp to full scale | Little code | Loud songs clip hard, and the result is not upstream's |
| Gain limited by the peak | No distortion | A song with high peaks stays under -16 LUFS |
| **Upstream's gain and oversampled soft clip (Chosen)** | Upstream is an exact reference to test against | A resampling filter to write and to keep fast |

**Rationale:** With the same algorithm every sample can be checked. The f32 gain equals upstream's in the three songs, in 19 synthetic signals and in 320 signals swept across the two gates. The largest sample error in the synthetic signals is 8.9e-7. All of these comparisons were run again for this report.

**Trade-offs:** The filter runs over every sample, not only the loud ones. It removes what is above about 22.8 kHz. In the three songs the clip itself has little to do: after the gain at most 0.02% of the 48 kHz samples are above its knee, and none in the lyrics song.

### 3.2 Only finished songs

**Context:** The gain depends on the whole song. A stream sends its first audio long before the song exists.

**Rationale:** Streams keep the decoder's level, as in upstream's live playback according to issue #3977. Samples above full scale are clipped there.

**Trade-offs:** The same request gives two levels. The streamed samples of #3970 measure -15.40 LUFS (instrumental) and -14.29 LUFS (lyrics), against -16.00 for the whole songs. The 600 s song is raised by 8 LU, so a stream of it would be about that much quieter; this was not measured.

### 3.3 Refuse what the filter is not made for

**Rationale:** The K-weighting coefficients hold for 48 kHz, and BS.1770 weights surround channels by position. Other sample rates and more than two channels are therefore errors with a clear text, not results that are slightly wrong. ACE-Music writes 48 kHz stereo, so no request meets these errors today.

### 3.4 What was left out

- **24-bit files**: issue #3977 keeps 16-bit and asks only for the loudness.
- **An off switch**: also out of scope in the issue. Who needs the decoder's level has to use `stream`, whose samples are not those of the whole song.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
model --> limit_peak (gain only above full scale) --> 16-bit WAV

[After]
model --> LoudnessMeter --> one gain --> SoftClip --> 16-bit WAV
          (whole song)      to -16 LUFS  (4x rate)

stream --> pieces as the decoder gives them --> 16-bit PCM   (unchanged)
```

### 4.2 Key Code Changes

**`src/audio/loudness.rs`**: `LoudnessMeter` takes the signal in pieces of any size. It applies the two K-weighting filters in f64 and keeps one number for each 100 ms. `integrated` averages 400 ms blocks in steps of 100 ms, with the absolute gate at -70 LUFS and the relative gate 10 LU under the mean. Audio under 400 ms is measured as if silence followed. `LoudnessGain` turns the result into a gain, which is 1 when nothing passes the absolute gate.

**`src/audio/soft_clip.rs`**: `SoftClip::apply` multiplies, raises the rate four times, bends samples above the knee and goes back to 48 kHz, all in the caller's buffer. The knee is at -2 dB and the curve approaches -0.01 dB. An output sample depends on 67 frames to each side, so the last input frames of a block are kept for the next one. The order of the additions is fixed, which makes the result bit-identical for every block size.

**`src/musicgen/run.rs`**: `run_request` runs both as a stage named `loudness`, in chunks of one second, once to measure and once to clip. Each chunk is a progress point, so a cancelled request or a timeout stops here too. A sample that is not finite is found while measuring, before anything is changed.

**`src/musicgen/streaming.rs`**: only a comment changes.

### 4.3 Silent songs

A song with nothing above -70 LUFS gets gain 1, and the command prints `measured loudness: below -70 LUFS, gain: 1.0000`. It still passes through the soft clip and its filter.

---

## 5. Learning Points

### 5.1 Loudness is not peak

**Concept:** LUFS is the mean power of a signal after a filter that follows hearing, without its quiet parts. A peak is one sample.

**Application in this PR:** The lyrics sample has a lower peak than the instrumental one (0.9641 against 1.0616) and is 1.6 LU louder.

### 5.2 Why a soft clip runs at a higher sample rate

**Concept:** Bending a waveform creates new high frequencies. At 48 kHz those above 24 kHz would fold back into the audible range.

**Application in this PR:** The clip works at 192 kHz, and the filter on the way back removes most of what was created above the original range.

### 5.3 Bit-identical pieces make chunking safe to test

**Concept:** Floating point sums depend on their order. If the order depends on where a block starts, the output depends on the block size.

**Application in this PR:** Every output sample is computed by the same additions in the same order. A test can then ask for equal bits instead of a tolerance, and a mistake at a block border cannot hide in it.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| LUFS | Loudness relative to full scale, from ITU-R BS.1770 | The target is -16 |
| LU | One step of that scale, the size of 1 dB | Differences between songs |
| K-weighting | A high shelf and a high pass before the power is measured | Coefficients for 48 kHz only |
| Gate | Leaves quiet blocks out of the mean | -70 LUFS absolute, 10 LU relative |
| Knee | The level where a soft clip starts to bend | -2 dB of full scale |

### Related PRs/Issues
- Issue #3977: the issue this PR closes. Issue #3937: the epic.
- [PR #3965](3965-ace-music-cli-http-generation-20261214.en.md): the command and the server route, with the peak gain this PR replaces.
- [PR #3970](3970-stream-ace-music-over-http-20261214.en.md): streaming, which keeps the decoder's level.
- [PR #3975](3975-draft-ace-music-with-dspark-20261214.en.md): drafting, which can change the song of a seed.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 19 before this report |
| Lines added | +881 (before this report) |
| Lines deleted | -135 (before this report) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | Finished songs at -16 LUFS |
| Shared parts | 2 | `LoudnessMeter` with `LoudnessGain`, and `SoftClip`; `peak.rs` is removed |
| Review fixes | 2 | The fixed rows of section 2.1 |
| Documentation | 2 | `docs/music-generation.md`, `docs/audio-api.md` |

### Related Commits
| Hash | Message |
|------|---------|
| `099d36ed1` | feat(audio,musicgen): normalize finished songs to -16 LUFS |
| `09478809c` | Merge branch 'main' into feature/issue-3977-song-loudness (with #3970) |
| `c0785f5ef` | fix(audio): keep the soft clip finite for every finite input |
| `d31ac4670` | docs(musicgen): add the time of the loudness stage |
| `5de301e0c` | merge: bring main with ACE-Music drafting into the loudness branch (with #3975) |

---

## 8. Follow-up Actions

### Required
- [ ] Listen to the normalized songs next to the earlier ones (maintainer).

### Future Improvements
- Run the stage on x86. If it is slow there, set the two outermost taps to 0; that gave the same bits on 8,000,000 test samples.
- Write the measured loudness and the gain to the server's log.
- Run the bfloat16 and 4-bit checkpoints, and other hardware.

---

## Appendix

### A. Test Results
- **Before drafting was merged**, from the logs: 236 library tests passed (`audio::loudness`, `audio::soft_clip`, `musicgen::`, the music route and the audio worker), and 7 of the command. 10 tests that need a checkpoint were ignored in that run. Clippy passes. The merge `5de301e0c` is not covered by these runs.
- **Same file everywhere**: on `d31ac4670` both 60 s requests gave byte-identical WAV files through the command and the server, and a repeated request gave the same file. They are also the files of `099d36ed1`, so the fix in `c0785f5ef` did not change them.
- **Same song as before**: with the old peak gain, the decoder samples give the two sample files of #3965 exactly. Only the level step changed the output.
- **Stream**: the 60 s instrumental stream on `d31ac4670` has the same bytes as the sample of #3970.
- **ffmpeg**: its `ebur128` filter reads -16.0 LUFS for both 60 s files.
- **Block sizes**: 3,000 random signals and block sizes gave the same bits as the whole signal, in the measurement and in the clip. This was run again for this report.
- **Reported by the PR, no log found**: the three ignored tests in `src/musicgen/ace_music/real_tests.rs` pass on the checkpoint, among them a stop in the `loudness` stage.
- **Not run**: a song on the merged code, the bfloat16 and 4-bit checkpoints, and hardware other than the M3 Ultra.

### B. Repeating the songs

The merged command drafts by default. `--draft off` is meant to give the songs of section 2.2 again; this was not run on the merged code.

```bash
mlxcel generate-music -m models/ACE-Music-V1-Flash-8bit --draft off \
  -p "a warm instrumental jazz trio with piano, upright bass and brushed drums" \
  --duration 60 --seed 42 -o instrumental-lufs.wav
```

### C. References
- User documentation: [`docs/music-generation.md`](../../docs/music-generation.md), section "Loudness".
- Upstream: `acemusic/audio_output.py` in https://github.com/ACE-Music/ACE-Music-V1-Flash at d51f48d9.
- ITU-R BS.1770, the recommendation for measuring loudness.
