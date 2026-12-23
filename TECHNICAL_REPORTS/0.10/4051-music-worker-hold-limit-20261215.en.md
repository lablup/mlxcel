# Technical Report: PR #4051 - Limit how long one client can hold the music worker

**Date**: 2026-12-15
**Status**: Complete (closes #4049; requests per client are left to a reverse proxy)
**Languages**: Rust, Markdown
**Risk Level**: Medium (a streamed song can now be cut off because another request arrives)

## Executive Summary

The server makes songs one at a time. A client that streamed a 600 s song at a third of playback speed could hold the only worker for about 28 minutes after the first audio. While another live music request waits, a client is now cut off once it is more than 30 s behind playback and its 8 MiB queue is full. The hold is then limited to about the length of the song plus 30 s. Nothing changes when nobody waits.

## 1. Problem

#3970 gave each streamed reply an 8 MiB queue that pauses the worker when it is full. That bounds memory, but the pause is worker time taken from everybody else. The limits for slow clients (30 s without a read, 64 KiB/s on average) protect against stalled clients and not against slow ones.

## 2. Technical Decisions

| Option | Result |
|---|---|
| A fixed limit on total pause time | Rejected: it cuts off a client that plays a long song at normal speed, because songs are made faster than they play |
| A higher minimum rate for everyone | Rejected: it punishes slow readers when nobody waits |
| **Chosen: compare with playback while others wait** | Follows from the rule that a client at playback speed is never cut off, and needs no new option |
| A limit on requests per client | Left to a reverse proxy: the server sees one address for everyone behind a proxy, and users may share an API key |

"Behind" is the time audio waited for the client, less the playing time of what it took. Reading ahead counts in the client's favor. Time in which nobody waited does not count against it. What it ran up while somebody waited survives a gap, so requests that come and go do not reset it.

## 3. Implementation

- `src/server/audio_reply.rs`: `Pace` keeps the running balance. The task that already watches each reply looks about once a second while the worker owes audio. The module stays free of music names: playback speed comes from `PcmFormat`, and whether others wait is a callback.
- `src/server/audio_worker.rs`: `someone_waits` reads the queue slots and skips cancelled requests, which keep their place until their turn.
- **Lock order:** the queue is asked before the reply's lock is taken. Whoever drops a request from the queue holds the queue's locks and then takes the lock of that request's reply, so the opposite order could deadlock.

## 4. Measurements

Reported by the implementing agent: M3 Ultra, `ACE-Music-V1-Flash-8bit`, release build, one run each over loopback. Times count from the first audio.

| Client | Song | Another request waits | Result | Worker free after |
|---|---|---|---|---|
| 72 KiB/s | 89.5 s | no | complete | 104 s |
| 72 KiB/s | 89.5 s | yes | cut off | 61 s |
| 96 KiB/s | 89.5 s | yes | cut off | 76 s |
| 178 KiB/s (95 %) | 89.5 s | yes | complete | 42 s |
| 187.5 KiB/s (playback) | 89.5 s | yes | complete | 40 s |
| 160 KiB/s (85 %) | 300 s requested | yes | cut off | 254 s |

The waiting request had its first audio about 4.5 s after each cut-off. The 28 and 10.5 minutes for a 600 s song are calculated.

## 5. Verification

Run again by the orchestrator at 1703dd088: `server::audio_reply` 26, `server::audio_worker` 22, `server::routes::music` 19, `server::music_model` 4, `server::routes::audio` 18 and `musicgen::streaming` 3 tests pass, as do clippy with `-D warnings`, fmt, five CI scripts and the contract tests. The three new tests that expect a cut-off fail without the change (checked by the implementing agent).

Not run: the full test suite, CUDA, Linux, and a 600 s song on the real checkpoint.

## 6. Known Limits

- One client can still fill the queue, and its queued songs can hold the worker one after the other.
- The queue counts as full when one more 64 KiB chunk does not fit. A client that is already more than 30 s behind can therefore be cut off while the model is still computing.
- A client that reads slower than playback can be cut off by anyone who queues a request. That is the purpose of the rule.
