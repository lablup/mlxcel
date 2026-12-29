# Technical Report: PR #4604 - Denoising display in WebUI Chat

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4602)
**Languages**: TypeScript, CSS, Rust, documentation
**Risk Level**: Medium (the shared stream reader changes for every chat model)

## Executive Summary

A diffusion model refines a whole block of text at once, and the server could already stream each intermediate state. WebUI Chat now draws those states: each one replaces the last, the characters that changed are highlighted and underlined, and Markdown is rendered once from the final answer. The control "Show denoising" is on by default for models that support it. Reviewing the feature also exposed limits of the shared stream reader, which are fixed for every model.

## 1. Problem Statement

Chat appended every `delta.content`. With `diffusing: true` each delta carries the whole text so far, so appending would repeat the answer many times. The browser also had no way to know whether the running model answers `diffusing`, because that depends on the model and on the server's `--generation-mode`.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| Guess support from the model name in the browser | Rejected: MIR in `ar` mode has the same name and no previews |
| **Adopted: a `denoising_preview` capability in the catalog** | The ready provider confirms it from the model and its mode |
| Render each draft as Markdown | Rejected: half-finished markup would flicker, and drafts are untrusted text. Drafts are plain text |
| Keep the draft in the conversation after Stop | Rejected: a draft is not an answer. It stays on screen, marked as not final, and is never saved, copied, exported or sent |
| Trust that the server honors `diffusing` | Rejected: after a restart in another mode it streams ordinary deltas, and replacing would leave only the last one. Chat falls back to appending |
| Lay out the whole draft for every state | Replaced: blocks of whole lines of about 1,000 characters, and only changed blocks are laid out |
| Keep the response queue of 100 events for previews | Replaced by 2: each event repeats the text, so a slow client received up to 100 drafts before the answer |

## 3. Implementation

| File | Change |
|---|---|
| `webui/src/features/chat/denoising.tsx`, `denoising-diff.ts` | Draft view and change marks |
| `webui/src/features/chat/stream.ts`, `session.ts`, `history.ts` | Replacement, fallback to appending, drafts kept out of history |
| `webui/src/api/client.ts`, `sse.ts` | The reader yields to the page every 16 ms, and the parser counts each frame on its own |
| `src/server/webui/catalog*.rs`, `src/server/state.rs` | The capability, resolved once when the server state is built |
| `src/server/streaming.rs`, `routes/chat.rs`, `routes/completions.rs` | Queue of two for preview streams |

## 4. Verification

Mac Studio, M3 Ultra, Metal, `test-fast` build.

- MIR-11B in `diffusion`, `linear_speculative` and `ar`, in Chromium at 1440 and 390 px: no accessibility or CSP violation. `ar` showed no control and sent no `diffusing` field.
- 922 unit and 149 Chromium tests pass. Answers of 57,000 Latin and 60,000 Hebrew characters, refined every 25 ms, had no frame above 17 ms.
- Stop took 160 to 410 ms under a load where it previously had no effect within 15 s.
- Parsing a 4 MiB frame that arrives in 1 KiB chunks went from 970 to 14 ms.
- Median time with previews off and on, 3 or 4 runs each while other tests ran: `diffusion` 18.6 and 19.4 s for 256 tokens, 32.1 and 31.8 s for 1,024; `linear_speculative` 22.5 and 22.6 s for 256.

## 5. Limits and Open Points

- Not run: Firefox, a real DiffusionGemma, CUDA and ROCm. Local Chromium and WebKit builds were older than the ones Playwright pins.
- One line of 65,000 characters with combining marks or direction overrides can take 1 to 2.3 s per redraw. An ordinary answer with the same text costs about the same.
- WebKit queues incoming data itself, without a limit that the page can set.
- Drafts beyond 65,536 characters show only their beginning until the answer is final.

## 6. Learning Points

- A stream whose events repeat the whole text turns harmless constants into limits. The queue length, the frame limit and the cost of one layout were all chosen for small deltas.
- `await` on a read that already has data never leaves the microtask queue. A loop of such reads blocks clicks and timers although every step looks asynchronous.
