# Technical Report: PR #4624 - WebUI shared components

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4622)
**Languages**: TypeScript, CSS, documentation
**Risk Level**: Medium (every screen's controls and the drawing of untrusted model output change)

## Executive Summary

The WebUI now takes its controls from `@lablup/ui-common` 0.3.2 and keeps a product control only where a checked reason rules the shared one out. Answers in Chat are drawn by ui-common's Markdown, so tables, numbered lists and block quotes render. Adopting it first made streaming slower and let malformed answers stop the page; both were fixed on the branch. Two costs remain: one very large list or table redraws in about 15 ms, and a 90-turn conversation opens in about 0.5 s against 0.25 s on `main`.

## 1. Problem Statement

The WebUI already used `@lablup/ui-common` for buttons, tables and the shell, but drew its own text fields, switches, slider, file field, filter chips, lists, disclosures, command palette and Markdown. Each was a second implementation to maintain.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| **Adopted: ui-common controls behind the `common-*.tsx` adapters** | Feature pages keep importing product primitives only |
| `NumberInput` for number settings | Rejected: it clamps and commits on blur, which breaks the text draft behind Apply. Number fields are `TextInput` with `inputMode`, so they no longer step with the arrow keys |
| ui-common code highlighting | Rejected: it creates `<style>` elements, which the served CSP refuses |
| ui-common `Modal` for dialogs | Rejected: it opens below any native modal dialog. Re-tested at 1440 and 390 px |
| `ChatComposer`, `ChatMessageList`, `StatSummary`, `Timestamp` | Not used; each reason is in `docs/webui/ui-common.md` |
| **Adopted: split an answer into parts and redraw only the last** | ui-common's Markdown otherwise draws the whole answer for every streamed token |
| **Adopted: bound what an answer lays out** | A line counts once for each list or quote it opens, and the display ends at a table row of 512 cells. Copy still takes the full text |
| Cut inside a long list or table | Not done: it needs a change in ui-common's Markdown |

## 3. Implementation

| Path (under `webui/`) | Change |
|---|---|
| `src/design-system/common-{content,form,input,markdown,metadata}.tsx` | New adapters; the components they replace are deleted, as are `DenseList`, `StaticTable` and `RowButton` |
| `src/features/chat/markdown.tsx` | The transcript's policy over ui-common's Markdown: links, images, code blocks, parts and display limits |
| `src/command-palette.tsx`, `src/app.tsx` | ui-common `CommandPalette` as a lazy chunk; stand-ins for a palette or toast chunk that does not load |
| `src/design-system/common-form.tsx` | The import field reads a dropped file, which the browser would otherwise open in place of the page |
| `vite.config.ts` | Leaves the examples, paths and schema descriptions of the API contract out of the build |

`docs/webui/` (adapter matrix, kept controls, limits), `NOTICE` and `CHANGELOG.md` describe the new state.

## 4. Measurements

Measured on an Apple Silicon Mac during implementation and review.

| Case | `main` | This PR |
|---|---:|---:|
| One streamed update of a mixed answer | 0.7 ms | 0.3 ms |
| One commit with 56K characters of prose, median | 0.8 ms | 0.3 ms (3.0 ms before the split into parts) |
| Redraw of one list or table of about 64K characters | about 1 ms | about 15 ms, at most every 280 ms |
| Opening a 90-turn conversation | 0.25 s | about 0.5 s |

Malformed or unusual answers, before and after the review fixes on this branch:

| Case | Before | After |
|---|---|---|
| A table of thousands of columns | Crashed the tab | Cut at a row of 512 cells |
| Many inline elements or list rows, layout | 2.6 to 9 s | 30 to 350 ms |
| Lines that open up to 99 lists | 2.7 s in Chromium, 19 s in WebKit | They use up the line limit sooner |
| A streamed token under 700 closed code blocks and one open | about 90 ms | about 5 ms |

JavaScript size, gzip bytes:

| | `main` | This PR | Limit |
|---|---:|---:|---:|
| Initial | 371,903 | 379,076 | 393,216 |
| All | 598,643 | 692,752 | 716,800 |

An earlier state of the branch left 629 bytes of the initial limit. Controls that only later screens draw moved to a lazy module, and the unused parts of the API contract left the build.

## 5. Verification

- On the final tree: typecheck, lint, token, theme-selector, theme and agent checks, 86 Node tests, 967 Vitest tests, 189 Chromium tests, and the bundle build and verification pass.
- The engine tests passed in Chromium and WebKit on macOS during review; Firefox passed in the `WebUI bundle` CI job.
- A real `mlxcel-server --webui` with `qwen3-0.6b-4bit`, `gemma-4-e2b-it-4bit` and `mir-11b-preview` in diffusion mode, at 1440 and 390 px: no policy violation, no inserted style element, no request to another origin, and no frame over 50 ms while an answer streamed.

## 6. Limits and Open Points

- One very large list or table (about 64K characters) is redrawn as a whole, about 15 ms per redraw. No frame was dropped on the test Mac. With the CPU slowed four times, most redraws caused a frame of 67 to 100 ms; `main` had none over 50 ms.
- A 90-turn conversation opens in about 0.5 s against 0.25 s on `main`.
- Number fields no longer step with the arrow keys.
- Not run: VoiceOver.

## 7. Learning Points

- A parser that is replaced brings its own cost on degenerate input. Repeated `|` or `- ` is ordinary model output, so display limits have to bound layout work and not only characters.
- A lazy chunk rendered outside the route error boundary needs its own stand-in, or a failed load unmounts the page and the conversations held in memory.
- The bundler keeps in the entry chunk every export that any chunk uses from a module the entry imports, so first-paint modules and later-screen controls have to live in separate files.
