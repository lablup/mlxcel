# Technical Report: PR #4611 - WebUI look and feel

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4607)
**Languages**: TypeScript, CSS, Python, documentation
**Risk Level**: Medium (every screen changes; no API, route or stored-data change)

## Executive Summary

The WebUI takes the look of Backend.AI GO. The colors and spacing were already close to it, so the work is mostly composition, type and finish: one canvas instead of bordered panels, conversations in the sidebar, one column in Chat, hairline rows, large light figures and bundled fonts. The reviews then fixed what the redesign broke at the edges: 200% text, forced colors, opaque glass, small touch targets and state left over from an ended session.

## 1. Problem Statement

The screens put boxes inside boxes, explained themselves in captions, repeated the same fact and had no focal point. With one model running, the user still had to choose it before typing. Fields in one row differed in height and border.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| Change tokens only | Rejected: spacing, radius and accent already nearly matched. Composition was the difference |
| Subset or convert the fonts to save bytes | Rejected: the Ubuntu Font Licence requires a modified version to be renamed |
| **Adopted: unmodified upstream subsets, split by `unicode-range`** | Korean files load only when a page shows Korean text; checksums are recorded and tested |
| Load fonts from another origin | Rejected: the served policy allows only `font-src 'self'` |
| Require a model selection with one model running | Rejected: Chat selects the only running chat model and never replaces a model the user chose there |
| Store a conversation when it is opened | Rejected: it joins the list with its first message or system prompt |

Fonts swap in over fallbacks with matched metrics, so text is readable while they load and does not move when they arrive. The tracked binary limit grows by the size of the eight font files, 1,350,644 bytes. The WebUI size budgets are unchanged.

## 3. Implementation

| Area | Change |
|---|---|
| `webui/src/design-system/` | Font faces, themes and tokens, shell, controls, filter chips |
| `webui/src/features/chat/` | One column, composer bar, sidebar conversations, ready-model selection |
| `webui/src/features/models`, `activity`, `settings` | Rows, figures, switches, one notice when metrics are off |
| `scripts/webui/build_bundle.py`, `scripts/ci/check_binary_assets.py` | License notices checked in the bundle; binary limit |
| `NOTICE`, `docs/webui/`, `CHANGELOG.md` | Font licenses, contracts and user guides |

## 4. Review Findings

- Implementation review: 200% text overlapped the Run pill, forced colors hid the selection and focus ring, opaque glass gave buttons the page color, and controls below 1024 px were under 44 px. Brackets typed while renaming a conversation opened another screen.
- Security and performance review, five LOW findings: a session ended by the server left the Models filters and an open Connection details dialog for the next sign-in; a sidebar rename could write back a stale conversation; the sidebar list rendered on every stream flush; a narrower composer hid draft lines. The same review measured streaming main-thread time as matching main.
- Finalization: no test covered nested containers or axe across the screens in all three engines. `look.spec.ts` now does. The first version of the detector treated opaque colors ending in 0, such as red, as transparent; a deliberate extra border exposed it.

## 5. Verification

macOS, Apple Silicon.

- Type check, lint, token, theme-selector, theme and agents checks, and 951 unit tests pass.
- The Chromium browser suite passes (176) and `browser:all` passes in Chromium, Firefox and WebKit (96).
- The served-CSP spec passed against a real server during the security review. Chat and the denoising view were checked with `mir-11b-preview`, and Chat with `llama-3.2-1b-instruct-4bit`, during implementation.
- Before and after screen captures were taken at 1440 and 390 px, light and dark, Korean and English, with AI:GO's published screens collected as the reference. No maintainer visual sign-off is recorded.

## 6. Limits and Open Points

- Not run: VoiceOver in Safari, and `build_bundle.py --verify` locally (needs Node 26.5.1; the "WebUI bundle" CI job covers it).
- Firefox and WebKit run the look, engine and performance specs; the other browser specs run in Chromium only.
- When `/props` does not answer, Settings shows a notice and three "Unknown" context rows. The rows are settings-search targets and documented behavior, so they stay.
- The absence of an explanatory opening sentence is checked only as "the first line does not end with a period".

## 7. Learning Points

- When colors and spacing already match a reference, the remaining difference is composition.
- A redesign needs its own pass over large text, forced colors and touch targets; the ordinary screenshots show none of them.
- A test that scans for something forbidden has to be shown to fail, or it may be seeing nothing.
