# WebUI UX, localization and layout contract

This document holds the behavior every WebUI screen keeps: screen states, strings, keyboard, metrics, the accessibility floor and the viewport contract. The visual grammar (type, spacing, color, elevation, motion, icons, shell, dialogs and screen kinds) and every number in it are in [design-system.md](design-system.md).

## Decision note

2026-11-29, epic [#3526](https://github.com/lablup/mlxcel/issues/3526). The layout and visual rules here follow the grammar rewritten in [design-system.md](design-system.md#decision-note), which replaces the macOS-style hierarchy of #1843. The accessibility floor below is carried over unchanged (#3526 decision 3). Run / Stop terminology replaces Load / Unload in the UI copy (decision 5). Live server settings keep their draft, Apply and conflict-refresh flow, because they change shared server state another client may be editing; "choosing is saving" applies to browser-local settings only (decision 9). The shell, the status bar and the shared primitives (the sized dialog among them) landed with #3520; each screen's rules land with #3521 to #3524, and until then a screen keeps its current layout inside the new shell.

## Navigation and screen kinds

Navigation items are Models, Chat, Activity and Settings, in a sidebar that collapses to an icon rail, with a header above the content and a status bar along the bottom ([shell geometry](design-system.md#shell)). The header carries the route's title and actions; actions that do not fit fold into one overflow menu. The status bar shows the running models, tokens per second and server reachability, and is an async surface like any other ([its states and recovery actions](design-system.md#shell-and-localization)). Each screen is one of three kinds ([screen kinds](design-system.md#screen-kinds)): a list page, a dashboard or a workspace. Detail views, inspectors and secondary flows open in sized dialogs, not side drawers or an inspector column.

Every async surface has exactly these states: empty, loading, ready, partial, stale, error, unauthorized and offline. Each non-ready state includes one recovery action and a stable `data-testid`.

Models: search and filter the local catalog, inspect source, support, completeness and capabilities, Run, Use in Chat, Stop, Add Model by public HuggingFace repo ID after explicit consent, and cache Delete when the server allows it. Chat: model picker, stream, Stop, copy, edit and regenerate, system prompt, request-only sampling, distinct content, reasoning and tool views, finish reason and usage. Activity: active runs, downloads and drains, bounded operation history, TTFT, decode, context and slot metrics with units and provenance. Activity is a dashboard: the shell's fixed header carries its title, Refresh and Export, and under it the body scrolls with the model picker, one stat-card row (tokens per second, then active, completed and queued requests and completion tokens, the counters rounded and their exact values in "All measurements and sources"), the slot table, and the operations table (relative timestamps, the exact time as their title). Its runtime comes from the same source as the status bar's tokens per second (`webui/src/state/runtime.ts`), so the two never disagree, and with nothing selected it observes the first running model without selecting it. Settings: one setting per row, separated by scope: browser preferences, request parameters, live settings of a running model, the next run profile, and restart-only server flags.

Changing the selected model never reroutes an in-flight conversation. Closing a browser tab never stops a shared model. The Models search, filters and sort survive route changes within a tab session; a reload, logout or a different server instance starts from the defaults, and nothing is persisted. Other tasks such as embeddings, rerank, audio and image generation appear as capabilities and copyable API examples, not misleading chat buttons.

Settings rows hold one setting each, with the control on the inline end and stacking below a 38 rem panel width (a container query, not a viewport breakpoint); a section's own on/off switch sits in its header; advanced settings are one drill-down level in, with Back returning focus to the row that opened the level. A search above the tabs filters rows across every tab, in English and Korean at once and by internal name, and moves focus to the chosen row's control. Choosing is saving for browser-local settings: appearance, request defaults and the next-run profile save as each control changes, with no Save button, and a value outside its range is kept on screen as not saved. Two exceptions are recorded here: live server settings keep their draft, Apply and conflict-refresh flow, because they change shared server state another client may be editing (#3526 decision 9); startup values stay read-only under the restart note. [settings.md](settings.md#rows-levels-and-search) holds the details.

## Copy and terminology

- The UI says Run / Stop / Preparing, not Load / Unload. A model that is serving is a "Running model".
- A chat thread is a "Conversation", not a "chat" or a "session".
- "Load profile" is "run profile" (실행 프로필).
- Destructive and stop verbs use one fixed table: Stop / 중지, Delete / 삭제, Remove / 제거, Disconnect / 연결 해제, Cancel / 취소 ([buttons](design-system.md#buttons)).
- Tokens per second is the only raw number shown outside a details disclosure.
- No em dashes in UI copy.
- The HTTP API, CLI flags, stored preference keys and `data-testid` values keep their names. Each screen's issue changes its own strings, in English and Korean together.

## String, key and confirmation contract

Every user-facing string has a stable key, English value, Korean value and primary test ID in `tests/fixtures/webui/strings.json`. Korean copy is not optional because CJK long-name and layout tests are release gates. Destructive confirmation copy must include the model display name, source kind, consequence, and the typed confirmation token when required.

Minimum destructive keys: `models.delete.confirm.title`, `models.delete.confirm.body`, `models.delete.confirm.token_label`, `models.unload.confirm.body`, `downloads.cancel.confirm.body`, `settings.clear_history.confirm.body` (rendered by Chat's Clear All dialog), plus Chat's `chat.transcript.edit.confirm.body`, `chat.list.delete.confirm.body`, `chat.privacy.replace_saved.confirm.body` and `chat.privacy.replace_import.confirm.body`. Key names keep their identifiers when the copy moves to Run / Stop. Confirmations render through `ConfirmDialog` in `webui/src/design-system/primitives.tsx`; `webui/src/i18n/drift.test.ts` rejects `window.confirm`, `window.alert`, `window.prompt` and inline `locale === 'ko'` copy branches in `webui/src` outside test files and the `i18n/` catalog directory. Error copy must distinguish stale revision, unsupported action, authorization failure, offline/reset, partial settings success, deletion refusal, and indeterminate download progress.

## Keyboard and accessibility

Global shortcuts, in the order the keyboard help dialog lists them from `globalShortcuts` in `webui/src/design-system/shell.tsx`: `⌘/Ctrl+K` opens the command palette, `⌘/Ctrl+N` starts a new conversation and opens Chat, `⌘/Ctrl+Enter` sends the message from the chat composer, `Esc` closes the open dialog, the header's overflow menu or the navigation drawer, `[`/`]` move primary navigation while the sidebar has focus, `?` opens keyboard help. None fires while typing in an edit field, inside an open dialog or the navigation drawer, during IME composition or with Alt; the chat composer handles `⌘/Ctrl+Enter` and `⌘/Ctrl+N` itself, outside composition.

Browsers reserve `⌘/Ctrl+N` for a new window. In a stock Chrome, Safari or Firefox window the key opens a browser window and never reaches the page; the handler still calls `preventDefault` wherever the event does arrive, and headless Chromium delivers it, which `webui/tests/browser.spec.ts` checks. "New conversation" therefore stays reachable from the command palette and the head of Chat's conversation list.

Text inputs must be IME-safe and never send while composition is active. Focus is visible, restored after dialogs, and kept inside modals: every control shows the accent focus ring except text fields, which change their border color ([focus](design-system.md#focus)). Dialog, listbox, menu, table and toast roles follow WCAG 2.2 AA expectations with screen-reader summaries for streaming updates.

## Accessibility floor

Carried over unchanged from the previous contract (#3526 decision 3); every screen issue must keep it:

- No page-level horizontal scroll down to a 195 CSS px viewport (see the [layout floor](#visual-and-viewport-contract)).
- Hit targets are at least 44 px in the compact layout, below 1024 px: the header's controls and the status bar's one item included, which is why the bar is 44 px tall there. At and above 1024 px controls use the 2.25 rem control height and no target is below 24 px (the status bar's items are 24 px).
- Every layout case is axe-clean with all violations rejected, color contrast included. Text and status colors reach WCAG 2.2 AA (4.5:1 for text, 3:1 for non-text indicators) in both families and both schemes; the measured ratios are in [design-system.md](design-system.md#palette). Status meaning is never carried by color alone.
- Text holds at 200% text scale and 200% browser zoom.
- IME composition is respected by every text input and shortcut.
- Every async state has a recovery action and a `data-testid`.
- Reduced motion (`prefers-reduced-motion` and the in-app setting), reduced transparency and high contrast are honored in every family.

## Metrics, units and context labels

Use IEC bytes for file and model sizes, decimal tokens/s for throughput, milliseconds for TTFT, seconds for operation age, and tokens for context. Every metric shows `unknown`, `unsupported`, or `not yet measured` when the value is null; never show zero as a placeholder. One documented exception: an idle request slot (not processing) whose `prompt_tokens` is null reads `0 / D tokens` with an empty bar when the request context `D` is known, because the server reports null for a slot that holds no task, not for a failed measurement (`src/server/slots_state.rs`), and an empty slot holds no context. A processing slot with a null count, and any slot without a known context, still reads `unknown`. Context labels must say actual resolved context, not the theoretical family maximum. #1815 unified KV arithmetic is not a prerequisite. Only tokens per second is shown as a raw number outside a details disclosure.

## Visual and viewport contract

The visual system is the grammar in [design-system.md](design-system.md): system fonts on a `0.875rem` root, the rem type, padding and gap ladders, semantic color, elevation, radius and motion tokens, light and dark following the OS with an explicit color-scheme override, a standard (`mlxcel`) and a `glass` family, glass intensity 0 to 100 (default 35), and reduce-transparency, reduce-motion and high-contrast overrides. Glass belongs on chrome and overlays only; tables, transcripts and forms use stable readable surfaces, and without `backdrop-filter` the glass falls back to opaque. Motion is 100 or 200 ms and disabled under reduced motion.

Layout floor: every route holds without page-level horizontal scroll down to a 195 CSS px viewport, which is a 390 px window at 200 percent browser zoom and below the 320 CSS px that WCAG 2.2 SC 1.4.10 requires. Below 320 px the header lets the route title wrap and puts the shell's own actions on a row of their own; the route's actions are in the overflow menu by then. Single-column grid tracks use `minmax(0, 1fr)` so intrinsic widths cannot push the page wider; nothing clips overflow on `html` or `body`. AppShell clips its own box (its fill mode) and its main landmark scrolls on its own, so the layout checks measure the shell and the main landmark as well as the document. `webui/tests/shell.spec.ts` pins the floor at 195×422 and, as a regression guard, 320×422, in English and Korean, over the gallery Controls, States and Data tabs, the open navigation drawer, the signed-out login and the signed-in Models, Chat, Activity and Settings routes with a running model in the status bar. It asserts `scrollWidth - clientWidth <= 1` on each, for the document, the shell and the main landmark, and that the header title does not overlap any header control. The same file pins the shell geometry at the three reference viewports: a 52 px header and a full-width status bar on the bottom edge at each, a 200 px sidebar and a 28 px bar at 1024 and 1440 px (64 px once collapsed), and the mobile navigation with a 44 px bar at 390 px.

Minimum shared states the browser suite must exercise: the status bar signed out, with a running model, with a model starting and with a server that stopped answering, Models empty, Models populated with long CJK name, model details with unsupported action, download indeterminate, run failure, Chat streaming with reasoning and tool-call panes, Activity operation history with SSE reset, Settings partial success, unauthorized, offline, and mobile off-canvas navigation. Reference viewports are 390×844, 1024×768, and 1440×900 at device scale factor 1, plus light/dark/high-contrast variants for core states. These cases assert accessibility and measured geometry rather than comparing pixels, and they use the same fixtures as route/client tests; passing against mock responses does not prove runtime acceptance.

## Shared design-system artifact

The canonical shell, semantic tokens and shared controls are documented in [`docs/webui/design-system.md`](design-system.md). Page-specific work must compose `webui/src/design-system/` primitives, use string keys from `webui/src/i18n/catalog.ts`, and keep `tests/fixtures/webui/strings.json` synchronized. Glass intensity uses `data-glass-intensity=0..100` CSS rules so CSP can continue to forbid inline style attributes.
