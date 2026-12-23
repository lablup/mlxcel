# Technical Report: PR #3537 - Rebuild the WebUI shell and shared primitives

**Date**: 2026-11-29
**Status**: Draft PR, open (closes #3520; second sub-issue of epic #3526). Gates listed in the PR body pass; validated against a real `mlxcel-server --webui` release binary at 390, 1024 and 1440 px
**Languages**: Python, TypeScript
**Risk Level**: Low

## Executive Summary

#3532 wrote the numbers of the new WebUI grammar into `docs/webui/design-system.md` and `tokens.css`. This PR builds the frame those numbers describe and the controls every screen will be rebuilt from. The shell becomes a 200 px sidebar that collapses to a 64 px icon rail, a 52 px header that receives each route's title and actions, and a 28 px status bar that replaces the toolbar's loaded-model chips. The primitives layer gains a sized native `Dialog` with tab, body and footer slots, a shared confirmation hook, a fixed table of destructive and stop verbs, button feedback, notice banners, a bottom-right toast stack, and figure and timestamp components. Screens keep their current layout inside the new shell; moving them is #3521 to #3524.

Three decisions carry most of the weight. The status bar derives tokens per second from the growth of the server's cumulative decode counters, because the server publishes no instantaneous rate. `Dialog` stays on the native `<dialog>` element instead of wrapping the shared component library's modal, because only the native element reaches the top layer above the still-exported `Drawer`. The header folds route actions into one overflow menu by moving a single element, not by re-rendering the actions, so a control inside keeps its state when the bar narrows.

Initial JavaScript grows from 306,208 to 315,469 bytes gzip (+9,261) and all JavaScript from 456,569 to 470,805 (+14,236), under the 393,216 and 716,800 byte limits.

## 1. Problem Statement

### 1.1 The contract was written, the shell was not

After #3532 the design contract stated a 200 / 64 px sidebar, a 52 px header and a 28 px status bar, but the running shell still had the 58 px glass toolbar, the 224 px sidebar and toolbar chips capped by `TOOLBAR_CHIP_LIMIT`. Icons drew at a 2 px stroke, the page header h1 rendered at 24.5 px and weight 700, and `--mx-control-height` was not bound to Button or Field. #3532's report listed these as the gaps #3520 closes.

### 1.2 Screens could not move without shared parts

Epic #3526 moves four screen groups in separate sub-issues. Each needs the same confirmation dialog, the same stop and delete wording, the same notices and the same sized dialog that replaces the side `Drawer` and the inspector column. Without one set of primitives landed first, every screen PR would invent its own, and the fixed verbs and dialog sizes in the contract would drift on the first migration.

### 1.3 The status bar needs data the server does not publish directly

The contract puts running models, tokens per second and reachability in the status bar, with no new endpoint. The runtime snapshot carries `decode_rate`, but the server always reports it as unavailable. A lifetime average from the cumulative counters would be available, but it is not a current rate: after one long generation it would stay high for the rest of the session.

## 2. Change Summary

| Area | Change |
|---|---|
| `webui/src/design-system/shell.tsx`, `common-app-shell.tsx` | The shell rebuilt on the library's side navigation with its collapsible option: 200 px expanded, 64 px rail, stored as `sidebarCollapsed` in the appearance preferences (older stored records read as expanded). Below 1024 px the sidebar is the mobile navigation. Edge rules outrank `.material-glass`, so chrome is glass in the `glass` family only and has hairlines on the inner edges only. |
| `shell-header.tsx`, `common-layout.tsx` | A route's `PageHeader` portals its title and actions into the shell's 52 px bar through `PageHeaderSlotContext`; outside a shell (unit tests) it renders inline. `HeaderActions` folds the actions into one overflow panel behind a horizontal ellipsis when the bar's content is wider than the bar. |
| `status-bar.tsx`, `provider-surfaces.tsx`, `app.tsx` | The status bar: running models (three shown, the rest behind a "+n" item that opens the command palette), tokens per second, reachability. `statusBarState` maps every async state (`loading`, `empty`, `partial`, `stale`, `offline`, `unauthorized`, `error`) to one recovery action with a test id. `currentTokensPerSecond` derives the rate from counter growth. Below 1024 px the bar shows one item, 44 px tall. |
| `tokens.css` | Shell geometry tokens in pixels (`--mx-shell-sidebar-width`, `-rail-width`, `-header-height`, `-status-height`), and the compact 44 px status height declared after the base value so everything that subtracts the bar follows it. |
| `dialog.tsx` | `Dialog` on the native `<dialog>` and `showModal()`, sized `small` 28 rem, `medium` 40 rem, `large` 60 rem or `fullscreen`, with an optional pill-tab strip and body and footer slots; a body that scrolls becomes a keyboard stop. `useConfirm` is the one confirmation hook. |
| `action-button.tsx`, `common-adapters.tsx` | `ACTION_VERBS` fixes the word, icon and tone of stop, delete, remove, disconnect and cancel; `ActionButton` renders from that table. Button and Field at the control height, a neutral secondary pill, no hover lift, and `useButtonFeedback` (1.6 s). |
| `notices.ts`, `common-toasts.tsx`, `common-feedback.tsx`, `model-notices.ts` | A small notice store keyed for in-place updates, read by a toast stack (360 px wide, three entries, bottom right above the status bar) that is a lazy chunk fetched when the first notice is posted. `NoticeBanner` and the inline error banner. `useModelStartNotices` makes a starting model one status-bar item plus one notice. |
| `common-data.tsx`, `format.ts`, `icons.tsx`, `components.css` | `CountBadge`, `StatSummary`, `StatCardRow`, `Timestamp`, contract row padding in `DataTable`, a 64 px empty-state icon, a 1.25 px non-scaling icon stroke, and border-color focus on text fields (other controls keep the ring). |
| `local-components.tsx` | 131 lines of hand-rolled shell parts removed in favor of the above. |
| `gallery.tsx`, `strings.ts`, `i18n/catalog.ts`, `tests/fixtures/webui/strings.json` | Every primitive shown in its states; new strings in English and Korean with the shared fixture. |
| `webui/tests/*.spec.ts`, unit tests | Specs that queried renamed classes updated (test ids keep their values); new unit tests for the shell primitives, notices and the rate derivation; the served-CSP spec waits for the rail motion. |
| `docs/webui/*` | The design contract states the shell, dialogs, buttons, figures and notices as built; the library integration document records the Dialog decision; UX contract and both user guides describe the new layout. |
| `src/webui/assets/` | Regenerated bundle. |

The six follow-up commits after the first two fix what review and real-binary runs found: the compact status bar rendered 46 px because its override was imported before the base token; header actions and toast buttons were under the 44 px compact hit-target floor; the safe-layout allowlist for one library banner was wider than the one element it describes; the "Preparing" notice was re-posted on every catalog update; and the overflow trigger declared `aria-haspopup` for a panel that is a group, not a menu.

## 3. Technical Decisions

### 3.1 Tokens per second from counter growth, not from a reported rate

`currentTokensPerSecond` walks the runtime history from the newest sample back and returns the first interval in which the decode token counter and its time counter both grew: `(tokens_after - tokens_before) / (time_after - time_before)`. It tries the decode-only pair first (`decode_tokens_total`, `decode_time_us_total`), then the route-reported pair a single-stream provider publishes (`completion_tokens_total`, `generation_time_ms_total`). Intervals with no growth, no elapsed time, or falling counters are skipped, so a model reloaded on the same server instance, which restarts its lifetime totals, does not produce a negative or infinite rate.

The rate is therefore "the speed of the most recent completed decode", which is what a reader of a status bar means by current. A lifetime average was the alternative and was rejected because it never falls back after a burst. The cost is that the item reads "not yet measured" until two samples bracket a finished request, and that it observes only the selected model (section 5).

### 3.2 Native `<dialog>` instead of the library's modal

Both candidates were built behind the same props and driven under the served Content Security Policy against a real `mlxcel-server --webui --api-key ...`. Neither raised a `securitypolicyviolation` or inserted a `<style>`, since every style either writes goes through CSSOM. They differ in two ways that matter. The native element is in the top layer; the library's modal is a `div[role="dialog"]` below it, so opened beside the still-exported `Drawer` it neither painted above it nor took focus, and at 1440 px it left the Drawer unable to close. The library's modal also writes styles on six elements outside the safe-layout allowlist, including the scroll lock on `<html>` and `<body>`.

Two confirmations open from inside a Drawer today (the Models library's beside the inspector Drawer, Chat's delete beside the conversation-list Drawer), so the library modal would make them unreachable until #3525 removes the Drawer. The decision is recorded with its comparison table in the WebUI documentation; it can be revisited once the Drawer is gone.

### 3.3 The header fold moves one element instead of re-rendering actions

`HeaderActions` keeps the route's actions in one element in both states. When the bar's `scrollWidth` exceeds its `clientWidth`, it records the width the content needed and turns that same element into the hidden panel of a "More actions" trigger; it unfolds only once the bar is at least as wide as recorded. Re-rendering the actions into a separate menu would have remounted them, losing a Select's open value or a busy button's state, and comparing against the recorded width instead of the current content width avoids folding and unfolding on every resize at the boundary.

The fold is all-or-nothing because route actions are arbitrary nodes today; there is no per-action priority to fold from the end. That is a deliberate limit of this PR, not an oversight (section 5).

### 3.4 Shell parts in the first bundle import no package

The status bar, the header slot, the notice store and `Dialog` are in the initial bundle, so they import only the seam modules the first bundle already carries, never the library package directly. The toast stack is a lazily loaded chunk fetched when the first notice exists. This is how the initial growth stays at +9,261 bytes for a new header, status bar, sized dialog and the tooltip that carries the status bar's reason.

### 3.5 One notice per long operation, updated in place

A notice has a stable key, and posting the same key replaces the entry where it stands. A starting model is one key: "Preparing" while it loads, then "running" (closing after 6 s) or "did not start" (kept until dismissed, with an action to open Models). The hook remembers the posted title per model, so catalog updates during a load do not rebuild the notice array, and signing out clears every entry because they describe a server the shell no longer reads. The contract rule this implements is that a long operation never renders a floating progress card of its own.

### 3.6 Compact sizes come from tokens declared after their base values

The first real-binary run measured the compact status bar at 46 px, not 44. The override lived in `styles.css`, which is imported before `tokens.css`, so the base 28 px won while everything subtracting the token used 28. The fix moves the `width < 1024px` override into `tokens.css` after the base value and draws the bar's hairline inside its box. The lesson generalizes: a geometry token that changes under a media query has to be overridden in the file that defines it, or the cascade order between stylesheets decides the size.

## 4. Verification

From the PR body and the review: `typecheck`, `lint`, `check:theme-selectors`, `check:themes`, `check:agents`, `unit` (808 at the first run, 811 after the last fix commit), `browser` (135), `browser:all` (21), `build_bundle.py --verify`, `make verify-webui-contract`, `make verify-webui-rust`, `make verify-webui-integration-fake`, and the served-CSP spec against the release binary (2 passed). The two hit-target fixes each come with a spec that fails at 31.5 px and 28 px respectively when the rule is reverted.

Real-binary validation: a release `mlxcel-server --webui --api-key ... --metrics --slots` with a small 4-bit checkpoint on loopback, serving this branch's bundle, driven by a headless browser. All 24 cases (390, 1024 and 1440 px; both families; both schemes; English and Korean) measured a 52 px header, a 200 px sidebar (mobile navigation at 390 px), a 28 px status bar (44 px at 390 px) on the bottom edge, and no page overflow. The status bar read `1 running`, the model as Ready and the server as reachable on sign-in, then `216 tokens/s` after one Chat generation, in both locales. Restarted without `--metrics`, and again with `--no-slots`, the rate disappeared and the information control named the missing flag. Computed styles matched the contract: 1.25 px icon stroke, h1 17.5 px at weight 600, controls 31.5 px tall, a text field's focus changing its border color with no ring, and a 2 px ring on a focused button.

## 5. Remaining Work and Known Gaps

- **New primitives used only by the gallery.** `useConfirm`, `ActionButton`, `useButtonFeedback`, `NoticeBanner`, `CountBadge`, `StatSummary`, `StatCardRow` and `Timestamp` have no screen caller yet. The issue scopes screen migration to #3521 to #3524, so integration happens there, and the review recorded this as an open item.
- **The rate observes the selected model only.** The provider samples one model and the status bar never selects one, so a fresh session rests in `partial` until a model is opened, the reason reads "no running model is selected" until that model's first sample, and the unit is "tokens/s" in Korean too. #3523 owns the status bar content.
- **All-or-nothing fold.** At 390 px the screens that have not moved keep New conversation and Add model behind More actions. Selectors that scope a route (Activity's model picker, like Chat's and Settings') stay in the content column, so they are never folded.
- **Compact reason hidden.** Below 1024 px the bar shows only the running models, so the `partial` reason control is not reachable there; `empty` has no action on the Models route, which is already the recovery surface.
- **Motion targets.** The theme cross-fade and the rise-in stay marked as targets, because layout cases run axe on the first frame and theme specs read colors right after a switch; both need helpers that wait for motion first.
- **Allowlist growth.** The safe-layout check gained three entries for custom-property styles newly adopted library components write through CSSOM (a banner's action row, a toast's progress fill, the count badge offset). "No new inline style" is measured against the list with those entries.
- **Values chosen without a contract number.** Dialog widths 28 / 40 / 60 rem, field radius 0.375 rem, the header title as heading 3, the 44 px compact bar, six lifecycle pulse iterations, 1.6 s button feedback and the 6 s "is running" notice are written into the contract and await the owner's confirmation.
- **Screenshots not in the PR.** The 24 real-binary cases and the live status-bar steps were captured locally but not attached, so a reviewer cannot inspect them from the PR.

## 6. Learning Points

- When the server exposes only cumulative counters, a "current" rate is the growth over the latest interval that actually moved, with falling counters and zero intervals skipped; a lifetime average answers a different question.
- A CSP pass does not settle a modal choice. Top-layer membership decides whether a dialog can stack above other layered UI, and the number of style-writing elements decides how much the safe-layout allowlist has to admit.
- An overflow menu that moves one element, instead of rendering its children twice, preserves the state of the controls inside it, and a recorded fold width gives the fold hysteresis for free.
- A token overridden under a media query belongs in the file that defines it; stylesheet import order otherwise picks the winner, and the mismatch shows up only as a few pixels in a real layout run.
- Every hit-target fix here came with a spec that fails when the rule is reverted, which is the check that the spec reaches the rule it claims to cover.
