# Shared ui-common integration

The WebUI builds its controls on `@lablup/ui-common` 0.3, Lablup's layer over Astryx. This document is the contract for that dependency: what is pinned, where it may be imported, which product component wraps which shared one, the bridges that remain, the Content Security Policy boundary, the bundle budget, who owns the theme, and how the library's own strings are localized. The product's tokens, families and shell are described in [design-system.md](design-system.md).

## Versions

| Package | Pin | Role |
|---|---|---|
| `@lablup/ui-common` | `0.3.2` | Re-exports Astryx 0.7.26 one to one (`@lablup/ui-common/<Component>`, `@lablup/ui-common/lab`, `/i18n`, `/theme`) and adds Lablup's own components (PageHeader, PageLayout, ErrorState, StatCard, SmoothHeight, ...). Its form controls (`Selector`, `TextInput`, ...) are `Form.Item` wrappers that take no `label` of their own. |
| `@lablup/ui-common-cli` | `0.3.2` (dev) | The `ui-common` bin: component and docs lookup, `ui-common agents` (the generated block in `webui/AGENTS.md`) and `ui-common astryx theme build`. |
| `@stylexjs/stylex` | `0.19.2` | The StyleX runtime. No StyleX compiler runs in this build: Astryx and ui-common ship compiled CSS. |

Every version is exact. `@lablup/ui-common` and `@lablup/ui-common-cli` move together, to the same version, in one change: after a bump run `pnpm install`, `pnpm exec ui-common upgrade --from <old version>` (read the report; `--apply` is not part of the workflow), `node scripts/layer-slide-rules.mjs`, `pnpm run build:themes`, and regenerate the agent block with `pnpm exec ui-common agents --write AGENTS.md`, all from `webui/`. `pnpm --dir webui run check:agents` fails while the block is stale, and `check:themes` while the built themes are.

`webui/pnpm-workspace.yaml` declines the Astryx postinstall scripts (pnpm 11 `allowBuilds`). `@astryxdesign/lab`, an optional peer of ui-common, is not installed: it peers on a canary of Astryx core, so it would bring a second copy with its own theme and layer contexts, and nothing imports `@lablup/ui-common/lab`. `src/design-system/ui-common-dependencies.test.ts` fails when the lockfile resolves a second core or installs lab. The lockfile keeps the published tarball integrity; no source is vendored.

## Import rules

- Feature code under `src/features/*` imports controls only from `src/design-system/primitives.tsx`. It never imports `@lablup/ui-common`.
- Package imports live only in the adapter seam `src/design-system/common-*.tsx` (`common-adapters`, `common-app-shell`, `common-content`, `common-data`, `common-feedback`, `common-form`, `common-i18n` with its lazy `common-i18n-ko.ts`, `common-input`, `common-layout`, `common-markdown`, `common-menu`, `common-metadata`, `common-overlays`, `common-select`, `common-table`, `common-tabs`, `common-theme`, `common-toasts`), the theme sources under `src/design-system/themes/`, and the stylesheet entry `src/ui-common-entry.css`.
- The first-paint modules (`app.tsx`, `design-system/shell.tsx`, `provider-surfaces.tsx`, and the shell's own `shell-header.tsx`, `status-bar.tsx`, `dialog.tsx`, `notices.ts` and `model-notices.ts`) import seam modules directly, never the barrel: the bundler keeps whatever a barrel re-exports in the chunk that imports it, so importing `primitives.tsx` from the entry would pull every screen's controls into the first bundle.
- Astryx is reached only through ui-common. ESLint rejects any `@astryxdesign/*` import, `import()`, `require()` or `typeof import()` in the WebUI sources.
- ui-common templates and blocks are not scaffolded into the tree (they assume a StyleX compiler); `ui-common component <Name>` is the reference for what an adapter wraps.

## Component to adapter matrix

| Product export | ui-common / Astryx component, and what the adapter keeps |
|---|---|
| Button / IconButton / ActionButton | Astryx `Button` (icon-only for IconButton), drawn by adapter CSS as a pill at `--mx-control-height` with the neutral secondary fill and no hover transform. The product prop surface is explicit (tone, busy, `feedback`, `icon`, disabled, type, the handlers and ARIA attributes the call sites use, `title`, `data-*`). `feedback` (from `useButtonFeedback`) maps `pending` onto Astryx `isLoading` and puts a check or a cross in Astryx's `icon` slot; an optional `feedbackLabel` is announced through a polite status the adapter renders beside the button. `ActionButton` is a Button whose word, icon and tone come from the fixed verb table. Tones map primary, secondary, danger to destructive, ghost. Astryx requires a string `label`: the adapter passes the caller's `aria-label`, or the visible text of the children with separate pieces joined by a space. Busy is Astryx `isLoading` (spinner, `aria-busy`, and a visually hidden loading announcement in the catalog locale, filled one frame after a button mounts busy). A busy or `disabled` button is `aria-disabled` rather than natively disabled, so it keeps focus and its Tab stop and drops activation; code and tests that ask whether a control is disabled use `isDisabled` from `webui/src/design-system/disabled.ts`, which accepts both forms. `tone="danger"` on IconButton keeps the neutral control and draws the glyph in the error text color. |
| StatusBadge | Astryx `StatusDot` (decorative, drawn in the label's color) beside the visible lifecycle label, in the product pill; `appearance="inline"` drops the pill (a running model in the status bar). Unloaded maps to neutral, loading to accent, ready to success, draining and unloading to warning, failed to error. |
| ProgressBar | Astryx `ProgressBar` (`common-content.tsx`) with its label visually hidden and used as the bar's name; an undefined or nonfinite value is `isIndeterminate`, finite percentages clamp to 0-100. |
| EmptyState | Astryx `EmptyState` with `headingLevel={2}`, one 64 px product icon (`icon`, the Models glyph by default) and the caller's action. |
| Tabs / useTabStrip | Astryx `TabList` with `role="tablist"` and one `Tab` per section; the adapter renders the active panel, linked both ways (`aria-controls` / `aria-labelledby`). `useTabStrip` returns the strip alone plus the panel's attributes, for a Dialog, which puts the strip between its title and its scrolling body. Selection follows focus (an arrow, Home or End key moves focus and selects), as the product's tabs always have. Without a product `label` the strip takes Astryx's catalog name. |
| Select | ui-common `Selector` (Astryx's, as a `Form.Item` wrapper), always a popover (`presentation="popover"`, never the narrow-viewport bottom sheet), with the product's localized empty text. Selector supplies the combobox role, `aria-busy` and `aria-invalid`; the product hint and error stay below it and describe the trigger. Outside a `Form.Item` the wrapper renders no visible label, so the adapter renders the product label itself and names the trigger with `aria-labelledby`. An option's description is part of its name. The list renders inline next to the trigger, so inside a modal Dialog it stays in the dialog's subtree. |
| DataTable<T> | Astryx `Table`. The product column shape (`id`, `header`, `render`, `className`, `fixedWidth`, `sortable`, `sortComparator`, `sortValueAccessor`) and the controlled sort (`sortColumnId`, `sortDirection`, `onSortChange`; a third activation clears) are kept; sorting renders through Astryx's `useTableSortable` header buttons and `aria-sort`. Alignment is Astryx's default. `fixedWidth` is Astryx's `pixel()` column width (the Models Actions column). The loading and empty states render in Astryx's empty-state row. The scroll box is the adapter's own (`.ds-table-scroll`), a named, focusable region only while it overflows (`overflowRegionLabel` / `useOverflowRegion`). `activateRowPrimary` keeps whole-row activation through the row's `ROW_PRIMARY_CLASS` control; rows keep their native role and gain no tab stop. |
| Dialog / ConfirmDialog / useConfirm | The product's native `showModal()` dialog (`dialog.tsx`), sized (`small`, `medium`, `large`, `fullscreen`), with an optional tab strip and body and footer slots, joined to Astryx's layer stack (`useModalDialogLayer`), so one Escape closes only the top-most layer: a confirmation opened from a dialog closes and the dialog under it stays. It keeps the product focus restoration (to the opener, else the route's heading; nothing while another dialog is open). Without a `closeLabel` its close button takes Astryx's dialog close label. `useConfirm` is the one shared confirmation for destructive actions. It does not wrap ui-common `Modal`: see [Dialog decision](#dialog-decision). |
| Tooltip | Astryx `Tooltip`, shown on hover and keyboard focus, dismissed by Escape through the layer stack, adding no box or tab stop. Inside a modal Dialog it renders in the dialog's subtree like the Select list. |
| ActionMenu | ui-common `DropdownMenu` (`common-menu.tsx`) in compound mode, anchored as a popover in the top layer (so a table's scrolling region does not clip it), with the product's outlined icon button (`ds-icon-button`, no chevron; the horizontal ellipsis unless the caller passes another glyph) as its trigger, whose label is its accessible name and native tooltip. One `DropdownMenuItem` per action (label, optional product icon, disabled, the error variant for a destructive action); the adapter sets each row's `data-testid` through the item's forwarded ref, and a menu with no actions renders no trigger. The menu keeps Astryx's menu-button keyboard model and closes through the layer stack. Chat's `+` menu and per-message menus and a Models row's actions besides its one pill use it. |
| ErrorBanner | ui-common `ErrorState`, keeping the product name and props (`role="status"` for info, `role="alert"` otherwise): the inline error banner. |
| NoticeBanner | Astryx `Banner` (`status` info, warning or success, `collapsible={false}`) with the caller's action in `endContent`; adapter CSS gives it the secondary hairline and the card radius. |
| ToastStack, `notify` | ui-common `NotificationStack` (`maxVisible` 3) in `common-toasts.tsx`, fed by the product's own notice store (`notices.ts`). App mounts it once and fetches it as its own chunk the first time a notice exists; adapter CSS makes it 360 px wide and lifts it above the status bar. |
| AppShell, SideNav, MobileNav | ui-common `AppShell` (`height="fill"`, `variant="section"`, `contentPadding={0}`) through `common-app-shell.tsx`: `ShellFrame` puts the product header in `topNav`, `ShellSideNav` (a `SideNav` of `SideNavItem` links, with the product mark in its `header` and the conversations under Chat) in `sideNav`, and a controlled `mobileNav` (`breakpoint: 'lg'`) whose content is `ShellNavSheet`, the same SideNav rendered as the MobileNav sheet; `ShellMenuToggle` is AppShell's `MobileNavToggle`. The desktop rail is SideNav's own `collapsible` option in its controlled form (`isCollapsed`, `onCollapsedChange`, a localized `buttonLabel`), with the state kept in the appearance preferences; the adapter adds `data-collapsed`, and product CSS sets the 240 px and 64 px widths and takes the status bar's height off AppShell's viewport height. The status bar is the product's own `<footer>` outside AppShell, which has no footer slot. The product's `[`/`]` keys, the shortcut suppression inside the drawer and the focus hand-off when the viewport widens stay in `shell.tsx`. |
| Card | Astryx `Card` with `.surface-card` and the product role (`article`, or `region` for a named focusable container). |
| PageLayout | ui-common `PageLayout` (`variant="wide"`), the content column inside AppShell's main landmark. |
| PageHeader | ui-common `PageHeader` on every route, for the route's title (the h1) and its actions, rendered at the top of the content column, or into the shell header through a portal (`PageHeaderSlotContext`) with `placement="shell"`, which Chat uses, inside an unnamed `<section>` so the package's `<header>` is not a second banner. The adapter renders the description and the stale or action error (with a Retry carrying a product `retryLabel`) itself, in the content column, and wraps the actions in `HeaderActions`, the overflow menu. |
| StatCard / StatCardRow | ui-common `StatCard`; its loading skeletons are decorative and the caller keeps one localized status for the waiting tiles. `StatCardRow` is the product's named group around one row of them. |
| CountBadge | ui-common `CountBadge` (`size="sm"`, `max` 99) when it wraps a control; the same pill inline, as product markup with an accessible name, when it stands beside a label (the package's overlay needs a child to anchor to). |
| LoadingStatus | Decorative Astryx `Skeleton` rows under one visible, localized `role="status"`. |
| SmoothHeight | ui-common `SmoothHeight`, active while an operation is in flight plus a 400 ms settle window. |
| Badge | Astryx `Badge`: neutral, `accent` and `warning`, with adapter CSS for the readable warning pair and the outlined accent badge. |
| Field, SecretField | ui-common `TextInput` and `PasswordInput` (`common-input.tsx`) under the product label. The adapter names the input with `aria-labelledby`, chains hint and error into `aria-describedby`, and keeps `autocomplete="off"`. Number settings are a `Field` with an `inputMode` (see [Number fields](#number-fields)). The session key stays in React state only; PasswordInput adds the reveal toggle. |
| TextAreaField | ui-common `TextArea` (`common-form.tsx`) in the same label, hint and error frame; `onBlur` passes the current value. The adapter passes the native `maxLength` attribute (`htmlMaxLength`), because TextArea's own `maxLength` draws a counter and lets the text run over. |
| Toggle | ui-common `Switch`. A disabled switch is `aria-disabled` and keeps focus. |
| SliderField | ui-common `Slider` (the glass intensity). |
| FileField | ui-common `FileInput` (history import). The adapter keeps no selection, so the same file can be picked again, and hands back the button to restore focus to. |
| FilterChips | ui-common `ToggleButtonGroup` and `ToggleButton`; pressing the selected chip clears the filter. |
| List, ListRow, Link | ui-common `List`, `ListItem` and `Link` (`common-content.tsx`): settings search results and drill rows, conversation rows. A current row carries `aria-current="page"`. |
| Disclosure | ui-common `Collapsible`, chevron first. A function child is built only while it is open. |
| Metadata | ui-common `MetadataList` with stacked labels, laid out by the caller's class (`common-metadata.tsx`). The shell loads it lazily for the connection details. |
| Markdown | ui-common `Markdown` (`common-markdown.tsx`, compact density) under `features/chat/markdown.tsx`, which keeps the transcript's policy: raw HTML stays text, images are not loaded, only credential-free HTTP(S) links are anchors (ui-common `Link`), code blocks are the product's own, headings are strong paragraphs, a single line break is kept, and display is bounded to 65,536 characters and 4,096 lines. The adapter drops the root's `role="document"`: a transcript would hold one document per message, and a screen reader changes its reading mode at each. The answer is split at blank lines outside code, lists and tables into parts that render on their own, so a streamed token redraws only the last one. Its streaming mode is not used. |
| CommandPalette | ui-common `CommandPalette` and `CommandPaletteInput` (`command-palette.tsx`), a lazy chunk, with a product close button, a fresh instance after an external close and focus returned to the opener. `.ds-palette` gives it the surface of the product's dialogs. |
| AuthGate, LoginView, SchemaMismatchView, StatSummary, Timestamp, StatusBar | Product compositions (`local-components.tsx`, `common-data.tsx`, `status-bar.tsx`); the reasons are under [Kept product controls](#kept-product-controls). |

Product stylesheets target the adapters' own `ds-*` classes, or a ui-common / Astryx class scoped under one (`.ds-page-header .uic-page-header__title`). Nothing targets ui-common 0.1 class names; tests query by role, label or test id.

## Kept product controls

Each of these has a shared counterpart that was checked against ui-common 0.3.2 and Astryx 0.7.26 and not used.

| Product control | Why it stays |
|---|---|
| Chat composer and its hidden file input | `ChatComposer` types into `ChatComposerInput`, a `contentEditable` element, where the composer keeps a plain `<textarea>` value for its draft, its paste limits and Korean composition. `ChatLayout` uses `useChatStreamScroll`, which appends a `<style>` element. `TextArea` disables with `aria-disabled`, while the composer's focus handling relies on native `disabled`. `FileInput` always draws a visible control; this input is opened from the `+` menu. |
| Message list | `ChatMessageList` is a fixed `role="log"` with `aria-live="polite"`, which would announce streamed tokens. |
| Code blocks and highlighting | Astryx `CodeBlock` appends `<style>` elements for its highlighting (`highlightStyles.js`, `highlightRanges.js`), which the policy blocks. |
| Form layout (`Form.Item`) | Without a `name` it ties neither its label nor its help to the control. With one, its form store owns the value, and the product's fields do not submit as one form: Appearance and Requests save on each choice, and the live settings hold a text draft per setting until Apply. |
| StatSummary | One line of counts. `Statistic` is a tile: a caption over a large figure, for one `number`, printed without locale grouping. |
| Timestamp | Activity's ages are measured from the snapshot's time, and `Timestamp` has no prop for a reference time. Its `date_time` has no seconds, its `system_date_time` is not localized, and it renders nothing for a date it cannot read, where the product says so. |
| StatusBadge | `StatusLabel` is a `Badge` around the same `StatusDot`: always a pill tinted by state, with no plain form for the status bar. The lifecycle-to-variant map would stay, and `Badge` would join the first bundle. |
| Tabs | Built on the shared `TabList` and `Tab`. `TabView` makes every panel a tab stop, does not select on focus, and keeps its tab ids to itself, so a Dialog's scrolling body could not name the tab that labels it. |
| Dialog, ConfirmDialog | See [Dialog decision](#dialog-decision). `AlertModal` and `DeleteConfirmModal` are built on `Modal`, so the same applies to them. |
| Sidebar conversation rows as `SideNavItem` | Not a duplicate: a row is `ListRow`, ui-common's `ListItem`. `SideNavItem` could hold the row's menu in its `actions`, but not the text field a rename puts in the row's place. |
| Bulleted notes and configured roots (`<ul>`) | Text, not rows of a list control. |

### Number fields

A number setting is the shared `TextInput` with `inputMode="numeric"` or `"decimal"`, not `NumberInput`. `NumberInput` holds `number | null`, commits on Enter or blur, clamps, and keeps refused text to itself, which breaks the text draft behind Apply and "Not saved". With a text field the product sees what was typed, so `0.5e` stays in the field, is marked invalid and leaves the saved value alone; the native `type="number"` reported it as empty, which reset the saved default. The price is the native spinner: no arrow-key stepping, and the role is `textbox`.

## Remaining bridges

A bridge is adapter code that works around what a shared component does not offer yet. Each one carries its reason in the source.

| Bridge | Why it stays |
|---|---|
| PageHeader test id and focus fallback (a ref applies `data-testid`, `tabIndex=-1`, `data-dialog-focus-fallback` and `title` to the h1 on every render) | PageHeader forwards only `className`. |
| PageHeader description and error rendered by the adapter | PageHeader renders them under its title, and Chat's title lives in the shell header. |
| Header overflow menu (`HeaderActions` measures the bar and turns the actions' element into a menu panel) | Route actions are arbitrary nodes, which ui-common's menus (`MoreMenu`, `DropdownMenu`) cannot hold; a declarative action list arrives with the screens (#3521 to #3524). |
| Status bar height taken off AppShell (its `height`) | AppShell has no footer slot and sizes itself to the full viewport. |
| ErrorBanner live region (a ref removes ErrorState's `role="alert" aria-live="polite"` and sets `role="none"` on its h2) | ErrorState takes no role or live-region props; the product section must stay the only live region and add no heading. |
| Tooltip always-present description (a hidden node describes the control; the adapter drops the id Astryx adds) | Astryx mounts its content only on first show, so the description would depend on the tooltip having been shown. |
| Tabs IME guard (composing keydowns stop at the strip) | TabList's roving arrow keys (`useListFocus`) do not check `isComposing`. |
| Palette close button, remount and focus return | CommandPalette has no close button, keeps its query when closed from outside, and does not return focus to the opener then. |

Dropped in 0.2 because the shared component now provides the outcome: the EmptyState heading level, the Select combobox role and `aria-busy`, the Select IME guard (the trigger is not editable; Astryx guards type-to-select and its search input), the native select and in-place tooltip inside Dialog (Astryx layers render inline, inside the open modal), the StatCard skeleton bridge, the Drawer test id, first-open focus, Escape and IME Escape handling and stale-edge bookkeeping, the Tooltip wrapper's `tabIndex=-1`, and the DataTable scroll-box lookup.

## Dialog decision

2026-11-29, #3520: `Dialog` stays on the native `<dialog>` element and does not wrap ui-common `Modal`. Both were built behind the same props in the gallery and run through the served-CSP check against a real `mlxcel-server --webui` on loopback, which sent `default-src 'self'; script-src 'self'; style-src 'self'; ...`.

| Check | Native `<dialog>` | ui-common `Modal` |
|---|---|---|
| `securitypolicyviolation` events, inserted `<style>` elements | none, 0 | none, 0 |
| Element | `dialog`, `:modal`, in the top layer, no `style` attribute | `div[role="dialog"]`, portaled, not in the top layer |
| `expectSafeLayout` (the CSSOM allowlist) | passes | fails: six elements carry library-written styles outside the allowlist, among them the scroll lock on `<html>` and `<body>`, which the allowlist excuses only while a native modal is open |
| Opened beside an open `Drawer` (a native modal dialog, exported at the time); measured in the 390 px run, and at 1440 px the `Modal` case left the Drawer unable to close, which ended that run | paints above it, takes focus, traps Tab, one Escape closes it and leaves the Drawer open | does not paint above it, focus stays in the Drawer, Tab never enters it |
| Escape and focus return to the opener | pass | pass |

The policy itself permits both: every style either one writes goes through CSSOM. What decided it was the rest of that check and the Drawer, which #3525 has since removed: `Modal` sits below the top layer, so a confirmation rendered beside a native modal surface would be hidden and unreachable. The compact navigation sheet is still one (MobileNav, a native modal dialog), and the product's focus restoration (`restoreModalFocus`), its shortcut guard and its specs also key on a native `dialog`. Revisit once no native modal surface is left beside it; the allowlist would then need the six entries above.

2026-12-29, #4622: re-tested with ui-common 0.3.2 at 1440 and 390 px under the served policy, and kept native. ui-common leaves Astryx's native `Dialog` and `AlertDialog` out on purpose, so `Modal` and the components built on it are the only shared ones.

| Check | Result for `Modal` |
|---|---|
| `securitypolicyviolation` events, inserted `<style>` elements | none, 0 |
| On its own: Tab stays inside, the page behind is inert, Escape closes one layer, focus returns to the opener, one `Modal` over another | pass at both widths |
| Opened while a native modal is open | fails at both widths: painted under it, focus stays outside, and Escape closes the hidden `Modal` instead of the dialog in view |
| `expectSafeLayout` | fails: scroll lock on `<html>` and `<body>`, stacking level, motion direction, width and height limits |
| Initial JavaScript, gzip | about 21 KB more, for the help and connection dialogs that belong to the first bundle |

No product flow opens a dialog over a native modal today: deleting a conversation or discarding a draft closes the navigation sheet first. The native modals that remain are ui-common's own, the MobileNav sheet and the command palette, so a dialog opened over either would be out of reach. Revisit when ui-common's `Modal` reaches the top layer.

## Stylesheets and theme authority

`webui/index.html` links `public/layer-order.css` first, which declares the cascade layers before any other stylesheet is parsed (`reset, theme, base, astryx-base, astryx-theme, ui-common, components, utilities`), and `public/astryx-layer-slide-rules.css` (see below). `src/main.tsx` imports `ui-common-entry.css` (the same layer statement, Astryx's `reset.css` and `astryx.css`, and `ui-common.css`), the single theme entry `design-system/themes/index.css`, and `app.css`, which collects every product stylesheet in a fixed order. Product stylesheets sit in `@layer components`, above every Astryx and ui-common layer; `design-system/ua-baseline.css` sits in `@layer base` and restores the browser defaults the product stylesheets were written against. Feature stylesheets are not imported by their modules, so a lazily loaded route cannot reorder the cascade. ui-common's `theme/lablup/theme.css` and `legacy-tokens.css`, and the neutral theme's `theme.css` and `fonts.css` (a remote font), are not loaded.

The product owns the theme. Its two families are Astryx themes over the built `neutralTheme` (`themes/mlxcel.theme.ts`, `themes/glass.theme.ts`), pre-built by `astryx theme build` into `themes/built/`; `lablupTheme` is not used. The app is wrapped in Astryx `<Theme>` with the active family's built theme (`__built: true`, so it injects nothing) and the resolved scheme. The root `<Theme>` writes `data-theme` (the scheme) and `data-astryx-theme` (the theme name) on `<html>`; `applyAppearance` and the pre-paint bootstrap write the same values, and the product family lives in `data-theme-family`. `<Theme>` still carries its runtime theme generator, which it imports statically, so the generator cannot be tree-shaken while the app uses `<Theme>`. See [design-system.md](design-system.md#themes).

## Localization of library strings

The strings Astryx and ui-common components render themselves (the busy Button's loading announcement, sort, close, navigation, skip-link and tab-strip labels, ui-common's Retry and skeleton labels) come from their message catalogs, never from the product catalog. `LibraryStrings` in `common-i18n.tsx` wraps the app (inside `ProductTheme`) in `InternationalizationProvider` from `@lablup/ui-common/i18n` and maps the appearance locale onto Astryx's tags: `en` to `en`, `ko` to `ko-KR`. It follows Settings > Appearance at once.

- English is the built-in catalog of both libraries and fetches nothing.
- Korean is one lazy chunk, `common-i18n-ko.ts`: Astryx's runtime catalog (`@lablup/ui-common/locales/ko-KR.generated.js`) and ui-common's (`@lablup/ui-common/ui-common-locales/ko-KR.json`), merged the way `mergeMessages` merges. It does not import `@lablup/ui-common/i18n-catalog`: that module builds `uiCommonMessages`, every ui-common locale, when evaluated, and the bundler keeps all of it. `loadLibraryMessages()` fetches each locale once and retries after a failure. Until the chunk arrives the library falls back to English text.
- Product strings stay props wherever the product's wording differs from the library's (Select's empty text, the route Refresh actions) or must be correct on the first render (Dialog callers pass `common.close`). Unnamed Tabs and a Dialog without `closeLabel` use the catalog.
- Every product string remains a key in the product catalog with its mirror in `tests/fixtures/webui/strings.json`; library strings are not mirrored there.

## Content Security Policy

The served policy is `default-src 'self'; script-src 'self'; style-src 'self'` (plus `img-src 'self' data:`, `font-src 'self'`, `connect-src 'self'` and the framing, base and form restrictions). Nothing may insert a `<style>` element or an inline script, and nothing loads from another origin.

- **Slide rules.** Astryx's popover layer inserts `<style id="astryx-layer-slide-rules">` with its `@position-try` rules unless an element with that id exists. `index.html` links `public/astryx-layer-slide-rules.css` under that id, generated from the installed Astryx core by `webui/scripts/layer-slide-rules.mjs`; `ui-common-dependencies.test.ts` fails when it is stale.
- **Themes.** Only pre-built themes reach `<Theme>`, so it injects nothing.
- **CSSOM allowlist.** Every other dynamic value Astryx writes goes through CSSOM, which `style-src 'self'` permits. `expectSafeLayout` in `tests/browser-assertions.ts` rejects any `style` attribute except these library writes, each scoped to the element that makes it: the ProgressBar fill width (in a toast too); popover layers' anchor positioning and margins; a popover anchor's `anchor-name` (Selector trigger, a Button with a tooltip) and the layer's anchor marker; StyleX custom properties on fields and skeletons; the Button spinner box; a fixed table column's `min-width`/`width`; AppShell's measured bar height; the MobileNav sheet width; the scroll lock on `<html>` and `<body>` while the MobileNav sheet or the command palette is open; the adapted SmoothHeight's measured height; the custom properties of a Banner's wrapping action row (NoticeBanner and toasts); the CountBadge overlay's corner offset; the Switch input's `--x-transform`; the Slider's `--_slider-*` positions; and, in an answer drawn by Markdown, an ordered list's start (`--x-counterReset`), a table header cell's `--x-minWidth`, the table's scroll state and a read-only task checkbox's `--x-transform`. The rail's width is product CSS keyed on `data-collapsed`. While the sidebar collapses or expands, SideNav's rail motion holds an inert, `aria-hidden` copy of the content area that it places through CSSOM and removes when the motion ends; the specs wait for that before they assert, so it has no allowlist entry.
- **Off limits.** Astryx features that inject styles at runtime: non-built themes, CodeBlock highlighting, Chat stream scrolling, the native DateInput.

The served-CSP check runs against a server that sends the real headers:

```sh
MLXCEL_WEBUI_CSP_URL=http://127.0.0.1:8080/webui/ pnpm --dir webui exec playwright test --config playwright.csp.config.ts
```

The config starts no preview server and injects no headers. It requires the response's strict CSP, observes `securitypolicyviolation` events and external requests, opens the Selector list, the compact navigation sheet, the sized Dialog (with its tab strip and bounded height), the shared confirmation, the gallery Tooltip and the toast stack (whose chunk and stylesheet arrive after the first notice), collapses the sidebar to its rail, measures progress geometry, and asserts that no `<style>` element was inserted and the slide-rules link is present. Record which server was tested.

## Bundle budget

`scripts/webui/build_bundle.py` limits the initial JavaScript to 384 KiB (393,216 bytes) gzip, all JavaScript to 700 KiB gzip and the embedded assets to 5 MiB; `mlxcel-webui-manifest.json` in the generated `src/webui/assets/` records the current measurements. The first bundle holds the shell (header, sidebar, status bar, the Dialog and the Tooltip that says why the status bar has no rate) and what a fresh load shows (the session-key prompt and the connection surfaces; the key lives in memory only, so every load starts signed out). The Models library, Chat, Activity, Settings and the gallery are route chunks fetched the first time each renders and rendered synchronously once loaded (`preloadRoutes()` in `app.tsx`, which tests await once); after the first paint an idle callback prefetches them. The Korean library catalog is a chunk of its own, and so is the toast stack (`common-toasts.tsx`), fetched when the first notice is posted. Keep new package imports out of the first-paint modules, and keep controls that only a later screen uses out of the seam modules those import (`common-adapters`, `common-input`, `common-overlays`, `common-app-shell`, `common-theme`, `common-i18n`): the bundler keeps in the entry chunk every export that any chunk uses from a module the entry imports. `common-content.tsx` is the lazy counterpart (Card, ProgressBar, EmptyState, NoticeBanner, LoadingStatus, SmoothHeight and the list controls).

The API contract ([api.yaml](api.yaml)) is imported by the client's validator, which reads only its schemas. `contractSchemas` in `webui/vite.config.ts` leaves the examples, paths and schema descriptions out of the build, about 5 KB gzip of the first bundle; `src/api/contract-bundle.test.ts` compares what is left with the file. The dev server and the unit tests read the whole file.

## Recorded decisions

- `usePrefersReducedMotion` is not adopted. It reads only `matchMedia('(prefers-reduced-motion: reduce)')` and cannot see the in-app Settings toggle, which writes `data-reduce-motion`. CSS stays the only reduced-motion mechanism: `tokens.css` sets the motion tokens to 1 ms and `components.css` stops transitions and animations globally, which also covers the navigation sheet, Tooltip, SmoothHeight, Skeleton and Card. StatCard's `animate` count-up stays off for the same reason.
- `formatCompactNumber` is not adopted. `webui/src/design-system/format.ts` threads an explicit `ko-KR` or `en-US` locale through `Intl.NumberFormat` and stays the single formatter; values reach StatCard as formatted strings.

## Verification boundary

Typecheck, lint and the Vitest suite cover props, refs and submit behavior, busy controls, lifecycle mappings, finite and unknown progress, heading levels, tab ids and selection, the Tabs IME guard, the Select list and Tooltip inside a modal dialog, typed tables with row activation and overflow regions, the navigation sheet's focus and Escape ownership, the status bar's states and data, the notice store, the sized Dialog and the shared confirmation, button feedback and the fixed verbs, the library strings in English and Korean, the layer order and stylesheet entries, the single Astryx core and the shipped slide rules. Unit tests run in jsdom with a default `matchMedia` (`src/test-setup.ts`); they do not establish layout, native dialog inertness, CSP or VoiceOver correctness. The browser suite (`pnpm --dir webui run browser`) adds axe, keyboard, reflow, 44 px-target and the CSSOM allowlist against the real DOM, and the served-CSP check above covers the policy.
