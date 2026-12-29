# WebUI design system contract

The WebUI is a dense, task-first browser application. Every screen is built from one grammar: a rem token ladder on a `0.875rem` root, separate padding and gap ladders, a violet-accent neutral palette with one spectrum accent, bundled type with light display numerals, sized dialogs, a bottom status bar and three screen kinds. This document carries every number of that grammar; the other WebUI documents and issues cite it instead of repeating values. The UX rules that are not visual (screen states, strings, keyboard, metrics and the layout floor) are in [ux-contract.md](ux-contract.md).

## Decision note

2026-11-29, epic [#3526](https://github.com/lablup/mlxcel/issues/3526). This grammar replaces the macOS-style hierarchy approved in #1843 and the baseline it froze: the glass toolbar, the 224 to 280 px sidebar, the inspector column and the side drawers. The `mlxcel` family keeps its id, so `data-theme-family`, stored preferences and the selector gate do not change, and takes the palette below; the `glass` family stays and reads the same shared tokens. Structure is adopted along with the visuals. The work lands in order: #3519 writes this contract, the shared tokens and the palette; #3520 rebuilds the shell and the shared primitives; #3521 to #3524 move the Models, Chat, Activity and Settings screens; #3525 adds the token and seam lints and removes the legacy paths. Every screen and the shell are on this grammar, and the lints below keep them there ([Enforcement](#enforcement)). The accessibility floor of [ux-contract.md](ux-contract.md#accessibility-floor) is carried over unchanged.

2026-12-29, [#4607](https://github.com/lablup/mlxcel/issues/4607). The screens take the look of the sibling product Backend.AI GO: one canvas with faint colored light instead of bordered panels, bundled Ubuntu Sans and Pretendard, light display type, a spectrum band and a sidebar that holds the conversations. This replaces four rules of the grammar above: "no font file is bundled", the card as the default container of a page section, the header across the full window width, and the two panes of Chat. The palette roles, the spacing ladders, dialogs, motion, the gates and the accessibility floor stay as they were.

## One surface

- A page draws on the canvas. Sections are separated by space and rows by one secondary-border hairline; a bordered container never sits inside another bordered container.
- The canvas carries faint light from its top leading and bottom trailing corners (`--mx-canvas-light`, 10% in the light scheme and 16% in the dark one). Fields, dialogs, the sidebar, the status bar, the composer and message bubbles are opaque over it, and axe measures the text that sits on the canvas itself. Raised contrast and reduced transparency remove the light.
- A 3 px spectrum band (`--mx-spectrum`, blue to violet to pink to orange) runs along the window's top edge, and the same spectrum draws the bar at the leading edge of the current sidebar row. It appears nowhere else.
- A fact shows once per screen, and a screen does not open with a sentence that describes it. A sentence stays when it states a consequence the control cannot show: privacy, data loss, cost, or why something is unavailable. It sits next to its action.
- A view has at most one accent-filled action.

## Root and units

The root font size is `0.875rem`, 14 px at the browser default (`webui/src/design-system/tokens.css`). Every token is in rem, so a token computes to 7/8 of its nominal value. Below, computed values are in parentheses. Fixed pixel values are kept only for the geometry the contract states in pixels: the shell sizes, icon sizes, the 24 px and 44 px target floors and hairlines.

## Type scale

| Role | Size | Weight | Line height |
|---|---|---|---|
| Heading 1 to 5 | 2 / 1.5 / 1.25 / 1 / 0.875 rem (28 / 21 / 17.5 / 14 / 12.25 px); a page title is heading 1, a page section and a dialog title heading 3, a part of either heading 4 | 500, 600 for heading 4 | 1.25 |
| Names, values, row titles | 1 rem (14 px) | 400, 600 for a title | 1.5715 |
| Supporting text | 0.875 rem (12.25 px) | 400 | 1.5715 |
| Greeting of an empty conversation (`--mx-font-size-display`) | 1.75 to 3 rem, with the viewport (24.5 to 42 px) | 300 | 1.25 |
| Figures and the sign-in title (`--mx-font-size-figure`), a figure with its unit beside them at the supporting size | 2.25 rem (31.5 px) | 300 | 1.25 |
| Captions and validation messages only | 0.75 rem (10.5 px) | 400 | 1.5715 |
| Links | inherit | 500 | inherit |

- Clamped text (a line clamp or a truncated row) keeps a line height of at least 1.35, so descenders are not cut.
- One role has one size on every screen: an unclassed `h2` or `h3` takes its size from `styles.css`, never from a feature stylesheet, and `tests/look.spec.ts` compares the screens.
- A count or a size is shown with the digit grouping of the interface language (`formatNumber`). An ID, a token ID and a seed are written as they are.
- Hierarchy comes from size and weight, never from color. Labels are not uppercased.
- Korean text uses `word-break: keep-all`.
- The scale is Astryx's own size tokens, set by the theme (`themes/palette.ts`): headings 1 to 5 read `--font-size-2xl`, `-xl`, `-lg`, `-base` and `-sm`; body, label and supporting text read `--text-body-size`, `--text-label-size` and `--text-supporting-size`. The neutral theme enlarges its scale for a compact coarse-pointer screen; the product writes the same scale there again, so there is one scale.
- Fonts are bundled and served from the WebUI's own origin (`src/design-system/fonts/`): Ubuntu Sans for text, Ubuntu Sans Mono for code, paths and IDs, and Pretendard for Korean. `fonts.css` splits them by `unicode-range`, so the Korean files load only when a page shows Korean glyphs. The files are the unmodified subsets their projects publish; `fonts.json` records each one's version, source and SHA-256, and `fonts.test.ts` compares the files with it. Do not subset or convert a file here: the Ubuntu Font Licence requires a modified version to be renamed. The licenses are in `public/third-party-licenses.txt` and [NOTICE](../../NOTICE).
- `font-display: swap` over fallbacks with matched metrics (`size-adjust` and the ascent and descent overrides), so the page is readable before a font arrives, nothing moves when it does, and the page works when none can be loaded. `tests/look.spec.ts` checks both cases. A Hangul syllable outside the bundled subsets falls back to the system's Korean font; Noto Sans CJK KR, the usual one on Linux, has its own metric-matched face.

## Spacing

Two ladders, never aliased to each other. Both are named steps of Astryx's spacing scale (`--spacing-*`).

| Ladder | Steps | Tokens |
|---|---|---|
| Padding inside a box | 0.125 / 0.25 / 0.5 / 0.75 / 1 / 1.5 / 2 rem (1.75 / 3.5 / 7 / 10.5 / 14 / 21 / 28 px) | `--mx-padding-0-5`, `-1`, `-2`, `-3`, `-4`, `-6`, `-8` |
| Gap or margin between boxes | 0.25 / 0.5 / 0.75 / 1 / 1.5 rem (3.5 / 7 / 10.5 / 14 / 21 px) | `--mx-gap-1`, `-2`, `-3`, `-4`, `-6` |

- A `padding*` declaration reads the padding ladder; `gap`, `margin*` and an offset between boxes (`inset-*`) read the gap ladder.
- Vertical rhythm: title to description on the smallest gap step (0.25 rem), description to action on 0.5 rem, action to content on 1 rem, content to footnote on 0.5 rem, section to section on 1.5 rem.
- Adjacent icon buttons sit on the 0.5 rem gap.
- Table cells: block padding 0.5 rem, inline padding 1 rem.

## Control heights

`--mx-control-height` is 2.25 rem (31.5 px), `--mx-control-height-sm` 2 rem (28 px). Text fields and select triggers share one height, `--mx-field-height` 2.5 rem (35 px), and one border, `--mx-field-border`, so fields in one row line up in height, border and baseline (`tests/look.spec.ts` measures them). Action buttons are pills at the control height. Below 1024 px, and on a coarse pointer at any width, `tokens.css` raises all three to at least 44 px, so every hit target is (see the [accessibility floor](ux-contract.md#accessibility-floor)); elsewhere no target is below 24 px. A switch is a filled track with a round thumb and no outline: off, the track is a grey with 3:1 against the page. Astryx's element sizes are pixel values, so the control height is a product token: Button and IconButton take it as their minimum height, Field and Select take the field height (a long label wraps and the control grows, it never clips), and pill tabs take the small height.

## Radius

`--mx-radius-xs`, `-sm`, `-md`, `-lg`, `-xl` are 0.125 / 0.25 / 0.375 / 0.5 / 0.75 rem, plus `--mx-radius-pill` (Astryx `--radius-full`). Text fields, select triggers and cards use 0.5 rem (`lg`), dialogs and menus 0.75 rem (`xl`). A nested radius equals the outer radius minus the inset.

## Elevation

- Depth comes from the surface tier first (layout < container < elevated), then from two shadows: `--mx-shadow-resting` and `--mx-shadow-raised` (Astryx `--shadow-low` and `--shadow-med`, set by the theme).
- A page section has no box. `Card` remains for a group that has to stand apart from its surroundings (the gallery, a dialog's inset group): the container surface, a secondary-border hairline and no shadow.
- The Chat composer floats over the canvas with one soft shadow of its own (`--mx-shadow-composer`).
- Anything floating over content (menus, popovers, dialogs, toasts, a floating action) is opaque and takes the raised shadow.
- Nothing rises or scales on hover. A hovered card shows an accent outline: the accent mixed 55% into the border color.

| Shadow | Light | Dark |
|---|---|---|
| Resting | `0 1px 2px 0 rgba(0,0,0,0.03), 0 1px 6px -1px rgba(0,0,0,0.02), 0 2px 4px 0 rgba(0,0,0,0.02)` | the same with alphas 0.15 / 0.1 / 0.1 |
| Raised | `0 6px 16px 0 rgba(0,0,0,0.08), 0 3px 6px -4px rgba(0,0,0,0.12), 0 9px 28px 8px rgba(0,0,0,0.05)` | the same with alphas 0.2 / 0.24 / 0.15 |

The geometry is the same in both schemes, so each layer's color is one `light-dark()` pair.

## Motion

- Durations are `--mx-motion-fast` 100 ms and `--mx-motion-mid` 200 ms, replacing 120 / 160 / 180 ms. `--mx-motion-theme` (250 ms ease-in-out) is reserved for a cross-fade on a theme switch; no rule reads it yet, because the theme specs read computed colors in the frame after a switch.
- `--mx-motion-rise` (10 px) is reserved for loaded content that fades in while rising; no rule reads it yet. Every layout case runs axe on the first frame and the performance specs time the first paint of a route, so the fade lands together with assertion helpers that wait for it.
- Decorative animations run a finite number of times: the pulse on a lifecycle badge that is changing runs six times and stops. An indeterminate progress bar is not decoration: it reports a running task, so its slide repeats for as long as the task runs.
- Every animation has a reduced-motion path: `prefers-reduced-motion` and the in-app `data-reduce-motion` both set the durations to 1 ms and the rise to 0, and stop transitions and animations globally (`components.css`).
- Scroll containers use `scrollbar-gutter: stable`.

## Focus

A focus ring in the accent color (`--mx-focus-ring`, a 2 px ring of `--mx-color-accent`) on every control except text fields, which show a border-color change to the accent instead of a ring (#3526 decision 8, WCAG 2.4.7). `components.css` splits the two by input type: text-entry inputs and textareas change their border, and buttons, links, tabs, selects, checkboxes, radios, range and file inputs and disclosure summaries draw the ring. Controls inside the status bar draw the ring inset, so the bar's edge does not clip it.

## Icons

- Lucide outline only (`lucide-react`, the family Astryx draws its own glyphs with): never filled, never hand-drawn, never a text glyph or emoji.
- Stroke `--mx-icon-stroke`, 1.5 px, non-scaling: `components.css` sets it on every lucide `svg` with `vector-effect: non-scaling-stroke`, so the line is 1.5 CSS px at any glyph size and Astryx's own glyphs draw the same. Sizes 12 / 14 / 16 / 18 / 20 px.
- One horizontal ellipsis for every overflow menu, a square for Stop, a trash can for Delete.
- Every icon-only control has an accessible name and a tooltip.
- An empty state shows one 40 px icon, at rest: no tile behind it and no motion.

## Screen kinds

- **List page**: the title with its actions, then one search field with filter chips that carry counts, then rows separated by hairlines, in a column of at most 900 px (`--mx-width-list`). The count and total size stand under the list, beside the pager, which appears only when there is more than one page. On a wide, tall window the title and the filters stay in place while the rows scroll.
- **Dashboard**: the title with its actions over a scrolling body of at most 1400 px (`--mx-width-dashboard`).
- **Workspace**: the page fills the content area and never scrolls; its one content column scrolls on its own over a composer that stays in place, both at most 58 rem wide (`--mx-width-chat`) and centered. What the workspace switches between (the conversations) is in the sidebar.

## Shell

| Region | Size | Notes |
|---|---|---|
| Spectrum band | 3 px (`--mx-shell-band-height`) | Along the window's top edge, above everything. |
| Sidebar | 240 px (`--mx-shell-sidebar-width`) | The full height of the window. Wider when the text is larger, up to about a quarter of the window. Collapses to a 64 px icon rail (`--mx-shell-rail-width`). |
| Header | 64 px (`--mx-shell-header-height`) | Beside the sidebar. The shell's own actions in one floating pill at the top right; Chat also puts the conversation's title and tools here. |
| Status bar | 32 px (`--mx-shell-status-height`) | Fixed along the bottom edge, beside the sidebar. 44 px below 1024 px (the same token). |

- Each size includes the one-pixel hairline (border secondary) between the region and the content.
- The shell fills the viewport and the main landmark is the one region that scrolls. The header and the side navigation sit above and beside it and the status bar is fixed below it, so content never passes under the chrome: a control scrolled to by focus or by a link is never covered, and no content control ever sits beneath a header or status-bar control.
- The header and the status bar are minimum heights: at 200% text or below 320 px their content wraps and the bar grows; it never clips.
- The route's title and actions stand at the top of the content column, apart from the shell's actions. Chat, a workspace with no page top of its own, puts them in the header (`placement="shell"`). When title and actions are wider than their row, all of the route's actions fold into one overflow menu behind a horizontal ellipsis ("More actions"), and they return once the row is as wide as they need.
- A route's actions are buttons. A selector that scopes the route (the model picker of Activity, of Chat and of Settings) lives in the content column, so it is directly reachable at every width and never behind the overflow menu.
- Below 1024 px (the compact layout): the sidebar is the mobile navigation sheet, header controls are 44 px targets, and the status bar shows one item, 44 px tall so that it meets the hit-target floor: the reachability with its recovery action while the server is not live, otherwise the running models with the reachability beside them, as words or, where there is no room, as its dot.
- Page widths are 900 px for lists and settings and 1400 px for dashboards. A content column has no max-width cap unless the rule carries a `width-cap:` comment saying why.
- The glass toolbar is gone. Header, sidebar and status bar are chrome. In the `glass` family they are `.material-glass` (translucent, with the intensity, transparency and contrast switches of [Themes](#themes)); in the `mlxcel` family the sidebar and the status bar sit on the opaque container surface, whatever the material preference, and the header is part of the canvas.

How the shell is built is under [Shell and localization](#shell-and-localization).

## Dialogs

Dialogs replace the side drawers and the inspector column of the earlier grammar; neither exists any more. The primitive is `Dialog` (`design-system/dialog.tsx`), and every detail view and secondary flow opens in it.

| Size | Width |
|---|---|
| `small` | 28 rem (392 px); confirmations |
| `medium` (default) | 40 rem (560 px) |
| `large` | 60 rem (840 px) |
| `fullscreen` | the viewport less a 1 rem margin on every side |

- Every size is capped at the viewport less 2 rem. The maximum height is `min(88vh, 100% - 2rem)`, the radius 0.75 rem, the surface the elevated tier with the raised shadow, and there is no hairline between header, body and footer.
- Pill tabs (`tabs`, from `useTabStrip`) sit between the title and the body; the body is then the active tab's panel.
- The body and the footer are slots that own their padding. Only the body scrolls (`scrollbar-gutter: stable`); the title, the tabs and the footer stay in place.
- Focus moves into the dialog when it opens, stays inside it, and returns to the opener when it closes: to the opener while it is still usable, else to the route's title. While another dialog is open (a confirmation, the navigation sheet), focus stays with it.
- A body that scrolls is a keyboard stop of its own (and, without tabs, a region named by the title), so it can be scrolled when nothing inside it takes focus; a body that fits is neither.
- A confirmation is `ConfirmDialog`, a small dialog with its two actions in the footer.

## Buttons

- Buttons are pills at the control height. Secondary is always the neutral grey pill (`--mx-material-control-bg`) with no edge of its own. The accent fill marks at most one action per view. Nothing rises or scales on hover; a hovered button changes its fill.
- A view shows its primary action once; while a list is empty the empty state owns it.
- A button reports the action it started in its own icon slot (`feedback`, from `useButtonFeedback`): a spinner while the action is pending, then a check or a cross for 1.6 s, then the button at rest again. The glyph is decorative; the outcome is announced once through a polite status beside the button.
- Destructive actions confirm first, through the one shared hook `useConfirm`: it opens a small confirmation and resolves true or false.
- Destructive and stop actions use one fixed table of words, and the icons named under [Icons](#icons) (a square for Stop, a trash can for Delete):

| Action | English | Korean |
|---|---|---|
| Stop | Stop | 중지 |
| Delete | Delete | 삭제 |
| Remove | Remove | 제거 |
| Disconnect | Disconnect | 연결 해제 |
| Cancel | Cancel | 취소 |

## Figures

A figure is a large light numeral with a small unit (`StatCard` with `unit`), on the page without a box. A screen shows either one row of them (`StatCardRow`) or one stat summary line (`StatSummary`: counts on one line, separated by a middle dot), never both. When one cause leaves every figure of a row empty (metrics off, model not running), one notice replaces the row. A count is a count badge (`CountBadge`), and badges are for counts only: the pill sits inline beside the label it counts, or at the corner of the control it belongs to, caps at 99+, and carries an accessible name that says what it counts.

A point in time is a `Timestamp`. In a list it is relative ("5 minutes ago", "just now" inside a minute) with the exact time as its title; elsewhere it is exact (the date and the time, in the appearance locale). The caller passes the instant the list is rendered against, so nothing starts a timer.

## Notices

Notice banners (`NoticeBanner`) come in info, warning and success; errors are inline error banners (`ErrorBanner`, and the error block of a route's `PageHeader`). Toasts stack at the bottom right above the status bar, 360 px wide, at most three at a time; older ones wait their turn. Progress for a long operation is one notification entry plus one status-bar item, never a floating card: `notify` posts an entry and, called again with the same key, updates it in place. A model that is starting is the first user of that rule: its status-bar item reads "Preparing", and one entry says it is being prepared, then that it is running (closing itself after six seconds) or that it did not start (kept until dismissed, with the way to Models).

## Copy

The UI says Run / Stop / Preparing (not Load / Unload), "Running model", "Conversation" (not "chat" or "session") and "run profile" (실행 프로필). Tokens per second is the only raw number shown outside a details disclosure. The HTTP API, CLI flags, stored preference keys and `data-testid` values keep their names.

## Tokens

Colors are Astryx tokens, set per family by the product's Astryx themes (see [Themes](#themes)), so the product stylesheets and the Astryx and ui-common components read the same values. Pages use the Astryx names where a role exists: `--color-background-body` (layout), `--color-background-surface` and `--color-background-card` (container), `--color-background-popover` (elevated), `--color-background-muted` (fill secondary), `--color-text-primary`, `--color-text-secondary`, `--color-border`, `--color-text-accent` (accent as text), `--color-accent` with `--color-on-accent` (the solid fill under a label and its label), `--focus-outline-color` (the accent), `--color-overlay-hover` (hover tint), `--color-accent-muted` (selection), and `--color-info`, `--color-success`, `--color-warning`, `--color-error` with their `-muted` backgrounds, `--color-text-*` text forms and `--color-on-*` labels. Status text reads the `--color-text-*` form, never the fill: in the dark scheme the error fill is 4.36:1 on the container while the error text is 5.90:1.

Everything the product defines itself is named `--mx-*`:

| Group | Tokens | Where |
|---|---|---|
| Palette roles without an Astryx token | `--mx-color-text-tertiary`, `--mx-color-border-secondary`, `--mx-color-accent` | theme-local tokens of each built family (`palette.ts`) |
| Spacing, control and field height, switch, shell geometry, column widths, display type, radius, shadows, motion, icon stroke, focus ring | `--mx-padding-*`, `--mx-gap-*`, `--mx-control-height`, `--mx-control-height-sm`, `--mx-field-height`, `--mx-field-border`, `--mx-tab-selected-bg`, `--mx-switch-*`, `--mx-shell-sidebar-width`, `--mx-shell-rail-width`, `--mx-shell-header-height`, `--mx-shell-status-height`, `--mx-shell-band-height`, `--mx-width-*`, `--mx-font-size-display`, `--mx-font-size-figure`, `--mx-font-weight-display`, `--mx-radius-*`, `--mx-shadow-resting`, `--mx-shadow-raised`, `--mx-motion-fast`, `--mx-motion-mid`, `--mx-motion-theme`, `--mx-motion-rise`, `--mx-icon-stroke`, `--mx-focus-ring` | `tokens.css` |
| Glass intensity inputs | `--mx-material-glass-alpha`, `--mx-material-glass-blur`, `--mx-material-glass-saturation` | `glass-intensity.css` |
| Materials, shadows, spectrum, canvas light, button fills and the progress fill per family | `--mx-material-glass-bg`, `--mx-material-content-bg`, `--mx-material-control-bg`, `--mx-shadow-chrome`, `--mx-shadow-card`, `--mx-shadow-composer`, `--mx-spectrum*`, `--mx-canvas-light`, `--mx-button-*`, `--mx-glass-*`, `--mx-progress-fill` | `themes/mlxcel.css`, `themes/glass.css` |

Hard-coded hex values and literal font sizes stay out of page stylesheets; `check:tokens` enforces that and that every token read resolves ([Enforcement](#enforcement)). `src/design-system/theme-stylesheets.test.ts` also fails when a stylesheet declares a custom property that is neither `--mx-*` nor an Astryx token it overrides.

`data-theme`, `data-astryx-theme`, `data-theme-family`, `data-color-scheme`, `data-material`, `data-high-contrast`, `data-reduce-transparency`, `data-reduce-motion`, `data-backdrop-filter` and `data-glass-intensity` are the only supported appearance switches. The 0-100 glass intensity preference is represented by discrete CSS rules, not inline styles, so the CSP can continue to reject unsafe inline styles. High contrast is `system` by default, can be explicitly `on` or `off`, and overrides decorative transparency when enabled by either the browser preference or the explicit setting. The overrides are written with more specificity than the family rules, and the blur and saturation resets sit after the intensity steps, so an opaque material, reduced transparency, a browser without `backdrop-filter` or raised contrast wins over any intensity and any theme. High contrast also overrides two Astryx tokens (`--color-border`, `--color-overlay-hover`); the root Astryx `<Theme>` wrapper re-declares the theme's tokens, so it inherits those two from `<html>` instead.

Forced colors (`forced-colors: active`) replace every tint and shadow with the system's palette, so what they say is said another way: the selected tab and the current sidebar row take the system's selection colors, a progress bar shows its track, and focus is an outline.

## Palette

The `mlxcel` family (`themes/mlxcel.theme.ts`):

| Role | Light | Dark | Astryx token |
|---|---|---|---|
| Accent (borders, focus ring, fills without text) | `#8b5cf6` | `#a78bfa` | `--focus-outline-color`, `--mx-color-accent` |
| Solid accent under a label | `#7c3aed` | `#a78bfa` | `--color-accent` |
| Label on the solid accent | `#ffffff` | `#141414` | `--color-on-accent` |
| Accent as text | `#7c3aed` | `#a78bfa` | `--color-text-accent` |
| Text primary | `#141414` | `#ffffff` | `--color-text-primary` |
| Text secondary | `#595959` | `#b3b3b3` | `--color-text-secondary` |
| Text tertiary (the lowest step) | `#737373` | `#8c8c8c` | `--mx-color-text-tertiary` |
| Background layout (body) | `#fbfbfd` | `#0d0b16` | `--color-background-body` |
| Background container (surface) | `#ffffff` | `#15121f` | `--color-background-surface` |
| Background elevated | `#ffffff` | `#1c1829` | `--color-background-popover` |
| Border | `#dcdce4` | `#3a3352` | `--color-border` |
| Border secondary | `#ebebf0` | `#29233b` | `--mx-color-border-secondary` |
| Fill secondary | `#f2f2f6` | `#231d33` | `--color-background-muted` |
| Info | `#0066cc` | `#009bdd` | `--color-info`, `--color-text-info` |
| Success | `#007a63` | `#03a487` | `--color-success`, `--color-text-success` |
| Warning | `#9a5d00` | `#d89614` | `--color-warning`, `--color-text-warning` |
| Error | `#c82333` | `#dc4446` | `--color-error` |
| Error as text | `#c82333` | `#e46d6f` | `--color-text-error` |

The muted status backgrounds, the hover and selection tints, the label on a solid status fill and the scrim are set in the same file. The solid danger button is `#c82333` in both schemes.

Contrast, measured with the WCAG 2.2 relative-luminance formula (composited over the container where a value is translucent):

- Every text role reaches 4.5:1 on all three background tiers in both families and both schemes; the tightest is light tertiary text on the layout, 4.59:1. Light accent text is 5.51:1 on the layout, dark error text 5.54:1 on the elevated tier. Each status color as text reaches 4.5:1 on its own muted background (lowest: light success, 4.69:1).
- `#8b5cf6` is 4.23:1 under white and 4.35:1 under `#141414`, so no label sits on it: it is for borders, the focus ring and fills without text (4.10:1 against the layout, above the 3:1 non-text floor). Solid fills under a label use `#7c3aed` (5.70:1 under white) in the light scheme; in the dark scheme `#a78bfa` takes a `#141414` label (6.77:1).
- The dark error fill takes a `#0d0b16` label (4.61:1), not white (4.24:1).
- Tertiary text stays on the three background tiers: on fill secondary it is 4.25:1 in the light scheme.
- Status meaning is never carried by color alone: a status also has its label or icon.

The `glass` family (`themes/glass.theme.ts`) fills the same roles with its own values and passes the same checks.

## Themes

Each product family is an Astryx theme over the pre-built neutral theme that ui-common 0.3 wraps, pre-built with `astryx theme build` so nothing injects a `<style>` element at runtime (the served CSP is `style-src 'self'`; see [ui-common](ui-common.md#stylesheets-and-theme-authority)):

| Family | Settings label | Astryx theme (`data-astryx-theme`) | Source | Notes |
|---|---|---|---|---|
| `mlxcel` (default) | Standard / 표준 | `mlxcel` | `themes/mlxcel.theme.ts` | The palette above, on opaque surfaces. |
| `glass` | Glass / 글래스 | `mlxcel-glass` | `themes/glass.theme.ts` | Translucent chrome and overlays with a top light reflection, tinted controls and highlighted button fills; content surfaces stay near-opaque. |

`themes/palette.ts` maps a family's palette onto Astryx's roles (`--color-background-*`, `--color-text-*`, `--color-icon-*`, `--color-border*`, `--color-accent*`, `--focus-outline-color`, `--color-overlay*`, the status colors with their `-muted`, text and `on-` forms, and the neutral theme's own status fills), with `[light, dark]` pairs that the build turns into `light-dark()`, and the palette roles Astryx has no token for as theme-local `--mx-color-*` tokens. It also sets the font stacks (the bundled families, their metric-matched fallbacks, then the system fonts), the type scale and the two shadows, which both families share. The sources are plain configs extending the built `neutralTheme` (the CLI resolves them; its icon resolver only recognizes Astryx core's own `defineTheme` import, which the WebUI does not import). `pnpm --dir webui run build:themes` writes `themes/built/mlxcel.{css,js,d.ts}` and `themes/built/mlxcel-glass.{css,js,d.ts}`; `pnpm --dir webui run check:themes` (the `webui-bundle` CI job and `make verify-webui-frontend`) fails when they differ from a fresh build. Theme names are unique: `ASTRYX_THEME_NAMES` in `src/design-system/theme.ts` names them, and `theme.test.ts` checks the built modules carry those names and `__built`.

`src/main.tsx` imports exactly one theme stylesheet, `design-system/themes/index.css`, directly after the ui-common entry, and no component imports a theme file. It imports both built stylesheets, unlayered (they sit in Astryx's own `reset` and `astryx-theme` layers, scoped by `[data-astryx-theme="<name>"]`), so switching family changes one attribute and loads nothing; then `themes/mlxcel.css` and `themes/glass.css` in `@layer components`, which hold the product-only tokens with no Astryx role. `mlxcel.css` is the base on `:root` and `glass.css` overrides it under `[data-theme-family="glass"]`. Colors there use `light-dark()`; only a value whose geometry differs between schemes (the glass card shadow) is keyed on `data-theme="dark"`.

The document root carries three theme attributes, and all of them agree with what the root Astryx `<Theme>` writes, so nothing rewrites another's value:

- `data-theme` is the resolved scheme, `light` or `dark`: Astryx's own attribute, from which its theme CSS sets `color-scheme` (which `light-dark()` follows). It never holds `system`.
- `data-astryx-theme` is the family's Astryx theme name, which scopes the built theme CSS.
- `data-theme-family` is the product family, for the product-only rules.

The stored preference is kept apart from the applied values. `mlxcel.webui.appearance` stores `themeFamily` and `colorScheme` (`system`, `light` or `dark`). `src/design-system/theme.ts` resolves `system` against the host scheme, and `applyAppearance` writes `data-theme`, `data-astryx-theme`, `data-theme-family` and the raw preference to `data-color-scheme`. `App` renders `<Theme>` with the family's built theme and the resolved scheme, so its root sync writes the same `data-theme` and `data-astryx-theme`. A `system` preference follows host changes live. Appearance saved before the family existed carried the scheme in a flat `theme` field and is still read as the color scheme.

The theme is applied before the first paint. `webui/public/theme-bootstrap.js` is a classic, render-blocking script in the `<head>` of `webui/index.html`; it reads the same storage key, resolves the scheme and writes the four theme attributes before the stylesheet paints or the app module runs, so a cold load never shows the wrong theme. It is an external file because the served CSP is `script-src 'self'`. `scripts/webui/build_bundle.py` refuses a bundle whose `index.html` lacks it, loads it after the app module or carries any inline script, and `src/design-system/theme-bootstrap.test.ts` runs the file against `applyAppearance` over stored-value and host-scheme combinations so the two cannot drift. It is the one script in the bundle without a content hash and revalidates like `index.html`.

The glass family reads only the existing switches and the shared tokens; its translucency stays on chrome and overlays. Glass intensity sizes the chrome blur, saturation and translucency. Buttons get a tinted translucent fill, a translucent edge and a tinted shadow but no backdrop blur of their own, because they sit on transcript, table and form surfaces, which stay stable, and a blur layer per button would be repainted on every streamed token. `data-material="opaque"`, reduced transparency (setting or `prefers-reduced-transparency`), `data-backdrop-filter="unsupported"` and raised contrast (setting or `prefers-contrast: more`) turn every glass surface opaque and drop the button highlight, at any intensity. Reduced motion (setting or `prefers-reduced-motion`) drops the press transform in every family. The glass tokens live in this repository rather than in `@lablup/ui-common`: they are this product's materials, and proposing a glass family to the package is a separate decision for that package. Values in the palette, the shared tokens and the glass family that derive from another project are attributed in [NOTICE](../../NOTICE).

The product's own `.material-glass` chrome writes `-webkit-backdrop-filter` before `backdrop-filter`, because Lightning CSS, which minifies the bundle, keeps only the prefixed form when it follows the standard one, and Chromium and Firefox ignore that form; `theme-stylesheets.test.ts` keeps the order.

`pnpm --dir webui run check:theme-selectors` (`webui/scripts/check-theme-selectors.mjs`, run by the `webui-bundle` CI job and `make verify-webui-frontend`) is the gate that keeps this from rotting. It evaluates every `data-theme`, `data-astryx-theme` and `data-theme-family` attribute selector in `webui/src`, `webui/public`, `webui/tests` and `index.html` against the values `theme.ts` exports (the schemes, the Astryx theme names, the families), whatever the operator, and fails on one that matches none, since such a rule compiles, renders and silently never applies; the pre-Astryx `<family>-<scheme>` ids are the likeliest slip. It also rejects `data-color-scheme` selectors (the raw preference), `@media (prefers-color-scheme)` in stylesheets and `prefers-color-scheme` queries in app code outside the resolver and the bootstrap (the host OS, not the applied theme), literal values compared with or written to `data-theme` or `data-astryx-theme` that the app cannot write, theme stylesheet imports outside the single entry, and a family whose Astryx theme has no built stylesheet under `themes/`. A genuine host-OS concern keeps its query only with a written `theme-selector-allow: <reason>` on the same or the preceding line.

## Enforcement

Two gates keep the grammar from drifting, both in `make verify-webui-frontend` and the `webui-bundle` CI job, and both with self-tests in `pnpm --dir webui run unit` that plant each violation.

`pnpm --dir webui run check:tokens` (`webui/scripts/check-tokens.mjs`) fails on:

- a `var(--x)` read, in product CSS or a TypeScript string, that some family (`mlxcel`, `glass`) or scheme (`light`, `dark`) leaves undefined. Definitions come from what the app loads: the `@import` chain of `ui-common-entry.css` (the ui-common and Astryx package CSS), `themes/index.css` (the built themes, scoped by `@scope ([data-astryx-theme])`) and `app.css`. A declaration covers the cells its `data-theme-family`, `data-astryx-theme` and `data-theme` selectors allow, and a read needs the cells of its own rule, so a glass-only token may be read inside a glass-only rule. A fallback counts when it resolves itself. Other conditions (`@media`, classes, `data-glass-intensity`, `data-high-contrast`) are not dimensions of the check;
- a padding-ladder token in a `gap`, `margin*` or `inset*` declaration, or a gap token in `padding*` ([Spacing](#spacing));
- a raw hex color in product CSS, except in a custom property of the definition layer (`themes/mlxcel.css`, `themes/glass.css`), and a literal `font-size` (a length, a percentage or a size keyword) anywhere in product CSS.

The only escape is a `design-token-allow: <reason>` comment on the same line, or alone on the line before; a marker without a reason is itself a violation. Today three carry one: the root font size in `tokens.css`, the test-only 200% text-scale root beside it, and Chat's inline code, which is sized in `em` so it follows the text around it.

`pnpm --dir webui run lint` carries two design-grammar rules (`webui/scripts/eslint-design-grammar.mjs`): feature modules (`src/features/**`, `src/gallery.tsx`) never import `@lablup/ui-common` in any form, and no file outside `src/design-system/` renders a raw `<button>`, `<select>`, `<dialog>` or checkbox `<input>`, written as JSX or as a `createElement` call (test files are exempt, since they render raw elements as fixtures). An exception is an `eslint-disable-next-line <rule> -- <reason>` comment, and a third rule rejects one without a reason, including a disable that names no rule (it silences these rules too); the one in the tree is the hidden submit control of the Add model form.

## Components

Controls are built on the pinned `@lablup/ui-common@0.3.2` (Astryx 0.7.26) through the adapter seam; the product keeps its own tokens, theme families, the native modal Dialog and the components with no package equivalent. [ui-common.md](ui-common.md) is the contract for that dependency: the version pins, the import rules, the component to adapter matrix, the remaining bridges, the CSP boundary and the bundle budget.

`webui/src/design-system/primitives.tsx` exports the canonical controls, by kind:

| Kind | Exports |
|---|---|
| Actions | `Button`, `IconButton`, `ActionButton` with `actionVerb` and `ACTION_VERBS` (the [fixed verb table](#buttons)), `useButtonFeedback`, `useConfirm` |
| Fields | `Field`, `SecretField`, `TextAreaField`, `Toggle` (a switch), `SliderField`, `FileField`, `Select`, `FilterChips` (a named group of `aria-pressed` pills, one per value, each with its count) |
| Dialogs and overlays | `Dialog` (sizes, `tabs`, `footer`), `ConfirmDialog`, `useTabStrip`, `Tooltip`, `ActionMenu` (an icon-only trigger over a short action menu: Chat's message and composer menus and a list row's actions besides its pill, with optional icons, destructive items and per-item test ids; an empty menu renders nothing) |
| Notices | `NoticeBanner`, `ErrorBanner`, `notify` and `dismissNotice` (the toast stack), `LoadingStatus` |
| Data display | `DataTable`, `List`, `ListRow` (the sidebar's conversation rows, the Settings drill rows and search results), `Disclosure`, `Metadata`, `Markdown`, `Link`, `StatCard`, `StatCardRow`, `StatSummary`, `CountBadge`, `Badge`, `StatusBadge`, `ProgressBar`, `Timestamp` |
| Layout | `PageHeader`, `PageLayout`, `Card`, `Tabs`, `SmoothHeight`, `EmptyState` |
| Connection | `AuthGate`, `LoginView`, `SchemaMismatchView` |

The shell has its own seam (`common-app-shell.tsx`, see [Shell and localization](#shell-and-localization)). The [ui-common matrix](ui-common.md#component-to-adapter-matrix) names the shared component behind each adapter and the bridges each one needs.

Native `<dialog>` through `Dialog` is the single modal-dialog primitive ([the decision and its evidence](ui-common.md#dialog-decision)). The compact navigation sheet is AppShell's MobileNav, also a native modal dialog; its content mounts on the first open and stays mounted, hidden, after it closes. Both keep a focus trap, Escape close through Astryx's layer stack and focus restoration to the opener. LoginView is controlled by callbacks, keeps submitted tokens in component memory only and clears the field on submit, logout and unmount. The form and password field request `autocomplete="off"` as a browser hint; this does not guarantee that browsers or password-manager extensions will decline to save a credential. SchemaMismatchView exposes an explicit recovery callback. Do not add page-specific focus traps, alternate dialog implementations, a second confirmation flow or second auth caches.

Icons come from one family. `webui/src/design-system/icons.tsx` keeps the product's `Icon` component and `IconName` union and maps each name to a named lucide-react import (`models` Boxes, `chat` MessageSquare, `activity` Activity, `settings` Settings, `gallery` SwatchBook, `command` Command, `help` CircleQuestionMark, `menu` Menu, `close` X, `search` Search, `warning` TriangleAlert, `key` KeyRound, `schema` FileCode, `list` List, `attach` Paperclip, `copy` Copy, `edit` Pencil, `retry` RefreshCw, `trash` Trash, `info` Info, `details` ChartNoAxesColumn, `more` Ellipsis, `stop` Square, `check` Check, `sidebar` PanelLeft, `forward` ChevronRight, `back` ChevronLeft, `add` Plus, `parameters` SlidersHorizontal, `privacy` ShieldCheck, `compose` SquarePen, `run` Play, `send` CornerDownLeft, `expand` ChevronDown), drawn in `currentColor` at the [contract stroke](#icons). `Icon` is decorative (`aria-hidden`; the control around it carries the name), and `primitives.tsx` re-exports it for feature rows that draw a glyph inside a control of their own (the Settings drill rows' chevron) and keeps the `ds-icon` class that sizes it to 18 px; `glyph(name)` hands the same component to slots that take an icon component, such as `SideNavItem`, so the sidebar, the buttons and the empty states draw from this one map. `lucide-react` is a direct dependency pinned to the exact version `@lablup/ui-common` resolves, so the bundle holds one copy (`icons.test.tsx` checks the lockfile). Features never import lucide-react themselves; a new glyph is a new `IconName`.

All controls expose visible focus, disabled and busy states, minimum 24 px targets (44 px below 1024 px), and non-color-only state text. Long English and CJK labels use `.truncate` with a `title` or another accessible full label. Progress uses explicit indeterminate semantics when total bytes are unknown rather than fabricated percentages. Lifecycle badges cover `unloaded`, `loading`, `ready`, `draining`, `unloading` and `failed` without implying a model is ready in placeholder screens.

## Shell and localization

`AppShell` (`webui/src/design-system/shell.tsx`) defines the header, the primary navigation, the content column (the shared PageLayout) and the status bar. The first three are composed on ui-common's `AppShell` through the `common-app-shell.tsx` seam: AppShell owns the skip link ("Skip to content" / "본문으로 건너뛰기" from the Astryx catalog, the first focus stop, moving focus to the main landmark), the banner landmark around the header, the `role="main"` content landmark, the header and side navigation, and the compact navigation sheet. AppShell fills the viewport (`height="fill"`), so its main landmark is the one region that scrolls, and AppShell makes it a keyboard stop while its content overflows. The status bar (`status-bar.tsx`) is a `<footer>` fixed along the bottom edge, outside AppShell; the product stylesheet takes its height off AppShell's height, so nothing sits under the bar. App hands the shell plain data (`loadedModels` as `ShellLoadedModel` records, a `throughput`, a `reachability` and a `connection` summary) plus callbacks, so the shell imports neither the provider nor the catalog and starts no timer.

**Header.** The header sits in AppShell's `topNav` slot as the product's own row: the compact menu toggle, the page slot (empty except on Chat), then the shell's own actions (command palette, help, session) in one floating pill. It is not a ui-common `TopNav`, which renders a navigation landmark. Every route renders exactly one `PageHeader` as the first child of the shell's PageLayout; it renders the route's title (its one h1), its actions and its stale or action error at the top of the content column. With `placement="shell"`, which only Chat uses, title and actions go into the header's page slot through `PageHeaderSlotContext` (a React portal). The h1 is always the route's dialog focus fallback (`tabIndex=-1` and `data-dialog-focus-fallback`), so each route has exactly one fallback and `restoreModalFocus` lands on a named heading when a dialog closes after its opener is gone. A screen rendered without a shell (as its unit tests do) renders the same bar in place. Routes do not hand-roll headings, eyebrow lines or heading button rows. `HeaderActions` (`shell-header.tsx`) keeps a route's actions in one element whether they fit or not, so a control inside keeps its state: when the row's content is wider than the row, that element becomes the panel of the one overflow menu ("More actions", a horizontal ellipsis with `aria-expanded`), and it returns to the row once the row is as wide as the content was. Escape closes the menu and returns focus to its trigger; a press outside or focus leaving closes it, except into a dialog an action opened, so that dialog can return focus to its opener.

**Sidebar.** Primary navigation is a ui-common `SideNav` named "Primary navigation" with the product mark (a link home named by the application title) in its header, one `SideNavItem` link per route (`aria-current="page"` on the current one). It contains Chat with New conversation and the conversations under it, then Models, Activity and Settings. The conversations are a named list (`features/chat/conversation-nav.tsx`, handed in as plain content) that scrolls on its own; the current row carries the accent tint, accent text and the spectrum bar. Its `collapsible` option is used in its controlled form: SideNav renders the toggle ("Collapse sidebar" / "Expand sidebar") and the 64 px icon rail, in which each route keeps its name and a tooltip, the mark keeps its name for assistive technology and the conversations are hidden. The collapse state is `sidebarCollapsed` in the appearance preferences (`mlxcel.webui.appearance`); appearance stored before the field existed reads as expanded, and the pre-paint bootstrap does not read it, because the first React render applies it. The route content sits in an unnamed `<section>`. The component gallery is a direct `#gallery` artifact route only; it is in neither the navigation nor the command palette. The server's identity is not in the sidebar: the status bar's reachability item opens the Connection dialog (`connection-dialog.tsx`), which lists the localized server mode from `serverModeLabel` ("Multi-model", "Multi-model, no models", "Single model", or the generic "Server" for a mode the bundle does not know), the version, the phase, the model and operation counts, the server instance id and the event sequence.

**Status bar.** It has three items, from the sources Activity reads and no endpoint of its own:

| Item | Source | What it shows |
|---|---|---|
| Running models | `loadedModels(snapshot)` in `webui/src/provider-surfaces.tsx`: catalog entries in `ready`, `loading`, `draining` or `unloading`, ready first, then by display name | A count, up to `STATUS_BAR_MODEL_LIMIT` (3) one-line items with the truncated name and an inline lifecycle status (its dot and label, no pill), and a "+n" item that opens the command palette. A model that is starting reads "Preparing". With none it says "No running model" and offers Open Models. |
| Tokens per second | `shellThroughput(locale, snapshot)` over `runtimeObservation(snapshot)` in `webui/src/state/runtime.ts`: the runtime samples of the observed model, which Activity's rate card reads too | The rate of the most recent interval in which that model finished decoding (see below), accented while a slot is decoding; "tokens/s not yet measured" before one exists. |
| Reachability | `shellReachability(locale, snapshot, recover)`: the connection phase and the session | A dot and "Server reachable", which opens the Connection dialog, or what is wrong and the one action that recovers from it. |

The bar and Activity share one runtime source, `webui/src/state/runtime.ts`, and the synchronizer polls one runtime per tick for it. Its observed model (`observedModelId`) is the browser's selection when there is one, otherwise the first running model in the bar's own order (ready first, then by display name). Observing never selects: a fresh session keeps its selection empty, Activity's model picker offers the automatic choice as its empty option ("Automatic: {name}"), and Chat and Settings are unaffected. The reducer records samples of the observed model only, and choosing the model that was already observed automatically keeps its samples, so the rate does not start over. `runtimeObservation(snapshot)` derives, once per snapshot, the observed model, whether it runs, its latest runtime, its samples, the rate, whether a slot is decoding and the endpoints that are off; the bar and Activity's stat cards and slot table read that one object and cannot disagree.

The server publishes no instantaneous decode rate (`decode_rate` is always unavailable), so `currentTokensPerSecond` derives the rate from the growth of its cumulative counters between two runtime samples: `decode_tokens_total` over `decode_time_us_total`, and for a single-stream provider `completion_tokens_total` over `generation_time_ms_total`. It is the rate of the last completed request, never a lifetime average, and it is the only raw number in the bar. Its unit is localized ("39.4 tokens/s", "39.4 토큰/초", `formatTokensPerSecond`). When the server runs without the metrics endpoint or the slots endpoint, the rate's place reads "tokens/s unavailable" with a dotted underline, and its tooltip says why on hover and on focus, in the words Activity uses ("Metrics are off. Restart the server with --metrics.", "Slots are off. Restart the server with --slots."). It says the same when the browser selected a model the server is not running, since the bar never overrides the selection. Between choosing a running model and its first sample the rate reads "not yet measured", like any other wait for a rate.

The bar never shows the browser's selection, which stays visible only in the Chat model picker and the Settings target. `AppShell.loadedModels` is `null` when the running models are not known, and the bar then says "Running models unknown": App passes `null` until an authenticated session holds a catalog snapshot, which covers signed out, the window before the first catalog page and the reset after a server restart, so the bar never claims that nothing is running on a server it has not read. A model item selects the model and opens its detail dialog on Models, or opens Models with no dialog if the model has left the catalog; it never runs or stops a model. Opening the model that is already selected dispatches no selection (`modelSelectionFor` in `provider-surfaces.tsx` computes the target). Items take their accessible name from their visible text. On a bar short of room the items share it equally; each stays on one line, its name truncating down to 2rem while the status keeps its dot and whole label, and the full name stays in the item's `title`.

Each async state of the bar is `data-state` on `data-testid="status-bar"`, and every one that is not ready has a recovery action with a test id:

| State | When | Recovery action |
|---|---|---|
| `ready` | the server is reachable and a running model is observed (selected, or chosen automatically) | none needed |
| `partial` | the rate is not available (an endpoint is off, or the selected model is not running) | `status-bar-throughput-reason`: the reason, naming the flag to restart with or the model to open |
| `empty` | no model is running | `status-bar-models-action`: Open Models (omitted on the Models route itself, where the screen is already open and carries its own empty state and load actions) |
| `loading` | the session is starting or the catalog has not arrived | `status-bar-recover`: Retry |
| `stale`, `offline`, `error` | the server stopped answering, or answered with an error | `status-bar-recover`: Retry (Reload on a schema mismatch) |
| `unauthorized` | signed out, or the session key was rejected | `status-bar-recover`: Enter key, which opens the session-key form |

Below 1024 px the bar shows one item, 44 px tall: the reachability item while the server is not live or the running models are unknown, otherwise the running models with the reachability beside them, which opens the Connection dialog. In a bar narrower than 25.7 rem (360 px, sooner with larger text) the reachability is only its dot; the words stay its accessible name. The models scroll sideways inside the bar instead of wrapping, and fade out at the end where more follow, so the bar stays one row however many run. An item reached with Tab is scrolled fully into view, since Chromium leaves an element that is already partly visible where it is.

The command palette (`webui/src/command-palette.tsx`) is ui-common's `CommandPalette`: a search combobox over a grouped listbox (arrow keys and Enter), with footer key hints and a close button, loaded when first opened. It opens with an empty query. Its Commands section lists the four routes and "New conversation", matched on the localized label or the route id, so Korean input finds them too. Its Models section lists the running models while the query is empty, and otherwise the catalog entries whose display name or id contains the query (`paletteModelMatches`: case-insensitive, running first, at most 20). Selecting a model does what a status-bar item does; the palette has no way to run a model.

`globalShortcuts` in `shell.tsx` is the single source for the keyboard help dialog, so the list cannot drift from the handlers: Cmd/Ctrl+K, Cmd/Ctrl+N, Enter or Cmd/Ctrl+Enter, Shift+Enter, Esc, `[`/`]` and `?`. The shell handles Cmd/Ctrl+K (palette), `?` (help) and Cmd/Ctrl+N, which opens Chat and, when Chat is available, raises `requestChat({ kind: 'new' })` in `features/chat/session.ts`, as the sidebar does to open or delete a conversation; Chat consumes a request once on mount or on change and answers it behind its own guards (a running request, an unsent draft). Escape closes the active dialog, the header's overflow menu or the navigation sheet, with focus back on the opener, and `[`/`]` move primary navigation only while the side navigation or the sheet owns focus. Global shortcuts are suppressed inside edit controls, modal dialogs, the open navigation sheet, IME composition and Alt-key chords; the chat composer handles Cmd/Ctrl+Enter and Cmd/Ctrl+N itself outside composition. Below 1024 px (AppShell's `lg` breakpoint, switching to the wide layout at equality) the side navigation is not rendered; the same SideNav renders as ui-common's MobileNav, a sheet from the start edge, opened by AppShell's `MobileNavToggle` in the header ("Open navigation", 44 px), named "Primary navigation", with the product mark beside its close button and the conversations under Chat. It is a native modal dialog: MobileNav focuses its sheet on open (the product mark, then the close button, are the first Tab stops), the page behind it is inert, Escape or a route closes it and focus returns to the toggle. Widening past the breakpoint while it is open unmounts it and moves focus to the current route in the side navigation. No permanent mobile rail is rendered. Below 320 px the layout holds down to 195 CSS px; see the [layout floor](ux-contract.md#visual-and-viewport-contract).

The production shell consumes the shared `WebUiProvider` snapshot and actions directly: LoginView submits through `actions.login`, logout uses `actions.logout`, and connection, catalog/operation freshness, selected model and schema recovery derive from the shared authority. It maintains no second session cache. Initial browsing makes no local API call before explicit login; authenticated route browsing does not load models or call inference endpoints.

Every user-facing string has a typed key in `webui/src/i18n/catalog.ts` and a synchronized entry in `tests/fixtures/webui/strings.json` with English, Korean and a primary test ID; the shell and shared-primitive strings are in `webui/src/design-system/strings.ts`. The strings Astryx and ui-common components render themselves (loading announcements, skip link, navigation, sort, close and tab-strip labels) come from their own catalogs in the same appearance locale, Korean as a lazy chunk; see [ui-common.md](ui-common.md#localization-of-library-strings). Locale-aware formatting helpers live beside the design system for bytes, tokens/s and timestamps.

## Verification

The component gallery is available at `#gallery`: its three tabs show every shared primitive in its states (buttons with feedback and the fixed verbs, fields, filter chips, the four dialog sizes with tabs and a footer, the shared confirmation, notice and error banners, toasts, empty and loading states, lifecycle badges, tables, stat cards, the stat summary, count badges and timestamps), and the browser variants render it in both families and both schemes. `pnpm --dir webui run unit` runs the node:test specs for the activity stream, the activity performance diagnostics, the theme-selector gate, the token check and the design-grammar ESLint rules, then the Vitest suite: the shared client and provider, shell, theme and appearance behavior, the stylesheet token checks, the shared-component adapters (`src/design-system/ui-common-*.test.tsx`, `common-adapters.test.tsx`), the library strings in both locales, and the feature screens. `pnpm --dir webui run browser` runs the Chromium Playwright suite: the gallery and product-shell layout and accessibility variants and provider/mock-API journeys in `browser.spec.ts`, the Activity, Chat, Models and Settings route specs, the look's measurable promises in `look.spec.ts` (fields in a row, late and missing fonts, sending with one running model, no bordered container inside another, and axe on the main screens; `browser:all` runs this spec in Chromium, Firefox and WebKit), the shell layout floor, the shell geometry at 390, 1024 and 1440 px, the sidebar rail, the page actions' overflow menu, the status bar's items, states and recovery actions, the model-start notification and palette search in `shell.spec.ts`, the shared-component specs `ui-common-components.spec.ts` and `ui-common-shell.spec.ts`, and the theme specs in `theme.spec.ts` (pre-mount theme, live host-scheme changes, the Settings controls, the mlxcel palette, the 0.875rem root and the type scale it computes, and the glass intensity, transparency, contrast and motion rules); `MLXCEL_WEBUI_FONT_DIAGNOSTICS=1` adds a font report. The runner prints the counts; they are not restated here. The variants in `webui/tests/browser-fixtures.ts` cover 390/1024/1440 widths, both families in both schemes, tinted/opaque, high contrast and CJK labels. Each layout case runs axe with all violations rejected (color contrast included) and asserts measured geometry: document and key-panel overflow, the menu toggle hidden at and above 1024 px, 44 px compact header targets, data-table column visibility, heading hierarchy across repeated tab remounts, progress/sample row alignment and the CSSOM allowlist for `style` attributes. No pixel baselines are committed. A baseline is specific to one renderer, font set and platform, so keeping one per platform required a hosted capture and a manual visual review on every font, Chromium or UI change, and it bought no assertion that the geometry checks do not already make. A failing case still writes its actual page image and a trace into `webui/test-results/`, which is git-ignored and uploaded as a CI artifact; run with `--headed` to watch a variant render. The CI job still pins `fonts-dejavu-core`, `fonts-dejavu-extra` and `fonts-wqy-zenhei` on Ubuntu 24.04, because the geometry assertions measure text and a syllable outside the bundled subsets needs a Korean face to lay out at all. The opt-in `MLXCEL_WEBUI_FONT_DIAGNOSTICS=1` test reports the fonts Chromium actually resolved, rather than trusting `fc-match` alone.

The text-scale case uses a test-only root attribute (`data-test-text-scale="200"`) that sets the root to 200% of the browser default, 32 px: 2.29 times the 14 px product root, so the case is stricter than doubling the product root. Compact wrapping itself is implemented in production CSS, and a separate test checks it without text-scale layout selectors. These assertions cover document/key-panel overflow, full labels, visible compact focus and 44 px compact header targets; they are not native browser zoom tests. Product-shell cases use explicit mock API responses, not a real backend session.

## Manual Safari and VoiceOver checklist

Automated checks run in Chromium, Firefox and WebKit engines but not in Safari with VoiceOver. Recheck by hand after a change to the shell, dialogs or focus handling. Use `pnpm --dir webui run build && pnpm --dir webui exec vite preview --host 127.0.0.1 --port 4173`, open `http://127.0.0.1:4173/#gallery` in Safari on macOS, then verify: VoiceOver announces the primary navigation, selected route, command dialog title, mobile navigation sheet title, shared select combobox and its list, dialog close button, status badges and schema/authentication views; Tab and Shift-Tab traverse visible controls in order; Escape closes the command, sheet and confirmation dialogs with focus restored to the opener; browser zoom at 200% has no horizontal page scroll at 390 px; high-contrast and reduced-transparency preferences keep content readable over the worst-case tinted background.
