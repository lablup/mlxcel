# WebUI design system contract

The WebUI is a dense, task-first browser application. Every screen is built from one grammar: a rem token ladder on a `0.875rem` root, separate padding and gap ladders, a violet-accent neutral palette, sized dialogs, a bottom status bar and three screen kinds. This document carries every number of that grammar; the other WebUI documents and issues cite it instead of repeating values. The UX rules that are not visual (screen states, strings, keyboard, metrics and the layout floor) are in [ux-contract.md](ux-contract.md).

## Decision note

2026-11-29, epic [#3526](https://github.com/lablup/mlxcel/issues/3526). This grammar replaces the macOS-style hierarchy approved in #1843 and the baseline it froze: the glass toolbar, the 224 to 280 px sidebar, the inspector column and the side drawers. The `mlxcel` family keeps its id, so `data-theme-family`, stored preferences and the selector gate do not change, and takes the palette below; the `glass` family stays and reads the same shared tokens. Structure is adopted along with the visuals. The work lands in order: #3519 writes this contract, the shared tokens and the palette; #3520 rebuilds the shell and the shared primitives; #3521 to #3524 move the Models, Chat, Activity and Settings screens; #3525 adds the token and seam lints and removes the legacy paths. Until a screen's issue lands it keeps its current layout on the new tokens, and the sections below marked **target** describe where it is going. The accessibility floor of [ux-contract.md](ux-contract.md#accessibility-floor) is carried over unchanged.

## Root and units

The root font size is `0.875rem`, 14 px at the browser default (`webui/src/design-system/tokens.css`). Every token is in rem, so a token computes to 7/8 of its nominal value. Below, computed values are in parentheses. Fixed pixel values are kept only for the geometry the contract states in pixels: the shell sizes, icon sizes, the 24 px and 44 px target floors and hairlines.

## Type scale

| Role | Size | Weight | Line height |
|---|---|---|---|
| Heading 1 to 5 | 2 / 1.5 / 1.25 / 1 / 0.875 rem (28 / 21 / 17.5 / 14 / 12.25 px) | 600 | 1.25 |
| Names, values, row titles, dialog titles | 1 rem (14 px) | 400, 600 for a title | 1.5715 |
| Supporting text | 0.875 rem (12.25 px) | 400 | 1.5715 |
| Captions and validation messages only | 0.75 rem (10.5 px) | 400 | 1.5715 |
| Links | inherit | 500 | inherit |

- Clamped text (a line clamp or a truncated row) keeps a line height of at least 1.35, so descenders are not cut.
- Hierarchy comes from size and weight, never from color. Labels are not uppercased.
- Korean text uses `word-break: keep-all`.
- The scale is Astryx's own size tokens, set by the theme (`themes/palette.ts`): headings 1 to 5 read `--font-size-2xl`, `-xl`, `-lg`, `-base` and `-sm`; body, label and supporting text read `--text-body-size`, `--text-label-size` and `--text-supporting-size`. The neutral theme enlarges its scale for a compact coarse-pointer screen; the product writes the same scale there again, so there is one scale.
- Fonts stay on the system stack. No font file is bundled.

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

`--mx-control-height` is 2.25 rem (31.5 px), `--mx-control-height-sm` 2 rem (28 px). Action buttons are pills at the control height. Below 1024 px every hit target is at least 44 px regardless (see the [accessibility floor](ux-contract.md#accessibility-floor)); at and above it no target is below 24 px. Astryx's element sizes are pixel values, so the control height is a product token, which #3520 binds the Button and Field adapters to.

## Radius

`--mx-radius-xs`, `-sm`, `-md`, `-lg`, `-xl` are 0.125 / 0.25 / 0.375 / 0.5 / 0.75 rem, plus `--mx-radius-pill` (Astryx `--radius-full`). Cards and panels use 0.5 rem (`lg`), dialogs and menus 0.75 rem (`xl`). A nested radius equals the outer radius minus the inset.

## Elevation

- Depth comes from the surface tier first (layout < container < elevated), then from two shadows: `--mx-shadow-resting` and `--mx-shadow-raised` (Astryx `--shadow-low` and `--shadow-med`, set by the theme).
- Cards on the page canvas use the container surface, a secondary-border hairline and no shadow.
- Anything floating over content (menus, popovers, dialogs, toasts, a floating action) is opaque and takes the raised shadow.
- Nothing rises or scales on hover. A hovered card shows an accent outline: the accent mixed 55% into the border color.

| Shadow | Light | Dark |
|---|---|---|
| Resting | `0 1px 2px 0 rgba(0,0,0,0.03), 0 1px 6px -1px rgba(0,0,0,0.02), 0 2px 4px 0 rgba(0,0,0,0.02)` | the same with alphas 0.15 / 0.1 / 0.1 |
| Raised | `0 6px 16px 0 rgba(0,0,0,0.08), 0 3px 6px -4px rgba(0,0,0,0.12), 0 9px 28px 8px rgba(0,0,0,0.05)` | the same with alphas 0.2 / 0.24 / 0.15 |

The geometry is the same in both schemes, so each layer's color is one `light-dark()` pair.

## Motion

- Durations are `--mx-motion-fast` 100 ms and `--mx-motion-mid` 200 ms, replacing 120 / 160 / 180 ms. A theme switch cross-fades over `--mx-motion-theme`, 250 ms ease-in-out (target, built by later sub-issues of #3526: the token is defined and nothing reads it yet).
- Loaded content fades in while rising `--mx-motion-rise` (10 px) (target, built by later sub-issues of #3526: the token is defined and nothing reads it yet).
- Decorative animations run a finite number of times (target, built by later sub-issues of #3526: the status pulse and the indeterminate slide still repeat indefinitely).
- Every animation has a reduced-motion path: `prefers-reduced-motion` and the in-app `data-reduce-motion` both set the durations to 1 ms and the rise to 0, and stop transitions and animations globally (`components.css`).
- Scroll containers use `scrollbar-gutter: stable`.

## Focus

A focus ring in the accent color (`--mx-focus-ring`, a 2 px ring of `--mx-color-accent`) on every control except text fields, which show a border-color change to the accent instead of a ring (#3526 decision 8, WCAG 2.4.7). The text-field border-color focus is a target, built by later sub-issues of #3526: `components.css` still draws the ring on text fields. The text-field border-color focus is a target, built by later sub-issues of #3526: `components.css` still draws the ring on text fields.

## Icons

- Lucide outline only (`lucide-react`, the family Astryx draws its own glyphs with): never filled, never hand-drawn, never a text glyph or emoji.
- Stroke `--mx-icon-stroke`, 1.25 px, non-scaling. Sizes 12 / 14 / 16 / 18 / 20 px.
- One horizontal ellipsis for every overflow menu, a square for Stop, a trash can for Delete.
- Every icon-only control has an accessible name and a tooltip.
- An empty state shows one 64 px icon, at rest.

Until #3520 binds the stroke token, `Icon` draws at lucide's default 2 px stroke (see [Components](#components)).

## Screen kinds

- **List page**: a sticky top (title, one summary line of counts, toolbar) over the list.
- **Dashboard**: a fixed header with the body scrolling under it.
- **Workspace**: each pane scrolls on its own and the page never scrolls. At 960 px and below, one pane at a time.

## Shell (target)

The sidebar is 200 px wide and collapses to a 64 px rail; the header is 52 px; the status bar along the bottom is 28 px. Page widths are standard (900 px) and wide (1400 px) through `PageLayout`. A content column has no max-width cap unless the rule carries a `width-cap:` comment saying why. #3520 builds this shell; the current one is described under [Shell and localization](#shell-and-localization).

## Dialogs (target)

Dialogs replace the side drawers and the inspector column. Sizes are small, medium, large and fullscreen. Pill tabs sit between the title and the body. The body and footer are slots that own their padding and scroll. The maximum height is `min(88vh, 100% - 2rem)`, the radius 0.75 rem, and there is no hairline between header, body and footer.

## Buttons

- Secondary is always the neutral grey pill (fill secondary).
- A view shows its primary action once; while a list is empty the empty state owns it.
- Destructive actions confirm first.
- Destructive and stop actions use one fixed table of words, and the icons named under [Icons](#icons) (a square for Stop, a trash can for Delete):

| Action | English | Korean |
|---|---|---|
| Stop | Stop | 중지 |
| Delete | Delete | 삭제 |
| Remove | Remove | 제거 |
| Disconnect | Disconnect | 연결 해제 |
| Cancel | Cancel | 취소 |

## Figures

A screen shows either one row of stat cards or one stat summary line, never both. A count is a count badge, and badges are for counts only.

## Notices

Notice banners come in info, warning and success; errors are inline error banners. Toasts stack at the bottom right, 360 px wide, at most three at a time. Progress for a long operation is one notification entry plus one status-bar item, never a floating card.

## Copy

The UI says Run / Stop / Preparing (not Load / Unload), "Running model", "Conversation" (not "chat" or "session") and "run profile" (실행 프로필). Tokens per second is the only raw number shown outside a details disclosure. The HTTP API, CLI flags, stored preference keys and `data-testid` values keep their names; each screen's issue changes its own strings.

## Tokens

Colors are Astryx tokens, set per family by the product's Astryx themes (see [Themes](#themes)), so the product stylesheets and the Astryx and ui-common components read the same values. Pages use the Astryx names where a role exists: `--color-background-body` (layout), `--color-background-surface` and `--color-background-card` (container), `--color-background-popover` (elevated), `--color-background-muted` (fill secondary), `--color-text-primary`, `--color-text-secondary`, `--color-border`, `--color-text-accent` (accent as text), `--color-accent` with `--color-on-accent` (the solid fill under a label and its label), `--focus-outline-color` (the accent), `--color-overlay-hover` (hover tint), `--color-accent-muted` (selection), and `--color-info`, `--color-success`, `--color-warning`, `--color-error` with their `-muted` backgrounds, `--color-text-*` text forms and `--color-on-*` labels. Status text reads the `--color-text-*` form, never the fill: in the dark scheme the error fill is 4.36:1 on the container while the error text is 5.90:1.

Everything the product defines itself is named `--mx-*`:

| Group | Tokens | Where |
|---|---|---|
| Palette roles without an Astryx token | `--mx-color-background-elevated`, `--mx-color-text-tertiary`, `--mx-color-border-secondary`, `--mx-color-fill-tertiary`, `--mx-color-fill-quaternary`, `--mx-color-accent`, `--mx-color-accent-hover` | theme-local tokens of each built family (`palette.ts`) |
| Spacing, control height, radius, shadows, motion, icon stroke, focus ring | `--mx-padding-*`, `--mx-gap-*`, `--mx-control-height`, `--mx-control-height-sm`, `--mx-radius-*`, `--mx-shadow-resting`, `--mx-shadow-raised`, `--mx-motion-fast`, `--mx-motion-mid`, `--mx-motion-theme`, `--mx-motion-rise`, `--mx-icon-stroke`, `--mx-focus-ring` | `tokens.css` |
| Glass intensity inputs | `--mx-material-glass-alpha`, `--mx-material-glass-blur`, `--mx-material-glass-saturation` | `glass-intensity.css` |
| Materials, card and chrome shadows, button fills per family | `--mx-material-glass-bg`, `--mx-material-content-bg`, `--mx-material-control-bg`, `--mx-shadow-chrome`, `--mx-shadow-card`, `--mx-button-*`, `--mx-glass-*` | `themes/mlxcel.css`, `themes/glass.css` |

Hard-coded hex values stay out of page stylesheets. `src/design-system/theme-stylesheets.test.ts` fails when a stylesheet reads a custom property some family leaves undefined, or declares one that is neither `--mx-*` nor an Astryx token it overrides.

`data-theme`, `data-astryx-theme`, `data-theme-family`, `data-color-scheme`, `data-material`, `data-high-contrast`, `data-reduce-transparency`, `data-reduce-motion`, `data-backdrop-filter` and `data-glass-intensity` are the only supported appearance switches. The 0-100 glass intensity preference is represented by discrete CSS rules, not inline styles, so the CSP can continue to reject unsafe inline styles. High contrast is `system` by default, can be explicitly `on` or `off`, and overrides decorative transparency when enabled by either the browser preference or the explicit setting. The overrides are written with more specificity than the family rules, and the blur and saturation resets sit after the intensity steps, so an opaque material, reduced transparency, a browser without `backdrop-filter` or raised contrast wins over any intensity and any theme. High contrast also overrides two Astryx tokens (`--color-border`, `--color-overlay-hover`); the root Astryx `<Theme>` wrapper re-declares the theme's tokens, so it inherits those two from `<html>` instead.

## Palette

The `mlxcel` family (`themes/mlxcel.theme.ts`):

| Role | Light | Dark | Astryx token |
|---|---|---|---|
| Accent (borders, focus ring, fills without text) | `#8b5cf6` | `#a78bfa` | `--focus-outline-color`, `--mx-color-accent` |
| Solid accent under a label | `#7c3aed` | `#a78bfa` | `--color-accent` |
| Label on the solid accent | `#ffffff` | `#141414` | `--color-on-accent` |
| Accent hover | `#7c3aed` | `#9575fa` | `--mx-color-accent-hover` |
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
| Fill tertiary | `#f7f7fa` | `#19152a` | `--mx-color-fill-tertiary` |
| Fill quaternary | `#fafafc` | `rgba(255, 255, 255, 0.04)` | `--mx-color-fill-quaternary` |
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

Each product family is an Astryx theme over the pre-built neutral theme that ui-common 0.2 wraps, pre-built with `astryx theme build` so nothing injects a `<style>` element at runtime (the served CSP is `style-src 'self'`; see [ui-common](ui-common.md#stylesheets-and-theme-authority)):

| Family | Settings label | Astryx theme (`data-astryx-theme`) | Source | Notes |
|---|---|---|---|---|
| `mlxcel` (default) | Standard / 표준 | `mlxcel` | `themes/mlxcel.theme.ts` | The palette above, on opaque surfaces. |
| `glass` | Glass / 글래스 | `mlxcel-glass` | `themes/glass.theme.ts` | Translucent chrome and overlays with a top light reflection, tinted controls and highlighted button fills; content surfaces stay near-opaque. |

`themes/palette.ts` maps a family's palette onto Astryx's roles (`--color-background-*`, `--color-text-*`, `--color-icon-*`, `--color-border*`, `--color-accent*`, `--focus-outline-color`, `--color-overlay*`, the status colors with their `-muted`, text and `on-` forms, and the neutral theme's own status fills), with `[light, dark]` pairs that the build turns into `light-dark()`, and the palette roles Astryx has no token for as theme-local `--mx-color-*` tokens. It also sets the system font stack, the type scale and the two shadows, which both families share. The sources are plain configs extending the built `neutralTheme` (the CLI resolves them; its icon resolver only recognizes Astryx core's own `defineTheme` import, which the WebUI does not import). `pnpm --dir webui run build:themes` writes `themes/built/mlxcel.{css,js,d.ts}` and `themes/built/mlxcel-glass.{css,js,d.ts}`; `pnpm --dir webui run check:themes` (the `webui-bundle` CI job and `make verify-webui-frontend`) fails when they differ from a fresh build. Theme names are unique: `ASTRYX_THEME_NAMES` in `src/design-system/theme.ts` names them, and `theme.test.ts` checks the built modules carry those names and `__built`.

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

## Components

Controls are built on the pinned `@lablup/ui-common@0.2.0-alpha.21` (Astryx 0.7.11) through the adapter seam; the product keeps its own tokens, theme families, the native modal Dialog and the components with no package equivalent. [ui-common.md](ui-common.md) is the contract for that dependency: the version pins, the import rules, the component to adapter matrix, the remaining bridges, the CSP boundary and the bundle budget.

`webui/src/design-system/primitives.tsx` exports the canonical Button, IconButton, Field, Toggle, Select, StatusBadge, ProgressBar, EmptyState, ErrorBanner, Dialog, ConfirmDialog, Drawer, Tooltip, Tabs, Card, PageLayout, PageHeader, StatCard, LoadingStatus, SmoothHeight, Badge, Inspector, StaticTable, DataTable, DenseList, AuthGate, LoginView and SchemaMismatchView; the shell has its own seam (`common-app-shell.tsx`, see [Shell and localization](#shell-and-localization)). The [ui-common matrix](ui-common.md#component-to-adapter-matrix) names the shared component behind each adapter and the bridges each one needs. Native `<dialog>` through `Dialog` is the single modal-dialog primitive, and the shared `Drawer` (also a native modal dialog) is used below 1100 px for the Models inspector and for Chat's sheets until the [sized dialogs](#dialogs-target) replace both; the compact navigation sheet is AppShell's MobileNav. All of them keep a focus trap, Escape close through Astryx's layer stack and focus restoration to the opener. LoginView is controlled by callbacks, keeps submitted tokens in component memory only and clears the field on submit, logout and unmount. The form and password field request `autocomplete="off"` as a browser hint; this does not guarantee that browsers or password-manager extensions will decline to save a credential. SchemaMismatchView exposes an explicit recovery callback. Do not add page-specific focus traps, alternate dialog implementations or second auth caches.

Icons come from one family. `webui/src/design-system/icons.tsx` keeps the product's `Icon` component and `IconName` union and maps each name to a named lucide-react import (`models` Boxes, `chat` MessageSquare, `activity` Activity, `settings` Settings, `gallery` SwatchBook, `command` Command, `help` CircleQuestionMark, `menu` Menu, `close` X, `search` Search, `warning` TriangleAlert, `key` KeyRound, `schema` FileCode, `list` List, `attach` Paperclip, `copy` Copy, `edit` Pencil, `retry` RefreshCw, `trash` Trash, `info` Info, `details` ChartNoAxesColumn), drawn in `currentColor` at lucide's default 2 px stroke until #3520 applies `--mx-icon-stroke`. `Icon` is decorative (`aria-hidden`; the control around it carries the name) and keeps the `ds-icon` class that sizes it to 18 px; `glyph(name)` hands the same component to slots that take an icon component, such as `SideNavItem`. `lucide-react` is a direct dependency pinned to the exact version `@lablup/ui-common` resolves, so the bundle holds one copy (`icons.test.tsx` checks the lockfile). Features never import lucide-react themselves; a new glyph is a new `IconName`.

All controls expose visible focus, disabled and busy states, minimum 24 px targets (44 px below 1024 px), and non-color-only state text. Long English and CJK labels use `.truncate` with a `title` or another accessible full label. Progress uses explicit indeterminate semantics when total bytes are unknown rather than fabricated percentages. Lifecycle badges cover `unloaded`, `loading`, `ready`, `draining`, `unloading` and `failed` without implying a model is ready in placeholder screens.

## Shell and localization

This section describes the shell as it ships until #3520 replaces it with the [target shell](#shell-target).

`AppShell` (`webui/src/design-system/shell.tsx`) defines the application bar, primary navigation, content column (the shared PageLayout) and optional inspector, composed on ui-common's `AppShell` through the `common-app-shell.tsx` seam: AppShell owns the skip link ("Skip to content" / "본문으로 건너뛰기" from the Astryx catalog, the first focus stop, moving focus to the main landmark), the banner landmark around the bar, the `role="main"` content landmark, the sticky bar and side navigation (`height="auto"`, so the page scrolls) and the compact drawer. The bar sits in AppShell's `topNav` slot as the product's own row (menu toggle, the mx mark, title and subtitle, loaded models, session, command palette and help); it is not a ui-common `TopNav`, which renders a navigation landmark and, below the breakpoint, keeps only its heading and end content on one row. Primary navigation is a ui-common `SideNav` named "Primary navigation" with one `SideNavItem` link per route (`aria-current="page"` on the current one) and the connection footer in its footer slot; the route content sits in an unnamed `<section>`, so the PageHeader's `<header>` is not read as a second banner inside the `role="main"` div. App hands it plain data (`loadedModels` as `ShellLoadedModel` records and a `connection` summary) plus callbacks, so the shell imports neither the provider nor the catalog. Primary navigation contains Models, Chat, Activity and Settings. The component gallery is a direct `#gallery` artifact route only; it is in neither the navigation nor the command palette.

The toolbar names the models the server holds, from `loadedModels(snapshot)` in `webui/src/provider-surfaces.tsx`: entries in `ready`, `loading`, `draining` or `unloading`, ready first, then by display name. It never shows the browser's selection, which stays visible only in the Chat model picker and the Settings target. The region shows a count, up to `TOOLBAR_CHIP_LIMIT` (3) one-line chips with the truncated name and an inline lifecycle status (its dot and label, no pill), and a "+n" chip that opens the command palette; with nothing loaded it says "No model loaded". `AppShell.loadedModels` is `null` when the loaded models are not known, and the region then says "Loaded models unknown" instead: App passes `null` until an authenticated session holds a catalog snapshot, which covers signed out, the window before the first catalog page and the reset after a server restart, so the toolbar never claims that nothing is loaded on a server it has not read. On a desktop toolbar short of room the chips share it equally; each stays on one line, its name truncating down to 2rem while the status keeps its dot and whole label. Below 1024 px the region is a toolbar row of its own that scrolls sideways inside itself instead of wrapping: chips keep their width up to `min(16rem, 80%)` with truncated names, so the sticky toolbar stays two rows high (title, chips) however many models are loaded, and three below 320 px (title, actions, chips). A chip reached with Tab is scrolled fully into view, since Chromium leaves an element that is already partly visible where it is. The full name stays in the chip's `title` and the state in its accessible name. A chip selects the model and opens its inspector on Models, or opens Models with no inspector if the model has left the catalog; it never loads or unloads. Opening the model that is already selected dispatches no selection (`modelSelectionFor` in `provider-surfaces.tsx` computes the target), because a selection change restarts observation and clears the runtime history. Chips take their accessible name from their visible text and carry no `aria-label`. The sidebar footer reads `{mode} · {status} · v{version}`, where `{mode}` is the localized name of the bootstrap server mode from `serverModeLabel` ("Multi-model", "Multi-model, no models", "Single model", or the generic "Server" for a mode the bundle does not know), never the raw `router_pool` identifier; the provider summary (backend, build, phase, catalog and operation counts, snapshot), the server instance id and the event sequence appear only inside a collapsed "Connection details" disclosure under it.

Every route renders exactly one `PageHeader` as the first child of the shell's PageLayout, with the route's actions in its action slot and the route's stale or action error in its error slot. The adapter always makes that h1 the route's dialog focus fallback (`tabIndex=-1` and `data-dialog-focus-fallback`), so each route has exactly one fallback and `restoreModalFocus` lands on a named heading when a dialog closes after its opener is gone. Routes do not hand-roll headings, eyebrow lines or heading button rows.

The command palette (`webui/src/command-palette.tsx`) opens with an empty query. Its Commands section lists the four routes and "New conversation", matched on the localized label or the route id, so Korean input finds them too. Its Models section lists the loaded models while the query is empty, and otherwise the catalog entries whose display name or id contains the query (`paletteModelMatches`: case-insensitive, loaded first, at most 20). Selecting a model does what a chip does; the palette has no way to load a model.

`globalShortcuts` in `shell.tsx` is the single source for the keyboard help dialog, so the list cannot drift from the handlers: Cmd/Ctrl+K, Cmd/Ctrl+N, Cmd/Ctrl+Enter, Esc, `[`/`]` and `?`. The shell handles Cmd/Ctrl+K (palette), `?` (help) and Cmd/Ctrl+N, which opens Chat and, when Chat is available, raises `requestNewConversation()` in `features/chat/session.ts`; Chat consumes that request once on mount or on change and runs its own guarded `create()`. Escape closes the active dialog or the navigation drawer through the native dialog mechanism and Astryx's layer stack, with focus back on the opener, and `[`/`]` move primary navigation only while the side navigation or the drawer owns focus. Global shortcuts are suppressed inside edit controls, modal dialogs, the open navigation drawer, IME composition and Alt-key chords; the chat composer handles Cmd/Ctrl+Enter and Cmd/Ctrl+N itself outside composition. Below 1024 px (AppShell's `lg` breakpoint, switching to the wide layout at equality) the side navigation is not rendered; the same SideNav renders as ui-common's MobileNav drawer from the start edge, opened by AppShell's `MobileNavToggle` in the bar ("Open navigation", 44 px), titled "Primary navigation", with the mx mark above the routes and the connection footer below them. It is a native modal dialog: MobileNav focuses its sheet on open (the close button is the first Tab stop), the page behind it is inert, Escape or a route closes it and focus returns to the toggle. Widening past the breakpoint while it is open unmounts it and moves focus to the current route in the side navigation. No permanent mobile rail is rendered. Below 320 px the layout holds down to 195 CSS px; see the [layout floor](ux-contract.md#visual-and-viewport-contract).

The production shell consumes the shared `WebUiProvider` snapshot and actions directly: LoginView submits through `actions.login`, logout uses `actions.logout`, and connection, catalog/operation freshness, selected model and schema recovery derive from the shared authority. It maintains no second session cache. Initial browsing makes no local API call before explicit login; authenticated route browsing does not load models or call inference endpoints.

Every user-facing string has a typed key in `webui/src/i18n/catalog.ts` and a synchronized entry in `tests/fixtures/webui/strings.json` with English, Korean and a primary test ID. The strings Astryx and ui-common components render themselves (loading announcements, skip link, navigation, sort, close and tab-strip labels) come from their own catalogs in the same appearance locale, Korean as a lazy chunk; see [ui-common.md](ui-common.md#localization-of-library-strings). Locale-aware formatting helpers live beside the design system for bytes and tokens/s.

## Verification

The component gallery is available at `#gallery`. `pnpm --dir webui run unit` runs the node:test specs for the activity stream, the activity performance diagnostics and the theme-selector gate, then the Vitest suite: the shared client and provider, shell, theme and appearance behavior, the stylesheet token checks, the shared-component adapters (`src/design-system/ui-common-*.test.tsx`, `common-adapters.test.tsx`), the library strings in both locales, and the feature screens. `pnpm --dir webui run browser` runs the Chromium Playwright suite: the gallery and product-shell layout and accessibility variants and provider/mock-API journeys in `browser.spec.ts`, the Activity, Chat, Models and Settings route specs, the shell layout floor, loaded-model chips and palette search in `shell.spec.ts`, the shared-component specs `ui-common-components.spec.ts` and `ui-common-shell.spec.ts`, and the theme specs in `theme.spec.ts` (pre-mount theme, live host-scheme changes, the Settings controls, the mlxcel palette, the 0.875rem root and the type scale it computes, and the glass intensity, transparency, contrast and motion rules); `MLXCEL_WEBUI_FONT_DIAGNOSTICS=1` adds a font report. The runner prints the counts; they are not restated here. The variants in `webui/tests/browser-fixtures.ts` cover 390/1024/1440 widths, both families in both schemes, tinted/opaque, high contrast and CJK labels. Each layout case runs axe with all violations rejected (color contrast included) and asserts measured geometry: document and key-panel overflow, the menu toggle hidden at and above 1024 px, 44 px compact hit targets, data-table column visibility, heading hierarchy across repeated tab remounts, progress/sample row alignment and the CSSOM allowlist for `style` attributes. No pixel baselines are committed. A baseline is specific to one renderer, font set and platform, so keeping one per platform required a hosted capture and a manual visual review on every font, Chromium or UI change, and it bought no assertion that the geometry checks do not already make. A failing case still writes its actual page image and a trace into `webui/test-results/`, which is git-ignored and uploaded as a CI artifact; run with `--headed` to watch a variant render. The CI job still pins `fonts-dejavu-core`, `fonts-dejavu-extra` and `fonts-wqy-zenhei` on Ubuntu 24.04, because the geometry assertions measure text and the CJK drawer variant needs a Korean face to lay out at all. The opt-in `MLXCEL_WEBUI_FONT_DIAGNOSTICS=1` test reports the fonts Chromium actually resolved, rather than trusting `fc-match` alone.

The text-scale case uses a test-only root attribute (`data-test-text-scale="200"`) that sets the root to 200% of the browser default, 32 px: 2.29 times the 14 px product root, so the case is stricter than doubling the product root. Compact wrapping itself is implemented in production CSS, and a separate test checks it without text-scale layout selectors. These assertions cover document/key-panel overflow, full labels, visible compact focus and 44 px compact toolbar targets; they are not native browser zoom tests. Product-shell cases use explicit mock API responses, not a real backend session.

## Manual Safari and VoiceOver checklist

Automated checks run in Chromium, Firefox and WebKit engines but not in Safari with VoiceOver. Recheck by hand after a change to the shell, dialogs or focus handling. Use `pnpm --dir webui run build && pnpm --dir webui exec vite preview --host 127.0.0.1 --port 4173`, open `http://127.0.0.1:4173/#gallery` in Safari on macOS, then verify: VoiceOver announces the primary navigation, selected route, command dialog title, mobile navigation sheet title, shared select combobox and its list, dialog close button, status badges and schema/authentication views; Tab and Shift-Tab traverse visible controls in order; Escape closes the command, sheet and confirmation dialogs with focus restored to the opener; browser zoom at 200% has no horizontal page scroll at 390 px; high-contrast and reduced-transparency preferences keep content readable over the worst-case tinted background.
