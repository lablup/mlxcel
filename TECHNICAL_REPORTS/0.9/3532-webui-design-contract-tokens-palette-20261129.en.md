# PR #3532: Rewrite the WebUI design contract, tokens and mlxcel palette

**Date**: 2026-11-29
**Status**: Draft PR, open (closes #3519; first sub-issue of epic #3526). Gates listed in the PR body pass; validated against the real `mlxcel-server --webui` binary at 390, 1024 and 1440 px

## Executive Summary

Epic #3526 replaces the bundled WebUI's macOS-style grammar (glass toolbar, wide sidebar, inspector column, side drawers) with a denser, task-first one. This PR is the foundation every other sub-issue cites: it rewrites `docs/webui/design-system.md` and `docs/webui/ux-contract.md` with every number of the new grammar, sets the root font size to `0.875rem`, replaces the old pixel token ladder with rem-based `--mx-padding-*` and `--mx-gap-*` ladders plus radius, motion, control-height, shadow and icon-stroke tokens, and gives the default `mlxcel` theme family a violet-accent neutral palette. Screens change only as far as the token swap carries them; the shell and primitives move in #3520.

The palette was not copied in as specified. Measuring contrast showed that the nominal accent `#8b5cf6` cannot carry a label in either scheme and that the dark error red fails as text, so the palette now separates "accent as border or ring" from "accent as a fill under text", and "error as fill" from "error as text". The PR body records the measured WCAG ratios for every pair in both families and both schemes.

## 1. Problem Statement

### 1.1 One issue carries the numbers

#3526 is split into seven sub-issues: this one (#3519), the shell and primitives (#3520), four screens (#3521 to #3524) and a lint and cleanup pass (#3525). The epic's rule is that only #3519 states the grammar's values; every other sub-issue cites the rewritten documents. That makes this PR a blocker for the rest of the epic and makes the documents, not the issue text, the source of truth.

### 1.2 The old tokens could not express the new grammar

The previous `tokens.css` had a single pixel spacing ladder (`--mx-space-1` to `--mx-space-8`, 4 to 32 px), a pixel radius ladder up to 28 px and three motion durations (120 / 160 / 180 ms). The new grammar needs two ladders that are never aliased (padding inside a box versus gap or margin between boxes), a rem radius ladder topping out at 0.75 rem plus a pill, two durations (100 / 200 ms), and a root that is 7/8 of the browser default. A rename was not enough: every reading declaration had to be classified as padding or as gap/margin.

### 1.3 The specified palette did not pass WCAG as written

The epic names `#8b5cf6` as the violet accent. Measured, it reaches 4.23:1 under a white label and 4.35:1 under `#141414`, below the 4.5:1 that axe enforces on the primary button. The dark-scheme error red `#dc4446` is 4.36:1 as text and 4.24:1 under white. Applying the palette one-to-one would have failed the accessibility floor that #3526 decision 3 keeps unchanged.

## 2. Change Summary

| Area | Change |
|---|---|
| `docs/webui/design-system.md` | Rewritten: dated decision note pointing at #3526, macOS positioning and the old frozen baseline removed, every value of the root, type scale, both spacing ladders, control heights, radius, elevation, motion, focus, icons, screen kinds, palette and copy rules. Shell and Dialogs sections are headed **target** (built by #3520); motion cross-fade, rise-in, finite animations and text-field border focus are marked as targets for later sub-issues. |
| `docs/webui/ux-contract.md` | Rewritten to the new structure; the accessibility floor carried over unchanged. |
| `webui/src/design-system/tokens.css` | `:root { font-size: 0.875rem }`; `--mx-padding-{0-5,1,2,3,4,6,8}` and `--mx-gap-{1,2,3,4,6}`, both pointing at the component library's `--spacing-*` scale but never at each other; `--mx-control-height` 2.25 rem and `-sm` 2 rem; radius `xs` to `xl` (0.125 to 0.75 rem) plus `pill`; `--mx-shadow-resting` / `-raised`; `--mx-motion-fast` 100 ms, `-mid` 200 ms, `-theme` 250 ms, `-rise` 10 px; `--mx-icon-stroke` 1.25 px; focus ring now 2 px of `--mx-color-accent`. Reduced-motion overrides cover the new names. Old names removed with no alias. |
| `webui/src/design-system/themes/palette.ts` | `ProductPalette` renamed to the contract's roles (`layout` / `container` / `elevated` tiers, three text steps, two borders, three fills, `accent` versus `accentSolid` versus `accentText`, `onAccent`, `info`, `errorText`, `onStatus`). New `TYPE_SCALE` on the library's size tokens with headings at 600, re-applied under the neutral theme's coarse-pointer adaptation through `productAdaptations`. Two shadows set on the library's low and medium shadow tokens, with per-scheme alpha built by a `layer()` helper because `light-dark()` accepts only colors. Theme-local `--mx-color-*` for roles the library has no token for. |
| `themes/mlxcel.theme.ts`, `themes/glass.theme.ts` | New mlxcel palette; glass palette migrated to the new role names and extended with the new roles. Both pass `productAdaptations`. `built/` regenerated with `build:themes`. |
| `themes/mlxcel.css`, `themes/glass.css` | Content and control materials now read the opaque container and fill tiers; card and chrome shadows set to `none` (cards on the canvas use a hairline, not a shadow); primary solid fill reads `--color-accent` instead of a hard-coded hex. |
| Component and feature stylesheets | Every `--mx-space-*` read migrated per declaration to a padding or gap token; status and error text moved from `--color-error` to `--color-text-error`; `.ds-button-primary` label reads `--color-on-accent` instead of `white`; the toolbar chip cap moved from `14rem` to `16rem` and the select trigger gained `min-height: 24px` so both keep their previous computed size on the smaller root. |
| `webui/tests/theme.spec.ts` | Palette assertions rewritten to the new values (including focus color, primary label color and error text); new test asserts the computed root is 14 px and that body, supporting, heading 1, a padding step, a gap step and the control height compute to 14, 12.25, 28, 14, 21 and 31.5 px in both families; fast motion now 100 ms. |
| `NOTICE`, `README.md`, per-file derivation lines | The existing WebUI theme entry widened from the glass theme to the mlxcel palette, role mapping, type scale, shadows and shared token values; derivation lines added to `mlxcel.theme.ts`, `palette.ts` and `tokens.css`. See NOTICE for the source. |
| `src/webui/assets/` | Regenerated bundle. Initial JS gzip 305,530 to 306,196 bytes (+666). |

The second commit (`191ecfa`) fixes one gap found after the first: `--color-on-warning` was still the neutral default `#111111`, 3.54:1 on the light warning fill. It now maps to `onStatus`, giving 5.33 / 7.70 (mlxcel light / dark) and 6.56 / 10.59 (glass light / dark). The same commit marks the contract rules that the code does not implement yet as targets.

## 3. Technical Decisions

### 3.1 Split each accent and status role by what sits on it

The palette now distinguishes three accent roles. `accent` (`#8b5cf6` light, `#a78bfa` dark) is used only where nothing is drawn on top of it: the focus ring and borders, where the WCAG requirement is 3:1 against the background (4.10:1 worst case in mlxcel light). `accentSolid` is the fill under a label: `#7c3aed` in light (5.70:1 under white) and `#a78bfa` in dark, where the label flips to `#141414` (6.77:1) because white on `#a78bfa` is only 2.72:1. `accentText` is the accent as text. Error follows the same pattern: `error` for fills, icons and borders, `errorText` (`#e46d6f` in dark) for text, and the danger button is `#c82333` in both schemes so a white label always reads 5.61:1.

The alternative, darkening `#8b5cf6` until it carries a white label, would have changed the focus ring and borders too and moved further from the epic's chosen hue. Splitting roles keeps the specified violet where it is visible as color and uses a nearby violet only where text has to sit on it.

### 3.2 Two ladders that share a scale but never alias

`--mx-padding-*` and `--mx-gap-*` both resolve to the component library's `--spacing-*` tokens, so the steps match the library's components. They are deliberately not defined in terms of each other. If gap were `var(--mx-padding-N)`, a later change to padding density would silently move every gap. The migration therefore had to classify each declaration (`padding` to a padding token, `gap` and `margin` to a gap token), which is why the stylesheet diffs are line-for-line renames with no value changes beyond the root scaling.

### 3.3 Scale the root, keep pixel geometry where the contract states pixels

Setting `font-size: 0.875rem` on `:root` makes every rem token compute to 7/8 of its nominal value, which is how the grammar reaches its density without restating every token. Values the contract states in pixels stay in pixels: shell sizes, icon sizes, the 24 px and 44 px hit-target floors, and hairlines. Where the smaller root would have shrunk something below a floor or changed a layout width, the PR compensated explicitly: the select trigger keeps a 24 px minimum (its single text line is now 21 px), and the toolbar chip cap becomes `16rem` so it still computes to 224 px.

### 3.4 The text-scale test stays at 200% of the browser default

`:root[data-test-text-scale="200"]` keeps `font-size: 200%`, which is 32 px, or 2.29 times the new 14 px root. Doubling the product root instead (28 px) would have weakened the existing 200% zoom assertion. Keeping it at the browser-default baseline makes the case stricter than the floor requires.

### 3.5 Re-apply the type scale under the neutral theme's adaptation

The neutral theme the families extend enlarges its type scale for a narrow coarse-pointer screen. The contract has one scale, so `productAdaptations` writes the same `TYPE_SCALE` under that adaptation rule; since later matching rules win, the contract scale holds on touch devices too.

### 3.6 Per-scheme shadow alpha through a helper

`light-dark()` accepts only colors, so a shadow whose opacity differs by scheme cannot be written as one `light-dark()` of two shadow strings. The `layer()` helper puts `light-dark()` around the color of each layer and keeps the geometry shared, producing a single declaration that follows `color-scheme`.

## 4. Verification

The PR body records: `typecheck`, `lint`, `check:theme-selectors`, `check:themes`, `check:agents`, `unit` (777 passed), `browser` (129 passed, including the 195 / 320 / 390 / 1024 / 1440 px layout, text-scale and hit-target cases), `browser:all` (21 passed), `build_bundle.py --verify`, `make verify-webui-contract`, `make verify-webui-rust`, `make verify-webui-integration-fake`, and the served-CSP spec against the real server (2 passed).

Real-binary validation: a release build of `mlxcel-server --webui` with a small Qwen3 checkpoint, captured in headless Chromium on the Models route after login, 24 cases (three widths, two schemes, two families, two locales). In every case the computed root font size is 14 px and there is no horizontal page overflow. The measured body, surface, accent, focus and text colors match the palette, and the shell geometry (58 px toolbar, 224 px sidebar at 1024 and 1440 px) is unchanged, as expected before #3520.

## 5. Remaining Work and Known Gaps

- **Contract targets not yet built.** The theme cross-fade (`--mx-motion-theme`) and rise-in (`--mx-motion-rise`) tokens are defined but read by nothing. The status pulse and the indeterminate progress slide still repeat indefinitely, against the finite-animation rule. Text fields still draw the focus ring rather than a border-color change. All are marked as targets in `design-system.md`.
- **Primitives still at product sizes.** The page header h1 renders at 24.5 px and weight 700, icons draw at a 2 px stroke, and `--mx-control-height` is not yet bound to Button or Field. #3520 binds these.
- **Rem-sized product CSS shrinks with the root.** Declarations written in rem outside the token set (for example `.ds-status` at `0.82rem`) now compute 7/8 smaller. Only the chip cap and the select trigger were compensated; other such values were accepted as part of the density change and are covered by the layout and hit-target specs, but not individually reviewed against the contract.
- **Radius steps remapped, not preserved.** Old reads of `--mx-radius-xs` (8 px) and `--mx-radius-sm` (12 px) now read `--mx-radius-md` (5.25 px) and `--mx-radius-lg` (7 px), so bubbles, fields and focus outlines are visibly tighter. This follows the new ladder by design.
- **Duplicated sentence in the contract.** The Focus section of `docs/webui/design-system.md` states "The text-field border-color focus is a target, built by later sub-issues of #3526: `components.css` still draws the ring on text fields." twice in a row. It is a text defect introduced by the second commit and worth removing before merge.
- **Screenshots not in the PR.** The real-binary cases were captured locally but not attached, so a reviewer cannot inspect them from the PR.

## 6. Learning Points

- When a specified color fails contrast, split the role by what sits on it (ring or border at 3:1, fill under a label at 4.5:1, text at 4.5:1) rather than darkening one value for every use.
- Two token ladders backed by one scale but never defined in terms of each other keep a future density change in one ladder from leaking into the other.
- A root font-size change is a global rescale: any measurement test should anchor on an absolute baseline (here, the browser default for the 200% case) so the rescale does not quietly weaken it.
- Each `--color-on-*` label token needs an explicit mapping per family; an unmapped one falls back to the base theme's default, which is how `--color-on-warning` reached 3.54:1 before the follow-up commit.
