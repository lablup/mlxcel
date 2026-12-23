# Technical Report: PR #4224 - Refresh Rust and web dependencies, pnpm 12.30.1, ui-common 0.3

**Date**: 2026-12-22
**Status**: Complete, report recorded before merge (validated locally; the CI farm was down for maintenance and the remote run was cancelled)
**Languages**: Rust (lockfile only, one comment), TypeScript and React (WebUI tests and theme input), Python (bundle builder pin), YAML and Makefile (toolchain pins)
**Risk Level**: Medium (the Rust side is lockfile-only with no API change; the WebUI moves to a new Astryx minor whose behavior changes surfaced only through test failures, and remote CI did not run)

## Executive Summary

This is the periodic dependency refresh across the three projects that carry manifests: the main Rust workspace, `webui/` and `webpage/site/`. Rust moved only inside existing requirements. The WebUI took the one breaking upgrade worth landing now, `@lablup/ui-common` 0.2.2 to 0.3.0 (Astryx 0.7.17 to 0.7.26), and pnpm moved from 12.29.0 to 12.30.1 in every place that pins it.

Two upgrades were deliberately held: `tokenizers` 1.0 and TypeScript 7. Both are blocked for reasons this report records, so the next refresh does not repeat the investigation.

## 1. Problem Statement

`cargo update --verbose` listed one declared package behind latest (`tokenizers` 0.23.2, latest 1.0.0) plus two transitive ones (`generic-array` 0.14.7 through sha1 and axum, `matchit` 0.8.4 through axum). `pnpm outdated` listed ui-common 0.3.0, TypeScript 7.1.2 and a set of patch releases in `webui/`, and Next 16.5.3 with the same TypeScript major in `webpage/site/`.

The baseline was the last `main` CI run. Its only failure was the XLA lint step, cancelled on a self-hosted runner, so no gate was failing for code reasons before this change.

## 2. Change Summary

### 2.1 Rust

Only the lockfile changed: tokio 1.55, tracing 0.1.45, tracing-subscriber 0.3.24, llguidance and toktrie 1.11, hyper-rustls 0.27.11, cc 1.15, libc 0.2.192, smallvec 1.16.7, zune-jpeg 0.5.17 and smaller patches. The llguidance move has a side effect worth knowing. `toktrie_hf_tokenizers` 1.9 depended on `tokenizers` 0.21, which kept a second copy of the crate in the graph. 1.11 requires `^0.23.2`, so the two now unify into one copy.

Unification also means toktrie's `fancy-regex` and `unstable_wasm` features now apply to mlxcel's own `tokenizers`. Every model's tokenization runs through that crate, so the regex backend was checked before the change was accepted. `tokenizers/src/utils/mod.rs` selects `fancy` only under `all(feature = "fancy-regex", not(feature = "onig"))` and `onig` otherwise, and mlxcel enables `onig`, so the pre-tokenizer regex engine is unchanged. `unstable_wasm` only enables `fancy-regex` and `getrandom/wasm_js`. The comment in `src/server/structured.rs` that explained the JSON round-trip through `ByteTokenizer::from_json_bytes` still named the 0.21/0.22 split, so it now explains why the round-trip stays: it keeps working whenever the two requirements resolve to different majors again.

### 2.2 pnpm and the toolchain pins

pnpm 12.30.1 replaces 12.29.0 in `webui/package.json` (`packageManager` and `engines`), `ci.yml` (two jobs), `release.yml`, `scripts/webui/build_bundle.py` (`REQUIRED_PNPM_VERSION` and both manifest writers), the Makefile help text, the bundling and contributing docs in both languages, `src/server/webui/assets_tests.rs`, and the committed placeholder page and manifest. Updating the bundler without the placeholder fails `build_bundle.py --verify`, and updating the bundler without the Rust test fails the assets test, so the pins have to move together. `webpage/site` does not pin pnpm.

### 2.3 ui-common 0.3 and Astryx 0.7.26

`ui-common upgrade --from 0.2 --to 0.3` ran its single codemod (`migrate-tablist-full-bleed-to-edge`) and changed nothing, because the WebUI uses neither `isFullBleed`, lab, nor `Tour`. The project's bump procedure then regenerated the slide rules (unchanged), the two built themes and the AGENTS block.

The theme builder in 0.7.26 warns that `typography.heading.weight` builds nothing without a type scale. `palette.ts` already sets all six `--text-heading-N-weight` tokens to the semibold weight, so the typography entry was redundant and is removed. Heading weight in the built CSS is unchanged.

Three library behavior changes surfaced as test failures:

| Change in Astryx 0.7.26 | Effect on tests | Resolution |
|---|---|---|
| Every Button renders an empty `role="status"` polite region for its loading announcement | Skeleton tests counted five live regions in the models table instead of one | Count only regions with text, since an empty region announces nothing |
| The compact navigation sheet (MobileNav) mounts its content on first open and keeps it mounted afterwards | The login fixture read the connection footer at narrow widths and found nothing; 20 Chromium tests failed in it | The fixture opens the sheet to read the footer when the menu button is visible, closes it, and moves focus to the main region |
| Some screen updates suspend for one microtask | Settings tests that clicked a tab inside a synchronous `act` saw the old tab | The settings tests await an async `act` |

Two follow-on adjustments came from the same causes. The inspector drawer now stays in the DOM through its exit animation, and an Enter pressed in that window is ignored, so one models test waits for the drawer to be gone before tabbing on. In WebKit, a bare `blur()` reset the sequential focus starting point so the next Tab focused nothing, which is why the fixture focuses `#astryx-app-shell-main` instead.

The license notice moves to Astryx 0.7.26, ui-common 0.3.0 and lucide-react 1.94.0, and now lists two intl-messageformat lines: core imports 11.2.15 and ui-common 0.3 imports 12.2.2, so both are in the bundle. The license texts at the new versions were compared with the old ones and are identical.

### 2.4 Other web updates

In `webui/`: lucide-react 1.94.0, vite 8.4.4, @playwright/test 1.66.1, typescript-eslint 8.76.0, @types/react 19.3.4. In `webpage/site/`: next and eslint-config-next 16.5.3, framer-motion 15.0.3, lucide-react 1.94.0, @types/react 19.3.4. Next 16.5.3 regenerated `next-env.d.ts` with a `root-params.d.ts` import.

## 3. Technical Decisions

### 3.1 tokenizers 1.0 is a separate PR

The 1.0 migration guide describes a rewrite, not a bump. `Tokenizer` is immutable after loading and is built with free-function loaders. The `ByteLevel` pre-tokenizer and the processor variants that mlxcel constructs in code are removed, offsets are gone, and the `onig` engine is gone (the only regex feature left is `fancy-regex`). About 48 source files reference `tokenizers::`, including code that builds BPE pipelines and template processors by hand. A change of regex engine can move token boundaries, so the migration needs token-level comparison on real checkpoints. That belongs in its own PR, which also keeps this one's blast radius small.

### 3.2 TypeScript stays on 6.0.3

typescript-eslint 8.76 declares `typescript >=4.8.4 <6.1.0`, and both web projects lint through it (eslint-config-next includes it). Removing typescript-eslint is not an option without losing the TS parser, the strict rule set and the `TSImportType` selector that enforces the Astryx import boundary. ui-common 0.3 holds TypeScript 7 for the same reason.

### 3.3 Spikes are out of scope

The four Cargo roots under `spike/` are standalone evidence workspaces whose results are written up against specific dependency revisions (two are pinned to a cuda-rust git revision). Updating them would make the recorded evidence irreproducible.

## 4. Validation

Run on Apple Silicon because the CI farm was under maintenance: `cargo check --workspace --all-targets --profile test-fast --features metal,accelerate`, `cargo fmt --check`, 394 targeted library tests (structured outputs, GBNF, grammar, WebUI assets, image routes, image orientation, tokenizer), a release `mlxcel-server` build, every WebUI gate (typecheck, lint, tokens, theme selectors, themes, agents, 860 unit tests, 143 Chromium tests, 21 cross-engine tests across Chromium, Firefox and WebKit), the served-CSP spec against the release server in both schemes, `build_bundle.py --verify`, and `webpage/site` lint and build. The single WebKit regression in the engines suite was confirmed absent on the old WebUI before it was fixed.

Not covered: the full Rust gate (`cargo test --workspace`), clippy over the workspace, and the Linux/CUDA and XLA jobs. The Rust change is lockfile-only plus one comment, so the risk is confined to behavior changes inside semver-compatible releases.

## 5. Learning Points

- Cargo feature unification can change a crate's build without touching its manifest. When a lock update adds a dependent that enables features on a crate mlxcel uses directly, check how that crate selects between the features, not only whether it compiles.
- Lazy mounting in a UI library breaks tests that read hidden content. A test that reads an element the user cannot see yet is coupled to the library's mounting policy. Opening the surface as a user would makes the test independent of it.
- `blur()` is not a neutral reset in WebKit. Focusing a known landmark gives every engine the same starting point for the next Tab.
