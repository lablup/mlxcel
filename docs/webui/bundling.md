# Developing the bundled WebUI

[한국어](bundling.ko.md)

## Scope

Issue #1836 supplied the minimal React shell, reproducible static assets, and reusable Rust static router. Issue #1838 now mounts that bundle behind `mlxcel-server --webui` and `mlxcel serve --webui` with the WebUI security wrapper and typed UI API; operational pages still arrive through dependent issues of epic #1834. The shell labels capabilities by their implemented backend status rather than implying that later chat, visualization, download, or rich metrics pages are complete.

The frontend lives in `webui/`, independently of the existing `webpage/` site. `scripts/webui/build_bundle.py` (`make webui`) generates the shipping bundle into `src/webui/assets/`, which is gitignored: the compiled bundle is never committed (issue #3683), so a frontend change produces no tracked diff outside `webui/`. Cargo never runs Node or downloads frontend dependencies. The optional `webui` Cargo feature is enabled by default. `rust-embed` uses `debug-embed`, so development and release artifacts both contain asset bytes rather than reading a source checkout at runtime.

## Which tree Cargo embeds

The root `build.rs` (`build_support/webui_bundle.rs`) picks the tree at compile time:

| `src/webui/assets/` | `MLXCEL_REQUIRE_WEBUI_BUNDLE` | Result |
|---|---|---|
| Has `index.html`, `mlxcel-webui-manifest.json` and `third-party-licenses.txt` | any | Embeds the real bundle |
| Missing or incomplete | unset, empty, `0` or `false` | Embeds the committed placeholder in `src/webui/placeholder/` and prints a cargo warning |
| Missing or incomplete | `1` | Fails the build |

The placeholder `/webui/` page says the WebUI was not built and to run `make webui`; the server and its APIs work normally, and the server logs a warning when it mounts the placeholder. Its manifest has the bundle's schema with `"placeholder": true`, so `manifest_json()` consumers keep working. A Node-less `cargo build` therefore still compiles with the default features. Release builds set `MLXCEL_REQUIRE_WEBUI_BUNDLE=1`, so a release can never ship the placeholder. `build.rs` reruns when anything under `src/webui/` changes, so building or deleting the bundle takes effect on the next `cargo build`. It checks only that the bundle is complete, not that it matches the current frontend sources: rerun `make webui` after a frontend change, or use `make serve-webui`, which rebuilds a missing or stale bundle first.

Existing checkouts: pulling the change that stopped committing the bundle (#3683) deletes the formerly tracked files under `src/webui/assets/`, so the next `cargo build` embeds the placeholder and prints the cargo warning; run `make webui` and rebuild to get the real WebUI back. If `git pull` refuses because `src/webui/assets/` has local changes (a bundle rebuilt but not committed), discard them with `git restore src/webui/assets` first; the bundle is regenerated anyway. Checking out a branch or tag from before #3683 replaces the ignored generated bundle with that commit's tracked copy, and switching back removes it, so run `make webui` again after returning.

## Canonical build pipeline

Run commands from the repository root, with Python 3, Node **26.15.1**, and pnpm **12.31.0** installed:

```bash
pnpm --dir webui install --frozen-lockfile
pnpm --dir webui run typecheck
pnpm --dir webui run lint
pnpm --dir webui run unit
make webui                 # pnpm install + python3 scripts/webui/build_bundle.py
make verify-webui-bundle
```

The Python entry point checks the exact Node/pnpm versions, runs Vite, writes the manifest, and validates the result. Run it (or `make webui`) after changing frontend source or build inputs, then rebuild the Rust binary to embed the result. There is nothing to commit from `src/webui/assets/`. `pnpm --dir webui run build` alone is the lower-level Vite step: it does **not** produce a complete manifest-bearing shipping bundle.

The output directory is replaced only by a rename. Both `make webui` and `--verify` build and validate in a sibling staging directory (`src/webui/.assets-stage-*`, gitignored), then rename an existing `src/webui/assets/` aside, rename the staged tree into place and delete the old one. A failed validation or an interrupted run therefore cannot leave a partial tree at `src/webui/assets/` that `build.rs` would take as complete: the path holds either the previous bundle or nothing (the placeholder is embedded). A run killed outright can leave a staging or `.assets-old-*` directory behind; the next run deletes them.

`python3 scripts/webui/build_bundle.py --check` validates an existing bundle without Node: required files, manifest hashes and sizes, a source digest that matches the current sources, the license notice, and budgets. `make serve-webui` uses it to decide whether to rebuild.

`make verify-webui-bundle` (equivalently `pnpm --dir webui run verify-generated`) performs two clean temporary builds, requires them to be byte-identical, and installs the verified tree into `src/webui/assets/`. Each build rejects missing files, a stale manifest, source maps, local paths, active external origins and exceeded size budgets. It also fails when the committed placeholder's manifest is stale; regenerate it with `python3 scripts/webui/build_bundle.py --write-placeholder-manifest` after editing a placeholder file. It does not install dependencies. Set `WEBUI_BUNDLE_PY=/path/to/python3` when a specific Python interpreter is needed.

CI runs `--verify` in the `webui-bundle` job, and the `webui-installed-artifact` job builds the bundle before compiling the binaries it verifies. The release workflow builds the bundle once in a hosted `build-webui` job with the pinned toolchain, hands it to every platform build as an artifact, builds with `MLXCEL_REQUIRE_WEBUI_BUNDLE=1`, and attaches `mlxcel-webui-manifest.json` to the release.

The manifest records pinned package/toolchain versions, a source digest, per-file SHA-256 and byte/gzip sizes, and bundle budgets. It contains no timestamps or absolute build paths. Generated assets exclude source maps; HTML uses relative asset URLs; no runtime CDN, service worker, SSR, or Node service is required. React, React DOM, and scheduler license text ships in `third-party-licenses.txt`, with repository attribution in `NOTICE`.

| Budget | Maximum |
|---|---:|
| Initial JavaScript, gzip | 384 KiB |
| Total JavaScript, gzip | 700 KiB |
| All embedded assets, including manifest | 5 MiB |

Read `src/webui/assets/mlxcel-webui-manifest.json` after a build, or the manifest attached to a release, for current measurements; do not copy a previous bundle's measurements into a new PR. Later chat/visualization owners must preserve these limits with lazy loading when necessary.

## Rust feature and router boundary

```bash
# Apple Silicon shipping build: includes the WebUI feature by default.
cargo build --release --features metal,accelerate
# Omit WebUI while retaining the normally default-on surgery feature.
cargo build --release --no-default-features --features metal,accelerate,surgery
# Explicitly select WebUI without other default features.
cargo build --release --no-default-features --features metal,accelerate,webui
# Linux/CUDA uses its existing backend prerequisite/toolchain.
cargo build --release --features cuda
```

`mlxcel::server::webui::router::<S>()` returns a router whose routes already include `/webui`. Merge it at the root, or nest it once under the **validated server API prefix**, not under a second `/webui`. The parent router retains its root health and inference routes. `/webui` redirects to `/webui/`; the shell's `#models`-style navigation stays client-side. A missing static path returns 404 rather than an HTML fallback that could hide an API-routing error.

Static responses support GET/HEAD and conditional ETags; other methods return 405 with `Allow: GET, HEAD`. HTML, the manifest and `theme-bootstrap.js` (the pre-mount theme script copied from `webui/public/`, the one script without a content hash) revalidate; content-hashed assets may be cached immutably. The router rejects encoded/traversal path spellings and sets same-origin CSP, `nosniff`, and no-referrer headers on ordinary, error, redirect, and 304 responses. This static policy does not replace the later Host/Origin/authentication checks on administrative APIs.

## Testing static assets and production startup separately

```bash
pnpm --dir webui exec playwright install chromium
pnpm --dir webui run browser
cargo test --profile test-fast --features metal,accelerate server::webui::assets::assets_tests
cargo run --example webui_static_harness --features metal,accelerate
```

The asset tests run against whichever tree was embedded. Routing, header and path-security tests run in both modes; the hashed-asset cache test needs the real bundle and returns early on the placeholder, so build the bundle first to run it in full.

The browser command starts a Vite preview server and checks the scaffold. It is **not** a production-server, Safari, authentication, or real-model acceptance test. The static harness prints its loopback address and serves `/webui/` alongside stub health/model routes; it remains useful for relocation and embedding checks, but it is not evidence that `mlxcel-server --webui` startup, generated terminal credentials, Host/Origin/Fetch-Metadata checks, or model-free catalog access work. Validate those through the production binaries and mounted routes.

Relocated-artifact validation must separately build development and release harness artifacts, move them outside the checkout, make source asset directories and `node_modules` inaccessible, and prohibit external network access while retaining loopback HTTP. Fetch the shell, manifest, JavaScript, and CSS from each moved artifact. Account for existing MLX dynamic-library/Metal-resource requirements separately: proving embedded WebUI independence does not prove that all MLX runtime resources are embedded. Record actual execution evidence and unavailable feature/backend gates rather than treating these instructions as completed tests.
