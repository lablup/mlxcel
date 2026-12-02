// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// WebUI bundle selection for the root build script (issue #3683).
//
// The compiled WebUI bundle is generated into `src/webui/assets/` by
// `scripts/webui/build_bundle.py` (`make webui`) and is not committed. A
// committed placeholder tree in `src/webui/placeholder/` keeps a Node-less
// `cargo build` with the default `webui` feature compiling: it serves a page
// that says the WebUI was not built.
//
// `src/server/webui/assets.rs` reads the chosen directory from
// `MLXCEL_WEBUI_ASSETS_DIR` (both `include_str!` and rust-embed's interpolated
// `#[folder]`) and whether it is the real bundle from
// `MLXCEL_WEBUI_REAL_BUNDLE`.

use std::env;
use std::path::{Path, PathBuf};

/// Files whose presence marks a finished bundle. `build_bundle.py` writes the
/// manifest last, so a build that stopped midway is not taken as complete.
const REQUIRED_FILES: [&str; 3] = [
    "index.html",
    "mlxcel-webui-manifest.json",
    "third-party-licenses.txt",
];

/// Release builds set this so a missing bundle fails instead of shipping the
/// placeholder page.
const REQUIRE_ENV: &str = "MLXCEL_REQUIRE_WEBUI_BUNDLE";

pub fn emit() {
    // `src/webui` holds both trees, so a directory rerun covers a bundle that
    // appears, disappears or is rebuilt, without watching a path that may not
    // exist (a missing path reruns the script on every build).
    println!("cargo:rerun-if-changed=src/webui");
    println!("cargo:rerun-if-changed=build_support/webui_bundle.rs");
    println!("cargo:rerun-if-env-changed={REQUIRE_ENV}");

    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let real = manifest_dir.join("src").join("webui").join("assets");
    let placeholder = manifest_dir.join("src").join("webui").join("placeholder");
    let webui_enabled = env::var_os("CARGO_FEATURE_WEBUI").is_some();

    let chosen = if is_complete(&real) {
        Selection::Real
    } else if webui_enabled && require_bundle() {
        panic!(
            "{REQUIRE_ENV}=1 but the WebUI bundle at {} is missing or incomplete \
             (needs {}); run `make webui` (python3 scripts/webui/build_bundle.py) first",
            real.display(),
            REQUIRED_FILES.join(", ")
        );
    } else {
        if webui_enabled {
            println!(
                "cargo:warning=WebUI bundle not built; embedding the placeholder page from \
                 src/webui/placeholder. Run `make webui` to embed the real WebUI."
            );
        }
        Selection::Placeholder
    };

    let (dir, real_flag) = match chosen {
        Selection::Real => (real, "1"),
        Selection::Placeholder => (placeholder, "0"),
    };
    // Forward slashes keep the path usable inside `concat!` on every host and
    // avoid any escape handling in rust-embed's folder interpolation.
    let dir = dir.to_string_lossy().replace('\\', "/");
    println!("cargo:rustc-env=MLXCEL_WEBUI_ASSETS_DIR={dir}");
    println!("cargo:rustc-env=MLXCEL_WEBUI_REAL_BUNDLE={real_flag}");
}

enum Selection {
    Real,
    Placeholder,
}

fn is_complete(dir: &Path) -> bool {
    REQUIRED_FILES.iter().all(|name| dir.join(name).is_file())
}

fn require_bundle() -> bool {
    env::var(REQUIRE_ENV).is_ok_and(|value| {
        let value = value.trim();
        !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
    })
}
