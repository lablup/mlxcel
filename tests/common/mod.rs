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

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// Custom-kernel launches and PTX cache layout helpers for the CUDA JIT disk
/// cache tests. Most targets that include `tests/common` use none of it.
#[cfg(feature = "cuda")]
#[allow(dead_code)]
pub mod cuda_kernels;

/// Where a real-model test finds its checkpoint.
///
/// Every caller treats a missing directory as "skip this test", so pointing at
/// the wrong root does not fail: it turns the test into a no-op that still
/// reports `ok`. That is what happened when the store was consolidated under
/// `models/mlx/`, with checkpoints over 120GB split into `models/mlx-big/`.
/// Measured on the M1 Ultra tree afterwards, none of the 30 distinct names used
/// across `tests/` resolved under a bare `models/<name>`, so every real-model
/// integration test in the repository was skipping while the suite stayed
/// green. `tests/mamba2_hybrid_finite.rs` was among them, which is how a NaN
/// guard written in #1718 came to cover nothing on either machine.
///
/// The roots are searched in order and the first hit wins. Set
/// `MLXCEL_REQUIRE_MODELS=1` to make a name that resolves nowhere panic instead
/// of returning a path that does not exist, so a local gate run cannot pass by
/// skipping everything. CI has no checkpoints and leaves the variable unset,
/// keeping the skip behaviour there.
/// Apply the MLX CUDA cache capacities every shipped binary sets at the top of
/// `main()` (`src/main.rs`): the CUDA graph cache (#818) and the cuDNN SDPA
/// plan cache (#1799). MLX reads them once, on its first CUDA use, so an
/// in-process model test must call this before `initialize_runtime()`; without
/// it the process runs MLX's bare defaults, whose lifetime-miss abort a long
/// speculative test can reach where the server never runs. Each call is a
/// no-op when the variable is already set, so calling it from every test is
/// safe and an operator override still wins.
#[allow(dead_code)]
pub fn apply_server_mlx_cache_defaults() {
    mlxcel_core::hardware::apply_cuda_graph_cache_default();
    mlxcel_core::hardware::apply_cuda_sdpa_cache_default();
}

/// The checkpoint roots `repo_model_dir` searches, in order.
fn model_roots() -> Vec<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut roots: Vec<PathBuf> = ["models", "models/mlx", "models/mlx-big"]
        .iter()
        .map(|r| manifest_dir.join(r))
        .collect();
    if let Some(parent) = manifest_dir.parent() {
        roots.push(parent.join("mlxcel-internal").join("models"));
        roots.push(parent.join("mlxcel-internal").join("models").join("mlx"));
    }
    roots
}

#[allow(dead_code)]
pub fn repo_model_dir(name: &str) -> PathBuf {
    repo_model_dir_any(&[name])
}

/// `repo_model_dir` over several acceptable checkpoint names: each name is
/// tried against every root before the next name, so the first name has
/// priority wherever it lives. Use it when one test can run on any of a few
/// equivalent checkpoints that different machines store under different names
/// (`llama-3.2-1b-instruct-4bit` in most of `tests/`, `llama-3.2-1b-4bit` on
/// the GB10 host, issue #1558). `MLXCEL_REQUIRE_MODELS` panics only when no
/// name resolves anywhere.
#[allow(dead_code)]
pub fn repo_model_dir_any(names: &[&str]) -> PathBuf {
    assert!(
        !names.is_empty(),
        "repo_model_dir_any needs at least one checkpoint name"
    );
    let roots = model_roots();
    for name in names {
        for root in &roots {
            let candidate = root.join(name);
            if candidate.exists() {
                return candidate;
            }
        }
    }

    if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
        panic!(
            "MLXCEL_REQUIRE_MODELS is set and checkpoint {} resolves nowhere. Tried: {}",
            names
                .iter()
                .map(|n| format!("{n:?}"))
                .collect::<Vec<_>>()
                .join(" or "),
            names
                .iter()
                .flat_map(|n| roots.iter().map(move |r| r.join(n).display().to_string()))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    // Unchanged fallback: the caller's `exists()` check turns this into a skip.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join(names[0])
}

/// Candidate locations for one of the crate's binaries, most authoritative
/// first, each labelled with where the path came from so a failure is
/// diagnosable from the panic message alone.
///
/// The list is deliberately short, and every entry is a signal cargo itself
/// produces. What used to be here, `<manifest>/target/<profile>/<name>`, is
/// gone: it is wrong whenever `CARGO_TARGET_DIR` is set, which is how every
/// test in `tests/cli_help_consistency.rs` came to fail on CI with `No such
/// file or directory` while passing locally (issue #962). `release.yml` and
/// `nightly-verify.yml` both set it to `$HOME/.cargo-target/mlxcel` so the
/// self-hosted runner keeps a warm build cache outside the checkout. It is
/// also silently wrong under `--target`, where the binaries live under an
/// extra triple segment it cannot know, and its `cfg!(debug_assertions)`
/// profile guess is only a proxy for the real profile name. A candidate that
/// can hand back a stale binary from an unrelated build is worse than no
/// candidate at all.
///
/// The runtime environment is deliberately not consulted either. Cargo never
/// sets `CARGO_BIN_EXE_*` at test runtime, so the previous `var_os` lookup was
/// dead code, and honouring it would let a stale exported value win over the
/// binary cargo just built, which is the same shape as the bug this ordering
/// exists to fix.
fn binary_path_candidates(name: &str) -> Vec<(&'static str, PathBuf)> {
    let mut candidates: Vec<(&'static str, PathBuf)> = Vec::new();

    // 1. The compile-time path cargo hands every integration test target. It
    //    already accounts for the profile, the target triple, and
    //    `CARGO_TARGET_DIR`, and cargo builds the binary before running the
    //    test, so for the binaries named here it is authoritative and needs no
    //    reconstruction. This is the same mechanism `tests/surgery_cli.rs` and
    //    `tests/lang_bias.rs` already use directly.
    let compile_time: Option<&'static str> = match name {
        "mlxcel" => Some(env!("CARGO_BIN_EXE_mlxcel")),
        "mlxcel-server" => Some(env!("CARGO_BIN_EXE_mlxcel-server")),
        "mlxcel-bench-decode" => Some(env!("CARGO_BIN_EXE_mlxcel-bench-decode")),
        _ => None,
    };
    if let Some(path) = compile_time {
        candidates.push(("CARGO_BIN_EXE_* (compile time)", PathBuf::from(path)));
    }

    // 2. Derived from this test binary's own location, covering any binary not
    //    named above. Integration tests link into
    //    `<target-dir>/[<triple>/]<profile>/deps/`, so the directory holding
    //    the package binaries is two levels up. The `deps` check enforces that
    //    layout rather than assuming it: a test binary running from a copied
    //    location (a nextest archive, an extracted CI artifact) must not spawn
    //    whatever sibling file happens to share the binary's name.
    let derived_profile_dir = std::env::current_exe().ok().and_then(|test_exe| {
        test_exe
            .parent()
            .filter(|deps| deps.file_name() == Some(OsStr::new("deps")))
            .and_then(Path::parent)
            .map(Path::to_path_buf)
    });
    if let Some(profile_dir) = derived_profile_dir {
        candidates.push(("derived from current_exe()", profile_dir.join(name)));
    }

    candidates
}

/// Resolve one of the crate's binaries, returning both the path and a report
/// of how it was chosen.
///
/// Both halves come from a single pass over the candidates, so the report can
/// never contradict the choice it is explaining, and the caller stats the
/// filesystem once rather than twice.
#[allow(dead_code)]
pub fn resolve_repo_binary(name: &str) -> (PathBuf, String) {
    let candidates = binary_path_candidates(name);
    let selected = candidates
        .iter()
        .position(|(_, path)| path.exists())
        .or(if candidates.is_empty() { None } else { Some(0) });

    let mut report = format!("binary resolution for {name:?}:\n");
    if candidates.is_empty() {
        report.push_str(
            "  (no candidate: this binary is not one the helper names, and the \
             running test binary is not inside a cargo `deps` directory)\n",
        );
    }
    for (index, (source, path)) in candidates.iter().enumerate() {
        let state = if path.exists() { "exists" } else { "missing" };
        let marker = if Some(index) == selected {
            " <- selected"
        } else {
            ""
        };
        report.push_str(&format!(
            "  [{state}] {source}: {}{marker}\n",
            path.display()
        ));
    }
    report.push_str(&match std::env::var_os("CARGO_TARGET_DIR") {
        Some(dir) => format!(
            "  CARGO_TARGET_DIR is set to {}",
            PathBuf::from(dir).display()
        ),
        None => "  CARGO_TARGET_DIR is unset".to_string(),
    });

    let path = selected
        .map(|index| candidates[index].1.clone())
        // Nothing to go on. Hand back a path that deliberately does not exist,
        // so the caller's spawn fails with this report attached, rather than a
        // bare name, which would be resolved through `PATH`.
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(name)
        });
    (path, report)
}

/// Path to one of the crate's binaries.
///
/// Returns the first candidate that exists, and otherwise the most
/// authoritative one. It still returns a path unconditionally, so the
/// `if !binary.exists() { skip }` guards in the real-model integration tests
/// keep compiling and behaving the same way. Callers that spawn without such a
/// guard should use [`resolve_repo_binary`] and put the report in their panic.
#[allow(dead_code)]
pub fn repo_binary_path(name: &str) -> PathBuf {
    resolve_repo_binary(name).0
}

/// Logged by the server once its listener is bound, followed by the bound
/// `http://host:port` address (`server::startup::log_endpoints`).
#[allow(dead_code)]
pub const LISTEN_LOG: &str = "Starting mlxcel server on ";

/// The base URL the server announced for its bound listener, once it has.
#[allow(dead_code)]
pub fn announced_base(log: &str) -> Option<String> {
    let line = log.lines().find_map(|line| {
        line.split_once(LISTEN_LOG)
            .map(|(_, address)| address.trim().to_string())
    })?;
    // Strip any ANSI colour codes a log formatter appended.
    let address: String = line
        .split('\u{1b}')
        .next()
        .unwrap_or_default()
        .trim()
        .to_string();
    address.starts_with("http://").then_some(address)
}

#[allow(dead_code)]
pub fn extract_generated_body(stdout: &str) -> Option<&str> {
    let start = stdout.rfind("Generating...\n")?;
    let start = start + "Generating...\n".len();
    let rest = &stdout[start..];
    let end = rest.find("\n\n[")?;
    Some(&rest[..end])
}

/// A fresh random cluster secret shared by every pipeline role of one test
/// (#2637). Nothing is committed: each run generates its own.
#[allow(dead_code)]
pub fn test_cluster_auth() -> std::sync::Arc<mlxcel::distributed::ClusterAuth> {
    std::sync::Arc::new(mlxcel::distributed::ClusterAuth::new(
        &mlxcel::distributed::ClusterSecret::random(),
    ))
}

/// A fresh random cluster secret written to a temporary file, for tests that
/// launch disaggregated, pipeline, or router roles as real `mlxcel-server`
/// processes (#2655). Every role of one test gets the same file through
/// `--cluster-secret-file`; an in-test transport that talks to those roles
/// takes [`Self::auth`]. The file is deleted with the value. Nothing is
/// committed: each test run generates its own secret.
///
/// The file holds 64 hex characters, like `openssl rand -hex 32`, and a
/// spawned server uses those characters verbatim as the key
/// (`ClusterSecret::from_file`). [`Self::secret`] and [`Self::auth`] are built
/// from the same bytes, so an in-test client and the spawned roles always
/// derive the same key (#2695).
#[allow(dead_code)]
pub struct TestClusterSecretFile {
    _dir: tempfile::TempDir,
    path: PathBuf,
    secret: mlxcel::distributed::ClusterSecret,
}

#[allow(dead_code)]
impl TestClusterSecretFile {
    pub fn new() -> Self {
        let dir = tempfile::tempdir().expect("temp dir for the test cluster secret");
        let path = dir.path().join("cluster.secret");
        let contents = mlxcel::distributed::ClusterSecret::random().to_hex();
        // Owner-only from the moment it exists, as an operator's secret file
        // should be, so spawned roles do not warn about a group- or
        // world-readable secret.
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = options
            .open(&path)
            .expect("create the test cluster secret file");
        std::io::Write::write_all(&mut file, contents.as_bytes())
            .expect("write the test cluster secret");
        drop(file);
        let secret = mlxcel::distributed::ClusterSecret::from_bytes(contents.into_bytes())
            .expect("a 64-character hex string is a valid cluster secret");
        Self {
            _dir: dir,
            path,
            secret,
        }
    }

    /// Path to pass as `--cluster-secret-file`.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The same path as a `&str` argument for `Command::args`.
    pub fn path_arg(&self) -> &str {
        self.path.to_str().expect("temp dir paths are valid UTF-8")
    }

    /// The secret exactly as a spawned server resolves it from [`Self::path`].
    pub fn secret(&self) -> &mlxcel::distributed::ClusterSecret {
        &self.secret
    }

    /// The authenticator an in-test transport uses to talk to the spawned
    /// roles.
    pub fn auth(&self) -> std::sync::Arc<mlxcel::distributed::ClusterAuth> {
        std::sync::Arc::new(mlxcel::distributed::ClusterAuth::new(&self.secret))
    }
}

#[allow(dead_code)]
impl Default for TestClusterSecretFile {
    fn default() -> Self {
        Self::new()
    }
}
