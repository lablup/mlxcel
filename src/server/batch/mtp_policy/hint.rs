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

//! The adaptive MTP policy's persisted per-pairing hint (issue #333): the
//! pairing key and hardware label, the on-disk hint, its store, and the
//! environment overrides that pin or disable the policy.

use super::*;

// ── Pairing key + hardware label ──────────────────────────────────────────────

/// Identity of a (target, drafter, hardware, block_size) pairing. The persisted
/// hint is keyed on this; the file name is a hash so model basenames never have
/// to be filesystem-safe, and the readable fields are stored inside the file.
///
/// `block_size` (K) is included because acceptance length and verify latency
/// both depend on K: a verdict profiled at K=8 must not be reused at K=4 (or
/// vice versa). Changing `--draft-block-size` / `MLXCEL_DRAFT_BLOCK_SIZE`
/// therefore produces a different key and triggers a fresh profiling window.
/// See [`crate::cli::speculative_args::resolve_draft_block_size`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PolicyKey {
    pub(super) target: String,
    pub(super) drafter: String,
    pub(super) hardware: String,
    pub(super) block_size: u32,
}

impl PolicyKey {
    pub(crate) fn new(target: String, drafter: String, hardware: String, block_size: u32) -> Self {
        Self {
            target,
            drafter,
            hardware,
            block_size,
        }
    }

    /// Human-readable key (`target|drafter|hardware|K{block_size}`) for logs
    /// and the stored hint body.
    #[must_use]
    pub(crate) fn display(&self) -> String {
        format!(
            "{}|{}|{}|K{}",
            self.target, self.drafter, self.hardware, self.block_size
        )
    }

    /// Stable short hash used as the hint file stem.
    #[must_use]
    pub(crate) fn hash(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.display().as_bytes());
        let digest = hasher.finalize();
        // 16 hex chars (8 bytes) is ample to avoid collisions across the
        // handful of pairings a host ever profiles.
        digest[..8].iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// Coarse hardware-class label used as the `hardware` component of [`PolicyKey`].
///
/// Apple hosts keep the generation-plus-core spelling, e.g. `"M5-16c"` /
/// `"M1-20c"`. That form is the #165 discriminator (M1 Max vs M1 Ultra) and is
/// byte-stable so existing Apple profiles keep loading.
///
/// Non-Apple hosts used to collapse to `"Unknown-0c"` (`silicon_gen` is
/// `Unknown` and `gpu_core_count` is 0 on every CUDA and ROCm host), so a
/// verdict profiled on one backend was loaded on the other. The label now
/// prefixes the GPU backend (`cuda` / `rocm`) and, when the backend publishes
/// one, the device architecture, e.g. `"cuda-Unknown-0c"` /
/// `"rocm-gfx1151-Unknown-0c"` (issue #1887).
///
/// Hint files written under the old `"Unknown-0c"` spelling are not migrated.
/// The stored `hardware` field is the ambiguous string and records no vendor,
/// so any mapping would be a guess, and a wrong guess reuses a cross-vendor
/// verdict. A new spelling hashes to a different path, [`PolicyStore::load`]
/// returns `None`, and the host re-profiles once. Orphaned files are left in
/// the cache directory; sweeping them is not a load-path side effect.
#[must_use]
pub(crate) fn hardware_label() -> String {
    hardware_label_for(mlxcel_core::hardware::get_hardware())
}

/// Test seam: same spelling as [`hardware_label`], driven by injected
/// capabilities so a CUDA-vs-ROCm key split can be asserted on every backend.
#[must_use]
pub(crate) fn hardware_label_for(hw: &mlxcel_core::hardware::HardwareCapabilities) -> String {
    let class = format!("{}-{}c", hw.silicon_gen, hw.gpu_core_count);
    // Generation detection can fail on Apple hosts (or a future chip).
    // Preserve their persisted spelling based on vendor, not generation.
    if hw.vendor == mlxcel_core::hardware::GpuVendor::Apple {
        return class;
    }
    // Backend tags rather than `GpuVendor` Debug names: the cache key is a
    // host/backend identity (CUDA vs ROCm), which is what #1887 splits.
    // `GpuVendor` is `#[non_exhaustive]`; an unnamed vendor still needs its
    // own prefix, so the wildcard is `unknown` rather than a panic.
    let backend = match hw.vendor {
        mlxcel_core::hardware::GpuVendor::Nvidia => "cuda",
        mlxcel_core::hardware::GpuVendor::Amd => "rocm",
        mlxcel_core::hardware::GpuVendor::Apple => "metal",
        _ => "unknown",
    };
    match hw.device_architecture.as_deref() {
        Some(arch) if !arch.is_empty() => format!("{backend}-{arch}-{class}"),
        _ => format!("{backend}-{class}"),
    }
}

// ── Persisted hint ────────────────────────────────────────────────────────────

/// The enable/decline verdict as persisted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Enable,
    Decline,
}

impl Verdict {
    #[must_use]
    pub fn from_run(run: bool) -> Self {
        if run {
            Verdict::Enable
        } else {
            Verdict::Decline
        }
    }

    #[must_use]
    pub fn runs(self) -> bool {
        matches!(self, Verdict::Enable)
    }
}

/// On-disk hint. Deliberately coarse: a verdict, the coarse acceptance rate,
/// and the sample count, plus the readable key fields for debuggability. No
/// prompt data, no token ids, nothing request-identifying.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PolicyHint {
    pub version: u32,
    pub target: String,
    pub drafter: String,
    pub hardware: String,
    /// Draft block size (K) profiled under. A hint is only loaded when the
    /// current K matches; changing block size re-profiles.
    pub block_size: u32,
    pub verdict: Verdict,
    /// Coarse measured acceptance rate, rounded to two decimals.
    pub acceptance_rate: f64,
    /// Qualifying samples behind the verdict.
    pub samples: usize,
    /// Whether the target's verify block ran the measured batched plan when
    /// the verdict settled (issue #3960). A hint is only reused when the
    /// current value matches; a different plan re-profiles.
    pub verify_batches_weight_reads: bool,
}

impl PolicyHint {
    pub(super) fn new(
        key: &PolicyKey,
        verdict: Verdict,
        acceptance_rate: f64,
        samples: usize,
        verify_batches_weight_reads: bool,
    ) -> Self {
        Self {
            version: HINT_VERSION,
            target: key.target.clone(),
            drafter: key.drafter.clone(),
            hardware: key.hardware.clone(),
            block_size: key.block_size,
            verdict,
            // Round to two decimals so the persisted value stays coarse.
            acceptance_rate: (acceptance_rate * 100.0).round() / 100.0,
            samples,
            verify_batches_weight_reads,
        }
    }
}

// ── Persistence store ─────────────────────────────────────────────────────────

/// Reads and writes per-pairing hints. `dir == None` (no resolvable cache
/// root) makes persistence a silent no-op; the policy still works in-memory
/// for the session.
#[derive(Debug, Clone)]
pub(crate) struct PolicyStore {
    pub(super) dir: Option<PathBuf>,
}

impl PolicyStore {
    /// Resolve the store under the mlxcel cache root
    /// (`${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/mtp-policy`).
    #[must_use]
    pub(crate) fn from_cache_root() -> Self {
        Self {
            dir: mlxcel_core::cache_root().map(|root| root.join(HINT_SUBDIR)),
        }
    }

    /// Construct a store rooted at an explicit directory (test injection).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_dir(dir: Option<PathBuf>) -> Self {
        Self { dir }
    }

    /// The store [`MtpPolicy::initialize`] hands a pairing: none for a
    /// known-slower verify (issue #4336) that `MLXCEL_ENABLE_MTP_B1` does
    /// not pin, which settles without restoring or writing a verdict, so a
    /// hint left by an earlier profiling run is not read (nor logged as
    /// loaded); the cache root otherwise.
    ///
    /// Used by: [`MtpPolicy::initialize`].
    #[must_use]
    pub(crate) fn for_pairing(
        verify_slower_than_decode: Option<&'static str>,
        force: Option<bool>,
    ) -> Self {
        if verify_slower_than_decode.is_some() && force.is_none() {
            Self { dir: None }
        } else {
            Self::from_cache_root()
        }
    }

    fn hint_file(&self, key: &PolicyKey) -> Option<PathBuf> {
        self.dir
            .as_ref()
            .map(|dir| dir.join(format!("{}.json", key.hash())))
    }

    /// Load a stored hint for `key`, or `None` when there is no usable hint
    /// (missing file, unreadable, unparseable, wrong version, key mismatch from
    /// a hash collision, or a block_size mismatch meaning the hint was profiled
    /// under a different K and must not be reused).
    #[must_use]
    pub(crate) fn load(&self, key: &PolicyKey) -> Option<PolicyHint> {
        let path = self.hint_file(key)?;
        let raw = std::fs::read_to_string(&path).ok()?;
        let hint: PolicyHint = serde_json::from_str(&raw).ok()?;
        if hint.version != HINT_VERSION
            || hint.target != key.target
            || hint.drafter != key.drafter
            || hint.hardware != key.hardware
            || hint.block_size != key.block_size
        {
            return None;
        }
        Some(hint)
    }

    /// Persist a hint. Best-effort: creates the directory, writes to a
    /// temporary file, and renames it into place (atomic on the same volume).
    /// One file per pairing, so concurrent writers for different pairings
    /// never contend. Returns the IO error for the caller to log; never
    /// panics. On rename failure the temporary file is cleaned up so no
    /// orphaned `.tmp.<pid>` files accumulate.
    pub(crate) fn save(&self, hint: &PolicyHint) -> std::io::Result<()> {
        let Some(dir) = self.dir.clone() else {
            return Ok(());
        };
        let key = PolicyKey::new(
            hint.target.clone(),
            hint.drafter.clone(),
            hint.hardware.clone(),
            hint.block_size,
        );
        let Some(path) = self.hint_file(&key) else {
            return Ok(());
        };
        std::fs::create_dir_all(&dir)?;
        let body = serde_json::to_string_pretty(hint)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = dir.join(format!("{}.json.tmp.{}", key.hash(), std::process::id()));
        std::fs::write(&tmp, body.as_bytes())?;
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }
}

// ── Environment overrides ─────────────────────────────────────────────────────

/// Values that read as "off" for the boolean env knobs, matching the existing
/// `mtp_b1_default` convention.
fn env_is_off(value: &str) -> bool {
    matches!(value, "0" | "false" | "FALSE" | "no" | "off")
}

/// Parse `MLXCEL_ENABLE_MTP_B1` into a manual force: `Some(true)` forces MTP
/// on, `Some(false)` forces it off, `None` leaves the decision adaptive.
#[must_use]
pub(crate) fn parse_force_override(value: Option<&str>) -> Option<bool> {
    value.map(|v| !env_is_off(v))
}

/// Whether the adaptive policy is enabled. Defaults on; `MLXCEL_MTP_ADAPTIVE`
/// set to an off value restores the pre-#333 pure-static gates.
#[must_use]
pub(crate) fn adaptive_enabled(value: Option<&str>) -> bool {
    value.map(|v| !env_is_off(v)).unwrap_or(true)
}
