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

//! Hardware-dependent default for the speculative draft block width
//! (issue #1797).
//!
//! The flat per-kind default in [`super::speculative_args`] resolves with no
//! device or quantization input, so on GB10 a Qwen 3.5 DFlash pairing served
//! at the effective default of 16 runs 41.88 to 41.97 tok/s against classic
//! decode's 57.98 to 58.71, while the same pairing at width 4 runs 67.22 to
//! 67.91 (`docs/benchmark_results/versions/v0.8.0.md#draft-block-width-default-gb10-2026-09-20`,
//! following `dflash-verify-fixed-cost-gb10-2026-09-11.md`). The throughput
//! was there, it was just unreachable without the operator passing
//! `--draft-block-size` by hand.
//!
//! This module owns the narrow fix: a **default only**, keyed on the pair
//! (running compute capability, target quantization path) that actually
//! selects the CUDA kernel the verify block runs on. It never overrides
//! anything. `--draft-block-size`, `MLXCEL_DRAFT_BLOCK_SIZE` and
//! `LLAMA_ARG_DRAFT_BLOCK_SIZE` all resolve ahead of it, and so does a
//! drafter checkpoint that declares its own width (DSpark, Muse Glimmer).
//!
//! ## Why the width is a function of the quantization mode
//!
//! Two kernel boundaries in the pinned MLX tree, at different row counts,
//! and only one of them is on every path.
//!
//! 1. **Accumulator width.** `dispatch_multirow_width`
//!    (`src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/quantized/qmm/qmv.cu`)
//!    instantiates exactly three compile-time widths, 2, 4 and `Cap = 8`, so
//!    a 5, 6 or 7 row verify takes the 8-wide instantiation and pays its
//!    register cost without using the extra rows. This boundary exists only
//!    on the affine `qmv` path: `fp_qmv.cu` has no multirow accumulator
//!    dispatch at all, and its `rows_per_block = 8` tiles output rows rather
//!    than input rows.
//! 2. **Kernel family switch.** `if (can_use_qmv && (M * B < 8))`
//!    (`quantized.cpp`) hands 8 rows and up to `qmm_sm80`, which costs about
//!    3.5x the single-row `qmv` and is flat from 8 to 16. This boundary is on
//!    both paths.
//!
//! An NVFP4 target routes through `supports_fp_qmv` to `fp_qmv` rather than
//! `qmv`, so it sees boundary 2 without boundary 1 and can have a genuinely
//! different optimum. That is why this is a table rather than a constant, and
//! why an entry is only ever added from a committed measurement.
//!
//! ## Re-measurement condition
//!
//! Every entry in [`measured_default_block_size`] was measured against MLX
//! pin `81ba1c6a` (`src/lib/mlxcelverse/CMakeLists.txt`). If a later pin adds a
//! multirow instantiation between 4 and 8, widens `supports_fp_qmv`, or moves
//! the `M * B < 8` family switch, boundary 1 or 2 moves and the seeded widths
//! have to be re-measured against the new pin. This mirrors the way
//! `mlxcel_core::hardware::cuda_graph_cache_default` records the condition
//! under which its own workaround can be withdrawn.
//!
//! Used by: [`super::speculative_args::resolve_draft_block_size`].

use std::path::Path;

use mlxcel_core::drafter::DrafterKind;

/// The target checkpoint's quantization path, at the granularity that
/// decides which CUDA quantized-matmul kernel family a verify block runs on.
///
/// This is deliberately coarser than
/// [`mlxcel_core::layers::SUPPORTED_QUANTIZATION_MODES`]: the only
/// distinction the block-width policy can act on is whether the target
/// reaches `fp_qmv` (NVFP4) or `qmv` / `qmm_sm80` (affine), because those two
/// have different row boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum TargetQuantization {
    /// MLX affine quantization: a `.scales` plus `.biases` plane, declared as
    /// `mode: "affine"` or left implicit next to `bits` and `group_size`.
    /// Routes to `qmv` (below 8 rows) and `qmm_sm80` (8 rows and up).
    Affine,
    /// NVFP4, either MLX-native (`mode: "nvfp4"`) or a ModelOpt /
    /// compressed-tensors `nvfp4-pack-quantized` export. On compute
    /// capability 10 and later `supports_fp_qmv` accepts it and `call_qmv`
    /// routes to `fp_qmv`, which has no multirow accumulator dispatch.
    Nvfp4,
    /// A checkpoint mlxcel can read whose quantization is neither of the
    /// above: `mxfp4`, `mxfp8`, block-scaled fp8, or no quantization at all.
    /// Distinct from [`Self::Unknown`] so a future entry can be seeded for
    /// one of these without re-deriving why it was skipped.
    Other,
    /// The target's `config.json` was missing, unreadable, or not JSON. The
    /// policy has nothing to key on and the caller takes the flat fallback.
    #[default]
    Unknown,
}

/// Where a resolved draft block width came from.
///
/// Carried alongside the width so the worker's startup log can say whether
/// an operator override, a drafter checkpoint, a measured hardware default,
/// or the flat per-kind constant produced it. Without this an operator
/// reading `block_size = 4` cannot tell a measured default from a flag they
/// forgot they had exported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockSizeSource {
    /// `--draft-block-size`, `MLXCEL_DRAFT_BLOCK_SIZE` or
    /// `LLAMA_ARG_DRAFT_BLOCK_SIZE`. Always wins.
    Override,
    /// The drafter checkpoint declared its own width; the `&'static str`
    /// names which peek matched.
    DrafterCheckpoint(&'static str),
    /// A measured per-device, per-quantization default from
    /// [`measured_default_block_size`], carrying the two keys it matched on.
    MeasuredHardwareDefault {
        /// The running CUDA compute capability the entry matched.
        capability: Option<(u32, u32)>,
        /// The target quantization classification the entry matched.
        quantization: TargetQuantization,
    },
    /// The flat per-kind constant, which is what every unmeasured host and
    /// quantization path takes, carrying the two keys that found no entry.
    KindDefault {
        /// The running CUDA compute capability, `None` off CUDA.
        capability: Option<(u32, u32)>,
        /// What the target's `config.json` declared, or
        /// [`TargetQuantization::Unknown`] when it could not be read.
        quantization: TargetQuantization,
    },
}

impl BlockSizeSource {
    /// One-line reason for the startup log.
    ///
    /// The two policy arms name the inputs they were keyed on rather than
    /// saying only that a default applied. Without that, a log reading
    /// "per-kind default" cannot distinguish an unmeasured device from a
    /// target whose `config.json` could not be read, and those call for
    /// different actions.
    #[must_use]
    pub fn reason(self) -> String {
        match self {
            Self::Override => "operator override".to_string(),
            Self::DrafterCheckpoint(which) => which.to_string(),
            Self::MeasuredHardwareDefault {
                capability,
                quantization,
            } => format!(
                "measured default for {} with {}",
                describe_capability(capability),
                describe_quantization(quantization)
            ),
            Self::KindDefault {
                capability,
                quantization,
            } => format!(
                "per-kind default, no measurement for {} with {}",
                describe_capability(capability),
                describe_quantization(quantization)
            ),
        }
    }
}

/// How a compute capability reads in a log line.
fn describe_capability(capability: Option<(u32, u32)>) -> String {
    match capability {
        Some((major, minor)) => format!("sm_{major}{minor}"),
        None => "no CUDA device".to_string(),
    }
}

/// How a quantization classification reads in a log line. `Other` and
/// `Unknown` are deliberately different sentences: one is a checkpoint this
/// policy has no entry for, the other is a checkpoint it could not read.
fn describe_quantization(quantization: TargetQuantization) -> &'static str {
    match quantization {
        TargetQuantization::Affine => "an affine-quantized target",
        TargetQuantization::Nvfp4 => "an NVFP4 target",
        TargetQuantization::Other => "a target quantized neither affine nor NVFP4",
        TargetQuantization::Unknown => "a target whose config.json could not be read",
    }
}

/// A resolved draft block width together with what produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedBlockSize {
    /// The effective `--draft-block-size` in tokens.
    pub width: u32,
    /// What produced [`Self::width`].
    pub source: BlockSizeSource,
}

impl ResolvedBlockSize {
    /// Log-ready summary, e.g. `4 (measured default for this device and
    /// quantization)`.
    #[must_use]
    pub fn describe(&self) -> String {
        format!("{} ({})", self.width, self.source.reason())
    }
}

/// The measured draft block width for a (drafter kind, device, target
/// quantization) combination, or `None` when nothing has been measured.
///
/// Pure: every input is passed in, nothing is read from the environment or
/// the device here, so every arm is unit-testable without CUDA. `None` is
/// not an error; it is the normal answer on every host and quantization path
/// this project has not swept, and the caller then takes the unchanged flat
/// per-kind default.
///
/// The table:
///
/// | drafter kind | compute capability | target quantization | width | record |
/// |---|---|---|---|---|
/// | DFlash | 12.1 (GB10) | affine | 4 | `draft-block-width-default-gb10-2026-09-20.md` |
///
/// Widths below 2 are unreachable by construction: the DFlash round loop
/// breaks out at `bs <= 1` (`round_loop.rs`), which would silently disable
/// speculation rather than narrow it, so no entry may be 0 or 1. The
/// `measured_defaults_never_disable_speculation` test enforces that over the
/// whole table rather than trusting review.
///
/// Used by: [`resolve_measured_block_size`].
#[must_use]
pub fn measured_default_block_size(
    kind: DrafterKind,
    cuda_compute_capability: Option<(u32, u32)>,
    target_quantization: TargetQuantization,
) -> Option<u32> {
    // The MTP default is a separate constant with its own upstream provenance
    // and was not swept here, so MTP and the auto-detected InternalMtp keep
    // the flat per-kind value.
    if kind != DrafterKind::Dflash {
        return None;
    }
    let (major, minor) = cuda_compute_capability?;
    match (major, minor, target_quantization) {
        // GB10 (sm_121, DGX Spark), affine target. Served, n = 3 per arm,
        // classic bracketing the widths at both ends: width 4 runs 67.22 to
        // 67.91 tok/s against classic's 57.98 to 58.71 and the flat default's
        // 41.88 to 41.97, all three ranges disjoint. Width 3 measured slightly
        // faster still in that session and slightly slower in #1782's, so the
        // peak inside the 2-to-4 plateau is not stable across sessions and 4
        // is the value both records support.
        //
        // NVFP4 was measured on the same host in the same session and has no
        // entry: the Laguna pairing's own block-versus-chain probe declines at
        // every width, so an unmodified server never speculates there however
        // the default resolves. See the record for the mechanism arm.
        (12, 1, TargetQuantization::Affine) => Some(4),
        _ => None,
    }
}

/// Apply [`measured_default_block_size`], returning a [`ResolvedBlockSize`]
/// that records whether the measured table or the flat fallback answered.
///
/// `fallback` is [`super::speculative_args::default_block_size_for_kind`],
/// passed in rather than called here so this module stays free of the flag
/// group it serves.
#[must_use]
pub fn resolve_measured_block_size(
    kind: DrafterKind,
    cuda_compute_capability: Option<(u32, u32)>,
    target_quantization: TargetQuantization,
    fallback: u32,
) -> ResolvedBlockSize {
    match measured_default_block_size(kind, cuda_compute_capability, target_quantization) {
        Some(width) => ResolvedBlockSize {
            width,
            source: BlockSizeSource::MeasuredHardwareDefault {
                capability: cuda_compute_capability,
                quantization: target_quantization,
            },
        },
        None => ResolvedBlockSize {
            width: fallback,
            source: BlockSizeSource::KindDefault {
                capability: cuda_compute_capability,
                quantization: target_quantization,
            },
        },
    }
}

/// Read the target checkpoint's quantization path from its `config.json`.
///
/// Never fails: anything that cannot be read or understood is
/// [`TargetQuantization::Unknown`], which takes the flat fallback. This runs
/// once at startup, before the target is loaded, so it cannot consult the
/// loaded weights and reads only what the config declares.
///
/// Used by: the server dispatch resolution and the offline `generate` path.
#[must_use]
pub fn peek_target_quantization(model_path: &Path) -> TargetQuantization {
    let Ok(text) = std::fs::read_to_string(model_path.join("config.json")) else {
        return TargetQuantization::Unknown;
    };
    let Ok(config) =
        serde_json::from_str::<serde_json::Value>(&crate::models::sanitize_config_json(&text))
    else {
        return TargetQuantization::Unknown;
    };
    classify_quantization(&config)
}

/// Pure core of [`peek_target_quantization`], over an already-parsed
/// `config.json`.
///
/// Three declaration shapes reach this, and a VLM nests any of them under
/// `text_config`:
///
/// - MLX's own: a root `quantization` object carrying `bits` and
///   `group_size`, with `mode` present on the block-float exports and absent
///   (meaning affine) on the classic ones.
/// - ModelOpt / compressed-tensors: a root `quantization_config` whose
///   `config_groups.*.format` is `nvfp4-pack-quantized` or
///   `mxfp4-pack-quantized`, with no root `quantization` at all. This is the
///   shape the Laguna XS 2.1 NVFP4 release ships. A mixed export whose
///   groups declare different formats is NVFP4 when any group is. A ModelOpt
///   export whose groups carry no `format` declares `quant_algo` instead, at
///   the root and per layer under `quantized_layers` (Qwen4-35B-A3B-NVFP4).
/// - Neither, which is an unquantized checkpoint and reports
///   [`TargetQuantization::Other`] rather than `Unknown`: the config was read
///   and understood, there is simply no quantization in it.
#[must_use]
pub fn classify_quantization(config: &serde_json::Value) -> TargetQuantization {
    for scope in [Some(config), config.get("text_config")]
        .into_iter()
        .flatten()
    {
        if let Some(found) = classify_one_scope(scope) {
            return found;
        }
    }
    // A readable config with no quantization declaration anywhere is an
    // unquantized checkpoint: understood, just not a path this policy has an
    // entry for.
    TargetQuantization::Other
}

/// Classify one config scope (the root, or a `text_config` sub-object),
/// returning `None` when that scope declares no quantization at all so the
/// caller can try the next one.
fn classify_one_scope(scope: &serde_json::Value) -> Option<TargetQuantization> {
    if let Some(quantization) = scope.get("quantization").filter(|v| v.is_object()) {
        return Some(match quantization.get("mode").and_then(|m| m.as_str()) {
            Some(mode) => mode_name_to_quantization(mode),
            // MLX's classic quantized exports omit `mode` entirely and are
            // affine; `infer_quantization_mode` reaches the same conclusion
            // from the weights, which are not loaded yet here.
            None => TargetQuantization::Affine,
        });
    }
    let quantization_config = scope.get("quantization_config").filter(|v| v.is_object())?;
    let mut group_formats = quantization_config
        .get("config_groups")
        .and_then(|groups| groups.as_object())
        .into_iter()
        .flat_map(|groups| groups.values())
        .filter_map(|group| group.get("format").and_then(|f| f.as_str()))
        .map(mode_name_to_quantization)
        .peekable();
    if let Some(&first) = group_formats.peek() {
        // A compressed-tensors `mixed-precision` export gives each group its
        // own format, and the groups are not ordered by what they cover. Any
        // NVFP4 group classifies the target as NVFP4, the rule
        // `classify_modelopt_algo` applies per layer, so the answer does not
        // depend on which group the map yields first.
        let any_nvfp4 = group_formats.any(|found| found == TargetQuantization::Nvfp4);
        return Some(if any_nvfp4 {
            TargetQuantization::Nvfp4
        } else {
            first
        });
    }
    Some(classify_modelopt_algo(quantization_config))
}

/// Classify a `quantization_config` whose groups carry no `format` (#4401).
///
/// A ModelOpt export (`quant_method: modelopt`) declares the algorithm
/// instead: a root `quant_algo` (`NVFP4`, or `MIXED_PRECISION` when layers
/// differ) and per-layer `quantized_layers.*.quant_algo`. A mixed export
/// whose layers include NVFP4 runs the NVFP4 kernel path for those layers,
/// so any NVFP4 layer classifies the target as NVFP4. A declaration with
/// neither key is a vendor fp8 or bitsandbytes style config: readable, but
/// not one of the two kernel paths this policy distinguishes.
fn classify_modelopt_algo(quantization_config: &serde_json::Value) -> TargetQuantization {
    let root = quantization_config
        .get("quant_algo")
        .and_then(|algo| algo.as_str())
        .map(mode_name_to_quantization);
    if let Some(found @ (TargetQuantization::Nvfp4 | TargetQuantization::Affine)) = root {
        return found;
    }
    let any_nvfp4_layer = quantization_config
        .get("quantized_layers")
        .and_then(|layers| layers.as_object())
        .is_some_and(|layers| {
            layers.values().any(|layer| {
                layer
                    .get("quant_algo")
                    .and_then(|algo| algo.as_str())
                    .map(mode_name_to_quantization)
                    == Some(TargetQuantization::Nvfp4)
            })
        });
    if any_nvfp4_layer {
        TargetQuantization::Nvfp4
    } else {
        TargetQuantization::Other
    }
}

/// Map a declared mode or compressed-tensors format string onto the coarse
/// kernel-path classification. Matched by substring so
/// `nvfp4-pack-quantized` and a bare `nvfp4` land together, and
/// case-insensitively because at least one vendor export capitalizes it.
fn mode_name_to_quantization(name: &str) -> TargetQuantization {
    let name = name.to_ascii_lowercase();
    if name.contains("nvfp4") {
        TargetQuantization::Nvfp4
    } else if name.contains("affine") {
        TargetQuantization::Affine
    } else {
        TargetQuantization::Other
    }
}

#[cfg(test)]
#[path = "draft_block_policy_tests.rs"]
mod tests;
