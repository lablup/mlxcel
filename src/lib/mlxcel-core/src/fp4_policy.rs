// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Backend-neutral policy for choosing FP4 activation precision.
//!
//! The policy is deliberately pure after parsing [`FP4_MODE_ENV`]. Callers
//! supply checkpoint, layer and live-backend facts for each projection, so
//! loading one checkpoint cannot cache a decision for the next one.

use std::ffi::OsStr;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

/// Process-wide override for all FP4 activation paths.
pub const FP4_MODE_ENV: &str = "MLXCEL_FP4_MODE";

/// Operator-requested activation precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Fp4Mode {
    /// Preserve the existing per-kernel behavior. Production dense layers
    /// still enforce checkpoint exclusions and incompatible activation facts;
    /// automatic W4A4 promotion is a separate rollout decision.
    Auto,
    /// Request FP4 activations where a compatible implementation exists.
    W4a4,
    /// Keep activations in their existing floating-point dtype.
    W4a16,
}

impl Fp4Mode {
    /// The spelling [`FP4_MODE_ENV`], the execution trace and serialized
    /// reports use.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::W4a4 => "w4a4",
            Self::W4a16 => "w4a16",
        }
    }
}

/// Where an [`Fp4Mode`] came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fp4ModeSource {
    /// The environment variable was absent.
    Default,
    /// The environment contained one of the documented values.
    Environment,
    /// The environment was empty, non-Unicode or otherwise unrecognized.
    Invalid,
}

/// Parsed process-wide mode and the validity of its source text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fp4ModeSetting {
    pub mode: Fp4Mode,
    pub source: Fp4ModeSource,
}

impl Fp4ModeSetting {
    /// Apply the global mode to an existing kernel-specific decision.
    ///
    /// `auto` and an unset variable preserve the legacy decision. An invalid
    /// value fails closed in the same way as explicit `w4a16`.
    ///
    /// Used by: Gemma 4 dense MLP and routed-expert W4A4 selection.
    #[must_use]
    pub const fn apply_to_legacy(self, legacy_w4a4: bool) -> bool {
        match (self.source, self.mode) {
            (Fp4ModeSource::Invalid, _) | (_, Fp4Mode::W4a16) => false,
            (_, Fp4Mode::W4a4) => true,
            (_, Fp4Mode::Auto) => legacy_w4a4,
        }
    }
}

/// Parse [`FP4_MODE_ENV`] without reading process state.
///
/// Values are ASCII-trimmed and compared case-insensitively. Empty,
/// non-Unicode and unknown values select W4A16 and carry [`Fp4ModeSource::Invalid`].
///
/// Used by: [`fp4_mode`] and FP4 policy table tests.
#[must_use]
pub fn parse_fp4_mode(value: Option<&OsStr>) -> Fp4ModeSetting {
    let Some(value) = value else {
        return Fp4ModeSetting {
            mode: Fp4Mode::Auto,
            source: Fp4ModeSource::Default,
        };
    };
    let Some(value) = value.to_str() else {
        return Fp4ModeSetting {
            mode: Fp4Mode::W4a16,
            source: Fp4ModeSource::Invalid,
        };
    };
    let value = value.trim_ascii();
    let mode = if value.eq_ignore_ascii_case("auto") {
        Some(Fp4Mode::Auto)
    } else if value.eq_ignore_ascii_case("w4a4") {
        Some(Fp4Mode::W4a4)
    } else if value.eq_ignore_ascii_case("w4a16") {
        Some(Fp4Mode::W4a16)
    } else {
        None
    };
    mode.map_or(
        Fp4ModeSetting {
            mode: Fp4Mode::W4a16,
            source: Fp4ModeSource::Invalid,
        },
        |mode| Fp4ModeSetting {
            mode,
            source: Fp4ModeSource::Environment,
        },
    )
}

/// Read and parse [`FP4_MODE_ENV`] once.
///
/// Only the environment setting is cached. Projection and device decisions
/// remain inputs to [`resolve_fp4_plan`] on every call.
///
/// Used by: Gemma 4 dense MLP and routed-expert W4A4 selection.
#[must_use]
pub fn fp4_mode() -> Fp4ModeSetting {
    static MODE: OnceLock<Fp4ModeSetting> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var_os(FP4_MODE_ENV);
        let parsed = parse_fp4_mode(raw.as_deref());
        if parsed.source == Fp4ModeSource::Invalid {
            eprintln!(
                "{FP4_MODE_ENV}={raw:?} is not one of `auto`, `w4a4` or `w4a16`; all FP4 activation paths stay on W4A16"
            );
        }
        parsed
    })
}

/// Packed weight or activation format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Fp4Format {
    /// E2M1 values with one E4M3 block scale per 16 values and a tensor scale.
    NvFp4,
    /// E2M1 values with one E8M0 block scale per 32 values.
    MxFp4,
}

impl Fp4Format {
    /// The spelling the execution trace and serialized reports use.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NvFp4 => "nvfp4",
            Self::MxFp4 => "mxfp4",
        }
    }
}

/// Activation quantization declared for one checkpoint projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fp4ActivationScheme {
    /// The checkpoint declares only FP4 weights.
    WeightOnly,
    /// A fixed calibration scale is part of the checkpoint contract.
    Static(Fp4Format),
    /// Activations are quantized from runtime statistics.
    Dynamic(Fp4Format),
}

/// How a kernel obtains the FP4 activation scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fp4ActivationKind {
    /// The checkpoint supplies a calibration scale.
    Static,
    /// The kernel derives scales from the runtime activation values.
    Dynamic,
}

/// Operation that consumes one FP4 projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Fp4Operation {
    Dense,
    GatedMlp,
    RoutedMoe,
}

impl Fp4Operation {
    /// The spelling `MLXCEL_FP4_TRACE` records and serialized reports use.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::GatedMlp => "gated_mlp",
            Self::RoutedMoe => "routed_moe",
        }
    }
}

/// Whether checkpoint metadata excludes a projection from FP4 activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fp4Exclusion {
    Included,
    Excluded,
}

/// Checkpoint and layer facts for one policy decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fp4Projection {
    /// `None` leaves a non-FP4 projection on its existing path.
    pub weight_format: Option<Fp4Format>,
    pub activation: Fp4ActivationScheme,
    pub operation: Fp4Operation,
    pub exclusion: Fp4Exclusion,
    /// False when declarations disagree with one another or with the packed
    /// weight format. No execution-mode override may promote such a plane.
    pub compatible: bool,
}

/// One implementation exposed by the live backend and build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fp4KernelCapability {
    pub weight_format: Fp4Format,
    pub activation_format: Fp4Format,
    pub activation_kind: Fp4ActivationKind,
    pub operation: Fp4Operation,
}

/// Effective precision selected for a projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fp4Precision {
    /// A non-FP4 projection is unaffected by this policy.
    Existing,
    W4a16,
    W4a4,
}

/// Stable explanation for an [`Fp4Plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Fp4PlanReason {
    NotFp4,
    InvalidGlobalMode,
    ForcedW4a16,
    Excluded,
    Incompatible,
    WeightOnlyAuto,
    KernelUnavailable,
    DeclaredActivation,
    ForcedW4a4,
}

/// Effective precision and why it was selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fp4Plan {
    pub precision: Fp4Precision,
    pub reason: Fp4PlanReason,
}

/// Resolve one projection against the capabilities of its live backend.
///
/// Explicit W4A4 can exercise a weight-only checkpoint, using the weight
/// format for its activations. Auto requires a declared activation format.
/// Exclusions and unavailable exact format/operation combinations fail closed.
///
/// Used by: shared dense, gated-MLP and routed-MoE adapters as they migrate to
/// the unified FP4 execution policy.
#[must_use]
pub fn resolve_fp4_plan(
    setting: Fp4ModeSetting,
    projection: Fp4Projection,
    capabilities: &[Fp4KernelCapability],
) -> Fp4Plan {
    let Some(weight_format) = projection.weight_format else {
        return Fp4Plan {
            precision: Fp4Precision::Existing,
            reason: Fp4PlanReason::NotFp4,
        };
    };
    if setting.source == Fp4ModeSource::Invalid {
        return Fp4Plan {
            precision: Fp4Precision::W4a16,
            reason: Fp4PlanReason::InvalidGlobalMode,
        };
    }
    let forced = match setting.mode {
        Fp4Mode::Auto => false,
        Fp4Mode::W4a4 => true,
        Fp4Mode::W4a16 => {
            return Fp4Plan {
                precision: Fp4Precision::W4a16,
                reason: Fp4PlanReason::ForcedW4a16,
            };
        }
    };
    if projection.exclusion == Fp4Exclusion::Excluded {
        return Fp4Plan {
            precision: Fp4Precision::W4a16,
            reason: Fp4PlanReason::Excluded,
        };
    }
    if !projection.compatible {
        return Fp4Plan {
            precision: Fp4Precision::W4a16,
            reason: Fp4PlanReason::Incompatible,
        };
    }
    let (activation_format, activation_kind) = match projection.activation {
        Fp4ActivationScheme::WeightOnly if !forced => {
            return Fp4Plan {
                precision: Fp4Precision::W4a16,
                reason: Fp4PlanReason::WeightOnlyAuto,
            };
        }
        Fp4ActivationScheme::WeightOnly => (weight_format, Fp4ActivationKind::Dynamic),
        Fp4ActivationScheme::Static(format) => (format, Fp4ActivationKind::Static),
        Fp4ActivationScheme::Dynamic(format) => (format, Fp4ActivationKind::Dynamic),
    };
    let supported = capabilities.iter().any(|capability| {
        capability.weight_format == weight_format
            && capability.activation_format == activation_format
            && capability.activation_kind == activation_kind
            && capability.operation == projection.operation
    });
    if !supported {
        return Fp4Plan {
            precision: Fp4Precision::W4a16,
            reason: Fp4PlanReason::KernelUnavailable,
        };
    }
    Fp4Plan {
        precision: Fp4Precision::W4a4,
        reason: if forced {
            Fp4PlanReason::ForcedW4a4
        } else {
            Fp4PlanReason::DeclaredActivation
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AUTO: Fp4ModeSetting = Fp4ModeSetting {
        mode: Fp4Mode::Auto,
        source: Fp4ModeSource::Environment,
    };
    const W4A4: Fp4ModeSetting = Fp4ModeSetting {
        mode: Fp4Mode::W4a4,
        source: Fp4ModeSource::Environment,
    };
    const W4A16: Fp4ModeSetting = Fp4ModeSetting {
        mode: Fp4Mode::W4a16,
        source: Fp4ModeSource::Environment,
    };
    const KERNELS: &[Fp4KernelCapability] = &[
        Fp4KernelCapability {
            weight_format: Fp4Format::NvFp4,
            activation_format: Fp4Format::NvFp4,
            activation_kind: Fp4ActivationKind::Static,
            operation: Fp4Operation::RoutedMoe,
        },
        Fp4KernelCapability {
            weight_format: Fp4Format::MxFp4,
            activation_format: Fp4Format::MxFp4,
            activation_kind: Fp4ActivationKind::Dynamic,
            operation: Fp4Operation::Dense,
        },
    ];

    fn projection(
        weight_format: Option<Fp4Format>,
        activation: Fp4ActivationScheme,
        operation: Fp4Operation,
    ) -> Fp4Projection {
        Fp4Projection {
            weight_format,
            activation,
            operation,
            exclusion: Fp4Exclusion::Included,
            compatible: true,
        }
    }

    #[test]
    fn global_mode_parser_is_ascii_trimmed_case_insensitive_and_fail_closed() {
        assert_eq!(
            parse_fp4_mode(None),
            Fp4ModeSetting {
                mode: Fp4Mode::Auto,
                source: Fp4ModeSource::Default,
            }
        );
        for (raw, mode) in [
            ("auto", Fp4Mode::Auto),
            (" W4A4\t", Fp4Mode::W4a4),
            ("\nW4a16 ", Fp4Mode::W4a16),
        ] {
            assert_eq!(
                parse_fp4_mode(Some(OsStr::new(raw))),
                Fp4ModeSetting {
                    mode,
                    source: Fp4ModeSource::Environment,
                }
            );
        }
        for raw in ["", "on", "w4a8", " auto\u{2003}"] {
            assert_eq!(
                parse_fp4_mode(Some(OsStr::new(raw))),
                Fp4ModeSetting {
                    mode: Fp4Mode::W4a16,
                    source: Fp4ModeSource::Invalid,
                },
                "{raw:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_global_mode_fails_closed() {
        use std::os::unix::ffi::OsStrExt;
        assert_eq!(
            parse_fp4_mode(Some(OsStr::from_bytes(b"w4a4\xff"))),
            Fp4ModeSetting {
                mode: Fp4Mode::W4a16,
                source: Fp4ModeSource::Invalid,
            }
        );
    }

    #[test]
    fn global_mode_precedence_preserves_legacy_only_in_auto() {
        assert!(AUTO.apply_to_legacy(true));
        assert!(!AUTO.apply_to_legacy(false));
        assert!(W4A4.apply_to_legacy(false));
        assert!(!W4A16.apply_to_legacy(true));
        assert!(
            !Fp4ModeSetting {
                mode: Fp4Mode::W4a4,
                source: Fp4ModeSource::Invalid,
            }
            .apply_to_legacy(true)
        );
    }

    #[test]
    fn resolver_covers_declared_forced_excluded_and_unavailable_paths() {
        let declared = projection(
            Some(Fp4Format::NvFp4),
            Fp4ActivationScheme::Static(Fp4Format::NvFp4),
            Fp4Operation::RoutedMoe,
        );
        assert_eq!(
            resolve_fp4_plan(AUTO, declared, KERNELS),
            Fp4Plan {
                precision: Fp4Precision::W4a4,
                reason: Fp4PlanReason::DeclaredActivation,
            }
        );
        assert_eq!(
            resolve_fp4_plan(W4A16, declared, KERNELS),
            Fp4Plan {
                precision: Fp4Precision::W4a16,
                reason: Fp4PlanReason::ForcedW4a16,
            }
        );
        let weight_only = projection(
            Some(Fp4Format::MxFp4),
            Fp4ActivationScheme::WeightOnly,
            Fp4Operation::Dense,
        );
        assert_eq!(
            resolve_fp4_plan(AUTO, weight_only, KERNELS),
            Fp4Plan {
                precision: Fp4Precision::W4a16,
                reason: Fp4PlanReason::WeightOnlyAuto,
            }
        );
        assert_eq!(
            resolve_fp4_plan(W4A4, weight_only, KERNELS),
            Fp4Plan {
                precision: Fp4Precision::W4a4,
                reason: Fp4PlanReason::ForcedW4a4,
            }
        );
        let excluded = Fp4Projection {
            exclusion: Fp4Exclusion::Excluded,
            ..declared
        };
        assert_eq!(
            resolve_fp4_plan(W4A4, excluded, KERNELS).reason,
            Fp4PlanReason::Excluded
        );
        let incompatible = Fp4Projection {
            compatible: false,
            ..declared
        };
        assert_eq!(
            resolve_fp4_plan(W4A4, incompatible, KERNELS).reason,
            Fp4PlanReason::Incompatible
        );
        assert_eq!(
            resolve_fp4_plan(
                AUTO,
                Fp4Projection {
                    operation: Fp4Operation::Dense,
                    ..declared
                },
                KERNELS
            ),
            Fp4Plan {
                precision: Fp4Precision::W4a16,
                reason: Fp4PlanReason::KernelUnavailable,
            }
        );
        let only_dynamic = [Fp4KernelCapability {
            weight_format: Fp4Format::NvFp4,
            activation_format: Fp4Format::NvFp4,
            activation_kind: Fp4ActivationKind::Dynamic,
            operation: Fp4Operation::RoutedMoe,
        }];
        assert_eq!(
            resolve_fp4_plan(AUTO, declared, &only_dynamic).reason,
            Fp4PlanReason::KernelUnavailable,
            "a dynamic kernel cannot consume a static checkpoint declaration"
        );
    }

    #[test]
    fn fixed_projection_and_capabilities_change_precision_only_with_mode() {
        let projection = projection(
            Some(Fp4Format::NvFp4),
            Fp4ActivationScheme::Static(Fp4Format::NvFp4),
            Fp4Operation::RoutedMoe,
        );
        let auto = resolve_fp4_plan(AUTO, projection, KERNELS);
        let forced_w4a4 = resolve_fp4_plan(W4A4, projection, KERNELS);
        let forced_w4a16 = resolve_fp4_plan(W4A16, projection, KERNELS);
        assert_eq!(auto.precision, Fp4Precision::W4a4);
        assert_eq!(forced_w4a4.precision, Fp4Precision::W4a4);
        assert_eq!(forced_w4a16.precision, Fp4Precision::W4a16);
        assert_eq!(auto.reason, Fp4PlanReason::DeclaredActivation);
        assert_eq!(forced_w4a4.reason, Fp4PlanReason::ForcedW4a4);
        assert_eq!(forced_w4a16.reason, Fp4PlanReason::ForcedW4a16);
    }

    #[test]
    fn mxfp4_weight_only_routed_requires_explicit_w4a4() {
        let routed_mx = projection(
            Some(Fp4Format::MxFp4),
            Fp4ActivationScheme::WeightOnly,
            Fp4Operation::RoutedMoe,
        );
        let capability = [Fp4KernelCapability {
            weight_format: Fp4Format::MxFp4,
            activation_format: Fp4Format::MxFp4,
            activation_kind: Fp4ActivationKind::Dynamic,
            operation: Fp4Operation::RoutedMoe,
        }];
        assert_eq!(
            resolve_fp4_plan(AUTO, routed_mx, &capability),
            Fp4Plan {
                precision: Fp4Precision::W4a16,
                reason: Fp4PlanReason::WeightOnlyAuto,
            }
        );
        assert_eq!(
            resolve_fp4_plan(W4A16, routed_mx, &capability),
            Fp4Plan {
                precision: Fp4Precision::W4a16,
                reason: Fp4PlanReason::ForcedW4a16,
            }
        );
        assert_eq!(
            resolve_fp4_plan(W4A4, routed_mx, &capability),
            Fp4Plan {
                precision: Fp4Precision::W4a4,
                reason: Fp4PlanReason::ForcedW4a4,
            }
        );
    }

    #[test]
    fn checkpoint_order_does_not_leak_activation_or_format_decisions() {
        let declared_nvfp4 = projection(
            Some(Fp4Format::NvFp4),
            Fp4ActivationScheme::Static(Fp4Format::NvFp4),
            Fp4Operation::RoutedMoe,
        );
        let weight_only_mxfp4 = projection(
            Some(Fp4Format::MxFp4),
            Fp4ActivationScheme::WeightOnly,
            Fp4Operation::Dense,
        );
        let load = |checkpoint| resolve_fp4_plan(AUTO, checkpoint, KERNELS);
        let forward = [load(declared_nvfp4), load(weight_only_mxfp4)];
        let reverse = [load(weight_only_mxfp4), load(declared_nvfp4)];
        assert_eq!(forward[0], reverse[1]);
        assert_eq!(forward[1], reverse[0]);
        assert_eq!(forward[0].precision, Fp4Precision::W4a4);
        assert_eq!(forward[1].precision, Fp4Precision::W4a16);
    }

    #[test]
    fn non_fp4_projection_never_changes_dispatch() {
        let projection = projection(None, Fp4ActivationScheme::WeightOnly, Fp4Operation::Dense);
        for setting in [
            AUTO,
            W4A4,
            W4A16,
            Fp4ModeSetting {
                mode: Fp4Mode::W4a4,
                source: Fp4ModeSource::Invalid,
            },
        ] {
            assert_eq!(
                resolve_fp4_plan(setting, projection, KERNELS),
                Fp4Plan {
                    precision: Fp4Precision::Existing,
                    reason: Fp4PlanReason::NotFp4,
                }
            );
        }
    }
}
