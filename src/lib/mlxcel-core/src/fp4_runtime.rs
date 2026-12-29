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

//! Synchronous model-worker scopes. A candidate is installed for one trial, or
//! for the life of one model (both including model load), never in a global or
//! in an async task across await.
//! Projection decisions are made while constructing the lazy graph.

use crate::autotune::precision::{
    InferencePhase, LayerPosition, PrecisionCandidate, PrecisionQuery, PrecisionSelection,
    ProjectionGroup,
};
use crate::fp4_policy::{Fp4Format, Fp4Mode, Fp4ModeSetting, Fp4Operation, fp4_mode};
use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::rc::Rc;

thread_local! {
    static CANDIDATE: RefCell<Option<PrecisionCandidate>> = const { RefCell::new(None) };
    static PHASE: Cell<InferencePhase> = const { Cell::new(InferencePhase::Unknown) };
    static ROWS: Cell<u32> = const { Cell::new(0) };
    /// Whether the candidate stays the same for the life of the model.
    static FIXED: Cell<bool> = const { Cell::new(false) };
}

/// The candidate a thread follows until this is dropped, which restores the
/// outer one even on unwinding. It belongs to the thread that made it.
#[must_use = "dropping it ends the selection"]
pub struct InstalledCandidate {
    outer: Option<PrecisionCandidate>,
    outer_fixed: bool,
    _phase: Scope,
}

impl InstalledCandidate {
    fn new(candidate: &PrecisionCandidate, fixed: bool) -> Self {
        Self {
            outer: CANDIDATE.replace(Some(candidate.clone())),
            outer_fixed: FIXED.replace(fixed),
            _phase: Scope::replace(InferencePhase::Unknown, 0),
        }
    }
}

impl Drop for InstalledCandidate {
    fn drop(&mut self) {
        CANDIDATE.replace(self.outer.take());
        FIXED.set(self.outer_fixed);
    }
}

/// Follow a validated selection on this thread from before the model loads
/// until the model is dropped (issue #4593). Profile lookup and precedence
/// over legacy settings belong to the caller, and so does never changing the
/// selection under a loaded model: that is what lets decode graphs replay.
///
/// Used by: `precision_startup::PrecisionScope` (server workers and
/// `mlxcel generate`)
pub fn install_selection(selection: &PrecisionSelection) -> InstalledCandidate {
    InstalledCandidate::new(&selection.candidate, true)
}

/// Run `run` under [`install_selection`].
pub fn with_selection<T>(selection: &PrecisionSelection, run: impl FnOnce() -> T) -> T {
    let _installed = install_selection(selection);
    run()
}

/// Run one isolated, synchronous trial. Nesting restores the outer trial
/// even on unwinding. No worker inherits a candidate from another thread.
pub fn with_candidate<T>(candidate: &PrecisionCandidate, run: impl FnOnce() -> T) -> T {
    let _installed = InstalledCandidate::new(candidate, false);
    run()
}

/// Whether a captured decode graph may answer a step of this thread.
///
/// A precision decision lives on the lazy nodes, which every step builds
/// again, so replay compares it like any other parameter: another phase, row
/// count or projection gives another graph. That covers a selection, which
/// stays the same for the life of the model. A trial does not promise that,
/// and `MLXCEL_FP4_TRACE=1` has to see every step reach the device, so
/// neither replays.
#[must_use]
pub fn allows_replay() -> bool {
    !active() || (FIXED.get() && !tracing())
}

/// `MLXCEL_FP4_TRACE=1`.
fn tracing() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("MLXCEL_FP4_TRACE").as_deref() == Ok("1"))
}

pub fn active() -> bool {
    CANDIDATE.with_borrow(Option::is_some)
}

pub fn phase() -> InferencePhase {
    PHASE.get()
}

/// A trial may require calibrated weights even when the first call will
/// run as W4A16. Never cache this answer in a process-wide OnceLock.
pub fn prepare_nvfp4() -> bool {
    fp4_mode().mode != Fp4Mode::W4a16
        && CANDIDATE.with_borrow(|c| {
            c.as_ref()
                .is_some_and(|c| c.format() == Fp4Format::NvFp4 && !c.is_w4a16())
        })
}

#[must_use]
pub struct Scope(InferencePhase, u32, PhantomData<Rc<()>>);
impl Scope {
    fn replace(next: InferencePhase, rows: u32) -> Self {
        Self(PHASE.replace(next), ROWS.replace(rows), PhantomData)
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        PHASE.set(self.0);
        ROWS.set(self.1);
    }
}

/// Scope an actual forward, not the scheduler tick that may contain several
/// separate forwards. Mixed means the rows share a single launch.
pub fn enter(next: InferencePhase) -> Scope {
    Scope::replace(
        if phase() == InferencePhase::MixedBatch {
            phase()
        } else {
            next
        },
        0,
    )
}

pub(crate) fn prefill() -> Scope {
    enter(match phase() {
        p @ (InferencePhase::MixedBatch | InferencePhase::ChunkedPrefill) => p,
        _ => InferencePhase::Prefill,
    })
}

/// The prefill phases whose precision differs on this thread, for a caller
/// that measures the workspace of a prompt. Without a candidate, one.
///
/// Used by: `profile_activation_peak`
#[must_use]
pub fn distinct_prefill_phases() -> &'static [InferencePhase] {
    let differ = CANDIDATE.with_borrow(|c| {
        c.as_ref()
            .is_some_and(|c| c.phases().prefill != c.phases().chunked_prefill)
    });
    if differ {
        &[InferencePhase::Prefill, InferencePhase::ChunkedPrefill]
    } else {
        &[InferencePhase::Prefill]
    }
}

/// Count tokens before gather sorting expands one token into top-k rows.
pub fn routed_rows(rows: i32) -> Scope {
    Scope::replace(phase(), rows.try_into().unwrap_or(0))
}

#[derive(Clone, Copy, Debug)]
pub struct Site {
    layer: LayerPosition,
    group: Option<ProjectionGroup>,
}

impl Site {
    pub const UNKNOWN: Self = Self {
        layer: LayerPosition::Unknown,
        group: None,
    };

    pub fn new(prefix: &str) -> Self {
        let mut parts = prefix.split('.');
        let layer = if parts.any(|s| matches!(s, "layers" | "blocks" | "h")) {
            parts
                .next()
                .and_then(|s| s.parse().ok())
                .map_or(LayerPosition::Unknown, LayerPosition::Decoder)
        } else if prefix.ends_with("lm_head") || prefix.ends_with("embed_tokens") {
            LayerPosition::Outside
        } else {
            LayerPosition::Unknown
        };
        let group = match prefix.rsplit('.').next().unwrap_or("") {
            "gate_proj" | "w1" => Some(ProjectionGroup::Gate),
            "up_proj" | "w3" => Some(ProjectionGroup::Up),
            "down_proj" | "w2" | "fc2" => Some(ProjectionGroup::Down),
            _ if prefix.contains("attn.") || prefix.contains("attention.") => {
                Some(ProjectionGroup::Attention)
            }
            _ => None,
        };
        Self { layer, group }
    }

    pub fn requested(
        self,
        format: Fp4Format,
        operation: Fp4Operation,
        rows: u32,
    ) -> Option<Fp4Mode> {
        CANDIDATE.with_borrow(|candidate| {
            let c = candidate.as_ref()?;
            let query = PrecisionQuery {
                format,
                operation,
                phase: phase(),
                rows,
                layer: self.layer,
                projection: if operation == Fp4Operation::GatedMlp {
                    None
                } else {
                    self.group
                },
            };
            Some(if fp4_mode().mode == Fp4Mode::W4a16 {
                Fp4Mode::W4a16
            } else {
                c.requested_mode(&query)
            })
        })
    }

    /// Report eligibility separately from the actual CUDA enqueue. The
    /// latter can still refuse a particular shape or activation dtype.
    pub fn trace_plan(
        self,
        format: Fp4Format,
        op: Fp4Operation,
        rows: u32,
        mode: Fp4Mode,
        plan: &crate::fp4_policy::Fp4Plan,
    ) {
        if active() && tracing() {
            eprintln!(
                "{}",
                serde_json::json!({
                    "mlxcel_fp4_trace":1, "stage":"plan", "phase":phase().as_str(),
                    "format":format.as_str(), "op":op.as_str(), "rows":rows,
                    "layer":format!("{:?}", self.layer), "projection":self.group.map(|g|g.as_str()),
                    "requested_mode":mode.as_str(), "reason":format!("{:?}", plan.reason),
                    "planned_mode": if plan.precision == crate::fp4_policy::Fp4Precision::W4a4 {"w4a4"} else {"w4a16"},
                })
            );
        }
    }

    pub fn token_rows() -> u32 {
        ROWS.get()
    }

    pub fn routed_setting(self, format: Fp4Format) -> Fp4ModeSetting {
        let mut setting = fp4_mode();
        if let Some(mode) = self.requested(format, Fp4Operation::RoutedMoe, ROWS.get()) {
            setting.mode = mode;
        }
        setting
    }

    pub fn fused_nv_allowed(self, operation: Fp4Operation, x: &crate::MlxArray) -> bool {
        if !active() {
            return true;
        }
        let shape = crate::array_shape(x);
        let rows = shape
            .split_last()
            .and_then(|(_, dims)| {
                dims.iter()
                    .try_fold(1u32, |n, &d| n.checked_mul(u32::try_from(d).ok()?))
            })
            .unwrap_or(0);
        Self {
            group: None,
            ..self
        }
        .requested(Fp4Format::NvFp4, operation, rows)
            == Some(Fp4Mode::W4a4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autotune::precision::{LayerRange, PhaseModes, ProtectedRange, RowRange, RowRules};

    fn candidate() -> PrecisionCandidate {
        PrecisionCandidate::new(
            Fp4Format::MxFp4,
            PhaseModes::prefill_only(),
            RowRules::uniform(vec![RowRange {
                min: 2,
                max: Some(8),
            }]),
            vec![ProtectedRange {
                layers: LayerRange { first: 1, last: 3 },
                projection: Some(ProjectionGroup::Gate),
            }],
        )
        .unwrap()
    }

    #[test]
    fn trial_uses_pre_route_rows_and_never_overrides_protection() {
        let gate = Site::new("model.layers.2.mlp.experts.gate_proj");
        let up = Site::new("model.layers.2.mlp.experts.up_proj");
        with_candidate(&candidate(), || {
            for phase in InferencePhase::ALL {
                let _phase = enter(phase);
                for n in [0, 1, 2, 8, 9] {
                    let _rows = routed_rows(n);
                    assert_eq!(gate.routed_setting(Fp4Format::MxFp4).mode, Fp4Mode::W4a16);
                    let allowed = matches!(
                        phase,
                        InferencePhase::Prefill | InferencePhase::ChunkedPrefill
                    ) && (2..=8).contains(&n)
                        && fp4_mode().mode != Fp4Mode::W4a16;
                    assert_eq!(
                        up.routed_setting(Fp4Format::MxFp4).mode == Fp4Mode::W4a4,
                        allowed
                    );
                    assert_eq!(up.routed_setting(Fp4Format::NvFp4).mode, Fp4Mode::W4a16);
                }
            }
        });
        assert!(!active());
    }

    #[test]
    fn concurrent_trials_restore_scopes_after_errors_and_disable_replay() {
        let graphs =
            crate::engine::DecodeGraphs::new(crate::step_graph::DecodeGraphMode::Verify, None);
        assert!(graphs.replaying());
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            for p in [InferencePhase::Decode, InferencePhase::MixedBatch] {
                let b = &barrier;
                s.spawn(move || {
                    with_candidate(&candidate(), || {
                        let _phase = enter(p);
                        b.wait();
                        assert_eq!(phase(), p);
                        assert!(
                            std::panic::catch_unwind(|| with_candidate(
                                &PrecisionCandidate::w4a16(Fp4Format::MxFp4),
                                || {
                                    assert_eq!(phase(), InferencePhase::Unknown);
                                    panic!("trial aborted")
                                }
                            ))
                            .is_err()
                        );
                        assert_eq!(phase(), p);
                    });
                    assert!(!active());
                    assert_eq!(phase(), InferencePhase::Unknown);
                });
            }
        });
        with_candidate(&candidate(), || assert!(!graphs.replaying()));
        assert!(graphs.replaying());
    }
    #[test]
    fn a_workspace_profile_covers_each_prefill_mode() {
        assert_eq!(distinct_prefill_phases(), [InferencePhase::Prefill]);
        with_candidate(&candidate(), || {
            assert_eq!(distinct_prefill_phases(), [InferencePhase::Prefill]);
        });
        let mut phases = PhaseModes::prefill_only();
        phases.prefill = Fp4Mode::W4a16;
        let split =
            PrecisionCandidate::new(Fp4Format::MxFp4, phases, RowRules::all(), vec![]).unwrap();
        with_candidate(&split, || {
            assert_eq!(
                distinct_prefill_phases(),
                [InferencePhase::Prefill, InferencePhase::ChunkedPrefill]
            );
        });
    }

    /// Only a candidate that is fixed for the life of the model replays, and
    /// a trial nested in one does not inherit that.
    #[test]
    fn an_installed_selection_replays_and_a_trial_inside_it_does_not() {
        let graphs =
            crate::engine::DecodeGraphs::new(crate::step_graph::DecodeGraphMode::Verify, None);
        let installed = InstalledCandidate::new(&candidate(), true);
        assert!(active() && graphs.replaying());
        with_candidate(&candidate(), || {
            assert!(active() && !graphs.replaying());
        });
        assert!(active() && graphs.replaying());
        assert!(
            std::panic::catch_unwind(|| with_candidate(&candidate(), || panic!("trial"))).is_err()
        );
        assert!(active() && graphs.replaying());
        std::thread::spawn(|| assert!(!active())).join().unwrap();
        drop(installed);
        assert!(!active() && graphs.replaying());
        with_candidate(&candidate(), || assert!(!graphs.replaying()));
    }
}
