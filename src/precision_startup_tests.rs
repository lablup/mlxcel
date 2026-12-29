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

//! Tests of the startup side of precision entries (issue #4593): precedence,
//! what is said, and that a refused start keeps nothing of the selection.

use std::cell::{Cell, RefCell};
use std::ffi::OsString;

use mlxcel_core::autotune::catalog::{DeviceSignature, KNOBS, ProfileSource};
use mlxcel_core::autotune::precision::{
    AdapterIdentity, BuildIdentity, CheckpointIdentity, IdentityError, LayerRange,
    PRECISION_SETTINGS, PhaseModes, PrecisionCandidate, PrecisionError, PrecisionFinding,
    PrecisionIdentity, ProtectedRange, RowRange, RowRules,
};
use mlxcel_core::fp4_policy::Fp4Format;
use mlxcel_core::fp4_runtime;

use super::*;

#[path = "../tests/common/precision_fixture.rs"]
mod precision_fixture;

fn candidate(protected: Vec<ProtectedRange>) -> PrecisionCandidate {
    PrecisionCandidate::new(
        Fp4Format::MxFp4,
        PhaseModes::prefill_only(),
        RowRules::uniform(vec![RowRange { min: 2, max: None }]),
        protected,
    )
    .unwrap()
}

fn selection(protected: Vec<ProtectedRange>) -> PrecisionSelection {
    let candidate = candidate(protected);
    let identity = PrecisionIdentity {
        checkpoint: CheckpointIdentity {
            weights_sha256: "1".repeat(64),
            weight_files: 1,
            weight_bytes: 8,
            metadata_sha256: "2".repeat(64),
        },
        adapters: Vec::new(),
        execution: ExecutionIdentity {
            backend: "cuda".into(),
            device: DeviceSignature {
                name: "a device".into(),
                arch: Some("sm_121".into()),
            },
            kv_cache: "fp16".into(),
            settings: Default::default(),
            build: BuildIdentity {
                mlxcel_version: "0.0.0".into(),
                mlx_commit: "abc".into(),
                kernel_sources_sha256: "3".repeat(64),
                cublaslt_version: 0,
                fp4_kernels: Vec::new(),
            },
        },
    };
    PrecisionSelection {
        candidate: candidate.clone(),
        source: ProfileSource::Explicit("entry.json".into()),
        entry: precision_fixture::invented_entry(identity, &candidate),
        findings: Vec::new(),
    }
}

fn outer_layers() -> Vec<ProtectedRange> {
    vec![ProtectedRange {
        projection: None,
        layers: LayerRange { first: 0, last: 3 },
    }]
}

fn route(set: &[(&str, &str)]) -> Option<&'static str> {
    operator_route(|name| {
        set.iter()
            .find(|(n, _)| *n == name)
            .map(|(_, value)| OsString::from(value))
    })
}

#[test]
fn every_explicit_route_setting_wins_over_an_entry_and_auto_does_not() {
    assert_eq!(route(&[]), None);
    assert_eq!(route(&[(FP4_MODE_ENV, "auto")]), None);
    for mode in ["w4a4", "w4a16", "W4A16", "", "fp4"] {
        let expected =
            (parse_fp4_mode(Some(mode.as_ref())).mode != Fp4Mode::Auto).then_some(FP4_MODE_ENV);
        assert_eq!(route(&[(FP4_MODE_ENV, mode)]), expected, "{mode:?}");
    }
    assert_eq!(route(&[(FP4_MODE_ENV, "w4a4")]), Some(FP4_MODE_ENV));
    assert_eq!(route(&[(FP4_MODE_ENV, "w4a16")]), Some(FP4_MODE_ENV));
    assert_eq!(route(&[(FP4_MODE_ENV, "typo")]), Some(FP4_MODE_ENV));
    // A legacy control wins with any value, `0` included, also beside `auto`.
    for name in &FP4_ROUTE_SETTINGS[1..] {
        for value in ["0", "1", "w4a4", ""] {
            assert_eq!(route(&[(name, value)]), Some(*name));
            assert_eq!(route(&[(FP4_MODE_ENV, "auto"), (name, value)]), Some(*name));
        }
    }
}

/// The ordinary knobs of a profile are written to the environment before the
/// lookup, so one of them must not read as the operator's choice, nor make an
/// entry of the same profile look measured under other settings.
#[test]
fn no_ordinary_profile_knob_can_refuse_an_entry() {
    for name in FP4_ROUTE_SETTINGS {
        assert!(PRECISION_SETTINGS.contains(&name), "{name}");
    }
    for knob in KNOBS {
        assert!(!PRECISION_SETTINGS.contains(&knob.name), "{}", knob.name);
    }
}

#[test]
fn a_start_speaks_once_and_only_about_an_entry_for_its_checkpoint() {
    let (chosen, notice) = judge(Ok(selection(outer_layers())));
    assert!(chosen.is_some());
    let Some(PrecisionNotice::Applied(line)) = notice else {
        panic!("{notice:?}");
    };
    for part in [
        "entry.json",
        "mxfp4",
        "prefill",
        "layers 0-3",
        "MLXCEL_FP4_MODE=w4a16",
    ] {
        assert!(line.contains(part), "{part} in {line}");
    }

    let refuse = |reason: RefusalReason| {
        let (chosen, notice) = judge(Err(PrecisionRefusal {
            reason: reason.clone(),
            findings: vec![PrecisionFinding {
                source: ProfileSource::Explicit("entry.json".into()),
                reason,
            }],
        }));
        assert!(chosen.is_none());
        notice
    };
    for silent in [
        RefusalReason::NoEntry,
        RefusalReason::Disabled,
        RefusalReason::UnreadableProfile("bad".into()),
        RefusalReason::DifferentCheckpoint(vec!["metadata"]),
        RefusalReason::DifferentCheckpoint(vec!["weights"]),
        RefusalReason::DifferentCheckpoint(vec!["model"]),
    ] {
        assert_eq!(refuse(silent.clone()), None, "{silent:?}");
    }
    for (spoken, part) in [
        (
            RefusalReason::DifferentCheckpoint(vec!["adapters"]),
            "adapters",
        ),
        (RefusalReason::Stale(vec!["mlx_commit"]), "tune again"),
        (
            RefusalReason::IncompatibleExecution(vec!["kv_cache"]),
            "kv_cache",
        ),
        (
            RefusalReason::Untrusted("it came with the model"),
            "came with",
        ),
        (RefusalReason::Ambiguous, "two matching"),
        (
            RefusalReason::Unreadable(PrecisionError::Malformed("x".into())),
            "entry.json",
        ),
        (
            RefusalReason::Unidentified(IdentityError::NotHashed("a.safetensors".into())),
            "--show-profile",
        ),
    ] {
        match refuse(spoken) {
            Some(PrecisionNotice::NotApplied(line)) => assert!(line.contains(part), "{line}"),
            other => panic!("{other:?}"),
        }
    }
}

/// Loads a fake model and records what the thread ran under.
fn run(
    chosen: Option<PrecisionSelection>,
    unsuited: Option<&str>,
) -> (PrecisionScope, Vec<bool>, Vec<PrecisionNotice>) {
    let loads = RefCell::new(Vec::new());
    let notices = RefCell::new(Vec::new());
    let (chosen, notice) = match chosen {
        Some(selection) => judge(Ok(selection)),
        None => (None, None),
    };
    let (scope, loaded) = load_under(
        chosen,
        notice,
        |notice| notices.borrow_mut().push(notice.clone()),
        || {
            loads.borrow_mut().push(fp4_runtime::active());
            Ok::<_, ()>(fp4_runtime::active())
        },
        |_| unsuited.map(ToString::to_string),
    );
    assert_eq!(loaded.unwrap(), scope.is_active());
    assert_eq!(fp4_runtime::active(), scope.is_active());
    (scope, loads.into_inner(), notices.into_inner())
}

#[test]
fn a_selection_covers_the_load_and_lasts_as_long_as_its_scope() {
    let (scope, loads, notices) = run(Some(selection(vec![])), None);
    assert_eq!(loads, [true]);
    assert!(matches!(notices[..], [PrecisionNotice::Applied(_)]));
    assert!(fp4_runtime::allows_replay());
    std::thread::spawn(|| assert!(!fp4_runtime::active()))
        .join()
        .unwrap();
    drop(scope);
    assert!(!fp4_runtime::active());
}

/// The KV storage is settled after the load. A selection that no longer fits
/// goes, and so does everything it chose while the weights loaded.
#[test]
fn a_selection_that_does_not_suit_the_loaded_model_is_undone_by_a_new_load() {
    let (scope, loads, notices) = run(Some(selection(vec![])), Some("fp16 KV"));
    assert_eq!(loads, [true, false]);
    assert!(!scope.is_active());
    assert_eq!(scope.cache_key(), None);
    assert!(
        matches!(&notices[..], [PrecisionNotice::NotApplied(line)] if line.starts_with("fp16 KV"))
    );
}

#[test]
fn a_start_without_an_entry_loads_once_and_says_nothing() {
    // `unsuited` is not even asked: it is about a selection.
    let (scope, loads, notices) = run(None, Some("never"));
    assert_eq!(loads, [false]);
    assert!(notices.is_empty());
    assert!(!scope.is_active());
}

#[test]
fn a_failed_load_ends_with_the_scope() {
    let calls = Cell::new(0);
    let (chosen, notice) = judge(Ok(selection(vec![])));
    assert!(notice.is_some());
    let (scope, loaded) = load_under(
        chosen,
        notice,
        |notice| panic!("said of a failed load: {notice}"),
        || {
            calls.set(calls.get() + 1);
            Err::<(), _>("no weights")
        },
        |()| Some("never asked".into()),
    );
    assert_eq!((loaded, calls.get()), (Err("no weights"), 1));
    drop(scope);
    assert!(!fp4_runtime::active());
}

#[test]
fn a_cache_key_names_the_candidate_the_device_and_the_kernels() {
    let key = |selection: PrecisionSelection| {
        let mut key = None;
        let scope = PrecisionScope::begin(Some(selection));
        key.clone_from(&scope.cache_key());
        key.unwrap()
    };
    let base = key(selection(vec![]));
    assert_eq!(base, key(selection(vec![])));
    assert_ne!(base, key(selection(outer_layers())));
    let mut other = selection(vec![]);
    other.entry.identity.execution.build.kernel_sources_sha256 = "4".repeat(64);
    assert_ne!(base, key(other));
    let mut other = selection(vec![]);
    other.entry.identity.execution.device.arch = Some("sm_100".into());
    assert_ne!(base, key(other));
    let adapted = |scale| {
        let mut other = selection(vec![]);
        other.entry.identity.adapters = vec![AdapterIdentity {
            sha256: "5".repeat(64),
            scale,
        }];
        key(other)
    };
    assert_ne!(base, adapted(1.0));
    assert_ne!(adapted(0.5), adapted(1.0));
    assert_eq!(PrecisionScope::default().cache_key(), None);
}
