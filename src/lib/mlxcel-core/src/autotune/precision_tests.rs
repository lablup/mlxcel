// Copyright 2026 Lablup Inc.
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

//! Tests of the shared precision types (issue #4587).

use serde_json::{Value, json};

use super::*;
use crate::fp4_policy::{Fp4Format, Fp4Mode, Fp4Operation};

fn protect(
    first: u32,
    last: u32,
    projection: impl Into<Option<ProjectionGroup>>,
) -> ProtectedRange {
    ProtectedRange {
        projection: projection.into(),
        layers: LayerRange { first, last },
    }
}

fn rows(min: u32, max: impl Into<Option<u32>>) -> RowRange {
    RowRange {
        min,
        max: max.into(),
    }
}

/// Prefill-only W4A4 with the outer four layers of 24 protected.
pub(super) fn candidate() -> PrecisionCandidate {
    PrecisionCandidate::new(
        Fp4Format::MxFp4,
        PhaseModes::prefill_only(),
        RowRules::all(),
        vec![protect(0, 3, None), protect(20, 23, None)],
    )
    .unwrap()
}

fn query(phase: InferencePhase, rows: u32, layer: u32) -> PrecisionQuery {
    PrecisionQuery {
        format: Fp4Format::MxFp4,
        operation: Fp4Operation::RoutedMoe,
        phase,
        rows,
        layer: LayerPosition::Decoder(layer),
        projection: Some(ProjectionGroup::Gate),
    }
}

fn quality(split: EvaluationSplit, nll_sum: f64) -> QualityMeasurement {
    QualityMeasurement {
        split,
        context_tokens: 512,
        forward_tokens: 1,
        scored_tokens: 1000,
        nll_sum,
        non_finite: 0,
        decided_margin: 2.0,
        decided_positions: 600,
        decided_flips: 3,
        max_flip_margin: 2.7,
        logit_error_p99: 0.123_456_789_012_345_67,
        logit_error_max: 1.0 / 3.0,
    }
}

const WORKLOAD: PrecisionWorkload = PrecisionWorkload {
    input_len: 512,
    output_len: 64,
    concurrency: 1,
};

fn timing(total_ms: f64) -> TimingMeasurement {
    TimingMeasurement {
        workload: WORKLOAD,
        repeats: 5,
        total_ms,
        ttft_ms: 100.0,
        tpot_ms: 13.0,
        output_tok_s: 68.6,
        relative_spread: 0.01,
        peak_memory_bytes: None,
    }
}

pub(super) fn report() -> PrecisionReport {
    let mut report = PrecisionReport::new(PrecisionSearch {
        format: Fp4Format::MxFp4,
        objective: PrecisionObjective::Latency,
        workloads: vec![WORKLOAD],
        budget: QualityBudget::new(0.02).unwrap(),
        corpus: CorpusFingerprint::of(b"text"),
        max_trials: 4,
    });
    report.trials = vec![
        Trial {
            arm: TrialArm::ForcedW4a16,
            outcome: TrialOutcome::Control,
            quality: vec![
                quality(EvaluationSplit::Tuning, 2000.0),
                quality(EvaluationSplit::HeldOut, 2000.0),
            ],
            timing: vec![timing(1349.0)],
            dispatch: vec![],
        },
        Trial {
            arm: TrialArm::Candidate(candidate()),
            outcome: TrialOutcome::Accepted,
            quality: vec![
                quality(EvaluationSplit::Tuning, 2010.0),
                quality(EvaluationSplit::HeldOut, 2012.0),
            ],
            timing: vec![timing(933.0)],
            dispatch: vec![DispatchRecord {
                operation: Fp4Operation::RoutedMoe,
                phase: InferencePhase::Prefill,
                rows: 512,
                requested: Fp4Mode::W4a4,
                effective: Fp4Mode::W4a4,
                kernel: "mxfp4-grouped-moe-blackwell-cutlass".into(),
                fallback_reason: None,
            }],
        },
        Trial {
            arm: TrialArm::Candidate(
                PrecisionCandidate::new(
                    Fp4Format::MxFp4,
                    PhaseModes::uniform(Fp4Mode::W4a4),
                    RowRules::all(),
                    vec![],
                )
                .unwrap(),
            ),
            outcome: TrialOutcome::Rejected(Rejection {
                reason: RejectionReason::OverQualityBudget,
                detail: "8.45% over 2%".into(),
            }),
            quality: vec![quality(EvaluationSplit::Tuning, 2081.0)],
            timing: vec![],
            dispatch: vec![],
        },
    ];
    report.selected = Some(candidate());
    report
}

// ── Candidates ───────────────────────────────────────────────────────────────

#[test]
fn a_candidate_asks_for_w4a4_only_where_every_condition_holds() {
    let c = candidate();
    for phase in InferencePhase::ALL {
        let expected = match phase {
            InferencePhase::Prefill | InferencePhase::ChunkedPrefill => Fp4Mode::W4a4,
            _ => Fp4Mode::W4a16,
        };
        assert_eq!(
            c.requested_mode(&query(phase, 512, 10)),
            expected,
            "{phase:?}"
        );
        for layer in [0, 3, 20, 23] {
            assert_eq!(
                c.requested_mode(&query(phase, 512, layer)),
                Fp4Mode::W4a16,
                "{phase:?} layer {layer}"
            );
        }
    }
    let base = query(InferencePhase::Prefill, 512, 10);
    for declined in [
        PrecisionQuery { rows: 0, ..base },
        PrecisionQuery {
            format: Fp4Format::NvFp4,
            ..base
        },
        PrecisionQuery {
            layer: LayerPosition::Unknown,
            ..base
        },
    ] {
        assert_eq!(c.requested_mode(&declined), Fp4Mode::W4a16, "{declined:?}");
    }
    // Protected layers are decoder layers, so the output head is not one.
    let head = PrecisionQuery {
        operation: Fp4Operation::Dense,
        layer: LayerPosition::Outside,
        projection: None,
        ..base
    };
    assert_eq!(c.requested_mode(&head), Fp4Mode::W4a4);
}

#[test]
fn the_unknown_phase_stays_on_w4a16_even_for_full_w4a4() {
    let full = PrecisionCandidate::new(
        Fp4Format::MxFp4,
        PhaseModes::uniform(Fp4Mode::W4a4),
        RowRules::all(),
        vec![],
    )
    .unwrap();
    assert_eq!(
        full.requested_mode(&query(InferencePhase::Unknown, 64, 5)),
        Fp4Mode::W4a16
    );
    // Without protection, an unidentified layer is not a reason to decline.
    let no_layer = PrecisionQuery {
        layer: LayerPosition::Unknown,
        ..query(InferencePhase::Decode, 1, 0)
    };
    assert_eq!(full.requested_mode(&no_layer), Fp4Mode::W4a4);
}

#[test]
fn row_ranges_may_leave_a_gap() {
    let c = PrecisionCandidate::new(
        Fp4Format::MxFp4,
        PhaseModes::uniform(Fp4Mode::W4a4),
        RowRules::uniform(vec![rows(128, None), rows(1, 4)]),
        vec![],
    )
    .unwrap();
    for (n, mode) in [
        (1, Fp4Mode::W4a4),
        (4, Fp4Mode::W4a4),
        (5, Fp4Mode::W4a16),
        (127, Fp4Mode::W4a16),
        (128, Fp4Mode::W4a4),
        (u32::MAX, Fp4Mode::W4a4),
    ] {
        assert_eq!(
            c.requested_mode(&query(InferencePhase::Decode, n, 0)),
            mode,
            "{n} rows"
        );
    }
}

#[test]
fn each_operation_has_its_own_rows() {
    let c = PrecisionCandidate::new(
        Fp4Format::NvFp4,
        PhaseModes::uniform(Fp4Mode::W4a4),
        RowRules {
            dense: vec![rows(33, None)],
            gated_mlp: vec![],
            routed_moe: vec![rows(128, None)],
        },
        vec![],
    )
    .unwrap();
    let mode = |operation, rows| {
        c.requested_mode(&PrecisionQuery {
            format: Fp4Format::NvFp4,
            operation,
            ..query(InferencePhase::Prefill, rows, 0)
        })
    };
    assert_eq!(mode(Fp4Operation::Dense, 64), Fp4Mode::W4a4);
    assert_eq!(mode(Fp4Operation::RoutedMoe, 64), Fp4Mode::W4a16);
    assert_eq!(mode(Fp4Operation::RoutedMoe, 128), Fp4Mode::W4a4);
    assert_eq!(mode(Fp4Operation::GatedMlp, 4096), Fp4Mode::W4a16);
    assert!(
        c.to_string()
            .ends_with("; dense rows 33+; gated_mlp rows none; routed_moe rows 128+"),
        "{c}"
    );
}

#[test]
fn a_protected_group_also_stops_a_launch_that_may_contain_it() {
    let c = PrecisionCandidate::new(
        Fp4Format::MxFp4,
        PhaseModes::uniform(Fp4Mode::W4a4),
        RowRules::all(),
        vec![protect(2, 2, ProjectionGroup::Down)],
    )
    .unwrap();
    assert!(c.protects(LayerPosition::Decoder(2), Some(ProjectionGroup::Down)));
    assert!(!c.protects(LayerPosition::Decoder(2), Some(ProjectionGroup::Gate)));
    assert!(
        c.protects(LayerPosition::Decoder(2), None),
        "a fused launch"
    );
    assert!(!c.protects(LayerPosition::Decoder(1), None));
    assert!(c.protects(LayerPosition::Unknown, Some(ProjectionGroup::Down)));
}

#[test]
fn equal_assignments_have_one_spelling() {
    let build = |r: Vec<RowRange>, p: Vec<ProtectedRange>| {
        let r = RowRules::uniform(r);
        PrecisionCandidate::new(Fp4Format::NvFp4, PhaseModes::prefill_only(), r, p).unwrap()
    };
    let split = build(
        vec![
            rows(9, 16),
            rows(1, 8),
            rows(4, 12),
            rows(32, None),
            rows(64, 65),
        ],
        vec![
            protect(5, 9, None),
            protect(0, 4, None),
            protect(0, 4, None),
        ],
    );
    let joined = build(vec![rows(1, 16), rows(32, None)], vec![protect(0, 9, None)]);
    assert_eq!(split, joined);
    assert_eq!(split.to_string(), joined.to_string());
    assert_eq!(
        serde_json::to_string(&split).unwrap(),
        serde_json::to_string(&joined).unwrap()
    );
    assert_eq!(
        joined.to_string(),
        "nvfp4 w4a4 in prefill, chunked_prefill; rows 1-16, 32+; w4a16 on layers 0-9"
    );
    // The largest count and no bound are the same, and a group adds nothing
    // to layers that are protected whole.
    let group = |first, last| protect(first, last, ProjectionGroup::Gate);
    assert_eq!(
        build(
            vec![rows(1, u32::MAX)],
            vec![protect(2, 5, None), protect(8, 8, None), group(0, 9)],
        ),
        build(
            vec![RowRange::ALL],
            vec![
                group(9, 9),
                group(6, 7),
                group(0, 1),
                protect(8, 8, None),
                protect(2, 5, None),
            ],
        )
    );
    assert_eq!(
        build(
            vec![RowRange::ALL],
            vec![protect(3, u32::MAX, None), group(3, u32::MAX)]
        )
        .protected(),
        [protect(3, u32::MAX, None)]
    );
    // Row and layer ranges mean nothing without a W4A4 phase, nor a phase
    // without rows.
    let control = PrecisionCandidate::new(
        Fp4Format::NvFp4,
        PhaseModes::uniform(Fp4Mode::W4a16),
        RowRules::uniform(vec![rows(1, 4)]),
        vec![protect(0, 1, None)],
    )
    .unwrap();
    assert_eq!(control, PrecisionCandidate::w4a16(Fp4Format::NvFp4));
    assert!(build(vec![], vec![protect(0, 1, None)]).is_w4a16());
}

#[test]
fn invalid_candidates_are_refused_when_built_and_when_read() {
    let build = |phases, r, p| PrecisionCandidate::new(Fp4Format::NvFp4, phases, r, p);
    let w4a4 = PhaseModes::uniform(Fp4Mode::W4a4);
    let auto_decode = PhaseModes {
        decode: Fp4Mode::Auto,
        ..w4a4
    };
    assert!(build(auto_decode, RowRules::all(), vec![]).is_err());
    assert!(build(w4a4, RowRules::uniform(vec![rows(0, 4)]), vec![]).is_err());
    assert!(build(w4a4, RowRules::uniform(vec![rows(5, 4)]), vec![]).is_err());
    assert!(build(w4a4, RowRules::all(), vec![protect(3, 2, None)]).is_err());
    let too_many = RowRules::uniform(vec![rows(1, 1); MAX_CANDIDATE_RANGES + 1]);
    assert!(build(w4a4, too_many, vec![]).is_err());
    // Cutting must not produce a candidate that is refused when read back.
    let mut cut: Vec<_> = (0..1000u32).map(|i| protect(2 * i, 2 * i, None)).collect();
    cut.push(protect(0, 2000, ProjectionGroup::Gate));
    assert!(build(w4a4, RowRules::all(), cut).is_err());

    let good = serde_json::to_value(candidate()).unwrap();
    assert_eq!(
        serde_json::from_value::<PrecisionCandidate>(good.clone()).unwrap(),
        candidate()
    );
    let edit = |path: &str, value: Option<Value>| {
        let mut v = good.clone();
        let (parent, key) = path.rsplit_once('/').unwrap();
        let object = v.pointer_mut(parent).unwrap().as_object_mut().unwrap();
        match value {
            Some(value) => object.insert(key.into(), value),
            None => object.remove(key),
        };
        serde_json::from_value::<PrecisionCandidate>(v)
    };
    for (path, value) in [
        ("/format", Some(json!("nvfp8"))),
        ("/phases/decode", Some(json!("auto"))),
        ("/phases/decode", Some(json!("w4a8"))),
        ("/phases/decode", None),
        ("/phases/warmup", Some(json!("w4a4"))),
        ("/w4a4_rows", None),
        ("/w4a4_rows", Some(json!([]))),
        ("/w4a4_rows/routed_moe", None),
        ("/w4a4_rows/convolution", Some(json!([]))),
        ("/w4a4_rows/dense/0/max", None),
        ("/w4a4_rows/dense/0/min", Some(json!(0))),
        ("/protected", None),
        ("/protected/0/projection", Some(json!("router"))),
        ("/protected/0/layers/last", None),
        ("/future", Some(json!(true))),
    ] {
        assert!(edit(path, value.clone()).is_err(), "{path} = {value:?}");
    }
}

// ── Quality ──────────────────────────────────────────────────────────────────

#[test]
fn a_budget_is_a_finite_fraction() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01, 1.01] {
        assert!(QualityBudget::new(bad).is_err(), "{bad}");
    }
    let budget = QualityBudget::new(0.02).unwrap();
    assert!(budget.admits_ppl_increase(-0.5));
    assert!(budget.admits_ppl_increase(0.02));
    assert!(!budget.admits_ppl_increase(0.0201));
    assert!(!budget.admits_ppl_increase(f64::NAN));
    assert!(!budget.admits_ppl_increase(f64::NEG_INFINITY));
    assert!(!QualityBudget::new(0.0).unwrap().admits_ppl_increase(1e-9));
}

#[test]
fn ppl_increase_needs_paired_finite_measurements() {
    let reference = quality(EvaluationSplit::Tuning, 2000.0);
    let worse = quality(EvaluationSplit::Tuning, 2020.0);
    let increase = worse.ppl_increase_over(&reference).unwrap();
    assert!(
        (increase - (0.02f64.exp() - 1.0)).abs() < 1e-12,
        "{increase}"
    );
    for unpaired in [
        QualityMeasurement {
            split: EvaluationSplit::HeldOut,
            ..worse
        },
        QualityMeasurement {
            context_tokens: 0,
            ..worse
        },
        QualityMeasurement {
            forward_tokens: 4,
            ..worse
        },
        QualityMeasurement {
            scored_tokens: 999,
            ..worse
        },
        QualityMeasurement {
            non_finite: u64::MAX,
            ..worse
        },
        QualityMeasurement {
            nll_sum: f64::NAN,
            ..worse
        },
    ] {
        assert_eq!(unpaired.ppl_increase_over(&reference), None, "{unpaired:?}");
    }
}

#[test]
fn a_corpus_fingerprint_is_the_sha256_of_its_bytes() {
    let abc = CorpusFingerprint::of(b"abc");
    assert_eq!(
        abc.sha256,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(abc.bytes, 3);
}

// ── Reports ──────────────────────────────────────────────────────────────────

#[test]
fn a_report_round_trips_to_the_same_text() {
    let text = report().to_json().unwrap();
    let read = PrecisionReport::from_json(&text).unwrap();
    assert_eq!(read.to_json().unwrap(), text);
    assert_eq!(read.selected, report().selected);
    assert_eq!(read.search, report().search);
    assert!(text.ends_with("}\n"));
    // The wire names other tools will read.
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["schema"], 1);
    assert_eq!(v["search"]["format"], "mxfp4");
    assert_eq!(v["search"]["budget"]["max_ppl_increase"], 0.02);
    assert_eq!(v["trials"][0]["arm"], "forced_w4a16");
    assert_eq!(
        v["trials"][1]["arm"]["candidate"]["phases"],
        json!({
            "prefill": "w4a4", "chunked_prefill": "w4a4", "decode": "w4a16",
            "speculative_verify": "w4a16", "mixed_batch": "w4a16"
        })
    );
    assert_eq!(v["trials"][1]["dispatch"][0]["operation"], "routed_moe");
    assert_eq!(
        v["trials"][2]["outcome"]["rejected"]["reason"],
        "over_quality_budget"
    );
}

#[test]
fn measured_values_survive_json_exactly_after_the_first_write() {
    let mut x = 1.234_567_890_123_456_7e-10_f64;
    while x < 1e12 {
        let written = measured_digits(x);
        let read: f64 = serde_json::from_str(&serde_json::to_string(&written).unwrap()).unwrap();
        assert_eq!(read.to_bits(), written.to_bits(), "{x}");
        assert_eq!(measured_digits(written).to_bits(), written.to_bits());
        assert!((written - x).abs() <= x * 1e-11);
        x *= 1.37;
    }
    assert_eq!(measured_digits(1e-12), 0.0);
}

#[test]
fn other_schemas_are_refused_before_their_fields() {
    let mut v: Value = serde_json::from_str(&report().to_json().unwrap()).unwrap();
    v["schema"] = json!(2);
    v["from_the_future"] = json!({});
    assert_eq!(
        PrecisionReport::from_json(&v.to_string()),
        Err(PrecisionError::UnsupportedSchema {
            found: 2,
            supported: 1
        })
    );
    v["schema"] = json!(0);
    assert!(matches!(
        PrecisionReport::from_json(&v.to_string()),
        Err(PrecisionError::UnsupportedSchema { found: 0, .. })
    ));
    v["schema"] = json!(1);
    let unknown_field = PrecisionReport::from_json(&v.to_string()).unwrap_err();
    assert!(
        unknown_field.to_string().contains("from_the_future"),
        "{unknown_field}"
    );
    for text in ["", "[]", "{}", r#"{"schema":"1"}"#, r#"{"schema":1}"#] {
        assert!(
            matches!(
                PrecisionReport::from_json(text),
                Err(PrecisionError::Malformed(_))
            ),
            "{text:?}"
        );
    }
}

#[test]
fn unknown_or_missing_report_values_are_refused() {
    let good: Value = serde_json::from_str(&report().to_json().unwrap()).unwrap();
    for (pointer, value) in [
        ("/search/objective", json!("energy")),
        (
            "/search/budget",
            json!({"max_ppl_increase": 0.02, "max_flips": 1}),
        ),
        ("/search/budget/max_ppl_increase", json!(2.0)),
        ("/search/budget/max_ppl_increase", json!(null)),
        ("/search/corpus/sha256", json!("abc")),
        ("/search/workloads", json!([])),
        ("/search/max_trials", json!(1)),
        ("/trials/0/arm", json!("forced_w4a8")),
        ("/trials/1/dispatch/0/phase", json!("warmup")),
        ("/trials/1/dispatch/0/effective", json!("auto")),
        ("/trials/1/quality/0/nll_sum", json!(null)),
        ("/trials/1/quality/0/non_finite", json!(1)),
        ("/trials/1/quality/0/decided_flips", json!(601)),
        ("/trials/1/timing/0/workload/concurrency", json!(8)),
        ("/trials/1/timing", json!([])),
        ("/trials/2/outcome/rejected/reason", json!("vibes")),
        ("/trials/2/outcome", json!("control")),
        ("/trials/2/arm", json!("forced_w4a16")),
    ] {
        let mut v = good.clone();
        *v.pointer_mut(pointer).unwrap() = value.clone();
        assert!(
            PrecisionReport::from_json(&v.to_string()).is_err(),
            "{pointer} = {value}"
        );
    }
    let mut v = good;
    v.as_object_mut().unwrap().remove("selected");
    assert!(PrecisionReport::from_json(&v.to_string()).is_err());
}

#[test]
fn only_an_accepted_trial_with_held_out_quality_can_be_selected() {
    let mut r = report();
    r.trials[1].quality.pop();
    assert!(r.to_json().is_err(), "no held-out measurement");
    r.selected = None;
    assert!(r.to_json().is_ok(), "keeping the default is always valid");

    let mut r = report();
    r.trials.remove(0);
    assert!(r.to_json().is_err(), "no W4A16 reference");
    let mut r = report();
    r.trials[0].quality.pop();
    assert!(r.to_json().is_err(), "no held-out reference");
    let mut r = report();
    r.search.workloads.push(PrecisionWorkload {
        concurrency: 8,
        ..WORKLOAD
    });
    assert!(r.to_json().is_err(), "a workload without a timing");

    let mut r = report();
    let TrialArm::Candidate(rejected) = r.trials[2].arm.clone() else {
        panic!("a candidate")
    };
    r.selected = Some(rejected);
    assert!(r.to_json().is_err(), "a rejected trial");
}

#[test]
fn a_report_never_writes_a_non_finite_measurement() {
    let mut r = report();
    r.trials[1].timing[0].tpot_ms = f64::NAN;
    assert!(r.to_json().is_err());
    let mut r = report();
    r.trials[2].quality[0].logit_error_max = f64::INFINITY;
    assert!(r.to_json().is_err());
}
