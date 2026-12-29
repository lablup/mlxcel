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

use super::*;
use mlxcel_core::autotune::precision::{PhaseModes, RowRules};

fn fixture(rows: &[[f32; 3]]) -> Block {
    Block {
        phase: InferencePhase::Prefill,
        context: 0,
        width: rows.len() as u32,
        targets: vec![0; rows.len()],
        logits: rows.iter().flatten().copied().collect(),
        dtype: 1,
        mask: 1 << 51,
    }
}

fn gate(rows: &[[f32; 3]], split: EvaluationSplit) -> QualityResult {
    let reference = fixture(&vec![[4., 1., 0.]; rows.len()]);
    let actual = fixture(rows);
    let compare = |b| {
        metrics::compare(
            std::slice::from_ref(&reference),
            std::slice::from_ref(b),
            split,
        )
        .unwrap()
    };
    let measurement = compare(&actual);
    let controls = compare(&reference);
    let delta = metrics::relative(&measurement, &controls);
    let mut result = QualityResult {
        split,
        plan: QualityPlan::default(),
        budget: QualityBudget::new(0.02).unwrap(),
        corpus: CorpusFingerprint::of(b"all"),
        token_fingerprint: CorpusFingerprint::of(b"part"),
        bos: Some(1),
        logits_dtype: 1,
        decided_margin: metrics::DECIDED_MARGIN,
        min_decided: metrics::MIN_DECIDED,
        max_decided_flips: 0,
        reference: controls.clone(),
        repeat: controls.clone(),
        unchanged_default: controls,
        candidate: measurement,
        dispatch: vec![],
        ppl_increase: delta,
        ppl_increase_over_default: delta,
        rejection: None,
    };
    result.rejection = metrics::reject(&result);
    result
}

#[test]
fn quality_uses_token_weighted_nll_and_reports_logit_tails() {
    let base = fixture(&[[4., 1., 0.]; 3]);
    let delta = fixture(&[[4., 1., 0.], [4., 0., 1.], [4., 1., 2.]]);
    let m = metrics::compare(&[base], &[delta], EvaluationSplit::Tuning).unwrap()[0];
    assert_eq!(m.scored_tokens, 3);
    assert_eq!(m.logit_error_max, 2.);
    assert_eq!(m.logit_error_p99, 2.);
    let one = QualityMeasurement {
        scored_tokens: 1,
        nll_sum: 0.,
        ..m
    };
    let three = QualityMeasurement {
        scored_tokens: 3,
        nll_sum: 0.,
        ..m
    };
    let measured = QualityMeasurement { nll_sum: 1., ..one };
    let increase = metrics::relative(&[measured, three], &[one, three]).unwrap();
    assert!((increase - 0.25_f64.exp_m1()).abs() < 1e-12);
    assert!(metrics::relative(&[one], &[three]).is_none());
    assert!(metrics::relative(&[], &[]).is_none());
}

#[test]
fn quality_rejects_the_fast_inaccurate_trial_and_hides_held_out_scores() {
    let accurate = gate(&[[4., 1., 0.]; 8], EvaluationSplit::Tuning);
    let fast = gate(&[[0., 4., 1.]; 8], EvaluationSplit::Tuning);
    assert_eq!(fast.candidate[0].decided_flips, 8);
    assert_eq!(fast.candidate[0].max_flip_margin, 3.);
    let held = gate(&[[4., 1., 0.]; 8], EvaluationSplit::HeldOut);
    let winner = [(10, &accurate), (1, &fast), (2, &held)]
        .into_iter()
        .filter(|(_, result)| result.ranking_delta().is_some())
        .map(|(time, _)| time)
        .min();
    assert_eq!(winner, Some(10));
    assert_eq!(accurate.ppl_increase, Some(0.));
    assert!(held.rejection.is_none());
    let ppl_only = gate(&[[2., 1., 0.]; 8], EvaluationSplit::Tuning);
    assert_eq!(ppl_only.candidate[0].decided_flips, 0);
    assert_eq!(
        ppl_only.rejection.unwrap().reason,
        RejectionReason::OverQualityBudget
    );
    let mut no_budget = fast;
    no_budget.budget = QualityBudget::new(1.).unwrap();
    no_budget.ppl_increase = Some(-0.1);
    assert_eq!(
        metrics::reject(&no_budget).unwrap().reason,
        RejectionReason::OverQualityBudget
    );
}

#[test]
fn quality_fails_closed_on_drift_missing_data_and_non_finite_logits() {
    let mut drift = gate(&[[4., 1., 0.]; 8], EvaluationSplit::Tuning);
    drift.repeat[0].logit_error_max = 0.01;
    assert_eq!(
        metrics::reject(&drift).unwrap().reason,
        RejectionReason::TrialFailed
    );
    let short = gate(&[[4., 1., 0.]; 7], EvaluationSplit::Tuning);
    assert_eq!(
        short.rejection.unwrap().reason,
        RejectionReason::InsufficientCoverage
    );
    let nan = gate(&[[4., 1., f32::NAN]; 8], EvaluationSplit::Tuning);
    assert_eq!(nan.candidate[0].non_finite, 8);
    assert_eq!(nan.rejection.unwrap().reason, RejectionReason::NonFinite);
    assert!(metrics::compare(&[], &[], EvaluationSplit::Tuning).is_err());
    let a = fixture(&[[4., 1., 0.]]);
    let mut b = a.clone();
    b.targets[0] = 1;
    assert!(metrics::compare(&[a], &[b], EvaluationSplit::Tuning).is_err());
}

#[test]
fn quality_rejects_unexpected_fallback_even_on_one_forward() {
    let c = PrecisionCandidate::new(
        Fp4Format::MxFp4,
        PhaseModes::prefill_only(),
        RowRules::all(),
        vec![],
    )
    .unwrap();
    let pre = fixture(&[[4., 1., 0.]]);
    let mut dec = pre.clone();
    dec.phase = InferencePhase::Decode;
    dec.mask = 1 << 49;
    let (trace, failure) = dispatch::observe(&[pre.clone(), dec.clone()], &c);
    assert!(failure.is_none());
    assert_eq!(trace[1].effective, Fp4Mode::W4a16);
    dec.phase = InferencePhase::Prefill;
    let (_, failure) = dispatch::observe(&[pre, dec], &c);
    assert_eq!(failure.unwrap().reason, RejectionReason::UnexpectedFallback);
}

#[test]
fn quality_retains_prefill_cache_across_decode_and_verification() {
    let plan = QualityPlan {
        short_context: 3,
        long_context: 9,
        chunk: 4,
        ..QualityPlan::default()
    };
    let tokens: Vec<i32> = (0..200).collect();
    let data = partition(&tokens, Some(999), plan).unwrap();
    assert!(partition(&tokens[..10], Some(999), plan).is_err());
    assert_eq!(data.cases[0][0], 999);
    assert_eq!(data.cases[1][0], 999);
    assert!(data.cases[0].last().unwrap() < &data.cases[1][1]);
    let ids = &data.cases[1];
    let mut cache = Vec::<i32>::new();
    let mut phases = Vec::new();
    run_history(
        ids,
        9,
        plan,
        &mut cache,
        |kv, phase, start, input, labels| {
            assert_eq!(kv.as_slice(), &ids[..start as usize]);
            kv.extend_from_slice(input);
            assert_eq!(labels.last(), ids.get(kv.len()));
            phases.push((phase, input.len()));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(cache, &ids[..ids.len() - 1]);
    assert_eq!(
        &phases[..3],
        &[
            (InferencePhase::ChunkedPrefill, 4),
            (InferencePhase::ChunkedPrefill, 4),
            (InferencePhase::ChunkedPrefill, 1)
        ]
    );
    assert_eq!(phases[3], (InferencePhase::Decode, 1));
    assert_eq!(phases[35], (InferencePhase::SpeculativeVerify, 4));
}
