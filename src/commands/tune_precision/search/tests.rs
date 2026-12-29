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

fn report() -> PrecisionReport {
    PrecisionReport::new(PrecisionSearch {
        format: Fp4Format::MxFp4,
        objective: PrecisionObjective::Latency,
        workloads: vec![PrecisionWorkload {
            input_len: 512,
            output_len: 64,
            concurrency: 1,
        }],
        budget: QualityBudget::new(0.02).unwrap(),
        corpus: CorpusFingerprint::of(b"fixture"),
        max_trials: 12,
    })
}

fn timing(total_ms: f64, relative_spread: f64, bytes: u64) -> TimingMeasurement {
    TimingMeasurement {
        workload: report().search.workloads[0],
        repeats: 3,
        total_ms,
        ttft_ms: 1.,
        tpot_ms: 0.5,
        output_tok_s: 64000. / total_ms,
        relative_spread,
        peak_memory_bytes: Some(bytes),
    }
}

fn measure(split: EvaluationSplit) -> QualityMeasurement {
    QualityMeasurement {
        split,
        context_tokens: 32,
        forward_tokens: 1,
        scored_tokens: 8,
        nll_sum: 12.,
        non_finite: 0,
        decided_margin: 2.,
        decided_positions: 3,
        decided_flips: 0,
        max_flip_margin: 0.,
        logit_error_p99: 0.,
        logit_error_max: 0.,
    }
}

fn trial(arm: TrialArm, outcome: TrialOutcome, total: f64, peak: u64) -> Trial {
    Trial {
        arm,
        outcome,
        quality: vec![measure(EvaluationSplit::Tuning)],
        timing: vec![timing(total, 0.01, peak)],
        dispatch: vec![],
    }
}

#[test]
fn baseline_survives_ties_noise_missing_memory_and_failed_quality() {
    let base = timing(100., 0.02, 100);
    for objective in [PrecisionObjective::Latency, PrecisionObjective::Throughput] {
        assert!(!promotion(&base, &base, objective, 0.01));
        assert!(!promotion(&timing(94., 0.1, 80), &base, objective, 0.01));
        assert!(promotion(&timing(90., 0.01, 80), &base, objective, 0.01));
        assert!(!promotion(
            &TimingMeasurement {
                peak_memory_bytes: None,
                ..timing(80., 0., 10)
            },
            &base,
            objective,
            0.01
        ));
    }
    let mut r = report();
    let c = starting_candidates(r.search.format, 24).unwrap().remove(0);
    r.trials.push(trial(
        TrialArm::Candidate(c),
        reject(
            RejectionReason::OverQualityBudget,
            "too fast and inaccurate",
        ),
        1.,
        50,
    ));
    finish(&mut r, |_| panic!("no eligible winner")).unwrap();
    assert!(r.selected.is_none());
}

#[test]
fn deterministic_bounded_refinement_and_resume() {
    let mut r = report();
    let seeds = starting_candidates(r.search.format, 24).unwrap();
    let first = next(&r, &seeds, 24).unwrap().unwrap();
    assert_eq!(first, seeds[0]);
    r.trials.push(trial(
        TrialArm::Candidate(first),
        TrialOutcome::Accepted,
        10.,
        80,
    ));
    let restored = PrecisionReport::from_json(&r.to_json().unwrap()).unwrap();
    let q = proposals(&r, &seeds, 24).unwrap();
    assert_eq!(q, proposals(&restored, &seeds, 24).unwrap());
    for group in [
        ProjectionGroup::Gate,
        ProjectionGroup::Up,
        ProjectionGroup::Down,
    ] {
        assert!(
            q.iter()
                .any(|c| c.protected().iter().any(|p| p.projection == Some(group)))
        );
    }
    r.search.max_trials = 1;
    assert!(next(&r, &seeds, 24).unwrap().is_none());
}

#[test]
fn one_held_out_attempt_no_second_choice_after_failure() {
    let mut r = report();
    let seeds = starting_candidates(r.search.format, 24).unwrap();
    r.trials.push(trial(
        TrialArm::ForcedW4a16,
        TrialOutcome::Control,
        100.,
        90,
    ));
    r.trials.push(trial(
        TrialArm::Candidate(seeds[0].clone()),
        TrialOutcome::Accepted,
        90.,
        80,
    ));
    r.trials.push(trial(
        TrialArm::Candidate(seeds[1].clone()),
        TrialOutcome::Accepted,
        90.,
        70,
    ));
    let mut accepted = r.clone();
    finish(&mut accepted, |_| {
        Ok((
            vec![measure(EvaluationSplit::HeldOut)],
            vec![measure(EvaluationSplit::HeldOut)],
            None,
        ))
    })
    .unwrap();
    assert_eq!(accepted.selected.as_ref(), Some(&seeds[1]));
    finish(&mut r, |c| {
        assert_eq!(c, &seeds[1]);
        Ok((
            vec![],
            vec![],
            Some(Rejection {
                reason: RejectionReason::InsufficientCoverage,
                detail: "missing".into(),
            }),
        ))
    })
    .unwrap();
    assert!(r.selected.is_none());
    assert!(finish(&mut r, |_| panic!("held-out data reused")).is_err());
}
