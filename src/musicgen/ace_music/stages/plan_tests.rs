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

use super::{Plan, PlanField, closed, given_prefix, replace_duration};

const PLAN: &str = "<think>\nbpm: 96\ncaption: calm\nduration: 60\nlanguage: no\n\
                    timesignature: 4/4\n</think>";

#[test]
fn bare_words_stay_text() {
    let plan = Plan::parse(PLAN).expect("plan");
    assert_eq!(plan.metadata.language.as_deref(), Some("no"));
    assert_eq!(plan.metadata.time_signature.as_deref(), Some("4/4"));
    assert_eq!(plan.duration_seconds, 60.0);
}

#[test]
fn text_after_the_marker_is_not_the_plan() {
    assert_eq!(closed(&format!("{PLAN}\nmore</think>")), Some(PLAN));
    assert_eq!(closed("<think>\nbpm: 96\n"), None);
}

/// Forcing each field in turn ends: after one pass per field nothing is left.
#[test]
fn forcing_settles_one_field_per_pass() {
    let given = [
        (PlanField::Bpm, "120".to_string()),
        (PlanField::Duration, "45".to_string()),
        (PlanField::KeyScale, "C major".to_string()),
        (PlanField::TimeSignature, "3".to_string()),
    ];
    // A model that ignores what was given writes the rest of `PLAN` again.
    let mut plan = PLAN.to_string();
    let mut passes = 0;
    while let Some(prefix) = given_prefix(&plan, &given) {
        plan = format!("{prefix}</think>");
        passes += 1;
        assert!(passes <= given.len());
    }
    assert_eq!(passes, 4);
}

#[test]
fn a_duration_is_replaced_once_or_not_at_all() {
    let replaced = replace_duration(PLAN, "30").expect("replaced");
    assert_eq!(replaced, PLAN.replace("duration: 60", "duration: 30"));
    for plan in [
        PLAN.replace("duration: 60", "duration: 60\nduration: 61"),
        PLAN.replace("duration: 60\n", ""),
        PLAN.replace("<think>", ""),
        "</think><think>".to_string(),
    ] {
        assert!(replace_duration(&plan, "30").is_err(), "{plan}");
    }
}
