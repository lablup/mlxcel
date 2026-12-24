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

use super::*;

#[test]
fn prompts_differ_from_the_first_word_across_requests_and_runs() {
    let a = prompt_text(1, 0, 40);
    assert_eq!(a, prompt_text(1, 0, 40), "deterministic");
    assert_eq!(a.split(' ').count(), 40);
    let first = |s: &str| s.split(' ').take(3).collect::<Vec<_>>().join(" ");
    let mut seen = std::collections::HashSet::new();
    for seed in 0..4 {
        for i in 0..64 {
            seen.insert(first(&prompt_text(seed, i, 40)));
        }
    }
    // 256 prompts, three-word prefixes from a 50-word list: nearly all unique.
    assert!(seen.len() > 240, "{} distinct prefixes", seen.len());
}

#[test]
fn the_search_space_follows_device_checkpoint_and_numerics() {
    let b200 = DeviceSignature {
        name: "NVIDIA B200".into(),
        arch: Some("sm_100".into()),
    };
    let nvfp4 = ModelSignature {
        model_type: "gemma4".into(),
        quantization: "nvfp4".into(),
        hidden_size: 5376,
        num_hidden_layers: 60,
    };
    let names = |v: Vec<&Knob>| v.iter().map(|k| k.name).collect::<Vec<_>>();
    let exact = names(search_space(&[], false, &b200, &nvfp4).unwrap());
    assert!(exact.contains(&"MLXCEL_QUANT_ROWS_MIN"));
    assert!(
        !exact.contains(&"MLXCEL_PAGED_SPLIT_LPT"),
        "numerics knobs need --include-numeric"
    );
    assert!(
        names(search_space(&[], true, &b200, &nvfp4).unwrap()).contains(&"MLXCEL_PAGED_SPLIT_LPT")
    );
    let apple = DeviceSignature {
        name: "M5".into(),
        arch: None,
    };
    let affine = ModelSignature {
        quantization: "affine4".into(),
        ..nvfp4.clone()
    };
    let rdna = DeviceSignature {
        name: "Radeon".into(),
        arch: Some("gfx1151".into()),
    };
    assert!(search_space(&["MLXCEL_SDPA_FOLD_POW2".into()], true, &rdna, &affine).is_err());
    assert!(search_space(&["MLXCEL_PREFILL_CHUNK".into()], false, &rdna, &affine).is_ok());
    let apple_knobs = names(search_space(&[], false, &apple, &affine).unwrap());
    assert!(
        apple_knobs.iter().all(|k| !k.contains("SDPA")),
        "{apple_knobs:?}"
    );
    assert!(apple_knobs.contains(&"MLXCEL_PREFILL_CHUNK"));
    assert_eq!(
        names(search_space(&["MLXCEL_SDPA_FOLD_POW2".into()], false, &apple, &affine).unwrap()),
        vec!["MLXCEL_SDPA_FOLD_POW2"]
    );
    assert!(search_space(&["LD_PRELOAD".into()], false, &b200, &nvfp4).is_err());
}

#[test]
fn the_glimmer_switch_is_searched_only_on_apple_glimmer_with_numerics() {
    let names = |v: Vec<&Knob>| v.iter().map(|k| k.name).collect::<Vec<_>>();
    let apple = DeviceSignature {
        name: "M3".into(),
        arch: None,
    };
    let gb10 = DeviceSignature {
        name: "NVIDIA GB10".into(),
        arch: Some("sm_121".into()),
    };
    let glimmer = ModelSignature {
        model_type: "muse_glimmer".into(),
        quantization: "affine4".into(),
        hidden_size: 6656,
        num_hidden_layers: 52,
    };
    let llama = ModelSignature {
        model_type: "llama".into(),
        ..glimmer.clone()
    };
    const SWITCH: &str = "MLXCEL_GLIMMER_ROW_INVARIANT";
    assert!(names(search_space(&[], true, &apple, &glimmer).unwrap()).contains(&SWITCH));
    assert!(
        !names(search_space(&[], false, &apple, &glimmer).unwrap()).contains(&SWITCH),
        "it changes greedy text, so it needs --include-numeric"
    );
    assert!(!names(search_space(&[], true, &apple, &llama).unwrap()).contains(&SWITCH));
    assert!(!names(search_space(&[], true, &gb10, &glimmer).unwrap()).contains(&SWITCH));
}

#[test]
fn civil_dates() {
    assert_eq!(civil_date(0), "1970-01-01");
    assert_eq!(civil_date(20_434), "2025-12-12");
    assert_eq!(civil_date(11_016), "2000-02-29");
}
