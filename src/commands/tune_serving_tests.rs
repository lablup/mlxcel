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

/// A retune replaces what this tuner measured and keeps the other tuners'
/// sections, the precision entries and anything a later version added.
#[test]
fn a_serving_retune_keeps_the_sections_it_does_not_own() {
    use mlxcel_core::autotune::catalog::{RocmSlots, parse_profiles};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.json");
    let device = DeviceSignature {
        name: "NVIDIA GB10".into(),
        arch: Some("sm_121".into()),
    };
    let model = ModelSignature {
        model_type: "gemma4".into(),
        quantization: "nvfp4".into(),
        hidden_size: 8,
        num_hidden_layers: 2,
    };
    let mut old = serde_json::to_value(TuningProfile::empty_for(&device, &model)).unwrap();
    old["env"] = json!({"MLXCEL_PREFILL_CHUNK": "1024"});
    old["kernel_tactics"] =
        json!([{"op": "gemma_norm_lane", "geometry": 8, "rows": 8, "value": 1}]);
    old["precision"] = json!({"schema": 9, "from": "another version"});
    old["later"] = json!({"x": 1});
    old["rocm_slots"] = serde_json::to_value(RocmSlots {
        uma: true,
        ctx_size: 1,
        kv_unified: true,
        pairs: 5,
        greedy_matches: true,
        slab_plan: true,
        prefill_rows: true,
        kv_scatter: true,
    })
    .unwrap();
    std::fs::write(&path, old.to_string()).unwrap();
    let write = |value: &str| {
        write_serving(
            &path,
            &device,
            &model,
            Workload::default(),
            BTreeMap::from([("MLXCEL_PREFILL_CHUNK".to_string(), value.to_string())]),
            Measured::default(),
        )
    };
    write("4096").unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let new: serde_json::Value = serde_json::from_str(&text).unwrap();
    for kept in ["kernel_tactics", "precision", "later", "device", "model"] {
        assert_eq!(new[kept], old[kept], "{kept}");
    }
    assert_eq!(new["env"]["MLXCEL_PREFILL_CHUNK"], "4096");
    assert!(new.get("rocm_slots").is_none());
    assert_eq!(parse_profiles(&text).unwrap().len(), 1);

    // A file that is not a profile is reported, not replaced.
    std::fs::write(&path, "{ broken").unwrap();
    assert!(write("2048").is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ broken");
}
