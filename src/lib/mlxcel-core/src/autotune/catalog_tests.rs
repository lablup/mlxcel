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

//! Tuning profile matching, priority and the knob allowlist.

use super::*;
use serde_json::json;

fn b200() -> DeviceSignature {
    DeviceSignature {
        name: "NVIDIA B200".into(),
        arch: Some("sm_100".into()),
    }
}

fn gb10() -> DeviceSignature {
    DeviceSignature {
        name: "NVIDIA GB10".into(),
        arch: Some("sm_121".into()),
    }
}

fn gemma4_nvfp4() -> ModelSignature {
    ModelSignature {
        model_type: "gemma4".into(),
        quantization: "nvfp4".into(),
        hidden_size: 5376,
        num_hidden_layers: 60,
    }
}

fn profile(
    name: &str,
    device: DeviceMatch,
    model: ModelMatch,
    env: &[(&str, &str)],
) -> TuningProfile {
    TuningProfile {
        schema: PROFILE_SCHEMA,
        name: name.into(),
        device,
        model,
        env: env
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
        ..Default::default()
    }
}

#[test]
fn quantization_labels_cover_mlx_modelopt_and_compressed_tensors() {
    let modelopt = json!({"model_type": "gemma4", "text_config": {"hidden_size": 5376, "num_hidden_layers": 60},
        "quantization_config": {"quant_algo": "NVFP4", "quant_method": "modelopt"}});
    assert_eq!(ModelSignature::from_config(&modelopt), gemma4_nvfp4());
    assert_eq!(
        quantization_label(&json!({"quantization": {"group_size": 64, "bits": 4}})),
        "affine4"
    );
    assert_eq!(
        quantization_label(
            &json!({"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}})
        ),
        "mxfp4"
    );
    assert_eq!(
        quantization_label(
            &json!({"quantization_config": {"format": "nvfp4-pack-quantized", "quant_method": "compressed-tensors"}})
        ),
        "nvfp4"
    );
    assert_eq!(
        quantization_label(&json!({"quantization_config": {"quant_method": "fp8"}})),
        "fp8"
    );
    assert_eq!(
        quantization_label(&json!({"torch_dtype": "bfloat16"})),
        "none"
    );
}

#[test]
fn a_contradicting_field_excludes_and_more_fields_score_higher() {
    let any_b200 = profile(
        "b200",
        DeviceMatch {
            name: Some("nvidia b200".into()),
            arch: None,
        },
        ModelMatch::default(),
        &[],
    );
    let exact = profile(
        "exact",
        DeviceMatch {
            name: Some("NVIDIA B200".into()),
            arch: Some("sm_100".into()),
        },
        ModelMatch {
            model_type: Some("gemma4".into()),
            quantization: Some("nvfp4".into()),
            hidden_size: Some(5376),
            num_hidden_layers: Some(60),
        },
        &[],
    );
    assert_eq!(any_b200.match_score(&b200(), &gemma4_nvfp4()), Some(1));
    assert_eq!(exact.match_score(&b200(), &gemma4_nvfp4()), Some(6));
    assert_eq!(exact.match_score(&gb10(), &gemma4_nvfp4()), None);
    let mut other = gemma4_nvfp4();
    other.hidden_size = 2560;
    assert_eq!(exact.match_score(&b200(), &other), None);
}

#[test]
fn the_higher_priority_source_wins_then_the_more_specific_profile() {
    let dev = DeviceMatch {
        name: Some("NVIDIA B200".into()),
        arch: None,
    };
    let specific = ModelMatch {
        model_type: Some("gemma4".into()),
        ..Default::default()
    };
    let builtin_specific = (
        ProfileSource::BuiltIn("x.json"),
        profile("builtin", dev.clone(), specific.clone(), &[]),
    );
    let user_loose = (
        ProfileSource::UserCache("u.json".into()),
        profile("user", dev.clone(), ModelMatch::default(), &[]),
    );
    let model_dir = (
        ProfileSource::ModelDir("m.json".into()),
        profile("modeldir", dev.clone(), specific.clone(), &[]),
    );
    let picked = select_profile(
        vec![
            builtin_specific.clone(),
            user_loose.clone(),
            model_dir.clone(),
        ],
        &b200(),
        &gemma4_nvfp4(),
    );
    assert_eq!(picked.unwrap().1.name, "user");
    let picked = select_profile(
        vec![builtin_specific.clone(), model_dir],
        &b200(),
        &gemma4_nvfp4(),
    );
    assert_eq!(picked.unwrap().1.name, "modeldir");
    let loose_builtin = (
        ProfileSource::BuiltIn("y.json"),
        profile("loose", dev, ModelMatch::default(), &[]),
    );
    let picked = select_profile(
        vec![loose_builtin, builtin_specific],
        &b200(),
        &gemma4_nvfp4(),
    );
    assert_eq!(picked.unwrap().1.name, "builtin");
    // A profile that names no device or model field never applies.
    let empty = (
        ProfileSource::UserCache("e.json".into()),
        profile("empty", DeviceMatch::default(), ModelMatch::default(), &[]),
    );
    assert!(select_profile(vec![empty], &b200(), &gemma4_nvfp4()).is_none());
}

#[test]
fn only_registered_knobs_with_allowed_values_in_scope_are_set() {
    let p = profile(
        "p",
        DeviceMatch {
            name: Some("NVIDIA B200".into()),
            arch: None,
        },
        ModelMatch::default(),
        &[
            ("LD_PRELOAD", "/tmp/x.so"),
            ("MLXCEL_W4A4_AUTOTUNE_CACHE", "/tmp/y"),
            ("MLXCEL_PREFILL_CHUNK", "999999"),
            ("MLXCEL_QUANT_ROWS_MIN", "64"),
            ("MLXCEL_SDPA_PREFILL_BUCKET", "256"),
            ("MLXCEL_ADMISSION_COALESCE_US", "2000"),
        ],
    );
    let plan = plan_env(&p, &b200(), &gemma4_nvfp4(), |n| {
        n == "MLXCEL_ADMISSION_COALESCE_US"
    });
    assert_eq!(
        plan.set,
        vec![
            ("MLXCEL_QUANT_ROWS_MIN".to_string(), "64".to_string()),
            ("MLXCEL_SDPA_PREFILL_BUCKET".to_string(), "256".to_string()),
        ]
    );
    assert!(
        plan.skipped
            .contains(&Skipped::Unknown("LD_PRELOAD".into()))
    );
    assert!(
        plan.skipped
            .contains(&Skipped::Unknown("MLXCEL_W4A4_AUTOTUNE_CACHE".into()))
    );
    assert!(plan.skipped.contains(&Skipped::BadValue(
        "MLXCEL_PREFILL_CHUNK".into(),
        "999999".into()
    )));
    assert!(
        plan.skipped
            .contains(&Skipped::OperatorSet("MLXCEL_ADMISSION_COALESCE_US".into()))
    );
    // The NVFP4 rows knob is sm_100 and NVFP4 only.
    let mut affine = gemma4_nvfp4();
    affine.quantization = "affine4".into();
    let plan = plan_env(&p, &b200(), &affine, |_| false);
    assert!(
        plan.skipped
            .contains(&Skipped::OutOfScope("MLXCEL_QUANT_ROWS_MIN".into()))
    );
    let plan = plan_env(&p, &gb10(), &gemma4_nvfp4(), |_| false);
    assert!(
        plan.skipped
            .contains(&Skipped::OutOfScope("MLXCEL_QUANT_ROWS_MIN".into()))
    );
}

#[test]
fn profile_files_hold_one_profile_or_a_list_and_other_schemas_are_dropped() {
    let one = r#"{"schema": 1, "name": "a", "device": {"name": "NVIDIA B200"}, "env": {"MLXCEL_PREFILL_CHUNK": "4096"}}"#;
    assert_eq!(parse_profiles(one).unwrap().len(), 1);
    let many = r#"[{"schema": 1, "name": "a"}, {"schema": 2, "name": "future"}]"#;
    let parsed = parse_profiles(many).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].name, "a");
    assert!(parse_profiles("{not json").is_err());
}

#[test]
fn every_builtin_profile_parses_and_sets_only_registered_values() {
    for (name, text) in BUILTIN_PROFILES {
        for p in parse_profiles(text).unwrap_or_else(|e| panic!("{name}: {e}")) {
            for (k, v) in &p.env {
                let knob = knob(k).unwrap_or_else(|| panic!("{name}: {k} is not a knob"));
                assert!(
                    knob.values.contains(&v.as_str()),
                    "{name}: {k}={v} not allowed"
                );
            }
        }
    }
}

#[test]
fn every_knob_is_documented() {
    let doc = include_str!("../../../../../docs/environment-variables.md");
    for k in KNOBS {
        assert!(
            doc.contains(&format!("| `{}` |", k.name)),
            "{} has no row in docs/environment-variables.md",
            k.name
        );
    }
}

#[test]
fn a_profile_sets_the_glimmer_switch_only_on_apple_glimmer() {
    let apple = DeviceSignature {
        name: "M3".into(),
        arch: None,
    };
    let glimmer = ModelSignature {
        model_type: "muse_glimmer".into(),
        quantization: "affine4".into(),
        hidden_size: 6656,
        num_hidden_layers: 52,
    };
    let profile = TuningProfile {
        env: [(
            "MLXCEL_GLIMMER_ROW_INVARIANT".to_string(),
            "always".to_string(),
        )]
        .into_iter()
        .collect(),
        ..TuningProfile::default()
    };
    let set = |device: &DeviceSignature, model: &ModelSignature| {
        plan_env(&profile, device, model, |_| false).set
    };
    assert_eq!(
        set(&apple, &glimmer),
        vec![(
            "MLXCEL_GLIMMER_ROW_INVARIANT".to_string(),
            "always".to_string()
        )]
    );
    let other = ModelSignature {
        model_type: "qwen3".into(),
        ..glimmer.clone()
    };
    assert!(set(&apple, &other).is_empty());
    assert!(set(&gb10(), &glimmer).is_empty());
    let bad = TuningProfile {
        env: [("MLXCEL_GLIMMER_ROW_INVARIANT".to_string(), "1".to_string())]
            .into_iter()
            .collect(),
        ..TuningProfile::default()
    };
    assert!(plan_env(&bad, &apple, &glimmer, |_| false).set.is_empty());
}
