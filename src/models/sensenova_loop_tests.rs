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

//! SenseNova-Loop (#3217): plan validation, the mHC router against mlx-vlm
//! fixtures, the looped tiny model's cache and batching contracts, the
//! identity plan's bit-identity, precision and YaRN.

use mlxcel_core::cache::LayerStateKind;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::{Value, json};

use super::*;
use crate::models::Qwen35Model;
use crate::models::qwen3_5::{
    Qwen35AttentionVariant, Qwen35Config, Qwen35UnsupportedConfig, full_attention_geometry,
    validate_layer_types_declaration,
};
use crate::models::qwen3_5_mhc::{MhcRouter, merge, sinkhorn};

// ---------------------------------------------------------------------------
// Config and plan
// ---------------------------------------------------------------------------

/// The `sensenova_loop` case of mlx-vlm's `mlx_vlm/tests/model_cases.json`
/// (Blaizzy/mlx-vlm 4a59281a), verbatim.
fn upstream_case_config() -> Value {
    json!({
        "text_config": {
            "model_type": "qwen3_5_text", "hidden_size": 16, "intermediate_size": 32,
            "linear_num_value_heads": 2, "linear_num_key_heads": 2,
            "linear_key_head_dim": 32, "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 3, "num_hidden_layers": 4, "full_attention_interval": 2,
            "num_attention_heads": 2, "rms_norm_eps": 1e-05, "vocab_size": 32,
            "num_key_value_heads": 2, "max_position_embeddings": 128, "head_dim": 8,
            "rope_parameters": {"type": "default", "mrope_section": [1, 0, 0],
                "rope_theta": 10000, "partial_rotary_factor": 0.25},
            "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"]
        },
        "vision_config": {"depth": 1, "hidden_size": 16, "intermediate_size": 32,
            "out_hidden_size": 16, "num_heads": 2},
        "model_type": "sensenova_loop",
        "loop_settings": {"start": 1, "end": 3, "eval_count": 2, "counts": [2]},
        "mhc": {"start": 1, "end": 3, "streams": 2, "iterations": 20,
            "fixed_identity": false, "pre_scale": 1.0},
        "image_token_id": 29, "video_token_id": 28,
        "vision_start_token_id": 30, "vision_end_token_id": 31
    })
}

/// Recursive merge in the upstream harness's sense: objects merge key by key,
/// anything else (including `null`) replaces.
fn merged(base: &Value, overrides: &Value) -> Value {
    match (base, overrides) {
        (Value::Object(base), Value::Object(overrides)) => {
            let mut out = base.clone();
            for (key, value) in overrides {
                let next = match out.get(key) {
                    Some(existing) => merged(existing, value),
                    None => value.clone(),
                };
                out.insert(key.clone(), next);
            }
            Value::Object(out)
        }
        (_, value) => value.clone(),
    }
}

#[test]
fn upstream_case_yields_the_reference_plan_and_cache_types() {
    let plan = parse_loop_plan(&upstream_case_config()).expect("upstream case is valid");
    assert_eq!(plan.plan, vec![0, 1, 2, 1, 2, 3]);
    // ArraysCache, KVCache, ArraysCache, KVCache, ArraysCache, KVCache.
    assert_eq!(
        plan.visit_is_linear,
        vec![true, false, true, false, true, false]
    );
    let mhc = plan.mhc.expect("mhc declared");
    assert_eq!(
        (mhc.start, mhc.end, mhc.streams, mhc.iterations),
        (1, 3, 2, 20)
    );
    assert!(!mhc.fixed_identity);
    assert_eq!(mhc.router_rows(), 8);
}

#[test]
fn upstream_invalid_configs_are_named_load_errors() {
    let cases = [
        (
            "missing-loop",
            json!({"loop_settings": null}),
            "loop_settings",
        ),
        (
            "zero-passes",
            json!({"loop_settings": {"eval_count": 0, "counts": [0]}}),
            "loop_settings.eval_count",
        ),
        (
            "variable-passes",
            json!({"loop_settings": {"counts": [1, 2]}}),
            "loop_settings.counts",
        ),
        (
            "crossing-phase",
            json!({"mhc": {"start": 0}}),
            "mhc.start/mhc.end",
        ),
        (
            "invalid-streams",
            json!({"mhc": {"streams": 3}}),
            "mhc.streams",
        ),
        (
            "zero-iterations",
            json!({"mhc": {"iterations": 0}}),
            "mhc.iterations",
        ),
    ];
    for (id, overrides, field) in cases {
        let config = merged(&upstream_case_config(), &overrides);
        let error = parse_loop_plan(&config).expect_err(id);
        assert!(error.contains(field), "{id}: {error:?} should name {field}");
    }
}

#[test]
fn malformed_loop_and_router_fields_are_refused() {
    let cases = [
        (
            json!({"loop_settings": {"start": 1.0}}),
            "loop_settings.start",
        ),
        (
            json!({"loop_settings": {"end": 5}}),
            "loop_settings.start/loop_settings.end",
        ),
        (json!({"mhc": {"fixed_identity": 0}}), "mhc.fixed_identity"),
        (json!({"mhc": {"pre_scale": -1.0}}), "mhc.pre_scale"),
        (json!({"mhc": {"extra": 1}}), "unknown field"),
        (json!({"mhc": [1]}), "mhc must be an object"),
    ];
    for (overrides, field) in cases {
        let config = merged(&upstream_case_config(), &overrides);
        let error = parse_loop_plan(&config).expect_err(&overrides.to_string());
        assert!(error.contains(field), "{error:?} should name {field}");
    }
}

#[test]
fn an_unknown_layer_type_is_refused() {
    let config = merged(
        &upstream_case_config(),
        &json!({"text_config": {"layer_types":
            ["linear_attention", "sliding_attention", "linear_attention", "full_attention"]}}),
    );
    let error = parse_loop_plan(&config).expect_err("unknown layer type");
    assert!(error.contains("text_config.layer_types[1]"), "{error}");
    let refused = validate_layer_types_declaration(&config["text_config"]).expect_err("refused");
    assert!(
        matches!(refused, Qwen35UnsupportedConfig::LayerTypes(_)),
        "{refused}"
    );
}

#[test]
fn layer_types_that_disagree_with_the_interval_are_refused_with_both_values() {
    let config = merged(
        &upstream_case_config(),
        &json!({"text_config": {"full_attention_interval": 4}}),
    );
    let error = validate_layer_types_declaration(&config["text_config"]).expect_err("disagree");
    let message = error.to_string();
    assert!(message.contains("full_attention_interval=4"), "{message}");
    assert!(message.contains("linear_attention"), "{message}");
    // The agreeing upstream case passes.
    validate_layer_types_declaration(&upstream_case_config()["text_config"]).expect("agree");
}

#[test]
fn a_config_with_no_full_attention_layer_is_refused() {
    let config = merged(
        &upstream_case_config(),
        &json!({"text_config": {"layer_types":
            ["linear_attention", "linear_attention", "linear_attention", "linear_attention"]}}),
    );
    let error = parse_loop_plan(&config).expect_err("no full attention");
    assert!(error.contains("no full_attention layer"), "{error}");
}

/// A hostile `num_hidden_layers` is refused before anything is sized by it:
/// without `layer_types` the interval fallback would otherwise collect one
/// entry per declared layer.
#[test]
fn a_huge_layer_count_is_refused_before_allocating() {
    let mut config = released_config();
    let text = config["text_config"].as_object_mut().expect("text_config");
    text.remove("layer_types");
    text.insert("num_hidden_layers".into(), json!(1u64 << 40));
    let error = parse_loop_plan(&config).expect_err("huge layer count");
    assert!(error.contains("text_config.num_hidden_layers"), "{error}");
    assert!(error.contains(&MAX_LOOP_LAYERS.to_string()), "{error}");
}

/// A matching `eval_count` / `counts` pair that would build an enormous plan
/// is refused from the visit arithmetic, overflowing or not.
#[test]
fn a_huge_eval_count_is_refused_before_building_the_plan() {
    for count in [1u64 << 62, u64::MAX, (MAX_EXECUTION_VISITS as u64) / 24 + 1] {
        let mut config = released_config();
        config["loop_settings"] =
            json!({"start": 4, "end": 28, "eval_count": count, "counts": [count]});
        let error = parse_loop_plan(&config).expect_err("huge eval_count");
        assert!(
            error.contains("loop_settings.eval_count"),
            "{count}: {error}"
        );
        assert!(error.contains("execution visits"), "{count}: {error}");
    }
    // The largest count under the cap still builds: 8 + 24 * 170 = 4088.
    let mut config = released_config();
    config["loop_settings"] = json!({"start": 4, "end": 28, "eval_count": 170, "counts": [170]});
    assert_eq!(
        parse_loop_plan(&config).expect("under the cap").plan.len(),
        4088
    );
}

#[test]
fn a_huge_sinkhorn_count_is_refused() {
    let mut config = released_config();
    config["mhc"]["iterations"] = json!(1u64 << 40);
    let error = parse_loop_plan(&config).expect_err("huge iterations");
    assert!(error.contains("mhc.iterations"), "{error}");
    config["mhc"]["iterations"] = json!(MAX_MHC_ITERATIONS);
    parse_loop_plan(&config).expect("iterations at the cap");
}

/// `pre_scale` is validated as f64 and stored as f32; a value that narrows to
/// inf or to 0 is refused.
#[test]
fn a_pre_scale_that_does_not_fit_f32_is_refused() {
    for scale in [1e300, 1e-300] {
        let mut config = released_config();
        config["mhc"]["pre_scale"] = json!(scale);
        let error = parse_loop_plan(&config).expect_err("pre_scale out of f32 range");
        assert!(error.contains("mhc.pre_scale"), "{scale}: {error}");
    }
}

/// Echoed config values are capped: a 100k-entry `counts` list and a 100k
/// character unknown `mhc` key do not inflate the error.
#[test]
fn echoed_config_values_are_capped_in_errors() {
    let mut config = released_config();
    config["loop_settings"]["counts"] = json!(vec![2u64; 100_000]);
    let error = parse_loop_plan(&config).expect_err("long counts");
    assert!(error.contains("loop_settings.counts"), "{error}");
    assert!(error.len() < 512, "{} bytes", error.len());

    let mut config = released_config();
    config["mhc"]["x".repeat(100_000)] = json!(1);
    let error = parse_loop_plan(&config).expect_err("long unknown key");
    assert!(error.contains("unknown field"), "{error}");
    assert!(error.len() < 512, "{} bytes", error.len());
}

/// The released `config.json` loop and router blocks with the 9B layer list.
fn released_config() -> Value {
    let layer_types: Vec<&str> = (0..32)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    json!({
        "model_type": "sensenova_loop",
        "loop_settings": {"counts": [2], "end": 28, "eval_count": 2, "start": 4},
        "mhc": {"end": 28, "fixed_identity": false, "iterations": 20, "pre_scale": 1.0,
            "start": 4, "streams": 2},
        "vision_config": {"depth": 27},
        "text_config": {
            "model_type": "qwen3_5_text", "hidden_size": 4096, "num_hidden_layers": 32,
            "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256,
            "full_attention_interval": 4, "layer_types": layer_types, "vocab_size": 248320
        }
    })
}

/// `mlxcel arch` and detection: the released config is the VLM family,
/// listed under its own `model_type` with no drafter and no tensor or
/// pipeline parallelism, and a config without a vision tower is refused by
/// name.
#[test]
fn the_released_config_is_detected_and_listed_by_mlxcel_arch() {
    let detect = |config: &Value| {
        let dir = tempfile::tempdir().expect("temp model dir");
        std::fs::write(dir.path().join("config.json"), config.to_string()).expect("config.json");
        crate::models::get_model_type(dir.path())
    };
    assert_eq!(
        detect(&released_config()).expect("detected"),
        crate::models::ModelType::SenseNovaLoopVLM
    );
    let mut text_only = released_config();
    text_only
        .as_object_mut()
        .expect("object")
        .remove("vision_config");
    let error = detect(&text_only).expect_err("no vision tower").to_string();
    assert!(
        error.contains("sensenova_loop") && error.contains("vision_config"),
        "{error}"
    );

    let registry = crate::models::registry::build_architecture_registry("test");
    let family = registry
        .families
        .iter()
        .find(|family| family.model_types.contains(&SENSENOVA_LOOP_MODEL_TYPE))
        .expect("mlxcel arch lists sensenova_loop");
    assert!(family.drafters.is_empty());
    assert!(!family.tensor_parallel && !family.pipeline_parallel);
}

#[test]
fn the_released_config_runs_56_visits_with_14_kv_slots() {
    let plan = parse_loop_plan(&released_config()).expect("released config");
    let expected: Vec<usize> = (0..4).chain(4..28).chain(4..28).chain(28..32).collect();
    assert_eq!(plan.plan, expected);
    assert_eq!(plan.plan.len(), 56);
    assert_eq!(plan.full_attention_visits(), 14);

    let view = kv_visit_view(&released_config()).expect("visit view");
    assert_eq!(view["num_hidden_layers"], 56);
    let pattern = view["hybrid_override_pattern"].as_str().expect("pattern");
    assert_eq!(pattern.chars().filter(|c| *c == '*').count(), 14);
    assert!(kv_visit_view(&json!({"model_type": "qwen3_5"})).is_none());
}

#[test]
fn the_kv_estimate_counts_visits_not_layers() {
    let estimate = crate::execution::kv_arch::estimate_kv_arch_from_config(
        &released_config(),
        1024,
        mlxcel_core::cache::KVCacheMode::Fp16,
        1,
    )
    .expect("estimate");
    // 14 KV slots x 4 heads x 256 dims x (K + V) x 2 bytes per token.
    assert_eq!(estimate.marginal_bytes_per_token, 14 * 4 * 256 * 2 * 2);
}

#[test]
fn runtime_refusals_name_the_family() {
    for (spec, tp, pp) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let reason = unsupported_runtime_reason(spec, tp, pp).expect("refused");
        assert!(reason.contains("sensenova_loop"), "{reason}");
    }
    assert!(unsupported_runtime_reason(false, false, false).is_none());
}

// ---------------------------------------------------------------------------
// mHC router against mlx-vlm (Blaizzy/mlx-vlm 4a59281a,
// mlx_vlm/models/sensenova_loop/language.py) on CPU float32.
// ---------------------------------------------------------------------------

/// `sin(a * i + b)` in f64, rounded to f32: the deterministic fill the
/// fixture generator used on both sides.
fn det(len: usize, a: f64, b: f64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (a * i as f64 + b).sin() as f32 * scale)
        .collect()
}

fn det_array(shape: &[i32], a: f64, b: f64, scale: f32) -> UniquePtr<MlxArray> {
    let len = shape.iter().product::<i32>() as usize;
    mlxcel_core::from_slice_f32(&det(len, a, b, scale), shape)
}

fn values(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&array);
    mlxcel_core::utils::array_to_vec_f32(&array)
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= tol, "{what}[{i}] = {a}, reference {e}");
    }
}

/// [`assert_close`] against a fixture printed by mlx-vlm: the float32 values
/// widened to f64 and written at full width, so the constants carry them
/// exactly.
fn assert_matches_fixture(actual: &[f32], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(*a) - e).abs() <= tol,
            "{what}[{i}] = {a}, reference {e}"
        );
    }
}

const SINKHORN_2: [f64; 4] = [
    0.2153068333864212,
    0.7846931219100952,
    0.7846931219100952,
    0.2153068333864212,
];
const SINKHORN_4: [f64; 16] = [
    0.011734837666153908,
    0.2794691026210785,
    0.4908786714076996,
    0.21791788935661316,
    0.44133248925209045,
    0.2877121567726135,
    0.10751906037330627,
    0.16343580186367035,
    0.0016779975267127156,
    0.060723643749952316,
    0.34231847524642944,
    0.5952808260917664,
    0.545254647731781,
    0.3720950782299042,
    0.059283725917339325,
    0.023365581408143044,
];
const ROUTE_BRANCH: [f64; 8] = [
    0.6912068128585815,
    0.837561309337616,
    0.9398037791252136,
    0.9925494194030762,
    -0.15339112281799316,
    -0.38215169310569763,
    -0.5907853245735168,
    -0.7683039903640747,
];
const ROUTE_POST: [f64; 4] = [
    1.8706015348434448,
    0.19462013244628906,
    0.2470593899488449,
    1.8329010009765625,
];
const ROUTE_MIX: [f64; 8] = [
    0.738955557346344,
    0.2610444724559784,
    0.2610444724559784,
    0.738955557346344,
    0.5401603579521179,
    0.4598396420478821,
    0.4598396420478821,
    0.5401603579521179,
];
const MERGE: [f64; 16] = [
    1.108407974243164,
    2.0907444953918457,
    2.686384916305542,
    2.745664119720459,
    0.9448957443237305,
    1.049384355545044,
    1.069828748703003,
    0.9928447604179382,
    0.3426569700241089,
    0.027428627014160156,
    -0.3049916625022888,
    -0.6084128618240356,
    1.4332573413848877,
    0.4122852683067322,
    -0.7472283840179443,
    -1.7714169025421143,
];
const IDENTITY_BRANCH: [f64; 8] = [
    0.34560340642929077,
    0.418780654668808,
    0.4699018895626068,
    0.4962747097015381,
    -0.07669556140899658,
    -0.19107584655284882,
    -0.2953926622867584,
    -0.38415199518203735,
];

#[test]
fn sinkhorn_matches_upstream_and_is_doubly_stochastic() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for (n, expected) in [(2usize, &SINKHORN_2[..]), (4, &SINKHORN_4[..])] {
        let logits = det_array(&[1, 1, n as i32, n as i32], 0.7, 0.3, 3.0);
        let result = values(&sinkhorn(&logits, 20));
        assert_matches_fixture(&result, expected, 1e-6, &format!("sinkhorn {n}x{n}"));
        for i in 0..n {
            let row: f32 = (0..n).map(|j| result[i * n + j]).sum();
            let col: f32 = (0..n).map(|j| result[j * n + i]).sum();
            assert!((row - 1.0).abs() <= 1e-5, "row {i} sums to {row}");
            assert!((col - 1.0).abs() <= 1e-5, "column {i} sums to {col}");
        }
    }
}

fn router_weights(fixed_identity: bool, pre_scale: f32) -> (WeightMap, MhcSettings) {
    let settings = MhcSettings {
        start: 0,
        end: 1,
        streams: 2,
        iterations: 20,
        fixed_identity,
        pre_scale,
    };
    let rows = settings.router_rows() as i32;
    let mut weights = WeightMap::new();
    weights.insert(
        "r.weight".to_string(),
        det_array(&[rows, 8], 0.37, 0.11, 0.5),
    );
    weights.insert("r.bias".to_string(), det_array(&[rows], 0.91, 0.5, 0.25));
    (weights, settings)
}

#[test]
fn route_and_merge_match_upstream_on_a_seeded_residual() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (weights, settings) = router_weights(false, 1.0);
    let router = MhcRouter::from_weights(&weights, "r", &settings, 4).expect("router");
    let residual = det_array(&[1, 2, 2, 4], 0.23, 0.7, 1.0);
    let route = router.route(&residual);
    assert_matches_fixture(&values(&route.branch), &ROUTE_BRANCH, 1e-5, "branch");
    assert_matches_fixture(&values(&route.post), &ROUTE_POST, 1e-5, "post");
    assert_matches_fixture(&values(&route.mix), &ROUTE_MIX, 1e-5, "mix");
    let sublayer = det_array(&[1, 2, 4], 0.53, 0.2, 1.0);
    let merged = merge(&residual, &sublayer, &route.post, &route.mix);
    assert_matches_fixture(&values(&merged), &MERGE, 1e-5, "merge");
}

#[test]
fn fixed_identity_routes_with_the_identity_mix() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (weights, settings) = router_weights(true, 0.5);
    let router = MhcRouter::from_weights(&weights, "r", &settings, 4).expect("router");
    let residual = det_array(&[1, 2, 2, 4], 0.23, 0.7, 1.0);
    let route = router.route(&residual);
    assert_close(
        &values(&route.mix),
        &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        0.0,
        "mix",
    );
    assert_matches_fixture(&values(&route.branch), &IDENTITY_BRANCH, 1e-5, "branch");
}

#[test]
fn a_router_with_the_wrong_shape_or_dtype_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut weights, settings) = router_weights(false, 1.0);
    let error = MhcRouter::from_weights(&weights, "r", &settings, 8)
        .err()
        .expect("shape");
    assert!(error.contains("expected [8, 16]"), "{error}");
    let bf16 = mlxcel_core::astype(&weights["r.weight"], mlxcel_core::dtype::BFLOAT16);
    weights.insert("r.weight".to_string(), bf16);
    let error = MhcRouter::from_weights(&weights, "r", &settings, 4)
        .err()
        .expect("dtype");
    assert!(error.contains("must be float32"), "{error}");
    weights.insert("r.scales".to_string(), det_array(&[8, 1], 0.1, 0.0, 1.0));
    let error = MhcRouter::from_weights(&weights, "r", &settings, 4)
        .err()
        .expect("quantized");
    assert!(error.contains("quantized"), "{error}");
}

// ---------------------------------------------------------------------------
// Tiny looped model: the upstream case's loop ([1, 3) x 2) and router over
// mlxcel's two-kind tiny Qwen 3.5 geometry (hidden 8).
// ---------------------------------------------------------------------------

const VOCAB: i32 = 16;

fn tiny_full_config(mhc: bool) -> Value {
    let mut config = json!({
        "model_type": "sensenova_loop",
        "vision_config": {"depth": 1},
        "loop_settings": {"start": 1, "end": 3, "eval_count": 2, "counts": [2]},
        "text_config": {
            "model_type": "qwen3_5_text", "hidden_size": 8, "num_hidden_layers": 4,
            "intermediate_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2,
            "head_dim": 4, "linear_num_value_heads": 2, "linear_num_key_heads": 2,
            "linear_key_head_dim": 2, "linear_value_head_dim": 2, "linear_conv_kernel_dim": 4,
            "full_attention_interval": 2, "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
            "tie_word_embeddings": false,
            "rope_parameters": {"partial_rotary_factor": 0.5},
            "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"]
        }
    });
    if mhc {
        config["mhc"] = json!({"start": 1, "end": 3, "streams": 2, "iterations": 20,
            "fixed_identity": false, "pre_scale": 1.0});
    }
    config
}

fn tiny_text_config(full: &Value) -> Qwen35Config {
    let config: Qwen35Config =
        serde_json::from_value(full["text_config"].clone()).expect("tiny text config");
    config.validate_supported().expect("supported");
    config
}

fn tiny_weights() -> WeightMap {
    let mut weights = WeightMap::new();
    let mut seed = 0.0f64;
    let mut put = |name: &str, shape: &[i32]| {
        seed += 0.37;
        weights.insert(name.to_string(), det_array(shape, 0.61, seed, 0.3));
    };
    put("model.embed_tokens.weight", &[VOCAB, 8]);
    for layer in [0, 2] {
        let p = format!("model.layers.{layer}.linear_attn");
        put(&format!("{p}.in_proj_qkv.weight"), &[12, 8]);
        put(&format!("{p}.in_proj_z.weight"), &[4, 8]);
        put(&format!("{p}.in_proj_b.weight"), &[2, 8]);
        put(&format!("{p}.in_proj_a.weight"), &[2, 8]);
        put(&format!("{p}.conv1d.weight"), &[12, 4, 1]);
        put(&format!("{p}.dt_bias"), &[2]);
        put(&format!("{p}.A_log"), &[2]);
        put(&format!("{p}.norm.weight"), &[2]);
        put(&format!("{p}.out_proj.weight"), &[8, 4]);
    }
    for layer in [1, 3] {
        let p = format!("model.layers.{layer}.self_attn");
        put(&format!("{p}.q_proj.weight"), &[16, 8]);
        put(&format!("{p}.k_proj.weight"), &[8, 8]);
        put(&format!("{p}.v_proj.weight"), &[8, 8]);
        put(&format!("{p}.o_proj.weight"), &[8, 8]);
        put(&format!("{p}.q_norm.weight"), &[4]);
        put(&format!("{p}.k_norm.weight"), &[4]);
    }
    for layer in 0..4 {
        let p = format!("model.layers.{layer}");
        put(&format!("{p}.mlp.gate_proj.weight"), &[8, 8]);
        put(&format!("{p}.mlp.up_proj.weight"), &[8, 8]);
        put(&format!("{p}.mlp.down_proj.weight"), &[8, 8]);
        put(&format!("{p}.input_layernorm.weight"), &[8]);
        put(&format!("{p}.post_attention_layernorm.weight"), &[8]);
    }
    for layer in [1, 2] {
        for router in ["mhc_attn", "mhc_ffn"] {
            let p = format!("model.layers.{layer}.{router}");
            put(&format!("{p}.weight"), &[8, 16]);
            put(&format!("{p}.bias"), &[8]);
        }
    }
    put("model.norm.weight", &[8]);
    put("lm_head.weight", &[VOCAB, 8]);
    weights
}

/// The tiny model with the loop (and the router when `mhc`) installed, or the
/// plain identity-plan model when `looped` is false.
fn tiny_model(looped: bool, mhc: bool) -> Qwen35Model {
    let full = tiny_full_config(mhc);
    let weights = tiny_weights();
    let mut model = Qwen35Model::from_weights(&weights, &tiny_text_config(&full)).expect("tiny");
    if looped {
        let plan = parse_loop_plan(&full).expect("tiny plan");
        model.install_loop(&plan, &weights).expect("install");
    }
    model
}

fn pooled_tiny() -> crate::models::pooled_model::Pooled<Qwen35Model> {
    crate::models::pooled_model::Pooled::new(tiny_model(true, true))
}

fn tokens(ids: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32])
}

fn last_row(logits: &MlxArray) -> Vec<f32> {
    let shape = mlxcel_core::array_shape(logits);
    let row = mlxcel_core::slice(logits, &[0, shape[1] - 1, 0], &[1, shape[1], shape[2]]);
    values(&row)
}

#[test]
fn the_looped_model_keeps_one_cache_slot_per_visit() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(true, true);
    assert_eq!(LanguageModel::num_layers(&model), 6);
    assert_eq!(model.num_layers(), 6);
    let kinds = model.layer_state_kinds().expect("kinds");
    let expected: Vec<LayerStateKind> = [true, false, true, false, true, false]
        .iter()
        .map(|linear| {
            if *linear {
                LayerStateKind::Recurrent
            } else {
                LayerStateKind::Full
            }
        })
        .collect();
    assert_eq!(kinds, expected);
    assert_eq!(model.make_layer_state().expect("state").len(), 6);
    assert!(model.is_looped());
    assert!(!tiny_model(false, false).is_looped());
}

#[test]
fn chunked_prefill_matches_a_single_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prompt = [3, 7, 1, 12, 5, 9, 2, 14, 6];
    let model = tiny_model(true, true);
    model.reset_runtime_state();
    let whole = last_row(&LanguageModel::forward(
        &model,
        &tokens(&prompt),
        &mut [],
        None,
    ));

    model.reset_runtime_state();
    let _ = values(&LanguageModel::forward(
        &model,
        &tokens(&prompt[..4]),
        &mut [],
        None,
    ));
    let chunked = last_row(&LanguageModel::forward(
        &model,
        &tokens(&prompt[4..]),
        &mut [],
        None,
    ));
    assert_close(&chunked, &whole, 1e-5, "chunked prefill");

    // One decode step after each continues identically.
    let next_whole = last_row(&LanguageModel::forward(
        &model,
        &tokens(&[4]),
        &mut [],
        None,
    ));
    model.reset_runtime_state();
    let _ = values(&LanguageModel::forward(
        &model,
        &tokens(&prompt),
        &mut [],
        None,
    ));
    let next_single = last_row(&LanguageModel::forward(
        &model,
        &tokens(&[4]),
        &mut [],
        None,
    ));
    assert_close(&next_whole, &next_single, 1e-5, "decode after prefill");
}

#[test]
fn the_loop_and_the_router_change_the_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prompt = tokens(&[3, 7, 1, 12, 5]);
    let run = |model: &Qwen35Model| {
        model.reset_runtime_state();
        last_row(&LanguageModel::forward(model, &prompt, &mut [], None))
    };
    let routed = run(&tiny_model(true, true));
    let looped = run(&tiny_model(true, false));
    let plain = run(&tiny_model(false, false));
    let differs = |a: &[f32], b: &[f32]| a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-4);
    assert!(differs(&routed, &looped), "the router is consulted");
    assert!(differs(&looped, &plain), "the loop is run");
}

#[test]
fn batched_rows_match_the_rows_run_separately() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::assert_model_owned_fresh_and_mixed(pooled_tiny);
}

/// The server's batched prefill: an equal-length cold cohort runs as one
/// `[B, L]` forward through `forward_layer_state` (the scheduler batches only
/// equal-length rows for this family, which does not pad), so it crosses the
/// routed block with `B > 1` and splits each visit's cache back into the rows.
/// Both rows, and one batched decode step after them, must match each row run
/// alone.
#[test]
fn an_equal_length_batched_prefill_matches_the_rows_run_separately() {
    use mlxcel_core::cache::{LayerState, LayerStateForward, SequenceId};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(true, true);
    let ids = [SequenceId::from_raw(83_000), SequenceId::from_raw(83_001)];
    for id in ids {
        model.prepare_sequence_state(id);
    }
    let run = |rows: &mut [&mut [LayerState]], seq_ids: &[SequenceId], tokens: &[i32]| {
        let len = (tokens.len() / rows.len()) as i32;
        let input = mlxcel_core::from_slice_i32(tokens, &[rows.len() as i32, len]);
        let request = LayerStateForward::tokens(&input).with_seq_ids(Some(seq_ids));
        values(&model.forward_layer_state(&request, rows).expect("forward"))
    };
    let prompts = [[3, 7, 1, 12, 5], [9, 2, 14, 6, 4]];

    let mut a = model.make_layer_state().expect("state");
    let mut b = model.make_layer_state().expect("state");
    let flat: Vec<i32> = prompts.iter().flatten().copied().collect();
    let batched_prefill = run(&mut [&mut a[..], &mut b[..]], &ids, &flat);
    let batched_decode = run(&mut [&mut a[..], &mut b[..]], &ids, &[8, 11]);

    let mut alone_prefill = Vec::new();
    let mut alone_decode = Vec::new();
    for (row, (prompt, next)) in prompts.iter().zip([8, 11]).enumerate() {
        let mut state = model.make_layer_state().expect("state");
        alone_prefill.extend(run(&mut [&mut state[..]], &ids[row..=row], prompt));
        alone_decode.extend(run(&mut [&mut state[..]], &ids[row..=row], &[next]));
    }
    assert_close(&batched_prefill, &alone_prefill, 1e-5, "batched prefill");
    assert_close(
        &batched_decode,
        &alone_decode,
        1e-5,
        "decode after batched prefill",
    );
}

#[test]
fn the_speculative_entry_points_return_the_named_refusal() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(true, true);
    assert_eq!(
        model.speculative_support(),
        Err(SENSENOVA_SPECULATIVE_REFUSAL)
    );
    assert!(tiny_model(false, false).speculative_support().is_ok());
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut caches = model.make_speculative_caches();
        let _ = model.forward_speculative(&tokens(&[1, 2]), &mut caches, &[0]);
    }));
    let payload = caught.expect_err("the verify forward refuses a looped model");
    let message = payload
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
    assert!(message.contains(SENSENOVA_SPECULATIVE_REFUSAL), "{message}");
}

// ---------------------------------------------------------------------------
// Identity plan: bit-identical to the physical-layer forward that preceded
// the execution plan.
// ---------------------------------------------------------------------------

/// The pre-#3217 `forward_internal` body, kept here verbatim in spirit: one
/// pass over the physical layers with the plain residual block written out.
fn physical_layer_reference(model: &Qwen35Model, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
    use crate::models::gated_delta::HybridLayerCache;
    use crate::models::qwen3_5::Qwen35MLPVariant;
    let mut caches = model.make_layer_state().expect("layer state");
    let mut h = model.embed_tokens.forward(input_ids);
    let shape = mlxcel_core::array_shape(&h);
    let fa_mask = full_attention_geometry(&model.layers).and_then(|attention| {
        mlxcel_core::utils::prefill_causal_mask(
            shape[1],
            0,
            shape[0],
            attention,
            mlxcel_core::array_dtype(&h),
        )
    });
    for (layer, cache) in model.layers.iter().zip(caches.iter_mut()) {
        let mask = if layer.is_linear {
            None
        } else {
            fa_mask.as_deref()
        };
        let normed = layer.input_layernorm.forward(&h);
        let r = match &layer.attention {
            Qwen35AttentionVariant::Linear(attn) => cache
                .with_gated_delta_mut(|c| attn.forward(&normed, mask, Some(c)))
                .expect("linear cache"),
            Qwen35AttentionVariant::FullAttention(attn) => {
                let c = cache.as_attention_mut().expect("attention cache");
                attn.forward_with_position_ids(&normed, c, mask, None)
            }
        };
        let h1 = mlxcel_core::add(&h, &r);
        let mlp_out = match &layer.mlp {
            Qwen35MLPVariant::Dense(mlp) => {
                mlp.forward(&layer.post_attention_layernorm.forward(&h1))
            }
            Qwen35MLPVariant::MoE(moe) => moe.forward(&layer.post_attention_layernorm.forward(&h1)),
        };
        h = mlxcel_core::add(&h1, &mlp_out);
    }
    let h = model.norm.forward(&h);
    model.lm_head.as_ref().expect("untied head").forward(&h)
}

fn bytes(array: &MlxArray) -> Vec<u32> {
    values(array).iter().map(|v| v.to_bits()).collect()
}

#[test]
fn the_identity_plan_is_bit_identical_to_the_physical_layer_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prompt = tokens(&[3, 7, 1, 12, 5, 9]);
    let plain = tiny_model(false, false);
    plain.reset_runtime_state();
    let new = LanguageModel::forward(&plain, &prompt, &mut [], None);
    let reference = physical_layer_reference(&plain, &prompt);
    assert_eq!(bytes(&new), bytes(&reference));

    // An explicit identity plan with no router installs to the same model.
    let full = merged(
        &tiny_full_config(false),
        &json!({"loop_settings": {"eval_count": 1, "counts": [1]}}),
    );
    let plan = parse_loop_plan(&full).expect("identity plan");
    assert_eq!(plan.plan, vec![0, 1, 2, 3]);
    let mut identity = tiny_model(false, false);
    identity
        .install_loop(&plan, &tiny_weights())
        .expect("install");
    assert!(!identity.is_looped());
    identity.reset_runtime_state();
    assert_eq!(
        bytes(&LanguageModel::forward(&identity, &prompt, &mut [], None)),
        bytes(&reference)
    );
}

// ---------------------------------------------------------------------------
// Weights: precision and the loop gate.
// ---------------------------------------------------------------------------

fn bf16_bits(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// A safetensors file of bf16 tensors whose values are exact bf16 numbers,
/// including router values far below the f16 normal range.
fn write_bf16_safetensors(path: &std::path::Path, tensors: &[(&str, Vec<f32>)]) {
    use std::io::Write;
    let mut data: Vec<u8> = Vec::new();
    let mut header = serde_json::Map::new();
    for (name, values) in tensors {
        let start = data.len();
        for value in values {
            data.extend_from_slice(&bf16_bits(*value).to_le_bytes());
        }
        header.insert(
            (*name).to_string(),
            json!({"dtype": "BF16", "shape": [values.len()], "data_offsets": [start, data.len()]}),
        );
    }
    let header = serde_json::to_string(&header).expect("header");
    let mut file = std::fs::File::create(path).expect("create");
    file.write_all(&(header.len() as u64).to_le_bytes())
        .expect("len");
    file.write_all(header.as_bytes()).expect("header");
    file.write_all(&data).expect("data");
}

#[test]
fn router_tensors_load_as_float32_equal_to_their_bf16_values() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = std::env::temp_dir().join(format!(
        "mlxcel_sensenova_precision_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("dir");
    std::fs::write(dir.join("config.json"), released_config().to_string()).expect("config");
    // 3e-6 and -7.5e-7 are f16 subnormals: through f16 they would lose bits.
    let router: Vec<f32> = [3.0e-6f32, -7.5e-7, 0.125, -2.5]
        .iter()
        .map(|v| f32::from_bits(u32::from(bf16_bits(*v)) << 16))
        .collect();
    let norm = vec![1.0f32, 0.5];
    write_bf16_safetensors(
        &dir.join("model.safetensors"),
        &[
            (
                "model.language_model.layers.4.mhc_attn.weight",
                router.clone(),
            ),
            ("model.language_model.layers.4.mhc_ffn.bias", router.clone()),
            ("model.language_model.layers.4.input_layernorm.weight", norm),
            ("model.language_model.loop_gate.logits", vec![0.5, 0.25]),
        ],
    );

    let loaded = crate::loading::load_vlm_weights_common(&dir, None).expect("load");
    let mut text: WeightMap = loaded
        .into_iter()
        .map(|(key, value)| (key.replace("model.language_model.", "model."), value))
        .collect();
    prepare_text_weights(&mut text).expect("prepare");
    std::fs::remove_dir_all(&dir).ok();

    assert!(!text.contains_key("model.loop_gate.logits"));
    for key in [
        "model.layers.4.mhc_attn.weight",
        "model.layers.4.mhc_ffn.bias",
    ] {
        let tensor = &text[key];
        assert_eq!(
            mlxcel_core::array_dtype(tensor),
            mlxcel_core::dtype::FLOAT32,
            "{key}"
        );
        let got: Vec<u32> = values(tensor).iter().map(|v| v.to_bits()).collect();
        let want: Vec<u32> = router.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want, "{key} is f32(bf16) bit for bit");
    }
    let norm_dtype = mlxcel_core::array_dtype(&text["model.layers.4.input_layernorm.weight"]);
    let expected = if crate::models::bf16_to_f16_at_load(false, Some(&released_config())) {
        mlxcel_core::dtype::FLOAT16
    } else {
        mlxcel_core::dtype::BFLOAT16
    };
    assert_eq!(
        norm_dtype, expected,
        "non-router weights follow the platform policy"
    );
}

#[test]
fn a_quantized_router_sidecar_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert(
        "model.layers.4.mhc_attn.scales".to_string(),
        det_array(&[8, 1], 0.1, 0.0, 1.0),
    );
    let error = prepare_text_weights(&mut weights).expect_err("quantized router");
    assert!(error.contains("mhc_attn.scales"), "{error}");
}

// ---------------------------------------------------------------------------
// YaRN (#3215) reaches every visit of the looped model.
// ---------------------------------------------------------------------------

#[test]
fn yarn_from_the_released_rope_parameters_is_attached_to_every_visit() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let rope = json!({
        "mrope_interleaved": true, "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "yarn",
        "factor": 2.0, "original_max_position_embeddings": 262144
    });
    let full = merged(
        &tiny_full_config(true),
        &json!({"text_config": {"head_dim": 256, "rope_parameters": rope,
            "max_position_embeddings": 524288}}),
    );
    let config = tiny_text_config(&full);
    let yarn = config.yarn().expect("yarn parses").expect("yarn declared");
    // transformers' attention factor for factor 2.0 (`0.1 * ln(2) + 1`),
    // carried in f32.
    let hf_attention_factor: f64 = 1.069_314_718_055_994_5;
    assert!((f64::from(yarn.attention_factor) - hf_attention_factor).abs() < 1e-7);
    let expected_freqs = values(&yarn.freqs);

    let mut weights = tiny_weights();
    for layer in [1, 3] {
        let p = format!("model.layers.{layer}.self_attn");
        weights.insert(
            format!("{p}.q_proj.weight"),
            det_array(&[2 * 2 * 256, 8], 0.3, 0.1, 0.1),
        );
        weights.insert(
            format!("{p}.k_proj.weight"),
            det_array(&[2 * 256, 8], 0.3, 0.2, 0.1),
        );
        weights.insert(
            format!("{p}.v_proj.weight"),
            det_array(&[2 * 256, 8], 0.3, 0.3, 0.1),
        );
        weights.insert(
            format!("{p}.o_proj.weight"),
            det_array(&[8, 2 * 256], 0.3, 0.4, 0.1),
        );
        weights.insert(
            format!("{p}.q_norm.weight"),
            det_array(&[256], 0.3, 0.5, 0.1),
        );
        weights.insert(
            format!("{p}.k_norm.weight"),
            det_array(&[256], 0.3, 0.6, 0.1),
        );
    }
    let mut model = Qwen35Model::from_weights(&weights, &config).expect("model");
    model
        .install_loop(&parse_loop_plan(&full).expect("plan"), &weights)
        .expect("install");
    model.set_mrope(vec![11, 11, 10], 1.0e7, config.rope_dims() as usize);
    let mut full_visits = 0;
    for layer in model.visit_layers() {
        if let Qwen35AttentionVariant::FullAttention(attn) = &layer.attention {
            full_visits += 1;
            let (freqs, factor) = attn.yarn_rope().expect("YaRN attached");
            assert_eq!(factor, yarn.attention_factor);
            assert_eq!(values(freqs), expected_freqs);
            assert!(attn.mrope.is_some(), "the MRoPE reuses the YaRN table");
        }
    }
    assert_eq!(full_visits, 3);
}

// Quantized-checkpoint sanitize and unequal-length batched decode (#3899).
#[path = "sensenova_loop_batch_tests.rs"]
mod batch;
