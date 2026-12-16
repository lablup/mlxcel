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

use super::last_row_logits_harness::last_row_case;
use super::mixed_cache_batched_decode_tests::{dense_config, dense_weights_with_hidden, patterned};
use crate::loaded_model::LoadedModel;
use mlxcel_core::weights::WeightMap;
use serde_json::{Value, json};

fn config() -> Value {
    let mut cfg = dense_config();
    for (key, value) in json!({"model_type":"flint", "mlp_only_layers":[0],
        "num_experts":3,"num_experts_per_tok":1,"moe_intermediate_size":16,
        "shared_expert_intermediate_size":0,"hidden_act":"silu","router_score_function":"sigmoid",
        "softmax_type":"learnable", "use_sliding_window":true})
    .as_object()
    .unwrap()
    {
        cfg[key] = value.clone();
    }
    cfg
}

fn backbone(hidden: i32) -> WeightMap {
    let mut weights = dense_weights_with_hidden(hidden);
    for layer in 0..2 {
        weights.insert(
            format!("model.layers.{layer}.self_attn.softmax_offset"),
            patterned(&[2], layer + 1),
        );
    }
    weights
        .into_iter()
        .map(|(k, v)| (format!("language_model.{k}"), v))
        .collect()
}

fn fixture_weights() -> WeightMap {
    let mut weights = backbone(8);
    let mlp = "language_model.model.layers.1.mlp";
    weights.insert(format!("{mlp}.gate.weight"), patterned(&[3, 8], 7));
    for e in 0..3 {
        for (name, shape) in [
            ("gate_proj", [16, 8]),
            ("up_proj", [16, 8]),
            ("down_proj", [8, 16]),
        ] {
            weights.insert(
                format!("{mlp}.experts.{e}.{name}.weight"),
                patterned(&shape, 10 + e),
            );
        }
    }
    weights
}

fn detect(cfg: &Value) -> Result<super::ModelType, String> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), cfg.to_string()).unwrap();
    super::detection::get_model_type(dir.path()).map_err(|e| e.to_string())
}

fn load(cfg: &Value, weights: &mut WeightMap) -> Result<LoadedModel, String> {
    crate::loading::config_backed::try_load_config_backed_model_from_weights(
        detect(cfg)?,
        &cfg.to_string(),
        weights,
    )
    .map_err(|e| e.to_string())?
    .ok_or_else(|| "missing text loader".to_owned())
}

fn fixture() -> LoadedModel {
    load(&config(), &mut fixture_weights()).unwrap()
}

/// The fixture's wrapper, for the shared model-owned-cache contracts.
pub(super) fn wrapper() -> super::laguna::LagunaWrapper {
    match fixture() {
        LoadedModel::Flint(m) => m,
        _ => panic!("expected Flint"),
    }
}

#[test]
fn detects_published_model_type() {
    assert_eq!(detect(&config()).unwrap(), super::ModelType::Flint);
    assert!(!matches!(
        detect(&json!({"model_type":"lfm3"})),
        Ok(super::ModelType::Flint)
    ));
}

#[test]
fn rejects_invalid_config_before_loading_weights() {
    for (key, val) in [
        ("num_experts_per_tok", json!(0)),
        ("num_experts_per_tok", json!(4)),
        ("layer_types", json!(["full_attention"])),
        ("mlp_only_layers", json!([2])),
        ("sliding_window", json!(0)),
        ("softmax_type", json!("plain")),
        ("router_score_function", json!("softmax")),
        ("hidden_act", json!("gelu")),
    ] {
        let mut cfg = config();
        cfg[key] = val;
        let error = load(&cfg, &mut WeightMap::new()).err().unwrap();
        assert!(error.contains(key), "{key}: {error}");
    }
}

#[test]
fn missing_numbered_expert_names_layer_and_index() {
    let mut w = fixture_weights();
    w.remove("language_model.model.layers.1.mlp.experts.1.up_proj.weight");
    let err = load(&config(), &mut w).err().unwrap();
    assert!(
        err.contains("model.layers.1.mlp.experts.1.up_proj"),
        "{err}"
    );
}

fn pooled_fixture() -> crate::models::pooled_model::Pooled<crate::LoadedModel> {
    crate::models::pooled_model::Pooled::new(fixture())
}
last_row_case!(last_row_across_the_sliding_window, pooled_fixture);

#[test]
fn rope_schedule_and_window_are_independent() {
    let mut cfg = config();
    let args: super::flint::ModelArgs = serde_json::from_value(cfg.clone()).unwrap();
    assert!(!args.uses_rope(0));
    assert!(args.uses_rope(1));
    cfg["no_rope_layer_indices"] = json!([1]);
    cfg["rope_parameters"] = json!({"rope_type":"default","rope_theta":65536.0});
    for (key, val) in [
        ("use_sliding_window", json!(false)),
        ("sliding_window", Value::Null),
    ] {
        let mut cfg = cfg.clone();
        cfg[key] = val;
        let args: super::flint::ModelArgs = serde_json::from_value(cfg).unwrap();
        assert_eq!(args.validate().unwrap(), 0);
        assert!(args.uses_rope(0));
        assert!(!args.uses_rope(1));
        assert_eq!(args.rope_base().unwrap(), 65536.0);
    }
    cfg["rope_parameters"] = json!({"rope_type":"longrope"});
    let args: super::flint::ModelArgs = serde_json::from_value(cfg).unwrap();
    assert!(args.validate().unwrap_err().contains("longrope"));
}

#[test]
fn vendor_embedding_bits_yield_to_explicit_module_overrides() {
    let mut cfg = config();
    cfg["quantization"] = json!({"group_size":64,"bits":4});
    cfg["mlx_export"] = json!({"embedding_bits":8});
    for (key, expected) in [
        (None, (64, 8)),
        (Some("language_model.model.embed_tokens"), (128, 4)),
        (Some("model.embed_tokens"), (128, 4)),
    ] {
        let mut cfg = cfg.clone();
        if let Some(key) = key {
            cfg["quantization"][key] = json!({"group_size":128,"bits":4});
        }
        let args: super::flint::ModelArgs = serde_json::from_value(cfg).unwrap();
        assert_eq!(args.quant("model.embed_tokens").unwrap(), expected);
        assert_eq!(args.quant("model.layers.2.mlp.gate").unwrap(), (64, 4));
    }
}

/// mlx-lm writes `false` for a module its quantization predicate skipped
/// (the router gate) and may write `true`; both keep the top-level block.
#[test]
fn boolean_module_overrides_keep_the_top_level_parameters() {
    let mut cfg = config();
    cfg["quantization"] = json!({"group_size":64,"bits":4,
        "model.layers.1.mlp.gate":false,"language_model.model.norm":true});
    let args: super::flint::ModelArgs = serde_json::from_value(cfg).unwrap();
    assert_eq!(args.quant("model.layers.1.mlp.gate").unwrap(), (64, 4));
    assert_eq!(args.quant("model.norm").unwrap(), (64, 4));
}

#[test]
fn packed_views_preserve_bytes_and_bias_aliases() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::{array_dtype, array_shape, array_to_raw_bytes, astype, dtype, eval};
    for bias in [
        "expert_bias",
        "gate.expert_bias",
        "gate.e_score_correction_bias",
    ] {
        let mut w = fixture_weights();
        w.insert(
            format!("language_model.model.layers.1.mlp.{bias}"),
            patterned(&[3], 3),
        );
        let bytes = astype(
            &mlxcel_core::from_slice_i32(&[1, 2, 3, 4, 5, 6, 7, 8], &[2, 4]),
            dtype::UINT8,
        );
        w.insert(
            "language_model.test.weight".into(),
            mlxcel_core::copy(&bytes),
        );
        w.insert("language_model.test.scales".into(), patterned(&[2, 1], 2));
        w.insert("language_model.other.weight".into(), bytes);
        let args = serde_json::from_value(config()).unwrap();
        super::flint_sanitize::sanitize(&mut w, &args).unwrap();
        assert_eq!(array_dtype(&w["other.weight"]), dtype::UINT8);
        assert_eq!(array_dtype(&w["test.weight"]), dtype::UINT32);
        assert_eq!(array_shape(&w["test.weight"]), [2, 1]);
        eval(&w["test.weight"]);
        assert_eq!(
            array_to_raw_bytes(&w["test.weight"]),
            [1, 2, 3, 4, 5, 6, 7, 8]
        );
        assert!(w.contains_key("model.layers.1.mlp.expert_bias"));
        assert_eq!(
            array_shape(&w["model.layers.1.mlp.switch_mlp.up_proj.weight"]),
            [3, 16, 8]
        );
    }
}

#[test]
fn duplicate_bias_aliases_and_malformed_expert_stacks_are_load_errors() {
    let mut w = fixture_weights();
    for alias in ["expert_bias", "gate.expert_bias"] {
        w.insert(
            format!("language_model.model.layers.1.mlp.{alias}"),
            patterned(&[3], 3),
        );
    }
    let err = load(&config(), &mut w).err().unwrap();
    assert!(
        err.contains("duplicate Flint weight model.layers.1.mlp.expert_bias"),
        "{err}"
    );

    // A stacked expert plane of rank 1 is a named load error (the shared
    // router-geometry check runs before the per-projection shape check).
    let mut w = fixture_weights();
    for e in 0..3 {
        w.remove(&format!(
            "language_model.model.layers.1.mlp.experts.{e}.gate_proj.weight"
        ));
    }
    w.insert(
        "language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight".into(),
        patterned(&[3], 4),
    );
    let err = load(&config(), &mut w).err().unwrap();
    assert!(
        err.contains("unexpected model.layers.1.mlp.switch_mlp.gate_proj.weight shape [3]"),
        "{err}"
    );
}

/// `SparseMoeBlock::forward` for Flint normalizes the routing weights by
/// `sum + 1e-20` and accumulates the experts in FP32. The router scores sit
/// near 1e-20, where the epsilon roughly halves the weights, and the bf16
/// activations make a bf16 accumulation round differently. Both alternatives
/// are computed here and must differ from the block's output, so wiring
/// either one out of `forward` fails the test on every backend.
#[test]
fn moe_block_forward_applies_the_routing_epsilon_and_fp32_accumulation() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use super::laguna::RouterScoreFunc;
    use super::laguna_layers::{MLPType, router_scores, router_select};
    use super::switch_layers::{
        HONEST_EXPERT_GROUP_SIZE, insert_honest_affine_swiglu_experts, moe_weighted_sum,
    };
    use mlxcel_core::{MlxArray, array_equal, astype, dtype, eval, from_slice_f32, full_f32};
    let mut cfg = config();
    cfg["num_experts_per_tok"] = json!(2);
    cfg["norm_topk_prob"] = json!(true);
    // CPU gather_mm requires f32. Use affine experts via gather_qmm so
    // the reduction still receives bf16 expert outputs.
    let gpu = mlxcel_core::default_device_is_gpu();
    let width = if gpu { 8 } else { HONEST_EXPERT_GROUP_SIZE };
    let mut w = if gpu {
        fixture_weights()
    } else {
        backbone(width)
    };
    // Keep logits near -46 (sigmoid near 1e-20) at either width.
    w.insert(
        "language_model.model.layers.1.mlp.gate.weight".into(),
        full_f32(&[3, width], -46.0 / width as f32, dtype::FLOAT32),
    );
    w.insert(
        "language_model.model.layers.1.mlp.expert_bias".into(),
        from_slice_f32(&[1.0, 0.5, 0.0], &[3]),
    );
    let mut w: WeightMap = w
        .into_iter()
        .map(|(key, a)| (key, astype(&a, dtype::BFLOAT16)))
        .collect();
    if !gpu {
        cfg["hidden_size"] = json!(width);
        cfg["moe_intermediate_size"] = json!(width);
        insert_honest_affine_swiglu_experts(
            &mut w,
            "language_model.model.layers.1.mlp.switch_mlp",
            3,
            width,
            width,
        );
    }
    let LoadedModel::Flint(wrapper) = load(&cfg, &mut w).unwrap() else {
        unreachable!()
    };
    let MLPType::MoE(block) = &wrapper.model.layers[1].mlp else {
        panic!("layer 1 is a MoE layer")
    };
    let x = astype(
        &mlxcel_core::add(
            &patterned(&[4, width], 5),
            &full_f32(&[1], 1.0, dtype::FLOAT32),
        ),
        dtype::BFLOAT16,
    );
    let out = block.forward(&x);

    let logits = astype(&block.gate.forward(&x), dtype::FLOAT32);
    let scores = router_scores(&logits, RouterScoreFunc::Sigmoid);
    let bias = block.e_score_correction_bias.as_deref();
    let (indices, _) = router_select(&scores, bias, 2, true, 1.0, 1e-20);
    let experts = block.switch_mlp.forward(&x, &indices);
    assert_eq!(mlxcel_core::array_dtype(&experts), dtype::BFLOAT16);
    let combine = |epsilon: f32, fp32: bool| {
        let (_, weights) = router_select(&scores, bias, 2, true, 1.0, epsilon);
        let experts = if fp32 {
            astype(&experts, dtype::FLOAT32)
        } else {
            mlxcel_core::copy(&experts)
        };
        moe_weighted_sum(&experts, &weights, dtype::BFLOAT16)
    };
    let same = |a: &MlxArray, b: &MlxArray| {
        let equal = array_equal(a, b, false);
        eval(&equal);
        mlxcel_core::item_bool(&equal)
    };
    assert!(same(&out, &combine(1e-20, true)));
    assert!(!same(&out, &combine(0.0, true)), "epsilon wired out");
    assert!(!same(&out, &combine(1e-20, false)), "bf16 accumulation");
}

#[test]
fn routing_selection_bias_and_epsilon_leave_unbiased_weights() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use super::laguna_layers::router_select;
    use mlxcel_core::{eval, from_slice_f32, utils::array_to_vec_f32};
    // Both rows route to the same expert. Others get no tokens. Tiny
    // probabilities distinguish the epsilon from division by the bare sum.
    let scores = from_slice_f32(&[1e-20, 0.75, 0.25, 1e-20, 0.5, 0.125], &[2, 3]);
    let bias = from_slice_f32(&[1., 0., 0.], &[3]);
    let (ids, w) = router_select(&scores, Some(&bias), 1, true, 1.0, 1e-20);
    let ids = mlxcel_core::astype(&ids, mlxcel_core::dtype::FLOAT32);
    eval(&ids);
    eval(&w);
    assert_eq!(array_to_vec_f32(&ids), [0., 0.]);
    assert_eq!(array_to_vec_f32(&w), [0.5, 0.5]);
    let (_, w) = router_select(&scores, None, 1, true, 1.0, 1e-20);
    eval(&w);
    assert_eq!(array_to_vec_f32(&w), [1., 1.]);
}

#[test]
fn native_batch_decode_keeps_independent_full_and_rotating_states() {
    super::mixed_cache_batched_decode_tests::contracts(
        || crate::models::pooled_model::Pooled::new(wrapper()),
        |m, id| m.sequence_offsets(id),
    );
}

#[test]
fn template_selects_glm47_without_overriding_the_operator() {
    use crate::server::tool_calls::{ToolCallFormat, resolve_tool_call_format};
    let template = "{%- macro flint_text(t) -%}<tool_call>{{ fn.name }}<arg_key>{{ k }}</arg_key><arg_value>{{ v }}</arg_value></tool_call>";
    assert_eq!(
        resolve_tool_call_format(None, None, None, Some(template)),
        Some(ToolCallFormat::Glm47)
    );
    assert_eq!(
        resolve_tool_call_format(Some(ToolCallFormat::Hermes), None, None, Some(template)),
        Some(ToolCallFormat::Hermes)
    );
}

#[test]
fn chunked_prefill_and_single_token_decode_match_all_full_prefill_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::{allclose, eval, from_slice_i32, item_bool};
    let LoadedModel::Flint(wrapper) = fixture() else {
        unreachable!()
    };
    let model = &wrapper.model;
    let tokens = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 7];
    let mut caches = model.make_caches();
    let reference = model.forward_with_caches(&from_slice_i32(&tokens, &[1, 11]), &mut caches);
    eval(&reference);
    assert_eq!(caches[0].visible_len(), 11);
    assert_eq!(caches[1].visible_len(), 4);
    let mut caches = model.make_caches();
    let mut start = 0;
    for end in [1, 7, 10, 11] {
        let ids = from_slice_i32(&tokens[start..end], &[1, (end - start) as i32]);
        let chunk = model.forward_with_caches(&ids, &mut caches);
        let expected = mlxcel_core::slice(&reference, &[0, start as i32, 0], &[1, end as i32, 16]);
        let equal = allclose(&chunk, &expected, 1e-4, 1e-4);
        eval(&equal);
        assert!(item_bool(&equal), "rows {start}..{end}");
        assert_eq!(caches[1].visible_len(), end.min(4));
        start = end;
    }
}

/// Guards CUDA only. Elsewhere MLX promotes bf16 with float32 to float32, so
/// this passes without the head promotion as well; non-CUDA CI cannot catch
/// a regression here.
#[test]
fn bfloat16_activations_reach_an_fp32_output_head() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::{array_dtype, astype, dtype, eval, from_slice_i32};
    let w = fixture_weights();
    let mut weights = w
        .into_iter()
        .map(|(key, a)| (key, astype(&a, dtype::BFLOAT16)))
        .collect();
    let LoadedModel::Flint(wrapper) = load(&config(), &mut weights).unwrap() else {
        unreachable!()
    };
    let model = &wrapper.model;
    let logits =
        model.forward_with_caches(&from_slice_i32(&[3], &[1, 1]), &mut model.make_caches());
    eval(&logits);
    assert_eq!(array_dtype(&logits), dtype::FLOAT32);

    // A tied head projects through the embedding planes, also in FP32.
    let mut cfg = config();
    cfg["tie_word_embeddings"] = json!(true);
    let mut weights: WeightMap = fixture_weights()
        .into_iter()
        .filter(|(key, _)| !key.contains("lm_head"))
        .map(|(key, a)| (key, astype(&a, dtype::BFLOAT16)))
        .collect();
    let LoadedModel::Flint(wrapper) = load(&cfg, &mut weights).unwrap() else {
        unreachable!()
    };
    let model = &wrapper.model;
    let logits =
        model.forward_with_caches(&from_slice_i32(&[3], &[1, 1]), &mut model.make_caches());
    eval(&logits);
    assert_eq!(array_dtype(&logits), dtype::FLOAT32);
}

#[test]
fn quantized_output_head_projects_fp32_activations_in_fp32() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::{allclose, array_dtype, astype, dtype, eval, item_bool, matmul, transpose};
    // The activation and the affine scales the export ships are both bf16, the
    // operands the CUDA promotion table demotes an FP32 projection to.
    let q =
        mlxcel_core::quantize_weights(&astype(&patterned(&[16, 64], 4), dtype::BFLOAT16), 64, 8);
    let planes = [
        ("weight", mlxcel_core::quantized_weights_w(&q)),
        (
            "scales",
            astype(&mlxcel_core::quantized_weights_scales(&q), dtype::BFLOAT16),
        ),
        (
            "biases",
            astype(&mlxcel_core::quantized_weights_biases(&q), dtype::BFLOAT16),
        ),
    ];
    // SAFETY: the planes are owned by `planes` for the call.
    let w = unsafe {
        mlxcel_core::dequantize(
            &planes[0].1,
            &astype(&planes[1].1, dtype::FLOAT32),
            &*astype(&planes[2].1, dtype::FLOAT32) as *const _,
            64,
            8,
            "affine",
        )
    };
    let x = astype(
        &astype(&patterned(&[1, 1, 64], 9), dtype::BFLOAT16),
        dtype::FLOAT32,
    );
    let expected = matmul(&x, &transpose(&w));
    for (tied, prefix) in [(false, "lm_head"), (true, "model.embed_tokens")] {
        let mut cfg = config();
        cfg["hidden_size"] = json!(64);
        cfg["tie_word_embeddings"] = json!(tied);
        cfg["quantization"] = json!({"group_size": 64, "bits": 8});
        let args: super::flint::ModelArgs = serde_json::from_value(cfg).unwrap();
        let mut weights = WeightMap::new();
        for (leaf, plane) in &planes {
            weights.insert(format!("{prefix}.{leaf}"), mlxcel_core::copy(plane));
        }
        let y = super::flint::output_head(&weights, &args)
            .unwrap()
            .forward(&x);
        eval(&y);
        assert_eq!(array_dtype(&y), dtype::FLOAT32, "tied={tied}");
        let close = allclose(&y, &expected, 1e-5, 1e-5);
        eval(&close);
        assert!(item_bool(&close), "tied={tied}");
    }
}
