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

//! The MoE family readers of issue #4196: each family parses to the shared
//! primitive's knobs, names its checkpoint tensors, and refused families fail
//! fast by name.

use super::config::{Config, MoeScoring};
use super::moe_families::ExpertBank;
use super::{emit_decode, emit_prefill};
use crate::weights::{QuantPart, WeightSpec, weight_specs};

const GLM: &str = include_str!("../../assets/glm4-moe-tiny/config.json");
const DOTS1: &str = include_str!("../../assets/dots1-tiny/config.json");
const ERNIE: &str = include_str!("../../assets/ernie4-5-moe-tiny/config.json");
const GRANITE: &str = include_str!("../../assets/granitemoe-tiny/config.json");
const QWEN35: &str = include_str!("../../assets/qwen3-5-moe-tiny/config.json");

fn parse(json: &str) -> Config {
    Config::from_json_str(json).unwrap_or_else(|e| panic!("parses: {e}"))
}

fn names(c: &Config) -> Vec<String> {
    weight_specs(c)
        .iter()
        .map(|s| s.tensor_name().to_string())
        .collect()
}

#[test]
fn glm4_moe_reads_grouped_sigmoid_routing_and_a_leading_dense_layer() {
    let c = parse(GLM);
    let m = c.moe.as_ref().expect("glm4_moe is MoE");
    assert_eq!(
        m.scoring,
        MoeScoring::Sigmoid {
            correction_bias: true,
            n_group: 2,
            topk_group: 1,
            routed_scaling_factor: 1.5,
            norm_topk_prob: true,
            norm_eps: 1e-20,
        }
    );
    assert_eq!((m.n_experts, m.top_k, m.intermediate), (8, 2, 6));
    assert_eq!(
        m.shared.map(|s| (s.intermediate, s.gated)),
        Some((6, false))
    );
    assert!(!c.is_moe_layer(0) && c.is_moe_layer(1) && c.is_moe_layer(2));
    assert!(c.qkv_bias, "GLM-4.5 carries a q/k/v bias");
    assert_eq!(
        c.rotary_dim,
        Some(2),
        "partial_rotary_factor 0.5 of head_dim 4"
    );
    assert!(!c.rope_interleaved && !c.tie_word_embeddings);
    let n = names(&c);
    for name in [
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.1.mlp.gate.weight",
        "model.layers.1.mlp.gate.e_score_correction_bias",
        "model.layers.1.mlp.switch_mlp.gate_proj.weight",
        "model.layers.1.mlp.shared_experts.down_proj.weight",
    ] {
        assert!(n.iter().any(|x| x == name), "{name} in {n:?}");
    }
    assert!(!n.iter().any(|x| x.contains("shared_expert_gate")));
}

#[test]
fn dots1_reads_the_experts_bank_and_qk_norm() {
    let c = parse(DOTS1);
    let m = c.moe.as_ref().expect("dots1 is MoE");
    assert!(matches!(
        m.scoring,
        MoeScoring::Sigmoid {
            correction_bias: true,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor,
            norm_topk_prob: true,
            norm_eps: _,
        } if routed_scaling_factor == 2.5
    ));
    assert_eq!(
        m.shared.map(|s| s.intermediate),
        Some(12),
        "2 shared experts x 6"
    );
    assert!(c.qk_norm.is_some_and(|q| q.per_head));
    let n = names(&c);
    for name in [
        "model.layers.1.mlp.experts.gate_proj.weight",
        "model.layers.1.mlp.experts.down_proj.weight",
        "model.layers.1.mlp.gate.e_score_correction_bias",
        "model.layers.1.mlp.shared_experts.up_proj.weight",
    ] {
        assert!(n.iter().any(|x| x == name), "{name} in {n:?}");
    }
    assert!(!n.iter().any(|x| x.contains("switch_mlp")));
}

#[test]
fn ernie4_5_moe_reads_the_corrected_softmax_router_and_interleaved_rope() {
    let c = parse(ERNIE);
    let m = c.moe.as_ref().expect("ernie4_5_moe is MoE");
    assert_eq!(m.scoring, MoeScoring::SoftmaxCorrected);
    assert!(m.norm_topk_prob);
    assert_eq!(m.first_k_dense, 1, "moe_layer_start_index");
    assert_eq!(m.shared.map(|s| s.intermediate), Some(12));
    assert!(c.rope_interleaved && c.tie_word_embeddings);
    let n = names(&c);
    assert!(n.contains(&"model.layers.1.mlp.moe_statics.e_score_correction_bias".to_string()));
    assert!(n.contains(&"model.layers.0.mlp.up_proj.weight".to_string()));

    // A renormalization floor other than HF's default is refused by name.
    let err = Config::from_json_str(&ERNIE.replace(
        "\"moe_num_experts\": 4",
        "\"moe_norm_min\": 0.001, \"moe_num_experts\": 4",
    ))
    .expect_err("moe_norm_min refused");
    assert!(err.contains("moe_norm_min"), "{err}");

    // An interleaved schedule keeps the exact mask.
    let interleaved =
        parse(&ERNIE.replace("\"moe_layer_interval\": 1", "\"moe_layer_interval\": 2"));
    let mask = interleaved.moe.as_ref().unwrap().layer_mask.clone();
    assert_eq!(mask, Some(vec![false, true, false]));
}

/// The corrected router adds the bias to the softmax scores for selection
/// only, weights the picks by the uncorrected scores, and floors their sum
/// with a `maximum`; the plain router emits none of that.
#[test]
fn corrected_softmax_router_adds_the_bias_and_the_sum_floor() {
    let corrected = parse(ERNIE);
    let mut plain = corrected.clone();
    plain.moe.as_mut().unwrap().scoring = MoeScoring::Softmax;
    let (gc, gp) = (emit_decode(&corrected, false), emit_decode(&plain, false));
    assert!(gc.contains("['moe_correction_bias']"), "bias arg declared");
    assert!(
        gc.contains("tensor<1x4xf32>"),
        "the [1, E] moe_statics bias"
    );
    assert!(!gp.contains("moe_correction_bias"));
    // f32 1e-12, printed as its bit pattern.
    let floor = format!("dense<0x{:08X}>", 1e-12f32.to_bits());
    assert!(gc.contains(&floor), "the 1e-12 sum floor");
    assert!(!gp.contains(&floor));
    assert!(
        gc.matches("stablehlo.maximum").count() > gp.matches("stablehlo.maximum").count(),
        "the renormalization floor"
    );
    let prefill = emit_prefill(&corrected, false);
    assert!(prefill.contains("['moe_correction_bias']"));
}

#[test]
fn granitemoe_splits_the_fused_gate_up_bank_through_the_spec_rule() {
    let c = parse(GRANITE);
    let m = c.moe.as_ref().expect("granitemoe is MoE");
    assert_eq!(m.scoring, MoeScoring::Softmax);
    assert!(
        m.norm_topk_prob,
        "top-k softmax == renormalized full softmax"
    );
    assert_eq!(c.attention_multiplier, Some(0.5));
    assert_eq!(c.logit_div, Some(6.0));
    let specs = weight_specs(&c);
    let fused = "model.layers.0.block_sparse_moe.input_linear.weight".to_string();
    let rows: Vec<(usize, usize)> = specs
        .iter()
        .filter_map(|s| match s {
            WeightSpec::ExpertRows { name, start, end } if *name == fused => Some((*start, *end)),
            _ => None,
        })
        .collect();
    assert_eq!(rows, vec![(0, 6), (6, 12)], "gate rows, then up rows");
    let n = names(&c);
    assert!(n.contains(&"model.layers.0.block_sparse_moe.router.layer.weight".to_string()));
    assert!(n.contains(&"model.layers.0.block_sparse_moe.output_linear.weight".to_string()));

    let quantized = GRANITE.replacen('{', r#"{"quantization":{"bits":4,"group_size":64},"#, 1);
    let error = Config::from_json_str(&quantized).unwrap_err();
    assert!(error.contains("input_linear"), "{error}");
}

/// GraniteMoE and GraniteMoeHybrid read one router from the same fields, and
/// refuse the same bad counts.
#[test]
fn both_granite_readers_return_the_same_router() {
    use super::moe_families::granitemoe;
    use super::moe_families_hybrid::granite_hybrid_moe;
    let mut v: serde_json::Value = serde_json::from_str(GRANITE).unwrap();
    let plain = granitemoe(&v).unwrap();
    let hybrid = granite_hybrid_moe(&v).unwrap().expect("declares experts");
    let router = |m: &super::config::MoeConfig| {
        (
            (m.n_experts, m.top_k, m.intermediate),
            (m.norm_topk_prob, m.routed_scaling_factor, m.scoring),
            (m.weight_prefix, m.names.router),
        )
    };
    assert_eq!(router(&plain), router(&hybrid));

    v["num_experts_per_tok"] = serde_json::json!(plain.n_experts + 1);
    let plain = granitemoe(&v).unwrap_err();
    let hybrid = granite_hybrid_moe(&v).unwrap_err();
    assert_eq!(plain.replace("granitemoe ", "granitemoehybrid "), hybrid);
}

/// Widths whose products overflow a `usize` are refused by name while the
/// config is read, not wrapped into a wrong shape.
#[test]
fn overflowing_moe_widths_are_refused() {
    let huge = usize::MAX / 2 + 1;
    let glm = GLM
        .replace("\"n_shared_experts\": 1", "\"n_shared_experts\": 4")
        .replace(
            "\"moe_intermediate_size\": 6",
            &format!("\"moe_intermediate_size\": {huge}"),
        );
    let error = Config::from_json_str(&glm).unwrap_err();
    assert!(error.contains("overflows"), "{error}");
    let granite = GRANITE.replace(
        "\"intermediate_size\": 6",
        &format!("\"intermediate_size\": {huge}"),
    );
    let error = Config::from_json_str(&granite).unwrap_err();
    assert!(error.contains("overflows"), "{error}");
}

#[test]
fn qwen3_5_moe_wrapper_reads_the_text_hybrid_without_a_dense_width() {
    let c = parse(QWEN35);
    let m = c.moe.as_ref().expect("qwen3_5_moe is MoE");
    assert_eq!(m.scoring, MoeScoring::Softmax);
    assert_eq!(m.shared.map(|s| s.gated), Some(true));
    assert!(
        m.norm_topk_prob,
        "qwen3_5_moe configs omit norm_topk_prob and renormalize the top-k weights"
    );
    assert_eq!(c.weight_scheme, super::config::WeightScheme::Qwen35);
    assert_eq!(
        c.inter, 6,
        "all-MoE: the dense width falls back to the expert width"
    );
    assert!(c.delta.is_some());
    // A dense layer without a dense width is refused.
    let dense = QWEN35.replace("\"mlp_only_layers\": []", "\"mlp_only_layers\": [0]");
    let error = Config::from_json_str(&dense).unwrap_err();
    assert!(error.contains("intermediate_size"), "{error}");
}

/// Configs outside the primitives are refused while the config is read
/// (well under a second), each with a named reason and no stale `#501`.
#[test]
fn refused_moe_configs_fail_fast_by_name() {
    let base = |mt: &str, extra: &str| {
        format!(
            r#"{{"model_type":"{mt}","hidden_size":8,"num_attention_heads":2,
            "num_key_value_heads":1,"intermediate_size":16,"num_hidden_layers":2,
            "rms_norm_eps":1e-6,"rope_theta":1e6,"vocab_size":10,
            "num_experts":4,"num_experts_per_tok":2{extra}}}"#
        )
    };
    let qwen4 = r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text",
        "hc_count":4,"hidden_size":8}}"#
        .to_string();
    let cases = [
        (base("phimoe", ""), "sparsemixer"),
        (base("deepseek_v3", ""), "kv_lora_rank"),
        (base("olmoe", r#","clip_qkv":8.0"#), "clip_qkv"),
        (
            base(
                "qwen3_moe",
                r#","moe_intermediate_size":4,"decoder_sparse_step":2"#,
            ),
            "interleaved",
        ),
        (qwen4, "hyper-connections"),
    ];
    for (json, needle) in cases {
        let started = std::time::Instant::now();
        let error = Config::from_json_str(&json).unwrap_err();
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        assert!(error.contains(needle), "{needle:?} in {error}");
        assert!(!error.contains("#501"), "stale citation in {error}");
    }
}

/// Each reader refuses a router variant, a schedule or a routed-expert shape
/// the shared primitives do not compute, naming the field.
#[test]
fn readers_refuse_unsupported_routing_and_schedules_by_field() {
    use serde_json::json;
    let cases = [
        (GLM, "scoring_func", json!("softmax"), "scoring_func"),
        (GLM, "topk_method", json!("greedy"), "topk_method"),
        (GLM, "num_experts_per_tok", json!(9), "experts-per-token"),
        (
            GLM,
            "moe_intermediate_size",
            json!(null),
            "moe_intermediate_size",
        ),
        (GLM, "n_group", json!(3), "grouped routing"),
        (GLM, "topk_group", json!(3), "grouped routing"),
        (GLM, "n_group", json!(8), "at least 2 experts"),
        (GLM, "routed_scaling_factor", json!("2"), "must be a number"),
        (GLM, "norm_topk_prob", json!(1), "must be a boolean"),
        (DOTS1, "moe_layer_freq", json!(2), "moe_layer_freq"),
        (ERNIE, "moe_gate_act", json!("sigmoid"), "moe_gate_act"),
        (ERNIE, "moe_layer_interval", json!(0), "moe_layer_interval"),
        (ERNIE, "moe_layer_start_index", json!(3), "no MoE layer"),
    ];
    for (config, key, value, needle) in cases {
        let mut v: serde_json::Value = serde_json::from_str(config).unwrap();
        v[key] = value.clone();
        let error = Config::from_json_str(&v.to_string()).expect_err(key);
        assert!(
            error.contains(needle),
            "{key}={value}: {needle:?} in {error}"
        );
    }
}

/// Writes a header-only safetensors file holding `names` (each an f32 `[1, 4]`).
fn write_checkpoint(dir: &std::path::Path, names: &[String]) {
    let tensors: Vec<_> = names
        .iter()
        .map(|name| (name.clone(), "F32", vec![1, 4]))
        .collect();
    write_tensors(dir, &tensors);
}

/// Writes `tensors` to `dir`'s `model.safetensors` ([`write_zero_safetensors`]).
fn write_tensors(dir: &std::path::Path, tensors: &[(String, &str, Vec<usize>)]) {
    write_zero_safetensors(&dir.join("model.safetensors"), tensors);
}

/// Writes a zero-filled safetensors file of `(name, dtype, shape)` tensors.
pub(super) fn write_zero_safetensors(
    path: &std::path::Path,
    tensors: &[(String, &str, Vec<usize>)],
) {
    let mut header = serde_json::Map::new();
    let mut end = 0;
    for (name, dtype, shape) in tensors {
        let start = end;
        end += shape.iter().product::<usize>() * if dtype.ends_with("F16") { 2 } else { 4 };
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.resize(bytes.len() + end, 0);
    std::fs::write(path, bytes).unwrap();
}

/// Every tensor name the GraniteMoE fixture's MoE layers ship under `stems`.
fn granite_bank_names(layers: std::ops::Range<usize>, stems: &[&str]) -> Vec<String> {
    layers
        .flat_map(|li| {
            stems
                .iter()
                .map(move |stem| format!("model.layers.{li}.block_sparse_moe.{stem}.weight"))
        })
        .collect()
}

const GRANITE_FUSED: [&str; 3] = ["router.layer", "input_linear", "output_linear"];
const GRANITE_SWITCH: [&str; 4] = [
    "router.layer",
    "switch_mlp.gate_proj",
    "switch_mlp.up_proj",
    "switch_mlp.down_proj",
];

/// Reads `config_json` from a directory whose checkpoint ships `names`.
fn granite_from_dir(config_json: &str, names: &[String]) -> Result<Config, String> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), config_json).unwrap();
    write_checkpoint(dir.path(), names);
    Config::from_json(dir.path())
}

fn quantized_granite() -> String {
    GRANITE.replacen('{', r#"{"quantization":{"bits":4,"group_size":64},"#, 1)
}

/// Issue #4252: an `mlx_lm.convert` export stores the split `switch_mlp` bank.
/// A quantized one parses and declares every routed projection packed; an
/// unquantized one reads the same bank as f32.
#[test]
fn granitemoe_adopts_the_stacked_bank_of_an_mlx_lm_export() {
    let n_layers = parse(GRANITE).n_layers;
    let stacked = granite_bank_names(0..n_layers, &GRANITE_SWITCH);
    for json in [quantized_granite(), GRANITE.to_string()] {
        let c = granite_from_dir(&json, &stacked).expect("a switch_mlp export parses");
        assert_eq!(
            c.moe.as_ref().unwrap().names.bank,
            ExpertBank::Stacked("switch_mlp")
        );
        let n = names(&c);
        for name in &stacked {
            assert!(n.contains(name), "{name} is read");
        }
        assert!(!n.iter().any(|name| name.contains("input_linear")));
        assert_eq!(c.supports_packed_experts(), c.quantization.is_some());
    }

    let mut packed = granite_from_dir(&quantized_granite(), &stacked).unwrap();
    packed.packed_experts = true;
    assert!(packed.packed_expert_bank());
    let specs = weight_specs(&packed);
    for li in 0..n_layers {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let name = format!("model.layers.{li}.block_sparse_moe.switch_mlp.{proj}.weight");
            let part = QuantPart::Packed;
            assert!(
                specs.contains(&WeightSpec::QuantRaw { name, part }),
                "layer {li} {proj} stays packed"
            );
        }
    }
}

/// The fused layout still parses unquantized and is refused quantized, naming
/// the supported export; a checkpoint with mixed layouts, or a layer without
/// a whole bank, is refused by name.
#[test]
fn granitemoe_bank_layouts_it_cannot_read_are_refused() {
    let n_layers = parse(GRANITE).n_layers;
    let fused = granite_bank_names(0..n_layers, &GRANITE_FUSED);
    let original = granite_from_dir(GRANITE, &fused).expect("the original release parses");
    assert_eq!(weight_specs(&original), weight_specs(&parse(GRANITE)));
    let error = granite_from_dir(&quantized_granite(), &fused).expect_err("quantized fused");
    for needle in [
        "input_linear",
        "stacked switch_mlp expert bank was not found",
    ] {
        assert!(error.contains(needle), "{needle:?} in {error}");
    }

    let mut mixed = granite_bank_names(0..1, &GRANITE_SWITCH);
    mixed.extend(granite_bank_names(1..n_layers, &GRANITE_FUSED));
    let error = granite_from_dir(GRANITE, &mixed).expect_err("mixed layouts");
    assert!(error.contains("mix the fused input_linear"), "{error}");

    let partial = granite_bank_names(0..n_layers, &GRANITE_SWITCH[..3]);
    let error = granite_from_dir(GRANITE, &partial).expect_err("no down_proj");
    assert!(error.contains("layer 0 ships neither"), "{error}");
    let partial = granite_bank_names(0..n_layers, &GRANITE_FUSED[..2]);
    let error = granite_from_dir(GRANITE, &partial).expect_err("no output_linear");
    assert!(error.contains("output_linear"), "{error}");
}

/// Issue #4309: the bank is found where the loader finds it, under
/// `language_model.` or stored one tensor per expert, and an incomplete
/// per-expert bank is refused by the missing expert's name.
#[test]
fn granitemoe_adopts_a_wrapped_and_a_per_expert_bank() {
    let (n_layers, experts) = {
        let c = parse(GRANITE);
        (c.n_layers, c.moe.unwrap().n_experts)
    };
    let bank =
        |names: &[String]| granite_from_dir(GRANITE, names).map(|c| c.moe.unwrap().names.bank);
    let stacked = Ok(ExpertBank::Stacked("switch_mlp"));
    let wrapped: Vec<String> = granite_bank_names(0..n_layers, &GRANITE_SWITCH)
        .iter()
        .map(|name| format!("language_model.{name}"))
        .collect();
    assert_eq!(bank(&wrapped), stacked);

    let stems: Vec<String> = (0..experts)
        .flat_map(|e| ["gate", "up", "down"].map(|p| format!("experts.{e}.{p}_proj")))
        .collect();
    let stems: Vec<&str> = stems.iter().map(String::as_str).collect();
    let mut per_expert = granite_bank_names(0..n_layers, &stems);
    assert_eq!(bank(&per_expert), stacked);
    let missing = format!(
        "model.layers.1.block_sparse_moe.experts.{}.up_proj.weight",
        experts - 1
    );
    per_expert.retain(|name| *name != missing);
    let error = bank(&per_expert).expect_err("an incomplete bank");
    assert!(error.contains(&missing), "{error}");
}

/// The default 4-bit `mlx_lm.convert` export keeps `down_proj` at 8 bits. Its
/// packed tensors are resolved through the adopted names, so a missing
/// companion of the stacked bank is refused while the config is read.
#[test]
fn granitemoe_checks_the_packed_tensors_of_a_mixed_width_export() {
    let mut v: serde_json::Value = serde_json::from_str(GRANITE).unwrap();
    v["intermediate_size"] = serde_json::json!(8);
    v["quantization"] = serde_json::json!({"bits": 4, "group_size": 8});
    let mut tensors = Vec::new();
    for li in 0..2 {
        let bank = format!("model.layers.{li}.block_sparse_moe.switch_mlp");
        v["quantization"][format!("{bank}.down_proj")] =
            serde_json::json!({"bits": 8, "group_size": 8});
        // [E, out, in * bits / 32] with E = 4 and out = in = 8.
        for (proj, words) in [("gate_proj", 1), ("up_proj", 1), ("down_proj", 2)] {
            tensors.push((format!("{bank}.{proj}.weight"), "U32", vec![4, 8, words]));
            tensors.push((format!("{bank}.{proj}.scales"), "BF16", vec![4, 8, 1]));
            tensors.push((format!("{bank}.{proj}.biases"), "BF16", vec![4, 8, 1]));
        }
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), v.to_string()).unwrap();
    write_tensors(dir.path(), &tensors);
    let c = Config::from_json(dir.path()).expect("a mixed-width export parses");
    assert_eq!(c.moe.unwrap().names.bank, ExpertBank::Stacked("switch_mlp"));

    let missing = "model.layers.1.block_sparse_moe.switch_mlp.down_proj.scales";
    tensors.retain(|(name, _, _)| name != missing);
    write_tensors(dir.path(), &tensors);
    let error = Config::from_json(dir.path()).expect_err("missing scales");
    assert!(error.contains(missing), "{error}");
}

/// The recurrent-state query reads config text alone, and answers for a
/// quantized GraniteMoE config although the bank layout is unknown there.
#[test]
fn recurrent_state_query_answers_for_a_quantized_granitemoe_config() {
    assert_eq!(
        crate::config_json_has_recurrent_state(&quantized_granite()),
        Ok(false)
    );
}

/// The checkpoint decides whether ERNIE routes on the corrected scores: a
/// bias on every MoE layer keeps the corrected router, none (an mlx-community
/// conversion) falls back to the plain router that a zero bias equals, and a
/// partial set is refused.
#[test]
fn ernie_correction_bias_is_adopted_from_the_checkpoint() {
    use super::moe_families::adopt_ernie_correction_bias;
    let bias = |li: usize| format!("model.layers.{li}.mlp.moe_statics.e_score_correction_bias");
    let scoring = |names: &[String]| {
        let dir = tempfile::tempdir().unwrap();
        write_checkpoint(dir.path(), names);
        let mut c = parse(ERNIE);
        adopt_ernie_correction_bias(&mut c, dir.path()).map(|()| c.moe.unwrap().scoring)
    };
    // The tiny config's MoE layers are 1 and 2.
    assert_eq!(
        scoring(&[bias(1), bias(2)]),
        Ok(MoeScoring::SoftmaxCorrected)
    );
    let other = "model.embed_tokens.weight".to_string();
    assert_eq!(scoring(&[other]), Ok(MoeScoring::Softmax));
    // The loader also finds the model under `language_model.` (#4309).
    let wrapped = |li| format!("language_model.{}", bias(li));
    assert_eq!(
        scoring(&[wrapped(1), wrapped(2)]),
        Ok(MoeScoring::SoftmaxCorrected)
    );
    let err = scoring(&[bias(1)]).expect_err("partial bias refused");
    assert!(err.contains("on 1 of its 2 MoE layers"), "{err}");
}

/// A conversion that flattened `moe_statics` keeps the corrected router under
/// its own tensor name, the alias list the MLX loader reads (issue #4245). Its
/// `[E]` bias uploads as the `[1, E]` arg.
#[test]
fn ernie_flattened_correction_bias_is_adopted_by_name() {
    use super::moe_families::adopt_ernie_correction_bias;
    let bias = |li: usize| format!("model.layers.{li}.mlp.e_score_correction_bias");
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint(dir.path(), &[bias(1), bias(2)]);
    let mut c = parse(ERNIE);
    adopt_ernie_correction_bias(&mut c, dir.path()).expect("every MoE layer has it");
    assert_eq!(
        c.moe.as_ref().unwrap().scoring,
        MoeScoring::SoftmaxCorrected
    );
    let n = names(&c);
    for li in [1, 2] {
        assert!(n.contains(&bias(li)), "{} in {n:?}", bias(li));
    }

    // A bias that does not cover the experts is refused by name.
    c.moe.as_mut().unwrap().n_experts = 5;
    let err = adopt_ernie_correction_bias(&mut c, dir.path()).expect_err("wrong width");
    assert!(err.contains(&bias(1)) && err.contains("[1, 5]"), "{err}");
}

/// The dense reader and the MLX configs share one lift, so a config with both a
/// flat base and a `rope_parameters` one runs at the nested base on both
/// backends (issue #4245). The per-family readers that parse their own block
/// follow the same order.
#[test]
fn nested_rope_theta_wins_over_the_flat_one() {
    for (name, json) in [
        ("glm4_moe", GLM),
        ("lfm2", include_str!("../../assets/lfm2-tiny/config.json")),
        (
            "falcon_h1",
            include_str!("../../assets/falcon_h1/config.json"),
        ),
        (
            "granitemoehybrid",
            include_str!("../../assets/granitemoehybrid-tiny/config.json"),
        ),
        (
            "recurrent_gemma",
            include_str!("../../assets/recurrent_gemma/config.json"),
        ),
        ("olmo", include_str!("../../assets/olmo/config.json")),
    ] {
        let mut v: serde_json::Value = serde_json::from_str(json).unwrap();
        v["rope_theta"] = serde_json::json!(500000.0);
        assert_eq!(parse(&v.to_string()).rope_theta, 500000.0, "{name} flat");
        v["rope_parameters"] = serde_json::json!({"rope_theta": 123456.0, "rope_type": "default"});
        assert_eq!(parse(&v.to_string()).rope_theta, 123456.0, "{name} both");
        v.as_object_mut().unwrap().remove("rope_theta");
        assert_eq!(parse(&v.to_string()).rope_theta, 123456.0, "{name} nested");
    }
    // Qwen3.5 (the Qwen3-Next reader) nests its own base and rotary fraction.
    let mut v: serde_json::Value = serde_json::from_str(QWEN35).unwrap();
    let nested = parse(QWEN35);
    v["text_config"]["rope_theta"] = serde_json::json!(500000.0);
    v["text_config"]["partial_rotary_factor"] = serde_json::json!(1.0);
    let both = parse(&v.to_string());
    assert_eq!(
        (both.rope_theta, both.rotary_dim),
        (nested.rope_theta, nested.rotary_dim)
    );
}

/// Issue #4196: a multi-row decode whose MoE routes more than six experts per
/// token compiles without aggressive fusion; its single-row decode, a top-6
/// MoE and a dense model keep it.
#[test]
fn wide_top_k_multi_row_decode_needs_default_fusion() {
    let with_top_k = |k: usize| {
        let mut c = parse(GLM);
        c.moe.as_mut().unwrap().top_k = k;
        c
    };
    for (k, rows, defaults) in [(8, 1, false), (8, 2, true), (7, 4, true), (6, 8, false)] {
        assert_eq!(
            with_top_k(k).multi_row_decode_needs_default_fusion(rows),
            defaults,
            "top-{k} x {rows} rows"
        );
    }
    assert!(!Config::llama_3_2_1b().multi_row_decode_needs_default_fusion(8));
}

/// The f32 bank of the real dots.llm1 config (62 layers, one leading dense
/// layer, 128 experts of width 1408 plus two shared, hidden 4096) is about
/// 550 GB, which is what the loader would allocate if it dequantized the mixed
/// 4/6-bit bank at load (issue #4196); the packed-bank resolution refuses that
/// up front on a host it does not fit.
#[test]
fn dequantized_expert_bank_bytes_matches_the_dots1_bank() {
    let mut v: serde_json::Value = serde_json::from_str(DOTS1).unwrap();
    for (key, value) in [
        ("num_hidden_layers", 62),
        ("first_k_dense_replace", 1),
        ("n_routed_experts", 128),
        ("num_experts_per_tok", 6),
        ("moe_intermediate_size", 1408),
        ("n_shared_experts", 2),
        ("hidden_size", 4096),
        ("intermediate_size", 10944),
        ("num_attention_heads", 32),
        ("num_key_value_heads", 32),
        ("head_dim", 128),
    ] {
        v[key] = serde_json::json!(value);
    }
    let c = parse(&v.to_string());
    let expected: u128 = 4 * 61 * 3 * 4096 * (128 * 1408 + 2 * 1408);
    assert_eq!(c.dequantized_expert_bank_bytes(), expected);
    assert!(expected > 500_000_000_000);
    let dense = parse(
        r#"{"model_type":"llama","hidden_size":8,"intermediate_size":16,"num_attention_heads":2,"num_key_value_heads":2,"num_hidden_layers":2,"vocab_size":32,"rms_norm_eps":1e-5,"rope_theta":10000.0}"#,
    );
    assert_eq!(dense.dequantized_expert_bank_bytes(), 0);
}

/// The counts are bounded above as well (issue #4244), and every shipping
/// bank stays within the bounds.
#[test]
fn check_counts_bounds_the_bank_and_the_top_k() {
    use super::moe_families::check_counts;
    for (n_experts, top_k) in [(32, 4), (128, 6), (384, 8)] {
        check_counts("x", n_experts, top_k, 64).expect("a shipping shape");
    }
    let error = check_counts("x", 1 << 20, 8, 64).unwrap_err();
    assert!(error.contains("n_routed_experts 1048576"), "{error}");
    let error = check_counts("x", 128, 65, 64).unwrap_err();
    assert!(error.contains("num_experts_per_tok 65"), "{error}");
}

/// Kimi-Linear's shared width used to fall back to one expert's width when
/// the product overflowed; it is refused like every other family's.
#[test]
fn kimi_linear_refuses_an_overflowing_shared_width() {
    let mut v: serde_json::Value =
        serde_json::from_str(include_str!("../../assets/kimi_linear/config.json")).unwrap();
    v["num_shared_experts"] = serde_json::json!(4);
    v["moe_intermediate_size"] = serde_json::json!(usize::MAX / 2 + 1);
    let error = Config::from_json_str(&v.to_string()).unwrap_err();
    assert!(
        error.contains("num_shared_experts 4") && error.contains("overflows"),
        "{error}"
    );
}
