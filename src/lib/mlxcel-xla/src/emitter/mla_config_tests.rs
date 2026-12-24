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

//! Tests for the shared MLA reader and the MLA families on the standard
//! decoder (issue #4197).

use serde_json::{Value, json};

use super::super::config::{MoeScoring, RopeScaling};
use super::super::{emit_decode, emit_decode_ragged, emit_prefill};
use super::*;
use crate::weights::weight_specs;

const DEEPSEEK_V3_TINY: &str = include_str!("../../assets/deepseek-v3-tiny/config.json");

/// The dims-only MLA config the parser tests vary.
fn dims() -> Value {
    json!({"hidden_size": 16, "num_attention_heads": 2, "kv_lora_rank": 8,
           "q_lora_rank": 12, "qk_nope_head_dim": 6, "qk_rope_head_dim": 4,
           "v_head_dim": 5})
}

/// GLM-4.7-Flash's `config.json` (the local `glm-4.7-flash-4bit` conversion)
/// with its layer count cut to 3.
const GLM_4_7_FLASH: &str = r#"{"architectures":["Glm4MoeLiteForCausalLM"],
    "attention_bias":false,"first_k_dense_replace":1,"hidden_act":"silu",
    "hidden_size":2048,"intermediate_size":10240,"kv_lora_rank":512,
    "max_position_embeddings":202752,"model_type":"glm4_moe_lite",
    "moe_intermediate_size":1536,"n_group":1,"n_routed_experts":64,"n_shared_experts":1,
    "norm_topk_prob":true,"num_attention_heads":20,"num_experts_per_tok":4,
    "num_hidden_layers":3,"num_key_value_heads":20,"partial_rotary_factor":1.0,
    "q_lora_rank":768,"qk_nope_head_dim":192,"qk_rope_head_dim":64,
    "quantization":{"group_size":64,"bits":4,"mode":"affine"},"rms_norm_eps":1e-05,
    "rope_scaling":null,"rope_theta":1000000,"routed_scaling_factor":1.8,
    "tie_word_embeddings":false,"topk_group":1,"topk_method":"noaux_tc",
    "v_head_dim":256,"vocab_size":154880}"#;

/// MiniCPM3-4B's `config.json` (the local `minicpm3-4b-4bit` conversion)
/// with its layer count cut to 2; it omits `v_head_dim` and
/// `tie_word_embeddings`.
const MINICPM3: &str = r#"{"model_type":"minicpm3","dim_model_base":256,
    "hidden_act":"silu","hidden_size":2560,"intermediate_size":6400,"kv_lora_rank":256,
    "max_position_embeddings":32768,"num_attention_heads":40,"num_hidden_layers":2,
    "num_key_value_heads":40,"q_lora_rank":768,"qk_nope_head_dim":64,
    "qk_rope_head_dim":32,"quantization":{"group_size":64,"bits":4},"rms_norm_eps":1e-05,
    "rope_scaling":{"type":"longrope","long_factor":[1.0591234137867171,1.1241891283591912,
    1.2596935748670968,1.5380380402321725,2.093982484148734,3.1446935121267696,
    4.937952647693647,7.524541999994549,10.475458000005451,13.062047352306353,
    14.85530648787323,15.906017515851266,16.461961959767827,16.740306425132907,
    16.87581087164081,16.940876586213285],"short_factor":[1.0591234137867171,
    1.1241891283591912,1.2596935748670968,1.5380380402321725,2.093982484148734,
    3.1446935121267696,4.937952647693647,7.524541999994549,10.475458000005451,
    13.062047352306353,14.85530648787323,15.906017515851266,16.461961959767827,
    16.740306425132907,16.87581087164081,16.940876586213285],
    "original_max_position_embeddings":32768},"scale_depth":1.4,"scale_emb":12,
    "vocab_size":73448}"#;

fn parse(json: &str) -> Config {
    Config::from_json_str(json).unwrap_or_else(|e| panic!("parses: {e}"))
}

fn tiny(json: &str) -> Config {
    parse(json).with_context_capacity(16).unwrap()
}

fn names(c: &Config) -> Vec<String> {
    weight_specs(c)
        .iter()
        .map(|s| s.tensor_name().to_string())
        .collect()
}

#[test]
fn parse_mla_reads_q_lora_and_direct_q() {
    let m = parse_mla(&dims(), "deepseek_v3").unwrap().unwrap();
    assert_eq!(m.q_lora_rank, Some(12));
    assert_eq!((m.kv_lora_rank, m.q_head_dim(), m.cache_dim()), (8, 10, 12));
    assert_eq!(m.kv_layout, KvLayout::Fused);
    assert!(m.fixed_latent_eps);
    let mut null = dims();
    null["q_lora_rank"] = Value::Null;
    let mut absent = dims();
    absent.as_object_mut().unwrap().remove("q_lora_rank");
    for v in [null, absent] {
        let m = parse_mla(&v, "deepseek_v2").unwrap().unwrap();
        assert_eq!(
            m.q_lora_rank, None,
            "null or absent selects the direct q_proj"
        );
    }
}

#[test]
fn parse_mla_refuses_bad_dims_by_family() {
    let mut no_mla = dims();
    no_mla.as_object_mut().unwrap().remove("kv_lora_rank");
    assert_eq!(parse_mla(&no_mla, "deepseek_v3"), Ok(None));
    let cases = [
        (
            "qk_nope_head_dim",
            Value::Null,
            "missing integer `qk_nope_head_dim`",
        ),
        (
            "v_head_dim",
            json!(0),
            "`v_head_dim` must be a positive integer",
        ),
        (
            "q_lora_rank",
            json!(0),
            "`q_lora_rank` must be a positive integer",
        ),
        (
            "kv_lora_rank",
            json!(-1),
            "`kv_lora_rank` must be a positive integer",
        ),
        (
            "qk_rope_head_dim",
            json!(3),
            "qk_rope_head_dim 3 must be even",
        ),
    ];
    for (key, value, needle) in cases {
        let mut v = dims();
        v[key] = value;
        let error = parse_mla(&v, "glm4_moe_lite").expect_err(key);
        assert!(error.contains(needle), "{key}: {needle:?} in {error}");
        assert!(
            error.starts_with("glm4_moe_lite"),
            "names the family: {error}"
        );
    }
}

/// MiniCPM3 omits `v_head_dim`; HF defaults it to `hidden / heads`, and no
/// other family gets that default.
#[test]
fn minicpm3_defaults_v_head_dim_to_hidden_over_heads() {
    let mut v = dims();
    v.as_object_mut().unwrap().remove("v_head_dim");
    assert_eq!(parse_mla(&v, "minicpm3").unwrap().unwrap().v_head_dim, 8);
    assert!(parse_mla(&v, "deepseek_v3").is_err());
}

/// A derived `v_head_dim` of zero is refused, not used.
#[test]
fn minicpm3_refuses_a_zero_derived_v_head_dim() {
    let mut v = dims();
    v.as_object_mut().unwrap().remove("v_head_dim");
    v["hidden_size"] = json!(1);
    let error = parse_mla(&v, "minicpm3").expect_err("1 / 2 heads is 0");
    assert!(
        error.starts_with("minicpm3") && error.contains("`v_head_dim`"),
        "{error}"
    );
}

/// The `rope_theta` default covers an absent or null key only.
#[test]
fn minicpm3_refuses_a_non_numeric_rope_theta() {
    let mut v: Value = serde_json::from_str(MINICPM3).unwrap();
    v["rope_theta"] = Value::Null;
    assert_eq!(parse(&v.to_string()).rope_theta, 10_000.0);
    v["rope_theta"] = json!("1000000");
    let error = Config::from_json_str(&v.to_string()).expect_err("string rope_theta");
    assert!(error.contains("`rope_theta`"), "{error}");
}

/// An overflowing YaRN softmax scale is refused by family: `m` itself at
/// `mscale_all_dim = 1e308`, its square at `1e300`.
#[test]
fn mla_attention_refuses_a_non_finite_softmax_scale() {
    for mscale_all_dim in [1e308, 1e300] {
        let mut v = dims();
        v["rope_scaling"] = json!({"mscale_all_dim": mscale_all_dim, "factor": 1e300});
        let error =
            mla_attention(&v, "deepseek_v3", MlaRope::InterleaveFlag).expect_err("infinite scale");
        assert!(
            error.starts_with("deepseek_v3") && error.contains("must be finite"),
            "{error}"
        );
    }
}

/// DeepSeek-V2-Lite: direct q, softmax `greedy` routing with two shared
/// experts, interleaved RoPE on the 64-wide rope head, and the YaRN softmax
/// scale `192^-0.5 * mscale(40, 0.707)^2`.
#[test]
fn deepseek_v2_lite_reads_direct_q_softmax_routing_and_the_yarn_scale() {
    let c = parse(super::super::rope_hf_reference::DEEPSEEK_V2_LITE_CONFIG);
    let m = c.mla.expect("MLA");
    assert_eq!(m.q_lora_rank, None);
    assert_eq!((c.head_dim, c.rotary_width()), (192, 64));
    assert!(c.rope_interleaved);
    assert!(!c.tie_word_embeddings);
    let mscale = 0.1 * 0.707 * 40f64.ln() + 1.0;
    let expected = 192f64.powf(-0.5) * mscale * mscale;
    assert_eq!(c.scale(), expected as f32);
    let moe = c.moe.as_ref().expect("MoE");
    assert_eq!(moe.scoring, MoeScoring::Softmax);
    assert_eq!((moe.n_experts, moe.top_k, moe.intermediate), (64, 6, 1408));
    assert!(!moe.norm_topk_prob);
    assert_eq!(moe.routed_scaling_factor, 1.0);
    assert_eq!(
        moe.shared.map(|s| (s.intermediate, s.gated)),
        Some((2816, false))
    );
    assert!(!c.is_moe_layer(0) && c.is_moe_layer(1) && c.is_moe_layer(26));
}

/// The V2 reference renormalizes or scales the picks, never both; a
/// `group_limited_greedy` that drops groups, a `moe_layer_freq` above 1 and a
/// sigmoid router are refused by name.
#[test]
fn deepseek_v2_routing_variants() {
    let base: Value =
        serde_json::from_str(super::super::rope_hf_reference::DEEPSEEK_V2_LITE_CONFIG).unwrap();
    let with = |pairs: &[(&str, Value)]| {
        let mut v = base.clone();
        for (key, value) in pairs {
            v[*key] = value.clone();
        }
        Config::from_json_str(&v.to_string())
    };
    let normed = with(&[
        ("norm_topk_prob", json!(true)),
        ("routed_scaling_factor", json!(16.0)),
    ])
    .unwrap();
    let moe = normed.moe.unwrap();
    assert!(moe.norm_topk_prob);
    assert_eq!(
        moe.routed_scaling_factor, 1.0,
        "no scaling after renormalizing"
    );
    let scaled = with(&[("routed_scaling_factor", json!(16.0))]).unwrap();
    assert_eq!(scaled.moe.unwrap().routed_scaling_factor, 16.0);
    let keeps_all = with(&[
        ("topk_method", json!("group_limited_greedy")),
        ("n_group", json!(8)),
        ("topk_group", json!(8)),
    ]);
    assert!(keeps_all.is_ok(), "an all-groups limit is greedy");
    let refused: [(Vec<(&str, Value)>, &str); 5] = [
        (
            vec![
                ("topk_method", json!("group_limited_greedy")),
                ("n_group", json!(8)),
                ("topk_group", json!(3)),
            ],
            "group_limited_greedy",
        ),
        (vec![("moe_layer_freq", json!(2))], "moe_layer_freq"),
        (vec![("scoring_func", json!("sigmoid"))], "scoring_func"),
        (vec![("topk_method", json!("noaux_tc"))], "noaux_tc"),
        // DeepSeek-VL2 27B's router, which only MLX runs.
        (
            vec![
                ("scoring_func", json!("sigmoid")),
                ("topk_method", json!("noaux_tc")),
            ],
            "on OpenXLA",
        ),
    ];
    for (pairs, needle) in refused {
        let started = std::time::Instant::now();
        let error = with(&pairs).expect_err(needle);
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        assert!(
            error.contains(needle) && error.contains("deepseek_v2"),
            "{error}"
        );
    }
}

/// GLM-4.7-Flash: q LoRA 768, interleaved RoPE (`rope_interleave` defaults
/// on), `noaux_tc` routing with one group, a 1.8 routed scale, one shared
/// expert and one leading dense layer.
#[test]
fn glm4_moe_lite_reads_the_deepseek_v3_router() {
    let c = parse(GLM_4_7_FLASH);
    let m = c.mla.expect("MLA");
    assert_eq!(m.q_lora_rank, Some(768));
    assert_eq!((c.head_dim, c.rotary_width(), m.v_head_dim), (256, 64, 256));
    assert!(c.rope_interleaved);
    assert_eq!(c.scale(), 256f32.powf(-0.5), "no YaRN, no mscale");
    let moe = c.moe.as_ref().expect("MoE");
    assert_eq!(
        moe.scoring,
        MoeScoring::Sigmoid {
            correction_bias: true,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor: 1.8,
            norm_topk_prob: true,
            norm_eps: 1e-20,
        }
    );
    assert_eq!(moe.shared.map(|s| s.intermediate), Some(1536));
    assert!(!c.is_moe_layer(0) && c.is_moe_layer(1));
    assert!(!c.supports_packed_quant() && !c.supports_f16_resident());
    assert!(c.supports_packed_experts(), "the expert bank stays packed");
}

/// MiniCPM3: dense MLA with half-split RoPE, LongRoPE, the three MiniCPM
/// scalars, the HF `v_head_dim` and `rope_theta` defaults and a tied head.
#[test]
fn minicpm3_reads_dense_mla_longrope_and_the_minicpm_scalars() {
    let c = parse(MINICPM3);
    let m = c.mla.expect("MLA");
    assert_eq!(
        (m.q_lora_rank, m.v_head_dim, c.head_dim),
        (Some(768), 64, 96)
    );
    assert!(!c.rope_interleaved, "MiniCPM3 rotates half-split");
    assert!(
        matches!(c.rope, RopeScaling::LongRope { .. }),
        "{:?}",
        c.rope
    );
    assert!(c.moe.is_none());
    assert_eq!(c.embedding_multiplier, Some(12.0));
    assert_eq!(c.residual_multiplier, Some((1.4 / 2f64.sqrt()) as f32));
    assert_eq!(c.logit_div, Some(10.0));
    assert!(c.tie_word_embeddings, "HF MiniCPM3 ties by default");
    assert_eq!(c.scale(), 96f32.powf(-0.5));
    assert_eq!(c.rope_theta, 10_000.0, "the HF default_theta");
}

/// The emitter's MLA args and the loader's tensor list agree, position by
/// position, for every query (q LoRA or direct) and expansion (fused or split)
/// layout, and a MoE layer keeps the shared router after the MLA attention.
#[test]
fn layer_layouts_agree_between_emitter_and_loader() {
    const Q_LORA: [(&str, &str); 3] = [
        ("mla_q_a", "q_a_proj"),
        ("mla_q_a_norm", "q_a_layernorm"),
        ("mla_q_b", "q_b_proj"),
    ];
    const DIRECT_Q: [(&str, &str); 1] = [("mla_q", "q_proj")];
    const KV_A: [(&str, &str); 2] = [
        ("mla_kv_a", "kv_a_proj_with_mqa"),
        ("mla_kv_a_norm", "kv_a_layernorm"),
    ];
    const FUSED: [(&str, &str); 1] = [("mla_kv_b", "kv_b_proj")];
    const SPLIT: [(&str, &str); 2] = [
        ("mla_embed_q", "embed_q"),
        ("mla_unembed_out", "unembed_out"),
    ];
    // The layer's MLA arg names, in the order the graph first names them.
    let graph_args = |graph: &str| -> Vec<String> {
        let mut args: Vec<String> = Vec::new();
        for rest in graph.split("['layers'][1]['").skip(1) {
            let name = &rest[..rest.find('\'').expect("closing quote")];
            if name.starts_with("mla_") && !args.iter().any(|a| a == name) {
                args.push(name.to_string());
            }
        }
        args
    };
    let loader = |c: &Config| -> Vec<String> {
        names(c)
            .into_iter()
            .filter_map(|n| {
                n.strip_prefix("model.layers.1.self_attn.")
                    .map(str::to_string)
            })
            .collect()
    };
    let base = tiny(DEEPSEEK_V3_TINY);
    for q_lora in [true, false] {
        for layout in [KvLayout::Fused, KvLayout::Split] {
            let mut c = base.clone();
            let m = c.mla.as_mut().unwrap();
            if !q_lora {
                m.q_lora_rank = None;
            }
            m.kv_layout = layout;
            let q: &[(&str, &str)] = if q_lora { &Q_LORA } else { &DIRECT_Q };
            let kv_b: &[(&str, &str)] = match layout {
                KvLayout::Fused => &FUSED,
                KvLayout::Split => &SPLIT,
            };
            let pairs = [q, &KV_A, kv_b, &[("mla_o", "o_proj")]].concat();
            let args: Vec<&str> = pairs.iter().map(|p| p.0).collect();
            let tensors: Vec<String> = pairs.iter().map(|p| format!("{}.weight", p.1)).collect();
            let case = format!("q_lora={q_lora} layout={layout:?}");
            assert_eq!(loader(&c), tensors, "{case}");
            for graph in [
                emit_prefill(&c, false),
                emit_decode(&c, false),
                emit_decode_ragged(&c, 2, false).unwrap(),
            ] {
                assert_eq!(graph_args(&graph), args, "{case}");
                assert!(
                    graph.contains("['layers'][1]['moe_router']"),
                    "MoE router on layer 1"
                );
                assert!(
                    !graph.contains("['layers'][0]['moe_router']"),
                    "dense layer 0"
                );
            }
        }
    }
}

/// The latent norms use the references' fixed 1e-6 when `rms_norm_eps`
/// differs, and reuse the shared eps constant when it does not.
#[test]
fn latent_norms_take_the_fixed_reference_eps() {
    let one_e6 = "constant dense<0x358637BD> : tensor<f32>";
    let count = |c: &Config| emit_decode(c, false).matches(one_e6).count();
    let mut v: Value = serde_json::from_str(DEEPSEEK_V3_TINY).unwrap();
    v["rms_norm_eps"] = json!(1e-5);
    let fixed = tiny(&v.to_string());
    let mut model_eps = fixed.clone();
    model_eps.mla.as_mut().unwrap().fixed_latent_eps = false;
    assert!(
        count(&fixed) > count(&model_eps),
        "the latent norms add 1e-6"
    );
    let at_1e6 = tiny(DEEPSEEK_V3_TINY);
    let mut off = at_1e6.clone();
    off.mla.as_mut().unwrap().fixed_latent_eps = false;
    assert_eq!(
        emit_decode(&at_1e6, false),
        emit_decode(&off, false),
        "an rms_norm_eps of 1e-6 emits the same graph"
    );
}

/// Writes a header-only safetensors file holding `names`.
fn write_checkpoint(dir: &std::path::Path, names: &[String]) {
    let mut header = serde_json::Map::new();
    for (i, name) in names.iter().enumerate() {
        header.insert(
            name.clone(),
            json!({"dtype": "F32", "shape": [1, 4], "data_offsets": [i * 16, i * 16 + 16]}),
        );
    }
    let header = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.resize(bytes.len() + names.len() * 16, 0);
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

/// The checkpoint's tensor names pick the expansion layout; neither layout,
/// a split layer without `unembed_out`, or a mix of layouts is refused.
#[test]
fn kv_layout_is_adopted_from_the_checkpoint() {
    let attn = |li: usize, leaf: &str| format!("model.layers.{li}.self_attn.{leaf}");
    let adopt = |names: &[String]| {
        let dir = tempfile::tempdir().unwrap();
        write_checkpoint(dir.path(), names);
        let mut c = parse(DEEPSEEK_V3_TINY);
        adopt_kv_layout(&mut c, dir.path()).map(|()| c.mla.unwrap().kv_layout)
    };
    let fused: Vec<String> = (0..3).map(|li| attn(li, "kv_b_proj.weight")).collect();
    assert_eq!(adopt(&fused), Ok(KvLayout::Fused));
    let split: Vec<String> = (0..3)
        .flat_map(|li| [attn(li, "embed_q.weight"), attn(li, "unembed_out.weight")])
        .collect();
    assert_eq!(adopt(&split), Ok(KvLayout::Split));
    // The loader also finds the model under `language_model.` (#4309).
    let wrap = |names: &[String]| -> Vec<String> {
        names
            .iter()
            .map(|n| format!("language_model.{n}"))
            .collect()
    };
    assert_eq!(adopt(&wrap(&fused)), Ok(KvLayout::Fused));
    assert_eq!(adopt(&wrap(&split)), Ok(KvLayout::Split));
    let error = adopt(&fused[..2]).expect_err("layer 2 has no expansion");
    assert!(error.contains("MLA layer 2 ships neither"), "{error}");
    let mut lone = split.clone();
    lone.retain(|n| n != &attn(1, "unembed_out.weight"));
    let error = adopt(&lone).expect_err("embed_q without unembed_out");
    assert!(
        error.contains("without its `unembed_out.weight`"),
        "{error}"
    );
    let mixed = [
        fused[0].clone(),
        split[2].clone(),
        split[3].clone(),
        fused[2].clone(),
    ];
    let error = adopt(&mixed).expect_err("mixed layouts");
    assert!(error.contains("mix the fused"), "{error}");
}

/// Kimi-Linear keeps its own split layout and model-eps latent norms.
#[test]
fn kimi_linear_keeps_its_mla_layout() {
    let c = parse(include_str!("../../assets/kimi_linear/config.json"));
    let m = c.mla.expect("MLA");
    assert_eq!(
        (m.q_lora_rank, m.kv_layout, m.fixed_latent_eps),
        (None, KvLayout::Split, false)
    );
}

/// Dimensions whose sums or per-head products wrap are refused while the
/// config is read (issue #4244).
#[test]
fn overflowing_mla_dimensions_are_refused() {
    let lite = super::super::rope_hf_reference::DEEPSEEK_V2_LITE_CONFIG;
    for (key, value) in [
        ("kv_lora_rank", usize::MAX),
        ("kv_lora_rank", 1 << 40),
        ("qk_nope_head_dim", usize::MAX),
        ("qk_rope_head_dim", usize::MAX - 1),
        ("v_head_dim", usize::MAX / 4),
    ] {
        let mut v: Value = serde_json::from_str(lite).unwrap();
        v[key] = json!(value);
        let error = Config::from_json_str(&v.to_string()).expect_err(key);
        assert!(
            error.starts_with("deepseek_v2 MLA") && error.contains(key),
            "{key}: {error}"
        );
    }
}

#[test]
fn mla_validate_refuses_zero_widths() {
    let m = parse_mla(&dims(), "deepseek_v3").unwrap().unwrap();
    m.validate(2).expect("the fixture dims");
    assert!(m.validate(0).unwrap_err().contains("num_attention_heads"));
    let zeroed: [(&str, MlaConfig); 5] = [
        (
            "q_lora_rank",
            MlaConfig {
                q_lora_rank: Some(0),
                ..m
            },
        ),
        (
            "kv_lora_rank",
            MlaConfig {
                kv_lora_rank: 0,
                ..m
            },
        ),
        (
            "qk_nope_head_dim",
            MlaConfig {
                qk_nope_head_dim: 0,
                ..m
            },
        ),
        (
            "qk_rope_head_dim",
            MlaConfig {
                qk_rope_head_dim: 0,
                ..m
            },
        ),
        ("v_head_dim", MlaConfig { v_head_dim: 0, ..m }),
    ];
    for (key, m) in zeroed {
        let error = m.validate(2).unwrap_err();
        assert!(error.contains(key), "{key}: {error}");
    }
}
