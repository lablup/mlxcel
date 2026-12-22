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

//! YaRN and generalized LongRoPE against transformers (#4195).

use super::config::{Config, RopeScaling};
use super::rope::{attention_factor_for, inv_freq, inv_freq_for, rope_tables};
use super::rope_config::{RopeContext, rope_scaling_from_json};
use super::rope_hf_reference as hf;

/// `inv_freq` agrees with transformers' float32 table to float32 rounding.
fn assert_inv_freq_matches(label: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{label}: table length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let rel = ((g - w) / w).abs();
        assert!(
            rel < 1e-6,
            "{label}: inv_freq[{i}] = {g:e}, transformers {w:e} (rel {rel:e})"
        );
    }
}

fn assert_factor_matches(label: &str, got: f64, want: f64) {
    // The factor multiplies the float32 cos/sin tables, so float32 agreement is
    // the contract (a declared value is carried through f32).
    assert!(
        ((got - want) / want).abs() < 1e-7,
        "{label}: attention factor {got}, transformers {want}"
    );
}

fn json(text: &str) -> serde_json::Value {
    serde_json::from_str(text).expect("reference config.json parses")
}

/// OLMo 3.1 32B: YaRN with a declared `attention_factor`, read through the
/// full dense config path.
#[test]
fn olmo31_yarn_matches_transformers() {
    let c = Config::from_json_str(hf::OLMO31_CONFIG).expect("olmo-3.1 config parses");
    let RopeScaling::Yarn {
        factor,
        orig_ctx,
        truncate,
        ..
    } = c.rope
    else {
        panic!("olmo-3.1 must read as YaRN, got {:?}", c.rope);
    };
    assert_eq!((factor, orig_ctx, truncate), (8.0, 8192.0, true));
    assert_eq!(
        c.rope_local_base, None,
        "every OLMo 3 layer shares the YaRN table"
    );
    assert_inv_freq_matches("olmo-3.1", &inv_freq(&c), &hf::OLMO31_INV_FREQ);
    assert_factor_matches(
        "olmo-3.1",
        attention_factor_for(&c.rope, c.context_capacity).expect("YaRN has a factor"),
        hf::OLMO31_ATTENTION_FACTOR,
    );

    // The tables carry the factor: position 1, pair 0 is `af * cos(1)`.
    let (cos, sin) = rope_tables(&c, 2);
    let d = c.rotary_width();
    let af = hf::OLMO31_ATTENTION_FACTOR as f32;
    assert_eq!(cos[0], af, "cos(0) scaled by the attention factor");
    assert_eq!(sin[0], 0.0);
    assert!((cos[d] - af * 1.0f64.cos() as f32).abs() < 1e-6);
    assert!((sin[d] - af * 1.0f64.sin() as f32).abs() < 1e-6);
}

/// DeepSeek-V2-Lite: YaRN over the 64-wide rotary head with `mscale` =
/// `mscale_all_dim`, which transformers resolves to an attention factor of 1.
/// The MLA family is not accepted yet, so the block is read directly.
#[test]
fn deepseek_v2_lite_yarn_matches_transformers() {
    let config = json(hf::DEEPSEEK_V2_LITE_CONFIG);
    let rotary_width = config["qk_rope_head_dim"].as_u64().unwrap() as usize;
    let rope = rope_scaling_from_json(
        config.get("rope_scaling"),
        &RopeContext {
            model_type: Some("deepseek_v2"),
            rotary_width,
            max_position_embeddings: config["max_position_embeddings"]
                .as_u64()
                .map(|n| n as usize),
            original_max_position_embeddings: None,
            phi4mm: false,
        },
    )
    .expect("deepseek-v2-lite rope_scaling parses");
    let theta = config["rope_theta"].as_f64().unwrap();
    assert_inv_freq_matches(
        "deepseek-v2-lite",
        &inv_freq_for(&rope, rotary_width, theta, 256),
        &hf::DEEPSEEK_V2_LITE_INV_FREQ,
    );
    assert_factor_matches(
        "deepseek-v2-lite",
        attention_factor_for(&rope, 256).unwrap(),
        hf::DEEPSEEK_V2_LITE_ATTENTION_FACTOR,
    );
}

/// ministral-3: a transformers 5 `rope_parameters` block (no flat
/// `rope_theta` / `rope_scaling`), lifted by the shared lift the dense reader
/// applies.
#[test]
fn ministral3_rope_parameters_yarn_matches_transformers() {
    let mut text = json(hf::MINISTRAL3_CONFIG)["text_config"].clone();
    assert!(text.get("rope_scaling").is_none() && text.get("rope_theta").is_none());
    mlxcel_core::rope_parameters::lift_rope_parameters(&mut text);
    let head_dim = text["head_dim"].as_u64().unwrap() as usize;
    let rope = rope_scaling_from_json(
        text.get("rope_scaling"),
        &RopeContext {
            model_type: Some("ministral3"),
            rotary_width: head_dim,
            max_position_embeddings: text["max_position_embeddings"].as_u64().map(|n| n as usize),
            original_max_position_embeddings: None,
            phi4mm: false,
        },
    )
    .expect("ministral-3 rope_parameters parses");
    let theta = text["rope_theta"].as_f64().expect("rope_theta lifted");
    assert_inv_freq_matches(
        "ministral-3",
        &inv_freq_for(&rope, head_dim, theta, 256),
        &hf::MINISTRAL3_INV_FREQ,
    );
    assert_factor_matches(
        "ministral-3",
        attention_factor_for(&rope, 256).unwrap(),
        hf::MINISTRAL3_ATTENTION_FACTOR,
    );
}

/// Phi-3.5-mini: the short table up to `original_max_position_embeddings`
/// (4096) and the long one beyond it, chosen by the compiled capacity, with
/// transformers' attention factor on both.
#[test]
fn phi35_longrope_selects_its_table_by_context_capacity() {
    let base = Config::from_json_str(hf::PHI35_CONFIG).expect("phi-3.5-mini config parses");
    assert!(matches!(
        &base.rope,
        RopeScaling::LongRope { short: Some(short), .. } if short.original_max == 4096
    ));
    for (capacity, want, label) in [
        (256, &hf::PHI35_SHORT_INV_FREQ, "short @256"),
        (4096, &hf::PHI35_SHORT_INV_FREQ, "short @4096"),
        (8192, &hf::PHI35_LONG_INV_FREQ, "long @8192"),
    ] {
        let c = base.clone().with_context_capacity(capacity).unwrap();
        assert_inv_freq_matches(label, &inv_freq(&c), want);
        assert_factor_matches(
            label,
            attention_factor_for(&c.rope, c.context_capacity).unwrap(),
            hf::PHI35_SHORT_ATTENTION_FACTOR,
        );
    }
    // The choice reaches the baked tables, so the two regimes emit different
    // graphs (and therefore different artifacts).
    let short = base.clone().with_context_capacity(4096).unwrap();
    let long = base.with_context_capacity(8192).unwrap();
    assert_ne!(rope_tables(&short, 4).0, rope_tables(&long, 4).0);
}

/// A LongRoPE block without `short_factor` rotates with the long table at
/// every capacity, as the MLX path does; Phi4MM keeps its always-long table.
#[test]
fn longrope_without_short_factor_is_always_long() {
    let json = r#"{"model_type":"phi3","hidden_size":8,"intermediate_size":16,
        "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,
        "rms_norm_eps":1e-5,"rope_theta":10000.0,"vocab_size":32,
        "max_position_embeddings":64,"original_max_position_embeddings":16,
        "rope_scaling":{"type":"longrope","long_factor":[1.0,2.0]}}"#;
    let c = Config::from_json_str(json).unwrap();
    let RopeScaling::LongRope { short: None, .. } = &c.rope else {
        panic!("no short table: {:?}", c.rope);
    };
    let at_256 = inv_freq(&c);
    let at_8192 = inv_freq(&c.clone().with_context_capacity(8192).unwrap());
    assert_eq!(at_256, at_8192);
    assert_eq!(at_256, vec![1.0, 1.0 / (2.0 * 10_000.0f64.powf(2.0 / 4.0))]);
}

/// The per-layer-type `rope_parameters` form (transformers 5 OLMo 3) lifts
/// to YaRN on the full layers and a plain local base for the sliding ones.
#[test]
fn olmo3_per_layer_rope_parameters_lift() {
    let json = r#"{"model_type":"olmo3","hidden_size":16,"num_attention_heads":2,
        "num_key_value_heads":1,"intermediate_size":32,"num_hidden_layers":4,
        "rms_norm_eps":1e-6,"vocab_size":10,"sliding_window":8,
        "max_position_embeddings":64,"rope_parameters":{
            "full_attention":{"rope_type":"yarn","rope_theta":500000.0,"factor":8.0,
                "original_max_position_embeddings":8},
            "sliding_attention":{"rope_type":"default","rope_theta":10000.0}}}"#;
    let c = Config::from_json_str(json).expect("per-layer rope_parameters parse");
    assert_eq!(c.rope_theta, 500000.0);
    assert_eq!(c.rope_local_base, Some(10000.0));
    assert!(matches!(c.rope, RopeScaling::Yarn { factor, .. } if factor == 8.0));
}

/// Unknown schemes still fail by name; malformed YaRN / LongRoPE blocks name
/// the field; a scaled table is refused next to M-RoPE sections.
#[test]
fn unsupported_and_malformed_rope_scaling_fail_by_name() {
    let dense = |scaling: &str| {
        format!(
            r#"{{"model_type":"llama","hidden_size":8,"intermediate_size":16,
            "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
            "rms_norm_eps":1e-6,"rope_theta":1e4,"vocab_size":10,
            "max_position_embeddings":64,"rope_scaling":{scaling}}}"#
        )
    };
    let err = Config::from_json_str(&dense(r#"{"rope_type":"ntk_by_parts"}"#)).unwrap_err();
    assert!(err.contains("\"ntk_by_parts\""), "{err}");
    let err = Config::from_json_str(&dense(r#"{"rope_type":"yarn","factor":"8"}"#)).unwrap_err();
    assert!(err.contains("`factor`"), "{err}");
    let err = Config::from_json_str(&dense(r#"{"rope_type":"yarn","factor":-2.0}"#)).unwrap_err();
    assert!(err.contains("`factor`"), "{err}");
    // Finite in f64 but not in f32, where the table is built.
    let err = Config::from_json_str(&dense(r#"{"rope_type":"yarn","factor":1e39}"#)).unwrap_err();
    assert!(err.contains("`factor`"), "{err}");
    let err = Config::from_json_str(&dense(
        r#"{"rope_type":"yarn","factor":2.0,"truncate":"no"}"#,
    ))
    .unwrap_err();
    assert!(err.contains("`truncate`"), "{err}");
    let err = Config::from_json_str(&dense(
        r#"{"rope_type":"longrope","long_factor":[1.0,2.0],"short_factor":[1.0],
            "original_max_position_embeddings":16}"#,
    ))
    .unwrap_err();
    assert!(err.contains("short_factor requires 2"), "{err}");

    // No max_position_embeddings either: nothing to derive a factor from.
    let err = Config::from_json_str(
        r#"{"model_type":"llama","hidden_size":8,"intermediate_size":16,
        "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
        "rms_norm_eps":1e-6,"rope_theta":1e4,"vocab_size":10,
        "rope_scaling":{"rope_type":"yarn"}}"#,
    )
    .unwrap_err();
    assert!(err.contains("yarn"), "{err}");

    let mrope = r#"{"model_type":"qwen2","hidden_size":12,"intermediate_size":16,
        "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
        "head_dim":6,"rms_norm_eps":1e-6,"rope_theta":1e6,"vocab_size":16,
        "max_position_embeddings":64,
        "rope_scaling":{"rope_type":"yarn","factor":2.0,"mrope_section":[1,1,1]}}"#;
    let err = Config::from_json_str(mrope).unwrap_err();
    assert!(err.contains("M-RoPE"), "{err}");
}

/// A YaRN `factor` that the block omits falls back to
/// `max_position_embeddings / original_max_position_embeddings`, as in
/// transformers.
#[test]
fn yarn_factor_defaults_to_the_context_ratio() {
    let rope = rope_scaling_from_json(
        Some(&json(
            r#"{"rope_type":"yarn","original_max_position_embeddings":4096}"#,
        )),
        &RopeContext {
            model_type: Some("llama"),
            rotary_width: 64,
            max_position_embeddings: Some(32768),
            original_max_position_embeddings: None,
            phi4mm: false,
        },
    )
    .unwrap();
    let RopeScaling::Yarn {
        factor,
        attention_factor,
        ..
    } = rope
    else {
        panic!("{rope:?}");
    };
    assert_eq!(factor, 8.0);
    assert_eq!(attention_factor, (0.1 * 8.0f32.ln() + 1.0) as f64);
}

/// `proportional` is a Gemma 4 scheme: other families keep the named refusal
/// rather than applying the partial factor a second time (#4199).
#[test]
fn proportional_rope_is_gemma4_only() {
    let block = serde_json::json!({"rope_type": "proportional", "partial_rotary_factor": 0.25});
    let ctx = |model_type| RopeContext {
        model_type: Some(model_type),
        rotary_width: 128,
        max_position_embeddings: None,
        original_max_position_embeddings: None,
        phi4mm: false,
    };
    for model_type in ["gemma4_text", "gemma4_unified_text"] {
        let rope = rope_scaling_from_json(Some(&block), &ctx(model_type)).expect(model_type);
        assert!(
            matches!(rope, RopeScaling::Proportional { .. }),
            "{model_type}"
        );
    }
    let err = rope_scaling_from_json(Some(&block), &ctx("llama")).expect_err("refused");
    assert!(err.contains("Gemma 4 only"), "{err}");
}
