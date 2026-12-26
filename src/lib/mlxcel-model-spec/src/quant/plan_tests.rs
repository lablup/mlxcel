// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! [`QuantPlan`] parsing and per-tensor resolution (issue #4193). The shapes
//! below are copied from the safetensors headers of the local checkpoints the
//! issue names, so the tests need no checkpoint.

use serde_json::json;

use super::*;

fn plan(config: Value) -> QuantPlan {
    QuantPlan::from_config(&config)
        .expect("parse")
        .expect("quantized")
}

/// olmoe-1b-7b-0924-nvfp4-gs: `{"mode": "nvfp4", "bits": 4, "group_size": 16}`
/// with per-expert global scales on the switch MLP.
fn olmoe_nvfp4() -> QuantPlan {
    plan(json!({"quantization": {
        "group_size": 16, "bits": 4, "mode": "nvfp4",
        "model.layers.0.mlp.switch_mlp.gate_proj":
            {"group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": true},
    }}))
}

/// gpt-oss-20b-mxfp4: mxfp4 experts, affine attention and router overrides.
fn gpt_oss_mxfp4() -> QuantPlan {
    plan(json!({"quantization": {
        "group_size": 32, "bits": 4, "mode": "mxfp4",
        "model.layers.0.self_attn.q_proj": {"bits": 4, "group_size": 64, "mode": "affine"},
        "model.layers.0.self_attn.o_proj": {"bits": 4, "group_size": 64, "mode": "affine"},
        "model.layers.0.mlp.router": {"bits": 8, "group_size": 64},
    }}))
}

/// dots.llm1.inst-mixed-4-6bit: a 4-bit model with 6-bit overrides.
fn dots_mixed() -> QuantPlan {
    plan(json!({"quantization": {
        "group_size": 64, "bits": 4,
        "model.embed_tokens": {"bits": 4, "group_size": 64},
        "model.layers.0.self_attn.q_proj": {"bits": 4, "group_size": 64},
        "model.layers.0.self_attn.v_proj": {"bits": 6, "group_size": 64},
        "model.layers.0.mlp.down_proj": {"bits": 6, "group_size": 64},
        "model.layers.1.mlp.experts.down_proj": {"bits": 6, "group_size": 64},
        "model.layers.0.input_layernorm": false,
    }}))
}

#[test]
fn absent_mode_is_affine_and_overrides_are_read() {
    let plan = dots_mixed();
    assert_eq!(plan.top(), Some(QuantSpec::affine(4, 64)));
    assert_eq!(
        plan.module("model.layers.0.self_attn.v_proj"),
        Some(ModuleQuant::Quantized(QuantSpec::affine(6, 64)))
    );
    assert_eq!(
        plan.module("model.layers.0.input_layernorm"),
        Some(ModuleQuant::Unquantized)
    );
    assert_eq!(plan.declared_modes(), vec![QuantMode::Affine]);
    // An override with no `mode` is affine even under a block-float top level,
    // as mlx-lm hands the dict to `to_quantized`.
    let gpt = gpt_oss_mxfp4();
    assert_eq!(
        gpt.declared_for("model.layers.0.mlp.router"),
        Ok(Some(QuantSpec::affine(8, 64)))
    );
    assert_eq!(
        gpt.declared_modes(),
        vec![QuantMode::Affine, QuantMode::Mxfp4]
    );
}

#[test]
fn dots_six_bit_tensors_resolve_to_six_bits_from_their_header_shapes() {
    let plan = dots_mixed();
    let cases: [(&str, &[usize], &[usize], usize); 5] = [
        (
            "model.layers.0.self_attn.v_proj.weight",
            &[4096, 768],
            &[4096, 64],
            6,
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            &[4096, 2052],
            &[4096, 171],
            6,
        ),
        (
            "model.layers.1.mlp.experts.down_proj.weight",
            &[128, 4096, 264],
            &[128, 4096, 22],
            6,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            &[4096, 512],
            &[4096, 64],
            4,
        ),
        (
            "model.embed_tokens.weight",
            &[152064, 512],
            &[152064, 64],
            4,
        ),
    ];
    for (name, weight, scales, bits) in cases {
        let spec = plan
            .for_tensor(name, weight, scales, "BF16", true)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(spec, QuantSpec::affine(bits, 64), "{name}");
    }
    // A module marked `false` must not be read as packed.
    let err = plan
        .for_tensor(
            "model.layers.0.input_layernorm.weight",
            &[16, 4],
            &[16, 1],
            "BF16",
            true,
        )
        .expect_err("unquantized module");
    assert!(err.contains("unquantized"), "{err}");
}

#[test]
fn nvfp4_planes_resolve_with_their_global_scale_flag() {
    let plan = olmoe_nvfp4();
    let attn = plan
        .for_tensor(
            "model.layers.0.self_attn.q_proj.weight",
            &[2048, 256],
            &[2048, 128],
            "U8",
            false,
        )
        .unwrap();
    assert_eq!(
        attn,
        QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            global_scale: false
        }
    );
    let expert = plan
        .for_tensor(
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            &[64, 1024, 256],
            &[64, 1024, 128],
            "U8",
            false,
        )
        .unwrap();
    assert!(expert.global_scale);
    assert_eq!(expert.mode, QuantMode::Nvfp4);
}

#[test]
fn stacked_block_float_headers_override_only_the_opted_in_expert_scale_convention() {
    let mut plan = QuantPlan::uniform(QuantSpec::affine(4, 64));
    let resolve = |plan: &QuantPlan, name: &str, words, groups| {
        plan.for_tensor(name, &[8, 64, words], &[8, 64, groups], "U8", false)
            .unwrap()
    };
    let gate = "model.layers.0.mlp.experts.gate_up_proj.weight";
    assert!(!resolve(&plan, gate, 8, 4).global_scale);
    plan.use_header_block_float_experts();
    assert_eq!(
        resolve(&plan, gate, 8, 4),
        QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            global_scale: true
        }
    );
    for name in [
        "model.layers.0.mlp.experts.down_proj.weight",
        "model.layers.1.mlp.experts.gate_up_proj.weight",
    ] {
        assert_eq!(
            resolve(&plan, name, 16, 2),
            QuantSpec {
                mode: QuantMode::Mxfp8,
                bits: 8,
                group_size: 32,
                global_scale: false
            }
        );
    }
    assert!(
        !plan
            .for_tensor("dense.weight", &[64, 8], &[64, 4], "U8", false)
            .unwrap()
            .global_scale
    );
}

#[test]
fn gpt_oss_mixes_mxfp4_experts_with_affine_overrides() {
    let plan = gpt_oss_mxfp4();
    let expert = plan
        .for_tensor(
            "model.layers.0.mlp.experts.down_proj.weight",
            &[32, 2880, 360],
            &[32, 2880, 90],
            "U8",
            false,
        )
        .unwrap();
    assert_eq!(
        (expert.mode, expert.bits, expert.group_size),
        (QuantMode::Mxfp4, 4, 32)
    );
    let q = plan
        .for_tensor(
            "model.layers.0.self_attn.q_proj.weight",
            &[4096, 360],
            &[4096, 45],
            "BF16",
            true,
        )
        .unwrap();
    assert_eq!(q, QuantSpec::affine(4, 64));
    let router = plan
        .for_tensor(
            "model.layers.0.mlp.router.weight",
            &[32, 720],
            &[32, 45],
            "BF16",
            true,
        )
        .unwrap();
    assert_eq!(router, QuantSpec::affine(8, 64));
}

#[test]
fn inconsistent_planes_fail_closed_with_the_tensor_name() {
    let plan = olmoe_nvfp4();
    let name = "model.layers.0.self_attn.q_proj.weight";
    // Block-float scales with biases.
    let err = plan
        .for_tensor(name, &[2048, 256], &[2048, 128], "U8", true)
        .unwrap_err();
    assert!(err.contains("q_proj") && err.contains("biases"), "{err}");
    // A uint8 plane whose ratio is no block-float mode.
    let err = plan
        .for_tensor(name, &[2048, 384], &[2048, 128], "U8", false)
        .unwrap_err();
    assert!(err.contains("block-float"), "{err}");
    // Floating scales without biases.
    assert!(
        plan.for_tensor(name, &[2048, 256], &[2048, 32], "F16", false)
            .is_err()
    );
    // Mismatched leading dims.
    assert!(
        plan.for_tensor(name, &[2048, 256], &[1024, 128], "U8", false)
            .is_err()
    );
    // A scale dtype no layout uses.
    assert!(
        plan.for_tensor(name, &[2048, 256], &[2048, 128], "I32", true)
            .is_err()
    );
}

#[test]
fn hugging_face_quant_methods_are_recorded_and_refused_per_tensor() {
    for (method, config) in [
        (
            "modelopt",
            json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}),
        ),
        (
            "fp8",
            json!({"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}}),
        ),
        (
            "fp8",
            json!({"text_config": {"quantization_config": {"quant_method": "fp8"}}}),
        ),
    ] {
        let plan = plan(config);
        assert_eq!(plan.external_method(), Some(method));
        assert_eq!(plan.top(), None);
        let err = plan
            .for_tensor(
                "model.layers.0.mlp.down_proj.weight",
                &[8, 4],
                &[8, 1],
                "F16",
                true,
            )
            .unwrap_err();
        assert!(err.contains(method), "{err}");
    }
}

#[test]
fn mlx_blocks_are_found_in_text_config_and_quantization_config() {
    // Text backbone first, like the MLX loaders.
    let p = plan(json!({
        "quantization": {"bits": 8, "group_size": 32},
        "text_config": {"quantization": {"bits": 4, "group_size": 64}},
    }));
    assert_eq!(p.top(), Some(QuantSpec::affine(4, 64)));
    // mlx-lm's copy in quantization_config stands in for a missing block.
    let p = plan(json!({"quantization_config": {"bits": 4, "group_size": 32, "mode": "mxfp4"}}));
    assert_eq!(p.top().map(|s| s.mode), Some(QuantMode::Mxfp4));
    assert_eq!(p.external_method(), None);
    // Unquantized.
    assert_eq!(QuantPlan::from_config(&json!({"hidden_size": 8})), Ok(None));
    assert_eq!(
        QuantPlan::from_config(&json!({"quantization": null})),
        Ok(None)
    );
}

#[test]
fn invalid_declarations_are_refused_at_parse_time() {
    for block in [
        json!({"bits": 4, "group_size": 64, "mode": "optiq"}),
        json!({"bits": 4, "group_size": 64, "mode": "NVFP4"}),
        json!({"bits": 4, "group_size": 64, "mode": 4}),
        json!({"bits": 4}),
        json!({"bits": -4, "group_size": 64}),
        json!({"bits": 4, "group_size": 64, "model.layers.0.q_proj": {"mode": "int4"}}),
        json!(7),
    ] {
        assert!(
            QuantPlan::from_config(&json!({"quantization": block})).is_err(),
            "{block} must be refused"
        );
    }
    let err = QuantPlan::from_config(&json!({"quantization": {"bits": 4}})).unwrap_err();
    assert!(err.contains("group_size"), "{err}");
}
