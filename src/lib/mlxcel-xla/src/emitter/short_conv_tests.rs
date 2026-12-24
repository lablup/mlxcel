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

//! Config, state-ABI, weight-order and checkpoint tests for the LFM2,
//! LFM2-MoE and GraniteMoeHybrid hybrids (issue #4200).

use super::config::{Config, MixerKind, MoeScoring, WeightScheme};
use super::model::{emit_decode, emit_decode_ragged, emit_prefill};
use super::recurrent_tests::write_safetensors;
use super::ssm_short_conv::{MAX_SHORT_CONV_KERNEL, ShortConvConfig};
use crate::weights::{QuantPart, WeightSpec, weight_specs_q};

const LFM2: &str = include_str!("../../assets/lfm2-tiny/config.json");
const LFM2_MOE: &str = include_str!("../../assets/lfm2-moe-tiny/config.json");
const GRANITE: &str = include_str!("../../assets/granitemoehybrid-tiny/config.json");

fn parse(json: &str) -> Config {
    Config::from_json_str(json).expect("fixture config parses")
}

fn edit(json: &str, f: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>)) -> String {
    let mut v: serde_json::Value = serde_json::from_str(json).expect("fixture json");
    f(v.as_object_mut().expect("object"));
    v.to_string()
}

/// The number of weight args (`params[...]`) of a graph's `@main`.
fn weight_arg_count(graph: &str) -> usize {
    graph
        .lines()
        .find(|line| line.contains("func.func public @main"))
        .expect("graph has a main")
        .matches("loc(\"params[")
        .count()
}

#[test]
fn lfm2_reads_its_layer_pattern_ffn_width_and_conv_state() {
    let c = parse(LFM2);
    assert_eq!(c.weight_scheme, WeightScheme::Lfm2);
    assert_eq!(
        c.layer_mixers,
        [
            MixerKind::ShortConv,
            MixerKind::Attention,
            MixerKind::ShortConv
        ]
    );
    // block_ff_dim 48, auto-adjusted: 2 * 48 / 3 = 32, a multiple of 8.
    assert_eq!(c.inter, 32);
    assert!(c.tie_word_embeddings);
    let sc = c.short_conv.expect("short conv");
    assert_eq!((sc.kernel, sc.channels, sc.bias), (3, 16, false));
    let states = c.state_tensors();
    assert_eq!(states.len(), 1);
    assert_eq!(states[0].name, "short_conv");
    assert_eq!(states[0].dims, [2, 2, 16]);
    assert!(!c.supports_packed_quant());
}

#[test]
fn lfm2_reads_layer_types_like_full_attn_idxs() {
    let by_types = edit(LFM2, |o| {
        o.remove("full_attn_idxs");
        o.insert(
            "layer_types".into(),
            serde_json::json!(["conv", "full_attention", "conv"]),
        );
    });
    assert_eq!(parse(&by_types).layer_mixers, parse(LFM2).layer_mixers);
}

#[test]
fn lfm2_moe_routes_with_a_selection_only_expert_bias() {
    let c = parse(LFM2_MOE);
    assert_eq!(c.weight_scheme, WeightScheme::Lfm2Moe);
    let moe = c.moe.as_ref().expect("moe");
    assert_eq!((moe.n_experts, moe.top_k, moe.intermediate), (4, 2, 8));
    assert_eq!(moe.first_k_dense, 1);
    assert_eq!(moe.weight_prefix, "feed_forward");
    assert!(matches!(
        moe.scoring,
        MoeScoring::Sigmoid {
            correction_bias: true,
            norm_topk_prob: true,
            ..
        }
    ));
    assert!(!c.is_moe_layer(0) && c.is_moe_layer(1) && c.is_moe_layer(3));
    let names: Vec<String> = weight_specs_q(&c, false)
        .iter()
        .map(|s| s.tensor_name().to_string())
        .collect();
    for want in [
        "model.layers.0.feed_forward.gate_proj.weight",
        "model.layers.1.feed_forward.gate.weight",
        "model.layers.1.feed_forward.expert_bias",
        "model.layers.1.feed_forward.switch_mlp.gate_proj.weight",
        "model.layers.2.conv.conv.weight",
    ] {
        assert!(names.iter().any(|n| n == want), "missing {want}");
    }
}

#[test]
fn granite_hybrid_reads_mamba_nope_and_the_multipliers() {
    let c = parse(GRANITE);
    assert_eq!(c.weight_scheme, WeightScheme::GraniteMoeHybrid);
    assert_eq!(
        c.layer_mixers,
        [MixerKind::Mamba2, MixerKind::Attention, MixerKind::Mamba2]
    );
    assert_eq!(c.use_rope_layers.as_deref(), Some(&[false; 3][..]));
    assert_eq!(c.residual_multiplier, Some(0.25));
    assert_eq!(c.attention_multiplier, Some(0.25));
    assert_eq!(c.logit_div, Some(3.0));
    let ssm = c.ssm.as_ref().expect("ssm");
    assert_eq!((ssm.n_heads, ssm.head_dim, ssm.state_size), (4, 8, 8));
    assert_eq!(ssm.conv_dim, 32 + 2 * 8);
    assert_eq!(ssm.norm_group_size, 32);
    assert_eq!(ssm.time_step_limit, (0.0, f32::INFINITY));
    let moe = c.moe.as_ref().expect("moe");
    assert_eq!(moe.shared.expect("shared").intermediate, 12);
    assert!(matches!(moe.scoring, MoeScoring::Softmax));
}

#[test]
fn dense_granite_hybrid_runs_the_shared_mlp_width() {
    let dense = edit(GRANITE, |o| {
        o.insert("num_local_experts".into(), 0.into());
        o.insert("position_embedding_type".into(), "rope".into());
    });
    let c = parse(&dense);
    assert!(c.moe.is_none());
    assert_eq!(c.inter, 12);
    assert!(c.use_rope_layers.is_none());
    let names: Vec<String> = weight_specs_q(&c, false)
        .iter()
        .map(|s| s.tensor_name().to_string())
        .collect();
    for want in [
        "model.layers.0.mamba.in_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
        "model.layers.1.post_attention_layernorm.weight",
    ] {
        assert!(names.iter().any(|n| n == want), "missing {want}");
    }
}

#[test]
fn granite_hybrid_splits_the_fused_shared_mlp_by_rows() {
    let c = parse(GRANITE);
    let fused = "model.layers.0.shared_mlp.input_linear.weight";
    let bands: Vec<(usize, usize)> = weight_specs_q(&c, false)
        .into_iter()
        .filter_map(|spec| match spec {
            WeightSpec::StoredRows { name, start, end } if name == fused => Some((start, end)),
            _ => None,
        })
        .collect();
    assert_eq!(bands, [(0, 12), (12, 24)]);
    // A packed bank uploads the same bands of each raw affine part.
    let mut packed = c.clone();
    packed.quantization = Some(super::config::QuantConfig::affine(4, 8));
    packed.packed_experts = true;
    let raw: Vec<(QuantPart, usize, usize)> = weight_specs_q(&packed, true)
        .into_iter()
        .filter_map(|spec| match spec {
            WeightSpec::QuantRawRows {
                name,
                part,
                start,
                end,
            } if name.starts_with("model.layers.0.shared_mlp.input_linear.") => {
                Some((part, start, end))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        raw,
        [
            (QuantPart::Packed, 0, 12),
            (QuantPart::Scales, 0, 12),
            (QuantPart::Biases, 0, 12),
            (QuantPart::Packed, 12, 24),
            (QuantPart::Scales, 12, 24),
            (QuantPart::Biases, 12, 24),
        ]
    );
}

/// The loader's list and the emitter's weight args stay one-to-one for every
/// graph of every family.
#[test]
fn weight_specs_match_the_emitted_weight_args() {
    for json in [LFM2, LFM2_MOE, GRANITE] {
        let c = parse(json).with_context_capacity(16).expect("capacity");
        let specs = weight_specs_q(&c, false).len();
        assert_eq!(specs, weight_arg_count(&emit_prefill(&c, false)), "{json}");
        assert_eq!(specs, weight_arg_count(&emit_decode(&c, true)), "{json}");
        assert_eq!(
            specs,
            weight_arg_count(&emit_decode_ragged(&c, 2, false).expect("ragged decode")),
            "{json}"
        );
    }
}

/// The conv tail is the only threaded state: a prefill returns it, a decode
/// keeps it in a global seeded by `@state_import`.
#[test]
fn lfm2_threads_one_conv_tail_through_prefill_and_decode() {
    let c = parse(LFM2).with_context_capacity(16).expect("capacity");
    let prefill = emit_prefill(&c, false);
    assert!(
        prefill.contains("tensor<2x2x16xf32>"),
        "prefill carries the tail"
    );
    let decode = emit_decode(&c, true);
    assert!(decode.contains("@state_import"), "decode seeds its state");
    assert!(decode.contains("util.global"), "decode keeps its state");
}

fn lfm2_shapes(kernel_dims: [usize; 3]) -> Vec<(String, Vec<usize>)> {
    let mut shapes = vec![
        ("model.embed_tokens.weight".to_string(), vec![12, 16]),
        ("model.embedding_norm.weight".to_string(), vec![16]),
    ];
    for li in [0, 2] {
        let p = format!("model.layers.{li}.conv.");
        shapes.push((format!("{p}in_proj.weight"), vec![48, 16]));
        shapes.push((format!("{p}out_proj.weight"), vec![16, 16]));
        shapes.push((format!("{p}conv.weight"), kernel_dims.to_vec()));
    }
    shapes
}

#[test]
fn lfm2_checkpoint_bounds_the_conv_state_by_the_stored_kernel() {
    let c = parse(LFM2);
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("model.safetensors");
    for layout in [[16, 3, 1], [16, 1, 3]] {
        write_safetensors(&path, &lfm2_shapes(layout));
        c.validate_recurrent_checkpoint(dir.path())
            .expect("either depthwise layout");
    }
    // A config kernel the checkpoint does not store would size the state
    // from config.json alone.
    let mut big = c.clone();
    big.short_conv.as_mut().expect("short conv").kernel = 1 << 20;
    let error = big
        .validate_recurrent_checkpoint(dir.path())
        .expect_err("an unbacked kernel");
    assert!(error.contains("conv_L_cache"), "{error}");
    // A bias the config disables is refused rather than ignored.
    let mut shapes = lfm2_shapes([16, 3, 1]);
    shapes.push(("model.layers.0.conv.conv.bias".into(), vec![16]));
    write_safetensors(&path, &shapes);
    let error = c
        .validate_recurrent_checkpoint(dir.path())
        .expect_err("an unexpected bias");
    assert!(error.contains("conv_bias"), "{error}");
}

/// An OptiQ export stores a few layers' conv projections at 8 bits under a
/// 4-bit default (issue #4298); each is checked at its module's own width.
#[test]
fn lfm2_checks_a_mixed_width_conv_projection_at_its_declared_width() {
    let module = "model.layers.0.conv.in_proj";
    let mut shapes = lfm2_shapes([16, 3, 1]);
    for (name, shape) in &mut shapes {
        if name == &format!("{module}.weight") {
            *shape = vec![48, 4];
        }
    }
    shapes.push((format!("{module}.scales"), vec![48, 1]));
    shapes.push((format!("{module}.biases"), vec![48, 1]));
    let dir = tempfile::tempdir().expect("tempdir");
    write_safetensors(&dir.path().join("model.safetensors"), &shapes);
    let quantized = |declared: bool| {
        parse(&edit(LFM2, |o| {
            let mut q = serde_json::json!({"bits": 4, "group_size": 16});
            if declared {
                q[module] = serde_json::json!({"bits": 8, "group_size": 16});
            }
            o.insert("quantization".into(), q);
        }))
    };
    quantized(true)
        .validate_recurrent_checkpoint(dir.path())
        .expect("the declared width is honored");
    let error = quantized(false)
        .validate_recurrent_checkpoint(dir.path())
        .expect_err("an 8-bit projection read at the 4-bit default");
    assert!(error.contains(module), "{error}");
}

#[test]
fn unsupported_variants_are_refused_with_a_reason() {
    let scaled = edit(LFM2, |o| {
        o.insert("rope_scaling".into(), serde_json::json!({"type": "yarn"}));
    });
    let error = Config::from_json_str(&scaled).expect_err("lfm2 rope scaling");
    assert!(error.contains("rope_scaling"), "{error}");
    let layernorm = edit(GRANITE, |o| {
        o.insert("normalization_function".into(), "layernorm".into());
    });
    let error = Config::from_json_str(&layernorm).expect_err("granite layernorm");
    assert!(error.contains("normalization_function"), "{error}");
    let mismatched = edit(GRANITE, |o| {
        o.insert("num_hidden_layers".into(), 4.into());
    });
    let error = Config::from_json_str(&mismatched).expect_err("granite layer count");
    assert!(error.contains("layer_types"), "{error}");
}

/// The conv dimensions are bounded and their widths checked (issue #4244).
#[test]
fn short_conv_dimensions_are_bounded() {
    let sc = |kernel: usize, channels: usize| ShortConvConfig {
        kernel,
        channels,
        bias: false,
    };
    sc(3, 2048).validate().expect("LFM2");
    sc(MAX_SHORT_CONV_KERNEL, 2048)
        .validate()
        .expect("at the bound");
    let error = sc(1 << 20, 2048).validate().unwrap_err();
    assert!(error.contains("conv_L_cache = 1048576"), "{error}");
    let error = sc(3, usize::MAX / 2).validate().unwrap_err();
    assert!(error.contains("overflows"), "{error}");
    // 3 * channels fits here, the 63-row carried state does not.
    let error = sc(64, usize::MAX / 8).validate().unwrap_err();
    assert!(error.contains("overflows"), "{error}");
    let error = Config::from_json_str(&edit(LFM2, |o| {
        o.insert("conv_L_cache".into(), (1 << 20).into());
    }))
    .unwrap_err();
    assert!(error.contains("conv_L_cache"), "{error}");
}

/// The tensors of the tiny Granite hybrid: two Mamba2 layers around a NoPE
/// attention layer, each ending in a dense FFN (`experts == 0`) or the expert
/// bank plus the fused `shared_mlp`.
fn granite_shapes(experts: usize) -> Vec<(String, Vec<usize>)> {
    let mut shapes: Vec<(String, Vec<usize>)> = vec![
        ("model.embed_tokens.weight".into(), vec![12, 16]),
        ("model.norm.weight".into(), vec![16]),
    ];
    for li in 0..3 {
        let p = format!("model.layers.{li}.");
        let mut push = |name: &str, shape: &[usize]| {
            shapes.push((format!("{p}{name}"), shape.to_vec()));
        };
        push("input_layernorm.weight", &[16]);
        push("post_attention_layernorm.weight", &[16]);
        if li == 1 {
            push("self_attn.q_proj.weight", &[16, 16]);
            push("self_attn.k_proj.weight", &[8, 16]);
            push("self_attn.v_proj.weight", &[8, 16]);
            push("self_attn.o_proj.weight", &[16, 16]);
        } else {
            push("mamba.in_proj.weight", &[84, 16]);
            push("mamba.out_proj.weight", &[16, 32]);
            push("mamba.conv1d.weight", &[48, 4, 1]);
            push("mamba.conv1d.bias", &[48]);
            for name in ["dt_bias", "A_log", "D"] {
                push(&format!("mamba.{name}"), &[4]);
            }
            push("mamba.norm.weight", &[32]);
        }
        if experts == 0 {
            push("mlp.gate_proj.weight", &[12, 16]);
            push("mlp.up_proj.weight", &[12, 16]);
            push("mlp.down_proj.weight", &[16, 12]);
        } else {
            push("block_sparse_moe.router.layer.weight", &[experts, 16]);
            for name in ["gate_proj", "up_proj"] {
                let name = format!("block_sparse_moe.switch_mlp.{name}.weight");
                push(&name, &[experts, 8, 16]);
            }
            push(
                "block_sparse_moe.switch_mlp.down_proj.weight",
                &[experts, 16, 8],
            );
            push("shared_mlp.input_linear.weight", &[24, 16]);
            push("shared_mlp.output_linear.weight", &[16, 12]);
        }
    }
    shapes
}

#[test]
fn granite_hybrid_checkpoint_is_checked_in_both_ffn_modes() {
    let dense = edit(GRANITE, |o| {
        o.insert("num_local_experts".into(), 0.into());
    });
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("model.safetensors");
    for (json, experts, required) in [
        (
            GRANITE,
            4,
            [
                "model.layers.0.mamba.in_proj.weight",
                "model.layers.1.block_sparse_moe.router.layer.weight",
                "model.layers.2.shared_mlp.input_linear.weight",
            ],
        ),
        (
            dense.as_str(),
            0,
            [
                "model.layers.0.mlp.gate_proj.weight",
                "model.layers.1.mlp.down_proj.weight",
                "model.layers.2.post_attention_layernorm.weight",
            ],
        ),
    ] {
        let c = parse(json);
        write_safetensors(&path, &granite_shapes(experts));
        c.validate_recurrent_checkpoint(dir.path())
            .expect("the fixture layout validates");
        for missing in required {
            let shapes: Vec<_> = granite_shapes(experts)
                .into_iter()
                .filter(|(name, _)| name != missing)
                .collect();
            write_safetensors(&path, &shapes);
            let error = c
                .validate_recurrent_checkpoint(dir.path())
                .expect_err(missing);
            assert!(error.contains(missing), "{missing}: {error}");
        }
    }
    // The fused shared MLP holds both halves, so one half's rows are refused.
    let fused = "model.layers.0.shared_mlp.input_linear.weight";
    let mut shapes = granite_shapes(4);
    for (name, shape) in &mut shapes {
        if name == fused {
            *shape = vec![12, 16];
        }
    }
    write_safetensors(&path, &shapes);
    let error = parse(GRANITE)
        .validate_recurrent_checkpoint(dir.path())
        .expect_err("a half-width fused shared MLP");
    assert!(error.contains("[24, 16]"), "{error}");
}

/// A mixed-bit export packs the router at 8 bits under a 4-bit default; it is
/// checked at its module's own width.
#[test]
fn granite_hybrid_checks_a_mixed_bit_router_at_its_declared_width() {
    let router = "model.layers.0.block_sparse_moe.router.layer";
    let mut shapes = granite_shapes(4);
    for (name, shape) in &mut shapes {
        if name == &format!("{router}.weight") {
            *shape = vec![4, 4];
        }
    }
    shapes.push((format!("{router}.scales"), vec![4, 1]));
    shapes.push((format!("{router}.biases"), vec![4, 1]));
    let dir = tempfile::tempdir().expect("tempdir");
    write_safetensors(&dir.path().join("model.safetensors"), &shapes);
    let quantized = |router_override: bool| {
        parse(&edit(GRANITE, |o| {
            let mut q = serde_json::json!({"bits": 4, "group_size": 16});
            if router_override {
                q[router] = serde_json::json!({"bits": 8, "group_size": 16});
            }
            o.insert("quantization".into(), q);
        }))
    };
    quantized(true)
        .validate_recurrent_checkpoint(dir.path())
        .expect("the router override is honored");
    let error = quantized(false)
        .validate_recurrent_checkpoint(dir.path())
        .expect_err("an 8-bit router read at the 4-bit default");
    assert!(error.contains(router), "{error}");
}

/// LFM2-MoE renormalizes with its reference's `1e-6` (transformers
/// `Lfm2MoeSparseMoeBlock`, mlx-lm `lfm2_moe.py`), not the `1e-20` of the
/// DeepSeek-V3 router (issue #4245), and the constant reaches the graph.
#[test]
fn lfm2_moe_renormalizes_with_its_own_eps() {
    let c = parse(LFM2_MOE);
    let mut deepseek = c.clone();
    let MoeScoring::Sigmoid { norm_eps, .. } = &mut deepseek.moe.as_mut().expect("moe").scoring
    else {
        panic!("sigmoid router");
    };
    assert_eq!(*norm_eps, 1e-6);
    *norm_eps = 1e-20;
    let decode = |c: &Config| emit_decode(c, true);
    let (own, other) = (decode(&c), decode(&deepseek));
    let changed: Vec<(&str, &str)> = own
        .lines()
        .zip(other.lines())
        .filter(|(a, b)| a != b)
        .collect();
    assert_eq!(own.lines().count(), other.lines().count());
    assert!(!changed.is_empty());
    for (a, _) in changed {
        assert!(a.contains("stablehlo.constant"), "{a}");
    }
}
