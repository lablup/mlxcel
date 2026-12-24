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

//! Gemma 4 text decoder config (#4199): the wrapper unwrap, the per-layer
//! table read from the shared layout, the block extras, the layouts the
//! emitter still refuses by name, and the E2B / E4B KV sharing, per-layer
//! input embeddings and per-layer MLP width (#4234).

use serde_json::{Value, json};

use crate::emitter::config::{Config, ExpertAct, MoeScoring, NormStyle, QkNorm, RopeScaling};
use crate::emitter::layer_attn::{AttnKind, RopeTableId};
use crate::emitter::ple::PerLayerInput;
use crate::emitter::rope::{inv_freq, rope_tables, rope_tables_local};
use crate::emitter::{
    emit_decode, emit_decode_batched, emit_decode_ragged, emit_prefill, emit_prefill_embeddings,
};
use crate::weights::weight_specs;

const TINY: &str = include_str!("../../assets/gemma4/config.json");
const E2B_TINY: &str = include_str!("../../assets/gemma4-e2b-tiny/config.json");

/// The released 31B text config, trimmed to the keys the reader uses.
fn gemma4_31b() -> Value {
    let layer_types: Vec<&str> = (0..60)
        .map(|li| {
            if li % 6 == 5 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    json!({
        "model_type": "gemma4",
        "eos_token_id": [1, 106, 50],
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_text",
            "attention_k_eq_v": true,
            "enable_moe_block": false,
            "final_logit_softcapping": 30.0,
            "global_head_dim": 512,
            "head_dim": 256,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": 5376,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 21504,
            "layer_types": layer_types,
            "num_attention_heads": 32,
            "num_global_key_value_heads": 4,
            "num_hidden_layers": 60,
            "num_key_value_heads": 16,
            "num_kv_shared_layers": 0,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "sliding_window": 1024,
            "tie_word_embeddings": true,
            "use_double_wide_mlp": false,
            "vocab_size": 262144
        }
    })
}

fn parse(config: &Value) -> Config {
    Config::from_json_str(&config.to_string()).unwrap_or_else(|e| panic!("config parses: {e}"))
}

fn refusal(config: &Value) -> String {
    Config::from_json_str(&config.to_string()).expect_err("the config is refused")
}

#[test]
fn gemma4_31b_reads_the_per_layer_table() {
    let c = parse(&gemma4_31b());
    assert_eq!((c.hidden, c.n_layers, c.n_q), (5376, 60, 32));
    let table = c.layer_attn_table.as_ref().expect("stored table");
    assert_eq!(table.len(), 60);
    for (li, row) in table.iter().enumerate() {
        if li % 6 == 5 {
            assert_eq!(row.kind, AttnKind::Full, "layer {li}");
            assert_eq!((row.head_dim, row.n_kv), (512, 4), "layer {li}");
            assert!(row.k_eq_v && row.window.is_none(), "layer {li}");
            assert_eq!(row.rope, Some(RopeTableId::Global));
            // The proportional table spans the whole head.
            assert_eq!(row.rotary_width, 512);
        } else {
            assert_eq!(row.kind, AttnKind::Sliding, "layer {li}");
            assert_eq!((row.head_dim, row.n_kv), (256, 16), "layer {li}");
            assert!(!row.k_eq_v, "layer {li}");
            assert_eq!(row.window, Some(1024));
            assert_eq!(row.rope, Some(RopeTableId::Local));
            assert_eq!(row.rotary_width, 256);
        }
        assert_eq!(row.kv_source, None);
    }
    // Sliding rows are 16 * 256 wide, full rows 4 * 512: the cache row is 4096.
    assert_eq!((c.cache_heads(), c.cache_dim()), (1, 4096));
    assert_eq!(c.sliding_window, Some(1024));
}

#[test]
fn gemma4_block_extras_are_set() {
    let c = parse(&gemma4_31b());
    assert_eq!(c.norm_style, NormStyle::GemmaFf);
    assert!(!c.norm_one_plus, "Gemma 4 norms use the weight as stored");
    assert_eq!(
        c.qk_norm,
        Some(QkNorm {
            per_head: true,
            one_plus: false,
            weightless: false,
            rope_layers_only: false,
        })
    );
    assert!(c.embed_scale && c.mlp_geglu && c.tie_word_embeddings);
    assert!(c.value_norm && c.layer_scalar);
    assert_eq!(c.scale(), 1.0);
    assert_eq!(c.final_logit_softcap, Some(30.0));
    assert_eq!(c.rope_theta, 1_000_000.0);
    assert_eq!(c.rope_local_base, Some(10_000.0));
    assert_eq!(
        c.rope,
        RopeScaling::Proportional {
            partial_rotary_factor: 0.25
        }
    );
}

/// The 12B checkpoint wraps the same decoder as `gemma4_unified`.
#[test]
fn gemma4_unified_wrapper_reads_the_same_decoder() {
    let mut config = gemma4_31b();
    config["model_type"] = json!("gemma4_unified");
    config["text_config"]["model_type"] = json!("gemma4_unified_text");
    config["text_config"]["num_global_key_value_heads"] = json!(1);
    let c = parse(&config);
    let table = c.layer_attn_table.as_ref().expect("stored table");
    assert_eq!((table[5].head_dim, table[5].n_kv), (512, 1));
    assert_eq!(c.cache_dim(), 4096);
}

/// The root quantization block of an MLX conversion reaches the text config.
#[test]
fn wrapper_quantization_reaches_the_decoder() {
    let mut config = gemma4_31b();
    config["quantization"] = json!({"group_size": 64, "bits": 4, "mode": "affine"});
    let c = parse(&config);
    assert!(c.quantization.is_some(), "root quantization is read");
    assert!(
        c.supports_packed_quant(),
        "a K=V layer reads its packed key projection as the value"
    );
}

/// Proportional RoPE: the first `floor(factor * d / 2)` pairs rotate at
/// `theta^-(2i / d)`, the exponent normalized by the whole head, and the
/// rest pass through (`cos = 1`, `sin = 0`).
#[test]
fn proportional_rope_rotates_the_leading_pairs_only() {
    let c = parse(&gemma4_31b());
    let inv = inv_freq(&c);
    assert_eq!(inv.len(), 256);
    for (i, value) in inv.iter().enumerate() {
        let want = if i < 64 {
            1.0 / 1_000_000f64.powf(2.0 * i as f64 / 512.0)
        } else {
            0.0
        };
        assert!((value - want).abs() <= want * 1e-12, "inv_freq[{i}]");
    }
    let (cos, sin) = rope_tables(&c, 4);
    assert_eq!(cos.len(), 4 * 512);
    let row = 3 * 512;
    for half in [0, 256] {
        // Rotated pair 1 at position 3, in both halves of the half-split row.
        let angle = (3.0 * inv[1]) as f32;
        assert!((cos[row + half + 1] - angle.cos()).abs() < 1e-6);
        assert!((sin[row + half + 1] - angle.sin()).abs() < 1e-6);
        for i in 64..256 {
            assert_eq!(cos[row + half + i], 1.0);
            assert_eq!(sin[row + half + i], 0.0);
        }
    }
    // Sliding layers rotate their whole 256-wide head with the plain table.
    let (local_cos, _) = rope_tables_local(&c, 4, 10_000.0);
    assert_eq!(local_cos.len(), 4 * 256);
}

#[test]
fn layouts_not_served_yet_are_refused_by_name() {
    let mut moe = gemma4_31b();
    moe["text_config"]["enable_moe_block"] = json!(true);
    let err = refusal(&moe);
    assert!(
        err.contains("enable_moe_block") && err.contains("num_experts"),
        "{err}"
    );

    let mut activation = gemma4_31b();
    activation["text_config"]["hidden_activation"] = json!("relu");
    assert!(refusal(&activation).contains("hidden_activation"));

    let mut sliding_rope = gemma4_31b();
    sliding_rope["text_config"]["rope_parameters"]["sliding_attention"]["rope_type"] =
        json!("proportional");
    let err = refusal(&sliding_rope);
    assert!(err.contains("sliding_attention.rope_type"), "{err}");

    let mut geometry = gemma4_31b();
    geometry["text_config"]["layer_types"] = json!(["sliding_attention"]);
    let err = refusal(&geometry);
    assert!(
        err.contains("`layer_types` has 1 entries for `num_hidden_layers = 60`"),
        "{err}"
    );
}

/// Every shared-core graph of the tiny fixture carries the Gemma 4 block:
/// one layer scalar per layer, no `v_proj` on the K=V layers, the tanh GELU,
/// and a cache whose rows hold the widest layer.
#[test]
fn every_graph_kind_carries_the_block() {
    let c = Config::from_json_str(TINY).expect("fixture parses");
    let graphs = [
        emit_prefill(&c, false),
        emit_decode(&c, false),
        emit_decode_ragged(&c, 2, false).expect("ragged decode emits"),
    ];
    for mlir in &graphs {
        for li in 0..4 {
            assert!(mlir.contains(&format!("params['layers'][{li}]['layer_scalar']")));
            assert_eq!(
                mlir.contains(&format!("params['layers'][{li}]['wv']")),
                li % 2 == 0,
                "layer {li} value projection"
            );
        }
        assert!(mlir.contains("stablehlo.tanh"));
        assert!(mlir.contains("x1x8xf32>"), "cache rows are [1, 8]");
    }
}

/// The released 26B-A4B text config (#4233): the 31B attention block with a
/// 30-layer, 2816-wide decoder and the parallel dense + routed MoE FFN.
fn gemma4_26b_a4b() -> Value {
    let layer_types: Vec<&str> = (0..30)
        .map(|li| {
            if li % 6 == 5 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let mut config = gemma4_31b();
    let text = &mut config["text_config"];
    text["enable_moe_block"] = json!(true);
    text["hidden_size"] = json!(2816);
    text["intermediate_size"] = json!(2112);
    text["num_attention_heads"] = json!(16);
    text["num_key_value_heads"] = json!(8);
    text["num_global_key_value_heads"] = json!(2);
    text["num_hidden_layers"] = json!(30);
    text["layer_types"] = json!(layer_types);
    text["num_experts"] = json!(128);
    text["top_k_experts"] = json!(8);
    text["moe_intermediate_size"] = json!(704);
    config["quantization"] = json!({"group_size": 64, "bits": 4, "mode": "affine"});
    config
}

#[test]
fn gemma4_26b_a4b_reads_the_parallel_moe_block() {
    let c = parse(&gemma4_26b_a4b());
    let moe = c.moe.as_ref().expect("the 26B-A4B config has a MoE FFN");
    assert_eq!((moe.n_experts, moe.top_k, moe.intermediate), (128, 8, 704));
    assert_eq!(
        moe.scoring,
        MoeScoring::TopKSoftmax {
            scaled_input: true,
            per_expert_scale: true,
        }
    );
    assert_eq!(moe.expert_act, ExpertAct::GeGlu);
    assert!(moe.parallel_dense && moe.shared.is_none() && !moe.expert_bias);
    assert_eq!(c.inter, 2112, "the dense MLP keeps its own width");
    for li in 0..30 {
        assert!(c.is_parallel_moe_layer(li), "layer {li}");
        assert!(c.layer_has_dense_mlp(li), "layer {li}");
    }
    // The real checkpoint's affine bank stays packed on device.
    assert!(c.supports_packed_experts());
}

#[test]
fn gemma4_26b_a4b_weight_list_names_the_moe_tensors() {
    let mut c = parse(&gemma4_26b_a4b());
    let names = |c: &Config| -> Vec<String> {
        crate::weights::weight_specs_q(c, false)
            .iter()
            .map(|spec| spec.tensor_name().to_string())
            .filter(|name| name.contains("layers.0."))
            .collect()
    };
    let layer0 = names(&c);
    for tensor in [
        "router.proj.weight",
        "router.scale",
        "router.per_expert_scale",
        "experts.switch_glu.gate_proj.weight",
        "experts.switch_glu.up_proj.weight",
        "experts.switch_glu.down_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "post_feedforward_layernorm_1.weight",
        "pre_feedforward_layernorm_2.weight",
        "post_feedforward_layernorm_2.weight",
    ] {
        assert!(
            layer0
                .iter()
                .any(|name| name.ends_with(&format!("layers.0.{tensor}"))),
            "layer 0 reads {tensor}: {layer0:?}"
        );
    }
    // With the packed bank each expert projection is the raw affine triple.
    c.packed_experts = true;
    let packed = names(&c);
    for part in ["weight", "scales", "biases"] {
        let tensor = format!("experts.switch_glu.down_proj.{part}");
        assert!(
            packed.iter().any(|name| name.ends_with(&tensor)),
            "the packed bank reads {tensor}: {packed:?}"
        );
    }
}

#[test]
fn malformed_moe_fields_are_refused_by_name() {
    let mut missing = gemma4_26b_a4b();
    missing["text_config"]
        .as_object_mut()
        .expect("text_config")
        .remove("top_k_experts");
    assert!(refusal(&missing).contains("`top_k_experts`"));

    for (key, value) in [
        ("top_k_experts", json!(0)),
        ("top_k_experts", json!(129)),
        ("moe_intermediate_size", json!(0)),
    ] {
        let mut bad = gemma4_26b_a4b();
        bad["text_config"][key] = value;
        let err = refusal(&bad);
        assert!(
            err.contains("Gemma 4 MoE requires"),
            "{key} is refused by name: {err}"
        );
    }
}

/// The released E2B / E4B text configs (#4234), trimmed to the keys the
/// reader uses: a full-attention layer closes every `period` layers.
fn gemma4_edge(
    hidden: usize,
    layers: usize,
    period: usize,
    kv_heads: usize,
    kv_shared: usize,
    intermediate: usize,
    double_wide: bool,
) -> Value {
    let layer_types: Vec<&str> = (0..layers)
        .map(|li| {
            if li % period == period - 1 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    json!({
        "model_type": "gemma4",
        "eos_token_id": [1, 106, 50],
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_text",
            "attention_k_eq_v": false,
            "enable_moe_block": false,
            "final_logit_softcapping": 30.0,
            "global_head_dim": 512,
            "head_dim": 256,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": hidden,
            "hidden_size_per_layer_input": 256,
            "intermediate_size": intermediate,
            "layer_types": layer_types,
            "num_attention_heads": 8,
            "num_global_key_value_heads": null,
            "num_hidden_layers": layers,
            "num_key_value_heads": kv_heads,
            "num_kv_shared_layers": kv_shared,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "sliding_window": 512,
            "tie_word_embeddings": true,
            "use_double_wide_mlp": double_wide,
            "vocab_size": 262144,
            "vocab_size_per_layer_input": 262144
        }
    })
}

fn gemma4_e2b() -> Value {
    gemma4_edge(1536, 35, 5, 1, 20, 6144, true)
}

fn gemma4_e4b() -> Value {
    gemma4_edge(2560, 42, 6, 2, 18, 10240, false)
}

/// The tensor names the loader reads for `c`, in graph order.
fn weight_names(c: &Config) -> Vec<String> {
    weight_specs(c)
        .iter()
        .map(|spec| spec.tensor_name().to_string())
        .collect()
}

/// E2B: layers 15 to 34 read the K/V of the last unshared layer of their own
/// type (sliding 13, full 14), have a double-wide MLP and no key or value
/// tensors, and the cache has one slab per unshared layer.
#[test]
fn e2b_shares_kv_over_the_last_twenty_layers() {
    let c = parse(&gemma4_e2b());
    assert_eq!((c.hidden, c.n_layers, c.n_q), (1536, 35, 8));
    let table = c.layer_attn_table.as_ref().expect("stored table");
    for (li, row) in table.iter().enumerate() {
        let full = li % 5 == 4;
        assert_eq!(row.kind == AttnKind::Full, full, "layer {li}");
        assert_eq!(
            (row.head_dim, row.n_kv),
            (if full { 512 } else { 256 }, 1),
            "layer {li}"
        );
        assert!(!row.k_eq_v, "layer {li}");
        let source = (li >= 15).then_some(if full { 14 } else { 13 });
        assert_eq!(row.kv_source, source, "layer {li}");
        assert_eq!(c.kv_source(li), source, "layer {li}");
        assert_eq!(
            c.layer_inter(li),
            if li >= 15 { 12288 } else { 6144 },
            "layer {li}"
        );
        // An unshared layer owns the slab of its index; a shared layer reads
        // its donor's.
        assert_eq!(c.attn_layer_index(li), Some(source.unwrap_or(li)));
    }
    assert_eq!(c.attn_layer_count(), 15);
    assert_eq!((c.cache_heads(), c.cache_dim()), (1, 512));
    assert_eq!(
        c.per_layer_input,
        Some(PerLayerInput {
            width: 256,
            vocab: 262144
        })
    );

    let names = weight_names(&c);
    let has = |needle: &str| names.iter().any(|name| name == needle);
    assert!(has("model.embed_tokens_per_layer.weight"));
    assert!(has("model.per_layer_model_projection.weight"));
    assert!(has("model.per_layer_projection_norm.weight"));
    for li in 0..35 {
        let p = format!("model.layers.{li}.");
        for tensor in [
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.k_norm.weight",
        ] {
            assert_eq!(has(&format!("{p}{tensor}")), li < 15, "{p}{tensor}");
        }
        for tensor in [
            "self_attn.q_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.o_proj.weight",
            "per_layer_input_gate.weight",
            "per_layer_projection.weight",
            "post_per_layer_input_norm.weight",
            "layer_scalar",
        ] {
            assert!(has(&format!("{p}{tensor}")), "{p}{tensor}");
        }
    }
}

/// E4B: the first shared layer is 24 (sliding donor 22, full donor 23) and
/// every layer keeps the 10240-wide MLP.
#[test]
fn e4b_shares_kv_from_layer_24_at_one_mlp_width() {
    let c = parse(&gemma4_e4b());
    assert_eq!((c.hidden, c.n_layers), (2560, 42));
    let table = c.layer_attn_table.as_ref().expect("stored table");
    assert_eq!(
        table.iter().position(|row| row.kv_source.is_some()),
        Some(24)
    );
    for (li, row) in table.iter().enumerate() {
        let full = li % 6 == 5;
        let source = (li >= 24).then_some(if full { 23 } else { 22 });
        assert_eq!(row.kv_source, source, "layer {li}");
        assert_eq!((row.head_dim, row.n_kv), (if full { 512 } else { 256 }, 2));
        assert_eq!(c.layer_inter(li), 10240, "layer {li}");
    }
    assert!(c.layer_mlp_widths.is_none(), "one width needs no table");
    assert_eq!(c.attn_layer_count(), 24);
    // Sliding rows are 2 * 256 wide, full rows 2 * 512.
    assert_eq!(c.cache_dim(), 1024);
    let names = weight_names(&c);
    assert!(names.contains(&"model.layers.23.self_attn.k_proj.weight".to_string()));
    assert!(!names.contains(&"model.layers.24.self_attn.k_proj.weight".to_string()));
}

/// issue #4248: the KV readback names one cache row per layer. A shared layer
/// takes its donor's row: E2B's layer 20 (sliding) reads row 13 and layer 19
/// (full) row 14, both below the 15 rows the cache holds.
#[test]
fn a_shared_layer_reads_its_donor_cache_row() {
    let c = parse(&gemma4_e2b());
    let rows = c.kv_layer_rows().expect("every layer is attention");
    assert_eq!(rows.len(), 35);
    assert_eq!(rows[..15], (0..15).collect::<Vec<_>>()[..]);
    assert_eq!((rows[20], rows[19]), (13, 14));
    assert!(rows.iter().all(|&row| row < c.attn_layer_count()));
}

/// A KV-sharing or per-layer-input config the reader cannot build fails with
/// the field that is wrong.
#[test]
fn malformed_edge_layouts_fail_with_a_named_reason() {
    let mut all_shared = gemma4_e2b();
    all_shared["text_config"]["num_kv_shared_layers"] = json!(35);
    let err = refusal(&all_shared);
    assert!(
        err.contains("num_kv_shared_layers = 35") && err.contains("owns its K/V"),
        "{err}"
    );

    // Only layers 0 to 3 stay unshared, all sliding: a shared full layer
    // has nothing to read.
    let mut no_donor = gemma4_e2b();
    no_donor["text_config"]["num_kv_shared_layers"] = json!(31);
    let err = refusal(&no_donor);
    assert!(
        err.contains("KV-shared layer 4") && err.contains("full_attention"),
        "{err}"
    );

    let mut no_vocab = gemma4_e2b();
    no_vocab["text_config"]
        .as_object_mut()
        .expect("text_config")
        .remove("vocab_size_per_layer_input");
    let err = refusal(&no_vocab);
    assert!(
        err.contains("hidden_size_per_layer_input = 256")
            && err.contains("vocab_size_per_layer_input"),
        "{err}"
    );
}

/// Every shared-core graph of the tiny E2B fixture reads the donor's slab:
/// two cache slabs for four layers, one cache write pair per unshared
/// layer, no key or value tensor on the shared layers, and the per-layer
/// input embedding weights on every layer.
#[test]
fn every_graph_kind_shares_kv_and_gates_the_per_layer_input() {
    let c = Config::from_json_str(E2B_TINY).expect("fixture parses");
    assert_eq!(c.attn_layer_count(), 2);
    assert_eq!(c.layer_mlp_widths.as_deref(), Some(&[16, 16, 32, 32][..]));
    let graphs = [
        (emit_prefill(&c, false), "tensor<2x256x1x8xf32>"),
        (emit_decode(&c, false), "tensor<2x256x1x8xf32>"),
        (
            emit_decode_ragged(&c, 2, false).expect("ragged decode emits"),
            "tensor<2x2x256x1x8xf32>",
        ),
    ];
    for (mlir, cache_ty) in &graphs {
        assert!(mlir.contains(cache_ty), "cache is {cache_ty}");
        for li in 0..4 {
            for key in ["wk", "wv", "k_norm"] {
                assert_eq!(
                    mlir.contains(&format!("params['layers'][{li}]['{key}']")),
                    li < 2,
                    "layer {li} {key}"
                );
            }
            for key in [
                "wq",
                "q_norm",
                "wo",
                "ple_gate",
                "ple_projection",
                "ple_norm",
            ] {
                assert!(
                    mlir.contains(&format!("params['layers'][{li}]['{key}']")),
                    "layer {li} {key}"
                );
            }
        }
        assert!(mlir.contains("tensor<12x24xf32> loc(\"params['ple_embed']\")"));
        assert!(mlir.contains("tensor<8x32xf32> loc(\"params['layers'][3]['down']\")"));
    }
    // K and V of two unshared layers: four writes in prefill and in the
    // single decode, and four per row in the ragged decode.
    let writes = |mlir: &str| mlir.matches("stablehlo.dynamic_update_slice").count();
    assert_eq!(writes(&graphs[0].0), 4);
    assert_eq!(writes(&graphs[1].0), 4);
    assert_eq!(writes(&graphs[2].0), 8);

    // The per-layer embeddings come from token ids, which the embeddings
    // entry does not receive, and the superseded uniform-B graph has neither.
    let err = emit_prefill_embeddings(&c, false).expect_err("refused");
    assert!(err.contains("per-layer input embeddings"), "{err}");
    assert!(emit_decode_batched(&c, 2, false).is_err());
}
