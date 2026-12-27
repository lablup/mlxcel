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

//! Tests of the checkpoint shape check (issue #4272). Every case is a table of
//! tensor headers for a tiny config; nothing here allocates tensor data.

use super::*;
use crate::emitter::{
    Config, Gemma3nConfig, gemma3n_graph_weight_shapes, graph_weight_shapes, header_tensor,
};

type Header = HashMap<String, HeaderEntry>;
type Expected = Vec<(WeightSpec, Vec<usize>)>;

/// The text of a config under `assets/`.
fn asset(name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join(name)
        .join("config.json");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn dense(name: &str) -> (Config, Expected) {
    let config = Config::from_json_str(&asset(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let expected = graph_weight_shapes(&config).unwrap();
    (config, expected)
}

/// A bf16 header holding exactly the shapes the config implies.
fn matching_header(expected: &Expected) -> Header {
    expected_by_tensor(expected)
        .unwrap()
        .into_iter()
        .map(|(name, wanted)| {
            (
                name.to_string(),
                ("BF16".to_string(), wanted[0].shape.clone()),
            )
        })
        .collect()
}

fn check(
    expected: &Expected,
    quant: Option<&QuantConfig>,
    header: &Header,
    experts: Option<usize>,
) -> Result<(), String> {
    check_moe(expected, quant, None, header, experts)
}

fn check_moe(
    expected: &Expected,
    quant: Option<&QuantConfig>,
    moe: Option<&MoeConfig>,
    header: &Header,
    experts: Option<usize>,
) -> Result<(), String> {
    let names = expected
        .iter()
        .map(|(spec, _)| (spec.tensor_name(), spec.tensor_name()))
        .collect();
    check_weight_shapes(expected, quant, moe, &HashMap::new(), &names, &|name| {
        header_tensor(header, name, experts)
    })
}

/// Store `name` with `shape`, assert the refusal names both shapes, restore it.
fn refuses(expected: &Expected, header: &mut Header, name: &str, shape: &[usize]) {
    let entry = header.get_mut(name).unwrap_or_else(|| panic!("{name}"));
    let want = std::mem::replace(&mut entry.1, shape.to_vec());
    assert_eq!(
        check(expected, None, header, None).unwrap_err(),
        format!("checkpoint tensor {name} has shape {shape:?}, config.json implies {want:?}")
    );
    header.get_mut(name).unwrap().1 = want;
    check(expected, None, header, None).unwrap();
}

/// Replace the weight `{prefix}.weight` of logical shape `[.., in]` with a
/// packed plane of `bits` / `group`; `companions` are `(part, dtype)`.
fn pack(header: &mut Header, prefix: &str, bits: usize, group: usize, companions: &[(&str, &str)]) {
    let logical = header[&format!("{prefix}.weight")].1.clone();
    let (lead, width) = logical.split_at(logical.len() - 1);
    let with = |last: usize| [lead, &[last]].concat();
    header.insert(
        format!("{prefix}.weight"),
        ("U32".into(), with(width[0] * bits / 32)),
    );
    for (part, dtype) in companions {
        header.insert(
            format!("{prefix}.{part}"),
            (dtype.to_string(), with(width[0] / group)),
        );
    }
}

const AFFINE: [(&str, &str); 2] = [("scales", "F16"), ("biases", "F16")];

/// Every config under `assets/` the readers accept yields one shape per spec
/// whose bands tile, and a header with exactly those shapes passes.
#[test]
fn every_asset_config_yields_one_shape_per_spec_and_tiling_bands() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
    let (mut accepted, mut refused) = (0, Vec::new());
    for entry in std::fs::read_dir(root).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.join("config.json").is_file() {
            continue;
        }
        let name = dir.file_name().unwrap().to_str().unwrap().to_string();
        let text = asset(&name);
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        let (specs, expected) = if value["model_type"]
            .as_str()
            .is_some_and(|t| t.starts_with("gemma3n"))
        {
            let config = Gemma3nConfig::from_json_str(&text).unwrap();
            (
                crate::emitter::gemma3n_weight_specs(&config).len(),
                gemma3n_graph_weight_shapes(&config).unwrap(),
            )
        } else {
            match Config::from_json_str(&text) {
                Ok(config) => (
                    crate::weights::weight_specs(&config).len(),
                    graph_weight_shapes(&config).unwrap(),
                ),
                Err(error) => {
                    refused.push(format!("{name}: {error}"));
                    continue;
                }
            }
        };
        assert_eq!(expected.len(), specs, "{name}");
        let header = matching_header(&expected);
        check(&expected, None, &header, None).unwrap_or_else(|e| panic!("{name}: {e}"));
        accepted += 1;
    }
    assert!(refused.is_empty(), "{refused:?}");
    assert!(accepted > 40, "{accepted} configs");
}

/// The packing and layout decisions do not change the expected shapes.
#[test]
fn expected_shapes_are_logical_whatever_the_packing_decision() {
    for name in ["qwen2-moe-packed-tiny", "gemma4-e2b"] {
        let (config, expected) = dense(name);
        let mut packed = config.clone();
        // Every expert at its own 8-bit width (issue #4298).
        let specs = (0..packed.n_layers)
            .flat_map(|li| {
                crate::weights::moe_projection_names(&packed, li)
                    .into_iter()
                    .map(move |(slot, _)| ((li, slot), QuantSpec::affine(8, 32)))
            })
            .collect();
        packed.set_packed_experts(Some(specs));
        packed.packed_ple = true;
        packed.packed_args = true;
        packed.native_head = true;
        packed.projection_layout = crate::emitter::ProjectionLayout::InOut;
        assert!(
            crate::weights::weight_specs(&packed)
                .iter()
                .any(|spec| spec.quant_raw_part().is_some()),
            "{name}"
        );
        assert_eq!(graph_weight_shapes(&packed).unwrap(), expected, "{name}");
    }
}

#[test]
fn a_float_tensor_of_another_shape_is_refused() {
    let (config, expected) = dense("llama-3.2-1b");
    let mut header = matching_header(&expected);
    let (v, h) = (config.vocab, config.hidden);
    refuses(
        &expected,
        &mut header,
        "model.embed_tokens.weight",
        &[2 * v, h],
    );
    refuses(&expected, &mut header, "model.norm.weight", &[2 * h]);
    refuses(
        &expected,
        &mut header,
        "model.layers.0.self_attn.q_proj.weight",
        &[h, 2 * h],
    );
    // The same element count in another arrangement is refused too.
    refuses(&expected, &mut header, "model.norm.weight", &[1, h]);
}

/// A tensor read by two specs is checked against each.
#[test]
fn a_tensor_named_twice_is_checked_against_every_spec() {
    let whole = |shape: &[usize]| (WeightSpec::Whole("w".into()), shape.to_vec());
    let proj = |shape: &[usize]| (WeightSpec::Proj("w".into()), shape.to_vec());
    let header: Header = [("w".to_string(), ("F32".to_string(), vec![4, 2]))].into();
    check(&vec![whole(&[4, 2]), proj(&[4, 2])], None, &header, None).unwrap();
    let error = check(&vec![whole(&[4, 2]), proj(&[8, 2])], None, &header, None).unwrap_err();
    assert!(error.contains("implies [8, 2]"), "{error}");
}

#[test]
fn a_packed_tensor_is_compared_at_its_unpacked_shape() {
    let quant = QuantConfig::affine(4, 64);
    let (config, expected) = dense("llama-3.2-1b");
    let h = config.hidden;
    let prefix = "model.layers.0.self_attn.q_proj";
    let name = format!("{prefix}.weight");
    for bits in [1, 2, 3, 4, 6, 8] {
        let mut header = matching_header(&expected);
        pack(&mut header, prefix, bits, 64, &AFFINE);
        check(&expected, Some(&quant), &header, None).unwrap_or_else(|e| panic!("{bits}: {e}"));
    }

    // Twice the rows, consistently across the weight and its companions.
    let mut header = matching_header(&expected);
    header.get_mut(&name).unwrap().1 = vec![2 * h, h];
    pack(&mut header, prefix, 4, 64, &AFFINE);
    let error = check(&expected, Some(&quant), &header, None).unwrap_err();
    assert_eq!(
        error,
        format!(
            "checkpoint tensor {name} has shape {:?} (stored {:?} as 4-bit U32), config.json \
             implies {:?}",
            [2 * h, h],
            [2 * h, h / 8],
            [h, h]
        )
    );

    let error = check(&expected, None, &header, None).unwrap_err();
    assert!(error.contains("no `quantization`"), "{error}");
}

#[test]
fn a_companion_of_another_shape_is_refused() {
    let quant = QuantConfig::affine(4, 64);
    let (config, expected) = dense("llama-3.2-1b");
    let h = config.hidden;
    let prefix = "model.layers.0.self_attn.q_proj";
    let mut header = matching_header(&expected);
    pack(&mut header, prefix, 4, 64, &AFFINE);
    check(&expected, Some(&quant), &header, None).unwrap();

    for part in ["scales", "biases"] {
        let mut bad = header.clone();
        bad.get_mut(&format!("{prefix}.{part}")).unwrap().1 = vec![2 * h, h / 64];
        let error = check(&expected, Some(&quant), &bad, None).unwrap_err();
        assert!(error.contains(prefix) && error.contains(part), "{error}");
        assert!(error.contains(&format!("{:?}", [2 * h, h / 64])), "{error}");
    }
    header.remove(&format!("{prefix}.scales"));
    let error = check(&expected, Some(&quant), &header, None).unwrap_err();
    assert!(error.contains(".scales is missing"), "{error}");
}

/// Block-float planes unpack eight values a word; an NVFP4 plane's global scale
/// holds one value, or one per expert of a stacked bank.
#[test]
fn block_float_planes_and_global_scales_are_checked() {
    let plan = |mode: &str, group: usize, global: bool| {
        crate::emitter::parse_quantization(&serde_json::json!({"quantization": {
            "mode": mode, "bits": 4, "group_size": group, "global_scale": global
        }}))
        .unwrap()
        .unwrap()
    };
    for (shape, values) in [(vec![4, 64], 1), (vec![2, 4, 64], 2)] {
        let expected = vec![(WeightSpec::Whole("w.weight".into()), shape)];
        for (mode, group, global) in [("mxfp4", 32, false), ("nvfp4", 16, true)] {
            let quant = plan(mode, group, global);
            let mut header = matching_header(&expected);
            pack(&mut header, "w", 4, group, &[("scales", "U8")]);
            if global {
                header.insert("w.global_scale".into(), ("F32".into(), vec![values]));
            }
            check(&expected, Some(&quant), &header, None).unwrap_or_else(|e| panic!("{mode}: {e}"));

            if global {
                header.insert("w.global_scale".into(), ("F32".into(), vec![2 * values]));
                let error = check(&expected, Some(&quant), &header, None).unwrap_err();
                assert!(error.contains("w.global_scale has shape"), "{error}");
                header.insert("w.global_scale".into(), ("F32".into(), vec![values]));
            }
            let wide = vec![(expected[0].0.clone(), {
                let mut shape = expected[0].1.clone();
                *shape.last_mut().unwrap() = 32;
                shape
            })];
            let error = check(&wide, Some(&quant), &header, None).unwrap_err();
            assert!(error.contains("as 4-bit U32"), "{mode}: {error}");
        }
    }
}

/// A wrapper changes the checkpoint name, not the key of the graph spec.
/// Even when both packed widths agree, a different global-scale flag changes
/// the graph's argument list.
#[test]
fn rechecked_expert_spec_includes_the_global_scale_argument() {
    let name = "bank.weight";
    let expected = [(WeightSpec::Whole(name.into()), vec![2, 4, 64])];
    let names = HashMap::from([(name, "language_model.bank.weight")]);
    let header: Header = HashMap::from([
        (
            "language_model.bank.weight".into(),
            ("U32".into(), vec![2, 4, 8]),
        ),
        (
            "language_model.bank.scales".into(),
            ("U8".into(), vec![2, 4, 4]),
        ),
        (
            "language_model.bank.global_scale".into(),
            ("F32".into(), vec![2]),
        ),
    ]);
    let quant = QuantConfig::affine(4, 64).with_packed_block_float_experts();
    let recheck = |global_scale| {
        let declared = QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 16,
            global_scale,
        };
        let bank = HashMap::from([(name.to_string(), declared)]);
        check_weight_shapes(&expected, Some(&quant), None, &bank, &names, &|key| {
            Ok(header.get(key).cloned())
        })
    };
    recheck(true).unwrap();
    let err = recheck(false).unwrap_err();
    assert!(
        err.contains("language_model.bank.weight") && err.contains("with global_scale"),
        "{err}"
    );
}

/// Phi3 fuses q/k/v and gate/up: the bands tile the tensor, and rows past them
/// are refused although every band is in range.
#[test]
fn a_fused_tensor_with_extra_rows_is_refused() {
    let (config, expected) = dense("phi3");
    let mut header = matching_header(&expected);
    let qkv = "model.layers.0.self_attn.qkv_proj.weight";
    let gate_up = "model.layers.0.mlp.gate_up_proj.weight";
    let rows = (config.n_q + 2 * config.n_kv) * config.head_dim;
    assert_eq!(header[qkv].1, [rows, config.hidden]);
    assert_eq!(header[gate_up].1, [2 * config.inter, config.hidden]);
    refuses(&expected, &mut header, qkv, &[2 * rows, config.hidden]);
    refuses(&expected, &mut header, qkv, &[rows, 2 * config.hidden]);
    refuses(
        &expected,
        &mut header,
        gate_up,
        &[2 * config.inter + 1, config.hidden],
    );
}

/// Bands that leave a gap, overlap, or disagree on the other axes are an error
/// of the schema, not of the checkpoint.
#[test]
fn bands_must_tile_the_tensor() {
    let rows = |start: usize, end: usize, shape: &[usize]| {
        (
            WeightSpec::Rows {
                name: "w".into(),
                start,
                end,
            },
            shape.to_vec(),
        )
    };
    let tiled = vec![rows(2, 6, &[4, 3]), rows(0, 2, &[2, 3])];
    assert_eq!(expected_by_tensor(&tiled).unwrap()["w"][0].shape, [6, 3]);
    for bad in [
        vec![rows(0, 2, &[2, 3]), rows(3, 6, &[3, 3])],
        vec![rows(0, 2, &[2, 3]), rows(1, 6, &[5, 3])],
        vec![rows(1, 2, &[1, 3])],
        vec![rows(0, 2, &[2, 3]), rows(2, 4, &[2, 4])],
        vec![rows(0, 2, &[3, 3])],
    ] {
        assert!(expected_by_tensor(&bad).is_err(), "{bad:?}");
    }
}

/// GraniteMoE's fused gate/up bank splits on the middle axis of the stack.
#[test]
fn a_fused_expert_bank_is_tiled_on_its_row_axis() {
    let (config, expected) = dense("granitemoe-tiny");
    let moe = config.moe.as_ref().unwrap();
    let mut header = matching_header(&expected);
    let name = expected
        .iter()
        .find(|(spec, _)| matches!(spec, WeightSpec::ExpertRows { .. }))
        .map(|(spec, _)| spec.tensor_name().to_string())
        .unwrap();
    let (e, i, h) = (moe.n_experts, moe.intermediate, config.hidden);
    assert_eq!(header[&name].1, [e, 2 * i, h]);
    refuses(&expected, &mut header, &name, &[e, 4 * i, h]);
    refuses(&expected, &mut header, &name, &[2 * e, 2 * i, h]);
}

/// A stacked bank with extra experts or rows, and a per-expert bank whose
/// tensors are wider than the config's experts.
#[test]
fn expert_banks_are_checked_stacked_and_per_expert() {
    let (config, expected) = dense("qwen2-moe-tiny");
    let moe = config.moe.as_ref().unwrap();
    let (e, i, h) = (moe.n_experts, moe.intermediate, config.hidden);
    let stacked = "model.layers.0.mlp.switch_mlp.gate_proj.weight";
    let mut header = matching_header(&expected);
    assert_eq!(header[stacked].1, [e, i, h]);
    refuses(&expected, &mut header, stacked, &[2 * e, i, h]);
    refuses(&expected, &mut header, stacked, &[e, 2 * i, h]);

    header.remove(stacked);
    let mut store = |shape: Vec<usize>| {
        for expert in 0..e {
            header.insert(
                format!("model.layers.0.mlp.experts.{expert}.gate_proj.weight"),
                ("BF16".into(), shape.clone()),
            );
        }
        check(&expected, None, &header, Some(e))
    };
    store(vec![i, h]).unwrap();
    assert_eq!(
        store(vec![i, 2 * h]).unwrap_err(),
        format!(
            "checkpoint tensor {stacked} has shape {:?}, config.json implies {:?}",
            [e, i, 2 * h],
            [e, i, h]
        )
    );
}

#[test]
fn a_gemma3n_tensor_of_another_shape_is_refused() {
    let config = Gemma3nConfig::from_json_str(&asset("gemma3n-e2b")).unwrap();
    let expected = gemma3n_graph_weight_shapes(&config).unwrap();
    let mut header = matching_header(&expected);
    refuses(
        &expected,
        &mut header,
        "model.language_model.embed_tokens_per_layer.weight",
        &[
            2 * config.per_layer_vocab,
            config.n_layers * config.hidden_per_layer_input,
        ],
    );
    refuses(
        &expected,
        &mut header,
        "model.language_model.norm.weight",
        &[2 * config.hidden],
    );
}

/// Both depthwise-conv orientations pass, and a longer kernel does not.
#[test]
fn both_depthwise_conv_layouts_pass() {
    let (_, expected) = dense("mamba-tiny");
    let name = expected
        .iter()
        .map(|(spec, _)| spec.tensor_name())
        .find(|name| name.ends_with("conv1d.weight"))
        .unwrap()
        .to_string();
    let mut header = matching_header(&expected);
    let [channels, 1, kernel] = header[&name].1[..] else {
        panic!("{:?}", header[&name]);
    };
    check(&expected, None, &header, None).unwrap();
    header.get_mut(&name).unwrap().1 = vec![channels, kernel, 1];
    check(&expected, None, &header, None).unwrap();
    for bad in [vec![channels, 1, 2 * kernel], vec![channels, 2 * kernel, 1]] {
        header.get_mut(&name).unwrap().1 = bad;
        let error = check(&expected, None, &header, None).unwrap_err();
        assert!(error.contains(&name), "{error}");
    }
}

/// RWKV7's shift vectors are `[1, 1, hidden]` in the checkpoint and `[hidden]`
/// in the graph.
#[test]
fn rwkv7_shift_vectors_pass_in_their_stored_shape() {
    let (config, expected) = dense("rwkv7");
    let mut header = matching_header(&expected);
    let name = "model.layers.0.attn.x_r";
    assert_eq!(header[name].1, [config.hidden]);
    header.get_mut(name).unwrap().1 = vec![1, 1, config.hidden];
    check(&expected, None, &header, None).unwrap();
    header.get_mut(name).unwrap().1 = vec![1, 1, 2 * config.hidden];
    let error = check(&expected, None, &header, None).unwrap_err();
    assert!(error.contains(name), "{error}");
}

#[test]
fn f32_bytes_sums_every_spec_and_saturates() {
    let spec = |shape: Vec<usize>| (WeightSpec::Whole("w".into()), shape);
    assert_eq!(f32_bytes(&[spec(vec![2, 3]), spec(vec![5])]), 44);
    assert_eq!(f32_bytes(&[spec(vec![usize::MAX; 3])]), u128::MAX);
}

/// An MLX `[C, K, 1]` depthwise conv uploads with the graph's torch
/// `[C, 1, K]` dims under every recurrent stem whose checkpoint check
/// accepts it: Mamba2 / Nemotron-H `mixer.conv1d`, Falcon-H1 / Jamba
/// `mamba.conv1d`, RecurrentGemma `temporal_block.conv_1d` (#3806;
/// before, a Falcon-H1 mlx-lm conversion failed the prefill's `1792x1x4`
/// input assertion, and the RecurrentGemma name was not remapped either),
/// and the Qwen3-Next / Qwen3.5 gated-delta `linear_attn.conv1d`, whose
/// checkpoint check accepts the MLX layout since #4191.
#[test]
fn mlx_depthwise_conv_takes_the_graph_layout_on_every_stem() {
    for name in [
        "backbone.layers.0.mixer.conv1d.weight",
        "model.layers.3.mamba.conv1d.weight",
        "model.layers.1.temporal_block.conv_1d.weight",
        "model.layers.0.linear_attn.conv1d.weight",
        "model.layers.0.conv.conv.weight",
    ] {
        assert_eq!(
            whole_graph_shape(None, name, &[40, 4, 1]),
            [40, 1, 4],
            "{name}"
        );
        assert_eq!(
            whole_graph_shape(None, name, &[40, 1, 4]),
            [40, 1, 4],
            "{name}"
        );
        // K = 1 is already both layouts.
        assert_eq!(
            whole_graph_shape(None, name, &[40, 1, 1]),
            [40, 1, 1],
            "{name}"
        );
    }
    // Other tensors keep their checkpoint dims: a projection, and Kimi
    // Linear's short conv, whose graph declares the MLX `[C, K, 1]` itself.
    for name in [
        "model.layers.0.mamba.in_proj.weight",
        "model.layers.0.self_attn.q_conv.conv.weight",
        "model.layers.1.temporal_block.conv_1d.bias",
    ] {
        assert_eq!(
            whole_graph_shape(None, name, &[40, 4, 1]),
            [40, 4, 1],
            "{name}"
        );
    }
}

/// An ERNIE-4.5-MoE checkpoint may store its correction bias as `[E]`: it takes
/// the `[1, E]` the graph declares, and any other size is refused. A
/// sigmoid-routed family's `[E]` bias keeps its dims (issue #4245).
#[test]
fn a_flat_ernie_correction_bias_gains_the_leading_axis() {
    let (config, expected) = dense("ernie4-5-moe-tiny");
    let moe = config.moe.as_ref();
    let experts = moe.unwrap().n_experts;
    let mut header = matching_header(&expected);
    let name = "model.layers.1.mlp.moe_statics.e_score_correction_bias";
    assert_eq!(header[name].1, [1, experts]);
    assert_eq!(whole_graph_shape(moe, name, &[1, experts]), [1, experts]);
    for (stored, accepted) in [(vec![experts], true), (vec![experts + 1], false)] {
        header.get_mut(name).unwrap().1 = stored;
        let result = check_moe(&expected, None, moe, &header, None);
        assert_eq!(result.is_ok(), accepted, "{result:?}");
    }

    let (config, _) = dense("glm4-moe-tiny");
    let name = "model.layers.1.mlp.gate.e_score_correction_bias";
    assert_eq!(whole_graph_shape(config.moe.as_ref(), name, &[4]), [4]);
}
