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

//! `MuseGlimmerTextModel::load` on synthetic checkpoint directories (issue
//! #4405): a two-layer decoder in the 1.5 packed layout, the dense 1.0 layout
//! or the 1.0 layout of an mlx-vlm affine conversion, with or without vision
//! tensors beside it.

use std::collections::BTreeMap;
use std::path::Path;

use mlxcel_core::generate::LanguageModel;
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use serde_json::json;

use super::{
    MUSE_GLIMMER_IMAGE_TOKEN_ID, MUSE_GLIMMER_PAD_TOKEN_ID, MUSE_GLIMMER_VIDEO_TOKEN_ID,
    build_muse_glimmer_text_from_weights, normalize_muse_glimmer_weights,
    parse_muse_glimmer_config,
};
use crate::loading::muse_glimmer_fractional_q4::QAT_SPEC_FILE;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::muse_glimmer::{MuseGlimmerTextModel, MuseGlimmerTextWrapper};

/// The packed release quantizes in groups of 256 along K, so every linear
/// input is 256 wide.
const HIDDEN: usize = 256;
const HEAD_DIM: usize = 128;
const VOCAB: usize = 32;
const LAYERS: usize = 2;
const TEXT: &str = "model.language_model";
const EOS: [i32; 2] = [7, 8];

/// What `config.json` declares about the text tensors.
#[derive(Clone, Copy, PartialEq)]
enum Layout {
    /// 1.5 `fractional_q4`, with its QAT spec file.
    Packed,
    /// 1.0, no quantization.
    Dense,
    /// 1.0, MLX affine 4-bit in groups of 64.
    Affine,
}

type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

/// FP16 bits of 2^-6 and of -7.5, BF16 bits of 0.125, 2^-6 and -7.5 * 2^-6.
const F16_SCALE: u16 = 0x2400;
const F16_OFFSET: u16 = 0xC780;
const BF16_NORM: u16 = 0x3E00;
const BF16_SCALE: u16 = 0x3C80;
const BF16_BIAS: u16 = 0xBDF0;

fn put_u16(tensors: &mut Tensors, key: String, dtype: Dtype, shape: Vec<usize>, bits: u16) {
    let len: usize = shape.iter().product();
    let bytes = (0..len).flat_map(|_| bits.to_le_bytes()).collect();
    tensors.insert(key, (dtype, shape, bytes));
}

/// Text linears and the embedding, `(module, rows)`; each reads 256 columns.
fn text_modules() -> Vec<(String, usize)> {
    let mut modules = vec![
        (format!("{TEXT}.embed_tokens"), VOCAB),
        ("lm_head".to_string(), VOCAB),
    ];
    for layer in 0..LAYERS {
        for (name, rows) in [
            ("self_attn.q_proj", 2 * HEAD_DIM),
            ("self_attn.k_proj", HEAD_DIM),
            ("self_attn.v_proj", HEAD_DIM),
            ("self_attn.o_proj", HIDDEN),
            ("self_attn.gate_proj", 2 * HEAD_DIM),
            ("mlp.gate_proj", HIDDEN),
            ("mlp.up_proj", HIDDEN),
            ("mlp.down_proj", HIDDEN),
        ] {
            modules.push((format!("{TEXT}.layers.{layer}.{name}"), rows));
        }
    }
    modules
}

fn put_text_norms(tensors: &mut Tensors) {
    let norms = (0..LAYERS).flat_map(|layer| {
        [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ]
        .map(|norm| format!("{TEXT}.layers.{layer}.{norm}.weight"))
    });
    for key in norms.chain([format!("{TEXT}.norm.weight")]) {
        put_u16(tensors, key, Dtype::BF16, vec![HIDDEN], BF16_NORM);
    }
}

/// 1.5: 4-bit codes, two per byte, with an FP16 scale and offset per row.
fn packed_text() -> Tensors {
    let mut tensors = Tensors::new();
    for (seed, (module, rows)) in text_modules().into_iter().enumerate() {
        let codes = (0..rows * HIDDEN / 2)
            .map(|i| ((i * 31 + i / 7 + seed * 17) % 256) as u8)
            .collect();
        tensors.insert(
            format!("{module}.weight_packed"),
            (Dtype::U8, vec![rows, HIDDEN / 2], codes),
        );
        for (suffix, bits) in [("weight_scale", F16_SCALE), ("weight_offset", F16_OFFSET)] {
            let key = format!("{module}.{suffix}");
            put_u16(&mut tensors, key, Dtype::F16, vec![rows, 1], bits);
        }
    }
    put_text_norms(&mut tensors);
    tensors
}

/// 1.0: dense FP32 linears.
fn dense_text() -> Tensors {
    let mut tensors = Tensors::new();
    for (seed, (module, rows)) in text_modules().into_iter().enumerate() {
        let bytes = (0..rows * HIDDEN)
            .flat_map(|i| {
                let value = ((i * 7919 + seed * 104_729) % 211) as f32 / 211.0 - 0.5;
                (value * 0.2).to_le_bytes()
            })
            .collect();
        tensors.insert(
            format!("{module}.weight"),
            (Dtype::F32, vec![rows, HIDDEN], bytes),
        );
    }
    put_text_norms(&mut tensors);
    tensors
}

/// 1.0 as mlx-vlm converts it: affine 4-bit modules with BF16 scales and
/// biases, the text below `language_model.model` and the head beside it.
fn affine_text() -> Tensors {
    let mut tensors = Tensors::new();
    for (seed, (module, rows)) in text_modules().into_iter().enumerate() {
        let codes = (0..rows * HIDDEN / 2)
            .map(|i| ((i * 31 + i / 7 + seed * 17) % 256) as u8)
            .collect();
        tensors.insert(
            format!("{module}.weight"),
            (Dtype::U32, vec![rows, HIDDEN / 8], codes),
        );
        for (suffix, bits) in [("scales", BF16_SCALE), ("biases", BF16_BIAS)] {
            let (key, shape) = (format!("{module}.{suffix}"), vec![rows, HIDDEN / 64]);
            put_u16(&mut tensors, key, Dtype::BF16, shape, bits);
        }
    }
    put_text_norms(&mut tensors);
    tensors
        .into_iter()
        .map(|(key, tensor)| match key.strip_prefix(TEXT) {
            Some(rest) => (format!("language_model.model{rest}"), tensor),
            None => (format!("language_model.{key}"), tensor),
        })
        .collect()
}

/// A vision linear as the 1.5 release packs it: a `.weight_min` where a text
/// module has a `.weight_offset`.
fn add_packed_vision(tensors: &mut Tensors) {
    let module = "model.vision_tower.layers.0.mlp.fc1";
    tensors.insert(
        format!("{module}.weight_packed"),
        (Dtype::U8, vec![4, 16], vec![0x21; 64]),
    );
    for suffix in ["weight_scale", "weight_min"] {
        let key = format!("{module}.{suffix}");
        put_u16(tensors, key, Dtype::F16, vec![4, 1], F16_SCALE);
    }
    add_dense_vision(tensors);
}

fn add_dense_vision(tensors: &mut Tensors) {
    for key in [
        "model.vision_tower.ln_post.weight",
        "model.vision_projection.weight",
    ] {
        let shape = vec![4, 4];
        put_u16(tensors, key.to_string(), Dtype::BF16, shape, BF16_NORM);
    }
}

fn write_checkpoint(dir: &Path, tensors: &Tensors, layout: Layout) {
    let mut config = json!({
        "model_type": "muse_glimmer",
        "eos_token_id": EOS,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": HIDDEN,
            "intermediate_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": HEAD_DIM,
            "rms_norm_eps": 1e-5,
            "vocab_size": VOCAB,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 8,
        },
    });
    if layout == Layout::Affine {
        for key in ["quantization", "quantization_config"] {
            config[key] = json!({"group_size": 64, "bits": 4, "mode": "affine"});
        }
    }
    if layout == Layout::Packed {
        config["quantization_config"] = json!({
            "quant_method": "fractional_q4",
            "format": "packed",
            "bits": 4,
            "group_size": 256,
        });
        let spec = json!({
            "schema_version": "muse_glimmer_1_5_qat_spec_v1",
            "global_nope_layer_indices": [1],
            "weights": {"format": "fractional_q4", "bits": 4, "group_size": 256},
            "activations": {
                "format": "int8",
                "granularity": "dynamic_per_token",
                "symmetry": "symmetric",
            },
            "kv_cache": {
                "format": "fractional_q4",
                "bits": 4,
                "group_size": 32,
                "layer_indices": [1],
            },
        });
        std::fs::write(dir.join(QAT_SPEC_FILE), spec.to_string()).unwrap();
    }
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let views: BTreeMap<&str, TensorView<'_>> = tensors
        .iter()
        .map(|(key, (dtype, shape, bytes))| {
            let view = TensorView::new(*dtype, shape.clone(), bytes).unwrap();
            (key.as_str(), view)
        })
        .collect();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
}

/// The FP32 logits of a five-token prompt.
fn logits(model: &MuseGlimmerTextModel) -> Vec<f32> {
    let ids = mlxcel_core::from_slice_i32(&[1, 5, 9, 30, 2], &[1, 5]);
    let logits = model.forward_with_muse_caches(&ids, None, &mut model.make_muse_caches(), None);
    let logits = mlxcel_core::astype(&logits, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&logits);
    mlxcel_core::array_to_raw_bytes(&logits)
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Load `tensors` as a checkpoint directory; `Ok` holds whether it loaded
/// with the 1.5 numerics and its [`logits`].
fn load_logits(tensors: &Tensors, layout: Layout) -> Result<(bool, Vec<f32>), String> {
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint(dir.path(), tensors, layout);
    let (model, config) = MuseGlimmerTextModel::load(dir.path())?;
    let values = logits(&model);
    let wrapper = MuseGlimmerTextWrapper::new(model);
    assert_eq!(wrapper.eos_token_ids(), EOS);
    assert_eq!(
        wrapper.output_suppressed_token_ids(),
        [
            MUSE_GLIMMER_IMAGE_TOKEN_ID,
            MUSE_GLIMMER_VIDEO_TOKEN_ID,
            MUSE_GLIMMER_PAD_TOKEN_ID
        ]
    );
    Ok((config.numerics.is_glimmer_1_5(), values))
}

/// The logits of the same directory read through `load_text_weights`, the
/// loader `MuseGlimmerTextModel::load` used before issue #4405.
fn text_loader_logits(tensors: &Tensors, layout: Layout) -> Vec<f32> {
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint(dir.path(), tensors, layout);
    let config = parse_muse_glimmer_config(dir.path()).unwrap();
    let weights = crate::models::load_text_weights(dir.path(), None).unwrap();
    let weights = normalize_muse_glimmer_weights(weights).unwrap();
    logits(&build_muse_glimmer_text_from_weights(&weights, &config, Vec::new()).unwrap())
}

/// The vision tensors beside the text decoder change nothing: `with_vision`
/// loads and gives the logits of the same checkpoint without them.
fn assert_vision_is_ignored(text: &Tensors, with_vision: &Tensors, layout: Layout) {
    let (alone_15, alone) = load_logits(text, layout).expect("load without vision tensors");
    let (beside_15, beside) = load_logits(with_vision, layout).expect("load with vision tensors");
    let packed = layout == Layout::Packed;
    assert_eq!((alone_15, beside_15), (packed, packed));
    assert_eq!(alone.len(), 5 * VOCAB);
    assert!(alone.iter().all(|v| v.is_finite()));
    assert!(
        alone.iter().any(|v| *v != alone[0]),
        "constant logits compare nothing"
    );
    assert_eq!(alone, beside);
}

#[test]
fn a_packed_1_5_checkpoint_loads_beside_its_packed_vision_tower() {
    let _guard = mlx_test_guard();
    let text = packed_text();
    let mut with_vision = text.clone();
    add_packed_vision(&mut with_vision);
    assert_vision_is_ignored(&text, &with_vision, Layout::Packed);
}

/// Glimmer 1.0 keeps the tensors and the dtypes the text loader gave it.
#[test]
fn a_1_0_checkpoint_loads_beside_its_vision_tower_as_before() {
    let _guard = mlx_test_guard();
    for (text, layout) in [
        (dense_text(), Layout::Dense),
        (affine_text(), Layout::Affine),
    ] {
        let mut with_vision = text.clone();
        add_dense_vision(&mut with_vision);
        assert_vision_is_ignored(&text, &with_vision, layout);
        let (_, now) = load_logits(&with_vision, layout).unwrap();
        assert_eq!(now, text_loader_logits(&with_vision, layout));
    }
}

/// The head is never the embedding: a checkpoint without one is broken, also
/// when its config says nothing about tying.
#[test]
fn a_1_0_checkpoint_without_its_head_is_refused() {
    let _guard = mlx_test_guard();
    let mut tensors = affine_text();
    tensors.retain(|key, _| !key.contains("lm_head"));
    let err = load_logits(&tensors, Layout::Affine).expect_err("a refused load");
    assert_eq!(err, "Weight not found: lm_head.weight");
}

#[test]
fn a_packed_text_module_without_its_offset_is_refused() {
    let _guard = mlx_test_guard();
    for module in ["model.language_model.layers.1.mlp.up_proj", "lm_head"] {
        let mut tensors = packed_text();
        add_packed_vision(&mut tensors);
        tensors.remove(&format!("{module}.weight_offset")).unwrap();
        let err = load_logits(&tensors, Layout::Packed).expect_err("a refused load");
        assert_eq!(
            err,
            format!("Muse Glimmer packed module {module} has no .weight_offset")
        );
    }
}
