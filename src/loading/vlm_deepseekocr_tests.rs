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

//! Config-plumbing coverage for the DeepSeek-OCR family (issue #975).
//!
//! Everything here runs on JSON alone, with no checkpoint on disk and no
//! forward pass. That is deliberate: the defect these guard is a silent one at
//! the deserialization boundary, and a test that reached a quantized kernel
//! with a mismatched `group_size` would abort the whole test binary with
//! SIGABRT rather than fail, because `gather_qmm` crosses the cxx bridge as
//! `UniquePtr<MlxArray>` rather than `Result`.

use super::{
    deepseekocr_clip_config, deepseekocr_language_args, unlimited_ocr_clip_config,
    unlimited_ocr_sliding_window,
};
use crate::vision::encoders::deepseekocr_clip::ClipConfig;
use serde_json::{Value, json};

/// The `family` labels the three loaders in this module pass to
/// [`deepseekocr_language_args`]: `load_deepseekocr_vlm`,
/// `load_unlimited_ocr_vlm` and `load_deepseekocr_2_vlm`, in that order.
///
/// Issue #975 asks for the inheritance to be verified at each of the three
/// sites rather than only the first. The three now funnel through one helper,
/// so every assertion below is driven once per label to keep that explicit: if
/// a future edit gives one loader its own inline copy of the fixup again, the
/// label it no longer passes here is the thing that goes stale.
const FAMILIES: [&str; 3] = ["DeepSeek-OCR", "Unlimited-OCR", "DeepSeek-OCR 2"];

/// A `language_config` in the shape the DeepSeek-OCR checkpoints ship: the
/// structural fields the decoder needs, and no quantization declaration of its
/// own, which is exactly why the loaders inherit the root block.
fn language_config() -> Value {
    json!({
        "vocab_size": 129280,
        "hidden_size": 1280,
        "intermediate_size": 6848,
        "num_hidden_layers": 12,
        "num_attention_heads": 10,
        "num_key_value_heads": 10,
        "max_position_embeddings": 8192,
        "n_routed_experts": 64,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 896,
        "n_shared_experts": 2,
        "first_k_dense_replace": 1,
    })
}

fn full_config(root_quantization: Option<Value>, lc_quantization: Option<Value>) -> Value {
    let mut lc = language_config();
    if let Some(q) = lc_quantization {
        lc.as_object_mut().unwrap().insert("quantization".into(), q);
    }
    let mut full = json!({ "model_type": "deepseekocr", "language_config": lc });
    if let Some(q) = root_quantization {
        full.as_object_mut()
            .unwrap()
            .insert("quantization".into(), q);
    }
    full
}

/// The regression this issue is about. The loaders copy the root
/// `quantization` object into `language_config`; before #975
/// `deepseek::ModelArgs` had no field to receive it, so serde discarded the
/// block and the accessors returned the hardcoded 64 / 4 for every checkpoint.
#[test]
fn inherits_the_root_quantization_block_into_the_text_args() {
    let full = full_config(
        Some(json!({"group_size": 32, "bits": 8, "mode": "affine"})),
        None,
    );

    for family in FAMILIES {
        let args = deepseekocr_language_args(&full, family)
            .unwrap_or_else(|e| panic!("{family} language_config must parse: {e}"));
        assert_eq!(args.group_size(), 32, "{family} group_size");
        assert_eq!(args.bits(), 8, "{family} bits");
        assert_eq!(args.quantization_mode().unwrap(), "affine", "{family} mode");
    }
}

/// The `!obj.contains_key("quantization")` guard in the helper: a sub-config
/// that declares its own block keeps it, and the root block does not overwrite
/// it.
#[test]
fn a_declared_language_config_block_beats_the_inherited_root_block() {
    let full = full_config(
        Some(json!({"group_size": 64, "bits": 4})),
        Some(json!({"group_size": 32, "bits": 8})),
    );

    for family in FAMILIES {
        let args = deepseekocr_language_args(&full, family)
            .unwrap_or_else(|e| panic!("{family} language_config must parse: {e}"));
        assert_eq!(args.group_size(), 32, "{family} group_size");
        assert_eq!(args.bits(), 8, "{family} bits");
    }
}

/// The two in-tree checkpoints, `models/deepseek-ocr-4bit` and
/// `models/deepseek-ocr-2-4bit`, both declare exactly `{"group_size": 64,
/// "bits": 4, "mode": "affine"}` at the root, which is also what the accessors
/// fall back to. This pins that the fix changes nothing for them: the resolved
/// pair is the same one they loaded with before, so their OCR output is
/// unchanged by construction.
#[test]
fn the_in_tree_checkpoint_declaration_resolves_to_the_previous_fallback() {
    let full = full_config(
        Some(json!({"group_size": 64, "bits": 4, "mode": "affine"})),
        None,
    );

    for family in FAMILIES {
        let args = deepseekocr_language_args(&full, family)
            .unwrap_or_else(|e| panic!("{family} language_config must parse: {e}"));
        assert_eq!(args.group_size(), 64, "{family} group_size");
        assert_eq!(args.bits(), 4, "{family} bits");
    }
}

/// No declaration anywhere still resolves to the family defaults rather than
/// failing, which is what a bf16 checkpoint relies on.
#[test]
fn an_undeclared_quantization_block_keeps_the_family_defaults() {
    let full = full_config(None, None);

    for family in FAMILIES {
        let args = deepseekocr_language_args(&full, family)
            .unwrap_or_else(|e| panic!("{family} language_config must parse: {e}"));
        assert_eq!(args.group_size(), 64, "{family} group_size");
        assert_eq!(args.bits(), 4, "{family} bits");
        assert_eq!(args.quantization_mode().unwrap(), "affine", "{family} mode");
    }
}

/// The sub-config omits `model_type`, so the helper supplies it. Without this
/// the required field would fail deserialization.
#[test]
fn supplies_the_missing_model_type_for_the_sub_config() {
    let full = full_config(None, None);

    for family in FAMILIES {
        let args = deepseekocr_language_args(&full, family)
            .unwrap_or_else(|e| panic!("{family} language_config must parse: {e}"));
        assert_eq!(args.model_type, "deepseek", "{family} model_type");
    }
}

/// A partially declared block resolves per key rather than failing to
/// deserialize, because `QuantizationArgs` keeps all three fields optional.
/// An 8-bit export that names only `bits` still loads, and the unnamed
/// `group_size` falls back.
#[test]
fn a_partial_quantization_block_resolves_per_key() {
    let full = full_config(Some(json!({"bits": 8})), None);

    for family in FAMILIES {
        let args = deepseekocr_language_args(&full, family)
            .unwrap_or_else(|e| panic!("{family} language_config must parse: {e}"));
        assert_eq!(args.group_size(), 64, "{family} group_size");
        assert_eq!(args.bits(), 8, "{family} bits");
    }
}

/// A mode MLX cannot parse is rejected at the point it is read rather than
/// stored and handed to a kernel (#973). The inherited block is the route that
/// carries it here.
#[test]
fn an_unparseable_inherited_mode_is_rejected() {
    let full = full_config(
        Some(json!({"group_size": 64, "bits": 4, "mode": "Affine"})),
        None,
    );

    for family in FAMILIES {
        let args = deepseekocr_language_args(&full, family)
            .unwrap_or_else(|e| panic!("{family} language_config must parse: {e}"));
        let err = args
            .quantization_mode()
            .expect_err("a misspelled mode must not resolve");
        assert!(
            err.contains("quantization.mode"),
            "{family} error should name the field: {err}"
        );
    }
}

/// A missing `language_config` is still an error, and the message still names
/// the loader that asked.
#[test]
fn a_missing_language_config_names_the_family() {
    let full = json!({ "model_type": "deepseekocr" });

    for family in FAMILIES {
        let err = deepseekocr_language_args(&full, family)
            .expect_err("a config without language_config must not parse")
            .to_string();
        assert!(err.contains(family), "error should name {family}: {err}");
    }
}

/// The Unlimited-OCR ring-cache window reads through the untouched
/// `full_config`, so pulling the quantization fixup into a shared helper did
/// not change which key it comes from.
#[test]
fn unlimited_ocr_window_reads_the_declared_sliding_window() {
    let mut full = full_config(None, None);
    full["language_config"]["sliding_window_size"] = json!(512);
    assert_eq!(unlimited_ocr_sliding_window(&full), 512);
}

/// Undeclared falls back, and a non-positive declaration is clamped rather than
/// producing a degenerate cache.
#[test]
fn unlimited_ocr_window_falls_back_and_clamps() {
    let full = full_config(None, None);
    assert_eq!(
        unlimited_ocr_sliding_window(&full),
        super::DEFAULT_SLIDING_WINDOW
    );

    let mut zero = full_config(None, None);
    zero["language_config"]["sliding_window_size"] = json!(0);
    assert_eq!(unlimited_ocr_sliding_window(&zero), 1);
}

/// Unlimited-OCR's released CLIP encoder layers normalize at the PyTorch
/// default eps 1e-5 (mlx-vlm `unlimited_ocr/config.py`,
/// `VisionConfig.layer_norm_eps`; issue #3235). Neither `baidu/Unlimited-OCR`
/// nor `mlx-community/Unlimited-OCR-4bit` declares `vision_config.layer_norm_eps`,
/// so the loader hardcodes it the way upstream does.
#[test]
fn unlimited_ocr_clip_uses_layer_norm_eps_1e5() {
    let config = unlimited_ocr_clip_config(&json!({"vision_config": {}}));
    assert_eq!(config.layer_norm_eps, 1e-5);
    // The geometry is the DeepSeek-OCR encoder's.
    let base = deepseekocr_clip_config(&json!({}));
    assert_eq!(config.hidden_size, base.hidden_size);
    assert_eq!(config.num_heads, base.num_heads);
    assert_eq!(config.num_layers, base.num_layers);
    assert_eq!(config.pos_grid, base.pos_grid);
}

/// DeepSeek-OCR's CLIP encoder layers normalize at eps 1e-5: the checkpoint's
/// `deepencoder.py` sets `layernorm_epsilon = 1e-5`, mlx-vlm's
/// `deepseekocr/config.py` defaults to it since c6a0d788
/// (`test_deepseek_ocr_clip_norm_default`), and `config.json` declares none.
/// The `ClipConfig` default carries the same value, so the encoder parity test
/// that builds from it runs what the loader runs.
#[test]
fn deepseekocr_clip_uses_layer_norm_eps_1e5() {
    // The shape of the released `mlx-community/DeepSeek-OCR-4bit`
    // `vision_config`: no `layer_norm_eps` key.
    let released = json!({"vision_config": {
        "model_name": "deeplip_b_l",
        "model_type": "vision",
        "width": {"clip-l-14-224": {"heads": 16, "layers": 24, "width": 1024}},
    }});
    assert_eq!(deepseekocr_clip_config(&released).layer_norm_eps, 1e-5);
    assert_eq!(deepseekocr_clip_config(&json!({})).layer_norm_eps, 1e-5);
    assert_eq!(ClipConfig::default().layer_norm_eps, 1e-5);
}

/// A declared `vision_config.layer_norm_eps` overrides the default for both
/// loaders, as mlx-vlm's `VisionConfig.from_dict` does; a value that is not a
/// positive finite number falls back to the default.
#[test]
fn clip_layer_norm_eps_follows_declared_vision_config() {
    let declared = json!({"vision_config": {"layer_norm_eps": 1e-6}});
    assert_eq!(deepseekocr_clip_config(&declared).layer_norm_eps, 1e-6);
    assert_eq!(unlimited_ocr_clip_config(&declared).layer_norm_eps, 1e-6);
    for bad in [json!(0.0), json!(-1e-5), json!("1e-6"), json!(null)] {
        let config = json!({"vision_config": {"layer_norm_eps": bad}});
        assert_eq!(deepseekocr_clip_config(&config).layer_norm_eps, 1e-5);
        assert_eq!(unlimited_ocr_clip_config(&config).layer_norm_eps, 1e-5);
    }
}

#[test]
fn unlimited_ocr2_config_selects_dash_and_16_tiles() {
    use super::{DeepSeekOcrProcessor, is_dash_config};

    let mut full = full_config(None, None);
    assert!(!is_dash_config(&full));
    // The current v1 processor follows upstream's max_crops of 32.
    assert_eq!(DeepSeekOcrProcessor::unlimited_ocr(&full).max_tiles, 32);
    let sparse =
        json!({"training_stage": "dash", "use_sparse_attention": true, "dash_stage0": "head_cls"});
    full["language_config"]["sparse_attention_config"] = sparse.clone();
    assert!(is_dash_config(&full));
    assert_eq!(DeepSeekOcrProcessor::unlimited_ocr(&full).max_tiles, 16);

    // The top-level config takes precedence over the nested fallback.
    full["sparse_attention_config"] = json!({"training_stage": "sft"});
    assert!(!is_dash_config(&full));
    full["sparse_attention_config"] = sparse;
    assert!(is_dash_config(&full));
    assert_eq!(DeepSeekOcrProcessor::unlimited_ocr(&full).max_tiles, 16);
}

#[test]
fn dash_stage0_other_than_head_cls_is_rejected() {
    let mut full = full_config(None, None);
    full["sparse_attention_config"] = json!({"training_stage": "dash", "dash_stage0": "indexer"});
    let err = super::DashParams::from_config(&full, 12, 128).unwrap_err();
    assert!(err.contains("dash_stage0"), "{err}");
}

#[test]
fn unlimited_ocr2_missing_router_weight_names_the_layer_and_key() {
    let err = super::load_dash_router(&super::WeightMap::new(), 3, 128, 1280, (64, 4))
        .err()
        .expect("a missing DASH router is a load error");
    assert!(
        err.to_string()
            .contains("model.layers.3.self_attn.dash_router.q_proj.weight")
    );
}
