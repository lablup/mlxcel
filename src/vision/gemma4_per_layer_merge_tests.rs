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

//! Gemma 4 per-layer inputs at media positions (issue #4273 item 3).
//!
//! The per-layer input of a row is `(project(embedding) + table[id]) / sqrt(2)`,
//! with the merged embedding (media features already scattered) and id 0 at
//! media positions. The text model's forward does the projection, so the
//! embedding path must hand it the table rows alone. Projecting there as well,
//! from the text embeddings or from the merged ones, counts the projection
//! twice on every row of a media prompt, text rows included.
//!
//! Each test runs a tiny synthetic Gemma 4 VLM / Unified model through its
//! embedding path and its prefill, and compares the logits with the same text
//! model given the merged embeddings and the token ids with media positions set
//! to 0, where the forward builds the whole per-layer input itself.

use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::streams::DefaultDeviceGuard;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::encoders::gemma4::{Gemma4VisionConfig, Gemma4VisionModel};
use super::encoders::gemma4_unified::Gemma4UnifiedVisionEmbedder;
use super::gemma4_multimodal_embedder::Gemma4MultimodalEmbedder;
use super::gemma4_unified::Gemma4UnifiedModel;
use super::gemma4_unified_config::Gemma4UnifiedVisionConfig;
use super::gemma4_vl::Gemma4VLModel;
use super::processors::gemma4::{Gemma4ImageInput, Gemma4Processor};
use super::processors::gemma4_unified::{Gemma4UnifiedImageInput, Gemma4UnifiedProcessor};

const HIDDEN: usize = 4;
const VISION_HIDDEN: usize = 8;
const UNIFIED_EMBED: usize = 8;
const IMAGE_TOKEN: i32 = 6;
const AUDIO_TOKEN: i32 = 7;
/// Image soft tokens for a 2x2 patch grid at pooling 1.
const IMAGE_TOKENS: usize = 4;
/// Mel frames; the two stride-2 SSCP convs turn 128 frames into 32 tokens.
const MEL_T: usize = 128;

struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (self.0 >> 33) as u32;
        (bits as f32 / (1u32 << 31) as f32) * 2.0 - 1.0
    }

    fn values(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.next_f32() * scale).collect()
    }

    fn insert(&mut self, weights: &mut WeightMap, name: &str, shape: &[i32], scale: f32) {
        let count: usize = shape.iter().map(|&d| d as usize).product();
        let values = self.values(count, scale);
        weights.insert(
            name.to_string(),
            mlxcel_core::from_slice_f32(&values, shape),
        );
    }
}

fn insert_const(weights: &mut WeightMap, name: &str, shape: &[i32], value: f32) {
    weights.insert(
        name.to_string(),
        mlxcel_core::full_f32(shape, value, mlxcel_core::dtype::FLOAT32),
    );
}

fn cpu_guard() -> (
    DefaultDeviceGuard,
    crate::models::embedding_test_support::MlxTestGuard,
) {
    let lock = crate::models::embedding_test_support::mlx_test_guard();
    let device = DefaultDeviceGuard::cpu();
    (device, lock)
}

fn tiny_vision_config() -> Gemma4VisionConfig {
    serde_json::from_value(serde_json::json!({
        "model_type": "gemma4_vision",
        "hidden_size": VISION_HIDDEN,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "patch_size": 2,
        "pooling_kernel_size": 1,
        "position_embedding_size": 4,
        "standardize": false,
    }))
    .unwrap()
}

/// Weights for one tiny Gemma 4 vision tower under `prefix`.
fn insert_vision_tower(weights: &mut WeightMap, rng: &mut Lcg, prefix: &str) {
    const PATCH: usize = 2;
    const HEAD_DIM: usize = 4;
    rng.insert(
        weights,
        &format!("{prefix}.patch_embedder.input_proj.weight"),
        &[VISION_HIDDEN as i32, (3 * PATCH * PATCH) as i32],
        0.2,
    );
    rng.insert(
        weights,
        &format!("{prefix}.patch_embedder.position_embedding_table"),
        &[2, 4, VISION_HIDDEN as i32],
        0.1,
    );
    let layer = format!("{prefix}.encoder.layers.0");
    for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        rng.insert(
            weights,
            &format!("{layer}.self_attn.{projection}.linear.weight"),
            &[VISION_HIDDEN as i32, VISION_HIDDEN as i32],
            0.2,
        );
    }
    for norm in ["q_norm", "k_norm"] {
        insert_const(
            weights,
            &format!("{layer}.self_attn.{norm}.weight"),
            &[HEAD_DIM as i32],
            1.0,
        );
    }
    for norm in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ] {
        insert_const(
            weights,
            &format!("{layer}.{norm}.weight"),
            &[VISION_HIDDEN as i32],
            1.0,
        );
    }
    for (name, out, inp) in [
        ("gate_proj", 16, VISION_HIDDEN),
        ("up_proj", 16, VISION_HIDDEN),
        ("down_proj", VISION_HIDDEN, 16),
    ] {
        rng.insert(
            weights,
            &format!("{layer}.mlp.{name}.linear.weight"),
            &[out as i32, inp as i32],
            0.2,
        );
    }
}

/// Weights for one tiny Gemma 4 Conformer audio tower under `prefix`
/// (`hidden_size = 4`, one block, 128-mel frames -> 32 tokens).
fn insert_audio_tower(weights: &mut WeightMap, rng: &mut Lcg, prefix: &str) {
    // SSCP: two stride-2 convs, 2 channels each, 128x128 mel -> 32x32x2 = 2048.
    let mut conv = |weights: &mut WeightMap, name: &str, shape: &[i32]| {
        rng.insert(weights, name, shape, 0.05);
    };
    conv(
        weights,
        &format!("{prefix}.subsample_conv_projection.layer0.conv.weight"),
        &[2, 3, 3, 1],
    );
    insert_const(
        weights,
        &format!("{prefix}.subsample_conv_projection.layer0.norm.weight"),
        &[2],
        1.0,
    );
    conv(
        weights,
        &format!("{prefix}.subsample_conv_projection.layer1.conv.weight"),
        &[2, 3, 3, 2],
    );
    insert_const(
        weights,
        &format!("{prefix}.subsample_conv_projection.layer1.norm.weight"),
        &[2],
        1.0,
    );
    // Flattened 32 * 2 = 64 -> hidden 4.
    rng.insert(
        weights,
        &format!("{prefix}.subsample_conv_projection.input_proj_linear.weight"),
        &[HIDDEN as i32, 64],
        0.05,
    );

    let block = format!("{prefix}.layers.0");
    for ffw in ["feed_forward1", "feed_forward2"] {
        insert_const(
            weights,
            &format!("{block}.{ffw}.pre_layer_norm.weight"),
            &[HIDDEN as i32],
            1.0,
        );
        rng.insert(
            weights,
            &format!("{block}.{ffw}.ffw_layer_1.linear.weight"),
            &[8, HIDDEN as i32],
            0.05,
        );
        rng.insert(
            weights,
            &format!("{block}.{ffw}.ffw_layer_2.linear.weight"),
            &[HIDDEN as i32, 8],
            0.05,
        );
        insert_const(
            weights,
            &format!("{block}.{ffw}.post_layer_norm.weight"),
            &[HIDDEN as i32],
            1.0,
        );
    }

    let attn = format!("{block}.self_attn");
    for projection in ["q_proj", "k_proj", "v_proj", "post"] {
        rng.insert(
            weights,
            &format!("{attn}.{projection}.linear.weight"),
            &[HIDDEN as i32, HIDDEN as i32],
            0.05,
        );
    }
    insert_const(weights, &format!("{attn}.per_dim_scale"), &[2], 0.0);
    rng.insert(
        weights,
        &format!("{attn}.relative_k_proj.weight"),
        &[4, 4],
        0.05,
    );

    let lconv = format!("{block}.lconv1d");
    insert_const(
        weights,
        &format!("{lconv}.pre_layer_norm.weight"),
        &[HIDDEN as i32],
        1.0,
    );
    rng.insert(
        weights,
        &format!("{lconv}.linear_start.linear.weight"),
        &[8, HIDDEN as i32],
        0.05,
    );
    rng.insert(
        weights,
        &format!("{lconv}.depthwise_conv1d.weight"),
        &[HIDDEN as i32, 5, 1],
        0.05,
    );
    insert_const(
        weights,
        &format!("{lconv}.conv_norm.weight"),
        &[HIDDEN as i32],
        1.0,
    );
    rng.insert(
        weights,
        &format!("{lconv}.linear_end.linear.weight"),
        &[HIDDEN as i32, HIDDEN as i32],
        0.05,
    );

    for norm in ["norm_pre_attn", "norm_post_attn", "norm_out"] {
        insert_const(
            weights,
            &format!("{block}.{norm}.weight"),
            &[HIDDEN as i32],
            1.0,
        );
    }
}

fn tiny_audio_config() -> crate::audio::AudioConfig {
    serde_json::from_value(serde_json::json!({
        "hidden_size": HIDDEN,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "conv_kernel_size": 5,
        "attention_chunk_size": 12,
        "attention_context_left": 13,
        "attention_context_right": 0,
        "output_proj_dims": null,
        "rms_norm_eps": 1e-6,
    }))
    .unwrap()
}

fn build_vl_model(with_audio: bool) -> Gemma4VLModel {
    let mut weights = WeightMap::new();
    let mut rng = Lcg(0x51A7_0000_0000_0001);
    insert_vision_tower(&mut weights, &mut rng, "vision_tower");
    rng.insert(
        &mut weights,
        "embed_vision.embedding_projection.weight",
        &[HIDDEN as i32, VISION_HIDDEN as i32],
        0.2,
    );
    if with_audio {
        insert_audio_tower(&mut weights, &mut rng, "audio_tower");
        rng.insert(
            &mut weights,
            "embed_audio.embedding_projection.weight",
            &[HIDDEN as i32, HIDDEN as i32],
            0.2,
        );
    }
    let tower =
        Gemma4VisionModel::from_weights(&weights, "vision_tower", &tiny_vision_config(), 64, 4)
            .expect("tiny vision tower loads");
    let embed_vision = Gemma4MultimodalEmbedder::from_weights(
        &weights,
        "embed_vision",
        VISION_HIDDEN,
        1e-6,
        64,
        4,
    )
    .expect("tiny vision embedder loads");
    let processor = Gemma4Processor::new(2, IMAGE_TOKENS, 1);
    let mut model = Gemma4VLModel::new(
        crate::models::gemma4_tests::build_per_layer_fixture_wrapper(),
        tower,
        embed_vision,
        processor,
        IMAGE_TOKEN,
        0,
        1,
    );
    if with_audio {
        let audio_tower = crate::audio::AudioEncoder::from_weights(
            &weights,
            "audio_tower",
            &tiny_audio_config(),
            64,
            4,
        )
        .expect("tiny audio tower loads");
        let embed_audio =
            Gemma4MultimodalEmbedder::from_weights(&weights, "embed_audio", HIDDEN, 1e-6, 64, 4)
                .expect("tiny audio embedder loads");
        model.set_audio(audio_tower, embed_audio, AUDIO_TOKEN, 0, 1);
    }
    model
}

fn image_input(seed: f32) -> Gemma4ImageInput {
    let count = 3 * 4 * 4;
    let values: Vec<f32> = (0..count)
        .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.5)
        .collect();
    Gemma4ImageInput {
        pixel_values: mlxcel_core::from_slice_f32(&values, &[1, 3, 4, 4]),
        patch_grid: (2, 2),
        num_soft_tokens: IMAGE_TOKENS,
    }
}

fn audio_features(seed: f32) -> UniquePtr<MlxArray> {
    let count = MEL_T * 128;
    let values: Vec<f32> = (0..count)
        .map(|i| ((i as f32 * 0.11 + seed).sin()) * 0.5)
        .collect();
    mlxcel_core::from_slice_f32(&values, &[1, MEL_T as i32, 128])
}

fn values(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&array);
    mlxcel_core::utils::array_to_vec_f32(&array)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

/// Prefill `model` with the merged `embeds` (consuming the per-layer inputs
/// its embedding path parked) and check every row's logits against the text
/// model run on the same embeddings with media ids replaced by 0. Returns the
/// logits.
fn assert_prefill_matches_reference(
    model: &impl LanguageModel,
    ids: &[i32],
    embeds: &MlxArray,
) -> Vec<f32> {
    let input_ids = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
    // The model owns its caches, so a second prompt needs a fresh set.
    model.reset_runtime_state();
    let mut caches = model.make_caches();
    let got = values(&model.forward_with_embeddings(&input_ids, Some(embeds), &mut caches, None));

    let text_ids: Vec<i32> = ids
        .iter()
        .map(|&id| match id {
            IMAGE_TOKEN | AUDIO_TOKEN => 0,
            id => id,
        })
        .collect();
    let text_ids = mlxcel_core::from_slice_i32(&text_ids, &[1, ids.len() as i32]);
    let reference = crate::models::gemma4_tests::build_per_layer_fixture_wrapper();
    let expected = values(&reference.forward_with_inputs_and_sequence_id(
        &text_ids,
        Some(embeds),
        None,
        None,
        None,
    ));

    assert!(got.iter().all(|value| value.is_finite()));
    let diff = max_abs_diff(&got, &expected);
    assert!(
        diff < 1e-6,
        "per-layer inputs of the media prompt differ from (project(merged) + table) / sqrt(2): max logit difference {diff}"
    );
    got
}

#[test]
fn vl_image_prompt_projects_merged_embeddings_once() {
    let _cpu = cpu_guard();
    let model = build_vl_model(false);
    let mut ids = vec![2];
    ids.extend(std::iter::repeat_n(IMAGE_TOKEN, IMAGE_TOKENS));
    ids.push(3);
    let input_ids = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);

    let logits = [0.0f32, 1.7].map(|seed| {
        let embeds = model.get_input_embeddings(&input_ids, &[image_input(seed)]);
        assert_prefill_matches_reference(&model, &ids, &embeds.inputs_embeds)
    });
    assert!(
        max_abs_diff(&logits[0], &logits[1]) > 1e-5,
        "logits did not change when the image features changed"
    );
}

/// The embedding path parks the bare table rows, with media positions read as
/// id 0, and a prompt without media then gives the logits of the token path.
#[test]
fn vl_embedding_path_parks_unprojected_table_rows() {
    let _cpu = cpu_guard();
    let model = build_vl_model(false);
    let plain = crate::models::gemma4_tests::build_per_layer_fixture_wrapper();
    let table_rows = |ids: &[i32]| {
        let ids = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
        values(&plain.get_per_layer_inputs(&ids).expect("fixture table"))
    };
    let parked = |raw_id: u64| {
        let seq = SequenceId::from_raw(raw_id);
        model.bind_per_layer_inputs_to_sequence(seq);
        values(
            &model
                .take_per_layer_inputs_for_sequence(seq)
                .expect("per-layer inputs must be parked for a PLE backbone"),
        )
    };

    let image_ids = [2, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 3];
    let input_ids = mlxcel_core::from_slice_i32(&image_ids, &[1, image_ids.len() as i32]);
    model.get_input_embeddings(&input_ids, &[image_input(0.0)]);
    assert_eq!(parked(500), table_rows(&[2, 0, 0, 0, 0, 3]));

    let ids = [2, 3, 4, 5];
    let input_ids = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    model.get_input_embeddings(&input_ids, &[]);
    assert_eq!(parked(501), table_rows(&ids));

    let embeds = model.get_input_embeddings(&input_ids, &[]);
    let got = assert_prefill_matches_reference(&model, &ids, &embeds.inputs_embeds);
    let mut caches = plain.make_caches();
    let expected = values(&plain.forward(&input_ids, &mut caches, None));
    let diff = max_abs_diff(&got, &expected);
    assert!(diff < 1e-6, "max logit difference {diff}");
}

#[test]
fn vl_audio_prompt_projects_merged_embeddings_once() {
    let _cpu = cpu_guard();
    let model = build_vl_model(true);
    // 128 frames -> 32 audio tokens.
    let mut ids = vec![2];
    ids.extend(std::iter::repeat_n(AUDIO_TOKEN, 32));
    ids.push(3);
    let input_ids = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);

    let logits = [0.0f32, 2.3].map(|seed| {
        let audio = audio_features(seed);
        let mask = mlxcel_core::zeros(&[1, MEL_T as i32], mlxcel_core::dtype::BOOL);
        let embeds = model
            .get_input_embeddings_with_audio(&input_ids, &[], Some(&audio), Some(&mask))
            .expect("audio embedding path succeeds");
        assert_prefill_matches_reference(&model, &ids, &embeds.inputs_embeds)
    });
    assert!(
        max_abs_diff(&logits[0], &logits[1]) > 1e-5,
        "logits did not change when the audio features changed"
    );
}

fn build_unified_model() -> Gemma4UnifiedModel {
    let mut weights = WeightMap::new();
    let mut rng = Lcg(0x51A7_0000_0000_0002);
    let prefix = "vision_embedder";
    rng.insert(
        &mut weights,
        &format!("{prefix}.patch_ln1.weight"),
        &[3],
        0.5,
    );
    insert_const(&mut weights, &format!("{prefix}.patch_ln1.bias"), &[3], 0.0);
    rng.insert(
        &mut weights,
        &format!("{prefix}.patch_dense.weight"),
        &[UNIFIED_EMBED as i32, 3],
        0.2,
    );
    rng.insert(
        &mut weights,
        &format!("{prefix}.patch_ln2.weight"),
        &[UNIFIED_EMBED as i32],
        0.5,
    );
    insert_const(
        &mut weights,
        &format!("{prefix}.patch_ln2.bias"),
        &[UNIFIED_EMBED as i32],
        0.0,
    );
    rng.insert(
        &mut weights,
        &format!("{prefix}.pos_embedding"),
        &[4, 2, UNIFIED_EMBED as i32],
        0.1,
    );
    rng.insert(
        &mut weights,
        &format!("{prefix}.pos_norm.weight"),
        &[UNIFIED_EMBED as i32],
        0.5,
    );
    insert_const(
        &mut weights,
        &format!("{prefix}.pos_norm.bias"),
        &[UNIFIED_EMBED as i32],
        0.0,
    );
    rng.insert(
        &mut weights,
        "embed_vision.embedding_projection.weight",
        &[HIDDEN as i32, UNIFIED_EMBED as i32],
        0.2,
    );
    let config: Gemma4UnifiedVisionConfig = serde_json::from_value(serde_json::json!({
        "model_patch_size": 1,
        "mm_embed_dim": UNIFIED_EMBED,
        "mm_posemb_size": 4,
        "num_soft_tokens": 2,
        "output_proj_dims": UNIFIED_EMBED,
        "rms_norm_eps": 1e-6,
    }))
    .unwrap();
    let embedder = Gemma4UnifiedVisionEmbedder::from_weights(&weights, prefix, &config, 64, 4)
        .expect("tiny unified vision embedder loads");
    let embed_vision = Gemma4MultimodalEmbedder::from_weights(
        &weights,
        "embed_vision",
        UNIFIED_EMBED,
        1e-6,
        64,
        4,
    )
    .expect("tiny unified vision embedder loads");
    Gemma4UnifiedModel::new(
        crate::models::gemma4_tests::build_per_layer_fixture_wrapper(),
        embedder,
        embed_vision,
        Gemma4UnifiedProcessor::new(1, 2, 1),
        IMAGE_TOKEN,
        IMAGE_TOKEN,
        0,
        1,
    )
}

fn unified_image_input(seed: f32) -> Gemma4UnifiedImageInput {
    // patch_dim = model_patch_size^2 * 3 = 3, two real soft tokens.
    let values: Vec<f32> = (0..6)
        .map(|i| ((i as f32 * 0.7 + seed).sin()) * 0.5)
        .collect();
    let positions: Vec<i32> = vec![0, 0, 1, 0];
    Gemma4UnifiedImageInput {
        patches: mlxcel_core::from_slice_f32(&values, &[2, 3]),
        positions: mlxcel_core::from_slice_i32(&positions, &[2, 2]),
        num_soft_tokens: 2,
    }
}

#[test]
fn unified_image_prompt_projects_merged_embeddings_once() {
    let _cpu = cpu_guard();
    let model = build_unified_model();
    let ids = [2, IMAGE_TOKEN, IMAGE_TOKEN, 3];
    let input_ids = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);

    let logits = [0.0f32, 1.3].map(|seed| {
        let embeds = model.get_input_embeddings(&input_ids, &[unified_image_input(seed)]);
        assert_prefill_matches_reference(&model, &ids, &embeds.inputs_embeds)
    });
    assert!(
        max_abs_diff(&logits[0], &logits[1]) > 1e-5,
        "logits did not change when the image features changed"
    );
}

#[test]
fn vl_without_per_layer_table_sets_no_per_layer_inputs() {
    let _cpu = cpu_guard();
    let mut weights = WeightMap::new();
    let mut rng = Lcg(0x51A7_0000_0000_0003);
    insert_vision_tower(&mut weights, &mut rng, "vision_tower");
    rng.insert(
        &mut weights,
        "embed_vision.embedding_projection.weight",
        &[HIDDEN as i32, VISION_HIDDEN as i32],
        0.2,
    );
    let tower =
        Gemma4VisionModel::from_weights(&weights, "vision_tower", &tiny_vision_config(), 64, 4)
            .unwrap();
    let embed_vision = Gemma4MultimodalEmbedder::from_weights(
        &weights,
        "embed_vision",
        VISION_HIDDEN,
        1e-6,
        64,
        4,
    )
    .unwrap();
    // The 1-layer fixture has `hidden_size_per_layer_input == 0`.
    let model = Gemma4VLModel::new(
        crate::models::gemma4_tests::build_synthetic_wrapper(),
        tower,
        embed_vision,
        Gemma4Processor::new(2, IMAGE_TOKENS, 1),
        IMAGE_TOKEN,
        0,
        1,
    );
    let mut ids = vec![2];
    ids.extend(std::iter::repeat_n(IMAGE_TOKEN, IMAGE_TOKENS));
    let input_ids = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let images = [image_input(0.0)];
    model.get_input_embeddings(&input_ids, &images);
    let seq = SequenceId::from_raw(400);
    model.bind_per_layer_inputs_to_sequence(seq);
    assert!(model.take_per_layer_inputs_for_sequence(seq).is_none());
}

/// #4273 item 2: a `gemma4` VL checkpoint whose `use_bidirectional_attention`
/// is `"vision"` passes vision block ids from `forward_layer_state` to the text
/// model, so the sliding layers open the image block during prefill.
#[test]
fn vl_bidirectional_vision_passes_block_ids_from_forward_layer_state() {
    let _cpu = cpu_guard();
    let run = |bidirectional: bool| -> Vec<f32> {
        let mut weights = WeightMap::new();
        let mut rng = Lcg(0x4273_0000_0000_0001);
        insert_vision_tower(&mut weights, &mut rng, "vision_tower");
        rng.insert(
            &mut weights,
            "embed_vision.embedding_projection.weight",
            &[HIDDEN as i32, VISION_HIDDEN as i32],
            0.2,
        );
        let tower =
            Gemma4VisionModel::from_weights(&weights, "vision_tower", &tiny_vision_config(), 64, 4)
                .expect("tiny vision tower loads");
        let embed_vision = Gemma4MultimodalEmbedder::from_weights(
            &weights,
            "embed_vision",
            VISION_HIDDEN,
            1e-6,
            64,
            4,
        )
        .expect("tiny vision embedder loads");
        let text = if bidirectional {
            crate::models::gemma4_tests::build_vision_bidirectional_fixture_wrapper()
        } else {
            crate::models::gemma4_tests::build_per_layer_fixture_wrapper()
        };
        let model = Gemma4VLModel::new(
            text,
            tower,
            embed_vision,
            Gemma4Processor::new(2, IMAGE_TOKENS, 1),
            IMAGE_TOKEN,
            0,
            1,
        );
        assert_eq!(
            model.use_bidirectional_vision, bidirectional,
            "the fixture's use_bidirectional_attention == \"vision\" must arm the overlay"
        );

        let mut ids = vec![2];
        ids.extend(std::iter::repeat_n(IMAGE_TOKEN, IMAGE_TOKENS));
        ids.push(3);
        let input_ids = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
        let embeds = model
            .get_input_embeddings(&input_ids, &[image_input(0.0)])
            .inputs_embeds;
        let request = mlxcel_core::cache::LayerStateForward::tokens(&input_ids)
            .with_embeddings(Some(&embeds));
        let mut rows = model.make_layer_state().expect("layer state");
        let mut row_slices: Vec<&mut [mlxcel_core::cache::LayerState]> = vec![&mut rows[..]];
        let out = LanguageModel::forward_layer_state(&model, &request, &mut row_slices)
            .expect("layer-state forward succeeds");
        values(&out)
    };

    let overlaid = run(true);
    let causal = run(false);
    assert!(
        max_abs_diff(&overlaid, &causal) > 1e-6,
        "bidirectional vision forward must differ from the causal one"
    );
}
