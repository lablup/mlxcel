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

//! `nemotron_h_mtp` drafter tests (issue #3260): the head-only load from a
//! target checkpoint, upstream sanitize semantics on both tensor layouts,
//! config refusals, and the stateful prefill / draft / accept lifecycle.

use std::path::Path;

use serde_json::{Value, json};

use mlxcel_core::drafter::{Drafter, DrafterError, DrafterKind};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::layers::{KVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::NemotronHMtpDraftModel;
use crate::models::embedding_test_support::{Rng, mlx_test_guard, write_f32_safetensors};
use crate::models::nemotron_h_mtp_config::NemotronHMtpConfig;

const HIDDEN: i32 = 8;
const VOCAB: i32 = 16;
const EXPERTS: i32 = 4;

type Tensor = (String, Vec<i32>, Vec<f32>);

/// The target text config of a tiny Nemotron 3.5 Super VL: a Mamba / attention
/// / MoE target whose head is attention plus a LatentMoE block.
fn text_config() -> Value {
    json!({
        "model_type": "nemotron_h",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "mamba_num_heads": 2,
        "mamba_head_dim": 4,
        "ssm_state_size": 32,
        "conv_kernel": 4,
        "n_groups": 1,
        "moe_intermediate_size": 6,
        "moe_latent_size": 4,
        "moe_shared_expert_intermediate_size": 10,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "norm_topk_prob": true,
        "routed_scaling_factor": 1.0,
        "layers_block_type": ["mamba", "attention", "moe"],
        "mtp_layers_block_type": ["attention", "moe"],
        "num_nextn_predict_layers": 1,
    })
}

fn text_config_with(key: &str, value: Value) -> Value {
    let mut text = text_config();
    text[key] = value;
    text
}

/// The head's tensors in the stacked MLX layout, under bare names
/// (`layers.{i}.*`). Dense f32: the same names the released NVFP4 pack uses,
/// minus the `.scales` / `.weight_scale_2` planes of its quantized tensors.
fn stacked_head() -> Vec<Tensor> {
    let mut rng = Rng::new(3260);
    let ones = |name: &str| (name.to_string(), vec![HIDDEN], vec![1.0; HIDDEN as usize]);
    let mut dense = |name: &str, shape: &[i32], scale: f32| {
        let count: i32 = shape.iter().product();
        (
            name.to_string(),
            shape.to_vec(),
            rng.values(count as usize, scale),
        )
    };
    vec![
        dense("layers.0.eh_proj.weight", &[HIDDEN, 2 * HIDDEN], 0.2),
        ones("layers.0.enorm.weight"),
        ones("layers.0.hnorm.weight"),
        ones("layers.0.norm.weight"),
        dense("layers.0.mixer.q_proj.weight", &[HIDDEN, HIDDEN], 0.2),
        dense("layers.0.mixer.k_proj.weight", &[4, HIDDEN], 0.2),
        dense("layers.0.mixer.v_proj.weight", &[4, HIDDEN], 0.2),
        dense("layers.0.mixer.o_proj.weight", &[HIDDEN, HIDDEN], 0.2),
        ones("layers.1.norm.weight"),
        ones("layers.1.final_layernorm.weight"),
        dense("layers.1.mixer.fc1_latent_proj.weight", &[4, HIDDEN], 0.3),
        dense("layers.1.mixer.fc2_latent_proj.weight", &[HIDDEN, 4], 0.3),
        dense("layers.1.mixer.gate.weight", &[EXPERTS, HIDDEN], 0.5),
        dense(
            "layers.1.mixer.gate.e_score_correction_bias",
            &[EXPERTS],
            0.1,
        ),
        dense(
            "layers.1.mixer.shared_experts.up_proj.weight",
            &[10, HIDDEN],
            0.2,
        ),
        dense(
            "layers.1.mixer.shared_experts.down_proj.weight",
            &[HIDDEN, 10],
            0.2,
        ),
        dense(
            "layers.1.mixer.switch_mlp.fc1.weight",
            &[EXPERTS, 6, 4],
            0.3,
        ),
        dense(
            "layers.1.mixer.switch_mlp.fc2.weight",
            &[EXPERTS, 4, 6],
            0.3,
        ),
    ]
}

/// The same head in the native NVIDIA layout: one `experts.N.{up,down}_proj`
/// plane per expert in place of the stacked `switch_mlp` planes, and the
/// attention `k_scale` / `v_scale` sidecars MLX does not read.
fn native_head() -> Vec<Tensor> {
    let mut out = Vec::new();
    for (name, shape, values) in stacked_head() {
        let proj = match name.as_str() {
            "layers.1.mixer.switch_mlp.fc1.weight" => "up_proj",
            "layers.1.mixer.switch_mlp.fc2.weight" => "down_proj",
            _ => {
                out.push((name, shape, values));
                continue;
            }
        };
        let per_expert = values.len() / EXPERTS as usize;
        for expert in 0..EXPERTS as usize {
            out.push((
                format!("layers.1.mixer.experts.{expert}.{proj}.weight"),
                shape[1..].to_vec(),
                values[expert * per_expert..(expert + 1) * per_expert].to_vec(),
            ));
        }
    }
    out.push(("layers.0.mixer.k_scale".to_string(), vec![1], vec![0.5]));
    out.push(("layers.0.mixer.v_scale".to_string(), vec![1], vec![0.25]));
    out
}

fn weight_map(tensors: &[Tensor], rename: impl Fn(&str) -> String) -> WeightMap {
    tensors
        .iter()
        .map(|(name, shape, values)| (rename(name), mlxcel_core::from_slice_f32(values, shape)))
        .collect()
}

fn head_config() -> NemotronHMtpConfig {
    NemotronHMtpConfig::from_target_json(&json!({
        "model_type": "nemotron_h_omni",
        "llm_config": text_config(),
    }))
    .expect("head config")
}

fn values(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, dtype::FLOAT32);
    mlxcel_core::eval(&array);
    mlxcel_core::array_to_raw_bytes(&array)
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
        .collect()
}

struct MockTarget {
    embed: UnifiedEmbedding,
    lm_head: UnifiedLinear,
}

impl MockTarget {
    fn new(hidden: i32, vocab: i32) -> Self {
        let mut rng = Rng::new(77);
        let mut weights = WeightMap::new();
        rng.insert(&mut weights, "embed.weight", &[vocab, hidden], 0.5);
        rng.insert(&mut weights, "lm_head.weight", &[vocab, hidden], 0.5);
        Self {
            embed: UnifiedEmbedding::from_weights(&weights, "embed", 64, 4).expect("embedding"),
            lm_head: UnifiedLinear::from_weights(&weights, "lm_head", 64, 4).expect("head"),
        }
    }
}

impl LanguageModel for MockTarget {
    fn forward(
        &self,
        _input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        unreachable!("drafter tests do not invoke the target forward")
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        0
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        Vec::new()
    }

    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.embed.clone_shared())
    }

    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        Some(self.lm_head.clone_shared())
    }
}

fn greedy() -> SamplingConfig {
    SamplingConfig {
        temperature: 0.0,
        ..SamplingConfig::default()
    }
}

fn hidden_block(positions: i32, seed: u64) -> UniquePtr<MlxArray> {
    Rng::new(seed).tensor(&[1, positions, HIDDEN], 0.5)
}

fn bound(mut drafter: NemotronHMtpDraftModel) -> (NemotronHMtpDraftModel, MockTarget) {
    let target = MockTarget::new(HIDDEN, VOCAB);
    drafter.validate_target_compat(&target).expect("compatible");
    drafter.bind(&target).expect("bind");
    (drafter, target)
}

fn stacked_drafter() -> NemotronHMtpDraftModel {
    let config = head_config();
    let weights = NemotronHMtpDraftModel::sanitize_weights(
        weight_map(&stacked_head(), str::to_string),
        &config,
    )
    .expect("sanitize");
    NemotronHMtpDraftModel::from_weights(weights, config).expect("drafter")
}

/// Prefill a 4-token prompt and draft a block of 3: the two proposals.
fn draft_two(drafter: NemotronHMtpDraftModel) -> Vec<i32> {
    let (mut drafter, _target) = bound(drafter);
    drafter
        .prefill_from_target_hidden(&[3, 7, 11, 5], &hidden_block(4, 11), 9, &greedy())
        .expect("prefill");
    drafter.draft_block(9, None, 3, &greedy()).expect("draft")
}

/// The released Super VL layout: the head under `language_model.mtp.*` in
/// `mtp.safetensors`, the target's tensors in a shard the index points at.
/// That shard holds invalid bytes, so any attempt to open it fails the load.
fn write_target_checkpoint(dir: &Path, head: Option<Vec<Tensor>>) {
    std::fs::write(
        dir.join("config.json"),
        json!({"model_type": "nemotron_h_omni", "llm_config": text_config()}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.join("model-00001-of-00001.safetensors"),
        b"not a safetensors file",
    )
    .unwrap();
    let mut weight_map = serde_json::Map::new();
    for name in [
        "language_model.backbone.embeddings.weight",
        "language_model.backbone.layers.0.mixer.in_proj.weight",
        "language_model.lm_head.weight",
        "vision_model.radio_model.patch_generator.embedder.weight",
    ] {
        weight_map.insert(name.to_string(), json!("model-00001-of-00001.safetensors"));
    }
    if let Some(head) = head {
        let tensors: Vec<Tensor> = head
            .into_iter()
            .map(|(name, shape, values)| (format!("language_model.mtp.{name}"), shape, values))
            .collect();
        for (name, _, _) in &tensors {
            weight_map.insert(name.clone(), json!("mtp.safetensors"));
        }
        write_f32_safetensors(&dir.join("mtp.safetensors"), &tensors);
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        json!({"metadata": {}, "weight_map": weight_map}).to_string(),
    )
    .unwrap();
}

/// The split drafter layout: bare names, the drafter's own config.
fn write_split_drafter(dir: &Path, head: &[Tensor]) {
    std::fs::write(
        dir.join("config.json"),
        json!({"model_type": "nemotron_h_mtp", "block_size": 3, "text_config": text_config()})
            .to_string(),
    )
    .unwrap();
    write_f32_safetensors(&dir.join("model.safetensors"), head);
}

/// A target checkpoint with the head beside it builds the drafter, and the
/// filtered load never opens a target-only shard: that shard is not a
/// safetensors file at all. The binary-side factory auto-detects the head
/// with no `--draft-kind`, and the drafts are the split directory's.
#[test]
fn mtp_head_loads_only_mtp_tensors() {
    let _guard = mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    write_target_checkpoint(dir.path(), Some(stacked_head()));
    assert!(
        mlxcel_core::weights::load_weights_from_dir(dir.path()).is_err(),
        "the target shard must be unreadable for this test to mean anything"
    );
    let embedded = NemotronHMtpDraftModel::from_target_checkpoint(dir.path()).expect("head only");
    assert_eq!(embedded.configured_block_size(), Some(2));
    assert!(embedded.prefer_requested_block_size());
    assert_eq!(embedded.kind(), DrafterKind::Mtp);

    let (drafter, kind) =
        crate::models::drafter_loader::load_drafter(dir.path(), None).expect("factory");
    assert_eq!(kind, DrafterKind::Mtp);
    assert_eq!(drafter.configured_block_size(), Some(2));

    let split_dir = tempfile::tempdir().unwrap();
    write_split_drafter(split_dir.path(), &stacked_head());
    let (split, kind) =
        crate::models::drafter_loader::load_drafter(split_dir.path(), None).expect("split");
    assert_eq!(kind, DrafterKind::Mtp);
    assert_eq!(split.configured_block_size(), Some(3));
    let split = NemotronHMtpDraftModel::from_path(split_dir.path()).expect("split drafter");

    let from_target = draft_two(embedded);
    assert_eq!(from_target.len(), 2);
    assert_eq!(from_target, draft_two(split), "same head, same drafts");
    assert_eq!(from_target, draft_two(stacked_drafter()));
}

/// A checkpoint whose conversion dropped the head is refused by name.
#[test]
fn a_target_without_the_head_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    write_target_checkpoint(dir.path(), None);
    let err = NemotronHMtpDraftModel::from_target_checkpoint(dir.path()).expect_err("no head");
    assert!(
        matches!(err, DrafterError::WeightLoad { ref reason } if reason.contains("without an embedded MTP head")),
        "unexpected error: {err}"
    );
}

/// Upstream `sanitize`: the native layout's per-expert `experts.N.*` planes
/// and its `k_scale` / `v_scale` sidecars come out under exactly the names,
/// shapes and values of the stacked MLX layout, with either checkpoint prefix.
#[test]
fn native_layout_drops_kv_scales_and_stacks_experts() {
    let _guard = mlx_test_guard();
    let config = head_config();
    let stacked = NemotronHMtpDraftModel::sanitize_weights(
        weight_map(&stacked_head(), str::to_string),
        &config,
    )
    .expect("stacked layout");
    let mut names: Vec<&String> = stacked.keys().collect();
    names.sort();
    assert_eq!(names.len(), 18);
    assert!(
        names
            .iter()
            .all(|name| name.starts_with("backbone.layers."))
    );

    for prefix in ["", "mtp.", "language_model.mtp."] {
        let native = NemotronHMtpDraftModel::sanitize_weights(
            weight_map(&native_head(), |name| format!("{prefix}{name}")),
            &config,
        )
        .expect("native layout");
        let mut native_names: Vec<&String> = native.keys().collect();
        native_names.sort();
        assert_eq!(native_names, names, "prefix {prefix:?}");
        assert!(
            !native.keys().any(|key| {
                key.contains(".experts.") || key.ends_with(".k_scale") || key.ends_with(".v_scale")
            }),
            "prefix {prefix:?}"
        );
        for name in &names {
            assert_eq!(
                mlxcel_core::array_shape(&native[*name]),
                mlxcel_core::array_shape(&stacked[*name]),
                "{name}"
            );
            assert_eq!(values(&native[*name]), values(&stacked[*name]), "{name}");
        }
        let drafter = NemotronHMtpDraftModel::from_weights(native, config.clone()).expect("build");
        assert_eq!(draft_two(drafter), draft_two(stacked_drafter()));
    }
}

/// A head deeper than one layer and a pattern holding anything but attention
/// and MoE both fail at load, naming the field.
#[test]
fn refuses_wrong_pattern_and_depth() {
    let target = |text: Value| json!({"model_type": "nemotron_h_omni", "llm_config": text});

    let deep = text_config_with("num_nextn_predict_layers", json!(2));
    let err = NemotronHMtpConfig::from_target_json(&target(deep.clone())).expect_err("depth 2");
    assert!(
        err.contains("num_nextn_predict_layers") && err.contains('2'),
        "{err}"
    );
    let split = json!({"model_type": "nemotron_h_mtp", "text_config": deep});
    let err = NemotronHMtpConfig::from_json(&split).expect_err("depth 2, split");
    assert!(err.contains("num_nextn_predict_layers"), "{err}");

    let mut absent = text_config();
    absent
        .as_object_mut()
        .unwrap()
        .remove("num_nextn_predict_layers");
    let err = NemotronHMtpConfig::from_target_json(&target(absent)).expect_err("no depth");
    assert!(err.contains("num_nextn_predict_layers"), "{err}");

    let mamba = text_config_with("mtp_layers_block_type", json!(["attention", "mamba"]));
    let err = NemotronHMtpConfig::from_target_json(&target(mamba)).expect_err("mamba layer");
    assert!(
        err.contains("mtp_layers_block_type") && err.contains("\"M\""),
        "{err}"
    );

    let pattern = text_config_with("mtp_hybrid_override_pattern", json!("*M"));
    let err = NemotronHMtpConfig::from_target_json(&target(pattern)).expect_err("M in pattern");
    assert!(
        err.contains("mtp_hybrid_override_pattern") && err.contains("\"M\""),
        "{err}"
    );

    let mut none = text_config();
    none.as_object_mut()
        .unwrap()
        .remove("mtp_layers_block_type");
    let err = NemotronHMtpConfig::from_target_json(&target(none)).expect_err("no pattern");
    assert!(err.contains("mtp_layers_block_type"), "{err}");

    // The pattern wins over the block names, as upstream reads it; a text
    // checkpoint's root is its text config.
    let both = text_config_with("mtp_hybrid_override_pattern", json!(["*", "E"]));
    let config = NemotronHMtpConfig::from_target_json(&both).expect("root text config");
    assert_eq!(config.block_types.len(), 2);
    assert_eq!(config.text.num_hidden_layers, 2);
    assert_eq!((config.hidden_size(), config.vocab_size()), (8, 16));

    let wrong_type = json!({"model_type": "qwen4_exp_mtp", "text_config": text_config()});
    assert!(
        NemotronHMtpConfig::from_json(&wrong_type)
            .unwrap_err()
            .contains("model_type")
    );
    let no_text = json!({"model_type": "nemotron_h_mtp"});
    assert!(
        NemotronHMtpConfig::from_json(&no_text)
            .unwrap_err()
            .contains("text_config")
    );
}

/// A target of another width or vocabulary is refused before the bind, naming
/// the field; a hidden count that is not the token count is a draft error.
#[test]
fn refuses_a_target_whose_hidden_size_or_vocab_size_differs() {
    let _guard = mlx_test_guard();
    let drafter = stacked_drafter();
    let err = drafter
        .validate_target_compat(&MockTarget::new(HIDDEN + 2, VOCAB))
        .expect_err("hidden");
    assert!(
        matches!(err, DrafterError::BindFailed { ref reason } if reason.contains("hidden_size")),
        "{err}"
    );
    let err = drafter
        .validate_target_compat(&MockTarget::new(HIDDEN, VOCAB + 4))
        .expect_err("vocab");
    assert!(
        matches!(err, DrafterError::BindFailed { ref reason } if reason.contains("vocab_size")),
        "{err}"
    );

    let (mut drafter, _target) = bound(drafter);
    let err = drafter
        .prefill_from_target_hidden(&[3, 7, 11], &hidden_block(2, 5), 9, &greedy())
        .expect_err("two hidden states for three tokens");
    assert!(matches!(err, DrafterError::DraftFailed { .. }), "{err}");
}

#[test]
fn prefill_draft_and_accept_keep_the_cache_aligned_with_the_target() {
    let _guard = mlx_test_guard();
    let (mut drafter, target) = bound(stacked_drafter());
    let prompt = [3, 7, 11, 5, 9];
    drafter
        .prefill_from_target_hidden(&prompt, &hidden_block(5, 1), 13, &greedy())
        .expect("prefill");
    assert_eq!(drafter.state_probe(), (5, 5, 0, true));

    let drafts = drafter.draft_block(13, None, 4, &greedy()).expect("draft");
    assert_eq!(drafts.len(), 3, "block 4 is three proposals");
    // The seed came from the prefill; two steps appended in-round entries.
    assert_eq!(drafter.state_probe(), (7, 7, 2, false));

    // One accepted: keep one in-round entry, drop one, append the bonus.
    drafter
        .accept_verified_tokens(&hidden_block(4, 2), &drafts, 1, &[14], &greedy())
        .expect("accept");
    assert_eq!(drafter.state_probe(), (7, 7, 0, true));

    // Nothing accepted after a round that appended two entries: both go,
    // only the bonus is appended.
    let drafts = drafter.draft_block(14, None, 4, &greedy()).expect("draft");
    assert_eq!(drafter.state_probe().2, 2);
    drafter
        .accept_verified_tokens(&hidden_block(4, 3), &drafts, 0, &[15], &greedy())
        .expect("accept");
    assert_eq!(drafter.state_probe(), (8, 8, 0, true));

    // An empty cache re-anchors at the target's offset.
    drafter.reset(&target).expect("reset");
    assert_eq!(drafter.state_probe(), (0, 0, 0, false));
    drafter
        .set_shared_kv(mlxcel_core::drafter::SharedKv::new(&[]), 40, 39, 0)
        .expect("anchor");
    assert_eq!(drafter.state_probe().1, 40);
}

/// `eh_proj` must map `2 * hidden_size` to `hidden_size`; a head of another
/// width is refused at load with the tensor named. A quantized plane packs the
/// input dim, so only its output dim is compared.
#[cfg(feature = "cuda")]
#[test]
fn malformed_eh_proj_releases_stacked_experts_in_both_head_loaders() {
    use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
    use mlxcel_core::memory::{active_memory, cache_memory, peak_memory, reset_peak_memory};
    use mlxcel_core::{clear_memory_cache, synchronize_default};

    let _guard = mlx_test_guard();
    if !mlxcel_core::default_device_is_gpu() || gpu_backend_kind() != GpuBackendKind::Cuda {
        eprintln!("skipping: requires a CUDA default device");
        return;
    }
    const WIDTH: i32 = 32768;
    const PLANE: u64 = (EXPERTS * WIDTH * 4 * 4) as u64;
    for split in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let mut tensors = native_head();
        for (key, shape, values) in &mut tensors {
            if key == "layers.0.eh_proj.weight" {
                shape[1] = HIDDEN;
            } else if key.contains(".experts.") {
                shape[usize::from(key.ends_with("down_proj.weight"))] = WIDTH;
            }
            values.resize(shape.iter().product::<i32>() as usize, 0.0);
        }
        if split {
            write_split_drafter(path, &tensors);
        } else {
            write_target_checkpoint(path, Some(tensors));
        }
        synchronize_default();
        clear_memory_cache();
        let base = active_memory();
        reset_peak_memory();
        let err = if split {
            NemotronHMtpDraftModel::from_path(path)
        } else {
            NemotronHMtpDraftModel::from_target_checkpoint(path)
        }
        .expect_err("narrow eh_proj");
        synchronize_default();
        assert!(
            err.to_string().contains("eh_proj.weight has shape"),
            "{err}"
        );
        let peak = peak_memory().saturating_sub(base);
        assert!(peak >= 2 * PLANE, "split={split}: peak {peak}");
        let cached = cache_memory();
        assert!(cached < PLANE, "split={split}: cached {cached}");
    }
}

#[test]
fn refuses_an_eh_proj_of_the_wrong_shape() {
    let _guard = mlx_test_guard();
    let key = "backbone.layers.0.eh_proj.weight";
    let load_with = |shape: &[i32], quantized: bool| {
        let config = head_config();
        let mut weights = NemotronHMtpDraftModel::sanitize_weights(
            weight_map(&stacked_head(), str::to_string),
            &config,
        )
        .expect("sanitize");
        let count: i32 = shape.iter().product();
        weights.insert(
            key.to_string(),
            mlxcel_core::from_slice_f32(&vec![0.1; count as usize], shape),
        );
        if quantized {
            weights.insert(
                "backbone.layers.0.eh_proj.scales".to_string(),
                mlxcel_core::zeros(&[shape[0], 1], dtype::UINT8),
            );
        }
        NemotronHMtpDraftModel::from_weights(weights, config)
    };
    for (shape, quantized) in [
        (vec![HIDDEN, HIDDEN], false),
        (vec![HIDDEN + 2, 2 * HIDDEN], false),
        (vec![HIDDEN + 2, 4], true),
    ] {
        let err = load_with(&shape, quantized).expect_err("wrong eh_proj");
        assert!(
            matches!(err, DrafterError::WeightLoad { ref reason } if reason.contains("eh_proj.weight")),
            "{shape:?} quantized={quantized}: {err}"
        );
    }
}

/// `block_size` sizes the draft loop and the verify block, so it is capped.
#[test]
fn block_size_is_capped() {
    let split = |size: Value| json!({"model_type": "nemotron_h_mtp", "block_size": size, "text_config": text_config()});
    assert_eq!(
        NemotronHMtpConfig::from_json(&split(json!(16)))
            .expect("at the cap")
            .block_size,
        16
    );
    for bad in [json!(17), json!(1_000_000), json!(1)] {
        let err = NemotronHMtpConfig::from_json(&split(bad.clone())).expect_err("out of range");
        assert!(err.contains("block_size"), "{bad}: {err}");
    }
}

const PROMPT: [i32; 7] = [3, 7, 11, 5, 2, 8, 1];

fn prompt_hidden() -> UniquePtr<MlxArray> {
    hidden_block(7, 21)
}

/// The pre-#3900 behaviour, written out independently: one whole-prompt
/// `forward_hidden_stack`, then seed from its output.
fn prefill_single_pass(drafter: &mut NemotronHMtpDraftModel) {
    drafter.clear_runtime_state();
    let mut shifted: Vec<i32> = PROMPT[1..].to_vec();
    shifted.push(9);
    let out = drafter
        .forward_hidden_stack(&shifted, &prompt_hidden())
        .expect("forward");
    drafter.set_seed(&out, &greedy()).expect("seed");
}

fn seed_of(drafter: &NemotronHMtpDraftModel) -> (Vec<f32>, Option<i32>, i32) {
    (
        values(drafter.seed_hidden.as_ref().expect("seed")),
        drafter.seed_token,
        drafter.next_position,
    )
}

#[test]
fn a_prompt_that_fits_one_chunk_prefills_bit_identically_to_the_single_pass() {
    let _guard = mlx_test_guard();
    let (mut reference, _target) = bound(stacked_drafter());
    prefill_single_pass(&mut reference);
    let want = seed_of(&reference);
    for chunk in [0usize, 7, 64] {
        let (mut drafter, _target) = bound(stacked_drafter());
        drafter
            .prefill_chunked(&PROMPT, &prompt_hidden(), 9, &greedy(), chunk.into())
            .expect("prefill");
        assert_eq!(seed_of(&drafter), want, "chunk {chunk}");
    }
}

#[test]
fn a_chunked_prefill_matches_the_single_pass_within_tolerance() {
    let _guard = mlx_test_guard();
    let (mut reference, _target) = bound(stacked_drafter());
    prefill_single_pass(&mut reference);
    let (want_hidden, want_token, want_pos) = seed_of(&reference);
    for chunk in [1usize, 2, 3] {
        let (mut drafter, _target) = bound(stacked_drafter());
        drafter
            .prefill_chunked(&PROMPT, &prompt_hidden(), 9, &greedy(), chunk.into())
            .expect("prefill");
        let (hidden, token, pos) = seed_of(&drafter);
        assert_eq!(pos, want_pos, "position covers the whole prompt");
        assert_eq!(token, want_token, "chunk {chunk}");
        let worst = hidden
            .iter()
            .zip(&want_hidden)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "chunk {chunk}: seed hidden drifts by {worst}");
    }
}
