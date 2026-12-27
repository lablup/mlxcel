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

//! Unit tests for the Mellum MTP drafter (issue #3263): the head loads alone
//! from a target checkpoint, its experts stack the way the target's do, its
//! norms carry no `+1` shift, and it refuses a depth or a target it cannot
//! serve.

use std::path::Path;

use mlxcel_core::drafter::{Drafter, DrafterError, SharedKv};
use mlxcel_core::generate::SamplingConfig;
use mlxcel_core::{MlxArray, dtype};
use serde_json::{Value, json};

use super::MellumMtpDraftModel;
use crate::models::embedding_test_support::write_f32_safetensors;
use crate::models::mellum::{MellumModel, MellumWrapper, ModelArgs};
use crate::models::mellum_mtp_config::{self, MellumMtpConfig};
use crate::models::mellum_tests::{tiny_config, tiny_weights};

const HIDDEN: usize = 8;
const HEAD_DIM: usize = 4;
const MOE: usize = 4;
const EXPERTS: usize = 2;
const VOCAB: usize = 8;

fn values(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, dtype::FLOAT32);
    mlxcel_core::eval(&array);
    mlxcel_core::array_to_raw_bytes(&array)
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
        .collect()
}

/// The tiny target config as JSON, with the head's depth declared.
fn target_config(depth: u64) -> Value {
    let args = tiny_config(false);
    let mut value = json!({
        "model_type": "mellum",
        "hidden_size": args.hidden_size,
        "head_dim": args.head_dim,
        "num_hidden_layers": args.num_hidden_layers,
        "num_attention_heads": args.num_attention_heads,
        "num_key_value_heads": args.num_key_value_heads,
        "rms_norm_eps": args.rms_norm_eps,
        "vocab_size": args.vocab_size,
        "intermediate_size": args.intermediate_size,
        "moe_intermediate_size": args.moe_intermediate_size,
        "num_experts": args.num_experts,
        "num_experts_per_tok": args.num_experts_per_tok,
        "norm_topk_prob": true,
        "tie_word_embeddings": false,
        "sliding_window": args.sliding_window,
        "layer_types": args.layer_types,
        "rope_parameters": args.rope_parameters,
    });
    value["num_nextn_predict_layers"] = json!(depth);
    value
}

/// Deterministic, non-constant values for a tensor of `n` elements.
fn ramp(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 7 + salt * 13) % 17) as f32 - 8.0) * 0.05)
        .collect()
}

/// The head's tensors under `mtp.*`, per-expert as the release stores them.
fn head_tensors() -> Vec<(String, Vec<i32>, Vec<f32>)> {
    let (h, hd, moe) = (HIDDEN as i32, HEAD_DIM as i32, MOE as i32);
    let args = tiny_config(false);
    let q_out = args.num_attention_heads as i32 * hd;
    let kv_out = args.num_key_value_heads as i32 * hd;
    let mut shapes: Vec<(String, Vec<i32>)> = vec![
        ("mtp.fc.weight".into(), vec![h, 2 * h]),
        ("mtp.pre_fc_norm_embedding.weight".into(), vec![h]),
        ("mtp.pre_fc_norm_hidden.weight".into(), vec![h]),
        ("mtp.norm.weight".into(), vec![h]),
        ("mtp.layers.0.input_layernorm.weight".into(), vec![h]),
        (
            "mtp.layers.0.post_attention_layernorm.weight".into(),
            vec![h],
        ),
        (
            "mtp.layers.0.self_attn.q_proj.weight".into(),
            vec![q_out, h],
        ),
        (
            "mtp.layers.0.self_attn.k_proj.weight".into(),
            vec![kv_out, h],
        ),
        (
            "mtp.layers.0.self_attn.v_proj.weight".into(),
            vec![kv_out, h],
        ),
        (
            "mtp.layers.0.self_attn.o_proj.weight".into(),
            vec![h, q_out],
        ),
        ("mtp.layers.0.self_attn.q_norm.weight".into(), vec![hd]),
        ("mtp.layers.0.self_attn.k_norm.weight".into(), vec![hd]),
        (
            "mtp.layers.0.mlp.gate.weight".into(),
            vec![EXPERTS as i32, h],
        ),
    ];
    for e in 0..EXPERTS {
        for (proj, shape) in [
            ("gate_proj", vec![moe, h]),
            ("up_proj", vec![moe, h]),
            ("down_proj", vec![h, moe]),
        ] {
            shapes.push((format!("mtp.layers.0.mlp.experts.{e}.{proj}.weight"), shape));
        }
    }
    shapes
        .into_iter()
        .enumerate()
        .map(|(salt, (name, shape))| {
            let n: i32 = shape.iter().product();
            (name, shape, ramp(n as usize, salt))
        })
        .collect()
}

/// A target checkpoint laid out as the release is: the head in its own shard,
/// the target's tensors in a shard of invalid bytes, so opening it fails the
/// load.
///
/// Used by: these tests, `scheduler_burst_snapshot_tests` (issue #3922).
pub(crate) fn write_target_checkpoint(dir: &Path, depth: u64) {
    std::fs::write(dir.join("config.json"), target_config(depth).to_string()).unwrap();
    std::fs::write(
        dir.join("model-00001-of-00001.safetensors"),
        b"not a safetensors file",
    )
    .unwrap();
    let tensors = head_tensors();
    let mut weight_map = serde_json::Map::new();
    for name in [
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.norm.weight",
    ] {
        weight_map.insert(name.into(), json!("model-00001-of-00001.safetensors"));
    }
    for (name, _, _) in &tensors {
        weight_map.insert(name.clone(), json!("model-mtp.safetensors"));
    }
    write_f32_safetensors(&dir.join("model-mtp.safetensors"), &tensors);
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        json!({"metadata": {}, "weight_map": weight_map}).to_string(),
    )
    .unwrap();
}

fn tiny_target() -> MellumWrapper {
    let args: ModelArgs = tiny_config(false);
    let mut weights = tiny_weights(&args);
    MellumModel::sanitize(&mut weights, &args).expect("sanitize");
    MellumWrapper::new(MellumModel::from_weights(&weights, &args).expect("tiny target"))
}

#[test]
fn loads_only_mtp_tensors_and_stacks_experts() {
    let dir = tempfile::tempdir().unwrap();
    write_target_checkpoint(dir.path(), 1);

    let (config, weights) =
        mellum_mtp_config::load_target_dir(dir.path()).expect("the head loads without the target");
    assert_eq!(config.block_size, 2);
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        let key = format!("layers.0.mlp.switch_mlp.{proj}.weight");
        let stacked = weights.get(&key).unwrap_or_else(|| panic!("{key} stacked"));
        assert_eq!(
            mlxcel_core::array_shape(stacked)[0],
            EXPERTS as i32,
            "{key}"
        );
    }
    assert!(
        weights.keys().all(|k| !k.contains(".experts.")
            && !k.starts_with("mtp.")
            && !k.starts_with("model.")
            && k != "lm_head.weight"),
        "only stripped, stacked head tensors remain: {:?}",
        weights.keys().collect::<Vec<_>>()
    );

    let mut drafter =
        MellumMtpDraftModel::from_target_checkpoint(dir.path()).expect("drafter builds");
    assert_eq!(drafter.kind(), mlxcel_core::drafter::DrafterKind::Mtp);
    assert_eq!(drafter.configured_block_size(), Some(2));

    // Bound to a target of the same geometry, it drafts.
    let target = tiny_target();
    drafter.validate_target_compat(&target).expect("compatible");
    drafter.bind(&target).expect("bind");
    let hidden = mlxcel_core::from_slice_f32(&ramp(3 * HIDDEN, 1), &[1, 3, HIDDEN as i32]);
    let sampler = SamplingConfig::default();
    drafter
        .prefill_from_target_hidden(&[1, 2, 3], &hidden, 4, &sampler)
        .expect("prefill");
    drafter
        .set_shared_kv(SharedKv::new(&[]), 3, 2, 0)
        .expect("anchor");
    let drafted = drafter.draft_block(4, None, 3, &sampler).expect("draft");
    assert_eq!(drafted.len(), 2);
    assert!(drafted.iter().all(|&t| (0..VOCAB as i32).contains(&t)));
    assert_eq!(drafter.state_probe().0, 4, "prompt (3) plus one draft step");
}

#[test]
fn norms_are_not_shifted() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    write_target_checkpoint(dir.path(), 1);
    let (config, mut weights) = mellum_mtp_config::load_target_dir(dir.path()).expect("load");
    // The embedding half contributes nothing; `fc` copies the normalized
    // hidden half through unchanged; the hidden norm's weight is ones.
    let h = HIDDEN as i32;
    let mut fc = vec![0.0f32; HIDDEN * 2 * HIDDEN];
    for i in 0..HIDDEN {
        fc[i * 2 * HIDDEN + HIDDEN + i] = 1.0;
    }
    weights.insert(
        "fc.weight".into(),
        mlxcel_core::from_slice_f32(&fc, &[h, 2 * h]),
    );
    weights.insert(
        "pre_fc_norm_hidden.weight".into(),
        mlxcel_core::from_slice_f32(&[1.0; HIDDEN], &[h]),
    );
    let drafter = MellumMtpDraftModel::from_weights(&weights, config).expect("drafter");

    let embed = mlxcel_core::from_slice_f32(&[0.0; HIDDEN], &[1, 1, h]);
    let hidden = mlxcel_core::from_slice_f32(&[2.0; HIDDEN], &[1, 1, h]);
    let fused = values(&drafter.fuse_inputs(&embed, &hidden));
    // rms(2, ..., 2) = 2, so a unit-weight norm yields ones; a `1 + w`
    // shift would yield twos.
    for (i, v) in fused.iter().enumerate() {
        assert!(
            (v - 1.0).abs() < 1e-3,
            "position {i}: {v} (want 1.0, unshifted)"
        );
    }
}

#[test]
fn refuses_two_prediction_layers() {
    let dir = tempfile::tempdir().unwrap();
    write_target_checkpoint(dir.path(), 2);
    let err = MellumMtpConfig::from_target_dir(dir.path()).expect_err("depth 2 is refused");
    assert!(
        matches!(err, DrafterError::Config(ref m) if m.contains("num_nextn_predict_layers = 2")),
        "{err}"
    );

    // A second layer's tensors are refused even under a depth-1 config.
    write_target_checkpoint(dir.path(), 1);
    let (config, mut weights) = mellum_mtp_config::load_target_dir(dir.path()).expect("load");
    weights.insert(
        "layers.1.input_layernorm.weight".into(),
        mlxcel_core::from_slice_f32(&[1.0; HIDDEN], &[HIDDEN as i32]),
    );
    let err = MellumMtpDraftModel::from_weights(&weights, config).expect_err("two layers");
    assert!(err.to_string().contains("layers.1."), "{err}");
}

#[test]
fn refuses_a_target_with_another_vocabulary() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = target_config(1);
    config["vocab_size"] = json!(VOCAB + 4);
    write_target_checkpoint(dir.path(), 1);
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    let drafter = MellumMtpDraftModel::from_target_checkpoint(dir.path()).expect("drafter");
    let err = drafter
        .validate_target_compat(&tiny_target())
        .expect_err("vocabulary mismatch");
    assert!(err.to_string().contains("vocab_size = 12"), "{err}");
}

#[test]
fn split_directory_loads_through_the_binary_loader() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({"model_type": "mellum_mtp", "block_size": 3, "text_config": target_config(1)})
            .to_string(),
    )
    .unwrap();
    let stripped: Vec<_> = head_tensors()
        .into_iter()
        .map(|(name, shape, values)| (name.trim_start_matches("mtp.").to_string(), shape, values))
        .collect();
    write_f32_safetensors(&dir.path().join("model.safetensors"), &stripped);
    let (drafter, kind) =
        crate::models::drafter_loader::load_drafter(dir.path(), None).expect("split head loads");
    assert_eq!(kind, mlxcel_core::drafter::DrafterKind::Mtp);
    assert_eq!(drafter.configured_block_size(), Some(3));
}

/// Load the target-layout head with one tensor swapped for another shape.
fn load_with_tensor(name: &str, shape: &[i32]) -> Result<MellumMtpDraftModel, DrafterError> {
    let dir = tempfile::tempdir().unwrap();
    write_target_checkpoint(dir.path(), 1);
    let (config, mut weights) = mellum_mtp_config::load_target_dir(dir.path()).expect("load");
    let n: i32 = shape.iter().product();
    weights.insert(
        name.into(),
        mlxcel_core::from_slice_f32(&ramp(n as usize, 3), shape),
    );
    MellumMtpDraftModel::from_weights(&weights, config)
}

#[cfg(feature = "cuda")]
#[test]
fn malformed_fc_releases_stacked_experts_in_both_head_loaders() {
    use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
    use mlxcel_core::memory::{active_memory, cache_memory, peak_memory, reset_peak_memory};
    use mlxcel_core::{clear_memory_cache, synchronize_default};

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::default_device_is_gpu() || gpu_backend_kind() != GpuBackendKind::Cuda {
        eprintln!("skipping: requires a CUDA default device");
        return;
    }
    const WIDTH: usize = 16384;
    const PLANE: u64 = (EXPERTS * WIDTH * HIDDEN * 4) as u64;
    for split in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let mut tensors = head_tensors();
        for (key, shape, values) in &mut tensors {
            if key == "mtp.fc.weight" {
                shape[1] = HIDDEN as i32;
            } else if key.contains(".experts.") {
                shape[usize::from(key.ends_with("down_proj.weight"))] = WIDTH as i32;
            }
            values.resize(shape.iter().product::<i32>() as usize, 0.0);
            if split {
                *key = key.trim_start_matches("mtp.").to_owned();
            }
        }
        if split {
            let config = json!({"model_type": "mellum_mtp", "block_size": 3, "text_config": target_config(1)});
            std::fs::write(path.join("config.json"), config.to_string()).unwrap();
            write_f32_safetensors(&path.join("model.safetensors"), &tensors);
        } else {
            write_target_checkpoint(path, 1);
            write_f32_safetensors(&path.join("model-mtp.safetensors"), &tensors);
        }
        synchronize_default();
        clear_memory_cache();
        let base = active_memory();
        reset_peak_memory();
        let err = if split {
            MellumMtpDraftModel::from_path(path)
        } else {
            MellumMtpDraftModel::from_target_checkpoint(path)
        }
        .expect_err("narrow fc");
        synchronize_default();
        assert!(err.to_string().contains("fc.weight"), "{err}");
        let peak = peak_memory().saturating_sub(base);
        assert!(peak >= 3 * PLANE, "split={split}: peak {peak}");
        let cached = cache_memory();
        assert!(cached < PLANE, "split={split}: cached {cached}");
    }
}

#[test]
fn refuses_a_fc_weight_of_the_wrong_shape() {
    let h = HIDDEN as i32;
    // Right row count, wrong width (hidden instead of 2 * hidden).
    let err = load_with_tensor("fc.weight", &[h, h]).expect_err("narrow fc");
    assert!(err.to_string().contains("fc.weight"), "{err}");
    // Wrong row count.
    let err = load_with_tensor("fc.weight", &[h + 2, 2 * h]).expect_err("tall fc");
    assert!(err.to_string().contains("fc.weight"), "{err}");
}

#[test]
fn refuses_a_norm_of_the_wrong_length() {
    for key in [
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "norm.weight",
    ] {
        let err = load_with_tensor(key, &[HIDDEN as i32 + 1]).expect_err(key);
        assert!(err.to_string().contains(key), "{key}: {err}");
    }
}

#[test]
fn well_shaped_head_still_loads() {
    let h = HIDDEN as i32;
    load_with_tensor("fc.weight", &[h, 2 * h]).expect("the real shape loads");
}

#[test]
fn refuses_a_block_size_above_the_cap() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({
            "model_type": "mellum_mtp",
            "block_size": u64::MAX,
            "text_config": target_config(1)
        })
        .to_string(),
    )
    .unwrap();
    let err = MellumMtpConfig::from_split_dir(dir.path()).expect_err("huge block");
    assert!(
        err.to_string().contains("config block_size") && err.to_string().contains("16"),
        "{err}"
    );

    // The cap itself is allowed.
    let at_cap = mellum_mtp_config::MAX_BLOCK_SIZE;
    mellum_mtp_config::check_block_size(at_cap, "x").expect("cap is allowed");
    assert!(mellum_mtp_config::check_block_size(at_cap + 1, "x").is_err());
}

#[test]
fn the_server_and_cli_gate_declines_an_oversized_block() {
    let target = tiny_target();
    assert!(target.mtp_exactness_allows(2));
    assert!(!target.mtp_exactness_allows(mellum_mtp_config::MAX_BLOCK_SIZE + 1));
    assert!(!target.mtp_exactness_allows(usize::MAX));
}

/// A bound drafter plus the pieces it borrows from; the tempdir must outlive it.
fn bound_drafter() -> (MellumMtpDraftModel, MellumWrapper, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    write_target_checkpoint(dir.path(), 1);
    let mut drafter =
        MellumMtpDraftModel::from_target_checkpoint(dir.path()).expect("drafter builds");
    let target = tiny_target();
    drafter.bind(&target).expect("bind");
    (drafter, target, dir)
}

const PROMPT: [i32; 7] = [1, 2, 3, 4, 5, 6, 7];

fn prompt_hidden() -> mlxcel_core::UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(&ramp(7 * HIDDEN, 3), &[1, 7, HIDDEN as i32])
}

/// The pre-#3900 behaviour, written out independently: one whole-prompt
/// `forward_hidden_stack`, then seed from its output.
fn prefill_single_pass(drafter: &mut MellumMtpDraftModel, sampler: &SamplingConfig) {
    drafter.clear_runtime_state();
    let mut shifted: Vec<i32> = PROMPT[1..].to_vec();
    shifted.push(9 % VOCAB as i32);
    let x = drafter
        .forward_hidden_stack(&shifted, &prompt_hidden())
        .expect("forward");
    drafter.set_seed(&x, sampler).expect("seed");
}

fn seed_of(drafter: &MellumMtpDraftModel) -> (Vec<f32>, Option<i32>, (i32, i32, i32, bool)) {
    (
        values(drafter.seed_hidden.as_ref().expect("seed")),
        drafter.seed_token,
        drafter.state_probe(),
    )
}

#[test]
fn a_prompt_that_fits_one_chunk_prefills_bit_identically_to_the_single_pass() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let sampler = SamplingConfig::greedy();
    let bonus = 9 % VOCAB as i32;
    let (mut reference, _t, _d) = bound_drafter();
    prefill_single_pass(&mut reference, &sampler);
    let want = seed_of(&reference);
    for chunk in [0usize, 7, 64] {
        let (mut drafter, _t, _d) = bound_drafter();
        drafter
            .prefill_chunked(&PROMPT, &prompt_hidden(), bonus, &sampler, chunk.into())
            .expect("prefill");
        assert_eq!(seed_of(&drafter), want, "chunk {chunk}");
    }
}

#[test]
fn a_chunked_prefill_matches_the_single_pass_within_tolerance() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let sampler = SamplingConfig::greedy();
    let bonus = 9 % VOCAB as i32;
    let (mut reference, _t, _d) = bound_drafter();
    prefill_single_pass(&mut reference, &sampler);
    let (want_hidden, want_token, want_probe) = seed_of(&reference);
    for chunk in [1usize, 2, 3] {
        let (mut drafter, _t, _d) = bound_drafter();
        drafter
            .prefill_chunked(&PROMPT, &prompt_hidden(), bonus, &sampler, chunk.into())
            .expect("prefill");
        let (hidden, token, probe) = seed_of(&drafter);
        assert_eq!(
            probe, want_probe,
            "cache and position cover the whole prompt"
        );
        assert_eq!(token, want_token, "chunk {chunk}");
        let worst = hidden
            .iter()
            .zip(&want_hidden)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "chunk {chunk}: seed hidden drifts by {worst}");
    }
}

#[test]
fn the_bench_and_cli_gate_rejects_an_oversized_block() {
    let target = tiny_target();
    assert!(super::check_mellum_mtp_allowed(&target, 2).is_ok());
    let over = mellum_mtp_config::MAX_BLOCK_SIZE + 1;
    let err = super::check_mellum_mtp_allowed(&target, over).expect_err("declined");
    assert!(err.contains(&format!("--draft-block-size {over}")), "{err}");
    assert!(super::check_mellum_mtp_allowed(&target, 1).is_err());
}
