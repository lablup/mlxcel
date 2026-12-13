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

//! Configuration, load errors, sizing and refusals of the ACE-Music language
//! model. Outputs are checked in `ace_music_loop_parity_tests.rs`.

use mlxcel_core::cache::{KVCacheMode, LayerState, LayerStateForward};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::initial_state::{PINNED_ROWS, check_pinned_rows, generated_initial_state};
use super::test_support::{Checkpoint, HIDDEN, values};
use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::{ModelType, get_model_type};

fn bf16(value: f32, shape: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::full_f32(shape, value, dtype::BFLOAT16)
}

fn load_error(checkpoint: &Checkpoint) -> String {
    load(checkpoint.write().path(), None)
        .err()
        .expect("the load is refused")
}

#[test]
fn each_depth_repeats_the_middle_eight_layers() {
    let config = Checkpoint::new().config;
    for (depth, visits, attention) in [(1, 24, 6), (2, 32, 8), (3, 40, 10)] {
        let plan = visit_plan(text_section(&config), depth).expect("plan");
        assert_eq!(plan.plan.len(), visits);
        assert_eq!(plan.full_attention_visits(), attention);
        let entries = plan.plan.iter().filter(|&&layer| layer == 8).count();
        assert_eq!(entries, depth);
        assert_eq!(plan.plan[..8], [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(plan.plan[visits - 1], 23);
    }
}

#[test]
fn the_caller_depth_wins_over_the_config_depth() {
    let config = |value: Value| parse_loop_config(&value).expect("config");
    let three = config(json!({"depth": 3}));
    assert_eq!(resolve_depth(Some(1), &three), Ok(1));
    assert_eq!(resolve_depth(None, &three), Ok(3));
    assert_eq!(resolve_depth(None, &config(json!({}))), Ok(DEFAULT_DEPTH));
    for depth in [0, 4] {
        let error = resolve_depth(Some(depth), &three).expect_err("out of range");
        assert!(error.contains("1 to 3"), "{error}");
    }
}

#[test]
fn invalid_loop_configs_are_named() {
    let long = "x".repeat(10_000);
    for (config, field) in [
        (json!([]), "object"),
        (json!({"layout": [8, 8]}), "layout"),
        (json!({"layout": [4, 16, 4]}), "layout"),
        (json!({"depth": 0}), "depth"),
        (json!({"depth": 4}), "depth"),
        (json!({"depth": 2.5}), "depth"),
        (json!({"depth": "2"}), "depth"),
        (json!({"injection": "additive"}), "injection"),
        (json!({"injection": null}), "injection"),
        (json!({"injection": long}), "injection"),
        (json!({"injection": "orthoinj"}), "ortho_eps"),
        (
            json!({"injection": "orthoinj", "ortho_eps": 0}),
            "ortho_eps",
        ),
        (
            json!({"injection": "orthoinj", "ortho_eps": -1e-6}),
            "ortho_eps",
        ),
        (
            json!({"injection": "orthoinj", "ortho_eps": "1e-6"}),
            "ortho_eps",
        ),
        // 0 and infinity once narrowed to float32.
        (
            json!({"injection": "orthoinj", "ortho_eps": 1e-60}),
            "ortho_eps",
        ),
        (
            json!({"injection": "orthoinj", "ortho_eps": 1e60}),
            "ortho_eps",
        ),
    ] {
        let error = parse_loop_config(&config).expect_err("refused");
        assert!(error.contains(field), "{error}");
        assert!(error.len() < 1_000, "the echoed value is capped");
    }
}

#[test]
fn a_missing_injection_field_is_additive() {
    let parsed = parse_loop_config(&json!({"ortho_eps": 1e-6})).expect("config");
    assert_eq!(parsed.ortho_eps, None);
    let released =
        json!({"layout": [8, 8, 8], "depth": 2, "injection": "orthoinj", "ortho_eps": 1e-6});
    let parsed = parse_loop_config(&released).expect("config");
    assert_eq!((parsed.depth, parsed.ortho_eps), (Some(2), Some(1e-6)));
}

#[test]
fn a_different_layer_stack_is_refused() {
    let text = |change: &dyn Fn(&mut Value)| {
        let mut config = Checkpoint::new().config;
        change(&mut config["text_config"]);
        visit_plan(text_section(&config), 2).expect_err("refused")
    };
    let error = text(&|text| text["num_hidden_layers"] = json!(32));
    assert!(error.contains("num_hidden_layers must be 24"), "{error}");
    let error = text(&|text| {
        text.as_object_mut().expect("object").remove("layer_types");
        text["full_attention_interval"] = json!(12);
    });
    assert!(error.contains("full_attention"), "{error}");
}

#[test]
fn missing_and_misshapen_loop_tensors_are_load_errors() {
    let _guard = mlx_test_guard();
    let cases: [(&str, fn(&mut Checkpoint)); 8] = [
        ("weights.safetensors is missing", |c| c.loop_weights.clear()),
        ("tensor log_a is missing", |c| {
            c.loop_weights.remove("log_a");
        }),
        ("projection.weight has shape", |c| {
            let wrong = bf16(0.0, &[HIDDEN, HIDDEN + 1]);
            c.loop_weights.insert("projection.weight".into(), wrong);
        }),
        ("dt_bias is not floating point", |c| {
            let wrong = mlxcel_core::zeros(&[HIDDEN], dtype::INT32);
            c.loop_weights.insert("dt_bias".into(), wrong);
        }),
        ("initial_state has shape", |c| {
            c.initial_state = Some(bf16(0.0, &[64, HIDDEN]));
        }),
        ("must be bfloat16", |c| {
            let table = c.initial_state.take().expect("table");
            c.initial_state = Some(mlxcel_core::astype(&table, dtype::FLOAT32));
        }),
        // Only hidden size 2048 has reference rows to check against.
        ("found 16", |c| c.initial_state = None),
        ("depth must be 1 to 3", |c| {
            c.loop_config = Some(json!({"depth": 9}));
        }),
    ];
    for (message, change) in cases {
        let mut checkpoint = Checkpoint::new();
        change(&mut checkpoint);
        let error = load_error(&checkpoint);
        assert!(error.contains(message), "expected {message:?}: {error}");
        assert!(error.contains("ACE-Music"), "{error}");
    }
}

/// The whole table against Python mlx 0.32.5: the SHA-256 of its little-endian
/// bf16 bytes, then one changed value in each pinned row.
#[test]
fn the_generated_initial_state_matches_the_reference_bit_for_bit() {
    let _guard = mlx_test_guard();
    let table = generated_initial_state(PINNED_WIDTH as i32);
    // The reference ran on Metal; other backends round a few values apart.
    if mlxcel_core::hardware::gpu_backend_kind() == mlxcel_core::hardware::GpuBackendKind::Metal {
        let digest = Sha256::digest(mlxcel_core::array_to_raw_bytes(&table));
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(
            hex,
            "fb1206de1b000a20659ecacfc5b4292b7cfb27107796d793a4f4e6fe817410f7"
        );
    }
    check_pinned_rows(&table).expect("pinned rows");

    let width = PINNED_WIDTH as i32;
    for ((row, _), column) in PINNED_ROWS.into_iter().zip([0, 6, 1000, width - 1]) {
        let value = bf16(0.5, &[1, 1]);
        let changed =
            mlxcel_core::slice_update(&table, &value, &[row, column], &[row + 1, column + 1]);
        let error = check_pinned_rows(&changed).expect_err("a changed row");
        assert!(error.contains(&format!("position {row};")), "{error}");
    }
}

#[test]
fn loaders_without_the_loop_refuse_the_directory() {
    let _guard = mlx_test_guard();
    let dir = Checkpoint::new().write();
    assert_eq!(
        get_model_type(dir.path()).expect("type"),
        ModelType::AceMusicLM
    );
    let plain = Qwen35Model::load(dir.path()).err().expect("plain");
    let backbone = Qwen35Model::load_text_backbone(dir.path(), None)
        .err()
        .expect("backbone");
    let stage = crate::models::qwen3_5::Qwen35StageModel::load(
        dir.path(),
        &crate::distributed::pipeline::LayerFilter {
            layer_range: 0..12,
            has_embedding: true,
            has_lm_head: false,
        },
        0,
    )
    .err()
    .expect("stage");
    for error in [plain, backbone, stage] {
        assert!(error.contains("without its loop"), "{error}");
    }
}

#[test]
fn kv_and_snapshot_sizes_count_visits() {
    let _guard = mlx_test_guard();
    let estimate = |depth: usize| {
        let mut checkpoint = Checkpoint::new();
        checkpoint.loop_config = Some(json!({"depth": depth}));
        let dir = checkpoint.write();
        let kv =
            crate::execution::kv_arch::estimate_kv_arch(dir.path(), 1024, KVCacheMode::Fp16, 1)
                .expect("kv estimate");
        let snapshot = crate::server::prompt_cache::recommend_model_snapshot_capacity(
            dir.path(),
            1024,
            1,
            1,
            KVCacheMode::Fp16,
        )
        .expect("snapshot estimate");
        (kv.marginal_bytes_per_token, snapshot.fixed_state_bytes)
    };
    // One KV head x 16 dims x (K + V) x 2 bytes, per attention visit.
    let (kv, state) = estimate(1);
    assert_eq!(kv, 6 * 64);
    let per_linear_visit = state / 18;
    assert_eq!(estimate(2), (8 * 64, 24 * per_linear_visit));
    assert_eq!(estimate(3), (10 * 64, 30 * per_linear_visit));
}

#[test]
fn a_requested_depth_decides_the_sizes() {
    let _guard = mlx_test_guard();
    let config_at = |own: usize, requested: Option<usize>| {
        let mut checkpoint = Checkpoint::new();
        checkpoint.loop_config = Some(json!({"depth": own}));
        let dir = checkpoint.write();
        sizing_config_at_depth(dir.path(), checkpoint.config.clone(), requested)
    };
    assert_eq!(config_at(2, Some(3)), config_at(3, None));
    assert_ne!(config_at(2, Some(3)), config_at(2, None));
}

#[test]
fn the_context_window_and_the_weight_estimate_include_the_loop() {
    let _guard = mlx_test_guard();
    let mut checkpoint = Checkpoint::new();
    let window = |checkpoint: &Checkpoint| {
        crate::read_model_context_window(checkpoint.write().path()).expect("window")
    };
    assert_eq!(window(&checkpoint), CONTEXT_POSITIONS);
    checkpoint.config["text_config"]["max_position_embeddings"] = json!(4096);
    assert_eq!(window(&checkpoint), 4096);

    let dir = checkpoint.write();
    let table = CONTEXT_POSITIONS as u64 * HIDDEN as u64 * 2;
    let bytes = resident_bytes(dir.path());
    assert!(bytes > table, "{bytes}");
    std::fs::remove_dir_all(dir.path().join("loop")).expect("remove loop");
    assert_eq!(resident_bytes(dir.path()), 0);
}

/// The prompt check and the generation bound every CLI and server run goes
/// through, at the last position that fits and the first that does not.
#[test]
fn a_run_past_the_last_position_is_refused_or_bounded() {
    let _guard = mlx_test_guard();
    let dir = Checkpoint::new().write();
    let model = crate::LoadedModel::AceMusicLM(load(dir.path(), None).expect("load").0);
    let limit = CONTEXT_POSITIONS;
    model
        .validate_generation_length(limit - 1, 1_000)
        .expect("room for one token");
    let error = model
        .validate_generation_length(limit, 1)
        .expect_err("no room")
        .to_string();
    assert!(error.contains("at most 24576 tokens"), "{error}");
    for (configured, bound) in [
        (None, limit),
        (Some(4_096), 4_096),
        (Some(limit * 2), limit),
    ] {
        assert_eq!(model.bounded_context(configured), Some(bound));
    }
}

#[test]
fn unsupported_runtimes_are_refused_by_name() {
    use crate::models::looped_runtime::unsupported_runtime_reason as reason;
    let model = ModelType::AceMusicLM;
    for (found, words) in [
        (reason(model, true, false, false), "speculative decoding"),
        (reason(model, false, true, false), "tensor-parallel"),
        (reason(model, false, false, true), "pipeline-parallel"),
    ] {
        let found = found.expect("refused");
        assert!(
            found.contains(words) && found.contains("ACE-Music"),
            "{found}"
        );
    }
    assert_eq!(reason(model, false, false, false), None);
    assert_eq!(reason(ModelType::Qwen35, true, true, true), None);
}

/// An unquantized checkpoint keeps bf16, the dtype of the loop constants.
#[test]
fn unquantized_weights_stay_bf16() {
    let _guard = mlx_test_guard();
    let weights: WeightMap =
        crate::models::load_text_weights(Checkpoint::new().write().path(), None).expect("weights");
    for (name, tensor) in &weights {
        assert_eq!(mlxcel_core::array_dtype(tensor), dtype::BFLOAT16, "{name}");
    }
}

/// The hidden-state entry is the forward without its head: the tied table
/// turns it into the same logits, over the same state.
#[test]
fn hidden_states_project_to_the_logits_of_the_forward() {
    let _guard = mlx_test_guard();
    let (model, _) = load(Checkpoint::new().write().path(), None).expect("load");
    let table = model.tied_head_table().expect("a tied head");
    let tokens = |ids: &[i32]| mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
    let mut hidden_state = model.make_layer_state().expect("state");
    let mut logits_state = model.make_layer_state().expect("state");
    for (ids, last) in [
        (&[5, 9, 2, 40, 7][..], None),
        (&[3, 1, 8][..], Some(2)),
        (&[11][..], Some(0)),
        (&[12][..], None),
    ] {
        let input = tokens(ids);
        let hidden = model
            .forward_layer_state_hidden(&input, &mut hidden_state, last)
            .expect("hidden");
        let rows = if last.is_some() { 1 } else { ids.len() as i32 };
        assert_eq!(mlxcel_core::array_shape(&hidden), [1, rows, HIDDEN]);
        let request = LayerStateForward::tokens(&input).with_last_pos(last);
        let logits = model
            .forward_layer_state(&request, &mut [logits_state.as_mut_slice()])
            .expect("logits");
        assert_eq!(values(&table.as_linear(&hidden)), values(&logits));
    }
}

/// Every refusal comes before a cache moves.
#[test]
fn hidden_states_refuse_bad_input_before_any_cache_moves() {
    let _guard = mlx_test_guard();
    let (model, _) = load(Checkpoint::new().write().path(), None).expect("load");
    let mut state = model.make_layer_state().expect("state");
    let offsets = |state: &[LayerState]| state.iter().map(LayerState::offset).collect::<Vec<_>>();
    let input = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
    model
        .forward_layer_state_hidden(&input, &mut state, None)
        .expect("hidden");
    let before = offsets(&state);
    let long = mlxcel_core::zeros(&[1, CONTEXT_POSITIONS as i32 - 2], dtype::INT32);
    let two_rows = mlxcel_core::zeros(&[2, 3], dtype::INT32);
    let empty = mlxcel_core::zeros(&[1, 0], dtype::INT32);
    for (input, last, expected) in [
        (&long, None, "24576"),
        (&two_rows, None, "not one row"),
        (&empty, None, "not one row"),
        (&input, Some(3), "position 3 of 3"),
    ] {
        let error = model
            .forward_layer_state_hidden(input, &mut state, last)
            .err()
            .expect("refused");
        assert!(error.contains(expected), "{error}");
        assert_eq!(offsets(&state), before);
    }
    let error = model
        .forward_layer_state_hidden(&input, &mut state[1..], None)
        .err()
        .expect("refused");
    assert!(error.contains("layers of state"), "{error}");
}
