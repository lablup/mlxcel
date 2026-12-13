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

use std::cell::RefCell;
use std::path::Path;

use super::*;
use crate::imagegen::testing::{det, rel_rms, values};
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::gated_delta::sequence::prefix_reversal;
use mlxcel_core::dtype;

/// The weight rule `tensor` of `generate_ace_music_dit_fixtures.py`.
pub(crate) fn tiny_weight(name: &str, shape: &[i32]) -> UniquePtr<MlxArray> {
    let owner = name.rsplit('.').nth(1).unwrap_or("");
    let (scale, offset) = if name.ends_with("linear_attn.norm.weight") {
        (0.2, 1.0)
    } else if name.ends_with("norm.weight") {
        (0.2, 0.0)
    } else if name.ends_with("refiner_scale") {
        (0.1, 0.5)
    } else if name.ends_with(".A_log") || name.ends_with("conv1d.weight") || owner.contains("embed")
    {
        (0.5, 0.2)
    } else if name.ends_with(".weight") {
        (0.8 / f64::from(shape[1]).sqrt(), 0.0)
    } else {
        (0.3, 0.0)
    };
    let value = det(name, shape, scale, offset);
    if name.ends_with("refiner_scale") || name == "silence_latents" {
        value
    } else {
        mlxcel_core::astype(&value, dtype::BFLOAT16)
    }
}

/// Every stack tensor of `config` under `prefix`.
pub(crate) fn add_tower_weights(weights: &mut WeightMap, prefix: &str, config: &Qwen35Config) {
    for index in 0..config.num_hidden_layers {
        for (name, shape) in expected_tensors(config, index) {
            let name = format!("{prefix}layers.{index}.{name}");
            let shape: Vec<i32> = shape.iter().map(|d| *d as i32).collect();
            let value = tiny_weight(&name, &shape);
            weights.insert(name, value);
        }
    }
}

fn tiny_config() -> Qwen35Config {
    serde_json::from_value(serde_json::json!({
        "model_type": "qwen3_5", "vocab_size": 0,
        "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 8,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "linear_num_key_heads": 2, "linear_num_value_heads": 2,
        "linear_key_head_dim": 32, "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4, "full_attention_interval": 4, "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25
        }
    }))
    .unwrap()
}

pub(crate) fn tiny_weights(prefix: &str) -> WeightMap {
    let mut weights = WeightMap::new();
    add_tower_weights(&mut weights, prefix, &tiny_config());
    let norm = format!("{prefix}norm.weight");
    let value = tiny_weight(&norm, &[64]);
    weights.insert(norm, value);
    weights
}

pub(crate) fn tiny_input() -> UniquePtr<MlxArray> {
    mlxcel_core::astype(&det("x", &[1, 19, 64], 1.0, 0.0), dtype::BFLOAT16)
}

pub(crate) fn refs() -> WeightMap {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/qwen3_5_sequence_tower/refs.safetensors");
    mlxcel_core::weights::load_safetensors(&path).unwrap()
}

/// `got` is as close to the reference's BF16 result as that result is to the
/// reference run in float32. The factor covers two independent roundings and
/// kernels that round differently between GPUs.
pub(crate) fn assert_within_floor(name: &str, got: &[f32], refs: &WeightMap) {
    let floor = f64::from(values(&refs[&format!("floor.{name}")])[0]);
    let error = rel_rms(got, &values(&refs[name]));
    println!("{name}: {error:.2e}, floor {floor:.2e}");
    assert!(error <= 2.0 * floor, "{name}: {error} vs {floor}");
}

fn build(
    weights: &mut WeightMap,
    config: &Qwen35Config,
    quantization: Option<Quantization>,
) -> Result<Qwen35SequenceTower, String> {
    Qwen35SequenceTower::from_weights(weights, "tower.", "tower.norm.weight", config, quantization)
}

fn tower() -> Qwen35SequenceTower {
    let mut weights = tiny_weights("tower.");
    let tower = build(&mut weights, &tiny_config(), None).unwrap();
    assert!(weights.is_empty(), "the tower takes its tensors");
    tower
}

/// Attention mask and reversed scan order for 14 valid of 19 positions.
fn bidirectional() -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let mask: Vec<f32> = (0..19)
        .map(|i| if i < 14 { 0.0 } else { f32::NEG_INFINITY })
        .collect();
    let mask = mlxcel_core::from_slice_f32(&mask, &[1, 1, 1, 19]);
    (
        mlxcel_core::astype(&mask, dtype::BFLOAT16),
        prefix_reversal(14, 19).unwrap(),
    )
}

fn head(x: &MlxArray, rows: i32) -> Vec<f32> {
    let width = mlxcel_core::array_shape(x)[2];
    values(&mlxcel_core::slice(x, &[0, 0, 0], &[1, rows, width]))
}

#[test]
fn causal_and_bidirectional_passes_match_the_reference() {
    let _guard = mlx_test_guard();
    let (tower, refs, x) = (tower(), refs(), tiny_input());
    let (mask, order) = bidirectional();
    let causal = values(&tower.forward(&x, None, None, None));
    assert_within_floor("causal", &causal, &refs);
    let both = tower.forward(&x, Some(&mask), Some(&order), None);
    assert_within_floor("bidirectional", &head(&both, 14), &refs);

    // Leaving the first positions out of the reversal, as if only the audio
    // after a text prefix were reversed, is far outside that bound.
    let wrong: Vec<i32> = (0..19)
        .map(|i| if (4..14).contains(&i) { 17 - i } else { i })
        .collect();
    let wrong = mlxcel_core::from_slice_i32(&wrong, &[19]);
    let wrong = rel_rms(
        &head(&tower.forward(&x, Some(&mask), Some(&wrong), None), 14),
        &values(&refs["bidirectional"]),
    );
    assert!(wrong > 0.1, "{wrong}");
}

#[test]
fn causal_pass_ignores_the_future_and_bidirectional_pass_ignores_padding() {
    let _guard = mlx_test_guard();
    let (tower, x) = (tower(), tiny_input());
    let (mask, order) = bidirectional();
    let changed = mlxcel_core::utils::concatenate(
        &mlxcel_core::slice(&x, &[0, 0, 0], &[1, 14, 64]),
        &mlxcel_core::full_f32(&[1, 5, 64], 3.0, dtype::BFLOAT16),
        1,
    );
    for (mask, order) in [(None, None), (Some(&*mask), Some(&*order))] {
        assert_eq!(
            head(&tower.forward(&x, mask, order, None), 14),
            head(&tower.forward(&changed, mask, order, None), 14)
        );
    }
}

#[test]
fn hook_sees_every_mixer_and_replaces_its_output() {
    let _guard = mlx_test_guard();
    let (tower, x) = (tower(), tiny_input());
    let plain = values(&tower.forward(&x, None, None, None));
    let seen = RefCell::new(Vec::new());
    let watch = |mixer: &MixerOutput<'_>| {
        seen.borrow_mut().push((
            mixer.layer,
            mlxcel_core::array_shape(mixer.output),
            mlxcel_core::array_shape(mixer.query),
        ));
        None
    };
    assert_eq!(values(&tower.forward(&x, None, None, Some(&watch))), plain);
    let want: Vec<_> = (0..8)
        .map(|i| {
            let query = if i % 4 == 3 { [4, 16] } else { [2, 32] };
            (i, vec![1, 19, 64], vec![1, 19, query[0], query[1]])
        })
        .collect();
    assert_eq!(*seen.borrow(), want);

    let replace = |mixer: &MixerOutput<'_>| {
        (mixer.layer == 5).then(|| mlxcel_core::multiply_scalar(mixer.output, 2.0))
    };
    assert_ne!(
        values(&tower.forward(&x, None, None, Some(&replace))),
        plain
    );
}

/// The stored norm weights are small, so a missing or doubled `+ 1` moves the
/// output far more than rounding does.
#[test]
fn norm_weights_are_offsets_applied_once() {
    let _guard = mlx_test_guard();
    let want = values(&refs()["causal"]);
    for shift in [-1.0, 1.0] {
        let mut weights = tiny_weights("tower.");
        for (name, value) in &mut weights {
            if name.ends_with("norm.weight") && !name.contains("linear_attn") {
                let shift = mlxcel_core::full_f32(&[1], shift, dtype::BFLOAT16);
                *value = mlxcel_core::add(value, &shift);
            }
        }
        let tower = build(&mut weights, &tiny_config(), None).unwrap();
        let error = rel_rms(
            &values(&tower.forward(&tiny_input(), None, None, None)),
            &want,
        );
        assert!(error > 0.1, "shift {shift}: {error}");
    }
}

#[test]
fn load_names_a_missing_extra_or_misshapen_tensor() {
    let _guard = mlx_test_guard();
    let name = "tower.layers.3.self_attn.q_norm.weight";
    let failure = |edit: &dyn Fn(&mut WeightMap)| {
        let mut weights = tiny_weights("tower.");
        edit(&mut weights);
        build(&mut weights, &tiny_config(), None).err().unwrap()
    };
    let missing = failure(&|w| {
        w.remove(name);
    });
    assert_eq!(missing, format!("missing tensor {name}"));
    let misshapen = failure(&|w| {
        w.insert(name.to_string(), mlxcel_core::zeros(&[8], dtype::BFLOAT16));
    });
    assert!(
        misshapen.contains(name) && misshapen.contains("[8]"),
        "{misshapen}"
    );
    for extra in [
        "tower.layers.2.mlp.bias",
        "tower.layers.8.mlp.up_proj.weight",
    ] {
        let error = failure(&|w| {
            w.insert(extra.to_string(), mlxcel_core::zeros(&[8], dtype::BFLOAT16));
        });
        assert!(error.contains(extra), "{error}");
    }
    let norm = failure(&|w| {
        w.remove("tower.norm.weight");
    });
    assert!(norm.contains("tower.norm.weight"), "{norm}");
    // MLX throws on these in the forward pass, where no error can come back.
    for (name, shape, dt) in [
        (
            "tower.layers.3.self_attn.q_proj.weight",
            &[128, 64][..],
            dtype::COMPLEX64,
        ),
        ("tower.layers.0.linear_attn.A_log", &[2], dtype::INT32),
        ("tower.norm.weight", &[64], dtype::INT32),
    ] {
        let error = failure(&|w| {
            w.insert(name.to_string(), mlxcel_core::zeros(shape, dt));
        });
        assert_eq!(error, format!("tensor {name} is not floating point"));
    }
}

#[test]
fn unsupported_configs_are_refused() {
    let _guard = mlx_test_guard();
    let edits: [(&str, fn(&mut Qwen35Config)); 5] = [
        ("num_experts", |c| c.num_experts = 4),
        ("attention_bias", |c| c.attention_bias = true),
        ("num_attention_heads", |c| c.num_attention_heads = 0),
        ("num_key_value_heads", |c| c.num_key_value_heads = 3),
        ("yarn", |c| {
            c.rope_parameters = Some(
                serde_json::from_value(serde_json::json!({
                    "rope_type": "yarn", "rope_theta": 1e7, "factor": 2.0,
                    "partial_rotary_factor": 0.25,
                    "original_max_position_embeddings": 1024
                }))
                .unwrap(),
            );
        }),
    ];
    for (what, edit) in edits {
        let mut config = tiny_config();
        edit(&mut config);
        let error = build(&mut tiny_weights("tower."), &config, None)
            .err()
            .unwrap();
        assert!(error.contains(what), "{what}: {error}");
    }
}

/// `fast::rope` throws on a rotated width that is zero, odd or wider than the
/// head, in the middle of a forward pass.
#[test]
fn config_numbers_mlx_cannot_run_are_refused() {
    let refused = |edit: &dyn Fn(&mut Qwen35Config)| {
        let mut config = tiny_config();
        edit(&mut config);
        check_supported(&config).unwrap_err()
    };
    let rope = |key: &'static str, value: f64| {
        refused(&|c| {
            c.rope_parameters.as_mut().unwrap()[key] = serde_json::json!(value);
        })
    };
    check_supported(&tiny_config()).unwrap();
    // Of 16 head dimensions: 0, 5, 18 and -4.
    for factor in [0.0, 0.32, 1.125, -0.25] {
        let error = rope("partial_rotary_factor", factor);
        assert!(error.contains("partial_rotary_factor"), "{error}");
    }
    for theta in [0.0, 1e39] {
        let error = rope("rope_theta", theta);
        assert!(error.contains("rope_theta"), "{error}");
    }
    for eps in [-1.0, f32::INFINITY] {
        let error = refused(&|c| c.rms_norm_eps = eps);
        assert!(error.contains("rms_norm_eps"), "{error}");
    }
}

#[test]
fn load_time_quantization_stays_close_to_bf16() {
    let _guard = mlx_test_guard();
    let x = tiny_input();
    let dense = values(&tower().forward(&x, None, None, None));
    let error = |bits| {
        let quantization = Quantization {
            group_size: 64,
            bits,
        };
        let tower = build(
            &mut tiny_weights("tower."),
            &tiny_config(),
            Some(quantization),
        )
        .unwrap();
        rel_rms(&values(&tower.forward(&x, None, None, None)), &dense)
    };
    let (eight, four) = (error(8), error(4));
    assert!(eight > 0.0 && eight < 0.1, "{eight}");
    assert!(four > eight, "{four} {eight}");
}
