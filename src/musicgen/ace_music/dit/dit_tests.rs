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

use std::path::PathBuf;

use serde_json::Value;

use super::config::tests::tiny;
use super::*;
use crate::imagegen::testing::{assert_noise_head, det, rel_rms, values};
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::qwen3_5_sequence_tower::tests::{add_tower_weights, tiny_weight};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ace_music_dit")
        .join(name)
}

fn refs() -> WeightMap {
    load_safetensors(fixture("refs.safetensors")).unwrap()
}

fn json() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture("refs.json")).unwrap()).unwrap()
}

/// `checkpoint` of `generate_ace_music_dit_fixtures.py`.
fn checkpoint() -> WeightMap {
    let config = tiny(|_| ()).unwrap();
    let mut weights = WeightMap::new();
    add_tower_weights(&mut weights, "model.transformer.", &config.backbone);
    let mut shapes: Vec<(String, Vec<i32>)> = Vec::new();
    for i in 2..8 {
        let p = format!("model.transformer.layers.{i}.refiner_");
        shapes.push((format!("{p}key"), vec![16, 64]));
        shapes.push((format!("{p}value"), vec![16, 64]));
        shapes.push((format!("{p}scale"), vec![]));
    }
    for e in ["prompt_encoder", "lyrics_encoder"] {
        add_tower_weights(&mut weights, &format!("{e}.transformer."), &config.text);
        shapes.push((format!("{e}.norm.weight"), vec![128]));
        shapes.push((format!("{e}.embed_tokens.weight"), vec![50, 128]));
    }
    for (name, out, input) in [
        ("target_proj", 64, 128),
        ("src_proj", 64, 128),
        ("flow_head", 128, 64),
        ("prompt_proj", 64, 128),
        ("lyric_proj", 64, 128),
        ("t_embed.mlp.0", 64, 256),
        ("t_embed.mlp.2", 64, 64),
    ] {
        shapes.push((format!("model.{name}.weight"), vec![out, input]));
        shapes.push((format!("model.{name}.bias"), vec![out]));
    }
    for (name, shape) in [
        ("model.final_norm.weight", vec![64]),
        ("model.proj_in.weight", vec![64, 256, 1]),
        ("model.proj_in.bias", vec![64]),
        ("model.proj_out.weight", vec![64, 64, 1]),
        ("model.proj_out.bias", vec![64]),
        (
            "model.embeddings.ace_music_token_embed.weight",
            vec![32768, 4],
        ),
        ("model.embeddings.ace_music_token_proj.weight", vec![64, 4]),
        ("model.embeddings.mask_embed.weight", vec![2, 64]),
        ("model.embeddings.time_embed.weight", vec![200, 64]),
        ("model.vocal_ref_encoder.null_token", vec![1, 1, 64]),
        ("prompt_null_emb", vec![1, 128]),
        ("lyrics_null_emb", vec![1, 128]),
        ("silence_latents", vec![1, 10, 128]),
    ] {
        shapes.push((name.to_string(), shape));
    }
    for (name, shape) in shapes {
        let value = tiny_weight(&name, &shape);
        weights.insert(name, value);
    }
    weights
}

fn tokenizer() -> ConditionTokenizer {
    let json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
        "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,
        "decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"Caption":1,"en":2},
        "unk_token":"[UNK]"}}"#;
    ConditionTokenizer::new(json.parse().unwrap())
}

fn model(precision: TextEncoderPrecision) -> AceMusicDit {
    let mut weights = checkpoint();
    let config = tiny(|_| ()).unwrap();
    let dit = AceMusicDit::from_weights(&mut weights, config, tokenizer(), precision).unwrap();
    assert!(weights.is_empty(), "unused: {:?}", weights.keys());
    dit
}

fn ids() -> ConditionIds {
    let tiny = &json()["tiny"];
    ConditionIds {
        caption: serde_json::from_value(tiny["caption_ids"].clone()).unwrap(),
        lyrics: serde_json::from_value(tiny["lyrics_ids"].clone()).unwrap(),
    }
}

fn tokens() -> Vec<u32> {
    serde_json::from_value(json()["tiny"]["tokens"].clone()).unwrap()
}

/// Upstream's encoder outputs, so that a later stage is compared on its own.
fn reference_condition(refs: &WeightMap) -> EncodedCondition {
    EncodedCondition {
        caption: mlxcel_core::copy(&refs["caption"]),
        lyrics: mlxcel_core::copy(&refs["lyrics"]),
    }
}

/// `got` is about as far from upstream run in float32 as upstream's own BF16
/// result is. The bound is twice that floor, because kernels round differently
/// between GPUs; a wrong term misses it by far more. The distance to the BF16
/// result is printed only: it holds two independent rounding errors.
/// Returns the distance to upstream's BF16 result, which the quantized checks
/// reuse as this GPU's kernel rounding gap.
fn assert_within_floor(name: &str, got: &MlxArray, refs: &WeightMap) -> f64 {
    let floor = json()["bf16_floor"][name].as_f64().unwrap();
    let got = values(got);
    let native = rel_rms(&got, &values(&refs[name]));
    let wide = rel_rms(&got, &values(&refs[&format!("wide.{name}")]));
    println!("{name}: {native:.2e} to bf16, {wide:.2e} to f32, floor {floor:.2e}");
    assert!(wide < 2.0 * floor, "{name}: {wide} vs {floor}");
    native
}

#[test]
fn text_encoders_match_the_reference_at_each_precision() {
    let _guard = mlx_test_guard();
    let refs = refs();
    // The quantized references come from upstream's BF16 kernels too, so the
    // distance this GPU's BF16 path keeps from them carries over. The bound is
    // 2e-2, or twice that gap where a GPU rounds further from upstream (ROCm).
    let mut gap = std::collections::HashMap::new();
    for (precision, suffix) in [
        (TextEncoderPrecision::Bf16, ""),
        (TextEncoderPrecision::Bits8, ".8bit"),
        (TextEncoderPrecision::Bits4, ".4bit"),
    ] {
        let encoded = model(precision).encode_ids(&ids()).unwrap();
        for (name, got) in [("caption", &encoded.caption), ("lyrics", &encoded.lyrics)] {
            if suffix.is_empty() {
                gap.insert(name, assert_within_floor(name, got, &refs));
            } else {
                let bound = f64::max(2e-2, 2.0 * gap[name]);
                let error = rel_rms(&values(got), &values(&refs[&format!("{name}{suffix}")]));
                println!("{name}{suffix}: {error:.2e}, bound {bound:.2e}");
                assert!(error < bound, "{name}{suffix}: {error} vs {bound}");
            }
        }
    }
}

#[test]
fn one_evaluation_matches_the_reference_in_both_modes() {
    let _guard = mlx_test_guard();
    let (dit, refs, tokens) = (model(TextEncoderPrecision::Bf16), refs(), tokens());
    let condition = reference_condition(&refs);
    let net = &dit.network;
    let text = net.text(&condition.caption, &condition.lyrics);
    let error = rel_rms(&values(&text), &values(&refs["text.whole_odd"]));
    let floor = json()["bf16_floor"]["text.whole_odd"].as_f64().unwrap();
    assert!(error < floor, "projected text: {error} vs {floor}");
    for (name, mode) in [
        ("whole_odd", LatentMode::WholeSong),
        (
            "window",
            LatentMode::Window {
                reference: None,
                redo: 0,
            },
        ),
    ] {
        let layout = Layout::check(&tokens, &LatentRequest::new(mode, 0), 900).unwrap();
        let inputs = net.inputs(&tokens, &layout, 19).unwrap();
        let x = det("latent", &[layout.rows, 128], 1.0, 0.0);
        let value = net.velocity(&x, &inputs, &text, 0.6);
        assert_eq!(mlxcel_core::array_dtype(&value), dtype::BFLOAT16);
        assert_within_floor(
            &format!("velocity.{name}"),
            &frames_of(&value, 0, layout.frames),
            &refs,
        );
    }
}

struct Case {
    name: &'static str,
    frames: usize,
    reference: bool,
    redo: usize,
    cfg_scale: f64,
}

const CASES: [Case; 5] = [
    Case {
        name: "whole_odd",
        frames: 13,
        reference: false,
        redo: 0,
        cfg_scale: 1.0,
    },
    Case {
        name: "whole_even_guided",
        frames: 12,
        reference: false,
        redo: 0,
        cfg_scale: 3.0,
    },
    Case {
        name: "window",
        frames: 13,
        reference: false,
        redo: 0,
        cfg_scale: 1.0,
    },
    Case {
        name: "window_redo",
        frames: 13,
        reference: true,
        redo: 3,
        cfg_scale: 1.0,
    },
    Case {
        name: "window_locked_guided",
        frames: 13,
        reference: true,
        redo: 0,
        cfg_scale: 2.0,
    },
];

#[test]
fn latents_match_the_reference_in_both_modes() {
    let _guard = mlx_test_guard();
    let (dit, refs, tokens) = (model(TextEncoderPrecision::Bf16), refs(), tokens());
    let condition = reference_condition(&refs);
    let reference = det("reference", &[6, 128], 1.0, 0.0);
    let noise = det("noise", &[13, 128], 1.0, 0.0);
    for case in &CASES {
        let mode = if case.name.starts_with("whole") {
            LatentMode::WholeSong
        } else {
            LatentMode::Window {
                reference: case.reference.then_some(&*reference),
                redo: case.redo,
            }
        };
        let noise = frames_of(&noise, 0, case.frames as i32);
        let request = LatentRequest {
            cfg_scale: case.cfg_scale,
            noise: Some(&noise),
            ..LatentRequest::new(mode, 0)
        };
        let mut points = Vec::new();
        let latents = dit
            .generate(&tokens[..case.frames], &condition, &request, |point| {
                points.push(point);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            mlxcel_core::array_shape(&latents),
            [case.frames as i32, 128]
        );
        assert_eq!(mlxcel_core::array_dtype(&latents), dtype::FLOAT32);
        assert_eq!(points.len(), 16);
        assert_eq!(points.iter().filter(|p| p.midpoint).count(), 1);
        assert_within_floor(&format!("latents.{}", case.name), &latents, &refs);
        if case.reference {
            let locked = 6 - case.redo as i32;
            assert_eq!(
                values(&frames_of(&latents, 0, locked)),
                values(&frames_of(&reference, 0, locked)),
                "{}",
                case.name
            );
        }
    }
}

/// The first redone row keeps the reference, the last takes the new result,
/// and no other row is blended.
#[test]
fn cross_fade_covers_exactly_the_redone_rows() {
    let _guard = mlx_test_guard();
    let result = mlxcel_core::full_f32(&[768, 128], 10.0, dtype::FLOAT32);
    let reference = mlxcel_core::full_f32(&[6, 128], 2.0, dtype::FLOAT32);
    let first_column = |redo: i32| {
        let layout = Layout {
            frames: 9,
            rows: 768,
            attended: 9,
            mark_padding: false,
            reference: 6,
            locked: 6 - redo,
        };
        let out = assemble(&result, Some(&reference), &layout);
        assert_eq!(mlxcel_core::array_shape(&out), [9, 128]);
        values(&mlxcel_core::slice(&out, &[0, 0], &[9, 1]))
    };
    assert_eq!(first_column(0), [2., 2., 2., 2., 2., 2., 10., 10., 10.]);
    assert_eq!(first_column(1), [2., 2., 2., 2., 2., 2., 10., 10., 10.]);
    assert_eq!(first_column(3), [2., 2., 2., 2., 6., 10., 10., 10., 10.]);
    assert_eq!(first_column(6)[0], 2.0);
    assert_eq!(first_column(6)[5], 10.0);
}

/// What fills a window past the song reaches none of its frames.
#[test]
fn window_padding_does_not_change_the_song() {
    let _guard = mlx_test_guard();
    let (dit, tokens) = (model(TextEncoderPrecision::Bf16), tokens());
    let condition = reference_condition(&refs());
    let song = det("noise", &[13, 128], 1.0, 0.0);
    let filled = concatenate(
        &song,
        &mlxcel_core::full_f32(&[755, 128], 5.0, dtype::FLOAT32),
        0,
    );
    let run = |noise: &MlxArray| {
        let mode = LatentMode::Window {
            reference: None,
            redo: 0,
        };
        let request = LatentRequest {
            noise: Some(noise),
            steps: 3,
            ..LatentRequest::new(mode, 0)
        };
        values(
            &dit.generate(&tokens, &condition, &request, |_| Ok(()))
                .unwrap(),
        )
    };
    assert_eq!(run(&song), run(&filled));
}

#[test]
fn seeded_noise_matches_the_reference() {
    let _guard = mlx_test_guard();
    let dit = model(TextEncoderPrecision::Bf16);
    let tokens = [1; 4];
    let request = LatentRequest::new(LatentMode::WholeSong, 7);
    let layout = Layout::check(&tokens, &request, 900).unwrap();
    let inputs = dit.network.inputs(&tokens, &layout, 19).unwrap();
    let noise = initial_noise(&request, &layout, &inputs);
    assert_noise_head(
        &values(&noise),
        &values(&refs()["noise.seed7"]),
        0,
        8,
        "seed 7",
    );
}

/// The rows past the song, which the parity bounds are too wide to check: one
/// row of an odd song is attended and starts at silence, the rest of a window
/// is left out everywhere, and neither gets a velocity.
#[test]
fn rows_past_the_song_are_set_up_per_mode() {
    let _guard = mlx_test_guard();
    let dit = model(TextEncoderPrecision::Bf16);
    let tokens = tokens();
    let window = LatentMode::Window {
        reference: None,
        redo: 0,
    };
    for (mode, rows, attended) in [(LatentMode::WholeSong, 14, 14), (window, 768, 13)] {
        let noise = det("noise", &[13, 128], 1.0, 0.0);
        let request = LatentRequest {
            noise: Some(&noise),
            ..LatentRequest::new(mode, 0)
        };
        let layout = Layout::check(&tokens, &request, 900).unwrap();
        let inputs = dit.network.inputs(&tokens, &layout, 19).unwrap();
        let ones = |count: usize| -> Vec<f32> {
            (0..rows).map(|i| f32::from(u8::from(i < count))).collect()
        };
        assert_eq!(values(&inputs.attended), ones(attended));
        assert_eq!(values(&inputs.song), ones(13));
        // Nineteen positions of text and one of time come before the audio.
        let valid = 20 + attended;
        let order = (0..20 + rows).map(|i| if i < valid { valid - 1 - i } else { i });
        assert_eq!(
            values(&inputs.reverse),
            order.map(|i| i as f32).collect::<Vec<_>>()
        );
        let open = values(&inputs.attention)
            .iter()
            .map(|v| *v == 0.0)
            .collect::<Vec<_>>();
        assert_eq!(open, (0..20 + rows).map(|i| i < valid).collect::<Vec<_>>());

        let start = initial_noise(&request, &layout, &inputs);
        let padding = values(&frames_of(&start, 13, rows as i32));
        if attended == rows {
            assert_eq!(padding, values(&frames_of(&inputs.silence, 13, 14)));
        } else {
            assert!(padding.iter().all(|v| *v == 0.0));
        }
        let velocity = mlxcel_core::full_f32(&[rows as i32, 128], 3.0, dtype::BFLOAT16);
        let velocity = values(&song_velocity(&velocity, &inputs.song));
        assert!(velocity[..13 * 128].iter().all(|v| *v == 3.0));
        assert!(velocity[13 * 128..].iter().all(|v| *v == 0.0));
    }
}

/// Time 1 is noise and time 0 is the reference.
#[test]
fn locked_rows_follow_the_flow_line_of_the_reference() {
    let _guard = mlx_test_guard();
    let full = |rows: i32, v: f32| mlxcel_core::full_f32(&[rows, 128], v, dtype::FLOAT32);
    let x = pin_locked(&full(5, 7.0), &full(3, 2.0), &full(5, 10.0), 2, 0.25);
    assert_eq!(
        values(&mlxcel_core::slice(&x, &[0, 0], &[5, 1])),
        [4.0, 4.0, 7.0, 7.0, 7.0]
    );
}

/// One interval by hand: locked rows are the noise at time 1 and halfway to the
/// reference at the midpoint. Exact, because these few rows move the tiny
/// model's result by less than the parity bounds.
#[test]
fn every_evaluation_sees_the_locked_rows_at_its_own_time() {
    let _guard = mlx_test_guard();
    use mlxcel_core::{multiply_scalar, subtract};
    let (dit, tokens) = (model(TextEncoderPrecision::Bf16), tokens());
    let condition = reference_condition(&refs());
    let (reference, noise) = (
        det("reference", &[6, 128], 1.0, 0.0),
        det("noise", &[768, 128], 1.0, 0.0),
    );
    let mode = LatentMode::Window {
        reference: Some(&reference),
        redo: 0,
    };
    let request = LatentRequest {
        noise: Some(&noise),
        steps: 1,
        ..LatentRequest::new(mode, 0)
    };
    let got = dit
        .generate(&tokens, &condition, &request, |_| Ok(()))
        .unwrap();

    let net = &dit.network;
    let layout = Layout::check(&tokens, &request, 900).unwrap();
    let inputs = net.inputs(&tokens, &layout, 19).unwrap();
    let text = net.text(&condition.caption, &condition.lyrics);
    let velocity =
        |x: &MlxArray, time| song_velocity(&net.velocity(x, &inputs, &text, time), &inputs.song);
    let middle = subtract(&noise, &multiply_scalar(&velocity(&noise, 1.0), 0.5));
    let halfway = multiply_scalar(&mlxcel_core::add(&reference, &frames_of(&noise, 0, 6)), 0.5);
    let middle = concatenate(&halfway, &frames_of(&middle, 6, 768), 0);
    let end = subtract(&noise, &velocity(&middle, 0.5));
    let error = rel_rms(
        &values(&frames_of(&got, 6, 13)),
        &values(&frames_of(&end, 6, 13)),
    );
    assert!(error < 1e-4, "{error}");
}

/// The midpoint is off the grid: it reads the momentum and must not move it.
#[test]
fn a_midpoint_evaluation_leaves_the_momentum_alone() {
    let _guard = mlx_test_guard();
    let native = |name: &str| mlxcel_core::astype(&det(name, &[4, 128], 1.0, 0.0), dtype::BFLOAT16);
    let pairs = [0, 1, 2].map(|i| (native(&format!("c{i}")), native(&format!("u{i}"))));
    let song = mlxcel_core::full_f32(&[4, 1], 1.0, dtype::FLOAT32);
    let params = tiny(|_| ()).unwrap().guidance(3.0);
    let run = |steps: &[(usize, bool)]| -> Vec<Vec<f32>> {
        let mut guidance = Guidance::new(params, 4);
        steps
            .iter()
            .map(|(i, midpoint)| {
                let (cond, uncond) = &pairs[*i];
                values(&guidance.combine(cond, uncond, &song, *midpoint).unwrap())
            })
            .collect()
    };
    let with_midpoint = run(&[(0, false), (1, true), (2, false)]);
    assert_eq!(with_midpoint[2], run(&[(0, false), (2, false)])[1]);
    // Both later evaluations do read the momentum of the first.
    assert_ne!(with_midpoint[1], run(&[(1, true)])[0]);
    assert_ne!(with_midpoint[2], run(&[(2, false)])[0]);
}

#[test]
fn an_error_before_an_evaluation_stops_the_run() {
    let _guard = mlx_test_guard();
    let dit = model(TextEncoderPrecision::Bf16);
    let condition = reference_condition(&refs());
    let mut calls = 0;
    let request = LatentRequest::new(LatentMode::WholeSong, 0);
    let result = dit.generate(&tokens(), &condition, &request, |_| {
        calls += 1;
        if calls == 2 {
            bail!("cancelled");
        }
        Ok(())
    });
    assert_eq!(result.err().unwrap().to_string(), "cancelled");
    assert_eq!(calls, 2);
}

#[test]
fn token_ids_outside_the_vocabulary_are_refused() {
    let _guard = mlx_test_guard();
    let mut ids = ids();
    ids.lyrics.push(50);
    let dit = model(TextEncoderPrecision::Bf16);
    let error = dit.encode_ids(&ids).err().unwrap().to_string();
    assert!(error.contains("50"), "{error}");
}

#[test]
fn an_empty_token_sequence_is_refused() {
    let _guard = mlx_test_guard();
    let dit = model(TextEncoderPrecision::Bf16);
    let mut ids = ids();
    ids.lyrics.clear();
    let error = dit.encode_ids(&ids).err().unwrap().to_string();
    assert!(error.contains("no tokens"), "{error}");
}

#[test]
fn network_and_embedding_tensors_must_be_floating_point() {
    let _guard = mlx_test_guard();
    for (name, shape) in [
        ("model.target_proj.weight", &[64, 128][..]),
        ("model.embeddings.mask_embed.weight", &[2, 64]),
        ("prompt_encoder.embed_tokens.weight", &[50, 128]),
    ] {
        let mut weights = checkpoint();
        weights.insert(
            name.to_string(),
            mlxcel_core::zeros(shape, dtype::COMPLEX64),
        );
        let config = tiny(|_| ()).unwrap();
        let precision = TextEncoderPrecision::Bf16;
        let error = AceMusicDit::from_weights(&mut weights, config, tokenizer(), precision)
            .err()
            .unwrap();
        assert_eq!(
            error.to_string(),
            format!("tensor {name} is not floating point")
        );
    }
}

/// A scale that fits float32 can still overflow the state, and the caller's own
/// arrays may hold anything.
#[test]
fn latents_that_are_not_finite_are_an_error() {
    let _guard = mlx_test_guard();
    let (dit, tokens) = (model(TextEncoderPrecision::Bf16), tokens());
    let condition = reference_condition(&refs());
    let nan = mlxcel_core::full_f32(&[13, 128], f32::NAN, dtype::FLOAT32);
    let plain = LatentRequest {
        steps: 2,
        ..LatentRequest::new(LatentMode::WholeSong, 0)
    };
    for request in [
        LatentRequest {
            cfg_scale: 3e38,
            ..plain
        },
        LatentRequest {
            noise: Some(&nan),
            ..plain
        },
    ] {
        let error = dit
            .generate(&tokens, &condition, &request, |_| Ok(()))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("not finite"), "{error}");
    }
}

#[test]
fn a_condition_of_another_width_is_refused() {
    let _guard = mlx_test_guard();
    let dit = model(TextEncoderPrecision::Bf16);
    let mut condition = reference_condition(&refs());
    condition.lyrics = mlxcel_core::zeros(&[4, 64], dtype::BFLOAT16);
    let request = LatentRequest::new(LatentMode::WholeSong, 0);
    let error = dit
        .generate(&tokens(), &condition, &request, |_| Ok(()))
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("lyrics has width 64"), "{error}");
}

fn write_checkpoint(dir: &Path, weights: &WeightMap) {
    let arrays: Vec<(String, Vec<usize>, safetensors::Dtype, Vec<u8>)> = weights
        .iter()
        .map(|(name, value)| {
            mlxcel_core::eval(value);
            let shape = mlxcel_core::array_shape(value);
            let dt = match mlxcel_core::array_dtype(value) {
                dtype::FLOAT32 => safetensors::Dtype::F32,
                _ => safetensors::Dtype::BF16,
            };
            let shape = shape.iter().map(|d| *d as usize).collect();
            let data = mlxcel_core::array_to_raw_bytes(value).to_vec();
            (name.clone(), shape, dt, data)
        })
        .collect();
    let views = arrays.iter().map(|(name, shape, dt, data)| {
        let view = safetensors::tensor::TensorView::new(*dt, shape.clone(), data).unwrap();
        (name.clone(), view)
    });
    safetensors::serialize_to_file(views, None, &dir.join("weights.safetensors")).unwrap();
    std::fs::write(
        dir.join("config.json"),
        json()["tiny"]["config"].to_string(),
    )
    .unwrap();
    std::fs::create_dir_all(dir.join("tokenizer")).unwrap();
    tokenizer().save(&dir.join("tokenizer/tokenizer.json"));
}

/// From files on disk to latents, through the public API only; and a
/// checkpoint without its refiner is refused with a typed error.
#[test]
fn loads_a_directory_and_generates() {
    let _guard = mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let mut weights = checkpoint();
    write_checkpoint(dir.path(), &weights);
    let dit = AceMusicDit::load(dir.path(), TextEncoderPrecision::Bits4).unwrap();
    let condition = Condition {
        caption: "a".to_string(),
        lyrics: String::new(),
        duration_seconds: 1.0,
        bpm: None,
        time_signature: None,
        key_scale: None,
        vocal_language: "zxx".to_string(),
    };
    let encoded = dit.encode_condition(&condition).unwrap();
    let request = LatentRequest {
        steps: 2,
        ..LatentRequest::new(LatentMode::WholeSong, 3)
    };
    let latents = dit
        .generate(&tokens(), &encoded, &request, |_| Ok(()))
        .unwrap();
    assert!(values(&latents).iter().all(|v| v.is_finite()));

    weights.retain(|name, _| !name.contains("refiner_"));
    write_checkpoint(dir.path(), &weights);
    let error = AceMusicDit::load(dir.path(), TextEncoderPrecision::Bits4)
        .err()
        .unwrap();
    let typed = error.downcast_ref::<RefinerError>();
    assert_eq!(typed, Some(&RefinerError::Missing { first: 2, last: 7 }));
}
