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

//! Seed-fixed parity against upstream mlx-vlm on the real Klein package.
//!
//! The tests are `#[ignore]`: they need the
//! `black-forest-labs/flux-3-image-klein` package (`MLXCEL_TEST_FLUX3_DIR`,
//! default `models/flux-3-image-klein`), the upstream oracle written by
//! `tests/fixtures/flux3/generate_flux3_oracle.py` (`MLXCEL_FLUX3_ORACLE_DIR`),
//! a GPU, and `MLX_ENABLE_TF32=0`. Each skips when its inputs are absent.
//!
//! The image cases condition on upstream's own text features, as the issue
//! asks, so the bound measures the transformer, sampler and VAE; the
//! end-to-end case on mlxcel's own features is reported alongside.

use std::path::{Path, PathBuf};

use image::GenericImageView;

use super::conditioner::PromptFeatures;
use super::pipeline::{RunSpec, f32_values, image_ids, initial_noise, timesteps};
use super::transformer::{Flux3Inputs, ModeInput};
use super::weights::load_vae;
use super::*;
use crate::imagegen::Flux2Vae;
use crate::imagegen::flux2::parity_tests::{bf16_tensor, f32_tensor};
use crate::imagegen::testing::{psnr, rel_rms};

const TEAPOT: &str = "A studio photograph of a red ceramic teapot";
const EDIT: &str = "Make the teapot cobalt blue";
const PSNR_MIN: f64 = 30.0;
const VELOCITY_REL_MAX: f64 = 1e-2;

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn package() -> Option<PathBuf> {
    let dir = std::env::var_os("MLXCEL_TEST_FLUX3_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join("models/flux-3-image-klein"));
    dir.join("model.safetensors").is_file().then_some(dir)
}

fn oracle() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("MLXCEL_FLUX3_ORACLE_DIR")?);
    dir.join("tokens.json").is_file().then_some(dir)
}

fn inputs() -> Option<(PathBuf, PathBuf)> {
    match (package(), oracle()) {
        (Some(p), Some(o)) => Some((p, o)),
        _ => {
            eprintln!("skipping: the FLUX.3 package or the upstream oracle is absent");
            None
        }
    }
}

/// Upstream's text features as a cache entry.
fn upstream_features(oracle: &Path, name: &str) -> PromptFeatures {
    let path = oracle.join(format!("{name}_features.safetensors"));
    let (raw, values) = bf16_tensor(&path, "embeds_bf16_bits");
    let bytes = std::fs::read(&path).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let shape: Vec<i32> = tensors
        .tensor("embeds_bf16_bits")
        .unwrap()
        .shape()
        .iter()
        .map(|&d| d as i32)
        .collect();
    assert_eq!(raw.len(), values.len() * 2);
    let embeds = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&values, &shape),
        mlxcel_core::dtype::BFLOAT16,
    );
    let ids: Vec<i32> = tensors
        .tensor("text_ids")
        .unwrap()
        .data()
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let t = shape[1];
    let text_ids = mlxcel_core::from_slice_i32(&ids, &[t, 4]);
    PromptFeatures { embeds, text_ids }
}

fn png(path: &Path) -> Vec<u8> {
    image::open(path).unwrap().to_rgb8().into_raw()
}

fn bytes(a: &mlxcel_core::MlxArray) -> Vec<u8> {
    let a = mlxcel_core::copy(a);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a).to_vec()
}

fn tokens_json(oracle: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(oracle.join("tokens.json")).unwrap()).unwrap()
}

fn as_i32(v: &serde_json::Value) -> Vec<i32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect()
}

#[test]
#[ignore = "needs the flux-3-image-klein package, the upstream oracle and a GPU"]
fn tokens_and_noise_match_upstream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let Some((dir, oracle)) = inputs() else {
        return;
    };
    let model = Flux3Model::load(&dir).unwrap();
    let tokens = tokens_json(&oracle);
    for name in ["teapot", "edit", "empty"] {
        let prompt = match name {
            "teapot" => TEAPOT,
            "edit" => EDIT,
            _ => "",
        };
        let (ids, mask) = model.pipeline().tokenizer.tokenize(prompt, None).unwrap();
        assert_eq!(ids, as_i32(&tokens[name]["input_ids"]), "{name} ids");
        assert_eq!(mask, as_i32(&tokens[name]["attention_mask"]), "{name} mask");
        assert_eq!(ids.len() % 80, 0, "{name} padded to a multiple of 80");
    }
    let want = f32_tensor(&oracle.join("noise_512_seed42.safetensors"), "noise");
    let got = f32_values(&initial_noise(42, 1, 512, 512, 128));
    let mismatches = got
        .iter()
        .zip(&want)
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count();
    eprintln!("flux3 noise: {mismatches} of {} values differ", got.len());
    assert_eq!(mismatches, 0, "initial noise is not bit-identical");
}

#[test]
#[ignore = "needs the flux-3-image-klein package, the upstream oracle and a GPU"]
fn text_features_and_one_step_match_upstream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let Some((dir, oracle)) = inputs() else {
        return;
    };
    let model = Flux3Model::load(&dir).unwrap();
    let pipeline = model.pipeline();
    let upstream = upstream_features(&oracle, "teapot");
    let ours = pipeline.encode(TEAPOT, None).unwrap();
    let features_rel = rel_rms(&f32_values(&ours.embeds), &f32_values(&upstream.embeds));
    eprintln!("flux3 text features rel RMS vs upstream: {features_rel:.3e}");
    assert!(features_rel < 5e-2, "text features rel RMS {features_rel}");

    pipeline.ensure_transformer_and_vae().unwrap();
    let transformer = pipeline.transformer.borrow();
    let transformer = transformer.as_ref().unwrap();
    let noise = initial_noise(42, 1, 512, 512, 128);
    let ids = image_ids(512, 512, None, 0.5);
    let schedule = timesteps(16, pipeline.config().alpha).unwrap();
    let step = oracle.join("step0.safetensors");
    let t = f32_tensor(&step, "t");
    assert_eq!(t, schedule[..2]);
    let velocity = transformer
        .forward(
            &Flux3Inputs {
                image: ModeInput {
                    tokens: &noise,
                    ids: &ids,
                },
                image_cond: None,
                text: ModeInput {
                    tokens: &upstream.embeds,
                    ids: &upstream.text_ids,
                },
            },
            schedule[0],
            Some(schedule[1]),
        )
        .unwrap();
    let rel = rel_rms(&f32_values(&velocity), &f32_tensor(&step, "velocity"));
    eprintln!("flux3 step-0 velocity rel RMS vs upstream: {rel:.3e}");
    assert!(rel < VELOCITY_REL_MAX, "velocity rel RMS {rel}");
}

#[test]
#[ignore = "needs the flux-3-image-klein package, the upstream oracle and a GPU"]
fn generation_and_edit_match_upstream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let Some((dir, oracle)) = inputs() else {
        return;
    };
    let model = Flux3Model::load(&dir).unwrap();
    let pipeline = model.pipeline();
    let spec = |prompt, references, crop| RunSpec {
        prompt,
        negative: "",
        references,
        encoded_references: None,
        seed: 42,
        steps: 16,
        width: 512,
        height: 512,
        guidance: 1.0,
        batch: 1,
        max_sequence_length: None,
        crop,
    };

    // Generation on upstream's features.
    pipeline.prime_prompt(TEAPOT, None, upstream_features(&oracle, "teapot"));
    let image = pipeline.run(&spec(TEAPOT, &[], None)).unwrap();
    let want = png(&oracle.join("teapot_512.png"));
    let generate_psnr = psnr(&bytes(&image), &want);
    eprintln!("flux3 512x512 generate on upstream features: {generate_psnr:.2} dB");

    // The edit of upstream's teapot, on upstream's features.
    let reference = image::open(oracle.join("teapot_512.png")).unwrap();
    assert_eq!(reference.dimensions(), (512, 512));
    let plan = Flux3Model::plan_edit(std::slice::from_ref(&reference), 512, 512).unwrap();
    assert_eq!((plan.size, plan.crop), ((512, 512), None));
    pipeline.prime_prompt(EDIT, None, upstream_features(&oracle, "edit"));
    let edited = pipeline.run(&spec(EDIT, &plan.references, None)).unwrap();
    let edit_psnr = psnr(&bytes(&edited), &png(&oracle.join("edit_512.png")));
    eprintln!("flux3 512x512 single-reference edit on upstream features: {edit_psnr:.2} dB");

    // The encoded reference itself.
    let vae = pipeline.vae.borrow();
    let (tokens, _) =
        super::edit::encode_references(vae.as_ref().unwrap(), &plan.references, 0.5).unwrap();
    drop(vae);
    let want_tokens = f32_tensor(&oracle.join("edit_reference_tokens.safetensors"), "tokens");
    // Upstream's oracle tokens are the f32 encoder output; ours are rounded
    // to bf16 for the transformer, as upstream rounds them too.
    let tokens_rel = rel_rms(&f32_values(&tokens), &want_tokens);
    eprintln!("flux3 reference tokens rel RMS vs upstream: {tokens_rel:.3e}");

    // End to end, on mlxcel's own text features.
    let own = Flux3Model::load(&dir).unwrap();
    let image = own.pipeline().run(&spec(TEAPOT, &[], None)).unwrap();
    let end_to_end = psnr(&bytes(&image), &want);
    eprintln!("flux3 512x512 generate end to end: {end_to_end:.2} dB");

    assert!(generate_psnr >= PSNR_MIN, "generate {generate_psnr:.2} dB");
    assert!(edit_psnr >= PSNR_MIN, "edit {edit_psnr:.2} dB");
    assert!(tokens_rel < 1e-2, "reference tokens rel RMS {tokens_rel}");
}

#[test]
#[ignore = "needs the flux-3-image-klein package and a GPU"]
fn the_autoencoder_map_reproduces_the_diffusers_copy() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let Some(dir) = package() else {
        eprintln!("skipping: the FLUX.3 package is absent");
        return;
    };
    if !dir
        .join("vae/diffusion_pytorch_model.safetensors")
        .is_file()
    {
        eprintln!("skipping: the package has no Diffusers vae/ copy");
        return;
    }
    // Tensor for tensor.
    let bfl = mlxcel_core::weights::load_safetensors(dir.join("ae.safetensors")).unwrap();
    let mapped = super::weights::bfl_vae_to_diffusers(bfl, 4).unwrap();
    let diffusers =
        mlxcel_core::weights::load_safetensors(dir.join("vae/diffusion_pytorch_model.safetensors"))
            .unwrap();
    let mut mapped_keys: Vec<&String> = mapped.keys().collect();
    let mut diffusers_keys: Vec<&String> = diffusers
        .keys()
        .filter(|k| !k.ends_with("num_batches_tracked"))
        .collect();
    mapped_keys.sort();
    diffusers_keys.sort();
    assert_eq!(mapped_keys, diffusers_keys, "key sets differ");
    let mut differing = 0;
    for (key, value) in &mapped {
        let other = &diffusers[key];
        assert_eq!(
            mlxcel_core::array_shape(value),
            mlxcel_core::array_shape(other),
            "{key}"
        );
        if f32_values(value) != f32_values(other) {
            differing += 1;
        }
    }
    eprintln!(
        "flux3 ae.safetensors vs vae/: {differing} of {} tensors differ",
        mapped.len()
    );
    assert_eq!(differing, 0);

    // And the two loads encode and decode alike.
    let ours = load_vae(&dir.join("ae.safetensors")).unwrap();
    let theirs = Flux2Vae::load_with_dtype(&dir, true, mlxcel_core::dtype::FLOAT32).unwrap();
    let pixels: Vec<f32> = (0..3 * 64 * 64)
        .map(|i| ((i * 37 % 255) as f32) / 127.5 - 1.0)
        .collect();
    let pixels = mlxcel_core::from_slice_f32(&pixels, &[1, 3, 64, 64]);
    let a = f32_values(&ours.encode(&pixels).unwrap());
    let b = f32_values(&theirs.encode(&pixels).unwrap());
    assert_eq!(a, b, "encode differs");
    let latents = mlxcel_core::from_slice_f32(
        &(0..32 * 8 * 8)
            .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
            .collect::<Vec<_>>(),
        &[1, 32, 8, 8],
    );
    let a = f32_values(&ours.decode(&latents).unwrap());
    let b = f32_values(&theirs.decode(&latents).unwrap());
    assert_eq!(a, b, "decode differs");
}

#[test]
#[ignore = "needs the flux-3-image-klein package"]
fn requests_are_checked_against_the_real_package() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let Some(dir) = package() else {
        eprintln!("skipping: the FLUX.3 package is absent");
        return;
    };
    let model = Flux3Model::load(&dir).unwrap();
    assert_eq!(model.family(), "flux3");
    assert_eq!(model.variant(), Some("flux3-klein"));
    let defaults = model.defaults(ImageTask::Generate);
    assert_eq!((defaults.steps, defaults.guidance), (16, 1.0));
    let mut req = ImageRequest::generate(TEAPOT, 42);
    assert!(model.check_request(&req).is_ok());
    req.extra
        .insert("upsample_prompt".into(), serde_json::Value::Bool(true));
    let e = model.check_request(&req).unwrap_err().to_string();
    assert!(e.contains("upsample_prompt"), "{e}");
    let mut req = ImageRequest::generate(TEAPOT, 42);
    req.guidance = Some(3.5);
    let e = model.check_request(&req).unwrap_err().to_string();
    assert!(e.contains("guidance 1"), "{e}");
    let mut req = ImageRequest::generate(TEAPOT, 42);
    req.negative_prompt = Some("blurry".into());
    assert!(model.check_request(&req).is_err());
    let mut req = ImageRequest::generate(TEAPOT, 42);
    req.task = ImageTask::Edit;
    req.reference_images = (0..11)
        .map(|_| image::DynamicImage::new_rgb8(64, 64))
        .collect();
    let e = model.check_request(&req).unwrap_err().to_string();
    assert!(e.contains("between 1 and 10"), "{e}");
}
