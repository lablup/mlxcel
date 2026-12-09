// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! Parity with mlx-vlm on the released `speridlabs/idol` checkpoint.
//!
//! `MLXCEL_TEST_IDOL_DIR` names the checkpoint directory. The sampler and
//! decoder references are committed (`tests/fixtures/idol/reference.safetensors`);
//! the encoder reference needs the gated DINOv3-H+ and FLUX.2-dev VAE weights
//! and is generated locally with `tests/fixtures/idol/generate_reference.py
//! --encoders` (`MLXCEL_TEST_IDOL_ENCODER_REFERENCE`, `MLXCEL_TEST_IDOL_DINOV3`,
//! `MLXCEL_TEST_IDOL_FLUX2_VAE`).
use super::test_support::{host, relative_error};
use super::*;

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn checkpoint() -> Option<PathBuf> {
    let dir = env_path("MLXCEL_TEST_IDOL_DIR");
    if dir.is_none() {
        eprintln!("skipping: MLXCEL_TEST_IDOL_DIR is not set");
    }
    dir
}

fn reference() -> WeightMap {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/idol/reference.safetensors"
    );
    mx::weights::load_safetensors(path).expect("IDOL reference fixture")
}

fn tensor<'a>(map: &'a WeightMap, key: &str) -> &'a MlxArray {
    map.get(key)
        .unwrap_or_else(|| panic!("reference has no {key}"))
}

fn head(x: &MlxArray, n: i32) -> Vec<f32> {
    host(&mx::slice(&mx::reshape(x, &[-1]), &[0], &[n]))
}

/// The seeded condition and noise of the reference, regenerated with MLX's
/// generator; checks they reproduce the recorded leading values bit for bit.
fn seeded_inputs(idol: &Idol, r: &WeightMap) -> (Condition, Array, Array) {
    // SAFETY: null keys select MLX's global key sequence, as upstream.
    let (feature1, feature2) = unsafe {
        mx::random_seed(1234);
        (
            mx::random_normal(&[1, 4101, 1280], F32, std::ptr::null()),
            mx::random_normal(&[1, 4101, 128], F32, std::ptr::null()),
        )
    };
    mx::random_seed(7);
    let (latent, camera) = idol.noise(1);
    for (name, value) in [
        ("sample.feature1_head", &feature1),
        ("sample.feature2_head", &feature2),
        ("sample.noise_latent_head", &latent),
    ] {
        assert_eq!(
            head(value, 64),
            host(tensor(r, name)),
            "{name}: MLX RNG differs"
        );
    }
    assert_eq!(host(&camera), host(tensor(r, "sample.noise_camera")));
    (Condition { feature1, feature2 }, latent, camera)
}

/// Upstream's own sequential and `batch_cfg` guided results, the same
/// computation at batch 1 and 2, differ from each other by 1.08e-2 in the
/// latent and 5.4e-3 in the camera (`sample.*` against `sample_batch_cfg.*`
/// in the fixture). Its 4-step latent also moves by 8.9e-3 (camera 1.3e-2)
/// when only its compiled tanh-GELU is replaced by the op-by-op formula, a
/// change of one f16 ulp in 30 of 8,193 activations, and by 9.7e-4 without
/// guidance; guidance 3 multiplies the difference of two passes by four. The
/// unguided latent bound is the issue's 3e-3; the guided one is 5e-3, under
/// that sensitivity.
#[test]
#[ignore = "requires MLXCEL_TEST_IDOL_DIR"]
fn four_step_sampling_matches_mlx_vlm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let Some(dir) = checkpoint() else { return };
    let idol = Idol::load(&dir).unwrap();
    let r = reference();
    for (name, batch_cfg, cfg_strength, bound) in [
        ("sample_unguided", false, 0.0, 3e-3),
        ("sample", false, 3.0, 5e-3),
        ("sample_batch_cfg", true, 3.0, 5e-3),
    ] {
        // The camera is one token of five values read from attention over
        // 12,294 tokens; upstream's own camera moves by 1.3e-2 under the GELU
        // change above.
        let camera_bound = 2e-2;
        let (cond, latent, camera) = seeded_inputs(&idol, &r);
        let options = sampler::SamplingOptions {
            steps: 4,
            cfg_strength,
            batch_cfg,
            ..Default::default()
        };
        let (latent, camera) =
            sampler::sample_flow(&idol.denoiser, latent, camera, &cond, &options).unwrap();
        let latent_error =
            relative_error(&host(&latent), &host(tensor(&r, &format!("{name}.latent"))));
        let camera_error =
            relative_error(&host(&camera), &host(tensor(&r, &format!("{name}.camera"))));
        eprintln!("{name}: latent relative error {latent_error:.3e}, camera {camera_error:.3e}");
        assert!(latent_error < bound, "{name} latent {latent_error}");
        assert!(camera_error < camera_bound, "{name} camera {camera_error}");
    }
}

fn compare_gaussians(g: &gaussian::IdolGaussians, r: &WeightMap, label: &str) {
    let keep = mx::array_shape(tensor(r, "decode.opacity"))[0] as usize;
    let columns: [(&str, Vec<f32>); 5] = [
        ("xyz", g.xyz.iter().flatten().copied().collect()),
        (
            "features_dc",
            g.features_dc.iter().flatten().copied().collect(),
        ),
        ("scaling", g.scaling.iter().flatten().copied().collect()),
        ("rotation", g.rotation.iter().flatten().copied().collect()),
        ("opacity", g.opacity.clone()),
    ];
    for (name, values) in columns {
        let expected = host(tensor(r, &format!("decode.{name}")));
        let width = expected.len() / keep;
        assert_eq!(values.len(), 32768 * width, "{label} {name} count");
        let error = relative_error(&values[..expected.len()], &expected);
        let sums: Vec<f32> = (0..width)
            .map(|c| values.iter().skip(c).step_by(width).sum())
            .collect();
        let sum_error = relative_error(&sums, &host(tensor(r, &format!("decode.{name}_sum"))));
        eprintln!("{label} {name}: relative error {error:.3e}, column sums {sum_error:.3e}");
        assert!(error < 1e-3, "{label} {name} {error}");
        assert!(sum_error < 1e-3, "{label} {name} sums {sum_error}");
    }
}

#[test]
#[ignore = "requires MLXCEL_TEST_IDOL_DIR"]
fn decode_with_recorded_uniforms_matches_mlx_vlm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let Some(dir) = checkpoint() else { return };
    let idol = Idol::load(&dir).unwrap();
    let r = reference();
    let latent = tensor(&r, "sample.latent");

    // The Gaussian decoder on upstream's points.
    let points = mx::copy(tensor(&r, "decode.points"));
    let features = idol.decoder_gs.forward(&points, latent).unwrap();
    let g = idol.decoder_gs.activate(&points, &features).unwrap();
    compare_gaussians(&g, &r, "upstream points");

    // The octree level by level on upstream's cells, with its offsets. A cell
    // whose child probabilities sit on a systematic-sampling boundary can split
    // differently when a logit differs in its last bits, and then every later
    // level sees other cells, so the levels are checked on upstream's cells
    // rather than chained. MLX builds differ in a few of this decoder's
    // kernels (bit-identical logits at 1, 8, 543, 935 and 1024 cells, about
    // 1e-3 apart at 20, 65 and 200), which can flip such a cell.
    let mut flipped = 0;
    let mut cells = 0;
    for depth in 1..=idol.config.max_voxel_level {
        let coords = tensor(&r, &format!("decode.cells_{depth}"));
        let counts = tensor(&r, &format!("decode.counts_{depth}"));
        let offsets = tensor(&r, &format!("decode.uniform_{}", depth - 1));
        let centers = mx::divide(
            &mx::add(&mx::astype(coords, F32), &layers::scalar(0.5, F32)),
            &layers::scalar(f64::from(1u32 << (depth - 1)), F32),
        );
        let level = mx::full_f32(&[1], (1u32 << depth) as f32, mx::dtype::INT32);
        let logits = idol.decoder.forward(&centers, &level, latent).unwrap();
        let sampled = octree::systematic_sample(&mx::softmax(&logits, -1), counts, offsets);
        let ours = octree::int_values(&sampled).unwrap();
        let theirs = octree::int_values(tensor(&r, &format!("decode.sampled_{depth}"))).unwrap();
        assert_eq!(ours.len(), theirs.len(), "level {depth}");
        let differ = ours
            .chunks(8)
            .zip(theirs.chunks(8))
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "octree level {depth}: {differ} of {} cells split differently",
            ours.len() / 8
        );
        flipped += differ;
        cells += ours.len() / 8;
    }
    // A defect in the decoder moves most splits; one percent of the cells
    // bounds the boundary flips (6 of 2,804 measured on GB10).
    assert!(
        flipped * 100 <= cells,
        "{flipped} of {cells} octree cells split differently"
    );

    // The chained decode with MLX's own generator: 1024 anchors, finite.
    mx::random_seed(11);
    let (points, g) = idol.decode(latent, 32768, &mut Uniforms::Global).unwrap();
    assert_eq!(mx::array_shape(&points), [1, 1024, 3]);
    assert_eq!(g.len(), 32768);
    assert!(g.to_ply_gaussians().is_ok());
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn rgb(map: &WeightMap, key: &str) -> image::RgbImage {
    let value = tensor(map, key);
    let s = mx::array_shape(value);
    mx::eval(value);
    image::RgbImage::from_raw(s[1] as u32, s[0] as u32, mx::array_to_raw_bytes(value)).unwrap()
}

#[test]
#[ignore = "requires the IDOL checkpoint, the gated encoders and a generated encoder reference"]
fn encoders_match_mlx_vlm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (Some(dir), Some(reference), Some(dinov3), Some(vae)) = (
        checkpoint(),
        env_path("MLXCEL_TEST_IDOL_ENCODER_REFERENCE"),
        env_path("MLXCEL_TEST_IDOL_DINOV3"),
        env_path("MLXCEL_TEST_IDOL_FLUX2_VAE"),
    ) else {
        eprintln!("skipping: encoder reference or checkpoints not set");
        return;
    };
    let r = mx::weights::load_safetensors(&reference).unwrap();

    // BiRefNet on upstream's resized RGB image.
    let remover =
        birefnet::BiRefNet::from_weights(&load_weights(&dir, "birefnet").unwrap()).unwrap();
    let resized = rgb(&r, "resized_rgb");
    let alpha: Vec<u8> = remover
        .remove_background(&resized)
        .unwrap()
        .pixels()
        .map(|p| p[3])
        .collect();
    let expected_alpha = {
        let value = tensor(&r, "alpha");
        mx::eval(value);
        mx::array_to_raw_bytes(value)
    };
    let worst = alpha
        .iter()
        .zip(&expected_alpha)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    let off = alpha
        .iter()
        .zip(&expected_alpha)
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "BiRefNet alpha: max difference {worst} levels, {off} of {} pixels differ",
        alpha.len()
    );
    assert!(worst <= 1, "alpha differs by {worst} levels");

    // DINOv3 and the VAE on upstream's prepared image, with its posterior noise.
    let encoder =
        conditioning::ImageEncoder::load(&dinov3, &vae, mx::dtype::BFLOAT16, 1024).unwrap();
    let prepared = rgb(&r, "prepared");
    let (mean, _) = encoder.posterior(&prepared).unwrap();
    let mean_error = relative_error(&host(&mean), &host(tensor(&r, "vae_mean")));
    let cond = encoder
        .encode(&prepared, Some(tensor(&r, "vae_noise")))
        .unwrap();
    let f1 = host(&cond.feature1);
    let f1_ref = host(tensor(&r, "feature1"));
    let overall = cosine(&f1, &f1_ref);
    let worst_token = f1
        .chunks(1280)
        .zip(f1_ref.chunks(1280))
        .map(|(a, b)| cosine(a, b))
        .fold(f64::INFINITY, f64::min);
    let f2_error = relative_error(&host(&cond.feature2), &host(tensor(&r, "feature2")));
    eprintln!(
        "DINOv3 cosine {overall:.6} (worst token {worst_token:.6}); VAE mean relative error \
         {mean_error:.3e}; feature2 relative error {f2_error:.3e}"
    );
    assert!(overall > 0.999, "DINOv3 cosine {overall}");
    assert!(mean_error < 3e-2, "VAE mean {mean_error}");
    // `feature2` is the normalized, patchified posterior sample: it carries
    // the posterior mean error.
    assert!(f2_error < 3e-2, "feature2 {f2_error}");
}
