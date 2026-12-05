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

use serde_json::json;

use super::*;

/// The root `config.json` of `black-forest-labs/flux-3-image-klein` at
/// revision 3b767ff9.
fn published() -> Value {
    json!({
        "format_version": 1,
        "model": "flux-3-image-klein",
        "quantization": null,
        "torch_dtype": "bfloat16",
        "dit": {
            "hidden": 3072, "heads": 24, "depth": 5, "depth_single": 28,
            "mlp_ratio": 3.0, "axes_dim": [32, 32, 32, 32], "theta": 10000,
            "in_channels": {"image": 128, "image_cond": 128, "text": 20480},
            "out_modes": ["image"], "vec_in_dim": null,
            "image_rope_scale": 0.5, "flow_map": true
        },
        "text_encoder": {
            "path": "text_encoder", "tokenizer": "text_encoder",
            "layers": [4, 8, 12, 16, 20, 24, 28, 32],
            "pad_multiple": 80, "max_tokens": 8192, "dtype": "bfloat16"
        },
        "vae": {"path": "ae.safetensors", "dtype": "float32"},
        "sampler": {"steps": 16, "guidance": null, "alpha": 6.93, "size": [1024, 1024]}
    })
}

fn err(v: &Value) -> String {
    format!("{:#}", Flux3Config::from_value(v).unwrap_err())
}

#[test]
fn the_published_klein_package_is_flux3() {
    assert!(is_flux3_config(&published()));
    let config = Flux3Config::from_value(&published()).unwrap();
    assert_eq!(config, Flux3Config::default());
    assert_eq!(config.variant(), "flux3-klein");
    assert_eq!(config.mlp_hidden(), 9216);
    assert_eq!(config.head_dim(), 128);
    assert_eq!(config.last_text_layer(), 32);
    // `max_tokens` 8192 is capped to the reference encoder's 4096.
    assert_eq!(config.max_tokens, MAX_TEXT_TOKENS);
    // A null `sampler.guidance` is 1.
    assert_eq!(config.default_guidance, 1.0);
}

#[test]
fn the_base_package_takes_its_sampler_block() {
    let mut base = published();
    base["model"] = json!("flux-3-image-klein-base");
    base["dit"]["flow_map"] = json!(false);
    base["sampler"] = json!({"steps": 50, "guidance": 3.5, "alpha": 6.93});
    let config = Flux3Config::from_value(&base).unwrap();
    assert!(!config.flow_map);
    assert_eq!(config.variant(), "flux3-klein-base");
    assert_eq!((config.default_steps, config.default_guidance), (50, 3.5));
}

#[test]
fn flux2_and_other_configs_are_not_flux3() {
    // A FLUX.2 Klein transformer config.
    assert!(!is_flux3_config(&json!({
        "_class_name": "Flux2Transformer2DModel",
        "in_channels": 128, "num_layers": 5
    })));
    // A FLUX.2 pipeline index.
    assert!(!is_flux3_config(
        &json!({"_class_name": "Flux2KleinPipeline"})
    ));
    // The right model name without the three input modes.
    let mut no_cond = published();
    no_cond["dit"]["in_channels"] = json!({"image": 128, "text": 20480});
    assert!(!is_flux3_config(&no_cond));
    // The right modes under another model name.
    let mut renamed = published();
    renamed["model"] = json!("flux-2-klein");
    assert!(!is_flux3_config(&renamed));
    // No `dit` block, or one that is not an object.
    assert!(!is_flux3_config(&json!({"model": "flux-3-image-klein"})));
    assert!(!is_flux3_config(
        &json!({"model": "flux-3-image-klein", "dit": []})
    ));
}

#[test]
fn refusals_name_the_key() {
    let mut quantized = published();
    quantized["quantization"] = json!({"bits": 4});
    assert!(
        err(&quantized).contains("`quantization`"),
        "{}",
        err(&quantized)
    );
    // An empty quantization block is no quantization, as upstream's truthiness test.
    let mut empty = published();
    empty["quantization"] = json!({});
    assert!(Flux3Config::from_value(&empty).is_ok());

    let mut modes = published();
    modes["dit"]["out_modes"] = json!(["image", "depth"]);
    assert!(err(&modes).contains("`dit.out_modes`"), "{}", err(&modes));

    let mut vec_in = published();
    vec_in["dit"]["vec_in_dim"] = json!(768);
    assert!(
        err(&vec_in).contains("`dit.vec_in_dim`"),
        "{}",
        err(&vec_in)
    );

    let mut axes = published();
    axes["dit"]["axes_dim"] = json!([32, 32, 32, 30]);
    assert!(err(&axes).contains("`dit.axes_dim`"), "{}", err(&axes));

    let mut odd = published();
    odd["dit"]["axes_dim"] = json!([33, 31, 32, 32]);
    assert!(err(&odd).contains("even"), "{}", err(&odd));

    let mut layers = published();
    layers["text_encoder"]["layers"] = json!([0, 8]);
    assert!(
        err(&layers).contains("`text_encoder.layers`"),
        "{}",
        err(&layers)
    );

    let mut no_layers = published();
    no_layers["text_encoder"]["layers"] = json!([]);
    assert!(err(&no_layers).contains("`text_encoder.layers`"));

    let mut steps = published();
    steps["sampler"]["steps"] = json!(0);
    assert!(err(&steps).contains("`sampler.steps`"), "{}", err(&steps));

    let mut guidance = published();
    guidance["sampler"]["guidance"] = json!(-1.0);
    assert!(err(&guidance).contains("`sampler.guidance`"));

    let mut alpha = published();
    alpha["sampler"]["alpha"] = json!(0.0);
    assert!(err(&alpha).contains("`sampler.alpha`"));

    let mut pad = published();
    pad["text_encoder"]["pad_multiple"] = json!(0);
    assert!(err(&pad).contains("`text_encoder.pad_multiple`"));

    let mut kind = published();
    kind["dit"]["hidden"] = json!("wide");
    assert!(err(&kind).contains("`dit.hidden`"), "{}", err(&kind));
}

#[test]
fn a_small_max_tokens_is_kept() {
    let mut small = published();
    small["text_encoder"]["max_tokens"] = json!(1);
    assert_eq!(Flux3Config::from_value(&small).unwrap().max_tokens, 1);
    small["text_encoder"]["max_tokens"] = json!(4097);
    assert_eq!(Flux3Config::from_value(&small).unwrap().max_tokens, 4096);
}

#[test]
fn dimensions_are_multiples_of_16_in_64_to_4096() {
    for (w, h) in [(64, 64), (4096, 4096), (512, 1024), (80, 4080)] {
        assert!(validate_dimensions(w, h).is_ok(), "{w}x{h}");
    }
    for (w, h) in [
        (0, 512),
        (48, 512),
        (63, 512),
        (512, 4112),
        (520, 512),
        (512, 100),
    ] {
        let e = validate_dimensions(w, h).unwrap_err().to_string();
        assert!(e.contains("multiples of 16 in [64, 4096]"), "{w}x{h}: {e}");
    }
}

#[test]
fn a_missing_layout_lists_every_missing_file() {
    let dir = tempfile::tempdir().unwrap();
    let e = format!("{:#}", Flux3Layout::from_dir(dir.path()).err().unwrap());
    for f in [
        "model.safetensors",
        "ae.safetensors",
        "text_encoder/config.json",
        "text_encoder/tokenizer.json",
        "text_encoder/*.safetensors",
    ] {
        assert!(e.contains(f), "{f} missing from: {e}");
    }
    std::fs::write(dir.path().join("model.safetensors"), b"").unwrap();
    std::fs::write(dir.path().join("ae.safetensors"), b"").unwrap();
    std::fs::create_dir(dir.path().join("text_encoder")).unwrap();
    for f in [
        "config.json",
        "tokenizer.json",
        "model-00001-of-00002.safetensors",
    ] {
        std::fs::write(dir.path().join("text_encoder").join(f), b"").unwrap();
    }
    let layout = Flux3Layout::from_dir(dir.path()).unwrap();
    assert_eq!(layout.vae, dir.path().join("ae.safetensors"));
}

#[test]
fn from_dir_refuses_a_package_that_is_not_flux3() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({"model_type": "qwen3"}).to_string(),
    )
    .unwrap();
    let e = Flux3Config::from_dir(dir.path()).unwrap_err().to_string();
    assert!(e.contains("Not a FLUX.3 model package"), "{e}");
}
