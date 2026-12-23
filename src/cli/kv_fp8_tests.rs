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

use super::*;

fn dir_with(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for (name, body) in files {
        std::fs::write(dir.path().join(name), body).unwrap();
    }
    dir
}

#[test]
fn modelopt_hf_quant_config_declares_fp8() {
    let dir = dir_with(&[(
        "hf_quant_config.json",
        r#"{"quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8"}}"#,
    )]);
    assert!(checkpoint_declares_fp8_kv(dir.path()));
}

#[test]
fn config_quantization_config_declares_fp8() {
    let algo = dir_with(&[(
        "config.json",
        r#"{"quantization_config": {"kv_cache_quant_algo": "fp8"}}"#,
    )]);
    assert!(checkpoint_declares_fp8_kv(algo.path()));
    let scheme = dir_with(&[(
        "config.json",
        r#"{"quantization_config": {"kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}}}"#,
    )]);
    assert!(checkpoint_declares_fp8_kv(scheme.path()));
    let int8 = dir_with(&[(
        "config.json",
        r#"{"quantization_config": {"kv_cache_scheme": {"num_bits": 8, "type": "int"}}}"#,
    )]);
    assert!(!checkpoint_declares_fp8_kv(int8.path()));
    let none = dir_with(&[("config.json", r#"{"model_type": "llama"}"#)]);
    assert!(!checkpoint_declares_fp8_kv(none.path()));
    let null = dir_with(&[(
        "hf_quant_config.json",
        r#"{"quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": null}}"#,
    )]);
    assert!(!checkpoint_declares_fp8_kv(null.path()));
}

/// The real Gemma 4 31B NVFP4 export's configuration files (read only, no
/// weights): both declare the FP8 KV cache, each in its own spelling.
#[test]
fn gemma4_31b_nvfp4_checkpoint_files_declare_fp8() {
    let real = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/gemma-4-31b-it-nvfp4");
    if !real.join("config.json").is_file() {
        return;
    }
    assert!(checkpoint_declares_fp8_kv(&real));
    for name in ["hf_quant_config.json", "config.json"] {
        let body = std::fs::read_to_string(real.join(name)).unwrap();
        let dir = dir_with(&[(name, &body)]);
        assert!(checkpoint_declares_fp8_kv(dir.path()), "{name} alone");
    }
}

#[test]
fn support_gate_names_the_compute_capability() {
    assert!(fp8_kv_support(Some((8, 9))).is_ok());
    assert!(fp8_kv_support(Some((12, 1))).is_ok());
    assert!(fp8_kv_support(Some((10, 0))).is_ok());
    let err = fp8_kv_support(Some((8, 6))).unwrap_err();
    assert!(err.contains("8.6") && err.contains("sm_86"), "{err}");
    let err = fp8_kv_support(None).unwrap_err();
    assert!(err.contains("CUDA"), "{err}");
}

#[test]
fn explicit_fp8_on_unsupported_device_is_an_error() {
    let err = resolve_server_fp8_kv(
        KVCacheMode::Fp8E4m3,
        true,
        false,
        fp8_kv_support(Some((8, 0))),
    )
    .unwrap_err();
    assert!(err.contains("8.0"), "{err}");
    assert!(
        resolve_server_fp8_kv(KVCacheMode::Fp8E4m3, true, false, fp8_kv_support(None)).is_err()
    );
    assert_eq!(
        resolve_server_fp8_kv(KVCacheMode::Fp8E4m3, true, false, Ok(())).unwrap(),
        (KVCacheMode::Fp8E4m3, None)
    );
}

#[test]
fn checkpoint_default_applies_only_without_flags_and_on_supported_devices() {
    let (mode, line) = resolve_server_fp8_kv(KVCacheMode::Fp16, false, true, Ok(())).unwrap();
    assert_eq!(mode, KVCacheMode::Fp8E4m3);
    assert_eq!(line.as_deref(), Some(FP8_FROM_CHECKPOINT_LOG));
    // `--cache-type-k f16 --cache-type-v f16` opts out.
    assert_eq!(
        resolve_server_fp8_kv(KVCacheMode::Fp16, true, true, Ok(())).unwrap(),
        (KVCacheMode::Fp16, None)
    );
    // Metal or an older GPU: quietly f16 with an info line, never an error.
    let (mode, line) =
        resolve_server_fp8_kv(KVCacheMode::Fp16, false, true, fp8_kv_support(None)).unwrap();
    assert_eq!(mode, KVCacheMode::Fp16);
    assert!(line.unwrap().contains("kept at fp16"));
    // No declaration: unchanged.
    assert_eq!(
        resolve_server_fp8_kv(KVCacheMode::Fp16, false, false, Ok(())).unwrap(),
        (KVCacheMode::Fp16, None)
    );
}

/// Write a minimal safetensors file holding the named scalar tensors.
fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, bytes) in tensors {
        let begin = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            (*name).to_string(),
            serde_json::json!({"dtype": dtype, "shape": [], "data_offsets": [begin, data.len()]}),
        );
    }
    let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

#[test]
fn reads_modelopt_kv_scales_from_the_index() {
    let dir = tempfile::tempdir().unwrap();
    write_safetensors(
        &dir.path().join("model-00001-of-00002.safetensors"),
        &[
            (
                "model.layers.0.self_attn.k_proj.k_scale",
                "F32",
                2.5f32.to_le_bytes().to_vec(),
            ),
            (
                "model.layers.0.self_attn.v_proj.v_scale",
                "BF16",
                // 0.5 in bf16
                0x3f00u16.to_le_bytes().to_vec(),
            ),
        ],
    );
    write_safetensors(
        &dir.path().join("model-00002-of-00002.safetensors"),
        &[(
            "model.layers.2.self_attn.k_proj.k_scale",
            "F16",
            // 0.25 in f16
            0x3400u16.to_le_bytes().to_vec(),
        )],
    );
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map": {
            "model.layers.0.self_attn.k_proj.k_scale": "model-00001-of-00002.safetensors",
            "model.layers.0.self_attn.v_proj.v_scale": "model-00001-of-00002.safetensors",
            "model.layers.2.self_attn.k_proj.k_scale": "model-00002-of-00002.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors"
        }}"#,
    )
    .unwrap();
    let scales = read_checkpoint_kv_scales(dir.path(), 3).expect("scales");
    assert_eq!(scales[0], PagedKvScale { k: 2.5, v: 0.5 });
    assert_eq!(scales[1], PagedKvScale::default());
    assert_eq!(scales[2], PagedKvScale { k: 0.25, v: 1.0 });
}

#[test]
fn a_scale_entry_naming_a_path_outside_the_model_is_ignored() {
    let root = tempfile::tempdir().unwrap();
    // A real safetensors at each non-plain location; the old reader opened it
    // and returned its scale, the fixed one leaves the layer at 1.0.
    let scale_tensor = |dir: &Path| {
        write_safetensors(
            dir,
            &[(
                "model.layers.0.self_attn.k_proj.k_scale",
                "F32",
                2.5f32.to_le_bytes().to_vec(),
            )],
        );
    };
    let model = root.path().join("model");
    std::fs::create_dir_all(&model).unwrap();
    for bad in ["../outside.safetensors", "sub/x.safetensors"] {
        let target = model.join(bad);
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        scale_tensor(&target);
        let index = serde_json::json!({
            "weight_map": {"model.layers.0.self_attn.k_proj.k_scale": bad}
        });
        std::fs::write(
            model.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();
        assert!(read_checkpoint_kv_scales(&model, 2).is_none(), "{bad}");
    }
    for bad in ["/etc/passwd", "."] {
        let index = serde_json::json!({
            "weight_map": {"model.layers.0.self_attn.k_proj.k_scale": bad}
        });
        std::fs::write(
            model.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();
        assert!(read_checkpoint_kv_scales(&model, 2).is_none(), "{bad}");
    }
}

#[test]
fn no_scale_tensors_means_unit_scales() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map": {"model.layers.0.self_attn.q_proj.weight": "a.safetensors"}}"#,
    )
    .unwrap();
    assert!(read_checkpoint_kv_scales(dir.path(), 2).is_none());
    // The real 31B export ships no scale tensors (index only, no weight read).
    let real = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/gemma-4-31b-it-nvfp4");
    if real.join("model.safetensors.index.json").is_file() {
        assert!(read_checkpoint_kv_scales(&real, 60).is_none());
    }
}

#[test]
fn fp8_decision_applies_only_to_a_pooled_single_node_float_layout() {
    let on = decide_paged_fp8(true, true, false, false, None, 4);
    assert!(on.apply && on.scales.is_none() && on.warning.is_none());
    assert!(!decide_paged_fp8(false, true, false, false, None, 4).apply);
    for (in_pool, disagg, batch_quant, needle) in [
        (false, false, false, "outside the paged pool"),
        (true, true, false, "disaggregated"),
        (true, false, true, "--kv-bits"),
    ] {
        let d = decide_paged_fp8(true, in_pool, disagg, batch_quant, None, 4);
        assert!(!d.apply, "{needle}");
        assert!(d.warning.unwrap().contains(needle));
    }
}

#[test]
fn fp8_decision_drops_scales_that_do_not_fit_the_pool() {
    let good = vec![PagedKvScale { k: 2.0, v: 0.5 }; 4];
    let d = decide_paged_fp8(true, true, false, false, Some(good.clone()), 4);
    assert_eq!(d.scales, Some(good.clone()));
    assert!(d.warning.is_none());
    // Sized for another layer count: fp8 still applies, at scale 1.0.
    let d = decide_paged_fp8(true, true, false, false, Some(good), 5);
    assert!(d.apply && d.scales.is_none());
    assert!(d.warning.unwrap().contains("1.0"));
    let bad = vec![PagedKvScale { k: -1.0, v: 1.0 }; 4];
    let d = decide_paged_fp8(true, true, false, false, Some(bad), 4);
    assert!(d.apply && d.scales.is_none());
}

#[test]
fn fp8_with_kv_bits_is_refused() {
    let err = reject_fp8_with_batch_kv_quant(KVCacheMode::Fp8E4m3, true).unwrap_err();
    assert!(err.contains("--kv-bits"), "{err}");
    assert!(reject_fp8_with_batch_kv_quant(KVCacheMode::Fp8E4m3, false).is_ok());
    assert!(reject_fp8_with_batch_kv_quant(KVCacheMode::Fp16, true).is_ok());
}
