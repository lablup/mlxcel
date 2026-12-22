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

//! Decode compile flag selection (issues #3043, #3363 and #4196).

use super::*;

fn dense_runtime() -> RuntimeConfig {
    RuntimeConfig::Dense(Box::new(Config::llama_3_2_1b()))
}

fn tiny_gemma3n_runtime() -> RuntimeConfig {
    RuntimeConfig::Gemma3n(Box::new(
        Gemma3nConfig::from_json_str(
            &serde_json::json!({
                "model_type": "gemma3n_text",
                "hidden_size": 8, "intermediate_size": [12, 12],
                "max_position_embeddings": 4096,
                "num_hidden_layers": 2, "num_attention_heads": 2,
                "num_key_value_heads": 1, "head_dim": 4, "rms_norm_eps": 1e-6,
                "vocab_size": 12, "vocab_size_per_layer_input": 10,
                "hidden_size_per_layer_input": 2,
                "layer_types": ["sliding_attention", "full_attention"],
                "activation_sparsity_pattern": [0.0, 0.0],
                "sliding_window": 2, "rope_theta": 1000000.0,
                "rope_local_base_freq": 10000.0, "final_logit_softcapping": 30.0,
                "num_kv_shared_layers": 0, "altup_num_inputs": 2,
                "altup_active_idx": 0, "altup_coef_clip": 120.0,
                "altup_correct_scale": true, "laurel_rank": 2,
                "tie_word_embeddings": true
            })
            .to_string(),
        )
        .unwrap()
        .with_context_capacity(4)
        .unwrap(),
    ))
}

fn has_aggressive_fusion(flags: &[String]) -> bool {
    flags.iter().any(|flag| flag == AGGRESSIVE_FUSION_FLAG)
}

#[test]
fn dense_decode_keeps_aggressive_fusion_on_every_device() {
    let cfg = dense_runtime();
    for device in ["cuda", "local-task"] {
        let flags = target_flags(device).unwrap();
        let decode = decode_compile_flags(&cfg, 1, &flags);
        assert!(has_aggressive_fusion(&decode), "{device}: {decode:?}");
        // The decode flags extend the shared bundle flags, in order.
        assert_eq!(&decode[..flags.len()], flags.as_slice());
        assert!(!has_aggressive_fusion(&flags), "prefill keeps the defaults");
    }
}

#[test]
fn gemma3n_decode_drops_aggressive_fusion() {
    let cfg = tiny_gemma3n_runtime();
    for device in ["cuda", "local-task"] {
        let flags = target_flags(device).unwrap();
        let decode = decode_compile_flags(&cfg, 1, &flags);
        assert!(!has_aggressive_fusion(&decode), "{device}: {decode:?}");
        assert_eq!(decode, flags);
    }
}

/// issue #3349: softmax-routed MoE decodes drop aggressive fusion; a dense
/// Jamba keeps it.
#[test]
fn softmax_moe_decode_drops_aggressive_fusion() {
    let runtime = |json: &str| {
        RuntimeConfig::Dense(Box::new(
            Config::from_json_str(json)
                .unwrap()
                .with_context_capacity(16)
                .unwrap(),
        ))
    };
    let flags = target_flags("local-task").unwrap();
    for (what, json, fused) in [
        (
            "jamba MoE",
            include_str!("../assets/jamba/config.json").to_string(),
            false,
        ),
        (
            "qwen2_moe",
            include_str!("../assets/qwen2-moe-tiny/config.json").to_string(),
            false,
        ),
        (
            "dense jamba",
            {
                let mut v: serde_json::Value =
                    serde_json::from_str(include_str!("../assets/jamba/config.json")).unwrap();
                v["num_experts"] = serde_json::json!(1);
                v.to_string()
            },
            true,
        ),
    ] {
        let decode = decode_compile_flags(&runtime(&json), 1, &flags);
        assert_eq!(has_aggressive_fusion(&decode), fused, "{what}: {decode:?}");
    }
}

/// issue #4196: a multi-row decode whose MoE routes more than six experts per
/// token drops aggressive fusion; its single-row decode, a multi-row dense
/// decode and a top-6 multi-row MoE decode keep it.
#[test]
fn wide_top_k_multi_row_moe_decode_drops_aggressive_fusion() {
    let runtime = |top_k: usize| {
        let mut v: serde_json::Value =
            serde_json::from_str(include_str!("../assets/glm4-moe-tiny/config.json")).unwrap();
        v["n_routed_experts"] = serde_json::json!(16);
        v["n_group"] = serde_json::json!(1);
        v["topk_group"] = serde_json::json!(1);
        v["num_experts_per_tok"] = serde_json::json!(top_k);
        RuntimeConfig::Dense(Box::new(
            Config::from_json_str(&v.to_string())
                .unwrap()
                .with_context_capacity(16)
                .unwrap(),
        ))
    };
    let flags = target_flags("cuda").unwrap();
    for (top_k, rows, fused) in [
        (8, 1, true),
        (8, 2, false),
        (8, 4, false),
        (7, 4, false),
        (6, 8, true),
    ] {
        let decode = decode_compile_flags(&runtime(top_k), rows, &flags);
        assert_eq!(
            has_aggressive_fusion(&decode),
            fused,
            "top-{top_k} x {rows} rows"
        );
    }
    let dense = decode_compile_flags(&dense_runtime(), 8, &flags);
    assert!(has_aggressive_fusion(&dense), "dense multi-row decode");
}

/// The checkpoint whose decode graph failed to compile, from
/// `GEMMA3N_MODEL_DIR` or the repository's `models` link farm.
fn gemma3n_model_dir() -> PathBuf {
    std::env::var_os("GEMMA3N_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/gemma-3n-e2b-it-4bit")
        })
}

/// A CUDA-capable `iree-compile` on a host with an NVIDIA driver, or `None`.
fn cuda_iree_compile() -> Option<PathBuf> {
    if !Path::new("/proc/driver/nvidia/version").exists() {
        return None;
    }
    let compiler = iree_compile_bin().ok().filter(|path| path.exists())?;
    let out = Command::new(&compiler)
        .arg("--iree-hal-list-target-backends")
        .output()
        .ok()?;
    let listed = String::from_utf8_lossy(&out.stdout);
    listed
        .split_whitespace()
        .any(|backend| backend == "cuda")
        .then_some(compiler)
}

/// issue #3363: the production Gemma3n decode graph, compiled for CUDA with the
/// production flag set, must compile. With aggressive fusion it failed on the
/// RMSNorm reduction dispatch (`'func.func' op failed to distribute`).
#[test]
fn gemma3n_cuda_decode_compiles() {
    let model_dir = gemma3n_model_dir();
    if !model_dir.join("config.json").is_file() {
        eprintln!("skipped: no Gemma3n checkpoint at {}", model_dir.display());
        return;
    }
    let Some(compiler) = cuda_iree_compile() else {
        eprintln!("skipped: no CUDA device or CUDA-capable iree-compile");
        return;
    };
    let context_capacity = 256;
    let cfg = RuntimeConfig::from_json(&model_dir, context_capacity).unwrap();
    let RuntimeConfig::Gemma3n(config) = &cfg else {
        panic!("{} is not a Gemma3n checkpoint", model_dir.display());
    };
    let precision = effective_precision("cuda", &cfg).unwrap();
    let native_qmv = gemma3n_native_qmv("cuda", config).unwrap();
    let mlir = emit_gemma3n_decode_with_qmv(config, true, precision, native_qmv);

    let dir = std::env::temp_dir().join(format!("mlxcel-gemma3n-decode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let flags = bundle_compile_flags("cuda", &cfg, native_qmv, &dir).unwrap();
    let decode_flags = decode_compile_flags(&cfg, 1, &flags);
    let result = compile_one_to(
        &compiler,
        &mlir,
        &decode_flags,
        &dir,
        "decode",
        context_capacity,
        &dir.join("decode.vmfb"),
    );
    std::fs::remove_dir_all(&dir).ok();
    if let Err(error) = result {
        // The compiler dumps the whole failing dispatch; its head names it.
        let head: String = error.lines().take(12).collect::<Vec<_>>().join("\n");
        panic!("Gemma3n CUDA decode failed to compile with {decode_flags:?}:\n{head}");
    }
}

/// issue #4234: a decode with per-layer input embeddings drops aggressive
/// fusion at every row count; the dense Gemma 4 table without them keeps it.
#[test]
fn per_layer_input_decode_drops_aggressive_fusion() {
    let runtime = |text: &str| {
        RuntimeConfig::Dense(Box::new(
            Config::from_json_str(text)
                .unwrap()
                .with_context_capacity(16)
                .unwrap(),
        ))
    };
    let e2b = runtime(include_str!("../assets/gemma4-e2b-tiny/config.json"));
    let dense = runtime(include_str!("../assets/gemma4/config.json"));
    let flags = target_flags("cuda").unwrap();
    for rows in [1, 4] {
        let decode = decode_compile_flags(&e2b, rows, &flags);
        assert!(!has_aggressive_fusion(&decode), "{rows} rows: {decode:?}");
        let decode = decode_compile_flags(&dense, rows, &flags);
        assert!(has_aggressive_fusion(&decode), "{rows} rows: {decode:?}");
    }
}

/// The Gemma 4 E2B checkpoint, from `GEMMA4_E2B_MODEL_DIR` or the
/// repository's `models` link farm.
fn gemma4_e2b_model_dir() -> PathBuf {
    std::env::var_os("GEMMA4_E2B_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/gemma-4-e2b-it-4bit")
        })
}

/// issue #4234: the production Gemma 4 E2B decode graphs (KV-shared layers
/// and per-layer input embeddings), compiled for CUDA with the production
/// flag set, must compile, single-row and ragged. The failure needs the
/// checkpoint's real widths; the tiny fixture compiles either way. The per-layer
/// embedding table is packed, as both engines keep it on CUDA (issue #4250).
#[test]
fn gemma4_e2b_cuda_decode_compiles() {
    let model_dir = gemma4_e2b_model_dir();
    if !model_dir.join("config.json").is_file() {
        eprintln!(
            "skipped: no Gemma 4 E2B checkpoint at {}",
            model_dir.display()
        );
        return;
    }
    let Some(compiler) = cuda_iree_compile() else {
        eprintln!("skipped: no CUDA device or CUDA-capable iree-compile");
        return;
    };
    let context_capacity = 256;
    let mut cfg = RuntimeConfig::from_json(&model_dir, context_capacity).unwrap();
    super::resolve_packed_parts(&model_dir, &mut cfg, "cuda").unwrap();
    let RuntimeConfig::Dense(config) = &cfg else {
        panic!("{} is not a dense checkpoint", model_dir.display());
    };
    assert!(config.per_layer_input.is_some(), "an E2B / E4B checkpoint");
    assert!(
        config.packed_ple_table().is_some(),
        "the table stays packed"
    );
    // The single-sequence engine's layout; the ragged engine keeps `OutIn`.
    let mut single = config.as_ref().clone();
    single.projection_layout = crate::emitter::ProjectionLayout::InOut;
    let precision = effective_precision("cuda", &cfg).unwrap();
    let dir = std::env::temp_dir().join(format!("mlxcel-gemma4-e2b-decode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let flags = bundle_compile_flags("cuda", &cfg, false, &dir).unwrap();
    let graphs = [
        (
            1,
            crate::emitter::emit_decode_with(&single, true, precision),
        ),
        (
            2,
            crate::emitter::emit_decode_ragged_with(config, 2, false, precision).unwrap(),
        ),
    ];
    let mut failures = Vec::new();
    for (rows, mlir) in &graphs {
        let decode_flags = decode_compile_flags(&cfg, *rows, &flags);
        let tag = format!("decode-b{rows}");
        if let Err(error) = compile_one_to(
            &compiler,
            mlir,
            &decode_flags,
            &dir,
            &tag,
            context_capacity,
            &dir.join(format!("{tag}.vmfb")),
        ) {
            let head: String = error.lines().take(3).collect::<Vec<_>>().join("\n");
            let head: String = head.chars().take(600).collect();
            failures.push(format!("{rows} rows with {decode_flags:?}:\n{head}"));
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// issue #3763: the spec attached for a hip compile follows the flags' own
/// `--iree-rocm-target`: gfx11 gets the prefill projection variant, other
/// targets the base spec, and flags with no target are an error.
#[test]
fn hip_tuning_spec_follows_the_rocm_target_flag() {
    let dir = std::env::temp_dir().join(format!("mlxcel-hip-spec-flag-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let spec_name = |target: &str| {
        let flags = crate::emitter::target_flags_with_rocm_target("hip", Some(target))
            .expect("hip target flags");
        let flag = hip_tuning_spec_flag(&flags, &dir).expect("tuning spec flag");
        let path = flag
            .strip_prefix("--iree-codegen-tuning-spec-path=")
            .expect("spec path flag")
            .to_string();
        std::path::Path::new(&path)
            .file_name()
            .expect("file name")
            .to_string_lossy()
            .into_owned()
    };
    assert!(spec_name("gfx1151").starts_with("rocm-bigk-vecmat-gfx11-"));
    assert!(!spec_name("gfx942").contains("gfx11"));
    assert!(hip_tuning_spec_flag(&["--iree-hal-target-device=hip".to_string()], &dir).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
