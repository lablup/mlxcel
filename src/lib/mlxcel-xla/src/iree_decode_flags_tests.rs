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

//! Decode compile flag selection (issues #3043, #3363, #4196 and #4452).

use super::*;
use crate::iree_compile_check::{available_or_skip, cuda_compiler_or_skip};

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
    for device in ["cuda", "local-task", "metal"] {
        let flags = target_flags(device).unwrap();
        let decode = decode_compile_flags(&cfg, 1, &flags);
        assert!(has_aggressive_fusion(&decode), "{device}: {decode:?}");
        // The decode flags extend the shared bundle flags, in order.
        assert_eq!(&decode[..flags.len()], flags.as_slice());
        assert!(!has_aggressive_fusion(&flags), "prefill keeps the defaults");
    }
}

/// The fixtures whose decode fails to compile for Metal with aggressive fusion
/// because one attention layer alone reads a key mask (issues #3358 and #4452).
const ONE_READER_FIXTURES: [(&str, &str); 6] = [
    ("cohere2", include_str!("../assets/cohere2/config.json")),
    ("lfm2", include_str!("../assets/lfm2-tiny/config.json")),
    (
        "lfm2_moe",
        include_str!("../assets/lfm2-moe-tiny/config.json"),
    ),
    (
        "nemotron_h",
        include_str!("../assets/nemotron_h/config.json"),
    ),
    ("plamo2", include_str!("../assets/plamo2/config.json")),
    (
        "kimi_linear",
        include_str!("../assets/kimi_linear/config.json"),
    ),
];

/// The parsed `json` with `edits` applied to its top level, at the default
/// context capacity.
fn dense_config(json: &str, edits: &[(&str, serde_json::Value)]) -> RuntimeConfig {
    let mut root: serde_json::Value = serde_json::from_str(json).unwrap();
    for (key, value) in edits {
        root[*key] = value.clone();
    }
    RuntimeConfig::Dense(Box::new(
        Config::from_json_str(&root.to_string())
            .unwrap()
            .with_context_capacity(crate::DEFAULT_CONTEXT_CAPACITY)
            .unwrap(),
    ))
}

/// A two-layer dense config of hidden size `hidden`.
fn dense_of_width(hidden: usize) -> RuntimeConfig {
    dense_config(
        include_str!("../assets/mistral/config.json"),
        &[
            ("hidden_size", hidden.into()),
            ("num_attention_heads", 8.into()),
            ("num_key_value_heads", 8.into()),
        ],
    )
}

/// issue #4452: a decode whose key mask has one reader drops aggressive fusion
/// on Metal, and keeps the flags it had on every other device.
#[test]
fn one_reader_mask_decode_drops_aggressive_fusion_on_metal() {
    let metal = target_flags("metal").unwrap();
    for (what, json) in ONE_READER_FIXTURES {
        let cfg = dense_config(json, &[]);
        for rows in [1, 4, 8] {
            assert_eq!(
                decode_compile_flags(&cfg, rows, &metal),
                metal,
                "{what} x {rows} rows"
            );
            for device in ["cuda", "local-task"] {
                let decode = decode_compile_flags(&cfg, rows, &target_flags(device).unwrap());
                assert!(has_aggressive_fusion(&decode), "{device} {what} x {rows}");
            }
        }
    }
    // The same families with every mask shared, as released checkpoints have.
    for (what, json, edit) in [
        (
            "cohere2",
            ONE_READER_FIXTURES[0].1,
            ("num_hidden_layers", serde_json::json!(4)),
        ),
        (
            "lfm2",
            ONE_READER_FIXTURES[1].1,
            ("full_attn_idxs", serde_json::json!([1, 2])),
        ),
        (
            "plamo2",
            ONE_READER_FIXTURES[4].1,
            ("full_attention_idx", serde_json::json!([])),
        ),
        // Three windowed layers and one global one: the windowed mask is built
        // from the causal mask, which therefore has a second reader.
        (
            "cohere2 with one global layer",
            r#"{"hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
                "intermediate_size": 64, "vocab_size": 32, "rope_theta": 10000.0,
                "model_type": "cohere2", "layer_norm_eps": 1e-05, "logit_scale": 0.25,
                "sliding_window": 64, "sliding_window_pattern": 4}"#,
            ("num_hidden_layers", serde_json::json!(4)),
        ),
    ] {
        let cfg = dense_config(json, &[edit]);
        for rows in [1, 4] {
            let decode = decode_compile_flags(&cfg, rows, &metal);
            assert!(has_aggressive_fusion(&decode), "{what} x {rows} rows");
        }
    }
}

/// issue #4452: a multi-row decode drops aggressive fusion on Metal at the
/// hidden sizes whose embedding gather IREE cannot lower inside the first norm.
#[test]
fn wide_multi_row_decode_drops_aggressive_fusion_on_metal() {
    let metal = target_flags("metal").unwrap();
    for (hidden, fused) in [
        (64, true),
        (1600, true),
        (2560, true),
        (3584, true),
        (4096, true),
        (2880, false),
        (4032, false),
        (4480, false),
        (5120, false),
        (8192, false),
        (16384, false),
    ] {
        let cfg = dense_of_width(hidden);
        for rows in [4, 8] {
            let decode = decode_compile_flags(&cfg, rows, &metal);
            assert_eq!(has_aggressive_fusion(&decode), fused, "{hidden} x {rows}");
        }
        let single = decode_compile_flags(&cfg, 1, &metal);
        assert!(has_aggressive_fusion(&single), "{hidden}, one row");
        let cuda = decode_compile_flags(&cfg, 4, &target_flags("cuda").unwrap());
        assert!(has_aggressive_fusion(&cuda), "{hidden} on cuda");
    }
    // EXAONE 4 norms after the attention, so nothing fuses with the gather.
    let post_norm = dense_config(
        include_str!("../assets/exaone4/config.json"),
        &[("hidden_size", 5120.into())],
    );
    let decode = decode_compile_flags(&post_norm, 4, &metal);
    assert!(has_aggressive_fusion(&decode), "post-norm");
}

/// A tiny sigmoid-routed MoE that picks eight of `experts` experts.
fn sigmoid_moe(experts: usize) -> RuntimeConfig {
    dense_config(
        include_str!("../assets/glm4-moe-tiny/config.json"),
        &[
            ("n_routed_experts", experts.into()),
            ("num_experts_per_tok", 8.into()),
            ("n_group", 1.into()),
            ("topk_group", 1.into()),
        ],
    )
}

/// issue #4452: a single-row decode drops aggressive fusion on Metal at the
/// expert counts whose router IREE cannot lower with it.
#[test]
fn wide_router_decode_drops_aggressive_fusion_on_metal() {
    let metal = target_flags("metal").unwrap();
    for (experts, fused) in [
        (16, true),
        (32, true),
        (56, true),
        (96, true),
        (160, true),
        (62, false),
        (64, false),
        (128, false),
        (256, false),
    ] {
        let cfg = sigmoid_moe(experts);
        let decode = decode_compile_flags(&cfg, 1, &metal);
        assert_eq!(has_aggressive_fusion(&decode), fused, "{experts} experts");
        let cuda = decode_compile_flags(&cfg, 1, &target_flags("cuda").unwrap());
        assert!(has_aggressive_fusion(&cuda), "{experts} experts on cuda");
    }
}

/// The `rows`-row decode graph an engine emits for `cfg` on Metal.
#[cfg(target_os = "macos")]
fn metal_decode(cfg: &RuntimeConfig, rows: usize) -> String {
    let precision = effective_precision("metal", cfg).unwrap();
    let RuntimeConfig::Dense(config) = cfg else {
        panic!("a dense config");
    };
    let mut config = config.as_ref().clone();
    config.metal_router = true;
    if rows == 1 {
        config.projection_layout = ProjectionLayout::InOut;
        return crate::emitter::emit_decode_with(&config, true, precision);
    }
    config.set_ragged_device("metal");
    crate::emitter::emit_decode_ragged_with(&config, rows, false, precision).unwrap()
}

/// issue #4452: the decodes the Metal rule covers compile with the production
/// flags. For the mask and embedding cases the test also checks that aggressive
/// fusion still fails; when that changes after an IREE upgrade, measure whether
/// the rule is still needed.
#[cfg(target_os = "macos")]
#[test]
fn metal_decodes_compile_with_the_production_flags() {
    let Some(compiler) =
        crate::iree_compile_check::compiler_or_skip("the Metal decode compile check")
    else {
        return;
    };
    let flags = target_flags("metal").unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let compile = |tag: &str, mlir: &str, flags: &[String]| {
        compile_one_to(
            &compiler,
            mlir,
            flags,
            scratch.path(),
            tag,
            crate::DEFAULT_CONTEXT_CAPACITY,
            &scratch.path().join(format!("{tag}.vmfb")),
        )
        .map_err(|error| {
            let head: String = error.lines().take(3).collect::<Vec<_>>().join("\n");
            head.chars().take(600).collect::<String>()
        })
    };
    let mut cases = Vec::new();
    for (what, json) in ONE_READER_FIXTURES {
        let cfg = dense_config(json, &[]);
        for rows in [1, 4] {
            cases.push((format!("{what}-b{rows}"), cfg.clone(), rows));
        }
    }
    // Nemotron-Nano-9B-v2's width, and one above any power-of-two tile.
    for hidden in [4480, 5120] {
        cases.push((format!("dense-{hidden}-b4"), dense_of_width(hidden), 4));
    }
    // Gemma 4 26B-A4B routes to 8 of 128 experts.
    cases.push(("router-128-b1".to_string(), sigmoid_moe(128), 1));
    let mut failures = Vec::new();
    for (tag, cfg, rows) in &cases {
        let mlir = metal_decode(cfg, *rows);
        if let Err(head) = compile(tag, &mlir, &decode_compile_flags(cfg, *rows, &flags)) {
            failures.push(format!("{tag}:\n{head}"));
        }
        if ["lfm2-b1", "dense-5120-b4"].contains(&tag.as_str()) {
            let mut fused = flags.clone();
            fused.push(AGGRESSIVE_FUSION_FLAG.to_string());
            assert!(
                compile(&format!("{tag}-fused"), &mlir, &fused).is_err(),
                "{tag} now compiles with aggressive fusion"
            );
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// The ragged load shapes its graph for the device (issue #4406, whose graph
/// `rwkv7_tests` checks) and refuses a batch size without a bundled graph,
/// before it reads any weight.
#[test]
fn ragged_runtime_config_is_shaped_for_its_device() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/mistral");
    for (device, detached) in [("metal", true), ("cuda", false), ("local-task", false)] {
        for rows in RAGGED_B_VALUES {
            let cfg = ragged_runtime_config(&dir, device, *rows, 64).unwrap();
            let RuntimeConfig::Dense(config) = cfg else {
                panic!("a dense config");
            };
            assert_eq!(config.detach_shared_projections, detached, "{device}");
            assert_eq!(config.metal_router, device == "metal", "{device}");
            assert_eq!(config.context_capacity, 64);
        }
    }
    let error = ragged_runtime_config(&dir, "metal", 3, 64).err().unwrap();
    assert!(error.contains("3 is not one of them"), "{error}");
}

/// issue #4452: both engines refuse a model on Metal, before any compile, when
/// one of its f32 buffers passes 4 GiB, or an expert weight 3 GiB, because IREE
/// addresses the part past that wrong, and when a long one-pass prefill has a
/// context capacity that is not a multiple of 16. Every other device loads it.
#[test]
fn metal_loads_refuse_what_iree_computes_wrong() {
    let mistral = |edits: &[(&str, usize)]| {
        let mut json: serde_json::Value =
            serde_json::from_str(include_str!("../assets/mistral/config.json")).unwrap();
        for (key, value) in edits {
            json[*key] = (*value).into();
        }
        json.to_string()
    };
    let table = |vocab: usize, hidden: usize| {
        mistral(&[
            ("vocab_size", vocab),
            ("hidden_size", hidden),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 8),
        ])
    };
    // 40 layers of 8 x 256: 4 GiB is 13107.2 positions of one row, or 3276.8
    // of four.
    let cache = mistral(&[
        ("num_hidden_layers", 40),
        ("num_attention_heads", 8),
        ("num_key_value_heads", 8),
        ("head_dim", 256),
    ]);
    let e2b = include_str!("../assets/gemma4-e2b/config.json").to_string();
    // 32 experts of hidden size 4096: 3 GiB at 6144 per expert.
    let experts = |intermediate: usize| {
        let mut json: serde_json::Value =
            serde_json::from_str(include_str!("../assets/glm4-moe-tiny/config.json")).unwrap();
        for (key, value) in [
            ("hidden_size", 4096),
            ("n_routed_experts", 32),
            ("moe_intermediate_size", intermediate),
        ] {
            json[key] = value.into();
        }
        json.to_string()
    };
    let heads = |heads: usize| {
        mistral(&[
            ("hidden_size", 2048),
            ("num_attention_heads", heads),
            ("num_key_value_heads", 8),
            ("num_hidden_layers", 2),
        ])
    };
    let dir = tempfile::tempdir().unwrap();
    // The refusal of each engine: the single-sequence one, then four rows.
    let refusals = |json: &str, device: &str, capacity: usize| {
        std::fs::write(dir.path().join("config.json"), json).unwrap();
        [
            RuntimeConfig::from_json(dir.path(), device, 1, capacity).err(),
            ragged_runtime_config(dir.path(), device, 4, capacity).err(),
        ]
    };
    for (json, capacity, refused, needle) in [
        // Exactly 4 GiB, one row more, and Gemma 4 31B's table.
        (table(262_144, 4096), 64, [false, false], ""),
        (table(262_145, 4096), 64, [true, true], "token embedding"),
        (table(262_144, 5376), 64, [true, true], "takes 5.25 GiB"),
        (e2b, 64, [true, true], "per-layer embedding [262144, 8960]"),
        (cache.clone(), 3276, [false, false], ""),
        (
            cache.clone(),
            3277,
            [false, true],
            "KV cache [4, 40, 3277, 8, 256]",
        ),
        (cache.clone(), 13_104, [false, true], "KV cache"),
        (cache, 13_120, [true, true], "MLXCEL_XLA_CONTEXT_CAPACITY"),
        (experts(6144), 64, [false, false], ""),
        (
            experts(6145),
            64,
            [true, true],
            "expert weight [32, 6145, 4096]",
        ),
        // This prefill runs in chunks, which take any capacity.
        (heads(32), 3000, [false, false], ""),
    ] {
        let errors = refusals(&json, "metal", capacity);
        for (error, refused) in errors.iter().zip(refused) {
            assert_eq!(error.is_some(), refused, "{capacity} {needle}: {error:?}");
            if let Some(error) = error {
                assert!(error.contains(needle), "{needle}: {error}");
            }
        }
        for device in ["cuda", "hip", "local-task"] {
            assert_eq!(refusals(&json, device, capacity), [None, None], "{device}");
        }
    }
    // A Gemma 3 image mask keeps the embeddings prefill in one pass. 32 heads
    // reach 2^27 attention scores at 2048 tokens.
    for (count, capacity, refused) in [
        (32, 2047, false),
        (32, 2048, false),
        (32, 2049, true),
        (32, 2056, true),
        (32, 2064, false),
        (8, 3000, false),
    ] {
        let mut config = Config::from_json_str(&heads(count))
            .and_then(|config| config.with_context_capacity(capacity))
            .unwrap();
        config.embeddings_prefill_uses_authoritative_mask = true;
        let error = config.check_metal_buffers(1).err();
        assert_eq!(error.is_some(), refused, "{count} {capacity}: {error:?}");
        assert!(error.is_none_or(|error| {
            error.contains(&format!("context capacity of {capacity}"))
                && error.contains("a multiple of 16")
        }));
    }
    // RWKV-7 has no attention, so no scores. Its loader wants weights, so this
    // calls the check itself.
    let rwkv7 = Config::from_json_str(include_str!("../assets/rwkv7/config.json"))
        .and_then(|config| config.with_context_capacity(20_001))
        .unwrap();
    assert_eq!(rwkv7.check_metal_buffers(4), Ok(()));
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

/// The directory in `var`, else the checkpoint config committed under
/// `assets/`, so the compile check runs where no checkpoint is installed. The
/// committed file keeps the fields the emitter reads at their real widths.
fn config_dir(var: &str, asset: &str) -> PathBuf {
    std::env::var_os(var).map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("assets")
                .join(asset)
        },
        PathBuf::from,
    )
}

/// issue #3363: the production Gemma3n decode graph, compiled for CUDA with the
/// production flag set, must compile. With aggressive fusion it failed on the
/// RMSNorm reduction dispatch (`'func.func' op failed to distribute`).
#[test]
fn gemma3n_cuda_decode_compiles() {
    let model_dir = config_dir("GEMMA3N_MODEL_DIR", "gemma3n-e2b");
    let what = "the Gemma3n CUDA decode compile";
    let Some(compiler) = cuda_compiler_or_skip(what) else {
        return;
    };
    if !available_or_skip(what, gemma3n_qmv_is_available(), "built without nvcc") {
        return;
    }
    let context_capacity = 256;
    let cfg = RuntimeConfig::from_json(&model_dir, "cuda", 1, context_capacity).unwrap();
    let RuntimeConfig::Gemma3n(config) = &cfg else {
        panic!("{} is not a Gemma3n checkpoint", model_dir.display());
    };
    let precision = effective_precision("cuda", &cfg).unwrap();
    let native_qmv = gemma3n_native_qmv("cuda", config).unwrap();
    let mlir = emit_gemma3n_decode_with_qmv(config, true, precision, native_qmv);

    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let flags = bundle_compile_flags("cuda", &cfg, native_qmv, dir).unwrap();
    let decode_flags = decode_compile_flags(&cfg, 1, &flags);
    let result = compile_one_to(
        &compiler,
        &mlir,
        &decode_flags,
        dir,
        "decode",
        context_capacity,
        &dir.join("decode.vmfb"),
    );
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

/// issue #4234: the production Gemma 4 E2B decode graphs (KV-shared layers
/// and per-layer input embeddings), compiled for CUDA with the production
/// flag set, must compile, single-row and ragged. The failure needs the
/// checkpoint's real widths; the tiny fixture compiles either way. The per-layer
/// embedding table is packed, as both engines keep it on CUDA (issue #4250).
#[test]
fn gemma4_e2b_cuda_decode_compiles() {
    let model_dir = config_dir("GEMMA4_E2B_MODEL_DIR", "gemma4-e2b");
    let Some(compiler) = cuda_compiler_or_skip("the Gemma 4 E2B CUDA decode compile") else {
        return;
    };
    let context_capacity = 256;
    let mut cfg = RuntimeConfig::from_json(&model_dir, "cuda", 1, context_capacity).unwrap();
    // What `resolve_packed_parts` records for the checkpoint, whose weights the
    // config-only asset lacks.
    cfg.set_packed_ple(true);
    cfg.set_quant_scale_dtype(QuantScaleDtype::Bf16);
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
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let flags = bundle_compile_flags("cuda", &cfg, false, dir).unwrap();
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
            dir,
            &tag,
            context_capacity,
            &dir.join(format!("{tag}.vmfb")),
        ) {
            let head: String = error.lines().take(3).collect::<Vec<_>>().join("\n");
            let head: String = head.chars().take(600).collect();
            failures.push(format!("{rows} rows with {decode_flags:?}:\n{head}"));
        }
    }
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
