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

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;

use mlxcel_core::cache::{BatchKvQuantConfig, KVCacheMode, KvQuantScheme};

use super::{
    ServerStartupConfig, detect_model_media_support, validate_muse_glimmer_unsupported_startup,
};

fn muse_model_dir() -> tempfile::TempDir {
    let dir = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(err) => panic!("failed to create temp model dir: {err}"),
    };
    if let Err(err) = std::fs::write(
        dir.path().join("config.json"),
        // The published nested config declares a vision tower; without one
        // the directory detects as the text-only model (#2384).
        r#"{"model_type":"muse_glimmer","vision_config":{"model_type":"muse_glimmer_vision"}}"#,
    ) {
        panic!("failed to write Muse Glimmer config: {err}");
    }
    dir
}

/// A drafter directory whose `config.json` declares `model_type`.
fn drafter_dir(model_type: &str) -> tempfile::TempDir {
    let dir = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(err) => panic!("failed to create temp drafter dir: {err}"),
    };
    if let Err(err) = std::fs::write(
        dir.path().join("config.json"),
        format!(
            r#"{{"model_type":"{model_type}","block_size":16,"mask_token_id":201818,"target_layer_ids":[1,13,25,37,49]}}"#
        ),
    ) {
        panic!("failed to write drafter config: {err}");
    }
    dir
}

fn startup_for(path: &Path) -> ServerStartupConfig {
    ServerStartupConfig {
        model_path: path.to_path_buf(),
        ..ServerStartupConfig::default()
    }
}

fn assert_rejected<F>(mutate: F, expected: &str)
where
    F: FnOnce(&mut ServerStartupConfig),
{
    let model_dir = muse_model_dir();
    let mut startup = startup_for(model_dir.path());
    mutate(&mut startup);
    let err = match validate_muse_glimmer_unsupported_startup(&startup) {
        Ok(()) => panic!("Muse Glimmer startup unexpectedly accepted unsupported option"),
        Err(err) => err.to_string(),
    };
    assert!(
        err.contains(expected),
        "expected error to contain {expected:?}, got {err:?}"
    );
}

#[test]
fn muse_glimmer_startup_allows_baseline_and_keeps_video_disabled() {
    // `validate_muse_glimmer_unsupported_startup` reads `MLXCEL_BACKEND`, which
    // `muse_glimmer_startup_rejects_xla_backend_selection` in this module
    // mutates process-wide. Acquire the crate-wide env lock so this test
    // never observes that sibling's transient `MLXCEL_BACKEND=xla` value
    // under default parallel test execution.
    let _env_guard = crate::test_support::env_lock::env_lock();

    let model_dir = muse_model_dir();
    let startup = startup_for(model_dir.path());

    if let Err(err) = validate_muse_glimmer_unsupported_startup(&startup) {
        panic!("baseline Muse Glimmer startup should be accepted: {err}");
    }

    let media = detect_model_media_support(model_dir.path());
    assert!(
        !media.video(),
        "Muse Glimmer must not advertise video support"
    );
}

#[test]
fn muse_glimmer_startup_rejects_adapters_and_orphan_draft_flags() {
    assert_rejected(
        |startup| startup.adapter_path = Some("adapter.safetensors".into()),
        "LoRA/adapters",
    );
    // A draft kind or block size without a drafter is an operator mistake
    // the old blanket rejection also caught; it stays rejected.
    assert_rejected(
        |startup| startup.draft_kind = Some("dflash".to_string()),
        "only together with --draft-model",
    );
    assert_rejected(
        |startup| startup.draft_block_size = Some(8),
        "only together with --draft-model",
    );
    // A drafter directory with no config at all is not the assistant.
    assert_rejected(
        |startup| startup.draft_model_path = Some("draft".into()),
        "muse_glimmer_assistant",
    );
}

/// The one speculative pairing the family supports (issue #1343): the
/// Muse Glimmer assistant drafter on the DFlash round loop, with or without
/// an explicit `--draft-kind dflash` and `--draft-block-size`.
#[test]
fn muse_glimmer_accepts_assistant_drafter() {
    let _env_guard = crate::test_support::env_lock::env_lock();
    let model_dir = muse_model_dir();
    let drafter = drafter_dir("muse_glimmer_assistant");

    let mut startup = startup_for(model_dir.path());
    startup.draft_model_path = Some(drafter.path().to_path_buf());
    if let Err(err) = validate_muse_glimmer_unsupported_startup(&startup) {
        panic!("the Muse Glimmer assistant drafter must be accepted: {err}");
    }

    startup.draft_kind = Some("dflash".to_string());
    startup.draft_block_size = Some(8);
    if let Err(err) = validate_muse_glimmer_unsupported_startup(&startup) {
        panic!("an explicit dflash kind and block size must be accepted: {err}");
    }
}

/// Any other drafter is refused by name before the server loads anything:
/// an MTP assistant, a Qwen 3.5 DFlash drafter, an LFM2 DSpark drafter, or
/// the assistant under a kind the family cannot run.
#[test]
fn muse_glimmer_rejects_non_assistant_drafter() {
    let gemma = drafter_dir("gemma4_assistant");
    assert_rejected(
        |startup| startup.draft_model_path = Some(gemma.path().to_path_buf()),
        "muse_glimmer_assistant",
    );
    let qwen_dflash = drafter_dir("qwen3");
    assert_rejected(
        |startup| startup.draft_model_path = Some(qwen_dflash.path().to_path_buf()),
        "muse_glimmer_assistant",
    );
    let dspark = drafter_dir("lfm2");
    assert_rejected(
        |startup| startup.draft_model_path = Some(dspark.path().to_path_buf()),
        "muse_glimmer_assistant",
    );
    let assistant = drafter_dir("muse_glimmer_assistant");
    assert_rejected(
        |startup| {
            startup.draft_model_path = Some(assistant.path().to_path_buf());
            startup.draft_kind = Some("mtp".to_string());
        },
        "DFlash round loop only",
    );
}

#[test]
fn muse_glimmer_startup_rejects_quantized_kv_modes() {
    assert_rejected(
        |startup| startup.kv_cache_mode = KVCacheMode::Int8,
        "INT8/Turbo KV",
    );
    assert_rejected(
        |startup| startup.kv_cache_mode = KVCacheMode::Turbo4Asym,
        "INT8/Turbo KV",
    );
    assert_rejected(
        |startup| {
            startup.batch_kv_quant = BatchKvQuantConfig {
                scheme: KvQuantScheme::TurboQuant,
                bits: 4,
                group_size: 64,
                skip_last_layer: true,
            };
        },
        "batch KV quantization",
    );
}

/// `q4` is the one quantized mode the family stores (issue #4134): global
/// layers in affine 4-bit, sliding layers FP16.
#[test]
fn muse_glimmer_startup_accepts_q4_kv_mode() {
    // Reads `MLXCEL_BACKEND`; see the baseline test above.
    let _env_guard = crate::test_support::env_lock::env_lock();
    let model_dir = muse_model_dir();
    let mut startup = startup_for(model_dir.path());
    startup.kv_cache_mode = KVCacheMode::Q4;
    if let Err(err) = validate_muse_glimmer_unsupported_startup(&startup) {
        panic!("Muse Glimmer startup should accept --kv-cache-mode q4: {err}");
    }
}

#[test]
fn muse_glimmer_startup_rejects_parallel_and_distributed_modes() {
    assert_rejected(|startup| startup.tp_size = 2, "tensor-parallel");
    assert_rejected(
        |startup| startup.pp_layers = Some("0-24,25-49".to_string()),
        "pipeline-parallel",
    );
    assert_rejected(|startup| startup.pp_auto = Some(2), "pipeline-parallel");
    assert_rejected(
        |startup| startup.enable_elastic_pp = true,
        "pipeline-parallel",
    );
    assert_rejected(
        |startup| startup.node_role = Some("prefill".to_string()),
        "distributed or disaggregated",
    );
    assert_rejected(
        |startup| {
            startup.prefill_peers = vec![SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9000)];
        },
        "distributed or disaggregated",
    );
}

#[test]
fn muse_glimmer_startup_rejects_xla_backend_selection() {
    let _env_guard = crate::test_support::env_lock::env_lock();
    let previous = std::env::var_os("MLXCEL_BACKEND");
    // SAFETY: the crate-wide env lock serializes this test with other tests
    // that mutate process environment variables.
    unsafe {
        std::env::set_var("MLXCEL_BACKEND", "xla");
    }

    assert_rejected(|_| {}, "XLA/IREE/OpenXLA");

    // SAFETY: still protected by the env lock above.
    unsafe {
        match previous {
            Some(value) => std::env::set_var("MLXCEL_BACKEND", value),
            None => std::env::remove_var("MLXCEL_BACKEND"),
        }
    }
}

/// A flat, text-only Muse Glimmer directory (no `vision_config`, #2384) loads
/// as `ModelType::MuseGlimmer`, which has a DFlash target arm since issue
/// #4133, so its drafters are admitted like the VLM's; an unrelated drafter
/// is still refused.
#[test]
fn text_only_muse_glimmer_accepts_its_drafters() {
    let _env_guard = crate::test_support::env_lock::env_lock();
    let model_dir = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(err) => panic!("failed to create temp model dir: {err}"),
    };
    if let Err(err) = std::fs::write(
        model_dir.path().join("config.json"),
        r#"{"model_type":"muse_glimmer","hidden_size":8,"num_hidden_layers":1}"#,
    ) {
        panic!("failed to write Muse Glimmer config: {err}");
    }
    let mut startup = startup_for(model_dir.path());
    if let Err(err) = validate_muse_glimmer_unsupported_startup(&startup) {
        panic!("baseline text-only Muse Glimmer startup should be accepted: {err}");
    }
    let drafter = drafter_dir("muse_glimmer_assistant");
    startup.draft_model_path = Some(drafter.path().to_path_buf());
    if let Err(err) = validate_muse_glimmer_unsupported_startup(&startup) {
        panic!("text-only Muse Glimmer must accept its assistant drafter: {err}");
    }
    let other = drafter_dir("gemma4_assistant");
    startup.draft_model_path = Some(other.path().to_path_buf());
    let err = match validate_muse_glimmer_unsupported_startup(&startup) {
        Ok(()) => panic!("text-only Muse Glimmer must refuse an unrelated drafter"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("DFlash2DraftModel"), "{err}");
}

/// The Glimmer DFlash2 drafters (`DFlash2DraftModel`, model_type `qwen3`:
/// z-lab/Muse-Glimmer-30B-DFlash2, the Glimmer 1.5 assistants) are admitted
/// on both Muse paths (issue #4133), and only on the DFlash round loop.
#[test]
fn muse_glimmer_accepts_a_dflash2_drafter() {
    let _env_guard = crate::test_support::env_lock::env_lock();
    let drafter = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(err) => panic!("failed to create temp drafter dir: {err}"),
    };
    if let Err(err) = std::fs::write(
        drafter.path().join("config.json"),
        r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dflash_config":{"block_size":16}}"#,
    ) {
        panic!("failed to write drafter config: {err}");
    }
    let vlm = muse_model_dir();
    let text = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(err) => panic!("failed to create temp model dir: {err}"),
    };
    if let Err(err) = std::fs::write(
        text.path().join("config.json"),
        r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"},"quantization_config":{"quant_method":"fractional_q4","bits":4,"group_size":256}}"#,
    ) {
        panic!("failed to write Muse Glimmer config: {err}");
    }
    for model_dir in [vlm.path(), text.path()] {
        let mut startup = startup_for(model_dir);
        startup.draft_model_path = Some(drafter.path().to_path_buf());
        if let Err(err) = validate_muse_glimmer_unsupported_startup(&startup) {
            panic!("Muse Glimmer must accept a DFlash2 drafter: {err}");
        }
        startup.draft_kind = Some("mtp".to_string());
        let err = match validate_muse_glimmer_unsupported_startup(&startup) {
            Ok(()) => panic!("Muse Glimmer must refuse a DFlash2 drafter under --draft-kind mtp"),
            Err(err) => err.to_string(),
        };
        assert!(err.contains("DFlash round loop only"), "{err}");
    }
}

/// The Glimmer 1.5 VLM (#4130) takes its DFlash2 assistant (issue #4133) but
/// refuses the 1.0 assistant, which was trained against the 1.0 target, and
/// draft knobs without a drafter.
#[test]
fn muse_glimmer_1_5_vlm_takes_only_its_dflash2_drafter() {
    let _env_guard = crate::test_support::env_lock::env_lock();
    let model = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(err) => panic!("failed to create temp model dir: {err}"),
    };
    if let Err(err) = std::fs::write(
        model.path().join("config.json"),
        r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"},"vision_config":{"model_type":"muse_glimmer_vision"},"quantization_config":{"quant_method":"fractional_q4","bits":4,"group_size":256}}"#,
    ) {
        panic!("failed to write Muse Glimmer config: {err}");
    }
    assert!(matches!(
        crate::models::get_model_type(model.path()),
        Ok(crate::models::ModelType::MuseGlimmerVLM)
    ));
    let assistant = drafter_dir("muse_glimmer_assistant");
    let mut startup = startup_for(model.path());
    startup.draft_model_path = Some(assistant.path().to_path_buf());
    let err = match validate_muse_glimmer_unsupported_startup(&startup) {
        Ok(()) => panic!("Glimmer 1.5 must refuse the 1.0 assistant"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("Muse Glimmer 1.0"), "{err}");

    let dflash2 = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(err) => panic!("failed to create temp drafter dir: {err}"),
    };
    if let Err(err) = std::fs::write(
        dflash2.path().join("config.json"),
        r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3"}"#,
    ) {
        panic!("failed to write drafter config: {err}");
    }
    let mut paired = startup_for(model.path());
    paired.draft_model_path = Some(dflash2.path().to_path_buf());
    if let Err(err) = validate_muse_glimmer_unsupported_startup(&paired) {
        panic!("Glimmer 1.5 must accept its DFlash2 assistant: {err}");
    }

    let mut knobs_only = startup_for(model.path());
    knobs_only.draft_block_size = Some(4);
    let err = match validate_muse_glimmer_unsupported_startup(&knobs_only) {
        Ok(()) => panic!("Glimmer 1.5 must refuse draft knobs without a drafter"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("only together with"), "{err}");

    // 1.0 still accepts its assistant.
    let v10 = muse_model_dir();
    let mut accepted = startup_for(v10.path());
    accepted.draft_model_path = Some(assistant.path().to_path_buf());
    assert!(validate_muse_glimmer_unsupported_startup(&accepted).is_ok());
}

/// Glimmer 1.5 declares a video processor and advertises native video
/// (issue #4131); a checkpoint without one (above) keeps video off.
#[test]
fn muse_glimmer_1_5_advertises_native_video() {
    let _env_guard = crate::test_support::env_lock::env_lock();
    let model = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(err) => panic!("failed to create temp model dir: {err}"),
    };
    for (name, body) in [
        (
            "config.json",
            r#"{"model_type":"muse_glimmer","vision_config":{"model_type":"muse_glimmer_vision"}}"#,
        ),
        (
            "processor_config.json",
            r#"{"video_processor":{"patch_size":14,"merge_size":2,"temporal_patch_size":2,"video_compression_ratio":4}}"#,
        ),
    ] {
        if let Err(err) = std::fs::write(model.path().join(name), body) {
            panic!("failed to write {name}: {err}");
        }
    }
    let media = detect_model_media_support(model.path());
    assert!(media.video_native && media.video());
    assert!(!media.video_frames_fallback);
}

/// The original Glimmer 1.0 release declares the video processor without a
/// compression ratio and advertises native video too (issue #4323).
#[test]
fn muse_glimmer_1_0_release_advertises_native_video() {
    let _env_guard = crate::test_support::env_lock::env_lock();
    let model = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(err) => panic!("failed to create temp model dir: {err}"),
    };
    for (name, body) in [
        (
            "config.json",
            r#"{"model_type":"muse_glimmer","vision_config":{"model_type":"muse_glimmer_vision"}}"#,
        ),
        (
            "processor_config.json",
            r#"{"video_processor":{"patch_size":14,"merge_size":2,"temporal_patch_size":2,"max_video_frame_tokens":144,"video_processor_type":"MuseGlimmerVideoProcessor"}}"#,
        ),
    ] {
        if let Err(err) = std::fs::write(model.path().join(name), body) {
            panic!("failed to write {name}: {err}");
        }
    }
    let media = detect_model_media_support(model.path());
    assert!(media.video_native && media.video());
    assert!(!media.video_frames_fallback);
}
