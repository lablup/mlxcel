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

//! Head-only loads of the embedded MTP head from the public Qwen4-35B-A3B
//! checkpoints (issue #3769), gated on the local `models/` tree.
//!
//! Each layout the head ships in goes through the production constructor
//! ([`Qwen4ExpMtpDraftModel::from_target_checkpoint`]) with no target and no
//! tokenizer: the Hugging Face FP8 build (per-expert E4M3 experts with
//! `weight_scale_inv`), the official bf16 build (fused
//! `experts.gate_up_proj`) and the mlx-vlm `oQ4e-mtp` build (stacked
//! `switch_mlp`, per-module 8-bit overrides). The builds that drop the head
//! (`-4bit`, `-4bit-text`) are refused by name. The last test, which needs
//! no checkpoint, pins the family to the B=1 MTP gate by Apple GPU
//! generation.

use std::path::{Path, PathBuf};

use mlxcel_core::drafter::DrafterError;

use super::Qwen4ExpMtpDraftModel;
use crate::models::qwen4_exp::sanitize::is_mtp_key;

fn local_model(name: &str) -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
    [root.join(name), root.join("mlx").join(name)]
        .into_iter()
        .find(|dir| dir.join("config.json").is_file())
}

fn require_or_skip(name: &str) -> Option<PathBuf> {
    let found = local_model(name);
    if found.is_none() {
        let reason = format!("{name} not found under models/");
        if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
            panic!("MLXCEL_REQUIRE_MODELS is set: {reason}");
        }
        eprintln!("skip: {reason}");
    }
    found
}

/// Whether every shard the index maps a head tensor to is on disk, so a
/// partially downloaded checkpoint is reported as a skip, not a failure.
fn head_shards_present(dir: &Path) -> bool {
    let index = dir.join("model.safetensors.index.json");
    let Ok(text) = std::fs::read_to_string(&index) else {
        return true;
    };
    let value: serde_json::Value = serde_json::from_str(&text).expect("index parses");
    value["weight_map"]
        .as_object()
        .expect("weight_map")
        .iter()
        .filter(|(key, _)| is_mtp_key(key))
        .filter_map(|(_, shard)| shard.as_str())
        .all(|shard| dir.join(shard).is_file())
}

#[test]
#[ignore = "requires local Qwen4-35B-A3B checkpoints under models/; run with --ignored"]
fn qwen4_moe_embedded_heads_load_in_every_public_layout() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for name in [
        "Qwen4-35B-A3B-FP8",
        "Qwen4-35B-A3B-oQ4e-mtp",
        "Qwen4-35B-A3B",
    ] {
        let Some(dir) = require_or_skip(name) else {
            continue;
        };
        if !head_shards_present(&dir) {
            eprintln!("skip: {name} is missing a shard that holds mtp.* tensors");
            continue;
        }
        let raw = mlxcel_core::weights::load_weights_from_dir_index_filtered(&dir, is_mtp_key)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let tensors = raw.len();
        let bytes: usize = raw.values().map(|w| mlxcel_core::array_nbytes(w)).sum();
        drop(raw);
        let started = std::time::Instant::now();
        let drafter = Qwen4ExpMtpDraftModel::from_target_checkpoint(&dir)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let config = drafter.config();
        let raw_config = &config.layer.raw;
        eprintln!(
            "{name}: {tensors} mtp.* tensors, {bytes} bytes as stored ({:.2} GiB), loaded in \
             {:.1} s; experts {} top-{}, hc {}x{} lowrank {}, indexer {}x{}, fp8_block {:?}, \
             block_size {}",
            bytes as f64 / f64::from(1u32 << 30),
            started.elapsed().as_secs_f64(),
            raw_config.num_experts,
            raw_config.num_experts_per_tok,
            raw_config.hc_count,
            raw_config.hidden_size,
            raw_config.hc_lowrank,
            raw_config.indexer_n_heads,
            raw_config.indexer_head_dim,
            config.fp8_block,
            config.block_size,
        );
        assert_eq!(
            (raw_config.num_experts, raw_config.num_experts_per_tok),
            (256, 8)
        );
        assert_eq!(config.block_size, 4);
        assert_eq!(config.fp8_block.is_some(), name.ends_with("-FP8"), "{name}");
    }
}

#[test]
#[ignore = "requires local Qwen4-35B-A3B checkpoints under models/; run with --ignored"]
fn qwen4_moe_builds_without_the_head_are_refused_by_name() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for name in ["Qwen4-35B-A3B-4bit-text", "Qwen4-35B-A3B-4bit"] {
        let Some(dir) = require_or_skip(name) else {
            continue;
        };
        let err = crate::models::drafter_loader::load_drafter(
            &dir,
            Some(mlxcel_core::drafter::DrafterKind::Mtp),
        )
        .expect_err("no embedded head");
        assert!(
            matches!(err, DrafterError::NoEmbeddedMtpHead { .. }),
            "{name}: {err}"
        );
        assert_ne!(
            mlxcel_core::drafter::resolve_drafter_kind(&dir, None).ok(),
            Some(mlxcel_core::drafter::DrafterKind::Mtp),
            "{name}"
        );
    }
}

/// The B=1 MTP gate by Apple GPU generation (issue #1217) applies to this
/// family unchanged: `qwen4_exp` and `qwen4_moe` load on the same
/// batch-capable `Qwen4ExpModel`, so the static default keeps MTP off on
/// Apple GPU generations 13 and 14 (M1, M2), where a multi-token verify does
/// not amortize, and on from M3. The adaptive policy falls back to that
/// default for an ambiguous profile, which is where the `oQ4e-mtp` pairing
/// measured on an M1 Ultra landed (estimated speedup 1.14); an estimate in
/// the decline zone, such as the FP8 pairing's 0.73 on that host, declines
/// whatever the static default. `MLXCEL_ENABLE_MTP_B1=1` still forces the
/// burst on.
#[test]
fn qwen4_moe_mtp_follows_the_apple_gpu_generation_gate() {
    use mlxcel_core::generate::LanguageModel;
    use mlxcel_core::hardware::AppleSiliconGen;

    use crate::server::batch::mtp_policy::{classify_speedup, resolve_verdict};
    use crate::server::batch::speculative_burst::mtp_b1_default;

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let fixture = crate::models::qwen4_exp::parity_tests::fixture("model");
    let model = crate::models::qwen4_exp::parity_tests::tiny_model(&fixture);
    let batching = model.supports_batching();
    assert!(batching, "the qwen4_exp-family target is batch-capable");

    for (chip, on_by_default) in [
        (AppleSiliconGen::M1, false),
        (AppleSiliconGen::M2, false),
        (AppleSiliconGen::M3, true),
        (AppleSiliconGen::M4, true),
        (AppleSiliconGen::M5, true),
    ] {
        let wide = chip.wide_quantized_projections();
        let static_default = mtp_b1_default(None, batching, wide, false);
        assert_eq!(static_default, on_by_default, "{chip:?}");
        assert_eq!(
            resolve_verdict(Some(classify_speedup(1.14)), static_default),
            on_by_default,
            "ambiguous profile on {chip:?}"
        );
        assert!(
            !resolve_verdict(Some(classify_speedup(0.73)), static_default),
            "unfavorable profile on {chip:?}"
        );
        assert!(
            mtp_b1_default(Some("1"), batching, wide, false),
            "{chip:?} forced on"
        );
    }
}
