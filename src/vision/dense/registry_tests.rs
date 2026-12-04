// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::vision::dense::{DenseInput, DenseOutput, DensePredictor};
use serde_json::{Map, Value};

struct Stub;

impl DensePredictor for Stub {
    fn family(&self) -> &'static str {
        "sapiens2"
    }

    fn tasks(&self) -> &[&'static str] {
        &["depth"]
    }

    fn predict(&self, _: &DenseInput, _: &Map<String, Value>) -> Result<DenseOutput> {
        Ok(DenseOutput::default())
    }
}

fn load_stub(_: &Path) -> Result<Box<dyn DensePredictor>> {
    Ok(Box::new(Stub))
}

#[test]
fn resolves_known_model_type_from_config() {
    let dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"sapiens2"}"#,
    )
    .unwrap();
    let families = [DenseFamily {
        model_type: "sapiens2",
        supports_prompts: false,
        supports_sidecars: false,
        load: load_stub,
    }];
    assert_eq!(
        resolve_family(dir.path(), &families).unwrap().model_type,
        "sapiens2"
    );
    assert_eq!(
        load_dense_model_from(dir.path(), &families)
            .unwrap()
            .family(),
        "sapiens2"
    );
}

#[test]
fn recognized_dense_family_is_loadable() {
    let family = FAMILIES
        .iter()
        .find(|family| family.model_type == "moge3")
        .unwrap();
    assert!(!family.supports_prompts);
    assert!(std::ptr::fn_addr_eq(
        family.load,
        crate::vision::dense::moge3::load as FamilyLoader
    ));
}

#[test]
fn both_sam3_model_types_resolve_to_the_promptable_loader() {
    for model_type in ["sam3_video", "sam3"] {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )
        .unwrap();
        let family = resolve_family(dir.path(), FAMILIES).unwrap();
        assert_eq!(family.model_type, model_type);
        assert!(family.supports_prompts);
        assert!(std::ptr::fn_addr_eq(
            family.load,
            crate::vision::dense::sam3::load as FamilyLoader
        ));
    }
}

#[test]
fn both_sam31_model_types_resolve_to_the_promptable_loader() {
    for model_type in ["sam3.1_video", "sam3.1"] {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )
        .unwrap();
        let family = resolve_family(dir.path(), FAMILIES).unwrap();
        assert_eq!(family.model_type, model_type);
        assert!(family.supports_prompts);
        assert!(std::ptr::fn_addr_eq(
            family.load,
            crate::vision::dense::sam3_1::load as FamilyLoader
        ));
    }
}

#[test]
fn sam3d_objects_registers_typed_sidecars_and_mesh_output() {
    let family = FAMILIES
        .iter()
        .find(|f| f.model_type == "sam3d_objects")
        .unwrap();
    assert!(family.supports_sidecars);
    assert!(!family.supports_prompts);
    let arch = crate::models::registry::build_architecture_registry("test")
        .families
        .into_iter()
        .find(|f| f.id == "sam3d_objects")
        .unwrap();
    assert_eq!(arch.output, crate::models::registry::OutputKind::Mesh);
}

#[test]
fn sam3d_body_registers_colorless_mesh_predictor() {
    let family = super::FAMILIES
        .iter()
        .find(|f| f.model_type == "sam3d_body")
        .expect("Body family");
    assert!(!family.supports_prompts && !family.supports_sidecars);
    assert!(super::is_dense_model_type("sam3d_body"));
}

#[test]
fn dense_config_reader_rejects_oversized_metadata_before_parsing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = std::fs::File::create(dir.path().join("config.json"))?;
    file.set_len(8 * 1024 * 1024 + 1)?;
    let error = checkpoint_model_type(dir.path()).expect_err("oversized config");
    assert!(error.to_string().contains("8 MiB"), "{error:#}");
    Ok(())
}
#[test]
fn dense_config_reader_preserves_case_normalization_and_parse_errors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("config.json");
    std::fs::write(
        &path,
        r#"{"model_type":"SAM3D_BODY","unrelated":{"value":17}}"#,
    )?;
    assert_eq!(checkpoint_model_type(dir.path())?, "sam3d_body");
    std::fs::write(&path, b"not json")?;
    let error = checkpoint_model_type(dir.path()).expect_err("invalid JSON");
    assert!(error.to_string().contains("parse"), "{error:#}");
    Ok(())
}

#[test]
fn depth_pro_2_resolves_to_its_dense_loader() {
    let dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"depth_pro_2","backbone_preset":"vit_small_patch16_dinov3"}"#,
    )
    .unwrap();
    assert!(is_dense_model_type("depth_pro_2"));
    assert!(is_dense_model_type("Depth_Pro_2"));
    let family = resolve_family(dir.path(), FAMILIES).unwrap();
    assert_eq!(family.model_type, "depth_pro_2");
    assert!(!family.supports_prompts && !family.supports_sidecars);
    assert!(std::ptr::fn_addr_eq(
        family.load,
        crate::vision::dense::depth_pro_2::load as FamilyLoader
    ));
}

/// The published `speridlabs/idol` config (revision 2731c229), which has no
/// `model_type`.
const IDOL_CONFIG: &str = r#"{
  "denoiser": {"name": "LatentSeqMMFlowModel", "args": {"q_token_length": 8192,
    "in_channels": 16, "cam_channels": 5, "model_channels": 1024, "cond_channels": 1280,
    "cond2_channels": 128, "num_blocks": 24, "num_refiner_blocks": 2, "num_heads": 16,
    "mlp_ratio": 4}},
  "decoder": {"name": "OctreeProbabilityFixedlenDecoder", "args": {"model_channels": 1024,
    "cond_channels": 16, "num_blocks": 4, "num_heads": 16, "mlp_ratio": 4}},
  "decoder_gs": {"name": "GaussianFixedlenDecoder", "args": {"in_channels": 3,
    "model_channels": 1024, "cond_channels": 16, "num_blocks": 16, "num_heads": 16,
    "mlp_ratio": 4, "representation_config": {"num_gaussians": 32, "lr": {"_xyz": 1.0,
    "_features_dc": 1.0, "_opacity": 1.0, "_scaling": 1.0, "_rotation": 0.1},
    "perturbe_size": 1.5, "3d_filter_kernel_size": 0.0009, "scaling_bias": 0.004,
    "opacity_bias": 0.1}}},
  "image_size": 1024,
  "max_voxel_level": 8,
  "image_encoders": {"dinov3": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    "flux2_vae": "black-forest-labs/FLUX.2-dev"}
}"#;

#[test]
fn idol_config_without_model_type_resolves_structurally() -> Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("config.json"), IDOL_CONFIG)?;
    assert_eq!(checkpoint_model_type(dir.path())?, "idol");
    let family = resolve_family(dir.path(), FAMILIES)?;
    assert_eq!(family.model_type, "idol");
    assert!(!family.supports_prompts && !family.supports_sidecars);
    assert!(std::ptr::fn_addr_eq(
        family.load,
        crate::vision::dense::idol::load as FamilyLoader
    ));
    let config: crate::vision::dense::idol::config::Config = serde_json::from_str(IDOL_CONFIG)?;
    config.validate()?;
    let arch = crate::models::registry::build_architecture_registry("test")
        .families
        .into_iter()
        .find(|f| f.id == "idol")
        .expect("idol in the architecture registry");
    assert_eq!(
        arch.output,
        crate::models::registry::OutputKind::GaussianSplats
    );
    Ok(())
}

#[test]
fn configs_without_model_type_or_idol_keys_still_fail() -> Result<()> {
    let full: serde_json::Value = serde_json::from_str(IDOL_CONFIG)?;
    let mut cases = vec![
        serde_json::json!({}),
        serde_json::json!({"image_size": 1024}),
    ];
    for drop in ["decoder_gs", "image_encoders", "denoiser"] {
        let mut partial = full.clone();
        partial.as_object_mut().unwrap().remove(drop);
        cases.push(partial);
    }
    let mut renamed = full.clone();
    renamed["denoiser"]["name"] = "OtherFlowModel".into();
    cases.push(renamed);
    for case in cases {
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), case.to_string())?;
        let error = checkpoint_model_type(dir.path()).expect_err("not an IDOL layout");
        assert!(
            error.to_string().contains("model_type not found"),
            "{error:#}"
        );
    }
    // An explicit `model_type` wins over the IDOL layout.
    let mut typed = full;
    typed["model_type"] = "moge3".into();
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("config.json"), typed.to_string())?;
    assert_eq!(checkpoint_model_type(dir.path())?, "moge3");
    Ok(())
}
