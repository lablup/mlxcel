// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::vision::dense::predictor::{Instance, PersonKeypoints};

#[test]
fn synthetic_output_round_trips_tensor_depth_and_keypoints() {
    // MLX does not support f64 tensors on GPU streams. Hold the shared device
    // lock while this normalization regression exercises an f64 CPU tensor.
    let _device_lock = mlxcel_core::streams::lock_default_device();
    let _cpu_device = mlxcel_core::streams::DefaultDeviceGuard::cpu();
    let dir = tempfile::TempDir::new().unwrap();
    let mut output = DenseOutput::default();
    let depth = mlxcel_core::from_slice_f32(&[f32::NAN, 1.0, 2.0, 3.0], &[2, 2]);
    output.tensors.insert(
        "depth".into(),
        mlxcel_core::astype(&depth, mlxcel_core::dtype::FLOAT64),
    );
    output.tensors.insert(
        "normal".into(),
        mlxcel_core::from_slice_f32(
            &[
                -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.5, -0.5, 0.0,
            ],
            &[2, 2, 3],
        ),
    );
    output.keypoints.push(PersonKeypoints {
        bbox: [1.0, 2.0, 3.0, 4.0],
        points: vec![[5.0, 6.0, 0.9]],
        names: Some(vec!["nose".into()]),
    });
    let info = DenseOutputInfo {
        family: "stub",
        task: "depth",
        input_size: (2, 2),
        elapsed_ms: 1.25,
        is_video: false,
    };

    let paths = write_dense_output(dir.path(), &output, &info).unwrap();
    assert!(
        paths
            .iter()
            .any(|path| path.ends_with("result.safetensors"))
    );
    let bytes = std::fs::read(dir.path().join("result.safetensors")).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let mut names = tensors.names();
    names.sort_unstable();
    assert_eq!(names, vec!["depth", "normal"]);
    assert_eq!(tensors.tensor("depth").unwrap().dtype(), Dtype::F32);
    assert_eq!(tensors.tensor("depth").unwrap().shape(), &[2, 2]);
    assert_eq!(tensors.tensor("normal").unwrap().shape(), &[2, 2, 3]);

    let depth = image::open(dir.path().join("depth.png")).unwrap();
    assert_eq!(depth.color(), image::ColorType::L16);
    let depth = depth.to_luma16();
    assert_eq!(depth.get_pixel(0, 0).0[0], 0, "NaN preview is zero");
    assert_eq!(depth.get_pixel(1, 0).0[0], 0, "finite minimum is zero");
    assert_eq!(depth.get_pixel(1, 1).0[0], u16::MAX);

    let meta: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("meta.json")).unwrap()).unwrap();
    assert_eq!(meta["maps"]["depth"]["min"], 1.0);
    assert_eq!(meta["maps"]["depth"]["max"], 3.0);
    let keypoints: Vec<PersonKeypoints> =
        serde_json::from_slice(&std::fs::read(dir.path().join("keypoints.json")).unwrap()).unwrap();
    assert_eq!(keypoints, output.keypoints);
    let instances: Vec<Instance> =
        serde_json::from_slice(&std::fs::read(dir.path().join("instances.json")).unwrap()).unwrap();
    assert!(instances.is_empty());
    assert!(!dir.path().join("masks").exists());
}

#[test]
fn instances_and_image_masks_round_trip_through_stable_contract() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut output = DenseOutput::default();
    output.tensors.insert(
        "masks".into(),
        mlxcel_core::from_bytes(
            &[0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1],
            &[2, 2, 3],
            mlxcel_core::dtype::UINT8,
        ),
    );
    output.instances = vec![
        Instance {
            bbox: [0.0, 0.0, 2.0, 2.0],
            score: 0.75,
            label: "first".into(),
            mask_index: Some(0),
            object_id: None,
            frame: None,
        },
        Instance {
            bbox: [1.0, 0.0, 3.0, 2.0],
            score: 0.5,
            label: "second".into(),
            mask_index: Some(1),
            object_id: None,
            frame: None,
        },
        Instance {
            bbox: [0.0, 0.0, 3.0, 2.0],
            score: 0.25,
            label: "box only".into(),
            mask_index: None,
            object_id: None,
            frame: None,
        },
    ];

    write_dense_output(
        dir.path(),
        &output,
        &DenseOutputInfo {
            family: "instance-stub",
            task: "segment",
            input_size: (3, 2),
            elapsed_ms: 0.0,
            is_video: false,
        },
    )
    .unwrap();

    let records: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("instances.json")).unwrap()).unwrap();
    assert_eq!(records[0]["mask"], "masks/000.png");
    assert_eq!(records[1]["mask"], "masks/001.png");
    assert!(records[2]["mask"].is_null());
    let mask = image::open(dir.path().join("masks/000.png"))
        .unwrap()
        .to_luma8();
    assert_eq!(mask.dimensions(), (3, 2));
    assert_eq!(mask.as_raw(), &[0, 255, 0, 255, 255, 0]);

    let bytes = std::fs::read(dir.path().join("result.safetensors")).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    assert_eq!(tensors.tensor("masks").unwrap().dtype(), Dtype::U8);
    assert_eq!(tensors.tensor("masks").unwrap().shape(), &[2, 2, 3]);
    assert_eq!(tensors.tensor("boxes").unwrap().shape(), &[3, 4]);
    assert_eq!(tensors.tensor("scores").unwrap().shape(), &[3]);
}

#[test]
fn video_masks_use_frame_and_object_names() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut output = DenseOutput::default();
    output.tensors.insert(
        "masks".into(),
        mlxcel_core::from_bytes(&[1, 0], &[1, 1, 2], mlxcel_core::dtype::UINT8),
    );
    output.instances.push(Instance {
        bbox: [0.0, 0.0, 2.0, 1.0],
        score: 1.0,
        label: "tracked".into(),
        mask_index: Some(0),
        object_id: Some(3),
        frame: Some(12),
    });
    write_dense_output(
        dir.path(),
        &output,
        &DenseOutputInfo {
            family: "instance-stub",
            task: "track",
            input_size: (2, 1),
            elapsed_ms: 0.0,
            is_video: true,
        },
    )
    .unwrap();
    assert!(dir.path().join("masks/f000012_o003.png").is_file());
    let records: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("instances.json")).unwrap()).unwrap();
    assert_eq!(records[0]["mask"], "masks/f000012_o003.png");
}

#[test]
fn supplied_box_and_score_tensors_must_match_instances() {
    let instance = Instance {
        bbox: [1.0, 2.0, 3.0, 4.0],
        score: 0.75,
        label: "object".into(),
        mask_index: None,
        object_id: None,
        frame: None,
    };
    for (name, tensor) in [
        (
            "boxes",
            mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 5.0], &[1, 4]),
        ),
        ("scores", mlxcel_core::from_slice_f32(&[0.5], &[1])),
    ] {
        let dir = tempfile::TempDir::new().unwrap();
        let mut output = DenseOutput::default();
        output.instances.push(instance.clone());
        output.tensors.insert(name.into(), tensor);
        let error = write_dense_output(
            dir.path(),
            &output,
            &DenseOutputInfo {
                family: "instance-stub",
                task: "detect",
                input_size: (4, 4),
                elapsed_ms: 0.0,
                is_video: false,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("values do not match"), "{name}: {error}");
    }
}

#[test]
fn video_depth_writes_one_preview_per_stacked_frame() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut output = DenseOutput::default();
    output.tensors.insert(
        "depth".into(),
        mlxcel_core::from_slice_f32(&[0.0, 1.0, 2.0, 3.0], &[2, 1, 2]),
    );
    write_dense_output(
        dir.path(),
        &output,
        &DenseOutputInfo {
            family: "stub",
            task: "depth",
            input_size: (2, 1),
            elapsed_ms: 0.0,
            is_video: true,
        },
    )
    .unwrap();
    assert!(dir.path().join("depth/000000.png").is_file());
    assert!(dir.path().join("depth/000001.png").is_file());
}

#[test]
fn one_frame_video_still_uses_a_numbered_preview_directory() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut output = DenseOutput::default();
    output.tensors.insert(
        "depth".into(),
        mlxcel_core::from_slice_f32(&[0.0, 1.0], &[1, 1, 2]),
    );
    write_dense_output(
        dir.path(),
        &output,
        &DenseOutputInfo {
            family: "stub",
            task: "depth",
            input_size: (2, 1),
            elapsed_ms: 0.0,
            is_video: true,
        },
    )
    .unwrap();
    assert!(dir.path().join("depth/000000.png").is_file());
    assert!(!dir.path().join("depth.png").exists());
}

#[test]
fn video_preview_rejects_an_unstacked_image_map() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut output = DenseOutput::default();
    output.tensors.insert(
        "depth".into(),
        mlxcel_core::from_slice_f32(&[0.0, 1.0, 2.0, 3.0], &[2, 2]),
    );
    let error = write_dense_output(
        dir.path(),
        &output,
        &DenseOutputInfo {
            family: "stub",
            task: "depth",
            input_size: (2, 2),
            elapsed_ms: 0.0,
            is_video: true,
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("unsupported scalar-map shape [2, 2]"),
        "{error}"
    );
}

#[test]
fn reruns_remove_only_stale_writer_owned_artifacts() {
    let dir = tempfile::TempDir::new().unwrap();
    std::fs::write(dir.path().join("keep.txt"), "keep").unwrap();
    std::fs::create_dir(dir.path().join("depth")).unwrap();
    std::fs::write(dir.path().join("depth/keep.txt"), "keep").unwrap();

    let mut image_output = DenseOutput::default();
    image_output.tensors.insert(
        "depth".into(),
        mlxcel_core::from_slice_f32(&[0.0, 1.0], &[1, 2]),
    );
    image_output.keypoints.push(PersonKeypoints {
        bbox: [0.0; 4],
        points: Vec::new(),
        names: None,
    });
    write_dense_output(
        dir.path(),
        &image_output,
        &DenseOutputInfo {
            family: "stub",
            task: "depth",
            input_size: (2, 1),
            elapsed_ms: 0.0,
            is_video: false,
        },
    )
    .unwrap();
    assert!(dir.path().join("depth.png").is_file());
    assert!(dir.path().join("keypoints.json").is_file());

    let mut three_frames = DenseOutput::default();
    three_frames.tensors.insert(
        "depth".into(),
        mlxcel_core::from_slice_f32(&[0.0, 1.0, 2.0], &[3, 1, 1]),
    );
    write_dense_output(
        dir.path(),
        &three_frames,
        &DenseOutputInfo {
            family: "stub",
            task: "depth",
            input_size: (1, 1),
            elapsed_ms: 0.0,
            is_video: true,
        },
    )
    .unwrap();
    assert!(!dir.path().join("depth.png").exists());
    assert!(!dir.path().join("keypoints.json").exists());
    assert!(dir.path().join("depth/000002.png").is_file());

    let mut one_frame = DenseOutput::default();
    one_frame.tensors.insert(
        "depth".into(),
        mlxcel_core::from_slice_f32(&[4.0], &[1, 1, 1]),
    );
    write_dense_output(
        dir.path(),
        &one_frame,
        &DenseOutputInfo {
            family: "stub",
            task: "depth",
            input_size: (1, 1),
            elapsed_ms: 0.0,
            is_video: true,
        },
    )
    .unwrap();
    assert!(dir.path().join("depth/000000.png").is_file());
    assert!(!dir.path().join("depth/000001.png").exists());
    assert!(!dir.path().join("depth/000002.png").exists());

    write_dense_output(
        dir.path(),
        &image_output,
        &DenseOutputInfo {
            family: "stub",
            task: "depth",
            input_size: (2, 1),
            elapsed_ms: 0.0,
            is_video: false,
        },
    )
    .unwrap();
    assert!(dir.path().join("depth.png").is_file());
    assert!(!dir.path().join("depth/000000.png").exists());
    assert_eq!(
        std::fs::read_to_string(dir.path().join("keep.txt")).unwrap(),
        "keep"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("depth/keep.txt")).unwrap(),
        "keep"
    );
}

#[cfg(unix)]
#[test]
fn video_preview_replaces_a_directory_symlink_without_touching_its_target() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::TempDir::new().unwrap();
    let external = tempfile::TempDir::new().unwrap();
    std::fs::write(external.path().join("000000.png"), "external preview").unwrap();
    std::fs::write(external.path().join("keep.txt"), "external sentinel").unwrap();
    std::fs::write(
        external.path().join("result.safetensors"),
        "external tensors",
    )
    .unwrap();
    std::fs::write(external.path().join("meta.json"), "external metadata").unwrap();
    symlink(external.path(), dir.path().join("depth")).unwrap();
    symlink(
        external.path().join("result.safetensors"),
        dir.path().join("result.safetensors"),
    )
    .unwrap();
    symlink(
        external.path().join("meta.json"),
        dir.path().join("meta.json"),
    )
    .unwrap();

    let mut output = DenseOutput::default();
    output.tensors.insert(
        "depth".into(),
        mlxcel_core::from_slice_f32(&[0.0, 1.0], &[1, 1, 2]),
    );
    write_dense_output(
        dir.path(),
        &output,
        &DenseOutputInfo {
            family: "stub",
            task: "depth",
            input_size: (2, 1),
            elapsed_ms: 0.0,
            is_video: true,
        },
    )
    .unwrap();

    assert!(dir.path().join("depth").is_dir());
    assert!(!dir.path().join("depth").is_symlink());
    assert!(dir.path().join("depth/000000.png").is_file());
    assert!(dir.path().join("result.safetensors").is_file());
    assert!(!dir.path().join("result.safetensors").is_symlink());
    assert!(dir.path().join("meta.json").is_file());
    assert!(!dir.path().join("meta.json").is_symlink());
    assert_eq!(
        std::fs::read_to_string(external.path().join("000000.png")).unwrap(),
        "external preview"
    );
    assert_eq!(
        std::fs::read_to_string(external.path().join("keep.txt")).unwrap(),
        "external sentinel"
    );
    assert_eq!(
        std::fs::read_to_string(external.path().join("result.safetensors")).unwrap(),
        "external tensors"
    );
    assert_eq!(
        std::fs::read_to_string(external.path().join("meta.json")).unwrap(),
        "external metadata"
    );
}

fn depth_info() -> DenseOutputInfo<'static> {
    DenseOutputInfo {
        family: "stub",
        task: "depth",
        input_size: (2, 1),
        elapsed_ms: 0.0,
        is_video: false,
    }
}

fn depth_output() -> DenseOutput {
    let mut output = DenseOutput::default();
    output.tensors.insert(
        "depth".into(),
        mlxcel_core::from_slice_f32(&[0.0, 1.0], &[1, 2]),
    );
    output
}

#[test]
fn a_run_without_attachments_leaves_input_png_and_camera_json_alone() {
    // `input.png` and `camera.json` are common names for a user's own files
    // (`--image out/input.png -o out`); only a family that writes them may
    // replace them.
    let dir = tempfile::TempDir::new().unwrap();
    std::fs::write(dir.path().join("input.png"), "user image").unwrap();
    std::fs::write(dir.path().join("camera.json"), "user camera").unwrap();

    let paths = write_dense_output(dir.path(), &depth_output(), &depth_info()).unwrap();

    assert!(dir.path().join("depth.png").is_file());
    assert!(
        !paths
            .iter()
            .any(|path| path.ends_with("input.png") || path.ends_with("camera.json"))
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("input.png")).unwrap(),
        "user image"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("camera.json")).unwrap(),
        "user camera"
    );
}

#[cfg(unix)]
#[test]
fn attachments_replace_their_own_names_without_following_symlinks() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::TempDir::new().unwrap();
    let external = tempfile::TempDir::new().unwrap();
    std::fs::write(external.path().join("image"), "external image").unwrap();
    std::fs::write(dir.path().join("camera.json"), "previous camera").unwrap();
    symlink(external.path().join("image"), dir.path().join("input.png")).unwrap();

    let mut output = depth_output();
    output.images.push((
        "input".into(),
        image::RgbImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6]).unwrap(),
    ));
    let camera = serde_json::json!({"yaw": 0.5, "fov": 40.0});
    output.documents.push(("camera".into(), camera.clone()));
    let paths = write_dense_output(dir.path(), &output, &depth_info()).unwrap();

    for name in ["input.png", "camera.json"] {
        let path = dir.path().join(name);
        assert!(paths.contains(&path), "{name} not reported");
        assert!(path.is_file() && !path.is_symlink(), "{name}");
    }
    let written = image::open(dir.path().join("input.png")).unwrap().to_rgb8();
    assert_eq!(written.as_raw(), &[1, 2, 3, 4, 5, 6]);
    let document: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("camera.json")).unwrap()).unwrap();
    assert_eq!(document, camera);
    assert_eq!(
        std::fs::read_to_string(external.path().join("image")).unwrap(),
        "external image"
    );
}

#[test]
fn attachments_reject_other_names_duplicates_and_empty_images() {
    let pixel = || image::RgbImage::from_raw(1, 1, vec![9, 9, 9]).unwrap();
    let cases: Vec<(&str, DenseOutput)> = vec![
        ("unsupported or duplicate image output name meta", {
            let mut output = depth_output();
            output.images.push(("meta".into(), pixel()));
            output
        }),
        ("unsupported or duplicate image output name input", {
            let mut output = depth_output();
            output.images.push(("input".into(), pixel()));
            output.images.push(("input".into(), pixel()));
            output
        }),
        ("image output input is empty", {
            let mut output = depth_output();
            output
                .images
                .push(("input".into(), image::RgbImage::new(0, 0)));
            output
        }),
        ("unsupported or duplicate JSON output name input", {
            let mut output = depth_output();
            output.documents.push(("input".into(), Value::Null));
            output
        }),
        ("unsupported or duplicate JSON output name camera", {
            let mut output = depth_output();
            output.documents.push(("camera".into(), Value::Null));
            output.documents.push(("camera".into(), Value::Null));
            output
        }),
    ];
    for (expected, output) in cases {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(dir.path().join("meta.json"), "previous").unwrap();
        let error = write_dense_output(dir.path(), &output, &depth_info())
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error}");
        // Rejected before any stale artifact is removed.
        assert_eq!(
            std::fs::read_to_string(dir.path().join("meta.json")).unwrap(),
            "previous"
        );
    }
}
