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

//! Resident IREE execution for the Qwen2-VL vision tower and patch merger.
//!
//! Only normalized patch extraction and grid metadata remain on the host. The
//! full 32-layer vision tower and merger execute in the selected IREE target;
//! this module never constructs or calls the MLX vision encoder.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};

use crate::aux_manifest::{AuxiliaryArtifactContract, qualify_auxiliary_artifact};
use crate::auxiliary::{
    AuxiliaryInput, AuxiliaryOutput, AuxiliaryTensorDType, AuxiliaryWeight, AuxiliaryWeightDType,
    AuxiliaryWeightStorage, IreeAuxiliaryModule,
};
use crate::emitter::{
    Precision, Qwen2VlConfig, Qwen2VlHostInputs, QwenVlVisionVariant, checkpoint_header,
    emit_qwen2_vl_with, prepare_qwen2_vl_host_inputs, resolve_precision_checked,
    vision_tensor_packing,
};
#[cfg(feature = "diagnostics")]
use crate::emitter::{Qwen25VlVisionDiagnosticLayout, emit_qwen2_5_vl_diagnostics};
use crate::iree::{
    cached_vmfb_path, compile_one_to, cuda_device_capability, encoder_flags, iree_compile_bin,
    target_flags,
};
use crate::iree_identity::{
    ProductionNumerics, compiler_version_output, observe_float_tensor, production_artifact_contract,
};
use crate::numeric_dtype_contract::NumericDType;
use crate::operator_numeric_contract::{
    AffineExecution, CheckpointSourceObserver, qwen2_vl_operators,
};
use crate::weights::{bf16_to_f32, dequantize_affine, f16_to_f32, f32_le_to_f32};

const ENTRY_NAME: &str = "qwen2_vl_vision.main";

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2VlVisionExecutionMetrics {
    pub patch_upload_bytes: usize,
    pub metadata_upload_bytes: usize,
    pub projected_transfer_bytes: usize,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2VlVisionProjection {
    pub values: Vec<f32>,
    pub shape: [usize; 2],
    pub merged_tokens_per_image: Vec<usize>,
    pub packed_cu_seqlens: Vec<usize>,
    pub metrics: Qwen2VlVisionExecutionMetrics,
}

#[cfg(feature = "diagnostics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen25VlDiagnosticMutation {
    None,
    Qwen2FullAttention,
    IdentityPermutation,
    ZeroVisionPositions,
}

#[cfg(feature = "diagnostics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen25VlAttentionMaskAudit {
    pub full_window_differences: usize,
    pub cross_media_full_bias_leaks: usize,
    pub active_padding_full_bias_leaks: usize,
    pub invalid_padded_full_bias_entries: usize,
}

#[cfg(feature = "diagnostics")]
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen25VlVisionDiagnostics {
    pub window_index: Vec<usize>,
    pub restore_indices: Vec<usize>,
    pub packed_cu_seqlens: Vec<usize>,
    pub window_cu_seqlens: Vec<usize>,
    pub reordered_patch_embedding: Vec<f32>,
    pub window_layer_index: usize,
    pub post_window_layer: Vec<f32>,
    pub full_layer_indices: Vec<usize>,
    pub post_full_layers: Vec<Vec<f32>>,
    pub final_interval_layer_indices: Vec<usize>,
    pub post_final_interval_layers: Vec<Vec<f32>>,
    pub diagnostic_layer_indices: Vec<usize>,
    pub post_diagnostic_layers: Vec<Vec<f32>>,
    pub substage_probe_layer_index: usize,
    pub substage_probe_layer_input: Vec<f32>,
    pub substage_probe_layer_norm1: Vec<f32>,
    pub substage_probe_layer_query: Vec<f32>,
    pub substage_probe_layer_key: Vec<f32>,
    pub substage_probe_layer_value: Vec<f32>,
    pub substage_probe_layer_attention_context: Vec<f32>,
    pub substage_probe_layer_attention: Vec<f32>,
    pub substage_probe_layer_post_attention_residual: Vec<f32>,
    pub substage_probe_layer_norm2: Vec<f32>,
    pub substage_probe_layer_mlp_gate_projection: Vec<f32>,
    pub substage_probe_layer_mlp_gate_activation: Vec<f32>,
    pub substage_probe_layer_mlp_up_projection: Vec<f32>,
    pub substage_probe_layer_mlp_gated_product: Vec<f32>,
    pub substage_probe_layer_mlp_down_projection: Vec<f32>,
    pub merger_window_ordered: Vec<f32>,
    pub restored_projection: Vec<f32>,
    pub patch_bucket: usize,
    pub patch_tokens: usize,
    pub merged_tokens: usize,
    pub vision_hidden: usize,
    pub text_hidden: usize,
    pub attention_mask_audit: Qwen25VlAttentionMaskAudit,
}

struct ActiveModule {
    patch_bucket: usize,
    module: IreeAuxiliaryModule,
}

#[cfg(feature = "diagnostics")]
struct ActiveDiagnosticModule {
    patch_bucket: usize,
    module: IreeAuxiliaryModule,
    layout: Qwen25VlVisionDiagnosticLayout,
}

#[cfg(feature = "diagnostics")]
#[derive(Debug, Clone, PartialEq, Eq)]
struct Qwen25VlDiagnosticOutputSpec {
    label: String,
    shape: Vec<usize>,
}

#[cfg(feature = "diagnostics")]
fn qwen25_diagnostic_output_specs(
    config: &Qwen2VlConfig,
    layout: &Qwen25VlVisionDiagnosticLayout,
    patch_bucket: usize,
) -> Vec<Qwen25VlDiagnosticOutputSpec> {
    let state_shape = || vec![patch_bucket, config.hidden];
    let state = |label: String| Qwen25VlDiagnosticOutputSpec {
        label,
        shape: state_shape(),
    };
    let intermediate = |label: String| Qwen25VlDiagnosticOutputSpec {
        label,
        shape: vec![patch_bucket, config.intermediate],
    };
    let mut specs = vec![
        state("reordered_patch_embedding".to_string()),
        state(format!("post_window_layer.{}", layout.window_layer_index)),
    ];
    specs.extend(
        layout
            .full_layer_indices
            .iter()
            .map(|layer| state(format!("post_full_layer.{layer}"))),
    );
    specs.extend(
        layout
            .final_interval_layer_indices
            .iter()
            .map(|layer| state(format!("post_final_interval_layer.{layer}"))),
    );
    specs.extend(
        layout
            .diagnostic_layer_indices
            .iter()
            .map(|layer| state(format!("post_diagnostic_layer.{layer}"))),
    );
    let probe = layout.substage_probe_layer_index;
    specs.extend([
        state(format!("substage_probe_layer.{probe}.input")),
        state(format!("substage_probe_layer.{probe}.norm1")),
        Qwen25VlDiagnosticOutputSpec {
            label: format!("substage_probe_layer.{probe}.query"),
            shape: vec![patch_bucket, config.heads, config.hidden / config.heads],
        },
        Qwen25VlDiagnosticOutputSpec {
            label: format!("substage_probe_layer.{probe}.key"),
            shape: vec![patch_bucket, config.heads, config.hidden / config.heads],
        },
        Qwen25VlDiagnosticOutputSpec {
            label: format!("substage_probe_layer.{probe}.value"),
            shape: vec![patch_bucket, config.heads, config.hidden / config.heads],
        },
        state(format!("substage_probe_layer.{probe}.attention_context")),
        state(format!("substage_probe_layer.{probe}.attention")),
        state(format!(
            "substage_probe_layer.{probe}.post_attention_residual"
        )),
        state(format!("substage_probe_layer.{probe}.norm2")),
        intermediate(format!("substage_probe_layer.{probe}.mlp_gate_projection")),
        intermediate(format!("substage_probe_layer.{probe}.mlp_gate_activation")),
        intermediate(format!("substage_probe_layer.{probe}.mlp_up_projection")),
        intermediate(format!("substage_probe_layer.{probe}.mlp_gated_product")),
        state(format!("substage_probe_layer.{probe}.mlp_down_projection")),
    ]);
    specs.push(Qwen25VlDiagnosticOutputSpec {
        label: "merger_window_ordered".to_string(),
        shape: vec![
            patch_bucket / (config.spatial_merge_size * config.spatial_merge_size),
            config.text_hidden,
        ],
    });
    specs
}

pub struct IreeQwen2VlProjector {
    model_dir: PathBuf,
    device: String,
    config: Qwen2VlConfig,
    processor_identity: String,
    active: Option<ActiveModule>,
}

#[cfg(feature = "diagnostics")]
pub struct IreeQwen25VlDiagnosticProjector {
    model_dir: PathBuf,
    device: String,
    config: Qwen2VlConfig,
    processor_identity: String,
    active: Option<ActiveDiagnosticModule>,
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write;
        write!(output, "{byte:02x}").expect("writing to String cannot fail");
    }
    output
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    hex_bytes(&Sha256::digest(bytes))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(hex_bytes(&digest.finalize()))
}

pub(crate) fn compiler_generation_identity<S: AsRef<str> + std::fmt::Debug>(
    compiler: &Path,
    flags: &[S],
    mlir: &str,
) -> Result<String, String> {
    let version = compiler_version_output(compiler)?;
    Ok(format!(
        "compiler={};compiler_sha256={};version={};flags={flags:?};mlir_sha256={}",
        compiler.display(),
        sha256_file(compiler)?,
        version.as_str(),
        sha256_hex(mlir.as_bytes())
    ))
}

fn processor_identity(model_dir: &Path, config: &Qwen2VlConfig) -> Result<String, String> {
    let path = model_dir.join("preprocessor_config.json");
    let bytes = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    let object = value
        .as_object()
        .ok_or_else(|| format!("{} must contain an object", path.display()))?;
    for field in ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"] {
        let enabled = object.get(field).and_then(serde_json::Value::as_bool);
        match (&config.variant, enabled) {
            (QwenVlVisionVariant::Qwen2, Some(true))
            | (QwenVlVisionVariant::Qwen25 { .. }, None | Some(true)) => {}
            _ => {
                return Err(format!(
                    "preprocessor_config.json {field}=true is required by Qwen-VL IREE vision"
                ));
            }
        }
    }
    let positive = |field: &str| -> Result<usize, String> {
        object
            .get(field)
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .filter(|&value| value > 0)
            .ok_or_else(|| format!("preprocessor_config.json {field} must be a positive integer"))
    };
    for (field, expected) in [
        ("patch_size", config.patch_size),
        ("temporal_patch_size", config.temporal_patch_size),
        ("merge_size", config.spatial_merge_size),
    ] {
        let actual = positive(field)?;
        if actual != expected {
            return Err(format!(
                "preprocessor_config.json {field}={actual} disagrees with config value {expected}"
            ));
        }
    }
    if object
        .get("image_processor_type")
        .and_then(serde_json::Value::as_str)
        != Some("Qwen2VLImageProcessor")
    {
        return Err(
            "Qwen2-VL IREE vision requires image_processor_type=Qwen2VLImageProcessor".to_string(),
        );
    }
    if matches!(&config.variant, QwenVlVisionVariant::Qwen25 { .. })
        && object
            .get("processor_class")
            .and_then(serde_json::Value::as_str)
            != Some("Qwen2_5_VLProcessor")
    {
        return Err(
            "Qwen2.5-VL IREE vision requires processor_class=Qwen2_5_VLProcessor".to_string(),
        );
    }
    Ok(format!(
        "qwen-vl-processor-v2:sha256={}:patch={}:temporal={}:merge={}",
        sha256_hex(&bytes),
        config.patch_size,
        config.temporal_patch_size,
        config.spatial_merge_size
    ))
}

pub(crate) fn model_shards(model_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut shards = std::fs::read_dir(model_dir)
        .map_err(|error| format!("read {}: {error}", model_dir.display()))?
        .map(|entry| {
            entry
                .map(|entry| entry.path())
                .map_err(|error| format!("read {} entry: {error}", model_dir.display()))
        })
        .collect::<Result<Vec<_>, String>>()?;
    shards.retain(|path| {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".safetensors"))
    });
    shards.sort();
    if shards.is_empty() {
        return Err(format!(
            "no safetensors checkpoint shards found in {}",
            model_dir.display()
        ));
    }
    Ok(shards)
}

fn tensor_locations(model_dir: &Path) -> Result<BTreeMap<String, PathBuf>, String> {
    let mut locations = BTreeMap::new();
    for shard in model_shards(model_dir)? {
        let file =
            File::open(&shard).map_err(|error| format!("open {}: {error}", shard.display()))?;
        // Safety: the map is read-only and lives through the header scan.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|error| format!("mmap {}: {error}", shard.display()))?;
        let tensors = SafeTensors::deserialize(&mmap)
            .map_err(|error| format!("parse {}: {error}", shard.display()))?;
        for name in tensors
            .names()
            .into_iter()
            .filter(|name| name.starts_with("vision_tower."))
        {
            if let Some(previous) = locations.insert(name.to_string(), shard.clone()) {
                return Err(format!(
                    "Qwen2-VL vision tensor {name:?} is duplicated in {} and {}",
                    previous.display(),
                    shard.display()
                ));
            }
        }
    }
    Ok(locations)
}

pub(crate) fn native_f32_bytes(values: Vec<f32>) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * std::mem::size_of::<f32>());
    for value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    bytes
}

pub(crate) fn validate_finite(label: &str, values: &[f32]) -> Result<(), String> {
    if let Some((index, value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!(
            "{label} contains non-finite value {value} at flat index {index}"
        ));
    }
    Ok(())
}

fn transpose_patch_t_h_w_c_to_t_c_h_w(values: Vec<f32>, config: &Qwen2VlConfig) -> Vec<f32> {
    let out = config.hidden;
    let temporal = config.temporal_patch_size;
    let height = config.patch_size;
    let width = config.patch_size;
    let channels = config.channels;
    let mut transposed = vec![0.0; values.len()];
    for output in 0..out {
        for t in 0..temporal {
            for channel in 0..channels {
                for y in 0..height {
                    for x in 0..width {
                        let source = ((((output * temporal + t) * height + y) * width + x)
                            * channels)
                            + channel;
                        let target =
                            ((((output * temporal + t) * channels + channel) * height + y) * width)
                                + x;
                        transposed[target] = values[source];
                    }
                }
            }
        }
    }
    transposed
}

pub(crate) fn decode_direct_f32(
    label: &str,
    dtype: Dtype,
    data: &[u8],
    expected_shape: &[usize],
    source_shape: &[usize],
) -> Result<Vec<f32>, String> {
    if source_shape != expected_shape {
        return Err(format!(
            "{label} has shape {source_shape:?}, expected {expected_shape:?}"
        ));
    }
    let values = match dtype {
        Dtype::BF16 => bf16_to_f32(data),
        Dtype::F16 => f16_to_f32(data),
        Dtype::F32 => f32_le_to_f32(data),
        other => {
            return Err(format!(
                "{label} has unsupported dtype {other:?}; expected BF16, F16, F32, or an affine U32 projection"
            ));
        }
    };
    validate_finite(label, &values)?;
    Ok(values)
}

fn quant_sibling(name: &str, suffix: &str) -> Result<String, String> {
    let stem = name
        .strip_suffix(".weight")
        .ok_or_else(|| format!("quantized Qwen2-VL tensor {name} must end in .weight"))?;
    Ok(format!("{stem}.{suffix}"))
}

pub(crate) fn load_weights(
    model_dir: &Path,
    config: &Qwen2VlConfig,
    observer: &mut CheckpointSourceObserver,
) -> Result<(Vec<AuxiliaryWeight>, String), String> {
    let specs = config.weight_specs();
    let locations = tensor_locations(model_dir)?;
    let header = checkpoint_header(model_shards(model_dir)?)?;
    let required = specs
        .iter()
        .map(|spec| spec.name.as_str())
        .collect::<BTreeSet<_>>();
    let missing = required
        .iter()
        .filter(|name| !locations.contains_key(**name))
        .copied()
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(format!(
            "checkpoint is missing {} Qwen2-VL vision tensor(s): {}",
            missing.len(),
            missing
                .iter()
                .take(8)
                .copied()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let mut by_shard = BTreeMap::<&Path, Vec<usize>>::new();
    for (index, spec) in specs.iter().enumerate() {
        by_shard
            .entry(
                locations
                    .get(&spec.name)
                    .expect("missing specs rejected")
                    .as_path(),
            )
            .or_default()
            .push(index);
    }
    let mut loaded = (0..specs.len())
        .map(|_| None)
        .collect::<Vec<Option<AuxiliaryWeight>>>();
    let mut source_schema = vec![String::new(); specs.len()];
    for (shard, indices) in by_shard {
        let file =
            File::open(shard).map_err(|error| format!("open {}: {error}", shard.display()))?;
        // Safety: the map is read-only and lives while selected tensors copy.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|error| format!("mmap {}: {error}", shard.display()))?;
        let tensors = SafeTensors::deserialize(&mmap)
            .map_err(|error| format!("parse {}: {error}", shard.display()))?;
        for index in indices {
            let spec = &specs[index];
            let tensor = tensors.tensor(&spec.name).map_err(|error| {
                format!(
                    "resolved Qwen2-VL tensor {} in {}: {error}",
                    spec.name,
                    shard.display()
                )
            })?;
            let source_dtype = tensor.dtype();
            let source_shape = tensor.shape().to_vec();
            observe_float_tensor(observer, source_dtype)?;
            let (values, transform) = if spec.name == "vision_tower.patch_embed.proj.weight" {
                let expected_source = [
                    config.hidden,
                    config.temporal_patch_size,
                    config.patch_size,
                    config.patch_size,
                    config.channels,
                ];
                if source_shape != expected_source {
                    return Err(format!(
                        "{} has source shape {source_shape:?}, expected Conv3d [out,t,h,w,c] {expected_source:?}",
                        spec.name
                    ));
                }
                let values = decode_direct_f32(
                    &spec.name,
                    source_dtype,
                    tensor.data(),
                    &expected_source,
                    &source_shape,
                )?;
                (
                    transpose_patch_t_h_w_c_to_t_c_h_w(values, config),
                    format!(
                        "conv3d-source={source_shape:?}:layout=O,T,H,W,C->O,T,C,H,W->O,{}",
                        spec.shape[1]
                    ),
                )
            } else if let Some(packing) = vision_tensor_packing(
                config.quantization.as_ref(),
                &header,
                &spec.name,
                &spec.shape,
            )? {
                let (bits, group_size) = (packing.bits, packing.group_size);
                // `vision_tensor_packing` checked the packed shape is this rank 2.
                let (out, in_packed) = (source_shape[0], source_shape[1]);
                let scales_name = quant_sibling(&spec.name, "scales")?;
                let biases_name = quant_sibling(&spec.name, "biases")?;
                for sibling in [&scales_name, &biases_name] {
                    if locations.get(sibling).map(PathBuf::as_path) != Some(shard) {
                        return Err(format!(
                            "quantized Qwen2-VL tensor {} and sibling {sibling} must share one immutable shard",
                            spec.name
                        ));
                    }
                }
                let scales = tensors
                    .tensor(&scales_name)
                    .map_err(|error| format!("load {scales_name}: {error}"))?;
                let biases = tensors
                    .tensor(&biases_name)
                    .map_err(|error| format!("load {biases_name}: {error}"))?;
                let scales_bf16 = match (scales.dtype(), biases.dtype()) {
                    (Dtype::F16, Dtype::F16) => false,
                    (Dtype::BF16, Dtype::BF16) => true,
                    (left, right) => {
                        return Err(format!(
                            "{} affine metadata dtypes {left:?}/{right:?} must be matching F16 or BF16",
                            spec.name
                        ));
                    }
                };
                observer
                    .observe_affine(
                        bits,
                        group_size,
                        if scales_bf16 {
                            NumericDType::Bf16
                        } else {
                            NumericDType::F16
                        },
                    )
                    .map_err(|error| format!("{}: {error}", spec.name))?;
                let values = dequantize_affine(
                    tensor.data(),
                    scales.data(),
                    biases.data(),
                    out,
                    in_packed,
                    bits,
                    group_size,
                    scales_bf16,
                )?;
                validate_finite(&format!("Qwen2-VL tensor {}", spec.name), &values)?;
                (
                    values,
                    format!(
                        "affine-source={source_dtype:?}:{source_shape:?};scales={:?}:{:?};biases={:?}:{:?};bits={bits};group={group_size}->f32",
                        scales.dtype(),
                        scales.shape(),
                        biases.dtype(),
                        biases.shape()
                    ),
                )
            } else {
                (
                    decode_direct_f32(
                        &spec.name,
                        source_dtype,
                        tensor.data(),
                        &spec.shape,
                        &source_shape,
                    )?,
                    "identity->f32".to_string(),
                )
            };
            let expected = spec.shape.iter().try_fold(1usize, |count, dimension| {
                count
                    .checked_mul(*dimension)
                    .ok_or_else(|| format!("{} logical element count overflowed", spec.name))
            })?;
            if values.len() != expected {
                return Err(format!(
                    "{} decoded {} values, expected {expected} for logical shape {:?}",
                    spec.name,
                    values.len(),
                    spec.shape
                ));
            }
            loaded[index] = Some(AuxiliaryWeight {
                name: spec.name.clone(),
                storage: AuxiliaryWeightStorage::Bytes(native_f32_bytes(values)),
                dtype: AuxiliaryWeightDType::Float32,
                shape: spec.shape.clone(),
            });
            source_schema[index] = format!(
                "{}:{source_dtype:?}:{source_shape:?}:{transform}",
                spec.name
            );
        }
    }
    Ok((
        loaded
            .into_iter()
            .map(|weight| weight.expect("all Qwen2-VL specs loaded"))
            .collect(),
        source_schema.join("\n"),
    ))
}

pub(crate) fn f32_as_bytes(values: &[f32]) -> &[u8] {
    // Safety: f32 has no invalid bit patterns and the view cannot outlive input.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

pub(crate) fn checked_f32_output(label: &str, bytes: Vec<u8>) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(std::mem::size_of::<f32>()) {
        return Err(format!(
            "{label} returned {} bytes, not a whole number of f32 values",
            bytes.len()
        ));
    }
    let values = bytes
        .chunks_exact(std::mem::size_of::<f32>())
        .map(|chunk| f32::from_ne_bytes(chunk.try_into().expect("four-byte f32 chunk")))
        .collect::<Vec<_>>();
    validate_finite(label, &values)?;
    Ok(values)
}

#[cfg(feature = "diagnostics")]
fn audit_attention_masks(
    patch_bucket: usize,
    actual_patches: usize,
    packed_cu_seqlens: &[usize],
    full_bias: &[f32],
    window_bias: &[f32],
) -> Qwen25VlAttentionMaskAudit {
    let media_for = |index: usize| {
        packed_cu_seqlens
            .windows(2)
            .position(|range| range[0] <= index && index < range[1])
    };
    let mut audit = Qwen25VlAttentionMaskAudit {
        full_window_differences: 0,
        cross_media_full_bias_leaks: 0,
        active_padding_full_bias_leaks: 0,
        invalid_padded_full_bias_entries: 0,
    };
    for row in 0..patch_bucket {
        for column in 0..patch_bucket {
            let index = row * patch_bucket + column;
            if full_bias[index] != window_bias[index] {
                audit.full_window_differences += 1;
            }
            let finite = full_bias[index].is_finite();
            match (row < actual_patches, column < actual_patches) {
                (true, true) => {
                    if media_for(row) != media_for(column) && finite {
                        audit.cross_media_full_bias_leaks += 1;
                    }
                }
                (true, false) | (false, true) => {
                    if finite {
                        audit.active_padding_full_bias_leaks += 1;
                    }
                }
                (false, false) => {
                    if finite != (row == column) {
                        audit.invalid_padded_full_bias_entries += 1;
                    }
                }
            }
        }
    }
    audit
}

/// Keep the emitter's precision with its MLIR. Production and diagnostics
/// differ in outputs and cache identity, not in how they select a GPU (#4441).
struct VisionGraph<'a> {
    config: &'a Qwen2VlConfig,
    patch_bucket: usize,
    precision: Precision,
    mlir: String,
    diagnostics: bool,
}

impl<'a> VisionGraph<'a> {
    fn production(config: &'a Qwen2VlConfig, patch_bucket: usize, precision: Precision) -> Self {
        Self {
            config,
            patch_bucket,
            precision,
            mlir: emit_qwen2_vl_with(config, patch_bucket, precision),
            diagnostics: false,
        }
    }

    #[cfg(feature = "diagnostics")]
    fn diagnostics(
        config: &'a Qwen2VlConfig,
        patch_bucket: usize,
        precision: Precision,
    ) -> Result<(Self, Qwen25VlVisionDiagnosticLayout), String> {
        let (mlir, layout) = emit_qwen2_5_vl_diagnostics(config, patch_bucket, precision)?;
        Ok((
            Self {
                config,
                patch_bucket,
                precision,
                mlir,
                diagnostics: true,
            },
            layout,
        ))
    }

    fn compile_and_load(
        &self,
        model_dir: &Path,
        device: &str,
        processor_identity: &str,
    ) -> Result<IreeAuxiliaryModule, String> {
        let compiler = iree_compile_bin()?;
        if !compiler.is_file() {
            return Err(format!("iree-compile not found at {}", compiler.display()));
        }
        let cache = crate::cache_dir::xla_cache_dir(crate::cache_dir::XlaCache::Qwen2Vl)?;
        let (vmfb, contract, weights) = self.compile_artifact(
            &compiler,
            &cache,
            device,
            processor_identity,
            cuda_device_capability,
            |observer| load_weights(model_dir, self.config, observer),
        )?;
        IreeAuxiliaryModule::load(device, &vmfb, &contract, weights)
    }

    fn compile_artifact(
        &self,
        compiler: &Path,
        cache: &Path,
        device: &str,
        processor_identity: &str,
        capability: impl FnOnce() -> Option<(u32, u32)>,
        load: impl FnOnce(
            &mut CheckpointSourceObserver,
        ) -> Result<(Vec<AuxiliaryWeight>, String), String>,
    ) -> Result<(PathBuf, AuxiliaryArtifactContract, Vec<AuxiliaryWeight>), String> {
        // Reject an invalid HIP target before decoding the checkpoint into f32.
        let mut flags = encoder_flags(device, target_flags(device)?, self.precision, capability);
        if device.trim().eq_ignore_ascii_case("hip") {
            // IREE 3.12's TileAndFuse matmul heuristic pads unaligned N=3420 to 3456,
            // falls back to mustBeAligned=false with a 256x256x64 tile (65536 B), and
            // then GPUReduceBankConflictsPass pads rows to 80 f16 elements (81920 B),
            // exceeding RDNA3/3.5's 64 KiB workgroup memory limit.
            flags.push("--iree-codegen-llvmgpu-use-tile-and-fuse-matmul=false".to_string());
        }

        let mut observer = CheckpointSourceObserver::default();
        let (weights, checkpoint_schema) = load(&mut observer)?;
        let qwen25 = matches!(self.config.variant, QwenVlVisionVariant::Qwen25 { .. });
        let numerics = ProductionNumerics {
            family: if qwen25 {
                "qwen2-5-vl-vision"
            } else {
                "qwen2-vl-vision"
            },
            operators: &qwen2_vl_operators(qwen25),
            precision: self.precision,
            weights: observer.resolve(AffineExecution::Host)?,
        };
        let (suffix, diagnostic_identity) = if self.diagnostics {
            ("-diagnostics", ";diagnostics=window-full-restoration")
        } else {
            ("", "")
        };
        let tag = format!("{}{suffix}-{}", numerics.family, self.patch_bucket);
        let contract = production_artifact_contract(
            ENTRY_NAME,
            format!(
                "{};{};precision={:?}{diagnostic_identity};checkpoint_schema_sha256={}",
                self.config.fingerprint(self.patch_bucket),
                processor_identity,
                self.precision,
                sha256_hex(checkpoint_schema.as_bytes())
            ),
            compiler_generation_identity(compiler, &flags, &self.mlir)?,
            compiler,
            device,
            &numerics,
        )?;
        let vmfb = cached_vmfb_path(compiler, &self.mlir, &flags, cache, &tag, 0);
        let vmfb = qualify_auxiliary_artifact(&vmfb, &contract, &weights, |temporary| {
            compile_one_to(compiler, &self.mlir, &flags, cache, &tag, 0, temporary)
        })?;
        Ok((vmfb, contract, weights))
    }
}

impl IreeQwen2VlProjector {
    pub fn load(model_dir: &Path, device: &str) -> Result<Self, String> {
        let config = Qwen2VlConfig::from_model_dir(model_dir)?;
        let processor_identity = processor_identity(model_dir, &config)?;
        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            device: device.to_string(),
            config,
            processor_identity,
            active: None,
        })
    }

    #[must_use]
    pub fn active_bucket(&self) -> Option<usize> {
        self.active.as_ref().map(|active| active.patch_bucket)
    }

    #[must_use]
    pub fn text_hidden(&self) -> usize {
        self.config.text_hidden
    }

    fn ensure_bucket(&mut self, patch_bucket: usize) -> Result<&mut IreeAuxiliaryModule, String> {
        if self.active.as_ref().map(|active| active.patch_bucket) != Some(patch_bucket) {
            let graph = VisionGraph::production(
                &self.config,
                patch_bucket,
                resolve_precision_checked(&self.device)?,
            );
            let module =
                graph.compile_and_load(&self.model_dir, &self.device, &self.processor_identity)?;
            self.active = Some(ActiveModule {
                patch_bucket,
                module,
            });
        }
        Ok(&mut self
            .active
            .as_mut()
            .expect("active module installed")
            .module)
    }

    pub fn project(
        &mut self,
        temporal_patch_rows: &[f32],
        grids: &[(i32, i32, i32)],
    ) -> Result<Qwen2VlVisionProjection, String> {
        let Qwen2VlHostInputs {
            plan,
            patches,
            vision_rope_freqs,
            packed_attention_bias,
            window_attention_bias,
        } = prepare_qwen2_vl_host_inputs(&self.config, grids, temporal_patch_rows)?;
        let patch_width = self.config.channels
            * self.config.temporal_patch_size
            * self.config.patch_size
            * self.config.patch_size;
        let frequency_width = self.config.hidden / self.config.heads / 2;
        let patch_shape = [plan.patch_bucket, patch_width];
        let frequency_shape = [plan.patch_bucket, frequency_width];
        let bias_shape = [plan.patch_bucket, plan.patch_bucket];
        let full_output_shape = [
            plan.patch_bucket / (self.config.spatial_merge_size * self.config.spatial_merge_size),
            self.config.text_hidden,
        ];
        let mut output =
            vec![0u8; full_output_shape.iter().product::<usize>() * std::mem::size_of::<f32>()];
        let started = Instant::now();
        let mut inputs = vec![
            AuxiliaryInput {
                bytes: f32_as_bytes(&patches),
                dtype: AuxiliaryTensorDType::Float32,
                shape: &patch_shape,
            },
            AuxiliaryInput {
                bytes: f32_as_bytes(&vision_rope_freqs),
                dtype: AuxiliaryTensorDType::Float32,
                shape: &frequency_shape,
            },
            AuxiliaryInput {
                bytes: f32_as_bytes(&packed_attention_bias),
                dtype: AuxiliaryTensorDType::Float32,
                shape: &bias_shape,
            },
        ];
        if let Some(window_attention_bias) = &window_attention_bias {
            inputs.push(AuxiliaryInput {
                bytes: f32_as_bytes(window_attention_bias),
                dtype: AuxiliaryTensorDType::Float32,
                shape: &bias_shape,
            });
        }
        self.ensure_bucket(plan.patch_bucket)?.invoke(
            &inputs,
            &mut [AuxiliaryOutput {
                bytes: &mut output,
                dtype: AuxiliaryTensorDType::Float32,
                shape: &full_output_shape,
            }],
        )?;
        let elapsed_seconds = started.elapsed().as_secs_f64();
        let all_values = checked_f32_output("Qwen2-VL IREE projected output", output)?;
        let actual_tokens = plan.merged_tokens_per_image.iter().sum::<usize>();
        let actual_values = actual_tokens
            .checked_mul(self.config.text_hidden)
            .ok_or_else(|| "Qwen2-VL projected output size overflowed".to_string())?;
        let window_ordered = all_values
            .get(..actual_values)
            .ok_or_else(|| "Qwen2-VL IREE output is shorter than the actual grid".to_string())?
            .to_vec();
        let mut values = Vec::with_capacity(actual_values);
        for &window_position in &plan.restore_indices {
            let start = window_position
                .checked_mul(self.config.text_hidden)
                .ok_or_else(|| "Qwen-VL restoration offset overflowed".to_string())?;
            values.extend_from_slice(
                window_ordered
                    .get(start..start + self.config.text_hidden)
                    .ok_or_else(|| "Qwen-VL restoration index is out of range".to_string())?,
            );
        }
        Ok(Qwen2VlVisionProjection {
            values,
            shape: [actual_tokens, self.config.text_hidden],
            merged_tokens_per_image: plan.merged_tokens_per_image,
            packed_cu_seqlens: plan.packed_cu_seqlens,
            metrics: Qwen2VlVisionExecutionMetrics {
                patch_upload_bytes: std::mem::size_of_val(patches.as_slice()),
                metadata_upload_bytes: std::mem::size_of_val(vision_rope_freqs.as_slice())
                    + std::mem::size_of_val(packed_attention_bias.as_slice())
                    + window_attention_bias
                        .as_ref()
                        .map_or(0, |bias| std::mem::size_of_val(bias.as_slice())),
                projected_transfer_bytes: std::mem::size_of_val(all_values.as_slice()),
                elapsed_seconds,
            },
        })
    }
}

#[cfg(feature = "diagnostics")]
fn restore_grouped_rows(
    values: &[f32],
    row_width: usize,
    merge_unit: usize,
    patch_bucket: usize,
    actual_patches: usize,
    restore_indices: &[usize],
) -> Result<Vec<f32>, String> {
    let expected = patch_bucket
        .checked_mul(row_width)
        .ok_or_else(|| "Qwen2.5-VL diagnostic row count overflowed".to_string())?;
    if values.len() != expected || actual_patches != restore_indices.len() * merge_unit {
        return Err("Qwen2.5-VL diagnostic permutation dimensions are inconsistent".to_string());
    }
    let mut restored = vec![0.0; expected];
    for (original_group, &window_group) in restore_indices.iter().enumerate() {
        let source = window_group
            .checked_mul(merge_unit)
            .and_then(|row| row.checked_mul(row_width))
            .ok_or_else(|| "Qwen2.5-VL diagnostic source offset overflowed".to_string())?;
        let destination = original_group
            .checked_mul(merge_unit)
            .and_then(|row| row.checked_mul(row_width))
            .ok_or_else(|| "Qwen2.5-VL diagnostic destination offset overflowed".to_string())?;
        let count = merge_unit
            .checked_mul(row_width)
            .ok_or_else(|| "Qwen2.5-VL diagnostic group width overflowed".to_string())?;
        let source_rows = values
            .get(source..source + count)
            .ok_or_else(|| "Qwen2.5-VL diagnostic source group is out of range".to_string())?;
        restored[destination..destination + count].copy_from_slice(source_rows);
    }
    Ok(restored)
}

#[cfg(feature = "diagnostics")]
impl IreeQwen25VlDiagnosticProjector {
    pub fn load(model_dir: &Path, device: &str) -> Result<Self, String> {
        let config = Qwen2VlConfig::from_model_dir(model_dir)?;
        if !matches!(&config.variant, QwenVlVisionVariant::Qwen25 { .. }) {
            return Err("Qwen2.5-VL vision diagnostics require model_type=qwen2_5_vl".to_string());
        }
        let processor_identity = processor_identity(model_dir, &config)?;
        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            device: device.to_string(),
            config,
            processor_identity,
            active: None,
        })
    }

    fn ensure_bucket(
        &mut self,
        patch_bucket: usize,
    ) -> Result<&mut ActiveDiagnosticModule, String> {
        if self.active.as_ref().map(|active| active.patch_bucket) != Some(patch_bucket) {
            let (graph, layout) = VisionGraph::diagnostics(
                &self.config,
                patch_bucket,
                resolve_precision_checked(&self.device)?,
            )?;
            let module =
                graph.compile_and_load(&self.model_dir, &self.device, &self.processor_identity)?;
            self.active = Some(ActiveDiagnosticModule {
                patch_bucket,
                module,
                layout,
            });
        }
        self.active
            .as_mut()
            .ok_or_else(|| "Qwen2.5-VL diagnostic module was not installed".to_string())
    }

    pub fn capture(
        &mut self,
        temporal_patch_rows: &[f32],
        grids: &[(i32, i32, i32)],
        mutation: Qwen25VlDiagnosticMutation,
    ) -> Result<Qwen25VlVisionDiagnostics, String> {
        let Qwen2VlHostInputs {
            plan,
            mut patches,
            mut vision_rope_freqs,
            packed_attention_bias,
            mut window_attention_bias,
        } = prepare_qwen2_vl_host_inputs(&self.config, grids, temporal_patch_rows)?;
        let merge_unit = self.config.spatial_merge_size * self.config.spatial_merge_size;
        let patch_width = self.config.channels
            * self.config.temporal_patch_size
            * self.config.patch_size
            * self.config.patch_size;
        let frequency_width = self.config.hidden / self.config.heads / 2;
        let attention_mask_audit = audit_attention_masks(
            plan.patch_bucket,
            plan.actual_patches,
            &plan.packed_cu_seqlens,
            &packed_attention_bias,
            window_attention_bias.as_deref().ok_or_else(|| {
                "Qwen2.5-VL diagnostics require a window-attention bias".to_string()
            })?,
        );
        match mutation {
            Qwen25VlDiagnosticMutation::None => {}
            Qwen25VlDiagnosticMutation::Qwen2FullAttention => {
                window_attention_bias = Some(packed_attention_bias.clone());
            }
            Qwen25VlDiagnosticMutation::IdentityPermutation => {
                patches = restore_grouped_rows(
                    &patches,
                    patch_width,
                    merge_unit,
                    plan.patch_bucket,
                    plan.actual_patches,
                    &plan.restore_indices,
                )?;
                vision_rope_freqs = restore_grouped_rows(
                    &vision_rope_freqs,
                    frequency_width,
                    merge_unit,
                    plan.patch_bucket,
                    plan.actual_patches,
                    &plan.restore_indices,
                )?;
            }
            Qwen25VlDiagnosticMutation::ZeroVisionPositions => {
                vision_rope_freqs.fill(0.0);
            }
        }
        let window_attention_bias = window_attention_bias
            .ok_or_else(|| "Qwen2.5-VL diagnostics require a window-attention bias".to_string())?;
        let patch_shape = [plan.patch_bucket, patch_width];
        let frequency_shape = [plan.patch_bucket, frequency_width];
        let bias_shape = [plan.patch_bucket, plan.patch_bucket];
        let diagnostic_config = self.config.clone();
        let active = self.ensure_bucket(plan.patch_bucket)?;
        let layout = active.layout.clone();
        let full_layer_count = layout.full_layer_indices.len();
        let final_interval_layer_count = layout.final_interval_layer_indices.len();
        let diagnostic_layer_count = layout.diagnostic_layer_indices.len();
        let output_specs =
            qwen25_diagnostic_output_specs(&diagnostic_config, &layout, plan.patch_bucket);
        let merger_output_index = output_specs.len() - 1;
        let mut output_buffers = output_specs
            .iter()
            .map(|spec| {
                vec![0u8; spec.shape.iter().product::<usize>() * std::mem::size_of::<f32>()]
            })
            .collect::<Vec<_>>();
        let inputs = [
            AuxiliaryInput {
                bytes: f32_as_bytes(&patches),
                dtype: AuxiliaryTensorDType::Float32,
                shape: &patch_shape,
            },
            AuxiliaryInput {
                bytes: f32_as_bytes(&vision_rope_freqs),
                dtype: AuxiliaryTensorDType::Float32,
                shape: &frequency_shape,
            },
            AuxiliaryInput {
                bytes: f32_as_bytes(&packed_attention_bias),
                dtype: AuxiliaryTensorDType::Float32,
                shape: &bias_shape,
            },
            AuxiliaryInput {
                bytes: f32_as_bytes(&window_attention_bias),
                dtype: AuxiliaryTensorDType::Float32,
                shape: &bias_shape,
            },
        ];
        let mut outputs = output_buffers
            .iter_mut()
            .zip(&output_specs)
            .map(|(bytes, spec)| AuxiliaryOutput {
                bytes,
                dtype: AuxiliaryTensorDType::Float32,
                shape: &spec.shape,
            })
            .collect::<Vec<_>>();
        active.module.invoke(&inputs, &mut outputs)?;
        let mut decoded = output_buffers
            .into_iter()
            .zip(&output_specs)
            .map(|(bytes, spec)| {
                checked_f32_output(
                    &format!("Qwen2.5-VL diagnostic output {}", spec.label),
                    bytes,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        // The public diagnostics API intentionally owns flat comparison
        // vectors, but the IREE descriptors above retain the emitted rank-3
        // [patch, head, head_dim] axes for Q/K/V and the wider MLP
        // intermediate axis until after validated device transfer.
        for (output, spec) in decoded
            .iter_mut()
            .zip(&output_specs)
            .take(merger_output_index)
        {
            let actual_values = spec
                .shape
                .iter()
                .skip(1)
                .try_fold(plan.actual_patches, |values, dimension| {
                    values.checked_mul(*dimension)
                });
            output.truncate(actual_values.ok_or_else(|| {
                format!(
                    "Qwen2.5-VL diagnostic output {} size overflowed",
                    spec.label
                )
            })?);
        }
        let all_projected = decoded
            .pop()
            .ok_or_else(|| "Qwen2.5-VL diagnostic merger output is missing".to_string())?;
        let actual_tokens = plan.merged_tokens_per_image.iter().sum::<usize>();
        let actual_projected_values = actual_tokens
            .checked_mul(self.config.text_hidden)
            .ok_or_else(|| "Qwen2.5-VL diagnostic merger size overflowed".to_string())?;
        let merger_window_ordered = all_projected
            .get(..actual_projected_values)
            .ok_or_else(|| "Qwen2.5-VL diagnostic merger output is truncated".to_string())?
            .to_vec();
        let mut restored_projection = Vec::with_capacity(actual_projected_values);
        for &window_position in &plan.restore_indices {
            let start = window_position
                .checked_mul(self.config.text_hidden)
                .ok_or_else(|| "Qwen2.5-VL diagnostic restore offset overflowed".to_string())?;
            restored_projection.extend_from_slice(
                merger_window_ordered
                    .get(start..start + self.config.text_hidden)
                    .ok_or_else(|| {
                        "Qwen2.5-VL diagnostic restore index is out of range".to_string()
                    })?,
            );
        }
        let reordered_patch_embedding = decoded.remove(0);
        let post_window_layer = decoded.remove(0);
        let post_full_layers = decoded.drain(..full_layer_count).collect::<Vec<_>>();
        let post_final_interval_layers = decoded
            .drain(..final_interval_layer_count)
            .collect::<Vec<_>>();
        let post_diagnostic_layers = decoded.drain(..diagnostic_layer_count).collect::<Vec<_>>();
        let mut substage_probe_layer_substages = decoded.into_iter();
        let substage_probe_layer_input = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer input output");
        let substage_probe_layer_norm1 = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer norm1 output");
        let substage_probe_layer_query = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer query output");
        let substage_probe_layer_key = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer key output");
        let substage_probe_layer_value = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer value output");
        let substage_probe_layer_attention_context = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer attention context output");
        let substage_probe_layer_attention = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer attention output");
        let substage_probe_layer_post_attention_residual = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer residual output");
        let substage_probe_layer_norm2 = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer norm2 output");
        let substage_probe_layer_mlp_gate_projection = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer MLP gate projection output");
        let substage_probe_layer_mlp_gate_activation = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer MLP gate activation output");
        let substage_probe_layer_mlp_up_projection = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer MLP up projection output");
        let substage_probe_layer_mlp_gated_product = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer MLP gated product output");
        let substage_probe_layer_mlp_down_projection = substage_probe_layer_substages
            .next()
            .expect("diagnostic substage probe layer MLP down projection output");
        debug_assert!(substage_probe_layer_substages.next().is_none());
        Ok(Qwen25VlVisionDiagnostics {
            window_index: plan.window_index,
            restore_indices: plan.restore_indices,
            packed_cu_seqlens: plan.packed_cu_seqlens,
            window_cu_seqlens: plan
                .window_cu_seqlens
                .ok_or_else(|| "Qwen2.5-VL diagnostic window lengths are missing".to_string())?,
            reordered_patch_embedding,
            window_layer_index: layout.window_layer_index,
            post_window_layer,
            full_layer_indices: layout.full_layer_indices,
            post_full_layers,
            final_interval_layer_indices: layout.final_interval_layer_indices,
            post_final_interval_layers,
            diagnostic_layer_indices: layout.diagnostic_layer_indices,
            post_diagnostic_layers,
            substage_probe_layer_index: layout.substage_probe_layer_index,
            substage_probe_layer_input,
            substage_probe_layer_norm1,
            substage_probe_layer_query,
            substage_probe_layer_key,
            substage_probe_layer_value,
            substage_probe_layer_attention_context,
            substage_probe_layer_attention,
            substage_probe_layer_post_attention_residual,
            substage_probe_layer_norm2,
            substage_probe_layer_mlp_gate_projection,
            substage_probe_layer_mlp_gate_activation,
            substage_probe_layer_mlp_up_projection,
            substage_probe_layer_mlp_gated_product,
            substage_probe_layer_mlp_down_projection,
            merger_window_ordered,
            restored_projection,
            patch_bucket: plan.patch_bucket,
            patch_tokens: plan.actual_patches,
            merged_tokens: actual_tokens,
            vision_hidden: self.config.hidden,
            text_hidden: self.config.text_hidden,
            attention_mask_audit,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(unix)]
    fn cuda_vision_compiler_cache_and_contract_agree_on_the_target() {
        use std::os::unix::fs::PermissionsExt;

        use crate::aux_manifest::{schema_scoped_vmfb_path, verify_auxiliary_manifest};
        use crate::operator_numeric_contract::CheckpointDType;

        let scratch = tempfile::tempdir().unwrap();
        let cache = scratch.path();
        let compiler = cache.join("iree-compile");
        // Record the compiler's actual argv as the VMFB. No GPU or IREE tools needed.
        std::fs::write(
            &compiler,
            r#"#!/bin/sh
if [ "$1" = --version ]; then echo synthetic; exit 0; fi
for output in "$@"; do :; done
printf '%s\n' "$@" > "$output"
"#,
        )
        .unwrap();
        std::fs::set_permissions(&compiler, std::fs::Permissions::from_mode(0o700)).unwrap();
        let qwen2 = tiny_config();
        let qwen25 = Qwen2VlConfig {
            variant: QwenVlVisionVariant::Qwen25 {
                window_size: 8,
                full_attention_blocks: vec![1],
            },
            depth: 2,
            ..tiny_config()
        };
        let compile = |graph: &VisionGraph<'_>,
                       tag: &str,
                       capability: fn() -> Option<(u32, u32)>,
                       flags: &[&str]| {
            let (vmfb, contract, weights) = graph
                .compile_artifact(
                    &compiler,
                    cache,
                    "cuda",
                    "synthetic",
                    capability,
                    |observer| {
                        observer.observe_float(CheckpointDType::F32)?;
                        let weight = AuxiliaryWeight {
                            name: "weight".into(),
                            storage: AuxiliaryWeightStorage::Float32(vec![1.0]),
                            dtype: AuxiliaryWeightDType::Float32,
                            shape: vec![1],
                        };
                        Ok((vec![weight], "weight:F32".into()))
                    },
                )
                .unwrap();
            let args = std::fs::read_to_string(&vmfb).unwrap();
            let mut args = args.lines();
            assert_eq!(args.next(), Some("--iree-input-type=stablehlo"));
            let actual: Vec<_> = args.take_while(|arg| arg.starts_with("--")).collect();
            assert_eq!(actual, flags);
            let key = cached_vmfb_path(&compiler, &graph.mlir, flags, cache, tag, 0);
            assert_eq!(vmfb, schema_scoped_vmfb_path(&key, &contract));
            let expected = format!("flags={flags:?};");
            assert!(contract.generation_identity.contains(&expected));
            verify_auxiliary_manifest(&vmfb, &contract, &weights).unwrap();
            vmfb
        };
        let cuda = "--iree-hal-target-device=cuda";
        let check_narrow = |graph: VisionGraph<'_>, tag: &str| {
            let fallback = compile(&graph, tag, || None, &[cuda]);
            let gb10 = compile(
                &graph,
                tag,
                || Some((12, 1)),
                &[cuda, "--iree-cuda-target=sm_121"],
            );
            assert_ne!(fallback, gb10);
        };
        check_narrow(
            VisionGraph::production(&qwen2, 16, Precision::F16),
            "qwen2-vl-vision-16",
        );
        check_narrow(
            VisionGraph::production(&qwen25, 16, Precision::Bf16),
            "qwen2-5-vl-vision-16",
        );
        #[cfg(feature = "diagnostics")]
        check_narrow(
            VisionGraph::diagnostics(&qwen25, 16, Precision::F16)
                .unwrap()
                .0,
            "qwen2-5-vl-vision-diagnostics-16",
        );
        compile(
            &VisionGraph::production(&qwen2, 16, Precision::F32),
            "qwen2-vl-vision-16",
            || panic!("unexpected CUDA probe for f32"),
            &[cuda],
        );
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn attention_mask_audit_pins_media_and_padding_isolation() {
        let bucket = 8;
        let actual = 4;
        let boundaries = [0, 2, 4];
        let mut full = vec![f32::NEG_INFINITY; bucket * bucket];
        for range in boundaries.windows(2) {
            for row in range[0]..range[1] {
                for column in range[0]..range[1] {
                    full[row * bucket + column] = 0.0;
                }
            }
        }
        for row in actual..bucket {
            full[row * bucket + row] = 0.0;
        }
        let mut window = full.clone();
        window[1] = f32::NEG_INFINITY;
        window[bucket] = f32::NEG_INFINITY;
        let audit = audit_attention_masks(bucket, actual, &boundaries, &full, &window);
        assert_eq!(audit.full_window_differences, 2);
        assert_eq!(audit.cross_media_full_bias_leaks, 0);
        assert_eq!(audit.active_padding_full_bias_leaks, 0);
        assert_eq!(audit.invalid_padded_full_bias_entries, 0);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn qwen25_actual_output_descriptors_pin_semantics_order_and_rank() {
        let config = Qwen2VlConfig::from_json_str(
            r#"{
                "model_type":"qwen2_5_vl",
                "hidden_size":1536,
                "vision_config":{
                    "depth":32,
                    "hidden_act":"silu",
                    "hidden_size":1280,
                    "intermediate_size":3420,
                    "out_hidden_size":1536,
                    "num_heads":16,
                    "in_chans":3,
                    "patch_size":14,
                    "spatial_merge_size":2,
                    "temporal_patch_size":2,
                    "window_size":112,
                    "fullatt_block_indexes":[7,15,23,31]
                }
            }"#,
        )
        .unwrap();
        let (_, layout) = emit_qwen2_5_vl_diagnostics(
            &config,
            256,
            resolve_precision_checked("local-sync").unwrap(),
        )
        .unwrap();
        let specs = qwen25_diagnostic_output_specs(&config, &layout, 256);
        assert_eq!(
            specs
                .iter()
                .map(|spec| spec.label.as_str())
                .collect::<Vec<_>>(),
            vec![
                "reordered_patch_embedding",
                "post_window_layer.0",
                "post_full_layer.7",
                "post_full_layer.15",
                "post_full_layer.23",
                "post_full_layer.31",
                "post_final_interval_layer.24",
                "post_final_interval_layer.25",
                "post_final_interval_layer.26",
                "post_final_interval_layer.27",
                "post_final_interval_layer.28",
                "post_final_interval_layer.29",
                "post_final_interval_layer.30",
                "post_final_interval_layer.31",
                "post_diagnostic_layer.16",
                "post_diagnostic_layer.17",
                "substage_probe_layer.17.input",
                "substage_probe_layer.17.norm1",
                "substage_probe_layer.17.query",
                "substage_probe_layer.17.key",
                "substage_probe_layer.17.value",
                "substage_probe_layer.17.attention_context",
                "substage_probe_layer.17.attention",
                "substage_probe_layer.17.post_attention_residual",
                "substage_probe_layer.17.norm2",
                "substage_probe_layer.17.mlp_gate_projection",
                "substage_probe_layer.17.mlp_gate_activation",
                "substage_probe_layer.17.mlp_up_projection",
                "substage_probe_layer.17.mlp_gated_product",
                "substage_probe_layer.17.mlp_down_projection",
                "merger_window_ordered",
            ]
        );
        assert_eq!(
            specs
                .iter()
                .map(|spec| spec.shape.len())
                .collect::<Vec<_>>(),
            [vec![2; 18], vec![3; 3], vec![2; 10],].concat()
        );
        for spec in &specs[18..=20] {
            assert_eq!(spec.shape, vec![256, 16, 80]);
        }
        assert_eq!(specs[17].shape, vec![256, 1280]);
        assert_eq!(specs[21].shape, vec![256, 1280]);
        for spec in &specs[25..=28] {
            assert_eq!(spec.shape, vec![256, 3420]);
        }
        assert_eq!(specs[29].shape, vec![256, 1280]);
        assert_eq!(specs[30].shape, vec![64, 1536]);
    }

    fn tiny_config() -> Qwen2VlConfig {
        Qwen2VlConfig::from_json_str(
            r#"{
                "model_type":"qwen2_vl",
                "hidden_size":12,
                "vision_config":{
                    "depth":1,
                    "embed_dim":8,
                    "mlp_ratio":2,
                    "num_heads":2,
                    "in_chans":3,
                    "patch_size":2,
                    "spatial_merge_size":2,
                    "temporal_patch_size":2
                }
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn conv3d_layout_transform_matches_o_t_c_h_w_flattening() {
        let config = tiny_config();
        let source = (0..config.hidden
            * config.temporal_patch_size
            * config.patch_size
            * config.patch_size
            * config.channels)
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        let transformed = transpose_patch_t_h_w_c_to_t_c_h_w(source.clone(), &config);
        let source_index = |o: usize, t: usize, y: usize, x: usize, c: usize| {
            ((((o * 2 + t) * 2 + y) * 2 + x) * 3) + c
        };
        let target_index = |o: usize, t: usize, c: usize, y: usize, x: usize| {
            ((((o * 2 + t) * 3 + c) * 2 + y) * 2) + x
        };
        for o in 0..8 {
            for t in 0..2 {
                for c in 0..3 {
                    for y in 0..2 {
                        for x in 0..2 {
                            assert_eq!(
                                transformed[target_index(o, t, c, y, x)],
                                source[source_index(o, t, y, x, c)]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn output_decoder_rejects_non_finite_values() {
        let mut bytes = 1.0f32.to_ne_bytes().to_vec();
        bytes.extend_from_slice(&f32::NAN.to_ne_bytes());
        assert!(
            checked_f32_output("qwen vision", bytes)
                .unwrap_err()
                .contains("flat index 1")
        );
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn diagnostic_identity_mutation_restores_window_groups_to_original_order() {
        let window_ordered = [2.0, 0.0, 3.0, 1.0];
        let restored = restore_grouped_rows(&window_ordered, 1, 1, 4, 4, &[1, 3, 0, 2]).unwrap();
        assert_eq!(restored, vec![0.0, 1.0, 2.0, 3.0]);
    }
}
