// Copyright 2025-2026 Lablup Inc.
// Licensed under the Apache License, Version 2.0.

//! Sapiens2 checkpoint loading and layout guards.

use anyhow::{Context, Result, ensure};
use mlxcel_core::layers::{Linear, RMSNorm};
use mlxcel_core::weights::{WeightMap, load_weights_from_dir};
use mlxcel_core::{MlxArray, UniquePtr};

use super::config::Sapiens2Config;

pub fn load_sanitized_weights(
    path: &std::path::Path,
    config: &Sapiens2Config,
) -> Result<WeightMap> {
    let config_path = path.join("config.json");
    let raw_config: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&config_path)
            .with_context(|| format!("read {}", config_path.display()))?,
    )
    .with_context(|| format!("parse {}", config_path.display()))?;
    let mut weights = load_weights_from_dir(path).map_err(anyhow::Error::msg)?;
    prefix_bare_backbone(&mut weights);
    merge_qkv(&mut weights, config)?;
    if crate::models::bf16_to_f16_at_load(false, Some(&raw_config)) {
        let _ = crate::models::convert_bf16_weights(&mut weights);
    }
    normalize_floating_dtype(&mut weights)?;
    Ok(weights)
}

fn normalize_floating_dtype(weights: &mut WeightMap) -> Result<()> {
    let target = weights
        .iter()
        .find(|(key, _)| key.ends_with("attn.wqkv.weight"))
        .map(|(_, value)| mlxcel_core::array_dtype(value))
        .ok_or_else(|| anyhow::anyhow!("Sapiens2 checkpoint has no attention projection"))?;
    let floating = |dtype| {
        matches!(
            dtype,
            mlxcel_core::dtype::FLOAT16
                | mlxcel_core::dtype::BFLOAT16
                | mlxcel_core::dtype::FLOAT32
        )
    };
    ensure!(
        floating(target),
        "quantized Sapiens2 attention weights are not supported"
    );
    let keys: Vec<String> = weights
        .iter()
        .filter(|(_, value)| {
            let dtype = mlxcel_core::array_dtype(value);
            floating(dtype) && dtype != target
        })
        .map(|(key, _)| key.clone())
        .collect();
    for key in keys {
        let converted = mlxcel_core::astype(&weights[&key], target);
        mlxcel_core::eval(&converted);
        weights.insert(key, converted);
    }
    Ok(())
}

fn prefix_bare_backbone(weights: &mut WeightMap) {
    let bare: Vec<String> = weights
        .keys()
        .filter(|key| {
            key.starts_with("blocks.")
                || key.starts_with("patch_embed.")
                || key.starts_with("rope_embed.")
                || matches!(key.as_str(), "cls_token" | "storage_tokens" | "ln1.weight")
        })
        .cloned()
        .collect();
    for key in bare {
        if let Some(value) = weights.remove(&key) {
            weights.insert(format!("backbone.{key}"), value);
        }
    }
}

fn merge_qkv(weights: &mut WeightMap, config: &Sapiens2Config) -> Result<()> {
    for layer in 0..config.num_hidden_layers {
        let prefix = format!("backbone.blocks.{layer}.attn");
        for suffix in ["weight", "bias"] {
            let fused = format!("{prefix}.wqkv.{suffix}");
            if weights.contains_key(&fused) {
                continue;
            }
            let keys = ["q", "k", "v"].map(|name| format!("{prefix}.w{name}.{suffix}"));
            if !keys.iter().any(|key| weights.contains_key(key)) {
                continue;
            }
            ensure!(
                keys.iter().all(|key| weights.contains_key(key)),
                "incomplete Sapiens2 Q/K/V projection set at {prefix}.{suffix}"
            );
            let q = weights.remove(&keys[0]).expect("presence checked");
            let k = weights.remove(&keys[1]).expect("presence checked");
            let v = weights.remove(&keys[2]).expect("presence checked");
            let qk = mlxcel_core::concatenate(&q, &k, 0);
            weights.insert(fused, mlxcel_core::concatenate(&qk, &v, 0));
        }
    }
    Ok(())
}

pub fn array(weights: &WeightMap, key: &str) -> Result<UniquePtr<MlxArray>> {
    let value = weights
        .get(key)
        .with_context(|| format!("Sapiens2 weight not found: {key}"))?;
    Ok(mlxcel_core::copy(value))
}

pub fn linear(weights: &WeightMap, prefix: &str) -> Result<Linear> {
    let weight = array(weights, &format!("{prefix}.weight"))?;
    let bias = weights
        .contains_key(&format!("{prefix}.bias"))
        .then(|| array(weights, &format!("{prefix}.bias")))
        .transpose()?;
    Ok(Linear::new(weight, bias))
}

/// Match MLX `nn.Linear`: a biased projection uses a single `addmm`
/// epilogue. Keeping this local avoids changing shared Linear semantics for
/// existing model families while preserving Sapiens2 BF16 rounding.
pub fn linear_forward(layer: &Linear, x: &MlxArray) -> UniquePtr<MlxArray> {
    let weight = mlxcel_core::transpose(&layer.weight);
    match &layer.bias {
        Some(bias) => mlxcel_core::addmm(bias, x, &weight, 1.0, 1.0),
        None => mlxcel_core::matmul(x, &weight),
    }
}

pub fn rms_norm(weights: &WeightMap, prefix: &str, eps: f32) -> Result<RMSNorm> {
    Ok(RMSNorm::new(
        array(weights, &format!("{prefix}.weight"))?,
        eps,
    ))
}

pub fn conv_weight(
    weights: &WeightMap,
    key: &str,
    out_channels: usize,
    kernel: usize,
    in_channels: usize,
) -> Result<UniquePtr<MlxArray>> {
    let weight = array(weights, key)?;
    let shape = mlxcel_core::array_shape(&weight);
    let target = [
        out_channels as i32,
        kernel as i32,
        kernel as i32,
        in_channels as i32,
    ];
    if shape == target {
        return Ok(weight);
    }
    let torch = [
        out_channels as i32,
        in_channels as i32,
        kernel as i32,
        kernel as i32,
    ];
    ensure!(
        shape == torch,
        "Sapiens2 convolution {key} has shape {shape:?}, expected {target:?} or PyTorch {torch:?}"
    );
    Ok(mlxcel_core::transpose_axes(&weight, &[0, 2, 3, 1]))
}

pub fn deconv_weight(
    weights: &WeightMap,
    key: &str,
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
) -> Result<UniquePtr<MlxArray>> {
    let weight = array(weights, key)?;
    let shape = mlxcel_core::array_shape(&weight);
    let target = [
        out_channels as i32,
        kernel as i32,
        kernel as i32,
        in_channels as i32,
    ];
    if shape == target {
        return Ok(weight);
    }
    let torch = [
        in_channels as i32,
        out_channels as i32,
        kernel as i32,
        kernel as i32,
    ];
    ensure!(
        shape == torch,
        "Sapiens2 transposed convolution {key} has shape {shape:?}, expected {target:?} or PyTorch {torch:?}"
    );
    Ok(mlxcel_core::transpose_axes(&weight, &[1, 2, 3, 0]))
}

#[cfg(test)]
// Preserve the exact decimal literals captured from the authentic BF16 oracle.
#[allow(clippy::excessive_precision)]
mod tests {
    use super::*;
    use crate::vision::addmm_oracle_test_support::{ROUTING_ROWS, routing_rows};
    use crate::vision::dense::sapiens2::config::Sapiens2Task;

    fn one_layer_config() -> Sapiens2Config {
        Sapiens2Config {
            task: Sapiens2Task::Backbone,
            hidden_size: 2,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            kv_heads_per_layer: vec![1],
            intermediate_size: 4,
            image_size: (16, 16),
            patch_size: 16,
            num_channels: 3,
            num_register_tokens: 0,
            rms_norm_eps: 1e-6,
            normalize_backbone_outputs: true,
            head: None,
            num_labels: 0,
            keypoint_names: None,
            flip_pairs: Vec::new(),
        }
    }

    #[test]
    fn sapiens2_bf16_linear_uses_fused_bias_epilogue() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // Every backend rounds `addmm` once at one row and at two (see
        // `addmm_oracle_test_support`), so both shapes expect the fused value.
        let bf16 = |values: &[f32], shape: &[i32]| {
            mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(values, shape),
                mlxcel_core::dtype::BFLOAT16,
            )
        };
        let input = [-0.447265625, 0.84375, 1.140625, -0.08935546875];
        let x = bf16(&routing_rows(&input), &[ROUTING_ROWS as i32, 4]);
        let weight = mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(
                &[
                    0.80078125,
                    -0.1640625,
                    0.267578125,
                    -1.3125,
                    0.76171875,
                    -0.73046875,
                    0.97265625,
                    -0.57421875,
                    1.015625,
                    -1.8203125,
                    2.765625,
                    0.6484375,
                ],
                &[3, 4],
            ),
            mlxcel_core::dtype::BFLOAT16,
        );
        let bias = mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&[1.3671875, -0.70703125, 0.82421875], &[3]),
            mlxcel_core::dtype::BFLOAT16,
        );
        let layer = Linear::new(weight, Some(bias));
        let fused = [1.296875, -0.50390625, 1.9296875];
        let separate = [1.296875, -0.50390625, 1.9375];
        assert_eq!(
            mlxcel_core::utils::array_to_vec_f32(&linear_forward(&layer, &x)),
            routing_rows(&fused)
        );
        assert_eq!(
            mlxcel_core::utils::array_to_vec_f32(&layer.forward(&x)),
            routing_rows(&separate)
        );
        let single = bf16(&input, &[1, 4]);
        assert_eq!(
            mlxcel_core::utils::array_to_vec_f32(&linear_forward(&layer, &single)),
            fused
        );
        assert_eq!(
            mlxcel_core::utils::array_to_vec_f32(&layer.forward(&single)),
            separate
        );
    }

    #[test]
    fn convolution_layout_guard_is_idempotent() {
        let mut weights = WeightMap::new();
        weights.insert(
            "head.weight".into(),
            mlxcel_core::from_slice_f32(&[0.0; 2 * 3 * 3 * 4], &[2, 3, 3, 4]),
        );
        let converted = conv_weight(&weights, "head.weight", 2, 3, 4).unwrap();
        assert_eq!(mlxcel_core::array_shape(&converted), vec![2, 3, 3, 4]);
    }

    #[test]
    fn deconvolution_converts_pytorch_layout() {
        let mut weights = WeightMap::new();
        weights.insert(
            "head.weight".into(),
            mlxcel_core::from_slice_f32(&[0.0; 4 * 2 * 3 * 3], &[4, 2, 3, 3]),
        );
        let converted = deconv_weight(&weights, "head.weight", 4, 2, 3).unwrap();
        assert_eq!(mlxcel_core::array_shape(&converted), vec![2, 3, 3, 4]);
    }

    #[test]
    fn floating_weights_follow_attention_dtype() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mut weights = WeightMap::new();
        weights.insert(
            "backbone.blocks.0.attn.wqkv.weight".into(),
            mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(&[1.0], &[1]),
                mlxcel_core::dtype::FLOAT16,
            ),
        );
        weights.insert(
            "backbone.blocks.0.ln1.weight".into(),
            mlxcel_core::from_slice_f32(&[1.0], &[1]),
        );
        normalize_floating_dtype(&mut weights).unwrap();
        assert_eq!(
            mlxcel_core::array_dtype(&weights["backbone.blocks.0.ln1.weight"]),
            mlxcel_core::dtype::FLOAT16
        );
    }

    #[test]
    fn legacy_qkv_planes_merge_in_query_key_value_order() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mut weights = WeightMap::new();
        for (name, values) in [("q", [1.0, 2.0]), ("k", [3.0, 4.0]), ("v", [5.0, 6.0])] {
            weights.insert(
                format!("backbone.blocks.0.attn.w{name}.weight"),
                mlxcel_core::from_slice_f32(&values, &[2, 1]),
            );
        }
        merge_qkv(&mut weights, &one_layer_config()).unwrap();
        let fused = &weights["backbone.blocks.0.attn.wqkv.weight"];
        assert_eq!(mlxcel_core::array_shape(fused), [6, 1]);
        assert_eq!(
            mlxcel_core::utils::array_to_vec_f32(fused),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    #[test]
    fn bare_backbone_keys_gain_task_wrapper_prefix_once() {
        let mut weights = WeightMap::new();
        weights.insert(
            "blocks.0.ln1.weight".into(),
            mlxcel_core::from_slice_f32(&[1.0], &[1]),
        );
        prefix_bare_backbone(&mut weights);
        prefix_bare_backbone(&mut weights);
        assert!(weights.contains_key("backbone.blocks.0.ln1.weight"));
        assert_eq!(weights.len(), 1);
    }
}
