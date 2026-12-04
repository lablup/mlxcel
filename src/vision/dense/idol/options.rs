// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! `mlxcel predict --opts` for IDOL, validated with upstream's messages.
use super::preprocess::{crop_margin_for, validate_crop_margin};
use super::sampler::SamplingOptions;
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};
use std::path::PathBuf;

pub const MIN_GAUSSIANS: i64 = 32_768;
pub const MAX_GAUSSIANS: i64 = 1_048_576;
pub const DEFAULT_GAUSSIANS: i64 = 262_144;
/// Upstream has no ceiling; this one keeps a typo from running for days.
const MAX_STEPS: u64 = 10_000;

const KEYS: &[&str] = &[
    "task",
    "mode",
    "num_gaussians",
    "steps",
    "guidance",
    "rescale_t",
    "seed",
    "crop_margin",
    "batch_cfg",
    "dinov3",
    "flux2_vae",
    "dinov3_dtype",
    "background_removal",
];

#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub mode: String,
    pub num_gaussians: i32,
    pub sampling: SamplingOptions,
    pub seed: u64,
    pub crop_margin: f64,
    pub dinov3: Option<PathBuf>,
    pub flux2_vae: Option<PathBuf>,
    pub dinov3_dtype: i32,
    pub background_removal: bool,
}

fn number(o: &Map<String, Value>, key: &str, default: f64) -> Result<f64> {
    match o.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_f64()
            .with_context(|| format!("{key} must be a number")),
    }
}

fn boolean(o: &Map<String, Value>, key: &str, default: bool) -> Result<bool> {
    match o.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_bool()
            .with_context(|| format!("{key} must be true or false")),
    }
}

fn path(o: &Map<String, Value>, key: &str) -> Result<Option<PathBuf>> {
    o.get(key)
        .map(|v| {
            v.as_str()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .with_context(|| format!("{key} must be a local directory path"))
        })
        .transpose()
}

/// `num_gaussians` must be a multiple of the per-anchor count in range.
pub fn validate_num_gaussians(value: i64, per_anchor: i64) -> Result<i32> {
    ensure!(
        (MIN_GAUSSIANS..=MAX_GAUSSIANS).contains(&value)
            && per_anchor > 0
            && value % per_anchor == 0,
        "num_gaussians must be a multiple of {per_anchor} between {MIN_GAUSSIANS} and {MAX_GAUSSIANS}"
    );
    Ok(value as i32)
}

impl Options {
    pub fn parse(o: &Map<String, Value>, per_anchor: i32) -> Result<Self> {
        for key in o.keys() {
            ensure!(
                KEYS.contains(&key.as_str()),
                "unsupported IDOL option {key}"
            );
        }
        if let Some(task) = o.get("task") {
            ensure!(
                task.as_str() == Some("gaussian"),
                "IDOL supports only the gaussian task"
            );
        }
        let mode = match o.get("mode") {
            None => "synthetic".to_string(),
            Some(v) => v
                .as_str()
                .context("mode must be synthetic or real")?
                .to_string(),
        };
        let default_margin = crop_margin_for(&mode)?;
        let crop_margin = number(o, "crop_margin", default_margin)?;
        validate_crop_margin(crop_margin)?;
        let num_gaussians = match o.get("num_gaussians") {
            None => DEFAULT_GAUSSIANS,
            Some(v) => v.as_i64().with_context(|| {
                format!(
                    "num_gaussians must be a multiple of {per_anchor} between {MIN_GAUSSIANS} and {MAX_GAUSSIANS}"
                )
            })?,
        };
        let num_gaussians = validate_num_gaussians(num_gaussians, i64::from(per_anchor))?;
        let steps = match o.get("steps") {
            None => 50,
            Some(v) => v.as_u64().context("steps must be a positive integer")?,
        };
        ensure!(steps >= 1, "steps must be a positive integer");
        ensure!(steps <= MAX_STEPS, "steps must be at most {MAX_STEPS}");
        let sampling = SamplingOptions {
            steps: steps as usize,
            cfg_strength: number(o, "guidance", 3.0)?,
            rescale_t: number(o, "rescale_t", 3.0)?,
            batch_cfg: boolean(o, "batch_cfg", false)?,
        };
        sampling.validate()?;
        let seed = match o.get("seed") {
            None => 42,
            Some(v) => v.as_u64().context("seed must be an unsigned integer")?,
        };
        let dinov3_dtype = match o.get("dinov3_dtype").map(Value::as_str) {
            None | Some(Some("bf16")) => mlxcel_core::dtype::BFLOAT16,
            Some(Some("fp32")) => mlxcel_core::dtype::FLOAT32,
            Some(Some("fp16")) => mlxcel_core::dtype::FLOAT16,
            Some(_) => anyhow::bail!("dinov3_dtype must be bf16, fp32, or fp16"),
        };
        Ok(Self {
            mode,
            num_gaussians,
            sampling,
            seed,
            crop_margin,
            dinov3: path(o, "dinov3")?,
            flux2_vae: path(o, "flux2_vae")?,
            dinov3_dtype,
            background_removal: boolean(o, "background_removal", true)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(value: Value) -> Result<Options> {
        Options::parse(value.as_object().unwrap(), 32)
    }

    #[test]
    fn defaults_follow_upstream() {
        let o = parse(json!({"task": "gaussian"})).unwrap();
        assert_eq!(o.mode, "synthetic");
        assert_eq!(o.crop_margin, 1.2);
        assert_eq!(o.num_gaussians, 262_144);
        assert_eq!(o.sampling, SamplingOptions::default());
        assert_eq!(o.seed, 42);
        assert!(o.background_removal);
        assert_eq!(o.dinov3_dtype, mlxcel_core::dtype::BFLOAT16);
        let real = parse(json!({"mode": "real", "crop_margin": null})).err();
        assert!(real.is_some(), "a null crop_margin is not a number");
        assert_eq!(parse(json!({"mode": "real"})).unwrap().crop_margin, 1.7);
    }

    #[test]
    fn num_gaussians_boundaries() {
        for ok in [32_768, 32_800, 262_144, 1_048_576] {
            assert_eq!(
                parse(json!({"num_gaussians": ok})).unwrap().num_gaussians,
                ok
            );
        }
        for bad in [
            json!(0),
            json!(1),
            json!(32_736),
            json!(32_769),
            json!(1_048_608),
            json!(-32_768),
            json!(65_536.5),
            json!("65536"),
        ] {
            let error = parse(json!({"num_gaussians": bad}))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("num_gaussians must be a multiple of 32 between 32768 and 1048576"),
                "{error}"
            );
        }
    }

    #[test]
    fn sampling_and_mode_errors_use_upstream_messages() {
        let message = |v: Value| parse(v).unwrap_err().to_string();
        assert_eq!(
            message(json!({"steps": 0})),
            "steps must be a positive integer"
        );
        assert_eq!(
            message(json!({"steps": -1})),
            "steps must be a positive integer"
        );
        assert_eq!(
            message(json!({"steps": 2.5})),
            "steps must be a positive integer"
        );
        assert!(message(json!({"steps": 10_001})).contains("at most"));
        assert_eq!(parse(json!({"steps": 1})).unwrap().sampling.steps, 1);
        assert_eq!(
            message(json!({"guidance": -0.5})),
            "cfg_strength must be nonnegative and finite"
        );
        assert_eq!(
            parse(json!({"guidance": 0})).unwrap().sampling.cfg_strength,
            0.0
        );
        for bad in [json!(0), json!(-1)] {
            assert_eq!(
                message(json!({"rescale_t": bad})),
                "rescale_t must be positive and finite"
            );
        }
        assert_eq!(
            message(json!({"mode": "photo"})),
            "mode must be synthetic or real"
        );
        assert_eq!(
            message(json!({"crop_margin": 0})),
            "crop_margin must be positive and finite"
        );
        assert_eq!(
            message(json!({"dinov3_dtype": "int8"})),
            "dinov3_dtype must be bf16, fp32, or fp16"
        );
        assert!(message(json!({"task": "depth"})).contains("gaussian"));
        assert!(message(json!({"prompt": "x"})).contains("unsupported IDOL option prompt"));
        assert!(message(json!({"dinov3": ""})).contains("local directory"));
    }
}
