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

//! `mlxcel tune --kernels`: per-row-bucket launch tactics of the in-tree GPU
//! kernels for one checkpoint's shapes on this device, written into the
//! checkpoint's tuning profile (`docs/tuning-profiles.md`).
//!
//! Only `config.json` is read; the micro-benchmarks run on synthetic operands
//! of the model's head counts, head dims, hidden width and (for an affine
//! 4-bit checkpoint) its dense projection shapes.

use std::path::Path;

use anyhow::{Context, Result, bail};
use mlxcel_core::autotune::ProfileConfig;
use mlxcel_core::autotune::catalog::{DeviceSignature, ModelSignature};
use mlxcel_core::autotune::ops::kernel_tactic_ops::{
    AffineShape, AttnGeometry, KernelTuneRow, KernelTuneSpec, rocm_qmm_ops, tune_kernels,
};
use mlxcel_core::autotune::profile_file::{check_profile_target, update_profile};
use mlxcel_core::autotune::rocm_qmm::{QmmProfile, Shape};
use serde_json::Value;

#[path = "tune_fp4_crossover.rs"]
mod crossover;
use super::tune::TuneArgs;

use super::tune_serving::profile_output;

/// What the kernels of `config` launch: attention layer types, the fused
/// norm width (Gemma families) and whether values are normalized (Gemma 4).
pub(crate) fn kernel_shapes(config: &Value) -> Result<(Vec<AttnGeometry>, Option<usize>, bool)> {
    let model_type = config
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let text = config.get("text_config").unwrap_or(config);
    let get = |k: &str| {
        text.get(k)
            .or_else(|| config.get(k))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
    };
    let hidden = get("hidden_size").context("config has no hidden_size")?;
    let hq = get("num_attention_heads").context("config has no num_attention_heads")?;
    let hkv = get("num_key_value_heads").unwrap_or(hq);
    let dim = get("head_dim").unwrap_or(hidden / hq.max(1));
    if hq == 0 || hkv == 0 || dim == 0 || hq % hkv != 0 {
        bail!("unusable head geometry: {hq} query heads, {hkv} KV heads, head dim {dim}");
    }
    let mut attention = vec![AttnGeometry { hq, hkv, dim }];
    // Gemma 4's global layers: their own head dim and KV head count.
    if let Some(gdim) = get("global_head_dim") {
        let ghkv = get("num_global_key_value_heads").unwrap_or(hkv);
        if ghkv > 0 && hq % ghkv == 0 {
            attention.push(AttnGeometry {
                hq,
                hkv: ghkv,
                dim: gdim,
            });
        }
    }
    let gemma = model_type.starts_with("gemma");
    let v_norm = model_type.starts_with("gemma4");
    Ok((attention, gemma.then_some(hidden), v_norm))
}

/// Dense projection shapes of an affine 4-bit checkpoint (q, k/v, o,
/// gate/up, down, the vocabulary projection), the weights the affine
/// tensor-core matrix-vector kernel runs at decode; empty for any other
/// quantization. Expert weights (`gather_qmm`) are not among them.
#[must_use]
pub(crate) fn affine_shapes(config: &Value) -> Vec<AffineShape> {
    let quant = config
        .get("quantization")
        .or_else(|| config.get("quantization_config"));
    let Some(quant) = quant else {
        return Vec::new();
    };
    let bits = quant.get("bits").and_then(Value::as_u64);
    let mode = quant
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("affine");
    let group = quant
        .get("group_size")
        .and_then(Value::as_u64)
        .unwrap_or(64) as usize;
    if bits != Some(4) || mode != "affine" {
        return Vec::new();
    }
    let text = config.get("text_config").unwrap_or(config);
    let get = |k: &str| {
        text.get(k)
            .or_else(|| config.get(k))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
    };
    let (Some(hidden), Some(hq)) = (get("hidden_size"), get("num_attention_heads")) else {
        return Vec::new();
    };
    let hkv = get("num_key_value_heads").unwrap_or(hq);
    let dim = get("head_dim").unwrap_or(hidden / hq.max(1));
    let mut dims = vec![(hq * dim, hidden), (hkv * dim, hidden), (hidden, hq * dim)];
    if let Some(inter) = get("intermediate_size") {
        dims.extend([(inter, hidden), (hidden, inter)]);
    }
    if let Some(vocab) = get("vocab_size") {
        dims.push((vocab, hidden));
    }
    let mut out: Vec<AffineShape> = Vec::new();
    for (n, k) in dims {
        let s = AffineShape { n, k, group };
        if n > 0 && k > 0 && !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

/// Decode row buckets: powers of two up to `max_rows` (rounded up).
#[must_use]
pub(crate) fn decode_buckets(max_rows: u32) -> Vec<usize> {
    let mut out = Vec::new();
    let mut r = 1usize;
    loop {
        out.push(r);
        if r >= max_rows.max(1) as usize {
            break;
        }
        r *= 2;
    }
    out
}

fn print_row(r: &KernelTuneRow) {
    let verdict = if r.changed {
        format!("-> {} {:.2} us", r.best, r.best_us)
    } else {
        "keep the rule".to_string()
    };
    let excluded = if r.numeric_excluded > 0 {
        format!(" ({} change the numbers, left out)", r.numeric_excluded)
    } else {
        String::new()
    };
    println!(
        "  {:<20} {:<26} rows {:>5}  rule {:>8.2} us (again {:>8.2})  {verdict}  [{} candidates{excluded}]",
        r.op, r.geometry, r.rows, r.default_us, r.control_us, r.candidates
    );
}

/// Filter before allocating synthetic tensors. Environment overrides take
/// precedence over the table and would make every candidate identical.
fn hip_norm_shapes(
    attention: &mut Vec<AttnGeometry>,
    norm_width: &mut Option<usize>,
    head_available: bool,
    gemma_available: bool,
) -> Result<()> {
    attention.retain(|g| head_available && matches!(g.dim, 128 | 256 | 512));
    *norm_width =
        norm_width.filter(|w| gemma_available && (8..=8192).contains(w) && w.is_multiple_of(8));
    if attention.is_empty() && norm_width.is_none() {
        bail!(
            "no tunable HIP normalization kernels for this model. Enable MLXCEL_HEAD_NORM_ROPE=1 or MLXCEL_GEMMA_FUSED_NORMS=1 on wave32 and unset fixed layout overrides"
        );
    }
    Ok(())
}

fn rocm_shapes(config: &Value, quant: &str, parallel: u32, quick: bool) -> Vec<Shape> {
    let mut projections = if quant == "nvfp4" {
        // In ModelOpt Gemma 4 attention remains BF16. Measure the two dense MLP layouts.
        let text = config.get("text_config").unwrap_or(config);
        let dim = |name: &str| text.get(name).and_then(Value::as_u64).unwrap_or(0) as usize;
        let (hidden, inter) = (dim("hidden_size"), dim("intermediate_size"));
        vec![
            AffineShape {
                n: inter,
                k: hidden,
                group: 16,
            },
            AffineShape {
                n: hidden,
                k: inter,
                group: 16,
            },
        ]
    } else if quant == "affine4" {
        affine_shapes(config)
    } else {
        return vec![];
    };
    projections.sort_by_key(|a| a.n.saturating_mul(a.k));
    let mut rows = vec![parallel];
    if !quick {
        rows.extend(
            [2, 4, 8, 9, 16, 32, 64]
                .into_iter()
                .filter(|&r| r <= parallel),
        );
        rows.extend([128, 512]);
        rows.sort_unstable();
        rows.dedup();
    }
    let mut shapes = vec![];
    for a in projections {
        for &m in &rows {
            let (Ok(n), Ok(k), Ok(group)) = (a.n.try_into(), a.k.try_into(), a.group.try_into())
            else {
                continue;
            };
            let s = Shape {
                m: m as i32,
                n,
                k,
                group,
            };
            if s.supported(quant) && !shapes.contains(&s) {
                shapes.push(s);
                if quick {
                    return shapes;
                }
            }
        }
    }
    shapes
}

fn tune_rocm_qmm(args: &TuneArgs, model: &Path, config: &Value) -> Result<()> {
    let signature = ModelSignature::from_config(config);
    let device = DeviceSignature::current();
    let mut qmm = QmmProfile::current(&device, &signature)
        .map_err(|why| anyhow::anyhow!("skipped ROCm QMM: {why}"))?;
    let shapes = rocm_shapes(config, &signature.quantization, args.parallel, args.quick);
    if shapes.is_empty() {
        bail!("skipped ROCm QMM: no supported projection at this row count or memory cap");
    }
    println!("ROCm QMM {} {qmm:?}", model.display());
    for &s in &shapes {
        println!("  {s:?} eligible {:?}", qmm.candidates(s));
    }
    if args.dry_run {
        return Ok(());
    }
    let output = profile_output(args, &device, &signature)?;
    check_profile_target(&output, &device, &signature)?;
    let mut cfg = args.profile_config();
    if args.quick {
        cfg.sample_budget_us = cfg.sample_budget_us.min(60_000.);
        cfg.warmup_budget_us = cfg.warmup_budget_us.min(20_000.);
    }
    rocm_qmm_ops::tune(&mut qmm, &shapes, !args.rocm_qmm_exact, cfg);
    let cells = qmm.cells.len();
    write_rocm_qmm(&output, &device, &signature, qmm)?;
    println!(
        "{cells} confirmed ROCm QMM tactics written to {}",
        output.display()
    );
    Ok(())
}

fn write_rocm_qmm(
    output: &Path,
    device: &DeviceSignature,
    model: &ModelSignature,
    qmm: QmmProfile,
) -> Result<()> {
    update_profile(output, device, model, |profile| {
        profile.device.arch.clone_from(&device.arch);
        profile.model.quantization = Some(model.quantization.clone());
        profile.rocm_qmm = Some(qmm);
        Ok(())
    })?;
    Ok(())
}

/// `mlxcel tune --kernels`.
pub(crate) fn run_kernel_tune(args: &TuneArgs) -> Result<()> {
    let model = args
        .model
        .clone()
        .context("--kernels needs a local model directory (-m)")?;
    // Direct launches, so a captured cell is one chain of kernels in launch
    // order, as in a decode step where each launch waits on the layer before.
    // With MLX's CUDA graphs on, independent launches of a cell overlap and a
    // sample measures throughput, which favors fewer splits: those tactics
    // measured 14 to 36% faster here and served 0.5 to 1.6% slower.
    if std::env::var_os("MLX_USE_CUDA_GRAPHS").is_none() {
        // SAFETY: the tune command runs this before any MLX work or worker
        // thread exists; the variable is read once, at the first encode.
        unsafe { mlxcel_core::native_env::set_native_var("MLX_USE_CUDA_GRAPHS", "0") };
    }
    let cuda = mlxcel_core::cuda_is_available();
    let config_text = std::fs::read_to_string(model.join("config.json"))
        .with_context(|| format!("reading {}/config.json", model.display()))?;
    let config: Value = serde_json::from_str(&mlxcel::models::sanitize_config_json(&config_text))?;
    if args.fp4_crossover {
        return crossover::run(args, &model, &config);
    }
    if args.rocm_qmm {
        return tune_rocm_qmm(args, &model, &config);
    }
    let (mut attention, mut norm_width, v_norm) = kernel_shapes(&config)?;
    if !cuda {
        hip_norm_shapes(
            &mut attention,
            &mut norm_width,
            mlxcel_core::head_norm_rope_available()
                && std::env::var_os("MLXCEL_HEAD_NORM_ROPE_HPB").is_none(),
            mlxcel_core::gemma_norm_fused_available()
                && std::env::var_os("MLXCEL_GEMMA_NORM_LANE_ROWS").is_none(),
        )?;
        println!("HIP experimental normalization tuning with eager launches and exact admission");
    }
    let model_sig = ModelSignature::from_model_dir(&model)
        .with_context(|| format!("reading {}/config.json", model.display()))?;
    let device = DeviceSignature::current();
    let output = profile_output(args, &device, &model_sig)?;
    let mut cfg: ProfileConfig = args.profile_config();
    if args.quick {
        cfg.sample_budget_us = cfg.sample_budget_us.min(60_000.0);
        cfg.warmup_budget_us = cfg.warmup_budget_us.min(20_000.0);
    }
    let spec = KernelTuneSpec {
        attention,
        norm_width,
        affine: if cuda { affine_shapes(&config) } else { vec![] },
        v_norm,
        decode_rows: decode_buckets(args.parallel),
        prefill_rows: vec![512, 2048],
        context: args
            .context
            .unwrap_or((args.input_len + args.output_len / 2) as usize),
        include_numeric: cuda && args.include_numeric,
        launches: 16,
        profile: cfg,
    };
    println!(
        "kernel tune: {} on {} ({}), attention {:?}, norm width {:?}, affine 4-bit {:?}, rows {:?} + prefill {:?}, context {}{}",
        model.display(),
        device.name,
        device.arch.as_deref().unwrap_or("?"),
        spec.attention
            .iter()
            .map(|g| format!("q{}/kv{}x{}", g.hq, g.hkv, g.dim))
            .collect::<Vec<_>>(),
        spec.norm_width,
        spec.affine
            .iter()
            .map(|a| format!("{}x{}/g{}", a.n, a.k, a.group))
            .collect::<Vec<_>>(),
        spec.decode_rows,
        spec.prefill_rows,
        spec.context,
        if spec.include_numeric {
            ", numerics-changing candidates included"
        } else {
            ""
        }
    );
    if args.dry_run {
        return Ok(());
    }
    check_profile_target(&output, &device, &model_sig)?;
    let mut measured = std::collections::HashSet::new();
    let tactics = tune_kernels(&spec, |row| {
        measured.insert(row.op);
        print_row(row);
    });
    if !cuda && measured.is_empty() {
        bail!("HIP normalization tuning measured no supported cells, profile unchanged");
    }
    write_tactics(
        &output,
        &device,
        &model_sig,
        tactics,
        (!cuda).then_some(&measured),
    )
}

fn write_tactics(
    output: &Path,
    device: &DeviceSignature,
    model_sig: &ModelSignature,
    tactics: Vec<mlxcel_core::autotune::kernel_tactics::KernelTactic>,
    measured: Option<&std::collections::HashSet<&str>>,
) -> Result<()> {
    let n = tactics.len();
    update_profile(output, device, model_sig, |profile| {
        if let Some(ops) = measured {
            profile
                .kernel_tactics
                .retain(|t| !ops.contains(t.op.as_str()));
            profile.kernel_tactics.extend(tactics);
        } else {
            profile.kernel_tactics = tactics;
        }
        Ok(())
    })?;
    println!(
        "{n} kernel tactics beat the launchers' rules; written to {} (its other sections, if any, are kept)",
        output.display()
    );
    Ok(())
}

#[cfg(test)]
#[path = "tune_kernels_tests.rs"]
mod tune_kernels_tests;

/// Speed evidence supplies candidates to the offline quality search only.
/// No launch tactic or profile is persisted by this call.
#[allow(dead_code)] // Consumed by the quality-bounded search in #4592.
pub(crate) fn precision_shortlist(
    args: &TuneArgs,
) -> Result<Vec<mlxcel_core::autotune::precision::PrecisionCandidate>> {
    crossover::shortlist(args)
}
