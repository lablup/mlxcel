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

//! Micro-benchmarks behind `mlxcel tune --kernels`.
//!
//! Each cell is one (op, geometry, row bucket) of a model's launches: the
//! fused per-head norm + RoPE at the model's query and KV head counts, the
//! fused Gemma norms at its hidden width, and the FP8 paged decode ring at
//! each attention layer type's GQA group and head dim. A cell builds its
//! operands once, offers every launch configuration the launcher accepts as a
//! candidate, and times them with the shared harness ([`crate::autotune::profile`]):
//! interleaved samples, a win only above the measured spread, and the
//! launcher's built-in rule as the default that ties resolve to.
//!
//! A candidate whose output is not bit-identical to the default's (a
//! different split count changes the reduction order) is left out unless
//! [`KernelTuneSpec::include_numeric`] is set, so by default a tuned table
//! changes speed and never the numbers. The one exception is the affine 4-bit
//! tensor-core kernel's block layout: every layout sums the same products in
//! fp32 in another order, so a layout is admitted when each output is within
//! one rounding step of the rule's ([`Admission::Rounding`]).

use crate::autotune::bucket::{ShapeBucket, round_up_pow2};
use crate::autotune::kernel_tactics::{
    AFFINE_QMV_LAYOUTS, KernelOp, KernelTactic, affine_qmv_geometry, geometry, set_tactic,
};
use crate::autotune::profile::{ProfileConfig, profile};
use crate::autotune::tactic::{Tactic, TunableOp, TuneError};
use crate::step_graph::{self, StepGraph, StepWalk};
use crate::{MlxArray, UniquePtr, dtype, ffi};

#[path = "rocm_qmm_ops.rs"]
pub mod rocm_qmm_ops;

/// Page size of the serving pool (`DEFAULT_PAGED_BLOCK_SIZE`), a template
/// argument of the ring kernels.
pub const PAGE_SIZE: usize = 32;

/// Graph replays per timed repetition.
const REPLAYS: usize = 16;

/// One attention layer type: query heads, KV heads, head dim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnGeometry {
    pub hq: usize,
    pub hkv: usize,
    pub dim: usize,
}

/// One affine 4-bit quantized weight: `n` outputs, `k` inputs, its group size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffineShape {
    pub n: usize,
    pub k: usize,
    pub group: usize,
}

/// What a candidate's output must match to be timed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Admission {
    /// Bit-identical to the default's.
    Exact,
    /// Within one bf16 rounding step of the default's: the same fp32 sums in
    /// another order, each rounded once to the output type.
    Rounding,
}

/// What to tune.
#[derive(Debug, Clone)]
pub struct KernelTuneSpec {
    /// Attention layer types (the head norm and the paged ring run per type).
    pub attention: Vec<AttnGeometry>,
    /// Hidden width of the fused Gemma norms, when the model uses them.
    pub norm_width: Option<usize>,
    /// Affine 4-bit weight shapes the tensor-core matrix-vector kernel runs.
    pub affine: Vec<AffineShape>,
    /// Whether the head norm also normalizes values (Gemma 4).
    pub v_norm: bool,
    /// Decode row counts (one token per row).
    pub decode_rows: Vec<usize>,
    /// Prefill token counts (one row of that many tokens).
    pub prefill_rows: Vec<usize>,
    /// Visible context per row for the paged decode cells.
    pub context: usize,
    /// Admit candidates whose output differs from the default's.
    pub include_numeric: bool,
    /// Launches per timed repetition (amortizes the per-repetition sync).
    pub launches: usize,
    pub profile: ProfileConfig,
}

/// One tuned cell, for the report.
#[derive(Debug, Clone)]
pub struct KernelTuneRow {
    pub op: &'static str,
    pub geometry: String,
    pub rows: usize,
    pub candidates: usize,
    pub numeric_excluded: usize,
    pub default_us: f64,
    pub best: String,
    pub best_us: f64,
    /// The rule's second capture (the measurement noise between graphs).
    pub control_us: f64,
    pub changed: bool,
}

type Outputs = Vec<UniquePtr<MlxArray>>;

/// A cell as a [`TunableOp`]: `apply` writes a candidate into the table,
/// `launch` issues the launch and returns its outputs.
struct Cell<'a> {
    name: String,
    bucket: ShapeBucket,
    candidates: Vec<Tactic>,
    default: Tactic,
    apply: &'a dyn Fn(&Tactic),
    launch: &'a dyn Fn() -> Option<Outputs>,
    launches: usize,
    /// Each candidate's `launches` launches captured as one CUDA graph, so a
    /// repetition times the kernels and not MLX's per-op host work (tens of
    /// microseconds a launch against kernels of a few).
    graphs: std::cell::RefCell<Vec<(Tactic, StepGraph)>>,
}

impl Cell<'_> {
    /// `launches` launches under `tactic`, joined into one output: a
    /// one-element slice of each launch output, concatenated (one tiny copy
    /// an output, the same for every candidate).
    fn joined(&self, tactic: &Tactic) -> Result<UniquePtr<MlxArray>, TuneError> {
        (self.apply)(tactic);
        let mut firsts: Outputs = Vec::with_capacity(self.launches);
        for _ in 0..self.launches {
            let outs =
                (self.launch)().ok_or_else(|| TuneError::failed(tactic, "launch declined"))?;
            if outs.is_empty() {
                return Err(TuneError::failed(tactic, "launch gave no output"));
            }
            // Every output, so a launch made of several kernels (the two
            // contexts of a ring cell) keeps all of them in the graph.
            for o in &outs {
                let flat = ffi::flatten(o);
                firsts.push(ffi::slice(&flat, &[0], &[1]));
            }
        }
        let ptrs: Vec<*const MlxArray> = firsts.iter().map(|a| &**a as *const MlxArray).collect();
        // SAFETY: every pointer borrows an array in `firsts`, alive for the call.
        Ok(unsafe { ffi::concatenate(&ptrs, 0) })
    }
}

impl TunableOp for Cell<'_> {
    fn op_name(&self) -> &str {
        &self.name
    }

    fn runner_id(&self) -> String {
        "kernel-tactics".to_string()
    }

    fn dtype_tag(&self) -> String {
        "bf16".to_string()
    }

    fn bucket(&self) -> ShapeBucket {
        self.bucket.clone()
    }

    fn candidates(&self, _bucket: &ShapeBucket) -> Vec<Tactic> {
        self.candidates.clone()
    }

    fn default_tactic(&self, _bucket: &ShapeBucket) -> Tactic {
        self.default.clone()
    }

    fn lazy_tunable(&self) -> bool {
        false
    }

    fn run(&self, tactic: &Tactic) -> Result<(), TuneError> {
        {
            let graphs = self.graphs.borrow();
            if let Some((_, g)) = graphs.iter().find(|(t, _)| t == tactic) {
                // Several replays a repetition: a repetition's launch and
                // synchronize cost a few hundred microseconds on their own.
                for _ in 0..REPLAYS {
                    g.launch().map_err(|e| TuneError::failed(tactic, e))?;
                }
                return Ok(());
            }
        }
        let out = self.joined(tactic)?;
        if step_graph::available() {
            let walk = StepWalk::of(&out).map_err(|e| TuneError::failed(tactic, e))?;
            match StepGraph::capture(&out, walk) {
                Ok(g) => {
                    g.launch().map_err(|e| TuneError::failed(tactic, e))?;
                    self.graphs.borrow_mut().push((tactic.clone(), g));
                    return Ok(());
                }
                Err(e) => tracing::debug!(
                    "kernel tune: {} not captured ({e}); timing eagerly",
                    self.name
                ),
            }
        } else {
            tracing::debug!("kernel tune: CUDA graph capture unavailable; timing eagerly");
        }
        crate::eval(&out);
        Ok(())
    }
}

fn eval_outputs(o: &Outputs) {
    for a in o {
        crate::eval(a);
    }
}

/// Every element of `a` within one bf16 rounding step (2^-7 relative) of `b`,
/// plus 1e-4 of `b`'s largest magnitude for sums that cancel to near zero.
fn rounding_only(a: &Outputs, b: &Outputs) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            let (x, y) = (
                ffi::astype(x, dtype::FLOAT32),
                ffi::astype(y, dtype::FLOAT32),
            );
            let mag = ffi::item_f32(&ffi::max_all(&ffi::abs(&y)));
            ffi::item_bool(&ffi::allclose(&x, &y, 1.0 / 128.0, f64::from(mag) * 1e-4))
        })
}

fn bit_identical(a: &Outputs, b: &Outputs) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| ffi::item_bool(&ffi::array_equal(x, y, true)))
}

/// Run one cell: drop failing and (unless allowed) numerics-changing
/// candidates, time the rest, and return the report row plus the winning
/// tactic when it is not the default.
#[allow(clippy::too_many_arguments)]
fn run_cell(
    op: &'static str,
    geometry_label: String,
    rows: usize,
    candidates: Vec<Tactic>,
    default: Tactic,
    apply: &dyn Fn(&Tactic),
    launch: &dyn Fn() -> Option<Outputs>,
    check: &dyn Fn() -> Option<Outputs>,
    admission: Admission,
    spec: &KernelTuneSpec,
) -> Option<(KernelTuneRow, Option<Tactic>)> {
    // `check` is what a candidate must reproduce bit for bit; `launch` is
    // what is timed. They differ for a ring cell, which checks a long
    // context too but is timed only at the context it is tuned for.
    apply(&default);
    let reference = check()?;
    eval_outputs(&reference);
    let mut kept = vec![default.clone()];
    let mut numeric_excluded = 0;
    for c in candidates {
        if c == default || kept.contains(&c) {
            continue;
        }
        apply(&c);
        let Some(out) = check() else { continue };
        eval_outputs(&out);
        let admitted = match admission {
            Admission::Exact => bit_identical(&out, &reference),
            Admission::Rounding => rounding_only(&out, &reference),
        };
        if spec.include_numeric || admitted {
            kept.push(c);
        } else {
            numeric_excluded += 1;
        }
    }
    let total = kept.len();
    // A second capture of the rule: separately captured graphs of the same
    // launches can differ by several percent (buffer placement), so a winner
    // must also beat this copy of the default by the required margin.
    let control = Tactic::new(
        format!("{} (control)", default.label),
        default.params.clone(),
    );
    kept.push(control.clone());
    // Fewer launches a graph for prefill-sized cells, whose outputs a graph
    // holds alive for every candidate.
    let launches = if rows > 64 {
        (spec.launches * 64 / rows).max(2)
    } else {
        spec.launches.max(1)
    };
    let cell = Cell {
        name: format!("{op}/{geometry_label}/{rows}"),
        bucket: ShapeBucket::from_dims(&[rows]),
        candidates: kept,
        default: default.clone(),
        apply,
        launch,
        launches,
        graphs: std::cell::RefCell::new(Vec::new()),
    };
    let result = profile(&cell, spec.profile);
    apply(&default);
    let result = result?;
    // Eager HIP executes one group per repetition. Only captured graphs replay.
    let per = if cell.graphs.borrow().is_empty() {
        launches as f64
    } else {
        (launches * REPLAYS) as f64
    };
    let control_us = result
        .measurements
        .iter()
        .find(|m| m.tactic == control)
        .map(|m| m.median_us);
    let changed = result.changed
        && result.best != control
        && control_us.is_some_and(|c| result.best_us < c * (1.0 - result.required_improvement));
    let row = KernelTuneRow {
        op,
        geometry: geometry_label,
        rows,
        candidates: total,
        numeric_excluded,
        default_us: result.default_us.unwrap_or(f64::NAN) / per,
        best: result.best.to_string(),
        best_us: result.best_us / per,
        control_us: control_us.map_or(f64::NAN, |c| c / per),
        changed,
    };
    let best = changed.then_some(result.best);
    Some((row, best))
}

fn random_bf16(shape: &[i32], seed: u64) -> UniquePtr<MlxArray> {
    let key = ffi::random_key(seed);
    // SAFETY: `key` outlives the call.
    let a = unsafe { ffi::random_normal(shape, dtype::BFLOAT16, &*key as *const MlxArray) };
    crate::eval(&a);
    a
}

fn i32_array(v: &[i32]) -> UniquePtr<MlxArray> {
    let a = ffi::from_slice_i32(v, &[v.len() as i32]);
    crate::eval(&a);
    a
}

/// Largest value `h` halves to that divides `heads` (the launcher's rule).
fn effective_hpb(h: i32, heads: usize) -> i32 {
    let mut h = h;
    while h > 1 && !heads.is_multiple_of(h as usize) {
        h /= 2;
    }
    h
}

fn tune_head_norm(
    g: AttnGeometry,
    rows: usize,
    prefill: bool,
    spec: &KernelTuneSpec,
    out: &mut Vec<KernelTactic>,
) -> Option<KernelTuneRow> {
    let (batch, tokens) = if prefill { (1, rows) } else { (rows, 1) };
    let d = g.dim as i32;
    let q = random_bf16(&[batch as i32, tokens as i32, (g.hq * g.dim) as i32], 11);
    let k = random_bf16(&[batch as i32, tokens as i32, (g.hkv * g.dim) as i32], 12);
    let v = random_bf16(&[batch as i32, tokens as i32, (g.hkv * g.dim) as i32], 13);
    let qw = random_bf16(&[d], 14);
    let kw = random_bf16(&[d], 15);
    let offsets = i32_array(&vec![7; batch]);
    let freqs = ffi::zeros(&[d / 2], dtype::FLOAT32);
    crate::eval(&freqs);
    let bucket = round_up_pow2(rows);
    let (gq, gkv) = (geometry(g.hq, g.dim), geometry(g.hkv, g.dim));
    let apply = |t: &Tactic| {
        set_tactic(
            KernelOp::HeadNormRopeHpb,
            gq,
            bucket,
            t.param(0).unwrap_or(-1) as i32,
        );
        set_tactic(
            KernelOp::HeadNormRopeHpb,
            gkv,
            bucket,
            t.param(1).unwrap_or(-1) as i32,
        );
    };
    let launch = || -> Option<Outputs> {
        let (mut qo, mut ko, mut vo) = (UniquePtr::null(), UniquePtr::null(), UniquePtr::null());
        let ok = ffi::head_norm_rope_batched(
            &q,
            &k,
            &v,
            &qw,
            &kw,
            1e-6,
            1e-6,
            g.hq as i32,
            g.hkv as i32,
            d,
            d,
            10_000.0,
            1.0,
            &offsets,
            &freqs,
            false,
            spec.v_norm,
            &mut qo,
            &mut ko,
            &mut vo,
        )
        .ok()?;
        ok.then(|| vec![qo, ko, vo])
    };
    let mut candidates = Vec::new();
    for hq in [1, 2, 4, 8] {
        for hk in [1, 2, 4, 8] {
            let (a, b) = (effective_hpb(hq, g.hq), effective_hpb(hk, g.hkv));
            if gq == gkv && a != b {
                continue;
            }
            let t = Tactic::new(format!("hpb{a}/{b}"), vec![i64::from(a), i64::from(b)]);
            if !candidates.contains(&t) {
                candidates.push(t);
            }
        }
    }
    let (da, db) = (effective_hpb(4, g.hq), effective_hpb(4, g.hkv));
    let default = Tactic::new(format!("hpb{da}/{db}"), vec![i64::from(da), i64::from(db)]);
    let label = format!(
        "q{}/kv{}x{}{}",
        g.hq,
        g.hkv,
        g.dim,
        if prefill { " prefill" } else { "" }
    );
    let (row, best) = run_cell(
        KernelOp::HeadNormRopeHpb.name(),
        label,
        rows,
        candidates,
        default,
        &apply,
        &launch,
        &launch,
        Admission::Exact,
        spec,
    )?;
    if let Some(t) = best {
        let (a, b) = (t.param(0)? as i32, t.param(1)? as i32);
        out.push(KernelTactic::new(KernelOp::HeadNormRopeHpb, gq, bucket, a));
        if gkv != gq {
            out.push(KernelTactic::new(KernelOp::HeadNormRopeHpb, gkv, bucket, b));
        }
        apply(&t);
    }
    Some(row)
}

fn tune_gemma_norm(
    width: usize,
    rows: usize,
    spec: &KernelTuneSpec,
    out: &mut Vec<KernelTactic>,
) -> Option<KernelTuneRow> {
    if !ffi::gemma_norm_fused_available() {
        return None;
    }
    let h = random_bf16(&[rows as i32, width as i32], 21);
    let r = random_bf16(&[rows as i32, width as i32], 22);
    let w1 = random_bf16(&[width as i32], 23);
    let w2 = random_bf16(&[width as i32], 24);
    let bucket = round_up_pow2(rows);
    let g = width as u32;
    let apply = |t: &Tactic| {
        set_tactic(
            KernelOp::GemmaNormLane,
            g,
            bucket,
            t.param(0).unwrap_or(-1) as i32,
        );
    };
    let launch = || -> Option<Outputs> {
        let (mut res, mut normed) = (UniquePtr::null(), UniquePtr::null());
        let ok =
            ffi::gemma_norm_add_norm(&h, &r, &w1, 1e-6, &w2, 1e-6, &mut res, &mut normed).ok()?;
        ok.then(|| vec![res, normed])
    };
    let lane = |v: i64| Tactic::new(if v == 1 { "lanes" } else { "thread-per-vector" }, vec![v]);
    let default = lane(i64::from(rows >= 128));
    let (row, best) = run_cell(
        KernelOp::GemmaNormLane.name(),
        format!("w{width}"),
        rows,
        vec![lane(0), lane(1)],
        default,
        &apply,
        &launch,
        &launch,
        Admission::Exact,
        spec,
    )?;
    if let Some(t) = best {
        out.push(KernelTactic::new(
            KernelOp::GemmaNormLane,
            g,
            bucket,
            t.param(0)? as i32,
        ));
        apply(&t);
    }
    Some(row)
}

/// The affine 4-bit layouts a weight of `k` inputs can take: a step count
/// that `nv` does not divide falls back to the one-step layout of the same
/// warp count in the launcher, so those are left out as duplicates.
#[must_use]
pub fn affine_layout_candidates(k: usize) -> Vec<i32> {
    let steps = k / 128;
    AFFINE_QMV_LAYOUTS
        .into_iter()
        .filter(|v| steps > 0 && steps.is_multiple_of((v % 10) as usize))
        .collect()
}

/// The launcher's layouts for an N x K weight: (rule, current, geometry,
/// row ceiling), or None off CUDA.
#[must_use]
pub fn affine_layouts(n: usize, k: usize) -> Option<[i32; 4]> {
    let mut out = [0i32; 4];
    ffi::affine_qmv_tc_layouts(n as u32, k as u32, &mut out).then_some(out)
}

/// One affine weight shape: a single layout serves every row count (the
/// launcher reads its entry at one row), so a candidate is timed over the
/// whole decode row set at once, one launch of each row count per sample.
fn tune_affine_qmv(
    shape: AffineShape,
    spec: &KernelTuneSpec,
    out: &mut Vec<KernelTactic>,
) -> Option<KernelTuneRow> {
    let g = affine_qmv_geometry(shape.n, shape.k)?;
    let [rule, _, _, max_rows] = affine_layouts(shape.n, shape.k)?;
    let rows: Vec<usize> = spec
        .decode_rows
        .iter()
        .copied()
        .filter(|&r| r >= 1 && r <= max_rows.max(0) as usize)
        .collect();
    if rows.is_empty() || !matches!(shape.group, 32 | 64 | 128) {
        return None;
    }
    let wf = random_bf16(&[shape.n as i32, shape.k as i32], 31);
    let wf = ffi::multiply(&wf, &ffi::full_f32(&[1], 0.02, dtype::BFLOAT16));
    let q = ffi::quantize_weights_with_mode(&wf, shape.group as i32, 4, "affine");
    let (w, scales) = (
        ffi::quantized_weights_w(&q),
        ffi::quantized_weights_scales(&q),
    );
    if !ffi::quantized_weights_has_biases(&q) {
        return None;
    }
    let biases = ffi::quantized_weights_biases(&q);
    for a in [&w, &scales, &biases] {
        crate::eval(a);
    }
    let xs: Vec<_> = rows
        .iter()
        .map(|&r| random_bf16(&[r as i32, shape.k as i32], 32 + r as u64))
        .collect();
    let apply = |t: &Tactic| {
        set_tactic(
            KernelOp::AffineQmvLayout,
            g,
            1,
            t.param(0).unwrap_or(-1) as i32,
        );
    };
    let launch = || -> Option<Outputs> {
        Some(
            xs.iter()
                .map(|x| {
                    // SAFETY: every array outlives the call; `biases` is valid.
                    unsafe {
                        ffi::quantized_matmul(
                            x,
                            &w,
                            &scales,
                            &*biases as *const MlxArray,
                            true,
                            shape.group as i32,
                            4,
                            "affine",
                        )
                    }
                })
                .collect(),
        )
    };
    let layout = |v: i32| Tactic::new(format!("{}x{}", v / 10, v % 10), vec![i64::from(v)]);
    let candidates = affine_layout_candidates(shape.k)
        .into_iter()
        .map(layout)
        .collect();
    let (row, best) = run_cell(
        KernelOp::AffineQmvLayout.name(),
        format!("n{}k{}", shape.n, shape.k),
        *rows.last()?,
        candidates,
        layout(rule),
        &apply,
        &launch,
        &launch,
        Admission::Rounding,
        spec,
    )?;
    if let Some(t) = best {
        out.push(KernelTactic::new(
            KernelOp::AffineQmvLayout,
            g,
            1,
            t.param(0)? as i32,
        ));
        apply(&t);
    }
    Some(row)
}

/// Candidate (heads per CTA, splits, narrow, three-warp) tuples for one ring
/// cell. The splits go in powers of two to twice the launcher's one-wave
/// count, plus that count itself.
#[must_use]
pub fn ring_candidates(g: AttnGeometry, rows: usize, sm_count: usize) -> Vec<Tactic> {
    let n_rep = g.hq / g.hkv.max(1);
    let mut out = Vec::new();
    for tg in (1..=n_rep.min(8)).filter(|t| n_rep.is_multiple_of(*t)) {
        let blocks = (g.hq / tg) * rows.max(1);
        let wave = (sm_count / blocks.max(1)).clamp(1, 256);
        let mut splits: Vec<usize> = Vec::new();
        let mut s = 1;
        while s <= (2 * wave).min(256) {
            splits.push(s);
            s *= 2;
        }
        if !splits.contains(&wave) {
            splits.push(wave);
        }
        for &sp in &splits {
            for narrow in [0i64, 1] {
                let w3s: &[i64] = if g.dim == 256 && narrow == 1 {
                    &[0, 1]
                } else {
                    &[-1]
                };
                for &w3 in w3s {
                    let label = format!(
                        "g{tg} s{sp} {}{}",
                        if narrow == 1 { "narrow" } else { "wide" },
                        match w3 {
                            1 => " w3",
                            0 => " w4",
                            _ => "",
                        }
                    );
                    out.push(Tactic::new(label, vec![tg as i64, sp as i64, narrow, w3]));
                }
            }
        }
    }
    out
}

/// Operands of one paged decode launch: `rows` rows of `ctx` visible tokens
/// in an FP8 pool, each row's pages consecutive.
struct RingWork {
    q: UniquePtr<MlxArray>,
    kp: UniquePtr<MlxArray>,
    vp: UniquePtr<MlxArray>,
    indices: UniquePtr<MlxArray>,
    indptr: UniquePtr<MlxArray>,
    last: UniquePtr<MlxArray>,
    first: UniquePtr<MlxArray>,
}

impl RingWork {
    fn new(g: AttnGeometry, rows: usize, ctx: usize) -> Option<Self> {
        let ppr = ctx.div_ceil(PAGE_SIZE);
        let total = rows * ppr;
        let mask = ffi::astype(&ffi::from_slice_i32(&[0x3f], &[1]), dtype::UINT8);
        let pool = |seed: u64| {
            let key = ffi::random_key(seed);
            let shape = [total as i32, PAGE_SIZE as i32, g.hkv as i32, g.dim as i32];
            // SAFETY: `key` outlives the call. Masking to 0x3f keeps every
            // byte a finite, non-negative E4M3 value (no NaN encodings).
            let bits = unsafe { ffi::random_bits(&shape, 1, &*key as *const MlxArray) };
            let p = ffi::bitwise_and(&bits, &mask);
            crate::eval(&p);
            p
        };
        let kp = pool(31 + ctx as u64);
        let vp = pool(32 + ctx as u64);
        let q = random_bf16(&[rows as i32, g.hq as i32, 1, g.dim as i32], 33);
        if !ffi::paged_decode_split_eligible(&q, &kp, &vp) {
            return None;
        }
        Some(Self {
            q,
            kp,
            vp,
            indices: i32_array(&(0..total as i32).collect::<Vec<_>>()),
            indptr: i32_array(
                &(0..=rows as i32)
                    .map(|i| i * ppr as i32)
                    .collect::<Vec<_>>(),
            ),
            last: i32_array(&vec![(ctx - (ppr - 1) * PAGE_SIZE) as i32; rows]),
            first: i32_array(&vec![0; rows]),
        })
    }

    fn launch(&self, scale: f32) -> Option<UniquePtr<MlxArray>> {
        ffi::paged_decode_split(
            &self.q,
            &self.kp,
            &self.vp,
            &self.indices,
            &self.indptr,
            &self.last,
            &self.first,
            scale,
        )
        .ok()
    }
}

/// The long context a ring cell also runs at: the table has no context axis,
/// so an entry must be bit-identical, and is timed, at both lengths.
#[must_use]
pub fn ring_long_context(ctx: usize) -> usize {
    (ctx * 8).clamp(4096, 32768).max(ctx)
}

fn tune_paged_ring(
    g: AttnGeometry,
    rows: usize,
    spec: &KernelTuneSpec,
    out: &mut Vec<KernelTactic>,
) -> Option<KernelTuneRow> {
    if !ffi::cuda_is_available() {
        return None;
    }
    let ctx = spec.context.max(1);
    let long = ring_long_context(ctx);
    let mut works = vec![RingWork::new(g, rows, ctx)?];
    if long > ctx {
        works.push(RingWork::new(g, rows, long)?);
    }
    let scale = 1.0 / (g.dim as f32).sqrt();
    let bucket = round_up_pow2(rows);
    let geo = geometry(g.hq / g.hkv.max(1), g.dim);
    let ops = [
        KernelOp::PagedRingGroup,
        KernelOp::PagedRingSplits,
        KernelOp::PagedRingNarrow,
        KernelOp::PagedRingW3,
    ];
    let apply = |t: &Tactic| {
        for (i, op) in ops.into_iter().enumerate() {
            set_tactic(op, geo, bucket, t.param(i).unwrap_or(-1) as i32);
        }
    };
    let check = || -> Option<Outputs> { works.iter().map(|w| w.launch(scale)).collect() };
    // Timed at the tuned context alone: summed with the long one, the long
    // context dominated and picked more splits, which served 1% slower at
    // eight rows of about 600 tokens.
    let launch = || -> Option<Outputs> { works[0].launch(scale).map(|o| vec![o]) };
    let sm = usize::try_from(ffi::paged_split_sm_count()).unwrap_or(132);
    let default = Tactic::new("rule", vec![-1, -1, -1, -1]);
    // The rule's own launch, read from the launcher: a candidate equal to it
    // is the default, not a rival to time (it would only measure the noise
    // between two captures).
    apply(&default);
    let mut plan = [0i32; 5];
    let n_rep = g.hq / g.hkv.max(1);
    let rule = ffi::paged_ring_plan(
        n_rep as i32,
        g.hq as i32,
        g.dim as i32,
        rows as i32,
        &mut plan,
    )
    .then(|| {
        let w3 = if g.dim == 256 && plan[2] == 1 {
            i64::from(plan[3])
        } else {
            -1
        };
        vec![
            i64::from(plan[0]),
            i64::from(plan[1]),
            i64::from(plan[2]),
            w3,
        ]
    });
    let candidates: Vec<Tactic> = ring_candidates(g, rows, sm)
        .into_iter()
        .filter(|t| rule.as_ref() != Some(&t.params))
        .collect();
    let (row, best) = run_cell(
        "paged_ring",
        format!("q{}/kv{}x{} ctx{ctx}+{long}", g.hq, g.hkv, g.dim),
        rows,
        candidates,
        default,
        &apply,
        &launch,
        &check,
        Admission::Exact,
        spec,
    )?;
    if let Some(t) = best {
        for (i, op) in ops.into_iter().enumerate() {
            let v = t.param(i)? as i32;
            if v >= 0 {
                out.push(KernelTactic::new(op, geo, bucket, v));
            }
        }
        apply(&t);
    }
    Some(row)
}

/// Tune every cell of `spec`, reporting each row as it finishes, and return
/// the table entries that beat the launchers' rules. The table is cleared
/// afterwards; the caller applies the entries where they are wanted.
pub fn tune_kernels(
    spec: &KernelTuneSpec,
    mut report: impl FnMut(&KernelTuneRow),
) -> Vec<KernelTactic> {
    crate::autotune::kernel_tactics::clear_tactics();
    let mut out = Vec::new();
    let mut seen = Vec::new();
    for &g in &spec.attention {
        if seen.contains(&g) {
            continue;
        }
        seen.push(g);
        for &r in &spec.decode_rows {
            if let Some(row) = tune_head_norm(g, r, false, spec, &mut out) {
                report(&row);
            }
        }
        for &r in &spec.prefill_rows {
            if let Some(row) = tune_head_norm(g, r, true, spec, &mut out) {
                report(&row);
            }
        }
        for &r in &spec.decode_rows {
            if let Some(row) = tune_paged_ring(g, r, spec, &mut out) {
                report(&row);
            }
        }
    }
    let mut seen_affine = Vec::new();
    for &a in &spec.affine {
        if seen_affine.contains(&(a.n, a.k)) {
            continue;
        }
        seen_affine.push((a.n, a.k));
        if let Some(row) = tune_affine_qmv(a, spec, &mut out) {
            report(&row);
        }
    }
    if let Some(w) = spec.norm_width {
        for &r in spec.decode_rows.iter().chain(&spec.prefill_rows) {
            if let Some(row) = tune_gemma_norm(w, r, spec, &mut out) {
                report(&row);
            }
        }
    }
    crate::autotune::kernel_tactics::clear_tactics();
    out
}
