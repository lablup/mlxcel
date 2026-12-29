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

//! `mlxcel tune`: offline kernel autotuning (issue #906).
//!
//! Profiles the tuning matrix for the ops registered in
//! [`mlxcel_core::autotune::ops`] and writes the winners to the persistent
//! tactic cache under `${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/autotune`. It
//! always profiles, so it works with `MLXCEL_AUTOTUNE` unset (the default);
//! the entries it writes take effect in later runs that set
//! `MLXCEL_AUTOTUNE=cache` or `MLXCEL_AUTOTUNE=1`.
//!
//! The paged-decode sweep is fully synthetic: the split-count optimum is a
//! launch-shape property (batch, heads, head dim, visible context), so the
//! sweep allocates pool tensors of the right shape rather than loading a
//! checkpoint. `--model` only reads `config.json` to take the head geometry
//! from a real architecture instead of the defaults; no weights are loaded.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Args;
use mlxcel_core::autotune::ops::cuda_kernel_knobs::{
    QmmShape, QmmTileOp, QmvMultirowOp, QmvShape, TILE_M_CAP_BLACKWELL,
};
use mlxcel_core::autotune::ops::paged_decode_splits::{DecodeShape, PagedDecodeSplitsOp};
use mlxcel_core::autotune::precision::QualityBudget;
use mlxcel_core::autotune::profile::{
    DEFAULT_MAX_REPS, DEFAULT_MIN_IMPROVEMENT, DEFAULT_REPS, DEFAULT_SAMPLE_BUDGET_US,
    DEFAULT_WARMUP, DEFAULT_WARMUP_BUDGET_US,
};
use mlxcel_core::autotune::{ProfileConfig, TacticStore, tune_and_store};
use mlxcel_core::{MlxArray, UniquePtr, eval, from_slice_i32, synchronize_default, zeros};

/// MLX f16 / f32 dtype ids.
const F16: i32 = 9;
const F32: i32 = 10;

/// Ops `mlxcel tune` knows how to profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum TuneOp {
    /// v1 paged-attention decode `NumSplits` launch shape (Metal + CUDA).
    PagedDecodeSplits,
    /// Blackwell qmm CTA `tile_m` (CUDA only, unvalidated).
    QmmTile,
    /// Multirow-qmv row-window ceiling (CUDA only, unvalidated).
    QmvMultirow,
}

impl TuneOp {
    fn label(self) -> &'static str {
        match self {
            TuneOp::PagedDecodeSplits => "paged-decode-splits",
            TuneOp::QmmTile => "qmm-tile",
            TuneOp::QmvMultirow => "qmv-multirow",
        }
    }

    fn is_cuda_only(self) -> bool {
        matches!(self, TuneOp::QmmTile | TuneOp::QmvMultirow)
    }
}

/// Flags that select what `--precision` excludes. The flags that belong to
/// `--precision` name them too, because clap drops a `requires` whose target
/// conflicts with a flag that is present.
const OTHER_MODES: [&str; 10] = [
    "serving",
    "kernels",
    "ops",
    "rocm_qmm",
    "rocm_qmm_exact",
    "show_profile",
    "knobs",
    "serve_args",
    "quick",
    "context",
];

#[derive(Args, Debug)]
pub(crate) struct TuneArgs {
    /// Ops to tune. Repeat the flag for several; omit to tune every op that
    /// the live backend supports.
    #[arg(long = "op", value_enum)]
    pub(crate) ops: Vec<TuneOp>,

    /// Print the tuning matrix, or the `--precision` plan, and exit without
    /// profiling.
    #[arg(long)]
    pub(crate) dry_run: bool,

    /// Model directory whose `config.json` supplies the head geometry for the
    /// paged-decode sweep (`head_dim`, `num_attention_heads`,
    /// `num_key_value_heads`). No weights are loaded.
    #[arg(long, short = 'm', value_name = "PATH")]
    pub(crate) model: Option<PathBuf>,

    /// Per-head dimension for the paged-decode sweep.
    #[arg(long, default_value = "128")]
    pub(crate) head_dim: i32,

    /// Query heads for the paged-decode sweep.
    #[arg(long, default_value = "32")]
    pub(crate) q_heads: i32,

    /// Key/value heads (GQA groups) for the paged-decode sweep.
    #[arg(long, default_value = "8")]
    pub(crate) kv_heads: i32,

    /// KV block size for the paged-decode sweep.
    #[arg(long, default_value = "32")]
    pub(crate) block_size: usize,

    /// Comma-separated batch sizes to sweep.
    #[arg(long, default_value = "1,2,4,8")]
    pub(crate) batch_sizes: String,

    /// Comma-separated visible context lengths to sweep.
    #[arg(long, default_value = "1024,4096,16384")]
    pub(crate) context_lengths: String,

    /// Minimum untimed warmup repetitions per candidate, capped by `--max-reps`.
    #[arg(long, default_value_t = DEFAULT_WARMUP)]
    pub(crate) warmup: usize,

    /// Wall-clock warmup per candidate, milliseconds. Warmup runs past
    /// `--warmup` until this elapses or `--max-reps` is reached, which is what
    /// brings the GPU to a steady clock before anything is recorded.
    #[arg(long, default_value_t = DEFAULT_WARMUP_BUDGET_US / 1000.0)]
    pub(crate) warmup_ms: f64,

    /// Minimum timed repetitions per candidate; the median is the candidate's
    /// score. The determinism guard wants at least 5.
    #[arg(long, default_value_t = DEFAULT_REPS)]
    pub(crate) reps: usize,

    /// Ceiling on the adaptively-grown repetition count.
    #[arg(long, default_value_t = DEFAULT_MAX_REPS)]
    pub(crate) max_reps: usize,

    /// Wall-clock sampling budget per candidate, milliseconds. Repetitions
    /// scale as `budget / per-launch cost`, so cheap cells (the noisy ones) get
    /// many more samples than expensive ones.
    #[arg(long, default_value_t = DEFAULT_SAMPLE_BUDGET_US / 1000.0)]
    pub(crate) sample_ms: f64,

    /// Floor on the relative win over the default a candidate must clear to be
    /// selected (0.02 = 2%). The effective threshold is the larger of this and
    /// the measured spread of the two medians being compared, so a noisy host
    /// converges back to today's behavior instead of to a coin flip.
    #[arg(long, default_value_t = DEFAULT_MIN_IMPROVEMENT)]
    pub(crate) min_improvement: f64,

    /// CTA `tile_m` ceiling the qmm sweep tunes within. Must match the cap the
    /// running binary's `make_cta_tiler` applies, otherwise the entry this
    /// writes will not be found at startup.
    #[arg(long, default_value_t = TILE_M_CAP_BLACKWELL)]
    pub(crate) qmm_tile_cap: i64,

    /// Tune the process-wide serving knobs end to end instead of kernel
    /// tactics: serve `-m` once per candidate under a built-in load and write
    /// the winning set as a tuning profile that later starts apply on their
    /// own. Loads the weights once per candidate.
    #[arg(long)]
    pub(crate) serving: bool,

    /// Measure per-row-bucket launch tactics of the in-tree CUDA kernels
    /// (head norm blocks, FP8 paged decode ring launch, Gemma norm layout,
    /// affine 4-bit matrix-vector block layout) for `-m`'s shapes, up to `--parallel` decode rows, and write them into
    /// the tuning profile. Wave32 HIP tunes head blocks with
    /// `MLXCEL_HEAD_NORM_ROPE=1`. Reads only `config.json`.
    #[arg(long)]
    pub(crate) kernels: bool,

    /// Compare CUDA FP4 activation precision on checkpoint projection sizes.
    /// Print JSON evidence and candidates for quality evaluation only.
    #[arg(long, requires = "kernels", conflicts_with_all = ["serving", "rocm_qmm", "precision", "show_profile", "ops"])]
    pub(crate) fp4_crossover: bool,

    /// Internal, untimed dispatch witness for the FP4 comparison.
    #[arg(long, hide = true, requires = "fp4_crossover")]
    pub(crate) fp4_probe: bool,

    /// Tune ROCm BF16 quantized matmul routes separately from normalization.
    /// The quick pass uses one projection and the exact --parallel row count.
    #[arg(long, requires = "kernels", conflicts_with = "serving")]
    pub(crate) rocm_qmm: bool,

    /// `--rocm-qmm`: keep only routes whose output is bit-identical to the
    /// built-in rule. By default a faster route that changes the BF16 rounding
    /// is admitted when it is at least as accurate as the rule against the
    /// exact float32 product (see docs/tuning-profiles.md).
    #[arg(long, requires = "rocm_qmm")]
    pub(crate) rocm_qmm_exact: bool,

    /// `--kernels`: visible context per row for the paged decode cells
    /// (default: `--input-len` + `--output-len` / 2).
    #[arg(long)]
    pub(crate) context: Option<usize>,

    /// `--kernels`: shorter sampling per candidate (about a quarter of the
    /// default budget), for a first look.
    #[arg(long)]
    pub(crate) quick: bool,

    /// Search FP4 activation precision for `-m` within a quality budget. The
    /// flag itself is the consent to change arithmetic, so `--include-numeric`
    /// is not needed. This build plans the search (`--dry-run`) but cannot run
    /// it yet.
    #[arg(
        long,
        requires = "model",
        conflicts_with_all = OTHER_MODES
    )]
    pub(crate) precision: bool,

    /// `--precision`: largest perplexity increase over W4A16 to accept, as a
    /// percentage with its sign, e.g. `2%`. There is no default.
    #[arg(
        long,
        value_name = "PERCENT",
        requires = "precision",
        conflicts_with_all = OTHER_MODES,
        allow_hyphen_values = true,
        value_parser = super::tune_precision::parse_ppl_budget
    )]
    pub(crate) max_ppl_increase: Option<QualityBudget>,

    /// `--precision`: local UTF-8 text the quality of every candidate is
    /// measured on. There is no default; profiles record only its hash.
    #[arg(
        long,
        value_name = "FILE",
        requires = "precision",
        conflicts_with_all = OTHER_MODES
    )]
    pub(crate) eval_corpus: Option<PathBuf>,

    /// `--precision`: most candidates to measure, 1 to 256 (default 16). The
    /// two baseline runs are not counted.
    #[arg(
        long,
        value_name = "N",
        requires = "precision",
        conflicts_with_all = OTHER_MODES,
        value_parser = clap::value_parser!(u32).range(1..=256)
    )]
    pub(crate) max_trials: Option<u32>,

    /// `--precision`: what to improve (default: latency with one client,
    /// throughput with more).
    #[arg(
        long,
        value_enum,
        requires = "precision",
        conflicts_with_all = OTHER_MODES
    )]
    pub(crate) objective: Option<super::tune_precision::ObjectiveArg>,

    /// Print the tuning profile a start with `-m` would apply on this device
    /// (and the candidates it was chosen from), then exit.
    #[arg(long)]
    pub(crate) show_profile: bool,

    /// `--serving`: the server's `--parallel`.
    #[arg(long, default_value_t = 16)]
    pub(crate) parallel: u32,

    /// `--serving`: the server's `--ctx-size`.
    #[arg(long, default_value_t = 32768)]
    pub(crate) ctx_size: u32,

    /// `--serving` / `--precision`: concurrent clients (default: `--parallel`).
    #[arg(long)]
    pub(crate) clients: Option<u32>,

    /// `--serving` / `--precision`: measured requests per candidate (default:
    /// 2 x clients).
    #[arg(long)]
    pub(crate) prompts: Option<u32>,

    /// `--serving` / `--precision`: approximate prompt length in tokens.
    #[arg(long, default_value_t = 512)]
    pub(crate) input_len: u32,

    /// `--serving` / `--precision`: generated tokens per request.
    #[arg(long, default_value_t = 128)]
    pub(crate) output_len: u32,

    /// `--serving`: search only these knobs (repeatable); default every knob
    /// that applies to the device and checkpoint.
    #[arg(long = "knob", value_name = "NAME")]
    pub(crate) knobs: Vec<String>,

    /// `--serving` / `--kernels`: also search knobs and launch tactics that
    /// change arithmetic (split counts, reduction order), not only speed.
    #[arg(long)]
    pub(crate) include_numeric: bool,

    /// `--serving`: relative throughput gain a value must clear to be kept.
    #[arg(long, default_value_t = 0.015)]
    pub(crate) min_gain: f64,

    /// `--serving` / `--kernels` / `--precision`: where to write the profile (default: the user tuning
    /// directory under the cache root).
    #[arg(long, value_name = "PATH")]
    pub(crate) output: Option<PathBuf>,

    /// `--serving`: extra argument for every `mlxcel serve` child
    /// (repeatable), e.g. `--serve-arg=--cache-type-k --serve-arg=fp8`.
    #[arg(long = "serve-arg", value_name = "ARG", allow_hyphen_values = true)]
    pub(crate) serve_args: Vec<String>,

    /// `--serving`: port for the child servers.
    #[arg(long, default_value_t = 18799)]
    pub(crate) port: u16,
}

impl TuneArgs {
    pub(crate) fn concurrency(&self) -> u32 {
        self.clients.unwrap_or(self.parallel).max(1)
    }

    pub(crate) fn prompts(&self) -> u32 {
        self.prompts.unwrap_or(2 * self.concurrency()).max(1)
    }

    pub(crate) fn profile_config(&self) -> ProfileConfig {
        ProfileConfig {
            warmup: self.warmup,
            warmup_budget_us: self.warmup_ms * 1000.0,
            // The determinism guard is documented as median-of-5-or-more, so a
            // lower floor is refused rather than honored.
            reps: self.reps.max(DEFAULT_REPS),
            max_reps: self.max_reps,
            sample_budget_us: self.sample_ms * 1000.0,
            min_improvement: self.min_improvement,
        }
        .sanitized()
    }

    /// Ops to run: the explicit selection, or every op the backend supports.
    fn selected_ops(&self) -> Vec<TuneOp> {
        if !self.ops.is_empty() {
            let mut ops = self.ops.clone();
            ops.dedup();
            return ops;
        }
        let mut ops = vec![TuneOp::PagedDecodeSplits];
        if mlxcel_core::cuda_is_available() {
            ops.push(TuneOp::QmmTile);
            ops.push(TuneOp::QmvMultirow);
        }
        ops
    }
}

/// Parse a comma-separated list of positive `usize` values.
pub(crate) fn parse_usize_list(s: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for token in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let v: usize = token
            .parse()
            .with_context(|| format!("invalid list value {token:?}"))?;
        if v == 0 {
            anyhow::bail!("list values must be positive, got {token:?}");
        }
        out.push(v);
    }
    if out.is_empty() {
        anyhow::bail!("list must contain at least one positive value");
    }
    Ok(out)
}

/// Head geometry for the paged-decode sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeadGeometry {
    pub(crate) head_dim: i32,
    pub(crate) q_heads: i32,
    pub(crate) kv_heads: i32,
}

/// Read the head geometry out of a checkpoint `config.json`.
///
/// Falls back to the caller's defaults for any field the config omits, so a
/// config without an explicit `head_dim` (the common case, where it is
/// `hidden_size / num_attention_heads`) still yields a usable geometry.
pub(crate) fn head_geometry_from_config(
    config: &serde_json::Value,
    fallback: HeadGeometry,
) -> HeadGeometry {
    let as_i32 = |key: &str| {
        config
            .get(key)
            .and_then(serde_json::Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
    };
    let q_heads_cfg = as_i32("num_attention_heads");
    let q_heads = q_heads_cfg.unwrap_or(fallback.q_heads);
    // A config that names attention heads but not KV heads is multi-head
    // attention, so KV heads equal query heads. A config that names neither
    // says nothing at all, so the caller's fallback stands.
    let kv_heads = as_i32("num_key_value_heads")
        .or(q_heads_cfg)
        .unwrap_or(fallback.kv_heads);
    let head_dim = as_i32("head_dim")
        .or_else(|| {
            let hidden = as_i32("hidden_size")?;
            if q_heads > 0 {
                Some(hidden / q_heads)
            } else {
                None
            }
        })
        .unwrap_or(fallback.head_dim);
    HeadGeometry {
        head_dim: head_dim.max(1),
        q_heads: q_heads.max(1),
        kv_heads: kv_heads.max(1),
    }
}

fn load_head_geometry(model: &Path, fallback: HeadGeometry) -> Result<HeadGeometry> {
    let path = model.join("config.json");
    let raw =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let raw = mlxcel::models::sanitize_config_json(&raw);
    let config: serde_json::Value =
        serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
    // VLM checkpoints nest the language model's geometry.
    let node = config
        .get("text_config")
        .or_else(|| config.get("language_config"))
        .unwrap_or(&config);
    Ok(head_geometry_from_config(node, fallback))
}

/// Synthetic pool + block-table operands for one paged-decode launch shape.
struct DecodeWorkload {
    q: UniquePtr<MlxArray>,
    pool_k: UniquePtr<MlxArray>,
    pool_v: UniquePtr<MlxArray>,
    rows: UniquePtr<MlxArray>,
    row_offsets: UniquePtr<MlxArray>,
    logical_starts: UniquePtr<MlxArray>,
    visible_lens: UniquePtr<MlxArray>,
}

/// Physical pool rows for a `(batch, blocks-per-sequence)` sweep cell.
///
/// Reverse order over a pool with 2x slack, so the rows a sequence reads are
/// genuinely scattered. Matching `examples/page_gather_microbench.rs` keeps the
/// tuned access pattern comparable with the microbench numbers.
pub(crate) fn scattered_rows(batch: usize, blocks_per_seq: usize) -> Vec<i32> {
    let total = batch * blocks_per_seq;
    let pool = total * 2;
    (0..total).map(|i| (pool - 1 - i) as i32).collect()
}

/// `row_offsets[b]` is the start of sequence `b`'s rows; length `batch + 1`.
pub(crate) fn row_offsets_for(batch: usize, blocks_per_seq: usize) -> Vec<i32> {
    (0..=batch).map(|b| (b * blocks_per_seq) as i32).collect()
}

fn build_decode_workload(
    geom: HeadGeometry,
    batch: usize,
    context: usize,
    block_size: usize,
) -> DecodeWorkload {
    let blocks_per_seq = context.div_ceil(block_size);
    let pool_blocks = (batch * blocks_per_seq * 2).max(1) as i32;
    let bs = block_size as i32;

    let q = zeros(&[batch as i32, geom.q_heads, 1, geom.head_dim], F32);
    let pool_k = zeros(&[pool_blocks, bs, geom.kv_heads, geom.head_dim], F16);
    let pool_v = zeros(&[pool_blocks, bs, geom.kv_heads, geom.head_dim], F16);

    let rows_vec = scattered_rows(batch, blocks_per_seq);
    let rows = from_slice_i32(&rows_vec, &[rows_vec.len() as i32]);
    let offsets_vec = row_offsets_for(batch, blocks_per_seq);
    let row_offsets = from_slice_i32(&offsets_vec, &[offsets_vec.len() as i32]);
    let starts_vec = vec![0i32; batch];
    let logical_starts = from_slice_i32(&starts_vec, &[batch as i32]);
    let lens_vec = vec![context as i32; batch];
    let visible_lens = from_slice_i32(&lens_vec, &[batch as i32]);

    for arr in [
        &q,
        &pool_k,
        &pool_v,
        &rows,
        &row_offsets,
        &logical_starts,
        &visible_lens,
    ] {
        eval(arr);
    }
    synchronize_default();

    DecodeWorkload {
        q,
        pool_k,
        pool_v,
        rows,
        row_offsets,
        logical_starts,
        visible_lens,
    }
}

fn tune_paged_decode(args: &TuneArgs, store: &TacticStore, geom: HeadGeometry) -> Result<()> {
    let batches = parse_usize_list(&args.batch_sizes)?;
    let contexts = parse_usize_list(&args.context_lengths)?;
    println!(
        "paged-decode-splits: head_dim={} q_heads={} kv_heads={} block_size={}",
        geom.head_dim, geom.q_heads, geom.kv_heads, args.block_size
    );
    // `spread` is the selection's relative sample dispersion and `guard` the
    // improvement it had to clear (min_improvement, or the combined spread when
    // that is larger). A row whose guard dwarfs its speedup was decided by the
    // noise floor, not by the kernel.
    println!(
        "  {:>6} {:>8} | {:>12} {:>13} {:>9} {:>7} {:>5} {:>7} {:>8}",
        "batch", "context", "default", "selected", "best_us", "spread", "reps", "guard", "speedup"
    );

    for &batch in &batches {
        for &context in &contexts {
            if args.dry_run {
                println!("  {batch:>6} {context:>8} | (dry run)");
                continue;
            }
            let w = build_decode_workload(geom, batch, context, args.block_size);
            let shape = DecodeShape {
                batch,
                q_heads: geom.q_heads,
                kv_heads: geom.kv_heads,
                head_dim: geom.head_dim,
                context,
            };
            let op = PagedDecodeSplitsOp::new(
                &w.q,
                &w.pool_k,
                &w.pool_v,
                &w.rows,
                &w.row_offsets,
                &w.logical_starts,
                &w.visible_lens,
                1.0 / (geom.head_dim as f32).sqrt(),
                shape,
            );
            match tune_and_store(&op, store, args.profile_config()) {
                Some((_, record, result)) => println!(
                    "  {batch:>6} {context:>8} | {:>12} {:>13} {:>9.1} {:>6.1}% {:>5} {:>6.1}% {:>8}",
                    result
                        .default_us
                        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.1}us")),
                    record.tactic.label,
                    record.latency_us,
                    record.spread * 100.0,
                    record.reps,
                    record.required_improvement * 100.0,
                    result
                        .speedup_over_default()
                        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}x")),
                ),
                None => println!("  {batch:>6} {context:>8} | skipped (no usable measurement)"),
            }
        }
    }
    Ok(())
}

fn tune_qmm_tile(args: &TuneArgs, store: &TacticStore) -> Result<()> {
    let shape = QmmShape::canonical();
    println!(
        "qmm-tile (UNVALIDATED, CUDA only): m={} n={} k={} cap={}",
        shape.m, shape.n, shape.k, args.qmm_tile_cap
    );
    if args.dry_run {
        return Ok(());
    }
    let op = QmmTileOp::new(shape, args.qmm_tile_cap).with_workload();
    report(tune_and_store(&op, store, args.profile_config()));
    Ok(())
}

fn tune_qmv_multirow(args: &TuneArgs, store: &TacticStore) -> Result<()> {
    let shape = QmvShape::canonical();
    println!(
        "qmv-multirow (UNVALIDATED, CUDA only): n={} k={} total_rows={}",
        shape.n, shape.k, shape.total_rows
    );
    if args.dry_run {
        return Ok(());
    }
    let op = QmvMultirowOp::new(shape).with_workload();
    report(tune_and_store(&op, store, args.profile_config()));
    Ok(())
}

fn report(
    outcome: Option<(
        mlxcel_core::autotune::TuneKey,
        mlxcel_core::autotune::TacticRecord,
        mlxcel_core::autotune::ProfileResult,
    )>,
) {
    match outcome {
        Some((key, record, result)) => println!(
            "  {} -> {} ({:.1}us +/-{:.1}% over {} reps, guard {:.1}%, speedup {})",
            key.display(),
            record.tactic.label,
            record.latency_us,
            record.spread * 100.0,
            record.reps,
            record.required_improvement * 100.0,
            result
                .speedup_over_default()
                .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}x")),
        ),
        None => println!("  skipped (env override set, or no usable measurement)"),
    }
}

/// Entry point for `mlxcel tune`.
pub(crate) fn run_tune(args: TuneArgs) -> Result<()> {
    if args.show_profile {
        return show_profile(args.model.as_deref());
    }
    if args.precision {
        return super::tune_precision::run_precision_tune(&args);
    }
    if args.serving {
        return super::tune_serving::run_serving_tune(&args);
    }
    if args.kernels {
        return super::tune_kernels::run_kernel_tune(&args);
    }
    let store = TacticStore::from_cache_root();
    match store.dir() {
        Some(dir) => println!("autotune cache: {}", dir.display()),
        None => println!(
            "autotune cache: unavailable (no resolvable cache root); results will not persist"
        ),
    }
    let cfg = args.profile_config();
    println!(
        "profile: warmup>={} capped@{} ({:.0}ms) reps {}..{} ({:.0}ms budget) min_improvement={:.3} (+ measured spread)",
        cfg.warmup,
        cfg.max_reps,
        cfg.warmup_budget_us / 1000.0,
        cfg.reps,
        cfg.max_reps,
        cfg.sample_budget_us / 1000.0,
        cfg.min_improvement
    );

    let fallback = HeadGeometry {
        head_dim: args.head_dim,
        q_heads: args.q_heads,
        kv_heads: args.kv_heads,
    };
    let geom = match args.model.as_deref() {
        Some(path) => load_head_geometry(path, fallback)?,
        None => fallback,
    };

    for op in args.selected_ops() {
        if op.is_cuda_only() && !mlxcel_core::cuda_is_available() {
            println!("{}: skipped (CUDA backend not available)", op.label());
            continue;
        }
        match op {
            TuneOp::PagedDecodeSplits => tune_paged_decode(&args, &store, geom)?,
            TuneOp::QmmTile => tune_qmm_tile(&args, &store)?,
            TuneOp::QmvMultirow => tune_qmv_multirow(&args, &store)?,
        }
    }
    println!("done. Set MLXCEL_AUTOTUNE=cache (or 1) to consume these tactics at runtime.");
    Ok(())
}

/// `mlxcel tune --show-profile`: every visible profile that matches, and the
/// one a start would apply.
fn show_profile(model: Option<&Path>) -> Result<()> {
    use mlxcel_core::autotune::catalog::{
        DeviceSignature, ModelSignature, collect_profiles, plan_env, select_profile,
    };
    use mlxcel_core::autotune::profile_file::printable;
    let device = DeviceSignature::current();
    let sig = model
        .and_then(ModelSignature::from_model_dir)
        .unwrap_or_default();
    println!(
        "device: {} ({})",
        device.name,
        device.arch.as_deref().unwrap_or("?")
    );
    println!(
        "model:  {} {} {} layers x {}",
        printable(&sig.model_type),
        printable(&sig.quantization),
        sig.num_hidden_layers,
        sig.hidden_size
    );
    let (profiles, errors) = collect_profiles(model);
    for e in errors {
        println!("unreadable: {}", printable(&e));
    }
    for (source, p) in &profiles {
        if let Some(score) = p.match_score(&device, &sig) {
            let line = format!("match ({score} fields): '{}' from {source}", p.name);
            println!("{}", printable(&line));
        }
    }
    match select_profile(profiles, &device, &sig) {
        Some((source, p)) => {
            let plan = plan_env(&p, &device, &sig, |n| std::env::var_os(n).is_some());
            println!(
                "{}",
                printable(&format!("applies: '{}' from {source}", p.name))
            );
            for (k, v) in plan.set {
                println!("  {k}={v}");
            }
            for s in plan.skipped {
                println!("  skipped {s:?}");
            }
        }
        None => println!("applies: none (built-in defaults)"),
    }
    if let Some(model) = model {
        for line in precision_lines(model) {
            println!("{line}");
        }
    }
    Ok(())
}

/// The precision entry for a start of `model` with an fp16 KV cache, no
/// adapter and this environment, or why there is none. Reads the weights
/// when an entry fits the checkpoint and their digests are not cached, also
/// when it is for another KV cache, so that a start finds the digests.
fn precision_lines(model: &Path) -> Vec<String> {
    use mlxcel_core::autotune::precision::{
        DigestCache, ExecutionIdentity, KvStorage, PrecisionLookup, ProcessSetup, WeightHashing,
        lookup_precision,
    };
    use mlxcel_core::autotune::profile_file::printable;
    use mlxcel_core::cache::{BatchKvQuantConfig, KVCacheMode};
    use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
    let setup = ProcessSetup {
        kv: KvStorage::resolve(KVCacheMode::Fp16, &BatchKvQuantConfig::default()),
        changes_model_at_load: false,
    };
    let execution = match ExecutionIdentity::current(&setup) {
        Ok(execution) => execution,
        // Without a CUDA device there is no FP4 precision to choose.
        Err(_) if gpu_backend_kind() != GpuBackendKind::Cuda => return Vec::new(),
        Err(e) => return vec![format!("precision: none ({e})")],
    };
    const FOR: &str = "precision for fp16 KV without adapters";
    let (mut lines, findings) = match lookup_precision(&PrecisionLookup {
        model_dir: model,
        adapters: &[],
        execution: &execution,
        digests: &DigestCache::from_cache_root(),
        hashing: WeightHashing::HashMissing,
    }) {
        Ok(found) => {
            let candidate = serde_json::to_string(&found.candidate).unwrap_or_default();
            (
                vec![
                    printable(&format!("{FOR}: {candidate} from {}", found.source)),
                    "  measured and valid here, but no start applies precision entries yet".into(),
                ],
                found.findings,
            )
        }
        Err(refusal) => (vec![format!("{FOR}: none ({refusal})")], refusal.findings),
    };
    lines.extend(findings.iter().map(|f| format!("  not used: {f}")));
    lines
}

#[cfg(test)]
#[path = "tune_tests.rs"]
mod tune_tests;
