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

//! Minimal StableHLO text builder.
//!
//! Tracks SSA value names and their tensor types, and exposes one method per
//! StableHLO op we need. Each method emits one textual line into the function
//! body and returns a typed `Val` handle, so the model code reads like ordinary
//! tensor algebra while the builder owns name generation and type bookkeeping.
//!
//! The op spellings mirror exactly what `jax.export` emitted in
//! `spike/openxla/artifacts/decode_step.stablehlo.mlir`, which `iree-compile`
//! already parses as text, so every form here is known-good for that toolchain.

use std::fmt::Write as _;

use mlxcel_model_spec::quant::{
    NVFP4_GLOBAL_SCALE_ENCODING, QuantMode, QuantSpec, e8m0_to_f32, f8_e4m3_to_f32, fp4_e2m1_to_f32,
};

use super::gemma3n::{checked_native_i32_dim, checked_native_i32_product};

/// Tensor type: shape plus element type ("f32" | "i32" | "i1").
#[derive(Clone, Debug)]
pub struct Ty {
    pub shape: Vec<usize>,
    pub elt: &'static str,
}

impl Ty {
    pub fn new(shape: Vec<usize>, elt: &'static str) -> Self {
        Ty { shape, elt }
    }
    pub fn f32(shape: Vec<usize>) -> Self {
        Ty::new(shape, "f32")
    }
    pub fn scalar(elt: &'static str) -> Self {
        Ty::new(vec![], elt)
    }
    pub fn render(&self) -> String {
        if self.shape.is_empty() {
            format!("tensor<{}>", self.elt)
        } else {
            let dims: Vec<String> = self.shape.iter().map(|d| d.to_string()).collect();
            format!("tensor<{}x{}>", dims.join("x"), self.elt)
        }
    }
}

/// A typed SSA value handle (e.g. `%42 : tensor<2048xf32>`).
#[derive(Clone, Debug)]
pub struct Val {
    pub name: String,
    pub ty: Ty,
}

fn native_dispatch_i32(name: &str, value: usize) -> i32 {
    checked_native_i32_dim(name, value).unwrap_or_else(|error| panic!("{error}"))
}

fn native_dispatch_length(name: &str, dims: &[usize]) -> (usize, i32) {
    let value = checked_native_i32_product(name, dims).unwrap_or_else(|error| panic!("{error}"));
    (value as usize, value)
}

/// Contraction (matmul) input precision. `F32` is the default (unchanged
/// behavior). `F16` / `Bf16` demote the f32 inputs of every `dot_general` to the
/// narrow type while keeping the f32 accumulate and output, so only the matmuls
/// change and the sensitive elementwise ops (norm, softmax, RoPE) stay f32. This
/// is authored in the graph (portable to every IREE target), matching
/// `--iree-global-opt-demote-contraction-inputs-type=f16`. A blanket f32->f16 of
/// the whole program is deliberately NOT done (it regressed norm/softmax/accum).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Precision {
    #[default]
    F32,
    F16,
    Bf16,
}

impl Precision {
    /// The narrow element type contraction inputs are demoted to, or `None` for
    /// f32 (no demotion). Also the storage type of the single-sequence decode KV
    /// cache (issue #2886), which is read only through the contractions.
    pub(crate) fn dot_elt(self) -> Option<&'static str> {
        match self {
            Precision::F32 => None,
            Precision::F16 => Some("f16"),
            Precision::Bf16 => Some("bf16"),
        }
    }
}

/// The explicit `MLXCEL_XLA_PRECISION` override (`f16` / `bf16`), or `None` when
/// unset / unrecognized (so the per-device default applies).
#[must_use]
pub fn precision_env_override() -> Option<Precision> {
    match std::env::var("MLXCEL_XLA_PRECISION")
        .as_deref()
        .map(str::trim)
    {
        Ok("f16") => Some(Precision::F16),
        Ok("bf16") => Some(Precision::Bf16),
        // `f32` is an explicit override too, so it forces f32 even on a GPU device
        // whose default is f16. Only an unset / unrecognized value falls through
        // to the per-device default.
        Ok("f32") => Some(Precision::F32),
        _ => None,
    }
}

/// The contraction precision, honoring `MLXCEL_XLA_PRECISION` else f32. Used where
/// no HAL device is in scope (e.g. the emitter's byte-exact regression tests).
#[must_use]
pub fn precision_from_env() -> Precision {
    precision_env_override().unwrap_or(Precision::F32)
}

/// Whether to keep MLX-quantized weights packed and dequantize them IN THE GRAPH
/// (issue #516: resident packed `ui32` + its own scales/biases, unpacked via
/// [`Builder::dequant_affine`]) instead of dequantizing them to f32 at load. Off by
/// default, since the load-time dequant is the proven, device-agnostic path;
/// `MLXCEL_XLA_QUANT=packed` opts in. Read at emit time (like the precision env)
/// AND by the loader (`iree.rs`), so the uploaded buffers match the emitted args.
/// A no-op on an unquantized checkpoint (`config.quantization` is `None`), so it
/// never perturbs the f32 goldens. The bandwidth payoff is int-native-target
/// specific; on a compute-bound GPU it verifies token-exactness (ADR 0004).
#[must_use]
pub fn quant_in_graph() -> bool {
    matches!(std::env::var("MLXCEL_XLA_QUANT").as_deref(), Ok("packed"))
}

/// Environment switch for the packed MoE expert bank (issue #3585): `packed`
/// keeps it packed, `dequant` dequantizes it at load. Unset, the device default
/// applies ([`packed_experts_default`]).
pub const PACKED_EXPERTS_ENV: &str = "MLXCEL_XLA_QUANT_EXPERTS";

/// Whether a quantized MoE checkpoint keeps its expert bank packed by default on
/// `device` (issue #3585): yes on CUDA, HIP and the CPU targets, where the packed
/// in-graph dequant runs. Not on Metal, whose HAL driver faults on the packed
/// dequant command buffers (issue #613), so Metal keeps the dequant-at-load bank.
#[must_use]
pub fn packed_experts_default(device: &str) -> bool {
    device != "metal"
}

/// Whether the loader should try to keep a quantized MoE expert bank packed on
/// `device` (issue #3585), given the raw [`PACKED_EXPERTS_ENV`] value. An
/// explicit `packed` never overrides the Metal exclusion; an unrecognised value
/// keeps the device default. The loader still falls back to the dequant-at-load
/// bank when the checkpoint's expert tensors are not all packed with one
/// metadata dtype.
#[must_use]
pub fn packed_experts_with_override(device: &str, raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some("packed") => packed_experts_default(device),
        Some("dequant") => false,
        _ => packed_experts_default(device),
    }
}

/// The default contraction precision for a HAL device when `MLXCEL_XLA_PRECISION`
/// is unset: `f16` on the GPU devices (`metal`, `cuda`, `hip`), whose runtimes and
/// the pinned iree-compile handle f16 well and where it is ~2x, and `f32` on the
/// CPU (`local-task` / `local-sync`), where f16 gains little and can round-trip
/// through f32 anyway. CUDA and HIP are never *auto*-selected as a device, but if
/// selected explicitly this is their default precision.
#[must_use]
pub fn default_precision(device: &str) -> Precision {
    if device == "metal" || device == "cuda" || device == "hip" {
        Precision::F16
    } else {
        Precision::F32
    }
}

/// The precision to emit for `device`: the `MLXCEL_XLA_PRECISION` override wins on
/// every device; otherwise the per-device default. Read once at graph emission; a
/// different value changes the MLIR, so the vmfb content-hash cache keys each
/// precision separately.
#[must_use]
pub fn resolve_precision(device: &str) -> Precision {
    precision_env_override().unwrap_or_else(|| default_precision(device))
}

/// Whether `precision` can lower on `device`'s IREE target. The `metal-spirv` GPU
/// target advertises no bf16 compute (`compute = fp32|fp16|int*`), so a bf16 graph
/// cannot lower there (issue #612). Every other device / precision pair lowers: bf16
/// is fine on CUDA and the CPU (`local-task` / `local-sync`) targets, and f16 / f32
/// lower everywhere. Pure (no env), so the guard logic is unit-testable directly.
pub(crate) fn precision_lowers_on(device: &str, precision: Precision) -> bool {
    !(device == "metal" && precision == Precision::Bf16)
}

/// Pure precision resolver with an optional explicit raw env override,
/// allowing unit tests to exercise all branches without process env mutation.
pub fn resolve_precision_checked_with_override(
    device: &str,
    raw_override: Option<&str>,
) -> Result<Precision, String> {
    if let Some(raw) = raw_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !matches!(trimmed, "f16" | "bf16" | "f32") {
            return Err(format!(
                "[compile] unsupported MLXCEL_XLA_PRECISION={raw:?} on device={device:?}: \
                 expected `f16`, `bf16`, or `f32`."
            ));
        }
    }
    let opt_precision = raw_override.and_then(|raw| match raw.trim() {
        "f16" => Some(Precision::F16),
        "bf16" => Some(Precision::Bf16),
        "f32" => Some(Precision::F32),
        _ => None,
    });
    let precision = opt_precision.unwrap_or_else(|| default_precision(device));
    if precision_lowers_on(device, precision) {
        Ok(precision)
    } else {
        Err(
            "MLXCEL_XLA_PRECISION=bf16 is not supported on the Metal target: the \
             metal-spirv GPU target has no bf16 compute, so the graph fails to \
             legalize. Use f16 (the Metal default) or f32."
                .to_string(),
        )
    }
}

/// [`resolve_precision`], but reject a precision the target cannot lower before it
/// reaches `iree-compile` (issue #612, found in #575). Without this, bf16 on Metal
/// fails deep inside `iree-compile` with an opaque `vector.bitcast` legalization
/// dump, after model load. Catch it at the emit/compile boundary and return an
/// actionable message pointing at f16 (the Metal default). bf16 is only ever the
/// explicit env override here (never a per-device default), so the message names it.
pub fn resolve_precision_checked(device: &str) -> Result<Precision, String> {
    let raw = std::env::var("MLXCEL_XLA_PRECISION").ok();
    resolve_precision_checked_with_override(device, raw.as_deref())
}

/// [`resolve_precision_checked_with_override`] for a config whose default is
/// pinned to F32 on every device (`pin_f32`: MLA, and recurrent state since
/// issue #3340). Only a recognised explicit override (`f16`, `bf16`, `f32`,
/// as in [`precision_env_override`]) replaces the pin; an unset or unrecognised
/// value keeps F32. Without the pin this is the ordinary checked resolver.
pub fn resolve_pinned_precision_with_override(
    device: &str,
    pin_f32: bool,
    raw_override: Option<&str>,
) -> Result<Precision, String> {
    let explicit = raw_override.is_some_and(|raw| matches!(raw.trim(), "f16" | "bf16" | "f32"));
    if pin_f32 && !explicit {
        Ok(Precision::F32)
    } else {
        resolve_precision_checked_with_override(device, raw_override)
    }
}

/// Whether a packed int8 in-graph-dequant build can execute on `device`.
/// `packed_active` is whether the packed path is actually taken (the config's
/// resolved `packed_args && supports_packed_quant()`, set by
/// `MLXCEL_XLA_QUANT=packed` or by the native GEMV). The metal HAL driver faults
/// at runtime on the packed prefill: the ui32-unpack + dequant command buffer fails
/// to execute (issue #613, `metal_device.m`, "Metal command buffer failed"), where
/// the same graph runs token-exact on CUDA. So packed does not run on `metal`; it
/// runs on CUDA and the CPU targets. Pure (no env / no Config), so it is unit-testable.
pub(crate) fn packed_runs_on(device: &str, packed_active: bool) -> bool {
    !(device == "metal" && packed_active)
}

/// Reject a packed int8 build the target cannot execute, before iree-compile and the
/// weight upload (issue #613). `packed_active` is the config's resolved
/// `packed_args && supports_packed_quant()`. On Metal the packed prefill faults with an opaque
/// Metal command-buffer error, and its memory-bandwidth win is un-demonstrable on the
/// compute-bound Metal decode anyway (ADR 0004), so fail fast with an actionable
/// message instead. Unaffected on CUDA / CPU, and a no-op when packed is not active.
pub fn check_packed_supported(device: &str, packed_active: bool) -> Result<(), String> {
    if packed_runs_on(device, packed_active) {
        Ok(())
    } else {
        Err(
            "MLXCEL_XLA_QUANT=packed is not supported on the Metal target: the packed \
             int8 dequant prefill faults at runtime on the metal HAL driver (Metal \
             command buffer error), and its bandwidth win is un-demonstrable on the \
             compute-bound Metal decode. Unset MLXCEL_XLA_QUANT to dequant at load, \
             or use the CUDA / HIP / CPU (local-task) target."
                .to_string(),
        )
    }
}

/// Validate an AMD GPU target identifier (e.g. `gfx1151`, `gfx1100`, `gfx942`,
/// `gfx90a`) for `--iree-rocm-target=<target>`.
fn validate_rocm_target(raw: Option<&str>) -> Result<String, String> {
    let target = raw.map(str::trim).unwrap_or("").to_ascii_lowercase();
    if target.is_empty() {
        return Err(
            "[compile] MLXCEL_XLA_DEVICE=hip requires MLXCEL_XLA_ROCM_TARGET \
             (for example `export MLXCEL_XLA_ROCM_TARGET=gfx1151`). Detect your \
             GPU ASIC with `rocminfo | grep -E 'Name:\\s+gfx'` or \
             `eval \"$(scripts/iree/setup-rocm.sh --env)\"`."
                .to_string(),
        );
    }
    if target.contains(',') || target.chars().any(char::is_whitespace) {
        return Err(format!(
            "[compile] ambiguous MLXCEL_XLA_ROCM_TARGET={target:?}: specify a \
             single AMD GPU architecture (for example `gfx1151`, `gfx1100`, or \
             `gfx942`). Check `rocminfo | grep -E 'Name:\\s+gfx'`."
        ));
    }
    let valid_gfx = target.strip_prefix("gfx").is_some_and(|rest| {
        rest.len() >= 3
            && rest
                .chars()
                .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit())
    });
    if !valid_gfx {
        return Err(format!(
            "[compile] invalid MLXCEL_XLA_ROCM_TARGET={target:?}: expected an \
             AMD GPU architecture identifier like `gfx1151`, `gfx1100`, or \
             `gfx942`. Check `rocminfo | grep -E 'Name:\\s+gfx'`."
        ));
    }
    Ok(target)
}

/// Pure `iree-compile` target-flag resolver for `device` with an explicit
/// `rocm_target` value (`MLXCEL_XLA_ROCM_TARGET`), allowing unit tests to
/// exercise every branch without mutating process environment variables.
pub fn target_flags_with_rocm_target(
    device: &str,
    rocm_target: Option<&str>,
) -> Result<Vec<String>, String> {
    if device == "cuda" {
        Ok(vec!["--iree-hal-target-device=cuda".to_string()])
    } else if device == "metal" {
        Ok(vec!["--iree-hal-target-device=metal".to_string()])
    } else if device == "hip" {
        let target = validate_rocm_target(rocm_target)?;
        Ok(vec![
            "--iree-hal-target-device=hip".to_string(),
            format!("--iree-rocm-target={target}"),
        ])
    } else if device.starts_with("local") {
        Ok(vec![
            "--iree-hal-target-device=local".to_string(),
            "--iree-hal-local-target-device-backends=llvm-cpu".to_string(),
        ])
    } else {
        Err(format!(
            "unsupported OpenXLA device {device:?}; use \"local-task\" (CPU), \
             \"metal\" (Apple Silicon GPU, macOS build), \"cuda\" (NVIDIA CUDA build), \
             or \"hip\" (AMD ROCm/HIP build)"
        ))
    }
}

#[derive(Clone, Copy)]
enum FloatCode {
    E2m1,
    E4m3,
    E8m0,
}

pub struct Builder {
    body: String,
    next: usize,
    precision: Precision,
    gemma3n_qmv: bool,
    projection_layout: ProjectionLayout,
    native_proj: bool,
    detach_shared_projections: bool,
    packed_operands: std::collections::HashMap<String, PackedOperand>,
    /// A value or scale lookup table per encoding, shared across all chunks.
    float_tables: [Option<Val>; 3],
}

/// The packed tensors behind a projection weight that the graph leaves packed
/// (issue #2889).
///
/// [`take_weight`] registers one of these in native-decode mode and returns a
/// placeholder `Val` standing for the logical projection; the layout-aware
/// linear helpers see the registration and emit the native GEMV dispatch
/// instead of a `dot_general`. The placeholder must never reach any other op.
#[derive(Clone, Debug)]
pub struct PackedOperand {
    pub packed: Val,
    pub scales: Val,
    pub biases: Val,
    /// Output width (the checkpoint's `out` axis).
    pub out: usize,
    /// Contraction width (`in`).
    pub input: usize,
}

/// Layout a graph declares for projection weights (issue #2859).
///
/// The best layout depends on the graph shape, not on the model: IREE lowers a
/// single-row contraction against `[out, in]` into a separate full-weight
/// transpose plus a vecmat (slow), but the same contraction at the ragged
/// decode's row count into one transposed-B matmul (fast). The converse holds
/// for the pre-transposed layout. The single-sequence session therefore loads
/// [`ProjectionLayout::InOut`] and the continuous-batching engine keeps
/// [`ProjectionLayout::OutIn`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProjectionLayout {
    /// The checkpoint's `[out, in]` layout, uploaded unchanged.
    #[default]
    OutIn,
    /// `[in, out]`, transposed once by the loader at upload.
    InOut,
}

/// Chunk width for the two-stage argmax (issue #2873), or `None` to keep the
/// single rank-1 reduce.
///
/// The first stage reduces rowwise over `width` elements and the second over
/// `chunks`, so the width is the largest power of two up to 512 that divides the
/// vocabulary. Vocabularies below 4096 keep the unsplit form (the split costs
/// more than it saves there), and an odd vocabulary has no width above one.
fn argmax_chunk_width(vocab: usize) -> Option<usize> {
    if vocab < 4096 {
        return None;
    }
    let mut width = 1;
    while width * 2 <= 512 && vocab.is_multiple_of(width * 2) {
        width *= 2;
    }
    (width >= 32 && vocab / width >= 2).then_some(width)
}

fn dims_list(d: &[usize]) -> String {
    let parts: Vec<String> = d.iter().map(|x| x.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

/// f32 -> MLIR scalar hex literal (big-endian bit pattern), exact and unambiguous.
pub fn f32_hex(x: f32) -> String {
    format!("0x{:08X}", x.to_bits())
}

/// f32 slice -> MLIR dense blob hex (little-endian raw bytes), matching JAX output.
pub fn f32_blob(data: &[f32]) -> String {
    let mut s = String::with_capacity(data.len() * 8);
    for &x in data {
        for b in x.to_le_bytes() {
            let _ = write!(s, "{:02X}", b);
        }
    }
    s
}

impl Builder {
    pub fn new() -> Self {
        Builder {
            body: String::new(),
            next: 0,
            precision: Precision::F32,
            gemma3n_qmv: false,
            projection_layout: ProjectionLayout::OutIn,
            native_proj: false,
            detach_shared_projections: false,
            packed_operands: std::collections::HashMap::new(),
            float_tables: [None, None, None],
        }
    }

    /// Run projections from packed 4-bit weights through the native GEMV
    /// dispatch instead of dequantizing them in the graph (issues #2889, #2922).
    /// The single-sequence and ragged decode graphs set this; the prefill graphs
    /// leave it off, so their packed operands dequantize in the graph.
    #[must_use]
    pub fn with_native_proj(mut self, native: bool) -> Self {
        self.native_proj = native;
        self
    }

    /// Whether this graph uses the native packed-weight projections.
    #[must_use]
    pub fn native_proj_enabled(&self) -> bool {
        self.native_proj
    }

    /// Keep element-wise consumers out of the dispatch of a projection that has
    /// several of them (see [`Self::detach_pair`]). Set for the ragged decode
    /// on Metal; off everywhere else.
    #[must_use]
    pub(super) fn with_detached_shared_projections(mut self, detach: bool) -> Self {
        self.detach_shared_projections = detach;
        self
    }

    pub(super) fn detaches_shared_projections(&self) -> bool {
        self.detach_shared_projections
    }

    /// Register the packed tensors behind a projection the graph keeps packed,
    /// keyed by the placeholder handle `logical`.
    pub fn register_packed_operand(&mut self, logical: &Val, operand: PackedOperand) {
        self.packed_operands.insert(logical.name.clone(), operand);
    }

    /// Set the projection weight layout (builder-style). Default is
    /// [`ProjectionLayout::OutIn`], the checkpoint layout.
    #[must_use]
    pub fn with_projection_layout(mut self, layout: ProjectionLayout) -> Self {
        self.projection_layout = layout;
        self
    }

    /// The projection layout this graph declares. Read by the weight-argument
    /// declaration and the layout-aware linear helpers.
    #[must_use]
    pub fn projection_layout(&self) -> ProjectionLayout {
        self.projection_layout
    }

    /// Set the contraction precision (builder-style). Default is `F32`.
    #[must_use]
    pub fn with_precision(mut self, precision: Precision) -> Self {
        self.precision = precision;
        self
    }

    /// Enable the CUDA custom QMV dispatch used only by Gemma3n Q4 prefill.
    #[must_use]
    pub(crate) fn with_gemma3n_qmv(mut self, enabled: bool) -> Self {
        self.gemma3n_qmv = enabled;
        self
    }

    pub(crate) fn gemma3n_qmv_enabled(&self) -> bool {
        self.gemma3n_qmv
    }

    /// The contraction precision this builder emits at (`F32` by default, else the
    /// resolved narrow precision). Read by the weight-arg declaration to decide the
    /// resident weight dtype (issue #572: an f16 projection arg on the f16 path).
    pub(crate) fn precision(&self) -> Precision {
        self.precision
    }

    pub fn body(&self) -> &str {
        &self.body
    }

    fn fresh(&mut self) -> String {
        let n = self.next;
        self.next += 1;
        format!("%{}", n)
    }

    fn line(&mut self, s: String) {
        self.body.push_str("    ");
        self.body.push_str(&s);
        self.body.push('\n');
    }

    /// Dispatch the fixed-schedule CUDA Gemma3n QMV kernel.
    ///
    /// Inputs are f32 BF16 carriers. Rank-1 inputs are modeled as one row and
    /// reshaped back after dispatch; rank-2 inputs preserve all M rows.
    pub(crate) fn gemma3n_qmv(&mut self, input: &Val, weight: &Val) -> Val {
        assert!(self.gemma3n_qmv, "Gemma3n QMV is not enabled");
        assert_eq!(input.ty.elt, "f32");
        assert_eq!(weight.ty.elt, "f32");
        assert_eq!(weight.ty.shape.len(), 2);
        let (input, rank_one) = match input.ty.shape.as_slice() {
            [k] => (self.reshape(input, vec![1, *k]), true),
            [_, _] => (input.clone(), false),
            shape => panic!("Gemma3n QMV input must have rank 1 or 2, got {shape:?}"),
        };
        let m = input.ty.shape[0];
        let k = input.ty.shape[1];
        let n = weight.ty.shape[0];
        assert_eq!(
            weight.ty.shape[1], k,
            "Gemma3n QMV contraction width mismatch"
        );
        let m_value = native_dispatch_i32("Gemma3n native QMV M", m);
        let n_value = native_dispatch_i32("Gemma3n native QMV N", n);
        let k_value = native_dispatch_i32("Gemma3n native QMV K", k);
        let m_index = self.fresh();
        self.line(format!("{m_index} = arith.constant {m} : index"));
        let n_index = self.fresh();
        self.line(format!("{n_index} = arith.constant {n} : index"));
        let m_i32 = self.fresh();
        self.line(format!("{m_i32} = arith.constant {m_value} : i32"));
        let n_i32 = self.fresh();
        self.line(format!("{n_i32} = arith.constant {n_value} : i32"));
        let k_i32 = self.fresh();
        self.line(format!("{k_i32} = arith.constant {k_value} : i32"));
        let result = self.fresh();
        let result_ty = Ty::f32(vec![m, n]);
        self.line(format!(
            "{result} = flow.dispatch @custom_qmv::@gemma3n_qmv[{n_index}, {m_index}]\
             ({m_i32}, {n_i32}, {k_i32}, {input}, {weight}) : \
             (i32, i32, i32, {input_ty}, {weight_ty}) -> {result_ty}",
            input = input.name,
            weight = weight.name,
            input_ty = input.ty.render(),
            weight_ty = weight.ty.render(),
            result_ty = result_ty.render(),
        ));
        let output = Val {
            name: result,
            ty: result_ty,
        };
        if rank_one {
            self.reshape(&output, vec![n])
        } else {
            output
        }
    }

    /// Dispatch CUDA's `tanhf` for Gemma3n when the embedded native executable
    /// is enabled, otherwise retain portable StableHLO tanh.
    ///
    /// MLX CUDA uses `cuda::std::tanh(float)`. IREE's generic StableHLO tanh
    /// differs by an f32 ULP near zero, which is amplified by AltUp's f32
    /// coefficient projection before the next BF16 boundary.
    pub(crate) fn gemma3n_tanh(&mut self, input: &Val) -> Val {
        if !self.gemma3n_qmv {
            return self.tanh(input);
        }
        assert_eq!(input.ty.elt, "f32");
        let shape = input.ty.shape.clone();
        let (length, length_value) = native_dispatch_length("Gemma3n native tanh length", &shape);
        let flat = if shape.len() == 1 {
            input.clone()
        } else {
            self.reshape(input, vec![length])
        };
        let length_index = self.fresh();
        self.line(format!("{length_index} = arith.constant {length} : index"));
        let length_i32 = self.fresh();
        self.line(format!(
            "{length_i32} = arith.constant {length_value} : i32"
        ));
        let result = self.fresh();
        let result_ty = Ty::f32(vec![length]);
        self.line(format!(
            "{result} = flow.dispatch @custom_qmv::@gemma3n_tanh[{length_index}]\
             ({length_i32}, {input}) : (i32, {input_ty}) -> {result_ty}",
            input = flat.name,
            input_ty = flat.ty.render(),
            result_ty = result_ty.render(),
        ));
        let output = Val {
            name: result,
            ty: result_ty,
        };
        if shape.len() == 1 {
            output
        } else {
            self.reshape(&output, shape)
        }
    }

    /// Dispatch the fixed-schedule TF32 coefficient projection used by
    /// Gemma3n AltUp when the native CUDA executable is enabled.
    pub(crate) fn gemma3n_altup_coeff(&mut self, input: &Val, weight: &Val) -> Val {
        if !self.gemma3n_qmv {
            return self.linear_seq(input, weight);
        }
        assert_eq!(input.ty.elt, "f32");
        assert_eq!(weight.ty.elt, "f32");
        assert_eq!(input.ty.shape.len(), 2);
        assert_eq!(weight.ty.shape.len(), 2);
        let rows = input.ty.shape[0];
        let inner = input.ty.shape[1];
        let output_width = weight.ty.shape[0];
        assert_eq!(weight.ty.shape[1], inner);
        let rows_value = native_dispatch_i32("Gemma3n native AltUp coefficient rows", rows);
        let output_value = native_dispatch_i32(
            "Gemma3n native AltUp coefficient output width",
            output_width,
        );
        let inner_value =
            native_dispatch_i32("Gemma3n native AltUp coefficient inner width", inner);
        native_dispatch_length(
            "Gemma3n native AltUp coefficient output length",
            &[rows, output_width],
        );
        let rows_index = self.fresh();
        self.line(format!("{rows_index} = arith.constant {rows} : index"));
        let output_index = self.fresh();
        self.line(format!(
            "{output_index} = arith.constant {output_width} : index"
        ));
        let rows_i32 = self.fresh();
        self.line(format!("{rows_i32} = arith.constant {rows_value} : i32"));
        let output_i32 = self.fresh();
        self.line(format!(
            "{output_i32} = arith.constant {output_value} : i32"
        ));
        let inner_i32 = self.fresh();
        self.line(format!("{inner_i32} = arith.constant {inner_value} : i32"));
        let result = self.fresh();
        let result_ty = Ty::f32(vec![rows, output_width]);
        self.line(format!(
            "{result} = flow.dispatch @custom_qmv::@gemma3n_altup_coeff\
             [{rows_index}, {output_index}]({rows_i32}, {output_i32}, {inner_i32}, \
             {input}, {weight}) : (i32, i32, i32, {input_ty}, {weight_ty}) -> {result_ty}",
            input = input.name,
            weight = weight.name,
            input_ty = input.ty.render(),
            weight_ty = weight.ty.render(),
            result_ty = result_ty.render(),
        ));
        Val {
            name: result,
            ty: result_ty,
        }
    }

    /// Reproduce MLX CUDA's FAST_TF32 batched AltUp prediction, residual add,
    /// and BF16 output boundary when the native executable is enabled.
    ///
    /// `planes` is `[plane, row, hidden]`; `coefficients` is the transposed
    /// reference layout `[row, source, target]`.
    pub(crate) fn gemma3n_altup_predict(&mut self, planes: &Val, coefficients: &Val) -> Val {
        assert_eq!(planes.ty.elt, "f32");
        assert_eq!(coefficients.ty.elt, "f32");
        assert_eq!(planes.ty.shape.len(), 3);
        assert_eq!(coefficients.ty.shape.len(), 3);
        let plane_count = planes.ty.shape[0];
        let rows = planes.ty.shape[1];
        let hidden = planes.ty.shape[2];
        assert_eq!(coefficients.ty.shape, vec![rows, plane_count, plane_count]);

        if !self.gemma3n_qmv {
            let by_feature = self.transpose(planes, &[1, 2, 0]);
            let delta = self.dot_general(
                &by_feature,
                coefficients,
                &[0],
                &[0],
                &[2],
                &[1],
                vec![rows, hidden, plane_count],
            );
            let delta = self.transpose(&delta, &[2, 0, 1]);
            let predicted = self.add(planes, &delta);
            let predicted = self.convert(&predicted, "bf16");
            return self.convert(&predicted, "f32");
        }
        assert_eq!(
            plane_count, 4,
            "native Gemma3n AltUp prediction requires four planes"
        );

        let plane_count_value =
            native_dispatch_i32("Gemma3n native AltUp prediction plane count", plane_count);
        let rows_value = native_dispatch_i32("Gemma3n native AltUp prediction rows", rows);
        let hidden_value =
            native_dispatch_i32("Gemma3n native AltUp prediction hidden width", hidden);
        native_dispatch_length(
            "Gemma3n native AltUp prediction plane size",
            &[rows, hidden],
        );
        native_dispatch_length(
            "Gemma3n native AltUp prediction length",
            &[plane_count, rows, hidden],
        );
        let plane_count_index = self.fresh();
        self.line(format!(
            "{plane_count_index} = arith.constant {plane_count} : index"
        ));
        let rows_index = self.fresh();
        self.line(format!("{rows_index} = arith.constant {rows} : index"));
        let hidden_index = self.fresh();
        self.line(format!("{hidden_index} = arith.constant {hidden} : index"));
        let plane_count_i32 = self.fresh();
        self.line(format!(
            "{plane_count_i32} = arith.constant {plane_count_value} : i32"
        ));
        let rows_i32 = self.fresh();
        self.line(format!("{rows_i32} = arith.constant {rows_value} : i32"));
        let hidden_i32 = self.fresh();
        self.line(format!(
            "{hidden_i32} = arith.constant {hidden_value} : i32"
        ));
        let result = self.fresh();
        let result_ty = Ty::f32(vec![plane_count, rows, hidden]);
        self.line(format!(
            "{result} = flow.dispatch @custom_qmv::@gemma3n_altup_predict\
             [{plane_count_index}, {rows_index}, {hidden_index}]\
             ({plane_count_i32}, {rows_i32}, {hidden_i32}, {planes}, {coefficients}) : \
             (i32, i32, i32, {planes_ty}, {coefficients_ty}) -> {result_ty}",
            planes = planes.name,
            coefficients = coefficients.name,
            planes_ty = planes.ty.render(),
            coefficients_ty = coefficients.ty.render(),
            result_ty = result_ty.render(),
        ));
        Val {
            name: result,
            ty: result_ty,
        }
    }

    /// Dispatch MLX CUDA Compiled's BF16-typed GeGLU tape exactly.
    pub(crate) fn gemma3n_geglu_bf16(&mut self, gate: &Val, up: &Val) -> Val {
        assert_eq!(gate.ty.elt, up.ty.elt);
        assert_eq!(gate.ty.shape, up.ty.shape);
        assert_eq!(gate.ty.elt, "f32");
        let shape = gate.ty.shape.clone();
        let (length, length_value) = native_dispatch_length("Gemma3n native GeGLU length", &shape);
        assert!(
            self.gemma3n_qmv,
            "native Gemma3n GeGLU requires the custom CUDA executable"
        );

        let flat_gate = if shape.len() == 1 {
            gate.clone()
        } else {
            self.reshape(gate, vec![length])
        };
        let flat_up = if shape.len() == 1 {
            up.clone()
        } else {
            self.reshape(up, vec![length])
        };
        let length_index = self.fresh();
        self.line(format!("{length_index} = arith.constant {length} : index"));
        let length_i32 = self.fresh();
        self.line(format!(
            "{length_i32} = arith.constant {length_value} : i32"
        ));
        let result = self.fresh();
        let result_ty = Ty::f32(vec![length]);
        self.line(format!(
            "{result} = flow.dispatch @custom_qmv::@gemma3n_geglu_bf16[{length_index}]\
             ({length_i32}, {gate}, {up}) : (i32, {gate_ty}, {up_ty}) -> {result_ty}",
            gate = flat_gate.name,
            up = flat_up.name,
            gate_ty = flat_gate.ty.render(),
            up_ty = flat_up.ty.render(),
            result_ty = result_ty.render(),
        ));
        let output = Val {
            name: result,
            ty: result_ty,
        };
        if shape.len() == 1 {
            output
        } else {
            self.reshape(&output, shape)
        }
    }

    /// Dispatch the D=256 MLX vector-SDPA schedule for one decode query.
    pub(crate) fn gemma3n_sdpa_vector(
        &mut self,
        query: &Val,
        keys: &Val,
        values: &Val,
        position: &Val,
        window: Option<usize>,
        scale: f32,
    ) -> Val {
        assert!(
            self.gemma3n_qmv,
            "Gemma3n SDPA requires the custom CUDA executable"
        );
        assert_eq!(query.ty.elt, "f32");
        assert_eq!(keys.ty.elt, "f32");
        assert_eq!(values.ty.elt, "f32");
        assert_eq!(query.ty.shape.len(), 2);
        assert_eq!(keys.ty.shape.len(), 3);
        assert_eq!(values.ty.shape, keys.ty.shape);
        let query_heads = query.ty.shape[0];
        let head_dim = query.ty.shape[1];
        let capacity = keys.ty.shape[0];
        let kv_heads = keys.ty.shape[1];
        assert_eq!(position.ty.elt, "i32");
        assert!(position.ty.shape.is_empty());
        assert_eq!(head_dim, 256, "native SDPA requires D=256");
        assert_eq!(keys.ty.shape[2], head_dim);
        assert!(query_heads > 0 && kv_heads > 0);
        assert!(query_heads.is_multiple_of(kv_heads));
        assert!(capacity > 0);
        assert!(
            capacity <= 1024,
            "native SDPA supports cache capacity <=1024"
        );
        let window = window.unwrap_or(0);
        assert!(window <= i32::MAX as usize);
        assert!(
            window == 0 || window >= capacity,
            "native SDPA does not support truncated sliding-window masks"
        );
        assert!(
            scale.is_finite() && scale > 0.0,
            "native SDPA requires a finite positive scale"
        );

        let query_heads_value =
            native_dispatch_i32("Gemma3n SDPA diagnostic query heads", query_heads);
        let kv_heads_value = native_dispatch_i32("Gemma3n SDPA diagnostic KV heads", kv_heads);
        let capacity_value = native_dispatch_i32("Gemma3n SDPA diagnostic capacity", capacity);
        let window_value = window as i32;
        let query_heads_index = self.fresh();
        self.line(format!(
            "{query_heads_index} = arith.constant {query_heads} : index"
        ));
        let query_heads_i32 = self.fresh();
        self.line(format!(
            "{query_heads_i32} = arith.constant {query_heads_value} : i32"
        ));
        let kv_heads_i32 = self.fresh();
        self.line(format!(
            "{kv_heads_i32} = arith.constant {kv_heads_value} : i32"
        ));
        let capacity_i32 = self.fresh();
        self.line(format!(
            "{capacity_i32} = arith.constant {capacity_value} : i32"
        ));
        let position_i32 = self.fresh();
        self.line(format!(
            "{position_i32} = tensor.extract {position}[] : tensor<i32>",
            position = position.name,
        ));
        let window_i32 = self.fresh();
        self.line(format!(
            "{window_i32} = arith.constant {window_value} : i32"
        ));
        let scale_i32 = self.fresh();
        let scale_bits = scale.to_bits() as i32;
        self.line(format!("{scale_i32} = arith.constant {scale_bits} : i32"));

        let result = self.fresh();
        let result_ty = Ty::f32(vec![query_heads, head_dim]);
        self.line(format!(
            "{result} = flow.dispatch \
             @custom_qmv::@gemma3n_sdpa_vector[{query_heads_index}]\
             ({query_heads_i32}, {kv_heads_i32}, {capacity_i32}, {position_i32}, \
             {window_i32}, {scale_i32}, {query}, {keys}, {values}) : \
             (i32, i32, i32, i32, i32, i32, {query_ty}, {keys_ty}, {values_ty}) -> \
             {result_ty}",
            query = query.name,
            keys = keys.name,
            values = values.name,
            query_ty = query.ty.render(),
            keys_ty = keys.ty.render(),
            values_ty = values.ty.render(),
            result_ty = result_ty.render(),
        ));
        Val {
            name: result,
            ty: result_ty,
        }
    }

    /// Construct a handle to an existing func argument (not emitted).
    pub fn arg(idx: usize, ty: Ty) -> Val {
        Val {
            name: format!("%arg{}", idx),
            ty,
        }
    }

    // --- constants ---------------------------------------------------------

    pub fn const_f32(&mut self, x: f32) -> Val {
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.constant dense<{}> : tensor<f32>",
            r,
            f32_hex(x)
        ));
        Val {
            name: r,
            ty: Ty::scalar("f32"),
        }
    }

    pub fn const_i32(&mut self, v: i32) -> Val {
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.constant dense<{}> : tensor<i32>",
            r, v
        ));
        Val {
            name: r,
            ty: Ty::scalar("i32"),
        }
    }

    /// Rebuild a rank-0 `tensor<i32>` from an ABI-level `i32` function argument
    /// (issue #3060): `tensor.from_elements %argN : tensor<i32>`. The single-
    /// sequence decode receives token, pos and cache_len as bare `i32` VM
    /// arguments so IREE does not materialize a host-visible staging resource,
    /// but the StableHLO ops below (`dynamic_slice` offsets, the mask broadcast,
    /// the RoPE index) take a tensor operand. Wrapping at the prologue keeps the
    /// op sequence after it byte-identical to the buffer-argument graph and does
    /// not reintroduce the staging resource.
    pub fn tensor_from_elements_i32(&mut self, scalar: &Val) -> Val {
        let r = self.fresh();
        self.line(format!(
            "{} = tensor.from_elements {} : tensor<i32>",
            r, scalar.name
        ));
        Val {
            name: r,
            ty: Ty::scalar("i32"),
        }
    }

    pub fn const_i1(&mut self, value: bool) -> Val {
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.constant dense<{}> : tensor<i1>",
            r, value
        ));
        Val {
            name: r,
            ty: Ty::scalar("i1"),
        }
    }

    /// Dense f32 constant tensor from raw data (row-major), emitted as hex blob.
    pub fn const_tensor_f32(&mut self, data: &[f32], shape: Vec<usize>) -> Val {
        let ty = Ty::f32(shape);
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.constant dense<\"0x{}\"> : {}",
            r,
            f32_blob(data),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Dense i32 constant tensor from row-major values.
    pub fn const_tensor_i32(&mut self, data: &[i32], shape: Vec<usize>) -> Val {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        let flat_ty = Ty::new(vec![data.len()], "i32");
        let values = data
            .iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let r = self.fresh();
        self.line(format!(
            "{r} = stablehlo.constant dense<[{values}]> : {}",
            flat_ty.render()
        ));
        let flat = Val {
            name: r,
            ty: flat_ty,
        };
        if shape == flat.ty.shape {
            flat
        } else {
            self.reshape(&flat, shape)
        }
    }

    // --- structural --------------------------------------------------------

    pub fn iota(&mut self, n: usize) -> Val {
        let ty = Ty::new(vec![n], "i32");
        let r = self.fresh();
        self.line(format!("{} = stablehlo.iota dim = 0 : {}", r, ty.render()));
        Val { name: r, ty }
    }

    pub fn reshape(&mut self, x: &Val, shape: Vec<usize>) -> Val {
        let ty = Ty::new(shape, x.ty.elt);
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.reshape {} : ({}) -> {}",
            r,
            x.name,
            x.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Load a module-level `util.global` into an SSA value. The decode graph
    /// holds its KV cache this way (issue #3043) so the step updates it in
    /// place instead of copying the whole cache into a fresh output tensor.
    pub(crate) fn global_load(&mut self, symbol: &str, ty: Ty) -> Val {
        let r = self.fresh();
        self.line(format!(
            "{} = util.global.load @{} : {}",
            r,
            symbol,
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Store an SSA value back into a module-level `util.global`.
    pub(crate) fn global_store(&mut self, symbol: &str, x: &Val) {
        self.line(format!(
            "util.global.store {}, @{} : {}",
            x.name,
            symbol,
            x.ty.render()
        ));
    }

    pub fn broadcast(&mut self, x: &Val, dims: &[usize], out_shape: Vec<usize>) -> Val {
        let ty = Ty::new(out_shape, x.ty.elt);
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.broadcast_in_dim {}, dims = {} : ({}) -> {}",
            r,
            x.name,
            dims_list(dims),
            x.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Permute axes. `perm[k]` is the input axis that becomes output axis k.
    pub fn transpose(&mut self, x: &Val, perm: &[usize]) -> Val {
        let shape: Vec<usize> = perm.iter().map(|&p| x.ty.shape[p]).collect();
        let ty = Ty::new(shape, x.ty.elt);
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.transpose {}, dims = {} : ({}) -> {}",
            r,
            x.name,
            dims_list(perm),
            x.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Static NCHW/OIHW 2-D convolution with no padding or dilation.
    ///
    /// The vision emitter uses this for non-overlapping ViT patch extraction.
    /// Keeping the checkpoint kernel in its canonical PyTorch `[out, in, h, w]`
    /// layout makes this the single, documented tensor-layout boundary instead
    /// of transposing a 4-D weight during loading.
    pub fn convolution_nchw(&mut self, input: &Val, kernel: &Val, strides: [usize; 2]) -> Val {
        assert_eq!(input.ty.shape.len(), 4, "convolution input must be NCHW");
        assert_eq!(kernel.ty.shape.len(), 4, "convolution kernel must be OIHW");
        assert_eq!(
            input.ty.shape[1], kernel.ty.shape[1],
            "convolution input channels must match the kernel"
        );
        let [batch, _, height, width] = input.ty.shape.as_slice() else {
            unreachable!("rank checked above")
        };
        let [out_channels, _, kernel_h, kernel_w] = kernel.ty.shape.as_slice() else {
            unreachable!("rank checked above")
        };
        assert!(
            height >= kernel_h && width >= kernel_w,
            "convolution kernel must fit the input"
        );
        let out_h = (height - kernel_h) / strides[0] + 1;
        let out_w = (width - kernel_w) / strides[1] + 1;
        let ty = Ty::new(vec![*batch, *out_channels, out_h, out_w], input.ty.elt);
        let r = self.fresh();
        self.line(format!(
            "{r} = stablehlo.convolution({input}, {kernel}) dim_numbers = \
             [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = \
             {{stride = [{stride_h}, {stride_w}]}} \
             {{batch_group_count = 1 : i64, feature_group_count = 1 : i64}} : \
             ({input_ty}, {kernel_ty}) -> {output_ty}",
            input = input.name,
            kernel = kernel.name,
            stride_h = strides[0],
            stride_w = strides[1],
            input_ty = input.ty.render(),
            kernel_ty = kernel.ty.render(),
            output_ty = ty.render(),
        ));
        Val { name: r, ty }
    }

    /// Element-type conversion (`stablehlo.convert`), preserving shape. Used by
    /// the low-precision contraction path (f32 -> f16/bf16) and the int dequant
    /// path (ui32 -> f32, f16 -> f32).
    pub fn convert(&mut self, x: &Val, elt: &'static str) -> Val {
        let ty = Ty::new(x.ty.shape.clone(), elt);
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.convert {} : ({}) -> {}",
            r,
            x.name,
            x.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Reinterpret the bits of `x` as `elt` (`stablehlo.bitcast_convert`), for
    /// same-width types such as `f32` <-> `ui32`.
    pub fn bitcast_convert(&mut self, x: &Val, elt: &'static str) -> Val {
        let ty = Ty::new(x.ty.shape.clone(), elt);
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.bitcast_convert {} : ({}) -> {}",
            r,
            x.name,
            x.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    // --- quantized-weight dequant (issue #516) -----------------------------

    /// Bitwise AND of two same-shaped integer tensors (`stablehlo.and`). Masks the
    /// `bits`-wide lanes out of a packed `ui32` weight.
    pub fn and(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("and", a, b)
    }

    /// Logical right shift `a >> b` (elementwise, same shape;
    /// `stablehlo.shift_right_logical`), unpacking a lane from a packed `ui32`.
    pub fn shift_right_logical(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("shift_right_logical", a, b)
    }

    /// A `ui32` splat constant tensor of `shape` (every lane `v`).
    pub fn const_splat_u32(&mut self, v: u32, shape: Vec<usize>) -> Val {
        let ty = Ty::new(shape, "ui32");
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.constant dense<{}> : {}",
            r,
            v,
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// A 1-D `ui32` constant vector `[v0, v1, ...]`.
    pub fn const_u32_vec(&mut self, vals: &[u32]) -> Val {
        let ty = Ty::new(vec![vals.len()], "ui32");
        let parts: Vec<String> = vals.iter().map(|v| v.to_string()).collect();
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.constant dense<[{}]> : {}",
            r,
            parts.join(", "),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Broadcast a `[out, n_groups]` per-group vector to `[out, in]` (`in =
    /// n_groups * group_size`), each group's value repeated across its
    /// `group_size` consecutive input columns. Row-major `[n_groups, group_size]`
    /// -> `[in]` places column `i` in group `i / group_size`, matching the MLX
    /// affine layout `scale[o, i / group_size]`.
    fn broadcast_groups(&mut self, x: &Val, group_size: usize, in_: usize) -> Val {
        let out = x.ty.shape[0];
        let ng = x.ty.shape[1];
        let x3 = self.reshape(x, vec![out, ng, 1]);
        let xb = self.broadcast(&x3, &[0, 1, 2], vec![out, ng, group_size]);
        self.reshape(&xb, vec![out, in_])
    }

    /// Unpack the `bits`-wide lanes of a `[out, in_packed]` `ui32` weight, lowest
    /// lane first, to `[out, in]` `ui32` codes (`in = in_packed * 32 / bits`).
    fn unpack_lanes(&mut self, packed: &Val, bits: usize) -> Val {
        let out = packed.ty.shape[0];
        let in_packed = packed.ty.shape[1];
        let per_u32 = 32 / bits;
        let mask = (1u32 << bits) - 1;
        // Unpack all `per_u32` lanes at once: broadcast packed over a new lane axis
        // [out, in_packed, per_u32], right-shift lane j by j*bits, mask to `bits`
        // wide, then reshape to [out, in] (row-major (o,p,j) -> column p*per_u32+j).
        let packed_b = self.broadcast(packed, &[0, 1], vec![out, in_packed, per_u32]);
        let shift_vals: Vec<u32> = (0..per_u32).map(|j| (bits * j) as u32).collect();
        let shifts = self.const_u32_vec(&shift_vals);
        let shifts_b = self.broadcast(&shifts, &[2], vec![out, in_packed, per_u32]);
        let shifted = self.shift_right_logical(&packed_b, &shifts_b);
        let mask_c = self.const_splat_u32(mask, vec![out, in_packed, per_u32]);
        let q = self.and(&shifted, &mask_c);
        self.reshape(&q, vec![out, in_packed * per_u32])
    }

    /// Reconstruct a row-major `[out, in]` f32 weight from an MLX affine-quantized
    /// triple, entirely in the graph (issue #516): `packed` is `[out, in_packed]`
    /// `ui32` (`in_packed = in * bits / 32`), `scales` / `biases` are
    /// `[out, in / group_size]` `f16`, `bf16` or `f32`. Mirrors [`weights::dequantize_affine`]
    /// (`weights.rs`) exactly, so the in-graph f32 weight is bit-identical to the
    /// host dequant (hence token-exact with the f32 path):
    ///
    /// ```text
    /// q[o,i] = (packed[o, i / per_u32] >> (bits * (i % per_u32))) & ((1<<bits)-1)
    /// w[o,i] = q[o,i] * scale[o, i / group_size] + bias[o, i / group_size]
    /// ```
    ///
    /// where `per_u32 = 32 / bits`. The RESIDENT device weight stays packed
    /// (4/8-bit + f16, bf16 or f32 scales/biases), the memory-bandwidth lever the OpenXLA path
    /// carries to an int-native target; whether IREE folds the unpack+dequant into
    /// the following matmul is target-dependent (the #513 / ADR-0004 open question).
    pub fn dequant_affine(
        &mut self,
        packed: &Val,
        scales: &Val,
        biases: &Val,
        bits: usize,
        group_size: usize,
    ) -> Val {
        let q_flat = self.unpack_lanes(packed, bits);
        let in_ = q_flat.ty.shape[1];
        let q_f32 = self.convert(&q_flat, "f32");
        // scale/bias: [out, n_groups] f16 or bf16 -> f32 (both widen exactly, so
        // the bf16 form issue #603 adds matches the host bf16 dequant bit for
        // bit), each group repeated across its group_size input columns ->
        // [out, in], then w = q*scale + bias. f32 metadata (issue #4250) is
        // already the arithmetic type and needs no widening.
        assert!(
            matches!(scales.ty.elt, "f16" | "bf16" | "f32") && scales.ty.elt == biases.ty.elt,
            "affine metadata must be a matching f16 or bf16 pair, or an f32 pair, got {} / {}",
            scales.ty.elt,
            biases.ty.elt
        );
        let widen = |b: &mut Self, x: &Val| match x.ty.elt {
            "f32" => x.clone(),
            _ => b.convert(x, "f32"),
        };
        let s_f32 = widen(self, scales);
        let b_f32 = widen(self, biases);
        let s_b = self.broadcast_groups(&s_f32, group_size, in_);
        let b_b = self.broadcast_groups(&b_f32, group_size, in_);
        let scaled = self.multiply(&q_f32, &s_b);
        self.add(&scaled, &b_b)
    }

    /// Emit each table on first use. A graph is one straight-line block, so
    /// its first definition dominates every later use, even across formats.
    fn float_table(&mut self, code: FloatCode) -> Val {
        if let Some(table) = &self.float_tables[code as usize] {
            return table.clone();
        }
        let data: Vec<f32> = match code {
            FloatCode::E2m1 => (0..16).map(fp4_e2m1_to_f32).collect(),
            FloatCode::E4m3 => (0..=u8::MAX).map(f8_e4m3_to_f32).collect(),
            FloatCode::E8m0 => (0..=u8::MAX).map(e8m0_to_f32).collect(),
        };
        let table = self.const_tensor_f32(&data, vec![data.len(), 1]);
        self.float_tables[code as usize] = Some(table.clone());
        table
    }

    /// Look up every integer code of `codes` in the `[N, 1]` f32 `table`.
    fn lookup(&mut self, table: &Val, codes: &Val) -> Val {
        let n = codes.ty.shape.iter().product();
        let idx = self.convert(codes, "i32");
        let idx = self.reshape(&idx, vec![n, 1]);
        let values = self.gather_rows_nd(table, &idx);
        self.reshape(&values, codes.ty.shape.clone())
    }

    /// Decode selected block-float planes as `[experts * out, in]`. The
    /// optional NVFP4 global is still `[experts, 1]`, one per selected plane.
    /// Match the host operation order: divide the global, multiply the block
    /// scale, then multiply the values (not a post-dot rescale).
    pub fn dequant_block_float(
        &mut self,
        packed: &Val,
        scales: &Val,
        mode: QuantMode,
        global: Option<&Val>,
    ) -> Val {
        assert_eq!(scales.ty.elt, "ui8", "block-float scales are bytes");
        let (value_code, scale_code) = match mode {
            QuantMode::Mxfp4 => (FloatCode::E2m1, FloatCode::E8m0),
            QuantMode::Mxfp8 => (FloatCode::E4m3, FloatCode::E8m0),
            QuantMode::Nvfp4 => (FloatCode::E2m1, FloatCode::E4m3),
            QuantMode::Affine => unreachable!("affine weights use dequant_affine"),
        };
        let (group_size, bits) = QuantSpec::mode_defaults(mode);
        let codes = self.unpack_lanes(packed, bits);
        let in_ = codes.ty.shape[1];
        let value_table = self.float_table(value_code);
        let scale_table = self.float_table(scale_code);
        let values = self.lookup(&value_table, &codes);
        let mut scales = self.lookup(&scale_table, scales);
        if let Some(global) = global {
            let experts = global.ty.shape[0];
            let out = scales.ty.shape[0] / experts;
            let groups = scales.ty.shape[1];
            let encoding = self.const_f32(NVFP4_GLOBAL_SCALE_ENCODING);
            let encoding = self.broadcast(&encoding, &[], global.ty.shape.clone());
            let factor = self.divide(global, &encoding);
            let factor = self.broadcast(&factor, &[0, 2], vec![experts, out, groups]);
            let factor = self.reshape(&factor, scales.ty.shape.clone());
            scales = self.multiply(&scales, &factor);
        }
        let scales = self.broadcast_groups(&scales, group_size, in_);
        self.multiply(&values, &scales)
    }

    /// Static slice. `ranges` is (start, limit) per dim, stride 1.
    pub fn slice(&mut self, x: &Val, ranges: &[(usize, usize)]) -> Val {
        let shape: Vec<usize> = ranges.iter().map(|(s, l)| l - s).collect();
        let ty = Ty::new(shape, x.ty.elt);
        let parts: Vec<String> = ranges.iter().map(|(s, l)| format!("{}:{}", s, l)).collect();
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.slice {} [{}] : ({}) -> {}",
            r,
            x.name,
            parts.join(", "),
            x.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Static slice with an explicit positive stride in each dimension.
    pub fn slice_strided(&mut self, x: &Val, ranges: &[(usize, usize, usize)]) -> Val {
        let shape: Vec<usize> = ranges
            .iter()
            .map(|(start, limit, stride)| (limit - start).div_ceil(*stride))
            .collect();
        let ty = Ty::new(shape, x.ty.elt);
        let parts: Vec<String> = ranges
            .iter()
            .map(|(start, limit, stride)| format!("{start}:{limit}:{stride}"))
            .collect();
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.slice {} [{}] : ({}) -> {}",
            r,
            x.name,
            parts.join(", "),
            x.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    pub fn concatenate(&mut self, a: &Val, b: &Val, dim: usize) -> Val {
        let mut shape = a.ty.shape.clone();
        shape[dim] = a.ty.shape[dim] + b.ty.shape[dim];
        let ty = Ty::new(shape, a.ty.elt);
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.concatenate {}, {}, dim = {} : ({}, {}) -> {}",
            r,
            a.name,
            b.name,
            dim,
            a.ty.render(),
            b.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Return `a` and `b` unchanged, read back from one buffer holding both.
    ///
    /// IREE's aggressive fusion can pull several element-wise consumers of a
    /// multi-row matmul into the matmul's dispatch. The dispatch then stores the
    /// results of several operations, and the Metal pipeline (IREE 3.14.0)
    /// distributes only one of them: for the others each invocation computes a
    /// whole `[4, 256]` tile of the product again (issue #4406). Fusion does not
    /// cross a concatenate and slice, which cost two small copies per call. An
    /// `optimization_barrier` also stops the fusion, but IREE submits and
    /// awaits the work before each one separately.
    pub(super) fn detach_pair(&mut self, a: &Val, b: &Val) -> (Val, Val) {
        assert_eq!(a.ty.shape[1..], b.ty.shape[1..], "pairs join on axis 0");
        let (split, end) = (a.ty.shape[0], a.ty.shape[0] + b.ty.shape[0]);
        let inner: Vec<_> = a.ty.shape[1..].iter().map(|&dim| (0, dim)).collect();
        let joined = self.concatenate(a, b, 0);
        let mut half = |from: usize, to: usize| {
            let mut ranges = vec![(from, to)];
            ranges.extend(&inner);
            self.slice(&joined, &ranges)
        };
        (half(0, split), half(split, end))
    }

    pub fn dynamic_slice(&mut self, x: &Val, starts: &[&Val], sizes: Vec<usize>) -> Val {
        let ty = Ty::new(sizes.clone(), x.ty.elt);
        let names: Vec<String> = starts.iter().map(|v| v.name.clone()).collect();
        let idx_tys: Vec<String> = starts.iter().map(|v| v.ty.render()).collect();
        let sz: Vec<String> = sizes.iter().map(|s| s.to_string()).collect();
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.dynamic_slice {}, {}, sizes = [{}] : ({}, {}) -> {}",
            r,
            x.name,
            names.join(", "),
            sz.join(", "),
            x.ty.render(),
            idx_tys.join(", "),
            ty.render()
        ));
        Val { name: r, ty }
    }

    pub fn dynamic_update_slice(&mut self, operand: &Val, update: &Val, starts: &[&Val]) -> Val {
        let ty = operand.ty.clone();
        let names: Vec<String> = starts.iter().map(|v| v.name.clone()).collect();
        let idx_tys: Vec<String> = starts.iter().map(|v| v.ty.render()).collect();
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.dynamic_update_slice {}, {}, {} : ({}, {}, {}) -> {}",
            r,
            operand.name,
            update.name,
            names.join(", "),
            operand.ty.render(),
            update.ty.render(),
            idx_tys.join(", "),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Row gather: `operand[N, M]` indexed by `indices[Lp, 1]` (i32) -> `[Lp, M]`.
    /// This is the multi-token embedding lookup `embed[tokens]`; the
    /// dimension_numbers and slice_sizes mirror the JAX-emitted `prefill`
    /// `stablehlo.gather` in spike/openxla/artifacts/prefill.stablehlo.mlir.
    pub fn gather(&mut self, operand: &Val, indices: &Val) -> Val {
        let lp = indices.ty.shape[0];
        let m = operand.ty.shape[1];
        let ty = Ty::new(vec![lp, m], operand.ty.elt);
        let r = self.fresh();
        self.line(format!(
            "{} = \"stablehlo.gather\"({}, {}) <{{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, {}>}}> : ({}, {}) -> {}",
            r,
            operand.name,
            indices.name,
            m,
            operand.ty.render(),
            indices.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Gather rows from `[N, M]` with an arbitrary-rank index tensor whose final
    /// dimension is the one-element index vector. The output is the leading
    /// index shape followed by `M`.
    pub fn gather_rows_nd(&mut self, operand: &Val, indices: &Val) -> Val {
        assert_eq!(operand.ty.shape.len(), 2);
        assert_eq!(indices.ty.elt, "i32");
        assert_eq!(indices.ty.shape.last(), Some(&1));
        let mut shape = indices.ty.shape[..indices.ty.shape.len() - 1].to_vec();
        shape.push(operand.ty.shape[1]);
        let ty = Ty::new(shape.clone(), operand.ty.elt);
        let offset_dim = shape.len() - 1;
        let index_vector_dim = indices.ty.shape.len() - 1;
        let r = self.fresh();
        self.line(format!(
            "{r} = \"stablehlo.gather\"({}, {}) <{{dimension_numbers = #stablehlo.gather<offset_dims = [{offset_dim}], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = {index_vector_dim}>, slice_sizes = array<i64: 1, {}>}}> : ({}, {}) -> {}",
            operand.name,
            indices.name,
            operand.ty.shape[1],
            operand.ty.render(),
            indices.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Positive-edge padding with a scalar value. Interior padding is zero.
    pub fn pad(&mut self, operand: &Val, value: &Val, low: &[usize], high: &[usize]) -> Val {
        assert_eq!(low.len(), operand.ty.shape.len());
        assert_eq!(high.len(), operand.ty.shape.len());
        assert!(value.ty.shape.is_empty());
        assert_eq!(value.ty.elt, operand.ty.elt);
        let shape = operand
            .ty
            .shape
            .iter()
            .zip(low)
            .zip(high)
            .map(|((&dim, &low), &high)| dim + low + high)
            .collect::<Vec<_>>();
        let ty = Ty::new(shape, operand.ty.elt);
        let render = |values: &[usize]| {
            values
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let interior = vec![0; low.len()];
        let r = self.fresh();
        self.line(format!(
            "{r} = \"stablehlo.pad\"({}, {}) {{edge_padding_low = array<i64: {}>, edge_padding_high = array<i64: {}>, interior_padding = array<i64: {}>}} : ({}, {}) -> {}",
            operand.name,
            value.name,
            render(low),
            render(high),
            render(&interior),
            operand.ty.render(),
            value.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Channels-last 1-D/2-D convolution. `kernel` is
    /// `[spatial..., input_per_group, output]`.
    pub fn convolution(
        &mut self,
        input: &Val,
        kernel: &Val,
        strides: &[usize],
        padding: &[(usize, usize)],
        feature_groups: usize,
    ) -> Val {
        self.convolution_with_output(input, kernel, strides, padding, feature_groups, false)
    }

    /// Channels-last convolution whose low-precision inputs accumulate into an
    /// explicit F32 result before the caller applies its output rounding.
    pub fn convolution_f32_accumulate(
        &mut self,
        input: &Val,
        kernel: &Val,
        strides: &[usize],
        padding: &[(usize, usize)],
        feature_groups: usize,
    ) -> Val {
        self.convolution_with_output(input, kernel, strides, padding, feature_groups, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn convolution_with_output(
        &mut self,
        input: &Val,
        kernel: &Val,
        strides: &[usize],
        padding: &[(usize, usize)],
        feature_groups: usize,
        f32_output: bool,
    ) -> Val {
        assert!(feature_groups > 0);
        assert_eq!(
            input.ty.elt, kernel.ty.elt,
            "convolution input/kernel dtypes must match"
        );
        let spatial_rank = input.ty.shape.len() - 2;
        assert!(matches!(spatial_rank, 1 | 2));
        assert_eq!(kernel.ty.shape.len(), input.ty.shape.len());
        assert_eq!(strides.len(), spatial_rank);
        assert!(strides.iter().all(|stride| *stride > 0));
        assert_eq!(padding.len(), spatial_rank);
        assert_eq!(input.ty.shape[spatial_rank + 1] % feature_groups, 0);
        assert_eq!(
            kernel.ty.shape[spatial_rank],
            input.ty.shape[spatial_rank + 1] / feature_groups
        );
        assert!(kernel.ty.shape[spatial_rank + 1] > 0);
        let mut shape = Vec::with_capacity(input.ty.shape.len());
        shape.push(input.ty.shape[0]);
        for axis in 0..spatial_rank {
            let padded = input.ty.shape[axis + 1] + padding[axis].0 + padding[axis].1;
            let kernel_size = kernel.ty.shape[axis];
            assert!(
                padded >= kernel_size,
                "convolution kernel exceeds padded input on spatial axis {axis}"
            );
            shape.push((padded - kernel_size) / strides[axis] + 1);
        }
        shape.push(kernel.ty.shape[spatial_rank + 1]);
        let output_ty = Ty::new(shape, if f32_output { "f32" } else { input.ty.elt });
        let input_demoted;
        let kernel_demoted;
        let (input, kernel) = match self.precision.dot_elt() {
            Some(elt) => {
                input_demoted = if input.ty.elt == "f32" {
                    self.convert(input, elt)
                } else {
                    input.clone()
                };
                kernel_demoted = if kernel.ty.elt == "f32" {
                    self.convert(kernel, elt)
                } else {
                    kernel.clone()
                };
                (&input_demoted, &kernel_demoted)
            }
            None => (input, kernel),
        };
        let convolution_ty = Ty::new(
            output_ty.shape.clone(),
            if f32_output { "f32" } else { input.ty.elt },
        );
        let array = |values: &[usize]| {
            values
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let padding = padding
            .iter()
            .map(|&(low, high)| format!("[{low}, {high}]"))
            .collect::<Vec<_>>()
            .join(", ");
        let spatial = (0..spatial_rank)
            .map(|axis| axis.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let input_dims = format!("[b, {spatial}, f]");
        let kernel_dims = format!("[{spatial}, i, o]");
        let output_dims = input_dims.clone();
        let dilation = vec![1; spatial_rank];
        let reversal = vec!["false"; spatial_rank].join(", ");
        let r = self.fresh();
        self.line(format!(
            "{r} = \"stablehlo.convolution\"({}, {}) {{window_strides = array<i64: {}>, padding = dense<[{}]> : tensor<{}x2xi64>, lhs_dilation = array<i64: {}>, rhs_dilation = array<i64: {}>, window_reversal = array<i1: {}>, dimension_numbers = #stablehlo.conv<{}x{}->{}>, batch_group_count = 1 : i64, feature_group_count = {} : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}} : ({}, {}) -> {}",
            input.name,
            kernel.name,
            array(strides),
            padding,
            spatial_rank,
            array(&dilation),
            array(&dilation),
            reversal,
            input_dims,
            kernel_dims,
            output_dims,
            feature_groups,
            input.ty.render(),
            kernel.ty.render(),
            convolution_ty.render()
        ));
        let convolved = Val {
            name: r,
            ty: convolution_ty,
        };
        if convolved.ty.elt == output_ty.elt {
            convolved
        } else {
            self.convert(&convolved, output_ty.elt)
        }
    }

    // --- elementwise -------------------------------------------------------

    fn binary(&mut self, op: &str, a: &Val, b: &Val) -> Val {
        let ty = a.ty.clone();
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.{} {}, {} : {}",
            r,
            op,
            a.name,
            b.name,
            ty.render()
        ));
        Val { name: r, ty }
    }

    pub fn add(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("add", a, b)
    }
    pub fn subtract(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("subtract", a, b)
    }
    pub fn multiply(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("multiply", a, b)
    }
    pub fn maximum(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("maximum", a, b)
    }
    pub fn divide(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("divide", a, b)
    }
    pub fn minimum(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("minimum", a, b)
    }
    pub fn logical_and(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("and", a, b)
    }

    fn unary(&mut self, op: &str, a: &Val) -> Val {
        let ty = a.ty.clone();
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.{} {} : {}",
            r,
            op,
            a.name,
            ty.render()
        ));
        Val { name: r, ty }
    }

    pub fn negate(&mut self, a: &Val) -> Val {
        self.unary("negate", a)
    }
    pub fn exponential(&mut self, a: &Val) -> Val {
        self.unary("exponential", a)
    }
    pub fn rsqrt(&mut self, a: &Val) -> Val {
        self.unary("rsqrt", a)
    }
    pub fn sqrt(&mut self, a: &Val) -> Val {
        self.unary("sqrt", a)
    }
    pub fn tanh(&mut self, a: &Val) -> Val {
        self.unary("tanh", a)
    }
    pub fn cosine(&mut self, a: &Val) -> Val {
        self.unary("cosine", a)
    }
    pub fn sine(&mut self, a: &Val) -> Val {
        self.unary("sine", a)
    }
    pub fn logarithm(&mut self, a: &Val) -> Val {
        self.unary("log", a)
    }
    pub fn logical_not(&mut self, a: &Val) -> Val {
        self.unary("not", a)
    }
    pub fn abs(&mut self, a: &Val) -> Val {
        self.unary("abs", a)
    }
    /// `log(1 + a)`, accurate for small `a` (the stable softplus tail).
    pub fn log_plus_one(&mut self, a: &Val) -> Val {
        self.unary("log_plus_one", a)
    }

    /// Error function from the CHLO extension accepted by StableHLO import.
    /// Gemma3n's sparse GELU uses the exact erf form (the ordinary GeGLU path
    /// deliberately keeps the tanh approximation).
    pub fn erf(&mut self, a: &Val) -> Val {
        let ty = a.ty.clone();
        let r = self.fresh();
        self.line(format!(
            "{} = \"chlo.erf\"({}) : ({}) -> {}",
            r,
            a.name,
            ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// `compare DIR, a, b, SIGNED|FLOAT` -> i1 tensor of the same shape.
    pub fn compare(&mut self, dir: &str, a: &Val, b: &Val, kind: &str) -> Val {
        let ty = Ty::new(a.ty.shape.clone(), "i1");
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.compare {}, {}, {}, {} : ({}, {}) -> {}",
            r,
            dir,
            a.name,
            b.name,
            kind,
            a.ty.render(),
            b.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    pub fn select(&mut self, pred: &Val, a: &Val, b: &Val) -> Val {
        let ty = a.ty.clone();
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.select {}, {}, {} : {}, {}",
            r,
            pred.name,
            a.name,
            b.name,
            pred.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Expand an i1 predicate to an i32 mask (all ones or zero) before
    /// broadcasting it across a row for `select_f32_bits`.
    pub(super) fn bit_mask(&mut self, pred: &Val) -> Val {
        debug_assert_eq!(pred.ty.elt, "i1");
        let flag = self.convert(pred, "i32");
        self.negate(&flag)
    }

    /// Pick f32 values with a broadcast bit mask. IREE 3.14 on Metal can
    /// vectorize a row select into an unsupported scalar predicate over
    /// vector operands. Selecting the bits preserves the chosen value even
    /// if the other operand is NaN. A missing fallback means positive zero.
    pub(super) fn select_f32_bits(&mut self, mask: &Val, x: &Val, fallback: Option<&Val>) -> Val {
        debug_assert_eq!(mask.ty.elt, "i32");
        debug_assert_eq!(x.ty.elt, "f32");
        debug_assert_eq!(mask.ty.shape, x.ty.shape);
        let bits = self.bitcast_convert(x, "i32");
        let mut selected = self.and(&bits, mask);
        if let Some(other) = fallback {
            debug_assert_eq!(other.ty.elt, "f32");
            debug_assert_eq!(other.ty.shape, x.ty.shape);
            let inverse = self.logical_not(mask);
            let bits = self.bitcast_convert(other, "i32");
            let kept = self.and(&bits, &inverse);
            selected = self.binary("or", &selected, &kept);
        }
        self.bitcast_convert(&selected, "f32")
    }

    // --- reductions --------------------------------------------------------

    fn reduce(&mut self, applies: &str, x: &Val, dim: usize, init: &Val) -> Val {
        let shape: Vec<usize> =
            x.ty.shape
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != dim)
                .map(|(_, d)| *d)
                .collect();
        let ty = Ty::new(shape, x.ty.elt);
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.reduce({} init: {}) applies stablehlo.{} across dimensions = [{}] : ({}, {}) -> {}",
            r, x.name, init.name, applies, dim, x.ty.render(), init.ty.render(), ty.render()
        ));
        Val { name: r, ty }
    }

    pub fn reduce_add(&mut self, x: &Val, dim: usize, init: &Val) -> Val {
        self.reduce("add", x, dim, init)
    }
    pub fn reduce_max(&mut self, x: &Val, dim: usize, init: &Val) -> Val {
        self.reduce("maximum", x, dim, init)
    }
    pub fn reduce_min(&mut self, x: &Val, dim: usize, init: &Val) -> Val {
        self.reduce("minimum", x, dim, init)
    }

    /// On-device argmax over a `[V]` vector -> scalar `i32` index (the first
    /// index of the max, numpy/jax semantics). Mirrors the JAX/IREE-emitted
    /// argmax reducer in `spike/openxla/artifacts/fp32_decode_argmax.stablehlo.mlir`:
    /// a two-operand `stablehlo.reduce` over (values, iota indices) whose body
    /// keeps the larger value (or NaN), tie-breaking to the lower index. This is
    /// the Phase 2b on-device sampling: the graph returns a token id, so a decode
    /// step ships 4 bytes back instead of a `[V]` logits copy. The reducer block
    /// args are named (not `%argN` / `%N`) so they never collide with the
    /// function args or the builder's SSA counter.
    pub fn argmax(&mut self, logits: &Val) -> Val {
        let v = logits.ty.shape[0];
        // issue #2873: IREE lowers a rank-1 reduction to one workgroup of one
        // lane, so a straight `reduce` over the whole vocabulary is serial
        // (3.9 ms for 128256 logits). Split it: reshape `[V]` to `[C, W]` with a
        // power-of-two `W` that divides `V`, argmax each row (parallel over C),
        // then argmax the C partials carrying their global vocabulary index.
        // Each stage uses the same NaN/tie-break reducer, so the composite is
        // the same first-max argmax as the unsplit form.
        let Some(width) = argmax_chunk_width(v) else {
            return self.argmax_unsplit(logits);
        };
        let chunks = v / width;
        let c0 = self.fresh();
        self.line(format!("{c0} = stablehlo.constant dense<0> : tensor<i32>"));
        let ninf = self.fresh();
        self.line(format!(
            "{ninf} = stablehlo.constant dense<0xFF800000> : tensor<f32>"
        ));
        let rows = self.fresh();
        self.line(format!(
            "{rows} = stablehlo.reshape {l} : (tensor<{v}xf32>) -> tensor<{chunks}x{width}xf32>",
            l = logits.name
        ));
        let iota = self.fresh();
        self.line(format!(
            "{iota} = stablehlo.iota dim = 1 : tensor<{chunks}x{width}xi32>"
        ));
        let part = self.fresh();
        self.line(format!(
            "{part}:2 = stablehlo.reduce({rows} init: {ninf}), ({iota} init: {c0}) across dimensions = [1] : (tensor<{chunks}x{width}xf32>, tensor<{chunks}x{width}xi32>, tensor<f32>, tensor<i32>) -> (tensor<{chunks}xf32>, tensor<{chunks}xi32>)"
        ));
        self.argmax_reducer_block();
        // Map each row's in-row index back to the vocabulary.
        let chunk = self.fresh();
        self.line(format!(
            "{chunk} = stablehlo.iota dim = 0 : tensor<{chunks}xi32>"
        ));
        let cw = self.fresh();
        self.line(format!(
            "{cw} = stablehlo.constant dense<{width}> : tensor<{chunks}xi32>"
        ));
        let base = self.fresh();
        self.line(format!(
            "{base} = stablehlo.multiply {chunk}, {cw} : tensor<{chunks}xi32>"
        ));
        let gidx = self.fresh();
        self.line(format!(
            "{gidx} = stablehlo.add {base}, {part}#1 : tensor<{chunks}xi32>"
        ));
        let res = self.fresh();
        self.line(format!(
            "{res}:2 = stablehlo.reduce({part}#0 init: {ninf}), ({gidx} init: {c0}) across dimensions = [0] : (tensor<{chunks}xf32>, tensor<{chunks}xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)"
        ));
        self.argmax_reducer_block();
        Val {
            name: format!("{res}#1"),
            ty: Ty::scalar("i32"),
        }
    }

    /// The unsplit rank-1 argmax used when the vocabulary is too small or too
    /// awkwardly sized to split (see [`argmax_chunk_width`]).
    fn argmax_unsplit(&mut self, logits: &Val) -> Val {
        let v = logits.ty.shape[0];
        let vf = Ty::f32(vec![v]).render();
        let vi = Ty::new(vec![v], "i32").render();
        let c0 = self.fresh();
        self.line(format!("{c0} = stablehlo.constant dense<0> : tensor<i32>"));
        let ninf = self.fresh();
        self.line(format!(
            "{ninf} = stablehlo.constant dense<0xFF800000> : tensor<f32>"
        ));
        let iota = self.fresh();
        self.line(format!("{iota} = stablehlo.iota dim = 0 : {vi}"));
        let res = self.fresh();
        self.line(format!(
            "{res}:2 = stablehlo.reduce({l} init: {ninf}), ({iota} init: {c0}) across dimensions = [0] : ({vf}, {vi}, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)",
            l = logits.name
        ));
        self.argmax_reducer_block();
        Val {
            name: format!("{res}#1"),
            ty: Ty::scalar("i32"),
        }
    }

    /// Batched on-device argmax over `[B, V]` -> `[B] i32`: the per-row argmax
    /// index (first-max, numpy/jax tie-break). Same reducer as `argmax`, here
    /// reducing the last axis of a 2-D logits tensor; the index iota is `[B, V]`
    /// with each row `0..V-1` (`iota dim = 1`). Returns the index result (`#1`)
    /// as a `[B] i32`. This is the batched-decode sampling tail: each step ships
    /// `B` token ids (`4*B` bytes) back instead of a `[B, V]` logits copy.
    pub fn argmax_batched(&mut self, logits: &Val) -> Val {
        let bsz = logits.ty.shape[0];
        let v = logits.ty.shape[1];
        let bvf = Ty::f32(vec![bsz, v]).render();
        let bvi = Ty::new(vec![bsz, v], "i32").render();
        let bf = Ty::f32(vec![bsz]).render();
        let bi = Ty::new(vec![bsz], "i32").render();
        let c0 = self.fresh();
        self.line(format!("{c0} = stablehlo.constant dense<0> : tensor<i32>"));
        let ninf = self.fresh();
        self.line(format!(
            "{ninf} = stablehlo.constant dense<0xFF800000> : tensor<f32>"
        ));
        let iota = self.fresh();
        self.line(format!("{iota} = stablehlo.iota dim = 1 : {bvi}"));
        let res = self.fresh();
        self.line(format!(
            "{res}:2 = stablehlo.reduce({l} init: {ninf}), ({iota} init: {c0}) across dimensions = [1] : ({bvf}, {bvi}, tensor<f32>, tensor<i32>) -> ({bf}, {bi})",
            l = logits.name
        ));
        self.argmax_reducer_block();
        Val {
            name: format!("{res}#1"),
            ty: Ty::new(vec![bsz], "i32"),
        }
    }

    /// The shared `stablehlo.reduce` reducer region for argmax (scalar or
    /// batched): keep the larger value (NaN-propagating), tie-break to the lower
    /// index. The block operates on scalars regardless of the reduced rank, so
    /// the same body serves both. Block args are named (not `%argN`/`%N`) so they
    /// never collide with the function args or the builder's SSA counter.
    fn argmax_reducer_block(&mut self) {
        self.line(
            "reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {"
                .to_string(),
        );
        let gt = self.fresh();
        self.line(format!(
            "  {gt} = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>"
        ));
        let nan = self.fresh();
        self.line(format!(
            "  {nan} = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>"
        ));
        let gt_nan = self.fresh();
        self.line(format!(
            "  {gt_nan} = stablehlo.or {gt}, {nan} : tensor<i1>"
        ));
        let eq = self.fresh();
        self.line(format!(
            "  {eq} = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>"
        ));
        let lt = self.fresh();
        self.line(format!(
            "  {lt} = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>"
        ));
        let eq_lt = self.fresh();
        self.line(format!("  {eq_lt} = stablehlo.and {eq}, {lt} : tensor<i1>"));
        let idx_pred = self.fresh();
        self.line(format!(
            "  {idx_pred} = stablehlo.or {gt_nan}, {eq_lt} : tensor<i1>"
        ));
        let mv = self.fresh();
        self.line(format!(
            "  {mv} = stablehlo.select {gt_nan}, %amv_l, %amv_r : tensor<i1>, tensor<f32>"
        ));
        let mi = self.fresh();
        self.line(format!(
            "  {mi} = stablehlo.select {idx_pred}, %ami_l, %ami_r : tensor<i1>, tensor<i32>"
        ));
        self.line(format!(
            "  stablehlo.return {mv}, {mi} : tensor<f32>, tensor<i32>"
        ));
        self.line("}".to_string());
    }

    // --- dot_general -------------------------------------------------------

    /// The operand `x` as [`Self::dot_general`] contracts it: converted to the
    /// narrow dot type when the graph precision demotes matmuls and `x` is f32,
    /// otherwise `x` itself (no op emitted). `dot_general` demotes each operand
    /// through this, so a caller that feeds one value to several contractions
    /// can demote it once up front and pass the narrow value instead.
    ///
    /// That matters when the value also reaches a dot through a reshape or a
    /// broadcast (issue #4189): the single-token MoE decode reshapes the hidden
    /// `[H] -> [1, H]`, then converts it once for the router dot and again
    /// after a `[1, H] -> [E, 1, H]` broadcast for the expert dots. IREE folds
    /// the convert of the broadcast and drops the unit dim, leaving an
    /// `unrealized_conversion_cast` chain `tensor<1xHxf32> -> tensor<1xHxf16> ->
    /// tensor<Hxf16>` that fails with "failed to legalize unresolved source
    /// materialization". Converting once and broadcasting the f16 value
    /// compiles, and is exact: a convert commutes with a broadcast or reshape.
    pub fn dot_operand(&mut self, x: &Val) -> Val {
        match self.precision.dot_elt() {
            Some(elt) if x.ty.elt == "f32" => self.convert(x, elt),
            _ => x.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dot_general(
        &mut self,
        lhs: &Val,
        rhs: &Val,
        lhs_batch: &[usize],
        rhs_batch: &[usize],
        lhs_contract: &[usize],
        rhs_contract: &[usize],
        out_shape: Vec<usize>,
    ) -> Val {
        // Low-precision mode: demote the f32 contraction inputs to the narrow
        // type, keeping the f32 accumulate + output (`ty` below stays f32). Only
        // matmuls change; norm/softmax/RoPE stay f32. No-op under `Precision::F32`.
        let lhs = self.dot_operand(lhs);
        let rhs = self.dot_operand(rhs);
        let (lhs, rhs) = (&lhs, &rhs);
        let ty = Ty::new(out_shape, "f32");
        let r = self.fresh();
        let batch = if lhs_batch.is_empty() && rhs_batch.is_empty() {
            String::new()
        } else {
            format!(
                "batching_dims = {} x {}, ",
                dims_list(lhs_batch),
                dims_list(rhs_batch)
            )
        };
        self.line(format!(
            "{} = stablehlo.dot_general {}, {}, {}contracting_dims = {} x {} : ({}, {}) -> {}",
            r,
            lhs.name,
            rhs.name,
            batch,
            dims_list(lhs_contract),
            dims_list(rhs_contract),
            lhs.ty.render(),
            rhs.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// A contraction that always retains f32 inputs. Audio cumulative
    /// normalization uses this for prefix sums, which must not inherit the
    /// model's BF16 projection policy.
    pub fn dot_general_f32(
        &mut self,
        lhs: &Val,
        rhs: &Val,
        lhs_contract: &[usize],
        rhs_contract: &[usize],
        out_shape: Vec<usize>,
    ) -> Val {
        assert_eq!(lhs.ty.elt, "f32");
        assert_eq!(rhs.ty.elt, "f32");
        let ty = Ty::f32(out_shape);
        let r = self.fresh();
        self.line(format!(
            "{} = stablehlo.dot_general {}, {}, contracting_dims = {} x {} : ({}, {}) -> {}",
            r,
            lhs.name,
            rhs.name,
            dims_list(lhs_contract),
            dims_list(rhs_contract),
            lhs.ty.render(),
            rhs.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// A batched contraction that never demotes its f32 inputs, whatever the
    /// graph precision. The SSM scan (issue #3337) runs its recurrence
    /// contractions through this so the state stays f32 on the f16 path.
    #[allow(clippy::too_many_arguments)]
    pub fn dot_general_keep_f32(
        &mut self,
        lhs: &Val,
        rhs: &Val,
        lhs_batch: &[usize],
        rhs_batch: &[usize],
        lhs_contract: &[usize],
        rhs_contract: &[usize],
        out_shape: Vec<usize>,
    ) -> Val {
        assert_eq!(lhs.ty.elt, "f32");
        assert_eq!(rhs.ty.elt, "f32");
        let ty = Ty::f32(out_shape);
        let r = self.fresh();
        let batch = if lhs_batch.is_empty() && rhs_batch.is_empty() {
            String::new()
        } else {
            format!(
                "batching_dims = {} x {}, ",
                dims_list(lhs_batch),
                dims_list(rhs_batch)
            )
        };
        self.line(format!(
            "{} = stablehlo.dot_general {}, {}, {}contracting_dims = {} x {} : ({}, {}) -> {}",
            r,
            lhs.name,
            rhs.name,
            batch,
            dims_list(lhs_contract),
            dims_list(rhs_contract),
            lhs.ty.render(),
            rhs.ty.render(),
            ty.render()
        ));
        Val { name: r, ty }
    }

    /// Convenience: y = x @ W^T for x:[K], W:[N,K] (weights stored [out,in]).
    /// Contracts x dim 0 with W dim 1, yielding [N]. No transpose needed.
    pub fn linear(&mut self, x: &Val, w: &Val) -> Val {
        let n = w.ty.shape[0];
        self.dot_general(x, w, &[], &[], &[0], &[1], vec![n])
    }

    /// Sequence-batched linear: y[L,N] = x[L,K] @ W^T for W:[N,K] (stored
    /// [out,in]). Contracts the feature dim (x dim 1, W dim 1), keeps the [L]
    /// row axis. The prefill analog of `linear` for `[Lp, ...]` activations.
    pub fn linear_seq(&mut self, x: &Val, w: &Val) -> Val {
        let l = x.ty.shape[0];
        let n = w.ty.shape[0];
        self.dot_general(x, w, &[], &[], &[1], &[1], vec![l, n])
    }

    /// y = x @ W for x:[K], W:[K,N] (weights stored [in,out], issue #2859).
    ///
    /// The checkpoint layout is `[out, in]`; the loader transposes it once at
    /// upload. Contracting the shared axis instead of the weight's last axis
    /// keeps IREE from materializing a `[out,in] -> [in,out]` transpose on every
    /// decode step, which was 59% of the step's device time.
    pub fn linear_t(&mut self, x: &Val, w: &Val) -> Val {
        let k = x.ty.shape[0];
        assert_eq!(k, w.ty.shape[0], "linear_t contracts the weight's in axis");
        let n = w.ty.shape[1];
        self.dot_general(x, w, &[], &[], &[0], &[0], vec![n])
    }

    /// Sequence-batched form of [`Self::linear_t`]: y[L,N] = x[L,K] @ W[K,N].
    pub fn linear_seq_t(&mut self, x: &Val, w: &Val) -> Val {
        let l = x.ty.shape[0];
        let k = x.ty.shape[1];
        assert_eq!(
            k, w.ty.shape[0],
            "linear_seq_t contracts the weight's in axis"
        );
        let n = w.ty.shape[1];
        self.dot_general(x, w, &[], &[], &[1], &[0], vec![l, n])
    }

    /// Linear over a projection weight in the layout this graph declares.
    pub fn linear_proj(&mut self, x: &Val, w: &Val) -> Val {
        if let Some(operand) = self.packed_operands.get(&w.name).cloned() {
            return self.native_qmv(x, &operand);
        }
        match self.projection_layout {
            ProjectionLayout::OutIn => self.linear(x, w),
            ProjectionLayout::InOut => self.linear_t(x, w),
        }
    }

    /// Sequence-batched [`Self::linear_proj`].
    ///
    /// With a packed operand this takes the multi-row native GEMV (issue #2922),
    /// which reduces every activation row against one weight read; otherwise
    /// the dense sequence contraction. In the single-sequence layout the packed
    /// path has only the one-row kernel, so a `[1, K]` activation (the
    /// per-layer input head of a decode step) runs through it.
    pub fn linear_seq_proj(&mut self, x: &Val, w: &Val) -> Val {
        if let Some(operand) = self.packed_operands.get(&w.name).cloned() {
            if matches!(self.projection_layout, ProjectionLayout::InOut) {
                assert_eq!(x.ty.shape[0], 1, "the InOut native GEMV runs one row");
                let row = self.reshape(x, vec![operand.input]);
                let y = self.native_qmv(&row, &operand);
                return self.reshape(&y, vec![1, operand.out]);
            }
            return self
                .native_qmv_rows(x, std::slice::from_ref(&operand))
                .pop()
                .expect("one result per packed operand");
        }
        match self.projection_layout {
            ProjectionLayout::OutIn => self.linear_seq(x, w),
            ProjectionLayout::InOut => self.linear_seq_t(x, w),
        }
    }

    /// Emit the native packed-weight GEMV (issue #2889).
    ///
    /// `y[n] = sum_k x[k] * (q[n,k] * scale[n,k/group] + bias[n,k/group])`,
    /// computed by the device kernel embedded in the module as an external
    /// executable (`csrc/qmv4.hip` on hip, `csrc/qmv4.cu` on cuda). Activations are narrowed to f16 (matching the `dot_general`
    /// operand demotion this replaces) and the kernel accumulates in f32.
    ///
    /// The kernel gives each output row one warp and each workgroup
    /// [`crate::native_qmv::ROWS_PER_BLOCK`] rows (issue #2891), so the
    /// dispatch's workgroup count is `ceil(N / ROWS_PER_BLOCK)` and `N` itself
    /// travels as a constant the kernel uses to bound its rows. Rows wider than
    /// [`crate::native_qmv::ROW_KERNEL_MIN_K`] use the block-per-row export
    /// instead, whose count is one workgroup per row.
    fn native_qmv(&mut self, x: &Val, operand: &PackedOperand) -> Val {
        assert!(
            matches!(self.projection_layout, ProjectionLayout::InOut),
            "the native packed projection is a single-sequence (InOut) path"
        );
        assert_eq!(
            x.ty.shape.len(),
            1,
            "the native GEMV consumes one activation row"
        );
        let k = x.ty.shape[0];
        let n = operand.out;
        assert_eq!(k, operand.input, "native GEMV contraction width mismatch");
        let xf16 = if x.ty.elt == "f16" {
            x.clone()
        } else {
            self.convert(x, "f16")
        };
        let (entry, groups) = crate::native_qmv::dispatch(k, n);
        let grid = self.fresh();
        self.line(format!("{grid} = arith.constant {groups} : index"));
        let k_i32 = self.fresh();
        self.line(format!("{k_i32} = arith.constant {k} : i32"));
        let n_i32 = self.fresh();
        self.line(format!("{n_i32} = arith.constant {n} : i32"));
        let result = self.fresh();
        let result_ty = Ty::f32(vec![n]);
        self.line(format!(
            "{result} = flow.dispatch {entry}[{grid}]\
             ({k_i32}, {n_i32}, {x}, {packed}, {scales}, {biases}) : \
             (i32, i32, {x_ty}, {packed_ty}, {scales_ty}, {biases_ty}) -> {result_ty}",
            x = xf16.name,
            x_ty = xf16.ty.render(),
            packed = operand.packed.name,
            packed_ty = operand.packed.ty.render(),
            scales = operand.scales.name,
            scales_ty = operand.scales.ty.render(),
            biases = operand.biases.name,
            biases_ty = operand.biases.ty.render(),
            result_ty = result_ty.render(),
        ));
        Val {
            name: result,
            ty: result_ty,
        }
    }

    /// Emit one native packed-weight GEMV over `B` activation rows (issue
    /// #2922): `[B, K] x [N, K/8] -> [B, N]` for one operand, or one `[B, Ni]`
    /// result per operand when two or three packed weights share the rows.
    ///
    /// The single-output and fused exports differ by binding count, so the entry
    /// point follows the group size, exactly like [`Self::native_qmv_multi`] for
    /// the single-row graphs. The kernel keeps one accumulator per row and reads
    /// each weight word once, so a fused q/k/v or gate/up launch stays one launch
    /// per layer rather than one per row. Supported batches are
    /// `1..=MAX_BATCH`; the ragged engine only emits its bundled `B` values.
    pub fn native_qmv_rows(&mut self, x: &Val, operands: &[PackedOperand]) -> Vec<Val> {
        assert!(
            matches!(self.projection_layout, ProjectionLayout::OutIn),
            "the multi-row native projection is a ragged (OutIn) path"
        );
        assert_eq!(
            x.ty.shape.len(),
            2,
            "the multi-row GEMV consumes [B, K] activations"
        );
        assert!(
            (1..=3).contains(&operands.len()),
            "the multi-row GEMV covers one to three weight sets"
        );
        let b = x.ty.shape[0];
        let k = x.ty.shape[1];
        assert!(
            (1..=crate::native_qmv::MAX_BATCH).contains(&b),
            "the multi-row GEMV supports B in 1..=MAX_BATCH"
        );
        for operand in operands {
            assert_eq!(k, operand.input, "multi-row GEMV contraction mismatch");
        }
        let total: usize = operands.iter().map(|operand| operand.out).sum();
        let (entry, groups) = match operands.len() {
            1 => crate::native_qmv::multi_dispatch(k, total),
            3 => crate::native_qmv::qkv_multi_dispatch(k, total),
            _ => crate::native_qmv::gateup_multi_dispatch(k, total),
        };
        let xf16 = if x.ty.elt == "f16" {
            x.clone()
        } else {
            self.convert(x, "f16")
        };
        let grid = self.fresh();
        self.line(format!("{grid} = arith.constant {groups} : index"));
        let mut args = Vec::with_capacity(2 + operands.len() * 4);
        let mut types = Vec::with_capacity(2 + operands.len() * 4);
        let k_i32 = self.fresh();
        self.line(format!("{k_i32} = arith.constant {k} : i32"));
        args.push(k_i32);
        types.push("i32".to_string());
        for operand in operands {
            let n_i32 = self.fresh();
            self.line(format!("{n_i32} = arith.constant {} : i32", operand.out));
            args.push(n_i32);
            types.push("i32".to_string());
        }
        // The kernel's last constant is the batch size, after the N values.
        let b_i32 = self.fresh();
        self.line(format!("{b_i32} = arith.constant {b} : i32"));
        args.push(b_i32);
        types.push("i32".to_string());
        args.push(xf16.name);
        types.push(xf16.ty.render());
        for operand in operands {
            args.push(operand.packed.name.clone());
            types.push(operand.packed.ty.render());
            args.push(operand.scales.name.clone());
            types.push(operand.scales.ty.render());
            args.push(operand.biases.name.clone());
            types.push(operand.biases.ty.render());
        }
        let results: Vec<String> = (0..operands.len()).map(|_| self.fresh()).collect();
        let vals: Vec<Val> = operands
            .iter()
            .zip(&results)
            .map(|(operand, name)| Val {
                name: name.clone(),
                ty: Ty::f32(vec![b, operand.out]),
            })
            .collect();
        let result_tys: Vec<String> = vals.iter().map(|val| val.ty.render()).collect();
        self.line(format!(
            "{} = flow.dispatch {}[{}]({}) : ({}) -> ({})",
            results.join(", "),
            entry,
            grid,
            args.join(", "),
            types.join(", "),
            result_tys.join(", "),
        ));
        vals
    }

    /// The packed operands behind each weight, or `None` when any of them is not
    /// registered (not native mode, or a projection the graph keeps dense).
    pub fn packed_group(&self, weights: &[&Val]) -> Option<Vec<PackedOperand>> {
        weights
            .iter()
            .map(|w| self.packed_operands.get(&w.name).cloned())
            .collect()
    }

    /// Project the MLP gate and up in one native dispatch when both are packed
    /// (issues #2895, #2922); otherwise the two per-projection calls at this
    /// graph's rank.
    pub fn gate_up_proj(&mut self, x: &Val, gate: &Val, up: &Val) -> (Val, Val) {
        if let Some(operands) = self.packed_group(&[gate, up]) {
            let mut outs = if x.ty.shape.len() == 2 {
                self.native_qmv_rows(x, &operands)
            } else {
                self.native_qmv_multi(x, &operands)
            };
            let u = outs.pop().expect("gate/up dispatch results");
            let g = outs.pop().expect("gate/up dispatch results");
            return (g, u);
        }
        if x.ty.shape.len() == 2 {
            return (self.linear_seq_proj(x, gate), self.linear_seq_proj(x, up));
        }
        (self.linear_proj(x, gate), self.linear_proj(x, up))
    }

    /// Emit one native GEMV dispatch over two or three packed weight sets that
    /// share the activation row (issue #2895). The exports differ by binding
    /// count, so the entry point follows the group size.
    pub fn native_qmv_multi(&mut self, x: &Val, operands: &[PackedOperand]) -> Vec<Val> {
        assert!(
            matches!(self.projection_layout, ProjectionLayout::InOut),
            "the native packed projections are a single-sequence (InOut) path"
        );
        assert_eq!(
            x.ty.shape.len(),
            1,
            "the native GEMV consumes one activation row"
        );
        assert!(
            operands.len() == 2 || operands.len() == 3,
            "the fused native GEMV covers two or three weight sets"
        );
        let k = x.ty.shape[0];
        for operand in operands {
            assert_eq!(k, operand.input, "fused native GEMV contraction mismatch");
        }
        let total: usize = operands.iter().map(|operand| operand.out).sum();
        let (entry, groups) = if operands.len() == 3 {
            crate::native_qmv::qkv_dispatch(k, total)
        } else {
            crate::native_qmv::gateup_dispatch(k, total)
        };
        let xf16 = if x.ty.elt == "f16" {
            x.clone()
        } else {
            self.convert(x, "f16")
        };
        let grid = self.fresh();
        self.line(format!("{grid} = arith.constant {groups} : index"));
        let mut args = Vec::with_capacity(2 + operands.len() * 4);
        let mut types = Vec::with_capacity(2 + operands.len() * 4);
        let k_i32 = self.fresh();
        self.line(format!("{k_i32} = arith.constant {k} : i32"));
        args.push(k_i32);
        types.push("i32".to_string());
        for operand in operands {
            let n_i32 = self.fresh();
            self.line(format!("{n_i32} = arith.constant {} : i32", operand.out));
            args.push(n_i32);
            types.push("i32".to_string());
        }
        args.push(xf16.name);
        types.push(xf16.ty.render());
        for operand in operands {
            args.push(operand.packed.name.clone());
            types.push(operand.packed.ty.render());
            args.push(operand.scales.name.clone());
            types.push(operand.scales.ty.render());
            args.push(operand.biases.name.clone());
            types.push(operand.biases.ty.render());
        }
        let results: Vec<String> = (0..operands.len()).map(|_| self.fresh()).collect();
        let vals: Vec<Val> = operands
            .iter()
            .zip(&results)
            .map(|(operand, name)| Val {
                name: name.clone(),
                ty: Ty::f32(vec![operand.out]),
            })
            .collect();
        let result_tys: Vec<String> = vals.iter().map(|val| val.ty.render()).collect();
        self.line(format!(
            "{} = flow.dispatch {}[{}]({}) : ({}) -> ({})",
            results.join(", "),
            entry,
            grid,
            args.join(", "),
            types.join(", "),
            result_tys.join(", "),
        ));
        vals
    }

    /// Linear projection over the final axis of an arbitrary-rank tensor.
    pub fn linear_last(&mut self, x: &Val, w: &Val) -> Val {
        let input = *x.ty.shape.last().expect("linear input rank");
        assert_eq!(input, w.ty.shape[1]);
        let rows = x.ty.shape[..x.ty.shape.len() - 1].iter().product();
        let flat = self.reshape(x, vec![rows, input]);
        let projected = self.linear_seq(&flat, w);
        let mut shape = x.ty.shape[..x.ty.shape.len() - 1].to_vec();
        shape.push(w.ty.shape[0]);
        self.reshape(&projected, shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_dot_emits_no_convert() {
        let mut b = Builder::new(); // default Precision::F32
        let x = Builder::arg(0, Ty::f32(vec![2048]));
        let w = Builder::arg(1, Ty::f32(vec![512, 2048]));
        let _ = b.linear(&x, &w);
        assert!(!b.body().contains("stablehlo.convert"));
        assert!(b.body().contains("stablehlo.dot_general"));
    }

    #[test]
    fn f16_dot_demotes_inputs_and_keeps_f32_accumulate() {
        let mut b = Builder::new().with_precision(Precision::F16);
        let x = Builder::arg(0, Ty::f32(vec![2048]));
        let w = Builder::arg(1, Ty::f32(vec![512, 2048]));
        let y = b.linear(&x, &w);
        let body = b.body();
        // Both f32 operands are demoted to f16 (two converts).
        assert_eq!(body.matches("stablehlo.convert").count(), 2);
        assert!(body.contains("-> tensor<2048xf16>"));
        assert!(body.contains("-> tensor<512x2048xf16>"));
        // The dot consumes f16 inputs but accumulates/outputs f32.
        assert!(body.contains("(tensor<2048xf16>, tensor<512x2048xf16>) -> tensor<512xf32>"));
        assert_eq!(y.ty.elt, "f32");
    }

    #[test]
    fn bf16_dot_demotes_to_bf16() {
        let mut b = Builder::new().with_precision(Precision::Bf16);
        let x = Builder::arg(0, Ty::f32(vec![8]));
        let w = Builder::arg(1, Ty::f32(vec![4, 8]));
        let _ = b.linear(&x, &w);
        assert!(b.body().contains("-> tensor<8xbf16>"));
        assert!(
            b.body()
                .contains("(tensor<8xbf16>, tensor<4x8xbf16>) -> tensor<4xf32>")
        );
    }

    #[test]
    fn default_precision_is_f16_on_gpu_and_f32_on_cpu() {
        assert_eq!(default_precision("metal"), Precision::F16);
        assert_eq!(default_precision("cuda"), Precision::F16);
        assert_eq!(default_precision("hip"), Precision::F16);
        assert_eq!(default_precision("local-task"), Precision::F32);
        assert_eq!(default_precision("local-sync"), Precision::F32);
    }

    /// The transposed-layout helpers contract the weight's in axis and keep the
    /// output width from its last axis (issue #2859).
    #[test]
    fn transposed_linear_contracts_the_in_axis() {
        let mut b = Builder::new();
        let x = Builder::arg(0, Ty::f32(vec![2048]));
        let w = Builder::arg(1, Ty::f32(vec![2048, 8192]));
        let y = b.linear_t(&x, &w);
        assert_eq!(y.ty.shape, vec![8192]);
        let body = b.body();
        assert!(
            body.contains("dot_general %arg0, %arg1, contracting_dims = [0] x [0]"),
            "{body}"
        );
        assert!(body.contains("(tensor<2048xf32>, tensor<2048x8192xf32>) -> tensor<8192xf32>"));
    }

    #[test]
    fn transposed_linear_seq_contracts_the_in_axis() {
        let mut b = Builder::new();
        let x = Builder::arg(0, Ty::f32(vec![64, 2048]));
        let w = Builder::arg(1, Ty::f32(vec![2048, 8192]));
        let y = b.linear_seq_t(&x, &w);
        assert_eq!(y.ty.shape, vec![64, 8192]);
        assert!(
            b.body().contains("contracting_dims = [1] x [0]"),
            "{}",
            b.body()
        );
    }

    /// issue #2873: a large, even vocabulary argmax is split into a rowwise
    /// stage (parallel over rows) and a small final stage that carries the
    /// global index, instead of one rank-1 reduce that IREE lowers to one lane.
    #[test]
    fn argmax_splits_a_large_vocabulary() {
        assert_eq!(argmax_chunk_width(128256), Some(256));
        assert_eq!(argmax_chunk_width(32000), Some(256));
        assert_eq!(argmax_chunk_width(262144), Some(512));
        let mut b = Builder::new();
        let logits = Builder::arg(0, Ty::f32(vec![128256]));
        let tok = b.argmax(&logits);
        assert_eq!(tok.ty.render(), Ty::scalar("i32").render());
        let body = b.body();
        assert!(
            body.contains("tensor<501x256xf32>"),
            "the split reshape is emitted: {body}"
        );
        assert_eq!(
            body.matches("stablehlo.reduce(").count(),
            2,
            "one rowwise stage and one combine stage"
        );
        assert!(
            body.contains("stablehlo.multiply") && body.contains("stablehlo.add"),
            "the in-row index is mapped to the vocabulary index"
        );
    }

    /// issue #2873: small or oddly sized vocabularies keep the single reduce.
    #[test]
    fn argmax_keeps_one_reduce_when_it_cannot_split() {
        assert_eq!(argmax_chunk_width(2048), None, "below the split threshold");
        assert_eq!(
            argmax_chunk_width(128255),
            None,
            "an odd vocabulary has no width"
        );
        let mut b = Builder::new();
        let logits = Builder::arg(0, Ty::f32(vec![2048]));
        let _ = b.argmax(&logits);
        let body = b.body();
        assert_eq!(body.matches("stablehlo.reduce(").count(), 1, "{body}");
        assert!(!body.contains("stablehlo.reshape"), "{body}");
    }

    /// Issue #612: only bf16-on-Metal is rejected; every other pair lowers. The
    /// `metal-spirv` target has no bf16 compute, but f16 / f32 lower on Metal and
    /// bf16 lowers on CUDA, HIP, and the CPU targets.
    #[test]
    fn precision_lowers_on_rejects_only_bf16_on_metal() {
        assert!(!precision_lowers_on("metal", Precision::Bf16));
        assert!(precision_lowers_on("metal", Precision::F16));
        assert!(precision_lowers_on("metal", Precision::F32));
        assert!(precision_lowers_on("cuda", Precision::Bf16));
        assert!(precision_lowers_on("hip", Precision::Bf16));
        assert!(precision_lowers_on("local-task", Precision::Bf16));
        assert!(precision_lowers_on("local-sync", Precision::Bf16));
    }

    /// Issue #613: only an ACTIVE packed build on Metal is rejected (the metal HAL
    /// driver faults on the packed prefill command buffer). Packed runs on CUDA, HIP,
    /// and the CPU targets, and an inactive packed path (`packed_active = false`) never
    /// trips the guard, so a non-packed Metal build is unaffected.
    #[test]
    fn packed_runs_on_rejects_only_active_packed_on_metal() {
        assert!(!packed_runs_on("metal", true));
        assert!(packed_runs_on("metal", false));
        assert!(packed_runs_on("cuda", true));
        assert!(packed_runs_on("hip", true));
        assert!(packed_runs_on("local-task", true));
        assert!(packed_runs_on("local-sync", true));
    }

    #[test]
    fn target_flags_for_hip_validates_rocm_target() {
        assert_eq!(
            target_flags_with_rocm_target("hip", Some("gfx1151")).unwrap(),
            vec![
                "--iree-hal-target-device=hip".to_string(),
                "--iree-rocm-target=gfx1151".to_string(),
            ]
        );
        assert_eq!(
            target_flags_with_rocm_target("hip", Some("  gfx90a \n")).unwrap(),
            vec![
                "--iree-hal-target-device=hip".to_string(),
                "--iree-rocm-target=gfx90a".to_string(),
            ]
        );
        assert_eq!(
            target_flags_with_rocm_target("hip", Some("GFX1151")).unwrap(),
            vec![
                "--iree-hal-target-device=hip".to_string(),
                "--iree-rocm-target=gfx1151".to_string(),
            ]
        );
        let unset_err = target_flags_with_rocm_target("hip", None).unwrap_err();
        assert!(unset_err.contains("[compile]"));
        assert!(unset_err.contains("MLXCEL_XLA_ROCM_TARGET"));

        let empty_err = target_flags_with_rocm_target("hip", Some("   ")).unwrap_err();
        assert!(empty_err.contains("requires MLXCEL_XLA_ROCM_TARGET"));

        let ambig_err = target_flags_with_rocm_target("hip", Some("gfx1100,gfx1151")).unwrap_err();
        assert!(ambig_err.contains("ambiguous MLXCEL_XLA_ROCM_TARGET"));

        let bad_err = target_flags_with_rocm_target("hip", Some("sm_80")).unwrap_err();
        assert!(bad_err.contains("invalid MLXCEL_XLA_ROCM_TARGET"));
    }

    #[test]
    fn resolve_precision_validates_and_defaults() {
        assert_eq!(
            resolve_precision_checked_with_override("hip", None).unwrap(),
            Precision::F16
        );
        assert_eq!(
            resolve_precision_checked_with_override("hip", Some("f16")).unwrap(),
            Precision::F16
        );
        assert_eq!(
            resolve_precision_checked_with_override("hip", Some("  f32 \n")).unwrap(),
            Precision::F32
        );
        assert_eq!(
            resolve_precision_checked_with_override("hip", Some("bf16")).unwrap(),
            Precision::Bf16
        );
        assert_eq!(
            resolve_precision_checked_with_override("local-task", None).unwrap(),
            Precision::F32
        );
        let err_bad = resolve_precision_checked_with_override("hip", Some("fp8")).unwrap_err();
        assert!(err_bad.contains("[compile] unsupported MLXCEL_XLA_PRECISION"));
        let err_metal_bf16 =
            resolve_precision_checked_with_override("metal", Some("bf16")).unwrap_err();
        assert!(err_metal_bf16.contains("metal-spirv"));
    }

    #[test]
    fn native_dispatch_i32_preflight_rejects_dimensions_and_products() {
        assert_eq!(
            checked_native_i32_dim("dimension", i32::MAX as usize).unwrap(),
            i32::MAX
        );
        assert!(
            checked_native_i32_dim("dimension", i32::MAX as usize + 1)
                .unwrap_err()
                .contains("exceeds the signed i32 dispatch maximum")
        );
        assert!(
            checked_native_i32_product("length", &[i32::MAX as usize, 2])
                .unwrap_err()
                .contains("exceeds the signed i32 dispatch maximum")
        );
        assert!(
            checked_native_i32_product("length", &[usize::MAX, 2])
                .unwrap_err()
                .contains("overflow usize")
        );
    }

    /// 4-bit affine dequant-in-graph (issue #516): a `[out, in_packed]` ui32 weight
    /// unpacks into `per_u32 = 8` lanes (shifts 0,4,..,28; mask 0xF), converts to
    /// f32, and applies `q*scale + bias`, yielding a `[out, in]` f32 weight.
    #[test]
    fn dequant_affine_4bit_unpacks_eight_lanes_to_f32() {
        let mut b = Builder::new();
        // [out=2, in_packed=1] ui32 -> in=8; scales/biases [2,1] f16 (group_size 8).
        let packed = Builder::arg(0, Ty::new(vec![2, 1], "ui32"));
        let scales = Builder::arg(1, Ty::new(vec![2, 1], "f16"));
        let biases = Builder::arg(2, Ty::new(vec![2, 1], "f16"));
        let w = b.dequant_affine(&packed, &scales, &biases, 4, 8);
        let body = b.body();
        assert_eq!(w.ty.shape, vec![2, 8], "reconstructed weight is [out, in]");
        assert_eq!(w.ty.elt, "f32", "reconstructed weight is f32");
        assert!(
            body.contains("dense<[0, 4, 8, 12, 16, 20, 24, 28]> : tensor<8xui32>"),
            "4-bit per-lane shift amounts:\n{body}"
        );
        assert!(body.contains("stablehlo.shift_right_logical"));
        assert!(
            body.contains("dense<15> : tensor<2x1x8xui32>"),
            "4-bit mask 0xF splat:\n{body}"
        );
        assert!(body.contains("stablehlo.and "));
        assert!(
            body.contains("(tensor<2x8xui32>) -> tensor<2x8xf32>"),
            "unpacked q widened to f32:\n{body}"
        );
        assert!(body.contains("stablehlo.multiply"), "q * scale");
        assert!(body.contains("stablehlo.add "), "+ bias");
    }

    /// bf16 affine metadata (issue #603): the scales/biases args keep their bf16
    /// type and widen to f32 in the graph before `q*scale + bias`, exactly like
    /// the f16 form, so the reconstructed weight is the same f32 `[out, in]`.
    #[test]
    fn dequant_affine_bf16_metadata_widens_to_f32_in_graph() {
        let mut b = Builder::new();
        let packed = Builder::arg(0, Ty::new(vec![2, 1], "ui32"));
        let scales = Builder::arg(1, Ty::new(vec![2, 1], "bf16"));
        let biases = Builder::arg(2, Ty::new(vec![2, 1], "bf16"));
        let w = b.dequant_affine(&packed, &scales, &biases, 4, 8);
        let body = b.body();
        assert_eq!(w.ty.shape, vec![2, 8]);
        assert_eq!(w.ty.elt, "f32");
        assert_eq!(
            body.matches("stablehlo.convert %arg1 : (tensor<2x1xbf16>) -> tensor<2x1xf32>")
                .count()
                + body
                    .matches("stablehlo.convert %arg2 : (tensor<2x1xbf16>) -> tensor<2x1xf32>")
                    .count(),
            2,
            "both bf16 metadata args widen to f32:\n{body}"
        );
        assert!(
            !body.contains("xf16>"),
            "no f16 type in the bf16 form:\n{body}"
        );

        // The f16 form is the same graph with only the metadata type changed.
        let mut f = Builder::new();
        let s16 = Builder::arg(1, Ty::new(vec![2, 1], "f16"));
        let b16 = Builder::arg(2, Ty::new(vec![2, 1], "f16"));
        f.dequant_affine(&packed, &s16, &b16, 4, 8);
        assert_eq!(f.body().replace("xf16>", "xbf16>"), body);
    }

    /// f32 metadata (issue #4250) needs no widening, and on values f16 holds
    /// exactly the reconstructed weight equals the f16 form's.
    #[test]
    fn dequant_affine_f32_metadata_matches_the_f16_form() {
        use super::super::hlo_eval_tests::{Eval, Tensor};
        let words = [0x7654_3210_u32, 0xFEDC_BA98, 0x0F1E_2D3C, 0x89AB_CDEF];
        let eval = |elt: &'static str| {
            let mut b = Builder::new();
            // [out=2, in_packed=2] ui32 -> in=16; two groups of eight per row.
            let packed = Builder::arg(0, Ty::new(vec![2, 2], "ui32"));
            let scales = Builder::arg(1, Ty::new(vec![2, 2], elt));
            let biases = Builder::arg(2, Ty::new(vec![2, 2], elt));
            let w = b.dequant_affine(&packed, &scales, &biases, 4, 8);
            assert_eq!((w.ty.shape.as_slice(), w.ty.elt), (&[2, 16][..], "f32"));
            let args = vec![
                Tensor::from_u32(vec![2, 2], &words),
                Tensor::new(vec![2, 2], vec![0.5, -0.25, 2.0, 0.125]),
                Tensor::new(vec![2, 2], vec![-1.0, 0.75, 0.0, 3.5]),
            ];
            (
                Eval::new(b.body(), args).get(&w.name),
                b.body().matches("stablehlo.convert").count(),
            )
        };
        let (wide, wide_converts) = eval("f32");
        let (narrow, narrow_converts) = eval("f16");
        assert_eq!(wide, narrow);
        assert_eq!(wide.data[..3], [-1.0, -0.5, 0.0]);
        assert_eq!(wide.data[8..10], [-1.25, -1.5]);
        // Only the unpacked lanes convert; the f16 form also widens the pair.
        assert_eq!((wide_converts, narrow_converts), (1, 3));
    }

    #[test]
    #[should_panic(expected = "matching f16 or bf16 pair")]
    fn dequant_affine_rejects_mismatched_metadata() {
        let mut b = Builder::new();
        let packed = Builder::arg(0, Ty::new(vec![2, 1], "ui32"));
        let scales = Builder::arg(1, Ty::new(vec![2, 1], "bf16"));
        let biases = Builder::arg(2, Ty::new(vec![2, 1], "f16"));
        b.dequant_affine(&packed, &scales, &biases, 4, 8);
    }

    /// The in-graph MXFP4 decode is the host decode bit for bit (issue #4249):
    /// a `[2, 64]` weight holding every nibble in each of its four groups, under
    /// every E8M0 byte (a real gpt-oss-20b bank uses 115 to 136). Zeros keep
    /// their sign, and the byte 255 is NaN.
    #[test]
    fn dequant_mxfp4_matches_the_host_decode() {
        use super::super::hlo_eval_tests::{Eval, Tensor};
        use crate::weights_block_float::dequantize_block_float;
        use mlxcel_model_spec::quant::{QuantMode, QuantSpec};
        let mut b = Builder::new();
        let packed = Builder::arg(0, Ty::new(vec![2, 8], "ui32"));
        let scales = Builder::arg(1, Ty::new(vec![2, 2], "ui8"));
        let w = b.dequant_block_float(&packed, &scales, QuantMode::Mxfp4, None);
        assert_eq!((w.ty.shape.as_slice(), w.ty.elt), (&[2, 64][..], "f32"));
        // Each four-word group holds every nibble twice, in its own order.
        let words: Vec<u32> = [
            [0x7654_3210, 0xFEDC_BA98, 0x0123_4567, 0x89AB_CDEF],
            [0xFEDC_BA98, 0x7654_3210, 0x89AB_CDEF, 0x0123_4567],
            [0x0F1E_2D3C, 0x4B5A_6978, 0x8796_A5B4, 0xC3D2_E1F0],
            [0xC3D2_E1F0, 0x8796_A5B4, 0x4B5A_6978, 0x0F1E_2D3C],
        ]
        .concat();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let spec = QuantSpec {
            mode: QuantMode::Mxfp4,
            bits: 4,
            group_size: 32,
            global_scale: false,
        };
        let mut checked = std::collections::HashSet::new();
        for group in (0..=u8::MAX).collect::<Vec<_>>().chunks_exact(4) {
            let host = dequantize_block_float(&bytes, group, 2, 8, spec, None).unwrap();
            let args = vec![
                Tensor::from_u32(vec![2, 8], &words),
                Tensor::new(vec![2, 2], group.iter().map(|&s| f32::from(s)).collect()),
            ];
            let got = Eval::new(b.body(), args).get(&w.name);
            for (i, (g, h)) in got.data.iter().zip(&host).enumerate() {
                let same = g.to_bits() == h.to_bits() || (g.is_nan() && h.is_nan());
                assert!(same, "scales {group:?} at {i}: {g} is not {h}");
            }
            checked.extend(host.iter().map(|v| v.to_bits()));
        }
        assert!(checked.contains(&6.0f32.to_bits()) && checked.contains(&(-0.0f32).to_bits()));
    }

    /// 8-bit affine dequant-in-graph: `per_u32 = 4` lanes (shifts 0,8,16,24; mask
    /// 0xFF). Exercises the other supported bit width.
    #[test]
    fn dequant_affine_8bit_unpacks_four_lanes() {
        let mut b = Builder::new();
        // [out=1, in_packed=2] ui32 -> in=8; scales/biases [1,2] f16 (group_size 4).
        let packed = Builder::arg(0, Ty::new(vec![1, 2], "ui32"));
        let scales = Builder::arg(1, Ty::new(vec![1, 2], "f16"));
        let biases = Builder::arg(2, Ty::new(vec![1, 2], "f16"));
        let w = b.dequant_affine(&packed, &scales, &biases, 8, 4);
        let body = b.body();
        assert_eq!(w.ty.shape, vec![1, 8]);
        assert!(
            body.contains("dense<[0, 8, 16, 24]> : tensor<4xui32>"),
            "8-bit per-lane shift amounts:\n{body}"
        );
        assert!(
            body.contains("dense<255> : tensor<1x2x4xui32>"),
            "8-bit mask 0xFF splat:\n{body}"
        );
    }
}
