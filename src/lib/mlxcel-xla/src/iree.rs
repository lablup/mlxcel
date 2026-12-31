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

//! IREE execution path (issue #449 Phase 3 M2), compiled only under the `iree`
//! feature.
//!
//! [`IreeLlama`] is the safe Rust owner of the C shim (`csrc/xla_iree.c`). On
//! [`IreeLlama::load`] it (1) reads the model's `config.json` into an emitter
//! [`Config`], (2) emits the `prefill` / `decode_step` StableHLO graphs from that
//! config (the #451 emitter, ending in an on-device argmax) and compiles them to
//! vmfbs with the dist's `iree-compile`, cached by content hash, (3) loads the
//! weights as f32 (widening bf16 / f16, copying f32, or dequantizing MLX 4 / 8-bit
//! affine weights) in the emitter's arg order, from either a single-file
//! `model.safetensors` or a sharded checkpoint (via its
//! `model.safetensors.index.json`, which is how the big untied models ship), and
//! (4) hands all of it to the
//! shim, which keeps the weights resident on the device and threads the KV cache
//! across steps. Then [`IreeLlama::prefill`] / [`IreeLlama::decode`] are token-in
//! / token-out. Emitting from config (issue #449 M3 Stage 2d) replaced the bundled
//! Llama-3.2-1B `.mlir` assets, so any checkpoint of a supported dense family loads:
//! Llama, Qwen2, Qwen3, Gemma1/2/3, SmolLM3, OLMo2/3, Seed-OSS, MiMo, InternLM3,
//! ExaOne (issues #497 / #499), and the parallel-block / norm-variant pack Cohere,
//! Cohere2, Phi3, StableLM, StarCoder2, Granite, MiniCPM (issue #498). Each family's
//! per-layer weight order in `weight_specs` (`weights.rs`) mirrors the emitter's arg
//! schedule: the q/k/v biases, the Qwen3 / Gemma3 / OLMo2/3 q/k norms, the Gemma2/3
//! feed-forward norms, the OLMo2/3 absence of an `input_layernorm`, the #498
//! LayerNorm / o_proj / MLP biases and dense StarCoder2 MLP, and the fused Phi3
//! `qkv_proj` / `gate_up_proj` (read once and row-sliced into the separate args). An
//! untied checkpoint (`tie_word_embeddings = false`, e.g. Llama-3.1-8B, larger
//! Qwen2.5, OLMo2/3, Phi3, StableLM, MiniCPM) adds its `lm_head.weight`, matching the
//! separate `params['lm_head']` arg the emitter takes for the final projection.
//!
//! Proven token-exact against the HF temp-0 reference in
//! `spike/openxla/artifacts/results.json` before being vendored from the
//! standalone gate (`spike/iree-ffi`).

use std::ffi::CString;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::os::raw::{c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use mlxcel_core::session::PreparedPrefill;
use safetensors::{Dtype, SafeTensors};

use crate::emitter::{
    Config, DeepStackConfig, Gemma3nConfig, LlavaVisionConfig, OnePassReason, PackedExpertSpecs,
    Precision, PrefillEntry, PrefillPlan, ProjectionLayout, QuantConfig, QuantScaleDtype,
    StateTensorSpec, VisionProjector, WeightScheme, check_packed_supported,
    emit_decode_ragged_with_native, emit_decode_with_native, emit_gemma3n_decode_ragged_with_qmv,
    emit_gemma3n_decode_with_qmv, emit_gemma3n_prefill_embeddings_ple_with_qmv,
    emit_gemma3n_prefill_with_qmv, emit_prefill_embeddings_deepstack_with,
    emit_prefill_embeddings_with, emit_prefill_with, gemma3n_qmv_artifact_identity,
    gemma3n_qmv_is_available, gemma3n_weight_specs, mla_absorb_requested, quant_in_graph,
    refuse_attention_past_chunk, resolve_pinned_precision_with_override, resolve_quant_scale_dtype,
};
#[cfg(feature = "diagnostics")]
use crate::emitter::{
    Gemma3nDiagnosticLayout, emit_gemma3n_all_layer_diagnostics_with_qmv,
    emit_gemma3n_prefill_diagnostics_with_qmv, emit_prefill_embeddings_deepstack_diagnostics_with,
};
use crate::prepared::{
    DecodePositionState, PreparedIreePrefill, PreparedPositionMode, canonical_text_positions,
    validate_slot,
};
use crate::prepared_deepstack::PreparedDeepStack;
use crate::prepared_gemma3::{
    GEMMA3_VLM_NEWLINE_WRAPPER_TOKEN_ID, Gemma3VlmCompatibilityContract,
    bind_gemma3_vlm_compatibility,
};
use crate::shard_path::required_shard_files;
use crate::state_ffi::StateFfi;
use crate::{DeepStackFeatures, DeepStackPreparedPrefill, Gemma3nDensePle, Gemma3nPreparedPrefill};
// The loader reads the per-architecture checkpoint-weight order from
// `weights::weight_specs`, which sources its names from `weight_names::scheme_names`
// (issue #499 naming schemes) and covers the #498 dense pack (LayerNorm / o_proj /
// MLP biases, the dense StarCoder2 MLP, and the row-sliced fused Phi3 projections)
// and the #500 MoE expert bank (the stacked `switch_mlp` weights, dequantized with
// `dequantize_affine_stacked`, called per tensor spec from `iree_quant_load`).
// Both are pure-Rust and unit-tested without `iree`.
use crate::checkpoint_shapes::whole_graph_shape;
use crate::weights::{
    QuantPart, WeightSpec, bf16_to_f32, f16_to_f32, f32_le_to_f32, pack_f16, slice_rows,
    transpose_projection, weight_specs,
};

/// Weight-buffer element dtype passed to the C shim (issue #516 per-weight ABI):
/// f32 (a widened / dequantized weight), or f16 / packed-U32 for the raw parts of an
/// MLX-quantized projection on the packed path. Kept in sync with the
/// `switch` in `csrc/xla_iree.c`. The packed path's scales/biases take
/// [`QuantScaleDtype::weight_dtype_code`] instead (1 f16, 3 bf16, 0 f32 or 4 uint8, issue #603).
const WDT_F32: c_int = 0;
const WDT_F16: c_int = 1;
const WDT_U32: c_int = 2;

/// C-side tensor element types. Keep in sync with `xla_tensor_desc` validation
/// in `csrc/xla_iree.c`.
const TENSOR_F32: c_int = 0;
const TENSOR_I32: c_int = 1;

/// Explicit tensor descriptor crossing the C ABI. Every input includes its byte
/// length, dtype, rank, and complete static shape; the shim revalidates these
/// fields before constructing an IREE buffer view.
#[repr(C)]
struct XlaTensorDesc {
    data: *const c_void,
    byte_length: usize,
    dtype: c_int,
    rank: c_int,
    dims: [i64; 4],
}

impl XlaTensorDesc {
    fn f32(data: &[f32], shape: &[usize]) -> Result<Self, String> {
        Self::new(
            data.as_ptr().cast(),
            data.len(),
            std::mem::size_of::<f32>(),
            TENSOR_F32,
            shape,
        )
    }

    fn i32(data: &[i32], shape: &[usize]) -> Result<Self, String> {
        Self::new(
            data.as_ptr().cast(),
            data.len(),
            std::mem::size_of::<i32>(),
            TENSOR_I32,
            shape,
        )
    }

    fn new(
        data: *const c_void,
        elements: usize,
        element_size: usize,
        dtype: c_int,
        shape: &[usize],
    ) -> Result<Self, String> {
        if shape.len() > 4 {
            return Err(format!(
                "IREE tensor descriptor rank {} exceeds 4",
                shape.len()
            ));
        }
        let expected = shape
            .iter()
            .try_fold(1usize, |count, &dim| count.checked_mul(dim))
            .ok_or_else(|| "IREE tensor descriptor element count overflowed".to_string())?;
        if elements != expected {
            return Err(format!(
                "IREE tensor descriptor element count {elements} disagrees with shape {shape:?} ({expected})"
            ));
        }
        let byte_length = elements
            .checked_mul(element_size)
            .ok_or_else(|| "IREE tensor descriptor byte count overflowed".to_string())?;
        let mut dims = [0i64; 4];
        for (index, &dim) in shape.iter().enumerate() {
            dims[index] = i64::try_from(dim)
                .map_err(|_| format!("IREE tensor dimension {dim} does not fit i64"))?;
        }
        Ok(Self {
            data,
            byte_length,
            dtype,
            rank: c_int::try_from(shape.len())
                .map_err(|_| format!("IREE tensor rank {} does not fit c_int", shape.len()))?,
            dims,
        })
    }
}

/// A resident-weight host buffer, kept alive until the shim copies it to the device.
/// f32 values (a widened / dequantized weight, the proven path), f16 values (an
/// f16-resident projection, issue #572), or raw bytes (an MLX packed-U32 weight or
/// its f16, bf16, f32 or uint8 scales / biases, issue #516 packed path).
enum WeightBuf {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Raw(Vec<u8>),
}

impl WeightBuf {
    /// Host pointer to the buffer bytes (the shim copies `nelem * dtype_size` of them).
    fn as_u8_ptr(&self) -> *const u8 {
        match self {
            WeightBuf::F32(v) => v.as_ptr() as *const u8,
            WeightBuf::F16(v) => v.as_ptr() as *const u8,
            WeightBuf::Raw(v) => v.as_ptr(),
        }
    }

    /// Bytes the shim copies for this weight (issue #2961: upload accounting).
    fn byte_len(&self) -> u64 {
        match self {
            WeightBuf::F32(v) => (v.len() as u64) * 4,
            WeightBuf::F16(v) => (v.len() as u64) * 2,
            WeightBuf::Raw(v) => v.len() as u64,
        }
    }
}

/// What one `upload_weights_with_sink` pass spent, split by stage (issue #2961).
///
/// The ragged f16 load path reports about 4 s in `ragged-context-and-upload`,
/// which lumps module load together with host dequantization, f16 packing and
/// the device copies. These counters separate the three so the regression can
/// be attributed instead of guessed.
#[derive(Default)]
struct WeightUploadStats {
    /// Device uploads issued, one per weight spec.
    tensors: usize,
    /// Bytes copied to the device across every upload.
    uploaded_bytes: u64,
    /// Host widening: affine dequantization or bf16/f16/f32 conversion.
    widen_micros: u128,
    /// f16 packing of the widened projection weights.
    pack_micros: u128,
    /// Time inside the sink, i.e. the shim copy to the device.
    upload_micros: u128,
}

impl WeightUploadStats {
    /// Extra `key=value` fields appended to the phase line. Silent-free: the
    /// caller only prints this when `MLXCEL_XLA_LOAD_TIMING` is set.
    fn detail(&self) -> String {
        format!(
            "tensors={} uploaded_bytes={} dequantize_ms={} pack_ms={} copy_ms={}",
            self.tensors,
            self.uploaded_bytes,
            self.widen_micros / 1000,
            self.pack_micros / 1000,
            self.upload_micros / 1000,
        )
    }
}

fn load_timing_enabled() -> bool {
    std::env::var_os("MLXCEL_XLA_LOAD_TIMING").is_some()
}

fn current_rss_kib() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|value| value.split_whitespace().next())
        .and_then(|value| value.parse().ok())
}

fn report_load_timing(label: &str, started: std::time::Instant) {
    report_load_timing_detail(label, started, None);
}

/// The one line format every load phase prints. Kept separate from the env gate
/// so the shape is unit-testable without touching process-global environment.
fn load_timing_line(label: &str, elapsed_ms: u128, rss_kib: &str, detail: Option<&str>) -> String {
    match detail {
        Some(detail) => {
            format!(
                "mlxcel-xla-load: phase={label} elapsed_ms={elapsed_ms} rss_kib={rss_kib} {detail}"
            )
        }
        None => format!("mlxcel-xla-load: phase={label} elapsed_ms={elapsed_ms} rss_kib={rss_kib}"),
    }
}

/// [`report_load_timing`] with extra `key=value` fields, for a phase that has
/// counters of its own (issue #2961). One env gate and one line format: a
/// detail line stays silent unless `MLXCEL_XLA_LOAD_TIMING` is set.
fn report_load_timing_detail(label: &str, started: std::time::Instant, detail: Option<&str>) {
    if load_timing_enabled() {
        let rss = current_rss_kib()
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unavailable".to_string());
        eprintln!(
            "{}",
            load_timing_line(label, started.elapsed().as_millis(), &rss, detail)
        );
    }
}

/// Opaque handle to the C-side execution context.
#[repr(C)]
struct XlaCtx {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn xla_llama_create(
        device: *const c_char,
        prefill: *const c_char,
        prefill_embeddings: *const c_char,
        prefill_embeddings_deepstack: *const c_char,
        decode: *const c_char,
        prefill_diagnostics: *const c_char,
        compatibility_fingerprint: u64,
        n_weights: c_int,
        weight_data: *const *const c_void,
        weight_dtypes: *const c_int,
        weight_ranks: *const c_int,
        weight_dims: *const i64,
        context_capacity: c_int,
        hidden_size: c_int,
        position_mode: c_int,
        prefill_embeddings_kind: c_int,
        dense_ple_layers: c_int,
        dense_ple_hidden: c_int,
        model_layers: c_int,
        deepstack_layers: c_int,
        deepstack_visual_positions: c_int,
        deepstack_target_layers: *const c_int,
        has_adapter_modes: c_int,
        local_task_workers: c_int,
        has_kv: c_int,
        n_state: c_int,
        state_ranks: *const c_int,
        state_dims: *const i64,
        state_elems: *const c_int,
        pool_bytes: u64,
    ) -> *mut XlaCtx;
    /// Release the device pool's unused memory (issue #4469).
    fn xla_llama_trim_pool(c: *mut XlaCtx);
    /// Start a recurrent sequence from the zero state without a prefill (an
    /// empty prompt prefix); the next decode imports it (issue #3339).
    fn xla_llama_state_reset(c: *mut XlaCtx) -> c_int;
    /// Forget the current sequence's recurrent state, so a decode refuses until
    /// a prefill or a state reset succeeds (a no-op without state).
    fn xla_llama_state_drop(c: *mut XlaCtx);
    fn xla_llama_upload_weight(
        c: *mut XlaCtx,
        i: c_int,
        weight_data: *const c_void,
        weight_dtype: c_int,
        weight_rank: c_int,
        weight_dims: *const i64,
    ) -> c_int;
    fn xla_llama_prefill(
        c: *mut XlaCtx,
        adapter_mode: c_int,
        tokens: *const c_int,
        lp: c_int,
        positions: *const c_int,
        real_len: c_int,
        out_token: *mut c_int,
    ) -> c_int;
    fn xla_llama_decode(
        c: *mut XlaCtx,
        adapter_mode: c_int,
        token: c_int,
        pos: c_int,
        cache_len: c_int,
        out_token: *mut c_int,
    ) -> c_int;
    fn xla_llama_decode_mrope(
        c: *mut XlaCtx,
        adapter_mode: c_int,
        token: c_int,
        positions: *const c_int,
        cache_len: c_int,
        out_token: *mut c_int,
    ) -> c_int;
    // Ragged continuous-batching (#449 M3 Stage 2b/2d). `ragged_reset` sizes the
    // batch; the `_logits` calls run one slot's prefill / all B slots' decode and
    // copy the per-row `[vocab]` logits to host so the engine samples there (Stage
    // 2d). `prefill_slot_logits` also does the device-side KV slot write.
    fn xla_llama_ragged_reset(c: *mut XlaCtx, bsz: c_int) -> c_int;
    /// Record the ragged batch size baked into this context's decode graph.
    /// Must be called before the first `xla_llama_ragged_reset`.
    fn xla_llama_ragged_bind(c: *mut XlaCtx, compiled_b: c_int) -> c_int;
    /// Mark one batch slot invalid before a request is admitted into it, so a
    /// request refused on the Rust side never leaves the slot's previous KV or
    /// recurrent state live for the ragged decode (issue #3340).
    fn xla_llama_slot_invalidate(c: *mut XlaCtx, slot: c_int) -> c_int;
    /// Record how the prefill entries run (issue #4417): tokens per chunk of
    /// the token and embeddings entries (0 for one pass) and the
    /// `[layers, heads, width]` of a cache row.
    fn xla_llama_set_prefill_chunks(
        c: *mut XlaCtx,
        token_chunk: c_int,
        embeddings_chunk: c_int,
        kv_layers: c_int,
        kv_heads: c_int,
        kv_width: c_int,
    ) -> c_int;
    /// Test support: fail the given 1-based chunk of every chunked prefill.
    #[cfg(feature = "test-support")]
    fn xla_test_set_prefill_chunk_failure(c: *mut XlaCtx, chunk: c_int);
    #[cfg(feature = "test-support")]
    fn xla_test_pool_probe(c: *const XlaCtx, out: *mut u64) -> c_int;
    /// Test support (issue #3340): allocations of the per-slot recurrent-state
    /// set and their device bytes.
    #[cfg(feature = "test-support")]
    fn xla_test_batch_state_allocs() -> u64;
    #[cfg(feature = "test-support")]
    fn xla_test_batch_state_bytes() -> u64;
    #[cfg(feature = "test-support")]
    fn xla_test_batch_state_reset_counters();
    /// Test support (issue #2923): host-mirror and host-to-device byte counters
    /// for the lazy rank-5 batch-KV allocation path.
    #[cfg(feature = "test-support")]
    fn xla_test_batch_kv_host_bytes() -> u64;
    #[cfg(feature = "test-support")]
    fn xla_test_batch_kv_h2d_bytes() -> u64;
    #[cfg(feature = "test-support")]
    fn xla_test_batch_kv_reset_counters();
    /// Test support (issue #2923): force the V transfer of the next prefill
    /// slot store to fail, and read one slot's KV validity flag.
    #[cfg(feature = "test-support")]
    fn xla_test_set_slot_store_failure(c: *mut XlaCtx, fail: c_int);
    #[cfg(feature = "test-support")]
    fn xla_test_set_decode_failure(c: *mut XlaCtx, rc: c_int);
    #[cfg(feature = "test-support")]
    fn xla_test_slot_valid(c: *const XlaCtx, slot: c_int) -> c_int;
    /// Test support (issue #2961): resident-weight upload call and byte
    /// counters, so a device test can prove every weight uploads once and a
    /// bucket context uploads none.
    #[cfg(feature = "test-support")]
    fn xla_test_weight_upload_calls_get() -> u64;
    #[cfg(feature = "test-support")]
    fn xla_test_weight_upload_bytes_get() -> u64;
    #[cfg(feature = "test-support")]
    fn xla_test_weight_upload_reset();
    /// Test support (issue #3028): per-decode-step staging allocation and
    /// persistent readback counters, plus the state field and a hook that forces
    /// the fallback path, so a device test can prove reuse and degradation.
    #[cfg(feature = "test-support")]
    fn xla_test_decode_scalar_alloc_calls_get() -> u64;
    #[cfg(feature = "test-support")]
    fn xla_test_decode_d2d_readbacks_get() -> u64;
    #[cfg(feature = "test-support")]
    fn xla_test_decode_step_scalars_state(c: *const XlaCtx) -> c_int;
    /// Test support (issue #3060): whether the loaded decode graph exports the
    /// scalar-input marker (token/pos/cache_len as ABI-level `i32` values).
    #[cfg(feature = "test-support")]
    fn xla_test_decode_scalar_inputs(c: *const XlaCtx) -> c_int;
    /// Test support (issue #3339): `-1` without state, else bit 0 = the state
    /// is present, bit 1 = a decode still has to import it.
    #[cfg(feature = "test-support")]
    fn xla_test_state_status(c: *const XlaCtx) -> c_int;
    /// Test support (issue #3339): make zero-state preparation fail.
    #[cfg(feature = "test-support")]
    fn xla_test_set_state_zero_failure(c: *mut XlaCtx, fail: c_int);
    /// Test support (issue #3339): `1` when the KV-only entry points refuse a
    /// context with this layout, `0` when they admit it.
    #[cfg(feature = "test-support")]
    fn xla_test_require_kv(has_kv: c_int, n_state: c_int) -> c_int;
    #[cfg(feature = "test-support")]
    fn xla_test_decode_counters_reset();
    #[cfg(feature = "test-support")]
    fn xla_test_force_step_scalars_unsupported(c: *mut XlaCtx, unsupported: c_int);
    /// Test support (issue #2954): reach the prefill C entry points with
    /// caller-supplied positions, so a device test can prove the C boundary
    /// rejects out-of-range values the public API never forwards.
    #[cfg(feature = "test-support")]
    fn xla_test_prefill(
        c: *mut XlaCtx,
        tokens: *const c_int,
        lp: c_int,
        positions: *const c_int,
        real_len: c_int,
        out_token: *mut c_int,
    ) -> c_int;
    #[cfg(feature = "test-support")]
    fn xla_test_prefill_slot_logits(
        c: *mut XlaCtx,
        slot: c_int,
        tokens: *const c_int,
        lp: c_int,
        positions: *const c_int,
        real_len: c_int,
        vocab: c_int,
        out_logits: *mut f32,
    ) -> c_int;
    fn xla_llama_prefill_slot_logits(
        c: *mut XlaCtx,
        slot: c_int,
        adapter_mode: c_int,
        tokens: *const c_int,
        lp: c_int,
        positions: *const c_int,
        real_len: c_int,
        vocab: c_int,
        out_logits: *mut f32,
    ) -> c_int;
    #[cfg(feature = "diagnostics")]
    fn xla_llama_prefill_diagnostics_slot(
        c: *mut XlaCtx,
        slot: c_int,
        adapter_mode: c_int,
        tokens: *const c_int,
        lp: c_int,
        positions: *const c_int,
        real_len: c_int,
        diagnostic_len: c_int,
        out_diagnostics: *mut f32,
    ) -> c_int;
    fn xla_llama_prefill_embeddings(
        c: *mut XlaCtx,
        adapter_mode: c_int,
        position_mode: c_int,
        embeddings: *const XlaTensorDesc,
        positions: *const XlaTensorDesc,
        attention_bias: *const XlaTensorDesc,
        real_len: c_int,
        out_token: *mut c_int,
    ) -> c_int;
    fn xla_llama_prefill_embeddings_slot_logits(
        c: *mut XlaCtx,
        slot: c_int,
        adapter_mode: c_int,
        position_mode: c_int,
        embeddings: *const XlaTensorDesc,
        positions: *const XlaTensorDesc,
        attention_bias: *const XlaTensorDesc,
        real_len: c_int,
        vocab: c_int,
        out_logits: *mut f32,
    ) -> c_int;
    #[cfg(feature = "diagnostics")]
    fn xla_llama_prefill_embeddings_slot_diagnostics(
        c: *mut XlaCtx,
        slot: c_int,
        adapter_mode: c_int,
        position_mode: c_int,
        embeddings: *const XlaTensorDesc,
        positions: *const XlaTensorDesc,
        attention_bias: *const XlaTensorDesc,
        real_len: c_int,
        vocab: c_int,
        kv_layer_rows: *const c_int,
        kv_width: c_int,
        out_logits: *mut f32,
        out_kv: *mut f32,
    ) -> c_int;
    #[cfg(feature = "test-support")]
    fn xla_llama_read_slot_kv(
        c: *mut XlaCtx,
        slot: c_int,
        kv_layer_rows: *const c_int,
        real_len: c_int,
        kv_width: c_int,
        out_kv: *mut f32,
    ) -> c_int;
    fn xla_llama_prefill_embeddings_ple(
        c: *mut XlaCtx,
        adapter_mode: c_int,
        position_mode: c_int,
        embeddings: *const XlaTensorDesc,
        dense_ple: *const XlaTensorDesc,
        positions: *const XlaTensorDesc,
        attention_bias: *const XlaTensorDesc,
        real_len: c_int,
        out_token: *mut c_int,
    ) -> c_int;
    fn xla_llama_prefill_embeddings_ple_slot_logits(
        c: *mut XlaCtx,
        slot: c_int,
        adapter_mode: c_int,
        position_mode: c_int,
        embeddings: *const XlaTensorDesc,
        dense_ple: *const XlaTensorDesc,
        positions: *const XlaTensorDesc,
        attention_bias: *const XlaTensorDesc,
        real_len: c_int,
        vocab: c_int,
        out_logits: *mut f32,
    ) -> c_int;
    fn xla_llama_prefill_embeddings_deepstack(
        c: *mut XlaCtx,
        adapter_mode: c_int,
        position_mode: c_int,
        embeddings: *const XlaTensorDesc,
        positions: *const XlaTensorDesc,
        attention_bias: *const XlaTensorDesc,
        visual_positions: *const XlaTensorDesc,
        layer_features: *const XlaTensorDesc,
        layer_indices: *const XlaTensorDesc,
        actual_layer_count: c_int,
        actual_visual_count: c_int,
        real_len: c_int,
        out_token: *mut c_int,
    ) -> c_int;
    fn xla_llama_prefill_embeddings_deepstack_slot_logits(
        c: *mut XlaCtx,
        slot: c_int,
        adapter_mode: c_int,
        position_mode: c_int,
        embeddings: *const XlaTensorDesc,
        positions: *const XlaTensorDesc,
        attention_bias: *const XlaTensorDesc,
        visual_positions: *const XlaTensorDesc,
        layer_features: *const XlaTensorDesc,
        layer_indices: *const XlaTensorDesc,
        actual_layer_count: c_int,
        actual_visual_count: c_int,
        real_len: c_int,
        vocab: c_int,
        out_logits: *mut f32,
    ) -> c_int;
    #[cfg(feature = "diagnostics")]
    fn xla_llama_prefill_embeddings_deepstack_slot_diagnostics(
        c: *mut XlaCtx,
        slot: c_int,
        adapter_mode: c_int,
        position_mode: c_int,
        embeddings: *const XlaTensorDesc,
        positions: *const XlaTensorDesc,
        attention_bias: *const XlaTensorDesc,
        visual_positions: *const XlaTensorDesc,
        layer_features: *const XlaTensorDesc,
        layer_indices: *const XlaTensorDesc,
        actual_layer_count: c_int,
        actual_visual_count: c_int,
        real_len: c_int,
        vocab: c_int,
        state_count: c_int,
        out_logits: *mut f32,
        out_states: *mut f32,
    ) -> c_int;
    fn xla_llama_decode_ragged_logits(
        c: *mut XlaCtx,
        bsz: c_int,
        adapter_modes: *const c_int,
        tokens: *const c_int,
        pos: *const c_int,
        cache_len: *const c_int,
        vocab: c_int,
        out_logits: *mut f32,
    ) -> c_int;
    fn xla_llama_decode_ragged_mrope_logits(
        c: *mut XlaCtx,
        bsz: c_int,
        adapter_modes: *const c_int,
        tokens: *const c_int,
        positions: *const c_int,
        cache_len: *const c_int,
        vocab: c_int,
        out_logits: *mut f32,
    ) -> c_int;

    /// Create an additional context sharing `base`'s uploaded weights and
    /// device, differing only in the compiled bundle and its context capacity.
    /// Returns null on failure. The returned context is freed with
    /// `xla_llama_free` like any other; it retains what it shares.
    fn xla_llama_create_bucket(
        base: *const XlaCtx,
        prefill: *const c_char,
        prefill_embeddings: *const c_char,
        prefill_embeddings_deepstack: *const c_char,
        decode: *const c_char,
        prefill_diagnostics: *const c_char,
        context_capacity: c_int,
    ) -> *mut XlaCtx;
    fn xla_llama_free(c: *mut XlaCtx);
}

/// The slot counts (`B_max`) the serve worker maps a request's batch size to. The
/// ragged decode graph for the chosen `b_max` is emitted from the model config at
/// load (any `b_max` is emittable; the worker selects from this set).
pub(crate) const RAGGED_B_VALUES: &[usize] = &[4, 8];

/// Test support (issue #2923): reset the shim's counters for host-resident and
/// host-to-device bytes spent by the lazy rank-5 batch-KV allocation. A first
/// admit must leave both at zero now that the caches are zeroed with a device
/// fill instead of a host mirror.
#[cfg(feature = "test-support")]
pub fn reset_batch_kv_allocation_counters() {
    // Safety: the counters are process-global scalars with no aliasing rules.
    unsafe { xla_test_batch_kv_reset_counters() };
}

/// Test support (issue #2923): bytes the rank-5 batch-KV path has allocated or
/// uploaded from host memory since the last reset.
#[cfg(feature = "test-support")]
#[must_use]
pub fn batch_kv_allocation_counters() -> (u64, u64) {
    // Safety: the counters are process-global scalars with no aliasing rules.
    unsafe {
        (
            xla_test_batch_kv_host_bytes(),
            xla_test_batch_kv_h2d_bytes(),
        )
    }
}

/// Test support (issue #3340): reset the shim's per-slot recurrent-state
/// allocation counters.
#[cfg(feature = "test-support")]
pub fn reset_batch_state_allocation_counters() {
    // Safety: the counters are process-global scalars with no aliasing rules.
    unsafe { xla_test_batch_state_reset_counters() };
}

/// Test support (issue #3340): `(allocations, device_bytes)` of the per-slot
/// recurrent-state set since the last reset. The set is allocated zeroed on
/// the first slot store after each ragged reset, so one reset followed by any
/// number of admits counts one allocation.
#[cfg(feature = "test-support")]
#[must_use]
pub fn batch_state_allocation_counters() -> (u64, u64) {
    // Safety: the counters are process-global scalars with no aliasing rules.
    unsafe { (xla_test_batch_state_allocs(), xla_test_batch_state_bytes()) }
}

/// Test support (issue #2961): reset the shim's resident-weight upload counters
/// before a load.
#[cfg(feature = "test-support")]
pub fn reset_weight_upload_counters() {
    // Safety: the counters are process-global scalars with no aliasing rules.
    unsafe { xla_test_weight_upload_reset() };
}

/// Test support (issue #2961): `(calls, bytes)` the shim has uploaded through
/// `xla_llama_upload_weight` since the last reset.
#[cfg(feature = "test-support")]
#[must_use]
pub fn weight_upload_counters() -> (u64, u64) {
    // Safety: the counters are process-global scalars with no aliasing rules.
    unsafe {
        (
            xla_test_weight_upload_calls_get(),
            xla_test_weight_upload_bytes_get(),
        )
    }
}

/// Test support (issue #3028): reset the shim's per-decode-step staging and
/// persistent-readback counters.
#[cfg(feature = "test-support")]
pub fn reset_decode_scalar_counters() {
    // Safety: the counters are process-global scalars with no aliasing rules.
    unsafe { xla_test_decode_counters_reset() };
}

/// Test support (issue #3028): `(scalar_alloc_calls, d2d_readbacks)` the single-
/// sequence decode shim has made since the last reset.
#[cfg(feature = "test-support")]
#[must_use]
pub fn decode_scalar_counters() -> (u64, u64) {
    // Safety: the counters are process-global scalars with no aliasing rules.
    unsafe {
        (
            xla_test_decode_scalar_alloc_calls_get(),
            xla_test_decode_d2d_readbacks_get(),
        )
    }
}

#[derive(Clone, Debug)]
enum RuntimeConfig {
    Dense(Box<Config>),
    Gemma3n(Box<Gemma3nConfig>),
}

/// Whether the checkpoint's packing matches the native GEMV kernel (issue
/// #2889); the kernel serves the Dense graphs only. The packing rule itself is
/// [`Config::native_qmv_supported`].
fn native_quant_supported(cfg: &RuntimeConfig) -> bool {
    match cfg {
        RuntimeConfig::Dense(config) => config.native_qmv_supported(),
        RuntimeConfig::Gemma3n(_) => false,
    }
}

/// Whether the ragged engine's native GEMV can register any packed projection
/// (issue #2922). `take_weight` keeps a weight packed only when the config's
/// projection layout is one the packed path supports, so a 4-bit group-64
/// checkpoint with fused q/k/v, fused gate/up, MoE, MLA or a dense MLP would
/// compile and embed the HSACO while every projection stayed on the f16 path.
/// The ragged loader reports the fallback instead of paying for an unused
/// artifact.
fn native_ragged_supported(cfg: &RuntimeConfig) -> bool {
    match cfg {
        RuntimeConfig::Dense(config) => {
            config.native_qmv_supported() && config.supports_packed_quant()
        }
        RuntimeConfig::Gemma3n(_) => false,
    }
}

/// The dtype of one checkpoint tensor, from the safetensors header only. The
/// name is resolved like [`checkpoint_tensor_dtypes`] resolves it.
fn checkpoint_tensor_dtype(
    model_dir: &Path,
    cfg: &RuntimeConfig,
    tensor: &str,
) -> Result<Option<Dtype>, String> {
    Ok(checkpoint_tensor_dtypes(model_dir, cfg, &[tensor.to_string()])?.remove(tensor))
}

/// Whether the checkpoint's LM head tensor is MLX-quantized, so the native
/// GEMV can read it packed (issue #2891). The emitter must agree with the
/// loader here, and `config.json` alone does not prove it: a checkpoint can
/// quantize its projections but keep the head in a narrow float.
fn native_head_supported(model_dir: &Path, cfg: &RuntimeConfig) -> Result<bool, String> {
    let RuntimeConfig::Dense(config) = cfg else {
        return Ok(false);
    };
    let names = crate::weight_names::scheme_names(config.weight_scheme);
    let tensor = if config.tie_word_embeddings {
        names.embed
    } else {
        names.lm_head
    };
    Ok(matches!(
        checkpoint_tensor_dtype(model_dir, cfg, tensor)?,
        Some(Dtype::U32)
    ))
}

/// Whether the native GEMV can read this checkpoint's affine metadata (issue
/// #603). `csrc/qmv4.hip` and `csrc/qmv4.cu` read the scales and biases as
/// `half`, so only f16 metadata may reach them; bf16 bytes would be
/// misinterpreted rather than rejected. The caller falls back to the f16 weight
/// path on an error.
fn native_scale_dtype_check(model_dir: &Path, cfg: &RuntimeConfig) -> Result<(), String> {
    match packed_experts::packed_parts_scale_dtype(model_dir, cfg) {
        Ok(QuantScaleDtype::F16) => Ok(()),
        Ok(dtype @ (QuantScaleDtype::Bf16 | QuantScaleDtype::F32 | QuantScaleDtype::U8)) => {
            Err(format!(
                "MLXCEL_XLA_QUANT=native needs f16 scales/biases and this checkpoint stores {}",
                dtype.elt()
            ))
        }
        Err(error) => Err(format!(
            "MLXCEL_XLA_QUANT=native cannot read this checkpoint's affine metadata ({error})"
        )),
    }
}

/// The packed parts both engines keep whatever `MLXCEL_XLA_QUANT` says: the
/// per-layer embedding table (issue #4250) and a quantized MoE expert bank
/// (issue #3585), whose host-memory refusal is the error. Runs after the
/// projection decision, so the metadata dtype covers every packed part.
fn resolve_packed_parts(
    model_dir: &Path,
    cfg: &mut RuntimeConfig,
    device: &str,
) -> Result<(), String> {
    packed_ple::resolve_packed_ple(model_dir, cfg, device);
    packed_experts::resolve_packed_experts(model_dir, cfg, device)
}

/// The dtypes of the named checkpoint tensors, from one pass over every
/// shard's safetensors header. Each name is resolved as the upload resolves it
/// ([`resolve_dense_checkpoint_names`]): rewritten to the checkpoint root of
/// `cfg`'s weight scheme (#4191), then tried canonical and language-model
/// wrapped. A name absent from every shard is absent from the map; a
/// checkpoint under no known root keeps the names as written, so its probes
/// come back absent and the upload reports the missing tensor by name.
fn checkpoint_tensor_dtypes(
    model_dir: &Path,
    cfg: &RuntimeConfig,
    wanted: &[String],
) -> Result<std::collections::HashMap<String, Dtype>, String> {
    let paths = checkpoint_shard_paths(model_dir, &[])?;
    let maps = crate::checkpoint_shards::map_shards(&paths)?;
    let shards = crate::checkpoint_shards::Shards::new(&paths, &maps)?;
    let root = match cfg {
        RuntimeConfig::Dense(config) => {
            crate::checkpoint_root::CheckpointRoot::resolve(config.weight_scheme, &|n| {
                shards.has(n)
            })
            .unwrap_or(crate::checkpoint_root::CheckpointRoot::IDENTITY)
        }
        RuntimeConfig::Gemma3n(_) => crate::checkpoint_root::CheckpointRoot::IDENTITY,
    };
    let mut found: std::collections::HashMap<String, Dtype> = std::collections::HashMap::new();
    for name in wanted {
        let rooted = root.name(name);
        let wrapped = language_model_tensor_name(&rooted);
        for candidate in [rooted.as_str(), wrapped.as_str()] {
            // A per-expert checkpoint stacks into the named bank at upload
            // (#4191); its dtype is the experts' dtype.
            let source = match shards.expert_sources(candidate, None)? {
                Some(sources) => sources[0].clone(),
                None => candidate.to_string(),
            };
            if let Ok(t) = shards.tensor(&source) {
                found.insert(name.clone(), t.dtype());
                break;
            }
        }
    }
    Ok(found)
}

/// The element type of the `scales` / `biases` the packed path uploads
/// raw (issue #603), read from the safetensors headers of every shard. `cfg`
/// must already have its packed flags and expert specs set, so the probed
/// tensors are exactly the `QuantRaw` specs the loader will upload. An error (mixed
/// metadata dtypes, or an unsupported one) means the packed path cannot serve this
/// checkpoint; callers fall back to the dequant-at-load path.
fn packed_scale_dtype(model_dir: &Path, cfg: &RuntimeConfig) -> Result<QuantScaleDtype, String> {
    let wanted: Vec<String> = cfg
        .weight_specs()
        .into_iter()
        .filter_map(|spec| match spec.quant_raw_part() {
            Some((name, QuantPart::Scales | QuantPart::Biases)) => Some(name.to_string()),
            _ => None,
        })
        .collect();
    if wanted.is_empty() {
        return Ok(QuantScaleDtype::default());
    }
    let found = checkpoint_tensor_dtypes(model_dir, cfg, &wanted)?;
    let mut parts = Vec::with_capacity(wanted.len());
    for name in &wanted {
        let dtype = found
            .get(name)
            .ok_or_else(|| format!("{name} is missing from the checkpoint"))?;
        let resolved = match dtype {
            Dtype::F16 => Some(QuantScaleDtype::F16),
            Dtype::BF16 => Some(QuantScaleDtype::Bf16),
            Dtype::F32 => Some(QuantScaleDtype::F32),
            // Block-float scales; `resolve_packed_specs` ties them to a block-float bank.
            Dtype::U8 => Some(QuantScaleDtype::U8),
            _ => None,
        };
        parts.push((name.as_str(), resolved, format!("{dtype:?}")));
    }
    let dtype = resolve_quant_scale_dtype(
        parts
            .iter()
            .map(|(name, dtype, raw)| (*name, *dtype, raw.as_str())),
    )?;
    // This pass reopens the shards after the expert format probe. Never
    // compile a block-float decoder with floating scales, or vice versa.
    if let RuntimeConfig::Dense(config) = cfg {
        for ((layer, slot), spec) in &config.packed_expert_specs {
            let block_float = spec.mode != mlxcel_model_spec::quant::QuantMode::Affine;
            if block_float != (dtype == QuantScaleDtype::U8) {
                return Err(format!(
                    "layer {layer} {slot:?}: {spec} is incompatible with {dtype:?} scales"
                ));
            }
        }
    }
    Ok(dtype)
}

fn checked_ffi_int(value: usize, name: &str) -> Result<c_int, String> {
    c_int::try_from(value).map_err(|_| format!("{name}={value} does not fit the IREE C ABI c_int"))
}

fn validate_adapter_modes(modes: &[i32], supported: bool) -> Result<(), String> {
    for (row, &mode) in modes.iter().enumerate() {
        if !(0..=2).contains(&mode) {
            return Err(format!(
                "adapter mode {mode} for row {row} is outside the supported range 0..=2"
            ));
        }
        if !supported && mode != 0 {
            return Err(format!(
                "adapter mode {mode} for row {row} is incompatible with this runtime bundle"
            ));
        }
    }
    Ok(())
}

fn checked_ffi_i64(value: usize, name: &str) -> Result<i64, String> {
    i64::try_from(value).map_err(|_| format!("{name}={value} does not fit the IREE C ABI i64"))
}

#[derive(Debug)]
struct RuntimeFfiDimensions {
    n_weights: c_int,
    context_capacity: c_int,
    hidden: c_int,
    dense_ple_layers: c_int,
    dense_ple_hidden: c_int,
    model_layers: c_int,
    deepstack_layers: c_int,
    deepstack_visual: c_int,
    /// The threaded recurrent-state layout and whether a KV cache exists.
    state: StateFfi,
}

fn runtime_ffi_dimensions(
    cfg: &RuntimeConfig,
    n_weights: usize,
) -> Result<RuntimeFfiDimensions, String> {
    let dense_ple = cfg.dense_ple_shape();
    checked_ffi_int(cfg.vocab(), "vocab_size")?;
    Ok(RuntimeFfiDimensions {
        n_weights: checked_ffi_int(n_weights, "n_weights")?,
        context_capacity: checked_ffi_int(cfg.context_capacity(), "context_capacity")?,
        hidden: checked_ffi_int(cfg.hidden(), "hidden_size")?,
        dense_ple_layers: checked_ffi_int(
            dense_ple.map_or(0, |shape| shape[1]),
            "dense_ple_layers",
        )?,
        dense_ple_hidden: checked_ffi_int(
            dense_ple.map_or(0, |shape| shape[2]),
            "dense_ple_hidden",
        )?,
        model_layers: checked_ffi_int(cfg.visit_count(), "model_layers")?,
        deepstack_layers: checked_ffi_int(
            cfg.deepstack()
                .map_or(0, |schema| schema.target_layer_indices.len()),
            "deepstack_layers",
        )?,
        deepstack_visual: checked_ffi_int(
            cfg.deepstack()
                .map_or(0, |schema| schema.max_visual_positions),
            "deepstack_visual_positions",
        )?,
        state: cfg.state_ffi()?,
    })
}

impl RuntimeConfig {
    /// Read the config an engine on the HAL `device` runs, with `rows` decode
    /// rows (1 for the single-sequence engine). Every load of either engine goes
    /// through here, so none runs a model whose buffers Metal addresses wrong
    /// ([`Config::check_metal_buffers`]). Gemma3n is refused on Metal later
    /// ([`effective_precision`]).
    fn from_json(
        model_dir: &Path,
        device: &str,
        rows: usize,
        context_capacity: usize,
    ) -> Result<Self, String> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        let root = crate::parse_hf_config_json(&text)
            .map_err(|error| format!("parse {}: {error}", path.display()))?;
        let model_type = root.get("model_type").and_then(serde_json::Value::as_str);
        if matches!(model_type, Some("gemma3n" | "gemma3n_text")) {
            return Gemma3nConfig::from_json_str(&text)
                .and_then(|config| config.with_context_capacity(context_capacity))
                .map(Box::new)
                .map(Self::Gemma3n)
                .map_err(|error| format!("{}: {error}", path.display()));
        }
        let mut config = Config::from_json(model_dir)?;
        config.metal_router = device == "metal";
        // Both engines load through here, so their decode graphs agree on the
        // MLA form (issue #4251).
        if let Some(mla) = config.mla.as_mut() {
            mla.absorb_decode = mla_absorb_requested();
        }
        // Issue #3339: refuse a Mamba2 grouping whose gated-norm reference is
        // not settled rather than emit silently different output.
        config.check_ssm_norm_grouping()?;
        let config = config.with_context_capacity(context_capacity)?;
        config.check_loop_buffers(rows)?;
        if device == "metal" {
            config.check_metal_buffers(rows)?;
        }
        Ok(Self::Dense(Box::new(config)))
    }

    /// The threaded recurrent-state tensors, in graph-argument order (issue
    /// #3339). Empty for every attention-only model, including Gemma3n.
    fn state_tensors(&self) -> Vec<StateTensorSpec> {
        match self {
            Self::Dense(config) => config.state_tensors(),
            Self::Gemma3n(_) => Vec::new(),
        }
    }

    /// Whether the graphs carry a KV cache; false for an attention-free model.
    fn has_kv(&self) -> bool {
        match self {
            Self::Dense(config) => config.has_kv_cache(),
            Self::Gemma3n(_) => true,
        }
    }

    fn has_recurrent_state(&self) -> bool {
        !self.state_tensors().is_empty()
    }

    /// The same model at another context capacity, for its plan and dimensions.
    fn at_capacity(&self, capacity: usize) -> Self {
        let mut config = self.clone();
        match &mut config {
            Self::Dense(config) => config.context_capacity = capacity,
            Self::Gemma3n(config) => config.context_capacity = capacity,
        }
        config
    }

    /// How `entry` runs: in chunks, or in one pass and why (issue #4417).
    fn prefill_plan(&self, entry: PrefillEntry) -> PrefillPlan {
        match self {
            Self::Dense(config) => config.prefill_plan(entry),
            Self::Gemma3n(_) => PrefillPlan::OnePass(OnePassReason::Gemma3n),
        }
    }

    /// `[layers, heads, width]` of the cache a chunked prefill reads; zeros for
    /// a runtime whose prefills all stay one pass.
    fn kv_row(&self) -> [usize; 3] {
        match self {
            Self::Dense(config) => [
                config.attn_layer_count(),
                config.cache_heads(),
                config.cache_dim(),
            ],
            Self::Gemma3n(_) => [0; 3],
        }
    }

    /// The state layout as `xla_llama_create` receives it.
    fn state_ffi(&self) -> Result<StateFfi, String> {
        StateFfi::new(self.has_kv(), &self.state_tensors())
    }

    /// Select the projection weight layout this engine emits and uploads
    /// (issue #2859). Gemma3n's own emitters keep the checkpoint layout.
    fn with_projection_layout(mut self, layout: ProjectionLayout) -> Self {
        if let Self::Dense(config) = &mut self {
            config.projection_layout = layout;
        }
        self
    }

    /// Declare the checkpoint's packed 4-bit projection tensors (issues #516 /
    /// #2889). Gemma3n has its own weight list and is unaffected.
    fn set_packed_args(&mut self, packed: bool) {
        if let Self::Dense(config) = self {
            config.packed_args = packed;
        }
    }

    /// Shape the ragged decode graph for `device`; see
    /// [`Config::set_ragged_device`].
    fn set_ragged_device(&mut self, device: &str) {
        if let Self::Dense(config) = self {
            config.set_ragged_device(device);
        }
    }

    /// Keep the MoE expert bank packed with these per-tensor specs, or
    /// (`None`) as f32 (issues #3585, #4298); see
    /// `iree_packed_experts::resolve_packed_experts`.
    fn set_packed_experts(&mut self, specs: Option<PackedExpertSpecs>) {
        if let Self::Dense(config) = self {
            config.set_packed_experts(specs);
        }
    }

    /// Keep `embed_tokens_per_layer` packed (issue #4250); see
    /// `iree_packed_ple::resolve_packed_ple`.
    fn set_packed_ple(&mut self, packed: bool) {
        if let Self::Dense(config) = self {
            config.packed_ple = packed;
        }
    }

    /// Declare the LM head packed as well (issue #2891). Only set together with
    /// [`Self::set_packed_args`], and only when the checkpoint stores the head
    /// tensor 4-bit.
    fn set_native_head(&mut self, packed: bool) {
        if let Self::Dense(config) = self {
            config.native_head = packed;
        }
    }

    /// Record the packed path's scales/biases element type (issue #603). The
    /// emitter declares it and the loader uploads with it, from this one field.
    fn set_quant_scale_dtype(&mut self, dtype: QuantScaleDtype) {
        if let Self::Dense(config) = self {
            config.quant_scale_dtype = dtype;
        }
    }

    /// The packed path's scales/biases element type; f16 for Gemma3n, whose
    /// weight list never carries raw quantized parts.
    fn quant_scale_dtype(&self) -> QuantScaleDtype {
        match self {
            Self::Dense(config) => config.quant_scale_dtype,
            Self::Gemma3n(_) => QuantScaleDtype::F16,
        }
    }

    /// The projection weight layout the emitted graphs declare.
    fn projection_layout(&self) -> ProjectionLayout {
        match self {
            Self::Dense(config) => config.projection_layout,
            Self::Gemma3n(_) => ProjectionLayout::OutIn,
        }
    }

    fn context_capacity(&self) -> usize {
        match self {
            Self::Dense(config) => config.context_capacity,
            Self::Gemma3n(config) => config.context_capacity,
        }
    }

    fn hidden(&self) -> usize {
        match self {
            Self::Dense(config) => config.hidden,
            Self::Gemma3n(config) => config.hidden,
        }
    }

    fn vocab(&self) -> usize {
        match self {
            Self::Dense(config) => config.vocab,
            Self::Gemma3n(config) => config.vocab,
        }
    }

    fn final_logit_softcap(&self) -> Option<f32> {
        match self {
            Self::Dense(config) => config.final_logit_softcap,
            Self::Gemma3n(config) => config.final_logit_softcap,
        }
    }

    /// The decoder layers one forward runs, counting every pass of a looped
    /// range (issue #4280).
    fn visit_count(&self) -> usize {
        match self {
            Self::Dense(config) => config.visit_count(),
            Self::Gemma3n(config) => config.n_layers,
        }
    }

    /// The KV cache row each of the [`Self::visit_count`] layers reads, in
    /// execution order: its own, or its donor's for a KV-shared layer (issue
    /// #4248).
    ///
    /// # Errors
    ///
    /// Names the first layer that reads no K/V, such as an SSM block.
    #[cfg(any(feature = "test-support", feature = "diagnostics"))]
    fn kv_layer_rows(&self) -> Result<Vec<c_int>, String> {
        let rows = match self {
            Self::Dense(config) => config.kv_layer_rows()?,
            Self::Gemma3n(config) => config.layer_to_cache()?,
        };
        rows.into_iter()
            .map(|row| checked_ffi_int(row, "KV cache row"))
            .collect()
    }

    fn quantization(&self) -> Option<QuantConfig> {
        match self {
            Self::Dense(config) => config.quantization.clone(),
            Self::Gemma3n(config) => config.quantization.clone(),
        }
    }

    fn weight_specs(&self) -> Vec<WeightSpec> {
        match self {
            Self::Dense(config) => weight_specs(config),
            Self::Gemma3n(config) => gemma3n_weight_specs(config)
                .into_iter()
                .map(Into::into)
                .collect(),
        }
    }

    /// Every weight the loader reads with its logical checkpoint shape, from
    /// the graph's argument declarations (issue #4272).
    fn graph_weight_shapes(&self) -> Result<Vec<(WeightSpec, Vec<usize>)>, String> {
        match self {
            Self::Dense(config) => crate::emitter::graph_weight_shapes(config),
            Self::Gemma3n(config) => crate::emitter::gemma3n_graph_weight_shapes(config),
        }
    }

    fn moe(&self) -> Option<&crate::emitter::MoeConfig> {
        match self {
            Self::Dense(config) => config.moe.as_ref(),
            Self::Gemma3n(_) => None,
        }
    }

    /// The routed expert count a per-expert checkpoint must match.
    fn experts(&self) -> Option<usize> {
        self.moe().map(|moe| moe.n_experts)
    }

    fn artifact_identity(&self) -> String {
        match self {
            Self::Dense(config) => format!("dense:{config:?}"),
            Self::Gemma3n(config) => config.compatibility_fingerprint(),
        }
    }

    fn has_adapter_modes(&self) -> bool {
        matches!(self, Self::Dense(config) if config.phi4_lora.is_some())
    }

    fn supports_f16_resident(&self) -> bool {
        matches!(self, Self::Dense(config) if config.supports_f16_resident())
    }

    /// The shim's embeddings-entry kind: 0 the ordinary
    /// `prefill_embeddings.main`, 1 Gemma3n's `prefill_embeddings_ple.main`
    /// with its dense PLE argument, 2 no embeddings entry because the graphs
    /// build their per-layer input embeddings from the token ids (Gemma 4
    /// E2B / E4B, issue #4234).
    fn prefill_embeddings_kind(&self) -> c_int {
        match self {
            Self::Dense(config) if config.per_layer_input.is_some() => 2,
            Self::Dense(_) => 0,
            Self::Gemma3n(_) => 1,
        }
    }

    fn dense_ple_shape(&self) -> Option<[usize; 3]> {
        match self {
            Self::Dense(_) => None,
            Self::Gemma3n(config) => Some(config.dense_ple_shape()),
        }
    }

    fn position_mode(&self) -> PreparedPositionMode {
        match self {
            Self::Dense(config) if config.uses_mrope() => PreparedPositionMode::Mrope3D,
            Self::Dense(_) | Self::Gemma3n(_) => PreparedPositionMode::OneD,
        }
    }

    fn deepstack(&self) -> Option<&DeepStackConfig> {
        match self {
            Self::Dense(config) => config.deepstack.as_ref(),
            Self::Gemma3n(_) => None,
        }
    }
}

fn gemma3_vlm_compatibility_from_json(
    config_json: &str,
    cfg: &RuntimeConfig,
) -> Result<Option<Gemma3VlmCompatibilityContract>, String> {
    let root = crate::parse_hf_config_json(config_json)
        .map_err(|error| format!("parse config.json: {error}"))?;
    let is_vlm = root.get("model_type").and_then(serde_json::Value::as_str) == Some("gemma3")
        && root
            .get("vision_config")
            .is_some_and(serde_json::Value::is_object);
    if !is_vlm {
        return Ok(None);
    }
    let RuntimeConfig::Dense(text) = cfg else {
        return Err("Gemma3 VLM requires the dense Gemma3 text runtime".to_string());
    };
    if !text.embed_scale || !text.embeddings_prefill_uses_authoritative_mask {
        return Err(
            "Gemma3 VLM requires sqrt(hidden) token scaling and an authoritative embeddings-prefill mask"
                .to_string(),
        );
    }
    let vision = LlavaVisionConfig::from_json_str(config_json)?;
    let VisionProjector::Gemma3AvgPool {
        image_token_id,
        pad_token_id,
        boi_token_id,
        eoi_token_id,
        newline_token_id,
        ..
    } = vision.projector
    else {
        return Err("Gemma3 VLM requires the average-pool vision projector".to_string());
    };
    if newline_token_id != GEMMA3_VLM_NEWLINE_WRAPPER_TOKEN_ID {
        return Err(format!(
            "Gemma3 VLM newline wrapper token {newline_token_id} does not match the prepared-prefill contract {}",
            GEMMA3_VLM_NEWLINE_WRAPPER_TOKEN_ID
        ));
    }
    if vision.text_hidden != text.hidden {
        return Err(format!(
            "Gemma3 VLM projector hidden size {} does not match language hidden size {}",
            vision.text_hidden, text.hidden
        ));
    }
    Ok(Some(Gemma3VlmCompatibilityContract::new(
        image_token_id,
        pad_token_id,
        boi_token_id,
        eoi_token_id,
        vision.image_tokens(),
        text.hidden,
        text.sliding_window,
        text.sliding_pattern,
        text.rope_theta,
        text.rope_local_base,
        vision.fingerprint(),
    )))
}

fn gemma3_vlm_compatibility(
    model_dir: &Path,
    cfg: &RuntimeConfig,
) -> Result<Option<Gemma3VlmCompatibilityContract>, String> {
    let path = model_dir.join("config.json");
    let config_json = std::fs::read_to_string(&path)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    gemma3_vlm_compatibility_from_json(&config_json, cfg)
        .map_err(|error| format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod gemma3_vlm_compatibility_tests {
    use super::*;

    fn gemma3_text_config() -> serde_json::Value {
        serde_json::json!({
            "model_type": "gemma3_text",
            "hidden_size": 12,
            "intermediate_size": 24,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 6,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "rope_local_base_freq": 10_000.0,
            "sliding_window": 4,
            "sliding_window_pattern": 2,
            "vocab_size": 128,
            "hidden_activation": "gelu_pytorch_tanh"
        })
    }

    fn runtime(config_json: &str) -> RuntimeConfig {
        RuntimeConfig::Dense(Box::new(
            Config::from_json_str(config_json)
                .unwrap()
                .with_context_capacity(8)
                .unwrap(),
        ))
    }

    #[test]
    fn gemma3_wrapper_binds_prepared_and_vision_contracts() {
        let config_json = serde_json::json!({
            "model_type": "gemma3",
            "image_token_index": 99,
            "pad_token_id": 0,
            "boi_token_index": 97,
            "eoi_token_index": 98,
            "mm_tokens_per_image": 1,
            "vision_config": {
                "model_type": "siglip_vision_model",
                "image_size": 28,
                "patch_size": 14,
                "num_channels": 3,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 2
            },
            "text_config": gemma3_text_config()
        })
        .to_string();
        let runtime = runtime(&config_json);
        let contract = gemma3_vlm_compatibility_from_json(&config_json, &runtime)
            .unwrap()
            .unwrap();
        let identity = contract.stable_identity();

        for component in [
            "prepared_prefill=gemma3-vlm-owned-f32-embeddings",
            "mask_mode=gemma3-vlm-causal-image-blocks-sliding-band-f32-min-v2",
            "post_scale_policy=gemma3-vlm-post-scale-text-sqrt-hidden-image-identity-pad-zero-v1",
            "newline_wrapper_token_id=108",
            "image_token_id=99",
            "pad_token_id=0",
            "boi_token_id=97",
            "eoi_token_id=98",
            "sliding_window=4",
            "sliding_pattern=2",
            "vision_identity=iree-vision-v3:",
        ] {
            assert!(
                identity.contains(component),
                "missing {component}: {identity}"
            );
        }
        assert_ne!(
            bind_gemma3_vlm_compatibility(runtime.artifact_identity(), Some(&contract)),
            runtime.artifact_identity()
        );
    }

    #[test]
    fn direct_root_gemma3_text_keeps_existing_runtime_identity() {
        let config_json = gemma3_text_config().to_string();
        let runtime = runtime(&config_json);
        let contract = gemma3_vlm_compatibility_from_json(&config_json, &runtime).unwrap();
        assert!(contract.is_none());

        let existing = runtime.artifact_identity();
        assert_eq!(
            bind_gemma3_vlm_compatibility(existing.clone(), contract.as_ref()),
            existing
        );
    }
}

/// The precision a runtime bundle is emitted, compiled and uploaded at.
///
/// MLA configs and recurrent-state configs (Mamba2, issue #3340) default to F32
/// on every device. An f16 recurrent state is not token-exact: on hip the
/// single-sequence path diverges from the HF fp32 reference after about 16
/// tokens on some prompts, while F32 matches it. An explicit
/// `MLXCEL_XLA_PRECISION` still wins for both, for measurement.
fn effective_precision(device: &str, cfg: &RuntimeConfig) -> Result<Precision, String> {
    let raw = std::env::var("MLXCEL_XLA_PRECISION").ok();
    effective_precision_with_override(device, cfg, raw.as_deref())
}

/// [`effective_precision`] with the raw `MLXCEL_XLA_PRECISION` value passed in,
/// so unit tests cover the override branches without mutating the process env.
fn effective_precision_with_override(
    device: &str,
    cfg: &RuntimeConfig,
    raw_override: Option<&str>,
) -> Result<Precision, String> {
    match cfg {
        RuntimeConfig::Dense(config) => resolve_pinned_precision_with_override(
            device,
            config.pins_f32_precision(),
            raw_override,
        ),
        RuntimeConfig::Gemma3n(_) if device == "metal" => Err(
            "Gemma3n uses an exact BF16 activation stream with F32 AltUp coefficient islands, \
             but the Metal target cannot lower BF16. Use CUDA or a CPU local-task/local-sync \
             target."
                .to_string(),
        ),
        RuntimeConfig::Gemma3n(_) => Ok(Precision::Bf16),
    }
}

fn gemma3n_native_qmv_eligibility(
    device: &str,
    quantization: Option<QuantConfig>,
    qmv_available: bool,
) -> Result<bool, String> {
    if device != "cuda" {
        return Ok(false);
    }
    let Some(quantization) = quantization else {
        return Ok(false);
    };
    if quantization.bits == 8 {
        return Ok(false);
    }
    if quantization.bits != 4 {
        return Err(format!(
            "Gemma3n CUDA native QMV supports 4-bit checkpoints; got {} bits",
            quantization.bits
        ));
    }
    if quantization.group_size != 64 {
        return Err(format!(
            "Gemma3n CUDA native QMV currently pins the Q4 group_size=64 contract; got {}",
            quantization.group_size
        ));
    }
    if !qmv_available {
        return Err(
            "Gemma3n CUDA Q4 requires the token-exact native QMV, but this binary was \
             built without the CUDA-IREE PTX (`cfg(xla_iree_cuda_ptx)`). Rebuild with \
             IREE_CUDA_HOME and nvcc; refusing the numerically different dot fallback."
                .to_string(),
        );
    }
    Ok(true)
}

fn gemma3n_native_qmv(device: &str, config: &Gemma3nConfig) -> Result<bool, String> {
    let enabled = gemma3n_native_qmv_eligibility(
        device,
        config.quantization.clone(),
        gemma3n_qmv_is_available(),
    )?;
    if enabled {
        config.validate_native_cuda_dispatches()?;
    }
    Ok(enabled)
}

#[cfg(test)]
mod gemma3n_qmv_eligibility_tests {
    use super::*;

    fn q4_group64() -> Option<QuantConfig> {
        Some(QuantConfig::affine(4, 64))
    }

    #[test]
    fn cuda_q4_requires_native_qmv_and_exact_group_contract() {
        assert!(gemma3n_native_qmv_eligibility("cuda", q4_group64(), true).unwrap());
        assert!(
            gemma3n_native_qmv_eligibility("cuda", q4_group64(), false)
                .unwrap_err()
                .contains("refusing the numerically different dot fallback")
        );
        assert!(
            gemma3n_native_qmv_eligibility("cuda", Some(QuantConfig::affine(4, 32)), true,)
                .unwrap_err()
                .contains("group_size=64")
        );
    }

    #[test]
    fn only_cuda_q4_selects_native_qmv() {
        assert!(!gemma3n_native_qmv_eligibility("local-task", q4_group64(), true).unwrap());
        assert!(
            !gemma3n_native_qmv_eligibility("cuda", Some(QuantConfig::affine(8, 64)), true,)
                .unwrap()
        );
        assert!(!gemma3n_native_qmv_eligibility("cuda", None, true).unwrap());
    }
}

// The per-architecture checkpoint-weight order the loader reads lives in
// `weights::weight_specs` (pure logic, unit-tested without the IREE runtime, and
// kept in lock-step with the emitter's arg order). It covers the dense arch pack
// (issue #498): LayerNorm biases, the o_proj / MLP biases, the dense StarCoder2
// MLP, and the Phi3 fused `qkv_proj` / `gate_up_proj` (loaded once and row-sliced
// into the emitter's separate args); and the MoE expert bank (issue #500): the
// router and the stacked `switch_mlp` gate/up/down (plus the optional shared
// expert), appended after each MoE layer's attention weights / norms.

/// Locate the IREE distribution: a runtime `IREE_DIST` override first, else the
/// path baked at build time (the dist whose runtime is linked into this binary).
/// Only the dist (CPU/vulkan) build uses this; the cuda build links a source-built
/// runtime and takes its iree-compile from `MLXCEL_XLA_IREE_COMPILE` instead.
#[cfg(not(any(xla_iree_cuda, xla_iree_rocm)))]
fn iree_dist() -> Result<PathBuf, String> {
    if let Ok(d) = std::env::var("IREE_DIST") {
        return Ok(PathBuf::from(d));
    }
    match option_env!("MLXCEL_XLA_IREE_DIST") {
        Some(d) => Ok(PathBuf::from(d)),
        None => Err("IREE_DIST is not set and no dist path was baked at build time".to_string()),
    }
}

/// The `iree-compile` binary used to lower the bundled graphs to vmfbs. In the
/// CUDA or ROCm build the source-built runtime ships no compiler, so a GPU-capable
/// iree-compile (version-matched to that runtime) is required via
/// `MLXCEL_XLA_IREE_COMPILE` (runtime env, else baked at build); in the dist
/// build it is the dist's own `bin/iree-compile`.
pub(crate) fn iree_compile_bin() -> Result<PathBuf, String> {
    if let Ok(ic) = std::env::var("MLXCEL_XLA_IREE_COMPILE") {
        let trimmed = ic.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    if let Some(ic) = option_env!("MLXCEL_XLA_IREE_COMPILE") {
        let trimmed = ic.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    #[cfg(xla_iree_cuda)]
    {
        Err("the cuda build needs a cuda-capable iree-compile: set \
             MLXCEL_XLA_IREE_COMPILE to one matching the source runtime version \
             (e.g. the pip iree-compile)"
            .to_string())
    }
    #[cfg(xla_iree_rocm)]
    {
        Err(
            "[compile] the ROCm build needs a ROCm-capable iree-compile: set \
             MLXCEL_XLA_IREE_COMPILE to one matching the source runtime version \
             (for example `eval \"$(scripts/iree/setup-rocm.sh --env)\"`)"
                .to_string(),
        )
    }
    #[cfg(not(any(xla_iree_cuda, xla_iree_rocm)))]
    {
        let ic = iree_dist()?.join("bin/iree-compile");
        if !ic.exists() {
            return Err(format!(
                "iree-compile not found at {} (set IREE_DIST to a valid dist)",
                ic.display()
            ));
        }
        Ok(ic)
    }
}

/// iree-compile target flags for a HAL device. `local-task`/`local-sync` -> the
/// CPU (llvm-cpu) target; `cuda` -> the CUDA target; `hip` -> the ROCm/HIP target
/// (`--iree-hal-target-device=hip` + `--iree-rocm-target=<MLXCEL_XLA_ROCM_TARGET>`);
/// `metal` -> the Metal target (metal-spirv codegen on Apple Silicon).
pub(crate) fn target_flags(device: &str) -> Result<Vec<String>, String> {
    let rocm_target = std::env::var("MLXCEL_XLA_ROCM_TARGET").ok();
    crate::emitter::target_flags_with_rocm_target(device, rocm_target.as_deref())
}

/// The active `gfx` architecture, from the same validated flag the compiler uses.
fn rocm_arch() -> Result<String, String> {
    rocm_target_of(&target_flags("hip")?).map(str::to_string)
}

/// The `--iree-rocm-target` value carried by already-built hip target flags.
fn rocm_target_of(flags: &[String]) -> Result<&str, String> {
    flags
        .iter()
        .find_map(|flag| flag.strip_prefix("--iree-rocm-target="))
        .ok_or_else(|| "hip target flags carry no --iree-rocm-target".to_string())
}

/// The tuning spec flag for the target the hip `flags` compile for, so the
/// spec variant always follows the same `--iree-rocm-target` the compile uses
/// (gfx11 gets the prefill projection match, other targets the base spec).
fn hip_tuning_spec_flag(flags: &[String], cache: &Path) -> Result<String, String> {
    crate::tuning::rocm_tuning_spec_flag_in(cache, rocm_target_of(flags)?)
}

fn compiled_graph_paths<S: AsRef<str>>(
    iree_compile: &Path,
    mlir: &str,
    flags: &[S],
    cache: &Path,
    tag: &str,
    context_capacity: usize,
) -> (PathBuf, PathBuf) {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    mlir.hash(&mut h);
    for f in flags {
        f.as_ref().hash(&mut h);
    }
    // Include the compiler path so a GPU vmfb is never reused for a CPU build
    // (or across iree-compile versions) just because the graph text matches.
    iree_compile.to_string_lossy().hash(&mut h);
    context_capacity.hash(&mut h);
    let key = h.finish();
    let mlir_path = cache.join(format!("{tag}-c{context_capacity}-{key:016x}.mlir"));
    let vmfb_path = cache.join(format!("{tag}-c{context_capacity}-{key:016x}.vmfb"));
    (mlir_path, vmfb_path)
}

/// Return the cache path for one bundled graph without compiling it.
pub(crate) fn cached_vmfb_path<S: AsRef<str>>(
    iree_compile: &Path,
    mlir: &str,
    flags: &[S],
    cache: &Path,
    tag: &str,
    context_capacity: usize,
) -> PathBuf {
    compiled_graph_paths(iree_compile, mlir, flags, cache, tag, context_capacity).1
}

/// Compile one bundled graph to an explicit output path.
///
/// Qualification-aware auxiliary caches use this to compile to a temporary
/// sibling before atomically publishing the final VMFB.
pub(crate) fn compile_one_to<S: AsRef<str>>(
    iree_compile: &Path,
    mlir: &str,
    flags: &[S],
    cache: &Path,
    tag: &str,
    context_capacity: usize,
    output: &Path,
) -> Result<(), String> {
    let (mlir_path, _) =
        compiled_graph_paths(iree_compile, mlir, flags, cache, tag, context_capacity);
    // Atomic and owner-only: the compiler reads this file back, so it must not
    // be written through an entry planted at its name (#3248).
    crate::cache_dir::write_private_atomic(&mlir_path, mlir.as_bytes())?;
    let mut cmd = crate::tool_process::tool_command(iree_compile);
    cmd.arg("--iree-input-type=stablehlo");
    for flag in flags {
        cmd.arg(flag.as_ref());
    }
    let out = cmd
        .arg(&mlir_path)
        .arg("-o")
        .arg(output)
        .output()
        .map_err(|e| format!("run {}: {e}", iree_compile.display()))?;
    if !out.status.success() {
        return Err(format!(
            "[compile] iree-compile failed for {tag}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

/// Compile one bundled graph to a vmfb, cached by a hash of its text + flags so
/// repeated loads skip the ~3 s compile.
///
/// A cached vmfb is reused only when it and its directory are private to the
/// current user ([`crate::cache_dir::artifact_slot`]); otherwise the graph is
/// compiled into a fresh private directory. The compiler writes a temporary
/// sibling that is renamed into place, so a crash or a concurrent load never
/// leaves or sees a partial vmfb under the cache name (#3248).
pub(crate) fn compile_one<S: AsRef<str>>(
    iree_compile: &Path,
    mlir: &str,
    flags: &[S],
    cache: &Path,
    tag: &str,
    context_capacity: usize,
) -> Result<PathBuf, String> {
    let wanted = cached_vmfb_path(iree_compile, mlir, flags, cache, tag, context_capacity);
    let vmfb_path = crate::cache_dir::artifact_slot(&wanted, &[])?;
    if vmfb_path.is_file() {
        return Ok(vmfb_path);
    }
    let cache = vmfb_path.parent().unwrap_or(cache);
    let temporary = crate::cache_dir::temporary_sibling(&vmfb_path, "compile");
    if let Err(error) = compile_one_to(
        iree_compile,
        mlir,
        flags,
        cache,
        tag,
        context_capacity,
        &temporary,
    ) {
        std::fs::remove_file(&temporary).ok();
        return Err(error);
    }
    crate::cache_dir::publish_private(&temporary, &vmfb_path)?;
    Ok(vmfb_path)
}

/// The `iree-compile` flags every member of a runtime bundle shares: the
/// device target, the CUDA PTX target when the graph embeds one of the native
/// kernels, and the ROCm tuning spec for the Dense graphs on `hip`.
fn bundle_compile_flags(
    device: &str,
    cfg: &RuntimeConfig,
    embeds_cuda_ptx: bool,
    cache: &Path,
) -> Result<Vec<String>, String> {
    let mut flags = target_flags(device)?;
    // Both embedded CUDA kernels are PTX built for compute_80, so a graph that
    // carries one is compiled for the same target (issue #2905 for the native
    // 4-bit GEMV).
    if embeds_cuda_ptx {
        flags.push(format!(
            "--iree-cuda-target=sm_{}",
            crate::native_qmv::CUDA_MIN_SM
        ));
    }
    // issue #2873: the ROCm lowering tuning spec for the narrow single-row
    // vecmats (any K, 128 <= N <= 8192), the wide long-K fallback (N >= 8193,
    // K >= 4096) and, since issues #2921 and #2956, the grouped-query decode
    // score and context contractions. Gemma3n has its own emitters (some with
    // native qmv) and was not measured with it, so it stays on the compiler
    // defaults. Issue #3763 adds the batched prefill projection match on
    // gfx11 only (it names the RDNA3 WMMA intrinsic), so the spec is chosen
    // from the same `--iree-rocm-target` the compile uses.
    if device == "hip" && matches!(cfg, RuntimeConfig::Dense(_)) {
        let spec = hip_tuning_spec_flag(&flags, cache)?;
        flags.push(spec);
    }
    Ok(flags)
}

/// IREE's aggressive dispatch fusion, enabled for the Dense decode compile.
const AGGRESSIVE_FUSION_FLAG: &str = "--iree-dispatch-creation-enable-aggressive-fusion";

/// The decode compile's flags: the shared bundle `flags`, plus aggressive
/// fusion for the Dense decode graph.
///
/// issue #3043: the Dense decode step is a long chain of small elementwise and
/// reduction dispatches whose cost is dominated by per-dispatch launch latency
/// (about 2.5 us each on gfx1151, 0.79 ms per step in total). Aggressive fusion
/// removes two dispatches per layer on this graph (309 to 277) without changing
/// the results, so the Dense decode compile turns it on and the prefill
/// compiles keep the defaults.
///
/// issue #3363: the Gemma3n decode stays on the compiler defaults. Its AltUp
/// magnitude and the RMSNorm that follows square the same activation, so IREE
/// shares one `x * x` between the plain sum the RMSNorm reduces and the
/// bf16-rounded copy the magnitude consumes. Aggressive fusion pulls that
/// multi-use producer into the RMSNorm reduction dispatch as a second,
/// unreduced result (`main_dispatch_10_reduction_2048_f32` on gemma-3n-e2b),
/// and the CUDA `VectorDistribute` pipeline cannot distribute that extra store,
/// so iree-compile fails with `'func.func' op failed to distribute` (IREE
/// 3.12.0rc20260721, and still 3.14.0 in issue #4255; local-task compiles it).
/// The flag was only ever measured on the Dense graph, so the exemption covers
/// the Gemma3n family on every device. Revisit it on an IREE upgrade by
/// compiling the Gemma3n decode with the flag
/// (`decode_flags_tests::gemma3n_cuda_decode_compiles`).
///
/// issue #3349: a softmax-routed MoE decode stays on the defaults too. Its
/// router feeds the softmax probabilities to the tuple-reduction top-k
/// argmax; aggressive fusion pulls both into one dispatch that neither
/// llvm-cpu (`'vector.store' op write affecting operations on global resources
/// are restricted to workgroup distributed contexts`) nor CUDA can lower
/// (IREE 3.12.0rc20260721). The Jamba, Qwen2-MoE and OLMoE ragged decode goldens
/// all fail that way with the flag and compile without it. Sigmoid routing
/// (#3411) already uses a single-result argmax and keeps the flag.
///
/// issue #4196: a multi-row decode (the ragged continuous-batching graph)
/// whose MoE routes more than six experts per token stays on the defaults as
/// well ([`Config::multi_row_decode_needs_default_fusion`]). The routers pick their top-k with one
/// argmax-and-mask step per expert, and with aggressive fusion and two or more
/// rows iree-compile's CUDA compile time grows without bound in k. On the
/// GLM-4.5-Air graph (3 layers, 128 experts) at top-k 8 or 7 it did not finish
/// in 170 s at any batch of 2 to 8, where top-k 6 compiles in 10 s at batch 8
/// and the default flags compile every case in about 6 s (IREE 3.14.0). The
/// single-row decode compiles in 2 s at top-k 8 and keeps the flag. The rule
/// reads only top-k, so it also moves GLM-4.5 (top-8) and Kimi-Linear (top-8
/// sigmoid) ragged decodes to the defaults; Nemotron-H and dots.llm1 (top-6)
/// keep the flag. Issue #4255 gave the full GLM-4.5-Air graph 600 s with the
/// flag at batch 4 and 8 and neither finished, so the rule stays.
///
/// issue #4234: a decode with per-layer input embeddings (Gemma 4 E2B / E4B)
/// stays on the defaults, for the reason Gemma3n does. The scaled input
/// embedding feeds both the first layer's RMSNorm and the per-layer
/// projection, and aggressive fusion pulls that multi-use producer into the
/// RMSNorm reduction dispatch as a second, unreduced result, which the CUDA
/// `VectorDistribute` pipeline cannot distribute (`'func.func' op failed to
/// distribute` on the `[1536]` reduction of gemma-4-e2b, single-row and
/// ragged; IREE 3.14.0). The tiny fixture compiles either way, so the guard is
/// `decode_flags_tests::gemma4_e2b_cuda_decode_compiles` on the checkpoint's
/// own config.
///
/// issue #4452: on Metal, a decode with a key mask that only one attention
/// layer reads (such as the tiny Kimi-Linear graph of issue #3358), a decode
/// with a wide MoE router, and a multi-row decode with a wide embedding stay
/// on the defaults ([`Config::metal_decode_needs_default_fusion`]).
fn decode_compile_flags(cfg: &RuntimeConfig, decode_rows: usize, flags: &[String]) -> Vec<String> {
    let mut decode_flags = flags.to_vec();
    match cfg {
        RuntimeConfig::Dense(config)
            if config.metal_decode_needs_default_fusion(decode_rows)
                && flags
                    .iter()
                    .any(|flag| flag == "--iree-hal-target-device=metal") => {}
        RuntimeConfig::Dense(config) if config.has_softmax_moe() => {}
        RuntimeConfig::Dense(config)
            if config.multi_row_decode_needs_default_fusion(decode_rows) => {}
        RuntimeConfig::Dense(config) if config.per_layer_input.is_some() => {}
        RuntimeConfig::Dense(_) => decode_flags.push(AGGRESSIVE_FUSION_FLAG.to_string()),
        RuntimeConfig::Gemma3n(_) => {}
    }
    decode_flags
}

/// The config a ragged bundle of `b_max` rows is emitted from on `device`. It
/// reads only the model directory, so a test needs no weights or device.
///
/// # Errors
/// When [`RuntimeConfig::from_json`] refuses the config, or `b_max` is not one
/// of [`RAGGED_B_VALUES`].
fn ragged_runtime_config(
    model_dir: &Path,
    device: &str,
    b_max: usize,
    context_capacity: usize,
) -> Result<RuntimeConfig, String> {
    let mut cfg = RuntimeConfig::from_json(model_dir, device, b_max, context_capacity)?;
    checked_ffi_int(b_max, "b_max")?;
    if !RAGGED_B_VALUES.contains(&b_max) {
        return Err(format!(
            "the OpenXLA serve worker selects B_max from {RAGGED_B_VALUES:?}; \
             {b_max} is not one of them"
        ));
    }
    cfg.set_ragged_device(device);
    Ok(cfg)
}

/// The flags of a bundle's prefill members and of its decode.
///
/// issue #4365: on CUDA the prefills name the GPU they run on
/// ([`cuda_target::prefill_flags`]), which `capability` reports. The decode
/// keeps IREE's default target: its few-row matmuls ran at the same speed
/// either way at batch 4.
fn member_compile_flags(
    device: &str,
    cfg: &RuntimeConfig,
    embeds_cuda_ptx: bool,
    decode_rows: usize,
    cache: &Path,
    capability: impl FnOnce() -> Option<(u32, u32)>,
) -> Result<(Vec<String>, Vec<String>), String> {
    let flags = bundle_compile_flags(device, cfg, embeds_cuda_ptx, cache)?;
    let decode = decode_compile_flags(cfg, decode_rows, &flags);
    Ok((
        cuda_target::prefill_flags(device, flags, capability),
        decode,
    ))
}

#[path = "iree_cuda_target.rs"]
mod cuda_target;
pub(crate) use cuda_target::{device_capability as cuda_device_capability, encoder_flags};
#[path = "iree_packed_experts.rs"]
mod packed_experts;
#[path = "iree_packed_ple.rs"]
mod packed_ple;
#[path = "iree_quant_load.rs"]
mod quant_load;

#[cfg(test)]
#[path = "iree_decode_flags_tests.rs"]
mod decode_flags_tests;

/// Compatible entry modules loaded atomically into one runtime session.
struct CompiledBundle {
    prefill_vmfb: PathBuf,
    /// `None` for a recurrent bundle, whose embeddings prefill has no state
    /// contract yet (issue #3339).
    prefill_embeddings_vmfb: Option<PathBuf>,
    prefill_embeddings_deepstack_vmfb: Option<PathBuf>,
    decode_vmfb: PathBuf,
    compatibility_fingerprint: u64,
    prefill_chunks: PrefillChunks,
}

/// Bytes in the device-local CUDA pool, for the device test of issue #4469.
#[cfg(feature = "test-support")]
#[derive(Clone, Copy, Debug)]
pub struct PoolProbe {
    /// The least memory the pool held before a later chunk.
    pub kept_between_chunks: u64,
    /// The memory the pool holds now.
    pub reserved_now: u64,
}

/// How the bundle's two chunkable prefill entries run, and the KV cache layout
/// a chunk reads (issue #4417). The shim learns it right after the context is
/// created.
#[derive(Clone, Copy, Debug)]
struct PrefillChunks {
    /// Tokens per call of the token entry, `None` for one pass.
    tokens: Option<usize>,
    /// Rows per call of the embeddings entry, `None` for one pass or no entry.
    embeddings: Option<usize>,
    /// `[layers, heads, width]` of a cache row.
    kv_row: [usize; 3],
}

impl PrefillChunks {
    fn install(self, ctx: *mut XlaCtx) -> Result<(), String> {
        let chunk = |value: Option<usize>| checked_ffi_int(value.unwrap_or(0), "prefill chunk");
        let [layers, heads, width] = self.kv_row;
        // Safety: `ctx` is a live context the caller has just created.
        let rc = unsafe {
            xla_llama_set_prefill_chunks(
                ctx,
                chunk(self.tokens)?,
                chunk(self.embeddings)?,
                checked_ffi_int(layers, "KV layers")?,
                checked_ffi_int(heads, "KV heads")?,
                checked_ffi_int(width, "KV width")?,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("xla_llama_set_prefill_chunks failed (status {rc})"))
        }
    }
}

/// Room in the CUDA pool for the scratch and results of one prefill chunk, so
/// the next chunk reuses them (issue #4469). Ministral 3 3B, 32 query heads,
/// needs 1.1 GiB at a capacity of 4096 and 3.6 GiB at 16896; its scratch is
/// 6.4 GiB at 32768. A chunk that needs more maps the rest again.
const CHUNK_SCRATCH_BYTES: u64 = 8 << 30;

/// Bytes the CUDA pool may hold across synchronizations. `capacities` are those
/// of every engine on the device: the first one opens it for all of them, and a
/// server's first engine is usually too small for chunks itself. 0, the
/// registry's setting, when none of them runs a prefill in chunks.
///
/// The driver compares everything in the pool with this limit, and a ragged
/// decode step leaves the K/V of every row there. A limit for the scratch alone
/// therefore stops working after the first decode.
fn pool_bytes(cfg: &RuntimeConfig, rows: usize, capacities: &[usize]) -> u64 {
    // The embeddings entry never runs in chunks where the token entry does not.
    let chunked = |&capacity: &usize| {
        cfg.at_capacity(capacity)
            .prefill_plan(PrefillEntry::Tokens)
            .chunk()
            .is_some()
    };
    if !capacities.iter().any(chunked) {
        return 0;
    }
    let positions = capacities
        .iter()
        .fold(0, |sum: usize, &capacity| sum.saturating_add(capacity));
    let [layers, heads, width] = cfg.kv_row();
    [positions, rows, layers, heads, width]
        .into_iter()
        .fold(2 * size_of::<f32>() as u64, |bytes, dim| {
            bytes.saturating_mul(dim as u64)
        })
        .saturating_add(CHUNK_SCRATCH_BYTES)
}

#[cfg(test)]
mod pool_bytes_tests {
    use super::{CHUNK_SCRATCH_BYTES, RuntimeConfig, pool_bytes};

    #[test]
    fn the_pool_limit_covers_every_engine_of_the_device() {
        let cfg = RuntimeConfig::Dense(Box::new(crate::emitter::Config::llama_3_2_1b()));
        // 16 layers, 8 K/V heads of width 64, f32, keys and values.
        let kv = |positions: u64| 2 * 4 * 4 * positions * 16 * 8 * 64;
        assert_eq!(pool_bytes(&cfg, 4, &[4096]), kv(4096) + CHUNK_SCRATCH_BYTES);
        assert_eq!(
            pool_bytes(&cfg, 4, &[256, 4096]),
            kv(256 + 4096) + CHUNK_SCRATCH_BYTES,
            "the default server: its first engine has no chunks"
        );
        assert_eq!(pool_bytes(&cfg, 4, &[256, 1024]), 0, "no engine has chunks");
        assert_eq!(pool_bytes(&cfg, 4, &[usize::MAX]), u64::MAX);
    }
}

/// Compile the token prefill, embeddings prefill, and decode entries as one
/// compatibility bundle. The fingerprint binds their architecture/config text,
/// weight argument schema, precision, context/hidden/KV dimensions, and ABI
/// schema version; a member compiled from a different contract therefore cannot
/// be substituted without changing the fingerprint.
#[allow(clippy::too_many_arguments)]
fn compile_bundle(
    device: &str,
    cfg: &RuntimeConfig,
    gemma3_vlm_contract: Option<&Gemma3VlmCompatibilityContract>,
    gemma3n_qmv: bool,
    native_cuda_ptx: bool,
    prefill_mlir: &str,
    prefill_tag: &str,
    prefill_embeddings: Option<(&str, &str)>,
    prefill_embeddings_deepstack: Option<(&str, &str)>,
    decode_mlir: &str,
    decode_tag: &str,
    decode_rows: usize,
) -> Result<CompiledBundle, String> {
    let iree_compile = iree_compile_bin()?;
    if !iree_compile.exists() {
        return Err(format!(
            "iree-compile not found at {}",
            iree_compile.display()
        ));
    }
    let cache = crate::cache_dir::xla_cache_dir(crate::cache_dir::XlaCache::Vmfb)?;
    let (prefill_flags, decode_flags) = member_compile_flags(
        device,
        cfg,
        gemma3n_qmv || native_cuda_ptx,
        decode_rows,
        &cache,
        cuda_target::device_capability,
    )?;
    let pre = compile_one(
        &iree_compile,
        prefill_mlir,
        &prefill_flags,
        &cache,
        prefill_tag,
        cfg.context_capacity(),
    )?;
    let pre_embeddings = prefill_embeddings
        .map(|(mlir, tag)| {
            compile_one(
                &iree_compile,
                mlir,
                &prefill_flags,
                &cache,
                tag,
                cfg.context_capacity(),
            )
        })
        .transpose()?;
    let pre_embeddings_deepstack = prefill_embeddings_deepstack
        .map(|(mlir, tag)| {
            compile_one(
                &iree_compile,
                mlir,
                &prefill_flags,
                &cache,
                tag,
                cfg.context_capacity(),
            )
        })
        .transpose()?;
    let dec = compile_one(
        &iree_compile,
        decode_mlir,
        &decode_flags,
        &cache,
        decode_tag,
        cfg.context_capacity(),
    )?;
    let mut fingerprint = std::collections::hash_map::DefaultHasher::new();
    "mlxcel-xla-runtime-bundle-v2-explicit-position-mode".hash(&mut fingerprint);
    bind_gemma3_vlm_compatibility(cfg.artifact_identity(), gemma3_vlm_contract)
        .hash(&mut fingerprint);
    format!("{:?}", cfg.weight_specs()).hash(&mut fingerprint);
    format!("{:?}", effective_precision(device, cfg)?).hash(&mut fingerprint);
    if gemma3n_qmv {
        gemma3n_qmv_artifact_identity().hash(&mut fingerprint);
    }
    // Issue #3339: the state layout is part of the artifact identity, so a
    // context is never created against a bundle compiled for other state shapes.
    cfg.state_ffi()?.identity().hash(&mut fingerprint);
    for entry in [
        PrefillEntry::Tokens,
        PrefillEntry::Embeddings,
        PrefillEntry::DeepStack,
    ] {
        cfg.prefill_plan(entry).identity().hash(&mut fingerprint);
    }
    prefill_mlir.hash(&mut fingerprint);
    prefill_embeddings
        .map(|(mlir, _)| mlir)
        .hash(&mut fingerprint);
    prefill_embeddings_deepstack
        .map(|(mlir, _)| mlir)
        .hash(&mut fingerprint);
    decode_mlir.hash(&mut fingerprint);
    let compatibility_fingerprint = fingerprint.finish();
    Ok(CompiledBundle {
        prefill_vmfb: pre,
        prefill_embeddings_vmfb: pre_embeddings,
        prefill_embeddings_deepstack_vmfb: pre_embeddings_deepstack,
        decode_vmfb: dec,
        compatibility_fingerprint: compatibility_fingerprint.max(1),
        prefill_chunks: PrefillChunks {
            tokens: cfg.prefill_plan(PrefillEntry::Tokens).chunk(),
            embeddings: prefill_embeddings
                .and_then(|_| cfg.prefill_plan(PrefillEntry::Embeddings).chunk()),
            kv_row: cfg.kv_row(),
        },
    })
}

/// Emit and compile the argmax prefill bundle for a single-sequence engine.
fn compile_vmfbs(
    device: &str,
    cfg: &RuntimeConfig,
    gemma3_vlm_contract: Option<&Gemma3VlmCompatibilityContract>,
    packed_native: Option<(&str, &str)>,
) -> Result<CompiledBundle, String> {
    let precision = effective_precision(device, cfg)?;
    let native_qmv = match cfg {
        RuntimeConfig::Dense(_) => false,
        RuntimeConfig::Gemma3n(config) => gemma3n_native_qmv(device, config)?,
    };
    let (prefill, prefill_embeddings, prefill_embeddings_deepstack, decode) = match cfg {
        RuntimeConfig::Dense(config) => {
            check_packed_supported(device, config.packed_args && config.supports_packed_quant())?;
            // Issue #3339 (carry-over from #3338): the embeddings prefill has no
            // recurrent-state contract and refuses a recurrent config, so a
            // recurrent bundle is the token prefill plus the decode only.
            // A per-layer-input config (Gemma 4 E2B / E4B, #4234) has none
            // either: its per-layer embeddings come from the token ids.
            let prefill_embeddings =
                if config.has_recurrent_state() || config.per_layer_input.is_some() {
                    None
                } else {
                    Some(emit_prefill_embeddings_with(config, true, precision)?)
                };
            (
                emit_prefill_with(config, true, precision),
                prefill_embeddings,
                config
                    .deepstack
                    .as_ref()
                    .map(|_| emit_prefill_embeddings_deepstack_with(config, true, precision))
                    .transpose()?,
                emit_decode_with_native(config, true, precision, packed_native),
            )
        }
        RuntimeConfig::Gemma3n(config) => (
            emit_gemma3n_prefill_with_qmv(config, true, precision, native_qmv),
            Some(emit_gemma3n_prefill_embeddings_ple_with_qmv(
                config, true, precision, native_qmv,
            )),
            None,
            emit_gemma3n_decode_with_qmv(config, true, precision, native_qmv),
        ),
    };
    compile_bundle(
        device,
        cfg,
        gemma3_vlm_contract,
        native_qmv,
        packed_native.is_some() && device == "cuda",
        &prefill,
        "prefill",
        prefill_embeddings
            .as_deref()
            .map(|mlir| (mlir, "prefill_embeddings")),
        prefill_embeddings_deepstack
            .as_deref()
            .map(|mlir| (mlir, "prefill_embeddings_deepstack")),
        &decode,
        "decode",
        1,
    )
}

#[cfg(feature = "diagnostics")]
fn compile_gemma3n_diagnostics(
    device: &str,
    cfg: &RuntimeConfig,
    all_layers: bool,
) -> Result<(PathBuf, Gemma3nDiagnosticLayout), String> {
    let RuntimeConfig::Gemma3n(config) = cfg else {
        return Err("Gemma3n diagnostics require a Gemma3n runtime config".to_string());
    };
    let precision = effective_precision(device, cfg)?;
    let native_qmv = gemma3n_native_qmv(device, config)?;
    let (mlir, layout) = if all_layers {
        emit_gemma3n_all_layer_diagnostics_with_qmv(config, precision, native_qmv)
    } else {
        emit_gemma3n_prefill_diagnostics_with_qmv(config, precision, native_qmv)
    };
    layout.validate()?;
    let compiler = iree_compile_bin()?;
    if !compiler.exists() {
        return Err(format!("iree-compile not found at {}", compiler.display()));
    }
    let cache = crate::cache_dir::xla_cache_dir(crate::cache_dir::XlaCache::Vmfb)?;
    let mut flags = target_flags(device)?;
    if native_qmv {
        flags.push("--iree-cuda-target=sm_80".to_string());
    }
    let vmfb = compile_one(
        &compiler,
        &mlir,
        &flags,
        &cache,
        if all_layers {
            "prefill_all_layer_diagnostics"
        } else {
            "prefill_diagnostics"
        },
        cfg.context_capacity(),
    )?;
    Ok((vmfb, layout))
}

#[cfg(feature = "diagnostics")]
fn compile_deepstack_diagnostics(device: &str, cfg: &RuntimeConfig) -> Result<PathBuf, String> {
    let RuntimeConfig::Dense(config) = cfg else {
        return Err("DeepStack diagnostics require a dense runtime config".to_string());
    };
    if config.deepstack.is_none() {
        return Err("DeepStack diagnostics require a declared DeepStack schema".to_string());
    }
    let precision = effective_precision(device, cfg)?;
    let mlir = emit_prefill_embeddings_deepstack_diagnostics_with(config, precision)?;
    let compiler = iree_compile_bin()?;
    if !compiler.exists() {
        return Err(format!("iree-compile not found at {}", compiler.display()));
    }
    let cache = crate::cache_dir::xla_cache_dir(crate::cache_dir::XlaCache::Vmfb)?;
    compile_one(
        &compiler,
        &mlir,
        &target_flags(device)?,
        &cache,
        "prefill_embeddings_deepstack_diagnostics",
        cfg.context_capacity(),
    )
}

fn language_model_tensor_name(name: &str) -> String {
    format!("language_model.{name}")
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DenseCheckpointNames {
    Canonical,
    LanguageModelPrefixed,
}

fn merge_dense_name_scheme(
    current: Option<DenseCheckpointNames>,
    observed: DenseCheckpointNames,
) -> Result<Option<DenseCheckpointNames>, String> {
    match current {
        Some(current) if current != observed => Err(
            "dense checkpoint mixes canonical and `language_model.*` tensor namespaces".to_string(),
        ),
        Some(current) => Ok(Some(current)),
        None => Ok(Some(observed)),
    }
}

/// The shard files a checkpoint's tensors may live in
/// ([`required_shard_files`], the list the config probes read), plus any
/// `extra` shard a family resolver found its tensors in.
fn checkpoint_shard_paths(model_dir: &Path, extra: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut paths = required_shard_files(model_dir)?;
    paths.extend(extra.iter().cloned());
    paths.sort();
    paths.dedup();
    Ok(paths)
}

/// Resolve the checkpoint name of each dense-language weight: a standalone
/// checkpoint, the `language_model.*` namespace used by LLaVA wrappers, and
/// the scheme's own wrapper roots (`root`, #4191). A stacked MoE expert bank
/// also resolves when the checkpoint stores its experts one tensor each.
///
/// Every shard is indexed by name instead of trusting an individual
/// `weight_map` entry: the pinned Youtu-VL index points
/// `model.embed_tokens.weight` at the wrong shard even though the tensor
/// itself is present. Missing, duplicate, or mixed-namespace tensors are
/// still refused, naming the expected tensor.
fn resolve_dense_checkpoint_names(
    shards: &crate::checkpoint_shards::Shards<'_>,
    names: &[String],
    root: crate::checkpoint_root::CheckpointRoot,
    experts: Option<usize>,
) -> Result<Vec<String>, String> {
    let mut resolved: Vec<Option<String>> = vec![None; names.len()];
    let mut scheme = None;
    for (index, expected) in names.iter().enumerate() {
        let canonical = root.name(expected);
        let wrapped = language_model_tensor_name(&canonical);
        let has_canonical = shards.resolves(&canonical, experts)?;
        let has_wrapped = shards.resolves(&wrapped, experts)?;
        let (observed, name) = match (has_canonical, has_wrapped) {
            (false, false) => continue,
            (true, false) => (DenseCheckpointNames::Canonical, canonical),
            (false, true) => (DenseCheckpointNames::LanguageModelPrefixed, wrapped),
            (true, true) => {
                return Err(format!(
                    "dense checkpoint contains both `{canonical}` and `{wrapped}`"
                ));
            }
        };
        if let Some((first, second)) = shards.duplicate(&name) {
            return Err(format!(
                "dense tensor `{name}` is duplicated in {} and {}",
                first.display(),
                second.display()
            ));
        }
        resolved[index] = Some(name);
        scheme = merge_dense_name_scheme(scheme, observed)?;
    }
    let missing = resolved
        .iter()
        .zip(names)
        .filter(|(name, _)| name.is_none())
        .map(|(_, expected)| root.name(expected))
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(format!(
            "dense checkpoint is missing {} graph weight(s): {}",
            missing.len(),
            missing
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if scheme.is_none() {
        return Err("dense checkpoint has no graph weights".to_string());
    }
    Ok(resolved
        .into_iter()
        .map(|name| name.expect("missing names rejected above"))
        .collect())
}

fn resolve_molmo2_weight_sources(
    model_dir: &Path,
    names: &[String],
) -> Result<Vec<PathBuf>, String> {
    let shards = required_shard_files(model_dir)?;
    let mut resolved = vec![None::<PathBuf>; names.len()];
    for shard in shards {
        let file =
            File::open(&shard).map_err(|error| format!("open {}: {error}", shard.display()))?;
        // Safety: the file is read-only for the lifetime of this header scan.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|error| format!("mmap {}: {error}", shard.display()))?;
        let tensors = SafeTensors::deserialize(&mmap)
            .map_err(|error| format!("parse {}: {error}", shard.display()))?;
        for (index, name) in names.iter().enumerate() {
            let wrapped = language_model_tensor_name(name);
            if tensors.tensor(&wrapped).is_err() {
                continue;
            }
            if let Some(previous) = &resolved[index] {
                return Err(format!(
                    "Molmo2 tensor {wrapped} occurs in {} and {}",
                    previous.display(),
                    shard.display()
                ));
            }
            resolved[index] = Some(shard.clone());
        }
    }
    let missing = resolved
        .iter()
        .zip(names)
        .filter_map(|(path, name)| path.is_none().then_some(name.as_str()))
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(format!(
            "Molmo2 checkpoint is missing {} language graph weight(s): {}",
            missing.len(),
            missing
                .iter()
                .take(8)
                .copied()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    resolved
        .into_iter()
        .map(|path| path.ok_or_else(|| "Molmo2 weight resolution drifted".to_string()))
        .collect()
}

/// mlx-community Gemma3n quantized repacks retain the upstream index but rewrite
/// the language backbone's safetensors prefix. Keep the graph's canonical HF
/// argument order and only try this one architecture-specific alternate after
/// the canonical name is absent.
fn gemma3n_repackaged_tensor_name(name: &str) -> Option<String> {
    name.strip_prefix("model.language_model.")
        .map(|suffix| format!("language_model.model.{suffix}"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Gemma3nCheckpointNames {
    Canonical,
    Repackaged,
}

fn merge_gemma3n_name_scheme(
    current: Option<Gemma3nCheckpointNames>,
    observed: Gemma3nCheckpointNames,
) -> Result<Option<Gemma3nCheckpointNames>, String> {
    match current {
        Some(current) if current != observed => Err(
            "Gemma3n checkpoint mixes canonical `model.language_model.*` and repackaged \
             `language_model.model.*` tensor names"
                .to_string(),
        ),
        Some(current) => Ok(Some(current)),
        None => Ok(Some(observed)),
    }
}

fn resolve_gemma3n_weight_sources(
    model_dir: &Path,
    names: &[String],
) -> Result<(Vec<PathBuf>, Gemma3nCheckpointNames), String> {
    let candidate_shards = required_shard_files(model_dir)?;
    let mut resolved: Vec<Option<PathBuf>> = vec![None; names.len()];
    let mut scheme = None;
    for shard in candidate_shards {
        let file = File::open(&shard).map_err(|e| format!("open {}: {e}", shard.display()))?;
        // Safety: the file is read-only for the lifetime of this header scan.
        let mmap =
            unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap {}: {e}", shard.display()))?;
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| format!("parse {}: {e}", shard.display()))?;
        for (index, canonical) in names.iter().enumerate() {
            let alias = gemma3n_repackaged_tensor_name(canonical).ok_or_else(|| {
                format!("Gemma3n graph weight has an unsupported canonical name: {canonical}")
            })?;
            let has_canonical = st.tensor(canonical).is_ok();
            let has_alias = st.tensor(&alias).is_ok();
            let observed = match (has_canonical, has_alias) {
                (false, false) => continue,
                (true, false) => Gemma3nCheckpointNames::Canonical,
                (false, true) => Gemma3nCheckpointNames::Repackaged,
                (true, true) => {
                    return Err(format!(
                        "Gemma3n checkpoint {} contains both `{canonical}` and `{alias}`",
                        shard.display()
                    ));
                }
            };
            if let Some(previous) = &resolved[index] {
                return Err(format!(
                    "Gemma3n tensor `{canonical}` is duplicated in {} and {}",
                    previous.display(),
                    shard.display()
                ));
            }
            resolved[index] = Some(shard.clone());
            scheme = merge_gemma3n_name_scheme(scheme, observed)?;
        }
    }
    let missing: Vec<&str> = resolved
        .iter()
        .zip(names)
        .filter_map(|(path, name)| path.is_none().then_some(name.as_str()))
        .collect();
    if !missing.is_empty() {
        let preview = missing
            .iter()
            .take(8)
            .copied()
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "Gemma3n checkpoint is missing {} graph weight(s): {preview}",
            missing.len()
        ));
    }
    let scheme = scheme.ok_or_else(|| "Gemma3n checkpoint has no graph weights".to_string())?;
    Ok((
        resolved
            .into_iter()
            .map(|path| path.expect("missing paths rejected above"))
            .collect(),
        scheme,
    ))
}

fn checkpoint_tensor_name(
    scheme: Option<Gemma3nCheckpointNames>,
    canonical: &str,
) -> Result<String, String> {
    match scheme {
        Some(Gemma3nCheckpointNames::Repackaged) => gemma3n_repackaged_tensor_name(canonical)
            .ok_or_else(|| format!("unsupported Gemma3n tensor name: {canonical}")),
        Some(Gemma3nCheckpointNames::Canonical) | None => Ok(canonical.to_string()),
    }
}

#[cfg(test)]
mod checkpoint_name_tests {
    use super::*;
    use crate::shard_path::index_shard_path;

    fn tiny_gemma3n_runtime() -> RuntimeConfig {
        RuntimeConfig::Gemma3n(Box::new(
            Gemma3nConfig::from_json_str(
                &serde_json::json!({
                    "model_type": "gemma3n_text",
                    "hidden_size": 8, "intermediate_size": [12, 12],
                    "max_position_embeddings": 4096,
                    "num_hidden_layers": 2, "num_attention_heads": 2,
                    "num_key_value_heads": 1, "head_dim": 4, "rms_norm_eps": 1e-6,
                    "vocab_size": 12, "vocab_size_per_layer_input": 10,
                    "hidden_size_per_layer_input": 2,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "activation_sparsity_pattern": [0.0, 0.0],
                    "sliding_window": 2, "rope_theta": 1000000.0,
                    "rope_local_base_freq": 10000.0, "final_logit_softcapping": 30.0,
                    "num_kv_shared_layers": 0, "altup_num_inputs": 2,
                    "altup_active_idx": 0, "altup_coef_clip": 120.0,
                    "altup_correct_scale": true, "laurel_rank": 2,
                    "tie_word_embeddings": true
                })
                .to_string(),
            )
            .unwrap()
            .with_context_capacity(4)
            .unwrap(),
        ))
    }

    #[test]
    fn gemma3n_runtime_precision_is_fixed_bf16_and_rejects_metal() {
        let cfg = tiny_gemma3n_runtime();
        assert_eq!(effective_precision("cuda", &cfg).unwrap(), Precision::Bf16);
        assert_eq!(
            effective_precision("local-task", &cfg).unwrap(),
            Precision::Bf16
        );
        assert!(
            effective_precision("metal", &cfg)
                .unwrap_err()
                .contains("BF16")
        );
    }

    #[test]
    fn mla_runtime_defaults_to_f32_precision_and_disables_f16_resident() {
        let cfg = RuntimeConfig::Dense(Box::new(
            Config::from_json_str(
                &serde_json::json!({
                    "model_type": "youtu_vl",
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "q_lora_rank": 8,
                    "kv_lora_rank": 6,
                    "qk_rope_head_dim": 4,
                    "qk_nope_head_dim": 4,
                    "v_head_dim": 4,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 10000.0,
                    "vocab_size": 32
                })
                .to_string(),
            )
            .unwrap()
            .with_context_capacity(8)
            .unwrap(),
        ));
        assert!(!cfg.supports_f16_resident());
        for device in ["hip", "cuda", "local-task"] {
            assert_eq!(
                effective_precision_with_override(device, &cfg, None).unwrap(),
                Precision::F32
            );
        }
    }

    /// The runtime config is where the switch reaches the decode graphs of both
    /// engines (issue #4251); a parsed config alone expands.
    #[test]
    fn the_runtime_config_applies_the_mla_absorb_switch() {
        let json = include_str!("../assets/deepseek-v3-tiny/config.json");
        let parsed = Config::from_json_str(json).unwrap();
        assert!(!parsed.mla.unwrap().absorb_decode);
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), json).unwrap();
        let RuntimeConfig::Dense(config) =
            RuntimeConfig::from_json(dir.path(), "local-task", 1, 8).unwrap()
        else {
            panic!("a dense config");
        };
        assert_eq!(
            config.mla.unwrap().absorb_decode,
            mla_absorb_requested(),
            "the loader applies the switch"
        );
    }

    #[test]
    fn recurrent_runtime_pins_f32_unless_precision_is_explicit() {
        // Issue #3340: an f16 Mamba2 state drifts from the HF fp32 reference on
        // hip, so recurrent configs default to F32 like MLA configs.
        let cfg = RuntimeConfig::Dense(Box::new(
            Config::from_json_str(
                r#"{"model_type": "mamba2", "hidden_size": 16, "num_hidden_layers": 2,
                    "vocab_size": 40, "num_heads": 4, "head_dim": 8, "state_size": 16,
                    "n_groups": 2, "conv_kernel": 4, "expand": 2, "use_conv_bias": true,
                    "use_bias": false, "time_step_limit": [0.0, Infinity],
                    "layer_norm_epsilon": 1e-05, "chunk_size": 256, "rms_norm": true,
                    "hidden_act": "silu", "tie_word_embeddings": true}"#,
            )
            .unwrap()
            .with_context_capacity(8)
            .unwrap(),
        ));
        assert!(cfg.has_recurrent_state());
        for device in ["hip", "cuda", "metal", "local-task"] {
            for raw in [None, Some(""), Some("fp8")] {
                assert_eq!(
                    effective_precision_with_override(device, &cfg, raw).unwrap(),
                    Precision::F32,
                    "{device} {raw:?}"
                );
            }
        }
        assert_eq!(
            effective_precision_with_override("hip", &cfg, Some("f16")).unwrap(),
            Precision::F16
        );
        assert_eq!(
            effective_precision_with_override("cuda", &cfg, Some(" bf16 ")).unwrap(),
            Precision::Bf16
        );
        assert!(effective_precision_with_override("metal", &cfg, Some("bf16")).is_err());

        // A dense attention-only config keeps the per-device default.
        let dense = RuntimeConfig::Dense(Box::new(
            Config::from_json_str(
                &serde_json::json!({
                    "model_type": "llama", "hidden_size": 16, "intermediate_size": 32,
                    "num_hidden_layers": 2, "num_attention_heads": 2,
                    "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
                    "rope_theta": 10000.0, "vocab_size": 32
                })
                .to_string(),
            )
            .unwrap()
            .with_context_capacity(8)
            .unwrap(),
        ));
        assert!(!dense.has_recurrent_state());
        assert_eq!(
            effective_precision_with_override("hip", &dense, None).unwrap(),
            Precision::F16
        );
    }

    #[test]
    fn runtime_ffi_preflight_rejects_oversized_config_and_weight_count() {
        let mut cfg = tiny_gemma3n_runtime();
        let RuntimeConfig::Gemma3n(config) = &mut cfg else {
            unreachable!()
        };
        config.hidden = i32::MAX as usize + 1;
        let error = runtime_ffi_dimensions(&cfg, 1).unwrap_err();
        assert!(error.contains("hidden_size"));
        assert!(error.contains("does not fit"));

        let cfg = tiny_gemma3n_runtime();
        let error = runtime_ffi_dimensions(&cfg, i32::MAX as usize + 1).unwrap_err();
        assert!(error.contains("n_weights"));
        assert!(error.contains("does not fit"));
    }

    /// issue #4280: a looped layer is uploaded once, and every pass has its own
    /// cache row or state row as appropriate for the mixer.
    #[test]
    fn layer_loop_sizes_the_runtime_by_visits() {
        // A short conv, an attention layer and a short conv.
        let json = include_str!("../assets/lfm2-tiny/config.json");
        let runtime = |layer_loop: Option<crate::emitter::LayerLoop>| {
            let mut config = Config::from_json_str(json).unwrap();
            config.layer_loop = layer_loop;
            RuntimeConfig::Dense(Box::new(config))
        };
        let plain = runtime(None);
        let looped = runtime(Some(crate::emitter::LayerLoop {
            start: 0,
            end: 2,
            passes: 3,
            norm_between_passes: false,
        }));
        let weights = plain.weight_specs().len();
        assert_eq!(looped.weight_specs().len(), weights);
        let one = runtime_ffi_dimensions(&plain, weights).unwrap();
        let three = runtime_ffi_dimensions(&looped, weights).unwrap();
        assert_eq!((one.model_layers, three.model_layers), (3, 7));
        assert_eq!((plain.kv_row()[0], looped.kv_row()[0]), (1, 3));
        assert_eq!((one.state.dims[0], three.state.dims[0]), (2, 4));
        assert_ne!(one.state.identity(), three.state.identity());
        assert_ne!(plain.artifact_identity(), looped.artifact_identity());
    }

    #[test]
    fn layer_loop_cache_key_distinguishes_same_shape_graphs() {
        let keys = |start, norm_between_passes| {
            let mut config = Config::from_json_str(include_str!("../assets/lfm2-tiny/config.json"))
                .unwrap()
                .with_context_capacity(8)
                .unwrap();
            config.layer_loop = Some(crate::emitter::LayerLoop {
                start,
                end: start + 2,
                passes: 2,
                norm_between_passes,
            });
            config.validate_layer_loop().unwrap();
            let graph = crate::emitter::emit_decode_buffer_abi(&config, Precision::F32);
            let path = cached_vmfb_path(
                Path::new("iree-compile"),
                &graph,
                &["--test"],
                Path::new("cache"),
                "decode",
                config.context_capacity,
            );
            (
                RuntimeConfig::Dense(Box::new(config)).artifact_identity(),
                path,
            )
        };
        // Both ranges repeat one conv and one attention layer.
        let (identity, path) = keys(0, false);
        for (other_identity, other_path) in [keys(1, false), keys(0, true)] {
            assert_ne!(identity, other_identity);
            assert_ne!(path, other_path);
        }
    }

    #[test]
    fn gemma3n_repack_alias_covers_weight_and_quant_companions() {
        assert_eq!(
            gemma3n_repackaged_tensor_name("model.language_model.layers.0.self_attn.q_proj.weight")
                .as_deref(),
            Some("language_model.model.layers.0.self_attn.q_proj.weight")
        );
        assert_eq!(
            gemma3n_repackaged_tensor_name("model.language_model.embed_tokens.scales").as_deref(),
            Some("language_model.model.embed_tokens.scales")
        );
        assert_eq!(
            gemma3n_repackaged_tensor_name("model.language_model.embed_tokens.biases").as_deref(),
            Some("language_model.model.embed_tokens.biases")
        );
    }

    #[test]
    fn gemma3n_name_scheme_rejects_mixed_checkpoints() {
        let scheme = merge_gemma3n_name_scheme(None, Gemma3nCheckpointNames::Canonical).unwrap();
        let error =
            merge_gemma3n_name_scheme(scheme, Gemma3nCheckpointNames::Repackaged).unwrap_err();
        assert!(error.contains("mixes canonical"));
    }

    #[test]
    fn candidate_shards_scan_every_file_named_by_a_stale_index() {
        let model_dir = std::env::temp_dir().join(format!(
            "mlxcel-xla-stale-index-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&model_dir).unwrap();
        let first = model_dir.join("model-00001-of-00002.safetensors");
        let second = model_dir.join("model-00002-of-00002.safetensors");
        std::fs::write(&first, []).unwrap();
        std::fs::write(&second, []).unwrap();
        std::fs::write(
            model_dir.join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.input_layernorm.weight": "model-00002-of-00002.safetensors"
                }
            })
            .to_string(),
        )
        .unwrap();

        assert_eq!(
            required_shard_files(&model_dir).unwrap(),
            vec![first, second]
        );
        std::fs::remove_dir_all(model_dir).unwrap();
    }

    /// The shard probe (issue #603) and the loader read the index of an
    /// untrusted checkpoint, so a shard name must not leave the model directory.
    #[test]
    fn candidate_shards_reject_index_names_outside_the_model_dir() {
        let root = std::env::temp_dir().join(format!(
            "mlxcel-xla-traversal-index-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let model_dir = root.join("model");
        std::fs::create_dir_all(model_dir.join("nested")).unwrap();
        let outside = root.join("outside.safetensors");
        std::fs::write(&outside, []).unwrap();
        std::fs::write(model_dir.join("nested/inner.safetensors"), []).unwrap();
        std::fs::write(model_dir.join("model-00001-of-00001.safetensors"), []).unwrap();
        let outside_text = outside.to_str().unwrap().to_string();
        for hostile in [
            "../outside.safetensors",
            outside_text.as_str(),
            "nested/inner.safetensors",
            "./../outside.safetensors",
        ] {
            std::fs::write(
                model_dir.join("model.safetensors.index.json"),
                serde_json::json!({
                    "weight_map": {
                        "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
                        "model.norm.weight": hostile
                    }
                })
                .to_string(),
            )
            .unwrap();
            let error = required_shard_files(&model_dir).unwrap_err();
            assert!(error.contains("plain file names"), "{hostile}: {error}");
        }
        let index = model_dir.join("model.safetensors.index.json");
        assert_eq!(
            index_shard_path(&model_dir, &index, "model-00001-of-00001.safetensors").unwrap(),
            model_dir.join("model-00001-of-00001.safetensors")
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "requires GEMMA3N_MODEL_DIR pointing at a real local checkpoint"]
    fn real_gemma3n_headers_resolve_every_graph_weight_once() {
        let model_dir =
            PathBuf::from(std::env::var_os("GEMMA3N_MODEL_DIR").expect("GEMMA3N_MODEL_DIR"));
        let cfg = RuntimeConfig::from_json(&model_dir, "local-task", 1, 8).unwrap();
        let names: Vec<String> = cfg
            .weight_specs()
            .iter()
            .map(|spec| spec.tensor_name().to_string())
            .collect();
        let (paths, _) = resolve_gemma3n_weight_sources(&model_dir, &names).unwrap();
        assert_eq!(paths.len(), names.len());
        assert!(paths.iter().all(|path| path.is_file()));
    }
}

/// The shard files `cfg`'s language weights `names` are read from, and their
/// checkpoint names when the family has its own resolver (Gemma3n, Molmo2).
fn language_shard_paths(
    model_dir: &Path,
    cfg: &RuntimeConfig,
    names: &[String],
) -> Result<(Vec<PathBuf>, Option<Vec<String>>), String> {
    let (family_paths, family_names) = match cfg {
        RuntimeConfig::Gemma3n(_) => {
            let (paths, scheme) = resolve_gemma3n_weight_sources(model_dir, names)?;
            let checkpoint = names
                .iter()
                .map(|name| checkpoint_tensor_name(Some(scheme), name))
                .collect::<Result<Vec<_>, _>>()?;
            (paths, Some(checkpoint))
        }
        RuntimeConfig::Dense(config) if config.weight_scheme == WeightScheme::Molmo2 => (
            resolve_molmo2_weight_sources(model_dir, names)?,
            Some(
                names
                    .iter()
                    .map(|n| language_model_tensor_name(n))
                    .collect(),
            ),
        ),
        RuntimeConfig::Dense(_) => (Vec::new(), None),
    };
    Ok((
        checkpoint_shard_paths(model_dir, &family_paths)?,
        family_names,
    ))
}

/// The checkpoint name of each of `cfg`'s language weights `names`:
/// `family_names` when [`language_shard_paths`] resolved them, else the dense
/// resolution over `shards`.
fn resolve_checkpoint_names(
    cfg: &RuntimeConfig,
    shards: &crate::checkpoint_shards::Shards<'_>,
    names: &[String],
    family_names: Option<Vec<String>>,
) -> Result<Vec<String>, String> {
    match (family_names, cfg) {
        (Some(names), _) => Ok(names),
        (None, RuntimeConfig::Dense(config)) => {
            let root =
                crate::checkpoint_root::CheckpointRoot::resolve(config.weight_scheme, &|n| {
                    shards.has(n)
                })?;
            resolve_dense_checkpoint_names(shards, names, root, cfg.experts())
        }
        (None, RuntimeConfig::Gemma3n(_)) => unreachable!("Gemma3n names resolve above"),
    }
}

/// Compare the header shape of every language weight with the shape `cfg`'s
/// graph declares for it ([`crate::checkpoint_shapes`], issue #4272).
/// `checkpoint_names` holds the resolved name of each of `names`.
fn check_checkpoint_shapes(
    cfg: &RuntimeConfig,
    shards: &crate::checkpoint_shards::Shards<'_>,
    names: &[String],
    checkpoint_names: &[String],
) -> Result<(), String> {
    let resolved: std::collections::HashMap<&str, &str> = names
        .iter()
        .map(String::as_str)
        .zip(checkpoint_names.iter().map(String::as_str))
        .collect();
    let experts = cfg.experts();
    // A raw packed upload copies the companions whatever the weight's dtype,
    // and the shape check reads companions of `U32` weights only.
    for spec in cfg.weight_specs() {
        if let Some((name, QuantPart::Packed)) = spec.quant_raw_part()
            && let Some((dtype, _)) = shards.header_or_restack(resolved[name], experts)?
            && dtype != Dtype::U32
        {
            return Err(format!("quant part {name} dtype {dtype:?}, expected U32"));
        }
    }
    // Recheck the mapped shards against the per-projection ABI chosen at
    // probe time, even if the checkpoint has since been replaced.
    let mut packed_experts = std::collections::HashMap::new();
    if let RuntimeConfig::Dense(config) = cfg
        && config.packed_expert_bank()
    {
        for layer in 0..config.n_layers {
            for (slot, name) in crate::weights::moe_projection_names(config, layer) {
                if let Some(spec) = config.packed_expert_spec(layer, slot) {
                    packed_experts.insert(name, spec);
                }
            }
        }
    }
    crate::checkpoint_shapes::check_weight_shapes(
        &cfg.graph_weight_shapes()?,
        cfg.quantization().as_ref(),
        cfg.moe(),
        &packed_experts,
        &resolved,
        &|name| {
            Ok(shards
                .header_or_restack(name, experts)?
                .map(|(dtype, shape)| (format!("{dtype:?}"), shape)))
        },
    )
}

/// Load the weights bf16 -> f32 in the emitter's arg order, returning the owned
/// f32 buffers (kept alive until the shim copies them) plus the flat (ptr, rank,
/// dims) arrays the C ABI takes. `cfg` fixes the layer count and weight order.
///
/// Single-file and sharded checkpoints both load: the architecture-aware
/// resolvers map each weight to its containing shard, then each shard is mmap'd
/// exactly once and its owned buffers are placed back into the emitter's arg
/// order regardless of how the checkpoint was split.
/// Stream-load weights shard by shard and tensor by tensor, invoking `sink`
/// for each weight slot `i` so the host `WeightBuf` is freed immediately after
/// the device buffer view is allocated. Grouping indices within a shard by
/// canonical tensor name also ensures fused tensors (`qkv_proj`, `gate_up_proj`,
/// `att_proj`, `ff_proj`) are dequantized once per layer instead of once per
/// slice.
///
/// `projection_layout` is the layout the emitted graphs declare (issue #2859):
/// with [`ProjectionLayout::InOut`] each `Proj` / `Rows` weight is transposed
/// once here, from the checkpoint's `[out, in]` to `[in, out]`, so no decode
/// step pays for it; [`ProjectionLayout::OutIn`] uploads the checkpoint layout
/// unchanged.
fn upload_weights_with_sink<F>(
    model_dir: &Path,
    cfg: &RuntimeConfig,
    resident_f16: bool,
    projection_layout: ProjectionLayout,
    mut sink: F,
) -> Result<(), String>
where
    F: FnMut(usize, WeightBuf, c_int, c_int, [i64; 4]) -> Result<(), String>,
{
    let upload_started = std::time::Instant::now();
    let mut stats = WeightUploadStats::default();
    // One device upload: time the shim copy and account the bytes that crossed.
    // The counters live on the stack here, so a macro (not a closure) keeps
    // `stats` usable between the calls.
    macro_rules! emit_weight {
        ($i:expr, $buf:expr, $dtype:expr, $rank:expr, $dims:expr) => {{
            let buf = $buf;
            let bytes = buf.byte_len();
            let started = std::time::Instant::now();
            let result = sink($i, buf, $dtype, $rank, $dims);
            stats.upload_micros += started.elapsed().as_micros();
            if result.is_ok() {
                stats.tensors += 1;
                stats.uploaded_bytes += bytes;
            }
            result
        }};
    }
    let specs = cfg.weight_specs();
    let names: Vec<String> = specs.iter().map(|s| s.tensor_name().to_string()).collect();
    // Resolve every graph weight to its checkpoint name first, then read each
    // tensor and its quantization companions by name from whichever shard
    // stores it (#4191): companions are not always in their weight's shard.
    let (shard_paths, family_names) = language_shard_paths(model_dir, cfg, &names)?;
    let shard_maps = crate::checkpoint_shards::map_shards(&shard_paths)?;
    let shards = crate::checkpoint_shards::Shards::new(&shard_paths, &shard_maps)?;
    let experts = cfg.experts();
    let checkpoint_names = resolve_checkpoint_names(cfg, &shards, &names, family_names)?;
    // Headers only: a tensor whose shape disagrees with the config is refused
    // before any tensor is restacked, widened or uploaded (#4272).
    check_checkpoint_shapes(cfg, &shards, &names, &checkpoint_names)?;

    // Group weight indices by checkpoint tensor so a fused tensor (`qkv_proj`,
    // `gate_up_proj`, `att_proj`, `ff_proj`) is dequantized once per layer
    // instead of once per slice, visiting tensors shard by shard. The results
    // are placed by index, preserving the emitter's arg order.
    let mut by_tensor: std::collections::BTreeMap<(Option<&Path>, &str), Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, checkpoint_name) in checkpoint_names.iter().enumerate() {
        by_tensor
            .entry((shards.shard_of(checkpoint_name), checkpoint_name.as_str()))
            .or_default()
            .push(i);
    }
    {
        for ((_, checkpoint_name), tensor_idxs) in by_tensor {
            let name = names[tensor_idxs[0]].as_str();
            let checkpoint_name = checkpoint_name.to_string();
            let t = shards
                .tensor_or_restack(&checkpoint_name, experts)
                .map_err(|error| {
                    format!("resolved weight {checkpoint_name} (canonical {name}): {error}")
                })?;

            let needs_widened = tensor_idxs
                .iter()
                .any(|&i| specs[i].quant_raw_part().is_none());
            let widen_started = std::time::Instant::now();
            let widened: Option<(Vec<f32>, Vec<usize>)> = if needs_widened {
                // Widen the whole tensor to row-major `[out, in]` (or `[out]`) f32 (the
                // graph's dtype): an MLX affine `U32`-packed weight is dequantized (the
                // layernorms / biases are not quantized and take the widen path).
                Some(if t.dtype() == Dtype::U32 {
                    // Each packed tensor resolves to its own spec from its
                    // header through the shared plan (issue #4193), with the
                    // tensor and its companions read by name from any shard
                    // (or restacked from per-expert tensors, #4191).
                    quant_load::dequantize_packed(
                        cfg,
                        &shards,
                        experts,
                        name,
                        &checkpoint_name,
                        &t,
                    )?
                } else {
                    let d = match t.dtype() {
                        Dtype::BF16 => bf16_to_f32(t.data()),
                        Dtype::F16 => f16_to_f32(t.data()),
                        Dtype::F32 => f32_le_to_f32(t.data()),
                        other => {
                            return Err(format!(
                                "weight {name} dtype {other:?}, expected BF16/F16/F32 or \
                                 MLX-quantized U32"
                            ));
                        }
                    };
                    let shape = t.shape();
                    if shape.len() > 4 {
                        return Err(format!("weight {name} rank {} > 4", shape.len()));
                    }
                    (d, shape.to_vec())
                })
            } else {
                None
            };
            stats.widen_micros += widen_started.elapsed().as_micros();

            let mut remaining = tensor_idxs.len();
            let mut owned_widened = widened;
            for i in tensor_idxs {
                remaining -= 1;
                if let Some((_, part)) = specs[i].quant_raw_part() {
                    // A row band of a fused projection (issue #4200) uploads
                    // rows `[start, end)` of the part.
                    let band = match &specs[i] {
                        WeightSpec::QuantRawRows { start, end, .. } => Some((*start, *end)),
                        _ => None,
                    };
                    let (code, expect) = match part {
                        QuantPart::Packed => (WDT_U32, Dtype::U32),
                        QuantPart::GlobalScale => (WDT_F32, Dtype::F32),
                        // issue #603: the dtype the emitter declared for this arg.
                        QuantPart::Scales | QuantPart::Biases => {
                            let dtype = cfg.quant_scale_dtype();
                            let expect = match dtype {
                                QuantScaleDtype::F16 => Dtype::F16,
                                QuantScaleDtype::Bf16 => Dtype::BF16,
                                QuantScaleDtype::F32 => Dtype::F32,
                                QuantScaleDtype::U8 => Dtype::U8,
                            };
                            (dtype.weight_dtype_code() as c_int, expect)
                        }
                    };
                    if t.dtype() != expect {
                        return Err(format!(
                            "quant part {name} dtype {:?}, expected {expect:?}",
                            t.dtype()
                        ));
                    }
                    // A projection's part is rank 2. A stacked MoE expert bank
                    // (issue #3585) is rank 3 `[E, out, cols]` and uploads as the
                    // same row-major bytes flattened to `[E, out * cols]`, the
                    // shape `take_moe_weights` declares (one expert per row).
                    let shape = match t.shape() {
                        // Header validation requires one f32 per expert
                        // (one for a shared matrix). Keep the gather axis.
                        _ if part == QuantPart::GlobalScale => [t.data().len() / 4, 1],
                        [rows, cols] => [*rows, *cols],
                        [experts, out, cols] if band.is_none() => [*experts, out * cols],
                        other => {
                            return Err(format!(
                                "quant part {name} is rank {} (expected 2, or 3 for an expert bank)",
                                other.len()
                            ));
                        }
                    };
                    let (bytes, shape) = match band {
                        None => (t.data().to_vec(), shape),
                        Some((start, end)) => {
                            let row_bytes = t
                                .data()
                                .len()
                                .checked_div(shape[0])
                                .ok_or_else(|| format!("quant part {name} has no rows"))?;
                            let band = (start < end && end <= shape[0])
                                .then(|| t.data().get(start * row_bytes..end * row_bytes))
                                .flatten()
                                .ok_or_else(|| {
                                    format!(
                                        "quant part {name}: rows {start}..{end} are outside its {} rows",
                                        shape[0]
                                    )
                                })?;
                            (band.to_vec(), [end - start, shape[1]])
                        }
                    };
                    let mut dims = [0i64; 4];
                    dims[0] = checked_ffi_i64(shape[0], &format!("weight {name} dim 0"))?;
                    dims[1] = checked_ffi_i64(shape[1], &format!("weight {name} dim 1"))?;
                    emit_weight!(i, WeightBuf::Raw(bytes), code, 2, dims)?;
                    continue;
                }

                let (data_ref, shape) = owned_widened
                    .as_ref()
                    .expect("widened tensor materialized for non-QuantRaw spec");
                let mut dims = [0i64; 4];
                match &specs[i] {
                    WeightSpec::Whole(_) => {
                        let shape = &whole_graph_shape(cfg.moe(), name, shape);
                        let rank = checked_ffi_int(shape.len(), &format!("weight {name} rank"))?;
                        for (k, &s) in shape.iter().enumerate() {
                            dims[k] = checked_ffi_i64(s, &format!("weight {name} dim {k}"))?;
                        }
                        let data = if remaining == 0 {
                            owned_widened.take().unwrap().0
                        } else {
                            data_ref.clone()
                        };
                        emit_weight!(i, WeightBuf::F32(data), WDT_F32, rank, dims)?;
                    }
                    WeightSpec::Proj(_) => {
                        if shape.len() != 2 {
                            return Err(format!(
                                "projection weight {name} is rank {} (expected 2)",
                                shape.len()
                            ));
                        }
                        let (out, in_) = (shape[0], shape[1]);
                        if specs[i].uploads_transposed(projection_layout) {
                            let transposed = transpose_projection(data_ref, out, in_);
                            if remaining == 0 {
                                drop(owned_widened.take());
                            }
                            dims[0] = checked_ffi_i64(in_, &format!("weight {name} in axis"))?;
                            dims[1] = checked_ffi_i64(out, &format!("weight {name} out axis"))?;
                            if resident_f16 {
                                let pack_started = std::time::Instant::now();
                                let packed = pack_f16(&transposed);
                                stats.pack_micros += pack_started.elapsed().as_micros();
                                emit_weight!(i, WeightBuf::F16(packed), WDT_F16, 2, dims)?;
                            } else {
                                emit_weight!(i, WeightBuf::F32(transposed), WDT_F32, 2, dims)?;
                            }
                        } else {
                            dims[0] = checked_ffi_i64(out, &format!("weight {name} dim 0"))?;
                            dims[1] = checked_ffi_i64(in_, &format!("weight {name} dim 1"))?;
                            if resident_f16 {
                                let pack_started = std::time::Instant::now();
                                let packed = pack_f16(data_ref);
                                stats.pack_micros += pack_started.elapsed().as_micros();
                                if remaining == 0 {
                                    drop(owned_widened.take());
                                }
                                emit_weight!(i, WeightBuf::F16(packed), WDT_F16, 2, dims)?;
                            } else {
                                let data = if remaining == 0 {
                                    owned_widened.take().unwrap().0
                                } else {
                                    data_ref.clone()
                                };
                                emit_weight!(i, WeightBuf::F32(data), WDT_F32, 2, dims)?;
                            }
                        }
                    }
                    WeightSpec::Rows { start, end, .. } => {
                        if shape.len() != 2 {
                            return Err(format!(
                                "row-slice weight {name} is rank {} (expected 2)",
                                shape.len()
                            ));
                        }
                        let sliced = slice_rows(data_ref, shape[0], *start, *end)
                            .map_err(|e| format!("row-slice {name}: {e}"))?;
                        // Same layout rule as `Proj` (issue #2859).
                        let rows = *end - *start;
                        let in_ = shape[1];
                        let (data, (r, c)) = match projection_layout {
                            ProjectionLayout::OutIn => (sliced, (rows, in_)),
                            ProjectionLayout::InOut => {
                                (transpose_projection(&sliced, rows, in_), (in_, rows))
                            }
                        };
                        dims[0] = checked_ffi_i64(r, &format!("weight {name} sliced dim 0"))?;
                        dims[1] = checked_ffi_i64(c, &format!("weight {name} sliced dim 1"))?;
                        if remaining == 0 {
                            drop(owned_widened.take());
                        }
                        if resident_f16 {
                            let pack_started = std::time::Instant::now();
                            let packed = pack_f16(&data);
                            stats.pack_micros += pack_started.elapsed().as_micros();
                            emit_weight!(i, WeightBuf::F16(packed), WDT_F16, 2, dims)?;
                        } else {
                            emit_weight!(i, WeightBuf::F32(data), WDT_F32, 2, dims)?;
                        }
                    }
                    WeightSpec::ExpertRows { start, end, .. } => {
                        // A fused expert bank's row band (issue #4196): f32
                        // `[E, end - start, in]`, uploaded as stored like `Whole`.
                        // The band must be the gate or the up half the shared
                        // split rule gives for this checkpoint shape.
                        let split = mlxcel_model_spec::fused_gate_up::split_fused_gate_up(shape)
                            .map_err(|e| format!("weight {name}: {e}"))?;
                        if ![&split.gate, &split.up].contains(&&(*start..*end)) {
                            return Err(format!(
                                "weight {name} has shape {shape:?}, whose gate/up halves are \
                                 {:?} / {:?}; the config expects rows {start}..{end}",
                                split.gate, split.up
                            ));
                        }
                        let sliced =
                            crate::weights::slice_expert_rows(data_ref, shape, *start, *end)
                                .map_err(|e| format!("expert row slice {name}: {e}"))?;
                        dims[0] = checked_ffi_i64(shape[0], &format!("weight {name} experts"))?;
                        dims[1] = checked_ffi_i64(*end - *start, &format!("weight {name} rows"))?;
                        dims[2] = checked_ffi_i64(shape[2], &format!("weight {name} cols"))?;
                        if remaining == 0 {
                            drop(owned_widened.take());
                        }
                        emit_weight!(i, WeightBuf::F32(sliced), WDT_F32, 3, dims)?;
                    }
                    WeightSpec::Elements { start, end, .. } => {
                        if shape.len() != 1 {
                            return Err(format!(
                                "element-slice weight {name} is rank {} (expected 1)",
                                shape.len()
                            ));
                        }
                        let sliced = data_ref.get(*start..*end).ok_or_else(|| {
                            format!(
                                "element-slice {name}: range [{start},{end}) is outside length {}",
                                shape[0]
                            )
                        })?;
                        let length = end.checked_sub(*start).ok_or_else(|| {
                            format!("element-slice {name}: start {start} exceeds end {end}")
                        })?;
                        dims[0] =
                            checked_ffi_i64(length, &format!("weight {name} sliced elements"))?;
                        let buf = WeightBuf::F32(sliced.to_vec());
                        if remaining == 0 {
                            drop(owned_widened.take());
                        }
                        emit_weight!(i, buf, WDT_F32, 1, dims)?;
                    }
                    WeightSpec::StoredRows { start, end, .. } => {
                        if shape.len() != 2 {
                            return Err(format!(
                                "row-band weight {name} is rank {} (expected 2)",
                                shape.len()
                            ));
                        }
                        let sliced = slice_rows(data_ref, shape[0], *start, *end)
                            .map_err(|e| format!("row band {name}: {e}"))?;
                        dims[0] = checked_ffi_i64(*end - *start, &format!("weight {name} rows"))?;
                        dims[1] = checked_ffi_i64(shape[1], &format!("weight {name} cols"))?;
                        if remaining == 0 {
                            drop(owned_widened.take());
                        }
                        emit_weight!(i, WeightBuf::F32(sliced), WDT_F32, 2, dims)?;
                    }
                    WeightSpec::QuantRaw { .. } | WeightSpec::QuantRawRows { .. } => {
                        unreachable!("QuantRaw is handled by the early-continue above")
                    }
                }
            }
        }
    }
    report_load_timing_detail(
        "language-weight-upload-parts",
        upload_started,
        Some(&stats.detail()),
    );
    Ok(())
}

#[cfg(test)]
#[path = "iree_checkpoint_tests.rs"]
mod checkpoint_layout_tests;

/// One host weight read by [`load_host_weights`].
pub(crate) enum HostWeight {
    F32(Vec<f32>),
    /// IEEE half bits (an f16-resident projection).
    F16(Vec<u16>),
}

/// Read every graph weight of `cfg` from `model_dir` in the emitter's argument
/// order, with their graph shapes, through the same loader the runtime uploads
/// from: the config's projection layout, and f16 projections when
/// `resident_f16` (the runtime's rule for an f16 graph). The SSM model check
/// (issue #3338) feeds these to the auxiliary module. All of them stay in host
/// memory at once, so a config whose weights exceed it as f32 is refused first.
pub(crate) fn load_host_weights(
    model_dir: &Path,
    cfg: &Config,
    resident_f16: bool,
) -> Result<Vec<(HostWeight, Vec<usize>)>, String> {
    load_host_weights_with_host(
        model_dir,
        cfg,
        resident_f16,
        packed_experts::host_total_memory_bytes(),
    )
}

/// [`load_host_weights`] with the host's physical memory passed in (`None` when
/// unknown, which keeps loading), so unit tests cover the refusal.
fn load_host_weights_with_host(
    model_dir: &Path,
    cfg: &Config,
    resident_f16: bool,
    host_bytes: Option<u128>,
) -> Result<Vec<(HostWeight, Vec<usize>)>, String> {
    let runtime = RuntimeConfig::Dense(Box::new(cfg.clone()));
    let shapes = runtime.graph_weight_shapes()?;
    // An `InOut` graph reads a tied embedding (the first weight) a second time,
    // as its transposed head.
    let tied_head = cfg.tie_word_embeddings && cfg.projection_layout == ProjectionLayout::InOut;
    let head = &shapes[..usize::from(tied_head)];
    packed_experts::refuse_unfittable_f32_bank(
        &packed_experts::F32BankReason::ModelCheck,
        crate::checkpoint_shapes::f32_bytes(&shapes)
            .saturating_add(crate::checkpoint_shapes::f32_bytes(head)),
        host_bytes,
    )?;
    let mut slots: Vec<Option<(HostWeight, Vec<usize>)>> =
        (0..runtime.weight_specs().len()).map(|_| None).collect();
    upload_weights_with_sink(
        model_dir,
        &runtime,
        resident_f16,
        cfg.projection_layout,
        |index, buf, _dtype, rank, dims| {
            let weight = match buf {
                WeightBuf::F32(values) => HostWeight::F32(values),
                WeightBuf::F16(bits) => HostWeight::F16(bits),
                WeightBuf::Raw(_) => {
                    return Err(format!("weight {index} is a raw (packed) buffer"));
                }
            };
            let rank = usize::try_from(rank).map_err(|_| format!("weight {index} rank"))?;
            let shape = dims[..rank]
                .iter()
                .map(|&dim| usize::try_from(dim).map_err(|_| format!("weight {index} dim")))
                .collect::<Result<Vec<_>, _>>()?;
            let slot = slots
                .get_mut(index)
                .ok_or_else(|| format!("weight index {index} out of range"))?;
            *slot = Some((weight, shape));
            Ok(())
        },
    )?;
    slots
        .into_iter()
        .enumerate()
        .map(|(index, slot)| slot.ok_or_else(|| format!("weight {index} was never loaded")))
        .collect()
}

fn path_cstring(p: &Path) -> Result<CString, String> {
    CString::new(p.as_os_str().as_bytes())
        .map_err(|_| format!("path has an interior nul byte: {}", p.display()))
}

/// Refuse a payload whose attention bias the chunked embeddings prefill cannot
/// honour, before any device call. A one-pass entry takes every valid bias.
fn refuse_unchunkable_bias(
    prepared: &PreparedIreePrefill,
    chunk: Option<usize>,
) -> Result<(), String> {
    match chunk {
        // A causal bias masks every later key already.
        Some(chunk) if !prepared.causal => refuse_attention_past_chunk(
            &prepared.attention_bias,
            prepared.context_capacity,
            prepared.effective_len,
            chunk,
        ),
        _ => Ok(()),
    }
}

fn prepared_descriptors(
    prepared: &PreparedIreePrefill,
) -> Result<(XlaTensorDesc, XlaTensorDesc, XlaTensorDesc), String> {
    let embeddings = XlaTensorDesc::f32(
        &prepared.embeddings,
        &[prepared.context_capacity, prepared.hidden_size],
    )?;
    let positions = match prepared.positions.mode() {
        PreparedPositionMode::OneD => {
            XlaTensorDesc::i32(prepared.positions.values(), &[prepared.context_capacity])?
        }
        PreparedPositionMode::Mrope3D => {
            XlaTensorDesc::i32(prepared.positions.values(), &[3, prepared.context_capacity])?
        }
    };
    let attention_bias = XlaTensorDesc::f32(
        &prepared.attention_bias,
        &[prepared.context_capacity, prepared.context_capacity],
    )?;
    Ok((embeddings, positions, attention_bias))
}

fn dense_ple_descriptor(dense_ple: &Gemma3nDensePle) -> Result<XlaTensorDesc, String> {
    XlaTensorDesc::f32(dense_ple.as_slice(), &dense_ple.shape())
}

fn deepstack_descriptors(
    deepstack: &PreparedDeepStack,
) -> Result<(XlaTensorDesc, XlaTensorDesc, XlaTensorDesc), String> {
    Ok((
        XlaTensorDesc::i32(&deepstack.visual_positions, &[deepstack.max_visual_count])?,
        XlaTensorDesc::f32(
            &deepstack.layer_features,
            &[
                deepstack.max_layer_count,
                deepstack.max_visual_count,
                deepstack.hidden_size,
            ],
        )?,
        XlaTensorDesc::i32(&deepstack.layer_indices, &[deepstack.max_layer_count])?,
    ))
}

/// Create a context that shares `base`'s uploaded weights, differing only in the
/// compiled bundle and the capacity baked into it.
///
/// Weights dominate device memory (a 4B model widened to f32 is roughly 16 GB,
/// against about 0.3 GB for a bucket's own KV cache at capacity 256), so a
/// bucket that re-uploaded them would cost more than every bucket's KV
/// combined. The C side shares them by retaining each buffer view, so the
/// returned context is freed exactly like any other and imposes no ordering
/// against the base.
///
/// # Safety
///
/// `base` must be a live context produced by `create_ctx`, valid for the
/// duration of this call.
fn create_bucket_ctx(
    base: *const XlaCtx,
    bundle: &CompiledBundle,
    context_capacity: usize,
) -> Result<*mut XlaCtx, String> {
    let c_pre = path_cstring(&bundle.prefill_vmfb)?;
    let c_pre_embeddings = bundle
        .prefill_embeddings_vmfb
        .as_deref()
        .map(path_cstring)
        .transpose()?;
    let c_pre_embeddings_deepstack = bundle
        .prefill_embeddings_deepstack_vmfb
        .as_deref()
        .map(path_cstring)
        .transpose()?;
    let c_dec = path_cstring(&bundle.decode_vmfb)?;
    let capacity = checked_ffi_int(context_capacity, "context_capacity")?;
    let bucket_started = std::time::Instant::now();
    // Safety: every pointer is a live CString owned above for the duration of
    // the call, `base` is a live context by this function's contract, and the
    // shim treats a null deepstack or diagnostics path as "this bundle has
    // none" rather than dereferencing it.
    let ctx = unsafe {
        xla_llama_create_bucket(
            base,
            c_pre.as_ptr(),
            c_pre_embeddings
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            c_pre_embeddings_deepstack
                .as_ref()
                .map_or(std::ptr::null(), |p| p.as_ptr()),
            c_dec.as_ptr(),
            std::ptr::null(),
            capacity,
        )
    };
    if ctx.is_null() {
        return Err(format!(
            "failed to create an OpenXLA capacity bucket at {context_capacity} tokens"
        ));
    }
    // issue #2961: a bucket shares the base's resident weights, so it must
    // report no upload at all. The line makes a re-upload regression visible in
    // the same measurement that caught the load cost.
    report_load_timing_detail(
        "language-weight-upload-parts",
        bucket_started,
        Some("tensors=0 uploaded_bytes=0 dequantize_ms=0 pack_ms=0 copy_ms=0"),
    );
    install_prefill_chunks(ctx, bundle)
}

/// Give a context it has just created the bundle's chunk layout, or free it.
fn install_prefill_chunks(
    ctx: *mut XlaCtx,
    bundle: &CompiledBundle,
) -> Result<*mut XlaCtx, String> {
    match bundle.prefill_chunks.install(ctx) {
        Ok(()) => Ok(ctx),
        Err(error) => {
            // Safety: the caller created `ctx` and has not shared it.
            unsafe { xla_llama_free(ctx) };
            Err(error)
        }
    }
}

/// Load the weights and create the C execution context for a (prefill, decode)
/// vmfb pair on `device`. Shared by the single-sequence ([`IreeLlama`]) and ragged
/// ([`IreeRaggedLlama`]) engines, which differ only in which decode vmfb they pass.
fn create_ctx(
    model_dir: &Path,
    cfg: &RuntimeConfig,
    device: &str,
    bundle: &CompiledBundle,
    pool_bytes: u64,
) -> Result<*mut XlaCtx, String> {
    create_ctx_with_diagnostics(model_dir, cfg, device, bundle, None, pool_bytes)
}

fn create_ctx_with_diagnostics(
    model_dir: &Path,
    cfg: &RuntimeConfig,
    device: &str,
    bundle: &CompiledBundle,
    prefill_diagnostics_vmfb: Option<&Path>,
    pool_bytes: u64,
) -> Result<*mut XlaCtx, String> {
    let load_started = std::time::Instant::now();
    // issue #572: the f16 GPU path uploads the projection weights f16-resident to
    // match the emitter's f16 args. Uses the same effective_precision(device, cfg)
    // the graph emit uses, so the uploaded buffer dtype always lines up with the emitted arg.
    let resident_f16 =
        effective_precision(device, cfg)? == Precision::F16 && cfg.supports_f16_resident();
    let ffi = runtime_ffi_dimensions(cfg, cfg.weight_specs().len())?;
    let c_dev = CString::new(device).map_err(|_| "device has interior nul".to_string())?;
    let local_task_workers = crate::local_task::local_task_workers_for(device)?;
    let c_pre = path_cstring(&bundle.prefill_vmfb)?;
    let c_pre_embeddings = bundle
        .prefill_embeddings_vmfb
        .as_deref()
        .map(path_cstring)
        .transpose()?;
    let c_pre_embeddings_deepstack = bundle
        .prefill_embeddings_deepstack_vmfb
        .as_deref()
        .map(path_cstring)
        .transpose()?;
    let c_dec = path_cstring(&bundle.decode_vmfb)?;
    let c_diagnostics = prefill_diagnostics_vmfb.map(path_cstring).transpose()?;
    let deepstack_target_layers = cfg
        .deepstack()
        .map(|schema| {
            schema
                .target_layer_indices
                .iter()
                .map(|&layer| checked_ffi_int(layer, "deepstack target layer"))
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?
        .unwrap_or_default();
    // Safety: pointers are valid for the duration of the call; passing null
    // weight pointers allocates the empty weight slot table so each tensor can
    // be uploaded and freed incrementally via `xla_llama_upload_weight`.
    // issue #2961: split what was one opaque span. `xla_llama_create` builds the
    // instance, opens the device, creates the session and loads the vmfb
    // modules; the loop below is host prep plus device copies. Only the latter
    // changes with the weight dtype, so the two must be reported apart.
    let create_started = std::time::Instant::now();
    let ctx = unsafe {
        xla_llama_create(
            c_dev.as_ptr(),
            c_pre.as_ptr(),
            c_pre_embeddings
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            c_pre_embeddings_deepstack
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            c_dec.as_ptr(),
            c_diagnostics
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            bundle.compatibility_fingerprint,
            ffi.n_weights,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            ffi.context_capacity,
            ffi.hidden,
            cfg.position_mode().ffi_code(),
            cfg.prefill_embeddings_kind(),
            ffi.dense_ple_layers,
            ffi.dense_ple_hidden,
            ffi.model_layers,
            ffi.deepstack_layers,
            ffi.deepstack_visual,
            if deepstack_target_layers.is_empty() {
                std::ptr::null()
            } else {
                deepstack_target_layers.as_ptr()
            },
            i32::from(cfg.has_adapter_modes()),
            local_task_workers,
            ffi.state.has_kv,
            ffi.state.n_state,
            ffi.state.ranks_ptr(),
            ffi.state.dims_ptr(),
            ffi.state.elems_ptr(),
            pool_bytes,
        )
    };
    if ctx.is_null() {
        if device == "hip" {
            let target =
                std::env::var("MLXCEL_XLA_ROCM_TARGET").unwrap_or_else(|_| "<unset>".to_string());
            return Err(format!(
                "[runtime-init / module-load] xla_llama_create failed on device=\"hip\" \
                 (MLXCEL_XLA_ROCM_TARGET={target}): see the IREE status on stderr above. \
                 Verify that (1) mlxcel was built with IREE_ROCM_HOME (`make iree-rocm`), \
                 (2) libamdhip64.so is reachable and /dev/kfd + /dev/dri/renderD* are \
                 accessible, (3) HIP_VISIBLE_DEVICES selects a valid GPU, and \
                 (4) MLXCEL_XLA_ROCM_TARGET matches the host GPU ASIC (`rocminfo | grep -E 'Name:\\s+gfx'`)."
            ));
        }
        return Err(format!(
            "[runtime-init / module-load] xla_llama_create failed on device={device:?} \
             (IREE runtime; see stderr for the annotated status)"
        ));
    }
    let ctx = install_prefill_chunks(ctx, bundle)?;
    report_load_timing("language-module-load", create_started);
    let upload_started = std::time::Instant::now();
    if let Err(error) = upload_weights_with_sink(
        model_dir,
        cfg,
        resident_f16,
        cfg.projection_layout(),
        |i, buf, dtype, rank, dims| {
            let index = checked_ffi_int(i, "weight index")?;
            let rc = unsafe {
                xla_llama_upload_weight(
                    ctx,
                    index,
                    buf.as_u8_ptr() as *const c_void,
                    dtype,
                    rank,
                    dims.as_ptr(),
                )
            };
            drop(buf);
            if rc != 0 {
                return Err(format!(
                    "[weight-upload] failed to allocate/upload weight {i} on device={device:?}"
                ));
            }
            Ok(())
        },
    ) {
        unsafe { xla_llama_free(ctx) };
        return Err(error);
    }
    report_load_timing("language-weight-upload", upload_started);
    report_load_timing("language-vmfb-and-device-upload", load_started);
    Ok(ctx)
}

/// Owns the IREE execution context: one session with the prefill + decode
/// modules, the resident weights, and the threaded KV cache. Not `Send`/`Sync`
/// (the raw context is single-threaded), matching the single-sequence session.
pub struct IreeLlama {
    ctx: *mut XlaCtx,
    compatibility_fingerprint: u64,
    context_capacity: usize,
    hidden_size: usize,
    has_adapter_modes: bool,
    adapter_mode: i32,
    dense_ple_shape: Option<[usize; 3]>,
    position_mode: PreparedPositionMode,
    decode_position: DecodePositionState,
    deepstack_schema: Option<DeepStackConfig>,
    /// Rows per embeddings prefill call, `None` for one pass (issue #4417).
    embeddings_chunk: Option<usize>,
    /// Whether the model threads recurrent state (issue #3339). An empty
    /// prompt prefix then resets the state instead of running a
    /// `real_len = 0` prefill, which the shim refuses for such a model.
    has_state: bool,
}

impl IreeLlama {
    /// Prepare execution for a model directory on a HAL `device`
    /// (`"local-task"` for CPU). Compiles the bundled graphs, uploads the
    /// weights resident, and readies the prefill / decode calls.
    pub fn load(model_dir: &Path, device: &str, context_capacity: usize) -> Result<Self, String> {
        let load_started = std::time::Instant::now();
        // The single-sequence graphs contract one row, where IREE materializes a
        // separate weight transpose for the checkpoint layout; the pre-transposed
        // layout removes it (issue #2859). The batching engine keeps `OutIn`
        // because its ragged decode lowers that layout to one fast matmul.
        let mut cfg = RuntimeConfig::from_json(model_dir, device, 1, context_capacity)?
            .with_projection_layout(ProjectionLayout::InOut);
        // issue #2889: run the decode projections from the checkpoint's packed
        // 4-bit weights through the native GEMV. On hip the HSACO is compiled
        // for the active gfx target at load; on cuda the PTX was compiled with
        // the crate (issue #2905). Any failure falls back to the f16 path
        // rather than failing the model.
        let mut native_module: Option<(String, String)> = None;
        if crate::native_qmv::requested() && matches!(device, "hip" | "cuda") {
            // The kernel is MLX affine 4-bit with a group of 64; any other
            // packing (8-bit, another group size) keeps the f16 path rather than
            // computing the wrong dequant.
            if !native_quant_supported(&cfg) {
                eprintln!(
                    "mlxcel: MLXCEL_XLA_QUANT=native needs a 4-bit group-64 checkpoint; \
                     using the f16 weight path"
                );
            } else {
                let module = if device == "cuda" {
                    crate::native_qmv::cuda_ptx().map(crate::native_qmv::cuda_module_parts)
                } else {
                    let arch = rocm_arch()?;
                    crate::native_qmv::hsaco(&arch)
                        .map(|bytes| crate::native_qmv::module_parts(&bytes, &arch))
                };
                match module {
                    Ok(module) => {
                        cfg.set_packed_args(true);
                        // issue #2891: the head joins the native path only when
                        // the checkpoint stores it 4-bit; the dtype decides, not
                        // config.json.
                        match native_head_supported(model_dir, &cfg) {
                            Ok(true) => cfg.set_native_head(true),
                            Ok(false) => eprintln!(
                                "mlxcel: the LM head is not 4-bit packed; keeping the f16 head path"
                            ),
                            Err(error) => eprintln!(
                                "mlxcel: could not inspect the LM head packing ({error}); \
                                 keeping the f16 head path"
                            ),
                        }
                        // issue #603: the native kernels read f16 scales/biases,
                        // so a bf16 (or mixed) checkpoint keeps the f16 path.
                        match native_scale_dtype_check(model_dir, &cfg) {
                            Ok(()) => native_module = Some(module),
                            Err(error) => {
                                eprintln!("mlxcel: {error}; falling back to the f16 weight path");
                                cfg.set_packed_args(false);
                                cfg.set_native_head(false);
                            }
                        }
                    }
                    Err(error) => {
                        eprintln!(
                            "mlxcel: native 4-bit decode projections unavailable ({error}); \
                             falling back to the f16 weight path"
                        );
                    }
                }
            }
        } else if quant_in_graph() {
            cfg.set_packed_args(true);
            // issue #603: declare and upload the checkpoint's own f16, bf16 or
            // f32 affine metadata; a checkpoint the packed path cannot serve (mixed
            // or another dtype) dequantizes at load instead.
            match packed_experts::packed_parts_scale_dtype(model_dir, &cfg) {
                Ok(dtype) => cfg.set_quant_scale_dtype(dtype),
                Err(error) => {
                    eprintln!(
                        "mlxcel: MLXCEL_XLA_QUANT=packed cannot keep this checkpoint packed \
                         ({error}); dequantizing at load instead"
                    );
                    cfg.set_packed_args(false);
                }
            }
        }
        resolve_packed_parts(model_dir, &mut cfg, device)?;
        report_load_timing("language-config", load_started);
        runtime_ffi_dimensions(&cfg, cfg.weight_specs().len())?;
        let gemma3_vlm_contract = gemma3_vlm_compatibility(model_dir, &cfg)?;
        let compile_started = std::time::Instant::now();
        let bundle = compile_vmfbs(
            device,
            &cfg,
            gemma3_vlm_contract.as_ref(),
            native_module
                .as_ref()
                .map(|(alias, source)| (alias.as_str(), source.as_str())),
        )?;
        report_load_timing("language-emit-and-compile", compile_started);
        let context_started = std::time::Instant::now();
        let pool_bytes = pool_bytes(&cfg, 1, &[context_capacity]);
        let ctx = create_ctx(model_dir, &cfg, device, &bundle, pool_bytes)?;
        report_load_timing("language-context", context_started);
        report_load_timing("language-total", load_started);
        Ok(Self {
            ctx,
            compatibility_fingerprint: bundle.compatibility_fingerprint,
            context_capacity: cfg.context_capacity(),
            hidden_size: cfg.hidden(),
            has_adapter_modes: cfg.has_adapter_modes(),
            adapter_mode: 0,
            dense_ple_shape: cfg.dense_ple_shape(),
            position_mode: cfg.position_mode(),
            decode_position: DecodePositionState::new(cfg.context_capacity()),
            deepstack_schema: cfg.deepstack().cloned(),
            embeddings_chunk: bundle.prefill_chunks.embeddings,
            has_state: cfg.has_recurrent_state(),
        })
    }

    /// Static sequence capacity compiled into the paired graphs and KV buffers.
    #[must_use]
    pub fn context_capacity(&self) -> usize {
        self.context_capacity
    }

    /// Verified identity of the complete #876 language execution bundle.
    #[must_use]
    pub fn compatibility_fingerprint(&self) -> u64 {
        self.compatibility_fingerprint
    }

    /// Seed the KV cache with `token_ids` (length <= the configured capacity) via the
    /// bucketed prefill graph. The returned token (the graph's argmax at
    /// `real_len-1`) is unused by the seed-then-decode drive loop.
    pub fn prefill_seed(&mut self, token_ids: &[i32]) -> Result<(), String> {
        self.prefill_padded(token_ids).map(|_| ())
    }

    /// Give the pool memory a finished request left behind back to the driver
    /// (issue #4469).
    pub(crate) fn release_unused_memory(&mut self) {
        // Safety: `self.ctx` remains valid for the lifetime of this engine.
        unsafe { xla_llama_trim_pool(self.ctx) };
    }

    /// Forget the previous request's recurrent state before a new request
    /// runs (issue #3339). Every prefill entry calls it first, so a request
    /// refused before it reaches the shim (an oversized prompt, an invalid
    /// prepared payload) leaves no state for a decode to continue: the decode
    /// refuses until a prefill or a state reset succeeds. A no-op for a model
    /// without recurrent state, whose KV handling is unchanged.
    pub(crate) fn invalidate_sequence_state(&mut self) {
        if self.has_state {
            // Safety: ctx is a live context; the call only releases the
            // shim's own state references.
            unsafe { xla_llama_state_drop(self.ctx) };
        }
    }

    /// Run the bucketed prefill over the FULL prompt and return its first token
    /// (the argmax at `prompt.len() - 1`). Unlike [`prefill_seed`], which seeds
    /// the KV and discards the token for the seed-then-decode loop, this returns
    /// the token, matching the batched engine's slot-seed convention
    /// ([`IreeRaggedLlama::prefill_slot`]); so a single-seq stream captured with
    /// `prefill_first` + [`decode`](Self::decode) is the right reference for it.
    ///
    /// [`prefill_seed`]: Self::prefill_seed
    pub fn prefill_first(&mut self, prompt: &[i32]) -> Result<i32, String> {
        self.invalidate_sequence_state();
        if prompt.is_empty() {
            return Err("prefill_first requires a non-empty prompt".to_string());
        }
        self.prefill_padded(prompt)
    }

    /// Validate an owned embeddings payload, seed the resident KV through the
    /// dedicated embeddings module, and return the first sampled token.
    pub fn prefill_prepared_first(&mut self, prepared: &PreparedPrefill) -> Result<i32, String> {
        self.invalidate_sequence_state();
        if self.dense_ple_shape.is_some() {
            return Err(
                "Gemma3n requires the distinct embeddings-plus-dense-PLE prefill entry".to_string(),
            );
        }
        let prepared = PreparedIreePrefill::prepare_for_mode(
            prepared,
            self.hidden_size,
            self.context_capacity,
            self.position_mode,
        )
        .map_err(|error| error.to_string())?;
        let rope_delta = prepared.positions.rope_delta();
        refuse_unchunkable_bias(&prepared, self.embeddings_chunk)?;
        let (embeddings, positions, attention_bias) = prepared_descriptors(&prepared)?;
        let real_len = i32::try_from(prepared.effective_len)
            .map_err(|_| "prepared effective length does not fit i32".to_string())?;
        if !self.has_adapter_modes && prepared.adapter_mode != 0 {
            return Err(
                "prepared adapter mode is incompatible with this runtime bundle".to_string(),
            );
        }
        let mut out = 0i32;
        // Safety: every descriptor references a validated owned vector that
        // outlives the call; the C shim repeats dtype/rank/shape/byte checks.
        let rc = unsafe {
            xla_llama_prefill_embeddings(
                self.ctx,
                prepared.adapter_mode,
                prepared.positions.mode().ffi_code(),
                &embeddings,
                &positions,
                &attention_bias,
                real_len,
                &mut out,
            )
        };
        let result = if rc == 0 {
            self.adapter_mode = prepared.adapter_mode;
            Ok(out)
        } else {
            Err(format!("xla_llama_prefill_embeddings failed (status {rc})"))
        };
        self.decode_position.complete_prefill(rope_delta, result)
    }

    /// Seed KV through the distinct sparse DeepStack embeddings entry.
    pub fn prefill_deepstack_prepared_first(
        &mut self,
        request: &DeepStackPreparedPrefill,
    ) -> Result<i32, String> {
        self.invalidate_sequence_state();
        let schema = self.deepstack_schema.as_ref().ok_or_else(|| {
            "DeepStack prefill was requested from a runtime bundle without that capability"
                .to_string()
        })?;
        let prepared = PreparedIreePrefill::prepare_for_mode(
            request.prepared(),
            self.hidden_size,
            self.context_capacity,
            self.position_mode,
        )
        .map_err(|error| error.to_string())?;
        let rope_delta = prepared.positions.rope_delta();
        let deepstack = PreparedDeepStack::prepare(request.deepstack(), schema, self.hidden_size)
            .map_err(|error| error.to_string())?;
        let (embeddings, positions, attention_bias) = prepared_descriptors(&prepared)?;
        let (visual_positions, layer_features, layer_indices) = deepstack_descriptors(&deepstack)?;
        let actual_layer_count =
            checked_ffi_int(deepstack.actual_layer_count, "DeepStack actual layer count")?;
        let actual_visual_count = checked_ffi_int(
            deepstack.actual_visual_count,
            "DeepStack actual visual count",
        )?;
        let real_len = checked_ffi_int(prepared.effective_len, "prepared effective length")?;
        let mut out = 0i32;
        // Safety: all descriptors reference validated owned buffers that outlive
        // the call. The C shim repeats descriptor, value, and bound checks.
        let rc = unsafe {
            xla_llama_prefill_embeddings_deepstack(
                self.ctx,
                0,
                prepared.positions.mode().ffi_code(),
                &embeddings,
                &positions,
                &attention_bias,
                &visual_positions,
                &layer_features,
                &layer_indices,
                actual_layer_count,
                actual_visual_count,
                real_len,
                &mut out,
            )
        };
        let result = if rc == 0 {
            self.adapter_mode = 0;
            Ok(out)
        } else {
            Err(format!(
                "xla_llama_prefill_embeddings_deepstack failed (status {rc})"
            ))
        };
        self.decode_position.complete_prefill(rope_delta, result)
    }

    /// Seed Gemma3n KV from post-scale merged embeddings plus a canonical dense
    /// projected PLE tensor.
    pub fn prefill_gemma3n_prepared_first(
        &mut self,
        request: &Gemma3nPreparedPrefill,
    ) -> Result<i32, String> {
        self.invalidate_sequence_state();
        let expected = self.dense_ple_shape.ok_or_else(|| {
            "dense Gemma3n PLE prefill was requested from a non-Gemma3n bundle".to_string()
        })?;
        let prepared = PreparedIreePrefill::prepare(
            request.prepared(),
            self.hidden_size,
            self.context_capacity,
        )
        .map_err(|error| error.to_string())?;
        if request.dense_ple().shape() != expected {
            return Err(format!(
                "Gemma3n dense PLE shape {:?} does not match runtime bundle {expected:?}",
                request.dense_ple().shape()
            ));
        }
        let (embeddings, positions, attention_bias) = prepared_descriptors(&prepared)?;
        let dense_ple = dense_ple_descriptor(request.dense_ple())?;
        let real_len = i32::try_from(prepared.effective_len)
            .map_err(|_| "prepared effective length does not fit i32".to_string())?;
        let mut out = 0i32;
        // Safety: all typed descriptors reference validated owned vectors that
        // outlive the call; the C shim repeats exact dtype/rank/shape/byte checks.
        let rc = unsafe {
            xla_llama_prefill_embeddings_ple(
                self.ctx,
                0,
                prepared.positions.mode().ffi_code(),
                &embeddings,
                &dense_ple,
                &positions,
                &attention_bias,
                real_len,
                &mut out,
            )
        };
        let result = if rc == 0 {
            self.adapter_mode = 0;
            Ok(out)
        } else {
            Err(format!(
                "xla_llama_prefill_embeddings_ple failed (status {rc})"
            ))
        };
        self.decode_position.complete_prefill(0, result)
    }

    /// Pad `prompt` into the configured static bucket, run the prefill, and return its
    /// first token. Accepts an empty prompt (the seed-then-decode loop prefills a
    /// zero-length prefix when the prompt is a single token).
    ///
    /// For a recurrent model an empty prefix runs no graph: the shim resets the
    /// state to zeros for the next decode to import, and the returned token is
    /// a placeholder the seed path discards (issue #3339).
    fn prefill_padded(&mut self, prompt: &[i32]) -> Result<i32, String> {
        self.invalidate_sequence_state();
        if prompt.len() > self.context_capacity {
            return Err(format!(
                "prompt prefix of {} exceeds context_capacity={}",
                prompt.len(),
                self.context_capacity
            ));
        }
        if self.has_state && prompt.is_empty() {
            // Safety: ctx is a live context; the call reads no caller memory.
            let rc = unsafe { xla_llama_state_reset(self.ctx) };
            let result = if rc == 0 {
                self.adapter_mode = 0;
                Ok(0)
            } else {
                Err(format!("xla_llama_state_reset failed (status {rc})"))
            };
            return self.decode_position.complete_prefill(0, result);
        }
        let mut tokens = vec![0i32; self.context_capacity];
        tokens[..prompt.len()].copy_from_slice(prompt);
        let capacity = checked_ffi_int(self.context_capacity, "context_capacity")?;
        let real_len = checked_ffi_int(prompt.len(), "prompt length")?;
        let positions = canonical_text_positions(self.position_mode, self.context_capacity)
            .map_err(|error| format!("cannot build text-only prefill positions: {error}"))?;
        let mut out = 0i32;
        // Safety: buffers outlive the call; the shim stores the returned KV.
        let rc = unsafe {
            xla_llama_prefill(
                self.ctx,
                0,
                tokens.as_ptr(),
                capacity,
                positions.as_ptr(),
                real_len,
                &mut out,
            )
        };
        let result = if rc == 0 {
            self.adapter_mode = 0;
            Ok(out)
        } else {
            Err(format!("xla_llama_prefill failed (status {rc})"))
        };
        self.decode_position.complete_prefill(0, result)
    }

    /// Advance one token at `cache_len` (== position), returning the next token
    /// id (on-device argmax) and writing the new K/V into the resident cache.
    pub fn decode(&mut self, token: i32, cache_len: i32) -> Result<i32, String> {
        if cache_len < 0 || cache_len as usize >= self.context_capacity {
            return Err(format!(
                "decode position {cache_len} is outside context_capacity={}",
                self.context_capacity
            ));
        }
        let mut out = 0i32;
        let rc = match self.position_mode {
            PreparedPositionMode::OneD => {
                // Safety: the shim threads its own resident KV; only scalars cross here.
                unsafe {
                    xla_llama_decode(
                        self.ctx,
                        self.adapter_mode,
                        token,
                        cache_len,
                        cache_len,
                        &mut out,
                    )
                }
            }
            PreparedPositionMode::Mrope3D => {
                let coordinate = self
                    .decode_position
                    .mrope_coordinate(cache_len)
                    .map_err(|error| error.to_string())?;
                let positions = [coordinate; 3];
                // Safety: positions is exactly the explicit rank-1 `[3]` ABI payload.
                unsafe {
                    xla_llama_decode_mrope(
                        self.ctx,
                        self.adapter_mode,
                        token,
                        positions.as_ptr(),
                        cache_len,
                        &mut out,
                    )
                }
            }
        };
        if rc != 0 {
            return Err(format!("xla_llama_decode failed (status {rc})"));
        }
        Ok(out)
    }

    /// Test support (issue #4417): fail the 1-based chunk `chunk` of every
    /// later chunked prefill; 0 restores the normal path.
    #[cfg(feature = "test-support")]
    pub fn test_set_prefill_chunk_failure(&mut self, chunk: i32) {
        // Safety: `self.ctx` remains valid for the lifetime of this engine.
        unsafe { xla_test_set_prefill_chunk_failure(self.ctx, chunk) };
    }

    /// Test support (issue #3028): the shim's decode-step scalar state
    /// (`0` not attempted, `1` reuse active, `-1` fallback).
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn test_decode_step_scalars_state(&self) -> i32 {
        // Safety: the state is a plain field read from a live context.
        unsafe { xla_test_decode_step_scalars_state(self.ctx) }
    }

    /// Test support (issue #3060): whether this engine's decode graph exports
    /// the scalar-input marker, so the shim passes token/pos/cache_len as
    /// ABI-level `i32` values rather than buffer views.
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn test_decode_scalar_inputs(&self) -> bool {
        // Safety: the flag is a plain field read from a live context.
        unsafe { xla_test_decode_scalar_inputs(self.ctx) != 0 }
    }

    /// Test support (issue #3339): `None` when the model threads no state,
    /// else `(present, import_pending)` for the single-sequence state handoff.
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn test_state_status(&self) -> Option<(bool, bool)> {
        // Safety: the status is a plain field read from a live context.
        let status = unsafe { xla_test_state_status(self.ctx) };
        (status >= 0).then_some((status & 1 != 0, status & 2 != 0))
    }

    /// Test support (issue #3339): whether the shim's KV-only entry points
    /// (the embeddings and diagnostics prefills; the ragged and slot paths
    /// thread per-slot state since #3340) refuse a context with this KV/state
    /// layout (`None` when the hook rejects `n_state`). Needs no device or
    /// bundle.
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn test_kv_only_entries_refuse(has_kv: bool, n_state: i32) -> Option<bool> {
        // Safety: the hook builds and frees its own scratch context.
        match unsafe { xla_test_require_kv(c_int::from(has_kv), n_state) } {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    /// Test support (issue #3339): make every zero-state preparation (a state
    /// reset, or a recurrent prefill's zeroed inputs) fail until cleared.
    #[cfg(feature = "test-support")]
    pub fn test_set_state_zero_failure(&mut self, fail: bool) {
        // Safety: `self.ctx` remains valid for the lifetime of this engine.
        unsafe { xla_test_set_state_zero_failure(self.ctx, i32::from(fail)) };
    }

    /// Test support (issue #3028): force the per-step allocation path on
    /// (`true`) or clear the forced state (`false`), so a device test can drive
    /// the fallback directly.
    #[cfg(feature = "test-support")]
    pub fn test_force_step_scalars_unsupported(&mut self, unsupported: bool) {
        // Safety: only writes one state field on a live context.
        unsafe { xla_test_force_step_scalars_unsupported(self.ctx, i32::from(unsupported)) };
    }

    /// Test support (issue #2954): run the token prefill C entry with exactly
    /// the caller's positions. The public `prefill_*` path synthesizes
    /// canonical positions, so this is the only way to prove the C boundary
    /// bounds direct-caller values. `tokens` must be `context_capacity` long and
    /// `positions` must be `context_capacity` (`3 * context_capacity` for
    /// M-RoPE) long, matching what the entry reads; `real_len` may be shorter,
    /// because the padded tail reaches the same gather.
    #[cfg(feature = "test-support")]
    pub fn test_prefill_with_positions(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        real_len: usize,
    ) -> Result<i32, String> {
        self.invalidate_sequence_state();
        let axes = match self.position_mode {
            PreparedPositionMode::OneD => 1,
            PreparedPositionMode::Mrope3D => 3,
        };
        if tokens.len() != self.context_capacity {
            return Err(format!(
                "test prefill tokens must be context_capacity={} long, got {}",
                self.context_capacity,
                tokens.len()
            ));
        }
        let expected = self.context_capacity * axes;
        if positions.len() != expected {
            return Err(format!(
                "test prefill positions must be {expected} long ({axes} axes), got {}",
                positions.len()
            ));
        }
        let lp = checked_ffi_int(self.context_capacity, "context_capacity")?;
        let real_len = checked_ffi_int(real_len, "real_len")?;
        let mut out_token = 0i32;
        // Safety: both slices outlive the call and match the C entry's expected
        // lengths; `out_token` is a single valid output element.
        let rc = unsafe {
            xla_test_prefill(
                self.ctx,
                tokens.as_ptr(),
                lp,
                positions.as_ptr(),
                real_len,
                &mut out_token,
            )
        };
        if rc != 0 {
            return Err(format!("xla_test_prefill failed (status {rc})"));
        }
        Ok(out_token)
    }
}

impl Drop for IreeLlama {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // Safety: ctx was produced by xla_llama_create and not freed yet.
            unsafe { xla_llama_free(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

/// Owns a ragged (continuous-batching) IREE context (#449 M3 Stage 2b/2d): the
/// logits prefill module plus a fixed-`B_max` ragged decode module, the resident
/// weights, and the rank-5 per-slot KV. Slots are seeded with [`prefill_slot_logits`]
/// (a device-side KV write) and advanced together by [`decode_ragged_logits`], each
/// row at its own position; both return logits so the wrapping engine samples on the
/// host. Not `Send`/`Sync` (the raw context is single-threaded); the engine that
/// wraps it owns it on one thread.
///
/// [`prefill_slot_logits`]: Self::prefill_slot_logits
/// [`decode_ragged_logits`]: Self::decode_ragged_logits
#[cfg(feature = "diagnostics")]
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedPrefillDiagnostics {
    /// First-token logits returned by the ordinary production prefill graph.
    pub logits: Vec<f32>,
    /// Flattened `[layers, 2 (K,V), kv_width]` final-position slices.
    pub kv: Vec<f32>,
    pub layers: usize,
    pub kv_width: usize,
}

#[cfg(feature = "diagnostics")]
#[derive(Debug, Clone, PartialEq)]
pub struct DeepStackPrefillDiagnostics {
    pub logits: Vec<f32>,
    /// Flattened `[deepstack_layers, context_capacity, hidden_size]` states.
    pub post_injection_hidden_states: Vec<f32>,
    pub target_layer_indices: Vec<usize>,
    pub deepstack_layers: usize,
    pub context_capacity: usize,
    pub hidden_size: usize,
}

pub struct IreeRaggedLlama {
    ctx: *mut XlaCtx,
    compatibility_fingerprint: u64,
    b_max: usize,
    /// Vocabulary size (logits per row), from the model config; the readback
    /// buffers and the per-row logits slice are sized by it.
    vocab: usize,
    context_capacity: usize,
    hidden_size: usize,
    /// Weight slots this engine declares, i.e. how many uploads one base load
    /// must issue (issue #2961). Test-only so a device test can assert the
    /// upload count instead of trusting it.
    #[cfg(feature = "test-support")]
    n_weights: usize,
    has_adapter_modes: bool,
    final_logit_softcap: Option<f32>,
    /// The KV cache row each layer of one forward reads (one per pass for a
    /// looped layer), or why the model has no such map.
    #[cfg(any(feature = "test-support", feature = "diagnostics"))]
    kv_layer_rows: Result<Vec<c_int>, String>,
    dense_ple_shape: Option<[usize; 3]>,
    position_mode: PreparedPositionMode,
    deepstack_schema: Option<DeepStackConfig>,
    /// Rows per embeddings prefill call, `None` for one pass (issue #4417).
    embeddings_chunk: Option<usize>,
    #[cfg(feature = "diagnostics")]
    diagnostic_layout: Option<Gemma3nDiagnosticLayout>,
}

impl IreeRaggedLlama {
    /// Prepare a ragged engine for `model_dir` on `device` with `b_max` slots.
    ///
    /// Verifies the architecture, compiles the bundled prefill + the ragged decode
    /// graph for `b_max`, uploads the weights resident, and sizes the batch.
    /// `b_max` must be one of the bundled graphs ([`RAGGED_B_VALUES`]).
    pub fn load(
        model_dir: &Path,
        device: &str,
        b_max: usize,
        context_capacity: usize,
    ) -> Result<Self, String> {
        Self::load_inner(
            model_dir,
            device,
            b_max,
            context_capacity,
            &[context_capacity],
            false,
            false,
            false,
            None,
        )
    }

    /// Load the engine of `capacities[0]`, on a device sized for engines of all
    /// `capacities`. The others follow with [`load_bucket`](Self::load_bucket).
    pub fn load_for_buckets(
        model_dir: &Path,
        device: &str,
        b_max: usize,
        capacities: &[usize],
    ) -> Result<Self, String> {
        let first = *capacities
            .first()
            .ok_or("a capacity bucket set needs at least one capacity")?;
        Self::load_inner(
            model_dir, device, b_max, first, capacities, false, false, false, None,
        )
    }

    #[cfg(feature = "diagnostics")]
    pub fn load_with_diagnostics(
        model_dir: &Path,
        device: &str,
        b_max: usize,
        context_capacity: usize,
    ) -> Result<Self, String> {
        Self::load_inner(
            model_dir,
            device,
            b_max,
            context_capacity,
            &[context_capacity],
            true,
            false,
            false,
            None,
        )
    }

    #[cfg(feature = "diagnostics")]
    pub fn load_with_all_layer_diagnostics(
        model_dir: &Path,
        device: &str,
        b_max: usize,
        context_capacity: usize,
    ) -> Result<Self, String> {
        Self::load_inner(
            model_dir,
            device,
            b_max,
            context_capacity,
            &[context_capacity],
            false,
            true,
            false,
            None,
        )
    }

    #[cfg(feature = "diagnostics")]
    pub fn load_with_deepstack_diagnostics(
        model_dir: &Path,
        device: &str,
        b_max: usize,
        context_capacity: usize,
    ) -> Result<Self, String> {
        Self::load_inner(
            model_dir,
            device,
            b_max,
            context_capacity,
            &[context_capacity],
            false,
            false,
            true,
            None,
        )
    }

    /// Load an engine, optionally as a capacity bucket of an existing one.
    ///
    /// With `base` set, everything up to context creation is identical: the same
    /// config, the same emitted graphs and the same compile path, only at a
    /// different context capacity. Only the final step differs, creating a
    /// context that shares the base's already-uploaded weights instead of
    /// reading and uploading them again. Keeping the two paths in one function
    /// is deliberate, because a bucket that emitted or compiled differently from
    /// its base would read shared weights under a different contract.
    #[allow(clippy::too_many_arguments)]
    fn load_inner(
        model_dir: &Path,
        device: &str,
        b_max: usize,
        context_capacity: usize,
        device_capacities: &[usize],
        diagnostics: bool,
        all_layer_diagnostics: bool,
        deepstack_diagnostics: bool,
        base: Option<*const XlaCtx>,
    ) -> Result<Self, String> {
        debug_assert!(
            [diagnostics, all_layer_diagnostics, deepstack_diagnostics]
                .into_iter()
                .filter(|enabled| *enabled)
                .count()
                <= 1
        );
        let load_started = std::time::Instant::now();
        let mut cfg = ragged_runtime_config(model_dir, device, b_max, context_capacity)?;
        // issue #2922: run the ragged batch engine's projections from the
        // checkpoint's packed 4-bit weights through the native multi-row HIP
        // GEMV. As on the single-sequence path, any unsupported checkpoint or
        // missing compiler falls back to the f16 weight graph with one warning
        // rather than failing the load. The packed argument list is shared with
        // the prefill graphs, so the decision is taken once here, before
        // `runtime_ffi_dimensions` and weight upload see the config.
        let mut native_module: Option<(String, String)> = None;
        if crate::native_qmv::requested() && device == "hip" {
            if !native_ragged_supported(&cfg) {
                eprintln!(
                    "mlxcel: MLXCEL_XLA_QUANT=native needs a 4-bit group-64 checkpoint in a \
                     layout the packed projections support; using the f16 weight path"
                );
            } else {
                match rocm_arch() {
                    Ok(arch) => match crate::native_qmv::hsaco_multi(&arch, b_max) {
                        Ok(bytes) => {
                            cfg.set_packed_args(true);
                            // issue #603: the kernels read f16 scales/biases only.
                            match native_scale_dtype_check(model_dir, &cfg) {
                                Ok(()) => {
                                    native_module =
                                        Some(crate::native_qmv::ragged_module_parts(&bytes, &arch));
                                }
                                Err(error) => {
                                    eprintln!(
                                        "mlxcel: {error}; falling back to the f16 weight path"
                                    );
                                    cfg.set_packed_args(false);
                                }
                            }
                        }
                        Err(error) => eprintln!(
                            "mlxcel: native 4-bit batch projections unavailable ({error}); \
                             falling back to the f16 weight path"
                        ),
                    },
                    Err(error) => eprintln!(
                        "mlxcel: native 4-bit batch projections unavailable ({error}); \
                         falling back to the f16 weight path"
                    ),
                }
            }
        }
        resolve_packed_parts(model_dir, &mut cfg, device)?;
        runtime_ffi_dimensions(&cfg, cfg.weight_specs().len())?;
        report_load_timing("ragged-config", load_started);
        // Emit the logits prefill + the ragged decode graph for this model + b_max
        // at the device-resolved precision (f16 on GPU by default, f32 on CPU).
        let emit_started = std::time::Instant::now();
        let precision = effective_precision(device, &cfg)?;
        let native_qmv = match &cfg {
            RuntimeConfig::Dense(_) => false,
            RuntimeConfig::Gemma3n(config) => gemma3n_native_qmv(device, config)?,
        };
        let native_ragged = native_module
            .as_ref()
            .map(|(alias, source)| (alias.as_str(), source.as_str()));
        let (prefill_mlir, prefill_embeddings_mlir, prefill_embeddings_deepstack_mlir, decode_mlir) =
            match &cfg {
                RuntimeConfig::Dense(config) => {
                    // Gate on the resolved `packed_args` flag rather than the
                    // environment: it is what the ragged loader can actually
                    // enable here (the native GEMV), so the check matches the
                    // argument list the graphs and the weight specs declare.
                    check_packed_supported(
                        device,
                        config.packed_args && config.supports_packed_quant(),
                    )?;
                    // A recurrent bundle has no embeddings prefill (its graph
                    // has no state contract), as on the single-sequence path.
                    // Neither has a per-layer-input config (#4234).
                    let prefill_embeddings =
                        if config.has_recurrent_state() || config.per_layer_input.is_some() {
                            None
                        } else {
                            Some(emit_prefill_embeddings_with(config, false, precision)?)
                        };
                    (
                        emit_prefill_with(config, false, precision),
                        prefill_embeddings,
                        config
                            .deepstack
                            .as_ref()
                            .map(|_| {
                                emit_prefill_embeddings_deepstack_with(config, false, precision)
                            })
                            .transpose()?,
                        emit_decode_ragged_with_native(
                            config,
                            b_max,
                            false,
                            precision,
                            native_ragged,
                        )?,
                    )
                }
                RuntimeConfig::Gemma3n(config) => (
                    emit_gemma3n_prefill_with_qmv(config, false, precision, native_qmv),
                    Some(emit_gemma3n_prefill_embeddings_ple_with_qmv(
                        config, false, precision, native_qmv,
                    )),
                    None,
                    emit_gemma3n_decode_ragged_with_qmv(
                        config, b_max, false, precision, native_qmv,
                    ),
                ),
            };
        report_load_timing("ragged-emit", emit_started);
        let compile_started = std::time::Instant::now();
        let bundle = compile_bundle(
            device,
            &cfg,
            gemma3_vlm_compatibility(model_dir, &cfg)?.as_ref(),
            native_qmv,
            // The ragged engine's native path is HIP-only.
            false,
            &prefill_mlir,
            "prefill_logits",
            prefill_embeddings_mlir
                .as_deref()
                .map(|mlir| (mlir, "prefill_embeddings_logits")),
            prefill_embeddings_deepstack_mlir
                .as_deref()
                .map(|mlir| (mlir, "prefill_embeddings_deepstack_logits")),
            &decode_mlir,
            &format!("decode_ragged_logits_b{b_max}"),
            b_max,
        )?;
        report_load_timing("ragged-compile", compile_started);
        #[cfg(feature = "diagnostics")]
        let (diagnostic_vmfb, diagnostic_layout) = if diagnostics || all_layer_diagnostics {
            let (vmfb, layout) = compile_gemma3n_diagnostics(device, &cfg, all_layer_diagnostics)?;
            (Some(vmfb), Some(layout))
        } else if deepstack_diagnostics {
            (Some(compile_deepstack_diagnostics(device, &cfg)?), None)
        } else {
            (None, None)
        };
        #[cfg(not(feature = "diagnostics"))]
        debug_assert!(!diagnostics && !all_layer_diagnostics && !deepstack_diagnostics);
        let ctx_started = std::time::Instant::now();
        let pool_bytes = pool_bytes(&cfg, b_max, device_capacities);
        let ctx = match base {
            Some(base) => create_bucket_ctx(base, &bundle, cfg.context_capacity())?,
            None => {
                #[cfg(feature = "diagnostics")]
                {
                    create_ctx_with_diagnostics(
                        model_dir,
                        &cfg,
                        device,
                        &bundle,
                        diagnostic_vmfb.as_deref(),
                        pool_bytes,
                    )?
                }
                #[cfg(not(feature = "diagnostics"))]
                {
                    create_ctx(model_dir, &cfg, device, &bundle, pool_bytes)?
                }
            }
        };
        report_load_timing("ragged-context-and-upload", ctx_started);
        // Safety: ctx is a fresh valid context from create_ctx; free it on error.
        let b_max_ffi = checked_ffi_int(b_max, "b_max")?;
        let reset_started = std::time::Instant::now();
        // Record the compiled B before any reset. The ragged decode graph's
        // static [B,...] shapes were fixed when it was emitted, so a reset at
        // any other size can only fail inside IREE with an opaque shape error;
        // binding first turns that into a clear rejection naming both values.
        let rc = unsafe { xla_llama_ragged_bind(ctx, b_max_ffi) };
        if rc != 0 {
            unsafe { xla_llama_free(ctx) };
            return Err(format!("xla_llama_ragged_bind failed (status {rc})"));
        }
        let rc = unsafe { xla_llama_ragged_reset(ctx, b_max_ffi) };
        if rc != 0 {
            unsafe { xla_llama_free(ctx) };
            return Err(format!("xla_llama_ragged_reset failed (status {rc})"));
        }
        report_load_timing("ragged-bind-and-reset", reset_started);
        report_load_timing("ragged-total", load_started);
        Ok(Self {
            ctx,
            compatibility_fingerprint: bundle.compatibility_fingerprint,
            b_max,
            vocab: cfg.vocab(),
            context_capacity: cfg.context_capacity(),
            hidden_size: cfg.hidden(),
            #[cfg(feature = "test-support")]
            n_weights: cfg.weight_specs().len(),
            has_adapter_modes: cfg.has_adapter_modes(),
            final_logit_softcap: cfg.final_logit_softcap(),
            #[cfg(any(feature = "test-support", feature = "diagnostics"))]
            kv_layer_rows: cfg.kv_layer_rows(),
            dense_ple_shape: cfg.dense_ple_shape(),
            position_mode: cfg.position_mode(),
            deepstack_schema: cfg.deepstack().cloned(),
            embeddings_chunk: bundle.prefill_chunks.embeddings,
            #[cfg(feature = "diagnostics")]
            diagnostic_layout,
        })
    }

    /// Load an additional engine at `context_capacity` that shares this one's
    /// uploaded weights and device (#1271 capacity buckets).
    ///
    /// The capacity is a static graph shape and is also the sequence length
    /// every decode step attends over, so one shape cannot be both large enough
    /// for an expanded image and cheap enough for text. Measured on the pinned
    /// Molmo2 4B checkpoint, decode runs at 3.18 tok/s at capacity 256 and
    /// 1.41 tok/s at 2048. A second engine makes the small shape available to
    /// requests that fit it while the large one stays available for images.
    ///
    /// Only the KV cache is duplicated, which is what makes this affordable:
    /// at B_max 4 that checkpoint's cache is about 0.30 GB at capacity 256
    /// against 2.42 GB at 2048, while its weights are roughly 16 GB and are
    /// shared rather than uploaded again.
    ///
    /// # Errors
    ///
    /// Propagates emit, compile and context-creation failures. A caller that
    /// treats a failure as fatal loses a bucket it could have run without, so
    /// prefer dropping the bucket when the remaining set still covers the
    /// checkpoint.
    pub fn load_bucket(
        &self,
        model_dir: &Path,
        device: &str,
        context_capacity: usize,
    ) -> Result<Self, String> {
        if context_capacity == self.context_capacity {
            return Err(format!(
                "bucket capacity {context_capacity} duplicates the base engine's"
            ));
        }
        Self::load_inner(
            model_dir,
            device,
            self.b_max,
            context_capacity,
            &[context_capacity],
            false,
            false,
            false,
            Some(self.ctx),
        )
    }

    /// The fixed slot count this engine was compiled for.
    #[must_use]
    pub fn b_max(&self) -> usize {
        self.b_max
    }

    /// Validate `slot` and mark it invalid before a request is admitted into
    /// it (issue #3340). Every slot-prefill entry calls this first, so a
    /// request refused here, before the shim runs a graph, cannot leave the
    /// slot's previous KV or recurrent state valid for the ragged decode; the
    /// shim sets the flag again only after the new prefill stored every result.
    fn begin_slot_prefill(&mut self, slot: usize) -> Result<(), String> {
        validate_slot(slot, self.b_max).map_err(|error| error.to_string())?;
        let slot = checked_ffi_int(slot, "slot")?;
        // Safety: `self.ctx` remains valid for the lifetime of this engine and
        // the call only clears one byte of this ctx's slot flags.
        let rc = unsafe { xla_llama_slot_invalidate(self.ctx, slot) };
        if rc != 0 {
            return Err(format!("xla_llama_slot_invalidate failed (status {rc})"));
        }
        Ok(())
    }

    /// Test support (issue #2961): weight slots this engine declares. One base
    /// load must issue exactly this many `xla_llama_upload_weight` calls.
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn weight_count(&self) -> usize {
        self.n_weights
    }

    /// Clear all ragged KV slots before an independent diagnostic capture.
    ///
    /// Production batching retains slots between scheduler steps. Diagnostic
    /// baselines instead compare independent prepared payloads on the same
    /// loaded engine, so each capture must start from an empty cache.
    #[cfg(any(feature = "test-support", feature = "diagnostics"))]
    pub(crate) fn reset_slots_for_diagnostics(&mut self) -> Result<(), String> {
        let b_max = checked_ffi_int(self.b_max, "b_max")?;
        // Safety: `self.ctx` remains valid for the lifetime of this engine, and
        // the call only releases/reinitializes cache objects owned by that ctx.
        let rc = unsafe { xla_llama_ragged_reset(self.ctx, b_max) };
        if rc != 0 {
            return Err(format!("xla_llama_ragged_reset failed (status {rc})"));
        }
        Ok(())
    }

    /// Test support (issue #2923): record `compiled_b` as this context's
    /// compiled ragged batch size and then reset to `bsz`, returning the shim's
    /// status code. The engine's own `b_max` is rebound by the caller.
    #[cfg(feature = "test-support")]
    pub fn test_bind_and_reset(&mut self, compiled_b: i32, bsz: i32) -> i32 {
        // Safety: `self.ctx` remains valid for the lifetime of this engine.
        let rc = unsafe { xla_llama_ragged_bind(self.ctx, compiled_b) };
        if rc != 0 {
            return rc;
        }
        // Safety: as above; the reset only releases and re-sizes this ctx's
        // batch state.
        unsafe { xla_llama_ragged_reset(self.ctx, bsz) }
    }

    /// Test support (issue #2923): make the next prefill slot store fail after
    /// its first transfer (the K transfer, or the first state transfer of an
    /// attention-free model, issue #3340), so the caller can observe the
    /// slot's validity state. A `false` call restores the normal path.
    #[cfg(feature = "test-support")]
    pub fn test_set_slot_store_failure(&mut self, fail: bool) {
        // Safety: `self.ctx` remains valid for the lifetime of this engine.
        unsafe { xla_test_set_slot_store_failure(self.ctx, i32::from(fail)) };
    }

    /// Test support (issue #4417): fail the 1-based chunk `chunk` of every
    /// later chunked slot prefill; 0 restores the normal path.
    #[cfg(feature = "test-support")]
    pub fn test_set_prefill_chunk_failure(&mut self, chunk: i32) {
        // Safety: `self.ctx` remains valid for the lifetime of this engine.
        unsafe { xla_test_set_prefill_chunk_failure(self.ctx, chunk) };
    }

    /// Test support (issue #4469): what the CUDA pool held during and after the
    /// last chunked prefill, `None` without a CUDA pool or a second chunk.
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn test_pool_probe(&self) -> Option<PoolProbe> {
        let mut out = [0u64; 2];
        // Safety: the shim reads a live context and writes two values.
        let rc = unsafe { xla_test_pool_probe(self.ctx, out.as_mut_ptr()) };
        (rc == 0).then(|| PoolProbe {
            kept_between_chunks: out[0],
            reserved_now: out[1],
        })
    }

    /// Return `rc` from ragged decode before executing the graph. Zero clears the hook.
    #[cfg(feature = "test-support")]
    pub fn test_set_decode_failure(&mut self, rc: i32) {
        // SAFETY: this engine owns a live context for the duration of the call.
        unsafe { xla_test_set_decode_failure(self.ctx, rc) };
    }

    /// Fail after writing the first recurrent tensor, with both KV transfers
    /// already complete on a hybrid. This probes the shared validity boundary
    /// between KV and recurrent state; `false` clears either failure mode.
    #[cfg(feature = "test-support")]
    pub fn test_set_state_slot_store_failure(&mut self, fail: bool) {
        // SAFETY: `self.ctx` remains valid for the lifetime of this engine.
        unsafe { xla_test_set_slot_store_failure(self.ctx, if fail { 2 } else { 0 }) };
    }

    /// Test support (issue #2923): whether `slot` currently holds a KV store
    /// that completed both transfers. `None` means the slot index is out of
    /// range or no reset has allocated the flags.
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn test_slot_valid(&self, slot: usize) -> Option<bool> {
        let slot = checked_ffi_int(slot, "slot").ok()?;
        // Safety: `self.ctx` remains valid for the lifetime of this engine.
        match unsafe { xla_test_slot_valid(self.ctx, slot) } {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    /// Test support (issue #2954): run the slot-logits prefill C entry with
    /// exactly the caller's positions. The public `prefill_slot_logits`
    /// synthesizes canonical positions, so this is the only way to prove the C
    /// boundary bounds direct-caller values. `tokens` must be
    /// `context_capacity` long and `positions` must be `context_capacity`
    /// (`3 * context_capacity` for M-RoPE) long; `real_len` may be shorter,
    /// because the padded tail reaches the same gather.
    #[cfg(feature = "test-support")]
    pub fn test_prefill_slot_logits_with_positions(
        &mut self,
        slot: usize,
        tokens: &[i32],
        positions: &[i32],
        real_len: usize,
    ) -> Result<Vec<f32>, String> {
        self.begin_slot_prefill(slot)?;
        let axes = match self.position_mode {
            PreparedPositionMode::OneD => 1,
            PreparedPositionMode::Mrope3D => 3,
        };
        if tokens.len() != self.context_capacity {
            return Err(format!(
                "test prefill tokens must be context_capacity={} long, got {}",
                self.context_capacity,
                tokens.len()
            ));
        }
        let expected = self.context_capacity * axes;
        if positions.len() != expected {
            return Err(format!(
                "test prefill positions must be {expected} long ({axes} axes), got {}",
                positions.len()
            ));
        }
        let slot = checked_ffi_int(slot, "slot")?;
        let lp = checked_ffi_int(self.context_capacity, "context_capacity")?;
        let real_len = checked_ffi_int(real_len, "real_len")?;
        let vocab = checked_ffi_int(self.vocab, "vocab_size")?;
        let mut logits = vec![0f32; self.vocab];
        // Safety: both input slices outlive the call and match the C entry's
        // expected lengths; `logits` has `self.vocab` elements for the shim to
        // fill, and the shim also writes the slot's KV device-side.
        let rc = unsafe {
            xla_test_prefill_slot_logits(
                self.ctx,
                slot,
                tokens.as_ptr(),
                lp,
                positions.as_ptr(),
                real_len,
                vocab,
                logits.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("xla_test_prefill_slot_logits failed (status {rc})"));
        }
        Ok(logits)
    }

    /// The vocabulary size (logits per row). The engine slices the ragged decode's
    /// flat `[b_max * vocab]` logits by this.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Static sequence capacity compiled into the paired graphs and KV buffers.
    #[must_use]
    pub fn context_capacity(&self) -> usize {
        self.context_capacity
    }

    /// Verified identity of the complete #876 language execution bundle.
    #[must_use]
    pub fn compatibility_fingerprint(&self) -> u64 {
        self.compatibility_fingerprint
    }

    /// Model hidden width compiled into the embeddings entry.
    #[must_use]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Give the pool memory that finished requests left behind back to the
    /// driver (issue #4469). For an engine with nothing left to run.
    pub(crate) fn release_unused_memory(&mut self) {
        // Safety: `self.ctx` remains valid for the lifetime of this engine.
        unsafe { xla_llama_trim_pool(self.ctx) };
    }

    pub(crate) const fn final_logit_softcap(&self) -> Option<f32> {
        self.final_logit_softcap
    }

    pub(crate) const fn position_mode(&self) -> PreparedPositionMode {
        self.position_mode
    }

    pub(crate) fn prepare_deepstack(
        &self,
        features: &DeepStackFeatures,
    ) -> Result<PreparedDeepStack, String> {
        let schema = self.deepstack_schema.as_ref().ok_or_else(|| {
            "DeepStack prefill was requested from a runtime bundle without that capability"
                .to_string()
        })?;
        PreparedDeepStack::prepare(features, schema, self.hidden_size)
            .map_err(|error| error.to_string())
    }

    pub fn validate_gemma3n_dense_ple(&self, dense_ple: &Gemma3nDensePle) -> Result<(), String> {
        let expected = self.dense_ple_shape.ok_or_else(|| {
            "dense Gemma3n PLE was submitted to a non-Gemma3n runtime bundle".to_string()
        })?;
        if dense_ple.shape() != expected {
            return Err(format!(
                "Gemma3n dense PLE shape {:?} does not match runtime bundle {expected:?}",
                dense_ple.shape()
            ));
        }
        Ok(())
    }

    #[cfg(feature = "diagnostics")]
    pub fn diagnostic_layout(&self) -> Result<&Gemma3nDiagnosticLayout, String> {
        self.diagnostic_layout
            .as_ref()
            .ok_or_else(|| "this runtime bundle has no diagnostic module".to_string())
    }

    #[cfg(feature = "diagnostics")]
    pub fn prefill_diagnostics_slot(
        &mut self,
        slot: usize,
        prompt: &[i32],
    ) -> Result<Vec<f32>, String> {
        self.begin_slot_prefill(slot)?;
        if prompt.is_empty() || prompt.len() > self.context_capacity {
            return Err(format!(
                "diagnostic prompt length {} is outside 1..={}",
                prompt.len(),
                self.context_capacity
            ));
        }
        let layout = self.diagnostic_layout()?.clone();
        layout.validate()?;
        let mut tokens = vec![0i32; self.context_capacity];
        tokens[..prompt.len()].copy_from_slice(prompt);
        let slot = checked_ffi_int(slot, "slot")?;
        let capacity = checked_ffi_int(self.context_capacity, "context_capacity")?;
        let real_len = checked_ffi_int(prompt.len(), "prompt length")?;
        let positions = canonical_text_positions(self.position_mode, self.context_capacity)
            .map_err(|error| format!("cannot build text-only diagnostic positions: {error}"))?;
        let diagnostic_len = c_int::try_from(layout.total_len)
            .map_err(|_| "diagnostic output length does not fit c_int".to_string())?;
        let mut output = vec![0.0f32; layout.total_len];
        // Safety: every input/output slice has the statically validated length;
        // the C shim validates the optional module and exact output element count.
        let rc = unsafe {
            xla_llama_prefill_diagnostics_slot(
                self.ctx,
                slot,
                0,
                tokens.as_ptr(),
                capacity,
                positions.as_ptr(),
                real_len,
                diagnostic_len,
                output.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "xla_llama_prefill_diagnostics_slot failed (status {rc})"
            ));
        }
        Ok(output)
    }

    /// Seed slot `slot` with `prompt` (up to the configured capacity) and return its
    /// first-token `[vocab]` LOGITS (#449 M3 Stage 2d). The prompt's KV is written
    /// device-side into the slot's region of the rank-5 cache; the other slots are
    /// untouched, so a mid-stream admit does not disturb live sequences. The caller
    /// samples the first token from the returned logits.
    pub fn prefill_slot_logits(&mut self, slot: usize, prompt: &[i32]) -> Result<Vec<f32>, String> {
        self.begin_slot_prefill(slot)?;
        if prompt.is_empty() {
            return Err("prefill_slot_logits requires a non-empty prompt".to_string());
        }
        if prompt.len() > self.context_capacity {
            return Err(format!(
                "prompt of {} exceeds context_capacity={}",
                prompt.len(),
                self.context_capacity
            ));
        }
        let mut tokens = vec![0i32; self.context_capacity];
        tokens[..prompt.len()].copy_from_slice(prompt);
        let slot = checked_ffi_int(slot, "slot")?;
        let capacity = checked_ffi_int(self.context_capacity, "context_capacity")?;
        let real_len = checked_ffi_int(prompt.len(), "prompt length")?;
        let vocab = checked_ffi_int(self.vocab, "vocab_size")?;
        let positions = canonical_text_positions(self.position_mode, self.context_capacity)
            .map_err(|error| format!("cannot build text-only slot positions: {error}"))?;
        let mut logits = vec![0f32; self.vocab];
        // Safety: input buffers outlive the call; `logits` has self.vocab elements,
        // which the shim fills; the shim also writes the slot's KV device-side.
        let rc = unsafe {
            xla_llama_prefill_slot_logits(
                self.ctx,
                slot,
                0,
                tokens.as_ptr(),
                capacity,
                positions.as_ptr(),
                real_len,
                vocab,
                logits.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "xla_llama_prefill_slot_logits failed (status {rc})"
            ));
        }
        Ok(logits)
    }

    /// Seed one batch slot from a validated owned embeddings payload. The C
    /// shim copies the returned rank-4 KV directly into this slot's rank-5
    /// device cache, sharing the token-prefill slot population path.
    pub(crate) fn prefill_prepared_slot_logits(
        &mut self,
        slot: usize,
        prepared: &PreparedIreePrefill,
    ) -> Result<Vec<f32>, String> {
        self.begin_slot_prefill(slot)?;
        if self.dense_ple_shape.is_some() {
            return Err(
                "Gemma3n requires the distinct embeddings-plus-dense-PLE prefill entry".to_string(),
            );
        }
        if prepared.hidden_size != self.hidden_size
            || prepared.context_capacity != self.context_capacity
            || prepared.effective_len == 0
            || prepared.effective_len > self.context_capacity
            || prepared.positions.mode() != self.position_mode
        {
            return Err(
                "prepared IREE payload is incompatible with this runtime bundle".to_string(),
            );
        }
        if !self.has_adapter_modes && prepared.adapter_mode != 0 {
            return Err(
                "prepared adapter mode is incompatible with this runtime bundle".to_string(),
            );
        }
        refuse_unchunkable_bias(prepared, self.embeddings_chunk)?;
        let (embeddings, positions, attention_bias) = prepared_descriptors(prepared)?;
        let real_len = i32::try_from(prepared.effective_len)
            .map_err(|_| "prepared effective length does not fit i32".to_string())?;
        let slot = checked_ffi_int(slot, "slot")?;
        let vocab = checked_ffi_int(self.vocab, "vocab_size")?;
        let mut logits = vec![0.0; self.vocab];
        // Safety: descriptors and output buffers outlive the call and carry
        // exact lengths; the shim validates slot/vocab and every descriptor.
        let rc = unsafe {
            xla_llama_prefill_embeddings_slot_logits(
                self.ctx,
                slot,
                prepared.adapter_mode,
                prepared.positions.mode().ffi_code(),
                &embeddings,
                &positions,
                &attention_bias,
                real_len,
                vocab,
                logits.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "xla_llama_prefill_embeddings_slot_logits failed (status {rc})"
            ));
        }
        Ok(logits)
    }

    /// Run the ordinary embeddings prefill and read a compact final-position
    /// K/V slice from every decoder layer.
    ///
    /// This diagnostics-only entry shares the production prefill invocation and
    /// slot population path. It does not compile or retain a second decoder.
    #[cfg(feature = "diagnostics")]
    pub fn prefill_prepared_slot_diagnostics(
        &mut self,
        slot: usize,
        prepared: &PreparedIreePrefill,
        kv_width: usize,
    ) -> Result<PreparedPrefillDiagnostics, String> {
        if self.dense_ple_shape.is_some() {
            return Err(
                "LLaVA diagnostics require the ordinary embeddings prefill entry".to_string(),
            );
        }
        self.begin_slot_prefill(slot)?;
        if prepared.hidden_size != self.hidden_size
            || prepared.context_capacity != self.context_capacity
            || prepared.effective_len == 0
            || prepared.effective_len > self.context_capacity
            || prepared.positions.mode() != self.position_mode
        {
            return Err(
                "prepared IREE payload is incompatible with this runtime bundle".to_string(),
            );
        }
        if !self.has_adapter_modes && prepared.adapter_mode != 0 {
            return Err(
                "prepared adapter mode is incompatible with this runtime bundle".to_string(),
            );
        }
        if kv_width == 0 {
            return Err("diagnostic KV width must be greater than zero".to_string());
        }
        refuse_unchunkable_bias(prepared, self.embeddings_chunk)?;
        let (embeddings, positions, attention_bias) = prepared_descriptors(prepared)?;
        let real_len = checked_ffi_int(prepared.effective_len, "prepared effective length")?;
        let slot = checked_ffi_int(slot, "slot")?;
        let vocab = checked_ffi_int(self.vocab, "vocab_size")?;
        let kv_width_ffi = checked_ffi_int(kv_width, "diagnostic KV width")?;
        let kv_layer_rows = self.kv_layer_rows.clone()?;
        let layers = kv_layer_rows.len();
        let mut logits = vec![0.0; self.vocab];
        let mut kv = vec![0.0; selected_kv_len(layers, kv_width)?];
        // Safety: descriptors and output buffers outlive the call. The C shim
        // validates their exact runtime dimensions before any readback and uses
        // the same production prefill call before extracting selected KV rows.
        let rc = unsafe {
            xla_llama_prefill_embeddings_slot_diagnostics(
                self.ctx,
                slot,
                prepared.adapter_mode,
                prepared.positions.mode().ffi_code(),
                &embeddings,
                &positions,
                &attention_bias,
                real_len,
                vocab,
                kv_layer_rows.as_ptr(),
                kv_width_ffi,
                logits.as_mut_ptr(),
                kv.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "xla_llama_prefill_embeddings_slot_diagnostics failed (status {rc})"
            ));
        }
        Ok(PreparedPrefillDiagnostics {
            logits,
            kv,
            layers,
            kv_width,
        })
    }

    /// The K/V every decoder layer reads at 0-based `position` of prefilled
    /// slot `slot`: `[layers, 2 (K,V), kv_width]`, head zero of each cache row.
    /// A KV-shared layer (Gemma 4 E2B / E4B) returns its donor's row, and a
    /// looped layer is listed once per pass, in execution order.
    ///
    /// Test support (issue #4248): it works after any slot prefill, including
    /// the token prefill of a bundle without an embeddings entry.
    ///
    /// # Errors
    ///
    /// Refuses a slot without a prefill, a position outside the context, a
    /// width wider than a cache row, and a model with KV-free layers.
    #[cfg(feature = "test-support")]
    pub fn read_slot_kv(
        &mut self,
        slot: usize,
        position: usize,
        kv_width: usize,
    ) -> Result<Vec<f32>, String> {
        let kv_layer_rows = self.kv_layer_rows.clone()?;
        if position >= self.context_capacity {
            return Err(format!(
                "KV position {position} is outside context_capacity={}",
                self.context_capacity
            ));
        }
        if kv_width == 0 {
            return Err("diagnostic KV width must be greater than zero".to_string());
        }
        let mut kv = vec![0.0; selected_kv_len(kv_layer_rows.len(), kv_width)?];
        let slot = checked_ffi_int(slot, "slot")?;
        let real_len = checked_ffi_int(position + 1, "KV position")?;
        let kv_width = checked_ffi_int(kv_width, "diagnostic KV width")?;
        // Safety: `kv_layer_rows` has one entry per decoder layer and `kv` two
        // rows of `kv_width` per layer; the shim checks the slot, every cache
        // row and the width against the resident cache before it reads.
        let rc = unsafe {
            xla_llama_read_slot_kv(
                self.ctx,
                slot,
                kv_layer_rows.as_ptr(),
                real_len,
                kv_width,
                kv.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("xla_llama_read_slot_kv failed (status {rc})"));
        }
        Ok(kv)
    }

    /// Seed one batch slot through the sparse DeepStack prefill entry.
    pub(crate) fn prefill_deepstack_prepared_slot_logits(
        &mut self,
        slot: usize,
        prepared: &PreparedIreePrefill,
        deepstack: &PreparedDeepStack,
    ) -> Result<Vec<f32>, String> {
        self.begin_slot_prefill(slot)?;
        let schema = self.deepstack_schema.as_ref().ok_or_else(|| {
            "DeepStack prefill was requested from a runtime bundle without that capability"
                .to_string()
        })?;
        if prepared.hidden_size != self.hidden_size
            || prepared.context_capacity != self.context_capacity
            || prepared.effective_len == 0
            || prepared.effective_len > self.context_capacity
            || prepared.positions.mode() != self.position_mode
            || deepstack.hidden_size != self.hidden_size
            || deepstack.max_layer_count != schema.target_layer_indices.len()
            || deepstack.max_visual_count != schema.max_visual_positions
        {
            return Err(
                "DeepStack prepared payload is incompatible with this runtime bundle".to_string(),
            );
        }
        let (embeddings, positions, attention_bias) = prepared_descriptors(prepared)?;
        let (visual_positions, layer_features, layer_indices) = deepstack_descriptors(deepstack)?;
        let slot = checked_ffi_int(slot, "slot")?;
        let actual_layer_count =
            checked_ffi_int(deepstack.actual_layer_count, "DeepStack actual layer count")?;
        let actual_visual_count = checked_ffi_int(
            deepstack.actual_visual_count,
            "DeepStack actual visual count",
        )?;
        let real_len = checked_ffi_int(prepared.effective_len, "prepared effective length")?;
        let vocab = checked_ffi_int(self.vocab, "vocab_size")?;
        let mut logits = vec![0.0; self.vocab];
        // Safety: descriptors and output remain live for the call; the C shim
        // repeats all descriptor and compact-index checks before device upload.
        let rc = unsafe {
            xla_llama_prefill_embeddings_deepstack_slot_logits(
                self.ctx,
                slot,
                0,
                prepared.positions.mode().ffi_code(),
                &embeddings,
                &positions,
                &attention_bias,
                &visual_positions,
                &layer_features,
                &layer_indices,
                actual_layer_count,
                actual_visual_count,
                real_len,
                vocab,
                logits.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "xla_llama_prefill_embeddings_deepstack_slot_logits failed (status {rc})"
            ));
        }
        Ok(logits)
    }

    /// Invoke the diagnostics-only DeepStack graph and read back every
    /// post-injection hidden state without changing the production graph ABI.
    #[cfg(feature = "diagnostics")]
    pub fn prefill_deepstack_prepared_slot_diagnostics(
        &mut self,
        slot: usize,
        prepared: &PreparedIreePrefill,
        deepstack: &PreparedDeepStack,
    ) -> Result<DeepStackPrefillDiagnostics, String> {
        self.begin_slot_prefill(slot)?;
        let schema = self.deepstack_schema.as_ref().ok_or_else(|| {
            "DeepStack diagnostics were requested from a runtime without that capability"
                .to_string()
        })?;
        if prepared.hidden_size != self.hidden_size
            || prepared.context_capacity != self.context_capacity
            || prepared.effective_len == 0
            || prepared.effective_len > self.context_capacity
            || prepared.positions.mode() != self.position_mode
            || deepstack.hidden_size != self.hidden_size
            || deepstack.max_layer_count != schema.target_layer_indices.len()
            || deepstack.max_visual_count != schema.max_visual_positions
        {
            return Err(
                "DeepStack diagnostic payload is incompatible with this runtime bundle".to_string(),
            );
        }
        let (embeddings, positions, attention_bias) = prepared_descriptors(prepared)?;
        let (visual_positions, layer_features, layer_indices) = deepstack_descriptors(deepstack)?;
        let actual_layer_count =
            checked_ffi_int(deepstack.actual_layer_count, "DeepStack actual layer count")?;
        let actual_visual_count = checked_ffi_int(
            deepstack.actual_visual_count,
            "DeepStack actual visual count",
        )?;
        let real_len = checked_ffi_int(prepared.effective_len, "prepared effective length")?;
        let slot = checked_ffi_int(slot, "slot")?;
        let vocab = checked_ffi_int(self.vocab, "vocab_size")?;
        let state_count = schema
            .target_layer_indices
            .len()
            .checked_mul(self.context_capacity)
            .and_then(|count| count.checked_mul(self.hidden_size))
            .ok_or_else(|| "DeepStack diagnostic state count overflowed".to_string())?;
        let state_count_ffi = checked_ffi_int(state_count, "DeepStack diagnostic state count")?;
        let mut logits = vec![0.0; self.vocab];
        let mut post_injection_hidden_states = vec![0.0; state_count];
        // Safety: all typed descriptors and output buffers remain live through
        // the call. The C shim repeats the production DeepStack validation and
        // verifies the static diagnostics output element count before readback.
        let rc = unsafe {
            xla_llama_prefill_embeddings_deepstack_slot_diagnostics(
                self.ctx,
                slot,
                0,
                prepared.positions.mode().ffi_code(),
                &embeddings,
                &positions,
                &attention_bias,
                &visual_positions,
                &layer_features,
                &layer_indices,
                actual_layer_count,
                actual_visual_count,
                real_len,
                vocab,
                state_count_ffi,
                logits.as_mut_ptr(),
                post_injection_hidden_states.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "xla_llama_prefill_embeddings_deepstack_slot_diagnostics failed (status {rc})"
            ));
        }
        Ok(DeepStackPrefillDiagnostics {
            logits,
            post_injection_hidden_states,
            target_layer_indices: schema.target_layer_indices.clone(),
            deepstack_layers: schema.target_layer_indices.len(),
            context_capacity: self.context_capacity,
            hidden_size: self.hidden_size,
        })
    }

    /// Seed one Gemma3n batch slot from owned prepared embeddings and dense PLE.
    pub(crate) fn prefill_gemma3n_prepared_slot_logits(
        &mut self,
        slot: usize,
        prepared: &PreparedIreePrefill,
        dense_ple: &Gemma3nDensePle,
    ) -> Result<Vec<f32>, String> {
        self.begin_slot_prefill(slot)?;
        let expected = self.dense_ple_shape.ok_or_else(|| {
            "dense Gemma3n PLE prefill was requested from a non-Gemma3n bundle".to_string()
        })?;
        if dense_ple.shape() != expected
            || prepared.hidden_size != self.hidden_size
            || prepared.context_capacity != self.context_capacity
            || prepared.effective_len == 0
            || prepared.effective_len > self.context_capacity
        {
            return Err(
                "Gemma3n prepared payload is incompatible with this runtime bundle".to_string(),
            );
        }
        let (embeddings, positions, attention_bias) = prepared_descriptors(prepared)?;
        let dense_ple = dense_ple_descriptor(dense_ple)?;
        let real_len = i32::try_from(prepared.effective_len)
            .map_err(|_| "prepared effective length does not fit i32".to_string())?;
        let slot = checked_ffi_int(slot, "slot")?;
        let vocab = checked_ffi_int(self.vocab, "vocab_size")?;
        let mut logits = vec![0.0; self.vocab];
        // Safety: the typed descriptors and output remain live for the call; the
        // shim validates the Gemma3n-specific descriptor before device upload.
        let rc = unsafe {
            xla_llama_prefill_embeddings_ple_slot_logits(
                self.ctx,
                slot,
                0,
                prepared.positions.mode().ffi_code(),
                &embeddings,
                &dense_ple,
                &positions,
                &attention_bias,
                real_len,
                vocab,
                logits.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "xla_llama_prefill_embeddings_ple_slot_logits failed (status {rc})"
            ));
        }
        Ok(logits)
    }

    /// Advance all `b_max` slots one token, returning the flat `[b_max * vocab]`
    /// LOGITS (#449 M3 Stage 2d). `tokens` / `pos` / `cache_len` are per-row (length
    /// `b_max`); an inactive slot carries zeros (a masked no-op whose logits the
    /// caller discards). The caller samples a token per row from `logits[s*vocab..]`.
    ///
    /// Every caller is diagnostics-only (`LlavaReferenceDiagnosticEngine::capture`
    /// and the Gemma3n diagnostic runners in `batch.rs`); serving goes through
    /// [`decode_ragged_logits_with_modes`] directly. Gated to match those callers
    /// so the production feature set neither compiles nor warns about it.
    ///
    /// [`decode_ragged_logits_with_modes`]: Self::decode_ragged_logits_with_modes
    #[cfg(feature = "diagnostics")]
    pub fn decode_ragged_logits(
        &mut self,
        tokens: &[i32],
        pos: &[i32],
        cache_len: &[i32],
    ) -> Result<Vec<f32>, String> {
        self.decode_ragged_logits_with_modes(&vec![0; self.b_max], tokens, pos, cache_len)
    }

    /// Mode-aware ragged decode. Each row retains the adapter selected at
    /// prefill; inactive rows must carry the language mode (`0`).
    pub fn decode_ragged_logits_with_modes(
        &mut self,
        adapter_modes: &[i32],
        tokens: &[i32],
        pos: &[i32],
        cache_len: &[i32],
    ) -> Result<Vec<f32>, String> {
        if self.position_mode != PreparedPositionMode::OneD {
            return Err("1D decode was requested from an M-RoPE runtime bundle".to_string());
        }
        if adapter_modes.len() != self.b_max
            || tokens.len() != self.b_max
            || pos.len() != self.b_max
            || cache_len.len() != self.b_max
        {
            return Err(format!(
                "decode_ragged_logits_with_modes expects adapter/token/position/cache arrays of length b_max = {}",
                self.b_max
            ));
        }
        validate_adapter_modes(adapter_modes, self.has_adapter_modes)?;
        for row in 0..self.b_max {
            if pos[row] != cache_len[row]
                || pos[row] < 0
                || pos[row] as usize >= self.context_capacity
            {
                return Err(format!(
                    "decode row {row} has pos={} and cache_len={} outside context_capacity={} or not equal",
                    pos[row], cache_len[row], self.context_capacity
                ));
            }
        }
        let mut logits = vec![0f32; self.b_max * self.vocab];
        let b_max = checked_ffi_int(self.b_max, "b_max")?;
        let vocab = checked_ffi_int(self.vocab, "vocab_size")?;
        // Safety: the three input slices are length b_max == bsz; `logits` has
        // b_max*self.vocab elements, which the shim fills; it threads its rank-5 KV.
        let rc = unsafe {
            xla_llama_decode_ragged_logits(
                self.ctx,
                b_max,
                adapter_modes.as_ptr(),
                tokens.as_ptr(),
                pos.as_ptr(),
                cache_len.as_ptr(),
                vocab,
                logits.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "xla_llama_decode_ragged_logits failed (status {rc})"
            ));
        }
        Ok(logits)
    }

    /// Mode-aware M-RoPE ragged decode.
    pub fn decode_ragged_mrope_logits_with_modes(
        &mut self,
        adapter_modes: &[i32],
        tokens: &[i32],
        positions: &[[i32; 3]],
        cache_len: &[i32],
    ) -> Result<Vec<f32>, String> {
        if self.position_mode != PreparedPositionMode::Mrope3D {
            return Err("M-RoPE decode was requested from a 1D runtime bundle".to_string());
        }
        if adapter_modes.len() != self.b_max
            || tokens.len() != self.b_max
            || positions.len() != self.b_max
            || cache_len.len() != self.b_max
        {
            return Err(format!(
                "decode_ragged_mrope_logits_with_modes expects adapter/token/position/cache arrays of length b_max = {}",
                self.b_max
            ));
        }
        validate_adapter_modes(adapter_modes, self.has_adapter_modes)?;
        for (row, (&physical, coordinates)) in cache_len.iter().zip(positions.iter()).enumerate() {
            if physical < 0 || physical as usize >= self.context_capacity {
                return Err(format!(
                    "decode row {row} has cache_len={physical} outside context_capacity={}",
                    self.context_capacity
                ));
            }
            if coordinates.iter().any(|&coordinate| coordinate < 0) {
                return Err(format!(
                    "decode row {row} has negative M-RoPE coordinates {coordinates:?}"
                ));
            }
            // The compiled RoPE table has exactly `context_capacity` rows, so a
            // coordinate at or past it is an out-of-bounds device gather. Reject
            // here, before any IREE call (issue #2923).
            if let Some(&coordinate) = coordinates
                .iter()
                .find(|&&coordinate| coordinate as usize >= self.context_capacity)
            {
                return Err(format!(
                    "decode row {row} has M-RoPE coordinate {coordinate} outside context_capacity={}",
                    self.context_capacity
                ));
            }
        }
        let flat_positions: Vec<i32> = positions
            .iter()
            .flat_map(|coordinates| coordinates.iter().copied())
            .collect();
        let mut logits = vec![0f32; self.b_max * self.vocab];
        let b_max = checked_ffi_int(self.b_max, "b_max")?;
        let vocab = checked_ffi_int(self.vocab, "vocab_size")?;
        // Safety: all per-row inputs have b_max rows, each position row has
        // exactly three coordinates, and logits has b_max*vocab elements.
        let rc = unsafe {
            xla_llama_decode_ragged_mrope_logits(
                self.ctx,
                b_max,
                adapter_modes.as_ptr(),
                tokens.as_ptr(),
                flat_positions.as_ptr(),
                cache_len.as_ptr(),
                vocab,
                logits.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!(
                "xla_llama_decode_ragged_mrope_logits failed (status {rc})"
            ));
        }
        Ok(logits)
    }
}

impl Drop for IreeRaggedLlama {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // Safety: ctx was produced by create_ctx and not freed yet.
            unsafe { xla_llama_free(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

/// Length of a `[layers, 2 (K,V), kv_width]` diagnostic readback.
#[cfg(any(feature = "test-support", feature = "diagnostics"))]
fn selected_kv_len(layers: usize, kv_width: usize) -> Result<usize, String> {
    layers
        .checked_mul(2)
        .and_then(|value| value.checked_mul(kv_width))
        .ok_or_else(|| "diagnostic KV output length overflows".to_string())
}

#[cfg(test)]
mod load_timing_accounting_tests {
    use super::*;

    #[test]
    fn weight_buf_byte_lengths_match_the_shim_copy_size() {
        assert_eq!(WeightBuf::F32(vec![0.0; 3]).byte_len(), 12);
        assert_eq!(WeightBuf::F16(vec![0; 3]).byte_len(), 6);
        assert_eq!(WeightBuf::Raw(vec![0; 5]).byte_len(), 5);
    }

    #[test]
    fn upload_detail_reports_tensors_bytes_and_stage_milliseconds() {
        let stats = WeightUploadStats {
            tensors: 7,
            uploaded_bytes: 1_500_000_000,
            widen_micros: 2_400_000,
            pack_micros: 300_000,
            upload_micros: 900_000,
        };
        assert_eq!(
            stats.detail(),
            "tensors=7 uploaded_bytes=1500000000 dequantize_ms=2400 pack_ms=300 copy_ms=900"
        );
    }

    #[test]
    fn phase_line_keeps_its_shape_with_and_without_detail() {
        assert_eq!(
            load_timing_line("ragged-config", 12, "3456", None),
            "mlxcel-xla-load: phase=ragged-config elapsed_ms=12 rss_kib=3456"
        );
        assert_eq!(
            load_timing_line(
                "language-weight-upload-parts",
                4800,
                "unavailable",
                Some("tensors=0 uploaded_bytes=0"),
            ),
            "mlxcel-xla-load: phase=language-weight-upload-parts elapsed_ms=4800 rss_kib=unavailable tensors=0 uploaded_bytes=0"
        );
    }
}
